"""CUDA Intra-Card Context Parallelism + Decay-Aware Truncated Preparation for GDN-2.

Implements FlashQLA (arXiv:2611.32039) adapted to GDN-2's per-channel log2 decay
gate ``gk_last [B, NT, HV, K]`` with:
  - Stage 0: GPU bidirectional decay-window planner (zero host sync)
  - Stage 1: Fused 128-bit cp.async + ldmatrix.x4 + BF16/TF32 Tensor Core prepare
  - Stage 2: Adaptive TILE_V=16/32 FP32/TF32x3 boundary merge with M_bwd = M_fwd^T reuse
  - Stage 3: Inline strong-decay register warmup inside partition CTAs
  - P0 CPCache: forward -> h_only recompute & backward M_fwd^T reuse
  - P1 AutoCP: wave-aware makespan latency model replacing fixed SM heuristics
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path
from typing import Any, NamedTuple


def _import_cuda_build() -> Any:
    """Import ``speed.gdn2.cuda_build`` with standalone fallback on torch-free CPU hosts."""
    try:
        from . import cuda_build as _cb

        return _cb
    except ImportError:
        import importlib.util
        import sys

        mod_name = "_speed_gdn2_cuda_build_standalone"
        mod = sys.modules.get(mod_name)
        if mod is None:
            cb_path = Path(__file__).resolve().parent / "cuda_build.py"
            spec = importlib.util.spec_from_file_location(mod_name, cb_path)
            if spec is None or spec.loader is None:
                raise
            mod = importlib.util.module_from_spec(spec)
            sys.modules[mod_name] = mod
            spec.loader.exec_module(mod)
        return mod


_CUDA_BUILD = _import_cuda_build()
_INTRACARD_CP_SOURCES: tuple[str, ...] = (
    "gdn2_intracard_cp.cpp",
    "gdn2_cp_plan.cu",
    "gdn2_cp_prepare.cu",
    "gdn2_cp_merge.cu",
)

DEFAULT_DECAY_TOL_LOG2: float = -10.0 / math.log(2.0)  # -14.426950408889635 (TOL = e^-10)
DEFAULT_AUTOCP_MARGIN: float = 0.05
MIN_CHUNKS_PER_PARTITION: int = 16
MAX_PARTITIONS: int = 16
MAX_K_DIM: int = 64
CHUNK_SIZE: int = 64

_STATS: dict[str, int] = {
    "fwd_hits": 0,
    "bwd_hits": 0,
    "cp_cache_fwd_recompute_hits": 0,
    "cp_cache_outer_replay_hits": 0,
    "cp_cache_bwd_hits": 0,
    "cp_cache_misses": 0,
    "autocp_enabled_hits": 0,
    "autocp_skipped_hits": 0,
    "fallback_hits": 0,
}

_EXT_LOADER = _CUDA_BUILD.CudaExtensionLoader(
    label="gdn2_intracard_cp CUDA",
    ext_prefix="gdn2_intracard_cp",
    src_subdir="gdn2_intracard_cp",
    sources=_INTRACARD_CP_SOURCES,
    build_dir_env="GDN2_INTRACARD_CP_BUILD_DIR",
    min_sm=80,
    min_sm_label="Intra-Card CP CUDA",
)


class FwdBoundaryStatesResult(NamedTuple):
    """Typed result of ``prepare_fwd_boundary_states(..., return_cache=False)``."""

    h_init: Any
    fwd_win: Any
    weak_fwd: Any


class FwdBoundaryStatesWithCacheResult(NamedTuple):
    """Typed result of ``prepare_fwd_boundary_states(..., return_cache=True)``."""

    h_init: Any
    fwd_win: Any
    weak_fwd: Any
    cache: Any


class BwdBoundaryStatesResult(NamedTuple):
    """Typed result of ``prepare_bwd_boundary_states``."""

    dh_init: Any
    bwd_win: Any
    weak_bwd: Any


def _tau_matches(a: float, b: float) -> bool:
    if math.isnan(a) or math.isnan(b):
        return False
    if math.isinf(a) or math.isinf(b):
        return math.isinf(a) and math.isinf(b) and ((a < 0.0) == (b < 0.0))
    return math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-6)


def _same_device(a: Any, b: Any) -> bool:
    if a == b:
        return True
    ta = getattr(a, "type", None)
    tb = getattr(b, "type", None)
    if ta != tb or ta is None:
        return False
    if ta != "cuda":
        return True
    ia = getattr(a, "index", None)
    ib = getattr(b, "index", None)
    if ia is None or ib is None:
        try:
            import torch

            cur = int(torch.cuda.current_device()) if torch.cuda.is_available() else 0
            ia = cur if ia is None else int(ia)
            ib = cur if ib is None else int(ib)
            return ia == ib
        except Exception:
            return False
    return int(ia) == int(ib)


@dataclass(frozen=True)
class GDN2IntraCPConfig:
    """Validated GDN-2 Intra-Card CP environment configuration."""

    enabled: bool
    required: bool
    partitions_cfg: str | int
    tau_log2: float
    cache_enabled: bool
    autocp_margin: float
    force_cp: bool
    reuse_replay: bool = True
    stage3_warps: int | None = None
    stage3_stages: int | None = None
    ptxas_verbose: bool = False
    build_verbose: bool = False


@dataclass
class GDN2IntraCPCache:
    """Reusable forward-to-recompute and forward-to-backward Intra-Card CP cache.

    Holds Stage 0 bidirectional decay windows, Stage 1 transition matrices
    ``m_fwd [B, P, HV, K, K]`` (reused transposed as ``M_bwd = M_fwd^T`` in
    backward), and Stage 2 forward boundary states ``h_init [B, P, HV, K, V]``
    (reused directly during ``h_only`` recompute).
    """

    P: int
    tau_log2: float
    gk_is_last_only: bool
    h_init: Any
    m_fwd: Any
    fwd_win: Any
    bwd_win: Any
    weak_fwd: Any
    weak_bwd: Any
    decision: Any = None
    # Symmetry validation metadata populated by prepare_fwd_boundary_states.
    B: int | None = None
    T: int | None = None
    NT: int | None = None
    HV: int | None = None
    K: int | None = None
    V: int | None = None
    has_initial_state: bool | None = None
    initial_state_ptr: int | None = None

    def is_valid_for_fwd_recompute(
        self,
        *,
        B: int,
        T: int,
        NT: int,
        HV: int,
        K: int,
        V: int,
        device: Any,
        gk_is_last_only: bool,
        tau_log2: float,
        initial_state: Any,
        initial_state_id: int | None = None,
    ) -> bool:
        """Verify strict parameter/shape/device symmetry before h_only/replay recompute reuse."""
        p_val = int(self.P)
        if p_val < 2 or p_val > int(NT):
            return False
        # Compact gk_last [B, NT, HV, K] and materialized gk [B, T, HV, K] hold identical
        # chunk-end decay values (needed when core recompute materializes full gk).
        _ = gk_is_last_only
        if not _tau_matches(float(self.tau_log2), float(tau_log2)):
            return False
        if self.T is not None and int(self.T) != int(T):
            return False
        if self.NT is not None and int(self.NT) != int(NT):
            return False
        if self.has_initial_state is not None:
            if (initial_state is not None) != bool(self.has_initial_state):
                return False
            if initial_state is not None and self.initial_state_ptr is not None:
                cur_ptr = (
                    int(initial_state_id)
                    if initial_state_id is not None
                    else int(initial_state.data_ptr())
                )
                if cur_ptr != int(self.initial_state_ptr):
                    return False
        if self.h_init is None or self.fwd_win is None or self.weak_fwd is None:
            return False
        if not (
            getattr(self.h_init, "is_cuda", False)
            and getattr(self.h_init, "is_contiguous", lambda: True)()
            and _same_device(self.h_init.device, device)
            and self.h_init.numel() > 0
            and tuple(self.h_init.shape) == (int(B), p_val, int(HV), int(K), int(V))
        ):
            return False
        if not (
            getattr(self.fwd_win, "is_cuda", False)
            and getattr(self.fwd_win, "is_contiguous", lambda: True)()
            and _same_device(self.fwd_win.device, device)
            and tuple(self.fwd_win.shape) == (int(B) * int(HV), p_val)
        ):
            return False
        if not (
            getattr(self.weak_fwd, "is_cuda", False)
            and getattr(self.weak_fwd, "is_contiguous", lambda: True)()
            and _same_device(self.weak_fwd.device, device)
            and tuple(self.weak_fwd.shape) == (int(B) * int(HV),)
        ):
            return False
        return True

    def is_valid_for_bwd(
        self,
        *,
        B: int,
        T: int,
        NT: int,
        HV: int,
        K: int,
        device: Any,
        gk_is_last_only: bool,
        tau_log2: float,
    ) -> bool:
        """Verify strict parameter/shape/device symmetry before backward M_fwd^T reuse."""
        p_val = int(self.P)
        if p_val < 2 or p_val > int(NT):
            return False
        # Compact gk_last [B, NT, HV, K] and full gk [B, T, HV, K] share identical
        # chunk-end decays, so M_fwd^T and bwd_win remain exact across layout switches.
        _ = gk_is_last_only
        if not _tau_matches(float(self.tau_log2), float(tau_log2)):
            return False
        if self.T is not None and int(self.T) != int(T):
            return False
        if self.NT is not None and int(self.NT) != int(NT):
            return False
        if self.m_fwd is None or self.bwd_win is None or self.weak_bwd is None:
            return False
        if not (
            getattr(self.m_fwd, "is_cuda", False)
            and _same_device(self.m_fwd.device, device)
            and self.m_fwd.numel() > 0
            and tuple(self.m_fwd.shape) == (int(B), p_val, int(HV), int(K), int(K))
        ):
            return False
        if not (
            getattr(self.bwd_win, "is_cuda", False)
            and _same_device(self.bwd_win.device, device)
            and self.bwd_win.numel() > 0
            and tuple(self.bwd_win.shape) == (int(B) * int(HV), p_val)
        ):
            return False
        if not (
            getattr(self.weak_bwd, "is_cuda", False)
            and _same_device(self.weak_bwd.device, device)
            and self.weak_bwd.numel() > 0
            and tuple(self.weak_bwd.shape) == (int(B) * int(HV),)
        ):
            return False
        return True


def get_intracard_cp_stats(reset: bool = False) -> dict[str, int]:
    stats = dict(_STATS)
    if reset:
        for k in _STATS:
            _STATS[k] = 0
    return stats


def record_intracard_cp_stat(key: str, delta: int = 1) -> None:
    if key in _STATS:
        _STATS[key] += int(delta)


_INTRACARD_CP_ENV_KEYS: tuple[str, ...] = (
    "GDN2_INTRACARD_CP",
    "GDN2_REQUIRE_INTRACARD_CP",
    "GDN2_INTRACARD_CP_PARTITIONS",
    "GDN2_INTRACARD_CP_DECAY_TOL_LOG2",
    "GDN2_INTRACARD_CP_CACHE",
    "GDN2_INTRACARD_CP_REUSE_REPLAY",
    "GDN2_INTRACARD_CP_AUTOCP_MARGIN",
    "GDN2_INTRACARD_CP_FORCE",
    "GDN2_INTRACARD_CP_STAGE3_WARPS",
    "GDN2_INTRACARD_CP_STAGE3_STAGES",
    "GDN2_INTRACARD_CP_PTXAS_VERBOSE",
    "GDN2_INTRACARD_CP_BUILD_VERBOSE",
)
_INTRACARD_CP_ENV_CACHE_KEY: tuple[str | None, ...] | None = None
_INTRACARD_CP_ENV_CACHE_CFG: GDN2IntraCPConfig | None = None


def parse_intracard_cp_env() -> GDN2IntraCPConfig:
    """Parse and validate all GDN-2 Intra-Card CP env vars with fail-closed semantics."""
    global _INTRACARD_CP_ENV_CACHE_KEY, _INTRACARD_CP_ENV_CACHE_CFG
    env = os.environ
    cache_key = tuple(env.get(k) for k in _INTRACARD_CP_ENV_KEYS)
    if cache_key == _INTRACARD_CP_ENV_CACHE_KEY and _INTRACARD_CP_ENV_CACHE_CFG is not None:
        return _INTRACARD_CP_ENV_CACHE_CFG

    raw_en = (cache_key[0] if cache_key[0] is not None else "0").strip().lower()
    if raw_en not in ("0", "1"):
        raise RuntimeError(f"GDN2_INTRACARD_CP must be 0|1, got {raw_en!r}")
    enabled = raw_en == "1"

    raw_req = (cache_key[1] if cache_key[1] is not None else "0").strip().lower()
    if raw_req not in ("0", "1"):
        raise RuntimeError(f"GDN2_REQUIRE_INTRACARD_CP must be 0|1, got {raw_req!r}")
    required = raw_req == "1"

    if required and not enabled:
        raise RuntimeError(
            "GDN2_REQUIRE_INTRACARD_CP=1 is incompatible with GDN2_INTRACARD_CP=0"
        )

    raw_p = (cache_key[2] if cache_key[2] is not None else "auto").strip().lower()
    partitions_cfg: str | int
    if raw_p == "auto":
        partitions_cfg = "auto"
    else:
        try:
            p_int = int(raw_p)
        except ValueError as exc:
            raise RuntimeError(
                f"GDN2_INTRACARD_CP_PARTITIONS must be 'auto' or integer >= 2, got {raw_p!r}"
            ) from exc
        if p_int < 2 or p_int > MAX_PARTITIONS:
            raise RuntimeError(
                f"GDN2_INTRACARD_CP_PARTITIONS must be in [2, {MAX_PARTITIONS}], got {p_int}"
            )
        partitions_cfg = p_int

    raw_tol = (
        cache_key[3] if cache_key[3] is not None else f"{DEFAULT_DECAY_TOL_LOG2:.6f}"
    ).strip().lower()
    try:
        tau_log2 = float(raw_tol)
    except ValueError as exc:
        raise RuntimeError(
            f"GDN2_INTRACARD_CP_DECAY_TOL_LOG2 must be a float or '-inf', got {raw_tol!r}"
        ) from exc
    if math.isnan(tau_log2) or tau_log2 > 0.0:
        raise RuntimeError(
            f"GDN2_INTRACARD_CP_DECAY_TOL_LOG2 must be <= 0.0 or -inf, got {tau_log2!r}"
        )

    raw_cache = (cache_key[4] if cache_key[4] is not None else "1").strip().lower()
    if raw_cache not in ("0", "1"):
        raise RuntimeError(f"GDN2_INTRACARD_CP_CACHE must be 0|1, got {raw_cache!r}")
    cache_enabled = raw_cache == "1"

    raw_reuse_replay = (cache_key[5] if cache_key[5] is not None else "1").strip().lower()
    if raw_reuse_replay not in ("0", "1"):
        raise RuntimeError(
            f"GDN2_INTRACARD_CP_REUSE_REPLAY must be 0|1, got {raw_reuse_replay!r}"
        )
    reuse_replay = raw_reuse_replay == "1"

    raw_margin = (
        cache_key[6] if cache_key[6] is not None else f"{DEFAULT_AUTOCP_MARGIN:.2f}"
    ).strip().lower()
    try:
        autocp_margin = float(raw_margin)
    except ValueError as exc:
        raise RuntimeError(
            f"GDN2_INTRACARD_CP_AUTOCP_MARGIN must be a finite float >= 0.0, got {raw_margin!r}"
        ) from exc
    if not math.isfinite(autocp_margin) or autocp_margin < 0.0:
        raise RuntimeError(
            f"GDN2_INTRACARD_CP_AUTOCP_MARGIN must be a finite float >= 0.0, got {autocp_margin!r}"
        )

    raw_force = (cache_key[7] if cache_key[7] is not None else "0").strip().lower()
    if raw_force not in ("0", "1"):
        raise RuntimeError(f"GDN2_INTRACARD_CP_FORCE must be 0|1, got {raw_force!r}")
    force_cp = raw_force == "1"

    stage3_warps: int | None = None
    raw_warps = cache_key[8]
    if raw_warps is not None:
        raw_warps_s = raw_warps.strip()
        try:
            w_int = int(raw_warps_s)
        except ValueError as exc:
            raise RuntimeError(
                f"GDN2_INTRACARD_CP_STAGE3_WARPS must be one of 2, 4, 8, got {raw_warps!r}"
            ) from exc
        if w_int not in (2, 4, 8):
            raise RuntimeError(
                f"GDN2_INTRACARD_CP_STAGE3_WARPS must be one of 2, 4, 8, got {w_int}"
            )
        stage3_warps = w_int

    stage3_stages: int | None = None
    raw_stages = cache_key[9]
    if raw_stages is not None:
        raw_stages_s = raw_stages.strip()
        try:
            s_int = int(raw_stages_s)
        except ValueError as exc:
            raise RuntimeError(
                f"GDN2_INTRACARD_CP_STAGE3_STAGES must be an integer in [1, 4], got {raw_stages!r}"
            ) from exc
        if s_int < 1 or s_int > 4:
            raise RuntimeError(
                f"GDN2_INTRACARD_CP_STAGE3_STAGES must be an integer in [1, 4], got {s_int}"
            )
        stage3_stages = s_int

    raw_ptxas = (cache_key[10] if cache_key[10] is not None else "0").strip().lower()
    if raw_ptxas not in ("0", "1"):
        raise RuntimeError(f"GDN2_INTRACARD_CP_PTXAS_VERBOSE must be 0|1, got {raw_ptxas!r}")
    ptxas_verbose = raw_ptxas == "1"

    raw_bverb = (cache_key[11] if cache_key[11] is not None else "0").strip().lower()
    if raw_bverb not in ("0", "1"):
        raise RuntimeError(f"GDN2_INTRACARD_CP_BUILD_VERBOSE must be 0|1, got {raw_bverb!r}")
    build_verbose = raw_bverb == "1"

    cfg = GDN2IntraCPConfig(
        enabled=enabled,
        required=required,
        partitions_cfg=partitions_cfg,
        tau_log2=tau_log2,
        cache_enabled=cache_enabled,
        autocp_margin=autocp_margin,
        force_cp=force_cp,
        reuse_replay=reuse_replay,
        stage3_warps=stage3_warps,
        stage3_stages=stage3_stages,
        ptxas_verbose=ptxas_verbose,
        build_verbose=build_verbose,
    )
    _INTRACARD_CP_ENV_CACHE_KEY = cache_key
    _INTRACARD_CP_ENV_CACHE_CFG = cfg
    return cfg


def validate_intracard_cp_env() -> tuple[bool, bool, str | int, float]:
    """Parse and validate GDN-2 Intra-Card CP env vars with fail-closed semantics.

    Validates all 11 Intra-Card CP env flags and returns the backward-compatible
    4-tuple ``(enabled, required, partitions_cfg, tau_log2)``. Call
    ``parse_intracard_cp_env()`` for the full typed ``GDN2IntraCPConfig``.
    """
    cfg = parse_intracard_cp_env()
    return cfg.enabled, cfg.required, cfg.partitions_cfg, cfg.tau_log2


def _get_decide_intracard_cp() -> Any:
    """Import decide_intracard_cp, supporting torch-free standalone loading on CPU hosts."""
    import sys

    existing = sys.modules.get("speed.gdn2.autocp")
    if existing is not None and hasattr(existing, "decide_intracard_cp"):
        return existing.decide_intracard_cp
    try:
        from speed.gdn2.autocp import decide_intracard_cp

        return decide_intracard_cp
    except ModuleNotFoundError as exc:
        if exc.name == "speed.gdn2.autocp":
            raise
        import importlib.util

        mod_name = "_speed_gdn2_autocp_standalone"
        mod = sys.modules.get(mod_name)
        if mod is None:
            autocp_path = Path(__file__).resolve().parent / "autocp.py"
            spec = importlib.util.spec_from_file_location(mod_name, autocp_path)
            if spec is None or spec.loader is None:
                raise
            mod = importlib.util.module_from_spec(spec)
            sys.modules[mod_name] = mod
            spec.loader.exec_module(mod)
        return mod.decide_intracard_cp


def resolve_num_partitions(
    nt: int,
    batch_size: int,
    num_v_heads: int,
    head_v_dim: int,
    sm_count: int,
    partitions_cfg: str | int = "auto",
    tile_v: int = 32,
    *,
    mode: str = "train",
    arch: str | None = None,
    tile_v_bwd: int | None = None,
    use_cp_cache: bool | None = None,
    include_recompute_h: bool = False,
    margin: float | None = None,
    force_cp: bool | None = None,
) -> int:
    """Resolve intra-card CP partition count P dynamically via wave-aware AutoCP."""
    if nt < 2:
        return 1
    if isinstance(partitions_cfg, int):
        return min(partitions_cfg, nt)
    if sm_count < 1:
        return 1

    decide_intracard_cp = _get_decide_intracard_cp()

    if use_cp_cache is None or margin is None or force_cp is None:
        cfg = parse_intracard_cp_env()
        eff_cache = cfg.cache_enabled if use_cp_cache is None else bool(use_cp_cache)
        eff_margin = cfg.autocp_margin if margin is None else float(margin)
        eff_force = cfg.force_cp if force_cp is None else bool(force_cp)
    else:
        eff_cache = bool(use_cp_cache)
        eff_margin = float(margin)
        eff_force = bool(force_cp)

    eff_tile_v_bwd = (
        int(tile_v)
        if (tile_v_bwd is None and mode == "bwd_only")
        else (min(16, int(tile_v)) if tile_v_bwd is None else int(tile_v_bwd))
    )

    decision = decide_intracard_cp(
        nt=int(nt),
        batch_size=int(batch_size),
        num_v_heads=int(num_v_heads),
        head_v_dim=int(head_v_dim),
        sm_count=int(sm_count),
        mode=mode,
        arch=arch,
        tile_v_fwd=int(tile_v),
        tile_v_recomp=int(tile_v),
        tile_v_bwd=eff_tile_v_bwd,
        use_cp_cache=eff_cache,
        include_recompute_h=bool(include_recompute_h),
        min_chunks=MIN_CHUNKS_PER_PARTITION,
        max_partitions=MAX_PARTITIONS,
        margin=eff_margin,
        force_cp=eff_force,
    )
    return int(decision.num_partitions) if decision.enable_cp else 1


def _arch_nvcc_flags(major: int, minor: int) -> list[str]:
    return _CUDA_BUILD.arch_nvcc_flags(major, minor)


def get_gdn2_intracard_cp_load_error() -> str | None:
    return _EXT_LOADER.load_error


def load_gdn2_intracard_cp_ext(*, force_rebuild: bool = False) -> Any:
    """Compile (once per arch) and load the CUDA Intra-Card CP extension."""
    cached = _EXT_LOADER.cached_module
    if cached is not None and not force_rebuild:
        return cached
    cfg_env = parse_intracard_cp_env()
    return _EXT_LOADER.load(
        force_rebuild=force_rebuild,
        ptxas_verbose=cfg_env.ptxas_verbose,
        build_verbose=cfg_env.build_verbose,
    )


def evaluate_intracard_cp(
    *,
    is_cuda: bool,
    dtype_is_bf16: bool,
    gk_is_present: bool,
    g_is_none: bool,
    cu_seqlens_is_none: bool,
    state_v_first: bool,
    chunk_size: int,
    B: int,
    NT: int,
    H: int,
    HV: int,
    K: int,
    V: int,
    sm_count: int = 142,
    tile_v: int = 32,
    mode: str = "train",
    arch: str | None = None,
    tile_v_bwd: int | None = None,
    use_cp_cache: bool | None = None,
    include_recompute_h: bool = False,
    margin: float | None = None,
    force_cp: bool | None = None,
) -> tuple[bool, str, int, float, Any, GDN2IntraCPConfig]:
    """Capability-gated AutoCP check returning ``(ok, reason, P, tau_log2, decision, cfg)``."""
    cfg = parse_intracard_cp_env()
    if not cfg.enabled:
        return False, "disabled", 1, cfg.tau_log2, None, cfg

    reason = "ok"
    P = 1
    decision: Any = None
    autocp_skipped = False

    if not is_cuda:
        reason = "non_cuda"
    elif not dtype_is_bf16:
        reason = "unsupported_dtype"
    elif not gk_is_present:
        reason = "missing_gk"
    elif not g_is_none:
        reason = "scalar_g_unsupported"
    elif not cu_seqlens_is_none:
        reason = "varlen_unsupported"
    elif state_v_first:
        reason = "state_v_first_unsupported"
    elif chunk_size != CHUNK_SIZE:
        reason = f"unsupported_chunk_size_{chunk_size}"
    elif K <= 0 or K > MAX_K_DIM or (K % 8 != 0):
        reason = f"unsupported_K_{K}"
    elif V <= 0 or (V % 8 != 0):
        reason = f"unsupported_V_{V}"
    elif HV < H or (HV % H != 0):
        reason = f"unsupported_gqa_H{H}_HV{HV}"
    elif isinstance(cfg.partitions_cfg, int):
        P = min(cfg.partitions_cfg, NT) if NT >= 2 else 1
        if P < 2:
            reason = f"partitions_lt_2_NT{NT}"
    else:
        decide_intracard_cp = _get_decide_intracard_cp()

        eff_cache = cfg.cache_enabled if use_cp_cache is None else bool(use_cp_cache)
        eff_margin = cfg.autocp_margin if margin is None else float(margin)
        # Under REQUIRE=1 + PARTITIONS=auto, force AutoCP to pick best P >= 2
        # whenever true capability preconditions (incl. NT >= 2*MIN_CHUNKS) pass.
        eff_force = bool(cfg.force_cp or cfg.required or (force_cp is True))
        eff_tile_v_bwd = (
            int(tile_v)
            if (tile_v_bwd is None and mode == "bwd_only")
            else (min(16, int(tile_v)) if tile_v_bwd is None else int(tile_v_bwd))
        )
        decision = decide_intracard_cp(
            nt=int(NT),
            batch_size=int(B),
            num_v_heads=int(HV),
            head_v_dim=int(V),
            sm_count=int(sm_count),
            mode=mode,
            arch=arch,
            tile_v_fwd=int(tile_v),
            tile_v_recomp=int(tile_v),
            tile_v_bwd=eff_tile_v_bwd,
            use_cp_cache=eff_cache,
            include_recompute_h=bool(include_recompute_h),
            min_chunks=MIN_CHUNKS_PER_PARTITION,
            max_partitions=MAX_PARTITIONS,
            margin=eff_margin,
            force_cp=eff_force,
        )
        if decision.enable_cp and int(decision.num_partitions) >= 2:
            P = int(decision.num_partitions)
            record_intracard_cp_stat("autocp_enabled_hits")
        else:
            P = 1
            reason = decision.reason or f"partitions_lt_2_NT{NT}"
            autocp_skipped = True

    if reason != "ok":
        if cfg.required:
            raise RuntimeError(
                f"GDN2_REQUIRE_INTRACARD_CP=1 but Intra-Card CP is ineligible: {reason} "
                f"(B={B}, NT={NT}, H={H}, HV={HV}, K={K}, V={V}, chunk_size={chunk_size})"
            )
        if autocp_skipped:
            record_intracard_cp_stat("autocp_skipped_hits")
        record_intracard_cp_stat("fallback_hits")
        return False, reason, 1, cfg.tau_log2, decision, cfg

    return True, "ok", P, cfg.tau_log2, decision, cfg


def can_use_intracard_cp(
    *,
    is_cuda: bool,
    dtype_is_bf16: bool,
    gk_is_present: bool,
    g_is_none: bool,
    cu_seqlens_is_none: bool,
    state_v_first: bool,
    chunk_size: int,
    B: int,
    NT: int,
    H: int,
    HV: int,
    K: int,
    V: int,
    sm_count: int = 142,
    tile_v: int = 32,
    mode: str = "train",
    arch: str | None = None,
    tile_v_bwd: int | None = None,
    use_cp_cache: bool | None = None,
    include_recompute_h: bool = False,
    margin: float | None = None,
    force_cp: bool | None = None,
) -> tuple[bool, str, int, float]:
    """Capability-gated check (zero exact-shape hardcoding) with fail-closed REQUIRE guard."""
    ok, reason, P, tau_log2, _decision, _cfg = evaluate_intracard_cp(
        is_cuda=is_cuda,
        dtype_is_bf16=dtype_is_bf16,
        gk_is_present=gk_is_present,
        g_is_none=g_is_none,
        cu_seqlens_is_none=cu_seqlens_is_none,
        state_v_first=state_v_first,
        chunk_size=chunk_size,
        B=B,
        NT=NT,
        H=H,
        HV=HV,
        K=K,
        V=V,
        sm_count=sm_count,
        tile_v=tile_v,
        mode=mode,
        arch=arch,
        tile_v_bwd=tile_v_bwd,
        use_cp_cache=use_cp_cache,
        include_recompute_h=include_recompute_h,
        margin=margin,
        force_cp=force_cp,
    )
    return ok, reason, P, tau_log2


def prepare_fwd_boundary_states(
    k: Any,
    w: Any,
    u: Any,
    gk: Any,
    initial_state: Any,
    P: int,
    tau_log2: float,
    gk_is_last_only: bool,
    skip_strong_in_prepare: bool = False,
    compute_bwd_cache: bool = False,
    return_cache: bool = False,
    decision: Any = None,
    keep_fwd_h_init_in_cache: bool = True,
    initial_state_id: int | None = None,
    use_v2: bool = True,
) -> FwdBoundaryStatesResult | FwdBoundaryStatesWithCacheResult:
    """Run CUDA Stage 0-2 forward boundary state preparation (+ optional P0 CPCache)."""
    import torch

    ext = load_gdn2_intracard_cp_ext()
    k_c = k if k.is_contiguous() else k.contiguous()
    w_c = w if w.is_contiguous() else w.contiguous()
    u_c = u if u.is_contiguous() else u.contiguous()
    gk_c = gk if (gk.is_contiguous() and gk.dtype == torch.float32) else gk.to(torch.float32).contiguous()
    h0_ptr = (
        None
        if initial_state is None
        else (int(initial_state_id) if initial_state_id is not None else int(initial_state.data_ptr()))
    )
    h0_c = None if initial_state is None else (
        initial_state
        if (initial_state.is_contiguous() and initial_state.dtype == torch.float32)
        else initial_state.to(torch.float32).contiguous()
    )
    out = ext.prepare_fwd(
        k=k_c,
        w=w_c,
        u=u_c,
        gk=gk_c,
        initial_state=h0_c,
        P=int(P),
        tau_log2=float(tau_log2),
        gk_is_last_only=bool(gk_is_last_only),
        skip_strong_in_prepare=bool(skip_strong_in_prepare),
        compute_bwd_cache=bool(compute_bwd_cache),
        use_v2=bool(use_v2),
    )
    h_init, fwd_win, weak_fwd, m_fwd, bwd_win, weak_bwd = out
    record_intracard_cp_stat("fwd_hits")
    if return_cache:
        B_sz, T_sz, _H_sz, K_sz = (int(x) for x in k_c.shape)
        HV_sz, V_sz = int(u_c.shape[2]), int(u_c.shape[3])
        NT_sz = (T_sz + CHUNK_SIZE - 1) // CHUNK_SIZE
        cache = GDN2IntraCPCache(
            P=int(P),
            tau_log2=float(tau_log2),
            gk_is_last_only=bool(gk_is_last_only),
            h_init=(h_init if keep_fwd_h_init_in_cache else None),
            m_fwd=(m_fwd if compute_bwd_cache else None),
            fwd_win=(fwd_win if keep_fwd_h_init_in_cache else None),
            bwd_win=(bwd_win if compute_bwd_cache else None),
            weak_fwd=(weak_fwd if keep_fwd_h_init_in_cache else None),
            weak_bwd=(weak_bwd if compute_bwd_cache else None),
            decision=decision,
            B=B_sz,
            T=T_sz,
            NT=NT_sz,
            HV=HV_sz,
            K=K_sz,
            V=V_sz,
            has_initial_state=(initial_state is not None),
            initial_state_ptr=h0_ptr,
        )
        return FwdBoundaryStatesWithCacheResult(
            h_init=h_init,
            fwd_win=fwd_win,
            weak_fwd=weak_fwd,
            cache=cache,
        )
    return FwdBoundaryStatesResult(
        h_init=h_init,
        fwd_win=fwd_win,
        weak_fwd=weak_fwd,
    )


def prepare_bwd_boundary_states(
    q: Any,
    k: Any,
    w: Any,
    do: Any,
    dv: Any,
    A: Any,
    gk: Any,
    dht: Any,
    scale: float,
    P: int,
    tau_log2: float,
    gk_is_last_only: bool,
    skip_strong_in_prepare: bool = False,
    cp_cache: GDN2IntraCPCache | None = None,
    use_v2: bool = True,
) -> BwdBoundaryStatesResult:
    """Run CUDA Stage 0-2 backward boundary gradient preparation (+ optional CPCache M_fwd^T reuse)."""
    import torch

    ext = load_gdn2_intracard_cp_ext()
    q_c = q if q.is_contiguous() else q.contiguous()
    k_c = k if k.is_contiguous() else k.contiguous()
    w_c = w if w.is_contiguous() else w.contiguous()
    do_c = do if do.is_contiguous() else do.contiguous()
    dv_c = None if dv is None else (dv if dv.is_contiguous() else dv.contiguous())
    a_c = None if A is None else (A if A.is_contiguous() else A.contiguous())
    gk_c = gk if (gk.is_contiguous() and gk.dtype == torch.float32) else gk.to(torch.float32).contiguous()
    dht_c = None if dht is None else (
        dht if (dht.is_contiguous() and dht.dtype == torch.float32) else dht.to(torch.float32).contiguous()
    )

    B_sz, T_sz, _H_sz, K_sz = (int(x) for x in q_c.shape)
    HV_sz = int(do_c.shape[2])
    NT_sz = (T_sz + CHUNK_SIZE - 1) // CHUNK_SIZE

    use_cached = (
        isinstance(cp_cache, GDN2IntraCPCache)
        and int(cp_cache.P) == int(P)
        and cp_cache.is_valid_for_bwd(
            B=B_sz,
            T=T_sz,
            NT=NT_sz,
            HV=HV_sz,
            K=K_sz,
            device=q_c.device,
            gk_is_last_only=bool(gk_is_last_only),
            tau_log2=float(tau_log2),
        )
    )
    if use_cached:
        assert cp_cache is not None
        m_fwd_c = (
            cp_cache.m_fwd
            if (cp_cache.m_fwd.is_contiguous() and cp_cache.m_fwd.dtype == torch.float32)
            else cp_cache.m_fwd.to(torch.float32).contiguous()
        )
        bwd_win_c = (
            cp_cache.bwd_win
            if (cp_cache.bwd_win.is_contiguous() and cp_cache.bwd_win.dtype == torch.int16)
            else cp_cache.bwd_win.to(torch.int16).contiguous()
        )
        weak_bwd_c = (
            cp_cache.weak_bwd
            if (cp_cache.weak_bwd.is_contiguous() and cp_cache.weak_bwd.dtype == torch.uint8)
            else cp_cache.weak_bwd.to(torch.uint8).contiguous()
        )
        dh_init, bwd_win, weak_bwd = ext.prepare_bwd(
            q=q_c,
            k=k_c,
            w=w_c,
            do_tensor=do_c,
            dv_tensor=dv_c,
            a_tensor=a_c,
            gk=gk_c,
            dht=dht_c,
            scale=float(scale),
            P=int(P),
            tau_log2=float(tau_log2),
            gk_is_last_only=bool(gk_is_last_only),
            skip_strong_in_prepare=bool(skip_strong_in_prepare),
            cached_m_fwd=m_fwd_c,
            cached_bwd_win=bwd_win_c,
            cached_weak_bwd=weak_bwd_c,
            use_v2=bool(use_v2),
        )
        record_intracard_cp_stat("cp_cache_bwd_hits")
    else:
        dh_init, bwd_win, weak_bwd = ext.prepare_bwd(
            q=q_c,
            k=k_c,
            w=w_c,
            do_tensor=do_c,
            dv_tensor=dv_c,
            a_tensor=a_c,
            gk=gk_c,
            dht=dht_c,
            scale=float(scale),
            P=int(P),
            tau_log2=float(tau_log2),
            gk_is_last_only=bool(gk_is_last_only),
            skip_strong_in_prepare=bool(skip_strong_in_prepare),
            cached_m_fwd=None,
            cached_bwd_win=None,
            cached_weak_bwd=None,
            use_v2=bool(use_v2),
        )
        record_intracard_cp_stat("cp_cache_misses")

    record_intracard_cp_stat("bwd_hits")
    return BwdBoundaryStatesResult(
        dh_init=dh_init,
        bwd_win=bwd_win,
        weak_bwd=weak_bwd,
    )


def plan_decay_windows_reference(
    gk_last: list[list[list[float]]],
    P: int,
    tau_log2: float,
) -> tuple[list[list[int]], list[list[int]]]:
    """Pure-Python reference for Stage 0 decay-window planning on gk_last[NT][HV][K].

    Used in CPU Gate 0 tests without requiring GPU or PyTorch.
    """
    nt = len(gk_last)
    hv = len(gk_last[0])
    k_dim = len(gk_last[0][0])
    allow_trunc = math.isfinite(tau_log2) and tau_log2 < 0.0

    fwd_win = [[0] * P for _ in range(hv)]
    bwd_win = [[0] * P for _ in range(hv)]

    for h in range(hv):
        for p in range(1, P):
            prev_s = ((p - 1) * nt) // P
            prev_e = (p * nt) // P
            if allow_trunc and prev_e > prev_s:
                acc = [0.0] * k_dim
                for step in range(1, prev_e - prev_s + 1):
                    c = prev_e - step
                    row = gk_last[c][h]
                    gmax = -1e30
                    for kk in range(k_dim):
                        acc[kk] += row[kk]
                        if acc[kk] > gmax:
                            gmax = acc[kk]
                    if gmax <= tau_log2:
                        fwd_win[h][p] = step
                        break

        for p in range(P - 2, -1, -1):
            next_s = ((p + 1) * nt) // P
            next_e = ((p + 2) * nt) // P
            if allow_trunc and next_e > next_s:
                acc = [0.0] * k_dim
                for step in range(1, next_e - next_s + 1):
                    c = next_s + step - 1
                    row = gk_last[c][h]
                    gmax = -1e30
                    for kk in range(k_dim):
                        acc[kk] += row[kk]
                        if acc[kk] > gmax:
                            gmax = acc[kk]
                    if gmax <= tau_log2:
                        bwd_win[h][p] = step
                        break

    return fwd_win, bwd_win


def compute_transition_matrices_reference(
    k: list[list[list[float]]],
    w: list[list[list[float]]],
    gk_last: list[list[list[float]]],
    P: int,
    *,
    chunk_size: int = CHUNK_SIZE,
) -> tuple[list[list[list[list[float]]]], list[list[list[list[float]]]]]:
    """Pure-Python reference for GDN-2 partition transition matrices M_fwd and M_bwd.

    Inputs (zero torch dependency):
      - ``k``: ``[T][H][K]`` (supports GVA with ``HV % H == 0``)
      - ``w``: ``[T][HV][K]``
      - ``gk_last``: ``[NT][HV][K]`` (log2 per-channel chunk-end decay)
      - ``P``: number of partitions (``1 <= P <= NT``)

    Independently computes forward ``M_fwd[hv][p] = T_{c_e-1,fwd} ... T_{c_s,fwd}``
    and backward ``M_bwd[hv][p] = T_{c_s,bwd} ... T_{c_e-1,bwd}`` from raw chunk
    recurrences where ``T_c_fwd = Diag(2^{gk_last[c]}) - K_c^T @ W_c`` and
    ``T_c_bwd = Diag(2^{gk_last[c]}) - W_c^T @ K_c = T_c_fwd^T``.

    Returns ``(m_fwd, m_bwd)``, each shaped ``[HV][P][K][K]``.
    """
    t_len = len(k)
    if t_len == 0 or len(w) != t_len:
        raise ValueError(f"k and w must be non-empty with equal T, got {t_len} vs {len(w)}")
    h_dim = len(k[0])
    hv_dim = len(w[0])
    k_dim = len(k[0][0])
    if hv_dim < h_dim or (hv_dim % h_dim) != 0:
        raise ValueError(f"HV ({hv_dim}) must be a multiple of H ({h_dim})")
    nt = (t_len + chunk_size - 1) // chunk_size
    if len(gk_last) != nt:
        raise ValueError(f"gk_last length ({len(gk_last)}) must equal NT ({nt})")
    if P < 1 or P > nt:
        raise ValueError(f"P must be in [1, {nt}], got {P}")

    group = hv_dim // h_dim

    def _eye(n: int) -> list[list[float]]:
        return [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]

    def _matmul(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
        m = len(a)
        inner = len(a[0])
        n = len(b[0])
        out = [[0.0] * n for _ in range(m)]
        for i in range(m):
            ai = a[i]
            oi = out[i]
            for r in range(inner):
                air = ai[r]
                if air != 0.0:
                    br = b[r]
                    for j in range(n):
                        oi[j] += air * br[j]
        return out

    m_fwd: list[list[list[list[float]]]] = []
    m_bwd: list[list[list[list[float]]]] = []

    for hv in range(hv_dim):
        kh = hv // group
        head_fwd: list[list[list[float]]] = []
        head_bwd: list[list[list[float]]] = []
        for p in range(P):
            c_start = (p * nt) // P
            c_end = ((p + 1) * nt) // P

            mf = _eye(k_dim)
            for c in range(c_start, c_end):
                t0 = c * chunk_size
                t1 = min(t_len, t0 + chunk_size)
                t_fwd = [[0.0] * k_dim for _ in range(k_dim)]
                g_row = gk_last[c][hv]
                for i in range(k_dim):
                    t_fwd[i][i] = math.pow(2.0, g_row[i])
                for t in range(t0, t1):
                    kt = k[t][kh]
                    wt = w[t][hv]
                    for i in range(k_dim):
                        ki = kt[i]
                        if ki != 0.0:
                            row_i = t_fwd[i]
                            for j in range(k_dim):
                                row_i[j] -= ki * wt[j]
                mf = _matmul(t_fwd, mf)
            head_fwd.append(mf)

            mb = _eye(k_dim)
            for c in range(c_end - 1, c_start - 1, -1):
                t0 = c * chunk_size
                t1 = min(t_len, t0 + chunk_size)
                t_bwd = [[0.0] * k_dim for _ in range(k_dim)]
                g_row = gk_last[c][hv]
                for i in range(k_dim):
                    t_bwd[i][i] = math.pow(2.0, g_row[i])
                for t in range(t0, t1):
                    kt = k[t][kh]
                    wt = w[t][hv]
                    for i in range(k_dim):
                        wi = wt[i]
                        if wi != 0.0:
                            row_i = t_bwd[i]
                            for j in range(k_dim):
                                row_i[j] -= wi * kt[j]
                mb = _matmul(t_bwd, mb)
            head_bwd.append(mb)

        m_fwd.append(head_fwd)
        m_bwd.append(head_bwd)

    return m_fwd, m_bwd
