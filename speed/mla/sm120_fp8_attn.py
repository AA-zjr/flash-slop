"""SM120a TMA FP8 MLA Landmark Attention CUDA wrapper and fail-closed dispatch.

Controls (registered in ``speed/runtime/bootstrap.py``):
  - ``MLA_SM120_FP8_ATTN``: ``"0"`` | ``"fwd"`` | ``"all"`` | ``"auto"`` (default ``"0"`` during M1)
  - ``MLA_SM120_FP8_ACCUM``: ``"f16_safe"`` | ``"f32"`` (default ``"f16_safe"``)
  - ``MLA_REQUIRE_SM120_FP8_ATTN``: ``"0"`` | ``"1"`` (fail-closed enforcement)
  - ``MLA_SM120_ATTN_BUILD_DIR``: optional persistent build cache directory
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

from speed.gdn2.cuda_build import CudaExtensionLoader

VALID_ATTN_SCOPES: tuple[str, ...] = ("0", "fwd", "all", "auto")
VALID_ACCUM_MODES: tuple[str, ...] = ("f16_safe", "f32")

QKV_CAP_F16_SAFE: float = 28.0
QKV_CAP_F32: float = 448.0


@dataclass(frozen=True)
class MlaSm120Fp8AttnEnvConfig:
    scope: str
    accum: str
    require: bool

    @property
    def fwd_enabled(self) -> bool:
        return self.scope in ("fwd", "all")

    @property
    def bwd_enabled(self) -> bool:
        return self.scope == "all"

    @property
    def use_f32_mma(self) -> bool:
        return self.accum == "f32"

    @property
    def qkv_max_val(self) -> float:
        return QKV_CAP_F32 if self.use_f32_mma else QKV_CAP_F16_SAFE


def parse_mla_sm120_fp8_attn_env() -> MlaSm120Fp8AttnEnvConfig:
    """Parse canonical MLA SM120 FP8 attention environment controls (fail-closed)."""
    scope = os.environ.get("MLA_SM120_FP8_ATTN", "0").strip().lower()
    if scope not in VALID_ATTN_SCOPES:
        raise ValueError(
            f"Invalid MLA_SM120_FP8_ATTN={scope!r}; expected one of {VALID_ATTN_SCOPES}"
        )
    accum = os.environ.get("MLA_SM120_FP8_ACCUM", "f16_safe").strip().lower()
    if accum not in VALID_ACCUM_MODES:
        raise ValueError(
            f"Invalid MLA_SM120_FP8_ACCUM={accum!r}; expected one of {VALID_ACCUM_MODES}"
        )
    req_raw = os.environ.get("MLA_REQUIRE_SM120_FP8_ATTN", "0").strip()
    if req_raw not in ("0", "1"):
        raise ValueError(
            f"Invalid MLA_REQUIRE_SM120_FP8_ATTN={req_raw!r}; expected '0' or '1'"
        )
    require = req_raw == "1"
    if require and scope == "0":
        raise RuntimeError(
            "MLA_REQUIRE_SM120_FP8_ATTN=1 conflicts with MLA_SM120_FP8_ATTN=0"
        )
    # Until M1+M2 Gate 2 passes, 'auto' stays conservatively disabled (0) unless explicitly opted in.
    eff_scope = "0" if scope == "auto" else scope
    return MlaSm120Fp8AttnEnvConfig(scope=eff_scope, accum=accum, require=require)


_MLA_SM120_FP8_ATTN_STATS: dict[str, Any] = {
    "fwd_hits": 0,
    "fwd_f16_safe_hits": 0,
    "fwd_f32_hits": 0,
    "fwd_remote_hits": 0,
    "bwd_dq_hits": 0,
    "bwd_dkdv_hits": 0,
    "bwd_f16_safe_hits": 0,
    "bwd_f32_hits": 0,
    "bwd_remote_hits": 0,
    "bwd_fused_do_fp8_hits": 0,
    "mola_fwd_hits": 0,
    "mola_bwd_dq_hits": 0,
    "mola_bwd_dkdv_hits": 0,
    "fallback_hits": 0,
    "last_fallback_reason": None,
}


def get_mla_sm120_fp8_attn_stats(reset: bool = False) -> dict[str, Any]:
    """Return runtime hit/fallback telemetry for the SM120 FP8 MLA Landmark attention path."""
    out = dict(_MLA_SM120_FP8_ATTN_STATS)
    if reset:
        for k in list(_MLA_SM120_FP8_ATTN_STATS):
            _MLA_SM120_FP8_ATTN_STATS[k] = None if k == "last_fallback_reason" else 0
    return out


def record_mla_sm120_fp8_attn_fallback(reason: str, *, require: bool = False) -> None:
    _MLA_SM120_FP8_ATTN_STATS["fallback_hits"] += 1
    _MLA_SM120_FP8_ATTN_STATS["last_fallback_reason"] = reason
    if require:
        raise RuntimeError(
            f"MLA_REQUIRE_SM120_FP8_ATTN=1 but SM120 FP8 Landmark attention was bypassed: {reason}"
        )


_LOADER = CudaExtensionLoader(
    label="SM120a TMA FP8 MLA Landmark Attention",
    ext_prefix="mla_landmark_sm120",
    src_subdir="mla_landmark_sm120",
    sources=(
        "mla_landmark_sm120.cpp",
        "pack_fp8.cu",
        "fwd_fp8.cu",
        "bwd_dq_fp8.cu",
        "bwd_dkdv_fp8.cu",
        "umolt_pack_qknorm.cu",
        "mola_depth_merge.cu",
    ),
    build_dir_env="MLA_SM120_ATTN_BUILD_DIR",
    min_sm=90,
    min_sm_label="SM120a TMA FP8 MLA Landmark Attention",
)

_CACHED_EXT: Any = None


def load_mla_sm120_ext(
    *,
    force_rebuild: bool = False,
    ptxas_verbose: bool = False,
    build_verbose: bool = False,
) -> Any:
    """Compile (once per arch) and load the SM120a FP8 MLA Landmark CUDA extension."""
    global _CACHED_EXT
    if _CACHED_EXT is not None and not force_rebuild and not ptxas_verbose and not build_verbose:
        return _CACHED_EXT
    ext = _LOADER.load(
        force_rebuild=force_rebuild,
        ptxas_verbose=ptxas_verbose,
        build_verbose=build_verbose,
    )
    _CACHED_EXT = ext
    return ext


def get_mla_sm120_lib_path() -> str | None:
    """Return the loaded shared library path (.so) for cuobjdump inspection."""
    return _LOADER.lib_path


def can_use_mla_sm120_fp8_fwd(
    q_bshd: Any,
    kv_bshd: Any,
    qkv_latent: Any,
    *,
    has_remote: bool,
    prefix_k: Any | None = None,
    prefix_v: Any | None = None,
    routes: Any | None = None,
    cfg: MlaSm120Fp8AttnEnvConfig | None = None,
) -> tuple[bool, str]:
    """Capability check (no exact-shape hardcodes) for SM120a TMA FP8 Landmark forward."""
    import torch

    env_cfg = parse_mla_sm120_fp8_attn_env() if cfg is None else cfg
    if not env_cfg.fwd_enabled:
        return False, "disabled_by_env"
    if not (isinstance(q_bshd, torch.Tensor) and q_bshd.is_cuda):
        return False, "non_cuda"
    cc = torch.cuda.get_device_capability(q_bshd.device)
    if cc < (12, 0):
        return False, f"unsupported_cc:{cc[0]}.{cc[1]}(requires>=12.0)"
    if q_bshd.dtype != torch.bfloat16 or kv_bshd.dtype != torch.bfloat16 or qkv_latent.dtype != torch.bfloat16:
        return False, f"unsupported_dtype:q={q_bshd.dtype},kv={kv_bshd.dtype},a={qkv_latent.dtype}"
    if not (q_bshd.is_contiguous() and kv_bshd.is_contiguous() and qkv_latent.is_contiguous()):
        return False, "non_contiguous"
    if q_bshd.ndim != 4 or kv_bshd.ndim != 4 or qkv_latent.ndim != 2:
        return False, "invalid_ndim"
    B, T, H, D = q_bshd.shape
    if D != 64 or kv_bshd.shape != (B, T, H, 112) or T <= 0 or (T % 64) != 0:
        return False, f"unsupported_shape:q={tuple(q_bshd.shape)},kv={tuple(kv_bshd.shape)}"
    if has_remote:
        if prefix_k is None or prefix_v is None or routes is None:
            return False, "missing_remote_tensors"
        if prefix_k.dtype != torch.bfloat16 or prefix_v.dtype != torch.bfloat16:
            return False, "unsupported_prefix_dtype"
        if not (prefix_k.is_contiguous() and prefix_v.is_contiguous() and routes.is_contiguous()):
            return False, "non_contiguous_remote"
        NP = int(prefix_k.size(2))
        if NP <= 0 or (NP % 64) != 0 or routes.dtype != torch.int32:
            return False, f"unsupported_remote_shape:NP={NP},routes_dtype={routes.dtype}"
    return True, "ok"


def run_mla_landmark_fwd_sm120_fp8(
    q_bshd: Any,
    kv_bshd: Any,
    qkv_latent: Any,
    prefix_k: Any | None,
    prefix_v: Any | None,
    routes: Any | None,
    *,
    active_mask: Any | None = None,
    R: int,
    L_phys: int,
    scale: float,
    has_remote: bool,
    use_f32_mma: bool | None = None,
    cfg: MlaSm120Fp8AttnEnvConfig | None = None,
) -> tuple[Any, Any, dict[str, Any]]:
    """Run SM120a fused pack_qkv_fp8 + optional pack_prefix_fp8 + TMA FP8 Landmark forward."""
    env_cfg = parse_mla_sm120_fp8_attn_env() if cfg is None else cfg
    f32_mode = env_cfg.use_f32_mma if use_f32_mma is None else bool(use_f32_mma)
    max_val = QKV_CAP_F32 if f32_mode else QKV_CAP_F16_SAFE
    ext = load_mla_sm120_ext()

    q_fp8, k_fp8, vt_fp8, scale_q, scale_k, scale_v = ext.pack_qkv_fp8(
        q_bshd, kv_bshd, qkv_latent, int(R), int(L_phys), float(max_val)
    )
    pk_fp8 = pv_t_fp8 = scale_pk = scale_pv = None
    if has_remote:
        pk_fp8, pv_t_fp8, scale_pk, scale_pv = ext.pack_prefix_fp8(
            prefix_k, prefix_v, active_mask, float(max_val)
        )

    out_bshd, lse_buf = ext.landmark_fwd_fp8_sm120(
        q_bshd,
        kv_bshd,
        qkv_latent,
        q_fp8,
        k_fp8,
        vt_fp8,
        scale_q,
        scale_k,
        scale_v,
        pk_fp8,
        pv_t_fp8,
        scale_pk,
        scale_pv,
        routes if has_remote else None,
        int(R),
        int(L_phys),
        float(scale),
        bool(f32_mode),
    )

    _MLA_SM120_FP8_ATTN_STATS["fwd_hits"] += 1
    if f32_mode:
        _MLA_SM120_FP8_ATTN_STATS["fwd_f32_hits"] += 1
    else:
        _MLA_SM120_FP8_ATTN_STATS["fwd_f16_safe_hits"] += 1
    if has_remote:
        _MLA_SM120_FP8_ATTN_STATS["fwd_remote_hits"] += 1

    packed = {
        "q_fp8": q_fp8,
        "k_fp8": k_fp8,
        "vt_fp8": vt_fp8,
        "scale_q": scale_q,
        "scale_k": scale_k,
        "scale_v": scale_v,
        "pk_fp8": pk_fp8,
        "pv_t_fp8": pv_t_fp8,
        "scale_pk": scale_pk,
        "scale_pv": scale_pv,
    }
    return out_bshd, lse_buf, packed


def can_use_mla_sm120_fp8_bwd(
    q_bshd: Any,
    kv_bshd: Any,
    qkv_latent: Any,
    do_bhtd: Any,
    lse_buf: Any,
    delta_buf: Any,
    *,
    has_remote: bool,
    prefix_k: Any | None = None,
    prefix_v: Any | None = None,
    routes: Any | None = None,
    cfg: MlaSm120Fp8AttnEnvConfig | None = None,
) -> tuple[bool, str]:
    """Capability check (no exact-shape hardcodes) for SM120a TMA FP8 Landmark backward."""
    import torch

    env_cfg = parse_mla_sm120_fp8_attn_env() if cfg is None else cfg
    if not env_cfg.bwd_enabled:
        return False, "bwd_disabled_by_env"
    ok_fwd, reason_fwd = can_use_mla_sm120_fp8_fwd(
        q_bshd,
        kv_bshd,
        qkv_latent,
        has_remote=has_remote,
        prefix_k=prefix_k,
        prefix_v=prefix_v,
        routes=routes,
        cfg=MlaSm120Fp8AttnEnvConfig(scope="fwd", accum=env_cfg.accum, require=env_cfg.require),
    )
    if not ok_fwd:
        return False, reason_fwd
    B, T, H, D = q_bshd.shape
    if not (
        isinstance(do_bhtd, torch.Tensor)
        and do_bhtd.is_cuda
        and do_bhtd.is_contiguous()
        and do_bhtd.dtype == torch.bfloat16
        and tuple(do_bhtd.shape) == (B, H, T, D)
    ):
        return False, "unsupported_do_bhtd"
    if not (
        isinstance(lse_buf, torch.Tensor)
        and lse_buf.is_cuda
        and lse_buf.is_contiguous()
        and lse_buf.dtype == torch.float32
        and tuple(lse_buf.shape) == (B * H, T)
    ):
        return False, "unsupported_lse_buf"
    if not (
        isinstance(delta_buf, torch.Tensor)
        and delta_buf.is_cuda
        and delta_buf.is_contiguous()
        and delta_buf.dtype == torch.float32
        and tuple(delta_buf.shape) == (B * H, T)
    ):
        return False, "unsupported_delta_buf"
    return True, "ok"


def run_mla_landmark_bwd_sm120_fp8(
    q_bshd: Any,
    kv_bshd: Any,
    qkv_latent: Any,
    do_bhtd: Any,
    lse_buf: Any,
    delta_bf16: Any,
    prefix_k: Any | None,
    prefix_v: Any | None,
    routes: Any | None,
    *,
    out_bshd: Any | None = None,
    active_mask: Any | None = None,
    do_fp8: Any | None = None,
    scale_do: Any | None = None,
    delta_fp8: Any | None = None,
    R: int,
    L_phys: int,
    scale: float,
    has_remote: bool,
    use_f32_mma: bool | None = None,
    cfg: MlaSm120Fp8AttnEnvConfig | None = None,
) -> tuple[Any, Any, Any]:
    """Run SM120a TMA FP8 Landmark backward (pack_bwd + bwd_dq + bwd_dkdv)."""
    env_cfg = parse_mla_sm120_fp8_attn_env() if cfg is None else cfg
    f32_mode = env_cfg.use_f32_mma if use_f32_mma is None else bool(use_f32_mma)
    max_val = QKV_CAP_F32 if f32_mode else QKV_CAP_F16_SAFE
    ext = load_mla_sm120_ext()

    used_prefused_do = do_fp8 is not None and scale_do is not None
    (
        q_fp8,
        q_t_fp8,
        k_fp8,
        k_t_fp8,
        v_fp8,
        do_fp8_buf,
        do_t_fp8,
        scale_q,
        scale_k,
        scale_v,
        scale_do_buf,
        delta_fp8_buf,
    ) = ext.pack_bwd_qkv_do_fp8(
        q_bshd,
        kv_bshd,
        qkv_latent,
        do_bhtd,
        out_bshd,
        do_fp8 if used_prefused_do else None,
        scale_do if used_prefused_do else None,
        delta_fp8 if used_prefused_do else None,
        int(R),
        int(L_phys),
        float(max_val),
    )

    pk_fp8 = pk_t_fp8 = pv_fp8 = scale_pk = scale_pv = None
    if has_remote:
        pk_fp8, pk_t_fp8, pv_fp8, scale_pk, scale_pv = ext.pack_prefix_bwd_fp8(
            prefix_k, prefix_v, active_mask, float(max_val)
        )

    dq_bshd = ext.landmark_bwd_dq_fp8_sm120(
        q_bshd,
        kv_bshd,
        qkv_latent,
        do_bhtd,
        q_fp8,
        k_fp8,
        k_t_fp8,
        v_fp8,
        do_fp8_buf,
        scale_q,
        scale_k,
        scale_v,
        scale_do_buf,
        pk_fp8,
        pk_t_fp8,
        pv_fp8,
        scale_pk,
        scale_pv,
        routes if has_remote else None,
        lse_buf,
        delta_bf16,
        delta_fp8_buf,
        int(R),
        int(L_phys),
        float(scale),
        bool(f32_mode),
    )
    # Release remote prefix FP8 transient buffers immediately before dkdv!
    del pk_fp8, pk_t_fp8, pv_fp8, scale_pk, scale_pv, k_t_fp8

    dkv_bshd, dkr_partial = ext.landmark_bwd_dkdv_fp8_sm120(
        q_bshd,
        kv_bshd,
        qkv_latent,
        do_bhtd,
        q_fp8,
        q_t_fp8,
        k_fp8,
        v_fp8,
        do_fp8_buf,
        do_t_fp8,
        scale_q,
        scale_k,
        scale_v,
        scale_do_buf,
        lse_buf,
        delta_bf16,
        delta_fp8_buf,
        int(R),
        int(L_phys),
        float(scale),
        bool(f32_mode),
    )

    _MLA_SM120_FP8_ATTN_STATS["bwd_dq_hits"] += 1
    _MLA_SM120_FP8_ATTN_STATS["bwd_dkdv_hits"] += 1
    if f32_mode:
        _MLA_SM120_FP8_ATTN_STATS["bwd_f32_hits"] += 1
    else:
        _MLA_SM120_FP8_ATTN_STATS["bwd_f16_safe_hits"] += 1
    if has_remote:
        _MLA_SM120_FP8_ATTN_STATS["bwd_remote_hits"] += 1
    if used_prefused_do:
        _MLA_SM120_FP8_ATTN_STATS["bwd_fused_do_fp8_hits"] += 1

    return dq_bshd, dkv_bshd, dkr_partial


def can_use_mola_sm120_fp8_fwd(
    q_bshd: Any,
    k_bshd: Any,
    v_bshd: Any,
    *,
    has_remote: bool,
    prefix_k: Any | None = None,
    prefix_v: Any | None = None,
    routes: Any | None = None,
    cfg: MlaSm120Fp8AttnEnvConfig | None = None,
) -> tuple[bool, str]:
    """Capability check (no exact-shape hardcodes) for SM120a TMA FP8 MoLA forward."""
    import torch

    env_cfg = parse_mla_sm120_fp8_attn_env() if cfg is None else cfg
    if not env_cfg.fwd_enabled:
        return False, "disabled_by_env"
    if not (
        isinstance(q_bshd, torch.Tensor)
        and isinstance(k_bshd, torch.Tensor)
        and isinstance(v_bshd, torch.Tensor)
        and q_bshd.is_cuda
        and k_bshd.is_cuda
        and v_bshd.is_cuda
    ):
        return False, "non_cuda"
    cc = torch.cuda.get_device_capability(q_bshd.device)
    if cc < (12, 0):
        return False, f"unsupported_cc:{cc[0]}.{cc[1]}(requires>=12.0)"
    if (
        q_bshd.dtype != torch.bfloat16
        or k_bshd.dtype != torch.bfloat16
        or v_bshd.dtype != torch.bfloat16
    ):
        return False, f"unsupported_dtype:q={q_bshd.dtype},k={k_bshd.dtype},v={v_bshd.dtype}"
    if not (q_bshd.is_contiguous() and k_bshd.is_contiguous() and v_bshd.is_contiguous()):
        return False, "non_contiguous"
    if q_bshd.ndim != 4 or k_bshd.ndim != 4 or v_bshd.ndim != 4:
        return False, "invalid_ndim"
    B, T, H, D = q_bshd.shape
    if D != 64 or k_bshd.shape != (B, T, H, 64) or v_bshd.shape != (B, T, H, 64) or T <= 0 or (T % 64) != 0:
        return False, f"unsupported_shape:q={tuple(q_bshd.shape)},k={tuple(k_bshd.shape)},v={tuple(v_bshd.shape)}"
    if has_remote:
        if prefix_k is None or prefix_v is None or routes is None:
            return False, "missing_remote_tensors"
        if prefix_k.dtype != torch.bfloat16 or prefix_v.dtype != torch.bfloat16:
            return False, "unsupported_prefix_dtype"
        if not (prefix_k.is_contiguous() and prefix_v.is_contiguous() and routes.is_contiguous()):
            return False, "non_contiguous_remote"
        if prefix_k.ndim != 4 or prefix_v.ndim != 4 or prefix_k.shape != prefix_v.shape:
            return False, "invalid_prefix_shape"
        NP = int(prefix_k.size(2))
        if (
            int(prefix_k.size(0)) != B
            or int(prefix_k.size(1)) != H
            or int(prefix_k.size(3)) != 64
            or NP <= 0
            or (NP % 64) != 0
            or routes.dtype != torch.int32
            or routes.ndim != 4
            or tuple(routes.shape[:3]) != (B, H, T // 64)
            or int(routes.size(3)) <= 0
        ):
            return False, f"unsupported_remote_shape:pk={tuple(prefix_k.shape)},routes={tuple(routes.shape)}"
    return True, "ok"


def run_mola_landmark_fwd_sm120_fp8(
    q_bshd: Any,
    k_bshd: Any,
    v_bshd: Any,
    prefix_k: Any | None,
    prefix_v: Any | None,
    routes: Any | None,
    *,
    active_mask: Any | None = None,
    scale: float,
    has_remote: bool,
    strict_causal: bool,
    use_f32_mma: bool | None = None,
    cfg: MlaSm120Fp8AttnEnvConfig | None = None,
) -> tuple[Any, Any]:
    """Run SM120a fused pack_mola_qkv_fp8 + optional pack_prefix_fp8 + TMA FP8 MoLA forward.

    Returns ``(out_bshd [B, T, H, 64], lse_log2 [B, H, T])``.
    """
    env_cfg = parse_mla_sm120_fp8_attn_env() if cfg is None else cfg
    f32_mode = env_cfg.use_f32_mma if use_f32_mma is None else bool(use_f32_mma)
    max_val = QKV_CAP_F32 if f32_mode else QKV_CAP_F16_SAFE
    ext = load_mla_sm120_ext()

    q_fp8, k_fp8, vt_fp8, scale_q, scale_k, scale_v = ext.pack_mola_qkv_fp8(
        q_bshd, k_bshd, v_bshd, float(max_val)
    )
    pk_fp8 = pv_t_fp8 = scale_pk = scale_pv = None
    if has_remote:
        pk_fp8, pv_t_fp8, scale_pk, scale_pv = ext.pack_prefix_fp8(
            prefix_k, prefix_v, active_mask, float(max_val)
        )

    out_bshd, lse_buf_2d = ext.mola_landmark_fwd_fp8_sm120(
        q_bshd,
        k_bshd,
        v_bshd,
        q_fp8,
        k_fp8,
        vt_fp8,
        scale_q,
        scale_k,
        scale_v,
        pk_fp8,
        pv_t_fp8,
        scale_pk,
        scale_pv,
        routes if has_remote else None,
        float(scale),
        bool(strict_causal),
        bool(f32_mode),
    )

    B, T, H, _ = q_bshd.shape
    lse_log2 = lse_buf_2d.view(B, H, T)

    _MLA_SM120_FP8_ATTN_STATS["fwd_hits"] += 1
    _MLA_SM120_FP8_ATTN_STATS["mola_fwd_hits"] += 1
    if f32_mode:
        _MLA_SM120_FP8_ATTN_STATS["fwd_f32_hits"] += 1
    else:
        _MLA_SM120_FP8_ATTN_STATS["fwd_f16_safe_hits"] += 1
    if has_remote:
        _MLA_SM120_FP8_ATTN_STATS["fwd_remote_hits"] += 1
    return out_bshd, lse_log2


def can_use_mola_sm120_fp8_bwd(
    q_bshd: Any,
    k_bshd: Any,
    v_bshd: Any,
    do_bshd: Any,
    out_bshd: Any,
    lse_log2: Any,
    *,
    has_remote: bool,
    prefix_k: Any | None = None,
    prefix_v: Any | None = None,
    routes: Any | None = None,
    cfg: MlaSm120Fp8AttnEnvConfig | None = None,
) -> tuple[bool, str]:
    """Capability check (no exact-shape hardcodes) for SM120a TMA FP8 MoLA backward."""
    import torch

    env_cfg = parse_mla_sm120_fp8_attn_env() if cfg is None else cfg
    if not env_cfg.bwd_enabled:
        return False, "bwd_disabled_by_env"
    ok_fwd, reason_fwd = can_use_mola_sm120_fp8_fwd(
        q_bshd,
        k_bshd,
        v_bshd,
        has_remote=has_remote,
        prefix_k=prefix_k,
        prefix_v=prefix_v,
        routes=routes,
        cfg=MlaSm120Fp8AttnEnvConfig(scope="fwd", accum=env_cfg.accum, require=env_cfg.require),
    )
    if not ok_fwd:
        return False, reason_fwd
    B, T, H, D = q_bshd.shape
    for nm, tens in (("do_bshd", do_bshd), ("out_bshd", out_bshd)):
        if not (
            isinstance(tens, torch.Tensor)
            and tens.is_cuda
            and tens.is_contiguous()
            and tens.dtype == torch.bfloat16
            and tuple(tens.shape) == (B, T, H, D)
        ):
            return False, f"unsupported_{nm}"
    if not (
        isinstance(lse_log2, torch.Tensor)
        and lse_log2.is_cuda
        and lse_log2.is_contiguous()
        and lse_log2.dtype == torch.float32
        and tuple(lse_log2.shape) in ((B, H, T), (B * H, T))
    ):
        return False, "unsupported_lse_log2"
    return True, "ok"


def run_mola_landmark_bwd_sm120_fp8(
    q_bshd: Any,
    k_bshd: Any,
    v_bshd: Any,
    do_bshd: Any,
    out_bshd: Any,
    lse_log2: Any,
    prefix_k: Any | None,
    prefix_v: Any | None,
    routes: Any | None,
    *,
    active_mask: Any | None = None,
    do_fp8_in: Any | None = None,
    scale_do_in: Any | None = None,
    delta_bf16_in: Any | None = None,
    delta_fp8_in: Any | None = None,
    return_delta: bool = False,
    scale: float,
    has_remote: bool,
    strict_causal: bool,
    use_f32_mma: bool | None = None,
    cfg: MlaSm120Fp8AttnEnvConfig | None = None,
) -> tuple[Any, ...]:
    """Run SM120a TMA FP8 MoLA backward (fused pack_bwd + optional prefused dO_fp8/delta + dq + dkdv)."""
    env_cfg = parse_mla_sm120_fp8_attn_env() if cfg is None else cfg
    f32_mode = env_cfg.use_f32_mma if use_f32_mma is None else bool(use_f32_mma)
    max_val = QKV_CAP_F32 if f32_mode else QKV_CAP_F16_SAFE
    ext = load_mla_sm120_ext()

    B, T, H, _ = q_bshd.shape
    lse_2d = lse_log2.reshape(B * H, T).contiguous()

    used_prefused_do = (
        do_fp8_in is not None
        and scale_do_in is not None
        and delta_bf16_in is not None
        and delta_fp8_in is not None
    )

    (
        q_fp8,
        q_t_fp8,
        k_fp8,
        k_t_fp8,
        v_fp8,
        do_fp8,
        do_t_fp8,
        scale_q,
        scale_k,
        scale_v,
        scale_do,
        delta_bf16,
        delta_fp8,
    ) = ext.pack_bwd_mola_qkv_do_fp8(
        q_bshd,
        k_bshd,
        v_bshd,
        do_bshd,
        out_bshd,
        float(max_val),
        do_fp8_in if used_prefused_do else None,
        scale_do_in if used_prefused_do else None,
        delta_bf16_in if used_prefused_do else None,
        delta_fp8_in if used_prefused_do else None,
    )

    pk_fp8 = pk_t_fp8 = pv_fp8 = scale_pk = scale_pv = None
    if has_remote:
        pk_fp8, pk_t_fp8, pv_fp8, scale_pk, scale_pv = ext.pack_prefix_bwd_fp8(
            prefix_k, prefix_v, active_mask, float(max_val)
        )

    dq_bshd = ext.mola_landmark_bwd_dq_fp8_sm120(
        q_bshd,
        k_bshd,
        v_bshd,
        do_bshd,
        q_fp8,
        k_fp8,
        k_t_fp8,
        v_fp8,
        do_fp8,
        scale_q,
        scale_k,
        scale_v,
        scale_do,
        pk_fp8,
        pk_t_fp8,
        pv_fp8,
        scale_pk,
        scale_pv,
        routes if has_remote else None,
        lse_2d,
        delta_bf16,
        delta_fp8,
        float(scale),
        bool(strict_causal),
        bool(f32_mode),
    )
    # Release remote prefix FP8 & K_T transient buffers immediately before dkdv!
    del pk_fp8, pk_t_fp8, pv_fp8, scale_pk, scale_pv, k_t_fp8

    dk_bshd, dv_bshd = ext.mola_landmark_bwd_dkdv_fp8_sm120(
        q_bshd,
        k_bshd,
        v_bshd,
        do_bshd,
        q_fp8,
        q_t_fp8,
        k_fp8,
        v_fp8,
        do_fp8,
        do_t_fp8,
        scale_q,
        scale_k,
        scale_v,
        scale_do,
        lse_2d,
        delta_bf16,
        delta_fp8,
        float(scale),
        bool(strict_causal),
        bool(f32_mode),
    )

    _MLA_SM120_FP8_ATTN_STATS["bwd_dq_hits"] += 1
    _MLA_SM120_FP8_ATTN_STATS["bwd_dkdv_hits"] += 1
    _MLA_SM120_FP8_ATTN_STATS["mola_bwd_dq_hits"] += 1
    _MLA_SM120_FP8_ATTN_STATS["mola_bwd_dkdv_hits"] += 1
    if f32_mode:
        _MLA_SM120_FP8_ATTN_STATS["bwd_f32_hits"] += 1
    else:
        _MLA_SM120_FP8_ATTN_STATS["bwd_f16_safe_hits"] += 1
    if has_remote:
        _MLA_SM120_FP8_ATTN_STATS["bwd_remote_hits"] += 1
    if used_prefused_do:
        _MLA_SM120_FP8_ATTN_STATS["bwd_fused_do_fp8_hits"] += 1

    if return_delta:
        return dq_bshd, dk_bshd, dv_bshd, delta_bf16
    return dq_bshd, dk_bshd, dv_bshd


def parse_mola_cuda_glue_env() -> tuple[str, bool]:
    """Parse canonical MOLA_CUDA_GLUE / MOLA_REQUIRE_CUDA_GLUE controls (fail-closed)."""
    mode = os.environ.get("MOLA_CUDA_GLUE", "auto").strip().lower()
    if mode not in ("auto", "1", "0"):
        raise ValueError(f"Invalid MOLA_CUDA_GLUE={mode!r}; expected auto|1|0")
    req_raw = os.environ.get("MOLA_REQUIRE_CUDA_GLUE", "0").strip()
    if req_raw not in ("0", "1"):
        raise ValueError(f"Invalid MOLA_REQUIRE_CUDA_GLUE={req_raw!r}; expected '0' or '1'")
    req = req_raw == "1"
    if req and mode == "0":
        raise RuntimeError("MOLA_REQUIRE_CUDA_GLUE=1 conflicts with MOLA_CUDA_GLUE=0")
    return mode, req


def can_use_mola_cuda_glue_device(device: Any) -> tuple[bool, str]:
    """Return whether CUDA MoLA glue kernels (min_sm=90) are enabled on ``device``."""
    import torch

    mode, _ = parse_mola_cuda_glue_env()
    if mode == "0":
        return False, "disabled_by_env"
    if device is None or getattr(device, "type", None) != "cuda":
        return False, "non_cuda"
    cc = torch.cuda.get_device_capability(device)
    if cc < (9, 0):
        return False, f"unsupported_cc:{cc[0]}.{cc[1]}(requires>=9.0)"
    return True, "ok"
