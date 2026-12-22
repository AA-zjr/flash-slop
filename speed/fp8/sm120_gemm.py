"""Slim SM120a FP8-FP16acc + Interleaved FP32-Promotion GEMM wrapper (Route C1 V3).

Supports 4 zero-spill per-tensor E4M3 TN GEMM templates:
  - tile 0 (96x128_4w_tma):        BM=96,  BN=128, BK=64,  STAGES=3, 4w (2x2), 2 CTAs/SM, TMA SWIZZLE_64B
  - tile 1 (128x128_bk128_s3_tma): BM=128, BN=128, BK=128, STAGES=3, 8w (4x2), 96 KiB SMEM, TMA SWIZZLE_128B
  - tile 2 (128x128_bk128_s2_tma): BM=128, BN=128, BK=128, STAGES=2, 8w (4x2), 64 KiB SMEM, TMA SWIZZLE_128B
  - tile 3 (96x128_4w_cpasync):    BM=96,  BN=128, BK=64,  STAGES=3, 4w (2x2), precomputed-ptr cp.async

Modes:
  - mode 0 (f32_ctrl): control baseline (.f32 MMA)
  - mode 1 (p2_k64):   .f16 MMA + interleaved FP32 promotion every K=64  (strict cap 30.0, margin>=4)
  - mode 2 (p4_k128):  .f16 MMA + interleaved FP32 promotion every K=128 (strict cap 22.0, margin>=5)
  - mode 3 (p8_k256):  .f16 MMA + interleaved FP32 promotion every K=256 (strict cap 15.0, margin>=5)
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Any

from speed.gdn2.cuda_build import CudaExtensionLoader

MODE_F32_CTRL: int = 0
MODE_P2_K64: int = 1
MODE_P4_K128: int = 2
MODE_P8_K256: int = 3

MODE_NAMES: dict[int, str] = {
    MODE_F32_CTRL: "f32_ctrl",
    MODE_P2_K64: "p2_k64",
    MODE_P4_K128: "p4_k128",
    MODE_P8_K256: "p8_k256",
}

MODE_TO_KPROMO: dict[int, int] = {
    MODE_P2_K64: 64,
    MODE_P4_K128: 128,
    MODE_P8_K256: 256,
}

# Minimum TE DelayedScaling margin so (448 / 2^margin) <= strict_no_overflow_cap(k_promo):
#   p2_k64  (cap 30.0): 448 / 2^4 = 28.0 <= 30.0 -> margin >= 4
#   p4_k128 (cap 22.0): 448 / 2^5 = 14.0 <= 22.0 -> margin >= 5
#   p8_k256 (cap 15.0): 448 / 2^5 = 14.0 <= 15.0 -> margin >= 5
MODE_MIN_TE_MARGIN: dict[int, int] = {
    MODE_F32_CTRL: 0,
    MODE_P2_K64: 4,
    MODE_P4_K128: 5,
    MODE_P8_K256: 5,
}

TILE_96x128_4W_TMA: int = 0
TILE_128x128_BK128_S3_TMA: int = 1
TILE_128x128_BK128_S2_TMA: int = 2
TILE_96x128_4W_CPASYNC: int = 3

TILE_NAMES: dict[int, str] = {
    TILE_96x128_4W_TMA: "96x128_4w_s3_tma",
    TILE_128x128_BK128_S3_TMA: "128x128_bk128_s3_tma",
    TILE_128x128_BK128_S2_TMA: "128x128_bk128_s2_tma",
    TILE_96x128_4W_CPASYNC: "96x128_4w_s3_cpasync",
}

VALID_SM120_FP8_GEMM_SCOPES: tuple[str, ...] = ("0", "fprop", "fprop_dgrad", "all")

FP16_MAX_FINITE: float = 65504.0
E4M3_MAX_FINITE: float = 448.0


def _build_e4m3fn_positive_grid() -> tuple[float, ...]:
    vals: list[float] = []
    for e in range(16):
        for m in range(8):
            if e == 0 and m == 0:
                continue
            if e == 15 and m == 7:
                continue
            v = (m / 8.0) * (2.0 ** -6) if e == 0 else (1.0 + m / 8.0) * (2.0 ** (e - 7))
            vals.append(v)
    vals.sort()
    return tuple(vals)


_E4M3FN_POS_GRID: tuple[float, ...] = _build_e4m3fn_positive_grid()


def strict_no_overflow_cap(k_promo: int, *, safety_factor: float = 1.0) -> float:
    """Return largest representable E4M3FN magnitude M with k_promo * M^2 <= 65504 / safety_factor."""
    if int(k_promo) <= 0:
        raise ValueError(f"k_promo must be > 0, got {k_promo}")
    if float(safety_factor) <= 0.0:
        raise ValueError(f"safety_factor must be > 0, got {safety_factor}")
    raw = min(E4M3_MAX_FINITE, math.sqrt(FP16_MAX_FINITE / (float(k_promo) * float(safety_factor))))
    best = _E4M3FN_POS_GRID[0]
    for v in _E4M3FN_POS_GRID:
        if v <= raw + 1e-12:
            best = v
        else:
            break
    return best


def _resolve_mode(mode: int | str) -> int:
    if isinstance(mode, str):
        key = mode.strip().lower()
        if key.isdigit():
            mid = int(key)
            if mid in MODE_NAMES:
                return mid
        for mid, name in MODE_NAMES.items():
            if key == name:
                return mid
        raise ValueError(f"Unknown mode={mode!r}; expected one of {tuple(MODE_NAMES.values())}")
    mid = int(mode)
    if mid not in MODE_NAMES:
        raise ValueError(f"Unknown mode={mode!r}; expected one of {tuple(MODE_NAMES.keys())}")
    return mid


def _resolve_tile(tile: int | str) -> int:
    if isinstance(tile, str):
        key = tile.strip().lower()
        if key.isdigit():
            tid = int(key)
            if tid in TILE_NAMES:
                return tid
        for tid, name in TILE_NAMES.items():
            if key == name:
                return tid
        raise ValueError(f"Unknown tile={tile!r}; expected one of {tuple(TILE_NAMES.values())}")
    tid = int(tile)
    if tid not in TILE_NAMES:
        raise ValueError(f"Unknown tile={tile!r}; expected one of {tuple(TILE_NAMES.keys())}")
    return tid


def required_fp8_margin_for_mode(mode: int | str) -> int:
    """Return minimum TE DelayedScaling margin guaranteeing overflow-free FP16 accumulation."""
    mid = _resolve_mode(mode)
    return int(MODE_MIN_TE_MARGIN[mid])


@dataclass(frozen=True)
class Sm120Fp8GemmEnvConfig:
    scope: str
    mode: int
    mode_name: str
    tile_pref: str
    require: bool
    split_k_enabled: bool = True
    fprop_mode: int | None = None
    dgrad_mode: int | None = None
    wgrad_mode: int | None = None

    @property
    def enabled(self) -> bool:
        return self.scope != "0"

    @property
    def allowed_layouts(self) -> tuple[str, ...]:
        if self.scope == "fprop":
            return ("TN",)
        if self.scope == "fprop_dgrad":
            return ("TN", "NN")
        if self.scope == "all":
            return ("TN", "NN", "NT")
        return ()

    def mode_for_layout(self, layout: str) -> int:
        key = str(layout).strip().upper()
        if key == "TN":
            return self.mode if self.fprop_mode is None else int(self.fprop_mode)
        if key == "NN":
            return self.mode if self.dgrad_mode is None else int(self.dgrad_mode)
        if key == "NT":
            return self.mode if self.wgrad_mode is None else int(self.wgrad_mode)
        return self.mode


def _parse_optional_layout_mode_env(env_key: str, default_mode: int) -> int:
    raw = os.environ.get(env_key, "auto").strip().lower()
    if raw in ("", "auto"):
        return int(default_mode)
    return _resolve_mode(raw)


def parse_sm120_fp8_gemm_env() -> Sm120Fp8GemmEnvConfig:
    """Parse canonical SM120 FP8 GEMM environment controls (fail-closed on invalid values)."""
    scope = os.environ.get("SM120_FP8_GEMM", "0").strip().lower()
    if scope not in VALID_SM120_FP8_GEMM_SCOPES:
        raise ValueError(
            f"Invalid SM120_FP8_GEMM={scope!r}; expected one of {VALID_SM120_FP8_GEMM_SCOPES}"
        )
    mode_raw = os.environ.get("SM120_FP8_GEMM_MODE", "p8_k256").strip().lower()
    mode = _resolve_mode(mode_raw)
    fprop_mode = _parse_optional_layout_mode_env("SM120_FP8_FPROP_MODE", mode)
    dgrad_mode = _parse_optional_layout_mode_env("SM120_FP8_DGRAD_MODE", mode)
    wgrad_mode = _parse_optional_layout_mode_env("SM120_FP8_WGRAD_MODE", mode)
    tile_pref = os.environ.get("SM120_FP8_GEMM_TILE", "auto").strip().lower()
    if tile_pref != "auto":
        _resolve_tile(tile_pref)
    req_raw = os.environ.get("SM120_REQUIRE_FP8_GEMM", "0").strip()
    if req_raw not in ("0", "1"):
        raise ValueError(
            f"Invalid SM120_REQUIRE_FP8_GEMM={req_raw!r}; expected '0' or '1'"
        )
    splitk_raw = os.environ.get("SM120_FP8_SPLIT_K", "1").strip()
    if splitk_raw not in ("0", "1"):
        raise ValueError(
            f"Invalid SM120_FP8_SPLIT_K={splitk_raw!r}; expected '0' or '1'"
        )
    return Sm120Fp8GemmEnvConfig(
        scope=scope,
        mode=mode,
        mode_name=MODE_NAMES[mode],
        tile_pref=tile_pref,
        require=(req_raw == "1"),
        split_k_enabled=(splitk_raw == "1"),
        fprop_mode=fprop_mode,
        dgrad_mode=dgrad_mode,
        wgrad_mode=wgrad_mode,
    )


@dataclass(frozen=True)
class Sm120Fp8MlpEpilogueEnvConfig:
    enabled: bool
    require: bool
    mode: int
    mode_name: str
    tile_pref: str
    fprop_mode: int | None = None
    dgrad_mode: int | None = None

    def mode_for_layout(self, layout: str) -> int:
        key = str(layout).strip().upper()
        if key == "TN":
            return self.mode if self.fprop_mode is None else int(self.fprop_mode)
        if key == "NN":
            return self.mode if self.dgrad_mode is None else int(self.dgrad_mode)
        return self.mode


def parse_sm120_fp8_mlp_epilogue_env() -> Sm120Fp8MlpEpilogueEnvConfig:
    """Parse canonical SM120 fused MLP epilogue env controls (fail-closed)."""
    en_raw = os.environ.get("SM120_FP8_MLP_EPILOGUE", "0").strip()
    if en_raw not in ("0", "1"):
        raise ValueError(
            f"Invalid SM120_FP8_MLP_EPILOGUE={en_raw!r}; expected '0' or '1'"
        )
    req_raw = os.environ.get("SM120_REQUIRE_FP8_MLP_EPILOGUE", "0").strip()
    if req_raw not in ("0", "1"):
        raise ValueError(
            f"Invalid SM120_REQUIRE_FP8_MLP_EPILOGUE={req_raw!r}; expected '0' or '1'"
        )
    if req_raw == "1" and en_raw != "1":
        raise RuntimeError(
            "SM120_REQUIRE_FP8_MLP_EPILOGUE=1 conflicts with SM120_FP8_MLP_EPILOGUE=0"
        )
    gemm_cfg = parse_sm120_fp8_gemm_env()
    return Sm120Fp8MlpEpilogueEnvConfig(
        enabled=(en_raw == "1"),
        require=(req_raw == "1"),
        mode=gemm_cfg.mode,
        mode_name=gemm_cfg.mode_name,
        tile_pref=gemm_cfg.tile_pref,
        fprop_mode=gemm_cfg.mode_for_layout("TN"),
        dgrad_mode=gemm_cfg.mode_for_layout("NN"),
    )


@dataclass(frozen=True)
class Sm120Fp8CeEnvConfig:
    enabled: bool
    require: bool
    mode: int
    mode_name: str
    tile_pref: str
    dgrad_mode: int | None = None
    wgrad_mode: int | None = None

    def mode_for_layout(self, layout: str) -> int:
        key = str(layout).strip().upper()
        if key == "NN":
            return self.mode if self.dgrad_mode is None else int(self.dgrad_mode)
        if key == "NT":
            return self.mode if self.wgrad_mode is None else int(self.wgrad_mode)
        return self.mode


def parse_sm120_fp8_ce_env() -> Sm120Fp8CeEnvConfig:
    """Parse canonical SM120 E5M2xE4M3 CE backward env controls (fail-closed)."""
    en_raw = os.environ.get("SM120_FP8_CE", "0").strip()
    if en_raw not in ("0", "1"):
        raise ValueError(f"Invalid SM120_FP8_CE={en_raw!r}; expected '0' or '1'")
    req_raw = os.environ.get("SM120_REQUIRE_FP8_CE", "0").strip()
    if req_raw not in ("0", "1"):
        raise ValueError(f"Invalid SM120_REQUIRE_FP8_CE={req_raw!r}; expected '0' or '1'")
    if req_raw == "1" and en_raw != "1":
        raise RuntimeError("SM120_REQUIRE_FP8_CE=1 conflicts with SM120_FP8_CE=0")
    gemm_cfg = parse_sm120_fp8_gemm_env()
    return Sm120Fp8CeEnvConfig(
        enabled=(en_raw == "1"),
        require=(req_raw == "1"),
        mode=gemm_cfg.mode,
        mode_name=gemm_cfg.mode_name,
        tile_pref=gemm_cfg.tile_pref,
        dgrad_mode=gemm_cfg.mode_for_layout("NN"),
        wgrad_mode=gemm_cfg.mode_for_layout("NT"),
    )


@dataclass(frozen=True)
class Sm120Fp8CeFwdEnvConfig:
    enabled: bool
    require: bool
    mode: int
    mode_name: str
    tile_pref: str


def parse_sm120_fp8_ce_fwd_env() -> Sm120Fp8CeFwdEnvConfig:
    """Parse canonical SM120 E4M3xE4M3 CE forward (LM Head) env controls (fail-closed)."""
    en_raw = os.environ.get("SM120_FP8_CE_FWD", "0").strip()
    if en_raw not in ("0", "1"):
        raise ValueError(f"Invalid SM120_FP8_CE_FWD={en_raw!r}; expected '0' or '1'")
    req_raw = os.environ.get("SM120_REQUIRE_FP8_CE_FWD", "0").strip()
    if req_raw not in ("0", "1"):
        raise ValueError(f"Invalid SM120_REQUIRE_FP8_CE_FWD={req_raw!r}; expected '0' or '1'")
    if req_raw == "1" and en_raw != "1":
        raise RuntimeError("SM120_REQUIRE_FP8_CE_FWD=1 conflicts with SM120_FP8_CE_FWD=0")
    mode_raw = os.environ.get("SM120_FP8_CE_FWD_MODE", "f32_ctrl").strip().lower()
    mode = _resolve_mode(mode_raw)
    gemm_cfg = parse_sm120_fp8_gemm_env()
    return Sm120Fp8CeFwdEnvConfig(
        enabled=(en_raw == "1"),
        require=(req_raw == "1"),
        mode=mode,
        mode_name=MODE_NAMES[mode],
        tile_pref=gemm_cfg.tile_pref,
    )


def select_sm120_fp8_tile(M: int, N: int, K: int, *, tile_pref: str = "auto") -> int:
    """Select the empirically optimal SM120 TMA tile for (M, N, K) without hardcoded shapes."""
    pref = str(tile_pref).strip().lower()
    if pref != "auto":
        return _resolve_tile(pref)
    # 128x128x128 s2 TMA cuts K-loop barriers in half and hits 631.7T norm when K is deep
    # (>= 4096, 128-aligned) and CTA grid is large enough (>= 1024 CTAs) to hide wave tail.
    # Otherwise 96x128x64 s3 4w TMA (2 CTAs/SM) wins wave balance and supports K % 64 == 0.
    if (K % 128) == 0 and K >= 4096:
        ctas_128 = ((M + 127) // 128) * ((N + 127) // 128)
        if ctas_128 >= 1024:
            return TILE_128x128_BK128_S2_TMA
    return TILE_96x128_4W_TMA


def select_sm120_fp8_split_k(
    M: int,
    N: int,
    K: int,
    *,
    tile_id: int,
    sm_count: int,
    max_workspace_bytes: int = 32 * 1024 * 1024,
) -> int:
    """Select power-of-2 Split-K in {1, 2, 4, 8} to saturate SMs on small-M/N, huge-K Wgrads."""
    if tile_id == TILE_96x128_4W_CPASYNC:
        return 1
    bm = 128 if tile_id in (TILE_128x128_BK128_S3_TMA, TILE_128x128_BK128_S2_TMA) else 96
    bk = 128 if tile_id in (TILE_128x128_BK128_S3_TMA, TILE_128x128_BK128_S2_TMA) else 64
    num_ctas = ((M + bm - 1) // bm) * ((N + 127) // 128)
    if num_ctas >= sm_count:
        return 1
    total_k_tiles = K // bk
    if total_k_tiles < 16:
        return 1
    want = math.ceil(sm_count / max(1, num_ctas))
    best = 1
    for cand in (2, 4, 8):
        if (total_k_tiles // cand) < 8:
            break
        if cand * M * N * 4 > max_workspace_bytes:
            break
        best = cand
        if cand >= want:
            break
    return best


# Lightweight runtime precision override controlled by DynamicFP8PrecisionController.
# Kept as an in-memory dict so mode transitions are instant (no env mutation race) and
# margin-settling guarantees fail-closed FP32 accumulation during margin 0 -> 5 transitions.
_SM120_FP8_RUNTIME_PRECISION: dict[str, Any] = {
    "active": False,
    "level": 0,
    "layout_modes": {},
    "margin_settling": False,
    "isolated_quantizer_ids": frozenset(),
    "isolated_layouts": frozenset(("NN", "NT")),
}


def set_sm120_fp8_runtime_precision(
    *,
    active: bool = True,
    level: int = 0,
    fprop_mode: int | str | None = None,
    dgrad_mode: int | str | None = None,
    wgrad_mode: int | str | None = None,
    margin_settling: bool = False,
    isolated_quantizer_ids: Any = None,
    isolated_layouts: tuple[str, ...] = ("NN", "NT"),
) -> None:
    """Install in-memory runtime precision overrides for SM120 FP8 GEMM dispatchers."""
    layout_modes: dict[str, int] = {}
    if fprop_mode is not None:
        layout_modes["TN"] = _resolve_mode(fprop_mode)
    if dgrad_mode is not None:
        layout_modes["NN"] = _resolve_mode(dgrad_mode)
    if wgrad_mode is not None:
        layout_modes["NT"] = _resolve_mode(wgrad_mode)
    iso_qids = (
        frozenset(int(q) for q in isolated_quantizer_ids)
        if isolated_quantizer_ids
        else frozenset()
    )
    iso_layouts = frozenset(str(l).strip().upper() for l in isolated_layouts)
    _SM120_FP8_RUNTIME_PRECISION["active"] = bool(active)
    _SM120_FP8_RUNTIME_PRECISION["level"] = int(level)
    _SM120_FP8_RUNTIME_PRECISION["layout_modes"] = layout_modes
    _SM120_FP8_RUNTIME_PRECISION["margin_settling"] = bool(margin_settling)
    _SM120_FP8_RUNTIME_PRECISION["isolated_quantizer_ids"] = iso_qids
    _SM120_FP8_RUNTIME_PRECISION["isolated_layouts"] = iso_layouts


def reset_sm120_fp8_runtime_precision() -> None:
    """Clear all runtime precision overrides and layer isolations."""
    _SM120_FP8_RUNTIME_PRECISION["active"] = False
    _SM120_FP8_RUNTIME_PRECISION["level"] = 0
    _SM120_FP8_RUNTIME_PRECISION["layout_modes"] = {}
    _SM120_FP8_RUNTIME_PRECISION["margin_settling"] = False
    _SM120_FP8_RUNTIME_PRECISION["isolated_quantizer_ids"] = frozenset()
    _SM120_FP8_RUNTIME_PRECISION["isolated_layouts"] = frozenset(("NN", "NT"))


def is_sm120_fp8_margin_settling() -> bool:
    """Return True while TE DelayedScaling margin is settling back from 0 -> target."""
    return bool(_SM120_FP8_RUNTIME_PRECISION["margin_settling"])


def get_sm120_fp8_runtime_precision() -> dict[str, Any]:
    """Return a snapshot of active SM120 FP8 runtime precision overrides."""
    lm = _SM120_FP8_RUNTIME_PRECISION["layout_modes"]
    return {
        "active": bool(_SM120_FP8_RUNTIME_PRECISION["active"]),
        "level": int(_SM120_FP8_RUNTIME_PRECISION["level"]),
        "layout_modes": {k: MODE_NAMES[v] for k, v in lm.items()},
        "margin_settling": bool(_SM120_FP8_RUNTIME_PRECISION["margin_settling"]),
        "isolated_quantizer_count": len(_SM120_FP8_RUNTIME_PRECISION["isolated_quantizer_ids"]),
    }


def resolve_sm120_fp8_effective_mode(
    layout: str,
    *,
    base_mode: int,
    quantizer_ids: tuple[int, ...] = (),
) -> tuple[int, str]:
    """Resolve effective SM120 GEMM mode for a layout with fail-closed precision priority.

    Priority (strictly safest / highest-precision wins):
      1. ``margin_settling=True`` -> unconditionally ``MODE_F32_CTRL`` (prevents FP16 overflow
         while TE DelayedScaling scales settle from margin=0 back to margin>=4/5).
      2. Active per-layer quantizer isolation on backward layouts -> ``MODE_F32_CTRL``.
      3. Active global dynamic level override for ``layout`` -> ``min(override_mode, base_mode)``
         (recovery never downgrades a user-configured higher-precision base mode).
      4. ``base_mode`` (from env config).
    """
    state = _SM120_FP8_RUNTIME_PRECISION
    if state["margin_settling"]:
        return MODE_F32_CTRL, "margin_settling"

    key = str(layout).strip().upper()
    eff = int(base_mode)
    src = "base"

    if state["active"]:
        ov = state["layout_modes"].get(key)
        if ov is not None and int(ov) < eff:
            eff = int(ov)
            src = "override"

    iso_qids = state["isolated_quantizer_ids"]
    if iso_qids and quantizer_ids and key in state["isolated_layouts"]:
        for qid in quantizer_ids:
            if qid in iso_qids:
                if eff != MODE_F32_CTRL:
                    return MODE_F32_CTRL, "layer_isolated"
                return MODE_F32_CTRL, (src if src != "base" else "layer_isolated")

    return eff, src


# Lightweight runtime counters for fail-closed telemetry (per fail-closed-contract Rule 3).
_SM120_FP8_GEMM_STATS: dict[str, Any] = {
    "fast_path_hits": 0,
    "tn_hits": 0,
    "nn_hits": 0,
    "nt_hits": 0,
    "splitk_hits": 0,
    "e5m2_hits": 0,
    "mlp_fc1_silu_hits": 0,
    "mlp_fc2_dsilu_hits": 0,
    "ce_fwd_hits": 0,
    "ce_dgrad_hits": 0,
    "ce_wgrad_hits": 0,
    "f32_recovery_hits": 0,
    "layer_isolated_f32_hits": 0,
    "bypass_hits": 0,
    "fallback_hits": 0,
    "last_fallback_reason": None,
    "bypass_reasons": {},
    "tile_hits": {},
    "mode_hits": {},
}


def record_sm120_fp8_gemm_hit(
    layout: str,
    tile_id: int,
    *,
    split_k: int = 1,
    e5m2: bool = False,
    tag: str | None = None,
    mode: int | None = None,
    recovery_src: str = "base",
) -> None:
    _SM120_FP8_GEMM_STATS["fast_path_hits"] += 1
    key = f"{layout.lower()}_hits"
    if key in _SM120_FP8_GEMM_STATS:
        _SM120_FP8_GEMM_STATS[key] += 1
    if int(split_k) > 1:
        _SM120_FP8_GEMM_STATS["splitk_hits"] += 1
    if e5m2:
        _SM120_FP8_GEMM_STATS["e5m2_hits"] += 1
    if tag is not None and tag in _SM120_FP8_GEMM_STATS:
        _SM120_FP8_GEMM_STATS[tag] += 1
    if mode is not None:
        mname = MODE_NAMES.get(int(mode), str(mode))
        mh = _SM120_FP8_GEMM_STATS["mode_hits"]
        mh[mname] = int(mh.get(mname, 0)) + 1
        if int(mode) == MODE_F32_CTRL:
            if recovery_src == "layer_isolated":
                _SM120_FP8_GEMM_STATS["layer_isolated_f32_hits"] += 1
            elif recovery_src in ("override", "margin_settling"):
                _SM120_FP8_GEMM_STATS["f32_recovery_hits"] += 1
    tname = TILE_NAMES.get(tile_id, str(tile_id))
    th = _SM120_FP8_GEMM_STATS["tile_hits"]
    th[tname] = int(th.get(tname, 0)) + 1


def record_sm120_fp8_gemm_bypass(reason: str) -> None:
    _SM120_FP8_GEMM_STATS["bypass_hits"] += 1
    br = _SM120_FP8_GEMM_STATS["bypass_reasons"]
    br[reason] = int(br.get(reason, 0)) + 1


def record_sm120_fp8_gemm_fallback(reason: str) -> None:
    _SM120_FP8_GEMM_STATS["fallback_hits"] += 1
    _SM120_FP8_GEMM_STATS["last_fallback_reason"] = reason


def reset_sm120_fp8_gemm_stats() -> None:
    _SM120_FP8_GEMM_STATS["fast_path_hits"] = 0
    _SM120_FP8_GEMM_STATS["tn_hits"] = 0
    _SM120_FP8_GEMM_STATS["nn_hits"] = 0
    _SM120_FP8_GEMM_STATS["nt_hits"] = 0
    _SM120_FP8_GEMM_STATS["splitk_hits"] = 0
    _SM120_FP8_GEMM_STATS["e5m2_hits"] = 0
    _SM120_FP8_GEMM_STATS["mlp_fc1_silu_hits"] = 0
    _SM120_FP8_GEMM_STATS["mlp_fc2_dsilu_hits"] = 0
    _SM120_FP8_GEMM_STATS["ce_fwd_hits"] = 0
    _SM120_FP8_GEMM_STATS["ce_dgrad_hits"] = 0
    _SM120_FP8_GEMM_STATS["ce_wgrad_hits"] = 0
    _SM120_FP8_GEMM_STATS["f32_recovery_hits"] = 0
    _SM120_FP8_GEMM_STATS["layer_isolated_f32_hits"] = 0
    _SM120_FP8_GEMM_STATS["bypass_hits"] = 0
    _SM120_FP8_GEMM_STATS["fallback_hits"] = 0
    _SM120_FP8_GEMM_STATS["last_fallback_reason"] = None
    _SM120_FP8_GEMM_STATS["bypass_reasons"] = {}
    _SM120_FP8_GEMM_STATS["tile_hits"] = {}
    _SM120_FP8_GEMM_STATS["mode_hits"] = {}


def get_sm120_fp8_gemm_stats(reset: bool = False) -> dict[str, Any]:
    """Return runtime hit/bypass/fallback telemetry for the SM120 FP8 GEMM fast path."""
    out = {
        "fast_path_hits": int(_SM120_FP8_GEMM_STATS["fast_path_hits"]),
        "tn_hits": int(_SM120_FP8_GEMM_STATS["tn_hits"]),
        "nn_hits": int(_SM120_FP8_GEMM_STATS["nn_hits"]),
        "nt_hits": int(_SM120_FP8_GEMM_STATS["nt_hits"]),
        "splitk_hits": int(_SM120_FP8_GEMM_STATS["splitk_hits"]),
        "e5m2_hits": int(_SM120_FP8_GEMM_STATS["e5m2_hits"]),
        "mlp_fc1_silu_hits": int(_SM120_FP8_GEMM_STATS["mlp_fc1_silu_hits"]),
        "mlp_fc2_dsilu_hits": int(_SM120_FP8_GEMM_STATS["mlp_fc2_dsilu_hits"]),
        "ce_fwd_hits": int(_SM120_FP8_GEMM_STATS["ce_fwd_hits"]),
        "ce_dgrad_hits": int(_SM120_FP8_GEMM_STATS["ce_dgrad_hits"]),
        "ce_wgrad_hits": int(_SM120_FP8_GEMM_STATS["ce_wgrad_hits"]),
        "f32_recovery_hits": int(_SM120_FP8_GEMM_STATS["f32_recovery_hits"]),
        "layer_isolated_f32_hits": int(_SM120_FP8_GEMM_STATS["layer_isolated_f32_hits"]),
        "bypass_hits": int(_SM120_FP8_GEMM_STATS["bypass_hits"]),
        "fallback_hits": int(_SM120_FP8_GEMM_STATS["fallback_hits"]),
        "last_fallback_reason": _SM120_FP8_GEMM_STATS["last_fallback_reason"],
        "bypass_reasons": dict(_SM120_FP8_GEMM_STATS["bypass_reasons"]),
        "tile_hits": dict(_SM120_FP8_GEMM_STATS["tile_hits"]),
        "mode_hits": dict(_SM120_FP8_GEMM_STATS["mode_hits"]),
    }
    if reset:
        reset_sm120_fp8_gemm_stats()
    return out


_LOADER = CudaExtensionLoader(
    label="SM120 FP8-FP16acc TMA Promotion GEMM",
    ext_prefix="fp8_sm120_gemm",
    src_subdir="fp8_sm120_gemm",
    sources=("fp8_sm120_gemm.cpp", "fp8_sm120_gemm.cu", "fp8_sm120_mlp_epilogue.cu"),
    required_headers=("fp8_sm120_gemm_common.cuh",),
    build_dir_env="FP8_SM120_GEMM_BUILD_DIR",
    min_sm=89,
    min_sm_label="SM120 FP8 TMA Promotion GEMM",
)

_CACHED_EXT: Any = None


def load_fp8_sm120_ext(
    *,
    force_rebuild: bool = False,
    ptxas_verbose: bool = False,
    build_verbose: bool = False,
) -> Any:
    """Compile (once per arch) and load the SM120 FP8 promotion GEMM CUDA extension."""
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


def get_fp8_sm120_lib_path() -> str | None:
    """Return the loaded shared library path (.so) for cuobjdump inspection."""
    return _LOADER.lib_path


def quantize_e4m3_per_tensor(
    x: Any,
    *,
    max_val: float = 22.0,
    eps: float = 1e-12,
) -> tuple[Any, float]:
    """Quantize a 2D tensor into float8_e4m3fn capped at ``[-max_val, +max_val]``."""
    import torch

    if not (0.0 < float(max_val) <= E4M3_MAX_FINITE):
        raise ValueError(f"max_val must be in (0, 448], got {max_val}")
    xf = x.float()
    amax = float(xf.abs().amax().item())
    scale_inv = max(amax, float(eps)) / float(max_val)
    scale = 1.0 / scale_inv
    xq = (xf * scale).clamp(-float(max_val), float(max_val)).to(torch.float8_e4m3fn).contiguous()
    return xq, scale_inv


def fp8_sm120_gemm_tn(
    a: Any,
    b: Any,
    *,
    scale_ab: float = 1.0,
    out: Any | None = None,
    mode: int | str = MODE_P8_K256,
    tile: int | str = TILE_96x128_4W_TMA,
    out_dtype: Any | None = None,
    accumulate: bool = False,
    split_k: int = 1,
    a_e5m2: bool = False,
    b_e5m2: bool = False,
) -> Any:
    """Compute ``C = scale_ab * (A @ B.T)`` (or ``+=``) using SM120a TMA FP8 promo GEMM."""
    import torch

    mid = _resolve_mode(mode)
    tid = _resolve_tile(tile)
    if out is not None:
        if out.dtype not in (torch.bfloat16, torch.float32):
            raise ValueError(f"out.dtype must be bfloat16 or float32, got {out.dtype}")
        out_bf16 = out.dtype == torch.bfloat16
    else:
        dt = torch.bfloat16 if out_dtype is None else out_dtype
        if dt not in (torch.bfloat16, torch.float32):
            raise ValueError(f"out_dtype must be bfloat16 or float32, got {dt}")
        out_bf16 = dt == torch.bfloat16
    ext = load_fp8_sm120_ext()
    return ext.fp8_gemm_tn_sm120(
        a,
        b,
        float(scale_ab),
        out,
        mid,
        tid,
        bool(out_bf16),
        bool(accumulate),
        int(split_k),
        bool(a_e5m2),
        bool(b_e5m2),
    )


def fp8_sm120_gemm_tn_devscale(
    a: Any,
    b: Any,
    scale_a_inv: Any,
    scale_b_inv: Any,
    *,
    out: Any | None = None,
    mode: int | str = MODE_P8_K256,
    tile: int | str = TILE_96x128_4W_TMA,
    out_dtype: Any | None = None,
    accumulate: bool = False,
    split_k: int = 1,
    a_e5m2: bool = False,
    b_e5m2: bool = False,
) -> Any:
    """Zero-sync ``C = (*scale_a_inv * *scale_b_inv) * (A @ B.T)`` reading 1-elem FP32 GPU scales."""
    import torch

    mid = _resolve_mode(mode)
    tid = _resolve_tile(tile)
    if out is not None:
        if out.dtype not in (torch.bfloat16, torch.float32):
            raise ValueError(f"out.dtype must be bfloat16 or float32, got {out.dtype}")
        out_bf16 = out.dtype == torch.bfloat16
    else:
        dt = torch.bfloat16 if out_dtype is None else out_dtype
        if dt not in (torch.bfloat16, torch.float32):
            raise ValueError(f"out_dtype must be bfloat16 or float32, got {dt}")
        out_bf16 = dt == torch.bfloat16
    ext = load_fp8_sm120_ext()
    return ext.fp8_gemm_tn_sm120_devscale(
        a,
        b,
        scale_a_inv,
        scale_b_inv,
        out,
        mid,
        tid,
        bool(out_bf16),
        bool(accumulate),
        int(split_k),
        bool(a_e5m2),
        bool(b_e5m2),
    )


def fp8_sm120_mlp_fc1_silu_quant(
    a: Any,
    b: Any,
    scale_a_inv: Any,
    scale_b_inv: Any,
    fc2_in_scale: Any,
    fc2_in_amax: Any,
    *,
    act_e4m3_out: Any,
    fc1_e4m3_out: Any | None = None,
    fc1_scale_out: Any | None = None,
    mode: int | str = MODE_P8_K256,
    tile: int | str = TILE_96x128_4W_TMA,
    save_fc1_comp: bool = True,
) -> None:
    """Fused SM120 FC1 FP8 GEMM + block-128 compression + SiLU + amax + E4M3 quant."""
    mid = _resolve_mode(mode)
    tid = _resolve_tile(tile)
    ext = load_fp8_sm120_ext()
    ext.fp8_gemm_fc1_silu_quant_sm120(
        a,
        b,
        scale_a_inv,
        scale_b_inv,
        fc2_in_scale,
        fc2_in_amax,
        act_e4m3_out,
        fc1_e4m3_out if save_fc1_comp else None,
        fc1_scale_out if save_fc1_comp else None,
        mid,
        tid,
        bool(save_fc1_comp),
    )


def fp8_sm120_mlp_fc2_dgrad_dsilu_quant(
    a: Any,
    b: Any,
    scale_a_inv: Any,
    scale_b_inv: Any,
    fc1_e4m3_in: Any,
    fc1_scale_in: Any,
    *,
    fc2_in_scale: Any | None = None,
    fc1_go_scale: Any | None = None,
    fc1_go_amax: Any | None = None,
    act_col_out: Any | None = None,
    dfc1_row_out: Any | None = None,
    dfc1_col_out: Any | None = None,
    mode: int | str = MODE_P8_K256,
    tile: int | str = TILE_96x128_4W_TMA,
    a_e5m2: bool = False,
    dfc1_is_e5m2: bool = False,
) -> None:
    """Fused SM120 FC2 dgrad FP8 GEMM + block-128 fc1 dequant + dSiLU + act_col + dfc1 row/col."""
    mid = _resolve_mode(mode)
    tid = _resolve_tile(tile)
    ext = load_fp8_sm120_ext()
    ext.fp8_gemm_fc2_dgrad_dsilu_quant_sm120(
        a,
        b,
        scale_a_inv,
        scale_b_inv,
        fc1_e4m3_in,
        fc1_scale_in,
        fc2_in_scale,
        fc1_go_scale,
        fc1_go_amax,
        act_col_out,
        dfc1_row_out,
        dfc1_col_out,
        mid,
        tid,
        bool(a_e5m2),
        bool(dfc1_is_e5m2),
    )


__all__ = [
    "E4M3_MAX_FINITE",
    "FP16_MAX_FINITE",
    "MODE_F32_CTRL",
    "MODE_MIN_TE_MARGIN",
    "MODE_NAMES",
    "MODE_P2_K64",
    "MODE_P4_K128",
    "MODE_P8_K256",
    "MODE_TO_KPROMO",
    "Sm120Fp8CeEnvConfig",
    "Sm120Fp8GemmEnvConfig",
    "Sm120Fp8MlpEpilogueEnvConfig",
    "TILE_128x128_BK128_S2_TMA",
    "TILE_128x128_BK128_S3_TMA",
    "TILE_96x128_4W_CPASYNC",
    "TILE_96x128_4W_TMA",
    "TILE_NAMES",
    "VALID_SM120_FP8_GEMM_SCOPES",
    "fp8_sm120_gemm_tn",
    "fp8_sm120_gemm_tn_devscale",
    "fp8_sm120_mlp_fc1_silu_quant",
    "fp8_sm120_mlp_fc2_dgrad_dsilu_quant",
    "get_fp8_sm120_lib_path",
    "get_sm120_fp8_gemm_stats",
    "get_sm120_fp8_runtime_precision",
    "is_sm120_fp8_margin_settling",
    "load_fp8_sm120_ext",
    "parse_sm120_fp8_ce_env",
    "parse_sm120_fp8_ce_fwd_env",
    "parse_sm120_fp8_gemm_env",
    "parse_sm120_fp8_mlp_epilogue_env",
    "quantize_e4m3_per_tensor",
    "record_sm120_fp8_gemm_bypass",
    "record_sm120_fp8_gemm_fallback",
    "record_sm120_fp8_gemm_hit",
    "required_fp8_margin_for_mode",
    "reset_sm120_fp8_gemm_stats",
    "reset_sm120_fp8_runtime_precision",
    "resolve_sm120_fp8_effective_mode",
    "select_sm120_fp8_split_k",
    "select_sm120_fp8_tile",
    "set_sm120_fp8_runtime_precision",
    "strict_no_overflow_cap",
]
