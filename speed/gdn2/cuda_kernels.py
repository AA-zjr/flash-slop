"""Pure CUDA GDN-2 kernels (conv-norm bwd, RMSNorm-gate bwd, conv+lowrank+intra+WY fwd,
gate+WY recompute, fused fwd_h+o+RMSNorm, and CP-fused backward).

Provides single-registry fail-closed env validation, arch-specialized JIT build/load,
capability checks, hit/fallback counters, and resource inspection helpers.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
import subprocess
from typing import Any, NamedTuple, Optional, Tuple

from .cuda_build import CudaExtensionLoader, arch_nvcc_flags
from .cuobjdump import (
    _format_raw_cuobjdump_excerpt,
    inspect_cuda_kernel_resources,
    parse_cuobjdump_res_usage,
    run_cuobjdump_res_usage,
)

_VALID_MODES = frozenset({"auto", "0", "1"})
_VALID_BOOLS = frozenset({"0", "1"})

_GDN2_CUDA_STATS: dict[str, Any] = {
    "conv_bwd_bf16_hits": 0,
    "conv_bwd_e5m2_hits": 0,
    "conv_bwd_fallback_hits": 0,
    "rmsnorm_gate_bwd_hits": 0,
    "rmsnorm_gate_bwd_fallback_hits": 0,
    "conv_lowrank_intra_wy_orig_hits": 0,
    "conv_lowrank_intra_wy_retain_hits": 0,
    "conv_lowrank_intra_wy_fallback_hits": 0,
    "recompute_gate_wy_hits": 0,
    "recompute_gate_wy_fallback_hits": 0,
    "fwd_h_o_rmsnorm_bf16_hits": 0,
    "fwd_h_o_rmsnorm_fp8_hits": 0,
    "fwd_h_o_rmsnorm_cp_hits": 0,
    "fwd_h_o_rmsnorm_fallback_hits": 0,
    "bwd_cp_fused_hits": 0,
    "bwd_cp_fused_fallback_hits": 0,
    "last_fallback_reason": None,
}

_CUDA_SOURCES: tuple[str, ...] = (
    "gdn2_cuda.cpp",
    "gdn2_conv_norm_bwd.cu",
    "gdn2_rmsnorm_gate_bwd.cu",
    "gdn2_conv_lowrank_intra_wy.cu",
    "gdn2_recompute_gate_wy.cu",
    "gdn2_fwd_h_o_rmsnorm.cu",
    "gdn2_bwd_cp_fused.cu",
)

_EXT_LOADER = CudaExtensionLoader(
    label="gdn2_cuda",
    ext_prefix="gdn2_cuda",
    src_subdir="gdn2_cuda",
    sources=_CUDA_SOURCES,
    required_headers=("gdn2_cuda_common.cuh",),
    build_dir_env="GDN2_CUDA_BUILD_DIR",
    extra_sm_flags=("-DGDN2_CUDA_SM={sm}",),
    min_sm=80,
    min_sm_label="GDN-2 CUDA kernels",
)


class ConvNormBwdBf16Result(NamedTuple):
    """Typed result of ``run_cuda_conv_norm_bwd_bf16`` (tuple-unpack compatible)."""

    dx: Optional[Any]
    dweight: Optional[Any]
    dbias: Optional[Any]


class ConvNormBwdE5m2Result(NamedTuple):
    """Typed result of ``run_cuda_conv_norm_bwd_e5m2`` (tuple-unpack compatible)."""

    dweight: Optional[Any]
    dbias: Optional[Any]


class RmsnormGateLowrankBwdResult(NamedTuple):
    """Typed result of ``run_cuda_rmsnorm_gate_lowrank_bwd`` (tuple-unpack compatible)."""

    do_core: Any
    dg0: Optional[Any]
    d_norm_weight: Optional[Any]
    dg_w: Optional[Any]
    dg_b: Optional[Any]


class ConvLowrankIntraWyFwdResult(NamedTuple):
    """Typed result of ``run_cuda_conv_lowrank_intra_wy_fwd`` (tuple-unpack compatible)."""

    Aqk: Any
    Akk: Optional[Any]
    w_wy: Any
    u_wy: Any
    qg: Any
    kg: Any
    g_last: Any
    q: Optional[Any]
    k: Optional[Any]
    v: Optional[Any]
    b_guarded: Optional[Any]


class RecomputeGateWyResult(NamedTuple):
    """Typed result of ``run_cuda_recompute_gate_wy`` (tuple-unpack compatible)."""

    w_wy: Any
    u_wy: Any
    qg: Any
    kg: Any
    g_last: Any


class FwdHORmsnormResult(NamedTuple):
    """Typed result of ``run_cuda_fwd_h_o_rmsnorm`` (tuple-unpack compatible)."""

    h: Optional[Any]
    v_new: Optional[Any]
    ht: Optional[Any]
    o_pre: Optional[Any]
    rstd: Optional[Any]
    bf16_y: Optional[Any]
    fp8_row: Optional[Any]
    fp8_col: Optional[Any]
    fp8_amax: Optional[Any]


class BwdCpFusedResult(NamedTuple):
    """Typed result of ``run_cuda_bwd_cp_fused`` (tuple-unpack compatible)."""

    dq: Any
    dk: Any
    dv: Any
    db: Any
    dw_gate: Any
    dg_org: Any
    dA_log: Any
    dt_bias: Optional[Any]
    dh0: Optional[Any]


@dataclass(frozen=True)
class GDN2CudaConfig:
    """Validated pure CUDA GDN-2 kernel configuration."""

    conv_norm_mode: str
    conv_norm_require: bool
    rmsnorm_gate_bwd_mode: str
    rmsnorm_gate_bwd_require: bool
    conv_lowrank_intra_wy_mode: str
    conv_lowrank_intra_wy_require: bool
    recompute_gate_wy_mode: str
    recompute_gate_wy_require: bool
    fwd_h_o_rmsnorm_mode: str
    fwd_h_o_rmsnorm_require: bool
    bwd_cp_fused_mode: str
    bwd_cp_fused_require: bool
    ptxas_verbose: bool
    build_verbose: bool


def get_gdn2_cuda_stats(reset: bool = False) -> dict[str, Any]:
    """Return (and optionally reset) CUDA GDN-2 hit/fallback counters."""
    stats = dict(_GDN2_CUDA_STATS)
    if reset:
        for k in list(_GDN2_CUDA_STATS.keys()):
            _GDN2_CUDA_STATS[k] = None if k == "last_fallback_reason" else 0
    return stats


def record_gdn2_cuda_hit(kind: str) -> None:
    if kind == "conv_bwd_bf16":
        _GDN2_CUDA_STATS["conv_bwd_bf16_hits"] += 1
    elif kind == "conv_bwd_e5m2":
        _GDN2_CUDA_STATS["conv_bwd_e5m2_hits"] += 1
    elif kind == "rmsnorm_gate_bwd":
        _GDN2_CUDA_STATS["rmsnorm_gate_bwd_hits"] += 1
    elif kind == "conv_lowrank_intra_wy_orig":
        _GDN2_CUDA_STATS["conv_lowrank_intra_wy_orig_hits"] += 1
    elif kind == "conv_lowrank_intra_wy_retain":
        _GDN2_CUDA_STATS["conv_lowrank_intra_wy_retain_hits"] += 1
    elif kind == "recompute_gate_wy":
        _GDN2_CUDA_STATS["recompute_gate_wy_hits"] += 1
    elif kind == "fwd_h_o_rmsnorm_bf16":
        _GDN2_CUDA_STATS["fwd_h_o_rmsnorm_bf16_hits"] += 1
    elif kind == "fwd_h_o_rmsnorm_fp8":
        _GDN2_CUDA_STATS["fwd_h_o_rmsnorm_fp8_hits"] += 1
    elif kind == "fwd_h_o_rmsnorm_cp":
        _GDN2_CUDA_STATS["fwd_h_o_rmsnorm_cp_hits"] += 1
    elif kind == "bwd_cp_fused":
        _GDN2_CUDA_STATS["bwd_cp_fused_hits"] += 1
    else:
        raise ValueError(f"Unknown gdn2_cuda hit kind={kind!r}")


def record_gdn2_cuda_fallback(kind: str, reason: str) -> None:
    if kind == "conv_bwd":
        _GDN2_CUDA_STATS["conv_bwd_fallback_hits"] += 1
    elif kind == "rmsnorm_gate_bwd":
        _GDN2_CUDA_STATS["rmsnorm_gate_bwd_fallback_hits"] += 1
    elif kind == "conv_lowrank_intra_wy":
        _GDN2_CUDA_STATS["conv_lowrank_intra_wy_fallback_hits"] += 1
    elif kind == "recompute_gate_wy":
        _GDN2_CUDA_STATS["recompute_gate_wy_fallback_hits"] += 1
    elif kind == "fwd_h_o_rmsnorm":
        _GDN2_CUDA_STATS["fwd_h_o_rmsnorm_fallback_hits"] += 1
    elif kind == "bwd_cp_fused":
        _GDN2_CUDA_STATS["bwd_cp_fused_fallback_hits"] += 1
    else:
        raise ValueError(f"Unknown gdn2_cuda fallback kind={kind!r}")
    _GDN2_CUDA_STATS["last_fallback_reason"] = str(reason)


_GDN2_CUDA_ENV_KEYS: tuple[str, ...] = (
    "GDN2_CUDA_CONV_NORM_BWD",
    "GDN2_REQUIRE_CUDA_CONV_NORM_BWD",
    "GDN2_REQUIRE_TILELANG_CONV_NORM",
    "GDN2_CUDA_PTXAS_VERBOSE",
    "GDN2_CUDA_BUILD_VERBOSE",
    "GDN2_CUDA_RMSNORM_GATE_BWD",
    "GDN2_REQUIRE_CUDA_RMSNORM_GATE_BWD",
    "GDN2_CUDA_CONV_LOWRANK_INTRA_WY",
    "GDN2_REQUIRE_CUDA_CONV_LOWRANK_INTRA_WY",
    "GDN2_CUDA_RECOMPUTE_GATE_WY",
    "GDN2_REQUIRE_CUDA_RECOMPUTE_GATE_WY",
    "GDN2_CUDA_FWD_H_O_RMSNORM",
    "GDN2_REQUIRE_CUDA_FWD_H_O_RMSNORM",
    "GDN2_CUDA_BWD_CP_FUSED",
    "GDN2_REQUIRE_CUDA_BWD_CP_FUSED",
)
_GDN2_CUDA_ENV_CACHE_KEY: tuple[str | None, ...] | None = None
_GDN2_CUDA_ENV_CACHE_CFG: GDN2CudaConfig | None = None


def parse_gdn2_cuda_env() -> GDN2CudaConfig:
    """Parse and fail-closed validate all active GDN-2 CUDA kernel env vars."""
    global _GDN2_CUDA_ENV_CACHE_KEY, _GDN2_CUDA_ENV_CACHE_CFG
    env = os.environ
    cache_key = tuple(env.get(k) for k in _GDN2_CUDA_ENV_KEYS)
    if cache_key == _GDN2_CUDA_ENV_CACHE_KEY and _GDN2_CUDA_ENV_CACHE_CFG is not None:
        return _GDN2_CUDA_ENV_CACHE_CFG

    conv_mode = (cache_key[0] if cache_key[0] is not None else "auto").strip().lower()
    if conv_mode not in _VALID_MODES:
        raise RuntimeError(
            f"GDN2_CUDA_CONV_NORM_BWD must be one of {sorted(_VALID_MODES)}, got {conv_mode!r}"
        )
    conv_req_raw = (cache_key[1] if cache_key[1] is not None else "0").strip()
    if conv_req_raw not in _VALID_BOOLS:
        raise RuntimeError(
            f"GDN2_REQUIRE_CUDA_CONV_NORM_BWD must be '0' or '1', got {conv_req_raw!r}"
        )
    conv_req = conv_req_raw == "1"
    if conv_req and conv_mode == "0":
        raise RuntimeError(
            "GDN2_REQUIRE_CUDA_CONV_NORM_BWD=1 conflicts with GDN2_CUDA_CONV_NORM_BWD=0"
        )
    if conv_req and (cache_key[2] if cache_key[2] is not None else "0").strip() == "1":
        raise RuntimeError(
            "GDN2_REQUIRE_CUDA_CONV_NORM_BWD=1 conflicts with GDN2_REQUIRE_TILELANG_CONV_NORM=1"
        )

    ptxas_raw = (cache_key[3] if cache_key[3] is not None else "0").strip()
    if ptxas_raw not in _VALID_BOOLS:
        raise RuntimeError(
            f"GDN2_CUDA_PTXAS_VERBOSE must be '0' or '1', got {ptxas_raw!r}"
        )
    bverb_raw = (cache_key[4] if cache_key[4] is not None else "0").strip()
    if bverb_raw not in _VALID_BOOLS:
        raise RuntimeError(
            f"GDN2_CUDA_BUILD_VERBOSE must be '0' or '1', got {bverb_raw!r}"
        )

    def _parse_pair(mode_idx: int, req_idx: int) -> tuple[str, bool]:
        mode_env = _GDN2_CUDA_ENV_KEYS[mode_idx]
        req_env = _GDN2_CUDA_ENV_KEYS[req_idx]
        raw_m = cache_key[mode_idx]
        raw_r = cache_key[req_idx]
        mode = (raw_m if raw_m is not None else "auto").strip().lower()
        if mode not in _VALID_MODES:
            raise RuntimeError(
                f"{mode_env} must be one of {sorted(_VALID_MODES)}, got {mode!r}"
            )
        req_raw = (raw_r if raw_r is not None else "0").strip()
        if req_raw not in _VALID_BOOLS:
            raise RuntimeError(f"{req_env} must be '0' or '1', got {req_raw!r}")
        req = req_raw == "1"
        if req and mode == "0":
            raise RuntimeError(f"{req_env}=1 conflicts with {mode_env}=0")
        return mode, req

    rms_mode, rms_req = _parse_pair(5, 6)
    conv_lr_mode, conv_lr_req = _parse_pair(7, 8)
    rec_gw_mode, rec_gw_req = _parse_pair(9, 10)
    fwd_ho_mode, fwd_ho_req = _parse_pair(11, 12)
    bwd_cp_mode, bwd_cp_req = _parse_pair(13, 14)

    cfg = GDN2CudaConfig(
        conv_norm_mode=conv_mode,
        conv_norm_require=conv_req,
        rmsnorm_gate_bwd_mode=rms_mode,
        rmsnorm_gate_bwd_require=rms_req,
        conv_lowrank_intra_wy_mode=conv_lr_mode,
        conv_lowrank_intra_wy_require=conv_lr_req,
        recompute_gate_wy_mode=rec_gw_mode,
        recompute_gate_wy_require=rec_gw_req,
        fwd_h_o_rmsnorm_mode=fwd_ho_mode,
        fwd_h_o_rmsnorm_require=fwd_ho_req,
        bwd_cp_fused_mode=bwd_cp_mode,
        bwd_cp_fused_require=bwd_cp_req,
        ptxas_verbose=(ptxas_raw == "1"),
        build_verbose=(bverb_raw == "1"),
    )
    _GDN2_CUDA_ENV_CACHE_KEY = cache_key
    _GDN2_CUDA_ENV_CACHE_CFG = cfg
    return cfg


def _arch_nvcc_flags(major: int, minor: int) -> list[str]:
    return arch_nvcc_flags(major, minor, extra_sm_flags=("-DGDN2_CUDA_SM={sm}",))


def get_gdn2_cuda_load_error() -> str | None:
    return _EXT_LOADER.load_error


def load_gdn2_cuda_ext(*, force_rebuild: bool = False) -> Any:
    """Compile (once per arch) and load the Phase 1 pure CUDA GDN-2 extension."""
    cached = _EXT_LOADER.cached_module
    if cached is not None and not force_rebuild:
        return cached
    cfg = parse_gdn2_cuda_env()
    return _EXT_LOADER.load(
        force_rebuild=force_rebuild,
        ptxas_verbose=cfg.ptxas_verbose,
        build_verbose=cfg.build_verbose,
    )


def inspect_gdn2_cuda_kernel_resources(symbol_substr: str) -> dict[str, Any]:
    """Fail-closed ``cuobjdump -res-usage`` inspection of a compiled GDN-2 CUDA kernel."""
    ext = load_gdn2_cuda_ext()
    lib_path = getattr(ext, "__file__", _EXT_LOADER.lib_path)
    return inspect_cuda_kernel_resources(
        lib_path,
        symbol_substr,
        label="gdn2_cuda extension",
    )


def _cuda_sm_version(device: Any) -> int:
    import torch

    if not torch.cuda.is_available():
        return 0
    major, minor = torch.cuda.get_device_capability(device)
    return major * 10 + minor


# =============================================================================
# M3b: Pure CUDA QKV ShortConv1d(W=4) + SiLU + QK-L2Norm Backward
# =============================================================================


def can_use_cuda_conv_norm_bwd(
    *,
    x: Any,
    weight: Any,
    bias: Optional[Any],
    prefix: Optional[Any],
    dq: Any,
    dk: Any,
    dv: Any,
    num_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    want_single_pass: bool = True,
) -> Tuple[bool, str]:
    """Check whether pure CUDA M3b ``conv_silu_l2norm_w4_bwd`` can service this call."""
    import torch

    cfg = parse_gdn2_cuda_env()
    if cfg.conv_norm_mode == "0":
        return False, "disabled"
    # Yield in auto mode when caller explicitly requires TileLang conv_norm.
    if (
        cfg.conv_norm_mode == "auto"
        and os.environ.get("GDN2_REQUIRE_TILELANG_CONV_NORM", "0").strip() == "1"
    ):
        return False, "yielded_to_require_tilelang"

    reason: str | None = None
    if not want_single_pass:
        reason = "bwd_single_pass_disabled"
    elif not x.is_cuda:
        reason = "non_cuda"
    elif _cuda_sm_version(x.device) < 80:
        reason = f"unsupported_sm={_cuda_sm_version(x.device)}"
    elif x.ndim != 3:
        reason = f"unsupported_x_ndim={x.ndim}"
    elif x.dtype != torch.bfloat16:
        reason = f"unsupported_x_dtype={x.dtype}"
    elif x.stride(2) != 1 or x.stride(1) < 0 or x.stride(0) < 0:
        reason = f"x_unsupported_stride({tuple(x.stride())})"
    else:
        B_sz, T_len, C = x.shape
        qk_dim = int(num_heads) * int(head_k_dim)
        v_dim = int(num_v_heads) * int(head_v_dim)
        expected_c = 2 * qk_dim + v_dim
        if B_sz <= 0 or T_len <= 0:
            reason = f"empty_BT=(B={B_sz},T={T_len})"
        elif int(head_k_dim) not in (64, 128):
            reason = f"unsupported_K={head_k_dim}"
        elif qk_dim <= 0 or (qk_dim % 128) != 0:
            reason = f"unaligned_qk_dim={qk_dim}"
        elif v_dim <= 0 or (v_dim % 128) != 0:
            reason = f"unaligned_v_dim={v_dim}"
        elif C != expected_c:
            reason = f"channel_mismatch(C={C},expected={expected_c})"
        elif (
            weight.ndim != 2
            or tuple(weight.shape) != (C, 4)
            or not weight.is_cuda
            or weight.device != x.device
            or not weight.is_contiguous()
            or weight.dtype not in (torch.bfloat16, torch.float32)
        ):
            reason = f"unsupported_weight(shape={tuple(weight.shape)},dtype={weight.dtype})"
        elif bias is not None and (
            not bias.is_cuda
            or bias.device != x.device
            or not bias.is_contiguous()
            or bias.ndim != 1
            or bias.numel() != C
            or bias.dtype not in (torch.bfloat16, torch.float32)
        ):
            reason = f"unsupported_bias(shape={tuple(bias.shape)},dtype={bias.dtype})"
        elif prefix is not None and (
            prefix.requires_grad
            or not prefix.is_cuda
            or prefix.device != x.device
            or prefix.ndim != 3
            or prefix.stride(2) != 1
            or prefix.stride(1) < 0
            or prefix.stride(0) < 0
            or prefix.dtype != torch.bfloat16
            or tuple(prefix.shape) != (B_sz, 3, C)
        ):
            reason = f"unsupported_prefix(shape={tuple(prefix.shape)},stride={tuple(prefix.stride())},dtype={prefix.dtype})"
        else:
            for nm, g_t, exp_s in (
                ("dq", dq, (B_sz, T_len, int(num_heads), int(head_k_dim))),
                ("dk", dk, (B_sz, T_len, int(num_heads), int(head_k_dim))),
                ("dv", dv, (B_sz, T_len, int(num_v_heads), int(head_v_dim))),
            ):
                if (
                    g_t is None
                    or not g_t.is_cuda
                    or g_t.device != x.device
                    or g_t.dtype != torch.bfloat16
                    or not g_t.is_contiguous()
                    or tuple(g_t.shape) != exp_s
                ):
                    reason = f"unsupported_{nm}"
                    break

    if reason is not None:
        if cfg.conv_norm_require:
            raise RuntimeError(
                f"GDN2_REQUIRE_CUDA_CONV_NORM_BWD=1 but CUDA conv_norm_bwd is ineligible: {reason}"
            )
        return False, reason

    return True, "ok"


def can_use_cuda_conv_norm_bwd_e5m2(
    *,
    x: Any,
    bias: Optional[Any],
    need_db: bool,
    quantizer: Any,
) -> Tuple[bool, str]:
    """Check whether pure CUDA M3b can emit Wave 27 fused FP8 E5M2 row (+ optional col) + amax."""
    import torch

    if need_db and bias is None:
        return False, "fp8_db_without_bias"
    if _cuda_sm_version(x.device) < 89:
        return False, f"fp8_requires_sm89_got_sm{_cuda_sm_version(x.device)}"
    B_sz, T_len, C = x.shape
    if ((B_sz * T_len) % 16) != 0 or (C % 16) != 0:
        return False, f"fp8_unaligned(M={B_sz * T_len},C={C})"
    scale = getattr(quantizer, "scale", None)
    amax = getattr(quantizer, "amax", None)
    if not isinstance(scale, torch.Tensor) or not isinstance(amax, torch.Tensor):
        return False, "fp8_quantizer_missing_scale_amax"
    if (
        scale.dtype != torch.float32
        or amax.dtype != torch.float32
        or scale.numel() != 1
        or amax.numel() != 1
        or not scale.is_contiguous()
        or not amax.is_contiguous()
        or scale.device != x.device
        or amax.device != x.device
    ):
        return False, (
            f"fp8_scale_amax_layout(scale={scale.dtype}/{tuple(scale.shape)},"
            f"amax={amax.dtype}/{tuple(amax.shape)})"
        )
    try:
        import transformer_engine_torch as _tex  # type: ignore[import-not-found]

        q_dt = getattr(quantizer, "dtype", None)
        if q_dt not in (_tex.DType.kFloat8E5M2, _tex.DType.kFloat8E4M3):
            return False, f"fp8_quantizer_unsupported_dtype({q_dt})"
    except Exception as exc:
        return False, f"fp8_te_unavailable({type(exc).__name__})"
    return True, "ok"


def run_cuda_conv_norm_bwd_bf16(
    *,
    x: Any,
    weight: Any,
    bias: Optional[Any],
    prefix: Optional[Any],
    dq: Any,
    dk: Any,
    dv: Any,
    num_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    eps: float,
    need_dx: bool = True,
    need_dw: bool = True,
    need_db: bool = True,
) -> ConvNormBwdBf16Result:
    """Run pure CUDA M3b BF16 conv+SiLU+L2Norm backward, returning ``(dx, dweight, dbias)``."""
    ext = load_gdn2_cuda_ext()
    eff_need_db = bool(need_db and bias is not None)
    dx_t, dw_f32, db_f32 = ext.conv_silu_l2norm_w4_bwd_bf16(
        x=x,
        prefix=prefix,
        weight=weight,
        bias=bias,
        dq=dq,
        dk=dk,
        dv=dv,
        num_heads=int(num_heads),
        num_v_heads=int(num_v_heads),
        head_k_dim=int(head_k_dim),
        head_v_dim=int(head_v_dim),
        eps=float(eps),
        need_dx=bool(need_dx),
        need_dw=bool(need_dw),
        need_db=eff_need_db,
    )
    dx = dx_t if need_dx else None
    dweight = dw_f32.to(weight.dtype) if need_dw else None
    dbias = db_f32.to(bias.dtype) if eff_need_db else None
    return ConvNormBwdBf16Result(dx=dx, dweight=dweight, dbias=dbias)


def run_cuda_conv_norm_bwd_e5m2(
    *,
    x: Any,
    weight: Any,
    bias: Optional[Any],
    prefix: Optional[Any],
    dq: Any,
    dk: Any,
    dv: Any,
    dx_row_e5m2: Any,
    dx_col_e5m2: Optional[Any],
    fp8_scale: Any,
    fp8_amax: Any,
    num_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    eps: float,
    need_dw: bool = True,
    need_db: bool = True,
    fp8_is_e4m3: bool = False,
) -> ConvNormBwdE5m2Result:
    """Run pure CUDA M3b FP8 (E5M2 or E4M3) conv+SiLU+L2Norm backward, returning ``(dweight, dbias)``."""
    import torch

    ext = load_gdn2_cuda_ext()
    eff_need_db = bool(need_db and bias is not None)
    dx_row_u8 = dx_row_e5m2.view(torch.uint8)
    dx_col_u8 = None if dx_col_e5m2 is None else dx_col_e5m2.view(torch.uint8)
    dw_f32, db_f32 = ext.conv_silu_l2norm_w4_bwd_e5m2(
        x=x,
        prefix=prefix,
        weight=weight,
        bias=bias,
        dq=dq,
        dk=dk,
        dv=dv,
        dx_row_u8=dx_row_u8,
        dx_col_u8=dx_col_u8,
        fp8_scale=fp8_scale,
        fp8_amax=fp8_amax,
        num_heads=int(num_heads),
        num_v_heads=int(num_v_heads),
        head_k_dim=int(head_k_dim),
        head_v_dim=int(head_v_dim),
        eps=float(eps),
        need_dw=bool(need_dw),
        need_db=eff_need_db,
        fp8_is_e4m3=bool(fp8_is_e4m3),
    )
    dweight = dw_f32.to(weight.dtype) if need_dw else None
    dbias = db_f32.to(bias.dtype) if eff_need_db else None
    return ConvNormBwdE5m2Result(dweight=dweight, dbias=dbias)


# =============================================================================
# M1b Helper: Skip v_new Materialization when Pure CUDA bwd_cp_fused Runs
# =============================================================================


def can_skip_v_new_for_cuda_wy_intra(
    *,
    q: Any,
    k: Any,
    v: Any,
    b: Any,
    w_gate: Any,
    g_org: Optional[Any],
    A_log: Optional[Any],
    dt_bias: Optional[Any],
    cu_seqlens: Optional[Any],
    BT: int,
    K: int,
    V: int,
    state_v_first: bool,
    safe_gate: bool,
    use_gate_in_kernel: bool,
    cp_context: Any = None,
) -> bool:
    """Return True iff backward is guaranteed to run pure CUDA M1b ``bwd_cp_fused`` (recomputes ``v_new`` on-chip)."""
    import torch

    cfg = parse_gdn2_cuda_env()
    if cfg.bwd_cp_fused_mode == "0" and not cfg.bwd_cp_fused_require:
        return False
    if os.environ.get("GDN2_BWD_FACTORED_WY", "1") != "1":
        return False
    if os.environ.get("GDN2_FUSED_BWD_INTRA_GATE", "1") != "1":
        return False
    if os.environ.get("GDN2_BWD_FUSE_DAV", "1") != "1":
        return False
    if (
        not q.is_cuda
        or _cuda_sm_version(q.device) < 80
        or cp_context is not None
        or cu_seqlens is not None
        or BT != 64
        or K not in (32, 64)
        or V not in (32, 64, 96, 128)
        or state_v_first
        or not safe_gate
        or not use_gate_in_kernel
        or g_org is None
        or A_log is None
    ):
        return False
    B_sz, T_len = int(q.shape[0]), int(q.shape[1])
    HV = int(v.shape[2])
    NT = (T_len + 63) // 64
    sm_count = int(torch.cuda.get_device_properties(q.device).multi_processor_count)
    if not ((NT >= 32 and (B_sz * HV) < sm_count) or cfg.bwd_cp_fused_mode == "1" or cfg.bwd_cp_fused_require):
        return False
    if (
        A_log.dtype not in (torch.float32, torch.bfloat16)
        or not A_log.is_cuda
        or A_log.device != q.device
        or not A_log.is_contiguous()
        or A_log.numel() != q.shape[2]
    ):
        return False
    if dt_bias is not None and (
        dt_bias.dtype not in (torch.float32, torch.bfloat16)
        or not dt_bias.is_cuda
        or dt_bias.device != q.device
        or not dt_bias.is_contiguous()
        or dt_bias.numel() != q.shape[2] * K
    ):
        return False
    for t in (q, k, v, b, w_gate, g_org):
        if t.dtype != torch.bfloat16 or not t.is_cuda or t.device != q.device or not t.is_contiguous():
            return False
    return True


def _has_uniform_bt_stride(t: Any) -> bool:
    if t.ndim != 4:
        return True
    B_sz, T_len = int(t.shape[0]), int(t.shape[1])
    return B_sz == 1 or int(t.stride(0)) == T_len * int(t.stride(1))


def can_use_cuda_rmsnorm_gate_lowrank_bwd(
    *,
    do_tensor: Any,
    o_pre: Any,
    g0: Any,
    gw: Any,
    gb: Optional[Any],
    norm_weight: Any,
    rstd: Any,
    dg0_out: Optional[Any] = None,
    d_norm_weight_out: Optional[Any] = None,
    dg_w_out: Optional[Any] = None,
    dg_b_out: Optional[Any] = None,
    need_dg0: bool = True,
    need_nw: bool = True,
    need_dgw: bool = True,
    need_dgb: bool = False,
    accum_wgrad_inplace: bool = False,
    accum_bgrad_inplace: bool = False,
) -> Tuple[bool, str]:
    """Fail-closed eligibility check for pure CUDA M2 ``rmsnorm_gate_lowrank_bwd``."""
    cfg = parse_gdn2_cuda_env()
    if cfg.rmsnorm_gate_bwd_mode == "0":
        return False, "disabled_by_env(GDN2_CUDA_RMSNORM_GATE_BWD=0)"

    import torch

    reason: str | None = None
    if not torch.cuda.is_available():
        reason = "cuda_unavailable"
    else:
        major, minor = torch.cuda.get_device_capability()
        if (major * 10 + minor) < 80:
            reason = f"unsupported_sm_{major}{minor}"
        elif (
            do_tensor.dtype != torch.bfloat16
            or o_pre.dtype != torch.bfloat16
            or not do_tensor.is_cuda
            or not o_pre.is_cuda
            or do_tensor.device != o_pre.device
            or do_tensor.ndim not in (3, 4)
            or o_pre.ndim not in (3, 4)
            or do_tensor.stride(-1) != 1
            or o_pre.stride(-1) != 1
            or not _has_uniform_bt_stride(do_tensor)
            or not _has_uniform_bt_stride(o_pre)
        ):
            reason = "unsupported_do_or_o_pre"
        else:
            if do_tensor.ndim == 4:
                M = int(do_tensor.shape[0]) * int(do_tensor.shape[1])
                HV, V = int(do_tensor.shape[2]), int(do_tensor.shape[3])
            else:
                M, HV, V = int(do_tensor.shape[0]), int(do_tensor.shape[1]), int(do_tensor.shape[2])
            if o_pre.ndim == 4:
                Mo = int(o_pre.shape[0]) * int(o_pre.shape[1])
                HVo, Vo = int(o_pre.shape[2]), int(o_pre.shape[3])
            else:
                Mo, HVo, Vo = int(o_pre.shape[0]), int(o_pre.shape[1]), int(o_pre.shape[2])

            if M <= 0 or HV <= 0 or (Mo, HVo, Vo) != (M, HV, V):
                reason = f"shape_mismatch(do={(M, HV, V)},o_pre={(Mo, HVo, Vo)})"
            elif V <= 0 or V > 128 or (V % 16) != 0:
                reason = f"unsupported_V({V})"
            elif (
                g0.dtype != torch.bfloat16
                or not g0.is_cuda
                or g0.device != do_tensor.device
                or g0.ndim not in (2, 3)
                or g0.stride(-1) != 1
                or (g0.ndim == 3 and (int(g0.shape[0]) * int(g0.shape[1]) != M or (int(g0.shape[0]) > 1 and int(g0.stride(0)) != int(g0.shape[1]) * int(g0.stride(1)))))
                or (g0.ndim == 2 and int(g0.shape[0]) != M)
            ):
                reason = "unsupported_g0"
            else:
                R = int(g0.shape[-1])
                if R <= 0 or R > 128 or (R % 16) != 0:
                    reason = f"unsupported_R({R})"
                elif (
                    gw.dtype != torch.bfloat16
                    or not gw.is_cuda
                    or gw.device != do_tensor.device
                    or gw.ndim not in (2, 3)
                    or gw.stride(-1) != 1
                    or (gw.ndim == 2 and tuple(gw.shape) != (HV * V, R))
                    or (gw.ndim == 3 and (tuple(gw.shape) != (HV, V, R) or int(gw.stride(0)) != V * int(gw.stride(1))))
                ):
                    reason = "unsupported_gw"
                elif gb is not None and (
                    gb.dtype != torch.bfloat16
                    or not gb.is_cuda
                    or gb.device != do_tensor.device
                    or not gb.is_contiguous()
                    or int(gb.numel()) != HV * V
                ):
                    reason = "unsupported_gb"
                elif need_dgb and gb is None:
                    reason = "need_dgb_without_gb"
                elif (
                    norm_weight.dtype not in (torch.float32, torch.bfloat16)
                    or not norm_weight.is_cuda
                    or norm_weight.device != do_tensor.device
                    or not norm_weight.is_contiguous()
                    or int(norm_weight.numel()) != V
                ):
                    reason = "unsupported_norm_weight"
                elif (
                    rstd.dtype != torch.float32
                    or not rstd.is_cuda
                    or rstd.device != do_tensor.device
                    or rstd.stride(-1) != 1
                    or not (
                        (rstd.ndim == 1 and rstd.is_contiguous() and int(rstd.numel()) == M * HV)
                        or (rstd.ndim == 2 and tuple(rstd.shape) == (M, HV))
                        or (rstd.ndim == 3 and int(rstd.shape[0]) * int(rstd.shape[1]) == M and int(rstd.shape[2]) == HV and (int(rstd.shape[0]) == 1 or int(rstd.stride(0)) == int(rstd.shape[1]) * int(rstd.stride(1))))
                    )
                ):
                    reason = "unsupported_rstd"
                elif accum_wgrad_inplace and dg_w_out is None:
                    reason = "accum_wgrad_inplace_missing_out"
                elif accum_bgrad_inplace and dg_b_out is None:
                    reason = "accum_bgrad_inplace_missing_out"
                elif need_dg0 and dg0_out is not None and (
                    dg0_out.dtype != torch.bfloat16
                    or not dg0_out.is_cuda
                    or dg0_out.device != do_tensor.device
                    or dg0_out.ndim not in (2, 3)
                    or dg0_out.stride(-1) != 1
                    or int(dg0_out.shape[-1]) != R
                    or (dg0_out.ndim == 2 and int(dg0_out.shape[0]) != M)
                    or (dg0_out.ndim == 3 and (int(dg0_out.shape[0]) * int(dg0_out.shape[1]) != M or (int(dg0_out.shape[0]) > 1 and int(dg0_out.stride(0)) != int(dg0_out.shape[1]) * int(dg0_out.stride(1)))))
                ):
                    reason = "unsupported_dg0_out"
                elif need_nw and d_norm_weight_out is not None and (
                    d_norm_weight_out.dtype != norm_weight.dtype
                    or not d_norm_weight_out.is_cuda
                    or d_norm_weight_out.device != do_tensor.device
                    or not d_norm_weight_out.is_contiguous()
                    or int(d_norm_weight_out.numel()) != V
                ):
                    reason = "unsupported_d_norm_weight_out"
                elif need_dgw and dg_w_out is not None and (
                    dg_w_out.dtype not in (torch.float32, torch.bfloat16)
                    or not dg_w_out.is_cuda
                    or dg_w_out.device != do_tensor.device
                    or dg_w_out.ndim not in (2, 3)
                    or dg_w_out.stride(-1) != 1
                    or (dg_w_out.ndim == 2 and tuple(dg_w_out.shape) != (HV * V, R))
                    or (dg_w_out.ndim == 3 and (tuple(dg_w_out.shape) != (HV, V, R) or int(dg_w_out.stride(0)) != V * int(dg_w_out.stride(1))))
                ):
                    reason = "unsupported_dg_w_out"
                elif need_dgb and dg_b_out is not None and (
                    dg_b_out.dtype not in (torch.float32, torch.bfloat16)
                    or not dg_b_out.is_cuda
                    or dg_b_out.device != do_tensor.device
                    or not dg_b_out.is_contiguous()
                    or int(dg_b_out.numel()) != HV * V
                ):
                    reason = "unsupported_dg_b_out"

    if reason is not None:
        if cfg.rmsnorm_gate_bwd_require:
            raise RuntimeError(
                f"GDN2_REQUIRE_CUDA_RMSNORM_GATE_BWD=1 but CUDA rmsnorm_gate_lowrank_bwd is ineligible: {reason}"
            )
        return False, reason
    return True, "ok"


def run_cuda_rmsnorm_gate_lowrank_bwd(
    *,
    do_tensor: Any,
    o_pre: Any,
    g0: Any,
    gw: Any,
    gb: Optional[Any],
    norm_weight: Any,
    rstd: Any,
    dg0_out: Optional[Any] = None,
    d_norm_weight_out: Optional[Any] = None,
    dg_w_out: Optional[Any] = None,
    dg_b_out: Optional[Any] = None,
    need_dg0: bool = True,
    need_nw: bool = True,
    need_dgw: bool = True,
    need_dgb: bool = False,
    accum_wgrad_inplace: bool = False,
    accum_bgrad_inplace: bool = False,
    g_split: int = 16,
) -> RmsnormGateLowrankBwdResult:
    """Run pure CUDA M2 5-in-1 ``rmsnorm_gate_lowrank_bwd``."""
    ext = load_gdn2_cuda_ext()
    do_core, dg0_res, d_nw_res, dg_w_res, dg_b_res = ext.rmsnorm_gate_lowrank_bwd(
        do_tensor=do_tensor,
        o_pre=o_pre,
        g0=g0,
        gw=gw,
        gb=gb,
        norm_weight=norm_weight,
        rstd=rstd,
        dg0_out=dg0_out,
        d_norm_weight_out=d_norm_weight_out,
        dg_w_out=dg_w_out,
        dg_b_out=dg_b_out,
        need_dg0=bool(need_dg0),
        need_nw=bool(need_nw),
        need_dgw=bool(need_dgw),
        need_dgb=bool(need_dgb),
        accum_wgrad_inplace=bool(accum_wgrad_inplace),
        accum_bgrad_inplace=bool(accum_bgrad_inplace),
        g_split=int(g_split),
    )
    return RmsnormGateLowrankBwdResult(
        do_core=do_core,
        dg0=dg0_res if need_dg0 else None,
        d_norm_weight=d_nw_res if need_nw else None,
        dg_w=dg_w_res if need_dgw else None,
        dg_b=dg_b_res if need_dgb else None,
    )


def can_use_cuda_conv_lowrank_intra_wy_fwd(
    *,
    qkv_raw: Any,
    conv_prefix: Optional[Any],
    conv_weight: Any,
    conv_bias: Optional[Any],
    f0: Any,
    fw: Any,
    b0: Any,
    bw: Any,
    w0: Any,
    ww: Any,
    A_log: Any,
    dt_bias: Optional[Any],
    num_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    eps: float = 1e-6,
    scale: Optional[float] = None,
) -> Tuple[bool, str]:
    """Fail-closed eligibility check for pure CUDA M3a 4-in-1 ``conv_lowrank_intra_wy_fwd``."""
    cfg = parse_gdn2_cuda_env()
    if cfg.conv_lowrank_intra_wy_mode == "0":
        return False, "disabled_by_env(GDN2_CUDA_CONV_LOWRANK_INTRA_WY=0)"

    import torch

    reason: str | None = None
    if not torch.cuda.is_available():
        reason = "cuda_unavailable"
    else:
        major, minor = torch.cuda.get_device_capability()
        if (major * 10 + minor) < 80:
            reason = f"unsupported_sm_{major}{minor}"
        elif (
            qkv_raw.dtype != torch.bfloat16
            or not qkv_raw.is_cuda
            or qkv_raw.ndim != 3
            or qkv_raw.stride(2) != 1
            or qkv_raw.stride(0) < 0
            or qkv_raw.stride(1) < 0
        ):
            reason = "unsupported_qkv_raw"
        else:
            B_sz, T_len, C_dim = (int(qkv_raw.shape[0]), int(qkv_raw.shape[1]), int(qkv_raw.shape[2]))
            H, HV, K, V = int(num_heads), int(num_v_heads), int(head_k_dim), int(head_v_dim)
            if B_sz <= 0 or T_len <= 0 or H <= 0 or HV < H or (HV % H) != 0:
                reason = f"invalid_dims(B={B_sz},T={T_len},H={H},HV={HV})"
            elif K <= 0 or K > 64 or (K % 8) != 0:
                reason = f"unsupported_K({K})"
            elif V <= 0 or (V % 8) != 0:
                reason = f"unsupported_V({V})"
            elif C_dim != 2 * H * K + HV * V:
                reason = f"qkv_C_mismatch({C_dim}!={2 * H * K + HV * V})"
            elif not (math.isfinite(eps) and eps > 0.0 and (scale is None or math.isfinite(scale))):
                reason = "non_finite_eps_or_scale"
            elif conv_prefix is not None and (
                conv_prefix.dtype != torch.bfloat16
                or not conv_prefix.is_cuda
                or conv_prefix.device != qkv_raw.device
                or conv_prefix.ndim != 3
                or tuple(conv_prefix.shape) != (B_sz, 3, C_dim)
                or conv_prefix.stride(2) != 1
            ):
                reason = "unsupported_conv_prefix"
            else:
                cw = conv_weight.squeeze(1) if (conv_weight.ndim == 3 and int(conv_weight.shape[1]) == 1) else conv_weight
                if (
                    cw.dtype not in (torch.float32, torch.bfloat16)
                    or not cw.is_cuda
                    or cw.device != qkv_raw.device
                    or not cw.is_contiguous()
                    or tuple(cw.shape) != (C_dim, 4)
                ):
                    reason = "unsupported_conv_weight"
                elif conv_bias is not None and (
                    conv_bias.dtype not in (torch.float32, torch.bfloat16)
                    or not conv_bias.is_cuda
                    or conv_bias.device != qkv_raw.device
                    or not conv_bias.is_contiguous()
                    or int(conv_bias.numel()) != C_dim
                ):
                    reason = "unsupported_conv_bias"
                elif (
                    A_log.dtype not in (torch.float32, torch.bfloat16)
                    or not A_log.is_cuda
                    or A_log.device != qkv_raw.device
                    or not A_log.is_contiguous()
                    or int(A_log.numel()) != H
                ):
                    reason = "unsupported_A_log"
                elif dt_bias is not None and (
                    dt_bias.dtype not in (torch.float32, torch.bfloat16)
                    or not dt_bias.is_cuda
                    or dt_bias.device != qkv_raw.device
                    or not dt_bias.is_contiguous()
                    or int(dt_bias.numel()) != H * K
                ):
                    reason = "unsupported_dt_bias"
                else:
                    for name, gb_t, gw_t, exp_rows in (
                        ("f", f0, fw, H * K),
                        ("b", b0, bw, H * K),
                        ("w", w0, ww, HV * V),
                    ):
                        if (
                            gb_t.dtype != torch.bfloat16
                            or not gb_t.is_cuda
                            or gb_t.device != qkv_raw.device
                            or gb_t.ndim != 3
                            or tuple(gb_t.shape[:2]) != (B_sz, T_len)
                            or gb_t.stride(2) != 1
                            or int(gb_t.shape[2]) <= 0
                            or int(gb_t.shape[2]) > 256
                        ):
                            reason = f"unsupported_{name}0"
                            break
                        if (
                            gw_t.dtype != torch.bfloat16
                            or not gw_t.is_cuda
                            or gw_t.device != qkv_raw.device
                            or gw_t.ndim != 2
                            or tuple(gw_t.shape) != (exp_rows, int(gb_t.shape[2]))
                            or gw_t.stride(1) != 1
                        ):
                            reason = f"unsupported_{name}w"
                            break

    if reason is not None:
        if cfg.conv_lowrank_intra_wy_require:
            raise RuntimeError(
                f"GDN2_REQUIRE_CUDA_CONV_LOWRANK_INTRA_WY=1 but CUDA conv_lowrank_intra_wy_fwd is ineligible: {reason}"
            )
        return False, reason
    return True, "ok"


def run_cuda_conv_lowrank_intra_wy_fwd(
    *,
    qkv_raw: Any,
    conv_prefix: Optional[Any],
    conv_weight: Any,
    conv_bias: Optional[Any],
    f0: Any,
    fw: Any,
    b0: Any,
    bw: Any,
    w0: Any,
    ww: Any,
    A_log: Any,
    dt_bias: Optional[Any],
    num_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    eps: float = 1e-6,
    scale: Optional[float] = None,
    use_lower_bound: bool = False,
    lower_bound: float = -5.0,
    b_scale: float = 1.0,
    use_bw_sigmoid: bool = True,
    use_w_sigmoid: bool = True,
    beta_guard: bool = False,
    beta_guard_margin: float = 0.0,
    beta_guard_b_is_logits: bool = True,
    save_qkv: bool = False,
    store_akk: bool = False,
    save_b_guarded: bool = False,
) -> ConvLowrankIntraWyFwdResult:
    """Run pure CUDA M3a 4-in-1 ``conv_lowrank_intra_wy_fwd``."""
    ext = load_gdn2_cuda_ext()
    K = int(head_k_dim)
    eff_scale = float(K**-0.5) if scale is None else float(scale)
    (
        Aqk_out,
        Akk_out,
        w_wy_out,
        u_wy_out,
        qg_out,
        kg_out,
        g_last_out,
        q_out,
        k_out,
        v_out,
        b_guarded_out,
    ) = ext.conv_lowrank_intra_wy_fwd(
        qkv_raw=qkv_raw,
        conv_prefix=conv_prefix,
        conv_weight=conv_weight,
        conv_bias=conv_bias,
        f0=f0,
        fw=fw,
        b0=b0,
        bw=bw,
        w0=w0,
        ww=ww,
        A_log=A_log,
        dt_bias=dt_bias,
        num_heads=int(num_heads),
        num_v_heads=int(num_v_heads),
        head_k_dim=K,
        head_v_dim=int(head_v_dim),
        eps=float(eps),
        scale=eff_scale,
        use_lower_bound=bool(use_lower_bound),
        lower_bound=float(lower_bound),
        b_scale=float(b_scale),
        use_bw_sigmoid=bool(use_bw_sigmoid),
        use_w_sigmoid=bool(use_w_sigmoid),
        beta_guard=bool(beta_guard),
        beta_guard_margin=float(beta_guard_margin),
        beta_guard_b_is_logits=bool(beta_guard_b_is_logits),
        save_qkv=bool(save_qkv),
        store_akk=bool(store_akk),
        save_b_guarded=bool(save_b_guarded),
    )
    return ConvLowrankIntraWyFwdResult(
        Aqk=Aqk_out,
        Akk=Akk_out if store_akk else None,
        w_wy=w_wy_out,
        u_wy=u_wy_out,
        qg=qg_out,
        kg=kg_out,
        g_last=g_last_out,
        q=q_out if save_qkv else None,
        k=k_out if save_qkv else None,
        v=v_out if save_qkv else None,
        b_guarded=b_guarded_out if (beta_guard and save_b_guarded) else None,
    )


def can_use_cuda_recompute_gate_wy(
    *,
    q: Any,
    k: Any,
    v: Any,
    b: Any,
    w_gate: Any,
    Akk: Any,
    g_org: Any,
    A_log: Any,
    dt_bias: Optional[Any] = None,
) -> Tuple[bool, str]:
    """Fail-closed eligibility check for pure CUDA M3a derived ``recompute_gate_wy``."""
    cfg = parse_gdn2_cuda_env()
    if cfg.recompute_gate_wy_mode == "0":
        return False, "disabled_by_env(GDN2_CUDA_RECOMPUTE_GATE_WY=0)"

    import torch

    reason: str | None = None
    if not torch.cuda.is_available():
        reason = "cuda_unavailable"
    else:
        major, minor = torch.cuda.get_device_capability()
        if (major * 10 + minor) < 80:
            reason = f"unsupported_sm_{major}{minor}"
        elif q.dtype != torch.bfloat16 or not q.is_cuda or not q.is_contiguous() or q.ndim != 4:
            reason = "unsupported_q"
        else:
            B_sz, T_len, H, K = (int(q.shape[0]), int(q.shape[1]), int(q.shape[2]), int(q.shape[3]))
            if v.ndim != 4:
                reason = "unsupported_v_ndim"
            else:
                HV, V = int(v.shape[2]), int(v.shape[3])
                if B_sz <= 0 or T_len <= 0 or H <= 0 or HV < H or (HV % H) != 0:
                    reason = f"invalid_dims(B={B_sz},T={T_len},H={H},HV={HV})"
                elif K <= 0 or K > 64 or (K % 8) != 0:
                    reason = f"unsupported_K({K})"
                elif V <= 0 or (V % 8) != 0:
                    reason = f"unsupported_V({V})"
                elif k.dtype != torch.bfloat16 or not k.is_cuda or k.device != q.device or not k.is_contiguous() or tuple(k.shape) != (B_sz, T_len, H, K):
                    reason = "unsupported_k"
                elif v.dtype != torch.bfloat16 or not v.is_cuda or v.device != q.device or not v.is_contiguous() or tuple(v.shape[:2]) != (B_sz, T_len):
                    reason = "unsupported_v"
                elif Akk.dtype != torch.bfloat16 or not Akk.is_cuda or Akk.device != q.device or not Akk.is_contiguous() or tuple(Akk.shape) != (B_sz, T_len, HV, 64):
                    reason = "unsupported_Akk"
                elif b.dtype != torch.bfloat16 or not b.is_cuda or b.device != q.device or b.ndim != 4 or tuple(b.shape) != (B_sz, T_len, H, K) or b.stride(3) != 1 or b.stride(2) != K:
                    reason = "unsupported_b"
                elif w_gate.dtype != torch.bfloat16 or not w_gate.is_cuda or w_gate.device != q.device or w_gate.ndim != 4 or tuple(w_gate.shape) != (B_sz, T_len, HV, V) or w_gate.stride(3) != 1 or w_gate.stride(2) != V:
                    reason = "unsupported_w_gate"
                elif g_org.dtype != torch.bfloat16 or not g_org.is_cuda or g_org.device != q.device or g_org.ndim != 4 or tuple(g_org.shape) != (B_sz, T_len, H, K) or g_org.stride(3) != 1 or g_org.stride(2) != K:
                    reason = "unsupported_g_org"
                elif A_log.dtype not in (torch.float32, torch.bfloat16) or not A_log.is_cuda or A_log.device != q.device or not A_log.is_contiguous() or int(A_log.numel()) != H:
                    reason = "unsupported_A_log"
                elif dt_bias is not None and (dt_bias.dtype not in (torch.float32, torch.bfloat16) or not dt_bias.is_cuda or dt_bias.device != q.device or not dt_bias.is_contiguous() or int(dt_bias.numel()) != H * K):
                    reason = "unsupported_dt_bias"

    if reason is not None:
        if cfg.recompute_gate_wy_require:
            raise RuntimeError(
                f"GDN2_REQUIRE_CUDA_RECOMPUTE_GATE_WY=1 but CUDA recompute_gate_wy is ineligible: {reason}"
            )
        return False, reason
    return True, "ok"


def run_cuda_recompute_gate_wy(
    *,
    q: Any,
    k: Any,
    v: Any,
    b: Any,
    w_gate: Any,
    Akk: Any,
    g_org: Any,
    A_log: Any,
    dt_bias: Optional[Any] = None,
    use_lower_bound: bool = False,
    lower_bound: float = -5.0,
    b_scale: float = 1.0,
    use_bw_sigmoid: bool = True,
    use_w_sigmoid: bool = True,
) -> RecomputeGateWyResult:
    """Run pure CUDA ``recompute_gate_wy`` returning ``(w_wy, u_wy, qg, kg, g_last)``."""
    ext = load_gdn2_cuda_ext()
    w_wy, u_wy, qg, kg, g_last = ext.recompute_gate_wy(
        q=q,
        k=k,
        v=v,
        b=b,
        w_gate=w_gate,
        Akk=Akk,
        g_org=g_org,
        A_log=A_log,
        dt_bias=dt_bias,
        use_lower_bound=bool(use_lower_bound),
        lower_bound=float(lower_bound),
        b_scale=float(b_scale),
        use_bw_sigmoid=bool(use_bw_sigmoid),
        use_w_sigmoid=bool(use_w_sigmoid),
    )
    return RecomputeGateWyResult(
        w_wy=w_wy,
        u_wy=u_wy,
        qg=qg,
        kg=kg,
        g_last=g_last,
    )


def can_use_cuda_fwd_h_o_rmsnorm(
    *,
    q: Any,
    k: Any,
    w: Any,
    u: Any,
    gk: Any,
    gk_is_last_only: bool,
    A: Any,
    h0: Optional[Any] = None,
    h_init_cp: Optional[Any] = None,
    fwd_win_len: Optional[Any] = None,
    head_has_weak_fwd: Optional[Any] = None,
    norm_weight: Optional[Any] = None,
    out_gate_full: Optional[Any] = None,
    g0: Optional[Any] = None,
    gw: Optional[Any] = None,
    gb: Optional[Any] = None,
    fp8_scale: Optional[Any] = None,
    num_partitions: int = 1,
    store_bf16_y: bool = False,
    store_fp8: bool = False,
    allow_p1_underfill: bool = False,
    sm_count: Optional[int] = None,
) -> Tuple[bool, str]:
    """Fail-closed eligibility check for pure CUDA M4b ``fwd_h_o_rmsnorm``."""
    cfg = parse_gdn2_cuda_env()
    if cfg.fwd_h_o_rmsnorm_mode == "0":
        return False, "disabled_by_env(GDN2_CUDA_FWD_H_O_RMSNORM=0)"

    import torch

    reason: str | None = None
    if not torch.cuda.is_available():
        reason = "cuda_unavailable"
    else:
        major, minor = torch.cuda.get_device_capability()
        if (major * 10 + minor) < 80:
            reason = f"unsupported_sm_{major}{minor}"
        elif q.dtype != torch.bfloat16 or not q.is_cuda or not q.is_contiguous() or q.ndim != 4:
            reason = "unsupported_q"
        else:
            B_sz, T_len, H, K = (int(q.shape[0]), int(q.shape[1]), int(q.shape[2]), int(q.shape[3]))
            NT = (T_len + 63) // 64
            if w.ndim != 4 or u.ndim != 4:
                reason = "unsupported_w_or_u_ndim"
            else:
                HV, V = int(w.shape[2]), int(u.shape[3])
                P = int(num_partitions)
                if B_sz <= 0 or T_len <= 0 or H <= 0 or HV < H or (HV % H) != 0:
                    reason = f"invalid_dims(B={B_sz},T={T_len},H={H},HV={HV})"
                elif K <= 0 or K > 64 or (K % 8) != 0:
                    reason = f"unsupported_K({K})"
                elif V <= 0 or V > 128 or (V % 8) != 0:
                    reason = f"unsupported_V({V})"
                elif P < 1 or P > NT:
                    reason = f"invalid_num_partitions(P={P},NT={NT})"
                elif store_bf16_y and store_fp8:
                    reason = "both_bf16_and_fp8_requested"
                elif k.dtype != torch.bfloat16 or not k.is_cuda or k.device != q.device or not k.is_contiguous() or tuple(k.shape) != (B_sz, T_len, H, K):
                    reason = "unsupported_k"
                elif w.dtype != torch.bfloat16 or not w.is_cuda or w.device != q.device or not w.is_contiguous() or tuple(w.shape) != (B_sz, T_len, HV, K):
                    reason = "unsupported_w"
                elif u.dtype != torch.bfloat16 or not u.is_cuda or u.device != q.device or not u.is_contiguous() or tuple(u.shape) != (B_sz, T_len, HV, V):
                    reason = "unsupported_u"
                elif A.dtype != torch.bfloat16 or not A.is_cuda or A.device != q.device or not A.is_contiguous() or tuple(A.shape) != (B_sz, T_len, HV, 64):
                    reason = "unsupported_A"
                elif (
                    gk.dtype not in (torch.float32, torch.bfloat16)
                    or not gk.is_cuda
                    or gk.device != q.device
                    or not gk.is_contiguous()
                    or tuple(gk.shape) != ((B_sz, NT, HV, K) if gk_is_last_only else (B_sz, T_len, HV, K))
                ):
                    reason = "unsupported_gk"
                elif h0 is not None and (
                    h0.dtype not in (torch.float32, torch.bfloat16)
                    or not h0.is_cuda
                    or h0.device != q.device
                    or not h0.is_contiguous()
                    or tuple(h0.shape) != (B_sz, HV, K, V)
                ):
                    reason = "unsupported_h0"
                elif P >= 2 and (
                    h_init_cp is None
                    or fwd_win_len is None
                    or head_has_weak_fwd is None
                    or h_init_cp.dtype != torch.float32
                    or not h_init_cp.is_cuda
                    or h_init_cp.device != q.device
                    or not h_init_cp.is_contiguous()
                    or tuple(h_init_cp.shape) != (B_sz, P, HV, K, V)
                    or fwd_win_len.dtype != torch.int16
                    or not fwd_win_len.is_cuda
                    or fwd_win_len.device != q.device
                    or not fwd_win_len.is_contiguous()
                    or tuple(fwd_win_len.shape) not in ((B_sz, HV, P), (B_sz * HV, P))
                    or head_has_weak_fwd.dtype != torch.uint8
                    or not head_has_weak_fwd.is_cuda
                    or head_has_weak_fwd.device != q.device
                    or not head_has_weak_fwd.is_contiguous()
                    or tuple(head_has_weak_fwd.shape) not in ((B_sz, HV), (B_sz * HV,))
                ):
                    reason = "unsupported_cp_buffers"
                elif gw is not None and (
                    g0 is None
                    or g0.dtype != torch.bfloat16
                    or not g0.is_cuda
                    or g0.device != q.device
                    or g0.ndim not in (2, 3)
                    or g0.stride(-1) != 1
                    or int(g0.shape[-1]) <= 0
                    or (int(g0.shape[-1]) % 16) != 0
                    or gw.dtype != torch.bfloat16
                    or not gw.is_cuda
                    or gw.device != q.device
                    or gw.ndim not in (2, 3)
                    or gw.stride(-1) != 1
                    or (gb is not None and (gb.dtype not in (torch.float32, torch.bfloat16) or not gb.is_cuda or gb.device != q.device or not gb.is_contiguous() or int(gb.numel()) != HV * V))
                ):
                    reason = "unsupported_lowrank_gate"
                elif (store_bf16_y or store_fp8) and (
                    norm_weight is None
                    or norm_weight.dtype not in (torch.float32, torch.bfloat16)
                    or not norm_weight.is_cuda
                    or norm_weight.device != q.device
                    or not norm_weight.is_contiguous()
                    or int(norm_weight.numel()) != V
                    or (gw is None and out_gate_full is None)
                ):
                    reason = "missing_norm_or_gate_for_store_y"
                elif out_gate_full is not None and (
                    out_gate_full.dtype != torch.bfloat16
                    or not out_gate_full.is_cuda
                    or out_gate_full.device != q.device
                    or out_gate_full.ndim != 4
                    or tuple(out_gate_full.shape) != (B_sz, T_len, HV, V)
                    or out_gate_full.stride(3) != 1
                ):
                    reason = "unsupported_out_gate_full"
                elif store_fp8 and (
                    fp8_scale is None
                    or fp8_scale.dtype != torch.float32
                    or not fp8_scale.is_cuda
                    or fp8_scale.device != q.device
                    or not fp8_scale.is_contiguous()
                    or int(fp8_scale.numel()) < 1
                ):
                    reason = "unsupported_fp8_scale"
                elif (
                    not allow_p1_underfill
                    and cfg.fwd_h_o_rmsnorm_mode == "auto"
                    and (not cfg.fwd_h_o_rmsnorm_require)
                    and P == 1
                ):
                    eff_sm_count = (
                        int(sm_count)
                        if sm_count is not None
                        else int(torch.cuda.get_device_properties(q.device).multi_processor_count)
                    )
                    if (B_sz * HV) < max(32, eff_sm_count // 2):
                        reason = "p1_underfills_sms"

    if reason is not None:
        if cfg.fwd_h_o_rmsnorm_require:
            raise RuntimeError(
                f"GDN2_REQUIRE_CUDA_FWD_H_O_RMSNORM=1 but CUDA fwd_h_o_rmsnorm is ineligible: {reason}"
            )
        return False, reason
    return True, "ok"


def run_cuda_fwd_h_o_rmsnorm(
    *,
    q: Any,
    k: Any,
    w: Any,
    u: Any,
    gk: Any,
    gk_is_last_only: bool,
    A: Any,
    h0: Optional[Any] = None,
    h_init_cp: Optional[Any] = None,
    fwd_win_len: Optional[Any] = None,
    head_has_weak_fwd: Optional[Any] = None,
    norm_weight: Optional[Any] = None,
    norm_eps: float = 1e-6,
    out_gate_full: Optional[Any] = None,
    g0: Optional[Any] = None,
    gw: Optional[Any] = None,
    gb: Optional[Any] = None,
    fp8_scale: Optional[Any] = None,
    fp8_amax_in: Optional[Any] = None,
    fp8_out_row_in: Optional[Any] = None,
    fp8_out_col_in: Optional[Any] = None,
    num_partitions: int = 1,
    scale: Optional[float] = None,
    save_h: bool = False,
    save_v_new: bool = False,
    store_ht: bool = False,
    ht_is_fp32: bool = False,
    save_o_pre: bool = False,
    store_rstd: bool = False,
    store_bf16_y: bool = False,
    store_fp8: bool = False,
    store_fp8_col: bool = False,
) -> FwdHORmsnormResult:
    """Run pure CUDA M4b ``fwd_h_o_rmsnorm``."""
    ext = load_gdn2_cuda_ext()
    K = int(q.shape[-1])
    eff_scale = float(K**-0.5) if scale is None else float(scale)
    (
        h_out,
        v_new_out,
        ht_out,
        o_pre_out,
        rstd_out,
        bf16_y_out,
        fp8_row_res,
        fp8_col_res,
        fp8_amax_res,
    ) = ext.fwd_h_o_rmsnorm(
        q=q,
        k=k,
        w=w,
        u=u,
        gk=gk,
        gk_is_last_only=bool(gk_is_last_only),
        A=A,
        h0=h0,
        h_init_cp=h_init_cp,
        fwd_win_len=fwd_win_len,
        head_has_weak_fwd=head_has_weak_fwd,
        norm_weight=norm_weight,
        norm_eps=float(norm_eps),
        out_gate_full=out_gate_full,
        g0=g0,
        gw=gw,
        gb=gb,
        fp8_scale=fp8_scale,
        fp8_amax_in=fp8_amax_in,
        fp8_out_row_in=fp8_out_row_in,
        fp8_out_col_in=fp8_out_col_in,
        num_partitions=int(num_partitions),
        scale=eff_scale,
        save_h=bool(save_h),
        save_v_new=bool(save_v_new),
        store_ht=bool(store_ht),
        ht_is_fp32=bool(ht_is_fp32),
        save_o_pre=bool(save_o_pre),
        store_rstd=bool(store_rstd),
        store_bf16_y=bool(store_bf16_y),
        store_fp8=bool(store_fp8),
        store_fp8_col=bool(store_fp8_col),
    )
    return FwdHORmsnormResult(
        h=h_out if save_h else None,
        v_new=v_new_out if save_v_new else None,
        ht=ht_out if store_ht else None,
        o_pre=o_pre_out if save_o_pre else None,
        rstd=rstd_out if store_rstd else None,
        bf16_y=bf16_y_out if store_bf16_y else None,
        fp8_row=fp8_row_res if store_fp8 else None,
        fp8_col=fp8_col_res if (store_fp8 and store_fp8_col) else None,
        fp8_amax=fp8_amax_res if store_fp8 else None,
    )


def can_use_cuda_bwd_cp_fused(
    *,
    qg: Any,
    kg: Any,
    w_wy: Any,
    g_last: Any,
    gk_is_last_only: bool,
    Aqk: Any,
    q: Any,
    k: Any,
    v: Any,
    b: Any,
    w_gate: Any,
    g_org: Any,
    Akk: Any,
    h: Any,
    do_tensor: Any,
    A_log: Any,
    dt_bias: Optional[Any] = None,
    dh_init_cp: Optional[Any] = None,
    bwd_win_len: Optional[Any] = None,
    head_has_weak_bwd: Optional[Any] = None,
    num_partitions: int = 1,
) -> Tuple[bool, str]:
    """Fail-closed eligibility check for pure CUDA M1b ``bwd_cp_fused``."""
    cfg = parse_gdn2_cuda_env()
    if cfg.bwd_cp_fused_mode == "0":
        return False, "disabled_by_env(GDN2_CUDA_BWD_CP_FUSED=0)"

    import torch

    reason: str | None = None
    if not torch.cuda.is_available():
        reason = "cuda_unavailable"
    else:
        major, minor = torch.cuda.get_device_capability()
        if (major * 10 + minor) < 80:
            reason = f"unsupported_sm_{major}{minor}"
        elif q.dtype != torch.bfloat16 or not q.is_cuda or not q.is_contiguous() or q.ndim != 4:
            reason = "unsupported_q"
        else:
            B_sz, T_len, H, K = (int(q.shape[0]), int(q.shape[1]), int(q.shape[2]), int(q.shape[3]))
            NT = (T_len + 63) // 64
            P = int(num_partitions)
            if v.ndim != 4:
                reason = "unsupported_v_ndim"
            else:
                HV, V = int(v.shape[2]), int(v.shape[3])
                if B_sz <= 0 or T_len <= 0 or H <= 0 or HV < H or (HV % H) != 0:
                    reason = f"invalid_dims(B={B_sz},T={T_len},H={H},HV={HV})"
                elif K not in (32, 64):
                    reason = f"unsupported_K({K})"
                elif V not in (32, 64, 96, 128):
                    reason = f"unsupported_V({V})"
                elif P < 1 or P > NT:
                    reason = f"invalid_num_partitions(P={P},NT={NT})"
                elif any(
                    t.dtype != torch.bfloat16 or not t.is_cuda or t.device != q.device or not t.is_contiguous() or tuple(t.shape) != (B_sz, T_len, H, K)
                    for t in (k, qg, kg, g_org)
                ):
                    reason = "unsupported_k_qg_kg_or_g_org"
                elif w_wy.dtype != torch.bfloat16 or not w_wy.is_cuda or w_wy.device != q.device or not w_wy.is_contiguous() or tuple(w_wy.shape) != (B_sz, T_len, HV, K):
                    reason = "unsupported_w_wy"
                elif v.dtype != torch.bfloat16 or not v.is_cuda or v.device != q.device or not v.is_contiguous() or tuple(v.shape[:2]) != (B_sz, T_len):
                    reason = "unsupported_v"
                elif do_tensor.dtype != torch.bfloat16 or not do_tensor.is_cuda or do_tensor.device != q.device or not do_tensor.is_contiguous() or tuple(do_tensor.shape) != (B_sz, T_len, HV, V):
                    reason = "unsupported_do"
                elif h.dtype != torch.bfloat16 or not h.is_cuda or h.device != q.device or not h.is_contiguous() or tuple(h.shape) != (B_sz, NT, HV, K, V):
                    reason = "unsupported_h"
                elif b.dtype != torch.bfloat16 or not b.is_cuda or b.device != q.device or b.ndim != 4 or tuple(b.shape) != (B_sz, T_len, H, K) or b.stride(3) != 1 or b.stride(2) != K:
                    reason = "unsupported_b"
                elif w_gate.dtype != torch.bfloat16 or not w_gate.is_cuda or w_gate.device != q.device or w_gate.ndim != 4 or tuple(w_gate.shape) != (B_sz, T_len, HV, V) or w_gate.stride(3) != 1 or w_gate.stride(2) != V:
                    reason = "unsupported_w_gate"
                elif (
                    g_last.dtype not in (torch.float32, torch.bfloat16)
                    or not g_last.is_cuda
                    or g_last.device != q.device
                    or not g_last.is_contiguous()
                    or g_last.ndim != 4
                    or int(g_last.shape[0]) != B_sz
                    or int(g_last.shape[1]) != (NT if gk_is_last_only else T_len)
                    or int(g_last.shape[2]) not in (H, HV)
                    or int(g_last.shape[3]) != K
                ):
                    reason = "unsupported_g_last"
                elif Aqk.dtype != torch.bfloat16 or not Aqk.is_cuda or Aqk.device != q.device or not Aqk.is_contiguous() or Aqk.ndim != 4 or int(Aqk.shape[0]) != B_sz or int(Aqk.shape[1]) != T_len or int(Aqk.shape[2]) not in (H, HV) or int(Aqk.shape[3]) != 64:
                    reason = "unsupported_Aqk"
                elif Akk.dtype != torch.bfloat16 or not Akk.is_cuda or Akk.device != q.device or not Akk.is_contiguous() or Akk.ndim != 4 or int(Akk.shape[0]) != B_sz or int(Akk.shape[1]) != T_len or int(Akk.shape[2]) not in (H, HV) or int(Akk.shape[3]) != 64:
                    reason = "unsupported_Akk"
                elif A_log.dtype not in (torch.float32, torch.bfloat16) or not A_log.is_cuda or A_log.device != q.device or not A_log.is_contiguous() or int(A_log.numel()) != H:
                    reason = "unsupported_A_log"
                elif dt_bias is not None and (dt_bias.dtype not in (torch.float32, torch.bfloat16) or not dt_bias.is_cuda or dt_bias.device != q.device or not dt_bias.is_contiguous() or int(dt_bias.numel()) != H * K):
                    reason = "unsupported_dt_bias"
                elif dh_init_cp is not None and (
                    dh_init_cp.dtype not in (torch.float32, torch.bfloat16)
                    or not dh_init_cp.is_cuda
                    or dh_init_cp.device != q.device
                    or not dh_init_cp.is_contiguous()
                    or tuple(dh_init_cp.shape) != (B_sz, P, HV, K, V)
                ):
                    reason = "unsupported_dh_init_cp"
                elif (bwd_win_len is not None) and (
                    head_has_weak_bwd is None
                    or bwd_win_len.dtype != torch.int16
                    or not bwd_win_len.is_cuda
                    or bwd_win_len.device != q.device
                    or not bwd_win_len.is_contiguous()
                    or tuple(bwd_win_len.shape) not in ((B_sz, HV, P), (B_sz * HV, P))
                    or head_has_weak_bwd.dtype != torch.uint8
                    or not head_has_weak_bwd.is_cuda
                    or head_has_weak_bwd.device != q.device
                    or not head_has_weak_bwd.is_contiguous()
                    or tuple(head_has_weak_bwd.shape) not in ((B_sz, HV), (B_sz * HV,))
                ):
                    reason = "unsupported_bwd_win_len"

    if reason is not None:
        if cfg.bwd_cp_fused_require:
            raise RuntimeError(
                f"GDN2_REQUIRE_CUDA_BWD_CP_FUSED=1 but CUDA bwd_cp_fused is ineligible: {reason}"
            )
        return False, reason
    return True, "ok"


def run_cuda_bwd_cp_fused(
    *,
    qg: Any,
    kg: Any,
    w_wy: Any,
    g_last: Any,
    gk_is_last_only: bool,
    Aqk: Any,
    q: Any,
    k: Any,
    v: Any,
    b: Any,
    w_gate: Any,
    g_org: Any,
    Akk: Any,
    h: Any,
    do_tensor: Any,
    A_log: Any,
    dt_bias: Optional[Any] = None,
    dh_init_cp: Optional[Any] = None,
    bwd_win_len: Optional[Any] = None,
    head_has_weak_bwd: Optional[Any] = None,
    num_partitions: int = 1,
    scale: Optional[float] = None,
    use_lower_bound: bool = False,
    lower_bound: float = -5.0,
    b_scale: float = 1.0,
    fuse_bw_sigmoid: bool = True,
    fuse_w_sigmoid: bool = True,
    need_dh0: bool = False,
) -> BwdCpFusedResult:
    """Run pure CUDA M1b ``bwd_cp_fused``."""
    ext = load_gdn2_cuda_ext()
    K = int(q.shape[-1])
    eff_scale = float(K**-0.5) if scale is None else float(scale)
    dq, dk, dv_out, db, dw_gate, dg_org, dA_log_f32, dt_bias_f32, dh0 = ext.bwd_cp_fused(
        qg=qg,
        kg=kg,
        w_wy=w_wy,
        g_last=g_last,
        gk_is_last_only=bool(gk_is_last_only),
        Aqk=Aqk,
        q=q,
        k=k,
        v=v,
        b=b,
        w_gate=w_gate,
        g_org=g_org,
        Akk=Akk,
        h=h,
        do_tensor=do_tensor,
        A_log=A_log,
        dt_bias=dt_bias,
        dh_init_cp=dh_init_cp,
        bwd_win_len=bwd_win_len,
        head_has_weak_bwd=head_has_weak_bwd,
        num_partitions=int(num_partitions),
        scale=eff_scale,
        use_lower_bound=bool(use_lower_bound),
        lower_bound=float(lower_bound),
        b_scale=float(b_scale),
        fuse_bw_sigmoid=bool(fuse_bw_sigmoid),
        fuse_w_sigmoid=bool(fuse_w_sigmoid),
        need_dh0=bool(need_dh0),
    )
    dA_log = dA_log_f32.to(A_log.dtype).view_as(A_log)
    dt_bias_grad = None if dt_bias is None else dt_bias_f32.to(dt_bias.dtype).view_as(dt_bias)
    return BwdCpFusedResult(
        dq=dq,
        dk=dk,
        dv=dv_out,
        db=db,
        dw_gate=dw_gate,
        dg_org=dg_org,
        dA_log=dA_log,
        dt_bias=dt_bias_grad,
        dh0=dh0 if need_dh0 else None,
    )
