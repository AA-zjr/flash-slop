"""Wave 23: TileLang 0.1.16 fused W=4 causal depthwise ShortConv1d + SiLU + QK-L2Norm kernels.

Accelerates GDN-2's dominant training conv+norm shape (``W == 4, T >= 64, K in (64, 128),
V == 128, H == HV, BF16`` contiguous inputs/outputs):

1. Forward (``qkv_conv_silu_l2norm_w4_fwd_tl``):
   - ``BT = 64, BD = 128, threads = 256`` (packing 2 Q-heads or 2 K-heads when ``K == 64``,
     or 1 Q/K/V head when ``K == 128``).
   - Loads ``(64 + 3) x 128`` BF16 rows (``17,152 B``) ONCE into Shared Memory ``s_x``,
     cutting global/L2 row loads 3.82x vs 4 separate tap loads and reducing CTA count 4x vs ``BT=16``.
   - Uses a ``16 x 128`` FP32 SMEM staging buffer for Q/K L2Norm (``~28.4 KiB`` total SMEM
     <= ``32 KiB`` -> 3 concurrent CTAs/SM = 24 warps/SM on L40S/RTX 5090; V-heads bypass
     L2Norm and stream directly in a single ``64 x 128`` pass).

2. Backward (``qkv_conv_silu_l2norm_w4_bwd_tl``):
   - ``G_TOKENS = 256`` tokens/CTA (``8`` sliding steps of ``32`` tokens, ``BD = 128, threads = 256``).
   - Eliminates the 67-step serial token-by-token global load/store loop in Triton's
     ``_qkv_conv_silu_l2norm_bwd_w4_fused_kernel`` while keeping FULL FP32 ``s_dpre`` in SMEM
     (``40.0 KiB`` total SMEM <= ``48 KiB`` -> 2 concurrent CTAs/SM) with ZERO redundant
     ``x``/``dy`` loads and ZERO redundant ``dpre`` recomputation across steps inside a CTA.

TileLang 0.1.16 compliance:
- NO PEP 563 future-annotations import (breaks TileLang AST annotation parsing).
- Lazy ``T: Any = None`` bound inside ``_get_tilelang()``.
- ``T.serial`` strictly OUTSIDE ``T.Parallel``; no 1D fragment SMEM RMW races.
- Distinct ``@T.prim_func`` signatures when optional buffers are omitted (no aliased dummy args).
- Every ``T.dynamic`` symbol bound in tensor shapes; ``--maxrregcount=128``, ``LOCAL == 0``.
"""

import functools
import os
import re
import subprocess
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch

_VALID_ENABLE_MODES = frozenset({"auto", "0", "1"})
_VALID_BOOL_FLAGS = frozenset({"0", "1"})

_TILELANG_MOD: Any = None
_TILELANG_CHECKED: bool = False
_TILELANG_IMPORT_ERR: Optional[str] = None
T: Any = None

_TILELANG_CONV_NORM_STATS: Dict[str, Any] = {
    "fwd_hits": 0,
    "fwd_fallbacks": 0,
    "bwd_hits": 0,
    "bwd_fallbacks": 0,
    "bwd_fp8_hits": 0,
    "bwd_fp8_fallbacks": 0,
    "last_fallback_reason": None,
}

_FWD_BT = 64
_BWD_G_TOKENS = 256
_CONV_BD = 128
_THREADS = 256


def get_tilelang_conv_norm_stats(reset: bool = False) -> Dict[str, Any]:
    """Return (and optionally reset) Wave 23 TileLang conv-norm hit/fallback counters."""
    stats = dict(_TILELANG_CONV_NORM_STATS)
    if reset:
        _TILELANG_CONV_NORM_STATS["fwd_hits"] = 0
        _TILELANG_CONV_NORM_STATS["fwd_fallbacks"] = 0
        _TILELANG_CONV_NORM_STATS["bwd_hits"] = 0
        _TILELANG_CONV_NORM_STATS["bwd_fallbacks"] = 0
        _TILELANG_CONV_NORM_STATS["bwd_fp8_hits"] = 0
        _TILELANG_CONV_NORM_STATS["bwd_fp8_fallbacks"] = 0
        _TILELANG_CONV_NORM_STATS["last_fallback_reason"] = None
    return stats


def record_tilelang_conv_norm_hit(kind: str) -> None:
    if kind == "fwd":
        _TILELANG_CONV_NORM_STATS["fwd_hits"] += 1
    elif kind == "bwd":
        _TILELANG_CONV_NORM_STATS["bwd_hits"] += 1
    elif kind == "bwd_fp8":
        _TILELANG_CONV_NORM_STATS["bwd_fp8_hits"] += 1
    else:
        raise ValueError(f"Unknown tilelang conv_norm hit kind={kind!r}")


def record_tilelang_conv_norm_fallback(kind: str, reason: str) -> None:
    if kind == "fwd":
        _TILELANG_CONV_NORM_STATS["fwd_fallbacks"] += 1
    elif kind == "bwd":
        _TILELANG_CONV_NORM_STATS["bwd_fallbacks"] += 1
    elif kind == "bwd_fp8":
        _TILELANG_CONV_NORM_STATS["bwd_fp8_fallbacks"] += 1
    else:
        raise ValueError(f"Unknown tilelang conv_norm fallback kind={kind!r}")
    _TILELANG_CONV_NORM_STATS["last_fallback_reason"] = str(reason)


def _get_tilelang():
    """Lazily import ``tilelang`` once; return module or None."""
    global _TILELANG_MOD, _TILELANG_CHECKED, _TILELANG_IMPORT_ERR, T
    if not _TILELANG_CHECKED:
        _TILELANG_CHECKED = True
        try:
            import tilelang  # type: ignore[import-not-found]
            import tilelang.language as _T  # type: ignore[import-not-found]
            _TILELANG_MOD = tilelang
            T = _T
            _TILELANG_IMPORT_ERR = None
        except Exception as exc:
            _TILELANG_MOD = None
            T = None
            _TILELANG_IMPORT_ERR = f"{type(exc).__name__}: {exc}"
    return _TILELANG_MOD


def is_tilelang_available() -> bool:
    return _get_tilelang() is not None


def get_tilelang_import_error() -> Optional[str]:
    _get_tilelang()
    return _TILELANG_IMPORT_ERR


def validate_tilelang_conv_norm_env() -> Tuple[str, bool]:
    """Fail-closed validation of Wave 23 TileLang conv-norm env vars."""
    mode = os.environ.get("GDN2_TILELANG_CONV_NORM", "auto").strip().lower()
    if mode not in _VALID_ENABLE_MODES:
        raise RuntimeError(
            f"GDN2_TILELANG_CONV_NORM must be one of {sorted(_VALID_ENABLE_MODES)}, got {mode!r}"
        )
    req_raw = os.environ.get("GDN2_REQUIRE_TILELANG_CONV_NORM", "0").strip()
    if req_raw not in _VALID_BOOL_FLAGS:
        raise RuntimeError(
            f"GDN2_REQUIRE_TILELANG_CONV_NORM must be '0' or '1', got {req_raw!r}"
        )
    require = req_raw == "1"
    if require and mode == "0":
        raise RuntimeError(
            "GDN2_REQUIRE_TILELANG_CONV_NORM=1 conflicts with GDN2_TILELANG_CONV_NORM=0"
        )
    return mode, require


def _dtype_to_str(dt: torch.dtype) -> str:
    if dt == torch.bfloat16:
        return "bfloat16"
    if dt == torch.float32:
        return "float32"
    raise RuntimeError(f"Unsupported TileLang conv_norm dtype: {dt}")


def can_use_tilelang_conv_norm(
    *,
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    prefix: Optional[torch.Tensor],
    num_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    pack_qk2_enabled: bool = True,
    is_backward: bool = False,
    want_single_pass: bool = True,
    dq: Optional[torch.Tensor] = None,
    dk: Optional[torch.Tensor] = None,
    dv: Optional[torch.Tensor] = None,
) -> Tuple[bool, str]:
    """Check whether Wave 23 TileLang conv-norm kernel can service this call."""
    mode, require = validate_tilelang_conv_norm_env()
    if mode == "0":
        return False, "disabled"

    reason: Optional[str] = None
    if is_backward and not want_single_pass:
        reason = "bwd_single_pass_disabled"
    elif not is_tilelang_available():
        reason = f"tilelang_unavailable ({get_tilelang_import_error()})"
    elif not x.is_cuda:
        reason = "non_cuda"
    elif x.ndim != 3:
        reason = f"unsupported_x_ndim={x.ndim}"
    elif x.dtype != torch.bfloat16:
        reason = f"unsupported_x_dtype={x.dtype}"
    elif not x.is_contiguous():
        reason = f"x_non_contiguous(stride={tuple(x.stride())},shape={tuple(x.shape)})"
    else:
        B, T_len, C = x.shape
        expected_c = 2 * num_heads * head_k_dim + num_v_heads * head_v_dim
        if B <= 0 or T_len < 64:
            reason = f"unsupported_BT_shape=(B={B},T={T_len})"
        elif C != expected_c:
            reason = f"channel_mismatch(C={C},expected={expected_c})"
        elif weight.ndim != 2 or weight.shape[0] != C or weight.shape[1] != 4:
            reason = f"unsupported_weight_shape={tuple(weight.shape)}"
        elif not weight.is_cuda or not weight.is_contiguous() or weight.dtype not in (torch.bfloat16, torch.float32):
            reason = f"unsupported_weight(dtype={weight.dtype},contig={weight.is_contiguous()},cuda={weight.is_cuda})"
        elif head_k_dim not in (64, 128):
            reason = f"unsupported_K={head_k_dim}"
        elif head_v_dim != 128:
            reason = f"unsupported_V={head_v_dim}"
        elif num_heads <= 0 or num_heads != num_v_heads:
            reason = f"unsupported_heads(H={num_heads},HV={num_v_heads})"
        elif head_k_dim == 64 and (num_heads % 2) != 0:
            reason = f"odd_H_for_K64(H={num_heads})"
        elif head_k_dim == 64 and not pack_qk2_enabled:
            reason = "pack_qk2_disabled"
        elif bias is not None and (
            not bias.is_cuda
            or not bias.is_contiguous()
            or bias.ndim != 1
            or bias.shape[0] != C
            or bias.dtype not in (torch.bfloat16, torch.float32)
        ):
            reason = f"unsupported_bias(shape={tuple(bias.shape)},dtype={bias.dtype},contig={bias.is_contiguous()})"
        elif prefix is not None and (
            prefix.requires_grad
            or not prefix.is_cuda
            or not prefix.is_contiguous()
            or prefix.dtype != torch.bfloat16
            or prefix.shape != (B, 3, C)
        ):
            reason = (
                f"unsupported_prefix(shape={tuple(prefix.shape)},dtype={prefix.dtype},"
                f"contig={prefix.is_contiguous()},req_grad={prefix.requires_grad})"
            )
        elif is_backward:
            for nm, g_t in (("dq", dq), ("dk", dk), ("dv", dv)):
                if g_t is None or not g_t.is_cuda or g_t.dtype != torch.bfloat16 or not g_t.is_contiguous():
                    reason = f"unsupported_{nm}"
                    break
        if reason is None:
            smem_optin = int(getattr(torch.cuda.get_device_properties(x.device), "shared_memory_per_block_optin", 0))
            if smem_optin < 48 * 1024:
                reason = f"smem_optin_too_small={smem_optin}"

    if reason is not None:
        if require:
            raise RuntimeError(
                f"GDN2_REQUIRE_TILELANG_CONV_NORM=1 but TileLang conv_norm is ineligible: {reason}"
            )
        return False, reason

    return True, "ok"


@functools.lru_cache(maxsize=64)
def _get_compiled_fwd_kernel(
    H: int,
    K: int,
    V: int,
    w_dtype_str: str,
    b_dtype_str: str,
    has_prefix: bool,
    has_bias: bool,
    is_even_t: bool,
):
    """Build & cache the Wave 23 TileLang W=4 conv+SiLU+QK-L2Norm forward kernel."""
    tilelang = _get_tilelang()
    if tilelang is None or T is None:
        raise RuntimeError(f"tilelang is not installed: {get_tilelang_import_error()}")

    dtype_map = {
        "bfloat16": T.bfloat16,
        "float32": T.float32,
    }
    _dtype = T.bfloat16
    _w_dtype = dtype_map[w_dtype_str]
    _b_dtype = dtype_map[b_dtype_str]

    _H = int(H)
    _HV = int(H)
    _K = int(K)
    _V = int(V)
    _BT = _FWD_BT
    _BD = _CONV_BD
    _threads = _THREADS
    _H_BLK = (_H // 2) if (_K == 64) else _H
    _GRID_HEADS = 2 * _H_BLK + _HV
    _HK = _H * _K
    _HVV = _HV * _V
    _C = 2 * _HK + _HVV
    _HAS_PREFIX = bool(has_prefix)
    _HAS_BIAS = bool(has_bias)
    _IS_EVEN_T = bool(is_even_t)

    pass_cfg: Dict[Any, Any] = {
        tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
        tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
        tilelang.PassConfigKey.TL_DEVICE_COMPILE_FLAGS: ["--maxrregcount=128"],
    }

    @tilelang.jit(pass_configs=pass_cfg)
    def _build():
        B_d, T_d = T.dynamic("B, T")
        x_s = (B_d, T_d, _C)
        pre_s = (B_d, 3, _C)
        w_s = (_C, 4)
        b_s = (_C,)
        qk_s = (B_d, T_d, _HK)
        v_s = (B_d, T_d, _HVV)

        @T.macro
        def _fwd_body(x, pre, weight, bias, q_flat, k_flat, v_flat, eps):
            with T.Kernel(T.ceildiv(T_d, _BT), B_d * _GRID_HEADS, threads=_threads) as (i_t, i_bsh):
                i_b = i_bsh // _GRID_HEADS
                i_sh = i_bsh % _GRID_HEADS
                t_s = i_t * _BT
                ch_base = i_sh * _BD

                # Total SMEM: 17152 + 8192 + 2048 + 512 + 1024 + 128 = 29,056 B (28.375 KiB <= 32 KiB)
                s_x = T.alloc_shared((67, _BD), _dtype)
                s_u = T.alloc_shared((16, _BD), T.float32)
                s_w = T.alloc_shared((4, _BD), T.float32)
                s_b = T.alloc_shared((_BD,), T.float32)
                s_part = T.alloc_shared((16, 16), T.float32)
                s_rstd = T.alloc_shared((16, 2), T.float32)
                f_ss = T.alloc_fragment((16, 16), T.float32)

                for c, tap in T.Parallel(_BD, 4):
                    s_w[tap, c] = T.cast(weight[ch_base + c, tap], T.float32)

                if _HAS_BIAS:
                    for tid in T.Parallel(_threads):
                        if tid < _BD:
                            s_b[tid] = T.cast(bias[ch_base + tid], T.float32)
                else:
                    for tid in T.Parallel(_threads):
                        if tid < _BD:
                            s_b[tid] = 0.0

                # Load 3 halo rows s_x[0..2] from previous tokens or prefix/zero
                for r_h, c in T.Parallel(4, _BD):
                    if r_h < 3:
                        src_t = t_s + r_h - 3
                        if src_t >= 0:
                            s_x[r_h, c] = x[i_b, src_t, ch_base + c]
                        else:
                            if _HAS_PREFIX:
                                s_x[r_h, c] = pre[i_b, src_t + 3, ch_base + c]
                            else:
                                s_x[r_h, c] = T.cast(0, _dtype)

                # Load 64 main rows s_x[3..66] ONCE
                if _IS_EVEN_T:
                    for r, c in T.Parallel(_BT, _BD):
                        s_x[r + 3, c] = x[i_b, t_s + r, ch_base + c]
                else:
                    for r, c in T.Parallel(_BT, _BD):
                        if (t_s + r) < T_d:
                            s_x[r + 3, c] = x[i_b, t_s + r, ch_base + c]
                        else:
                            s_x[r + 3, c] = T.cast(0, _dtype)
                T.sync_threads()

                if i_sh < 2 * _H_BLK:
                    # Q and K blocks: 4 sub-tiles of 16 rows for exact per-head L2Norm
                    # kernel-discipline: allow(E_TL_SIMT_MATMUL) elementwise conv+SiLU and per-row sum-of-squares reduction, not a matmul
                    for sub in T.serial(4):
                        r0 = sub * 16
                        for r, c in T.Parallel(16, _BD):
                            valid_r = True if _IS_EVEN_T else ((t_s + r0 + r) < T_d)
                            z = (
                                s_b[c]
                                + s_w[0, c] * T.cast(s_x[r0 + r + 0, c], T.float32)
                                + s_w[1, c] * T.cast(s_x[r0 + r + 1, c], T.float32)
                                + s_w[2, c] * T.cast(s_x[r0 + r + 2, c], T.float32)
                                + s_w[3, c] * T.cast(s_x[r0 + r + 3, c], T.float32)
                            )
                            s_u[r, c] = T.if_then_else(valid_r, z * T.sigmoid(z), 0.0)
                        T.sync_threads()

                        for r, g16 in T.Parallel(16, 16):
                            f_ss[r, g16] = 0.0
                        for c_loc in T.serial(8):
                            for r, g16 in T.Parallel(16, 16):
                                u_v = s_u[r, g16 * 8 + c_loc]
                                f_ss[r, g16] = f_ss[r, g16] + u_v * u_v
                        for r, g16 in T.Parallel(16, 16):
                            s_part[r, g16] = f_ss[r, g16]
                        T.sync_threads()

                        if _K == 64:
                            for tid in T.Parallel(_threads):
                                if tid < 32:
                                    rr = tid // 2
                                    hh = tid % 2
                                    hb = hh * 8
                                    ss = (
                                        s_part[rr, hb + 0] + s_part[rr, hb + 1]
                                        + s_part[rr, hb + 2] + s_part[rr, hb + 3]
                                        + s_part[rr, hb + 4] + s_part[rr, hb + 5]
                                        + s_part[rr, hb + 6] + s_part[rr, hb + 7]
                                    )
                                    s_rstd[rr, hh] = T.rsqrt(ss + eps)
                        else:
                            for tid in T.Parallel(_threads):
                                if tid < 16:
                                    ss = (
                                        s_part[tid, 0] + s_part[tid, 1] + s_part[tid, 2] + s_part[tid, 3]
                                        + s_part[tid, 4] + s_part[tid, 5] + s_part[tid, 6] + s_part[tid, 7]
                                        + s_part[tid, 8] + s_part[tid, 9] + s_part[tid, 10] + s_part[tid, 11]
                                        + s_part[tid, 12] + s_part[tid, 13] + s_part[tid, 14] + s_part[tid, 15]
                                    )
                                    s_rstd[tid, 0] = T.rsqrt(ss + eps)
                        T.sync_threads()

                        if i_sh < _H_BLK:
                            q_col = i_sh * _BD
                            if _IS_EVEN_T:
                                for r, c in T.Parallel(16, _BD):
                                    if _K == 64:
                                        q_flat[i_b, t_s + r0 + r, q_col + c] = T.cast(
                                            s_u[r, c] * s_rstd[r, c // 64], _dtype
                                        )
                                    else:
                                        q_flat[i_b, t_s + r0 + r, q_col + c] = T.cast(
                                            s_u[r, c] * s_rstd[r, 0], _dtype
                                        )
                            else:
                                for r, c in T.Parallel(16, _BD):
                                    if (t_s + r0 + r) < T_d:
                                        if _K == 64:
                                            q_flat[i_b, t_s + r0 + r, q_col + c] = T.cast(
                                                s_u[r, c] * s_rstd[r, c // 64], _dtype
                                            )
                                        else:
                                            q_flat[i_b, t_s + r0 + r, q_col + c] = T.cast(
                                                s_u[r, c] * s_rstd[r, 0], _dtype
                                            )
                        else:
                            k_col = (i_sh - _H_BLK) * _BD
                            if _IS_EVEN_T:
                                for r, c in T.Parallel(16, _BD):
                                    if _K == 64:
                                        k_flat[i_b, t_s + r0 + r, k_col + c] = T.cast(
                                            s_u[r, c] * s_rstd[r, c // 64], _dtype
                                        )
                                    else:
                                        k_flat[i_b, t_s + r0 + r, k_col + c] = T.cast(
                                            s_u[r, c] * s_rstd[r, 0], _dtype
                                        )
                            else:
                                for r, c in T.Parallel(16, _BD):
                                    if (t_s + r0 + r) < T_d:
                                        if _K == 64:
                                            k_flat[i_b, t_s + r0 + r, k_col + c] = T.cast(
                                                s_u[r, c] * s_rstd[r, c // 64], _dtype
                                            )
                                        else:
                                            k_flat[i_b, t_s + r0 + r, k_col + c] = T.cast(
                                                s_u[r, c] * s_rstd[r, 0], _dtype
                                            )
                        T.sync_threads()
                else:
                    # V blocks: single 64x128 fused conv + SiLU + coalesced store (no L2Norm)
                    v_col = (i_sh - 2 * _H_BLK) * _BD
                    if _IS_EVEN_T:
                        for r, c in T.Parallel(_BT, _BD):
                            z = (
                                s_b[c]
                                + s_w[0, c] * T.cast(s_x[r + 0, c], T.float32)
                                + s_w[1, c] * T.cast(s_x[r + 1, c], T.float32)
                                + s_w[2, c] * T.cast(s_x[r + 2, c], T.float32)
                                + s_w[3, c] * T.cast(s_x[r + 3, c], T.float32)
                            )
                            v_flat[i_b, t_s + r, v_col + c] = T.cast(z * T.sigmoid(z), _dtype)
                    else:
                        for r, c in T.Parallel(_BT, _BD):
                            if (t_s + r) < T_d:
                                z = (
                                    s_b[c]
                                    + s_w[0, c] * T.cast(s_x[r + 0, c], T.float32)
                                    + s_w[1, c] * T.cast(s_x[r + 1, c], T.float32)
                                    + s_w[2, c] * T.cast(s_x[r + 2, c], T.float32)
                                    + s_w[3, c] * T.cast(s_x[r + 3, c], T.float32)
                                )
                                v_flat[i_b, t_s + r, v_col + c] = T.cast(z * T.sigmoid(z), _dtype)

        if _HAS_PREFIX and _HAS_BIAS:
            @T.prim_func
            def qkv_conv_silu_l2norm_w4_fwd_tl(
                x: T.Tensor(x_s, _dtype),
                pre: T.Tensor(pre_s, _dtype),
                weight: T.Tensor(w_s, _w_dtype),
                bias: T.Tensor(b_s, _b_dtype),
                q_flat: T.Tensor(qk_s, _dtype),
                k_flat: T.Tensor(qk_s, _dtype),
                v_flat: T.Tensor(v_s, _dtype),
                eps: T.float32,
            ):
                _fwd_body(x, pre, weight, bias, q_flat, k_flat, v_flat, eps)

            return qkv_conv_silu_l2norm_w4_fwd_tl
        elif _HAS_PREFIX and not _HAS_BIAS:
            @T.prim_func
            def qkv_conv_silu_l2norm_w4_fwd_tl(
                x: T.Tensor(x_s, _dtype),
                pre: T.Tensor(pre_s, _dtype),
                weight: T.Tensor(w_s, _w_dtype),
                q_flat: T.Tensor(qk_s, _dtype),
                k_flat: T.Tensor(qk_s, _dtype),
                v_flat: T.Tensor(v_s, _dtype),
                eps: T.float32,
            ):
                _fwd_body(x, pre, weight, weight, q_flat, k_flat, v_flat, eps)

            return qkv_conv_silu_l2norm_w4_fwd_tl
        elif not _HAS_PREFIX and _HAS_BIAS:
            @T.prim_func
            def qkv_conv_silu_l2norm_w4_fwd_tl(
                x: T.Tensor(x_s, _dtype),
                weight: T.Tensor(w_s, _w_dtype),
                bias: T.Tensor(b_s, _b_dtype),
                q_flat: T.Tensor(qk_s, _dtype),
                k_flat: T.Tensor(qk_s, _dtype),
                v_flat: T.Tensor(v_s, _dtype),
                eps: T.float32,
            ):
                _fwd_body(x, x, weight, bias, q_flat, k_flat, v_flat, eps)

            return qkv_conv_silu_l2norm_w4_fwd_tl
        else:
            @T.prim_func
            def qkv_conv_silu_l2norm_w4_fwd_tl(
                x: T.Tensor(x_s, _dtype),
                weight: T.Tensor(w_s, _w_dtype),
                q_flat: T.Tensor(qk_s, _dtype),
                k_flat: T.Tensor(qk_s, _dtype),
                v_flat: T.Tensor(v_s, _dtype),
                eps: T.float32,
            ):
                _fwd_body(x, x, weight, weight, q_flat, k_flat, v_flat, eps)

            return qkv_conv_silu_l2norm_w4_fwd_tl

    return _build()


@functools.lru_cache(maxsize=64)
def _get_compiled_bwd_kernel(
    H: int,
    K: int,
    V: int,
    w_dtype_str: str,
    b_dtype_str: str,
    has_prefix: bool,
    has_bias: bool,
    has_dx: bool,
    has_dw: bool,
    has_db: bool,
    fp8_out: bool = False,
    amax_mode: str = "i32",
):
    """Build & cache the Wave 23 TileLang W=4 conv+SiLU+QK-L2Norm backward kernel.

    Wave 27 ``fp8_out=True``: instead of writing BF16 ``dx`` (160 MiB @ T=16K, C=5120) and
    re-reading it in TE ``cast_transpose`` (BF16 -> E5M2 row + col + amax), the epilogue writes
    Delayed-Scaling E5M2 rowwise ``dx_row[B, T, C]`` directly from registers, a transposed
    colwise ``dx_col[C, B, T]`` through a bank-swizzled reuse of ``s_dy`` (0 extra SMEM), and one
    ``atomicMax`` of the CTA amax.  Values are rounded through BF16 first, so bytes match TE's
    ``cast_transpose`` of the BF16 ``dx`` exactly.
    """
    tilelang = _get_tilelang()
    if tilelang is None or T is None:
        raise RuntimeError(f"tilelang is not installed: {get_tilelang_import_error()}")

    dtype_map = {
        "bfloat16": T.bfloat16,
        "float32": T.float32,
    }
    _dtype = T.bfloat16
    _w_dtype = dtype_map[w_dtype_str]
    _b_dtype = dtype_map[b_dtype_str]

    _H = int(H)
    _HV = int(H)
    _K = int(K)
    _V = int(V)
    _BD = _CONV_BD
    _G_TOKENS = _BWD_G_TOKENS
    _N_STEPS = _G_TOKENS // 32  # 8 sliding steps of 32 tokens = 256 tokens/CTA
    _threads = _THREADS
    _H_BLK = (_H // 2) if (_K == 64) else _H
    _GRID_HEADS = 2 * _H_BLK + _HV
    _HK = _H * _K
    _HVV = _HV * _V
    _C = 2 * _HK + _HVV
    _HAS_PREFIX = bool(has_prefix)
    _HAS_BIAS = bool(has_bias)
    _HAS_DX = bool(has_dx)
    _HAS_DW = bool(has_dw)
    _HAS_DB = bool(has_db)
    _HAS_PARTIAL = _HAS_DW or _HAS_DB

    _FP8_OUT = bool(fp8_out)
    _fp8_dtype = "float8_e5m2"
    _FP8_MAX = 57344.0
    if amax_mode not in ("i32", "f32"):
        raise ValueError(f"amax_mode must be 'i32' or 'f32', got {amax_mode!r}")
    _AMAX_I32 = amax_mode == "i32"

    if _HAS_DB and not _HAS_BIAS:
        raise ValueError("has_db=True requires has_bias=True")
    if not (_HAS_DX or _HAS_DW or _HAS_DB):
        raise ValueError("At least one of has_dx, has_dw, has_db must be True")
    if _FP8_OUT and not (_HAS_DX and _HAS_DW):
        raise ValueError("fp8_out=True requires has_dx=True and has_dw=True (training signature)")

    pass_cfg: Dict[Any, Any] = {
        tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
        tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
        tilelang.PassConfigKey.TL_DEVICE_COMPILE_FLAGS: ["--maxrregcount=128"],
    }

    @tilelang.jit(pass_configs=pass_cfg)
    def _build():
        if _HAS_PARTIAL:
            B_d, T_d, NG_d = T.dynamic("B, T, NG")
            grid_x = NG_d
            dw_s = (B_d, NG_d, _C, 4)
            db_s = (B_d, NG_d, _C)
        else:
            B_d, T_d = T.dynamic("B, T")
            grid_x = T.ceildiv(T_d, _G_TOKENS)
            dw_s = (B_d, 1, _C, 4)
            db_s = (B_d, 1, _C)

        x_s = (B_d, T_d, _C)
        pre_s = (B_d, 3, _C)
        w_s = (_C, 4)
        b_s = (_C,)
        qk_s = (B_d, T_d, _HK)
        v_s = (B_d, T_d, _HVV)
        dxc_s = (_C, B_d, T_d)

        @T.macro
        def _bwd_body(
            x,
            pre,
            weight,
            bias,
            dq_flat,
            dk_flat,
            dv_flat,
            dx,
            dw_partial,
            db_partial,
            eps,
            dx_col,
            fp8_scale,
            amax_buf,
        ):
            with T.Kernel(grid_x, B_d * _GRID_HEADS, threads=_threads) as (i_g, i_bsh):
                i_b = i_bsh // _GRID_HEADS
                i_sh = i_bsh % _GRID_HEADS
                t_cta = i_g * _G_TOKENS
                ch_base = i_sh * _BD

                # Total SMEM: 9728 + 8192 + 17920 + 2048 + 512 + 1024 + 1024 + 256 + 256 = 40,960 B (40.0 KiB <= 48 KiB)
                s_x = T.alloc_shared((38, _BD), _dtype)
                s_dy = T.alloc_shared((32, _BD), _dtype)
                s_dpre = T.alloc_shared((35, _BD), T.float32)
                s_w = T.alloc_shared((4, _BD), T.float32)
                s_b = T.alloc_shared((_BD,), T.float32)
                s_part_ss = T.alloc_shared((32, 8), T.float32)
                s_part_dot = T.alloc_shared((32, 8), T.float32)
                s_rstd = T.alloc_shared((32, 2), T.float32)
                s_c3 = T.alloc_shared((32, 2), T.float32)

                f_dsilu = T.alloc_fragment((32, _BD), T.float32)
                f_ss = T.alloc_fragment((32, 8), T.float32)
                f_dot = T.alloc_fragment((32, 8), T.float32)
                if _FP8_OUT:
                    # 4 KiB transposed E5M2 staging buffer (40.7 + 4.0 = 44.7 KiB <= 48 KiB -> 2 CTAs/SM)
                    s_e5 = T.alloc_shared((_BD, 32), _fp8_dtype)
                if _HAS_DB:
                    f_db = T.alloc_fragment((2, _BD), T.float32)
                if _HAS_DW:
                    f_dw0 = T.alloc_fragment((2, _BD), T.float32)
                    f_dw1 = T.alloc_fragment((2, _BD), T.float32)
                    f_dw2 = T.alloc_fragment((2, _BD), T.float32)
                    f_dw3 = T.alloc_fragment((2, _BD), T.float32)
                if _FP8_OUT:
                    # Per-thread amax only (1 reg/thread; zero f_dx fragment!)
                    f_am = T.alloc_fragment((2, _BD), T.float32)
                    for g2, c in T.Parallel(2, _BD):
                        f_am[g2, c] = 0.0
                    sc_v = fp8_scale[0]

                if _HAS_DB:
                    for g2, c in T.Parallel(2, _BD):
                        f_db[g2, c] = 0.0
                if _HAS_DW:
                    for g2, c in T.Parallel(2, _BD):
                        f_dw0[g2, c] = 0.0
                        f_dw1[g2, c] = 0.0
                        f_dw2[g2, c] = 0.0
                        f_dw3[g2, c] = 0.0

                for c, tap in T.Parallel(_BD, 4):
                    s_w[tap, c] = T.cast(weight[ch_base + c, tap], T.float32)

                if _HAS_BIAS:
                    for tid in T.Parallel(_threads):
                        if tid < _BD:
                            s_b[tid] = T.cast(bias[ch_base + tid], T.float32)
                else:
                    for tid in T.Parallel(_threads):
                        if tid < _BD:
                            s_b[tid] = 0.0

                # ================================================================
                # Pre-loop: prime s_x[0..5] (t_cta - 3 .. t_cta + 2) & s_dpre[0..2]
                # ================================================================
                for r, c in T.Parallel(8, _BD):
                    if r < 6:
                        src_t = t_cta + r - 3
                        if src_t >= 0:
                            if src_t < T_d:
                                s_x[r, c] = x[i_b, src_t, ch_base + c]
                            else:
                                s_x[r, c] = T.cast(0, _dtype)
                        else:
                            if _HAS_PREFIX:
                                s_x[r, c] = pre[i_b, src_t + 3, ch_base + c]
                            else:
                                s_x[r, c] = T.cast(0, _dtype)

                if i_sh < _H_BLK:
                    dy_col_p = i_sh * _BD
                    for r, c in T.Parallel(4, _BD):
                        if r < 3:
                            if (t_cta + r) < T_d:
                                s_dy[r, c] = dq_flat[i_b, t_cta + r, dy_col_p + c]
                            else:
                                s_dy[r, c] = T.cast(0, _dtype)
                elif i_sh < 2 * _H_BLK:
                    dy_col_p = (i_sh - _H_BLK) * _BD
                    for r, c in T.Parallel(4, _BD):
                        if r < 3:
                            if (t_cta + r) < T_d:
                                s_dy[r, c] = dk_flat[i_b, t_cta + r, dy_col_p + c]
                            else:
                                s_dy[r, c] = T.cast(0, _dtype)
                else:
                    dy_col_p = (i_sh - 2 * _H_BLK) * _BD
                    for r, c in T.Parallel(4, _BD):
                        if r < 3:
                            if (t_cta + r) < T_d:
                                s_dy[r, c] = dv_flat[i_b, t_cta + r, dy_col_p + c]
                            else:
                                s_dy[r, c] = T.cast(0, _dtype)
                T.sync_threads()

                if i_sh < 2 * _H_BLK:
                    # Temporarily stage u in s_dpre[0..2] and dsilu in s_dpre[3..5]
                    for r, c in T.Parallel(4, _BD):
                        if r < 3:
                            valid_p = (t_cta + r) < T_d
                            z = (
                                s_b[c]
                                + s_w[0, c] * T.cast(s_x[r + 0, c], T.float32)
                                + s_w[1, c] * T.cast(s_x[r + 1, c], T.float32)
                                + s_w[2, c] * T.cast(s_x[r + 2, c], T.float32)
                                + s_w[3, c] * T.cast(s_x[r + 3, c], T.float32)
                            )
                            sig = T.sigmoid(z)
                            s_dpre[r, c] = T.if_then_else(valid_p, z * sig, 0.0)
                            s_dpre[3 + r, c] = T.if_then_else(valid_p, sig * (1.0 + z * (1.0 - sig)), 0.0)
                    T.sync_threads()

                    for tid in T.Parallel(_threads):
                        if tid < 24:
                            s_part_ss[tid // 8, tid % 8] = 0.0
                            s_part_dot[tid // 8, tid % 8] = 0.0
                    T.sync_threads()

                    # kernel-discipline: allow(E_TL_WARP_STARVE) one-time 3-row halo priming per CTA (24 lanes x 16), off the 8-step hot loop
                    for c_loc in T.serial(16):
                        for tid in T.Parallel(_threads):
                            if tid < 24:
                                rr = tid // 8
                                g8 = tid % 8
                                cc = g8 * 16 + c_loc
                                u_v = s_dpre[rr, cc]
                                dy_v = T.cast(s_dy[rr, cc], T.float32)
                                s_part_ss[rr, g8] = s_part_ss[rr, g8] + u_v * u_v
                                s_part_dot[rr, g8] = s_part_dot[rr, g8] + dy_v * u_v
                    T.sync_threads()

                    if _K == 64:
                        for tid in T.Parallel(_threads):
                            if tid < 6:
                                rr = tid // 2
                                hh = tid % 2
                                hb = hh * 4
                                ss = (
                                    s_part_ss[rr, hb + 0] + s_part_ss[rr, hb + 1]
                                    + s_part_ss[rr, hb + 2] + s_part_ss[rr, hb + 3]
                                )
                                dt = (
                                    s_part_dot[rr, hb + 0] + s_part_dot[rr, hb + 1]
                                    + s_part_dot[rr, hb + 2] + s_part_dot[rr, hb + 3]
                                )
                                rs = T.rsqrt(ss + eps)
                                s_rstd[rr, hh] = rs
                                s_c3[rr, hh] = rs * rs * rs * dt
                    else:
                        for tid in T.Parallel(_threads):
                            if tid < 3:
                                ss = (
                                    s_part_ss[tid, 0] + s_part_ss[tid, 1] + s_part_ss[tid, 2] + s_part_ss[tid, 3]
                                    + s_part_ss[tid, 4] + s_part_ss[tid, 5] + s_part_ss[tid, 6] + s_part_ss[tid, 7]
                                )
                                dt = (
                                    s_part_dot[tid, 0] + s_part_dot[tid, 1] + s_part_dot[tid, 2] + s_part_dot[tid, 3]
                                    + s_part_dot[tid, 4] + s_part_dot[tid, 5] + s_part_dot[tid, 6] + s_part_dot[tid, 7]
                                )
                                rs = T.rsqrt(ss + eps)
                                s_rstd[tid, 0] = rs
                                s_c3[tid, 0] = rs * rs * rs * dt
                    T.sync_threads()

                    for r, c in T.Parallel(4, _BD):
                        if r < 3:
                            u_v = s_dpre[r, c]
                            dy_v = T.cast(s_dy[r, c], T.float32)
                            if _K == 64:
                                s_dpre[r, c] = (
                                    s_rstd[r, c // 64] * dy_v - u_v * s_c3[r, c // 64]
                                ) * s_dpre[3 + r, c]
                            else:
                                s_dpre[r, c] = (
                                    s_rstd[r, 0] * dy_v - u_v * s_c3[r, 0]
                                ) * s_dpre[3 + r, c]
                else:
                    for r, c in T.Parallel(4, _BD):
                        if r < 3:
                            valid_p = (t_cta + r) < T_d
                            z = (
                                s_b[c]
                                + s_w[0, c] * T.cast(s_x[r + 0, c], T.float32)
                                + s_w[1, c] * T.cast(s_x[r + 1, c], T.float32)
                                + s_w[2, c] * T.cast(s_x[r + 2, c], T.float32)
                                + s_w[3, c] * T.cast(s_x[r + 3, c], T.float32)
                            )
                            sig = T.sigmoid(z)
                            dsilu_v = sig * (1.0 + z * (1.0 - sig))
                            s_dpre[r, c] = T.if_then_else(valid_p, T.cast(s_dy[r, c], T.float32) * dsilu_v, 0.0)
                T.sync_threads()

                # ================================================================
                # Main loop: 8 sliding 32-token windows (256 tokens/CTA)
                # ================================================================
                for step in T.serial(_N_STEPS):
                    t_step = t_cta + step * 32
                    if t_step < T_d:
                        # 1. Load 32 new rows of x -> s_x[6..37] and dy -> s_dy[0..31] for tokens t_step+3 .. t_step+34
                        for r, c in T.Parallel(32, _BD):
                            t_row = t_step + 3 + r
                            if t_row < T_d:
                                s_x[6 + r, c] = x[i_b, t_row, ch_base + c]
                            else:
                                s_x[6 + r, c] = T.cast(0, _dtype)

                        if i_sh < _H_BLK:
                            dy_col = i_sh * _BD
                            for r, c in T.Parallel(32, _BD):
                                t_row = t_step + 3 + r
                                if t_row < T_d:
                                    s_dy[r, c] = dq_flat[i_b, t_row, dy_col + c]
                                else:
                                    s_dy[r, c] = T.cast(0, _dtype)
                        elif i_sh < 2 * _H_BLK:
                            dy_col = (i_sh - _H_BLK) * _BD
                            for r, c in T.Parallel(32, _BD):
                                t_row = t_step + 3 + r
                                if t_row < T_d:
                                    s_dy[r, c] = dk_flat[i_b, t_row, dy_col + c]
                                else:
                                    s_dy[r, c] = T.cast(0, _dtype)
                        else:
                            dy_col = (i_sh - 2 * _H_BLK) * _BD
                            for r, c in T.Parallel(32, _BD):
                                t_row = t_step + 3 + r
                                if t_row < T_d:
                                    s_dy[r, c] = dv_flat[i_b, t_row, dy_col + c]
                                else:
                                    s_dy[r, c] = T.cast(0, _dtype)
                        T.sync_threads()

                        # 2. Compute s_dpre[3..34] for the 32 new rows in full FP32
                        if i_sh < 2 * _H_BLK:
                            for r, c in T.Parallel(32, _BD):
                                valid_r = (t_step + 3 + r) < T_d
                                z = (
                                    s_b[c]
                                    + s_w[0, c] * T.cast(s_x[r + 3, c], T.float32)
                                    + s_w[1, c] * T.cast(s_x[r + 4, c], T.float32)
                                    + s_w[2, c] * T.cast(s_x[r + 5, c], T.float32)
                                    + s_w[3, c] * T.cast(s_x[r + 6, c], T.float32)
                                )
                                sig = T.sigmoid(z)
                                s_dpre[3 + r, c] = T.if_then_else(valid_r, z * sig, 0.0)
                                f_dsilu[r, c] = T.if_then_else(valid_r, sig * (1.0 + z * (1.0 - sig)), 0.0)
                            T.sync_threads()

                            for r, g8 in T.Parallel(32, 8):
                                f_ss[r, g8] = 0.0
                                f_dot[r, g8] = 0.0
                            for c_loc in T.serial(16):
                                for r, g8 in T.Parallel(32, 8):
                                    cc = g8 * 16 + c_loc
                                    u_v = s_dpre[3 + r, cc]
                                    dy_v = T.cast(s_dy[r, cc], T.float32)
                                    f_ss[r, g8] = f_ss[r, g8] + u_v * u_v
                                    f_dot[r, g8] = f_dot[r, g8] + dy_v * u_v
                            for r, g8 in T.Parallel(32, 8):
                                s_part_ss[r, g8] = f_ss[r, g8]
                                s_part_dot[r, g8] = f_dot[r, g8]
                            T.sync_threads()

                            if _K == 64:
                                for tid in T.Parallel(_threads):
                                    if tid < 64:
                                        rr = tid // 2
                                        hh = tid % 2
                                        hb = hh * 4
                                        ss = (
                                            s_part_ss[rr, hb + 0] + s_part_ss[rr, hb + 1]
                                            + s_part_ss[rr, hb + 2] + s_part_ss[rr, hb + 3]
                                        )
                                        dt = (
                                            s_part_dot[rr, hb + 0] + s_part_dot[rr, hb + 1]
                                            + s_part_dot[rr, hb + 2] + s_part_dot[rr, hb + 3]
                                        )
                                        rs = T.rsqrt(ss + eps)
                                        s_rstd[rr, hh] = rs
                                        s_c3[rr, hh] = rs * rs * rs * dt
                            else:
                                for tid in T.Parallel(_threads):
                                    if tid < 32:
                                        ss = (
                                            s_part_ss[tid, 0] + s_part_ss[tid, 1] + s_part_ss[tid, 2] + s_part_ss[tid, 3]
                                            + s_part_ss[tid, 4] + s_part_ss[tid, 5] + s_part_ss[tid, 6] + s_part_ss[tid, 7]
                                        )
                                        dt = (
                                            s_part_dot[tid, 0] + s_part_dot[tid, 1] + s_part_dot[tid, 2] + s_part_dot[tid, 3]
                                            + s_part_dot[tid, 4] + s_part_dot[tid, 5] + s_part_dot[tid, 6] + s_part_dot[tid, 7]
                                        )
                                        rs = T.rsqrt(ss + eps)
                                        s_rstd[tid, 0] = rs
                                        s_c3[tid, 0] = rs * rs * rs * dt
                            T.sync_threads()

                            for r, c in T.Parallel(32, _BD):
                                u_v = s_dpre[3 + r, c]
                                dy_v = T.cast(s_dy[r, c], T.float32)
                                if _K == 64:
                                    s_dpre[3 + r, c] = (
                                        s_rstd[r, c // 64] * dy_v - u_v * s_c3[r, c // 64]
                                    ) * f_dsilu[r, c]
                                else:
                                    s_dpre[3 + r, c] = (
                                        s_rstd[r, 0] * dy_v - u_v * s_c3[r, 0]
                                    ) * f_dsilu[r, c]
                        else:
                            for r, c in T.Parallel(32, _BD):
                                valid_r = (t_step + 3 + r) < T_d
                                z = (
                                    s_b[c]
                                    + s_w[0, c] * T.cast(s_x[r + 3, c], T.float32)
                                    + s_w[1, c] * T.cast(s_x[r + 4, c], T.float32)
                                    + s_w[2, c] * T.cast(s_x[r + 5, c], T.float32)
                                    + s_w[3, c] * T.cast(s_x[r + 6, c], T.float32)
                                )
                                sig = T.sigmoid(z)
                                dsilu_v = sig * (1.0 + z * (1.0 - sig))
                                s_dpre[3 + r, c] = T.if_then_else(valid_r, T.cast(s_dy[r, c], T.float32) * dsilu_v, 0.0)
                        T.sync_threads()

                        # 3 & 4. Store dx (+ accumulate db/dw) for tokens t_step .. t_step + 31
                        if _HAS_DX and _FP8_OUT:
                            # Fused Step 3a + Step 4: single E5M2 quant, zero f_dx fragment,
                            # in-register amax, and 0-way-bank-conflict XOR-swizzled s_e5 staging.
                            for r_loc in T.serial(16):
                                for g2, c in T.Parallel(2, _BD):
                                    rr = g2 * 16 + r_loc
                                    dp = s_dpre[rr, c]
                                    if _HAS_DB:
                                        f_db[g2, c] = f_db[g2, c] + dp
                                    if _HAS_DW:
                                        f_dw0[g2, c] = f_dw0[g2, c] + dp * T.cast(s_x[rr + 0, c], T.float32)
                                        f_dw1[g2, c] = f_dw1[g2, c] + dp * T.cast(s_x[rr + 1, c], T.float32)
                                        f_dw2[g2, c] = f_dw2[g2, c] + dp * T.cast(s_x[rr + 2, c], T.float32)
                                        f_dw3[g2, c] = f_dw3[g2, c] + dp * T.cast(s_x[rr + 3, c], T.float32)
                                    if (t_step + rr) < T_d:
                                        dx_v = (
                                            dp * s_w[3, c]
                                            + s_dpre[rr + 1, c] * s_w[2, c]
                                            + s_dpre[rr + 2, c] * s_w[1, c]
                                            + s_dpre[rr + 3, c] * s_w[0, c]
                                        )
                                        dx_bf = T.cast(T.cast(dx_v, _dtype), T.float32)
                                        f_am[g2, c] = T.max(f_am[g2, c], T.abs(dx_bf))
                                        dx_q = T.cast(
                                            T.max(T.min(dx_bf * sc_v, _FP8_MAX), -_FP8_MAX), _fp8_dtype
                                        )
                                        dx[i_b, t_step + rr, ch_base + c] = dx_q
                                        s_e5[c, rr ^ (((c // 4) % 8) * 4)] = dx_q
                            T.sync_threads()
                            # 3c. Coalesced colwise E5M2 store (32 contiguous bytes/channel = 1 full sector)
                            for c, r in T.Parallel(_BD, 32):
                                if (t_step + r) < T_d:
                                    dx_col[ch_base + c, i_b, t_step + r] = s_e5[c, r ^ (((c // 4) % 8) * 4)]
                            # 5. Slide non-overlapping halo rows (disjoint from s_e5, zero extra barrier!)
                            if step < (_N_STEPS - 1):
                                for r, c in T.Parallel(8, _BD):
                                    if r < 6:
                                        s_x[r, c] = s_x[32 + r, c]
                                    if r < 3:
                                        s_dpre[r, c] = s_dpre[32 + r, c]
                                T.sync_threads()
                        else:
                            if _HAS_DX:
                                for r, c in T.Parallel(32, _BD):
                                    if (t_step + r) < T_d:
                                        dx_v = (
                                            s_dpre[r + 0, c] * s_w[3, c]
                                            + s_dpre[r + 1, c] * s_w[2, c]
                                            + s_dpre[r + 2, c] * s_w[1, c]
                                            + s_dpre[r + 3, c] * s_w[0, c]
                                        )
                                        dx[i_b, t_step + r, ch_base + c] = T.cast(dx_v, _dtype)

                            # 4. Accumulate db and dw0..dw3 over tokens t_step .. t_step + 31
                            if _HAS_DB or _HAS_DW:
                                for r_loc in T.serial(16):
                                    for g2, c in T.Parallel(2, _BD):
                                        rr = g2 * 16 + r_loc
                                        dp = s_dpre[rr, c]
                                        if _HAS_DB:
                                            f_db[g2, c] = f_db[g2, c] + dp
                                        if _HAS_DW:
                                            f_dw0[g2, c] = f_dw0[g2, c] + dp * T.cast(s_x[rr + 0, c], T.float32)
                                            f_dw1[g2, c] = f_dw1[g2, c] + dp * T.cast(s_x[rr + 1, c], T.float32)
                                            f_dw2[g2, c] = f_dw2[g2, c] + dp * T.cast(s_x[rr + 2, c], T.float32)
                                            f_dw3[g2, c] = f_dw3[g2, c] + dp * T.cast(s_x[rr + 3, c], T.float32)

                            # 5. Slide non-overlapping halo rows into [0..5] and [0..2] for next 32-token step
                            if step < (_N_STEPS - 1):
                                T.sync_threads()
                                for r, c in T.Parallel(8, _BD):
                                    if r < 6:
                                        s_x[r, c] = s_x[32 + r, c]
                                    if r < 3:
                                        s_dpre[r, c] = s_dpre[32 + r, c]
                                T.sync_threads()

                # ================================================================
                # Wave 27 FP8 epilogue: CTA amax (256 -> 32 -> 4 -> 1) + ONE atomicMax.
                # Reuses s_dpre[0..1, :] and s_part_ss (0 extra SMEM).
                # ================================================================
                if _FP8_OUT:
                    T.sync_threads()
                    for g2, c in T.Parallel(2, _BD):
                        s_dpre[g2, c] = f_am[g2, c]
                    T.sync_threads()
                    for tid in T.Parallel(_threads):
                        if tid < 32:
                            g_r = tid // 16
                            c0 = (tid % 16) * 8
                            s_part_ss[tid, 0] = T.max(
                                T.max(
                                    T.max(s_dpre[g_r, c0 + 0], s_dpre[g_r, c0 + 1]),
                                    T.max(s_dpre[g_r, c0 + 2], s_dpre[g_r, c0 + 3]),
                                ),
                                T.max(
                                    T.max(s_dpre[g_r, c0 + 4], s_dpre[g_r, c0 + 5]),
                                    T.max(s_dpre[g_r, c0 + 6], s_dpre[g_r, c0 + 7]),
                                ),
                            )
                    T.sync_threads()
                    for tid in T.Parallel(_threads):
                        if tid < 4:
                            r0 = tid * 8
                            s_part_ss[tid, 1] = T.max(
                                T.max(
                                    T.max(s_part_ss[r0 + 0, 0], s_part_ss[r0 + 1, 0]),
                                    T.max(s_part_ss[r0 + 2, 0], s_part_ss[r0 + 3, 0]),
                                ),
                                T.max(
                                    T.max(s_part_ss[r0 + 4, 0], s_part_ss[r0 + 5, 0]),
                                    T.max(s_part_ss[r0 + 6, 0], s_part_ss[r0 + 7, 0]),
                                ),
                            )
                    T.sync_threads()
                    for tid in T.Parallel(_threads):
                        # kernel-discipline: allow(E_TL_WARP_STARVE) single global atomicMax per CTA (once, epilogue)
                        if tid == 0:
                            cta_amax = T.max(
                                T.max(s_part_ss[0, 1], s_part_ss[1, 1]),
                                T.max(s_part_ss[2, 1], s_part_ss[3, 1]),
                            )
                            if _AMAX_I32:
                                T.atomic_max(amax_buf[0], T.reinterpret("int32", cta_amax))
                            else:
                                T.atomic_max(amax_buf[0], cta_amax)

                # ================================================================
                # Epilogue: reduce (2, 128) -> (128,) and store dw_partial / db_partial
                # Reuses s_dpre[0..7, :] (0 extra SMEM)
                # ================================================================
                if _HAS_DB:
                    T.sync_threads()
                    for g2, c in T.Parallel(2, _BD):
                        s_dpre[g2, c] = f_db[g2, c]
                    T.sync_threads()
                    for tid in T.Parallel(_threads):
                        if tid < _BD:
                            db_partial[i_b, i_g, ch_base + tid] = s_dpre[0, tid] + s_dpre[1, tid]

                if _HAS_DW:
                    T.sync_threads()
                    for g2, c in T.Parallel(2, _BD):
                        s_dpre[g2, c] = f_dw0[g2, c]
                        s_dpre[2 + g2, c] = f_dw1[g2, c]
                        s_dpre[4 + g2, c] = f_dw2[g2, c]
                        s_dpre[6 + g2, c] = f_dw3[g2, c]
                    T.sync_threads()
                    for c, tap in T.Parallel(_BD, 4):
                        dw_partial[i_b, i_g, ch_base + c, tap] = s_dpre[tap * 2, c] + s_dpre[tap * 2 + 1, c]

        # Distinct @T.prim_func signatures (zero aliased dummy arguments across all combinations)
        sig_key = (_HAS_PREFIX, _HAS_BIAS, _HAS_DX, _HAS_DW, _HAS_DB)

        # ---- Wave 27 FP8 (E5M2 row + col + amax) training signatures: HAS_DX=True, HAS_DW=True ----
        if _FP8_OUT:
            _amax_dt = T.int32 if _AMAX_I32 else T.float32
            fp8_key = (_HAS_PREFIX, _HAS_BIAS, _HAS_DB)
            if fp8_key == (True, True, True):
                @T.prim_func
                def qkv_conv_silu_l2norm_w4_bwd_e5m2_tl(
                    x: T.Tensor(x_s, _dtype), pre: T.Tensor(pre_s, _dtype),
                    weight: T.Tensor(w_s, _w_dtype), bias: T.Tensor(b_s, _b_dtype),
                    dq_flat: T.Tensor(qk_s, _dtype), dk_flat: T.Tensor(qk_s, _dtype), dv_flat: T.Tensor(v_s, _dtype),
                    dx_row: T.Tensor(x_s, _fp8_dtype), dx_col: T.Tensor(dxc_s, _fp8_dtype),
                    fp8_scale: T.Tensor((1,), T.float32), amax_buf: T.Tensor((1,), _amax_dt),
                    dw_partial: T.Tensor(dw_s, T.float32), db_partial: T.Tensor(db_s, T.float32),
                    eps: T.float32,
                ):
                    _bwd_body(x, pre, weight, bias, dq_flat, dk_flat, dv_flat, dx_row, dw_partial, db_partial, eps,
                              dx_col, fp8_scale, amax_buf)
                return qkv_conv_silu_l2norm_w4_bwd_e5m2_tl
            if fp8_key == (False, True, True):
                @T.prim_func
                def qkv_conv_silu_l2norm_w4_bwd_e5m2_tl(
                    x: T.Tensor(x_s, _dtype),
                    weight: T.Tensor(w_s, _w_dtype), bias: T.Tensor(b_s, _b_dtype),
                    dq_flat: T.Tensor(qk_s, _dtype), dk_flat: T.Tensor(qk_s, _dtype), dv_flat: T.Tensor(v_s, _dtype),
                    dx_row: T.Tensor(x_s, _fp8_dtype), dx_col: T.Tensor(dxc_s, _fp8_dtype),
                    fp8_scale: T.Tensor((1,), T.float32), amax_buf: T.Tensor((1,), _amax_dt),
                    dw_partial: T.Tensor(dw_s, T.float32), db_partial: T.Tensor(db_s, T.float32),
                    eps: T.float32,
                ):
                    _bwd_body(x, x, weight, bias, dq_flat, dk_flat, dv_flat, dx_row, dw_partial, db_partial, eps,
                              dx_col, fp8_scale, amax_buf)
                return qkv_conv_silu_l2norm_w4_bwd_e5m2_tl
            if fp8_key == (True, True, False):
                @T.prim_func
                def qkv_conv_silu_l2norm_w4_bwd_e5m2_tl(
                    x: T.Tensor(x_s, _dtype), pre: T.Tensor(pre_s, _dtype),
                    weight: T.Tensor(w_s, _w_dtype), bias: T.Tensor(b_s, _b_dtype),
                    dq_flat: T.Tensor(qk_s, _dtype), dk_flat: T.Tensor(qk_s, _dtype), dv_flat: T.Tensor(v_s, _dtype),
                    dx_row: T.Tensor(x_s, _fp8_dtype), dx_col: T.Tensor(dxc_s, _fp8_dtype),
                    fp8_scale: T.Tensor((1,), T.float32), amax_buf: T.Tensor((1,), _amax_dt),
                    dw_partial: T.Tensor(dw_s, T.float32),
                    eps: T.float32,
                ):
                    _bwd_body(x, pre, weight, bias, dq_flat, dk_flat, dv_flat, dx_row, dw_partial, dw_partial, eps,
                              dx_col, fp8_scale, amax_buf)
                return qkv_conv_silu_l2norm_w4_bwd_e5m2_tl
            if fp8_key == (False, True, False):
                @T.prim_func
                def qkv_conv_silu_l2norm_w4_bwd_e5m2_tl(
                    x: T.Tensor(x_s, _dtype),
                    weight: T.Tensor(w_s, _w_dtype), bias: T.Tensor(b_s, _b_dtype),
                    dq_flat: T.Tensor(qk_s, _dtype), dk_flat: T.Tensor(qk_s, _dtype), dv_flat: T.Tensor(v_s, _dtype),
                    dx_row: T.Tensor(x_s, _fp8_dtype), dx_col: T.Tensor(dxc_s, _fp8_dtype),
                    fp8_scale: T.Tensor((1,), T.float32), amax_buf: T.Tensor((1,), _amax_dt),
                    dw_partial: T.Tensor(dw_s, T.float32),
                    eps: T.float32,
                ):
                    _bwd_body(x, x, weight, bias, dq_flat, dk_flat, dv_flat, dx_row, dw_partial, dw_partial, eps,
                              dx_col, fp8_scale, amax_buf)
                return qkv_conv_silu_l2norm_w4_bwd_e5m2_tl
            if fp8_key == (True, False, False):
                @T.prim_func
                def qkv_conv_silu_l2norm_w4_bwd_e5m2_tl(
                    x: T.Tensor(x_s, _dtype), pre: T.Tensor(pre_s, _dtype),
                    weight: T.Tensor(w_s, _w_dtype),
                    dq_flat: T.Tensor(qk_s, _dtype), dk_flat: T.Tensor(qk_s, _dtype), dv_flat: T.Tensor(v_s, _dtype),
                    dx_row: T.Tensor(x_s, _fp8_dtype), dx_col: T.Tensor(dxc_s, _fp8_dtype),
                    fp8_scale: T.Tensor((1,), T.float32), amax_buf: T.Tensor((1,), _amax_dt),
                    dw_partial: T.Tensor(dw_s, T.float32),
                    eps: T.float32,
                ):
                    _bwd_body(x, pre, weight, weight, dq_flat, dk_flat, dv_flat, dx_row, dw_partial, dw_partial, eps,
                              dx_col, fp8_scale, amax_buf)
                return qkv_conv_silu_l2norm_w4_bwd_e5m2_tl
            if fp8_key == (False, False, False):
                @T.prim_func
                def qkv_conv_silu_l2norm_w4_bwd_e5m2_tl(
                    x: T.Tensor(x_s, _dtype),
                    weight: T.Tensor(w_s, _w_dtype),
                    dq_flat: T.Tensor(qk_s, _dtype), dk_flat: T.Tensor(qk_s, _dtype), dv_flat: T.Tensor(v_s, _dtype),
                    dx_row: T.Tensor(x_s, _fp8_dtype), dx_col: T.Tensor(dxc_s, _fp8_dtype),
                    fp8_scale: T.Tensor((1,), T.float32), amax_buf: T.Tensor((1,), _amax_dt),
                    dw_partial: T.Tensor(dw_s, T.float32),
                    eps: T.float32,
                ):
                    _bwd_body(x, x, weight, weight, dq_flat, dk_flat, dv_flat, dx_row, dw_partial, dw_partial, eps,
                              dx_col, fp8_scale, amax_buf)
                return qkv_conv_silu_l2norm_w4_bwd_e5m2_tl
            raise RuntimeError(f"Unhandled TileLang conv_norm bwd FP8 signature key={fp8_key}")

        # ---- Common training signatures: HAS_DX=True, HAS_DW=True ----
        if sig_key == (True, True, True, True, True):
            @T.prim_func
            def qkv_conv_silu_l2norm_w4_bwd_tl(
                x: T.Tensor(x_s, _dtype), pre: T.Tensor(pre_s, _dtype),
                weight: T.Tensor(w_s, _w_dtype), bias: T.Tensor(b_s, _b_dtype),
                dq_flat: T.Tensor(qk_s, _dtype), dk_flat: T.Tensor(qk_s, _dtype), dv_flat: T.Tensor(v_s, _dtype),
                dx: T.Tensor(x_s, _dtype), dw_partial: T.Tensor(dw_s, T.float32), db_partial: T.Tensor(db_s, T.float32),
                eps: T.float32,
            ):
                _bwd_body(x, pre, weight, bias, dq_flat, dk_flat, dv_flat, dx, dw_partial, db_partial, eps, x, x, x)
            return qkv_conv_silu_l2norm_w4_bwd_tl

        if sig_key == (False, True, True, True, True):
            @T.prim_func
            def qkv_conv_silu_l2norm_w4_bwd_tl(
                x: T.Tensor(x_s, _dtype),
                weight: T.Tensor(w_s, _w_dtype), bias: T.Tensor(b_s, _b_dtype),
                dq_flat: T.Tensor(qk_s, _dtype), dk_flat: T.Tensor(qk_s, _dtype), dv_flat: T.Tensor(v_s, _dtype),
                dx: T.Tensor(x_s, _dtype), dw_partial: T.Tensor(dw_s, T.float32), db_partial: T.Tensor(db_s, T.float32),
                eps: T.float32,
            ):
                _bwd_body(x, x, weight, bias, dq_flat, dk_flat, dv_flat, dx, dw_partial, db_partial, eps, x, x, x)
            return qkv_conv_silu_l2norm_w4_bwd_tl

        if sig_key == (True, False, True, True, False):
            @T.prim_func
            def qkv_conv_silu_l2norm_w4_bwd_tl(
                x: T.Tensor(x_s, _dtype), pre: T.Tensor(pre_s, _dtype),
                weight: T.Tensor(w_s, _w_dtype),
                dq_flat: T.Tensor(qk_s, _dtype), dk_flat: T.Tensor(qk_s, _dtype), dv_flat: T.Tensor(v_s, _dtype),
                dx: T.Tensor(x_s, _dtype), dw_partial: T.Tensor(dw_s, T.float32),
                eps: T.float32,
            ):
                _bwd_body(x, pre, weight, weight, dq_flat, dk_flat, dv_flat, dx, dw_partial, dw_partial, eps, x, x, x)
            return qkv_conv_silu_l2norm_w4_bwd_tl

        if sig_key == (False, False, True, True, False):
            @T.prim_func
            def qkv_conv_silu_l2norm_w4_bwd_tl(
                x: T.Tensor(x_s, _dtype),
                weight: T.Tensor(w_s, _w_dtype),
                dq_flat: T.Tensor(qk_s, _dtype), dk_flat: T.Tensor(qk_s, _dtype), dv_flat: T.Tensor(v_s, _dtype),
                dx: T.Tensor(x_s, _dtype), dw_partial: T.Tensor(dw_s, T.float32),
                eps: T.float32,
            ):
                _bwd_body(x, x, weight, weight, dq_flat, dk_flat, dv_flat, dx, dw_partial, dw_partial, eps, x, x, x)
            return qkv_conv_silu_l2norm_w4_bwd_tl

        # ---- HAS_BIAS=True, HAS_DB=False, HAS_DX=True, HAS_DW=True ----
        if sig_key == (True, True, True, True, False):
            @T.prim_func
            def qkv_conv_silu_l2norm_w4_bwd_tl(
                x: T.Tensor(x_s, _dtype), pre: T.Tensor(pre_s, _dtype),
                weight: T.Tensor(w_s, _w_dtype), bias: T.Tensor(b_s, _b_dtype),
                dq_flat: T.Tensor(qk_s, _dtype), dk_flat: T.Tensor(qk_s, _dtype), dv_flat: T.Tensor(v_s, _dtype),
                dx: T.Tensor(x_s, _dtype), dw_partial: T.Tensor(dw_s, T.float32),
                eps: T.float32,
            ):
                _bwd_body(x, pre, weight, bias, dq_flat, dk_flat, dv_flat, dx, dw_partial, dw_partial, eps, x, x, x)
            return qkv_conv_silu_l2norm_w4_bwd_tl

        if sig_key == (False, True, True, True, False):
            @T.prim_func
            def qkv_conv_silu_l2norm_w4_bwd_tl(
                x: T.Tensor(x_s, _dtype),
                weight: T.Tensor(w_s, _w_dtype), bias: T.Tensor(b_s, _b_dtype),
                dq_flat: T.Tensor(qk_s, _dtype), dk_flat: T.Tensor(qk_s, _dtype), dv_flat: T.Tensor(v_s, _dtype),
                dx: T.Tensor(x_s, _dtype), dw_partial: T.Tensor(dw_s, T.float32),
                eps: T.float32,
            ):
                _bwd_body(x, x, weight, bias, dq_flat, dk_flat, dv_flat, dx, dw_partial, dw_partial, eps, x, x, x)
            return qkv_conv_silu_l2norm_w4_bwd_tl

        # ---- dx-only signatures (HAS_DX=True, HAS_DW=False, HAS_DB=False) ----
        if sig_key == (True, True, True, False, False):
            @T.prim_func
            def qkv_conv_silu_l2norm_w4_bwd_tl(
                x: T.Tensor(x_s, _dtype), pre: T.Tensor(pre_s, _dtype),
                weight: T.Tensor(w_s, _w_dtype), bias: T.Tensor(b_s, _b_dtype),
                dq_flat: T.Tensor(qk_s, _dtype), dk_flat: T.Tensor(qk_s, _dtype), dv_flat: T.Tensor(v_s, _dtype),
                dx: T.Tensor(x_s, _dtype),
                eps: T.float32,
            ):
                _bwd_body(x, pre, weight, bias, dq_flat, dk_flat, dv_flat, dx, x, x, eps, x, x, x)
            return qkv_conv_silu_l2norm_w4_bwd_tl

        if sig_key == (False, True, True, False, False):
            @T.prim_func
            def qkv_conv_silu_l2norm_w4_bwd_tl(
                x: T.Tensor(x_s, _dtype),
                weight: T.Tensor(w_s, _w_dtype), bias: T.Tensor(b_s, _b_dtype),
                dq_flat: T.Tensor(qk_s, _dtype), dk_flat: T.Tensor(qk_s, _dtype), dv_flat: T.Tensor(v_s, _dtype),
                dx: T.Tensor(x_s, _dtype),
                eps: T.float32,
            ):
                _bwd_body(x, x, weight, bias, dq_flat, dk_flat, dv_flat, dx, x, x, eps, x, x, x)
            return qkv_conv_silu_l2norm_w4_bwd_tl

        if sig_key == (True, False, True, False, False):
            @T.prim_func
            def qkv_conv_silu_l2norm_w4_bwd_tl(
                x: T.Tensor(x_s, _dtype), pre: T.Tensor(pre_s, _dtype),
                weight: T.Tensor(w_s, _w_dtype),
                dq_flat: T.Tensor(qk_s, _dtype), dk_flat: T.Tensor(qk_s, _dtype), dv_flat: T.Tensor(v_s, _dtype),
                dx: T.Tensor(x_s, _dtype),
                eps: T.float32,
            ):
                _bwd_body(x, pre, weight, weight, dq_flat, dk_flat, dv_flat, dx, x, x, eps, x, x, x)
            return qkv_conv_silu_l2norm_w4_bwd_tl

        if sig_key == (False, False, True, False, False):
            @T.prim_func
            def qkv_conv_silu_l2norm_w4_bwd_tl(
                x: T.Tensor(x_s, _dtype),
                weight: T.Tensor(w_s, _w_dtype),
                dq_flat: T.Tensor(qk_s, _dtype), dk_flat: T.Tensor(qk_s, _dtype), dv_flat: T.Tensor(v_s, _dtype),
                dx: T.Tensor(x_s, _dtype),
                eps: T.float32,
            ):
                _bwd_body(x, x, weight, weight, dq_flat, dk_flat, dv_flat, dx, x, x, eps, x, x, x)
            return qkv_conv_silu_l2norm_w4_bwd_tl

        # ---- dx + db (no dw) ----
        if sig_key == (True, True, True, False, True):
            @T.prim_func
            def qkv_conv_silu_l2norm_w4_bwd_tl(
                x: T.Tensor(x_s, _dtype), pre: T.Tensor(pre_s, _dtype),
                weight: T.Tensor(w_s, _w_dtype), bias: T.Tensor(b_s, _b_dtype),
                dq_flat: T.Tensor(qk_s, _dtype), dk_flat: T.Tensor(qk_s, _dtype), dv_flat: T.Tensor(v_s, _dtype),
                dx: T.Tensor(x_s, _dtype), db_partial: T.Tensor(db_s, T.float32),
                eps: T.float32,
            ):
                _bwd_body(x, pre, weight, bias, dq_flat, dk_flat, dv_flat, dx, db_partial, db_partial, eps, x, x, x)
            return qkv_conv_silu_l2norm_w4_bwd_tl

        if sig_key == (False, True, True, False, True):
            @T.prim_func
            def qkv_conv_silu_l2norm_w4_bwd_tl(
                x: T.Tensor(x_s, _dtype),
                weight: T.Tensor(w_s, _w_dtype), bias: T.Tensor(b_s, _b_dtype),
                dq_flat: T.Tensor(qk_s, _dtype), dk_flat: T.Tensor(qk_s, _dtype), dv_flat: T.Tensor(v_s, _dtype),
                dx: T.Tensor(x_s, _dtype), db_partial: T.Tensor(db_s, T.float32),
                eps: T.float32,
            ):
                _bwd_body(x, x, weight, bias, dq_flat, dk_flat, dv_flat, dx, db_partial, db_partial, eps, x, x, x)
            return qkv_conv_silu_l2norm_w4_bwd_tl

        # ---- HAS_DX=False signatures (dw+db, dw-only, db-only) ----
        if sig_key == (True, True, False, True, True):
            @T.prim_func
            def qkv_conv_silu_l2norm_w4_bwd_tl(
                x: T.Tensor(x_s, _dtype), pre: T.Tensor(pre_s, _dtype),
                weight: T.Tensor(w_s, _w_dtype), bias: T.Tensor(b_s, _b_dtype),
                dq_flat: T.Tensor(qk_s, _dtype), dk_flat: T.Tensor(qk_s, _dtype), dv_flat: T.Tensor(v_s, _dtype),
                dw_partial: T.Tensor(dw_s, T.float32), db_partial: T.Tensor(db_s, T.float32),
                eps: T.float32,
            ):
                _bwd_body(x, pre, weight, bias, dq_flat, dk_flat, dv_flat, x, dw_partial, db_partial, eps, x, x, x)
            return qkv_conv_silu_l2norm_w4_bwd_tl

        if sig_key == (False, True, False, True, True):
            @T.prim_func
            def qkv_conv_silu_l2norm_w4_bwd_tl(
                x: T.Tensor(x_s, _dtype),
                weight: T.Tensor(w_s, _w_dtype), bias: T.Tensor(b_s, _b_dtype),
                dq_flat: T.Tensor(qk_s, _dtype), dk_flat: T.Tensor(qk_s, _dtype), dv_flat: T.Tensor(v_s, _dtype),
                dw_partial: T.Tensor(dw_s, T.float32), db_partial: T.Tensor(db_s, T.float32),
                eps: T.float32,
            ):
                _bwd_body(x, x, weight, bias, dq_flat, dk_flat, dv_flat, x, dw_partial, db_partial, eps, x, x, x)
            return qkv_conv_silu_l2norm_w4_bwd_tl

        if sig_key == (True, True, False, True, False):
            @T.prim_func
            def qkv_conv_silu_l2norm_w4_bwd_tl(
                x: T.Tensor(x_s, _dtype), pre: T.Tensor(pre_s, _dtype),
                weight: T.Tensor(w_s, _w_dtype), bias: T.Tensor(b_s, _b_dtype),
                dq_flat: T.Tensor(qk_s, _dtype), dk_flat: T.Tensor(qk_s, _dtype), dv_flat: T.Tensor(v_s, _dtype),
                dw_partial: T.Tensor(dw_s, T.float32),
                eps: T.float32,
            ):
                _bwd_body(x, pre, weight, bias, dq_flat, dk_flat, dv_flat, x, dw_partial, dw_partial, eps, x, x, x)
            return qkv_conv_silu_l2norm_w4_bwd_tl

        if sig_key == (False, True, False, True, False):
            @T.prim_func
            def qkv_conv_silu_l2norm_w4_bwd_tl(
                x: T.Tensor(x_s, _dtype),
                weight: T.Tensor(w_s, _w_dtype), bias: T.Tensor(b_s, _b_dtype),
                dq_flat: T.Tensor(qk_s, _dtype), dk_flat: T.Tensor(qk_s, _dtype), dv_flat: T.Tensor(v_s, _dtype),
                dw_partial: T.Tensor(dw_s, T.float32),
                eps: T.float32,
            ):
                _bwd_body(x, x, weight, bias, dq_flat, dk_flat, dv_flat, x, dw_partial, dw_partial, eps, x, x, x)
            return qkv_conv_silu_l2norm_w4_bwd_tl

        if sig_key == (True, False, False, True, False):
            @T.prim_func
            def qkv_conv_silu_l2norm_w4_bwd_tl(
                x: T.Tensor(x_s, _dtype), pre: T.Tensor(pre_s, _dtype),
                weight: T.Tensor(w_s, _w_dtype),
                dq_flat: T.Tensor(qk_s, _dtype), dk_flat: T.Tensor(qk_s, _dtype), dv_flat: T.Tensor(v_s, _dtype),
                dw_partial: T.Tensor(dw_s, T.float32),
                eps: T.float32,
            ):
                _bwd_body(x, pre, weight, weight, dq_flat, dk_flat, dv_flat, x, dw_partial, dw_partial, eps, x, x, x)
            return qkv_conv_silu_l2norm_w4_bwd_tl

        if sig_key == (False, False, False, True, False):
            @T.prim_func
            def qkv_conv_silu_l2norm_w4_bwd_tl(
                x: T.Tensor(x_s, _dtype),
                weight: T.Tensor(w_s, _w_dtype),
                dq_flat: T.Tensor(qk_s, _dtype), dk_flat: T.Tensor(qk_s, _dtype), dv_flat: T.Tensor(v_s, _dtype),
                dw_partial: T.Tensor(dw_s, T.float32),
                eps: T.float32,
            ):
                _bwd_body(x, x, weight, weight, dq_flat, dk_flat, dv_flat, x, dw_partial, dw_partial, eps, x, x, x)
            return qkv_conv_silu_l2norm_w4_bwd_tl

        if sig_key == (True, True, False, False, True):
            @T.prim_func
            def qkv_conv_silu_l2norm_w4_bwd_tl(
                x: T.Tensor(x_s, _dtype), pre: T.Tensor(pre_s, _dtype),
                weight: T.Tensor(w_s, _w_dtype), bias: T.Tensor(b_s, _b_dtype),
                dq_flat: T.Tensor(qk_s, _dtype), dk_flat: T.Tensor(qk_s, _dtype), dv_flat: T.Tensor(v_s, _dtype),
                db_partial: T.Tensor(db_s, T.float32),
                eps: T.float32,
            ):
                _bwd_body(x, pre, weight, bias, dq_flat, dk_flat, dv_flat, x, db_partial, db_partial, eps, x, x, x)
            return qkv_conv_silu_l2norm_w4_bwd_tl

        if sig_key == (False, True, False, False, True):
            @T.prim_func
            def qkv_conv_silu_l2norm_w4_bwd_tl(
                x: T.Tensor(x_s, _dtype),
                weight: T.Tensor(w_s, _w_dtype), bias: T.Tensor(b_s, _b_dtype),
                dq_flat: T.Tensor(qk_s, _dtype), dk_flat: T.Tensor(qk_s, _dtype), dv_flat: T.Tensor(v_s, _dtype),
                db_partial: T.Tensor(db_s, T.float32),
                eps: T.float32,
            ):
                _bwd_body(x, x, weight, bias, dq_flat, dk_flat, dv_flat, x, db_partial, db_partial, eps, x, x, x)
            return qkv_conv_silu_l2norm_w4_bwd_tl

        raise RuntimeError(f"Unhandled TileLang conv_norm bwd signature key={sig_key}")

    return _build()


def get_compiled_tilelang_conv_norm_fwd_kernel(
    *,
    H: int,
    K: int,
    V: int = 128,
    w_dtype: torch.dtype = torch.bfloat16,
    b_dtype: torch.dtype = torch.bfloat16,
    has_prefix: bool = True,
    has_bias: bool = True,
    is_even_t: bool = True,
):
    """Return compiled Wave 23 TileLang conv-norm forward kernel for execution or audit."""
    return _get_compiled_fwd_kernel(
        H=int(H),
        K=int(K),
        V=int(V),
        w_dtype_str=_dtype_to_str(w_dtype),
        b_dtype_str=_dtype_to_str(b_dtype),
        has_prefix=bool(has_prefix),
        has_bias=bool(has_bias),
        is_even_t=bool(is_even_t),
    )


def get_compiled_tilelang_conv_norm_bwd_kernel(
    *,
    H: int,
    K: int,
    V: int = 128,
    w_dtype: torch.dtype = torch.bfloat16,
    b_dtype: torch.dtype = torch.bfloat16,
    has_prefix: bool = True,
    has_bias: bool = True,
    has_dx: bool = True,
    has_dw: bool = True,
    has_db: bool = True,
    fp8_out: bool = False,
    amax_mode: str = "i32",
):
    """Return compiled Wave 23 TileLang conv-norm backward kernel for execution or audit."""
    return _get_compiled_bwd_kernel(
        H=int(H),
        K=int(K),
        V=int(V),
        w_dtype_str=_dtype_to_str(w_dtype),
        b_dtype_str=_dtype_to_str(b_dtype),
        has_prefix=bool(has_prefix),
        has_bias=bool(has_bias),
        has_dx=bool(has_dx),
        has_dw=bool(has_dw),
        has_db=bool(has_db),
        fp8_out=bool(fp8_out),
        amax_mode=str(amax_mode),
    )


def run_tilelang_conv_norm_fwd_into(
    *,
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    prefix: Optional[torch.Tensor],
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    num_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    eps: float,
) -> None:
    """Launch ``qkv_conv_silu_l2norm_w4_fwd_tl`` into pre-allocated ``(q, k, v)``."""
    B_sz, T_len, _ = x.shape
    has_prefix = prefix is not None
    has_bias = bias is not None
    kernel = get_compiled_tilelang_conv_norm_fwd_kernel(
        H=num_heads,
        K=head_k_dim,
        V=head_v_dim,
        w_dtype=weight.dtype,
        b_dtype=(bias.dtype if bias is not None else weight.dtype),
        has_prefix=has_prefix,
        has_bias=has_bias,
        is_even_t=((T_len % _FWD_BT) == 0),
    )
    q_flat = q.view(B_sz, T_len, num_heads * head_k_dim)
    k_flat = k.view(B_sz, T_len, num_heads * head_k_dim)
    v_flat = v.view(B_sz, T_len, num_heads * head_v_dim)

    args = [x]
    if has_prefix:
        args.append(prefix)
    args.append(weight)
    if has_bias:
        args.append(bias)
    args.extend([q_flat, k_flat, v_flat, float(eps)])
    kernel(*args)


def run_tilelang_conv_norm_bwd_into(
    *,
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    prefix: Optional[torch.Tensor],
    dq: torch.Tensor,
    dk: torch.Tensor,
    dv: torch.Tensor,
    dx: Optional[torch.Tensor],
    dw_partial: Optional[torch.Tensor],
    db_partial: Optional[torch.Tensor],
    num_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    eps: float,
) -> None:
    """Launch ``qkv_conv_silu_l2norm_w4_bwd_tl`` into pre-allocated backward buffers."""
    B_sz, T_len, _ = x.shape
    has_prefix = prefix is not None
    has_bias = bias is not None
    has_dx = dx is not None
    has_dw = dw_partial is not None
    has_db = db_partial is not None
    n_groups = (T_len + _BWD_G_TOKENS - 1) // _BWD_G_TOKENS

    kernel = get_compiled_tilelang_conv_norm_bwd_kernel(
        H=num_heads,
        K=head_k_dim,
        V=head_v_dim,
        w_dtype=weight.dtype,
        b_dtype=(bias.dtype if bias is not None else weight.dtype),
        has_prefix=has_prefix,
        has_bias=has_bias,
        has_dx=has_dx,
        has_dw=has_dw,
        has_db=has_db,
    )

    dq_flat = dq.view(B_sz, T_len, num_heads * head_k_dim)
    dk_flat = dk.view(B_sz, T_len, num_heads * head_k_dim)
    dv_flat = dv.view(B_sz, T_len, num_heads * head_v_dim)

    args = [x]
    if has_prefix:
        args.append(prefix)
    args.append(weight)
    if has_bias:
        args.append(bias)
    args.extend([dq_flat, dk_flat, dv_flat])
    if has_dx:
        args.append(dx)
    if has_dw:
        assert dw_partial is not None
        args.append(dw_partial.view(B_sz, n_groups, x.shape[2], 4))
    if has_db:
        assert db_partial is not None
        args.append(db_partial.view(B_sz, n_groups, x.shape[2]))
    args.append(float(eps))
    kernel(*args)


# Wave 27: amax atomic mode compiled into the E5M2 epilogue (int32 bit-pattern atomicMax is exact
# for non-negative IEEE floats and native on sm_89; "f32" uses TileLang's float AtomicMax).
_FP8_AMAX_MODE = "i32"


def can_use_tilelang_conv_norm_bwd_fp8(
    *,
    x: torch.Tensor,
    bias: Optional[torch.Tensor],
    need_dw: bool,
    need_db: bool,
    need_wgrad: bool,
    quantizer: Any,
) -> Tuple[bool, str]:
    """Capability check for the fused E5M2 (row + col + amax) TileLang conv-norm backward.

    Assumes ``can_use_tilelang_conv_norm(..., is_backward=True)`` already returned ``True``.
    """
    if not need_dw:
        return False, "fp8_requires_dw"
    if need_db and bias is None:
        return False, "fp8_db_without_bias"
    if not need_wgrad:
        return False, "fp8_colwise_not_needed"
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

        if getattr(quantizer, "dtype", None) != _tex.DType.kFloat8E5M2:
            return False, f"fp8_quantizer_not_e5m2({getattr(quantizer, 'dtype', None)})"
    except Exception as exc:  # pragma: no cover - TE missing
        return False, f"fp8_te_unavailable({type(exc).__name__})"
    return True, "ok"


def run_tilelang_conv_norm_bwd_fp8_into(
    *,
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    prefix: Optional[torch.Tensor],
    dq: torch.Tensor,
    dk: torch.Tensor,
    dv: torch.Tensor,
    dx_row: torch.Tensor,
    dx_col: torch.Tensor,
    scale: torch.Tensor,
    amax: torch.Tensor,
    dw_partial: torch.Tensor,
    db_partial: Optional[torch.Tensor],
    num_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    eps: float,
) -> None:
    """Launch ``qkv_conv_silu_l2norm_w4_bwd_e5m2_tl``: E5M2 ``dx_row[M, C]`` + ``dx_col[C, M]`` + amax."""
    B_sz, T_len, C = x.shape
    M = B_sz * T_len
    if dx_row.dtype != torch.float8_e5m2 or tuple(dx_row.shape) != (M, C) or not dx_row.is_contiguous():
        raise RuntimeError(f"dx_row must be contiguous float8_e5m2 [{M}, {C}], got {dx_row.dtype}/{tuple(dx_row.shape)}")
    if dx_col.dtype != torch.float8_e5m2 or tuple(dx_col.shape) != (C, M) or not dx_col.is_contiguous():
        raise RuntimeError(f"dx_col must be contiguous float8_e5m2 [{C}, {M}], got {dx_col.dtype}/{tuple(dx_col.shape)}")
    has_prefix = prefix is not None
    has_bias = bias is not None
    has_db = db_partial is not None
    n_groups = (T_len + _BWD_G_TOKENS - 1) // _BWD_G_TOKENS

    kernel = get_compiled_tilelang_conv_norm_bwd_kernel(
        H=num_heads,
        K=head_k_dim,
        V=head_v_dim,
        w_dtype=weight.dtype,
        b_dtype=(bias.dtype if bias is not None else weight.dtype),
        has_prefix=has_prefix,
        has_bias=has_bias,
        has_dx=True,
        has_dw=True,
        has_db=has_db,
        fp8_out=True,
        amax_mode=_FP8_AMAX_MODE,
    )

    args = [x]
    if has_prefix:
        args.append(prefix)
    args.append(weight)
    if has_bias:
        args.append(bias)
    args.extend([
        dq.view(B_sz, T_len, num_heads * head_k_dim),
        dk.view(B_sz, T_len, num_heads * head_k_dim),
        dv.view(B_sz, T_len, num_heads * head_v_dim),
        dx_row.view(B_sz, T_len, C),
        dx_col.view(C, B_sz, T_len),
        scale.view(1),
        amax.view(1).view(torch.int32) if _FP8_AMAX_MODE == "i32" else amax.view(1),
        dw_partial.view(B_sz, n_groups, C, 4),
    ])
    if has_db:
        assert db_partial is not None
        args.append(db_partial.view(B_sz, n_groups, C))
    args.append(float(eps))
    kernel(*args)


def inspect_tilelang_conv_norm_resources(
    k_obj: Any,
    target_sym: Optional[str] = None,
) -> Dict[str, Any]:
    """Fail-closed inspection of compiled TileLang conv-norm kernel REG / SHARED / LOCAL usage."""
    known_syms = (
        "qkv_conv_silu_l2norm_w4_fwd_tl",
        "qkv_conv_silu_l2norm_w4_bwd_e5m2_tl",
        "qkv_conv_silu_l2norm_w4_bwd_tl",
    )
    candidates: list[str] = []
    seen_ids: set[int] = set()
    dyn_smem_attr = 0
    detected_sym: Optional[str] = target_sym

    def _collect(obj: Any, depth: int) -> None:
        nonlocal dyn_smem_attr, detected_sym
        if obj is None or id(obj) in seen_ids or depth > 6:
            return
        seen_ids.add(id(obj))
        if isinstance(obj, (str, Path)):
            s = str(obj)
            if detected_sym is None:
                for sym in known_syms:
                    if sym in s:
                        detected_sym = sym
                        break
            if s.endswith((".so", ".cubin")) and os.path.isfile(s):
                candidates.append(s)
            return
        attrs = getattr(obj, "attrs", None)
        if attrs is not None:
            try:
                if "dyn_shared_memory_buf" in attrs:
                    dyn_smem_attr = max(dyn_smem_attr, int(attrs["dyn_shared_memory_buf"]))
            except Exception:
                pass
        if detected_sym is None:
            get_src = getattr(obj, "get_kernel_source", None)
            if callable(get_src):
                try:
                    src_txt = str(get_src())
                    for sym in known_syms:
                        if sym in src_txt:
                            detected_sym = sym
                            break
                except Exception:
                    pass
        for attr in (
            "libpath", "lib_path", "cubin_path", "so_path",
            "adapter", "lib_generator", "artifact", "kernel", "mod", "prim_func",
            "_lib_path", "lib", "wrapper",
        ):
            if hasattr(obj, attr):
                try:
                    _collect(getattr(obj, attr), depth + 1)
                except Exception:
                    pass
        try:
            d = vars(obj)
        except TypeError:
            d = None
        if isinstance(d, dict):
            for v in d.values():
                if isinstance(v, (str, Path)):
                    _collect(v, depth + 1)
                elif depth < 5 and hasattr(v, "__dict__"):
                    _collect(v, depth + 1)

    _collect(k_obj, 0)
    search_syms = (detected_sym,) if detected_sym is not None else known_syms

    lib_path: Optional[str] = candidates[0] if candidates else None
    if lib_path is None:
        cache_roots = []
        env_dir = os.environ.get("TILELANG_CACHE_DIR", "").strip()
        if env_dir:
            cache_roots.append(Path(env_dir))
        cache_roots.append(Path.home() / ".tilelang" / "cache")
        matched: list[tuple[float, str]] = []
        for root in cache_roots:
            if not root.is_dir():
                continue
            for p in root.rglob("*"):
                if p.is_file() and p.suffix in (".so", ".cubin"):
                    try:
                        blob = p.read_bytes()
                        if any(sym.encode("ascii") in blob for sym in search_syms):
                            matched.append((p.stat().st_mtime, str(p)))
                    except Exception:
                        pass
        if matched:
            matched.sort(reverse=True)
            lib_path = matched[0][1]

    if not lib_path or not os.path.isfile(lib_path):
        raise RuntimeError(
            f"Fail-closed: could not locate compiled TileLang .so/.cubin for {search_syms}"
        )

    def _run_cuobjdump(path: str) -> Optional[Tuple[str, int, int, int, int]]:
        proc = subprocess.run(
            ["cuobjdump", "-res-usage", path],
            capture_output=True,
            text=True,
            check=False,
        )
        out_txt = proc.stdout + "\n" + proc.stderr
        matched_sym = search_syms[0]
        sec_txt = out_txt
        for sym in search_syms:
            m_fn = re.search(
                rf"Function\s+\S*{sym}\S*:.*?(?=\n\s*Function\s+|\Z)",
                out_txt,
                flags=re.DOTALL,
            )
            if m_fn:
                sec_txt = m_fn.group(0)
                matched_sym = sym
                break
        m_reg = re.search(r"REG:(\d+)", sec_txt)
        m_smem = re.search(r"SHARED:(\d+)", sec_txt)
        m_loc = re.search(r"LOCAL:(\d+)", sec_txt)
        m_stk = re.search(r"STACK:(\d+)", sec_txt)
        if m_reg and m_loc:
            return (
                matched_sym,
                int(m_reg.group(1)),
                int(m_smem.group(1)) if m_smem else 0,
                int(m_loc.group(1)),
                int(m_stk.group(1)) if m_stk else 0,
            )
        return None

    parent_dir = Path(lib_path).parent
    probe_files: list[str] = []
    for ext in (".cubin", ".fatbin", ".so", ".o"):
        for p in sorted(parent_dir.glob(f"*{ext}")):
            sp = str(p)
            if sp not in probe_files:
                probe_files.append(sp)
    if lib_path not in probe_files:
        probe_files.append(lib_path)

    parsed: Optional[Tuple[str, int, int, int, int]] = None
    resolved_bin = lib_path
    for pf in probe_files:
        parsed = _run_cuobjdump(pf)
        if parsed is not None:
            resolved_bin = pf
            break

    if parsed is None:
        import struct
        import tempfile

        blob = Path(lib_path).read_bytes()
        off = 0
        while True:
            idx = blob.find(b"\x7fELF", off)
            if idx < 0 or idx + 20 > len(blob):
                break
            e_machine = struct.unpack_from("<H", blob, idx + 18)[0]
            if e_machine == 190:
                with tempfile.NamedTemporaryFile(suffix=".cubin", delete=False) as tf:
                    tf.write(blob[idx:])
                    tmp_cubin = tf.name
                try:
                    parsed = _run_cuobjdump(tmp_cubin)
                    if parsed is not None:
                        resolved_bin = f"{lib_path}@elf+{idx}"
                        break
                finally:
                    try:
                        os.unlink(tmp_cubin)
                    except OSError:
                        pass
            off = idx + 4

    if parsed is None:
        siblings = sorted(p.name for p in parent_dir.iterdir()) if parent_dir.is_dir() else []
        raise RuntimeError(
            f"Fail-closed: could not parse REG/LOCAL from cuobjdump -res-usage in {parent_dir} "
            f"(siblings={siblings})"
        )

    matched_sym, n_reg, n_smem, n_loc, n_stk = parsed
    dyn_smem = dyn_smem_attr
    src_blobs: list[str] = []
    get_src = getattr(k_obj, "get_kernel_source", None)
    if callable(get_src):
        try:
            src_blobs.append(str(get_src()))
        except Exception:
            pass
    if parent_dir.is_dir():
        for p in sorted(parent_dir.iterdir()):
            if p.is_file() and p.suffix in (".cu", ".cc", ".cpp", ".c", ".h", ".json", ".txt"):
                try:
                    src_blobs.append(p.read_text(encoding="utf-8", errors="ignore"))
                except Exception:
                    pass
    for txt in src_blobs:
        for pat in (
            r"cudaFuncAttributeMaxDynamicSharedMemorySize\s*,\s*(\d+)",
            r'"dyn_shared_memory_buf"\s*:\s*(\d+)',
            r"dyn_shared_memory_buf\s*[:=]\s*(\d+)",
            r"dyn_smem_bytes\s*=\s*(\d+)",
            r"smem_size\s*=\s*(\d+)",
        ):
            for m_d in re.finditer(pat, txt):
                dyn_smem = max(dyn_smem, int(m_d.group(1)))
    if dyn_smem == 0:
        for txt in src_blobs:
            for m_off in re.finditer(r"buf_dyn_shmem\s*\+\s*(\d+)", txt):
                dyn_smem = max(dyn_smem, int(m_off.group(1)))

    return {
        "libpath": resolved_bin,
        "symbol": matched_sym,
        "REG": n_reg,
        "SHARED": n_smem,
        "DYN_SHARED": dyn_smem,
        "SHARED_TOTAL": max(n_smem, dyn_smem),
        "LOCAL": n_loc,
        "STACK": n_stk,
    }
