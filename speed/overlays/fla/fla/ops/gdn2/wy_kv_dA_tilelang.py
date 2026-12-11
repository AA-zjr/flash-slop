# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Wave 21 v2: TileLang rewrite of ``chunk_gdn2_bwd_kernel_wy_kv_dA`` with strict 4-tier memory control.

Design targets NVIDIA Ada (L40S ``sm_89``: 99 KiB SMEM/SM, 65,536 regs/SM, 48 warps/SM):
  1. Single-pass V-sweep with overlapped ``T.async_copy`` (``cp.async``) + ``T.ptx_wait_group``
     on even-T production chunks (0 global-load staging registers, overlapping HBM DMA with TC GEMMs).
  2. Transpose-free ``A`` via ``T.gemm(s_A, ..., transpose_A=True)`` (``ldmatrix.x4.trans``).
  3. 4-tile SMEM reuse (``s_A``, ``s_v0``, ``s_v1``, ``s_h``, ``s_dh`` + ``s_part`` + ``s_dgk``):
     <= 41.25 KiB SMEM at ``BV=64``, <= 25.25 KiB SMEM at ``BV=32`` (2+ CTAs/SM).
  4. 1-reg/thread ``(4, K)`` strip reductions (eliminating ``f_hdh`` & ``f_kdk_t``, -32 regs/thread)
     + ``--maxrregcount=128`` for ``num_warps >= 8`` (2 CTAs/SM or 16 warps/SM = 33.3% occupancy,
     0 local spills ``LOCAL == 0``).
  5. Separate ``is_even_t=False`` tail-chunk specialization for ragged sequences (never bulk ``T.copy``
     past ``T``) and lazy ``tilelang`` import so CPU Gate 0 runs cleanly without ``tilelang``.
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
_VALID_BV_MODES = frozenset({"auto", "32", "64", "32w4", "32w8", "64w8", "64w16"})

_TILELANG_MOD: Any = None
_TILELANG_CHECKED: bool = False
_TILELANG_IMPORT_ERR: Optional[str] = None
T: Any = None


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


def validate_tilelang_wy_env() -> Tuple[str, bool, str]:
    """Fail-closed validation of Wave 21 TileLang WY backward env vars.

    Returns ``(mode, require, bv_spec)``.
    """
    mode = os.environ.get("GDN2_TILELANG_WY_BWD", "auto").strip().lower()
    if mode not in _VALID_ENABLE_MODES:
        raise RuntimeError(
            f"GDN2_TILELANG_WY_BWD must be one of {sorted(_VALID_ENABLE_MODES)}, got {mode!r}"
        )
    req_raw = os.environ.get("GDN2_REQUIRE_TILELANG_WY_BWD", "0").strip()
    if req_raw not in _VALID_BOOL_FLAGS:
        raise RuntimeError(
            f"GDN2_REQUIRE_TILELANG_WY_BWD must be '0' or '1', got {req_raw!r}"
        )
    require = req_raw == "1"
    bv_spec = os.environ.get("GDN2_TILELANG_WY_BV", "auto").strip().lower()
    if bv_spec not in _VALID_BV_MODES:
        raise RuntimeError(
            f"GDN2_TILELANG_WY_BV must be one of {sorted(_VALID_BV_MODES)}, got {bv_spec!r}"
        )
    if require and mode == "0":
        raise RuntimeError(
            "GDN2_REQUIRE_TILELANG_WY_BWD=1 conflicts with GDN2_TILELANG_WY_BWD=0"
        )
    return mode, require, bv_spec


def resolve_tilelang_wy_bv_warps(V: int, bv_spec: Optional[str] = None, K: int = 64) -> Tuple[int, int]:
    """Resolve ``(BV, num_warps)`` for ``chunk_gdn2_bwd_kernel_wy_kv_dA_tl``."""
    spec = (
        os.environ.get("GDN2_TILELANG_WY_BV", "auto").strip().lower()
        if bv_spec is None
        else bv_spec.strip().lower()
    )
    if spec not in _VALID_BV_MODES:
        raise RuntimeError(
            f"GDN2_TILELANG_WY_BV must be one of {sorted(_VALID_BV_MODES)}, got {spec!r}"
        )
    bv64 = 64 if (V >= 64 and (V % 64) == 0) else 32
    can_w16 = (K >= 64) and (V >= 64) and ((V % 64) == 0)
    if spec in ("auto", "64w16"):
        return (64, 16) if can_w16 else (bv64, 8)
    if spec == "32":
        return 32, 8
    if spec == "64":
        return bv64, 8
    if spec == "32w4":
        return 32, 4
    if spec == "32w8":
        return 32, 8
    if spec == "64w8":
        return bv64, 8
    raise RuntimeError(f"Unhandled GDN2_TILELANG_WY_BV={spec!r}")


def can_use_tilelang_wy_kv_dA(
    *,
    v: torch.Tensor,
    v_new: torch.Tensor,
    w_gate: torch.Tensor,
    u_wy: torch.Tensor,
    w_wy: torch.Tensor,
    kg: torch.Tensor,
    g: torch.Tensor,
    A: torch.Tensor,
    h: torch.Tensor,
    do: torch.Tensor,
    dh: torch.Tensor,
    dv: torch.Tensor,
    cu_seqlens: Optional[torch.LongTensor],
    BT: int,
    K: int,
    V: int,
    inter_dtype: torch.dtype,
    dA_dtype: torch.dtype,
) -> Tuple[bool, str]:
    """Check whether the Wave 21 TileLang kernel can service this call.

    Always validates env flags fail-closed. If ``GDN2_REQUIRE_TILELANG_WY_BWD=1``
    and the call is ineligible or ``tilelang`` is unavailable, raises ``RuntimeError``.
    """
    mode, require, bv_spec = validate_tilelang_wy_env()
    if mode == "0":
        return False, "disabled"

    reason: Optional[str] = None
    if not is_tilelang_available():
        reason = f"tilelang_unavailable ({get_tilelang_import_error()})"
    elif not v.is_cuda:
        reason = "non_cuda"
    elif cu_seqlens is not None:
        reason = "varlen_unsupported"
    elif BT != 64:
        reason = f"unsupported_BT={BT}"
    elif K not in (32, 64):
        reason = f"unsupported_K={K}"
    elif V < 32 or (V % 32) != 0:
        reason = f"unsupported_V={V}"
    elif inter_dtype not in (torch.bfloat16, torch.float32):
        reason = f"unsupported_inter_dtype={inter_dtype}"
    elif dA_dtype not in (torch.bfloat16, torch.float32):
        reason = f"unsupported_dA_dtype={dA_dtype}"
    elif g.dtype != torch.float32:
        reason = f"unsupported_g_dtype={g.dtype}"
    else:
        bf16_inputs = (v, v_new, w_gate, u_wy, w_wy, kg, A, h, do, dh, dv)
        for idx, t in enumerate(bf16_inputs):
            if t.dtype != torch.bfloat16:
                reason = f"input_{idx}_dtype={t.dtype}"
                break
        if reason is None:
            for idx, t in enumerate((*bf16_inputs, g)):
                if not t.is_contiguous():
                    reason = f"input_{idx}_non_contiguous"
                    break

    if reason is not None:
        if require:
            raise RuntimeError(
                f"GDN2_REQUIRE_TILELANG_WY_BWD=1 but TileLang WY backward is ineligible: {reason}"
            )
        return False, reason

    resolve_tilelang_wy_bv_warps(V, bv_spec, K=K)
    return True, "ok"


def _dtype_to_str(dt: torch.dtype) -> str:
    if dt == torch.bfloat16:
        return "bfloat16"
    if dt == torch.float32:
        return "float32"
    if dt == torch.float16:
        return "float16"
    raise RuntimeError(f"Unsupported TileLang dtype: {dt}")


@functools.lru_cache(maxsize=64)
def _get_compiled_kernel(
    H: int,
    K: int,
    V: int,
    BT: int,
    BV: int,
    num_warps: int,
    inter_dtype_str: str,
    dA_dtype_str: str,
    state_v_first: bool,
    fuse_w_sigmoid: bool,
    gk_is_last_only: bool,
    fuse_dAqk: bool,
    is_even_t: bool = True,
):
    """Build & cache the TileLang JIT kernel for a static specialization key."""
    tilelang = _get_tilelang()
    if tilelang is None or T is None:
        raise RuntimeError(f"tilelang is not installed: {get_tilelang_import_error()}")

    dtype_map = {
        "bfloat16": T.bfloat16,
        "float32": T.float32,
        "float16": T.float16,
    }
    _dtype = T.bfloat16
    _inter_dtype = dtype_map[inter_dtype_str]
    _dA_dtype = dtype_map[dA_dtype_str]

    _H = int(H)
    _K = int(K)
    _V = int(V)
    _BT = int(BT)
    _BV = int(BV)
    _NV = _V // _BV
    _threads = int(num_warps) * 32
    _TS = bool(state_v_first)
    _FUSE_W_SIGMOID = bool(fuse_w_sigmoid)
    _GK_IS_LAST_ONLY = bool(gk_is_last_only)
    _FUSE_DAQK = bool(fuse_dAqk)
    _IS_EVEN_T = bool(is_even_t)
    _hD1, _hD2 = (_V, _K) if _TS else (_K, _V)
    _thD1, _thD2 = (_BV, _K) if _TS else (_K, _BV)

    pass_cfg: Dict[Any, Any] = {
        tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
        tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
    }
    if int(num_warps) >= 8:
        pass_cfg[tilelang.PassConfigKey.TL_DEVICE_COMPILE_FLAGS] = ["--maxrregcount=128"]

    @tilelang.jit(pass_configs=pass_cfg)
    def _build():
        B_d, T_d, NT_d, total_h_d = T.dynamic("B, T, NT, total_h")

        v_s = (B_d, T_d, _H, _V)
        k_s = (B_d, T_d, _H, _K)
        g_s = (B_d, NT_d, _H, _K) if _GK_IS_LAST_ONLY else (B_d, T_d, _H, _K)
        A_s = (B_d, T_d, _H, _BT)
        h_s = (total_h_d, _hD1, _hD2)
        sl_s = (B_d, NT_d, _H, _K)

        @T.macro
        def _body(
            v,
            v_new,
            w_gate,
            u_wy,
            w_wy,
            kg,
            g,
            A,
            h,
            do,
            dh,
            dv,
            dv2,
            dw,
            dq_raw,
            dk_raw,
            dkgb,
            s_last,
            dA,
            dAqk,
            scale,
        ):
            with T.Kernel(NT_d, B_d * _H, threads=_threads) as (i_t, i_bh):
                i_b = i_bh // _H
                i_h = i_bh % _H
                t_s = i_t * _BT
                h_idx = (i_b * NT_d + i_t) * _H + i_h
                is_full = (t_s + _BT) <= T_d

                # ========== Tier 1: Shared Memory (4-tile reuse, <= 41.25 KiB @ BV=64) ==========
                s_A = T.alloc_shared((_BT, _BT), _dtype)
                s_v0 = T.alloc_shared((_BT, _BV), _dtype)
                s_v1 = T.alloc_shared((_BT, _BV), _dtype)
                s_h = T.alloc_shared((_thD1, _thD2), _dtype)
                s_dh = T.alloc_shared((_thD1, _thD2), _dtype)
                s_part = T.alloc_shared((4, _K), T.float32)
                s_dgk = T.alloc_shared((_K,), T.float32)

                for _k in T.Parallel(_K):
                    s_dgk[_k] = 0.0

                # Load A without transpose (use transpose_A=True in T.gemm -> ldmatrix.x4.trans)
                if _IS_EVEN_T:
                    T.async_copy(A[i_b, t_s:t_s + _BT, i_h, 0:_BT], s_A)
                else:
                    if is_full:
                        T.copy(A[i_b, t_s:t_s + _BT, i_h, 0:_BT], s_A)
                    else:
                        for r, c in T.Parallel(_BT, _BT):
                            if (t_s + r) < T_d:
                                s_A[r, c] = A[i_b, t_s + r, i_h, c]
                            else:
                                s_A[r, c] = T.cast(0, _dtype)

                # ========== Tier 2: Persistent FP32 Register Accumulators ==========
                f_dAkk = T.alloc_fragment((_BT, _BT), T.float32)
                f_dq = T.alloc_fragment((_BT, _K), T.float32)
                f_dk = T.alloc_fragment((_BT, _K), T.float32)
                f_dw_flow = T.alloc_fragment((_BT, _K), T.float32)
                T.clear(f_dAkk)
                T.clear(f_dq)
                T.clear(f_dk)
                T.clear(f_dw_flow)

                if _FUSE_DAQK:
                    f_dAqk = T.alloc_fragment((_BT, _BT), T.float32)
                    T.clear(f_dAqk)

                # Short-lived V-loop fragment + 1-reg/thread (4, K) reduction accumulator
                f_dvb = T.alloc_fragment((_BT, _BV), T.float32)
                f_part = T.alloc_fragment((4, _K), T.float32)

                # ========== Single-Pass V-Sweep ==========
                for i_v in T.serial(_NV):
                    v_off = i_v * _BV

                    if _IS_EVEN_T:
                        # Burst 1: issue dv, h, v, dh via cp.async; wait for A/dv/h while v & dh stay in flight
                        T.async_copy(dv[i_b, t_s:t_s + _BT, i_h, v_off:v_off + _BV], s_v0)
                        if _TS:
                            T.async_copy(h[h_idx, v_off:v_off + _BV, 0:_K], s_h)
                        else:
                            T.async_copy(h[h_idx, 0:_K, v_off:v_off + _BV], s_h)
                        T.async_copy(v[i_b, t_s:t_s + _BT, i_h, v_off:v_off + _BV], s_v1)
                        if _TS:
                            T.async_copy(dh[h_idx, v_off:v_off + _BV, 0:_K], s_dh)
                        else:
                            T.async_copy(dh[h_idx, 0:_K, v_off:v_off + _BV], s_dh)
                        T.ptx_wait_group(2)
                        T.sync_threads()

                        # GEMMs overlapped with v & dh DMA
                        if _TS:
                            T.gemm(s_v0, s_h, f_dw_flow)
                        else:
                            T.gemm(s_v0, s_h, f_dw_flow, transpose_B=True)
                        T.clear(f_dvb)
                        T.gemm(s_A, s_v0, f_dvb, transpose_A=True)
                        T.sync_threads()

                        # Issue w_gate -> s_v0; wait for v & dh while w_gate stays in flight
                        T.async_copy(w_gate[i_b, t_s:t_s + _BT, i_h, v_off:v_off + _BV], s_v0)
                        T.ptx_wait_group(1)
                        T.sync_threads()

                        # Overlap 1-reg/thread (4, K) dgk reduction with w_gate DMA
                        for gg, k_i in T.Parallel(4, _K):
                            f_part[gg, k_i] = 0.0
                        for v_local in T.serial(_BV // 4):
                            for gg, k_i in T.Parallel(4, _K):
                                vv = gg * (_BV // 4) + v_local
                                h_val = s_h[vv, k_i] if _TS else s_h[k_i, vv]
                                dh_val = s_dh[vv, k_i] if _TS else s_dh[k_i, vv]
                                f_part[gg, k_i] = f_part[gg, k_i] + T.cast(h_val, T.float32) * T.cast(dh_val, T.float32)
                        for gg, k_i in T.Parallel(4, _K):
                            s_part[gg, k_i] = f_part[gg, k_i]
                        T.ptx_wait_group(0)
                        T.sync_threads()

                        for k_i in T.Parallel(_K):
                            s_dgk[k_i] = s_dgk[k_i] + s_part[0, k_i] + s_part[1, k_i] + s_part[2, k_i] + s_part[3, k_i]

                        # Compute dv2 -> s_v0, dw -> s_v1 in-place
                        for r, c in T.Parallel(_BT, _BV):
                            wg_f = T.cast(s_v0[r, c], T.float32)
                            if _FUSE_W_SIGMOID:
                                wg_f = T.sigmoid(wg_f)
                            v_f = T.cast(s_v1[r, c], T.float32)
                            dvb_f = f_dvb[r, c]
                            s_v0[r, c] = T.cast(dvb_f * wg_f, _dtype)
                            dw_f = dvb_f * v_f
                            if _FUSE_W_SIGMOID:
                                dw_f = dw_f * wg_f * (1.0 - wg_f)
                            s_v1[r, c] = T.cast(dw_f, _dtype)
                        T.sync_threads()

                        T.copy(s_v0, dv2[i_b, t_s:t_s + _BT, i_h, v_off:v_off + _BV])
                        T.copy(s_v1, dw[i_b, t_s:t_s + _BT, i_h, v_off:v_off + _BV])
                        T.sync_threads()

                        # Overlap u_wy DMA with f_dvb -> s_v0 cast
                        T.async_copy(u_wy[i_b, t_s:t_s + _BT, i_h, v_off:v_off + _BV], s_v1)
                        for r, c in T.Parallel(_BT, _BV):
                            s_v0[r, c] = T.cast(f_dvb[r, c], _dtype)
                        T.ptx_wait_group(0)
                        T.sync_threads()

                        T.gemm(s_v0, s_v1, f_dAkk, transpose_B=True)
                        T.sync_threads()

                        # Burst 2: load do & v_new via cp.async, then 3 back-to-back GEMMs
                        T.async_copy(do[i_b, t_s:t_s + _BT, i_h, v_off:v_off + _BV], s_v0)
                        T.async_copy(v_new[i_b, t_s:t_s + _BT, i_h, v_off:v_off + _BV], s_v1)
                        T.ptx_wait_group(0)
                        T.sync_threads()

                        if _TS:
                            T.gemm(s_v0, s_h, f_dq)
                            T.gemm(s_v1, s_dh, f_dk)
                        else:
                            T.gemm(s_v0, s_h, f_dq, transpose_B=True)
                            T.gemm(s_v1, s_dh, f_dk, transpose_B=True)
                        if _FUSE_DAQK:
                            T.gemm(s_v0, s_v1, f_dAqk, transpose_B=True)
                        T.sync_threads()
                    else:
                        # Ragged-T tail-safe path
                        if is_full:
                            T.copy(dv[i_b, t_s:t_s + _BT, i_h, v_off:v_off + _BV], s_v0)
                        else:
                            for r, c in T.Parallel(_BT, _BV):
                                if (t_s + r) < T_d:
                                    s_v0[r, c] = dv[i_b, t_s + r, i_h, v_off + c]
                                else:
                                    s_v0[r, c] = T.cast(0, _dtype)

                        if _TS:
                            T.copy(h[h_idx, v_off:v_off + _BV, 0:_K], s_h)
                        else:
                            T.copy(h[h_idx, 0:_K, v_off:v_off + _BV], s_h)

                        if _TS:
                            T.gemm(s_v0, s_h, f_dw_flow)
                        else:
                            T.gemm(s_v0, s_h, f_dw_flow, transpose_B=True)

                        T.clear(f_dvb)
                        T.gemm(s_A, s_v0, f_dvb, transpose_A=True)
                        T.sync_threads()

                        if is_full:
                            T.copy(w_gate[i_b, t_s:t_s + _BT, i_h, v_off:v_off + _BV], s_v0)
                            T.copy(v[i_b, t_s:t_s + _BT, i_h, v_off:v_off + _BV], s_v1)
                        else:
                            for r, c in T.Parallel(_BT, _BV):
                                if (t_s + r) < T_d:
                                    s_v0[r, c] = w_gate[i_b, t_s + r, i_h, v_off + c]
                                    s_v1[r, c] = v[i_b, t_s + r, i_h, v_off + c]
                                else:
                                    s_v0[r, c] = T.cast(0, _dtype)
                                    s_v1[r, c] = T.cast(0, _dtype)
                        T.sync_threads()

                        for r, c in T.Parallel(_BT, _BV):
                            wg_f = T.cast(s_v0[r, c], T.float32)
                            if _FUSE_W_SIGMOID:
                                wg_f = T.sigmoid(wg_f)
                            v_f = T.cast(s_v1[r, c], T.float32)
                            dvb_f = f_dvb[r, c]
                            s_v0[r, c] = T.cast(dvb_f * wg_f, _dtype)
                            dw_f = dvb_f * v_f
                            if _FUSE_W_SIGMOID:
                                dw_f = dw_f * wg_f * (1.0 - wg_f)
                            s_v1[r, c] = T.cast(dw_f, _dtype)
                        T.sync_threads()

                        if is_full:
                            T.copy(s_v0, dv2[i_b, t_s:t_s + _BT, i_h, v_off:v_off + _BV])
                            T.copy(s_v1, dw[i_b, t_s:t_s + _BT, i_h, v_off:v_off + _BV])
                        else:
                            for r, c in T.Parallel(_BT, _BV):
                                if (t_s + r) < T_d:
                                    dv2[i_b, t_s + r, i_h, v_off + c] = s_v0[r, c]
                                    dw[i_b, t_s + r, i_h, v_off + c] = s_v1[r, c]
                        T.sync_threads()

                        for r, c in T.Parallel(_BT, _BV):
                            s_v0[r, c] = T.cast(f_dvb[r, c], _dtype)
                        if is_full:
                            T.copy(u_wy[i_b, t_s:t_s + _BT, i_h, v_off:v_off + _BV], s_v1)
                        else:
                            for r, c in T.Parallel(_BT, _BV):
                                if (t_s + r) < T_d:
                                    s_v1[r, c] = u_wy[i_b, t_s + r, i_h, v_off + c]
                                else:
                                    s_v1[r, c] = T.cast(0, _dtype)
                        T.sync_threads()

                        T.gemm(s_v0, s_v1, f_dAkk, transpose_B=True)
                        T.sync_threads()

                        if is_full:
                            T.copy(do[i_b, t_s:t_s + _BT, i_h, v_off:v_off + _BV], s_v0)
                            T.copy(v_new[i_b, t_s:t_s + _BT, i_h, v_off:v_off + _BV], s_v1)
                        else:
                            for r, c in T.Parallel(_BT, _BV):
                                if (t_s + r) < T_d:
                                    s_v0[r, c] = do[i_b, t_s + r, i_h, v_off + c]
                                    s_v1[r, c] = v_new[i_b, t_s + r, i_h, v_off + c]
                                else:
                                    s_v0[r, c] = T.cast(0, _dtype)
                                    s_v1[r, c] = T.cast(0, _dtype)

                        if _TS:
                            T.copy(dh[h_idx, v_off:v_off + _BV, 0:_K], s_dh)
                        else:
                            T.copy(dh[h_idx, 0:_K, v_off:v_off + _BV], s_dh)

                        if _TS:
                            T.gemm(s_v0, s_h, f_dq)
                            T.gemm(s_v1, s_dh, f_dk)
                        else:
                            T.gemm(s_v0, s_h, f_dq, transpose_B=True)
                            T.gemm(s_v1, s_dh, f_dk, transpose_B=True)

                        if _FUSE_DAQK:
                            T.gemm(s_v0, s_v1, f_dAqk, transpose_B=True)

                        for gg, k_i in T.Parallel(4, _K):
                            f_part[gg, k_i] = 0.0
                        for v_local in T.serial(_BV // 4):
                            for gg, k_i in T.Parallel(4, _K):
                                vv = gg * (_BV // 4) + v_local
                                h_val = s_h[vv, k_i] if _TS else s_h[k_i, vv]
                                dh_val = s_dh[vv, k_i] if _TS else s_dh[k_i, vv]
                                f_part[gg, k_i] = f_part[gg, k_i] + T.cast(h_val, T.float32) * T.cast(dh_val, T.float32)
                        for gg, k_i in T.Parallel(4, _K):
                            s_part[gg, k_i] = f_part[gg, k_i]
                        T.sync_threads()
                        for k_i in T.Parallel(_K):
                            s_dgk[k_i] = s_dgk[k_i] + s_part[0, k_i] + s_part[1, k_i] + s_part[2, k_i] + s_part[3, k_i]
                        T.sync_threads()

                # ========== Epilogue (all V-loop SMEM tiles are dead -> StorageRewrite overlaps) ==========
                # 1. Store dq_raw and dk_raw
                s_k_out = T.alloc_shared((_BT, _K), _inter_dtype)
                for r, c in T.Parallel(_BT, _K):
                    s_k_out[r, c] = T.cast(f_dq[r, c], _inter_dtype)
                T.sync_threads()
                if _IS_EVEN_T:
                    T.copy(s_k_out, dq_raw[i_b, t_s:t_s + _BT, i_h, 0:_K])
                elif is_full:
                    T.copy(s_k_out, dq_raw[i_b, t_s:t_s + _BT, i_h, 0:_K])
                else:
                    for r, c in T.Parallel(_BT, _K):
                        if (t_s + r) < T_d:
                            dq_raw[i_b, t_s + r, i_h, c] = s_k_out[r, c]
                T.sync_threads()

                for r, c in T.Parallel(_BT, _K):
                    s_k_out[r, c] = T.cast(f_dk[r, c], _inter_dtype)
                T.sync_threads()
                if _IS_EVEN_T:
                    T.copy(s_k_out, dk_raw[i_b, t_s:t_s + _BT, i_h, 0:_K])
                elif is_full:
                    T.copy(s_k_out, dk_raw[i_b, t_s:t_s + _BT, i_h, 0:_K])
                else:
                    for r, c in T.Parallel(_BT, _K):
                        if (t_s + r) < T_d:
                            dk_raw[i_b, t_s + r, i_h, c] = s_k_out[r, c]
                T.sync_threads()

                # 2. Compute s_last = s_dgk * exp2(g_last) + sum_r(kg[r, c] * f_dk[r, c])
                s_k_bf16 = T.alloc_shared((_BT, _K), _dtype)
                s_f32_stage = T.alloc_shared((_BT, _K), T.float32)
                if _IS_EVEN_T:
                    T.async_copy(kg[i_b, t_s:t_s + _BT, i_h, 0:_K], s_k_bf16)
                    T.copy(f_dk, s_f32_stage)
                    T.ptx_wait_group(0)
                else:
                    T.copy(f_dk, s_f32_stage)
                    if is_full:
                        T.copy(kg[i_b, t_s:t_s + _BT, i_h, 0:_K], s_k_bf16)
                    else:
                        for r, c in T.Parallel(_BT, _K):
                            if (t_s + r) < T_d:
                                s_k_bf16[r, c] = kg[i_b, t_s + r, i_h, c]
                            else:
                                s_k_bf16[r, c] = T.cast(0, _dtype)
                T.sync_threads()

                s_gn = T.alloc_shared((_K,), T.float32)
                if _GK_IS_LAST_ONLY:
                    for _k in T.Parallel(_K):
                        s_gn[_k] = g[i_b, i_t, i_h, _k]
                else:
                    last_t = T.min(t_s + _BT, T_d) - 1
                    for _k in T.Parallel(_K):
                        s_gn[_k] = g[i_b, last_t, i_h, _k]

                for gg, k_i in T.Parallel(4, _K):
                    f_part[gg, k_i] = 0.0
                for r_local in T.serial(_BT // 4):
                    for gg, k_i in T.Parallel(4, _K):
                        rr = gg * (_BT // 4) + r_local
                        f_part[gg, k_i] = f_part[gg, k_i] + T.cast(s_k_bf16[rr, k_i], T.float32) * s_f32_stage[rr, k_i]
                for gg, k_i in T.Parallel(4, _K):
                    s_part[gg, k_i] = f_part[gg, k_i]
                T.sync_threads()

                for k_i in T.Parallel(_K):
                    kdk_sum = s_part[0, k_i] + s_part[1, k_i] + s_part[2, k_i] + s_part[3, k_i]
                    s_last[i_b, i_t, i_h, k_i] = s_dgk[k_i] * T.exp2(s_gn[k_i]) + kdk_sum

                # 3. dkgb = A^T @ (-dw_flow), store dkgb, and dAkk += dkgb @ w_wy^T
                for r, c in T.Parallel(_BT, _K):
                    s_k_bf16[r, c] = T.cast(-f_dw_flow[r, c], _dtype)
                T.sync_threads()

                f_dkgb = T.alloc_fragment((_BT, _K), T.float32)
                T.clear(f_dkgb)
                T.gemm(s_A, s_k_bf16, f_dkgb, transpose_A=True)
                T.sync_threads()

                s_dkgb_out = T.alloc_shared((_BT, _K), _inter_dtype)
                for r, c in T.Parallel(_BT, _K):
                    s_dkgb_out[r, c] = T.cast(f_dkgb[r, c], _inter_dtype)
                T.sync_threads()
                if _IS_EVEN_T:
                    T.copy(s_dkgb_out, dkgb[i_b, t_s:t_s + _BT, i_h, 0:_K])
                elif is_full:
                    T.copy(s_dkgb_out, dkgb[i_b, t_s:t_s + _BT, i_h, 0:_K])
                else:
                    for r, c in T.Parallel(_BT, _K):
                        if (t_s + r) < T_d:
                            dkgb[i_b, t_s + r, i_h, c] = s_dkgb_out[r, c]
                T.sync_threads()

                s_w_bf16 = T.alloc_shared((_BT, _K), _dtype)
                if _IS_EVEN_T:
                    T.async_copy(w_wy[i_b, t_s:t_s + _BT, i_h, 0:_K], s_w_bf16)
                    for r, c in T.Parallel(_BT, _K):
                        s_k_bf16[r, c] = T.cast(f_dkgb[r, c], _dtype)
                    T.ptx_wait_group(0)
                else:
                    for r, c in T.Parallel(_BT, _K):
                        s_k_bf16[r, c] = T.cast(f_dkgb[r, c], _dtype)
                    if is_full:
                        T.copy(w_wy[i_b, t_s:t_s + _BT, i_h, 0:_K], s_w_bf16)
                    else:
                        for r, c in T.Parallel(_BT, _K):
                            if (t_s + r) < T_d:
                                s_w_bf16[r, c] = w_wy[i_b, t_s + r, i_h, c]
                            else:
                                s_w_bf16[r, c] = T.cast(0, _dtype)
                T.sync_threads()

                T.gemm(s_k_bf16, s_w_bf16, f_dAkk, transpose_B=True)
                T.sync_threads()

                # 4. Finalize & store dA = where(r > c & valid, -f_dAkk, 0)
                s_da = T.alloc_shared((_BT, _BT), _dA_dtype)
                for r, c in T.Parallel(_BT, _BT):
                    valid_strict = (r > c) if _IS_EVEN_T else ((r > c) & ((t_s + r) < T_d))
                    s_da[r, c] = T.cast(
                        T.if_then_else(valid_strict, -f_dAkk[r, c], 0.0),
                        _dA_dtype,
                    )
                T.sync_threads()
                if _IS_EVEN_T:
                    T.copy(s_da, dA[i_b, t_s:t_s + _BT, i_h, 0:_BT])
                elif is_full:
                    T.copy(s_da, dA[i_b, t_s:t_s + _BT, i_h, 0:_BT])
                else:
                    for r, c in T.Parallel(_BT, _BT):
                        if (t_s + r) < T_d:
                            dA[i_b, t_s + r, i_h, c] = s_da[r, c]

                # 5. Finalize & store dAqk = where(r >= c & valid, f_dAqk * scale, 0)
                if _FUSE_DAQK:
                    T.sync_threads()
                    for r, c in T.Parallel(_BT, _BT):
                        valid_tril = (r >= c) if _IS_EVEN_T else ((r >= c) & ((t_s + r) < T_d))
                        s_da[r, c] = T.cast(
                            T.if_then_else(valid_tril, f_dAqk[r, c] * scale, 0.0),
                            _dA_dtype,
                        )
                    T.sync_threads()
                    if _IS_EVEN_T:
                        T.copy(s_da, dAqk[i_b, t_s:t_s + _BT, i_h, 0:_BT])
                    elif is_full:
                        T.copy(s_da, dAqk[i_b, t_s:t_s + _BT, i_h, 0:_BT])
                    else:
                        for r, c in T.Parallel(_BT, _BT):
                            if (t_s + r) < T_d:
                                dAqk[i_b, t_s + r, i_h, c] = s_da[r, c]

        # Separate prim_func signatures to avoid TVM buffer-aliasing when FUSE_DAQK=False.
        # Name contains substring "chunk_gdn2_bwd_kernel_wy_kv_dA" for Gate 3 & profiler classification.
        if _FUSE_DAQK:
            @T.prim_func
            def chunk_gdn2_bwd_kernel_wy_kv_dA_tl(
                v: T.Tensor(v_s, _dtype),
                v_new: T.Tensor(v_s, _dtype),
                w_gate: T.Tensor(v_s, _dtype),
                u_wy: T.Tensor(v_s, _dtype),
                w_wy: T.Tensor(k_s, _dtype),
                kg: T.Tensor(k_s, _dtype),
                g: T.Tensor(g_s, T.float32),
                A: T.Tensor(A_s, _dtype),
                h: T.Tensor(h_s, _dtype),
                do: T.Tensor(v_s, _dtype),
                dh: T.Tensor(h_s, _dtype),
                dv: T.Tensor(v_s, _dtype),
                dv2: T.Tensor(v_s, _dtype),
                dw: T.Tensor(v_s, _dtype),
                dq_raw: T.Tensor(k_s, _inter_dtype),
                dk_raw: T.Tensor(k_s, _inter_dtype),
                dkgb: T.Tensor(k_s, _inter_dtype),
                s_last: T.Tensor(sl_s, T.float32),
                dA: T.Tensor(A_s, _dA_dtype),
                dAqk: T.Tensor(A_s, _dA_dtype),
                scale: T.float32,
            ):
                _body(
                    v, v_new, w_gate, u_wy, w_wy, kg, g, A, h, do, dh, dv,
                    dv2, dw, dq_raw, dk_raw, dkgb, s_last, dA, dAqk, scale,
                )

            return chunk_gdn2_bwd_kernel_wy_kv_dA_tl
        else:
            @T.prim_func
            def chunk_gdn2_bwd_kernel_wy_kv_dA_tl(
                v: T.Tensor(v_s, _dtype),
                v_new: T.Tensor(v_s, _dtype),
                w_gate: T.Tensor(v_s, _dtype),
                u_wy: T.Tensor(v_s, _dtype),
                w_wy: T.Tensor(k_s, _dtype),
                kg: T.Tensor(k_s, _dtype),
                g: T.Tensor(g_s, T.float32),
                A: T.Tensor(A_s, _dtype),
                h: T.Tensor(h_s, _dtype),
                do: T.Tensor(v_s, _dtype),
                dh: T.Tensor(h_s, _dtype),
                dv: T.Tensor(v_s, _dtype),
                dv2: T.Tensor(v_s, _dtype),
                dw: T.Tensor(v_s, _dtype),
                dq_raw: T.Tensor(k_s, _inter_dtype),
                dk_raw: T.Tensor(k_s, _inter_dtype),
                dkgb: T.Tensor(k_s, _inter_dtype),
                s_last: T.Tensor(sl_s, T.float32),
                dA: T.Tensor(A_s, _dA_dtype),
            ):
                _body(
                    v, v_new, w_gate, u_wy, w_wy, kg, g, A, h, do, dh, dv,
                    dv2, dw, dq_raw, dk_raw, dkgb, s_last, dA, dA, 1.0,
                )

            return chunk_gdn2_bwd_kernel_wy_kv_dA_tl

    return _build()


def get_compiled_tilelang_wy_kernel(
    *,
    H: int,
    K: int,
    V: int,
    BT: int = 64,
    inter_dtype: torch.dtype = torch.bfloat16,
    dA_dtype: torch.dtype = torch.bfloat16,
    state_v_first: bool = False,
    fuse_w_sigmoid: bool = False,
    gk_is_last_only: bool = True,
    fuse_dAqk: bool = True,
    is_even_t: bool = True,
    bv_spec: Optional[str] = None,
):
    """Return the compiled TileLang kernel object (for execution or ``cuobjdump`` inspection)."""
    bv, num_warps = resolve_tilelang_wy_bv_warps(V, bv_spec, K=K)
    return _get_compiled_kernel(
        H=int(H),
        K=int(K),
        V=int(V),
        BT=int(BT),
        BV=int(bv),
        num_warps=int(num_warps),
        inter_dtype_str=_dtype_to_str(inter_dtype),
        dA_dtype_str=_dtype_to_str(dA_dtype),
        state_v_first=bool(state_v_first),
        fuse_w_sigmoid=bool(fuse_w_sigmoid),
        gk_is_last_only=bool(gk_is_last_only),
        fuse_dAqk=bool(fuse_dAqk),
        is_even_t=bool(is_even_t),
    )


def inspect_tilelang_wy_kernel_resources(k_obj: Any) -> Dict[str, Any]:
    """Fail-closed inspection of compiled TileLang kernel REG / SHARED / LOCAL usage."""
    candidates: list[str] = []
    seen_ids: set[int] = set()
    dyn_smem_attr = 0

    def _collect(obj: Any, depth: int) -> None:
        nonlocal dyn_smem_attr
        if obj is None or id(obj) in seen_ids or depth > 3:
            return
        seen_ids.add(id(obj))
        if isinstance(obj, (str, Path)):
            s = str(obj)
            if s.endswith((".so", ".cubin")) and os.path.isfile(s):
                candidates.append(s)
            return
        # Check TVM PrimFunc attrs for dyn_shared_memory_buf
        attrs = getattr(obj, "attrs", None)
        if attrs is not None:
            try:
                if "dyn_shared_memory_buf" in attrs:
                    dyn_smem_attr = max(dyn_smem_attr, int(attrs["dyn_shared_memory_buf"]))
            except Exception:
                pass
        for attr in (
            "libpath", "lib_path", "cubin_path", "so_path",
            "adapter", "lib_generator", "artifact", "kernel", "mod", "prim_func",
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
                elif depth < 2 and hasattr(v, "__dict__"):
                    _collect(v, depth + 1)

    _collect(k_obj, 0)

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
                        if b"chunk_gdn2_bwd_kernel_wy_kv_dA_tl" in blob:
                            matched.append((p.stat().st_mtime, str(p)))
                    except Exception:
                        pass
        if matched:
            matched.sort(reverse=True)
            lib_path = matched[0][1]

    if not lib_path or not os.path.isfile(lib_path):
        raise RuntimeError(
            f"Fail-closed: could not locate compiled TileLang .so/.cubin for {type(k_obj).__name__}"
        )

    def _run_cuobjdump(path: str) -> Optional[Tuple[int, int, int, int]]:
        proc = subprocess.run(
            ["cuobjdump", "-res-usage", path],
            capture_output=True,
            text=True,
            check=False,
        )
        out_txt = proc.stdout + "\n" + proc.stderr
        sec_txt = out_txt
        m_fn = re.search(
            r"Function\s+\S*chunk_gdn2_bwd_kernel_wy_kv_dA_tl\S*:.*?(?=\n\s*Function\s+|\Z)",
            out_txt,
            flags=re.DOTALL,
        )
        if m_fn:
            sec_txt = m_fn.group(0)
        m_reg = re.search(r"REG:(\d+)", sec_txt)
        m_smem = re.search(r"SHARED:(\d+)", sec_txt)
        m_loc = re.search(r"LOCAL:(\d+)", sec_txt)
        m_stk = re.search(r"STACK:(\d+)", sec_txt)
        if m_reg and m_loc:
            return (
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

    parsed: Optional[Tuple[int, int, int, int]] = None
    resolved_bin = lib_path
    for pf in probe_files:
        parsed = _run_cuobjdump(pf)
        if parsed is not None:
            resolved_bin = pf
            break

    # Fallback 1: extract embedded CUDA ELF (e_machine == 190 / EM_CUDA) from executable.so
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

    # Fallback 2: sibling .ptx compiled via ptxas
    if parsed is None:
        import tempfile

        for ptx_p in sorted(parent_dir.glob("*.ptx")):
            with tempfile.NamedTemporaryFile(suffix=".cubin", delete=False) as tf:
                tmp_cubin = tf.name
            try:
                cc = torch.cuda.get_device_capability() if torch.cuda.is_available() else (8, 9)
                arch = f"sm_{cc[0]}{cc[1]}"
                subprocess.run(
                    ["ptxas", f"-arch={arch}", str(ptx_p), "-o", tmp_cubin],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                parsed = _run_cuobjdump(tmp_cubin)
                if parsed is not None:
                    resolved_bin = str(ptx_p)
                    break
            finally:
                try:
                    os.unlink(tmp_cubin)
                except OSError:
                    pass

    if parsed is None:
        siblings = sorted(p.name for p in parent_dir.iterdir()) if parent_dir.is_dir() else []
        raise RuntimeError(
            f"Fail-closed: could not parse REG/LOCAL from cuobjdump -res-usage in {parent_dir} "
            f"(siblings={siblings})"
        )

    n_reg, n_smem, n_loc, n_stk = parsed

    # Discover exact dynamic shared memory bytes from PrimFunc attrs, sibling files, or device source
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
    # Lower-bound fallback from buf_dyn_shmem + <byte_offset> in device CUDA source
    if dyn_smem == 0:
        for txt in src_blobs:
            for m_off in re.finditer(r"buf_dyn_shmem\s*\+\s*(\d+)", txt):
                dyn_smem = max(dyn_smem, int(m_off.group(1)))

    return {
        "libpath": resolved_bin,
        "REG": n_reg,
        "SHARED": n_smem,
        "DYN_SHARED": dyn_smem,
        "SHARED_TOTAL": max(n_smem, dyn_smem),
        "LOCAL": n_loc,
        "STACK": n_stk,
    }


def run_tilelang_wy_kv_dA_into(
    *,
    v: torch.Tensor,
    v_new: torch.Tensor,
    w_gate: torch.Tensor,
    u_wy: torch.Tensor,
    w_wy: torch.Tensor,
    kg: torch.Tensor,
    g: torch.Tensor,
    A: torch.Tensor,
    h: torch.Tensor,
    do: torch.Tensor,
    dh: torch.Tensor,
    dv: torch.Tensor,
    dv2: torch.Tensor,
    dw: torch.Tensor,
    dq_raw: torch.Tensor,
    dk_raw: torch.Tensor,
    dkgb: torch.Tensor,
    s_last: torch.Tensor,
    dA: torch.Tensor,
    dAqk: Optional[torch.Tensor],
    scale: float,
    BT: int,
    state_v_first: bool,
    fuse_w_sigmoid: bool,
    gk_is_last_only: bool,
    fuse_dAqk: bool,
) -> None:
    """Launch ``chunk_gdn2_bwd_kernel_wy_kv_dA_tl`` into pre-allocated output tensors."""
    _, T_len, H, K = w_wy.shape
    V = v.shape[-1]
    kernel = get_compiled_tilelang_wy_kernel(
        H=H,
        K=K,
        V=V,
        BT=BT,
        inter_dtype=dq_raw.dtype,
        dA_dtype=dA.dtype,
        state_v_first=state_v_first,
        fuse_w_sigmoid=fuse_w_sigmoid,
        gk_is_last_only=gk_is_last_only,
        fuse_dAqk=fuse_dAqk,
        is_even_t=((T_len % BT) == 0),
    )
    h_3d = h.reshape(-1, h.shape[-2], h.shape[-1])
    dh_3d = dh.reshape(-1, dh.shape[-2], dh.shape[-1])
    if fuse_dAqk:
        assert dAqk is not None
        kernel(
            v, v_new, w_gate, u_wy, w_wy, kg, g, A, h_3d, do, dh_3d, dv,
            dv2, dw, dq_raw, dk_raw, dkgb, s_last, dA, dAqk, float(scale),
        )
    else:
        kernel(
            v, v_new, w_gate, u_wy, w_wy, kg, g, A, h_3d, do, dh_3d, dv,
            dv2, dw, dq_raw, dk_raw, dkgb, s_last, dA,
        )
