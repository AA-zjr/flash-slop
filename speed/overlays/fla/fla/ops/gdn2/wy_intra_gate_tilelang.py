# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Wave 22: Cross-operator TileLang fusion of ``chunk_gdn2_bwd_wy_kv_dA`` and
``chunk_gdn2_bwd_intra_gate_dqkg`` into a single ``(NT, B * H)`` kernel.

Eliminates:
  1. All 6 intermediate HBM tensors between Kernel 1 and Kernel 2:
     ``dq_raw``, ``dk_raw``, ``dkgb``, ``dAkk``, ``dAqk``, ``s_last`` (~415.6 MB/call).
  2. Both ``kg`` (~41.3 MB/call) and ``g_last`` (~1.3 MB/call) HBM reads by computing
     the chunk-end carry directly from ``k`` and recomputed ``g_cumsum`` in SMEM.
  3. Entire ``chunk_gdn2_bwd_kernel_intra_gate_dqkg_persistent_g`` kernel launch.

Hardware targets (NVIDIA Ada L40S ``sm_89`` / Hopper / SM120, >= 99 KiB SMEM/SM):
  - Option C (``K=64, V=128, BT=64``): ``BV=64, num_warps=16`` (512 threads = 16 warps/SM
    = 33.3% warp occupancy), ``REG <= 128``, ``LOCAL == 0``, ``DYN_SHARED <= 96 KiB <= 99 KiB``.
  - ``K=32`` or ``V<64``: ``num_warps=8`` (256 threads).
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


def validate_tilelang_wy_intra_env() -> Tuple[str, bool]:
    """Fail-closed validation of Wave 22 fused TileLang WY+Intra backward env vars."""
    mode = os.environ.get("GDN2_TILELANG_WY_INTRA_FUSED", "auto").strip().lower()
    if mode not in _VALID_ENABLE_MODES:
        raise RuntimeError(
            f"GDN2_TILELANG_WY_INTRA_FUSED must be one of {sorted(_VALID_ENABLE_MODES)}, got {mode!r}"
        )
    req_raw = os.environ.get("GDN2_REQUIRE_TILELANG_WY_INTRA_FUSED", "0").strip()
    if req_raw not in _VALID_BOOL_FLAGS:
        raise RuntimeError(
            f"GDN2_REQUIRE_TILELANG_WY_INTRA_FUSED must be '0' or '1', got {req_raw!r}"
        )
    require = req_raw == "1"
    if require and mode == "0":
        raise RuntimeError(
            "GDN2_REQUIRE_TILELANG_WY_INTRA_FUSED=1 conflicts with GDN2_TILELANG_WY_INTRA_FUSED=0"
        )
    return mode, require


def resolve_tilelang_wy_intra_bv_warps(K: int, V: int) -> Tuple[int, int]:
    """Resolve ``(BV, num_warps)`` for ``chunk_gdn2_bwd_kernel_wy_kv_dA_intra_gate_tl``."""
    bv64 = 64 if (V >= 64 and (V % 64) == 0) else 32
    if K >= 64 and V >= 64 and (V % 64) == 0:
        return 64, 16
    return bv64, 8


def can_use_tilelang_wy_intra_fused(
    *,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    v_new: torch.Tensor,
    b: torch.Tensor,
    w_gate: torch.Tensor,
    u_wy: torch.Tensor,
    w_wy: torch.Tensor,
    g_org: Optional[torch.Tensor],
    Akk: torch.Tensor,
    h: torch.Tensor,
    do: torch.Tensor,
    dh: torch.Tensor,
    dv: torch.Tensor,
    A_log: Optional[torch.Tensor],
    dt_bias: Optional[torch.Tensor],
    cu_seqlens: Optional[torch.LongTensor],
    BT: int,
    K: int,
    V: int,
    state_v_first: bool,
    safe_gate: bool,
    inter_dtype: torch.dtype,
    dA_dtype: torch.dtype,
) -> Tuple[bool, str]:
    """Check whether Wave 22 fused WY+Intra TileLang kernel can service this call."""
    mode, require = validate_tilelang_wy_intra_env()
    if mode == "0":
        return False, "disabled"

    reason: Optional[str] = None
    if not is_tilelang_available():
        reason = f"tilelang_unavailable ({get_tilelang_import_error()})"
    elif not q.is_cuda:
        reason = "non_cuda"
    elif cu_seqlens is not None:
        reason = "varlen_unsupported"
    elif BT != 64:
        reason = f"unsupported_BT={BT}"
    elif K not in (32, 64):
        reason = f"unsupported_K={K}"
    elif V < 32 or (V % 32) != 0:
        reason = f"unsupported_V={V}"
    elif state_v_first:
        reason = "state_v_first_unsupported"
    elif not safe_gate:
        reason = "safe_gate_false"
    elif inter_dtype != torch.bfloat16:
        reason = f"unsupported_inter_dtype={inter_dtype}"
    elif dA_dtype != torch.bfloat16:
        reason = f"unsupported_dA_dtype={dA_dtype}"
    elif g_org is None or A_log is None:
        reason = "missing_g_org_or_A_log"
    elif A_log.dtype not in (torch.float32, torch.bfloat16) or not A_log.is_contiguous() or A_log.numel() != q.shape[2]:
        reason = f"unsupported_A_log={A_log.dtype}_contig={A_log.is_contiguous()}_numel={A_log.numel()}"
    elif dt_bias is not None and (
        dt_bias.dtype not in (torch.float32, torch.bfloat16)
        or not dt_bias.is_contiguous()
        or dt_bias.numel() != q.shape[2] * K
    ):
        reason = f"unsupported_dt_bias={dt_bias.dtype}_contig={dt_bias.is_contiguous()}_numel={dt_bias.numel()}"
    else:
        smem_optin = int(getattr(torch.cuda.get_device_properties(q.device), "shared_memory_per_block_optin", 0))
        if smem_optin < 96 * 1024:
            reason = f"smem_optin_too_small={smem_optin}"
        else:
            bf16_inputs = (q, k, v, v_new, b, w_gate, u_wy, w_wy, g_org, Akk, h, do, dh, dv)
            for idx, t in enumerate(bf16_inputs):
                if t.dtype != torch.bfloat16:
                    reason = f"input_{idx}_dtype={t.dtype}"
                    break
                if not t.is_contiguous():
                    reason = f"input_{idx}_non_contiguous"
                    break

    if reason is not None:
        if require:
            raise RuntimeError(
                f"GDN2_REQUIRE_TILELANG_WY_INTRA_FUSED=1 but fused TileLang WY+Intra is ineligible: {reason}"
            )
        return False, reason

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
def _get_compiled_wy_intra_kernel(
    H: int,
    K: int,
    V: int,
    BT: int,
    BV: int,
    num_warps: int,
    a_log_dtype_str: str,
    dt_bias_dtype_str: str,
    has_bias: bool,
    use_lower_bound: bool,
    fuse_bw_sigmoid: bool,
    is_even_t: bool = True,
):
    """Build & cache the fused Wave 22 WY + Intra-Gate backward TileLang JIT kernel."""
    tilelang = _get_tilelang()
    if tilelang is None or T is None:
        raise RuntimeError(f"tilelang is not installed: {get_tilelang_import_error()}")

    dtype_map = {
        "bfloat16": T.bfloat16,
        "float32": T.float32,
        "float16": T.float16,
    }
    _dtype = T.bfloat16
    _a_log_dtype = dtype_map[a_log_dtype_str]
    _dt_bias_dtype = dtype_map[dt_bias_dtype_str]

    _H = int(H)
    _K = int(K)
    _V = int(V)
    _BT = int(BT)
    _BV = int(BV)
    _NV = _V // _BV
    _threads = int(num_warps) * 32
    _HAS_BIAS = bool(has_bias)
    _USE_LOWER_BOUND = bool(use_lower_bound)
    _FUSE_BW_SIGMOID = bool(fuse_bw_sigmoid)
    _IS_EVEN_T = bool(is_even_t)
    _REUSE_KV_SHM = (_BV == _K) and (_BT == _BV)

    pass_cfg: Dict[Any, Any] = {
        tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
        tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
    }
    if int(num_warps) >= 16:
        pass_cfg[tilelang.PassConfigKey.TL_DEVICE_COMPILE_FLAGS] = ["--maxrregcount=128"]

    @tilelang.jit(pass_configs=pass_cfg)
    def _build():
        B_d, T_d, NT_d, total_h_d = T.dynamic("B, T, NT, total_h")

        v_s = (B_d, T_d, _H, _V)
        k_s = (B_d, T_d, _H, _K)
        A_s = (B_d, T_d, _H, _BT)
        h_s = (total_h_d, _K, _V)
        alog_s = (_H,)
        bias_s = (_H * _K,)
        da_p_s = (B_d, NT_d, _H)
        dbias_p_s = (B_d, NT_d, _H * _K)

        @T.macro
        def _body(
            q,
            k,
            v,
            v_new,
            b,
            w_gate,
            u_wy,
            w_wy,
            g_org,
            Akk,
            h,
            do,
            dh,
            dv,
            A_log,
            dt_bias,
            dv2,
            dw,
            dq2,
            dk2,
            db2,
            dg_out,
            dA_partial,
            dbias_partial,
            scale,
            lower_bound,
            gate_shift,
            b_scale,
            inv_b_scale,
        ):
            with T.Kernel(NT_d, B_d * _H, threads=_threads) as (i_t, i_bh):
                i_b = i_bh // _H
                i_h = i_bh % _H
                t_s = i_t * _BT
                bh_t_idx = i_b * NT_d + i_t
                h_idx = bh_t_idx * _H + i_h
                is_full = (t_s + _BT) <= T_d

                # ================================================================
                # PHASE 1: Single-pass V-sweep (dv2, dw, dAkk, dAqk, dq_raw, dk_raw, dkgb, dgk)
                # ================================================================
                s_A = T.alloc_shared((_BT, _BT), _dtype)
                s_v0 = T.alloc_shared((_BT, _BV), _dtype)
                s_v1 = T.alloc_shared((_BT, _BV), _dtype)
                s_h = T.alloc_shared((_K, _BV), _dtype)
                s_dh = T.alloc_shared((_K, _BV), _dtype)
                s_part = T.alloc_shared((4, _K), T.float32)
                s_dgk = T.alloc_shared((_K,), T.float32)

                for tid in T.Parallel(_threads):
                    if tid < _K:
                        s_dgk[tid] = 0.0

                if _IS_EVEN_T:
                    T.async_copy(Akk[i_b, t_s:t_s + _BT, i_h, 0:_BT], s_A)
                else:
                    if is_full:
                        T.copy(Akk[i_b, t_s:t_s + _BT, i_h, 0:_BT], s_A)
                    else:
                        for r, c in T.Parallel(_BT, _BT):
                            if (t_s + r) < T_d:
                                s_A[r, c] = Akk[i_b, t_s + r, i_h, c]
                            else:
                                s_A[r, c] = T.cast(0, _dtype)

                f_dAkk = T.alloc_fragment((_BT, _BT), T.float32)
                f_dAqk = T.alloc_fragment((_BT, _BT), T.float32)
                f_dq = T.alloc_fragment((_BT, _K), T.float32)
                f_dk = T.alloc_fragment((_BT, _K), T.float32)
                f_dw_flow = T.alloc_fragment((_BT, _K), T.float32)
                T.clear(f_dAkk)
                T.clear(f_dAqk)
                T.clear(f_dq)
                T.clear(f_dk)
                T.clear(f_dw_flow)

                f_dvb = T.alloc_fragment((_BT, _BV), T.float32)
                f_part = T.alloc_fragment((4, _K), T.float32)

                for i_v in T.serial(_NV):
                    v_off = i_v * _BV

                    if _IS_EVEN_T:
                        T.async_copy(dv[i_b, t_s:t_s + _BT, i_h, v_off:v_off + _BV], s_v0)
                        T.async_copy(h[h_idx, 0:_K, v_off:v_off + _BV], s_h)
                        T.async_copy(v[i_b, t_s:t_s + _BT, i_h, v_off:v_off + _BV], s_v1)
                        T.async_copy(dh[h_idx, 0:_K, v_off:v_off + _BV], s_dh)
                        T.ptx_wait_group(2)
                        T.sync_threads()

                        T.gemm(s_v0, s_h, f_dw_flow, transpose_B=True)
                        T.clear(f_dvb)
                        T.gemm(s_A, s_v0, f_dvb, transpose_A=True)
                        T.sync_threads()

                        T.async_copy(w_gate[i_b, t_s:t_s + _BT, i_h, v_off:v_off + _BV], s_v0)
                        T.ptx_wait_group(1)
                        T.sync_threads()

                        for gg, k_i in T.Parallel(4, _K):
                            f_part[gg, k_i] = 0.0
                        for v_local in T.serial(_BV // 4):
                            for gg, k_i in T.Parallel(4, _K):
                                vv = gg * (_BV // 4) + v_local
                                f_part[gg, k_i] = f_part[gg, k_i] + T.cast(s_h[k_i, vv], T.float32) * T.cast(s_dh[k_i, vv], T.float32)
                        for gg, k_i in T.Parallel(4, _K):
                            s_part[gg, k_i] = f_part[gg, k_i]
                        T.ptx_wait_group(0)
                        T.sync_threads()

                        for tid in T.Parallel(_threads):
                            if tid < _K:
                                s_dgk[tid] = s_dgk[tid] + s_part[0, tid] + s_part[1, tid] + s_part[2, tid] + s_part[3, tid]

                        for r, c in T.Parallel(_BT, _BV):
                            wg_f = T.cast(s_v0[r, c], T.float32)
                            if _FUSE_BW_SIGMOID:
                                wg_f = T.sigmoid(wg_f)
                            v_f = T.cast(s_v1[r, c], T.float32)
                            dvb_f = f_dvb[r, c]
                            s_v0[r, c] = T.cast(dvb_f * wg_f, _dtype)
                            dw_f = dvb_f * v_f
                            if _FUSE_BW_SIGMOID:
                                dw_f = dw_f * wg_f * (1.0 - wg_f)
                            s_v1[r, c] = T.cast(dw_f, _dtype)
                        T.sync_threads()

                        T.copy(s_v0, dv2[i_b, t_s:t_s + _BT, i_h, v_off:v_off + _BV])
                        T.copy(s_v1, dw[i_b, t_s:t_s + _BT, i_h, v_off:v_off + _BV])
                        T.sync_threads()

                        T.async_copy(u_wy[i_b, t_s:t_s + _BT, i_h, v_off:v_off + _BV], s_v1)
                        for r, c in T.Parallel(_BT, _BV):
                            s_v0[r, c] = T.cast(f_dvb[r, c], _dtype)
                        T.ptx_wait_group(0)
                        T.sync_threads()

                        T.gemm(s_v0, s_v1, f_dAkk, transpose_B=True)
                        T.sync_threads()

                        T.async_copy(do[i_b, t_s:t_s + _BT, i_h, v_off:v_off + _BV], s_v0)
                        T.async_copy(v_new[i_b, t_s:t_s + _BT, i_h, v_off:v_off + _BV], s_v1)
                        T.ptx_wait_group(0)
                        T.sync_threads()

                        T.gemm(s_v0, s_h, f_dq, transpose_B=True)
                        T.gemm(s_v1, s_dh, f_dk, transpose_B=True)
                        T.gemm(s_v0, s_v1, f_dAqk, transpose_B=True)
                        T.sync_threads()
                    else:
                        if is_full:
                            T.copy(dv[i_b, t_s:t_s + _BT, i_h, v_off:v_off + _BV], s_v0)
                        else:
                            for r, c in T.Parallel(_BT, _BV):
                                if (t_s + r) < T_d:
                                    s_v0[r, c] = dv[i_b, t_s + r, i_h, v_off + c]
                                else:
                                    s_v0[r, c] = T.cast(0, _dtype)

                        T.copy(h[h_idx, 0:_K, v_off:v_off + _BV], s_h)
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
                            if _FUSE_BW_SIGMOID:
                                wg_f = T.sigmoid(wg_f)
                            v_f = T.cast(s_v1[r, c], T.float32)
                            dvb_f = f_dvb[r, c]
                            s_v0[r, c] = T.cast(dvb_f * wg_f, _dtype)
                            dw_f = dvb_f * v_f
                            if _FUSE_BW_SIGMOID:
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

                        T.copy(dh[h_idx, 0:_K, v_off:v_off + _BV], s_dh)
                        T.gemm(s_v0, s_h, f_dq, transpose_B=True)
                        T.gemm(s_v1, s_dh, f_dk, transpose_B=True)
                        T.gemm(s_v0, s_v1, f_dAqk, transpose_B=True)

                        for gg, k_i in T.Parallel(4, _K):
                            f_part[gg, k_i] = 0.0
                        for v_local in T.serial(_BV // 4):
                            for gg, k_i in T.Parallel(4, _K):
                                vv = gg * (_BV // 4) + v_local
                                f_part[gg, k_i] = f_part[gg, k_i] + T.cast(s_h[k_i, vv], T.float32) * T.cast(s_dh[k_i, vv], T.float32)
                        for gg, k_i in T.Parallel(4, _K):
                            s_part[gg, k_i] = f_part[gg, k_i]
                        T.sync_threads()
                        for tid in T.Parallel(_threads):
                            if tid < _K:
                                s_dgk[tid] = s_dgk[tid] + s_part[0, tid] + s_part[1, tid] + s_part[2, tid] + s_part[3, tid]
                        T.sync_threads()

                # Phase 1 Epilogue: dkgb = Akk^T @ (-dw_flow), dAkk += dkgb @ w_wy^T
                if _REUSE_KV_SHM:
                    s_k_tmp = s_v0
                    s_w_tmp = s_v1
                else:
                    s_k_tmp = T.alloc_shared((_BT, _K), _dtype)
                    s_w_tmp = T.alloc_shared((_BT, _K), _dtype)

                for r, c in T.Parallel(_BT, _K):
                    s_k_tmp[r, c] = T.cast(-f_dw_flow[r, c], _dtype)
                T.sync_threads()

                f_dkgb = T.alloc_fragment((_BT, _K), T.float32)
                T.clear(f_dkgb)
                T.gemm(s_A, s_k_tmp, f_dkgb, transpose_A=True)
                T.sync_threads()

                if _IS_EVEN_T:
                    T.async_copy(w_wy[i_b, t_s:t_s + _BT, i_h, 0:_K], s_w_tmp)
                    for r, c in T.Parallel(_BT, _K):
                        s_k_tmp[r, c] = T.cast(f_dkgb[r, c], _dtype)
                    T.ptx_wait_group(0)
                else:
                    for r, c in T.Parallel(_BT, _K):
                        s_k_tmp[r, c] = T.cast(f_dkgb[r, c], _dtype)
                    if is_full:
                        T.copy(w_wy[i_b, t_s:t_s + _BT, i_h, 0:_K], s_w_tmp)
                    else:
                        for r, c in T.Parallel(_BT, _K):
                            if (t_s + r) < T_d:
                                s_w_tmp[r, c] = w_wy[i_b, t_s + r, i_h, c]
                            else:
                                s_w_tmp[r, c] = T.cast(0, _dtype)
                T.sync_threads()

                T.gemm(s_k_tmp, s_w_tmp, f_dAkk, transpose_B=True)
                T.sync_threads()

                # Stage all 5 Phase-1 outputs in Shared Memory (zero HBM write/read!)
                if _REUSE_KV_SHM:
                    s_dAkk = s_v0
                    s_dAqk = s_v1
                    s_dq_raw = s_A
                    s_dk_raw = s_h
                    s_dkgb_raw = s_dh
                else:
                    s_dAkk = T.alloc_shared((_BT, _BT), _dtype)
                    s_dAqk = T.alloc_shared((_BT, _BT), _dtype)
                    s_dq_raw = s_k_tmp
                    s_dk_raw = s_w_tmp
                    s_dkgb_raw = T.alloc_shared((_BT, _K), _dtype)

                for r, c in T.Parallel(_BT, _BT):
                    valid_strict = (r > c) if _IS_EVEN_T else ((r > c) & ((t_s + r) < T_d))
                    valid_tril = (r >= c) if _IS_EVEN_T else ((r >= c) & ((t_s + r) < T_d))
                    s_dAkk[r, c] = T.cast(T.if_then_else(valid_strict, -f_dAkk[r, c], 0.0), _dtype)
                    s_dAqk[r, c] = T.cast(T.if_then_else(valid_tril, f_dAqk[r, c] * scale, 0.0), _dtype)
                for r, c in T.Parallel(_BT, _K):
                    s_dq_raw[r, c] = T.cast(f_dq[r, c], _dtype)
                    s_dk_raw[r, c] = T.cast(f_dk[r, c], _dtype)
                    s_dkgb_raw[r, c] = T.cast(f_dkgb[r, c], _dtype)
                T.sync_threads()

                # ================================================================
                # PHASE 2: Fused Intra-Gate dq/dk/db/dg + Reverse Cumsum + Gate Bwd
                # ================================================================
                s_q = T.alloc_shared((_BT, _K), _dtype)
                s_k = T.alloc_shared((_BT, _K), _dtype)
                s_b = T.alloc_shared((_BT, _K), _dtype)
                s_g = T.alloc_shared((_BT, _K), T.float32)
                s_sub0 = T.alloc_shared((16, _K), T.float32)
                s_sub1 = T.alloc_shared((16, _K), T.float32)
                s_out0 = T.alloc_shared((16, _K), _dtype)
                s_carry = T.alloc_shared((_K,), T.float32)
                s_bias = T.alloc_shared((_K,), T.float32)

                A_exp = T.exp(T.cast(A_log[i_h], T.float32))
                if _HAS_BIAS:
                    for tid in T.Parallel(_threads):
                        if tid < _K:
                            s_bias[tid] = T.cast(dt_bias[i_h * _K + tid], T.float32)
                else:
                    for tid in T.Parallel(_threads):
                        if tid < _K:
                            s_bias[tid] = 0.0

                # Load g_org temporarily into s_q to build s_g cumsum in log2 scale
                if _IS_EVEN_T:
                    T.async_copy(g_org[i_b, t_s:t_s + _BT, i_h, 0:_K], s_q)
                    T.ptx_wait_group(0)
                else:
                    if is_full:
                        T.copy(g_org[i_b, t_s:t_s + _BT, i_h, 0:_K], s_q)
                    else:
                        for r, k_i in T.Parallel(_BT, _K):
                            if (t_s + r) < T_d:
                                s_q[r, k_i] = g_org[i_b, t_s + r, i_h, k_i]
                            else:
                                s_q[r, k_i] = T.cast(0, _dtype)
                T.sync_threads()

                for r, k_i in T.Parallel(_BT, _K):
                    valid_r = True if _IS_EVEN_T else ((t_s + r) < T_d)
                    gs = T.cast(s_q[r, k_i], T.float32) + s_bias[k_i]
                    if _USE_LOWER_BOUND:
                        g_step = lower_bound * T.sigmoid(A_exp * gs)
                    else:
                        sp_val = T.if_then_else(gs > 20.0, gs, T.log(1.0 + T.exp(gs)))
                        g_step = -A_exp * sp_val
                    s_g[r, k_i] = T.if_then_else(valid_r, g_step, 0.0)
                T.sync_threads()

                for tid in T.Parallel(_threads):
                    if tid < _K:
                        s_carry[tid] = 0.0
                T.sync_threads()
                for r in T.serial(_BT):
                    for tid in T.Parallel(_threads):
                        if tid < _K:
                            cs_new = s_carry[tid] + s_g[r, tid]
                            s_carry[tid] = cs_new
                            s_g[r, tid] = cs_new * 1.4426950408889634
                T.sync_threads()

                # Load q, k, b once into Shared Memory
                if _IS_EVEN_T:
                    T.async_copy(q[i_b, t_s:t_s + _BT, i_h, 0:_K], s_q)
                    T.async_copy(k[i_b, t_s:t_s + _BT, i_h, 0:_K], s_k)
                    T.async_copy(b[i_b, t_s:t_s + _BT, i_h, 0:_K], s_b)
                    T.ptx_wait_group(0)
                else:
                    if is_full:
                        T.copy(q[i_b, t_s:t_s + _BT, i_h, 0:_K], s_q)
                        T.copy(k[i_b, t_s:t_s + _BT, i_h, 0:_K], s_k)
                        T.copy(b[i_b, t_s:t_s + _BT, i_h, 0:_K], s_b)
                    else:
                        for r, k_i in T.Parallel(_BT, _K):
                            if (t_s + r) < T_d:
                                s_q[r, k_i] = q[i_b, t_s + r, i_h, k_i]
                                s_k[r, k_i] = k[i_b, t_s + r, i_h, k_i]
                                s_b[r, k_i] = b[i_b, t_s + r, i_h, k_i]
                            else:
                                s_q[r, k_i] = T.cast(0, _dtype)
                                s_k[r, k_i] = T.cast(0, _dtype)
                                s_b[r, k_i] = T.cast(0, _dtype)
                T.sync_threads()

                # Compute s_carry = s_dgk * exp2(g_last) + sum_r(kg_bf16 * dk_raw) without reading kg/g_last
                last_loc = (_BT - 1) if _IS_EVEN_T else T.max(0, T.min(_BT, T_d - t_s) - 1)
                for gg, k_i in T.Parallel(4, _K):
                    f_part[gg, k_i] = 0.0
                for r_local in T.serial(_BT // 4):
                    for gg, k_i in T.Parallel(4, _K):
                        rr = gg * (_BT // 4) + r_local
                        valid_rr = True if _IS_EVEN_T else ((t_s + rr) < T_d)
                        kg_val = T.if_then_else(
                            valid_rr,
                            T.cast(
                                T.cast(
                                    T.cast(s_k[rr, k_i], T.float32) * T.exp2(s_g[last_loc, k_i] - s_g[rr, k_i]),
                                    _dtype,
                                ),
                                T.float32,
                            ),
                            0.0,
                        )
                        f_part[gg, k_i] = f_part[gg, k_i] + kg_val * T.cast(s_dk_raw[rr, k_i], T.float32)
                for gg, k_i in T.Parallel(4, _K):
                    s_part[gg, k_i] = f_part[gg, k_i]
                T.sync_threads()

                for tid in T.Parallel(_threads):
                    if tid < _K:
                        kdk_sum = s_part[0, tid] + s_part[1, tid] + s_part[2, tid] + s_part[3, tid]
                        s_carry[tid] = s_dgk[tid] * T.exp2(s_g[last_loc, tid]) + kdk_sum
                T.sync_threads()

                # Sub-chunk fragments (16 x K -> 2 regs/thread each at W=16)
                f_dq2 = T.alloc_fragment((16, _K), T.float32)
                f_dk2 = T.alloc_fragment((16, _K), T.float32)
                f_dq_d = T.alloc_fragment((16, _K), T.float32)
                f_dk_d = T.alloc_fragment((16, _K), T.float32)
                f_dkt = T.alloc_fragment((16, _K), T.float32)
                f_dkt_u = T.alloc_fragment((16, _K), T.float32)
                f_da_acc = T.alloc_fragment((16, _K), T.float32)
                T.clear(f_da_acc)
                if _HAS_BIAS:
                    f_dbias_acc = T.alloc_fragment((16, _K), T.float32)
                    T.clear(f_dbias_acc)

                # Static unrolled 4 reverse sub-chunks: i_i = 3, 2, 1, 0 (BC = 16)
                for rev_i in range(4):
                    i_i = 3 - rev_i
                    r0 = i_i * 16

                    T.clear(f_dq2)
                    T.clear(f_dk2)

                    # (1) Lower off-diagonal: i_j < i_i
                    if i_i > 0:
                        for i_j in range(0, i_i):
                            c0 = i_j * 16
                            for m, k_i in T.Parallel(16, _K):
                                valid_j = True if _IS_EVEN_T else (((t_s + r0) < T_d) & ((t_s + c0 + m) < T_d))
                                kg_bf = T.cast(
                                    T.cast(s_k[c0 + m, k_i], T.float32) * T.exp2(s_g[r0, k_i] - s_g[c0 + m, k_i]),
                                    _dtype,
                                )
                                s_sub0[m, k_i] = T.if_then_else(valid_j, T.cast(kg_bf, T.float32), 0.0)
                            T.sync_threads()

                            for m in T.serial(16):
                                for r_loc, k_i in T.Parallel(16, _K):
                                    s_val = s_sub0[m, k_i]
                                    f_dq2[r_loc, k_i] = f_dq2[r_loc, k_i] + T.cast(s_dAqk[r0 + r_loc, c0 + m], T.float32) * s_val
                                    f_dk2[r_loc, k_i] = f_dk2[r_loc, k_i] + T.cast(s_dAkk[r0 + r_loc, c0 + m], T.float32) * s_val
                            T.sync_threads()

                        for r_loc, k_i in T.Parallel(16, _K):
                            valid_r = True if _IS_EVEN_T else ((t_s + r0 + r_loc) < T_d)
                            gqn = T.if_then_else(valid_r, T.exp2(s_g[r0 + r_loc, k_i] - s_g[r0, k_i]), 0.0)
                            f_dq2[r_loc, k_i] = f_dq2[r_loc, k_i] * gqn
                            f_dk2[r_loc, k_i] = f_dk2[r_loc, k_i] * gqn

                    # (2) Diagonal 16x16 block: i_j == i_i (FP32 exact safe-gate dot)
                    T.clear(f_dq_d)
                    T.clear(f_dk_d)
                    T.clear(f_dkt)

                    for r_loc, k_i in T.Parallel(16, _K):
                        valid_r = True if _IS_EVEN_T else ((t_s + r0 + r_loc) < T_d)
                        gn_d = s_g[r0, k_i] - 7.5 * gate_shift
                        g_d = T.if_then_else(valid_r, s_g[r0 + r_loc, k_i] - gn_d, 0.0)
                        eg = T.if_then_else(valid_r, T.exp2(g_d), 0.0)
                        eng = T.if_then_else(valid_r, T.exp2(-g_d), 0.0)
                        s_sub0[r_loc, k_i] = T.cast(s_k[r0 + r_loc, k_i], T.float32) * eng
                        s_sub1[r_loc, k_i] = T.cast(s_q[r0 + r_loc, k_i], T.float32) * eg
                    T.sync_threads()

                    for m in T.serial(16):
                        for r_loc, k_i in T.Parallel(16, _K):
                            f_dq_d[r_loc, k_i] = f_dq_d[r_loc, k_i] + T.cast(s_dAqk[r0 + r_loc, r0 + m], T.float32) * s_sub0[m, k_i]
                            f_dk_d[r_loc, k_i] = f_dk_d[r_loc, k_i] + T.cast(s_dAkk[r0 + r_loc, r0 + m], T.float32) * s_sub0[m, k_i]
                            f_dkt[r_loc, k_i] = f_dkt[r_loc, k_i] + T.cast(s_dAqk[r0 + m, r0 + r_loc], T.float32) * s_sub1[m, k_i]
                    T.sync_threads()

                    for r_loc, k_i in T.Parallel(16, _K):
                        valid_r = True if _IS_EVEN_T else ((t_s + r0 + r_loc) < T_d)
                        gn_d = s_g[r0, k_i] - 7.5 * gate_shift
                        g_d = T.if_then_else(valid_r, s_g[r0 + r_loc, k_i] - gn_d, 0.0)
                        eg = T.if_then_else(valid_r, T.exp2(g_d), 0.0)
                        b_raw = T.cast(s_b[r0 + r_loc, k_i], T.float32)
                        b_f = (b_scale * T.sigmoid(b_raw)) if _FUSE_BW_SIGMOID else b_raw
                        s_sub1[r_loc, k_i] = (T.cast(s_k[r0 + r_loc, k_i], T.float32) * b_f) * eg
                    T.sync_threads()

                    for m in T.serial(16):
                        for r_loc, k_i in T.Parallel(16, _K):
                            f_dkt[r_loc, k_i] = f_dkt[r_loc, k_i] + T.cast(s_dAkk[r0 + m, r0 + r_loc], T.float32) * s_sub1[m, k_i]
                    T.sync_threads()

                    for r_loc, k_i in T.Parallel(16, _K):
                        valid_r = True if _IS_EVEN_T else ((t_s + r0 + r_loc) < T_d)
                        gn_d = s_g[r0, k_i] - 7.5 * gate_shift
                        g_d = T.if_then_else(valid_r, s_g[r0 + r_loc, k_i] - gn_d, 0.0)
                        eg = T.if_then_else(valid_r, T.exp2(g_d), 0.0)
                        eng = T.if_then_else(valid_r, T.exp2(-g_d), 0.0)
                        f_dq2[r_loc, k_i] = f_dq2[r_loc, k_i] + f_dq_d[r_loc, k_i] * eg
                        f_dk2[r_loc, k_i] = f_dk2[r_loc, k_i] + f_dk_d[r_loc, k_i] * eg
                        f_dkt[r_loc, k_i] = f_dkt[r_loc, k_i] * eng

                    # (3) Upper off-diagonal: i_j > i_i
                    if i_i < 3:
                        u_last = (r0 + 15) if _IS_EVEN_T else T.max(0, T.min(r0 + 16, T_d - t_s) - 1)
                        T.clear(f_dkt_u)
                        for i_j in range(i_i + 1, 4):
                            c0 = i_j * 16
                            for m, k_i in T.Parallel(16, _K):
                                valid_j = True if _IS_EVEN_T else ((t_s + c0 + m) < T_d)
                                gkn = T.if_then_else(valid_j, T.exp2(s_g[c0 + m, k_i] - s_g[u_last, k_i]), 0.0)
                                qg_bf = T.cast(T.cast(s_q[c0 + m, k_i], T.float32) * gkn, _dtype)
                                bj_raw = T.cast(s_b[c0 + m, k_i], T.float32)
                                bj = (b_scale * T.sigmoid(bj_raw)) if _FUSE_BW_SIGMOID else bj_raw
                                kbg_bf = T.cast((T.cast(s_k[c0 + m, k_i], T.float32) * bj) * gkn, _dtype)
                                s_sub0[m, k_i] = T.if_then_else(valid_j, T.cast(qg_bf, T.float32), 0.0)
                                s_sub1[m, k_i] = T.if_then_else(valid_j, T.cast(kbg_bf, T.float32), 0.0)
                            T.sync_threads()

                            for m in T.serial(16):
                                for r_loc, k_i in T.Parallel(16, _K):
                                    f_dkt_u[r_loc, k_i] = (
                                        f_dkt_u[r_loc, k_i]
                                        + T.cast(s_dAqk[c0 + m, r0 + r_loc], T.float32) * s_sub0[m, k_i]
                                        + T.cast(s_dAkk[c0 + m, r0 + r_loc], T.float32) * s_sub1[m, k_i]
                                    )
                            T.sync_threads()

                        for r_loc, k_i in T.Parallel(16, _K):
                            valid_r = True if _IS_EVEN_T else ((t_s + r0 + r_loc) < T_d)
                            f_dkt[r_loc, k_i] = f_dkt[r_loc, k_i] + T.if_then_else(
                                valid_r,
                                f_dkt_u[r_loc, k_i] * T.exp2(s_g[u_last, k_i] - s_g[r0 + r_loc, k_i]),
                                0.0,
                            )

                    # (4) Combine with Phase-1 dq_raw, dkgb_raw, dk_raw -> store dq2, db2, dk2 & fill s_sub0 = dg2
                    for r_loc, k_i in T.Parallel(16, _K):
                        g_val = s_g[r0 + r_loc, k_i]
                        gk_exp = T.exp2(g_val)
                        dq_final = f_dq2[r_loc, k_i] + T.cast(s_dq_raw[r0 + r_loc, k_i], T.float32) * (gk_exp * scale)
                        s_out0[r_loc, k_i] = T.cast(dq_final, _dtype)
                        s_sub0[r_loc, k_i] = T.cast(s_q[r0 + r_loc, k_i], T.float32) * dq_final
                    T.sync_threads()
                    if _IS_EVEN_T:
                        T.copy(s_out0, dq2[i_b, t_s + r0:t_s + r0 + 16, i_h, 0:_K])
                    else:
                        for r_loc, k_i in T.Parallel(16, _K):
                            if (t_s + r0 + r_loc) < T_d:
                                dq2[i_b, t_s + r0 + r_loc, i_h, k_i] = s_out0[r_loc, k_i]
                    T.sync_threads()

                    for r_loc, k_i in T.Parallel(16, _K):
                        g_val = s_g[r0 + r_loc, k_i]
                        gk_exp = T.exp2(g_val)
                        b_raw = T.cast(s_b[r0 + r_loc, k_i], T.float32)
                        b_f = (b_scale * T.sigmoid(b_raw)) if _FUSE_BW_SIGMOID else b_raw
                        k_f = T.cast(s_k[r0 + r_loc, k_i], T.float32)
                        dk_comb = f_dk2[r_loc, k_i] + T.cast(s_dkgb_raw[r0 + r_loc, k_i], T.float32) * gk_exp
                        db_out_f = dk_comb * k_f
                        if _FUSE_BW_SIGMOID:
                            db_out_f = db_out_f * b_f * (1.0 - b_f * inv_b_scale)
                        s_out0[r_loc, k_i] = T.cast(db_out_f, _dtype)
                        s_sub1[r_loc, k_i] = dk_comb * b_f
                    T.sync_threads()
                    if _IS_EVEN_T:
                        T.copy(s_out0, db2[i_b, t_s + r0:t_s + r0 + 16, i_h, 0:_K])
                    else:
                        for r_loc, k_i in T.Parallel(16, _K):
                            if (t_s + r0 + r_loc) < T_d:
                                db2[i_b, t_s + r0 + r_loc, i_h, k_i] = s_out0[r_loc, k_i]
                    T.sync_threads()

                    for r_loc, k_i in T.Parallel(16, _K):
                        valid_r = True if _IS_EVEN_T else ((t_s + r0 + r_loc) < T_d)
                        g_val = s_g[r0 + r_loc, k_i]
                        k_f = T.cast(s_k[r0 + r_loc, k_i], T.float32)
                        dk_l = s_sub1[r_loc, k_i]
                        dk_inter = T.if_then_else(
                            valid_r,
                            T.cast(s_dk_raw[r0 + r_loc, k_i], T.float32) * T.exp2(s_g[last_loc, k_i] - g_val),
                            0.0,
                        )
                        dkt_v = f_dkt[r_loc, k_i]
                        dk_final = dk_l + dk_inter + dkt_v
                        s_out0[r_loc, k_i] = T.cast(dk_final, _dtype)
                        dg2_v = s_sub0[r_loc, k_i] + (dk_l - dkt_v - dk_inter) * k_f
                        s_sub0[r_loc, k_i] = T.if_then_else(valid_r, dg2_v, 0.0)
                    T.sync_threads()
                    if _IS_EVEN_T:
                        T.copy(s_out0, dk2[i_b, t_s + r0:t_s + r0 + 16, i_h, 0:_K])
                    else:
                        for r_loc, k_i in T.Parallel(16, _K):
                            if (t_s + r0 + r_loc) < T_d:
                                dk2[i_b, t_s + r0 + r_loc, i_h, k_i] = s_out0[r_loc, k_i]
                    T.sync_threads()

                    # (5) Reverse cumsum on s_sub0 + raw gate backward -> store dg_out & accum dA/dbias
                    for r_rev in T.serial(16):
                        for tid in T.Parallel(_threads):
                            if tid < _K:
                                rl = 15 - r_rev
                                c_new = s_carry[tid] + s_sub0[rl, tid]
                                s_sub0[rl, tid] = c_new
                                s_carry[tid] = c_new
                    T.sync_threads()

                    if _IS_EVEN_T:
                        T.async_copy(g_org[i_b, t_s + r0:t_s + r0 + 16, i_h, 0:_K], s_out0)
                        T.ptx_wait_group(0)
                    else:
                        for r_loc, k_i in T.Parallel(16, _K):
                            if (t_s + r0 + r_loc) < T_d:
                                s_out0[r_loc, k_i] = g_org[i_b, t_s + r0 + r_loc, i_h, k_i]
                            else:
                                s_out0[r_loc, k_i] = T.cast(0, _dtype)
                    T.sync_threads()

                    for r_loc, k_i in T.Parallel(16, _K):
                        valid_r = True if _IS_EVEN_T else ((t_s + r0 + r_loc) < T_d)
                        gorg = T.cast(s_out0[r_loc, k_i], T.float32) + s_bias[k_i]
                        dyg = s_sub0[r_loc, k_i]
                        if _USE_LOWER_BOUND:
                            sig = T.sigmoid(A_exp * gorg)
                            dg_o = T.if_then_else(valid_r, (dyg * (lower_bound * sig * (1.0 - sig))) * A_exp, 0.0)
                            da_term = dg_o * gorg
                        else:
                            neg_A = -A_exp
                            sp_v = T.if_then_else(gorg > 20.0, gorg, T.log(1.0 + T.exp(gorg)))
                            yg_v = neg_A * sp_v
                            dg_o = T.if_then_else(valid_r, neg_A * (dyg * T.sigmoid(gorg)), 0.0)
                            da_term = T.if_then_else(valid_r, dyg * yg_v, 0.0)
                        f_da_acc[r_loc, k_i] = f_da_acc[r_loc, k_i] + da_term
                        if _HAS_BIAS:
                            f_dbias_acc[r_loc, k_i] = f_dbias_acc[r_loc, k_i] + dg_o
                        s_out0[r_loc, k_i] = T.cast(dg_o, _dtype)
                    T.sync_threads()

                    if _IS_EVEN_T:
                        T.copy(s_out0, dg_out[i_b, t_s + r0:t_s + r0 + 16, i_h, 0:_K])
                    else:
                        for r_loc, k_i in T.Parallel(16, _K):
                            if (t_s + r0 + r_loc) < T_d:
                                dg_out[i_b, t_s + r0 + r_loc, i_h, k_i] = s_out0[r_loc, k_i]
                    T.sync_threads()

                # ================================================================
                # Step 2C: Reduce dA_partial & dbias_partial
                # ================================================================
                for r_loc, k_i in T.Parallel(16, _K):
                    s_sub0[r_loc, k_i] = f_da_acc[r_loc, k_i]
                T.sync_threads()

                for tid in T.Parallel(_threads):
                    if tid < _K:
                        s_carry[tid] = 0.0
                T.sync_threads()
                for r_loc in T.serial(16):
                    for tid in T.Parallel(_threads):
                        if tid < _K:
                            s_carry[tid] = s_carry[tid] + s_sub0[r_loc, tid]
                T.sync_threads()

                for tid in T.Parallel(_threads):
                    if tid == 0:
                        s_part[0, 0] = 0.0
                T.sync_threads()
                for k_i in T.serial(_K):
                    for tid in T.Parallel(_threads):
                        if tid == 0:
                            s_part[0, 0] = s_part[0, 0] + s_carry[k_i]
                T.sync_threads()
                for tid in T.Parallel(_threads):
                    if tid == 0:
                        dA_partial[i_b, i_t, i_h] = s_part[0, 0]

                if _HAS_BIAS:
                    T.sync_threads()
                    for r_loc, k_i in T.Parallel(16, _K):
                        s_sub0[r_loc, k_i] = f_dbias_acc[r_loc, k_i]
                    T.sync_threads()
                    for tid in T.Parallel(_threads):
                        if tid < _K:
                            s_carry[tid] = 0.0
                    T.sync_threads()
                    for r_loc in T.serial(16):
                        for tid in T.Parallel(_threads):
                            if tid < _K:
                                s_carry[tid] = s_carry[tid] + s_sub0[r_loc, tid]
                    T.sync_threads()
                    for tid in T.Parallel(_threads):
                        if tid < _K:
                            dbias_partial[i_b, i_t, i_h * _K + tid] = s_carry[tid]

        if _HAS_BIAS:
            @T.prim_func
            def chunk_gdn2_bwd_kernel_wy_kv_dA_intra_gate_tl(
                q: T.Tensor(k_s, _dtype),
                k: T.Tensor(k_s, _dtype),
                v: T.Tensor(v_s, _dtype),
                v_new: T.Tensor(v_s, _dtype),
                b: T.Tensor(k_s, _dtype),
                w_gate: T.Tensor(v_s, _dtype),
                u_wy: T.Tensor(v_s, _dtype),
                w_wy: T.Tensor(k_s, _dtype),
                g_org: T.Tensor(k_s, _dtype),
                Akk: T.Tensor(A_s, _dtype),
                h: T.Tensor(h_s, _dtype),
                do: T.Tensor(v_s, _dtype),
                dh: T.Tensor(h_s, _dtype),
                dv: T.Tensor(v_s, _dtype),
                A_log: T.Tensor(alog_s, _a_log_dtype),
                dt_bias: T.Tensor(bias_s, _dt_bias_dtype),
                dv2: T.Tensor(v_s, _dtype),
                dw: T.Tensor(v_s, _dtype),
                dq2: T.Tensor(k_s, _dtype),
                dk2: T.Tensor(k_s, _dtype),
                db2: T.Tensor(k_s, _dtype),
                dg_out: T.Tensor(k_s, _dtype),
                dA_partial: T.Tensor(da_p_s, T.float32),
                dbias_partial: T.Tensor(dbias_p_s, T.float32),
                scale: T.float32,
                lower_bound: T.float32,
                gate_shift: T.float32,
                b_scale: T.float32,
                inv_b_scale: T.float32,
            ):
                _body(
                    q, k, v, v_new, b, w_gate, u_wy, w_wy, g_org, Akk, h, do, dh, dv,
                    A_log, dt_bias, dv2, dw, dq2, dk2, db2, dg_out, dA_partial, dbias_partial,
                    scale, lower_bound, gate_shift, b_scale, inv_b_scale,
                )

            return chunk_gdn2_bwd_kernel_wy_kv_dA_intra_gate_tl
        else:
            @T.prim_func
            def chunk_gdn2_bwd_kernel_wy_kv_dA_intra_gate_tl(
                q: T.Tensor(k_s, _dtype),
                k: T.Tensor(k_s, _dtype),
                v: T.Tensor(v_s, _dtype),
                v_new: T.Tensor(v_s, _dtype),
                b: T.Tensor(k_s, _dtype),
                w_gate: T.Tensor(v_s, _dtype),
                u_wy: T.Tensor(v_s, _dtype),
                w_wy: T.Tensor(k_s, _dtype),
                g_org: T.Tensor(k_s, _dtype),
                Akk: T.Tensor(A_s, _dtype),
                h: T.Tensor(h_s, _dtype),
                do: T.Tensor(v_s, _dtype),
                dh: T.Tensor(h_s, _dtype),
                dv: T.Tensor(v_s, _dtype),
                A_log: T.Tensor(alog_s, _a_log_dtype),
                dv2: T.Tensor(v_s, _dtype),
                dw: T.Tensor(v_s, _dtype),
                dq2: T.Tensor(k_s, _dtype),
                dk2: T.Tensor(k_s, _dtype),
                db2: T.Tensor(k_s, _dtype),
                dg_out: T.Tensor(k_s, _dtype),
                dA_partial: T.Tensor(da_p_s, T.float32),
                scale: T.float32,
                lower_bound: T.float32,
                gate_shift: T.float32,
                b_scale: T.float32,
                inv_b_scale: T.float32,
            ):
                _body(
                    q, k, v, v_new, b, w_gate, u_wy, w_wy, g_org, Akk, h, do, dh, dv,
                    A_log, A_log, dv2, dw, dq2, dk2, db2, dg_out, dA_partial, dA_partial,
                    scale, lower_bound, gate_shift, b_scale, inv_b_scale,
                )

            return chunk_gdn2_bwd_kernel_wy_kv_dA_intra_gate_tl

    return _build()


def get_compiled_tilelang_wy_intra_kernel(
    *,
    H: int,
    K: int,
    V: int,
    BT: int = 64,
    a_log_dtype: torch.dtype = torch.float32,
    dt_bias_dtype: torch.dtype = torch.float32,
    has_bias: bool = True,
    use_lower_bound: bool = True,
    fuse_bw_sigmoid: bool = True,
    is_even_t: bool = True,
):
    """Return compiled Wave 22 fused WY+Intra TileLang kernel for execution or audit."""
    bv, num_warps = resolve_tilelang_wy_intra_bv_warps(K, V)
    return _get_compiled_wy_intra_kernel(
        H=int(H),
        K=int(K),
        V=int(V),
        BT=int(BT),
        BV=int(bv),
        num_warps=int(num_warps),
        a_log_dtype_str=_dtype_to_str(a_log_dtype),
        dt_bias_dtype_str=_dtype_to_str(dt_bias_dtype),
        has_bias=bool(has_bias),
        use_lower_bound=bool(use_lower_bound),
        fuse_bw_sigmoid=bool(fuse_bw_sigmoid),
        is_even_t=bool(is_even_t),
    )


def inspect_tilelang_wy_intra_kernel_resources(k_obj: Any) -> Dict[str, Any]:
    """Fail-closed inspection of compiled Wave 22 fused kernel REG / SHARED / LOCAL usage."""
    target_sym = "chunk_gdn2_bwd_kernel_wy_kv_dA_intra_gate_tl"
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
                        if target_sym.encode("ascii") in blob:
                            matched.append((p.stat().st_mtime, str(p)))
                    except Exception:
                        pass
        if matched:
            matched.sort(reverse=True)
            lib_path = matched[0][1]

    if not lib_path or not os.path.isfile(lib_path):
        raise RuntimeError(
            f"Fail-closed: could not locate compiled TileLang .so/.cubin for {target_sym}"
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
            rf"Function\s+\S*{target_sym}\S*:.*?(?=\n\s*Function\s+|\Z)",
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

    n_reg, n_smem, n_loc, n_stk = parsed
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
        "REG": n_reg,
        "SHARED": n_smem,
        "DYN_SHARED": dyn_smem,
        "SHARED_TOTAL": max(n_smem, dyn_smem),
        "LOCAL": n_loc,
        "STACK": n_stk,
    }


def run_tilelang_wy_intra_gate_bwd_into(
    *,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    v_new: torch.Tensor,
    b: torch.Tensor,
    w_gate: torch.Tensor,
    u_wy: torch.Tensor,
    w_wy: torch.Tensor,
    g_org: torch.Tensor,
    Akk: torch.Tensor,
    h: torch.Tensor,
    do: torch.Tensor,
    dh: torch.Tensor,
    dv: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: Optional[torch.Tensor],
    dv2: torch.Tensor,
    dw: torch.Tensor,
    dq2: torch.Tensor,
    dk2: torch.Tensor,
    db2: torch.Tensor,
    dg_out: torch.Tensor,
    dA_partial: torch.Tensor,
    dbias_partial: Optional[torch.Tensor],
    scale: float,
    lower_bound: Optional[float],
    b_scale: float,
    BT: int,
    fuse_bw_sigmoid: bool,
) -> None:
    """Launch ``chunk_gdn2_bwd_kernel_wy_kv_dA_intra_gate_tl`` into pre-allocated outputs."""
    B_sz, T_len, H, K = q.shape
    V = v.shape[-1]
    NT_len = (T_len + BT - 1) // BT
    use_lb = lower_bound is not None
    lb_val = float(lower_bound) if use_lb else -5.0
    gate_shift = (-float(lower_bound) if use_lb else 2.0) * 1.4426950408889634
    b_scale_f = float(b_scale)
    inv_b_scale_f = 0.0 if b_scale_f == 0.0 else (1.0 / b_scale_f)
    has_bias = dt_bias is not None

    kernel = get_compiled_tilelang_wy_intra_kernel(
        H=H,
        K=K,
        V=V,
        BT=BT,
        a_log_dtype=A_log.dtype,
        dt_bias_dtype=(dt_bias.dtype if dt_bias is not None else torch.float32),
        has_bias=has_bias,
        use_lower_bound=use_lb,
        fuse_bw_sigmoid=bool(fuse_bw_sigmoid),
        is_even_t=((T_len % BT) == 0),
    )

    h_3d = h.reshape(-1, h.shape[-2], h.shape[-1])
    dh_3d = dh.reshape(-1, dh.shape[-2], dh.shape[-1])
    alog_1d = A_log.reshape(-1)
    dA_3d = dA_partial.reshape(B_sz, NT_len, H)
    if has_bias:
        assert dt_bias is not None and dbias_partial is not None
        bias_1d = dt_bias.reshape(-1)
        dbias_3d = dbias_partial.reshape(B_sz, NT_len, H * K)
        kernel(
            q, k, v, v_new, b, w_gate, u_wy, w_wy, g_org, Akk, h_3d, do, dh_3d, dv,
            alog_1d, bias_1d, dv2, dw, dq2, dk2, db2, dg_out, dA_3d, dbias_3d,
            float(scale), lb_val, gate_shift, b_scale_f, inv_b_scale_f,
        )
    else:
        kernel(
            q, k, v, v_new, b, w_gate, u_wy, w_wy, g_org, Akk, h_3d, do, dh_3d, dv,
            alog_1d, dv2, dw, dq2, dk2, db2, dg_out, dA_3d,
            float(scale), lb_val, gate_shift, b_scale_f, inv_b_scale_f,
        )
