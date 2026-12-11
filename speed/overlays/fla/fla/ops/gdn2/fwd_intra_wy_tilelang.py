# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Wave 23 Priority 1: TileLang 0.1.16 fused GDN-2 forward intra+WY kernel.

Replaces ``chunk_gdn2_fwd_kernel_intra_wy_persistent`` (and the 2-kernel Cand4B
path for ``B > 1``) with a single ``(NT, B * H)`` CTA-per-chunk kernel keeping
all chunk-local state (``s_g``, ``s_k``, ``s_kbg``, ``s_Akk``, strip tiles)
100% in Shared Memory (<= 48 KiB on Option C, 0 global scratch, REG <= 128,
LOCAL == 0).

Eliminates:
  1. Persistent CTA global scratchpad HBM spills (``g_scratch``, ``Akk_scratch``).
  2. Low CTA concurrency (284 persistent CTAs at W=4 -> NT*B*H = 2560 CTAs at W=8,
     2 CTAs/SM = 16 warps/SM on Ada/SM120).
  3. Redundant HBM re-reads of ``q``, ``k``, ``b`` across Phase 1 and Phase 2
     (``qg`` and ``s_kbg`` are emitted during Phase 1 strips; ``k`` stays in SMEM).
  4. Optional ``Akk`` global store when ``store_akk=False`` (orig_fwd under
     activation checkpointing: solves ``Akk`` in SMEM for ``w_wy``/``u_wy`` and
     skips allocating/writing ``Akk`` to HBM).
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


def validate_tilelang_fwd_intra_wy_env() -> Tuple[str, bool]:
    """Fail-closed validation of Wave 23 TileLang forward intra+WY env vars."""
    mode = os.environ.get("GDN2_TILELANG_FWD_INTRA_WY", "0").strip().lower()
    if mode not in _VALID_ENABLE_MODES:
        raise RuntimeError(
            f"GDN2_TILELANG_FWD_INTRA_WY must be one of {sorted(_VALID_ENABLE_MODES)}, got {mode!r}"
        )
    req_raw = os.environ.get("GDN2_REQUIRE_TILELANG_FWD_INTRA_WY", "0").strip()
    if req_raw not in _VALID_BOOL_FLAGS:
        raise RuntimeError(
            f"GDN2_REQUIRE_TILELANG_FWD_INTRA_WY must be '0' or '1', got {req_raw!r}"
        )
    require = req_raw == "1"
    if require and mode == "0":
        raise RuntimeError(
            "GDN2_REQUIRE_TILELANG_FWD_INTRA_WY=1 conflicts with GDN2_TILELANG_FWD_INTRA_WY=0"
        )
    return mode, require


def resolve_tilelang_fwd_intra_wy_bv_warps(K: int, V: int) -> Tuple[int, int]:
    """Resolve ``(BV, num_warps)`` for ``chunk_gdn2_fwd_kernel_intra_wy_tl``."""
    bv = 64 if (V >= 64 and (V % 64) == 0) else 32
    if K >= 64 and V >= 64 and (V % 64) == 0:
        return 64, 16
    return bv, 8


def can_use_tilelang_fwd_intra_wy(
    *,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g_org: Optional[torch.Tensor],
    b: torch.Tensor,
    w_gate: torch.Tensor,
    A_log: Optional[torch.Tensor],
    dt_bias: Optional[torch.Tensor],
    cu_seqlens: Optional[torch.LongTensor],
    chunk_indices: Optional[torch.LongTensor],
    BT: int,
    BC: int,
    K: int,
    V: int,
    safe_gate: bool,
) -> Tuple[bool, str]:
    """Check whether Wave 23 TileLang forward intra+WY kernel can service this call."""
    mode, require = validate_tilelang_fwd_intra_wy_env()
    if mode == "0":
        return False, "disabled"

    reason: Optional[str] = None
    if not is_tilelang_available():
        reason = f"tilelang_unavailable ({get_tilelang_import_error()})"
    elif not q.is_cuda:
        reason = "non_cuda"
    elif cu_seqlens is not None or chunk_indices is not None:
        reason = "varlen_unsupported"
    elif BT != 64:
        reason = f"unsupported_BT={BT}"
    elif BC != 16:
        reason = f"unsupported_BC={BC}"
    elif K not in (32, 64):
        reason = f"unsupported_K={K}"
    elif V < 32 or (V % 32) != 0:
        reason = f"unsupported_V={V}"
    elif not safe_gate:
        reason = "safe_gate_false"
    elif g_org is None or A_log is None:
        reason = "missing_g_org_or_A_log"
    elif (
        A_log.dtype not in (torch.float32, torch.bfloat16)
        or not A_log.is_contiguous()
        or A_log.numel() != q.shape[2]
    ):
        reason = f"unsupported_A_log={A_log.dtype}_contig={A_log.is_contiguous()}_numel={A_log.numel()}"
    elif dt_bias is not None and (
        dt_bias.dtype not in (torch.float32, torch.bfloat16)
        or not dt_bias.is_contiguous()
        or dt_bias.numel() != q.shape[2] * K
    ):
        reason = f"unsupported_dt_bias={dt_bias.dtype}_contig={dt_bias.is_contiguous()}_numel={dt_bias.numel()}"
    else:
        smem_optin = int(
            getattr(torch.cuda.get_device_properties(q.device), "shared_memory_per_block_optin", 0)
        )
        if smem_optin < 64 * 1024:
            reason = f"smem_optin_too_small={smem_optin}"
        else:
            bf16_inputs = (
                ("q", q),
                ("k", k),
                ("v", v),
                ("g_org", g_org),
                ("b", b),
                ("w_gate", w_gate),
            )
            for name, t in bf16_inputs:
                if t.dtype != torch.bfloat16:
                    reason = f"{name}_dtype={t.dtype}"
                    break
                if not t.is_contiguous():
                    reason = f"{name}_non_contiguous"
                    break

    if reason is not None:
        if require:
            raise RuntimeError(
                f"GDN2_REQUIRE_TILELANG_FWD_INTRA_WY=1 but TileLang fwd intra+WY is ineligible: {reason}"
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
def _get_compiled_fwd_intra_wy_kernel(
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
    store_akk: bool,
    is_even_t: bool = True,
):
    """Build & cache the Wave 23 forward intra+WY TileLang JIT kernel."""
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
    _NK16 = _K // 16
    _threads = int(num_warps) * 32
    _HAS_BIAS = bool(has_bias)
    _USE_LOWER_BOUND = bool(use_lower_bound)
    _FUSE_BW_SIGMOID = bool(fuse_bw_sigmoid)
    _STORE_AKK = bool(store_akk)
    _IS_EVEN_T = bool(is_even_t)
    _REUSE_KV_SHM = (_BV == _K)

    pass_cfg: Dict[Any, Any] = {
        tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
        tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
        tilelang.PassConfigKey.TL_DEVICE_COMPILE_FLAGS: ["--maxrregcount=128"],
    }

    @tilelang.jit(pass_configs=pass_cfg)
    def _build():
        B_d, T_d, NT_d = T.dynamic("B, T, NT")

        k_s = (B_d, T_d, _H, _K)
        v_s = (B_d, T_d, _H, _V)
        A_s = (B_d, T_d, _H, _BT)
        gl_s = (B_d, NT_d, _H, _K)
        alog_s = (_H,)
        bias_s = (_H * _K,)

        @T.macro
        def _body(
            q,
            k,
            v,
            g_org,
            b,
            w_gate,
            A_log,
            dt_bias,
            Aqk,
            Akk,
            w_wy,
            u_wy,
            qg,
            kg,
            g_last,
            scale,
            lower_bound,
            gate_shift,
            b_scale,
        ):
            with T.Kernel(NT_d, B_d * _H, threads=_threads) as (i_t, i_bh):
                i_b = i_bh // _H
                i_h = i_bh % _H
                t_s = i_t * _BT
                is_full = (t_s + _BT) <= T_d

                # ================================================================
                # Shared Memory Layout (<= 48 KiB on Option C -> 2 CTAs/SM)
                # ================================================================
                s_g = T.alloc_shared((_BT, _K), T.float32)
                s_k = T.alloc_shared((_BT, _K), _dtype)
                s_kbg = T.alloc_shared((_BT, _K), _dtype)
                s_Akk = T.alloc_shared((_BT, _BT), _dtype)
                s_q16 = T.alloc_shared((16, _K), _dtype)
                s_b16 = T.alloc_shared((16, _K), _dtype)
                s_d0 = T.alloc_shared((16, 16), T.float32)
                s_d1 = T.alloc_shared((16, 16), T.float32)
                s_d2 = T.alloc_shared((16, 16), T.float32)
                s_bias = T.alloc_shared((_K,), T.float32)
                s_carry = T.alloc_shared((_K,), T.float32)

                # ================================================================
                # PHASE 0: Gate cumsum -> s_g (log2) & g_last (FP32)
                # ================================================================
                A_exp = T.exp(T.cast(A_log[i_h], T.float32))
                if _HAS_BIAS:
                    for tid in T.Parallel(_threads):
                        if tid < _K:
                            s_bias[tid] = T.cast(dt_bias[i_h * _K + tid], T.float32)
                else:
                    for tid in T.Parallel(_threads):
                        if tid < _K:
                            s_bias[tid] = 0.0

                # Temporarily stage g_org into s_k
                if _IS_EVEN_T:
                    T.async_copy(g_org[i_b, t_s:t_s + _BT, i_h, 0:_K], s_k)
                    T.ptx_wait_group(0)
                else:
                    if is_full:
                        T.copy(g_org[i_b, t_s:t_s + _BT, i_h, 0:_K], s_k)
                    else:
                        for r, k_i in T.Parallel(_BT, _K):
                            if (t_s + r) < T_d:
                                s_k[r, k_i] = g_org[i_b, t_s + r, i_h, k_i]
                            else:
                                s_k[r, k_i] = T.cast(0, _dtype)
                T.sync_threads()

                for r, k_i in T.Parallel(_BT, _K):
                    valid_r = True if _IS_EVEN_T else ((t_s + r) < T_d)
                    gs = T.cast(s_k[r, k_i], T.float32) + s_bias[k_i]
                    if _USE_LOWER_BOUND:
                        g_step = lower_bound * T.sigmoid(A_exp * gs)
                    else:
                        sp_val = T.if_then_else(gs > 20.0, gs, T.log(1.0 + T.exp(gs)))
                        g_step = -A_exp * sp_val
                    s_g[r, k_i] = T.if_then_else(valid_r, g_step, 0.0)
                for tid in T.Parallel(_threads):
                    if tid < _K:
                        s_carry[tid] = 0.0
                T.sync_threads()

                # Overlap k + strip-0 q/b loads with 64-step forward cumsum
                if _IS_EVEN_T:
                    T.async_copy(k[i_b, t_s:t_s + _BT, i_h, 0:_K], s_k)
                    T.async_copy(q[i_b, t_s:t_s + 16, i_h, 0:_K], s_q16)
                    T.async_copy(b[i_b, t_s:t_s + 16, i_h, 0:_K], s_b16)

                for r in T.serial(_BT):
                    for tid in T.Parallel(_threads):
                        if tid < _K:
                            valid_r = True if _IS_EVEN_T else ((t_s + r) < T_d)
                            cs_new = s_carry[tid] + s_g[r, tid]
                            s_carry[tid] = cs_new
                            s_g[r, tid] = T.if_then_else(
                                valid_r, cs_new * 1.4426950408889634, 0.0
                            )
                T.sync_threads()

                for tid in T.Parallel(_threads):
                    if tid < _K:
                        g_last[i_b, i_t, i_h, tid] = s_carry[tid] * 1.4426950408889634

                if _IS_EVEN_T:
                    T.ptx_wait_group(0)
                    T.sync_threads()
                else:
                    if is_full:
                        T.copy(k[i_b, t_s:t_s + _BT, i_h, 0:_K], s_k)
                    else:
                        for r, k_i in T.Parallel(_BT, _K):
                            if (t_s + r) < T_d:
                                s_k[r, k_i] = k[i_b, t_s + r, i_h, k_i]
                            else:
                                s_k[r, k_i] = T.cast(0, _dtype)
                    T.sync_threads()

                # ================================================================
                # PHASE 1: 4x16 Intra Aqk + Triangular Akk Solve + qg + s_kbg
                # ================================================================
                f_Aqk = T.alloc_fragment((16, 16), T.float32)
                f_Akk = T.alloc_fragment((16, 16), T.float32)
                f_M = T.alloc_fragment((16, 16), T.float32)

                for i_s in range(4):
                    r0 = i_s * 16

                    # Load current strip's q/b (even-T strips 1..3 wait on prefetched async_copy)
                    if _IS_EVEN_T:
                        if i_s > 0:
                            T.ptx_wait_group(0)
                            T.sync_threads()
                    else:
                        if is_full:
                            T.copy(q[i_b, t_s + r0:t_s + r0 + 16, i_h, 0:_K], s_q16)
                            T.copy(b[i_b, t_s + r0:t_s + r0 + 16, i_h, 0:_K], s_b16)
                        else:
                            for r, k_i in T.Parallel(16, _K):
                                if (t_s + r0 + r) < T_d:
                                    s_q16[r, k_i] = q[i_b, t_s + r0 + r, i_h, k_i]
                                    s_b16[r, k_i] = b[i_b, t_s + r0 + r, i_h, k_i]
                                else:
                                    s_q16[r, k_i] = T.cast(0, _dtype)
                                    s_b16[r, k_i] = T.cast(0, _dtype)
                        T.sync_threads()

                    # (1) Emit strip's qg -> HBM and s_kbg -> SMEM
                    for r, k_i in T.Parallel(16, _K):
                        valid_r = True if _IS_EVEN_T else ((t_s + r0 + r) < T_d)
                        g_full = T.if_then_else(valid_r, s_g[r0 + r, k_i], 0.0)
                        eg_full = T.if_then_else(valid_r, T.exp2(g_full), 0.0)
                        q_f = T.cast(s_q16[r, k_i], T.float32)
                        k_f = T.cast(s_k[r0 + r, k_i], T.float32)
                        b_raw = T.cast(s_b16[r, k_i], T.float32)
                        b_f = (b_scale * T.sigmoid(b_raw)) if _FUSE_BW_SIGMOID else b_raw
                        s_kbg[r0 + r, k_i] = T.cast(
                            T.if_then_else(valid_r, (k_f * b_f) * eg_full, 0.0), _dtype
                        )
                        if _IS_EVEN_T:
                            qg[i_b, t_s + r0 + r, i_h, k_i] = T.cast(q_f * eg_full, _dtype)
                        else:
                            if (t_s + r0 + r) < T_d:
                                qg[i_b, t_s + r0 + r, i_h, k_i] = T.cast(q_f * eg_full, _dtype)

                    # (2) Diagonal 16x16 safe-gate dot in exact FP32
                    T.clear(f_Aqk)
                    T.clear(f_Akk)
                    for k_blk in T.serial(_NK16):
                        k0 = k_blk * 16
                        for r, k_loc in T.Parallel(16, 16):
                            kk = k0 + k_loc
                            valid_r = True if _IS_EVEN_T else ((t_s + r0 + r) < T_d)
                            gn_d = s_g[r0, kk] - 7.5 * gate_shift
                            g_d = T.if_then_else(valid_r, s_g[r0 + r, kk] - gn_d, 0.0)
                            eg = T.if_then_else(valid_r, T.exp2(g_d), 0.0)
                            eng = T.if_then_else(valid_r, T.exp2(-g_d), 0.0)
                            q_f = T.cast(s_q16[r, kk], T.float32)
                            k_f = T.cast(s_k[r0 + r, kk], T.float32)
                            b_raw = T.cast(s_b16[r, kk], T.float32)
                            b_f = (b_scale * T.sigmoid(b_raw)) if _FUSE_BW_SIGMOID else b_raw
                            s_d0[r, k_loc] = q_f * eg
                            s_d1[r, k_loc] = (b_f * k_f) * eg
                            s_d2[r, k_loc] = k_f * eng
                        T.sync_threads()
                        for k_loc in T.serial(16):
                            for r, c in T.Parallel(16, 16):
                                kv = s_d2[c, k_loc]
                                f_Aqk[r, c] = f_Aqk[r, c] + s_d0[r, k_loc] * kv
                                f_Akk[r, c] = f_Akk[r, c] + s_d1[r, k_loc] * kv
                        T.sync_threads()

                    if _IS_EVEN_T:
                        for r, c in T.Parallel(16, 16):
                            Aqk[i_b, t_s + r0 + r, i_h, r0 + c] = T.cast(
                                T.if_then_else(r >= c, f_Aqk[r, c] * scale, 0.0), _dtype
                            )
                    else:
                        for r, c in T.Parallel(16, 16):
                            if (t_s + r0 + r) < T_d:
                                Aqk[i_b, t_s + r0 + r, i_h, r0 + c] = T.cast(
                                    T.if_then_else(r >= c, f_Aqk[r, c] * scale, 0.0), _dtype
                                )

                    # For i_s == 0, prefetch strip 1 q/b immediately; for i_s > 0, convert s_q16/s_b16 to off-diag inputs
                    if i_s == 0:
                        if _IS_EVEN_T:
                            T.async_copy(q[i_b, t_s + 16:t_s + 32, i_h, 0:_K], s_q16)
                            T.async_copy(b[i_b, t_s + 16:t_s + 32, i_h, 0:_K], s_b16)
                    else:
                        for r, k_i in T.Parallel(16, _K):
                            valid_r = True if _IS_EVEN_T else ((t_s + r0 + r) < T_d)
                            g_dm = T.if_then_else(valid_r, s_g[r0 + r, k_i] - s_g[r0, k_i], 0.0)
                            gqn = T.if_then_else(valid_r, T.exp2(g_dm), 0.0)
                            q_f = T.cast(s_q16[r, k_i], T.float32)
                            k_f = T.cast(s_k[r0 + r, k_i], T.float32)
                            b_raw = T.cast(s_b16[r, k_i], T.float32)
                            b_f = (b_scale * T.sigmoid(b_raw)) if _FUSE_BW_SIGMOID else b_raw
                            s_q16[r, k_i] = T.cast(q_f * gqn, _dtype)
                            s_b16[r, k_i] = T.cast((b_f * k_f) * gqn, _dtype)
                        T.sync_threads()

                    # (3) 16x16 unit-lower-triangular inversion -> s_Akk[r0:r0+16, r0:r0+16]
                    for r, c in T.Parallel(16, 16):
                        valid_rc = (
                            (r > c)
                            if _IS_EVEN_T
                            else ((r > c) & ((t_s + r0 + r) < T_d) & ((t_s + r0 + c) < T_d))
                        )
                        s_d0[r, c] = T.if_then_else(valid_rc, -f_Akk[r, c], 0.0)
                    T.sync_threads()

                    for i_step in T.serial(14):
                        i_row = i_step + 2
                        for tid in T.Parallel(_threads):
                            if tid < i_row:
                                s_carry[tid] = s_d0[i_row, tid]
                        for k_m_0 in T.serial(14):
                            k_m = k_m_0 + 1
                            for tid in T.Parallel(_threads):
                                if (tid < k_m) & (k_m < i_row):
                                    s_carry[tid] = s_carry[tid] + s_d0[i_row, k_m] * s_d0[k_m, tid]
                        T.sync_threads()
                        for tid in T.Parallel(_threads):
                            if tid < i_row:
                                s_d0[i_row, tid] = s_carry[tid]
                        T.sync_threads()

                    for r, c in T.Parallel(16, 16):
                        valid_r = True if _IS_EVEN_T else ((t_s + r0 + r) < T_d)
                        val = T.if_then_else(r == c, 1.0, T.if_then_else(r > c, s_d0[r, c], 0.0))
                        s_Akk[r0 + r, r0 + c] = T.cast(T.if_then_else(valid_r, val, 0.0), _dtype)
                    if i_s < 3:
                        for blk in range(i_s + 1, 4):
                            for r, c in T.Parallel(16, 16):
                                s_Akk[r0 + r, blk * 16 + c] = T.cast(0, _dtype)
                    T.sync_threads()

                    # (4) Off-diagonal blocks j < i_s (descending j = i_s - 1 .. 0)
                    if i_s > 0:
                        for j_rev in range(i_s):
                            i_j = (i_s - 1) - j_rev
                            c0 = i_j * 16

                            T.clear(f_Aqk)
                            T.clear(f_Akk)
                            for k_blk in T.serial(_NK16):
                                k0 = k_blk * 16
                                for c, k_loc in T.Parallel(16, 16):
                                    kk = k0 + k_loc
                                    valid_j = (
                                        True
                                        if _IS_EVEN_T
                                        else (((t_s + r0) < T_d) & ((t_s + c0 + c) < T_d))
                                    )
                                    g_od = T.if_then_else(valid_j, s_g[r0, kk] - s_g[c0 + c, kk], 0.0)
                                    kg_bf = T.cast(
                                        T.cast(s_k[c0 + c, kk], T.float32) * T.exp2(g_od),
                                        _dtype,
                                    )
                                    s_d0[c, k_loc] = T.if_then_else(
                                        valid_j, T.cast(kg_bf, T.float32), 0.0
                                    )
                                T.sync_threads()
                                for k_loc in T.serial(16):
                                    for r, c in T.Parallel(16, 16):
                                        kv = s_d0[c, k_loc]
                                        f_Aqk[r, c] = (
                                            f_Aqk[r, c]
                                            + T.cast(s_q16[r, k0 + k_loc], T.float32) * kv
                                        )
                                        f_Akk[r, c] = (
                                            f_Akk[r, c]
                                            + T.cast(s_b16[r, k0 + k_loc], T.float32) * kv
                                        )
                                T.sync_threads()

                            if _IS_EVEN_T:
                                for r, c in T.Parallel(16, 16):
                                    Aqk[i_b, t_s + r0 + r, i_h, c0 + c] = T.cast(
                                        f_Aqk[r, c] * scale, _dtype
                                    )
                            else:
                                for r, c in T.Parallel(16, 16):
                                    if (t_s + r0 + r) < T_d:
                                        Aqk[i_b, t_s + r0 + r, i_h, c0 + c] = T.cast(
                                            f_Aqk[r, c] * scale, _dtype
                                        )

                            # Prefetch next strip q/b as soon as last off-diag dot (i_j == 0) finishes
                            if (i_j == 0) and (i_s < 3) and _IS_EVEN_T:
                                r_next = (i_s + 1) * 16
                                T.async_copy(q[i_b, t_s + r_next:t_s + r_next + 16, i_h, 0:_K], s_q16)
                                T.async_copy(b[i_b, t_s + r_next:t_s + r_next + 16, i_h, 0:_K], s_b16)

                            # Compute M_{i_s, i_j} = bf16(Ai_{i_s,i_s} @ bf16(Akk_{i_s,i_j}))
                            for r, c in T.Parallel(16, 16):
                                s_d0[r, c] = T.cast(T.cast(f_Akk[r, c], _dtype), T.float32)
                            T.sync_threads()

                            T.clear(f_M)
                            for k_m in T.serial(16):
                                for r, c in T.Parallel(16, 16):
                                    f_M[r, c] = (
                                        f_M[r, c]
                                        + T.cast(s_Akk[r0 + r, r0 + k_m], T.float32) * s_d0[k_m, c]
                                    )

                            # Route M into s_d1 (j_rev==0 when i_s>=2), s_d2 (j_rev==1 when i_s==3), else s_d0
                            if (i_s >= 2) and (j_rev == 0):
                                for r, c in T.Parallel(16, 16):
                                    s_d1[r, c] = T.cast(T.cast(f_M[r, c], _dtype), T.float32)
                                T.sync_threads()
                                T.clear(f_Akk)
                                for k_m in T.serial(16):
                                    for r, c in T.Parallel(16, 16):
                                        f_Akk[r, c] = (
                                            f_Akk[r, c]
                                            - s_d1[r, k_m] * T.cast(s_Akk[c0 + k_m, c0 + c], T.float32)
                                        )
                            elif (i_s == 3) and (j_rev == 1):
                                for r, c in T.Parallel(16, 16):
                                    s_d2[r, c] = T.cast(T.cast(f_M[r, c], _dtype), T.float32)
                                T.sync_threads()
                                T.clear(f_Akk)
                                for k_m in T.serial(16):
                                    for r, c in T.Parallel(16, 16):
                                        f_Akk[r, c] = (
                                            f_Akk[r, c]
                                            - s_d2[r, k_m] * T.cast(s_Akk[16 + k_m, 16 + c], T.float32)
                                            - s_d1[r, k_m] * T.cast(s_Akk[32 + k_m, 16 + c], T.float32)
                                        )
                            else:
                                # i_j == 0 for i_s in (1, 2, 3)
                                T.sync_threads()
                                for r, c in T.Parallel(16, 16):
                                    s_d0[r, c] = T.cast(T.cast(f_M[r, c], _dtype), T.float32)
                                T.sync_threads()
                                T.clear(f_Akk)
                                if i_s == 1:
                                    for k_m in T.serial(16):
                                        for r, c in T.Parallel(16, 16):
                                            f_Akk[r, c] = (
                                                f_Akk[r, c]
                                                - s_d0[r, k_m] * T.cast(s_Akk[k_m, c], T.float32)
                                            )
                                elif i_s == 2:
                                    for k_m in T.serial(16):
                                        for r, c in T.Parallel(16, 16):
                                            f_Akk[r, c] = (
                                                f_Akk[r, c]
                                                - s_d0[r, k_m] * T.cast(s_Akk[k_m, c], T.float32)
                                                - s_d1[r, k_m] * T.cast(s_Akk[16 + k_m, c], T.float32)
                                            )
                                else:
                                    for k_m in T.serial(16):
                                        for r, c in T.Parallel(16, 16):
                                            f_Akk[r, c] = (
                                                f_Akk[r, c]
                                                - s_d2[r, k_m] * T.cast(s_Akk[16 + k_m, c], T.float32)
                                                - s_d1[r, k_m] * T.cast(s_Akk[32 + k_m, c], T.float32)
                                                - s_d0[r, k_m] * T.cast(s_Akk[k_m, c], T.float32)
                                            )

                            for r, c in T.Parallel(16, 16):
                                valid_r = True if _IS_EVEN_T else ((t_s + r0 + r) < T_d)
                                s_Akk[r0 + r, c0 + c] = T.cast(
                                    T.if_then_else(valid_r, f_Akk[r, c], 0.0), _dtype
                                )
                            T.sync_threads()

                # ================================================================
                # PHASE 2: Optional Akk Store, w_wy, kg, and u_wy via Tensor Core T.gemm
                # ================================================================
                if _STORE_AKK:
                    if _IS_EVEN_T:
                        T.copy(s_Akk, Akk[i_b, t_s:t_s + _BT, i_h, 0:_BT])
                    else:
                        if is_full:
                            T.copy(s_Akk, Akk[i_b, t_s:t_s + _BT, i_h, 0:_BT])
                        else:
                            for r, c in T.Parallel(_BT, _BT):
                                if (t_s + r) < T_d:
                                    Akk[i_b, t_s + r, i_h, c] = s_Akk[r, c]

                # w_wy = Akk @ kbg
                f_w = T.alloc_fragment((_BT, _K), T.float32)
                T.clear(f_w)
                T.gemm(s_Akk, s_kbg, f_w)
                T.sync_threads()
                for r, k_i in T.Parallel(_BT, _K):
                    s_kbg[r, k_i] = T.cast(f_w[r, k_i], _dtype)
                T.sync_threads()
                if _IS_EVEN_T:
                    T.copy(s_kbg, w_wy[i_b, t_s:t_s + _BT, i_h, 0:_K])
                else:
                    if is_full:
                        T.copy(s_kbg, w_wy[i_b, t_s:t_s + _BT, i_h, 0:_K])
                    else:
                        for r, k_i in T.Parallel(_BT, _K):
                            if (t_s + r) < T_d:
                                w_wy[i_b, t_s + r, i_h, k_i] = s_kbg[r, k_i]

                # kg = k * exp2(g_last - g)
                last_loc = (_BT - 1) if _IS_EVEN_T else T.max(0, T.min(_BT, T_d - t_s) - 1)
                for r, k_i in T.Parallel(_BT, _K):
                    valid_r = True if _IS_EVEN_T else ((t_s + r) < T_d)
                    g_kg = T.if_then_else(valid_r, s_g[last_loc, k_i] - s_g[r, k_i], 0.0)
                    kg_val = T.if_then_else(
                        valid_r,
                        T.cast(s_k[r, k_i], T.float32) * T.exp2(g_kg),
                        0.0,
                    )
                    s_k[r, k_i] = T.cast(kg_val, _dtype)
                T.sync_threads()
                if _IS_EVEN_T:
                    T.copy(s_k, kg[i_b, t_s:t_s + _BT, i_h, 0:_K])
                else:
                    if is_full:
                        T.copy(s_k, kg[i_b, t_s:t_s + _BT, i_h, 0:_K])
                    else:
                        for r, k_i in T.Parallel(_BT, _K):
                            if (t_s + r) < T_d:
                                kg[i_b, t_s + r, i_h, k_i] = s_k[r, k_i]
                T.sync_threads()

                # u_wy = Akk @ (w_gate * v)
                if _REUSE_KV_SHM:
                    s_v0 = s_kbg
                    s_v1 = s_k
                    f_u = f_w
                else:
                    s_v0 = T.alloc_shared((_BT, _BV), _dtype)
                    s_v1 = T.alloc_shared((_BT, _BV), _dtype)
                    f_u = T.alloc_fragment((_BT, _BV), T.float32)

                for i_v in T.serial(_NV):
                    v_off = i_v * _BV
                    if _IS_EVEN_T:
                        T.async_copy(v[i_b, t_s:t_s + _BT, i_h, v_off:v_off + _BV], s_v0)
                        T.async_copy(w_gate[i_b, t_s:t_s + _BT, i_h, v_off:v_off + _BV], s_v1)
                        T.ptx_wait_group(0)
                    else:
                        if is_full:
                            T.copy(v[i_b, t_s:t_s + _BT, i_h, v_off:v_off + _BV], s_v0)
                            T.copy(w_gate[i_b, t_s:t_s + _BT, i_h, v_off:v_off + _BV], s_v1)
                        else:
                            for r, c in T.Parallel(_BT, _BV):
                                if (t_s + r) < T_d:
                                    s_v0[r, c] = v[i_b, t_s + r, i_h, v_off + c]
                                    s_v1[r, c] = w_gate[i_b, t_s + r, i_h, v_off + c]
                                else:
                                    s_v0[r, c] = T.cast(0, _dtype)
                                    s_v1[r, c] = T.cast(0, _dtype)
                    T.sync_threads()

                    for r, c in T.Parallel(_BT, _BV):
                        wg_f = T.cast(s_v1[r, c], T.float32)
                        if _FUSE_BW_SIGMOID:
                            wg_f = T.sigmoid(wg_f)
                        v_f = T.cast(s_v0[r, c], T.float32)
                        s_v0[r, c] = T.cast(v_f * wg_f, _dtype)
                    T.sync_threads()

                    T.clear(f_u)
                    T.gemm(s_Akk, s_v0, f_u)
                    T.sync_threads()

                    for r, c in T.Parallel(_BT, _BV):
                        s_v0[r, c] = T.cast(f_u[r, c], _dtype)
                    T.sync_threads()

                    if _IS_EVEN_T:
                        T.copy(s_v0, u_wy[i_b, t_s:t_s + _BT, i_h, v_off:v_off + _BV])
                    else:
                        if is_full:
                            T.copy(s_v0, u_wy[i_b, t_s:t_s + _BT, i_h, v_off:v_off + _BV])
                        else:
                            for r, c in T.Parallel(_BT, _BV):
                                if (t_s + r) < T_d:
                                    u_wy[i_b, t_s + r, i_h, v_off + c] = s_v0[r, c]
                    T.sync_threads()

        if _HAS_BIAS and _STORE_AKK:
            @T.prim_func
            def chunk_gdn2_fwd_kernel_intra_wy_tl(
                q: T.Tensor(k_s, _dtype),
                k: T.Tensor(k_s, _dtype),
                v: T.Tensor(v_s, _dtype),
                g_org: T.Tensor(k_s, _dtype),
                b: T.Tensor(k_s, _dtype),
                w_gate: T.Tensor(v_s, _dtype),
                A_log: T.Tensor(alog_s, _a_log_dtype),
                dt_bias: T.Tensor(bias_s, _dt_bias_dtype),
                Aqk: T.Tensor(A_s, _dtype),
                Akk: T.Tensor(A_s, _dtype),
                w_wy: T.Tensor(k_s, _dtype),
                u_wy: T.Tensor(v_s, _dtype),
                qg: T.Tensor(k_s, _dtype),
                kg: T.Tensor(k_s, _dtype),
                g_last: T.Tensor(gl_s, T.float32),
                scale: T.float32,
                lower_bound: T.float32,
                gate_shift: T.float32,
                b_scale: T.float32,
            ):
                _body(
                    q, k, v, g_org, b, w_gate, A_log, dt_bias,
                    Aqk, Akk, w_wy, u_wy, qg, kg, g_last,
                    scale, lower_bound, gate_shift, b_scale,
                )

            return chunk_gdn2_fwd_kernel_intra_wy_tl
        elif _HAS_BIAS and (not _STORE_AKK):
            @T.prim_func
            def chunk_gdn2_fwd_kernel_intra_wy_tl(
                q: T.Tensor(k_s, _dtype),
                k: T.Tensor(k_s, _dtype),
                v: T.Tensor(v_s, _dtype),
                g_org: T.Tensor(k_s, _dtype),
                b: T.Tensor(k_s, _dtype),
                w_gate: T.Tensor(v_s, _dtype),
                A_log: T.Tensor(alog_s, _a_log_dtype),
                dt_bias: T.Tensor(bias_s, _dt_bias_dtype),
                Aqk: T.Tensor(A_s, _dtype),
                w_wy: T.Tensor(k_s, _dtype),
                u_wy: T.Tensor(v_s, _dtype),
                qg: T.Tensor(k_s, _dtype),
                kg: T.Tensor(k_s, _dtype),
                g_last: T.Tensor(gl_s, T.float32),
                scale: T.float32,
                lower_bound: T.float32,
                gate_shift: T.float32,
                b_scale: T.float32,
            ):
                _body(
                    q, k, v, g_org, b, w_gate, A_log, dt_bias,
                    Aqk, Aqk, w_wy, u_wy, qg, kg, g_last,
                    scale, lower_bound, gate_shift, b_scale,
                )

            return chunk_gdn2_fwd_kernel_intra_wy_tl
        elif (not _HAS_BIAS) and _STORE_AKK:
            @T.prim_func
            def chunk_gdn2_fwd_kernel_intra_wy_tl(
                q: T.Tensor(k_s, _dtype),
                k: T.Tensor(k_s, _dtype),
                v: T.Tensor(v_s, _dtype),
                g_org: T.Tensor(k_s, _dtype),
                b: T.Tensor(k_s, _dtype),
                w_gate: T.Tensor(v_s, _dtype),
                A_log: T.Tensor(alog_s, _a_log_dtype),
                Aqk: T.Tensor(A_s, _dtype),
                Akk: T.Tensor(A_s, _dtype),
                w_wy: T.Tensor(k_s, _dtype),
                u_wy: T.Tensor(v_s, _dtype),
                qg: T.Tensor(k_s, _dtype),
                kg: T.Tensor(k_s, _dtype),
                g_last: T.Tensor(gl_s, T.float32),
                scale: T.float32,
                lower_bound: T.float32,
                gate_shift: T.float32,
                b_scale: T.float32,
            ):
                _body(
                    q, k, v, g_org, b, w_gate, A_log, A_log,
                    Aqk, Akk, w_wy, u_wy, qg, kg, g_last,
                    scale, lower_bound, gate_shift, b_scale,
                )

            return chunk_gdn2_fwd_kernel_intra_wy_tl
        else:
            @T.prim_func
            def chunk_gdn2_fwd_kernel_intra_wy_tl(
                q: T.Tensor(k_s, _dtype),
                k: T.Tensor(k_s, _dtype),
                v: T.Tensor(v_s, _dtype),
                g_org: T.Tensor(k_s, _dtype),
                b: T.Tensor(k_s, _dtype),
                w_gate: T.Tensor(v_s, _dtype),
                A_log: T.Tensor(alog_s, _a_log_dtype),
                Aqk: T.Tensor(A_s, _dtype),
                w_wy: T.Tensor(k_s, _dtype),
                u_wy: T.Tensor(v_s, _dtype),
                qg: T.Tensor(k_s, _dtype),
                kg: T.Tensor(k_s, _dtype),
                g_last: T.Tensor(gl_s, T.float32),
                scale: T.float32,
                lower_bound: T.float32,
                gate_shift: T.float32,
                b_scale: T.float32,
            ):
                _body(
                    q, k, v, g_org, b, w_gate, A_log, A_log,
                    Aqk, Aqk, w_wy, u_wy, qg, kg, g_last,
                    scale, lower_bound, gate_shift, b_scale,
                )

            return chunk_gdn2_fwd_kernel_intra_wy_tl

    return _build()


def get_compiled_tilelang_fwd_intra_wy_kernel(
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
    store_akk: bool = True,
    is_even_t: bool = True,
):
    """Return compiled Wave 23 forward intra+WY TileLang kernel for execution or audit."""
    bv, num_warps = resolve_tilelang_fwd_intra_wy_bv_warps(K, V)
    return _get_compiled_fwd_intra_wy_kernel(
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
        store_akk=bool(store_akk),
        is_even_t=bool(is_even_t),
    )


def inspect_tilelang_fwd_intra_wy_resources(k_obj: Any) -> Dict[str, Any]:
    """Fail-closed inspection of compiled Wave 23 forward kernel REG / SHARED / LOCAL usage."""
    target_sym = "chunk_gdn2_fwd_kernel_intra_wy_tl"
    candidates: list[str] = []
    seen_ids: set[int] = set()
    dyn_smem_attr = 0

    def _collect(obj: Any, depth: int) -> None:
        nonlocal dyn_smem_attr
        if obj is None or id(obj) in seen_ids or depth > 6:
            return
        seen_ids.add(id(obj))
        if isinstance(obj, (str, Path)):
            s = str(obj)
            if s.endswith((".so", ".cubin")) and os.path.isfile(s):
                if s not in candidates:
                    candidates.append(s)
            return
        if isinstance(obj, dict):
            for v in obj.values():
                _collect(v, depth + 1)
            return
        if isinstance(obj, (list, tuple)):
            for v in obj:
                _collect(v, depth + 1)
            return
        attrs = getattr(obj, "attrs", None)
        if attrs is not None:
            try:
                if "dyn_shared_memory_buf" in attrs:
                    dyn_smem_attr = max(dyn_smem_attr, int(attrs["dyn_shared_memory_buf"]))
            except Exception:
                pass
        for attr in (
            "libpath", "lib_path", "cubin_path", "so_path", "_name",
            "lib", "_lib", "adapter", "lib_generator", "artifact",
            "kernel", "mod", "prim_func",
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
                elif depth < 5 and (isinstance(v, (dict, list, tuple)) or hasattr(v, "__dict__")):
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


def run_tilelang_fwd_intra_wy_into(
    *,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g_org: torch.Tensor,
    b: torch.Tensor,
    w_gate: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: Optional[torch.Tensor],
    Aqk: torch.Tensor,
    Akk: Optional[torch.Tensor],
    w_wy: torch.Tensor,
    u_wy: torch.Tensor,
    qg: torch.Tensor,
    kg: torch.Tensor,
    g_last: torch.Tensor,
    scale: float,
    lower_bound: Optional[float],
    b_scale: float,
    BT: int,
    fuse_bw_sigmoid: bool,
    store_akk: bool,
) -> None:
    """Launch ``chunk_gdn2_fwd_kernel_intra_wy_tl`` into pre-allocated outputs."""
    _, T_len, H, K = q.shape
    V = v.shape[-1]
    use_lb = lower_bound is not None
    lb_val = float(lower_bound) if use_lb else -5.0
    gate_shift = (-float(lower_bound) if use_lb else 2.0) * 1.4426950408889634
    has_bias = dt_bias is not None
    store_akk_b = bool(store_akk)

    kernel = get_compiled_tilelang_fwd_intra_wy_kernel(
        H=H,
        K=K,
        V=V,
        BT=BT,
        a_log_dtype=A_log.dtype,
        dt_bias_dtype=(dt_bias.dtype if dt_bias is not None else torch.float32),
        has_bias=has_bias,
        use_lower_bound=use_lb,
        fuse_bw_sigmoid=bool(fuse_bw_sigmoid),
        store_akk=store_akk_b,
        is_even_t=((T_len % BT) == 0),
    )

    alog_1d = A_log.reshape(-1)
    if has_bias and store_akk_b:
        assert dt_bias is not None and Akk is not None
        kernel(
            q, k, v, g_org, b, w_gate, alog_1d, dt_bias.reshape(-1),
            Aqk, Akk, w_wy, u_wy, qg, kg, g_last,
            float(scale), lb_val, gate_shift, float(b_scale),
        )
    elif has_bias and (not store_akk_b):
        assert dt_bias is not None
        kernel(
            q, k, v, g_org, b, w_gate, alog_1d, dt_bias.reshape(-1),
            Aqk, w_wy, u_wy, qg, kg, g_last,
            float(scale), lb_val, gate_shift, float(b_scale),
        )
    elif (not has_bias) and store_akk_b:
        assert Akk is not None
        kernel(
            q, k, v, g_org, b, w_gate, alog_1d,
            Aqk, Akk, w_wy, u_wy, qg, kg, g_last,
            float(scale), lb_val, gate_shift, float(b_scale),
        )
    else:
        kernel(
            q, k, v, g_org, b, w_gate, alog_1d,
            Aqk, w_wy, u_wy, qg, kg, g_last,
            float(scale), lb_val, gate_shift, float(b_scale),
        )
