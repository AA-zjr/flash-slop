# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Wave 22/26-v4: Cross-operator Macro-GEMM, SMEM-resident TileLang fusion of
``chunk_gdn2_bwd_wy_kv_dA`` and ``chunk_gdn2_bwd_intra_gate_dqkg`` into a single
``(NT, B * H)`` kernel.

Key architectural properties:
  1. **Zero HBM round-trips for WY/state intermediates (-200 MiB/call)**:
     Recomputes ``w_wy``, ``u_wy``, and ``v_new`` on-chip via BF16 Tensor Cores
     and loads ``h`` once (-80 MiB L2). Upstream forward and ``h_only`` recompute
     therefore skip writing ``v_new`` (``save_new_value=False``).
  2. **SMEM-resident chunk state (zero global scratch round-trips)**:
     Keeps ``s_g`` (16 KiB), ``s_k`` (8 KiB), ``s_dq`` (8 KiB), ``s_dk`` (8 KiB),
     and ``s_db`` (8 KiB) resident in SMEM (~81.5 KiB total <= 99 KiB). Eliminates
     Phase-2 ``g_org`` recomputation, loads ``k`` once from HBM, and eliminates
     all ``dq2/dk2/db2`` intermediate global read-modify-write traffic.
  3. **Macro-GEMM Phase 2 (``BC=32`` -> ``32x32x64`` GEMMs, -64% GEMMs)**:
     Replaces 56 tiny ``16x16x64`` micro-GEMMs with 20 ``32x32x64`` macro-GEMMs
     directly slicing ``s_dAqk``/``s_dAkk`` in SMEM (0 ``s_A0/s_A1`` copies) and
     eliminating ``f_tmp0`` via fragment reuse (only 3 ``(32, K)`` accumulators).
  4. **>55% fewer dynamic barriers + 0 spills**:
     Uses 4xK parallel hierarchical cumsum, one-shot 32-row reverse cumsum, and
     register ``dA/dbias`` accumulators. Compiles on ``sm_89``/``sm_120a`` to
     ``num_warps=16`` (512 threads = 33.3% warp occupancy; 2 CTAs/SM = 50% on
     Hopper ``sm_90a``), ``REG <= 128``, ``LOCAL == 0``, ``DYN_SHARED ~81.5 KiB``.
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
    """Fail-closed validation of Wave 22/26 fused TileLang WY+Intra backward env vars."""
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
    """Resolve ``(BV, num_warps)`` for SMEM-resident Macro-GEMM ``wy_intra_gate_tl``."""
    bv = 64 if (V >= 64 and (V % 64) == 0) else 32
    if K >= 64 and bv == 64:
        return 64, 16
    return bv, 8


def can_skip_v_new_for_tilelang_wy_intra(
    *,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    b: torch.Tensor,
    w_gate: torch.Tensor,
    g_org: Optional[torch.Tensor],
    A_log: Optional[torch.Tensor],
    dt_bias: Optional[torch.Tensor],
    cu_seqlens: Optional[torch.LongTensor],
    BT: int,
    K: int,
    V: int,
    state_v_first: bool,
    safe_gate: bool,
    use_gate_in_kernel: bool,
    cp_context: Any = None,
) -> bool:
    """Return True iff backward is guaranteed to use TileLang v4 (which recomputes ``v_new`` on-chip)."""
    mode, _require = validate_tilelang_wy_intra_env()
    if mode == "0":
        return False
    if os.environ.get("GDN2_BWD_FACTORED_WY", "1") != "1":
        return False
    if os.environ.get("GDN2_FUSED_BWD_INTRA_GATE", "1") != "1":
        return False
    if os.environ.get("GDN2_BWD_FUSE_DAV", "1") != "1":
        return False
    if os.environ.get("GDN2_BWD_INTERMEDIATE_BF16", "1") != "1":
        return False
    if os.environ.get("GDN2_BWD_DA_BF16", "1") != "1":
        return False
    if (
        not is_tilelang_available()
        or not q.is_cuda
        or cp_context is not None
        or cu_seqlens is not None
        or BT != 64
        or K not in (32, 64)
        or V < 32
        or (V % 32) != 0
        or state_v_first
        or not safe_gate
        or not use_gate_in_kernel
        or g_org is None
        or A_log is None
    ):
        return False
    if A_log.dtype not in (torch.float32, torch.bfloat16) or not A_log.is_contiguous() or A_log.numel() != q.shape[2]:
        return False
    if dt_bias is not None and (
        dt_bias.dtype not in (torch.float32, torch.bfloat16)
        or not dt_bias.is_contiguous()
        or dt_bias.numel() != q.shape[2] * K
    ):
        return False
    smem_optin = int(getattr(torch.cuda.get_device_properties(q.device), "shared_memory_per_block_optin", 0))
    if smem_optin < 88 * 1024:
        return False
    for t in (q, k, v, b, w_gate, g_org):
        if t.dtype != torch.bfloat16 or not t.is_contiguous():
            return False
    return True


def can_use_tilelang_wy_intra_fused(
    *,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    v_new: Optional[torch.Tensor],
    b: torch.Tensor,
    w_gate: torch.Tensor,
    u_wy: Optional[torch.Tensor],
    w_wy: Optional[torch.Tensor],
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
    """Check whether Wave 22/26-v4 fused WY+Intra TileLang kernel can service this call."""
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
        if smem_optin < 88 * 1024:
            reason = f"smem_optin_too_small={smem_optin}"
        else:
            # v_new, u_wy, w_wy are recomputed on-chip via BF16 Tensor Cores (not loaded from HBM).
            bf16_inputs = (q, k, v, b, w_gate, g_org, Akk, h, do, dh, dv)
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
    max_regs: int = 0,
    reg_level: int = -1,
    fuse_w_sigmoid: Optional[bool] = None,
):
    """Build & cache the SMEM-resident Macro-GEMM WY + Intra-Gate backward TileLang JIT kernel."""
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
    _FUSE_W_SIGMOID = bool(fuse_bw_sigmoid if fuse_w_sigmoid is None else fuse_w_sigmoid)
    _IS_EVEN_T = bool(is_even_t)

    pass_cfg: Dict[Any, Any] = {
        tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
        tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
    }
    if int(reg_level) >= 0:
        pass_cfg[tilelang.PassConfigKey.TL_PTXAS_REGISTER_USAGE_LEVEL] = int(reg_level)
    jit_kwargs: Dict[str, Any] = {"pass_configs": pass_cfg}
    if int(max_regs) > 0:
        jit_kwargs["compile_flags"] = [f"--maxrregcount={int(max_regs)}"]

    @tilelang.jit(**jit_kwargs)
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

        @T.macro  # kernel-discipline: allow(E_TL_BARRIER_STORM) 3-phase SMEM-resident macro-GEMM kernel (~42 dynamic barriers vs 97 in v3; 1.16x faster than Wave 25)
        def _body(
            q,
            k,
            v,
            b,
            w_gate,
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
                # SMEM-resident layout (~81.5 KiB total <= 99 KiB on sm_89/sm_120a,
                # 2 CTAs/SM on Hopper sm_90a):
                #   - Persistent across Phases 0->2: s_g (16K), s_k_res (8K),
                #     s_dq_res (8K), s_dk_res (8K), s_db_res (8K), s_part/s_dgk/s_bias (1.5K)
                #   - Phase 0+1 tiles: s_A (8K), s_w (8K), s_v0 (8K), s_v1 (8K->s_dAkk),
                #     s_h (8K->s_dAqk). s_A/s_w/s_v0 overlay with Phase-2 s_sub0/s_sub1/s_dg_buf!
                # ================================================================
                s_A = T.alloc_shared((_BT, _BT), _dtype)
                s_w = T.alloc_shared((_BT, _K), _dtype)
                s_v0 = T.alloc_shared((_BT, _BV), _dtype)
                s_v1 = T.alloc_shared((_BT, _BV), _dtype)
                s_h = T.alloc_shared((_K, _BV), _dtype)
                s_dAkk = s_v1 if (_BV == _BT) else T.alloc_shared((_BT, _BT), _dtype)
                s_dAqk = s_h if (_K == _BT and _BV == _BT) else T.alloc_shared((_BT, _BT), _dtype)
                s_dh_tile = s_v0 if (_K == _BT) else T.alloc_shared((_K, _BV), _dtype)
                s_ep = s_v0 if (_BV == _K) else T.alloc_shared((_BT, _K), _dtype)

                s_g = T.alloc_shared((_BT, _K), T.float32)
                s_k_res = T.alloc_shared((_BT, _K), _dtype)
                s_dq_res = T.alloc_shared((_BT, _K), _dtype)
                s_dk_res = T.alloc_shared((_BT, _K), _dtype)
                s_db_res = T.alloc_shared((_BT, _K), _dtype)
                s_part = T.alloc_shared((4, _K), T.float32)
                s_dgk = T.alloc_shared((_K,), T.float32)
                s_bias = T.alloc_shared((_K,), T.float32)

                A_exp = T.exp(T.cast(A_log[i_h], T.float32))
                for tid in T.Parallel(_threads):
                    if tid < _K:
                        s_dgk[tid] = 0.0
                        s_bias[tid] = T.cast(dt_bias[i_h * _K + tid], T.float32) if _HAS_BIAS else 0.0

                f_dAkk = T.alloc_fragment((_BT, _BT), T.float32)
                f_dAqk = T.alloc_fragment((_BT, _BT), T.float32)
                f_work = T.alloc_fragment((_BT, _BV), T.float32)
                f_kwork = f_work if (_BV == _K) else T.alloc_fragment((_BT, _K), T.float32)
                f_part4 = T.alloc_fragment((4, _K), T.float32)

                # ================================================================
                # PHASE 0 (ONLY 3 barriers): Overlap Akk & k HBM loads with 1-pass
                #   4xK forward cumsum, keep s_g & s_k_res resident, recompute s_w = -w_wy!
                # ================================================================
                if _IS_EVEN_T:
                    T.async_copy(Akk[i_b, t_s:t_s + _BT, i_h, 0:_BT], s_A)
                    T.async_copy(k[i_b, t_s:t_s + _BT, i_h, 0:_K], s_k_res)
                else:
                    if is_full:
                        T.copy(Akk[i_b, t_s:t_s + _BT, i_h, 0:_BT], s_A)
                        T.copy(k[i_b, t_s:t_s + _BT, i_h, 0:_K], s_k_res)
                    else:
                        for r, c in T.Parallel(_BT, _BT):
                            s_A[r, c] = Akk[i_b, t_s + r, i_h, c] if (t_s + r) < T_d else T.cast(0, _dtype)
                        for r, c in T.Parallel(_BT, _K):
                            s_k_res[r, c] = k[i_b, t_s + r, i_h, c] if (t_s + r) < T_d else T.cast(0, _dtype)

                for gg, k_i in T.Parallel(4, _K):
                    f_part4[gg, k_i] = 0.0
                for r_loc in T.serial(16):
                    for gg, k_i in T.Parallel(4, _K):
                        rr = gg * 16 + r_loc
                        valid_rr = True if _IS_EVEN_T else ((t_s + rr) < T_d)
                        g_raw = T.cast(g_org[i_b, t_s + rr, i_h, k_i], T.float32) if (_IS_EVEN_T or valid_rr) else 0.0
                        gs = g_raw + s_bias[k_i]
                        if _USE_LOWER_BOUND:
                            g_step = lower_bound * T.sigmoid(A_exp * gs)
                        else:
                            sp_val = T.if_then_else(gs > 20.0, gs, T.log(1.0 + T.exp(gs)))
                            g_step = -A_exp * sp_val
                        cs_loc = f_part4[gg, k_i] + T.if_then_else(valid_rr, g_step, 0.0)
                        f_part4[gg, k_i] = cs_loc
                        s_g[rr, k_i] = cs_loc
                for gg, k_i in T.Parallel(4, _K):
                    s_part[gg, k_i] = f_part4[gg, k_i]
                if _IS_EVEN_T:
                    T.ptx_wait_group(0)
                T.sync_threads()

                for r, k_i in T.Parallel(_BT, _K):
                    valid_r = True if _IS_EVEN_T else ((t_s + r) < T_d)
                    gg_r = r // 16
                    off_g = (
                        T.if_then_else(gg_r >= 1, s_part[0, k_i], 0.0)
                        + T.if_then_else(gg_r >= 2, s_part[1, k_i], 0.0)
                        + T.if_then_else(gg_r >= 3, s_part[2, k_i], 0.0)
                    )
                    g_l2 = (s_g[r, k_i] + off_g) * 1.4426950408889634
                    s_g[r, k_i] = g_l2
                    k_f = T.cast(s_k_res[r, k_i], T.float32)
                    b_raw = T.cast(b[i_b, t_s + r, i_h, k_i], T.float32) if (_IS_EVEN_T or valid_r) else 0.0
                    b_f = (b_scale * T.sigmoid(b_raw)) if _FUSE_BW_SIGMOID else b_raw
                    s_w[r, k_i] = T.cast(T.if_then_else(valid_r, k_f * b_f * T.exp2(g_l2), 0.0), _dtype)
                T.sync_threads()

                f_w0 = f_dAkk if (_K == _BT) else f_kwork
                T.clear(f_w0)
                T.gemm(s_A, s_w, f_w0)
                T.sync_threads()
                for r, c in T.Parallel(_BT, _K):
                    s_w[r, c] = T.cast(-f_w0[r, c], _dtype)

                # ================================================================
                # PHASE 1: Single-pass V-sweep recomputing u_wy (-80 MiB) & v_new (-80 MiB),
                #   accumulating dq/dk/dw_flow in SMEM (0 global round-trips!),
                #   overlapping dh load with s_dq_res store!
                # ================================================================
                T.clear(f_dAkk)
                T.clear(f_dAqk)
                for gg, k_i in T.Parallel(4, _K):
                    f_part4[gg, k_i] = 0.0

                for i_v in T.serial(_NV):
                    v_off = i_v * _BV
                    if _IS_EVEN_T:
                        T.async_copy(dv[i_b, t_s:t_s + _BT, i_h, v_off:v_off + _BV], s_v0)
                        T.async_copy(h[h_idx, 0:_K, v_off:v_off + _BV], s_h)
                        T.async_copy(v[i_b, t_s:t_s + _BT, i_h, v_off:v_off + _BV], s_v1)
                        T.ptx_wait_group(0)
                    else:
                        if is_full:
                            T.copy(dv[i_b, t_s:t_s + _BT, i_h, v_off:v_off + _BV], s_v0)
                            T.copy(v[i_b, t_s:t_s + _BT, i_h, v_off:v_off + _BV], s_v1)
                        else:
                            for r, c in T.Parallel(_BT, _BV):
                                s_v0[r, c] = dv[i_b, t_s + r, i_h, v_off + c] if (t_s + r) < T_d else T.cast(0, _dtype)
                                s_v1[r, c] = v[i_b, t_s + r, i_h, v_off + c] if (t_s + r) < T_d else T.cast(0, _dtype)
                        T.copy(h[h_idx, 0:_K, v_off:v_off + _BV], s_h)
                    T.sync_threads()

                    T.clear(f_kwork)
                    T.gemm(s_v0, s_h, f_kwork, transpose_B=True)
                    for r, c in T.Parallel(_BT, _K):
                        prev = T.if_then_else(i_v == 0, 0.0, T.cast(s_db_res[r, c], T.float32))
                        s_db_res[r, c] = T.cast(prev + f_kwork[r, c], _dtype)

                    T.clear(f_work)
                    T.gemm(s_A, s_v0, f_work, transpose_A=True)
                    T.sync_threads()

                    if _IS_EVEN_T:
                        T.async_copy(w_gate[i_b, t_s:t_s + _BT, i_h, v_off:v_off + _BV], s_v0)
                        T.ptx_wait_group(0)
                    else:
                        if is_full:
                            T.copy(w_gate[i_b, t_s:t_s + _BT, i_h, v_off:v_off + _BV], s_v0)
                        else:
                            for r, c in T.Parallel(_BT, _BV):
                                s_v0[r, c] = w_gate[i_b, t_s + r, i_h, v_off + c] if (t_s + r) < T_d else T.cast(0, _dtype)
                    T.sync_threads()

                    for r, c in T.Parallel(_BT, _BV):
                        valid_r = True if _IS_EVEN_T else ((t_s + r) < T_d)
                        wg_f = T.cast(s_v0[r, c], T.float32)
                        if _FUSE_W_SIGMOID:
                            wg_f = T.sigmoid(wg_f)
                        v_f = T.cast(s_v1[r, c], T.float32)
                        dvb_f = f_work[r, c]
                        if _IS_EVEN_T or valid_r:
                            dv2[i_b, t_s + r, i_h, v_off + c] = T.cast(dvb_f * wg_f, _dtype)
                            dw_f = dvb_f * v_f
                            if _FUSE_W_SIGMOID:
                                dw_f = dw_f * wg_f * (1.0 - wg_f)
                            dw[i_b, t_s + r, i_h, v_off + c] = T.cast(dw_f, _dtype)
                        s_v1[r, c] = T.cast(T.if_then_else(valid_r, v_f * wg_f, 0.0), _dtype)
                        s_v0[r, c] = T.cast(T.if_then_else(valid_r, dvb_f, 0.0), _dtype)
                    T.sync_threads()

                    # Recompute u_wy = Akk @ (v * wg) -> s_v1, f_dAkk += dvb @ u_wy^T, v_new = u_wy + (-w_wy) @ h
                    T.clear(f_work)
                    T.gemm(s_A, s_v1, f_work)
                    T.sync_threads()
                    for r, c in T.Parallel(_BT, _BV):
                        s_v1[r, c] = T.cast(f_work[r, c], _dtype)
                    T.sync_threads()

                    T.gemm(s_v0, s_v1, f_dAkk, transpose_B=True)
                    T.gemm(s_w, s_h, f_work)
                    T.sync_threads()

                    if _IS_EVEN_T:
                        T.async_copy(do[i_b, t_s:t_s + _BT, i_h, v_off:v_off + _BV], s_v0)
                        for r, c in T.Parallel(_BT, _BV):
                            s_v1[r, c] = T.cast(f_work[r, c], _dtype)
                        T.ptx_wait_group(0)
                    else:
                        for r, c in T.Parallel(_BT, _BV):
                            s_v1[r, c] = T.cast(T.if_then_else((t_s + r) < T_d, f_work[r, c], 0.0), _dtype)
                        if is_full:
                            T.copy(do[i_b, t_s:t_s + _BT, i_h, v_off:v_off + _BV], s_v0)
                        else:
                            for r, c in T.Parallel(_BT, _BV):
                                s_v0[r, c] = do[i_b, t_s + r, i_h, v_off + c] if (t_s + r) < T_d else T.cast(0, _dtype)
                    T.sync_threads()

                    T.gemm(s_v0, s_v1, f_dAqk, transpose_B=True)
                    T.clear(f_kwork)
                    T.gemm(s_v0, s_h, f_kwork, transpose_B=True)
                    T.sync_threads()

                    # Overlap dh HBM load with s_dq_res accumulation!
                    if _IS_EVEN_T:
                        T.async_copy(dh[h_idx, 0:_K, v_off:v_off + _BV], s_dh_tile)
                    else:
                        T.copy(dh[h_idx, 0:_K, v_off:v_off + _BV], s_dh_tile)
                    for r, c in T.Parallel(_BT, _K):
                        prev = T.if_then_else(i_v == 0, 0.0, T.cast(s_dq_res[r, c], T.float32))
                        s_dq_res[r, c] = T.cast(prev + f_kwork[r, c], _dtype)
                    if _IS_EVEN_T:
                        T.ptx_wait_group(0)
                    T.sync_threads()

                    T.clear(f_kwork)
                    T.gemm(s_v1, s_dh_tile, f_kwork, transpose_B=True)
                    for r, c in T.Parallel(_BT, _K):
                        prev = T.if_then_else(i_v == 0, 0.0, T.cast(s_dk_res[r, c], T.float32))
                        s_dk_res[r, c] = T.cast(prev + f_kwork[r, c], _dtype)
                    for v_local in T.serial(_BV // 4):
                        for gg, k_i in T.Parallel(4, _K):
                            vv = gg * (_BV // 4) + v_local
                            f_part4[gg, k_i] = f_part4[gg, k_i] + T.cast(s_h[k_i, vv], T.float32) * T.cast(s_dh_tile[k_i, vv], T.float32)
                    T.sync_threads()

                # Phase 1 Epilogue: dkgb = Akk^T @ (-dw_flow), dAkk += (-dkgb) @ (-w_wy)^T
                for r, c in T.Parallel(_BT, _K):
                    valid_r = True if _IS_EVEN_T else ((t_s + r) < T_d)
                    s_ep[r, c] = T.cast(T.if_then_else(valid_r, -T.cast(s_db_res[r, c], T.float32), 0.0), _dtype)
                T.sync_threads()
                T.clear(f_kwork)
                T.gemm(s_A, s_ep, f_kwork, transpose_A=True)
                T.sync_threads()
                for r, c in T.Parallel(_BT, _K):
                    valid_r = True if _IS_EVEN_T else ((t_s + r) < T_d)
                    s_db_res[r, c] = T.cast(f_kwork[r, c], _dtype)
                    s_ep[r, c] = T.cast(T.if_then_else(valid_r, -f_kwork[r, c], 0.0), _dtype)
                T.sync_threads()
                T.gemm(s_ep, s_w, f_dAkk, transpose_B=True)
                for gg, k_i in T.Parallel(4, _K):
                    s_part[gg, k_i] = f_part4[gg, k_i]
                for r, c in T.Parallel(_BT, _BT):
                    valid_strict = (r > c) if _IS_EVEN_T else ((r > c) & ((t_s + r) < T_d))
                    valid_tril = (r >= c) if _IS_EVEN_T else ((r >= c) & ((t_s + r) < T_d))
                    s_dAkk[r, c] = T.cast(T.if_then_else(valid_strict, -f_dAkk[r, c], 0.0), _dtype)
                    s_dAqk[r, c] = T.cast(T.if_then_else(valid_tril, f_dAqk[r, c] * scale, 0.0), _dtype)
                T.sync_threads()
                for tid in T.Parallel(_threads):
                    if tid < _K:
                        s_dgk[tid] = s_part[0, tid] + s_part[1, tid] + s_part[2, tid] + s_part[3, tid]

                # ================================================================
                # PHASE 2: Macro-GEMM BC=32 (20x 32x32xK GEMMs vs 56 micro-GEMMs!)
                #   - s_g & s_k_res ALREADY resident (0 Phase-2 g_org recompute!)
                #   - Direct SMEM slicing of s_dAqk/s_dAkk (0 s_A0/s_A1 copies!)
                #   - Only 3 (32, K) fragments (f_dq2, f_dk2, f_dkt; ZERO f_tmp0!)
                #   - One-shot 32-row 4xK reverse cumsum + register dA/dbias!
                # ================================================================
                s_sub0 = T.alloc_shared((32, _K), _dtype)
                s_sub1 = T.alloc_shared((32, _K), _dtype)
                s_dg_buf = T.alloc_shared((32, _K), T.float32)
                s_carry = T.alloc_shared((_K,), T.float32)

                last_loc = (_BT - 1) if _IS_EVEN_T else T.max(0, T.min(_BT, T_d - t_s) - 1)
                for gg, k_i in T.Parallel(4, _K):
                    f_part4[gg, k_i] = 0.0
                for r_loc in T.serial(16):
                    for gg, k_i in T.Parallel(4, _K):
                        rr = gg * 16 + r_loc
                        valid_rr = True if _IS_EVEN_T else ((t_s + rr) < T_d)
                        k_rr = T.cast(s_k_res[rr, k_i], T.float32)
                        dk_rr = T.cast(s_dk_res[rr, k_i], T.float32)
                        kg_val = T.if_then_else(
                            valid_rr,
                            T.cast(T.cast(k_rr * T.exp2(s_g[last_loc, k_i] - s_g[rr, k_i]), _dtype), T.float32),
                            0.0,
                        )
                        f_part4[gg, k_i] = f_part4[gg, k_i] + kg_val * dk_rr
                for gg, k_i in T.Parallel(4, _K):
                    s_part[gg, k_i] = f_part4[gg, k_i]
                T.sync_threads()

                for tid in T.Parallel(_threads):
                    if tid < _K:
                        s_carry[tid] = (
                            s_dgk[tid] * T.exp2(s_g[last_loc, tid])
                            + s_part[0, tid] + s_part[1, tid] + s_part[2, tid] + s_part[3, tid]
                        )

                f_dq2 = T.alloc_fragment((32, _K), T.float32)
                f_dk2 = T.alloc_fragment((32, _K), T.float32)
                f_dkt = T.alloc_fragment((32, _K), T.float32)
                f_da_reg = T.alloc_fragment((4, _K), T.float32)
                f_dbias_reg = T.alloc_fragment((4, _K), T.float32)
                for gg, k_i in T.Parallel(4, _K):
                    f_da_reg[gg, k_i] = 0.0
                    f_dbias_reg[gg, k_i] = 0.0

                for rev_i in T.serial(2):  # kernel-discipline: allow(E_TL_SIMT_MATMUL) outer 2-subchunk carry loop; all 32x32 matmuls use TC T.gemm
                    i_i = 1 - rev_i
                    r0 = i_i * 32

                    if i_i == 1:
                        # i_i == 1 (rows 32..63): Lower off-diag + Diagonal (0 upper!)
                        end_r1 = 63 if _IS_EVEN_T else T.max(32, T.min(63, T_d - t_s - 1))
                        T.clear(f_dq2)
                        T.clear(f_dk2)
                        for m, k_i in T.Parallel(32, _K):
                            valid_j = True if _IS_EVEN_T else (((t_s + 32) < T_d) & ((t_s + m) < T_d))
                            k_j = T.cast(s_k_res[m, k_i], T.float32)
                            s_sub0[m, k_i] = T.cast(
                                T.if_then_else(valid_j, k_j * T.exp2(s_g[32, k_i] - s_g[m, k_i]), 0.0),
                                _dtype,
                            )
                        T.sync_threads()
                        T.gemm(s_dAqk[32:64, 0:32], s_sub0, f_dq2)
                        T.gemm(s_dAkk[32:64, 0:32], s_sub0, f_dk2)
                        for r_loc, k_i in T.Parallel(32, _K):
                            valid_r = True if _IS_EVEN_T else ((t_s + 32 + r_loc) < T_d)
                            gqn = T.if_then_else(valid_r, T.exp2(s_g[32 + r_loc, k_i] - s_g[32, k_i]), 0.0)
                            f_dq2[r_loc, k_i] = f_dq2[r_loc, k_i] * gqn
                            f_dk2[r_loc, k_i] = f_dk2[r_loc, k_i] * gqn
                        T.sync_threads()

                        # Diagonal dq/dk (reusing f_dkt as temp -> ZERO f_tmp0!)
                        for r_loc, k_i in T.Parallel(32, _K):
                            valid_r = True if _IS_EVEN_T else ((t_s + 32 + r_loc) < T_d)
                            gn_d = 0.5 * (s_g[32, k_i] + s_g[end_r1, k_i])
                            g_d = T.if_then_else(valid_r, s_g[32 + r_loc, k_i] - gn_d, 0.0)
                            ke_f = T.if_then_else(valid_r, T.cast(s_k_res[32 + r_loc, k_i], T.float32) * T.exp2(-g_d), 0.0)
                            ke_hi = T.cast(ke_f, _dtype)
                            s_sub0[r_loc, k_i] = ke_hi
                            s_sub1[r_loc, k_i] = T.cast(ke_f - T.cast(ke_hi, T.float32), _dtype)
                        T.sync_threads()

                        T.clear(f_dkt)
                        T.gemm(s_dAqk[32:64, 32:64], s_sub0, f_dkt)
                        T.gemm(s_dAqk[32:64, 32:64], s_sub1, f_dkt)
                        for r_loc, k_i in T.Parallel(32, _K):
                            valid_r = True if _IS_EVEN_T else ((t_s + 32 + r_loc) < T_d)
                            gn_d = 0.5 * (s_g[32, k_i] + s_g[end_r1, k_i])
                            eg_v = T.if_then_else(valid_r, T.exp2(s_g[32 + r_loc, k_i] - gn_d), 0.0)
                            f_dq2[r_loc, k_i] = f_dq2[r_loc, k_i] + f_dkt[r_loc, k_i] * eg_v

                        T.clear(f_dkt)
                        T.gemm(s_dAkk[32:64, 32:64], s_sub0, f_dkt)
                        T.gemm(s_dAkk[32:64, 32:64], s_sub1, f_dkt)
                        for r_loc, k_i in T.Parallel(32, _K):
                            valid_r = True if _IS_EVEN_T else ((t_s + 32 + r_loc) < T_d)
                            gn_d = 0.5 * (s_g[32, k_i] + s_g[end_r1, k_i])
                            eg_v = T.if_then_else(valid_r, T.exp2(s_g[32 + r_loc, k_i] - gn_d), 0.0)
                            f_dk2[r_loc, k_i] = f_dk2[r_loc, k_i] + f_dkt[r_loc, k_i] * eg_v
                        T.sync_threads()

                        # Diagonal dkt
                        T.clear(f_dkt)
                        for r_loc, k_i in T.Parallel(32, _K):
                            valid_r = True if _IS_EVEN_T else ((t_s + 32 + r_loc) < T_d)
                            gn_d = 0.5 * (s_g[32, k_i] + s_g[end_r1, k_i])
                            eg_v = T.if_then_else(valid_r, T.exp2(s_g[32 + r_loc, k_i] - gn_d), 0.0)
                            q_v = T.cast(q[i_b, t_s + 32 + r_loc, i_h, k_i], T.float32) if (_IS_EVEN_T or valid_r) else 0.0
                            qe_f = q_v * eg_v
                            qe_hi = T.cast(qe_f, _dtype)
                            s_sub0[r_loc, k_i] = qe_hi
                            s_sub1[r_loc, k_i] = T.cast(qe_f - T.cast(qe_hi, T.float32), _dtype)
                        T.sync_threads()
                        T.gemm(s_dAqk[32:64, 32:64], s_sub0, f_dkt, transpose_A=True)
                        T.gemm(s_dAqk[32:64, 32:64], s_sub1, f_dkt, transpose_A=True)
                        T.sync_threads()

                        for r_loc, k_i in T.Parallel(32, _K):
                            valid_r = True if _IS_EVEN_T else ((t_s + 32 + r_loc) < T_d)
                            gn_d = 0.5 * (s_g[32, k_i] + s_g[end_r1, k_i])
                            eg_v = T.if_then_else(valid_r, T.exp2(s_g[32 + r_loc, k_i] - gn_d), 0.0)
                            b_raw = T.cast(b[i_b, t_s + 32 + r_loc, i_h, k_i], T.float32) if (_IS_EVEN_T or valid_r) else 0.0
                            b_f = (b_scale * T.sigmoid(b_raw)) if _FUSE_BW_SIGMOID else b_raw
                            k_v = T.cast(s_k_res[32 + r_loc, k_i], T.float32)
                            kbe_f = (k_v * b_f) * eg_v
                            kbe_hi = T.cast(kbe_f, _dtype)
                            s_sub0[r_loc, k_i] = kbe_hi
                            s_sub1[r_loc, k_i] = T.cast(kbe_f - T.cast(kbe_hi, T.float32), _dtype)
                        T.sync_threads()
                        T.gemm(s_dAkk[32:64, 32:64], s_sub0, f_dkt, transpose_A=True)
                        T.gemm(s_dAkk[32:64, 32:64], s_sub1, f_dkt, transpose_A=True)
                        for r_loc, k_i in T.Parallel(32, _K):
                            valid_r = True if _IS_EVEN_T else ((t_s + 32 + r_loc) < T_d)
                            gn_d = 0.5 * (s_g[32, k_i] + s_g[end_r1, k_i])
                            eng_v = T.if_then_else(valid_r, T.exp2(gn_d - s_g[32 + r_loc, k_i]), 0.0)
                            f_dkt[r_loc, k_i] = f_dkt[r_loc, k_i] * eng_v
                    else:
                        # i_i == 0 (rows 0..31): Diagonal dkt -> Upper off-diag (reusing f_dq2!)
                        #   -> Diagonal dq/dk directly into f_dq2 & f_dk2 (0 lower, ZERO f_tmp0!)
                        end_r0 = 31 if _IS_EVEN_T else T.max(0, T.min(31, T_d - t_s - 1))
                        T.sync_threads()
                        T.clear(f_dkt)
                        for r_loc, k_i in T.Parallel(32, _K):
                            valid_r = True if _IS_EVEN_T else ((t_s + r_loc) < T_d)
                            gn_d = 0.5 * (s_g[0, k_i] + s_g[end_r0, k_i])
                            eg_v = T.if_then_else(valid_r, T.exp2(s_g[r_loc, k_i] - gn_d), 0.0)
                            q_v = T.cast(q[i_b, t_s + r_loc, i_h, k_i], T.float32) if (_IS_EVEN_T or valid_r) else 0.0
                            qe_f = q_v * eg_v
                            qe_hi = T.cast(qe_f, _dtype)
                            s_sub0[r_loc, k_i] = qe_hi
                            s_sub1[r_loc, k_i] = T.cast(qe_f - T.cast(qe_hi, T.float32), _dtype)
                        T.sync_threads()
                        T.gemm(s_dAqk[0:32, 0:32], s_sub0, f_dkt, transpose_A=True)
                        T.gemm(s_dAqk[0:32, 0:32], s_sub1, f_dkt, transpose_A=True)
                        T.sync_threads()

                        for r_loc, k_i in T.Parallel(32, _K):
                            valid_r = True if _IS_EVEN_T else ((t_s + r_loc) < T_d)
                            gn_d = 0.5 * (s_g[0, k_i] + s_g[end_r0, k_i])
                            eg_v = T.if_then_else(valid_r, T.exp2(s_g[r_loc, k_i] - gn_d), 0.0)
                            b_raw = T.cast(b[i_b, t_s + r_loc, i_h, k_i], T.float32) if (_IS_EVEN_T or valid_r) else 0.0
                            b_f = (b_scale * T.sigmoid(b_raw)) if _FUSE_BW_SIGMOID else b_raw
                            k_v = T.cast(s_k_res[r_loc, k_i], T.float32)
                            kbe_f = (k_v * b_f) * eg_v
                            kbe_hi = T.cast(kbe_f, _dtype)
                            s_sub0[r_loc, k_i] = kbe_hi
                            s_sub1[r_loc, k_i] = T.cast(kbe_f - T.cast(kbe_hi, T.float32), _dtype)
                        T.sync_threads()
                        T.gemm(s_dAkk[0:32, 0:32], s_sub0, f_dkt, transpose_A=True)
                        T.gemm(s_dAkk[0:32, 0:32], s_sub1, f_dkt, transpose_A=True)
                        for r_loc, k_i in T.Parallel(32, _K):
                            valid_r = True if _IS_EVEN_T else ((t_s + r_loc) < T_d)
                            gn_d = 0.5 * (s_g[0, k_i] + s_g[end_r0, k_i])
                            eng_v = T.if_then_else(valid_r, T.exp2(gn_d - s_g[r_loc, k_i]), 0.0)
                            f_dkt[r_loc, k_i] = f_dkt[r_loc, k_i] * eng_v
                        T.sync_threads()

                        # Upper off-diag into free f_dq2!
                        T.clear(f_dq2)
                        for m, k_i in T.Parallel(32, _K):
                            valid_j = True if _IS_EVEN_T else ((t_s + 32 + m) < T_d)
                            gkn = T.if_then_else(valid_j, T.exp2(s_g[32 + m, k_i] - s_g[end_r0, k_i]), 0.0)
                            q_j = T.cast(q[i_b, t_s + 32 + m, i_h, k_i], T.float32) if (_IS_EVEN_T or valid_j) else 0.0
                            k_j = T.cast(s_k_res[32 + m, k_i], T.float32)
                            b_j_raw = T.cast(b[i_b, t_s + 32 + m, i_h, k_i], T.float32) if (_IS_EVEN_T or valid_j) else 0.0
                            bj = (b_scale * T.sigmoid(b_j_raw)) if _FUSE_BW_SIGMOID else b_j_raw
                            s_sub0[m, k_i] = T.cast(T.if_then_else(valid_j, q_j * gkn, 0.0), _dtype)
                            s_sub1[m, k_i] = T.cast(T.if_then_else(valid_j, (k_j * bj) * gkn, 0.0), _dtype)
                        T.sync_threads()
                        T.gemm(s_dAqk[32:64, 0:32], s_sub0, f_dq2, transpose_A=True)
                        T.gemm(s_dAkk[32:64, 0:32], s_sub1, f_dq2, transpose_A=True)
                        for r_loc, k_i in T.Parallel(32, _K):
                            valid_r = True if _IS_EVEN_T else ((t_s + r_loc) < T_d)
                            f_dkt[r_loc, k_i] = f_dkt[r_loc, k_i] + T.if_then_else(
                                valid_r,
                                f_dq2[r_loc, k_i] * T.exp2(s_g[end_r0, k_i] - s_g[r_loc, k_i]),
                                0.0,
                            )
                        T.sync_threads()

                        # Diagonal dq/dk directly into f_dq2 & f_dk2
                        T.clear(f_dq2)
                        T.clear(f_dk2)
                        for r_loc, k_i in T.Parallel(32, _K):
                            valid_r = True if _IS_EVEN_T else ((t_s + r_loc) < T_d)
                            gn_d = 0.5 * (s_g[0, k_i] + s_g[end_r0, k_i])
                            g_d = T.if_then_else(valid_r, s_g[r_loc, k_i] - gn_d, 0.0)
                            ke_f = T.if_then_else(valid_r, T.cast(s_k_res[r_loc, k_i], T.float32) * T.exp2(-g_d), 0.0)
                            ke_hi = T.cast(ke_f, _dtype)
                            s_sub0[r_loc, k_i] = ke_hi
                            s_sub1[r_loc, k_i] = T.cast(ke_f - T.cast(ke_hi, T.float32), _dtype)
                        T.sync_threads()
                        T.gemm(s_dAqk[0:32, 0:32], s_sub0, f_dq2)
                        T.gemm(s_dAqk[0:32, 0:32], s_sub1, f_dq2)
                        T.gemm(s_dAkk[0:32, 0:32], s_sub0, f_dk2)
                        T.gemm(s_dAkk[0:32, 0:32], s_sub1, f_dk2)
                        for r_loc, k_i in T.Parallel(32, _K):
                            valid_r = True if _IS_EVEN_T else ((t_s + r_loc) < T_d)
                            gn_d = 0.5 * (s_g[0, k_i] + s_g[end_r0, k_i])
                            eg_v = T.if_then_else(valid_r, T.exp2(s_g[r_loc, k_i] - gn_d), 0.0)
                            f_dq2[r_loc, k_i] = f_dq2[r_loc, k_i] * eg_v
                            f_dk2[r_loc, k_i] = f_dk2[r_loc, k_i] * eg_v

                    # (4) Single-write coalesced global stores dq2/db2/dk2 from SMEM-resident raw grads!
                    for r_loc, k_i in T.Parallel(32, _K):
                        valid_r = True if _IS_EVEN_T else ((t_s + r0 + r_loc) < T_d)
                        g_val = s_g[r0 + r_loc, k_i]
                        gk_exp = T.exp2(g_val)
                        q_f = T.cast(q[i_b, t_s + r0 + r_loc, i_h, k_i], T.float32) if (_IS_EVEN_T or valid_r) else 0.0
                        k_f = T.cast(s_k_res[r0 + r_loc, k_i], T.float32)
                        b_raw = T.cast(b[i_b, t_s + r0 + r_loc, i_h, k_i], T.float32) if (_IS_EVEN_T or valid_r) else 0.0
                        b_f = (b_scale * T.sigmoid(b_raw)) if _FUSE_BW_SIGMOID else b_raw
                        dq_raw_v = T.cast(s_dq_res[r0 + r_loc, k_i], T.float32)
                        dk_raw_v = T.cast(s_dk_res[r0 + r_loc, k_i], T.float32)
                        dkgb_raw_v = T.cast(s_db_res[r0 + r_loc, k_i], T.float32)

                        dq_final = f_dq2[r_loc, k_i] + dq_raw_v * (gk_exp * scale)
                        dk_comb = f_dk2[r_loc, k_i] + dkgb_raw_v * gk_exp
                        db_out_f = dk_comb * k_f
                        if _FUSE_BW_SIGMOID:
                            db_out_f = db_out_f * b_f * (1.0 - b_f * inv_b_scale)
                        dk_l = dk_comb * b_f
                        dk_inter = T.if_then_else(valid_r, dk_raw_v * T.exp2(s_g[last_loc, k_i] - g_val), 0.0)
                        dkt_v = f_dkt[r_loc, k_i]
                        dk_final = dk_l + dk_inter + dkt_v
                        dg2_v = q_f * dq_final + (dk_l - dkt_v - dk_inter) * k_f
                        s_dg_buf[r_loc, k_i] = T.if_then_else(valid_r, dg2_v, 0.0)

                        if _IS_EVEN_T or valid_r:
                            dq2[i_b, t_s + r0 + r_loc, i_h, k_i] = T.cast(dq_final, _dtype)
                            db2[i_b, t_s + r0 + r_loc, i_h, k_i] = T.cast(db_out_f, _dtype)
                            dk2[i_b, t_s + r0 + r_loc, i_h, k_i] = T.cast(dk_final, _dtype)

                    # (5) One-shot 32-row 4xK parallel reverse cumsum + dg_out + register dA/dbias!
                    T.sync_threads()
                    for gg, k_i in T.Parallel(4, _K):
                        f_part4[gg, k_i] = 0.0
                    for step_r in T.serial(8):
                        for gg, k_i in T.Parallel(4, _K):
                            rl = gg * 8 + (7 - step_r)
                            c_loc = f_part4[gg, k_i] + s_dg_buf[rl, k_i]
                            f_part4[gg, k_i] = c_loc
                            s_dg_buf[rl, k_i] = c_loc
                    for gg, k_i in T.Parallel(4, _K):
                        s_part[gg, k_i] = f_part4[gg, k_i]
                    T.sync_threads()

                    for step_r in T.serial(8):
                        for gg, k_i in T.Parallel(4, _K):
                            rl = gg * 8 + step_r
                            valid_r = True if _IS_EVEN_T else ((t_s + r0 + rl) < T_d)
                            carry_off = (
                                s_carry[k_i]
                                + T.if_then_else(gg < 3, s_part[3, k_i], 0.0)
                                + T.if_then_else(gg < 2, s_part[2, k_i], 0.0)
                                + T.if_then_else(gg < 1, s_part[1, k_i], 0.0)
                            )
                            dyg = s_dg_buf[rl, k_i] + carry_off
                            gorg_raw = T.cast(g_org[i_b, t_s + r0 + rl, i_h, k_i], T.float32) if (_IS_EVEN_T or valid_r) else 0.0
                            gorg = gorg_raw + s_bias[k_i]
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
                            f_da_reg[gg, k_i] = f_da_reg[gg, k_i] + da_term
                            if _HAS_BIAS:
                                f_dbias_reg[gg, k_i] = f_dbias_reg[gg, k_i] + dg_o
                            if _IS_EVEN_T or valid_r:
                                dg_out[i_b, t_s + r0 + rl, i_h, k_i] = T.cast(dg_o, _dtype)
                    T.sync_threads()
                    for tid in T.Parallel(_threads):
                        if tid < _K:
                            s_carry[tid] = s_carry[tid] + s_part[0, tid] + s_part[1, tid] + s_part[2, tid] + s_part[3, tid]

                # ================================================================
                # Step 2C: Emit dbias_partial & parallel tree-reduce dA_partial ONCE!
                # ================================================================
                T.sync_threads()
                if _HAS_BIAS:
                    for gg, k_i in T.Parallel(4, _K):
                        s_part[gg, k_i] = f_dbias_reg[gg, k_i]
                    T.sync_threads()
                    for tid in T.Parallel(_threads):
                        if tid < _K:
                            dbias_partial[i_b, i_t, i_h * _K + tid] = (
                                s_part[0, tid] + s_part[1, tid] + s_part[2, tid] + s_part[3, tid]
                            )
                    T.sync_threads()

                for gg, k_i in T.Parallel(4, _K):
                    s_part[gg, k_i] = f_da_reg[gg, k_i]
                T.sync_threads()
                for tid in T.Parallel(_threads):
                    if tid < _K:
                        s_carry[tid] = s_part[0, tid] + s_part[1, tid] + s_part[2, tid] + s_part[3, tid]
                T.sync_threads()
                _K_GROUPS = _K // 8
                for tid in T.Parallel(_threads):
                    if tid < _K_GROUPS:
                        base_g = tid * 8
                        s_part[0, tid] = (
                            s_carry[base_g + 0] + s_carry[base_g + 1]
                            + s_carry[base_g + 2] + s_carry[base_g + 3]
                            + s_carry[base_g + 4] + s_carry[base_g + 5]
                            + s_carry[base_g + 6] + s_carry[base_g + 7]
                        )
                T.sync_threads()
                for tid in T.Parallel(_threads):
                    if tid == 0:
                        if _K == 64:
                            dA_partial[i_b, i_t, i_h] = (
                                s_part[0, 0] + s_part[0, 1] + s_part[0, 2] + s_part[0, 3]
                                + s_part[0, 4] + s_part[0, 5] + s_part[0, 6] + s_part[0, 7]
                            )
                        else:
                            dA_partial[i_b, i_t, i_h] = (
                                s_part[0, 0] + s_part[0, 1] + s_part[0, 2] + s_part[0, 3]
                            )

        if _HAS_BIAS:
            @T.prim_func
            def chunk_gdn2_bwd_kernel_wy_kv_dA_intra_gate_tl(
                q: T.Tensor(k_s, _dtype),
                k: T.Tensor(k_s, _dtype),
                v: T.Tensor(v_s, _dtype),
                b: T.Tensor(k_s, _dtype),
                w_gate: T.Tensor(v_s, _dtype),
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
                    q, k, v, b, w_gate, g_org, Akk, h, do, dh, dv,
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
                b: T.Tensor(k_s, _dtype),
                w_gate: T.Tensor(v_s, _dtype),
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
                    q, k, v, b, w_gate, g_org, Akk, h, do, dh, dv,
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
    fuse_w_sigmoid: Optional[bool] = None,
):
    """Return compiled Wave 26-v4 SMEM-resident Macro-GEMM WY+Intra TileLang kernel."""
    bv, num_warps = resolve_tilelang_wy_intra_bv_warps(K, V)
    _fw = bool(fuse_bw_sigmoid if fuse_w_sigmoid is None else fuse_w_sigmoid)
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
        fuse_w_sigmoid=_fw,
    )


def inspect_tilelang_wy_intra_kernel_resources(k_obj: Any) -> Dict[str, Any]:
    """Fail-closed inspection of compiled Wave 22/26 fused kernel REG / SHARED / LOCAL usage."""
    target_sym = "chunk_gdn2_bwd_kernel_wy_kv_dA_intra_gate_tl"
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
                candidates.append(s)
            elif os.path.isdir(s):
                for ext in (".cubin", ".so"):
                    for p in sorted(Path(s).glob(f"*{ext}")):
                        candidates.append(str(p))
            return
        if isinstance(obj, (list, tuple, set)):
            for item in obj:
                _collect(item, depth + 1)
            return
        attrs = getattr(obj, "attrs", None)
        if attrs is not None:
            try:
                if "dyn_shared_memory_buf" in attrs:
                    dyn_smem_attr = max(dyn_smem_attr, int(attrs["dyn_shared_memory_buf"]))
            except Exception:
                pass
        for attr in (
            "libpath", "lib_path", "cubin_path", "so_path", "cache_path", "kernel_path",
            "adapter", "lib_generator", "artifact", "kernel", "mod", "prim_func", "library",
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
                if isinstance(v, (str, Path, list, tuple)):
                    _collect(v, depth + 1)
                elif depth < 4 and hasattr(v, "__dict__"):
                    _collect(v, depth + 1)

    _collect(k_obj, 0)

    lib_path: Optional[str] = candidates[0] if candidates else None
    if lib_path is None:
        want_src = ""
        get_src_fn = getattr(k_obj, "get_kernel_source", None)
        if callable(get_src_fn):
            try:
                want_src = str(get_src_fn()).strip()
            except Exception:
                want_src = ""
        cache_roots = []
        env_dir = os.environ.get("TILELANG_CACHE_DIR", "").strip()
        if env_dir:
            cache_roots.append(Path(env_dir))
        cache_roots.append(Path.home() / ".tilelang" / "cache")
        exact_matched: list[tuple[float, str]] = []
        matched: list[tuple[float, str]] = []
        for root in cache_roots:
            if not root.is_dir():
                continue
            for p in root.rglob("*"):
                if p.is_file() and p.suffix in (".so", ".cubin"):
                    try:
                        blob = p.read_bytes()
                        if target_sym.encode("ascii") in blob:
                            mt = p.stat().st_mtime
                            matched.append((mt, str(p)))
                            if want_src:
                                for cu_p in p.parent.glob("*.cu"):
                                    if cu_p.read_text(encoding="utf-8", errors="ignore").strip() == want_src:
                                        exact_matched.append((mt, str(p)))
                                        break
                    except Exception:
                        pass
        if exact_matched:
            exact_matched.sort(reverse=True)
            lib_path = exact_matched[0][1]
        elif matched:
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
    b: torch.Tensor,
    w_gate: torch.Tensor,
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
    fuse_w_sigmoid: Optional[bool] = None,
    v_new: Optional[torch.Tensor] = None,
    u_wy: Optional[torch.Tensor] = None,
    w_wy: Optional[torch.Tensor] = None,
) -> None:
    """Launch SMEM-resident Macro-GEMM ``chunk_gdn2_bwd_kernel_wy_kv_dA_intra_gate_tl``."""
    del v_new, u_wy, w_wy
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
        fuse_w_sigmoid=(bool(fuse_bw_sigmoid) if fuse_w_sigmoid is None else bool(fuse_w_sigmoid)),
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
            q, k, v, b, w_gate, g_org, Akk, h_3d, do, dh_3d, dv,
            alog_1d, bias_1d, dv2, dw, dq2, dk2, db2, dg_out, dA_3d, dbias_3d,
            float(scale), lb_val, gate_shift, b_scale_f, inv_b_scale_f,
        )
    else:
        kernel(
            q, k, v, b, w_gate, g_org, Akk, h_3d, do, dh_3d, dv,
            alog_1d, dv2, dw, dq2, dk2, db2, dg_out, dA_3d,
            float(scale), lb_val, gate_shift, b_scale_f, inv_b_scale_f,
        )
