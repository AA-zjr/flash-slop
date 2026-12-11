# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

# Intra-chunk Triton kernels for GDN-2.
#
# Three kernels live here:
#   * chunk_gdn2_fwd_kernel_intra_sub_chunk   - sub-chunk diagonal builder used
#     by the safe-gate path (alternative to the token-parallel diagonal kernel).
#   * chunk_gdn2_fwd_kernel_inter_solve_fused - off-diagonal Akk blocks + the
#     blocked WY triangular solve, fused. Reads diagonal blocks from Akkd, emits
#     the full lower-triangular inverse to Akk.
#   * chunk_gdn2_bwd_kernel_intra             - backward over the within-chunk
#     score matrices, producing dq, dk, db, dg contributions.
#
# Compared with KDA, the GDN-2 variant takes a channel-wise erase gate ``b`` on
# the K axis instead of a per-head scalar ``beta``; the b tensor is folded into
# the relevant tiles directly rather than applied as a row-scalar multiply.

import os

import torch
import triton
import triton.language as tl

from fla.backends import dispatch
from fla.ops.gdn2.chunk_intra_token_parallel import chunk_gdn2_fwd_intra_token_parallel
from fla.ops.gdn2.fwd_intra_wy_tilelang import (
    can_use_tilelang_fwd_intra_wy,
    run_tilelang_fwd_intra_wy_into,
    validate_tilelang_fwd_intra_wy_env,
)
from fla.ops.gdn2.wy_fast import recompute_w_u_fwd_gdn2
from fla.ops.utils import prepare_chunk_indices
from fla.ops.utils.cache import fla_cache_autotune
from fla.ops.utils.constant import RCP_LN2
from fla.ops.utils.op import exp, exp2, gather, unflatten_program_id
from fla.ops.utils.softplus import softplus
from fla.utils import IS_GATHER_SUPPORTED, IS_NPU, IS_NVIDIA_HOPPER, IS_TF32_SUPPORTED, TRITON_ABOVE_3_6_0, autotune_cache_kwargs, check_shared_mem

_GDN2_INTRA_STATS: dict[str, int] = {
    "fwd_intra_fused_hits": 0,
    "fwd_intra_wy_fused_hits": 0,
    "fwd_intra_persistent_g_hits": 0,
    "fwd_intra_persistent_g_skip_akk_hits": 0,
    "fwd_intra_cand4b_hits": 0,
    "fwd_intra_persistent_g_fallbacks": 0,
    "fwd_intra_unfused_hits": 0,
    "fwd_bf16_dot_hits": 0,
    "fwd_bw_sigmoid_fused_hits": 0,
    "bwd_intra_gate_fused_hits": 0,
    "bwd_intra_gate_dqkg_hits": 0,
    "bwd_intra_persistent_g_hits": 0,
    "bwd_intra_persistent_g_fallbacks": 0,
    "bwd_intra_unfused_hits": 0,
    "bwd_bf16_dot_hits": 0,
    "bwd_bw_sigmoid_fused_hits": 0,
    "fwd_intra_pers_bk64_hits": 0,
    "bwd_intra_pers_bk64_hits": 0,
    "bwd_fused_da_dbias_reduce_hits": 0,
    "fwd_intra_wy_tilelang_hits": 0,
    "fwd_intra_wy_tilelang_fallbacks": 0,
}


def _use_persistent_bk64(device: torch.device) -> bool:
    raw = os.environ.get("GDN2_PERSISTENT_BK64", "1").strip().lower()
    if raw not in ("0", "1"):
        raise RuntimeError(f"GDN2_PERSISTENT_BK64 must be 0|1, got {raw!r}")
    if raw != "1" or device.type != "cuda":
        return False
    return bool(IS_NVIDIA_HOPPER or check_shared_mem('ada'))


@triton.jit
def _gdn2_reduce_da_dbias_kernel(
    dA_partial_ptr,
    dbias_partial_ptr,
    dA_out_ptr,
    dbias_out_ptr,
    M_da,
    M_db,
    H: tl.constexpr,
    HK: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid < H:
        h = pid
        acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
        for m0 in range(0, M_da, BLOCK_M):
            offs = m0 + tl.arange(0, BLOCK_M)
            mask = offs < M_da
            vals = tl.load(dA_partial_ptr + offs.to(tl.int64) * H + h, mask=mask, other=0.0).to(tl.float32)
            acc += vals
        tl.store(dA_out_ptr + h, tl.sum(acc, axis=0).to(dA_out_ptr.dtype.element_ty))
    elif HAS_BIAS:
        c_blk = pid - H
        c_offs = c_blk * BLOCK_C + tl.arange(0, BLOCK_C)
        c_mask = c_offs < HK
        acc_c = tl.zeros((BLOCK_C,), dtype=tl.float32)
        for m0 in range(0, M_db, 1):
            row_ptr = dbias_partial_ptr + tl.full((), m0, tl.int64) * HK + c_offs
            acc_c += tl.load(row_ptr, mask=c_mask, other=0.0).to(tl.float32)
        tl.store(dbias_out_ptr + c_offs, acc_c.to(dbias_out_ptr.dtype.element_ty), mask=c_mask)


def _reduce_da_dbias(
    dA_partial: torch.Tensor,
    dbias_partial: torch.Tensor | None,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    H = int(dA_partial.shape[-1])
    M_da = int(dA_partial.numel() // max(1, H))
    has_bias = dt_bias is not None and dbias_partial is not None
    if dA_partial.is_cuda:
        dA_flat = torch.empty((H,), device=A_log.device, dtype=A_log.dtype)
        if has_bias:
            assert dbias_partial is not None and dt_bias is not None
            M_db = int(dbias_partial.shape[0])
            HK = int(dbias_partial.shape[1])
            dbias_flat = torch.empty((HK,), device=dt_bias.device, dtype=dt_bias.dtype)
            block_c = 64
            grid = (H + triton.cdiv(HK, block_c),)
            _gdn2_reduce_da_dbias_kernel[grid](
                dA_partial,
                dbias_partial,
                dA_flat,
                dbias_flat,
                M_da,
                M_db,
                H=H,
                HK=HK,
                HAS_BIAS=True,
                BLOCK_M=128,
                BLOCK_C=block_c,
                num_warps=4,
            )
            dt_bias_grad = dbias_flat.view_as(dt_bias)
        else:
            _gdn2_reduce_da_dbias_kernel[(H,)](
                dA_partial,
                dA_partial,
                dA_flat,
                dA_flat,
                M_da,
                0,
                H=H,
                HK=1,
                HAS_BIAS=False,
                BLOCK_M=128,
                BLOCK_C=64,
                num_warps=4,
            )
            dt_bias_grad = None
        _GDN2_INTRA_STATS["bwd_fused_da_dbias_reduce_hits"] += 1
        return dA_flat.view_as(A_log), dt_bias_grad
    dA_log = dA_partial.sum(dim=(0, 1, 2)).view_as(A_log).type_as(A_log)
    dt_bias_grad = (
        dbias_partial.sum(dim=0, dtype=torch.float32).to(dt_bias)
        if has_bias
        else None
    )
    return dA_log, dt_bias_grad

_WAVE17_SCRATCH_CACHE: dict[tuple[int, int, int], tuple[torch.Tensor, torch.Tensor | None]] = {}


def _get_wave17_persistent_scratch(
    device: torch.device,
    num_ctas: int,
    BT: int,
    dim: int,
    *,
    need_akk: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Return cached CTA-private L1 scratchpads for Wave 17 persistent GDN-2 kernels."""
    n_elems_g = int(num_ctas) * int(BT) * int(dim)
    if torch.cuda.is_current_stream_capturing():
        g_scratch = torch.empty((num_ctas, BT, dim), device=device, dtype=torch.float32)
        akk_scratch = torch.empty((num_ctas, BT, BT), device=device, dtype=torch.bfloat16) if need_akk else None
        return g_scratch, akk_scratch

    dev_idx = 0 if device.index is None else int(device.index)
    # Allocate one flat max-width buffer per (device, num_ctas, BT) so fwd (dim=64) and bwd (dim=32) share 6.66 MiB.
    key = (dev_idx, int(num_ctas), int(BT))
    cached = _WAVE17_SCRATCH_CACHE.get(key)
    if cached is None or cached[0].numel() < n_elems_g or (need_akk and cached[1] is None):
        alloc_elems_g = max(n_elems_g, int(num_ctas) * int(BT) * 64)
        g_flat = cached[0] if (cached is not None and cached[0].numel() >= alloc_elems_g) else torch.empty(
            (alloc_elems_g,), device=device, dtype=torch.float32
        )
        akk_buf = cached[1] if (cached is not None and cached[1] is not None) else (
            torch.empty((num_ctas, BT, BT), device=device, dtype=torch.bfloat16) if need_akk else None
        )
        cached = (g_flat, akk_buf)
        _WAVE17_SCRATCH_CACHE[key] = cached
    g_scratch = cached[0][:n_elems_g].view(num_ctas, BT, dim)
    return g_scratch, cached[1]


def get_gdn2_intra_stats(reset: bool = False) -> dict[str, int]:
    stats = dict(_GDN2_INTRA_STATS)
    if reset:
        for k in _GDN2_INTRA_STATS:
            _GDN2_INTRA_STATS[k] = 0
    return stats

if IS_TF32_SUPPORTED:
    SOLVE_TRIL_DOT_PRECISION = tl.constexpr('tf32')
else:
    SOLVE_TRIL_DOT_PRECISION = tl.constexpr('ieee')
# TF32 rounding makes safe-gate gradient error grow with context length; bf16x3/tf32x3 eliminates drift at Tensor-Core speed.
def _resolve_safe_gate_prec(env_key: str, default_prec: str) -> tl.constexpr:
    val = os.environ.get(env_key, "auto").strip().lower()
    if val in ("bf16x3", "tf32x3", "ieee"):
        return tl.constexpr(val)
    if val != "auto":
        raise RuntimeError(f"{env_key} must be auto|bf16x3|tf32x3|ieee, got {val!r}")
    return tl.constexpr(default_prec)


_SAFE_GATE_PREC_ENV = os.environ.get("GDN2_SAFE_GATE_PRECISION", "auto").strip().lower()
if _SAFE_GATE_PREC_ENV in ("bf16x3", "tf32x3", "ieee"):
    _FWD_DEFAULT_PREC = _SAFE_GATE_PREC_ENV
    _BWD_DEFAULT_PREC = _SAFE_GATE_PREC_ENV
elif _SAFE_GATE_PREC_ENV == "auto":
    _FWD_DEFAULT_PREC = 'bf16x3' if (TRITON_ABOVE_3_6_0 and not IS_NPU) else 'ieee'
    _BWD_DEFAULT_PREC = (
        'bf16x3'
        if (TRITON_ABOVE_3_6_0 and not IS_NPU)
        else ('tf32x3' if (IS_TF32_SUPPORTED and not IS_NPU) else 'ieee')
    )
else:
    raise RuntimeError(
        f"GDN2_SAFE_GATE_PRECISION must be auto|bf16x3|tf32x3|ieee, got {_SAFE_GATE_PREC_ENV!r}"
    )

FWD_SAFE_GATE_DOT_PRECISION = _resolve_safe_gate_prec("GDN2_FWD_SAFE_GATE_PRECISION", _FWD_DEFAULT_PREC)
BWD_SAFE_GATE_DOT_PRECISION = _resolve_safe_gate_prec("GDN2_BWD_SAFE_GATE_PRECISION", _BWD_DEFAULT_PREC)
SAFE_GATE_DOT_PRECISION = FWD_SAFE_GATE_DOT_PRECISION


def _fwd_intra_wy_configs() -> list[triton.Config]:
    w_env = os.environ.get("GDN2_FWD_INTRA_WARPS", "auto").strip().lower()
    if w_env in ("4", "8"):
        warps = [int(w_env)]
    elif w_env == "auto":
        warps = [4] if (IS_NVIDIA_HOPPER or TRITON_ABOVE_3_6_0 or check_shared_mem('ada')) else [8]
    else:
        raise RuntimeError(f"GDN2_FWD_INTRA_WARPS must be auto|4|8, got {w_env!r}")
    s_env = os.environ.get("GDN2_FWD_INTRA_STAGES", "auto").strip().lower()
    if s_env in ("1", "2", "3", "4"):
        stages = [int(s_env)]
    elif s_env == "auto":
        if IS_NVIDIA_HOPPER:
            stages = [1, 2]
        elif TRITON_ABOVE_3_6_0:
            stages = [2]
        elif check_shared_mem('ada'):
            stages = [1]
        else:
            stages = [1]
    else:
        raise RuntimeError(f"GDN2_FWD_INTRA_STAGES must be auto|1|2|3|4, got {s_env!r}")
    if (
        w_env == "auto"
        and s_env == "auto"
        and check_shared_mem('ada')
        and not IS_NVIDIA_HOPPER
        and not TRITON_ABOVE_3_6_0
    ):
        return [triton.Config({}, num_warps=4, num_stages=1, maxnreg=255)]
    return [triton.Config({}, num_warps=w, num_stages=s) for w in warps for s in stages]


def _bwd_intra_gate_dqkg_configs() -> list[triton.Config]:
    w_env = os.environ.get("GDN2_BWD_INTRA_WARPS", "auto").strip().lower()
    s_env = os.environ.get("GDN2_BWD_INTRA_STAGES", "auto").strip().lower()
    if w_env != "auto" and w_env not in ("4", "8"):
        raise RuntimeError(f"GDN2_BWD_INTRA_WARPS must be auto|4|8, got {w_env!r}")
    if s_env != "auto" and s_env not in ("1", "2", "3"):
        raise RuntimeError(f"GDN2_BWD_INTRA_STAGES must be auto|1|2|3, got {s_env!r}")
    if w_env != "auto" or s_env != "auto":
        warps = [int(w_env)] if w_env != "auto" else [4]
        stages = [int(s_env)] if s_env != "auto" else [2]
        return [triton.Config({}, num_warps=w, num_stages=s) for w in warps for s in stages]
    if IS_NVIDIA_HOPPER:
        return [
            triton.Config({}, num_warps=num_warps, num_stages=num_stages)
            for num_warps in [4, 8]
            for num_stages in [2, 3]
            if not (num_warps == 4 and num_stages >= 3)
        ]
    return [triton.Config({}, num_warps=4, num_stages=2)]


@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@fla_cache_autotune(
    configs=[
        triton.Config({}, num_warps=num_warps, num_stages=num_stages)
        for num_warps in [2, 4, 8]
        for num_stages in ([2, 3, 4] if IS_NVIDIA_HOPPER else [2, 3])
    ],
    key=["BT", "BC"],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def chunk_gdn2_fwd_kernel_intra_sub_chunk(
    q,
    k,
    g,
    b,
    Aqk,
    Akk,
    scale,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BK: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_GATHER: tl.constexpr,
    GATE_SHIFT: tl.constexpr,
):
    i_t, i_i, i_bh = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64), tl.program_id(2).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H

    if IS_VARLEN:
        i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        bos, eos = i_b * T, i_b * T + T

    i_ti = i_t * BT + i_i * BC
    if i_ti >= T:
        return

    o_c = i_ti + tl.arange(0, BC)
    m_c = o_c < T

    q = q + (bos * H + i_h) * K
    k = k + (bos * H + i_h) * K
    g = g + (bos * H + i_h) * K
    b = b + (bos * H + i_h) * K
    Aqk = Aqk + (bos * H + i_h) * BT
    Akk = Akk + (bos * H + i_h) * BC

    o_k = tl.arange(0, BK)
    m_kc = m_c[:, None] & (o_k[None, :] < K)
    p_q = q + o_c[:, None] * (H * K) + o_k[None, :]
    p_k = k + o_c[:, None] * (H * K) + o_k[None, :]
    p_g = g + o_c[:, None] * (H * K) + o_k[None, :]
    p_b = b + o_c[:, None] * (H * K) + o_k[None, :]

    b_q = tl.load(p_q, mask=m_kc, other=0.0)
    b_k = tl.load(p_k, mask=m_kc, other=0.0)
    b_g = tl.load(p_g, mask=m_kc, other=0.0)
    b_b = tl.load(p_b, mask=m_kc, other=0.0)

    # the first-row anchor and fixed shift cannot depend on future gates or the sequence length
    if USE_GATHER:
        b_gn = gather(b_g, tl.zeros([1, BK], dtype=tl.int16), axis=0)
    else:
        p_gn = g + i_ti * H * K + tl.arange(0, BK)
        b_gn = tl.load(p_gn, mask=tl.arange(0, BK) < K, other=0.0)
        b_gn = b_gn[None, :]
    b_gn = b_gn - 0.5 * (BC - 1) * GATE_SHIFT

    b_gm = (b_g - b_gn).to(tl.float32)
    b_gq = tl.where(m_c[:, None], exp2(b_gm), 0.)
    b_gk = tl.where(m_c[:, None], exp2(-b_gm), 0.)

    b_kgt = tl.trans(b_k * b_gk)

    b_bk = (b_b.to(tl.float32) * b_k.to(tl.float32)).to(b_k.dtype)

    b_Aqk = tl.dot(b_q * b_gq, b_kgt) * scale
    b_Akk = tl.dot(b_bk * b_gq, b_kgt)

    o_i = tl.arange(0, BC)
    m_Aqk = o_i[:, None] >= o_i[None, :]
    m_Akk = o_i[:, None] > o_i[None, :]
    m_I = o_i[:, None] == o_i[None, :]

    b_Aqk = tl.where(m_Aqk, b_Aqk, 0.0)
    b_Akk = tl.where(m_Akk, b_Akk, 0.0)

    m_Aqk = m_c[:, None] & ((i_i * BC + o_i)[None, :] < BT)
    m_Akk = m_c[:, None] & (o_i[None, :] < BC)
    p_Aqk = Aqk + o_c[:, None] * (H * BT) + (i_i * BC + o_i)[None, :]
    p_Akk = Akk + o_c[:, None] * (H * BC) + o_i[None, :]
    tl.store(p_Aqk, b_Aqk.to(Aqk.dtype.element_ty), mask=m_Aqk)
    tl.store(p_Akk, b_Akk.to(Akk.dtype.element_ty), mask=m_Akk)

    tl.debug_barrier()

    b_Ai = -b_Akk
    for i in range(2, min(BC, T - i_ti)):
        b_a = -tl.load(Akk + (i_ti + i) * H * BC + o_i)
        b_a = tl.where(o_i < i, b_a, 0.)
        b_a += tl.sum(b_a[:, None] * b_Ai, 0)
        b_Ai = tl.where((o_i == i)[:, None], b_a, b_Ai)
    b_Ai += m_I
    tl.store(p_Akk, b_Ai.to(Akk.dtype.element_ty), mask=m_Akk)


@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@fla_cache_autotune(
    configs=[
        triton.Config({'BK': BK}, num_warps=num_warps, num_stages=2)
        for BK in ([16, 32, 64] if IS_NVIDIA_HOPPER else [16])
        for num_warps in ([2, 4, 8] if IS_NVIDIA_HOPPER else [4, 8])
        if not (BK >= 32 and num_warps < 4)
        and not (BK == 64 and num_warps < 8)
    ],
    key=["H", "K", "BC"],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def chunk_gdn2_fwd_kernel_inter_solve_fused(
    q,
    k,
    g,
    b,
    Aqk,
    Akkd,
    Akk,
    scale,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BK: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_SAFE_GATE: tl.constexpr,
):
    i_t, i_bh = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H

    if IS_VARLEN:
        i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        bos, eos = i_b * T, i_b * T + T

    if i_t * BT >= T:
        return

    i_tc0 = i_t * BT
    i_tc1 = i_t * BT + BC
    i_tc2 = i_t * BT + 2 * BC
    i_tc3 = i_t * BT + 3 * BC

    q += (bos * H + i_h) * K
    k += (bos * H + i_h) * K
    g += (bos * H + i_h) * K
    b += (bos * H + i_h) * K
    Aqk += (bos * H + i_h) * BT
    Akk += (bos * H + i_h) * BT
    Akkd += (bos * H + i_h) * BC

    o_i = tl.arange(0, BC)
    m_tc0 = (i_tc0 + o_i) < T
    m_tc1 = (i_tc1 + o_i) < T
    m_tc2 = (i_tc2 + o_i) < T
    m_tc3 = (i_tc3 + o_i) < T

    b_Aqk10 = tl.zeros([BC, BC], dtype=tl.float32)
    b_Akk10 = tl.zeros([BC, BC], dtype=tl.float32)

    b_Aqk20 = tl.zeros([BC, BC], dtype=tl.float32)
    b_Akk20 = tl.zeros([BC, BC], dtype=tl.float32)
    b_Aqk21 = tl.zeros([BC, BC], dtype=tl.float32)
    b_Akk21 = tl.zeros([BC, BC], dtype=tl.float32)

    b_Aqk30 = tl.zeros([BC, BC], dtype=tl.float32)
    b_Akk30 = tl.zeros([BC, BC], dtype=tl.float32)
    b_Aqk31 = tl.zeros([BC, BC], dtype=tl.float32)
    b_Akk31 = tl.zeros([BC, BC], dtype=tl.float32)
    b_Aqk32 = tl.zeros([BC, BC], dtype=tl.float32)
    b_Akk32 = tl.zeros([BC, BC], dtype=tl.float32)

    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = o_k < K

        p_k0 = k + (i_tc0 + o_i)[:, None] * (H * K) + o_k[None, :]
        p_g0 = g + (i_tc0 + o_i)[:, None] * (H * K) + o_k[None, :]
        b_k0 = tl.load(p_k0, mask=m_tc0[:, None] & m_k[None, :], other=0.0).to(tl.float32)
        b_g0 = tl.load(p_g0, mask=m_tc0[:, None] & m_k[None, :], other=0.0).to(tl.float32)

        if i_tc1 < T:
            p_q1 = q + (i_tc1 + o_i)[:, None] * (H * K) + o_k[None, :]
            p_k1 = k + (i_tc1 + o_i)[:, None] * (H * K) + o_k[None, :]
            p_g1 = g + (i_tc1 + o_i)[:, None] * (H * K) + o_k[None, :]
            p_b1 = b + (i_tc1 + o_i)[:, None] * (H * K) + o_k[None, :]
            b_q1 = tl.load(p_q1, mask=m_tc1[:, None] & m_k[None, :], other=0.0).to(tl.float32)
            b_k1 = tl.load(p_k1, mask=m_tc1[:, None] & m_k[None, :], other=0.0).to(tl.float32)
            b_g1 = tl.load(p_g1, mask=m_tc1[:, None] & m_k[None, :], other=0.0).to(tl.float32)
            b_b1 = tl.load(p_b1, mask=m_tc1[:, None] & m_k[None, :], other=0.0).to(tl.float32)
            b_gn1 = tl.load(g + i_tc1 * H * K + o_k, mask=m_k, other=0).to(tl.float32)
            b_gqn = tl.where(m_tc1[:, None], exp2(b_g1 - b_gn1[None, :]), 0)
            b_kgt = tl.trans(b_k0 * exp2(b_gn1[None, :] - b_g0))
            b_bk1 = b_b1 * b_k1
            b_Aqk10 = tl.dot(b_q1 * b_gqn, b_kgt, b_Aqk10)
            b_Akk10 = tl.dot(b_bk1 * b_gqn, b_kgt, b_Akk10)

            if i_tc2 < T:
                p_q2 = q + (i_tc2 + o_i)[:, None] * (H * K) + o_k[None, :]
                p_k2 = k + (i_tc2 + o_i)[:, None] * (H * K) + o_k[None, :]
                p_g2 = g + (i_tc2 + o_i)[:, None] * (H * K) + o_k[None, :]
                p_b2 = b + (i_tc2 + o_i)[:, None] * (H * K) + o_k[None, :]
                b_q2 = tl.load(p_q2, mask=m_tc2[:, None] & m_k[None, :], other=0.0).to(tl.float32)
                b_k2 = tl.load(p_k2, mask=m_tc2[:, None] & m_k[None, :], other=0.0).to(tl.float32)
                b_g2 = tl.load(p_g2, mask=m_tc2[:, None] & m_k[None, :], other=0.0).to(tl.float32)
                b_b2 = tl.load(p_b2, mask=m_tc2[:, None] & m_k[None, :], other=0.0).to(tl.float32)
                b_gn2 = tl.load(g + i_tc2 * H * K + o_k, mask=m_k, other=0).to(tl.float32)
                b_gqn2 = tl.where(m_tc2[:, None], exp2(b_g2 - b_gn2[None, :]), 0)
                b_qg2 = b_q2 * b_gqn2
                b_bkg2 = (b_b2 * b_k2) * b_gqn2
                b_kgt = tl.trans(b_k0 * exp2(b_gn2[None, :] - b_g0))
                b_Aqk20 = tl.dot(b_qg2, b_kgt, b_Aqk20)
                b_Akk20 = tl.dot(b_bkg2, b_kgt, b_Akk20)
                b_kgt = tl.trans(b_k1 * exp2(b_gn2[None, :] - b_g1))
                b_Aqk21 = tl.dot(b_qg2, b_kgt, b_Aqk21)
                b_Akk21 = tl.dot(b_bkg2, b_kgt, b_Akk21)

                if i_tc3 < T:
                    p_q3 = q + (i_tc3 + o_i)[:, None] * (H * K) + o_k[None, :]
                    p_k3 = k + (i_tc3 + o_i)[:, None] * (H * K) + o_k[None, :]
                    p_g3 = g + (i_tc3 + o_i)[:, None] * (H * K) + o_k[None, :]
                    p_b3 = b + (i_tc3 + o_i)[:, None] * (H * K) + o_k[None, :]
                    b_q3 = tl.load(p_q3, mask=m_tc3[:, None] & m_k[None, :], other=0.0).to(tl.float32)
                    b_k3 = tl.load(p_k3, mask=m_tc3[:, None] & m_k[None, :], other=0.0).to(tl.float32)
                    b_g3 = tl.load(p_g3, mask=m_tc3[:, None] & m_k[None, :], other=0.0).to(tl.float32)
                    b_b3 = tl.load(p_b3, mask=m_tc3[:, None] & m_k[None, :], other=0.0).to(tl.float32)
                    b_gn3 = tl.load(g + i_tc3 * H * K + o_k, mask=m_k, other=0).to(tl.float32)
                    b_gqn3 = tl.where(m_tc3[:, None], exp2(b_g3 - b_gn3[None, :]), 0)
                    b_qg3 = b_q3 * b_gqn3
                    b_bkg3 = (b_b3 * b_k3) * b_gqn3
                    b_kgt = tl.trans(b_k0 * exp2(b_gn3[None, :] - b_g0))
                    b_Aqk30 = tl.dot(b_qg3, b_kgt, b_Aqk30)
                    b_Akk30 = tl.dot(b_bkg3, b_kgt, b_Akk30)
                    b_kgt = tl.trans(b_k1 * exp2(b_gn3[None, :] - b_g1))
                    b_Aqk31 = tl.dot(b_qg3, b_kgt, b_Aqk31)
                    b_Akk31 = tl.dot(b_bkg3, b_kgt, b_Akk31)
                    b_kgt = tl.trans(b_k2 * exp2(b_gn3[None, :] - b_g2))
                    b_Aqk32 = tl.dot(b_qg3, b_kgt, b_Aqk32)
                    b_Akk32 = tl.dot(b_bkg3, b_kgt, b_Akk32)

    if i_tc1 < T:
        p_Aqk10 = Aqk + (i_tc1 + o_i)[:, None] * (H * BT) + o_i[None, :]
        tl.store(p_Aqk10, (b_Aqk10 * scale).to(Aqk.dtype.element_ty), mask=m_tc1[:, None] & (o_i[None, :] < BT))
    if i_tc2 < T:
        p_Aqk20 = Aqk + (i_tc2 + o_i)[:, None] * (H * BT) + o_i[None, :]
        p_Aqk21 = Aqk + (i_tc2 + o_i)[:, None] * (H * BT) + (BC + o_i)[None, :]
        tl.store(p_Aqk20, (b_Aqk20 * scale).to(Aqk.dtype.element_ty), mask=m_tc2[:, None] & (o_i[None, :] < BT))
        tl.store(p_Aqk21, (b_Aqk21 * scale).to(Aqk.dtype.element_ty), mask=m_tc2[:, None] & ((BC + o_i)[None, :] < BT))
    if i_tc3 < T:
        p_Aqk30 = Aqk + (i_tc3 + o_i)[:, None] * (H * BT) + o_i[None, :]
        p_Aqk31 = Aqk + (i_tc3 + o_i)[:, None] * (H * BT) + (BC + o_i)[None, :]
        p_Aqk32 = Aqk + (i_tc3 + o_i)[:, None] * (H * BT) + (2 * BC + o_i)[None, :]
        tl.store(p_Aqk30, (b_Aqk30 * scale).to(Aqk.dtype.element_ty), mask=m_tc3[:, None] & (o_i[None, :] < BT))
        tl.store(p_Aqk31, (b_Aqk31 * scale).to(Aqk.dtype.element_ty), mask=m_tc3[:, None] & ((BC + o_i)[None, :] < BT))
        tl.store(p_Aqk32, (b_Aqk32 * scale).to(Aqk.dtype.element_ty), mask=m_tc3[:, None] & ((2 * BC + o_i)[None, :] < BT))

    p_Akk00 = Akkd + (i_tc0 + o_i)[:, None] * (H * BC) + o_i[None, :]
    p_Akk11 = Akkd + (i_tc1 + o_i)[:, None] * (H * BC) + o_i[None, :]
    p_Akk22 = Akkd + (i_tc2 + o_i)[:, None] * (H * BC) + o_i[None, :]
    p_Akk33 = Akkd + (i_tc3 + o_i)[:, None] * (H * BC) + o_i[None, :]
    b_Ai00 = tl.load(p_Akk00, mask=m_tc0[:, None] & (o_i[None, :] < BC), other=0.0).to(tl.float32)
    b_Ai11 = tl.load(p_Akk11, mask=m_tc1[:, None] & (o_i[None, :] < BC), other=0.0).to(tl.float32)
    b_Ai22 = tl.load(p_Akk22, mask=m_tc2[:, None] & (o_i[None, :] < BC), other=0.0).to(tl.float32)
    b_Ai33 = tl.load(p_Akk33, mask=m_tc3[:, None] & (o_i[None, :] < BC), other=0.0).to(tl.float32)

    if not USE_SAFE_GATE:
        m_A = o_i[:, None] > o_i[None, :]
        m_I = o_i[:, None] == o_i[None, :]

        b_Ai00 = -tl.where(m_A, b_Ai00, 0)
        b_Ai11 = -tl.where(m_A, b_Ai11, 0)
        b_Ai22 = -tl.where(m_A, b_Ai22, 0)
        b_Ai33 = -tl.where(m_A, b_Ai33, 0)

        for i in range(2, min(BC, T - i_tc0)):
            b_a00 = -tl.load(Akkd + (i_tc0 + i) * H * BC + o_i)
            b_a00 = tl.where(o_i < i, b_a00, 0.)
            b_a00 += tl.sum(b_a00[:, None] * b_Ai00, 0)
            b_Ai00 = tl.where((o_i == i)[:, None], b_a00, b_Ai00)
        for i in range(BC + 2, min(2 * BC, T - i_tc0)):
            b_a11 = -tl.load(Akkd + (i_tc0 + i) * H * BC + o_i)
            b_a11 = tl.where(o_i < i - BC, b_a11, 0.)
            b_a11 += tl.sum(b_a11[:, None] * b_Ai11, 0)
            b_Ai11 = tl.where((o_i == i - BC)[:, None], b_a11, b_Ai11)
        for i in range(2 * BC + 2, min(3 * BC, T - i_tc0)):
            b_a22 = -tl.load(Akkd + (i_tc0 + i) * H * BC + o_i)
            b_a22 = tl.where(o_i < i - 2 * BC, b_a22, 0.)
            b_a22 += tl.sum(b_a22[:, None] * b_Ai22, 0)
            b_Ai22 = tl.where((o_i == i - 2 * BC)[:, None], b_a22, b_Ai22)
        for i in range(3 * BC + 2, min(4 * BC, T - i_tc0)):
            b_a33 = -tl.load(Akkd + (i_tc0 + i) * H * BC + o_i)
            b_a33 = tl.where(o_i < i - 3 * BC, b_a33, 0.)
            b_a33 += tl.sum(b_a33[:, None] * b_Ai33, 0)
            b_Ai33 = tl.where((o_i == i - 3 * BC)[:, None], b_a33, b_Ai33)

        b_Ai00 += m_I
        b_Ai11 += m_I
        b_Ai22 += m_I
        b_Ai33 += m_I

    b_Ai10 = -tl.dot(
        tl.dot(b_Ai11, b_Akk10, input_precision=SOLVE_TRIL_DOT_PRECISION),
        b_Ai00,
        input_precision=SOLVE_TRIL_DOT_PRECISION,
    )
    b_Ai21 = -tl.dot(
        tl.dot(b_Ai22, b_Akk21, input_precision=SOLVE_TRIL_DOT_PRECISION),
        b_Ai11,
        input_precision=SOLVE_TRIL_DOT_PRECISION,
    )
    b_Ai32 = -tl.dot(
        tl.dot(b_Ai33, b_Akk32, input_precision=SOLVE_TRIL_DOT_PRECISION),
        b_Ai22,
        input_precision=SOLVE_TRIL_DOT_PRECISION,
    )

    b_Ai20 = -tl.dot(
        b_Ai22,
        tl.dot(b_Akk20, b_Ai00, input_precision=SOLVE_TRIL_DOT_PRECISION)
        + tl.dot(b_Akk21, b_Ai10, input_precision=SOLVE_TRIL_DOT_PRECISION),
        input_precision=SOLVE_TRIL_DOT_PRECISION,
    )
    b_Ai31 = -tl.dot(
        b_Ai33,
        tl.dot(b_Akk31, b_Ai11, input_precision=SOLVE_TRIL_DOT_PRECISION)
        + tl.dot(b_Akk32, b_Ai21, input_precision=SOLVE_TRIL_DOT_PRECISION),
        input_precision=SOLVE_TRIL_DOT_PRECISION,
    )
    b_Ai30 = -tl.dot(
        b_Ai33,
        tl.dot(b_Akk30, b_Ai00, input_precision=SOLVE_TRIL_DOT_PRECISION)
        + tl.dot(b_Akk31, b_Ai10, input_precision=SOLVE_TRIL_DOT_PRECISION)
        + tl.dot(b_Akk32, b_Ai20, input_precision=SOLVE_TRIL_DOT_PRECISION),
        input_precision=SOLVE_TRIL_DOT_PRECISION,
    )

    m_tril = o_i[:, None] >= o_i[None, :]
    b_Ai00 = tl.where(m_tril, b_Ai00, 0.0)
    b_Ai11 = tl.where(m_tril, b_Ai11, 0.0)
    b_Ai22 = tl.where(m_tril, b_Ai22, 0.0)
    b_Ai33 = tl.where(m_tril, b_Ai33, 0.0)
    b_zero = tl.zeros([BC, BC], dtype=Akk.dtype.element_ty)

    p_Akk00 = Akk + (i_tc0 + o_i)[:, None] * (H * BT) + o_i[None, :]
    p_Akk01 = Akk + (i_tc0 + o_i)[:, None] * (H * BT) + (BC + o_i)[None, :]
    p_Akk02 = Akk + (i_tc0 + o_i)[:, None] * (H * BT) + (2 * BC + o_i)[None, :]
    p_Akk03 = Akk + (i_tc0 + o_i)[:, None] * (H * BT) + (3 * BC + o_i)[None, :]
    p_Akk10 = Akk + (i_tc1 + o_i)[:, None] * (H * BT) + o_i[None, :]
    p_Akk11 = Akk + (i_tc1 + o_i)[:, None] * (H * BT) + (BC + o_i)[None, :]
    p_Akk12 = Akk + (i_tc1 + o_i)[:, None] * (H * BT) + (2 * BC + o_i)[None, :]
    p_Akk13 = Akk + (i_tc1 + o_i)[:, None] * (H * BT) + (3 * BC + o_i)[None, :]
    p_Akk20 = Akk + (i_tc2 + o_i)[:, None] * (H * BT) + o_i[None, :]
    p_Akk21 = Akk + (i_tc2 + o_i)[:, None] * (H * BT) + (BC + o_i)[None, :]
    p_Akk22 = Akk + (i_tc2 + o_i)[:, None] * (H * BT) + (2 * BC + o_i)[None, :]
    p_Akk23 = Akk + (i_tc2 + o_i)[:, None] * (H * BT) + (3 * BC + o_i)[None, :]
    p_Akk30 = Akk + (i_tc3 + o_i)[:, None] * (H * BT) + o_i[None, :]
    p_Akk31 = Akk + (i_tc3 + o_i)[:, None] * (H * BT) + (BC + o_i)[None, :]
    p_Akk32 = Akk + (i_tc3 + o_i)[:, None] * (H * BT) + (2 * BC + o_i)[None, :]
    p_Akk33 = Akk + (i_tc3 + o_i)[:, None] * (H * BT) + (3 * BC + o_i)[None, :]

    tl.store(p_Akk00, b_Ai00.to(Akk.dtype.element_ty), mask=m_tc0[:, None] & (o_i[None, :] < BT))
    tl.store(p_Akk01, b_zero, mask=m_tc0[:, None] & ((BC + o_i)[None, :] < BT))
    tl.store(p_Akk02, b_zero, mask=m_tc0[:, None] & ((2 * BC + o_i)[None, :] < BT))
    tl.store(p_Akk03, b_zero, mask=m_tc0[:, None] & ((3 * BC + o_i)[None, :] < BT))
    tl.store(p_Akk10, b_Ai10.to(Akk.dtype.element_ty), mask=m_tc1[:, None] & (o_i[None, :] < BT))
    tl.store(p_Akk11, b_Ai11.to(Akk.dtype.element_ty), mask=m_tc1[:, None] & ((BC + o_i)[None, :] < BT))
    tl.store(p_Akk12, b_zero, mask=m_tc1[:, None] & ((2 * BC + o_i)[None, :] < BT))
    tl.store(p_Akk13, b_zero, mask=m_tc1[:, None] & ((3 * BC + o_i)[None, :] < BT))
    tl.store(p_Akk20, b_Ai20.to(Akk.dtype.element_ty), mask=m_tc2[:, None] & (o_i[None, :] < BT))
    tl.store(p_Akk21, b_Ai21.to(Akk.dtype.element_ty), mask=m_tc2[:, None] & ((BC + o_i)[None, :] < BT))
    tl.store(p_Akk22, b_Ai22.to(Akk.dtype.element_ty), mask=m_tc2[:, None] & ((2 * BC + o_i)[None, :] < BT))
    tl.store(p_Akk23, b_zero, mask=m_tc2[:, None] & ((3 * BC + o_i)[None, :] < BT))
    tl.store(p_Akk30, b_Ai30.to(Akk.dtype.element_ty), mask=m_tc3[:, None] & (o_i[None, :] < BT))
    tl.store(p_Akk31, b_Ai31.to(Akk.dtype.element_ty), mask=m_tc3[:, None] & ((BC + o_i)[None, :] < BT))
    tl.store(p_Akk32, b_Ai32.to(Akk.dtype.element_ty), mask=m_tc3[:, None] & ((2 * BC + o_i)[None, :] < BT))
    tl.store(p_Akk33, b_Ai33.to(Akk.dtype.element_ty), mask=m_tc3[:, None] & ((3 * BC + o_i)[None, :] < BT))


@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@fla_cache_autotune(
    configs=[
        triton.Config({}, num_warps=num_warps, num_stages=num_stages)
        for num_warps in [4, 8]
        for num_stages in ([2, 3] if IS_NVIDIA_HOPPER else [2, 3])
        if not (num_warps == 4 and num_stages >= 3)
    ],
    key=['BK', 'NC', 'BT'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['B', 'T'])
def chunk_gdn2_bwd_kernel_intra(
    q,
    k,
    g,
    b,
    dAqk,
    dAkk,
    dq,
    dq2,
    dk,
    dk2,
    dg,
    dg2,
    db,
    db2,
    cu_seqlens,
    chunk_indices,
    B,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BK: tl.constexpr,
    NC: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    SAFE_GATE: tl.constexpr,
    GATE_SHIFT: tl.constexpr,
    USE_GATHER: tl.constexpr,
):
    i_kc, i_t = unflatten_program_id(tl.cdiv(K, BK) * NC)
    i_bh = tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H
    i_k, i_i = i_kc // NC, i_kc % NC

    if IS_VARLEN:
        i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
    else:
        bos, eos = i_b * T, i_b * T + T
    T = eos - bos

    i_ti = i_t * BT + i_i * BC
    if i_ti >= T:
        return

    o_k = i_k * BK + tl.arange(0, BK)
    m_k = o_k < K

    q += (bos * H + i_h) * K
    k += (bos * H + i_h) * K
    g += (bos * H + i_h) * K
    b += (bos * H + i_h) * K

    dAqk += (bos * H + i_h) * BT
    dAkk += (bos * H + i_h) * BT
    dq += (bos * H + i_h) * K
    dq2 += (bos * H + i_h) * K
    dk += (bos * H + i_h) * K
    dk2 += (bos * H + i_h) * K
    dg += (bos * H + i_h) * K
    dg2 += (bos * H + i_h) * K
    db += (bos * H + i_h) * K
    db2 += (bos * H + i_h) * K

    o_i = tl.arange(0, BC)
    o_c = i_ti + o_i
    m_c = o_c < T
    m_kc = m_c[:, None] & m_k[None, :]
    p_g = g + o_c[:, None] * (H * K) + o_k[None, :]
    b_g = tl.load(p_g, mask=m_kc, other=0.0).to(tl.float32)

    p_b = b + o_c[:, None] * (H * K) + o_k[None, :]
    b_b = tl.load(p_b, mask=m_kc, other=0.0)

    b_dq2 = tl.zeros([BC, BK], dtype=tl.float32)
    b_dk2 = tl.zeros([BC, BK], dtype=tl.float32)

    if i_i > 0:
        p_gn = g + i_ti * H * K + o_k
        b_gn = tl.load(p_gn, mask=m_k, other=0).to(tl.float32)[None, :]
        for i_j in range(0, i_i):
            o_j = i_t * BT + i_j * BC + o_i
            m_j = o_j < T
            m_jk = m_j[:, None] & m_k[None, :]
            m_dj = m_c[:, None] & ((i_j * BC + o_i)[None, :] < BT)
            p_k = k + o_j[:, None] * (H * K) + o_k[None, :]
            p_gk = g + o_j[:, None] * (H * K) + o_k[None, :]
            p_dAqk = dAqk + o_c[:, None] * (H * BT) + (i_j * BC + o_i)[None, :]
            p_dAkk = dAkk + o_c[:, None] * (H * BT) + (i_j * BC + o_i)[None, :]
            b_kj = tl.load(p_k, mask=m_jk, other=0.0)
            b_gk = tl.load(p_gk, mask=m_jk, other=0.0)
            b_kg = b_kj * exp2(b_gn - b_gk)
            b_dAqk = tl.load(p_dAqk, mask=m_dj, other=0.0)
            b_dAkk = tl.load(p_dAkk, mask=m_dj, other=0.0)
            b_dq2 = tl.dot(b_dAqk, b_kg, b_dq2)
            b_dk2 = tl.dot(b_dAkk, b_kg, b_dk2)
        b_gqn = exp2(b_g - b_gn)
        b_dq2 *= b_gqn
        b_dk2 *= b_gqn

    m_dA = (i_ti + o_i) < T
    o_dA = (i_ti + o_i) * H * BT + i_i * BC
    p_kj = k + i_ti * H * K + o_k
    p_gkj = g + i_ti * H * K + o_k

    p_q = q + o_c[:, None] * (H * K) + o_k[None, :]
    p_k = k + o_c[:, None] * (H * K) + o_k[None, :]
    b_q = tl.load(p_q, mask=m_kc, other=0.0)
    b_k = tl.load(p_k, mask=m_kc, other=0.0)

    if SAFE_GATE:
        if USE_GATHER:
            b_gn = gather(b_g, tl.zeros([1, BK], dtype=tl.int16), axis=0)
        else:
            p_gn = g + i_ti * H * K + o_k
            b_gn = tl.load(p_gn, mask=m_k, other=0)[None, :]
        b_gn = b_gn - 0.5 * (BC - 1) * GATE_SHIFT

        m_dd = m_c[:, None] & ((i_i * BC + o_i)[None, :] < BT)
        p_dAqk = dAqk + o_c[:, None] * (H * BT) + (i_i * BC + o_i)[None, :]
        p_dAkk = dAkk + o_c[:, None] * (H * BT) + (i_i * BC + o_i)[None, :]
        b_dAqk_diag_qk = tl.load(p_dAqk, mask=m_dd, other=0.0).to(tl.float32)
        b_dAkk_diag_qk = tl.load(p_dAkk, mask=m_dd, other=0.0).to(tl.float32)

        m_i_diag_qk = (o_i[:, None] >= o_i[None, :]) & ((i_ti + o_i[:, None]) < T) & ((i_ti + o_i[None, :]) < T)
        m_j_diag_qk = (i_ti + o_i[:, None]) < T

        b_dAqk_diag_qk = tl.where(m_i_diag_qk, b_dAqk_diag_qk, 0.)
        b_dAkk_diag_qk = tl.where(m_i_diag_qk, b_dAkk_diag_qk, 0.)
        b_g_diag_qk = tl.where(m_j_diag_qk, b_g - b_gn, 0.)
        exp_b_g_diag_qk = tl.where(m_j_diag_qk, exp2(b_g_diag_qk), 0.)
        exp_neg_b_g_diag_qk = tl.where(m_j_diag_qk, exp2(-b_g_diag_qk), 0.)

        b_k_exp_diag_qk = b_k * exp_neg_b_g_diag_qk
        b_dq2 += tl.dot(b_dAqk_diag_qk, b_k_exp_diag_qk, input_precision=SAFE_GATE_DOT_PRECISION) * exp_b_g_diag_qk
        b_dk2 += tl.dot(b_dAkk_diag_qk, b_k_exp_diag_qk, input_precision=SAFE_GATE_DOT_PRECISION) * exp_b_g_diag_qk
    else:
        for j in range(0, min(BC, T - i_t * BT - i_i * BC)):
            b_dAqk = tl.load(dAqk + o_dA + j, mask=m_dA, other=0)
            b_dAkk = tl.load(dAkk + o_dA + j, mask=m_dA, other=0)
            b_kj = tl.load(p_kj, mask=m_k, other=0).to(tl.float32)
            b_gkj = tl.load(p_gkj, mask=m_k, other=0).to(tl.float32)
            m_i = o_i[:, None] >= j
            b_gqk = exp2(b_g - b_gkj[None, :])
            b_dq2 += tl.where(m_i, b_dAqk[:, None] * b_kj[None, :] * b_gqk, 0.)
            b_dk2 += tl.where(m_i, b_dAkk[:, None] * b_kj[None, :] * b_gqk, 0.)

            p_kj += H * K
            p_gkj += H * K

    # db gets the elementwise b * k contribution from dk2 (before b is folded
    # back into dk2 itself); then dk2 is rescaled by the channel-wise gate.
    b_db_tile = b_dk2 * b_k
    b_dk2 = b_dk2 * b_b

    p_dq = dq + o_c[:, None] * (H * K) + o_k[None, :]
    p_dq2 = dq2 + o_c[:, None] * (H * K) + o_k[None, :]
    p_db = db + o_c[:, None] * (H * K) + o_k[None, :]
    p_db2 = db2 + o_c[:, None] * (H * K) + o_k[None, :]

    b_dg2 = b_q * b_dq2
    b_dq2 = b_dq2 + tl.load(p_dq, mask=m_kc, other=0.0)
    b_db2 = b_db_tile + tl.load(p_db, mask=m_kc, other=0.0)
    tl.store(p_dq2, b_dq2.to(p_dq2.dtype.element_ty), mask=m_kc)
    tl.store(p_db2, b_db2.to(p_db2.dtype.element_ty), mask=m_kc)

    tl.debug_barrier()
    b_dkt = tl.zeros([BC, BK], dtype=tl.float32)

    NC = min(NC, tl.cdiv(T - i_t * BT, BC))
    if i_i < NC - 1:
        p_gn = g + (min(i_ti + BC, T) - 1) * H * K + o_k
        b_gn = tl.load(p_gn, mask=m_k, other=0).to(tl.float32)[None, :]
        for i_j in range(i_i + 1, NC):
            o_j = i_t * BT + i_j * BC + o_i
            m_j = o_j < T
            m_jk = m_j[:, None] & m_k[None, :]
            m_dj = ((i_i * BC + o_i)[:, None] < BT) & m_j[None, :]
            p_q = q + o_j[:, None] * (H * K) + o_k[None, :]
            p_k = k + o_j[:, None] * (H * K) + o_k[None, :]
            p_gk = g + o_j[:, None] * (H * K) + o_k[None, :]
            p_bj = b + o_j[:, None] * (H * K) + o_k[None, :]
            p_dAqk = dAqk + (i_i * BC + o_i)[:, None] + o_j[None, :] * (H * BT)
            p_dAkk = dAkk + (i_i * BC + o_i)[:, None] + o_j[None, :] * (H * BT)
            b_bj = tl.load(p_bj, mask=m_jk, other=0.0)
            b_qj = tl.load(p_q, mask=m_jk, other=0.0)
            b_kbj = tl.load(p_k, mask=m_jk, other=0.0) * b_bj
            b_gk = tl.load(p_gk, mask=m_jk, other=0.0).to(tl.float32)
            b_dAqk = tl.load(p_dAqk, mask=m_dj, other=0.0)
            b_dAkk = tl.load(p_dAkk, mask=m_dj, other=0.0)
            b_gkn = exp2(b_gk - b_gn)
            b_qg = b_qj * tl.where(m_j[:, None], b_gkn, 0)
            b_kbg = b_kbj * tl.where(m_j[:, None], b_gkn, 0)
            b_dkt = tl.dot(b_dAqk, b_qg, b_dkt)
            b_dkt = tl.dot(b_dAkk, b_kbg, b_dkt)
        b_dkt *= exp2(b_gn - b_g)

    o_dA = i_ti * H * BT + i_i * BC + o_i
    p_qj = q + i_ti * H * K + o_k
    p_kj = k + i_ti * H * K + o_k
    p_gkj = g + i_ti * H * K + o_k
    p_bj_ptr = b + i_ti * H * K + o_k

    if SAFE_GATE:
        if USE_GATHER:
            b_gn = gather(b_g, tl.zeros([1, BK], dtype=tl.int16), axis=0)
        else:
            p_gn = g + i_ti * H * K + o_k
            b_gn = tl.load(p_gn, mask=m_k, other=0).to(tl.float32)[None, :]
        b_gn = b_gn - 0.5 * (BC - 1) * GATE_SHIFT
        p_q = q + o_c[:, None] * (H * K) + o_k[None, :]
        b_q = tl.load(p_q, mask=m_kc, other=0.0)
        m_dk = ((i_i * BC + o_i)[:, None] < BT) & m_c[None, :]
        p_dAqk = dAqk + (i_i * BC + o_i)[:, None] + o_c[None, :] * (H * BT)
        p_dAkk = dAkk + (i_i * BC + o_i)[:, None] + o_c[None, :] * (H * BT)
        b_dAqk_diag_kk = tl.load(p_dAqk, mask=m_dk, other=0.0).to(tl.float32)
        b_dAkk_diag_kk = tl.load(p_dAkk, mask=m_dk, other=0.0).to(tl.float32)

        m_i_diag_kk = (o_i[:, None] <= o_i[None, :]) & ((i_ti + o_i[:, None]) < T) & ((i_ti + o_i[None, :]) < T)
        m_j_diag_kk = (i_ti + o_i[:, None]) < T

        b_dAqk_diag_kk = tl.where(m_i_diag_kk, b_dAqk_diag_kk, 0.)
        b_dAkk_diag_kk = tl.where(m_i_diag_kk, b_dAkk_diag_kk, 0.)
        b_g_diag_kk = tl.where(m_j_diag_kk, b_g - b_gn, 0.)
        exp_b_g_diag_kk = tl.where(m_j_diag_kk, exp2(b_g_diag_kk), 0.)
        exp_neg_b_g_diag_kk = tl.where(m_j_diag_kk, exp2(-b_g_diag_kk), 0.)

        b_q_exp = b_q * exp_b_g_diag_kk
        b_kb_exp = b_k * b_b * exp_b_g_diag_kk

        b_dkt += tl.dot(b_dAqk_diag_kk, b_q_exp, input_precision=SAFE_GATE_DOT_PRECISION) * exp_neg_b_g_diag_kk
        b_dkt += tl.dot(b_dAkk_diag_kk, b_kb_exp, input_precision=SAFE_GATE_DOT_PRECISION) * exp_neg_b_g_diag_kk
    else:
        for j in range(0, min(BC, T - i_t * BT - i_i * BC)):
            b_dAqk = tl.load(dAqk + o_dA + j * H * BT)
            b_dAkk = tl.load(dAkk + o_dA + j * H * BT)
            b_qj = tl.load(p_qj, mask=m_k, other=0).to(tl.float32)
            b_kj = tl.load(p_kj, mask=m_k, other=0).to(tl.float32)
            b_bj = tl.load(p_bj_ptr, mask=m_k, other=0).to(tl.float32)
            b_kbj = b_kj * b_bj
            b_gkj = tl.load(p_gkj, mask=m_k, other=0).to(tl.float32)
            m_i = o_i[:, None] <= j
            b_gkq = exp2(b_gkj[None, :] - b_g)
            b_dkt += tl.where(m_i, b_dAqk[:, None] * b_qj[None, :] * b_gkq, 0.)
            b_dkt += tl.where(m_i, b_dAkk[:, None] * b_kbj[None, :] * b_gkq, 0.)

            p_qj += H * K
            p_kj += H * K
            p_gkj += H * K
            p_bj_ptr += H * K

    p_dk = dk + o_c[:, None] * (H * K) + o_k[None, :]
    p_dk2 = dk2 + o_c[:, None] * (H * K) + o_k[None, :]
    p_dg = dg + o_c[:, None] * (H * K) + o_k[None, :]
    p_dg2 = dg2 + o_c[:, None] * (H * K) + o_k[None, :]

    b_dg2 += (b_dk2 - b_dkt) * b_k + tl.load(p_dg, mask=m_kc, other=0.0)
    b_dk2 += tl.load(p_dk, mask=m_kc, other=0.0)
    b_dk2 += b_dkt

    tl.store(p_dk2, b_dk2.to(p_dk2.dtype.element_ty), mask=m_kc)
    tl.store(p_dg2, b_dg2.to(p_dg2.dtype.element_ty), mask=m_kc)


@triton.jit
def _invert_diag_block_16(b_Akk, m_valid, o_i, m_I, BC: tl.constexpr):
    """Pure in-register unit-lower-triangular inversion of a [BC, BC] diagonal block."""
    m_strict = (o_i[:, None] > o_i[None, :]) & m_valid[:, None] & m_valid[None, :]
    b_Ai = tl.where(m_strict, -b_Akk, 0.0)
    for i in range(2, BC):
        b_a = tl.sum(tl.where((o_i == i)[:, None], b_Ai, 0.0), axis=0)
        b_a = tl.where(o_i < i, b_a, 0.0)
        b_a += tl.sum(b_a[:, None] * b_Ai, axis=0)
        b_Ai = tl.where((o_i == i)[:, None], b_a, b_Ai)
    return b_Ai + m_I


@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@fla_cache_autotune(
    configs=[
        triton.Config({'BK': BK}, num_warps=4, num_stages=num_stages)
        for BK in (
            [64]
            if (IS_NVIDIA_HOPPER or (check_shared_mem('ada') and TRITON_ABOVE_3_6_0))
            else ([32] if check_shared_mem('ada') else [16, 32])
        )
        for num_stages in ([1, 2] if IS_NVIDIA_HOPPER else [1])
    ],
    key=["H", "K", "BC", "USE_BF16_DOT", "FUSE_B_SIGMOID"],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T', 'sb_b', 'sb_t'])
def chunk_gdn2_fwd_kernel_intra_fused(
    q,
    k,
    g,
    b,
    Aqk,
    Akk,
    scale,
    cu_seqlens,
    chunk_indices,
    sb_b,
    sb_t,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BK: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    GATE_SHIFT: tl.constexpr,
    USE_BF16_DOT: tl.constexpr,
    FUSE_B_SIGMOID: tl.constexpr,
    B_SCALE: tl.constexpr,
):
    """Wave 3-P1A + Wave 9A/9B: Single-pass fused safe-gate intra-chunk Aqk + Akk_inv solver.

    Eliminates the separate intra_sub_chunk kernel, the 200 MiB duplicate HBM read
    of (q, k, g, b), and the 10 MiB FP32 Akkd intermediate buffer. Reloads previously
    solved 16x16 Akk inverse blocks from L1/L2-resident Akk only after each K-loop
    so zero b_Ai matrices occupy registers during the inner K-loop (0 spills at W=4, S=1).
    Wave 9A runs off-diagonal and triangular-solve tl.dots in BF16 (preserving
    SAFE_GATE_DOT_PRECISION='bf16x3' on diagonal safe-gate blocks).
    Wave 9B optionally fuses b = B_SCALE * sigmoid(b_raw) with strided b_raw loads.
    """
    i_t, i_bh = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H

    if IS_VARLEN:
        i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        bos, eos = i_b * T, i_b * T + T

    t0 = i_t * BT
    if t0 >= T:
        return

    # Shift base pointers to chunk start once in int64; all within-chunk offsets stay int32!
    t_rem = (T - t0).to(tl.int32)
    i_tc0: tl.constexpr = 0
    i_tc1: tl.constexpr = BC
    i_tc2: tl.constexpr = 2 * BC
    i_tc3: tl.constexpr = 3 * BC

    q += ((bos + t0) * H + i_h) * K
    k += ((bos + t0) * H + i_h) * K
    g += ((bos + t0) * H + i_h) * K
    if IS_VARLEN:
        b += (bos + t0) * sb_t.to(tl.int64) + i_h * K
    else:
        b += i_b * sb_b.to(tl.int64) + t0 * sb_t.to(tl.int64) + i_h * K
    Aqk += ((bos + t0) * H + i_h) * BT
    Akk += ((bos + t0) * H + i_h) * BT

    o_i = tl.arange(0, BC)
    m_tc0 = (i_tc0 + o_i) < t_rem
    m_tc1 = (i_tc1 + o_i) < t_rem
    m_tc2 = (i_tc2 + o_i) < t_rem
    m_tc3 = (i_tc3 + o_i) < t_rem
    m_tril = o_i[:, None] >= o_i[None, :]
    m_I = o_i[:, None] == o_i[None, :]
    b_zero = tl.zeros([BC, BC], dtype=Akk.dtype.element_ty)
    diag_shift = 0.5 * (BC - 1) * GATE_SHIFT
    scale_pos = exp2(diag_shift)
    scale_neg = exp2(-diag_shift)

    # --- Row-strip 0: diagonal (0, 0) ---
    b_Aqk00 = tl.zeros([BC, BC], dtype=tl.float32)
    b_Akk00 = tl.zeros([BC, BC], dtype=tl.float32)
    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = o_k < K
        m_0 = m_tc0[:, None] & m_k[None, :]
        b_q0 = tl.load(q + (i_tc0 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_0, other=0.0)
        b_k0 = tl.load(k + (i_tc0 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_0, other=0.0)
        b_g0 = tl.load(g + (i_tc0 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_0, other=0.0).to(tl.float32)
        b_b0 = tl.load(b + (i_tc0 + o_i)[:, None] * sb_t + o_k[None, :], mask=m_0, other=0.0)
        if FUSE_B_SIGMOID:
            b_b0 = B_SCALE * tl.sigmoid(b_b0.to(tl.float32))
        b_gn0 = tl.load(g + i_tc0 * H * K + o_k, mask=m_k, other=0.0).to(tl.float32)
        b_dm0 = b_g0 - b_gn0[None, :]
        b_gq0 = tl.where(m_tc0[:, None], exp2(b_dm0) * scale_pos, 0.0)
        b_gk0 = tl.where(m_tc0[:, None], exp2(-b_dm0) * scale_neg, 0.0)
        b_kgt0 = tl.trans(b_k0 * b_gk0)
        b_bk0 = (b_b0.to(tl.float32) * b_k0.to(tl.float32)).to(b_k0.dtype)
        b_Aqk00 = tl.dot(b_q0 * b_gq0, b_kgt0, b_Aqk00, input_precision=SAFE_GATE_DOT_PRECISION)
        b_Akk00 = tl.dot(b_bk0 * b_gq0, b_kgt0, b_Akk00, input_precision=SAFE_GATE_DOT_PRECISION)

    tl.store(Aqk + (i_tc0 + o_i)[:, None] * (H * BT) + o_i[None, :], tl.where(m_tril, b_Aqk00 * scale, 0.0).to(Aqk.dtype.element_ty), mask=m_tc0[:, None] & (o_i[None, :] < BT))
    b_Ai00 = tl.where(m_tril, _invert_diag_block_16(b_Akk00, m_tc0, o_i, m_I, BC), 0.0)
    tl.store(Akk + (i_tc0 + o_i)[:, None] * (H * BT) + o_i[None, :], b_Ai00.to(Akk.dtype.element_ty), mask=m_tc0[:, None] & (o_i[None, :] < BT))
    tl.store(Akk + (i_tc0 + o_i)[:, None] * (H * BT) + (BC + o_i)[None, :], b_zero, mask=m_tc0[:, None] & ((BC + o_i)[None, :] < BT))
    tl.store(Akk + (i_tc0 + o_i)[:, None] * (H * BT) + (2 * BC + o_i)[None, :], b_zero, mask=m_tc0[:, None] & ((2 * BC + o_i)[None, :] < BT))
    tl.store(Akk + (i_tc0 + o_i)[:, None] * (H * BT) + (3 * BC + o_i)[None, :], b_zero, mask=m_tc0[:, None] & ((3 * BC + o_i)[None, :] < BT))

    # --- Row-strip 1: off-diag (1, 0) + diag (1, 1) ---
    if i_tc1 < t_rem:
        b_Aqk10 = tl.zeros([BC, BC], dtype=tl.float32)
        b_Akk10 = tl.zeros([BC, BC], dtype=tl.float32)
        b_Aqk11 = tl.zeros([BC, BC], dtype=tl.float32)
        b_Akk11 = tl.zeros([BC, BC], dtype=tl.float32)
        for i_k in range(tl.cdiv(K, BK)):
            o_k = i_k * BK + tl.arange(0, BK)
            m_k = o_k < K
            m_1 = m_tc1[:, None] & m_k[None, :]
            b_q1 = tl.load(q + (i_tc1 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_1, other=0.0)
            b_k1 = tl.load(k + (i_tc1 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_1, other=0.0)
            b_g1 = tl.load(g + (i_tc1 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_1, other=0.0).to(tl.float32)
            b_b1 = tl.load(b + (i_tc1 + o_i)[:, None] * sb_t + o_k[None, :], mask=m_1, other=0.0)
            if FUSE_B_SIGMOID:
                b_b1 = B_SCALE * tl.sigmoid(b_b1.to(tl.float32))
            b_gn1 = tl.load(g + i_tc1 * H * K + o_k, mask=m_k, other=0.0).to(tl.float32)

            b_dm1 = b_g1 - b_gn1[None, :]
            b_gqn1 = tl.where(m_tc1[:, None], exp2(b_dm1), 0.0)
            b_qg1 = b_q1.to(tl.float32) * b_gqn1
            b_bkg1 = (b_b1.to(tl.float32) * b_k1.to(tl.float32)) * b_gqn1
            b_kgt1 = tl.trans(b_k1.to(tl.float32) * tl.where(m_tc1[:, None], exp2(-b_dm1) * scale_neg, 0.0))
            b_Aqk11 = tl.dot(b_qg1 * scale_pos, b_kgt1, b_Aqk11, input_precision=SAFE_GATE_DOT_PRECISION)
            b_Akk11 = tl.dot(b_bkg1 * scale_pos, b_kgt1, b_Akk11, input_precision=SAFE_GATE_DOT_PRECISION)

            m_0 = m_tc0[:, None] & m_k[None, :]
            b_k0 = tl.load(k + (i_tc0 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_0, other=0.0).to(tl.float32)
            b_g0 = tl.load(g + (i_tc0 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_0, other=0.0).to(tl.float32)
            b_kgt0 = tl.trans(b_k0 * exp2(b_gn1[None, :] - b_g0))
            if USE_BF16_DOT:
                b_kgt0_bf = b_kgt0.to(tl.bfloat16)
                b_Aqk10 = tl.dot(b_qg1.to(tl.bfloat16), b_kgt0_bf, b_Aqk10)
                b_Akk10 = tl.dot(b_bkg1.to(tl.bfloat16), b_kgt0_bf, b_Akk10)
            else:
                b_Aqk10 = tl.dot(b_qg1, b_kgt0, b_Aqk10)
                b_Akk10 = tl.dot(b_bkg1, b_kgt0, b_Akk10)

        tl.store(Aqk + (i_tc1 + o_i)[:, None] * (H * BT) + o_i[None, :], (b_Aqk10 * scale).to(Aqk.dtype.element_ty), mask=m_tc1[:, None] & (o_i[None, :] < BT))
        tl.store(Aqk + (i_tc1 + o_i)[:, None] * (H * BT) + (BC + o_i)[None, :], tl.where(m_tril, b_Aqk11 * scale, 0.0).to(Aqk.dtype.element_ty), mask=m_tc1[:, None] & ((BC + o_i)[None, :] < BT))

        b_Ai11 = tl.where(m_tril, _invert_diag_block_16(b_Akk11, m_tc1, o_i, m_I, BC), 0.0)
        b_Ai00_r = tl.load(Akk + (i_tc0 + o_i)[:, None] * (H * BT) + o_i[None, :], mask=m_tc0[:, None] & (o_i[None, :] < BT), other=0.0)
        if USE_BF16_DOT:
            b_Ai10 = -tl.dot(
                tl.dot(b_Ai11.to(tl.bfloat16), b_Akk10.to(tl.bfloat16)).to(tl.bfloat16),
                b_Ai00_r.to(tl.bfloat16),
            )
        else:
            b_Ai10 = -tl.dot(
                tl.dot(b_Ai11, b_Akk10, input_precision=SOLVE_TRIL_DOT_PRECISION),
                b_Ai00_r.to(tl.float32),
                input_precision=SOLVE_TRIL_DOT_PRECISION,
            )
        tl.store(Akk + (i_tc1 + o_i)[:, None] * (H * BT) + o_i[None, :], b_Ai10.to(Akk.dtype.element_ty), mask=m_tc1[:, None] & (o_i[None, :] < BT))
        tl.store(Akk + (i_tc1 + o_i)[:, None] * (H * BT) + (BC + o_i)[None, :], b_Ai11.to(Akk.dtype.element_ty), mask=m_tc1[:, None] & ((BC + o_i)[None, :] < BT))
        tl.store(Akk + (i_tc1 + o_i)[:, None] * (H * BT) + (2 * BC + o_i)[None, :], b_zero, mask=m_tc1[:, None] & ((2 * BC + o_i)[None, :] < BT))
        tl.store(Akk + (i_tc1 + o_i)[:, None] * (H * BT) + (3 * BC + o_i)[None, :], b_zero, mask=m_tc1[:, None] & ((3 * BC + o_i)[None, :] < BT))

    # --- Row-strip 2: 2-pass low-register split (4 accs -> 2 accs, 0 spills at BK=64 across all H/K!) ---
    if i_tc2 < t_rem:
        # Pass 2a: diag (2, 2) + off-diag (2, 1) (only 4 accs live)
        b_Aqk21 = tl.zeros([BC, BC], dtype=tl.float32)
        b_Akk21 = tl.zeros([BC, BC], dtype=tl.float32)
        b_Aqk22 = tl.zeros([BC, BC], dtype=tl.float32)
        b_Akk22 = tl.zeros([BC, BC], dtype=tl.float32)
        for i_k in range(tl.cdiv(K, BK)):
            o_k = i_k * BK + tl.arange(0, BK)
            m_k = o_k < K
            m_2 = m_tc2[:, None] & m_k[None, :]
            b_q2 = tl.load(q + (i_tc2 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_2, other=0.0)
            b_k2 = tl.load(k + (i_tc2 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_2, other=0.0)
            b_g2 = tl.load(g + (i_tc2 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_2, other=0.0).to(tl.float32)
            b_b2 = tl.load(b + (i_tc2 + o_i)[:, None] * sb_t + o_k[None, :], mask=m_2, other=0.0)
            if FUSE_B_SIGMOID:
                b_b2 = B_SCALE * tl.sigmoid(b_b2.to(tl.float32))
            b_gn2 = tl.load(g + i_tc2 * H * K + o_k, mask=m_k, other=0.0).to(tl.float32)

            b_dm2 = b_g2 - b_gn2[None, :]
            b_gqn2 = tl.where(m_tc2[:, None], exp2(b_dm2), 0.0)
            b_qg2 = b_q2.to(tl.float32) * b_gqn2
            b_bkg2 = (b_b2.to(tl.float32) * b_k2.to(tl.float32)) * b_gqn2
            b_kgt2 = tl.trans(b_k2.to(tl.float32) * tl.where(m_tc2[:, None], exp2(-b_dm2) * scale_neg, 0.0))
            b_Aqk22 = tl.dot(b_qg2 * scale_pos, b_kgt2, b_Aqk22, input_precision=SAFE_GATE_DOT_PRECISION)
            b_Akk22 = tl.dot(b_bkg2 * scale_pos, b_kgt2, b_Akk22, input_precision=SAFE_GATE_DOT_PRECISION)

            m_1 = m_tc1[:, None] & m_k[None, :]
            b_k1 = tl.load(k + (i_tc1 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_1, other=0.0).to(tl.float32)
            b_g1 = tl.load(g + (i_tc1 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_1, other=0.0).to(tl.float32)
            b_kgt1 = tl.trans(b_k1 * exp2(b_gn2[None, :] - b_g1))
            if USE_BF16_DOT:
                b_kgt1_bf = b_kgt1.to(tl.bfloat16)
                b_Aqk21 = tl.dot(b_qg2.to(tl.bfloat16), b_kgt1_bf, b_Aqk21)
                b_Akk21 = tl.dot(b_bkg2.to(tl.bfloat16), b_kgt1_bf, b_Akk21)
            else:
                b_Aqk21 = tl.dot(b_qg2, b_kgt1, b_Aqk21)
                b_Akk21 = tl.dot(b_bkg2, b_kgt1, b_Akk21)

        tl.store(Aqk + (i_tc2 + o_i)[:, None] * (H * BT) + (BC + o_i)[None, :], (b_Aqk21 * scale).to(Aqk.dtype.element_ty), mask=m_tc2[:, None] & ((BC + o_i)[None, :] < BT))
        tl.store(Aqk + (i_tc2 + o_i)[:, None] * (H * BT) + (2 * BC + o_i)[None, :], tl.where(m_tril, b_Aqk22 * scale, 0.0).to(Aqk.dtype.element_ty), mask=m_tc2[:, None] & ((2 * BC + o_i)[None, :] < BT))

        b_Ai22 = tl.where(m_tril, _invert_diag_block_16(b_Akk22, m_tc2, o_i, m_I, BC), 0.0)
        b_Ai11_r = tl.load(Akk + (i_tc1 + o_i)[:, None] * (H * BT) + (BC + o_i)[None, :], mask=m_tc1[:, None] & ((BC + o_i)[None, :] < BT), other=0.0)
        if USE_BF16_DOT:
            b_M21 = tl.dot(b_Ai22.to(tl.bfloat16), b_Akk21.to(tl.bfloat16))
            b_Ai21 = -tl.dot(b_M21.to(tl.bfloat16), b_Ai11_r.to(tl.bfloat16))
        else:
            b_M21 = tl.dot(b_Ai22, b_Akk21, input_precision=SOLVE_TRIL_DOT_PRECISION)
            b_Ai21 = -tl.dot(b_M21, b_Ai11_r.to(tl.float32), input_precision=SOLVE_TRIL_DOT_PRECISION)
        tl.store(Akk + (i_tc2 + o_i)[:, None] * (H * BT) + (BC + o_i)[None, :], b_Ai21.to(Akk.dtype.element_ty), mask=m_tc2[:, None] & ((BC + o_i)[None, :] < BT))
        tl.store(Akk + (i_tc2 + o_i)[:, None] * (H * BT) + (2 * BC + o_i)[None, :], b_Ai22.to(Akk.dtype.element_ty), mask=m_tc2[:, None] & ((2 * BC + o_i)[None, :] < BT))
        tl.store(Akk + (i_tc2 + o_i)[:, None] * (H * BT) + (3 * BC + o_i)[None, :], b_zero, mask=m_tc2[:, None] & ((3 * BC + o_i)[None, :] < BT))

        # Pass 2b: off-diag (2, 0) (only 2 accs live; strip 2 is L1-hot)
        b_Aqk20 = tl.zeros([BC, BC], dtype=tl.float32)
        b_Akk20 = tl.zeros([BC, BC], dtype=tl.float32)
        for i_k in range(tl.cdiv(K, BK)):
            o_k = i_k * BK + tl.arange(0, BK)
            m_k = o_k < K
            m_2 = m_tc2[:, None] & m_k[None, :]
            b_q2 = tl.load(q + (i_tc2 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_2, other=0.0).to(tl.float32)
            b_k2 = tl.load(k + (i_tc2 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_2, other=0.0).to(tl.float32)
            b_g2 = tl.load(g + (i_tc2 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_2, other=0.0).to(tl.float32)
            b_b2 = tl.load(b + (i_tc2 + o_i)[:, None] * sb_t + o_k[None, :], mask=m_2, other=0.0).to(tl.float32)
            if FUSE_B_SIGMOID:
                b_b2 = B_SCALE * tl.sigmoid(b_b2)
            b_gn2 = tl.load(g + i_tc2 * H * K + o_k, mask=m_k, other=0.0).to(tl.float32)
            b_gqn2 = tl.where(m_tc2[:, None], exp2(b_g2 - b_gn2[None, :]), 0.0)
            b_qg2 = b_q2 * b_gqn2
            b_bkg2 = (b_b2 * b_k2) * b_gqn2

            m_0 = m_tc0[:, None] & m_k[None, :]
            b_k0 = tl.load(k + (i_tc0 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_0, other=0.0).to(tl.float32)
            b_g0 = tl.load(g + (i_tc0 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_0, other=0.0).to(tl.float32)
            b_kgt0 = tl.trans(b_k0 * exp2(b_gn2[None, :] - b_g0))
            if USE_BF16_DOT:
                b_kgt0_bf = b_kgt0.to(tl.bfloat16)
                b_Aqk20 = tl.dot(b_qg2.to(tl.bfloat16), b_kgt0_bf, b_Aqk20)
                b_Akk20 = tl.dot(b_bkg2.to(tl.bfloat16), b_kgt0_bf, b_Akk20)
            else:
                b_Aqk20 = tl.dot(b_qg2, b_kgt0, b_Aqk20)
                b_Akk20 = tl.dot(b_bkg2, b_kgt0, b_Akk20)

        tl.store(Aqk + (i_tc2 + o_i)[:, None] * (H * BT) + o_i[None, :], (b_Aqk20 * scale).to(Aqk.dtype.element_ty), mask=m_tc2[:, None] & (o_i[None, :] < BT))
        b_Ai00_r = tl.load(Akk + (i_tc0 + o_i)[:, None] * (H * BT) + o_i[None, :], mask=m_tc0[:, None] & (o_i[None, :] < BT), other=0.0)
        b_Ai10_r = tl.load(Akk + (i_tc1 + o_i)[:, None] * (H * BT) + o_i[None, :], mask=m_tc1[:, None] & (o_i[None, :] < BT), other=0.0)
        b_Ai22_r = tl.load(Akk + (i_tc2 + o_i)[:, None] * (H * BT) + (2 * BC + o_i)[None, :], mask=m_tc2[:, None] & ((2 * BC + o_i)[None, :] < BT), other=0.0)
        if USE_BF16_DOT:
            b_Ai20 = (
                -tl.dot(
                    tl.dot(b_Ai22_r.to(tl.bfloat16), b_Akk20.to(tl.bfloat16)).to(tl.bfloat16),
                    b_Ai00_r.to(tl.bfloat16),
                )
                - tl.dot(b_M21.to(tl.bfloat16), b_Ai10_r.to(tl.bfloat16))
            )
        else:
            b_Ai20 = (
                -tl.dot(
                    tl.dot(b_Ai22_r.to(tl.float32), b_Akk20, input_precision=SOLVE_TRIL_DOT_PRECISION),
                    b_Ai00_r.to(tl.float32),
                    input_precision=SOLVE_TRIL_DOT_PRECISION,
                )
                - tl.dot(b_M21, b_Ai10_r.to(tl.float32), input_precision=SOLVE_TRIL_DOT_PRECISION)
            )
        tl.store(Akk + (i_tc2 + o_i)[:, None] * (H * BT) + o_i[None, :], b_Ai20.to(Akk.dtype.element_ty), mask=m_tc2[:, None] & (o_i[None, :] < BT))

    # --- Row-strip 3: 2-pass low-register split + L1/L2 reload (0 spills at BK=64!) ---
    if i_tc3 < t_rem:
        # Pass 3a: diag (3, 3) + off-diag (3, 2) (only 4 accs live)
        b_Aqk32 = tl.zeros([BC, BC], dtype=tl.float32)
        b_Akk32 = tl.zeros([BC, BC], dtype=tl.float32)
        b_Aqk33 = tl.zeros([BC, BC], dtype=tl.float32)
        b_Akk33 = tl.zeros([BC, BC], dtype=tl.float32)
        for i_k in range(tl.cdiv(K, BK)):
            o_k = i_k * BK + tl.arange(0, BK)
            m_k = o_k < K
            m_3 = m_tc3[:, None] & m_k[None, :]
            b_q3 = tl.load(q + (i_tc3 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_3, other=0.0)
            b_k3 = tl.load(k + (i_tc3 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_3, other=0.0)
            b_g3 = tl.load(g + (i_tc3 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_3, other=0.0).to(tl.float32)
            b_b3 = tl.load(b + (i_tc3 + o_i)[:, None] * sb_t + o_k[None, :], mask=m_3, other=0.0)
            if FUSE_B_SIGMOID:
                b_b3 = B_SCALE * tl.sigmoid(b_b3.to(tl.float32))
            b_gn3 = tl.load(g + i_tc3 * H * K + o_k, mask=m_k, other=0.0).to(tl.float32)

            b_dm3 = b_g3 - b_gn3[None, :]
            b_gqn3 = tl.where(m_tc3[:, None], exp2(b_dm3), 0.0)
            b_qg3 = b_q3.to(tl.float32) * b_gqn3
            b_bkg3 = (b_b3.to(tl.float32) * b_k3.to(tl.float32)) * b_gqn3
            b_kgt3 = tl.trans(b_k3.to(tl.float32) * tl.where(m_tc3[:, None], exp2(-b_dm3) * scale_neg, 0.0))
            b_Aqk33 = tl.dot(b_qg3 * scale_pos, b_kgt3, b_Aqk33, input_precision=SAFE_GATE_DOT_PRECISION)
            b_Akk33 = tl.dot(b_bkg3 * scale_pos, b_kgt3, b_Akk33, input_precision=SAFE_GATE_DOT_PRECISION)

            m_2 = m_tc2[:, None] & m_k[None, :]
            b_k2 = tl.load(k + (i_tc2 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_2, other=0.0).to(tl.float32)
            b_g2 = tl.load(g + (i_tc2 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_2, other=0.0).to(tl.float32)
            b_kgt2 = tl.trans(b_k2 * exp2(b_gn3[None, :] - b_g2))
            if USE_BF16_DOT:
                b_kgt2_bf = b_kgt2.to(tl.bfloat16)
                b_Aqk32 = tl.dot(b_qg3.to(tl.bfloat16), b_kgt2_bf, b_Aqk32)
                b_Akk32 = tl.dot(b_bkg3.to(tl.bfloat16), b_kgt2_bf, b_Akk32)
            else:
                b_Aqk32 = tl.dot(b_qg3, b_kgt2, b_Aqk32)
                b_Akk32 = tl.dot(b_bkg3, b_kgt2, b_Akk32)

        tl.store(Aqk + (i_tc3 + o_i)[:, None] * (H * BT) + (2 * BC + o_i)[None, :], (b_Aqk32 * scale).to(Aqk.dtype.element_ty), mask=m_tc3[:, None] & ((2 * BC + o_i)[None, :] < BT))
        tl.store(Aqk + (i_tc3 + o_i)[:, None] * (H * BT) + (3 * BC + o_i)[None, :], tl.where(m_tril, b_Aqk33 * scale, 0.0).to(Aqk.dtype.element_ty), mask=m_tc3[:, None] & ((3 * BC + o_i)[None, :] < BT))

        b_Ai33 = tl.where(m_tril, _invert_diag_block_16(b_Akk33, m_tc3, o_i, m_I, BC), 0.0)
        b_Ai22_r = tl.load(Akk + (i_tc2 + o_i)[:, None] * (H * BT) + (2 * BC + o_i)[None, :], mask=m_tc2[:, None] & ((2 * BC + o_i)[None, :] < BT), other=0.0)
        if USE_BF16_DOT:
            b_M32 = tl.dot(b_Ai33.to(tl.bfloat16), b_Akk32.to(tl.bfloat16)).to(tl.bfloat16)
            b_Ai32 = -tl.dot(b_M32, b_Ai22_r.to(tl.bfloat16))
        else:
            b_M32 = tl.dot(b_Ai33, b_Akk32, input_precision=SOLVE_TRIL_DOT_PRECISION)
            b_Ai32 = -tl.dot(b_M32, b_Ai22_r.to(tl.float32), input_precision=SOLVE_TRIL_DOT_PRECISION)
        tl.store(Akk + (i_tc3 + o_i)[:, None] * (H * BT) + (2 * BC + o_i)[None, :], b_Ai32.to(Akk.dtype.element_ty), mask=m_tc3[:, None] & ((2 * BC + o_i)[None, :] < BT))
        tl.store(Akk + (i_tc3 + o_i)[:, None] * (H * BT) + (3 * BC + o_i)[None, :], b_Ai33.to(Akk.dtype.element_ty), mask=m_tc3[:, None] & ((3 * BC + o_i)[None, :] < BT))

        # Pass 3b: off-diag (3, 1) + (3, 0) (only 4 accs + b_M32 live; b_Ai00..21 reloaded after loop)
        b_Aqk30 = tl.zeros([BC, BC], dtype=tl.float32)
        b_Akk30 = tl.zeros([BC, BC], dtype=tl.float32)
        b_Aqk31 = tl.zeros([BC, BC], dtype=tl.float32)
        b_Akk31 = tl.zeros([BC, BC], dtype=tl.float32)
        for i_k in range(tl.cdiv(K, BK)):
            o_k = i_k * BK + tl.arange(0, BK)
            m_k = o_k < K
            m_3 = m_tc3[:, None] & m_k[None, :]
            b_q3 = tl.load(q + (i_tc3 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_3, other=0.0).to(tl.float32)
            b_k3 = tl.load(k + (i_tc3 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_3, other=0.0).to(tl.float32)
            b_g3 = tl.load(g + (i_tc3 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_3, other=0.0).to(tl.float32)
            b_b3 = tl.load(b + (i_tc3 + o_i)[:, None] * sb_t + o_k[None, :], mask=m_3, other=0.0).to(tl.float32)
            if FUSE_B_SIGMOID:
                b_b3 = B_SCALE * tl.sigmoid(b_b3)
            b_gn3 = tl.load(g + i_tc3 * H * K + o_k, mask=m_k, other=0.0).to(tl.float32)
            b_gqn3 = tl.where(m_tc3[:, None], exp2(b_g3 - b_gn3[None, :]), 0.0)
            b_qg3 = b_q3 * b_gqn3
            b_bkg3 = (b_b3 * b_k3) * b_gqn3

            m_1 = m_tc1[:, None] & m_k[None, :]
            b_k1 = tl.load(k + (i_tc1 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_1, other=0.0).to(tl.float32)
            b_g1 = tl.load(g + (i_tc1 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_1, other=0.0).to(tl.float32)
            b_kgt1 = tl.trans(b_k1 * exp2(b_gn3[None, :] - b_g1))
            if USE_BF16_DOT:
                b_qg3_bf = b_qg3.to(tl.bfloat16)
                b_bkg3_bf = b_bkg3.to(tl.bfloat16)
                b_kgt1_bf = b_kgt1.to(tl.bfloat16)
                b_Aqk31 = tl.dot(b_qg3_bf, b_kgt1_bf, b_Aqk31)
                b_Akk31 = tl.dot(b_bkg3_bf, b_kgt1_bf, b_Akk31)
            else:
                b_Aqk31 = tl.dot(b_qg3, b_kgt1, b_Aqk31)
                b_Akk31 = tl.dot(b_bkg3, b_kgt1, b_Akk31)

            m_0 = m_tc0[:, None] & m_k[None, :]
            b_k0 = tl.load(k + (i_tc0 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_0, other=0.0).to(tl.float32)
            b_g0 = tl.load(g + (i_tc0 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_0, other=0.0).to(tl.float32)
            b_kgt0 = tl.trans(b_k0 * exp2(b_gn3[None, :] - b_g0))
            if USE_BF16_DOT:
                b_kgt0_bf = b_kgt0.to(tl.bfloat16)
                b_Aqk30 = tl.dot(b_qg3_bf, b_kgt0_bf, b_Aqk30)
                b_Akk30 = tl.dot(b_bkg3_bf, b_kgt0_bf, b_Akk30)
            else:
                b_Aqk30 = tl.dot(b_qg3, b_kgt0, b_Aqk30)
                b_Akk30 = tl.dot(b_bkg3, b_kgt0, b_Akk30)

        tl.store(Aqk + (i_tc3 + o_i)[:, None] * (H * BT) + o_i[None, :], (b_Aqk30 * scale).to(Aqk.dtype.element_ty), mask=m_tc3[:, None] & (o_i[None, :] < BT))
        tl.store(Aqk + (i_tc3 + o_i)[:, None] * (H * BT) + (BC + o_i)[None, :], (b_Aqk31 * scale).to(Aqk.dtype.element_ty), mask=m_tc3[:, None] & ((BC + o_i)[None, :] < BT))

        b_Ai00_r = tl.load(Akk + (i_tc0 + o_i)[:, None] * (H * BT) + o_i[None, :], mask=m_tc0[:, None] & (o_i[None, :] < BT), other=0.0)
        b_Ai10_r = tl.load(Akk + (i_tc1 + o_i)[:, None] * (H * BT) + o_i[None, :], mask=m_tc1[:, None] & (o_i[None, :] < BT), other=0.0)
        b_Ai11_r = tl.load(Akk + (i_tc1 + o_i)[:, None] * (H * BT) + (BC + o_i)[None, :], mask=m_tc1[:, None] & ((BC + o_i)[None, :] < BT), other=0.0)
        b_Ai20_r = tl.load(Akk + (i_tc2 + o_i)[:, None] * (H * BT) + o_i[None, :], mask=m_tc2[:, None] & (o_i[None, :] < BT), other=0.0)
        b_Ai21_r = tl.load(Akk + (i_tc2 + o_i)[:, None] * (H * BT) + (BC + o_i)[None, :], mask=m_tc2[:, None] & ((BC + o_i)[None, :] < BT), other=0.0)
        b_Ai33_r = tl.load(Akk + (i_tc3 + o_i)[:, None] * (H * BT) + (3 * BC + o_i)[None, :], mask=m_tc3[:, None] & ((3 * BC + o_i)[None, :] < BT), other=0.0)
        if USE_BF16_DOT:
            b_M31 = tl.dot(b_Ai33_r.to(tl.bfloat16), b_Akk31.to(tl.bfloat16)).to(tl.bfloat16)
            b_Ai31 = -tl.dot(b_M31, b_Ai11_r.to(tl.bfloat16)) - tl.dot(b_M32, b_Ai21_r.to(tl.bfloat16))
            b_Ai30 = (
                -tl.dot(
                    tl.dot(b_Ai33_r.to(tl.bfloat16), b_Akk30.to(tl.bfloat16)).to(tl.bfloat16),
                    b_Ai00_r.to(tl.bfloat16),
                )
                - tl.dot(b_M31, b_Ai10_r.to(tl.bfloat16))
                - tl.dot(b_M32, b_Ai20_r.to(tl.bfloat16))
            )
        else:
            b_M31 = tl.dot(b_Ai33_r.to(tl.float32), b_Akk31, input_precision=SOLVE_TRIL_DOT_PRECISION)
            b_Ai31 = -tl.dot(b_M31, b_Ai11_r.to(tl.float32), input_precision=SOLVE_TRIL_DOT_PRECISION) - tl.dot(b_M32, b_Ai21_r.to(tl.float32), input_precision=SOLVE_TRIL_DOT_PRECISION)
            b_Ai30 = (
                -tl.dot(
                    tl.dot(b_Ai33_r.to(tl.float32), b_Akk30, input_precision=SOLVE_TRIL_DOT_PRECISION),
                    b_Ai00_r.to(tl.float32),
                    input_precision=SOLVE_TRIL_DOT_PRECISION,
                )
                - tl.dot(b_M31, b_Ai10_r.to(tl.float32), input_precision=SOLVE_TRIL_DOT_PRECISION)
                - tl.dot(b_M32, b_Ai20_r.to(tl.float32), input_precision=SOLVE_TRIL_DOT_PRECISION)
            )
        tl.store(Akk + (i_tc3 + o_i)[:, None] * (H * BT) + o_i[None, :], b_Ai30.to(Akk.dtype.element_ty), mask=m_tc3[:, None] & (o_i[None, :] < BT))
        tl.store(Akk + (i_tc3 + o_i)[:, None] * (H * BT) + (BC + o_i)[None, :], b_Ai31.to(Akk.dtype.element_ty), mask=m_tc3[:, None] & ((BC + o_i)[None, :] < BT))


@triton.heuristics({
    'HAS_BIAS': lambda args: args['dt_bias'] is not None,
    'USE_LOWER_BOUND': lambda args: args['lower_bound'] is not None,
})
@fla_cache_autotune(
    configs=_fwd_intra_wy_configs(),
    key=["H", "K", "V", "BC", "BK", "BV", "FUSE_GATE_CUMSUM", "USE_BF16_DOT", "FUSE_BW_SIGMOID", "MERGE_STRIPS"],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T', 'sb_b', 'sb_t', 'sw_b', 'sw_t'])
def chunk_gdn2_fwd_kernel_intra_wy_fused(
    q,
    k,
    v,
    g_org,
    g,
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
    scale,
    lower_bound,
    sb_b,
    sb_t,
    sw_b,
    sw_t,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    GATE_SHIFT: tl.constexpr,
    FUSE_GATE_CUMSUM: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    USE_LOWER_BOUND: tl.constexpr,
    USE_BF16_DOT: tl.constexpr,
    FUSE_BW_SIGMOID: tl.constexpr,
    B_SCALE: tl.constexpr,
    MERGE_STRIPS: tl.constexpr = False,
):
    """Wave 9C Mega-Kernel: Fuses forward gate_cumsum + intra Aqk/Akk_inv + WY recompute (w, u, qg, kg).

    All three chunk-independent phases share the exact same (NT, B*H) CTA grid and
    ~88 KiB chunk working set (L1/L2-hot inside the CTA's SM), cutting cold HBM traffic
    from 820 MiB/call to 520 MiB/call (-300 MiB/call, -4.1 GiB/step in 8L) and eliminating
    28 kernel launches/step while keeping zero register overlap across phases (0 spills).
    """
    i_t, i_bh = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H
    t0 = i_t * BT
    if t0 >= T:
        return

    bos = i_b * T
    t_rem = (T - t0).to(tl.int32)
    i_tc0: tl.constexpr = 0
    i_tc1: tl.constexpr = BC
    i_tc2: tl.constexpr = 2 * BC
    i_tc3: tl.constexpr = 3 * BC

    base_k = ((bos + t0) * H + i_h) * K
    g += base_k

    o_i = tl.arange(0, BC)

    # --- Phase 0: Fused forward gate activation + chunk-local base-2 cumsum ---
    # Keep Phase-1 base pointers (q, k, b, Aqk, Akk, base_a, sb_t_i32) out of live regs during Phase 0!
    if FUSE_GATE_CUMSUM:
        g_org_p = g_org + base_k
        b_A_exp = exp(tl.load(A_log + i_h).to(tl.float32))
        for i_k in tl.range(0, tl.cdiv(K, BK), num_stages=1):
            o_k = i_k * BK + tl.arange(0, BK)
            m_k = o_k < K
            if HAS_BIAS:
                b_bias = tl.load(dt_bias + i_h * K + o_k, mask=m_k, other=0.0).to(tl.float32)
            b_carry = tl.zeros([BK], dtype=tl.float32)
            for i_c in tl.range(0, 4, num_stages=1):
                o_r = i_c * BC + o_i
                m_r = o_r < t_rem
                m_rk = m_r[:, None] & m_k[None, :]
                off_rk = o_r[:, None] * (H * K) + o_k[None, :]
                b_gs = tl.load(g_org_p + off_rk, mask=m_rk, other=0.0).to(tl.float32)
                if HAS_BIAS:
                    b_gs = b_gs + b_bias[None, :]
                if USE_LOWER_BOUND:
                    b_gate = lower_bound * tl.sigmoid(b_A_exp * b_gs)
                else:
                    b_gate = -b_A_exp * softplus(b_gs)
                b_gate = tl.where(m_rk, b_gate, 0.0)
                b_cs = tl.cumsum(b_gate, axis=0) + b_carry[None, :]
                b_carry = b_carry + tl.sum(b_gate, axis=0)
                tl.store(g + off_rk, b_cs * 1.4426950408889634, mask=m_rk)

    # --- Phase 1: Safe-gate intra-chunk Aqk + blocked triangular inverse Akk ---
    base_a = ((bos + t0) * H + i_h) * BT
    q += base_k
    k += base_k
    b += i_b * sb_b.to(tl.int64) + t0 * sb_t.to(tl.int64) + i_h * K
    sb_t_i32 = sb_t.to(tl.int32)
    Aqk += base_a
    Akk += base_a
    m_tc0 = (i_tc0 + o_i) < t_rem
    m_tc1 = (i_tc1 + o_i) < t_rem
    m_tc2 = (i_tc2 + o_i) < t_rem
    m_tc3 = (i_tc3 + o_i) < t_rem
    m_tril = o_i[:, None] >= o_i[None, :]
    m_I = o_i[:, None] == o_i[None, :]
    diag_shift = 0.5 * (BC - 1) * GATE_SHIFT
    scale_pos = exp2(diag_shift)
    scale_neg = exp2(-diag_shift)

    # Strip 0
    b_Aqk00 = tl.zeros([BC, BC], dtype=tl.float32)
    b_Akk00 = tl.zeros([BC, BC], dtype=tl.float32)
    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = o_k < K
        m_0 = m_tc0[:, None] & m_k[None, :]
        b_g0 = tl.load(g + (i_tc0 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_0, other=0.0).to(tl.float32)
        b_gn0 = tl.load(g + i_tc0 * H * K + o_k, mask=m_k, other=0.0).to(tl.float32)
        b_dm0 = b_g0 - b_gn0[None, :]
        b_gq0 = tl.where(m_tc0[:, None], exp2(b_dm0) * scale_pos, 0.0)
        b_gk0 = tl.where(m_tc0[:, None], exp2(-b_dm0) * scale_neg, 0.0)
        b_k0 = tl.load(k + (i_tc0 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_0, other=0.0)
        b_kgt0 = tl.trans(b_k0 * b_gk0)
        b_b0 = tl.load(b + (i_tc0 + o_i)[:, None] * sb_t_i32 + o_k[None, :], mask=m_0, other=0.0)
        if FUSE_BW_SIGMOID:
            b_b0 = B_SCALE * tl.sigmoid(b_b0.to(tl.float32))
        b_bk0 = (b_b0.to(tl.float32) * b_k0.to(tl.float32)).to(b_k0.dtype)
        b_Akk00 = tl.dot(b_bk0 * b_gq0, b_kgt0, b_Akk00, input_precision=FWD_SAFE_GATE_DOT_PRECISION)
        b_q0 = tl.load(q + (i_tc0 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_0, other=0.0)
        b_Aqk00 = tl.dot(b_q0 * b_gq0, b_kgt0, b_Aqk00, input_precision=FWD_SAFE_GATE_DOT_PRECISION)

    tl.store(Aqk + (i_tc0 + o_i)[:, None] * (H * BT) + o_i[None, :], tl.where(m_tril, b_Aqk00 * scale, 0.0).to(Aqk.dtype.element_ty), mask=m_tc0[:, None] & (o_i[None, :] < BT))
    b_Ai00 = tl.where(m_tril, _invert_diag_block_16(b_Akk00, m_tc0, o_i, m_I, BC), 0.0)
    tl.store(Akk + (i_tc0 + o_i)[:, None] * (H * BT) + o_i[None, :], b_Ai00.to(Akk.dtype.element_ty), mask=m_tc0[:, None] & (o_i[None, :] < BT))
    tl.store(Akk + (i_tc0 + o_i)[:, None] * (H * BT) + (BC + o_i)[None, :], tl.zeros([BC, BC], dtype=Akk.dtype.element_ty), mask=m_tc0[:, None] & ((BC + o_i)[None, :] < BT))
    tl.store(Akk + (i_tc0 + o_i)[:, None] * (H * BT) + (2 * BC + o_i)[None, :], tl.zeros([BC, BC], dtype=Akk.dtype.element_ty), mask=m_tc0[:, None] & ((2 * BC + o_i)[None, :] < BT))
    tl.store(Akk + (i_tc0 + o_i)[:, None] * (H * BT) + (3 * BC + o_i)[None, :], tl.zeros([BC, BC], dtype=Akk.dtype.element_ty), mask=m_tc0[:, None] & ((3 * BC + o_i)[None, :] < BT))

    # Strip 1
    if i_tc1 < t_rem:
        b_Aqk10 = tl.zeros([BC, BC], dtype=tl.float32)
        b_Akk10 = tl.zeros([BC, BC], dtype=tl.float32)
        b_Aqk11 = tl.zeros([BC, BC], dtype=tl.float32)
        b_Akk11 = tl.zeros([BC, BC], dtype=tl.float32)
        for i_k in range(tl.cdiv(K, BK)):
            o_k = i_k * BK + tl.arange(0, BK)
            m_k = o_k < K
            m_1 = m_tc1[:, None] & m_k[None, :]
            b_g1 = tl.load(g + (i_tc1 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_1, other=0.0).to(tl.float32)
            b_gn1 = tl.load(g + i_tc1 * H * K + o_k, mask=m_k, other=0.0).to(tl.float32)
            b_dm1 = b_g1 - b_gn1[None, :]
            b_gqn1 = tl.where(m_tc1[:, None], exp2(b_dm1), 0.0)
            b_gk1 = tl.where(m_tc1[:, None], exp2(-b_dm1) * scale_neg, 0.0)
            b_k1 = tl.load(k + (i_tc1 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_1, other=0.0)
            b_kgt1 = tl.trans(b_k1.to(tl.float32) * b_gk1)
            b_b1 = tl.load(b + (i_tc1 + o_i)[:, None] * sb_t_i32 + o_k[None, :], mask=m_1, other=0.0)
            if FUSE_BW_SIGMOID:
                b_b1 = B_SCALE * tl.sigmoid(b_b1.to(tl.float32))
            b_bkg1 = (b_b1.to(tl.float32) * b_k1.to(tl.float32)) * b_gqn1
            b_Akk11 = tl.dot(b_bkg1 * scale_pos, b_kgt1, b_Akk11, input_precision=FWD_SAFE_GATE_DOT_PRECISION)
            b_q1 = tl.load(q + (i_tc1 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_1, other=0.0)
            b_qg1 = b_q1.to(tl.float32) * b_gqn1
            b_Aqk11 = tl.dot(b_qg1 * scale_pos, b_kgt1, b_Aqk11, input_precision=FWD_SAFE_GATE_DOT_PRECISION)

            m_0 = m_tc0[:, None] & m_k[None, :]
            if USE_BF16_DOT:
                b_qg1_bf = b_qg1.to(tl.bfloat16)
                b_bkg1_bf = b_bkg1.to(tl.bfloat16)
                b_k0 = tl.load(k + (i_tc0 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_0, other=0.0).to(tl.float32)
                b_g0 = tl.load(g + (i_tc0 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_0, other=0.0).to(tl.float32)
                b_kgt0_bf = tl.trans(b_k0 * exp2(b_gn1[None, :] - b_g0)).to(tl.bfloat16)
                b_Aqk10 = tl.dot(b_qg1_bf, b_kgt0_bf, b_Aqk10)
                b_Akk10 = tl.dot(b_bkg1_bf, b_kgt0_bf, b_Akk10)
            else:
                b_k0 = tl.load(k + (i_tc0 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_0, other=0.0).to(tl.float32)
                b_g0 = tl.load(g + (i_tc0 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_0, other=0.0).to(tl.float32)
                b_kgt0 = tl.trans(b_k0 * exp2(b_gn1[None, :] - b_g0))
                b_Aqk10 = tl.dot(b_qg1, b_kgt0, b_Aqk10)
                b_Akk10 = tl.dot(b_bkg1, b_kgt0, b_Akk10)

        tl.store(Aqk + (i_tc1 + o_i)[:, None] * (H * BT) + o_i[None, :], (b_Aqk10 * scale).to(Aqk.dtype.element_ty), mask=m_tc1[:, None] & (o_i[None, :] < BT))
        tl.store(Aqk + (i_tc1 + o_i)[:, None] * (H * BT) + (BC + o_i)[None, :], tl.where(m_tril, b_Aqk11 * scale, 0.0).to(Aqk.dtype.element_ty), mask=m_tc1[:, None] & ((BC + o_i)[None, :] < BT))

        b_Ai11 = tl.where(m_tril, _invert_diag_block_16(b_Akk11, m_tc1, o_i, m_I, BC), 0.0)
        b_Ai00_r = tl.load(Akk + (i_tc0 + o_i)[:, None] * (H * BT) + o_i[None, :], mask=m_tc0[:, None] & (o_i[None, :] < BT), other=0.0)
        if USE_BF16_DOT:
            b_Ai10 = -tl.dot(
                tl.dot(b_Ai11.to(tl.bfloat16), b_Akk10.to(tl.bfloat16)).to(tl.bfloat16),
                b_Ai00_r.to(tl.bfloat16),
            )
        else:
            b_Ai10 = -tl.dot(
                tl.dot(b_Ai11, b_Akk10, input_precision=SOLVE_TRIL_DOT_PRECISION),
                b_Ai00_r.to(tl.float32),
                input_precision=SOLVE_TRIL_DOT_PRECISION,
            )
        tl.store(Akk + (i_tc1 + o_i)[:, None] * (H * BT) + o_i[None, :], b_Ai10.to(Akk.dtype.element_ty), mask=m_tc1[:, None] & (o_i[None, :] < BT))
        tl.store(Akk + (i_tc1 + o_i)[:, None] * (H * BT) + (BC + o_i)[None, :], b_Ai11.to(Akk.dtype.element_ty), mask=m_tc1[:, None] & ((BC + o_i)[None, :] < BT))
        tl.store(Akk + (i_tc1 + o_i)[:, None] * (H * BT) + (2 * BC + o_i)[None, :], tl.zeros([BC, BC], dtype=Akk.dtype.element_ty), mask=m_tc1[:, None] & ((2 * BC + o_i)[None, :] < BT))
        tl.store(Akk + (i_tc1 + o_i)[:, None] * (H * BT) + (3 * BC + o_i)[None, :], tl.zeros([BC, BC], dtype=Akk.dtype.element_ty), mask=m_tc1[:, None] & ((3 * BC + o_i)[None, :] < BT))

    # Strip 2
    if i_tc2 < t_rem:
        if MERGE_STRIPS:
            b_Aqk20 = tl.zeros([BC, BC], dtype=tl.float32)
            b_Akk20 = tl.zeros([BC, BC], dtype=tl.float32)
            b_Aqk21 = tl.zeros([BC, BC], dtype=tl.float32)
            b_Akk21 = tl.zeros([BC, BC], dtype=tl.float32)
            b_Aqk22 = tl.zeros([BC, BC], dtype=tl.float32)
            b_Akk22 = tl.zeros([BC, BC], dtype=tl.float32)
            for i_k in range(tl.cdiv(K, BK)):
                o_k = i_k * BK + tl.arange(0, BK)
                m_k = o_k < K
                m_2 = m_tc2[:, None] & m_k[None, :]
                b_q2 = tl.load(q + (i_tc2 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_2, other=0.0)
                b_k2 = tl.load(k + (i_tc2 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_2, other=0.0)
                b_g2 = tl.load(g + (i_tc2 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_2, other=0.0).to(tl.float32)
                b_b2 = tl.load(b + (i_tc2 + o_i)[:, None] * sb_t_i32 + o_k[None, :], mask=m_2, other=0.0)
                if FUSE_BW_SIGMOID:
                    b_b2 = B_SCALE * tl.sigmoid(b_b2.to(tl.float32))
                b_gn2 = tl.load(g + i_tc2 * H * K + o_k, mask=m_k, other=0.0).to(tl.float32)

                b_dm2 = b_g2 - b_gn2[None, :]
                b_gqn2 = tl.where(m_tc2[:, None], exp2(b_dm2), 0.0)
                b_qg2 = b_q2.to(tl.float32) * b_gqn2
                b_bkg2 = (b_b2.to(tl.float32) * b_k2.to(tl.float32)) * b_gqn2
                b_kgt2 = tl.trans(b_k2.to(tl.float32) * tl.where(m_tc2[:, None], exp2(-b_dm2) * scale_neg, 0.0))
                b_Aqk22 = tl.dot(b_qg2 * scale_pos, b_kgt2, b_Aqk22, input_precision=FWD_SAFE_GATE_DOT_PRECISION)
                b_Akk22 = tl.dot(b_bkg2 * scale_pos, b_kgt2, b_Akk22, input_precision=FWD_SAFE_GATE_DOT_PRECISION)

                m_1 = m_tc1[:, None] & m_k[None, :]
                b_k1 = tl.load(k + (i_tc1 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_1, other=0.0).to(tl.float32)
                b_g1 = tl.load(g + (i_tc1 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_1, other=0.0).to(tl.float32)
                b_kgt1 = tl.trans(b_k1 * exp2(b_gn2[None, :] - b_g1))

                m_0 = m_tc0[:, None] & m_k[None, :]
                b_k0 = tl.load(k + (i_tc0 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_0, other=0.0).to(tl.float32)
                b_g0 = tl.load(g + (i_tc0 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_0, other=0.0).to(tl.float32)
                b_kgt0 = tl.trans(b_k0 * exp2(b_gn2[None, :] - b_g0))

                if USE_BF16_DOT:
                    b_qg2_bf = b_qg2.to(tl.bfloat16)
                    b_bkg2_bf = b_bkg2.to(tl.bfloat16)
                    b_kgt1_bf = b_kgt1.to(tl.bfloat16)
                    b_kgt0_bf = b_kgt0.to(tl.bfloat16)
                    b_Aqk21 = tl.dot(b_qg2_bf, b_kgt1_bf, b_Aqk21)
                    b_Akk21 = tl.dot(b_bkg2_bf, b_kgt1_bf, b_Akk21)
                    b_Aqk20 = tl.dot(b_qg2_bf, b_kgt0_bf, b_Aqk20)
                    b_Akk20 = tl.dot(b_bkg2_bf, b_kgt0_bf, b_Akk20)
                else:
                    b_Aqk21 = tl.dot(b_qg2, b_kgt1, b_Aqk21)
                    b_Akk21 = tl.dot(b_bkg2, b_kgt1, b_Akk21)
                    b_Aqk20 = tl.dot(b_qg2, b_kgt0, b_Aqk20)
                    b_Akk20 = tl.dot(b_bkg2, b_kgt0, b_Akk20)

            tl.store(Aqk + (i_tc2 + o_i)[:, None] * (H * BT) + o_i[None, :], (b_Aqk20 * scale).to(Aqk.dtype.element_ty), mask=m_tc2[:, None] & (o_i[None, :] < BT))
            tl.store(Aqk + (i_tc2 + o_i)[:, None] * (H * BT) + (BC + o_i)[None, :], (b_Aqk21 * scale).to(Aqk.dtype.element_ty), mask=m_tc2[:, None] & ((BC + o_i)[None, :] < BT))
            tl.store(Aqk + (i_tc2 + o_i)[:, None] * (H * BT) + (2 * BC + o_i)[None, :], tl.where(m_tril, b_Aqk22 * scale, 0.0).to(Aqk.dtype.element_ty), mask=m_tc2[:, None] & ((2 * BC + o_i)[None, :] < BT))

            b_Ai22 = tl.where(m_tril, _invert_diag_block_16(b_Akk22, m_tc2, o_i, m_I, BC), 0.0)
            tl.store(Akk + (i_tc2 + o_i)[:, None] * (H * BT) + (2 * BC + o_i)[None, :], b_Ai22.to(Akk.dtype.element_ty), mask=m_tc2[:, None] & ((2 * BC + o_i)[None, :] < BT))
            tl.store(Akk + (i_tc2 + o_i)[:, None] * (H * BT) + (3 * BC + o_i)[None, :], tl.zeros([BC, BC], dtype=Akk.dtype.element_ty), mask=m_tc2[:, None] & ((3 * BC + o_i)[None, :] < BT))

            b_Ai11_r = tl.load(Akk + (i_tc1 + o_i)[:, None] * (H * BT) + (BC + o_i)[None, :], mask=m_tc1[:, None] & ((BC + o_i)[None, :] < BT), other=0.0)
            if USE_BF16_DOT:
                b_M21 = tl.dot(b_Ai22.to(tl.bfloat16), b_Akk21.to(tl.bfloat16)).to(tl.bfloat16)
                b_Ai21 = -tl.dot(b_M21, b_Ai11_r.to(tl.bfloat16))
            else:
                b_M21 = tl.dot(b_Ai22, b_Akk21, input_precision=SOLVE_TRIL_DOT_PRECISION)
                b_Ai21 = -tl.dot(b_M21, b_Ai11_r.to(tl.float32), input_precision=SOLVE_TRIL_DOT_PRECISION)
            tl.store(Akk + (i_tc2 + o_i)[:, None] * (H * BT) + (BC + o_i)[None, :], b_Ai21.to(Akk.dtype.element_ty), mask=m_tc2[:, None] & ((BC + o_i)[None, :] < BT))

            b_Ai00_r = tl.load(Akk + (i_tc0 + o_i)[:, None] * (H * BT) + o_i[None, :], mask=m_tc0[:, None] & (o_i[None, :] < BT), other=0.0)
            b_Ai10_r = tl.load(Akk + (i_tc1 + o_i)[:, None] * (H * BT) + o_i[None, :], mask=m_tc1[:, None] & (o_i[None, :] < BT), other=0.0)
            if USE_BF16_DOT:
                b_Ai20 = (
                    -tl.dot(
                        tl.dot(b_Ai22.to(tl.bfloat16), b_Akk20.to(tl.bfloat16)).to(tl.bfloat16),
                        b_Ai00_r.to(tl.bfloat16),
                    )
                    - tl.dot(b_M21, b_Ai10_r.to(tl.bfloat16))
                )
            else:
                b_Ai20 = (
                    -tl.dot(
                        tl.dot(b_Ai22, b_Akk20, input_precision=SOLVE_TRIL_DOT_PRECISION),
                        b_Ai00_r.to(tl.float32),
                        input_precision=SOLVE_TRIL_DOT_PRECISION,
                    )
                    - tl.dot(b_M21, b_Ai10_r.to(tl.float32), input_precision=SOLVE_TRIL_DOT_PRECISION)
                )
            tl.store(Akk + (i_tc2 + o_i)[:, None] * (H * BT) + o_i[None, :], b_Ai20.to(Akk.dtype.element_ty), mask=m_tc2[:, None] & (o_i[None, :] < BT))
        else:
            b_Aqk21 = tl.zeros([BC, BC], dtype=tl.float32)
            b_Akk21 = tl.zeros([BC, BC], dtype=tl.float32)
            b_Aqk22 = tl.zeros([BC, BC], dtype=tl.float32)
            b_Akk22 = tl.zeros([BC, BC], dtype=tl.float32)
            for i_k in range(tl.cdiv(K, BK)):
                o_k = i_k * BK + tl.arange(0, BK)
                m_k = o_k < K
                m_2 = m_tc2[:, None] & m_k[None, :]
                b_g2 = tl.load(g + (i_tc2 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_2, other=0.0).to(tl.float32)
                b_gn2 = tl.load(g + i_tc2 * H * K + o_k, mask=m_k, other=0.0).to(tl.float32)
                b_dm2 = b_g2 - b_gn2[None, :]
                b_gqn2 = tl.where(m_tc2[:, None], exp2(b_dm2), 0.0)
                b_gk2 = tl.where(m_tc2[:, None], exp2(-b_dm2) * scale_neg, 0.0)
                b_k2 = tl.load(k + (i_tc2 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_2, other=0.0)
                b_kgt2 = tl.trans(b_k2.to(tl.float32) * b_gk2)
                b_b2 = tl.load(b + (i_tc2 + o_i)[:, None] * sb_t_i32 + o_k[None, :], mask=m_2, other=0.0)
                if FUSE_BW_SIGMOID:
                    b_b2 = B_SCALE * tl.sigmoid(b_b2.to(tl.float32))
                b_bkg2 = (b_b2.to(tl.float32) * b_k2.to(tl.float32)) * b_gqn2
                b_Akk22 = tl.dot(b_bkg2 * scale_pos, b_kgt2, b_Akk22, input_precision=FWD_SAFE_GATE_DOT_PRECISION)
                b_q2 = tl.load(q + (i_tc2 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_2, other=0.0)
                b_qg2 = b_q2.to(tl.float32) * b_gqn2
                b_Aqk22 = tl.dot(b_qg2 * scale_pos, b_kgt2, b_Aqk22, input_precision=FWD_SAFE_GATE_DOT_PRECISION)

                m_1 = m_tc1[:, None] & m_k[None, :]
                if USE_BF16_DOT:
                    b_qg2_bf = b_qg2.to(tl.bfloat16)
                    b_bkg2_bf = b_bkg2.to(tl.bfloat16)
                    b_k1 = tl.load(k + (i_tc1 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_1, other=0.0).to(tl.float32)
                    b_g1 = tl.load(g + (i_tc1 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_1, other=0.0).to(tl.float32)
                    b_kgt1_bf = tl.trans(b_k1 * exp2(b_gn2[None, :] - b_g1)).to(tl.bfloat16)
                    b_Aqk21 = tl.dot(b_qg2_bf, b_kgt1_bf, b_Aqk21)
                    b_Akk21 = tl.dot(b_bkg2_bf, b_kgt1_bf, b_Akk21)
                else:
                    b_k1 = tl.load(k + (i_tc1 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_1, other=0.0).to(tl.float32)
                    b_g1 = tl.load(g + (i_tc1 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_1, other=0.0).to(tl.float32)
                    b_kgt1 = tl.trans(b_k1 * exp2(b_gn2[None, :] - b_g1))
                    b_Aqk21 = tl.dot(b_qg2, b_kgt1, b_Aqk21)
                    b_Akk21 = tl.dot(b_bkg2, b_kgt1, b_Akk21)

            tl.store(Aqk + (i_tc2 + o_i)[:, None] * (H * BT) + (BC + o_i)[None, :], (b_Aqk21 * scale).to(Aqk.dtype.element_ty), mask=m_tc2[:, None] & ((BC + o_i)[None, :] < BT))
            tl.store(Aqk + (i_tc2 + o_i)[:, None] * (H * BT) + (2 * BC + o_i)[None, :], tl.where(m_tril, b_Aqk22 * scale, 0.0).to(Aqk.dtype.element_ty), mask=m_tc2[:, None] & ((2 * BC + o_i)[None, :] < BT))

            b_Ai22 = tl.where(m_tril, _invert_diag_block_16(b_Akk22, m_tc2, o_i, m_I, BC), 0.0)
            b_Ai11_r = tl.load(Akk + (i_tc1 + o_i)[:, None] * (H * BT) + (BC + o_i)[None, :], mask=m_tc1[:, None] & ((BC + o_i)[None, :] < BT), other=0.0)
            if USE_BF16_DOT:
                b_M21 = tl.dot(b_Ai22.to(tl.bfloat16), b_Akk21.to(tl.bfloat16)).to(tl.bfloat16)
                b_Ai21 = -tl.dot(b_M21, b_Ai11_r.to(tl.bfloat16))
            else:
                b_M21 = tl.dot(b_Ai22, b_Akk21, input_precision=SOLVE_TRIL_DOT_PRECISION)
                b_Ai21 = -tl.dot(b_M21, b_Ai11_r.to(tl.float32), input_precision=SOLVE_TRIL_DOT_PRECISION)
            tl.store(Akk + (i_tc2 + o_i)[:, None] * (H * BT) + (BC + o_i)[None, :], b_Ai21.to(Akk.dtype.element_ty), mask=m_tc2[:, None] & ((BC + o_i)[None, :] < BT))
            tl.store(Akk + (i_tc2 + o_i)[:, None] * (H * BT) + (2 * BC + o_i)[None, :], b_Ai22.to(Akk.dtype.element_ty), mask=m_tc2[:, None] & ((2 * BC + o_i)[None, :] < BT))
            tl.store(Akk + (i_tc2 + o_i)[:, None] * (H * BT) + (3 * BC + o_i)[None, :], tl.zeros([BC, BC], dtype=Akk.dtype.element_ty), mask=m_tc2[:, None] & ((3 * BC + o_i)[None, :] < BT))

            b_Aqk20 = tl.zeros([BC, BC], dtype=tl.float32)
            b_Akk20 = tl.zeros([BC, BC], dtype=tl.float32)
            for i_k in range(tl.cdiv(K, BK)):
                o_k = i_k * BK + tl.arange(0, BK)
                m_k = o_k < K
                m_2 = m_tc2[:, None] & m_k[None, :]
                b_g2 = tl.load(g + (i_tc2 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_2, other=0.0).to(tl.float32)
                b_gn2 = tl.load(g + i_tc2 * H * K + o_k, mask=m_k, other=0.0).to(tl.float32)
                b_gqn2 = tl.where(m_tc2[:, None], exp2(b_g2 - b_gn2[None, :]), 0.0)
                b_k2 = tl.load(k + (i_tc2 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_2, other=0.0).to(tl.float32)
                b_b2 = tl.load(b + (i_tc2 + o_i)[:, None] * sb_t_i32 + o_k[None, :], mask=m_2, other=0.0).to(tl.float32)
                if FUSE_BW_SIGMOID:
                    b_b2 = B_SCALE * tl.sigmoid(b_b2)
                b_bkg2 = (b_b2 * b_k2) * b_gqn2
                b_q2 = tl.load(q + (i_tc2 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_2, other=0.0).to(tl.float32)
                b_qg2 = b_q2 * b_gqn2

                m_0 = m_tc0[:, None] & m_k[None, :]
                if USE_BF16_DOT:
                    b_qg2_bf = b_qg2.to(tl.bfloat16)
                    b_bkg2_bf = b_bkg2.to(tl.bfloat16)
                    b_k0 = tl.load(k + (i_tc0 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_0, other=0.0).to(tl.float32)
                    b_g0 = tl.load(g + (i_tc0 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_0, other=0.0).to(tl.float32)
                    b_kgt0_bf = tl.trans(b_k0 * exp2(b_gn2[None, :] - b_g0)).to(tl.bfloat16)
                    b_Aqk20 = tl.dot(b_qg2_bf, b_kgt0_bf, b_Aqk20)
                    b_Akk20 = tl.dot(b_bkg2_bf, b_kgt0_bf, b_Akk20)
                else:
                    b_k0 = tl.load(k + (i_tc0 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_0, other=0.0).to(tl.float32)
                    b_g0 = tl.load(g + (i_tc0 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_0, other=0.0).to(tl.float32)
                    b_kgt0 = tl.trans(b_k0 * exp2(b_gn2[None, :] - b_g0))
                    b_Aqk20 = tl.dot(b_qg2, b_kgt0, b_Aqk20)
                    b_Akk20 = tl.dot(b_bkg2, b_kgt0, b_Akk20)

            tl.store(Aqk + (i_tc2 + o_i)[:, None] * (H * BT) + o_i[None, :], (b_Aqk20 * scale).to(Aqk.dtype.element_ty), mask=m_tc2[:, None] & (o_i[None, :] < BT))
            b_Ai00_r = tl.load(Akk + (i_tc0 + o_i)[:, None] * (H * BT) + o_i[None, :], mask=m_tc0[:, None] & (o_i[None, :] < BT), other=0.0)
            b_Ai10_r = tl.load(Akk + (i_tc1 + o_i)[:, None] * (H * BT) + o_i[None, :], mask=m_tc1[:, None] & (o_i[None, :] < BT), other=0.0)
            b_Ai22_r = tl.load(Akk + (i_tc2 + o_i)[:, None] * (H * BT) + (2 * BC + o_i)[None, :], mask=m_tc2[:, None] & ((2 * BC + o_i)[None, :] < BT), other=0.0)
            if USE_BF16_DOT:
                b_Ai20 = (
                    -tl.dot(
                        tl.dot(b_Ai22_r.to(tl.bfloat16), b_Akk20.to(tl.bfloat16)).to(tl.bfloat16),
                        b_Ai00_r.to(tl.bfloat16),
                    )
                    - tl.dot(b_M21, b_Ai10_r.to(tl.bfloat16))
                )
            else:
                b_Ai20 = (
                    -tl.dot(
                        tl.dot(b_Ai22_r.to(tl.float32), b_Akk20, input_precision=SOLVE_TRIL_DOT_PRECISION),
                        b_Ai00_r.to(tl.float32),
                        input_precision=SOLVE_TRIL_DOT_PRECISION,
                    )
                    - tl.dot(b_M21, b_Ai10_r.to(tl.float32), input_precision=SOLVE_TRIL_DOT_PRECISION)
                )
            tl.store(Akk + (i_tc2 + o_i)[:, None] * (H * BT) + o_i[None, :], b_Ai20.to(Akk.dtype.element_ty), mask=m_tc2[:, None] & (o_i[None, :] < BT))

    # Strip 3
    if i_tc3 < t_rem:
        if MERGE_STRIPS:
            b_Aqk30 = tl.zeros([BC, BC], dtype=tl.float32)
            b_Akk30 = tl.zeros([BC, BC], dtype=tl.float32)
            b_Aqk31 = tl.zeros([BC, BC], dtype=tl.float32)
            b_Akk31 = tl.zeros([BC, BC], dtype=tl.float32)
            b_Aqk32 = tl.zeros([BC, BC], dtype=tl.float32)
            b_Akk32 = tl.zeros([BC, BC], dtype=tl.float32)
            b_Aqk33 = tl.zeros([BC, BC], dtype=tl.float32)
            b_Akk33 = tl.zeros([BC, BC], dtype=tl.float32)
            for i_k in range(tl.cdiv(K, BK)):
                o_k = i_k * BK + tl.arange(0, BK)
                m_k = o_k < K
                m_3 = m_tc3[:, None] & m_k[None, :]
                b_q3 = tl.load(q + (i_tc3 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_3, other=0.0)
                b_k3 = tl.load(k + (i_tc3 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_3, other=0.0)
                b_g3 = tl.load(g + (i_tc3 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_3, other=0.0).to(tl.float32)
                b_b3 = tl.load(b + (i_tc3 + o_i)[:, None] * sb_t_i32 + o_k[None, :], mask=m_3, other=0.0)
                if FUSE_BW_SIGMOID:
                    b_b3 = B_SCALE * tl.sigmoid(b_b3.to(tl.float32))
                b_gn3 = tl.load(g + i_tc3 * H * K + o_k, mask=m_k, other=0.0).to(tl.float32)

                b_dm3 = b_g3 - b_gn3[None, :]
                b_gqn3 = tl.where(m_tc3[:, None], exp2(b_dm3), 0.0)
                b_qg3 = b_q3.to(tl.float32) * b_gqn3
                b_bkg3 = (b_b3.to(tl.float32) * b_k3.to(tl.float32)) * b_gqn3
                b_kgt3 = tl.trans(b_k3.to(tl.float32) * tl.where(m_tc3[:, None], exp2(-b_dm3) * scale_neg, 0.0))
                b_Aqk33 = tl.dot(b_qg3 * scale_pos, b_kgt3, b_Aqk33, input_precision=FWD_SAFE_GATE_DOT_PRECISION)
                b_Akk33 = tl.dot(b_bkg3 * scale_pos, b_kgt3, b_Akk33, input_precision=FWD_SAFE_GATE_DOT_PRECISION)

                m_2 = m_tc2[:, None] & m_k[None, :]
                b_k2 = tl.load(k + (i_tc2 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_2, other=0.0).to(tl.float32)
                b_g2 = tl.load(g + (i_tc2 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_2, other=0.0).to(tl.float32)
                b_kgt2 = tl.trans(b_k2 * exp2(b_gn3[None, :] - b_g2))

                m_1 = m_tc1[:, None] & m_k[None, :]
                b_k1 = tl.load(k + (i_tc1 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_1, other=0.0).to(tl.float32)
                b_g1 = tl.load(g + (i_tc1 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_1, other=0.0).to(tl.float32)
                b_kgt1 = tl.trans(b_k1 * exp2(b_gn3[None, :] - b_g1))

                m_0 = m_tc0[:, None] & m_k[None, :]
                b_k0 = tl.load(k + (i_tc0 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_0, other=0.0).to(tl.float32)
                b_g0 = tl.load(g + (i_tc0 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_0, other=0.0).to(tl.float32)
                b_kgt0 = tl.trans(b_k0 * exp2(b_gn3[None, :] - b_g0))

                if USE_BF16_DOT:
                    b_qg3_bf = b_qg3.to(tl.bfloat16)
                    b_bkg3_bf = b_bkg3.to(tl.bfloat16)
                    b_kgt2_bf = b_kgt2.to(tl.bfloat16)
                    b_kgt1_bf = b_kgt1.to(tl.bfloat16)
                    b_kgt0_bf = b_kgt0.to(tl.bfloat16)
                    b_Aqk32 = tl.dot(b_qg3_bf, b_kgt2_bf, b_Aqk32)
                    b_Akk32 = tl.dot(b_bkg3_bf, b_kgt2_bf, b_Akk32)
                    b_Aqk31 = tl.dot(b_qg3_bf, b_kgt1_bf, b_Aqk31)
                    b_Akk31 = tl.dot(b_bkg3_bf, b_kgt1_bf, b_Akk31)
                    b_Aqk30 = tl.dot(b_qg3_bf, b_kgt0_bf, b_Aqk30)
                    b_Akk30 = tl.dot(b_bkg3_bf, b_kgt0_bf, b_Akk30)
                else:
                    b_Aqk32 = tl.dot(b_qg3, b_kgt2, b_Aqk32)
                    b_Akk32 = tl.dot(b_bkg3, b_kgt2, b_Akk32)
                    b_Aqk31 = tl.dot(b_qg3, b_kgt1, b_Aqk31)
                    b_Akk31 = tl.dot(b_bkg3, b_kgt1, b_Akk31)
                    b_Aqk30 = tl.dot(b_qg3, b_kgt0, b_Aqk30)
                    b_Akk30 = tl.dot(b_bkg3, b_kgt0, b_Akk30)

            tl.store(Aqk + (i_tc3 + o_i)[:, None] * (H * BT) + o_i[None, :], (b_Aqk30 * scale).to(Aqk.dtype.element_ty), mask=m_tc3[:, None] & (o_i[None, :] < BT))
            tl.store(Aqk + (i_tc3 + o_i)[:, None] * (H * BT) + (BC + o_i)[None, :], (b_Aqk31 * scale).to(Aqk.dtype.element_ty), mask=m_tc3[:, None] & ((BC + o_i)[None, :] < BT))
            tl.store(Aqk + (i_tc3 + o_i)[:, None] * (H * BT) + (2 * BC + o_i)[None, :], (b_Aqk32 * scale).to(Aqk.dtype.element_ty), mask=m_tc3[:, None] & ((2 * BC + o_i)[None, :] < BT))
            tl.store(Aqk + (i_tc3 + o_i)[:, None] * (H * BT) + (3 * BC + o_i)[None, :], tl.where(m_tril, b_Aqk33 * scale, 0.0).to(Aqk.dtype.element_ty), mask=m_tc3[:, None] & ((3 * BC + o_i)[None, :] < BT))

            b_Ai33 = tl.where(m_tril, _invert_diag_block_16(b_Akk33, m_tc3, o_i, m_I, BC), 0.0)
            tl.store(Akk + (i_tc3 + o_i)[:, None] * (H * BT) + (3 * BC + o_i)[None, :], b_Ai33.to(Akk.dtype.element_ty), mask=m_tc3[:, None] & ((3 * BC + o_i)[None, :] < BT))

            b_Ai22_r = tl.load(Akk + (i_tc2 + o_i)[:, None] * (H * BT) + (2 * BC + o_i)[None, :], mask=m_tc2[:, None] & ((2 * BC + o_i)[None, :] < BT), other=0.0)
            if USE_BF16_DOT:
                b_Ai33_bf = b_Ai33.to(tl.bfloat16)
                b_M32 = tl.dot(b_Ai33_bf, b_Akk32.to(tl.bfloat16)).to(tl.bfloat16)
                b_Ai32 = -tl.dot(b_M32, b_Ai22_r.to(tl.bfloat16))
                b_M31 = tl.dot(b_Ai33_bf, b_Akk31.to(tl.bfloat16)).to(tl.bfloat16)
                b_M30 = tl.dot(b_Ai33_bf, b_Akk30.to(tl.bfloat16)).to(tl.bfloat16)
            else:
                b_Ai33_f = b_Ai33.to(tl.float32)
                b_M32 = tl.dot(b_Ai33_f, b_Akk32, input_precision=SOLVE_TRIL_DOT_PRECISION)
                b_Ai32 = -tl.dot(b_M32, b_Ai22_r.to(tl.float32), input_precision=SOLVE_TRIL_DOT_PRECISION)
                b_M31 = tl.dot(b_Ai33_f, b_Akk31, input_precision=SOLVE_TRIL_DOT_PRECISION)
                b_M30 = tl.dot(b_Ai33_f, b_Akk30, input_precision=SOLVE_TRIL_DOT_PRECISION)
            tl.store(Akk + (i_tc3 + o_i)[:, None] * (H * BT) + (2 * BC + o_i)[None, :], b_Ai32.to(Akk.dtype.element_ty), mask=m_tc3[:, None] & ((2 * BC + o_i)[None, :] < BT))

            b_Ai11_r = tl.load(Akk + (i_tc1 + o_i)[:, None] * (H * BT) + (BC + o_i)[None, :], mask=m_tc1[:, None] & ((BC + o_i)[None, :] < BT), other=0.0)
            b_Ai21_r = tl.load(Akk + (i_tc2 + o_i)[:, None] * (H * BT) + (BC + o_i)[None, :], mask=m_tc2[:, None] & ((BC + o_i)[None, :] < BT), other=0.0)
            if USE_BF16_DOT:
                b_Ai31 = -tl.dot(b_M31, b_Ai11_r.to(tl.bfloat16)) - tl.dot(b_M32, b_Ai21_r.to(tl.bfloat16))
            else:
                b_Ai31 = -tl.dot(b_M31, b_Ai11_r.to(tl.float32), input_precision=SOLVE_TRIL_DOT_PRECISION) - tl.dot(b_M32, b_Ai21_r.to(tl.float32), input_precision=SOLVE_TRIL_DOT_PRECISION)
            tl.store(Akk + (i_tc3 + o_i)[:, None] * (H * BT) + (BC + o_i)[None, :], b_Ai31.to(Akk.dtype.element_ty), mask=m_tc3[:, None] & ((BC + o_i)[None, :] < BT))

            b_Ai00_r = tl.load(Akk + (i_tc0 + o_i)[:, None] * (H * BT) + o_i[None, :], mask=m_tc0[:, None] & (o_i[None, :] < BT), other=0.0)
            b_Ai10_r = tl.load(Akk + (i_tc1 + o_i)[:, None] * (H * BT) + o_i[None, :], mask=m_tc1[:, None] & (o_i[None, :] < BT), other=0.0)
            b_Ai20_r = tl.load(Akk + (i_tc2 + o_i)[:, None] * (H * BT) + o_i[None, :], mask=m_tc2[:, None] & (o_i[None, :] < BT), other=0.0)
            if USE_BF16_DOT:
                b_Ai30 = -tl.dot(b_M30, b_Ai00_r.to(tl.bfloat16)) - tl.dot(b_M31, b_Ai10_r.to(tl.bfloat16)) - tl.dot(b_M32, b_Ai20_r.to(tl.bfloat16))
            else:
                b_Ai30 = -tl.dot(b_M30, b_Ai00_r.to(tl.float32), input_precision=SOLVE_TRIL_DOT_PRECISION) - tl.dot(b_M31, b_Ai10_r.to(tl.float32), input_precision=SOLVE_TRIL_DOT_PRECISION) - tl.dot(b_M32, b_Ai20_r.to(tl.float32), input_precision=SOLVE_TRIL_DOT_PRECISION)
            tl.store(Akk + (i_tc3 + o_i)[:, None] * (H * BT) + o_i[None, :], b_Ai30.to(Akk.dtype.element_ty), mask=m_tc3[:, None] & (o_i[None, :] < BT))
        else:
            b_Aqk32 = tl.zeros([BC, BC], dtype=tl.float32)
            b_Akk32 = tl.zeros([BC, BC], dtype=tl.float32)
            b_Aqk33 = tl.zeros([BC, BC], dtype=tl.float32)
            b_Akk33 = tl.zeros([BC, BC], dtype=tl.float32)
            for i_k in range(tl.cdiv(K, BK)):
                o_k = i_k * BK + tl.arange(0, BK)
                m_k = o_k < K
                m_3 = m_tc3[:, None] & m_k[None, :]
                b_g3 = tl.load(g + (i_tc3 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_3, other=0.0).to(tl.float32)
                b_gn3 = tl.load(g + i_tc3 * H * K + o_k, mask=m_k, other=0.0).to(tl.float32)
                b_dm3 = b_g3 - b_gn3[None, :]
                b_gqn3 = tl.where(m_tc3[:, None], exp2(b_dm3), 0.0)
                b_gk3 = tl.where(m_tc3[:, None], exp2(-b_dm3) * scale_neg, 0.0)
                b_k3 = tl.load(k + (i_tc3 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_3, other=0.0)
                b_kgt3 = tl.trans(b_k3.to(tl.float32) * b_gk3)
                b_b3 = tl.load(b + (i_tc3 + o_i)[:, None] * sb_t_i32 + o_k[None, :], mask=m_3, other=0.0)
                if FUSE_BW_SIGMOID:
                    b_b3 = B_SCALE * tl.sigmoid(b_b3.to(tl.float32))
                b_bkg3 = (b_b3.to(tl.float32) * b_k3.to(tl.float32)) * b_gqn3
                b_Akk33 = tl.dot(b_bkg3 * scale_pos, b_kgt3, b_Akk33, input_precision=FWD_SAFE_GATE_DOT_PRECISION)
                b_q3 = tl.load(q + (i_tc3 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_3, other=0.0)
                b_qg3 = b_q3.to(tl.float32) * b_gqn3
                b_Aqk33 = tl.dot(b_qg3 * scale_pos, b_kgt3, b_Aqk33, input_precision=FWD_SAFE_GATE_DOT_PRECISION)

                m_2 = m_tc2[:, None] & m_k[None, :]
                if USE_BF16_DOT:
                    b_qg3_bf = b_qg3.to(tl.bfloat16)
                    b_bkg3_bf = b_bkg3.to(tl.bfloat16)
                    b_k2 = tl.load(k + (i_tc2 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_2, other=0.0).to(tl.float32)
                    b_g2 = tl.load(g + (i_tc2 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_2, other=0.0).to(tl.float32)
                    b_kgt2_bf = tl.trans(b_k2 * exp2(b_gn3[None, :] - b_g2)).to(tl.bfloat16)
                    b_Aqk32 = tl.dot(b_qg3_bf, b_kgt2_bf, b_Aqk32)
                    b_Akk32 = tl.dot(b_bkg3_bf, b_kgt2_bf, b_Akk32)
                else:
                    b_k2 = tl.load(k + (i_tc2 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_2, other=0.0).to(tl.float32)
                    b_g2 = tl.load(g + (i_tc2 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_2, other=0.0).to(tl.float32)
                    b_kgt2 = tl.trans(b_k2 * exp2(b_gn3[None, :] - b_g2))
                    b_Aqk32 = tl.dot(b_qg3, b_kgt2, b_Aqk32)
                    b_Akk32 = tl.dot(b_bkg3, b_kgt2, b_Akk32)

            tl.store(Aqk + (i_tc3 + o_i)[:, None] * (H * BT) + (2 * BC + o_i)[None, :], (b_Aqk32 * scale).to(Aqk.dtype.element_ty), mask=m_tc3[:, None] & ((2 * BC + o_i)[None, :] < BT))
            tl.store(Aqk + (i_tc3 + o_i)[:, None] * (H * BT) + (3 * BC + o_i)[None, :], tl.where(m_tril, b_Aqk33 * scale, 0.0).to(Aqk.dtype.element_ty), mask=m_tc3[:, None] & ((3 * BC + o_i)[None, :] < BT))

            b_Ai33 = tl.where(m_tril, _invert_diag_block_16(b_Akk33, m_tc3, o_i, m_I, BC), 0.0)
            b_Ai22_r = tl.load(Akk + (i_tc2 + o_i)[:, None] * (H * BT) + (2 * BC + o_i)[None, :], mask=m_tc2[:, None] & ((2 * BC + o_i)[None, :] < BT), other=0.0)
            if USE_BF16_DOT:
                b_M32 = tl.dot(b_Ai33.to(tl.bfloat16), b_Akk32.to(tl.bfloat16)).to(tl.bfloat16)
                b_Ai32 = -tl.dot(b_M32, b_Ai22_r.to(tl.bfloat16))
            else:
                b_M32 = tl.dot(b_Ai33, b_Akk32, input_precision=SOLVE_TRIL_DOT_PRECISION)
                b_Ai32 = -tl.dot(b_M32, b_Ai22_r.to(tl.float32), input_precision=SOLVE_TRIL_DOT_PRECISION)
            tl.store(Akk + (i_tc3 + o_i)[:, None] * (H * BT) + (2 * BC + o_i)[None, :], b_Ai32.to(Akk.dtype.element_ty), mask=m_tc3[:, None] & ((2 * BC + o_i)[None, :] < BT))
            tl.store(Akk + (i_tc3 + o_i)[:, None] * (H * BT) + (3 * BC + o_i)[None, :], b_Ai33.to(Akk.dtype.element_ty), mask=m_tc3[:, None] & ((3 * BC + o_i)[None, :] < BT))

            b_Aqk30 = tl.zeros([BC, BC], dtype=tl.float32)
            b_Akk30 = tl.zeros([BC, BC], dtype=tl.float32)
            b_Aqk31 = tl.zeros([BC, BC], dtype=tl.float32)
            b_Akk31 = tl.zeros([BC, BC], dtype=tl.float32)
            for i_k in range(tl.cdiv(K, BK)):
                o_k = i_k * BK + tl.arange(0, BK)
                m_k = o_k < K
                m_3 = m_tc3[:, None] & m_k[None, :]
                b_g3 = tl.load(g + (i_tc3 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_3, other=0.0).to(tl.float32)
                b_gn3 = tl.load(g + i_tc3 * H * K + o_k, mask=m_k, other=0.0).to(tl.float32)
                b_gqn3 = tl.where(m_tc3[:, None], exp2(b_g3 - b_gn3[None, :]), 0.0)
                b_k3 = tl.load(k + (i_tc3 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_3, other=0.0).to(tl.float32)
                b_b3 = tl.load(b + (i_tc3 + o_i)[:, None] * sb_t_i32 + o_k[None, :], mask=m_3, other=0.0).to(tl.float32)
                if FUSE_BW_SIGMOID:
                    b_b3 = B_SCALE * tl.sigmoid(b_b3)
                b_bkg3 = (b_b3 * b_k3) * b_gqn3
                b_q3 = tl.load(q + (i_tc3 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_3, other=0.0).to(tl.float32)
                b_qg3 = b_q3 * b_gqn3

                m_1 = m_tc1[:, None] & m_k[None, :]
                m_0 = m_tc0[:, None] & m_k[None, :]
                if USE_BF16_DOT:
                    b_qg3_bf = b_qg3.to(tl.bfloat16)
                    b_bkg3_bf = b_bkg3.to(tl.bfloat16)
                    b_k1 = tl.load(k + (i_tc1 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_1, other=0.0).to(tl.float32)
                    b_g1 = tl.load(g + (i_tc1 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_1, other=0.0).to(tl.float32)
                    b_kgt1_bf = tl.trans(b_k1 * exp2(b_gn3[None, :] - b_g1)).to(tl.bfloat16)
                    b_Aqk31 = tl.dot(b_qg3_bf, b_kgt1_bf, b_Aqk31)
                    b_Akk31 = tl.dot(b_bkg3_bf, b_kgt1_bf, b_Akk31)

                    b_k0 = tl.load(k + (i_tc0 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_0, other=0.0).to(tl.float32)
                    b_g0 = tl.load(g + (i_tc0 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_0, other=0.0).to(tl.float32)
                    b_kgt0_bf = tl.trans(b_k0 * exp2(b_gn3[None, :] - b_g0)).to(tl.bfloat16)
                    b_Aqk30 = tl.dot(b_qg3_bf, b_kgt0_bf, b_Aqk30)
                    b_Akk30 = tl.dot(b_bkg3_bf, b_kgt0_bf, b_Akk30)
                else:
                    b_k1 = tl.load(k + (i_tc1 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_1, other=0.0).to(tl.float32)
                    b_g1 = tl.load(g + (i_tc1 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_1, other=0.0).to(tl.float32)
                    b_kgt1 = tl.trans(b_k1 * exp2(b_gn3[None, :] - b_g1))
                    b_Aqk31 = tl.dot(b_qg3, b_kgt1, b_Aqk31)
                    b_Akk31 = tl.dot(b_bkg3, b_kgt1, b_Akk31)

                    b_k0 = tl.load(k + (i_tc0 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_0, other=0.0).to(tl.float32)
                    b_g0 = tl.load(g + (i_tc0 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_0, other=0.0).to(tl.float32)
                    b_kgt0 = tl.trans(b_k0 * exp2(b_gn3[None, :] - b_g0))
                    b_Aqk30 = tl.dot(b_qg3, b_kgt0, b_Aqk30)
                    b_Akk30 = tl.dot(b_bkg3, b_kgt0, b_Akk30)

            tl.store(Aqk + (i_tc3 + o_i)[:, None] * (H * BT) + o_i[None, :], (b_Aqk30 * scale).to(Aqk.dtype.element_ty), mask=m_tc3[:, None] & (o_i[None, :] < BT))
            tl.store(Aqk + (i_tc3 + o_i)[:, None] * (H * BT) + (BC + o_i)[None, :], (b_Aqk31 * scale).to(Aqk.dtype.element_ty), mask=m_tc3[:, None] & ((BC + o_i)[None, :] < BT))

            b_Ai33_r = tl.load(Akk + (i_tc3 + o_i)[:, None] * (H * BT) + (3 * BC + o_i)[None, :], mask=m_tc3[:, None] & ((3 * BC + o_i)[None, :] < BT), other=0.0)
            if USE_BF16_DOT:
                b_Ai33_bf = b_Ai33_r.to(tl.bfloat16)
                b_M31 = tl.dot(b_Ai33_bf, b_Akk31.to(tl.bfloat16)).to(tl.bfloat16)
                b_Ai11_r = tl.load(Akk + (i_tc1 + o_i)[:, None] * (H * BT) + (BC + o_i)[None, :], mask=m_tc1[:, None] & ((BC + o_i)[None, :] < BT), other=0.0).to(tl.bfloat16)
                b_Ai21_r = tl.load(Akk + (i_tc2 + o_i)[:, None] * (H * BT) + (BC + o_i)[None, :], mask=m_tc2[:, None] & ((BC + o_i)[None, :] < BT), other=0.0).to(tl.bfloat16)
                b_Ai31 = -tl.dot(b_M31, b_Ai11_r) - tl.dot(b_M32, b_Ai21_r)
                tl.store(Akk + (i_tc3 + o_i)[:, None] * (H * BT) + (BC + o_i)[None, :], b_Ai31.to(Akk.dtype.element_ty), mask=m_tc3[:, None] & ((BC + o_i)[None, :] < BT))
                b_Ai10_r = tl.load(Akk + (i_tc1 + o_i)[:, None] * (H * BT) + o_i[None, :], mask=m_tc1[:, None] & (o_i[None, :] < BT), other=0.0).to(tl.bfloat16)
                b_Ai20_r = tl.load(Akk + (i_tc2 + o_i)[:, None] * (H * BT) + o_i[None, :], mask=m_tc2[:, None] & (o_i[None, :] < BT), other=0.0).to(tl.bfloat16)
                b_Ai30 = -tl.dot(b_M31, b_Ai10_r) - tl.dot(b_M32, b_Ai20_r)
                b_M30 = tl.dot(b_Ai33_bf, b_Akk30.to(tl.bfloat16)).to(tl.bfloat16)
                b_Ai00_r = tl.load(Akk + (i_tc0 + o_i)[:, None] * (H * BT) + o_i[None, :], mask=m_tc0[:, None] & (o_i[None, :] < BT), other=0.0).to(tl.bfloat16)
                b_Ai30 = b_Ai30 - tl.dot(b_M30, b_Ai00_r)
            else:
                b_Ai33_f = b_Ai33_r.to(tl.float32)
                b_M31 = tl.dot(b_Ai33_f, b_Akk31, input_precision=SOLVE_TRIL_DOT_PRECISION)
                b_Ai11_r = tl.load(Akk + (i_tc1 + o_i)[:, None] * (H * BT) + (BC + o_i)[None, :], mask=m_tc1[:, None] & ((BC + o_i)[None, :] < BT), other=0.0).to(tl.float32)
                b_Ai21_r = tl.load(Akk + (i_tc2 + o_i)[:, None] * (H * BT) + (BC + o_i)[None, :], mask=m_tc2[:, None] & ((BC + o_i)[None, :] < BT), other=0.0).to(tl.float32)
                b_Ai31 = -tl.dot(b_M31, b_Ai11_r, input_precision=SOLVE_TRIL_DOT_PRECISION) - tl.dot(b_M32, b_Ai21_r, input_precision=SOLVE_TRIL_DOT_PRECISION)
                tl.store(Akk + (i_tc3 + o_i)[:, None] * (H * BT) + (BC + o_i)[None, :], b_Ai31.to(Akk.dtype.element_ty), mask=m_tc3[:, None] & ((BC + o_i)[None, :] < BT))
                b_Ai10_r = tl.load(Akk + (i_tc1 + o_i)[:, None] * (H * BT) + o_i[None, :], mask=m_tc1[:, None] & (o_i[None, :] < BT), other=0.0).to(tl.float32)
                b_Ai20_r = tl.load(Akk + (i_tc2 + o_i)[:, None] * (H * BT) + o_i[None, :], mask=m_tc2[:, None] & (o_i[None, :] < BT), other=0.0).to(tl.float32)
                b_Ai30 = -tl.dot(b_M31, b_Ai10_r, input_precision=SOLVE_TRIL_DOT_PRECISION) - tl.dot(b_M32, b_Ai20_r, input_precision=SOLVE_TRIL_DOT_PRECISION)
                b_M30 = tl.dot(b_Ai33_f, b_Akk30, input_precision=SOLVE_TRIL_DOT_PRECISION)
                b_Ai00_r = tl.load(Akk + (i_tc0 + o_i)[:, None] * (H * BT) + o_i[None, :], mask=m_tc0[:, None] & (o_i[None, :] < BT), other=0.0).to(tl.float32)
                b_Ai30 = b_Ai30 - tl.dot(b_M30, b_Ai00_r, input_precision=SOLVE_TRIL_DOT_PRECISION)
            tl.store(Akk + (i_tc3 + o_i)[:, None] * (H * BT) + o_i[None, :], b_Ai30.to(Akk.dtype.element_ty), mask=m_tc3[:, None] & (o_i[None, :] < BT))

    # --- Phase 2: Fused WY recompute (u, w, qg, kg) using L1/L2-hot Akk, q, k, b, g ---
    # Compute Phase-2 base pointers here so zero Phase-2 pointers occupy registers during Phase 1!
    last_loc = tl.minimum(BT, t_rem) - 1
    base_v = ((bos + t0) * H + i_h) * V
    v += base_v
    w_gate += i_b * sw_b.to(tl.int64) + t0 * sw_t.to(tl.int64) + i_h * V
    sw_t_i32 = sw_t.to(tl.int32)
    u_wy += base_v
    w_wy += base_k
    qg += base_k
    kg += base_k

    o_t_loc = tl.arange(0, BT)
    m_t_loc = o_t_loc < t_rem
    m_A_loc = m_t_loc[:, None] & (o_t_loc[None, :] < BT)
    b_A = tl.load(Akk + o_t_loc[:, None] * (H * BT) + o_t_loc[None, :], mask=m_A_loc, other=0.0)

    for i_v in range(tl.cdiv(V, BV)):
        o_v = i_v * BV + tl.arange(0, BV)
        m_v = m_t_loc[:, None] & (o_v[None, :] < V)
        v_off = o_t_loc[:, None] * (H * V) + o_v[None, :]
        b_v = tl.load(v + v_off, mask=m_v, other=0.0)
        b_wg = tl.load(w_gate + o_t_loc[:, None] * sw_t_i32 + o_v[None, :], mask=m_v, other=0.0)
        if FUSE_BW_SIGMOID:
            b_wg = tl.sigmoid(b_wg.to(tl.float32))
            b_vb = (b_v.to(tl.float32) * b_wg).to(b_v.dtype)
        else:
            b_vb = (b_v * b_wg).to(b_v.dtype)
        b_u = tl.dot(b_A, b_vb)
        tl.store(u_wy + v_off, b_u.to(u_wy.dtype.element_ty), mask=m_v)

    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = o_k < K
        m_kk = m_t_loc[:, None] & m_k[None, :]
        k_off = o_t_loc[:, None] * (H * K) + o_k[None, :]
        b_k = tl.load(k + k_off, mask=m_kk, other=0.0)
        b_b = tl.load(b + o_t_loc[:, None] * sb_t_i32 + o_k[None, :], mask=m_kk, other=0.0)
        if FUSE_BW_SIGMOID:
            b_b = B_SCALE * tl.sigmoid(b_b.to(tl.float32))
            b_kb = b_k.to(tl.float32) * b_b
        else:
            b_kb = b_k * b_b
        b_gk = tl.load(g + k_off, mask=m_kk, other=0.0).to(tl.float32)
        b_kbg = (b_kb * exp2(b_gk)).to(b_k.dtype)
        b_w = tl.dot(b_A, b_kbg)
        tl.store(w_wy + k_off, b_w.to(w_wy.dtype.element_ty), mask=m_kk)

    # Emit qg & kg in a separate pass AFTER b_A dies so b_A ([64,64]) never overlaps q/gn/kg regs!
    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = o_k < K
        m_kk = m_t_loc[:, None] & m_k[None, :]
        k_off = o_t_loc[:, None] * (H * K) + o_k[None, :]
        b_gk = tl.load(g + k_off, mask=m_kk, other=0.0).to(tl.float32)
        b_q = tl.load(q + k_off, mask=m_kk, other=0.0)
        tl.store(qg + k_off, (b_q * exp2(b_gk)).to(qg.dtype.element_ty), mask=m_kk)

        b_k = tl.load(k + k_off, mask=m_kk, other=0.0)
        b_gn = tl.load(g + last_loc * (H * K) + o_k, mask=m_k, other=0.0).to(tl.float32)
        b_kg = b_k * tl.where(m_t_loc[:, None], exp2(b_gn[None, :] - b_gk), 0.0)
        tl.store(kg + k_off, b_kg.to(kg.dtype.element_ty), mask=m_kk)


@triton.heuristics({
    'USE_LOWER_BOUND': lambda args: args['lower_bound'] is not None,
    'HAS_BIAS': lambda args: args['dt_bias'] is not None,
})
@fla_cache_autotune(
    configs=[
        triton.Config({}, num_warps=num_warps, num_stages=num_stages)
        for num_warps in [8]
        for num_stages in ([2, 3] if IS_NVIDIA_HOPPER else [2, 3])
    ],
    key=['BK', 'NC', 'BT', 'USE_BF16_DOT'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['B', 'T', 'NT'])
def chunk_gdn2_bwd_kernel_intra_gate_fused(
    q,
    k,
    g,
    b,
    dAqk,
    dAkk,
    dq,
    dq2,
    dk,
    dk2,
    dg,
    db,
    db2,
    g_org,
    A_log,
    dt_bias,
    dg_out,
    dA_partial,
    dbias_partial,
    lower_bound,
    B,
    T,
    NT,
    H: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BK: tl.constexpr,
    NC: tl.constexpr,
    NK: tl.constexpr,
    SAFE_GATE: tl.constexpr,
    GATE_SHIFT: tl.constexpr,
    USE_GATHER: tl.constexpr,
    USE_LOWER_BOUND: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    USE_BF16_DOT: tl.constexpr,
):
    """Wave 3-P1B: Block-level bwd_intra fused with reverse chunk-cumsum + gate backward.

    Processes sub-chunks in reverse order (i_i = NC-1 .. 0) within each BT chunk,
    carrying the reverse cumsum directly in registers across sub-chunks and fusing
    the raw gate derivative + dA/dbias chunk partial reductions. Eliminates the
    80 MiB FP32 dg2 intermediate HBM round-trip (160 MiB/call) and 14 kernel launches.
    """
    i_k, i_t = unflatten_program_id(NK)
    i_bh = tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H
    bos = i_b * T

    o_k = i_k * BK + tl.arange(0, BK)
    m_k = o_k < K
    o_i = tl.arange(0, BC)

    q += (bos * H + i_h) * K
    k += (bos * H + i_h) * K
    g += (bos * H + i_h) * K
    b += (bos * H + i_h) * K
    dAqk += (bos * H + i_h) * BT
    dAkk += (bos * H + i_h) * BT
    dq += (bos * H + i_h) * K
    dq2 += (bos * H + i_h) * K
    dk += (bos * H + i_h) * K
    dk2 += (bos * H + i_h) * K
    dg += (bos * H + i_h) * K
    db += (bos * H + i_h) * K
    db2 += (bos * H + i_h) * K
    g_org += (bos * H + i_h) * K
    dg_out += (bos * H + i_h) * K

    b_A_log = tl.load(A_log + i_h).to(tl.float32)
    b_A_exp = exp(b_A_log)
    if HAS_BIAS:
        b_bias = tl.load(dt_bias + i_h * K + o_k, mask=m_k, other=0.0).to(tl.float32)
    else:
        b_bias = tl.zeros([BK], dtype=tl.float32)

    b_carry = tl.zeros([BK], dtype=tl.float32)
    b_dbias_acc = tl.zeros([BK], dtype=tl.float32)
    b_dA_acc = tl.sum(tl.zeros([BK], dtype=tl.float32), axis=0)

    nc_eff = min(NC, tl.cdiv(T - i_t * BT, BC))
    for rev_i in range(NC):
        i_i = NC - 1 - rev_i
        i_ti = i_t * BT + i_i * BC
        if i_ti < T:
            o_c = i_ti + o_i
            m_c = o_c < T
            m_kc = m_c[:, None] & m_k[None, :]
            b_g = tl.load(g + o_c[:, None] * (H * K) + o_k[None, :], mask=m_kc, other=0.0).to(tl.float32)
            b_b = tl.load(b + o_c[:, None] * (H * K) + o_k[None, :], mask=m_kc, other=0.0)

            b_dq2 = tl.zeros([BC, BK], dtype=tl.float32)
            b_dk2 = tl.zeros([BC, BK], dtype=tl.float32)

            if i_i > 0:
                b_gn = tl.load(g + i_ti * H * K + o_k, mask=m_k, other=0.0).to(tl.float32)[None, :]
                for i_j in range(0, i_i):
                    o_j = i_t * BT + i_j * BC + o_i
                    m_j = o_j < T
                    m_jk = m_j[:, None] & m_k[None, :]
                    m_dj = m_c[:, None] & ((i_j * BC + o_i)[None, :] < BT)
                    b_kj = tl.load(k + o_j[:, None] * (H * K) + o_k[None, :], mask=m_jk, other=0.0)
                    b_gk = tl.load(g + o_j[:, None] * (H * K) + o_k[None, :], mask=m_jk, other=0.0)
                    b_kg = b_kj * exp2(b_gn - b_gk)
                    b_dAqk = tl.load(dAqk + o_c[:, None] * (H * BT) + (i_j * BC + o_i)[None, :], mask=m_dj, other=0.0)
                    b_dAkk = tl.load(dAkk + o_c[:, None] * (H * BT) + (i_j * BC + o_i)[None, :], mask=m_dj, other=0.0)
                    if USE_BF16_DOT:
                        b_kg_bf = b_kg.to(tl.bfloat16)
                        b_dq2 = tl.dot(b_dAqk.to(tl.bfloat16), b_kg_bf, b_dq2)
                        b_dk2 = tl.dot(b_dAkk.to(tl.bfloat16), b_kg_bf, b_dk2)
                    else:
                        b_dq2 = tl.dot(b_dAqk.to(tl.float32), b_kg, b_dq2)
                        b_dk2 = tl.dot(b_dAkk.to(tl.float32), b_kg, b_dk2)
                b_gqn = exp2(b_g - b_gn)
                b_dq2 *= b_gqn
                b_dk2 *= b_gqn

            b_q = tl.load(q + o_c[:, None] * (H * K) + o_k[None, :], mask=m_kc, other=0.0)
            b_k = tl.load(k + o_c[:, None] * (H * K) + o_k[None, :], mask=m_kc, other=0.0)

            if SAFE_GATE:
                if USE_GATHER:
                    b_gn_d = gather(b_g, tl.zeros([1, BK], dtype=tl.int16), axis=0)
                else:
                    b_gn_d = tl.load(g + i_ti * H * K + o_k, mask=m_k, other=0.0).to(tl.float32)[None, :]
                b_gn_d = b_gn_d - 0.5 * (BC - 1) * GATE_SHIFT
                m_dd = m_c[:, None] & ((i_i * BC + o_i)[None, :] < BT)
                b_dAqk_d = tl.load(dAqk + o_c[:, None] * (H * BT) + (i_i * BC + o_i)[None, :], mask=m_dd, other=0.0).to(tl.float32)
                b_dAkk_d = tl.load(dAkk + o_c[:, None] * (H * BT) + (i_i * BC + o_i)[None, :], mask=m_dd, other=0.0).to(tl.float32)
                m_i_d = (o_i[:, None] >= o_i[None, :]) & ((i_ti + o_i[:, None]) < T) & ((i_ti + o_i[None, :]) < T)
                m_j_d = (i_ti + o_i[:, None]) < T
                b_dAqk_d = tl.where(m_i_d, b_dAqk_d, 0.0)
                b_dAkk_d = tl.where(m_i_d, b_dAkk_d, 0.0)
                b_g_d = tl.where(m_j_d, b_g - b_gn_d, 0.0)
                exp_g_d = tl.where(m_j_d, exp2(b_g_d), 0.0)
                exp_ng_d = tl.where(m_j_d, exp2(-b_g_d), 0.0)
                b_k_exp_d = b_k * exp_ng_d
                b_dq2 += tl.dot(b_dAqk_d, b_k_exp_d, input_precision=SAFE_GATE_DOT_PRECISION) * exp_g_d
                b_dk2 += tl.dot(b_dAkk_d, b_k_exp_d, input_precision=SAFE_GATE_DOT_PRECISION) * exp_g_d
            else:
                m_dA = (i_ti + o_i) < T
                o_dA = (i_ti + o_i) * H * BT + i_i * BC
                p_kj = k + i_ti * H * K + o_k
                p_gkj = g + i_ti * H * K + o_k
                for j in range(0, min(BC, T - i_ti)):
                    b_dAqk_s = tl.load(dAqk + o_dA + j, mask=m_dA, other=0.0).to(tl.float32)
                    b_dAkk_s = tl.load(dAkk + o_dA + j, mask=m_dA, other=0.0).to(tl.float32)
                    b_kj_s = tl.load(p_kj, mask=m_k, other=0.0).to(tl.float32)
                    b_gkj_s = tl.load(p_gkj, mask=m_k, other=0.0).to(tl.float32)
                    m_i_s = o_i[:, None] >= j
                    b_gqk = exp2(b_g - b_gkj_s[None, :])
                    b_dq2 += tl.where(m_i_s, b_dAqk_s[:, None] * b_kj_s[None, :] * b_gqk, 0.0)
                    b_dk2 += tl.where(m_i_s, b_dAkk_s[:, None] * b_kj_s[None, :] * b_gqk, 0.0)
                    p_kj += H * K
                    p_gkj += H * K

            b_db_tile = b_dk2 * b_k
            b_dk2 = b_dk2 * b_b
            b_dg2 = b_q * b_dq2
            b_dq2 = b_dq2 + tl.load(dq + o_c[:, None] * (H * K) + o_k[None, :], mask=m_kc, other=0.0).to(tl.float32)
            b_db2 = b_db_tile + tl.load(db + o_c[:, None] * (H * K) + o_k[None, :], mask=m_kc, other=0.0).to(tl.float32)
            tl.store(dq2 + o_c[:, None] * (H * K) + o_k[None, :], b_dq2.to(dq2.dtype.element_ty), mask=m_kc)
            tl.store(db2 + o_c[:, None] * (H * K) + o_k[None, :], b_db2.to(db2.dtype.element_ty), mask=m_kc)

            b_dkt = tl.zeros([BC, BK], dtype=tl.float32)
            if i_i < nc_eff - 1:
                b_gn_u = tl.load(g + (min(i_ti + BC, T) - 1) * H * K + o_k, mask=m_k, other=0.0).to(tl.float32)[None, :]
                for i_j in range(i_i + 1, nc_eff):
                    o_j = i_t * BT + i_j * BC + o_i
                    m_j = o_j < T
                    m_jk = m_j[:, None] & m_k[None, :]
                    m_dj = ((i_i * BC + o_i)[:, None] < BT) & m_j[None, :]
                    b_bj = tl.load(b + o_j[:, None] * (H * K) + o_k[None, :], mask=m_jk, other=0.0)
                    b_qj = tl.load(q + o_j[:, None] * (H * K) + o_k[None, :], mask=m_jk, other=0.0)
                    b_kbj = tl.load(k + o_j[:, None] * (H * K) + o_k[None, :], mask=m_jk, other=0.0) * b_bj
                    b_gk = tl.load(g + o_j[:, None] * (H * K) + o_k[None, :], mask=m_jk, other=0.0).to(tl.float32)
                    b_dAqk_u = tl.load(dAqk + (i_i * BC + o_i)[:, None] + o_j[None, :] * (H * BT), mask=m_dj, other=0.0)
                    b_dAkk_u = tl.load(dAkk + (i_i * BC + o_i)[:, None] + o_j[None, :] * (H * BT), mask=m_dj, other=0.0)
                    b_gkn = exp2(b_gk - b_gn_u)
                    b_qg_u = b_qj * tl.where(m_j[:, None], b_gkn, 0.0)
                    b_kbg_u = b_kbj * tl.where(m_j[:, None], b_gkn, 0.0)
                    if USE_BF16_DOT:
                        b_dkt = tl.dot(b_dAqk_u.to(tl.bfloat16), b_qg_u.to(tl.bfloat16), b_dkt)
                        b_dkt = tl.dot(b_dAkk_u.to(tl.bfloat16), b_kbg_u.to(tl.bfloat16), b_dkt)
                    else:
                        b_dkt = tl.dot(b_dAqk_u.to(tl.float32), b_qg_u, b_dkt)
                        b_dkt = tl.dot(b_dAkk_u.to(tl.float32), b_kbg_u, b_dkt)
                b_dkt *= exp2(b_gn_u - b_g)

            if SAFE_GATE:
                if USE_GATHER:
                    b_gn_k = gather(b_g, tl.zeros([1, BK], dtype=tl.int16), axis=0)
                else:
                    b_gn_k = tl.load(g + i_ti * H * K + o_k, mask=m_k, other=0.0).to(tl.float32)[None, :]
                b_gn_k = b_gn_k - 0.5 * (BC - 1) * GATE_SHIFT
                m_dk = ((i_i * BC + o_i)[:, None] < BT) & m_c[None, :]
                b_dAqk_k = tl.load(dAqk + (i_i * BC + o_i)[:, None] + o_c[None, :] * (H * BT), mask=m_dk, other=0.0).to(tl.float32)
                b_dAkk_k = tl.load(dAkk + (i_i * BC + o_i)[:, None] + o_c[None, :] * (H * BT), mask=m_dk, other=0.0).to(tl.float32)
                m_i_k = (o_i[:, None] <= o_i[None, :]) & ((i_ti + o_i[:, None]) < T) & ((i_ti + o_i[None, :]) < T)
                m_j_k = (i_ti + o_i[:, None]) < T
                b_dAqk_k = tl.where(m_i_k, b_dAqk_k, 0.0)
                b_dAkk_k = tl.where(m_i_k, b_dAkk_k, 0.0)
                b_g_k = tl.where(m_j_k, b_g - b_gn_k, 0.0)
                exp_g_k = tl.where(m_j_k, exp2(b_g_k), 0.0)
                exp_ng_k = tl.where(m_j_k, exp2(-b_g_k), 0.0)
                b_dkt += tl.dot(b_dAqk_k, b_q * exp_g_k, input_precision=SAFE_GATE_DOT_PRECISION) * exp_ng_k
                b_dkt += tl.dot(b_dAkk_k, b_k * b_b * exp_g_k, input_precision=SAFE_GATE_DOT_PRECISION) * exp_ng_k
            else:
                o_dA_k = i_ti * H * BT + i_i * BC + o_i
                p_qj = q + i_ti * H * K + o_k
                p_kj = k + i_ti * H * K + o_k
                p_gkj = g + i_ti * H * K + o_k
                p_bj = b + i_ti * H * K + o_k
                for j in range(0, min(BC, T - i_ti)):
                    b_dAqk_s = tl.load(dAqk + o_dA_k + j * H * BT, mask=(i_i * BC + o_i) < BT, other=0.0).to(tl.float32)
                    b_dAkk_s = tl.load(dAkk + o_dA_k + j * H * BT, mask=(i_i * BC + o_i) < BT, other=0.0).to(tl.float32)
                    b_qj_s = tl.load(p_qj, mask=m_k, other=0.0).to(tl.float32)
                    b_kj_s = tl.load(p_kj, mask=m_k, other=0.0).to(tl.float32)
                    b_bj_s = tl.load(p_bj, mask=m_k, other=0.0).to(tl.float32)
                    b_gkj_s = tl.load(p_gkj, mask=m_k, other=0.0).to(tl.float32)
                    m_i_s = o_i[:, None] <= j
                    b_gkq = exp2(b_gkj_s[None, :] - b_g)
                    b_dkt += tl.where(m_i_s, b_dAqk_s[:, None] * b_qj_s[None, :] * b_gkq, 0.0)
                    b_dkt += tl.where(m_i_s, b_dAkk_s[:, None] * (b_kj_s * b_bj_s)[None, :] * b_gkq, 0.0)
                    p_qj += H * K
                    p_kj += H * K
                    p_gkj += H * K
                    p_bj += H * K

            b_dg2 = b_dg2 + (b_dk2 - b_dkt) * b_k + tl.load(dg + o_c[:, None] * (H * K) + o_k[None, :], mask=m_kc, other=0.0).to(tl.float32)
            b_dk2 = b_dk2 + tl.load(dk + o_c[:, None] * (H * K) + o_k[None, :], mask=m_kc, other=0.0).to(tl.float32) + b_dkt
            tl.store(dk2 + o_c[:, None] * (H * K) + o_k[None, :], b_dk2.to(dk2.dtype.element_ty), mask=m_kc)

            # In-register reverse cumsum + raw gate backward (eliminates 80 MiB dg2 round-trip)
            b_dg2 = tl.where(m_kc, b_dg2, 0.0)
            b_dyg = tl.cumsum(b_dg2, axis=0, reverse=True) + b_carry[None, :]
            b_carry = b_carry + tl.sum(b_dg2, axis=0)

            b_gorg = tl.load(g_org + o_c[:, None] * (H * K) + o_k[None, :], mask=m_kc, other=0.0).to(tl.float32)
            if HAS_BIAS:
                b_gorg = b_gorg + b_bias[None, :]
            if USE_LOWER_BOUND:
                b_sig = tl.sigmoid(b_A_exp * b_gorg)
                b_dg_out = (b_dyg * (lower_bound * b_sig * (1.0 - b_sig))) * b_A_exp
                b_dg_out = tl.where(m_kc, b_dg_out, 0.0)
                b_dA_acc = b_dA_acc + tl.sum(tl.sum(b_dg_out * b_gorg, axis=1), axis=0)
            else:
                b_neg_A = -b_A_exp
                b_yg = b_neg_A * softplus(b_gorg)
                b_dg_out = tl.where(m_kc, b_neg_A * (b_dyg * tl.sigmoid(b_gorg)), 0.0)
                b_dA_acc = b_dA_acc + tl.sum(tl.sum(tl.where(m_kc, b_dyg * b_yg, 0.0), axis=1), axis=0)

            if HAS_BIAS:
                b_dbias_acc = b_dbias_acc + tl.sum(b_dg_out, axis=0)
            tl.store(dg_out + o_c[:, None] * (H * K) + o_k[None, :], b_dg_out.to(dg_out.dtype.element_ty), mask=m_kc)

    tl.store(dA_partial + ((i_b * NK + i_k) * NT + i_t) * H + i_h, b_dA_acc)
    if HAS_BIAS:
        tl.store(dbias_partial + ((i_b * NT + i_t) * H + i_h) * K + o_k, b_dbias_acc, mask=m_k)


@triton.jit(do_not_specialize=['B', 'T', 'NT', 'sb_b', 'sb_t', 'sw_b', 'sw_t'])
def chunk_gdn2_fwd_kernel_intra_wy_persistent(
    q_ptr,
    k_ptr,
    v_ptr,
    g_org_ptr,
    b_ptr,
    w_gate_ptr,
    A_log_ptr,
    dt_bias_ptr,
    Aqk_ptr,
    Akk_ptr,
    w_wy_ptr,
    u_wy_ptr,
    qg_ptr,
    kg_ptr,
    g_last_ptr,
    g_scratch_ptr,
    Akk_scratch_ptr,
    scale,
    lower_bound,
    sb_b,
    sb_t,
    sw_b,
    sw_t,
    B,
    T,
    NT,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BK: tl.constexpr,
    BK_P2: tl.constexpr,
    BV: tl.constexpr,
    NUM_CTAS: tl.constexpr,
    GATE_SHIFT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    USE_LOWER_BOUND: tl.constexpr,
    FUSE_BW_SIGMOID: tl.constexpr,
    B_SCALE: tl.constexpr,
    SAFE_GATE_PREC: tl.constexpr,
    STORE_AKK: tl.constexpr,
    SINGLE_BATCH: tl.constexpr,
):
    """Wave 17 Axis 3A (Cand4A v3): Persistent 2*SM CTA L1-scratchpad intra_wy kernel (0 spills).

    Keeps chunk-local gate cumsum ``g`` and intermediate triangular inverse ``Akk`` in
    CTA-private L1 scratchpad buffers, outputting only compact ``g_last [B, NT, H, K]``
    and optionally skipping ``Akk`` global store on ``orig_fwd``.
    """
    pid = tl.program_id(0).to(tl.int32)
    total_tasks = (NT * H) if SINGLE_BATCH else (NT * B * H)

    g_slot = g_scratch_ptr + pid.to(tl.int64) * (BT * K)
    akk_slot = Akk_scratch_ptr + pid.to(tl.int64) * (BT * BT)

    i_tc0: tl.constexpr = 0
    i_tc1: tl.constexpr = BC
    i_tc2: tl.constexpr = 2 * BC
    i_tc3: tl.constexpr = 3 * BC
    o_i = tl.arange(0, BC)
    sb_t_i32 = sb_t.to(tl.int32)

    for task_id in tl.range(pid, total_tasks, NUM_CTAS, num_stages=1):
        if SINGLE_BATCH:
            i_b = 0
            i_t = task_id // H
            i_h = task_id % H
            bos = 0
        else:
            i_t = task_id // (B * H)
            i_bh = task_id % (B * H)
            i_b = i_bh // H
            i_h = i_bh % H
            bos = i_b * T
        t0 = i_t * BT
        t_rem = (T - t0).to(tl.int32)

        base_k = ((bos + t0).to(tl.int64) * H + i_h) * K

        # --- Phase 0: Gate cumsum -> g_scratch[pid] + in-reg g_last ---
        g_org_p = g_org_ptr + base_k
        b_A_exp = exp(tl.load(A_log_ptr + i_h).to(tl.float32))
        for i_k in tl.range(0, tl.cdiv(K, BK), num_stages=1):
            o_k = i_k * BK + tl.arange(0, BK)
            m_k = o_k < K
            if HAS_BIAS:
                b_bias = tl.load(dt_bias_ptr + i_h * K + o_k, mask=m_k, other=0.0).to(tl.float32)
            b_carry = tl.zeros([BK], dtype=tl.float32)
            for i_c in tl.range(0, 4, num_stages=1):
                o_r = i_c * BC + o_i
                m_r = o_r < t_rem
                m_rk = m_r[:, None] & m_k[None, :]
                b_gs = tl.load(g_org_p + o_r[:, None] * (H * K) + o_k[None, :], mask=m_rk, other=0.0).to(tl.float32)
                if HAS_BIAS:
                    b_gs = b_gs + b_bias[None, :]
                if USE_LOWER_BOUND:
                    b_gate = lower_bound * tl.sigmoid(b_A_exp * b_gs)
                else:
                    b_gate = -b_A_exp * softplus(b_gs)
                b_gate = tl.where(m_rk, b_gate, 0.0)
                b_cs = tl.cumsum(b_gate, axis=0) + b_carry[None, :]
                b_carry = b_carry + tl.sum(b_gate, axis=0)
                tl.store(g_slot + o_r[:, None] * K + o_k[None, :], b_cs * 1.4426950408889634, mask=m_rk)
            g_last_idx = ((i_t * H + i_h) if SINGLE_BATCH else ((i_b * NT + i_t) * H + i_h)).to(tl.int64) * K + o_k
            tl.store(g_last_ptr + g_last_idx, b_carry * 1.4426950408889634, mask=m_k)

        tl.debug_barrier()

        # --- Phase 1: Intra Aqk & Akk -> akk_slot (keep Phase-1 constants/masks localized) ---
        base_a = base_k if K == BT else ((bos + t0).to(tl.int64) * H + i_h) * BT
        q_p = q_ptr + base_k
        k_p = k_ptr + base_k
        if SINGLE_BATCH:
            b_p = b_ptr + t0.to(tl.int64) * sb_t.to(tl.int64) + i_h * K
        else:
            b_p = b_ptr + i_b.to(tl.int64) * sb_b.to(tl.int64) + t0.to(tl.int64) * sb_t.to(tl.int64) + i_h * K
        Aqk_p = Aqk_ptr + base_a

        diag_shift = 0.5 * (BC - 1) * GATE_SHIFT
        scale_pos = exp2(diag_shift)
        scale_neg = exp2(-diag_shift)
        m_tril = o_i[:, None] >= o_i[None, :]
        m_I = o_i[:, None] == o_i[None, :]
        m_tc0 = (i_tc0 + o_i) < t_rem

        # Strip 0
        b_Aqk00 = tl.zeros([BC, BC], dtype=tl.float32)
        b_Akk00 = tl.zeros([BC, BC], dtype=tl.float32)
        for i_k in range(tl.cdiv(K, BK)):
            o_k = i_k * BK + tl.arange(0, BK)
            m_k = o_k < K
            m_0 = m_tc0[:, None] & m_k[None, :]
            b_g0 = tl.load(g_slot + (i_tc0 + o_i)[:, None] * K + o_k[None, :], mask=m_0, other=0.0).to(tl.float32)
            b_gn0 = tl.load(g_slot + i_tc0 * K + o_k, mask=m_k, other=0.0).to(tl.float32)
            b_dm0 = b_g0 - b_gn0[None, :]
            b_gq0 = tl.where(m_tc0[:, None], exp2(b_dm0) * scale_pos, 0.0)
            b_gk0 = tl.where(m_tc0[:, None], exp2(-b_dm0) * scale_neg, 0.0)
            b_k0 = tl.load(k_p + (i_tc0 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_0, other=0.0)
            b_kgt0 = tl.trans(b_k0 * b_gk0)
            b_b0 = tl.load(b_p + (i_tc0 + o_i)[:, None] * sb_t_i32 + o_k[None, :], mask=m_0, other=0.0).to(tl.float32)
            if FUSE_BW_SIGMOID:
                b_b0 = B_SCALE * tl.sigmoid(b_b0)
            b_bk0 = (b_b0 * b_k0.to(tl.float32)).to(b_k0.dtype)
            b_Akk00 = tl.dot(b_bk0 * b_gq0, b_kgt0, b_Akk00, input_precision=SAFE_GATE_PREC)
            b_q0 = tl.load(q_p + (i_tc0 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_0, other=0.0)
            b_Aqk00 = tl.dot(b_q0 * b_gq0, b_kgt0, b_Aqk00, input_precision=SAFE_GATE_PREC)

        tl.store(Aqk_p + (i_tc0 + o_i)[:, None] * (H * BT) + o_i[None, :], tl.where(m_tril, b_Aqk00 * scale, 0.0).to(Aqk_p.dtype.element_ty), mask=m_tc0[:, None] & (o_i[None, :] < BT))
        b_Ai00 = tl.where(m_tril, _invert_diag_block_16(b_Akk00, m_tc0, o_i, m_I, BC), 0.0)
        tl.store(akk_slot + (i_tc0 + o_i)[:, None] * BT + o_i[None, :], b_Ai00.to(akk_slot.dtype.element_ty), mask=m_tc0[:, None] & (o_i[None, :] < BT))
        tl.store(akk_slot + (i_tc0 + o_i)[:, None] * BT + (BC + o_i)[None, :], tl.zeros([BC, BC], dtype=akk_slot.dtype.element_ty), mask=m_tc0[:, None] & ((BC + o_i)[None, :] < BT))
        tl.store(akk_slot + (i_tc0 + o_i)[:, None] * BT + (2 * BC + o_i)[None, :], tl.zeros([BC, BC], dtype=akk_slot.dtype.element_ty), mask=m_tc0[:, None] & ((2 * BC + o_i)[None, :] < BT))
        tl.store(akk_slot + (i_tc0 + o_i)[:, None] * BT + (3 * BC + o_i)[None, :], tl.zeros([BC, BC], dtype=akk_slot.dtype.element_ty), mask=m_tc0[:, None] & ((3 * BC + o_i)[None, :] < BT))
        tl.debug_barrier()

        # Strip 1
        if i_tc1 < t_rem:
            m_tc1 = (i_tc1 + o_i) < t_rem
            b_Aqk10 = tl.zeros([BC, BC], dtype=tl.float32)
            b_Akk10 = tl.zeros([BC, BC], dtype=tl.float32)
            b_Aqk11 = tl.zeros([BC, BC], dtype=tl.float32)
            b_Akk11 = tl.zeros([BC, BC], dtype=tl.float32)
            for i_k in range(tl.cdiv(K, BK)):
                o_k = i_k * BK + tl.arange(0, BK)
                m_k = o_k < K
                m_1 = m_tc1[:, None] & m_k[None, :]
                b_g1 = tl.load(g_slot + (i_tc1 + o_i)[:, None] * K + o_k[None, :], mask=m_1, other=0.0).to(tl.float32)
                b_gn1 = tl.load(g_slot + i_tc1 * K + o_k, mask=m_k, other=0.0).to(tl.float32)
                b_dm1 = b_g1 - b_gn1[None, :]
                b_gqn1 = tl.where(m_tc1[:, None], exp2(b_dm1), 0.0)
                b_gk1 = tl.where(m_tc1[:, None], exp2(-b_dm1) * scale_neg, 0.0)
                b_k1 = tl.load(k_p + (i_tc1 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_1, other=0.0)
                b_kgt1 = tl.trans(b_k1.to(tl.float32) * b_gk1)
                b_b1 = tl.load(b_p + (i_tc1 + o_i)[:, None] * sb_t_i32 + o_k[None, :], mask=m_1, other=0.0).to(tl.float32)
                if FUSE_BW_SIGMOID:
                    b_b1 = B_SCALE * tl.sigmoid(b_b1)
                b_bkg1 = (b_b1 * b_k1.to(tl.float32)) * b_gqn1
                b_Akk11 = tl.dot(b_bkg1 * scale_pos, b_kgt1, b_Akk11, input_precision=SAFE_GATE_PREC)
                b_q1 = tl.load(q_p + (i_tc1 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_1, other=0.0)
                b_qg1 = b_q1.to(tl.float32) * b_gqn1
                b_Aqk11 = tl.dot(b_qg1 * scale_pos, b_kgt1, b_Aqk11, input_precision=SAFE_GATE_PREC)

                m_0 = m_tc0[:, None] & m_k[None, :]
                b_k0 = tl.load(k_p + (i_tc0 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_0, other=0.0).to(tl.float32)
                b_g0 = tl.load(g_slot + (i_tc0 + o_i)[:, None] * K + o_k[None, :], mask=m_0, other=0.0).to(tl.float32)
                b_kgt0_bf = tl.trans(b_k0 * exp2(b_gn1[None, :] - b_g0)).to(tl.bfloat16)
                b_Aqk10 = tl.dot(b_qg1.to(tl.bfloat16), b_kgt0_bf, b_Aqk10)
                b_Akk10 = tl.dot(b_bkg1.to(tl.bfloat16), b_kgt0_bf, b_Akk10)

            tl.store(Aqk_p + (i_tc1 + o_i)[:, None] * (H * BT) + o_i[None, :], (b_Aqk10 * scale).to(Aqk_p.dtype.element_ty), mask=m_tc1[:, None] & (o_i[None, :] < BT))
            tl.store(Aqk_p + (i_tc1 + o_i)[:, None] * (H * BT) + (BC + o_i)[None, :], tl.where(m_tril, b_Aqk11 * scale, 0.0).to(Aqk_p.dtype.element_ty), mask=m_tc1[:, None] & ((BC + o_i)[None, :] < BT))

            b_Ai11 = tl.where(m_tril, _invert_diag_block_16(b_Akk11, m_tc1, o_i, m_I, BC), 0.0)
            b_Ai00_r = tl.load(akk_slot + (i_tc0 + o_i)[:, None] * BT + o_i[None, :], mask=m_tc0[:, None] & (o_i[None, :] < BT), other=0.0)
            b_Ai10 = -tl.dot(tl.dot(b_Ai11.to(tl.bfloat16), b_Akk10.to(tl.bfloat16)).to(tl.bfloat16), b_Ai00_r.to(tl.bfloat16))
            tl.store(akk_slot + (i_tc1 + o_i)[:, None] * BT + o_i[None, :], b_Ai10.to(akk_slot.dtype.element_ty), mask=m_tc1[:, None] & (o_i[None, :] < BT))
            tl.store(akk_slot + (i_tc1 + o_i)[:, None] * BT + (BC + o_i)[None, :], b_Ai11.to(akk_slot.dtype.element_ty), mask=m_tc1[:, None] & ((BC + o_i)[None, :] < BT))
            tl.store(akk_slot + (i_tc1 + o_i)[:, None] * BT + (2 * BC + o_i)[None, :], tl.zeros([BC, BC], dtype=akk_slot.dtype.element_ty), mask=m_tc1[:, None] & ((2 * BC + o_i)[None, :] < BT))
            tl.store(akk_slot + (i_tc1 + o_i)[:, None] * BT + (3 * BC + o_i)[None, :], tl.zeros([BC, BC], dtype=akk_slot.dtype.element_ty), mask=m_tc1[:, None] & ((3 * BC + o_i)[None, :] < BT))
            tl.debug_barrier()

        # Strip 2 (2-pass minimal reg peak)
        if i_tc2 < t_rem:
            m_tc1_l = (i_tc1 + o_i) < t_rem
            m_tc2 = (i_tc2 + o_i) < t_rem
            b_Aqk21 = tl.zeros([BC, BC], dtype=tl.float32)
            b_Akk21 = tl.zeros([BC, BC], dtype=tl.float32)
            b_Aqk22 = tl.zeros([BC, BC], dtype=tl.float32)
            b_Akk22 = tl.zeros([BC, BC], dtype=tl.float32)
            for i_k in range(tl.cdiv(K, BK)):
                o_k = i_k * BK + tl.arange(0, BK)
                m_k = o_k < K
                m_2 = m_tc2[:, None] & m_k[None, :]
                b_g2 = tl.load(g_slot + (i_tc2 + o_i)[:, None] * K + o_k[None, :], mask=m_2, other=0.0).to(tl.float32)
                b_gn2 = tl.load(g_slot + i_tc2 * K + o_k, mask=m_k, other=0.0).to(tl.float32)
                b_dm2 = b_g2 - b_gn2[None, :]
                b_gqn2 = tl.where(m_tc2[:, None], exp2(b_dm2), 0.0)
                b_gk2 = tl.where(m_tc2[:, None], exp2(-b_dm2) * scale_neg, 0.0)
                b_k2 = tl.load(k_p + (i_tc2 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_2, other=0.0)
                b_kgt2 = tl.trans(b_k2.to(tl.float32) * b_gk2)
                b_b2 = tl.load(b_p + (i_tc2 + o_i)[:, None] * sb_t_i32 + o_k[None, :], mask=m_2, other=0.0).to(tl.float32)
                if FUSE_BW_SIGMOID:
                    b_b2 = B_SCALE * tl.sigmoid(b_b2)
                b_bkg2 = (b_b2 * b_k2.to(tl.float32)) * b_gqn2
                b_Akk22 = tl.dot(b_bkg2 * scale_pos, b_kgt2, b_Akk22, input_precision=SAFE_GATE_PREC)
                b_q2 = tl.load(q_p + (i_tc2 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_2, other=0.0)
                b_qg2 = b_q2.to(tl.float32) * b_gqn2
                b_Aqk22 = tl.dot(b_qg2 * scale_pos, b_kgt2, b_Aqk22, input_precision=SAFE_GATE_PREC)

                m_1 = m_tc1_l[:, None] & m_k[None, :]
                b_k1 = tl.load(k_p + (i_tc1 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_1, other=0.0).to(tl.float32)
                b_g1 = tl.load(g_slot + (i_tc1 + o_i)[:, None] * K + o_k[None, :], mask=m_1, other=0.0).to(tl.float32)
                b_kgt1_bf = tl.trans(b_k1 * exp2(b_gn2[None, :] - b_g1)).to(tl.bfloat16)
                b_Aqk21 = tl.dot(b_qg2.to(tl.bfloat16), b_kgt1_bf, b_Aqk21)
                b_Akk21 = tl.dot(b_bkg2.to(tl.bfloat16), b_kgt1_bf, b_Akk21)

            tl.store(Aqk_p + (i_tc2 + o_i)[:, None] * (H * BT) + (BC + o_i)[None, :], (b_Aqk21 * scale).to(Aqk_p.dtype.element_ty), mask=m_tc2[:, None] & ((BC + o_i)[None, :] < BT))
            tl.store(Aqk_p + (i_tc2 + o_i)[:, None] * (H * BT) + (2 * BC + o_i)[None, :], tl.where(m_tril, b_Aqk22 * scale, 0.0).to(Aqk_p.dtype.element_ty), mask=m_tc2[:, None] & ((2 * BC + o_i)[None, :] < BT))

            b_Ai22 = tl.where(m_tril, _invert_diag_block_16(b_Akk22, m_tc2, o_i, m_I, BC), 0.0)
            tl.store(akk_slot + (i_tc2 + o_i)[:, None] * BT + (2 * BC + o_i)[None, :], b_Ai22.to(akk_slot.dtype.element_ty), mask=m_tc2[:, None] & ((2 * BC + o_i)[None, :] < BT))
            tl.store(akk_slot + (i_tc2 + o_i)[:, None] * BT + (3 * BC + o_i)[None, :], tl.zeros([BC, BC], dtype=akk_slot.dtype.element_ty), mask=m_tc2[:, None] & ((3 * BC + o_i)[None, :] < BT))

            b_Ai11_r = tl.load(akk_slot + (i_tc1 + o_i)[:, None] * BT + (BC + o_i)[None, :], mask=m_tc1_l[:, None] & ((BC + o_i)[None, :] < BT), other=0.0)
            b_M21 = tl.dot(b_Ai22.to(tl.bfloat16), b_Akk21.to(tl.bfloat16)).to(tl.bfloat16)
            b_Ai21 = -tl.dot(b_M21, b_Ai11_r.to(tl.bfloat16))
            tl.store(akk_slot + (i_tc2 + o_i)[:, None] * BT + (BC + o_i)[None, :], b_Ai21.to(akk_slot.dtype.element_ty), mask=m_tc2[:, None] & ((BC + o_i)[None, :] < BT))

            b_Aqk20 = tl.zeros([BC, BC], dtype=tl.float32)
            b_Akk20 = tl.zeros([BC, BC], dtype=tl.float32)
            for i_k in range(tl.cdiv(K, BK)):
                o_k = i_k * BK + tl.arange(0, BK)
                m_k = o_k < K
                m_2 = m_tc2[:, None] & m_k[None, :]
                b_q2 = tl.load(q_p + (i_tc2 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_2, other=0.0).to(tl.float32)
                b_k2 = tl.load(k_p + (i_tc2 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_2, other=0.0).to(tl.float32)
                b_g2 = tl.load(g_slot + (i_tc2 + o_i)[:, None] * K + o_k[None, :], mask=m_2, other=0.0).to(tl.float32)
                b_b2 = tl.load(b_p + (i_tc2 + o_i)[:, None] * sb_t_i32 + o_k[None, :], mask=m_2, other=0.0).to(tl.float32)
                if FUSE_BW_SIGMOID:
                    b_b2 = B_SCALE * tl.sigmoid(b_b2)
                b_gn2 = tl.load(g_slot + i_tc2 * K + o_k, mask=m_k, other=0.0).to(tl.float32)
                b_gqn2 = tl.where(m_tc2[:, None], exp2(b_g2 - b_gn2[None, :]), 0.0)
                b_qg2_bf = (b_q2 * b_gqn2).to(tl.bfloat16)
                b_bkg2_bf = ((b_b2 * b_k2) * b_gqn2).to(tl.bfloat16)
                m_0 = m_tc0[:, None] & m_k[None, :]
                b_k0 = tl.load(k_p + (i_tc0 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_0, other=0.0).to(tl.float32)
                b_g0 = tl.load(g_slot + (i_tc0 + o_i)[:, None] * K + o_k[None, :], mask=m_0, other=0.0).to(tl.float32)
                b_kgt0_bf = tl.trans(b_k0 * exp2(b_gn2[None, :] - b_g0)).to(tl.bfloat16)
                b_Aqk20 = tl.dot(b_qg2_bf, b_kgt0_bf, b_Aqk20)
                b_Akk20 = tl.dot(b_bkg2_bf, b_kgt0_bf, b_Akk20)

            tl.store(Aqk_p + (i_tc2 + o_i)[:, None] * (H * BT) + o_i[None, :], (b_Aqk20 * scale).to(Aqk_p.dtype.element_ty), mask=m_tc2[:, None] & (o_i[None, :] < BT))
            b_Ai00_r = tl.load(akk_slot + (i_tc0 + o_i)[:, None] * BT + o_i[None, :], mask=m_tc0[:, None] & (o_i[None, :] < BT), other=0.0).to(tl.bfloat16)
            b_Ai10_r = tl.load(akk_slot + (i_tc1 + o_i)[:, None] * BT + o_i[None, :], mask=m_tc1_l[:, None] & (o_i[None, :] < BT), other=0.0).to(tl.bfloat16)
            b_Ai22_r = tl.load(akk_slot + (i_tc2 + o_i)[:, None] * BT + (2 * BC + o_i)[None, :], mask=m_tc2[:, None] & ((2 * BC + o_i)[None, :] < BT), other=0.0).to(tl.bfloat16)
            b_Ai20 = -tl.dot(tl.dot(b_Ai22_r, b_Akk20.to(tl.bfloat16)).to(tl.bfloat16), b_Ai00_r) - tl.dot(b_M21, b_Ai10_r)
            tl.store(akk_slot + (i_tc2 + o_i)[:, None] * BT + o_i[None, :], b_Ai20.to(akk_slot.dtype.element_ty), mask=m_tc2[:, None] & (o_i[None, :] < BT))
            tl.debug_barrier()

        # Strip 3
        if i_tc3 < t_rem:
            m_tc1_3 = (i_tc1 + o_i) < t_rem
            m_tc2_3 = (i_tc2 + o_i) < t_rem
            m_tc3 = (i_tc3 + o_i) < t_rem
            b_Aqk32 = tl.zeros([BC, BC], dtype=tl.float32)
            b_Akk32 = tl.zeros([BC, BC], dtype=tl.float32)
            b_Aqk33 = tl.zeros([BC, BC], dtype=tl.float32)
            b_Akk33 = tl.zeros([BC, BC], dtype=tl.float32)
            for i_k in range(tl.cdiv(K, BK)):
                o_k = i_k * BK + tl.arange(0, BK)
                m_k = o_k < K
                m_3 = m_tc3[:, None] & m_k[None, :]
                b_g3 = tl.load(g_slot + (i_tc3 + o_i)[:, None] * K + o_k[None, :], mask=m_3, other=0.0).to(tl.float32)
                b_gn3 = tl.load(g_slot + i_tc3 * K + o_k, mask=m_k, other=0.0).to(tl.float32)
                b_dm3 = b_g3 - b_gn3[None, :]
                b_gqn3 = tl.where(m_tc3[:, None], exp2(b_dm3), 0.0)
                b_gk3 = tl.where(m_tc3[:, None], exp2(-b_dm3) * scale_neg, 0.0)
                b_k3 = tl.load(k_p + (i_tc3 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_3, other=0.0)
                b_kgt3 = tl.trans(b_k3.to(tl.float32) * b_gk3)
                b_b3 = tl.load(b_p + (i_tc3 + o_i)[:, None] * sb_t_i32 + o_k[None, :], mask=m_3, other=0.0).to(tl.float32)
                if FUSE_BW_SIGMOID:
                    b_b3 = B_SCALE * tl.sigmoid(b_b3)
                b_bkg3 = (b_b3 * b_k3.to(tl.float32)) * b_gqn3
                b_Akk33 = tl.dot(b_bkg3 * scale_pos, b_kgt3, b_Akk33, input_precision=SAFE_GATE_PREC)
                b_q3 = tl.load(q_p + (i_tc3 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_3, other=0.0)
                b_qg3 = b_q3.to(tl.float32) * b_gqn3
                b_Aqk33 = tl.dot(b_qg3 * scale_pos, b_kgt3, b_Aqk33, input_precision=SAFE_GATE_PREC)

                m_2 = m_tc2_3[:, None] & m_k[None, :]
                b_k2 = tl.load(k_p + (i_tc2 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_2, other=0.0).to(tl.float32)
                b_g2 = tl.load(g_slot + (i_tc2 + o_i)[:, None] * K + o_k[None, :], mask=m_2, other=0.0).to(tl.float32)
                b_kgt2_bf = tl.trans(b_k2 * exp2(b_gn3[None, :] - b_g2)).to(tl.bfloat16)
                b_Aqk32 = tl.dot(b_qg3.to(tl.bfloat16), b_kgt2_bf, b_Aqk32)
                b_Akk32 = tl.dot(b_bkg3.to(tl.bfloat16), b_kgt2_bf, b_Akk32)

            tl.store(Aqk_p + (i_tc3 + o_i)[:, None] * (H * BT) + (2 * BC + o_i)[None, :], (b_Aqk32 * scale).to(Aqk_p.dtype.element_ty), mask=m_tc3[:, None] & ((2 * BC + o_i)[None, :] < BT))
            tl.store(Aqk_p + (i_tc3 + o_i)[:, None] * (H * BT) + (3 * BC + o_i)[None, :], tl.where(m_tril, b_Aqk33 * scale, 0.0).to(Aqk_p.dtype.element_ty), mask=m_tc3[:, None] & ((3 * BC + o_i)[None, :] < BT))

            b_Ai33 = tl.where(m_tril, _invert_diag_block_16(b_Akk33, m_tc3, o_i, m_I, BC), 0.0)
            tl.store(akk_slot + (i_tc3 + o_i)[:, None] * BT + (3 * BC + o_i)[None, :], b_Ai33.to(akk_slot.dtype.element_ty), mask=m_tc3[:, None] & ((3 * BC + o_i)[None, :] < BT))

            b_Ai22_r = tl.load(akk_slot + (i_tc2 + o_i)[:, None] * BT + (2 * BC + o_i)[None, :], mask=m_tc2_3[:, None] & ((2 * BC + o_i)[None, :] < BT), other=0.0)
            b_M32 = tl.dot(b_Ai33.to(tl.bfloat16), b_Akk32.to(tl.bfloat16)).to(tl.bfloat16)
            b_Ai32 = -tl.dot(b_M32, b_Ai22_r.to(tl.bfloat16))
            tl.store(akk_slot + (i_tc3 + o_i)[:, None] * BT + (2 * BC + o_i)[None, :], b_Ai32.to(akk_slot.dtype.element_ty), mask=m_tc3[:, None] & ((2 * BC + o_i)[None, :] < BT))

            b_Aqk30 = tl.zeros([BC, BC], dtype=tl.float32)
            b_Akk30 = tl.zeros([BC, BC], dtype=tl.float32)
            b_Aqk31 = tl.zeros([BC, BC], dtype=tl.float32)
            b_Akk31 = tl.zeros([BC, BC], dtype=tl.float32)
            for i_k in range(tl.cdiv(K, BK)):
                o_k = i_k * BK + tl.arange(0, BK)
                m_k = o_k < K
                m_3 = m_tc3[:, None] & m_k[None, :]
                b_q3 = tl.load(q_p + (i_tc3 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_3, other=0.0).to(tl.float32)
                b_k3 = tl.load(k_p + (i_tc3 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_3, other=0.0).to(tl.float32)
                b_g3 = tl.load(g_slot + (i_tc3 + o_i)[:, None] * K + o_k[None, :], mask=m_3, other=0.0).to(tl.float32)
                b_b3 = tl.load(b_p + (i_tc3 + o_i)[:, None] * sb_t_i32 + o_k[None, :], mask=m_3, other=0.0).to(tl.float32)
                if FUSE_BW_SIGMOID:
                    b_b3 = B_SCALE * tl.sigmoid(b_b3)
                b_gn3 = tl.load(g_slot + i_tc3 * K + o_k, mask=m_k, other=0.0).to(tl.float32)
                b_gqn3 = tl.where(m_tc3[:, None], exp2(b_g3 - b_gn3[None, :]), 0.0)
                b_bkg3_bf = ((b_b3 * b_k3) * b_gqn3).to(tl.bfloat16)
                b_qg3_bf = (b_q3 * b_gqn3).to(tl.bfloat16)

                m_1 = m_tc1_3[:, None] & m_k[None, :]
                b_k1 = tl.load(k_p + (i_tc1 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_1, other=0.0).to(tl.float32)
                b_g1 = tl.load(g_slot + (i_tc1 + o_i)[:, None] * K + o_k[None, :], mask=m_1, other=0.0).to(tl.float32)
                b_kgt1_bf = tl.trans(b_k1 * exp2(b_gn3[None, :] - b_g1)).to(tl.bfloat16)
                b_Aqk31 = tl.dot(b_qg3_bf, b_kgt1_bf, b_Aqk31)
                b_Akk31 = tl.dot(b_bkg3_bf, b_kgt1_bf, b_Akk31)

                m_0 = m_tc0[:, None] & m_k[None, :]
                b_k0 = tl.load(k_p + (i_tc0 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_0, other=0.0).to(tl.float32)
                b_g0 = tl.load(g_slot + (i_tc0 + o_i)[:, None] * K + o_k[None, :], mask=m_0, other=0.0).to(tl.float32)
                b_kgt0_bf = tl.trans(b_k0 * exp2(b_gn3[None, :] - b_g0)).to(tl.bfloat16)
                b_Aqk30 = tl.dot(b_qg3_bf, b_kgt0_bf, b_Aqk30)
                b_Akk30 = tl.dot(b_bkg3_bf, b_kgt0_bf, b_Akk30)

            tl.store(Aqk_p + (i_tc3 + o_i)[:, None] * (H * BT) + o_i[None, :], (b_Aqk30 * scale).to(Aqk_p.dtype.element_ty), mask=m_tc3[:, None] & (o_i[None, :] < BT))
            tl.store(Aqk_p + (i_tc3 + o_i)[:, None] * (H * BT) + (BC + o_i)[None, :], (b_Aqk31 * scale).to(Aqk_p.dtype.element_ty), mask=m_tc3[:, None] & ((BC + o_i)[None, :] < BT))

            b_Ai33_r = tl.load(akk_slot + (i_tc3 + o_i)[:, None] * BT + (3 * BC + o_i)[None, :], mask=m_tc3[:, None] & ((3 * BC + o_i)[None, :] < BT), other=0.0).to(tl.bfloat16)
            b_M31 = tl.dot(b_Ai33_r, b_Akk31.to(tl.bfloat16)).to(tl.bfloat16)
            b_Ai11_r = tl.load(akk_slot + (i_tc1 + o_i)[:, None] * BT + (BC + o_i)[None, :], mask=m_tc1_3[:, None] & ((BC + o_i)[None, :] < BT), other=0.0).to(tl.bfloat16)
            b_Ai21_r = tl.load(akk_slot + (i_tc2 + o_i)[:, None] * BT + (BC + o_i)[None, :], mask=m_tc2_3[:, None] & ((BC + o_i)[None, :] < BT), other=0.0).to(tl.bfloat16)
            b_Ai31 = -tl.dot(b_M31, b_Ai11_r) - tl.dot(b_M32, b_Ai21_r)
            tl.store(akk_slot + (i_tc3 + o_i)[:, None] * BT + (BC + o_i)[None, :], b_Ai31.to(akk_slot.dtype.element_ty), mask=m_tc3[:, None] & ((BC + o_i)[None, :] < BT))

            b_Ai10_r = tl.load(akk_slot + (i_tc1 + o_i)[:, None] * BT + o_i[None, :], mask=m_tc1_3[:, None] & (o_i[None, :] < BT), other=0.0).to(tl.bfloat16)
            b_Ai20_r = tl.load(akk_slot + (i_tc2 + o_i)[:, None] * BT + o_i[None, :], mask=m_tc2_3[:, None] & (o_i[None, :] < BT), other=0.0).to(tl.bfloat16)
            b_M30 = tl.dot(b_Ai33_r, b_Akk30.to(tl.bfloat16)).to(tl.bfloat16)
            b_Ai00_r = tl.load(akk_slot + (i_tc0 + o_i)[:, None] * BT + o_i[None, :], mask=m_tc0[:, None] & (o_i[None, :] < BT), other=0.0).to(tl.bfloat16)
            b_Ai30 = -tl.dot(b_M31, b_Ai10_r) - tl.dot(b_M32, b_Ai20_r) - tl.dot(b_M30, b_Ai00_r)
            tl.store(akk_slot + (i_tc3 + o_i)[:, None] * BT + o_i[None, :], b_Ai30.to(akk_slot.dtype.element_ty), mask=m_tc3[:, None] & (o_i[None, :] < BT))
            tl.debug_barrier()

        # --- Phase 2: Fused WY recompute with decoupled BK_P2 + 4x smaller qg/kg tiles ---
        base_v = ((bos + t0).to(tl.int64) * H + i_h) * V
        v_p = v_ptr + base_v
        sw_t_i32 = sw_t.to(tl.int32)
        if SINGLE_BATCH:
            wg_p = w_gate_ptr + t0.to(tl.int64) * sw_t.to(tl.int64) + i_h * V
        else:
            wg_p = w_gate_ptr + i_b.to(tl.int64) * sw_b.to(tl.int64) + t0.to(tl.int64) * sw_t.to(tl.int64) + i_h * V
        u_p = u_wy_ptr + base_v
        w_p = w_wy_ptr + base_k

        o_t_loc = tl.arange(0, BT)
        m_t_loc = o_t_loc < t_rem
        m_A_loc = m_t_loc[:, None] & (o_t_loc[None, :] < BT)
        b_A = tl.load(akk_slot + o_t_loc[:, None] * BT + o_t_loc[None, :], mask=m_A_loc, other=0.0)
        if STORE_AKK:
            Akk_p = Akk_ptr + base_a
            tl.store(Akk_p + o_t_loc[:, None] * (H * BT) + o_t_loc[None, :], b_A.to(Akk_p.dtype.element_ty), mask=m_A_loc)

        for i_v in range(tl.cdiv(V, BV)):
            o_v = i_v * BV + tl.arange(0, BV)
            m_v = m_t_loc[:, None] & (o_v[None, :] < V)
            v_off = o_t_loc[:, None] * (H * V) + o_v[None, :]
            b_v = tl.load(v_p + v_off, mask=m_v, other=0.0)
            b_wg = tl.load(wg_p + o_t_loc[:, None] * sw_t_i32 + o_v[None, :], mask=m_v, other=0.0).to(tl.float32)
            if FUSE_BW_SIGMOID:
                b_wg = tl.sigmoid(b_wg)
            b_vb = (b_v.to(tl.float32) * b_wg).to(b_v.dtype)
            b_u = tl.dot(b_A, b_vb)
            tl.store(u_p + v_off, b_u.to(u_p.dtype.element_ty), mask=m_v)

        for i_k in range(tl.cdiv(K, BK_P2)):
            o_k = i_k * BK_P2 + tl.arange(0, BK_P2)
            m_k = o_k < K
            m_kk = m_t_loc[:, None] & m_k[None, :]
            k_off = o_t_loc[:, None] * (H * K) + o_k[None, :]
            b_k = tl.load(k_p + k_off, mask=m_kk, other=0.0)
            b_b = tl.load(b_p + o_t_loc[:, None] * sb_t_i32 + o_k[None, :], mask=m_kk, other=0.0).to(tl.float32)
            if FUSE_BW_SIGMOID:
                b_b = B_SCALE * tl.sigmoid(b_b)
            b_gk = tl.load(g_slot + o_t_loc[:, None] * K + o_k[None, :], mask=m_kk, other=0.0).to(tl.float32)
            b_kbg = ((b_k.to(tl.float32) * b_b) * exp2(b_gk)).to(b_k.dtype)
            b_w = tl.dot(b_A, b_kbg)
            tl.store(w_p + k_off, b_w.to(w_p.dtype.element_ty), mask=m_kk)

        last_loc = tl.minimum(BT, t_rem) - 1
        qg_p = qg_ptr + base_k
        kg_p = kg_ptr + base_k
        for i_k in range(tl.cdiv(K, BK)):
            o_k = i_k * BK + tl.arange(0, BK)
            m_k = o_k < K
            b_gn = tl.load(g_slot + last_loc * K + o_k, mask=m_k, other=0.0).to(tl.float32)
            for i_c in range(4):
                o_r = i_c * BC + o_i
                m_r = o_r < t_rem
                m_rk = m_r[:, None] & m_k[None, :]
                k_off_c = o_r[:, None] * (H * K) + o_k[None, :]
                b_gk_c = tl.load(g_slot + o_r[:, None] * K + o_k[None, :], mask=m_rk, other=0.0).to(tl.float32)
                b_q_c = tl.load(q_p + k_off_c, mask=m_rk, other=0.0)
                tl.store(qg_p + k_off_c, (b_q_c * exp2(b_gk_c)).to(qg_p.dtype.element_ty), mask=m_rk)
                b_k_c = tl.load(k_p + k_off_c, mask=m_rk, other=0.0)
                b_kg_c = b_k_c * tl.where(m_r[:, None], exp2(b_gn[None, :] - b_gk_c), 0.0)
                tl.store(kg_p + k_off_c, b_kg_c.to(kg_p.dtype.element_ty), mask=m_rk)

        tl.debug_barrier()


@triton.jit(do_not_specialize=['B', 'T', 'NT', 'sb_b', 'sb_t'])
def chunk_gdn2_fwd_kernel_intra_qg_kg_kbg(
    q_ptr,
    k_ptr,
    g_org_ptr,
    b_ptr,
    A_log_ptr,
    dt_bias_ptr,
    Aqk_ptr,
    Akk_ptr,
    qg_ptr,
    kg_ptr,
    kbg_ptr,
    g_last_ptr,
    g_scratch_ptr,
    scale,
    lower_bound,
    sb_b,
    sb_t,
    B,
    T,
    NT,
    H: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BK: tl.constexpr,
    NUM_CTAS: tl.constexpr,
    GATE_SHIFT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    USE_LOWER_BOUND: tl.constexpr,
    FUSE_BW_SIGMOID: tl.constexpr,
    B_SCALE: tl.constexpr,
    SAFE_GATE_PREC: tl.constexpr,
):
    """Wave 17 Axis 3B Kernel A (Cand4B): General B>=1 persistent L1 g-scratchpad intra kernel (0 spills)."""
    pid = tl.program_id(0).to(tl.int32)
    total_tasks = NT * B * H
    g_slot = g_scratch_ptr + pid.to(tl.int64) * (BT * K)

    i_tc0: tl.constexpr = 0
    i_tc1: tl.constexpr = BC
    i_tc2: tl.constexpr = 2 * BC
    i_tc3: tl.constexpr = 3 * BC
    o_i = tl.arange(0, BC)
    diag_shift = 0.5 * (BC - 1) * GATE_SHIFT
    scale_pos = exp2(diag_shift)
    scale_neg = exp2(-diag_shift)
    sb_t_i32 = sb_t.to(tl.int32)

    for task_id in tl.range(pid, total_tasks, NUM_CTAS, num_stages=1):
        i_t = task_id // (B * H)
        i_bh = task_id % (B * H)
        i_b = i_bh // H
        i_h = i_bh % H
        t0 = i_t * BT
        bos = i_b * T
        t_rem = (T - t0).to(tl.int32)

        base_k = ((bos + t0).to(tl.int64) * H + i_h) * K
        base_a = base_k if K == BT else ((bos + t0).to(tl.int64) * H + i_h) * BT

        g_org_p = g_org_ptr + base_k
        q_p = q_ptr + base_k
        k_p = k_ptr + base_k
        b_p = b_ptr + i_b.to(tl.int64) * sb_b.to(tl.int64) + t0.to(tl.int64) * sb_t.to(tl.int64) + i_h * K
        qg_p = qg_ptr + base_k
        kg_p = kg_ptr + base_k
        kbg_p = kbg_ptr + base_k

        b_A_exp = exp(tl.load(A_log_ptr + i_h).to(tl.float32))
        for i_k in tl.range(0, tl.cdiv(K, BK), num_stages=1):
            o_k = i_k * BK + tl.arange(0, BK)
            m_k = o_k < K
            if HAS_BIAS:
                b_bias = tl.load(dt_bias_ptr + i_h * K + o_k, mask=m_k, other=0.0).to(tl.float32)
            b_carry = tl.zeros([BK], dtype=tl.float32)
            for i_c in tl.range(0, 4, num_stages=1):
                o_r = i_c * BC + o_i
                m_r = o_r < t_rem
                m_rk = m_r[:, None] & m_k[None, :]
                b_gs = tl.load(g_org_p + o_r[:, None] * (H * K) + o_k[None, :], mask=m_rk, other=0.0).to(tl.float32)
                if HAS_BIAS:
                    b_gs = b_gs + b_bias[None, :]
                if USE_LOWER_BOUND:
                    b_gate = lower_bound * tl.sigmoid(b_A_exp * b_gs)
                else:
                    b_gate = -b_A_exp * softplus(b_gs)
                b_gate = tl.where(m_rk, b_gate, 0.0)
                b_cs = tl.cumsum(b_gate, axis=0) + b_carry[None, :]
                b_carry = b_carry + tl.sum(b_gate, axis=0)
                tl.store(g_slot + o_r[:, None] * K + o_k[None, :], b_cs * 1.4426950408889634, mask=m_rk)
            b_gl = b_carry * 1.4426950408889634
            tl.store(g_last_ptr + ((i_b * NT + i_t).to(tl.int64) * H + i_h) * K + o_k, b_gl, mask=m_k)

            for i_c in tl.range(0, 4, num_stages=1):
                o_r = i_c * BC + o_i
                m_r = o_r < t_rem
                m_rk = m_r[:, None] & m_k[None, :]
                k_off = o_r[:, None] * (H * K) + o_k[None, :]
                b_g = tl.load(g_slot + o_r[:, None] * K + o_k[None, :], mask=m_rk, other=0.0).to(tl.float32)
                b_q = tl.load(q_p + k_off, mask=m_rk, other=0.0)
                b_k = tl.load(k_p + k_off, mask=m_rk, other=0.0)
                b_b = tl.load(b_p + o_r[:, None] * sb_t_i32 + o_k[None, :], mask=m_rk, other=0.0).to(tl.float32)
                if FUSE_BW_SIGMOID:
                    b_b = B_SCALE * tl.sigmoid(b_b)
                b_gk_exp = exp2(b_g)
                tl.store(qg_p + k_off, (b_q * b_gk_exp).to(qg_p.dtype.element_ty), mask=m_rk)
                tl.store(kg_p + k_off, (b_k * tl.where(m_r[:, None], exp2(b_gl[None, :] - b_g), 0.0)).to(kg_p.dtype.element_ty), mask=m_rk)
                tl.store(kbg_p + k_off, ((b_b * b_k.to(tl.float32)) * b_gk_exp).to(kbg_p.dtype.element_ty), mask=m_rk)

        tl.debug_barrier()

        Aqk_p = Aqk_ptr + base_a
        Akk_p = Akk_ptr + base_a
        m_tril = o_i[:, None] >= o_i[None, :]
        m_I = o_i[:, None] == o_i[None, :]
        m_tc0 = (i_tc0 + o_i) < t_rem
        m_tc1 = (i_tc1 + o_i) < t_rem
        m_tc2 = (i_tc2 + o_i) < t_rem
        m_tc3 = (i_tc3 + o_i) < t_rem

        b_Aqk00 = tl.zeros([BC, BC], dtype=tl.float32)
        b_Akk00 = tl.zeros([BC, BC], dtype=tl.float32)
        for i_k in range(tl.cdiv(K, BK)):
            o_k = i_k * BK + tl.arange(0, BK)
            m_k = o_k < K
            m_0 = m_tc0[:, None] & m_k[None, :]
            b_g0 = tl.load(g_slot + (i_tc0 + o_i)[:, None] * K + o_k[None, :], mask=m_0, other=0.0).to(tl.float32)
            b_gn0 = tl.load(g_slot + i_tc0 * K + o_k, mask=m_k, other=0.0).to(tl.float32)
            b_dm0 = b_g0 - b_gn0[None, :]
            b_gq0 = tl.where(m_tc0[:, None], exp2(b_dm0) * scale_pos, 0.0)
            b_gk0 = tl.where(m_tc0[:, None], exp2(-b_dm0) * scale_neg, 0.0)
            b_k0 = tl.load(k_p + (i_tc0 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_0, other=0.0)
            b_kgt0 = tl.trans(b_k0 * b_gk0)
            b_b0 = tl.load(b_p + (i_tc0 + o_i)[:, None] * sb_t_i32 + o_k[None, :], mask=m_0, other=0.0).to(tl.float32)
            if FUSE_BW_SIGMOID:
                b_b0 = B_SCALE * tl.sigmoid(b_b0)
            b_bk0 = (b_b0 * b_k0.to(tl.float32)).to(b_k0.dtype)
            b_Akk00 = tl.dot(b_bk0 * b_gq0, b_kgt0, b_Akk00, input_precision=SAFE_GATE_PREC)
            b_q0 = tl.load(q_p + (i_tc0 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_0, other=0.0)
            b_Aqk00 = tl.dot(b_q0 * b_gq0, b_kgt0, b_Aqk00, input_precision=SAFE_GATE_PREC)

        tl.store(Aqk_p + (i_tc0 + o_i)[:, None] * (H * BT) + o_i[None, :], tl.where(m_tril, b_Aqk00 * scale, 0.0).to(Aqk_p.dtype.element_ty), mask=m_tc0[:, None] & (o_i[None, :] < BT))
        b_Ai00 = tl.where(m_tril, _invert_diag_block_16(b_Akk00, m_tc0, o_i, m_I, BC), 0.0)
        tl.store(Akk_p + (i_tc0 + o_i)[:, None] * (H * BT) + o_i[None, :], b_Ai00.to(Akk_p.dtype.element_ty), mask=m_tc0[:, None] & (o_i[None, :] < BT))
        tl.store(Akk_p + (i_tc0 + o_i)[:, None] * (H * BT) + (BC + o_i)[None, :], tl.zeros([BC, BC], dtype=Akk_p.dtype.element_ty), mask=m_tc0[:, None] & ((BC + o_i)[None, :] < BT))
        tl.store(Akk_p + (i_tc0 + o_i)[:, None] * (H * BT) + (2 * BC + o_i)[None, :], tl.zeros([BC, BC], dtype=Akk_p.dtype.element_ty), mask=m_tc0[:, None] & ((2 * BC + o_i)[None, :] < BT))
        tl.store(Akk_p + (i_tc0 + o_i)[:, None] * (H * BT) + (3 * BC + o_i)[None, :], tl.zeros([BC, BC], dtype=Akk_p.dtype.element_ty), mask=m_tc0[:, None] & ((3 * BC + o_i)[None, :] < BT))
        tl.debug_barrier()

        if i_tc1 < t_rem:
            b_Aqk10 = tl.zeros([BC, BC], dtype=tl.float32)
            b_Akk10 = tl.zeros([BC, BC], dtype=tl.float32)
            b_Aqk11 = tl.zeros([BC, BC], dtype=tl.float32)
            b_Akk11 = tl.zeros([BC, BC], dtype=tl.float32)
            for i_k in range(tl.cdiv(K, BK)):
                o_k = i_k * BK + tl.arange(0, BK)
                m_k = o_k < K
                m_1 = m_tc1[:, None] & m_k[None, :]
                b_g1 = tl.load(g_slot + (i_tc1 + o_i)[:, None] * K + o_k[None, :], mask=m_1, other=0.0).to(tl.float32)
                b_gn1 = tl.load(g_slot + i_tc1 * K + o_k, mask=m_k, other=0.0).to(tl.float32)
                b_dm1 = b_g1 - b_gn1[None, :]
                b_gqn1 = tl.where(m_tc1[:, None], exp2(b_dm1), 0.0)
                b_gk1 = tl.where(m_tc1[:, None], exp2(-b_dm1) * scale_neg, 0.0)
                b_k1 = tl.load(k_p + (i_tc1 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_1, other=0.0)
                b_kgt1 = tl.trans(b_k1.to(tl.float32) * b_gk1)
                b_b1 = tl.load(b_p + (i_tc1 + o_i)[:, None] * sb_t_i32 + o_k[None, :], mask=m_1, other=0.0).to(tl.float32)
                if FUSE_BW_SIGMOID:
                    b_b1 = B_SCALE * tl.sigmoid(b_b1)
                b_bkg1 = (b_b1 * b_k1.to(tl.float32)) * b_gqn1
                b_Akk11 = tl.dot(b_bkg1 * scale_pos, b_kgt1, b_Akk11, input_precision=SAFE_GATE_PREC)
                b_q1 = tl.load(q_p + (i_tc1 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_1, other=0.0)
                b_qg1 = b_q1.to(tl.float32) * b_gqn1
                b_Aqk11 = tl.dot(b_qg1 * scale_pos, b_kgt1, b_Aqk11, input_precision=SAFE_GATE_PREC)

                m_0 = m_tc0[:, None] & m_k[None, :]
                b_k0 = tl.load(k_p + (i_tc0 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_0, other=0.0).to(tl.float32)
                b_g0 = tl.load(g_slot + (i_tc0 + o_i)[:, None] * K + o_k[None, :], mask=m_0, other=0.0).to(tl.float32)
                b_kgt0_bf = tl.trans(b_k0 * exp2(b_gn1[None, :] - b_g0)).to(tl.bfloat16)
                b_Aqk10 = tl.dot(b_qg1.to(tl.bfloat16), b_kgt0_bf, b_Aqk10)
                b_Akk10 = tl.dot(b_bkg1.to(tl.bfloat16), b_kgt0_bf, b_Akk10)

            tl.store(Aqk_p + (i_tc1 + o_i)[:, None] * (H * BT) + o_i[None, :], (b_Aqk10 * scale).to(Aqk_p.dtype.element_ty), mask=m_tc1[:, None] & (o_i[None, :] < BT))
            tl.store(Aqk_p + (i_tc1 + o_i)[:, None] * (H * BT) + (BC + o_i)[None, :], tl.where(m_tril, b_Aqk11 * scale, 0.0).to(Aqk_p.dtype.element_ty), mask=m_tc1[:, None] & ((BC + o_i)[None, :] < BT))

            b_Ai11 = tl.where(m_tril, _invert_diag_block_16(b_Akk11, m_tc1, o_i, m_I, BC), 0.0)
            b_Ai00_r = tl.load(Akk_p + (i_tc0 + o_i)[:, None] * (H * BT) + o_i[None, :], mask=m_tc0[:, None] & (o_i[None, :] < BT), other=0.0)
            b_Ai10 = -tl.dot(tl.dot(b_Ai11.to(tl.bfloat16), b_Akk10.to(tl.bfloat16)).to(tl.bfloat16), b_Ai00_r.to(tl.bfloat16))
            tl.store(Akk_p + (i_tc1 + o_i)[:, None] * (H * BT) + o_i[None, :], b_Ai10.to(Akk_p.dtype.element_ty), mask=m_tc1[:, None] & (o_i[None, :] < BT))
            tl.store(Akk_p + (i_tc1 + o_i)[:, None] * (H * BT) + (BC + o_i)[None, :], b_Ai11.to(Akk_p.dtype.element_ty), mask=m_tc1[:, None] & ((BC + o_i)[None, :] < BT))
            tl.store(Akk_p + (i_tc1 + o_i)[:, None] * (H * BT) + (2 * BC + o_i)[None, :], tl.zeros([BC, BC], dtype=Akk_p.dtype.element_ty), mask=m_tc1[:, None] & ((2 * BC + o_i)[None, :] < BT))
            tl.store(Akk_p + (i_tc1 + o_i)[:, None] * (H * BT) + (3 * BC + o_i)[None, :], tl.zeros([BC, BC], dtype=Akk_p.dtype.element_ty), mask=m_tc1[:, None] & ((3 * BC + o_i)[None, :] < BT))
            tl.debug_barrier()

        if i_tc2 < t_rem:
            b_Aqk21 = tl.zeros([BC, BC], dtype=tl.float32)
            b_Akk21 = tl.zeros([BC, BC], dtype=tl.float32)
            b_Aqk22 = tl.zeros([BC, BC], dtype=tl.float32)
            b_Akk22 = tl.zeros([BC, BC], dtype=tl.float32)
            for i_k in range(tl.cdiv(K, BK)):
                o_k = i_k * BK + tl.arange(0, BK)
                m_k = o_k < K
                m_2 = m_tc2[:, None] & m_k[None, :]
                b_g2 = tl.load(g_slot + (i_tc2 + o_i)[:, None] * K + o_k[None, :], mask=m_2, other=0.0).to(tl.float32)
                b_gn2 = tl.load(g_slot + i_tc2 * K + o_k, mask=m_k, other=0.0).to(tl.float32)
                b_dm2 = b_g2 - b_gn2[None, :]
                b_gqn2 = tl.where(m_tc2[:, None], exp2(b_dm2), 0.0)
                b_gk2 = tl.where(m_tc2[:, None], exp2(-b_dm2) * scale_neg, 0.0)
                b_k2 = tl.load(k_p + (i_tc2 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_2, other=0.0)
                b_kgt2 = tl.trans(b_k2.to(tl.float32) * b_gk2)
                b_b2 = tl.load(b_p + (i_tc2 + o_i)[:, None] * sb_t_i32 + o_k[None, :], mask=m_2, other=0.0).to(tl.float32)
                if FUSE_BW_SIGMOID:
                    b_b2 = B_SCALE * tl.sigmoid(b_b2)
                b_bkg2 = (b_b2 * b_k2.to(tl.float32)) * b_gqn2
                b_Akk22 = tl.dot(b_bkg2 * scale_pos, b_kgt2, b_Akk22, input_precision=SAFE_GATE_PREC)
                b_q2 = tl.load(q_p + (i_tc2 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_2, other=0.0)
                b_qg2 = b_q2.to(tl.float32) * b_gqn2
                b_Aqk22 = tl.dot(b_qg2 * scale_pos, b_kgt2, b_Aqk22, input_precision=SAFE_GATE_PREC)

                m_1 = m_tc1[:, None] & m_k[None, :]
                b_k1 = tl.load(k_p + (i_tc1 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_1, other=0.0).to(tl.float32)
                b_g1 = tl.load(g_slot + (i_tc1 + o_i)[:, None] * K + o_k[None, :], mask=m_1, other=0.0).to(tl.float32)
                b_kgt1_bf = tl.trans(b_k1 * exp2(b_gn2[None, :] - b_g1)).to(tl.bfloat16)
                b_Aqk21 = tl.dot(b_qg2.to(tl.bfloat16), b_kgt1_bf, b_Aqk21)
                b_Akk21 = tl.dot(b_bkg2.to(tl.bfloat16), b_kgt1_bf, b_Akk21)

            tl.store(Aqk_p + (i_tc2 + o_i)[:, None] * (H * BT) + (BC + o_i)[None, :], (b_Aqk21 * scale).to(Aqk_p.dtype.element_ty), mask=m_tc2[:, None] & ((BC + o_i)[None, :] < BT))
            tl.store(Aqk_p + (i_tc2 + o_i)[:, None] * (H * BT) + (2 * BC + o_i)[None, :], tl.where(m_tril, b_Aqk22 * scale, 0.0).to(Aqk_p.dtype.element_ty), mask=m_tc2[:, None] & ((2 * BC + o_i)[None, :] < BT))

            b_Ai22 = tl.where(m_tril, _invert_diag_block_16(b_Akk22, m_tc2, o_i, m_I, BC), 0.0)
            tl.store(Akk_p + (i_tc2 + o_i)[:, None] * (H * BT) + (2 * BC + o_i)[None, :], b_Ai22.to(Akk_p.dtype.element_ty), mask=m_tc2[:, None] & ((2 * BC + o_i)[None, :] < BT))
            tl.store(Akk_p + (i_tc2 + o_i)[:, None] * (H * BT) + (3 * BC + o_i)[None, :], tl.zeros([BC, BC], dtype=Akk_p.dtype.element_ty), mask=m_tc2[:, None] & ((3 * BC + o_i)[None, :] < BT))

            b_Ai11_r = tl.load(Akk_p + (i_tc1 + o_i)[:, None] * (H * BT) + (BC + o_i)[None, :], mask=m_tc1[:, None] & ((BC + o_i)[None, :] < BT), other=0.0)
            b_M21 = tl.dot(b_Ai22.to(tl.bfloat16), b_Akk21.to(tl.bfloat16)).to(tl.bfloat16)
            b_Ai21 = -tl.dot(b_M21, b_Ai11_r.to(tl.bfloat16))
            tl.store(Akk_p + (i_tc2 + o_i)[:, None] * (H * BT) + (BC + o_i)[None, :], b_Ai21.to(Akk_p.dtype.element_ty), mask=m_tc2[:, None] & ((BC + o_i)[None, :] < BT))

            b_Aqk20 = tl.zeros([BC, BC], dtype=tl.float32)
            b_Akk20 = tl.zeros([BC, BC], dtype=tl.float32)
            for i_k in range(tl.cdiv(K, BK)):
                o_k = i_k * BK + tl.arange(0, BK)
                m_k = o_k < K
                m_2 = m_tc2[:, None] & m_k[None, :]
                b_q2 = tl.load(q_p + (i_tc2 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_2, other=0.0).to(tl.float32)
                b_k2 = tl.load(k_p + (i_tc2 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_2, other=0.0).to(tl.float32)
                b_g2 = tl.load(g_slot + (i_tc2 + o_i)[:, None] * K + o_k[None, :], mask=m_2, other=0.0).to(tl.float32)
                b_b2 = tl.load(b_p + (i_tc2 + o_i)[:, None] * sb_t_i32 + o_k[None, :], mask=m_2, other=0.0).to(tl.float32)
                if FUSE_BW_SIGMOID:
                    b_b2 = B_SCALE * tl.sigmoid(b_b2)
                b_gn2 = tl.load(g_slot + i_tc2 * K + o_k, mask=m_k, other=0.0).to(tl.float32)
                b_gqn2 = tl.where(m_tc2[:, None], exp2(b_g2 - b_gn2[None, :]), 0.0)
                b_qg2_bf = (b_q2 * b_gqn2).to(tl.bfloat16)
                b_bkg2_bf = ((b_b2 * b_k2) * b_gqn2).to(tl.bfloat16)
                m_0 = m_tc0[:, None] & m_k[None, :]
                b_k0 = tl.load(k_p + (i_tc0 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_0, other=0.0).to(tl.float32)
                b_g0 = tl.load(g_slot + (i_tc0 + o_i)[:, None] * K + o_k[None, :], mask=m_0, other=0.0).to(tl.float32)
                b_kgt0_bf = tl.trans(b_k0 * exp2(b_gn2[None, :] - b_g0)).to(tl.bfloat16)
                b_Aqk20 = tl.dot(b_qg2_bf, b_kgt0_bf, b_Aqk20)
                b_Akk20 = tl.dot(b_bkg2_bf, b_kgt0_bf, b_Akk20)

            tl.store(Aqk_p + (i_tc2 + o_i)[:, None] * (H * BT) + o_i[None, :], (b_Aqk20 * scale).to(Aqk_p.dtype.element_ty), mask=m_tc2[:, None] & (o_i[None, :] < BT))
            b_Ai00_r = tl.load(Akk_p + (i_tc0 + o_i)[:, None] * (H * BT) + o_i[None, :], mask=m_tc0[:, None] & (o_i[None, :] < BT), other=0.0).to(tl.bfloat16)
            b_Ai10_r = tl.load(Akk_p + (i_tc1 + o_i)[:, None] * (H * BT) + o_i[None, :], mask=m_tc1[:, None] & (o_i[None, :] < BT), other=0.0).to(tl.bfloat16)
            b_Ai22_r = tl.load(Akk_p + (i_tc2 + o_i)[:, None] * (H * BT) + (2 * BC + o_i)[None, :], mask=m_tc2[:, None] & ((2 * BC + o_i)[None, :] < BT), other=0.0).to(tl.bfloat16)
            b_Ai20 = -tl.dot(tl.dot(b_Ai22_r, b_Akk20.to(tl.bfloat16)).to(tl.bfloat16), b_Ai00_r) - tl.dot(b_M21, b_Ai10_r)
            tl.store(Akk_p + (i_tc2 + o_i)[:, None] * (H * BT) + o_i[None, :], b_Ai20.to(Akk_p.dtype.element_ty), mask=m_tc2[:, None] & (o_i[None, :] < BT))
            tl.debug_barrier()

        if i_tc3 < t_rem:
            b_Aqk32 = tl.zeros([BC, BC], dtype=tl.float32)
            b_Akk32 = tl.zeros([BC, BC], dtype=tl.float32)
            b_Aqk33 = tl.zeros([BC, BC], dtype=tl.float32)
            b_Akk33 = tl.zeros([BC, BC], dtype=tl.float32)
            for i_k in range(tl.cdiv(K, BK)):
                o_k = i_k * BK + tl.arange(0, BK)
                m_k = o_k < K
                m_3 = m_tc3[:, None] & m_k[None, :]
                b_g3 = tl.load(g_slot + (i_tc3 + o_i)[:, None] * K + o_k[None, :], mask=m_3, other=0.0).to(tl.float32)
                b_gn3 = tl.load(g_slot + i_tc3 * K + o_k, mask=m_k, other=0.0).to(tl.float32)
                b_dm3 = b_g3 - b_gn3[None, :]
                b_gqn3 = tl.where(m_tc3[:, None], exp2(b_dm3), 0.0)
                b_gk3 = tl.where(m_tc3[:, None], exp2(-b_dm3) * scale_neg, 0.0)
                b_k3 = tl.load(k_p + (i_tc3 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_3, other=0.0)
                b_kgt3 = tl.trans(b_k3.to(tl.float32) * b_gk3)
                b_b3 = tl.load(b_p + (i_tc3 + o_i)[:, None] * sb_t_i32 + o_k[None, :], mask=m_3, other=0.0).to(tl.float32)
                if FUSE_BW_SIGMOID:
                    b_b3 = B_SCALE * tl.sigmoid(b_b3)
                b_bkg3 = (b_b3 * b_k3.to(tl.float32)) * b_gqn3
                b_Akk33 = tl.dot(b_bkg3 * scale_pos, b_kgt3, b_Akk33, input_precision=SAFE_GATE_PREC)
                b_q3 = tl.load(q_p + (i_tc3 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_3, other=0.0)
                b_qg3 = b_q3.to(tl.float32) * b_gqn3
                b_Aqk33 = tl.dot(b_qg3 * scale_pos, b_kgt3, b_Aqk33, input_precision=SAFE_GATE_PREC)

                m_2 = m_tc2[:, None] & m_k[None, :]
                b_k2 = tl.load(k_p + (i_tc2 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_2, other=0.0).to(tl.float32)
                b_g2 = tl.load(g_slot + (i_tc2 + o_i)[:, None] * K + o_k[None, :], mask=m_2, other=0.0).to(tl.float32)
                b_kgt2_bf = tl.trans(b_k2 * exp2(b_gn3[None, :] - b_g2)).to(tl.bfloat16)
                b_Aqk32 = tl.dot(b_qg3.to(tl.bfloat16), b_kgt2_bf, b_Aqk32)
                b_Akk32 = tl.dot(b_bkg3.to(tl.bfloat16), b_kgt2_bf, b_Akk32)

            tl.store(Aqk_p + (i_tc3 + o_i)[:, None] * (H * BT) + (2 * BC + o_i)[None, :], (b_Aqk32 * scale).to(Aqk_p.dtype.element_ty), mask=m_tc3[:, None] & ((2 * BC + o_i)[None, :] < BT))
            tl.store(Aqk_p + (i_tc3 + o_i)[:, None] * (H * BT) + (3 * BC + o_i)[None, :], tl.where(m_tril, b_Aqk33 * scale, 0.0).to(Aqk_p.dtype.element_ty), mask=m_tc3[:, None] & ((3 * BC + o_i)[None, :] < BT))

            b_Ai33 = tl.where(m_tril, _invert_diag_block_16(b_Akk33, m_tc3, o_i, m_I, BC), 0.0)
            tl.store(Akk_p + (i_tc3 + o_i)[:, None] * (H * BT) + (3 * BC + o_i)[None, :], b_Ai33.to(Akk_p.dtype.element_ty), mask=m_tc3[:, None] & ((3 * BC + o_i)[None, :] < BT))

            b_Ai22_r = tl.load(Akk_p + (i_tc2 + o_i)[:, None] * (H * BT) + (2 * BC + o_i)[None, :], mask=m_tc2[:, None] & ((2 * BC + o_i)[None, :] < BT), other=0.0)
            b_M32 = tl.dot(b_Ai33.to(tl.bfloat16), b_Akk32.to(tl.bfloat16)).to(tl.bfloat16)
            b_Ai32 = -tl.dot(b_M32, b_Ai22_r.to(tl.bfloat16))
            tl.store(Akk_p + (i_tc3 + o_i)[:, None] * (H * BT) + (2 * BC + o_i)[None, :], b_Ai32.to(Akk_p.dtype.element_ty), mask=m_tc3[:, None] & ((2 * BC + o_i)[None, :] < BT))

            b_Aqk31 = tl.zeros([BC, BC], dtype=tl.float32)
            b_Akk31 = tl.zeros([BC, BC], dtype=tl.float32)
            for i_k in range(tl.cdiv(K, BK)):
                o_k = i_k * BK + tl.arange(0, BK)
                m_k = o_k < K
                m_3 = m_tc3[:, None] & m_k[None, :]
                b_q3 = tl.load(q_p + (i_tc3 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_3, other=0.0).to(tl.float32)
                b_k3 = tl.load(k_p + (i_tc3 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_3, other=0.0).to(tl.float32)
                b_g3 = tl.load(g_slot + (i_tc3 + o_i)[:, None] * K + o_k[None, :], mask=m_3, other=0.0).to(tl.float32)
                b_b3 = tl.load(b_p + (i_tc3 + o_i)[:, None] * sb_t_i32 + o_k[None, :], mask=m_3, other=0.0).to(tl.float32)
                if FUSE_BW_SIGMOID:
                    b_b3 = B_SCALE * tl.sigmoid(b_b3)
                b_gn3 = tl.load(g_slot + i_tc3 * K + o_k, mask=m_k, other=0.0).to(tl.float32)
                b_gqn3 = tl.where(m_tc3[:, None], exp2(b_g3 - b_gn3[None, :]), 0.0)
                b_bkg3_bf = ((b_b3 * b_k3) * b_gqn3).to(tl.bfloat16)
                b_qg3_bf = (b_q3 * b_gqn3).to(tl.bfloat16)

                m_1 = m_tc1[:, None] & m_k[None, :]
                b_k1 = tl.load(k_p + (i_tc1 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_1, other=0.0).to(tl.float32)
                b_g1 = tl.load(g_slot + (i_tc1 + o_i)[:, None] * K + o_k[None, :], mask=m_1, other=0.0).to(tl.float32)
                b_kgt1_bf = tl.trans(b_k1 * exp2(b_gn3[None, :] - b_g1)).to(tl.bfloat16)
                b_Aqk31 = tl.dot(b_qg3_bf, b_kgt1_bf, b_Aqk31)
                b_Akk31 = tl.dot(b_bkg3_bf, b_kgt1_bf, b_Akk31)

            tl.store(Aqk_p + (i_tc3 + o_i)[:, None] * (H * BT) + (BC + o_i)[None, :], (b_Aqk31 * scale).to(Aqk_p.dtype.element_ty), mask=m_tc3[:, None] & ((BC + o_i)[None, :] < BT))
            b_Ai33_r = tl.load(Akk_p + (i_tc3 + o_i)[:, None] * (H * BT) + (3 * BC + o_i)[None, :], mask=m_tc3[:, None] & ((3 * BC + o_i)[None, :] < BT), other=0.0).to(tl.bfloat16)
            b_M31 = tl.dot(b_Ai33_r, b_Akk31.to(tl.bfloat16)).to(tl.bfloat16)
            b_Ai11_r = tl.load(Akk_p + (i_tc1 + o_i)[:, None] * (H * BT) + (BC + o_i)[None, :], mask=m_tc1[:, None] & ((BC + o_i)[None, :] < BT), other=0.0).to(tl.bfloat16)
            b_Ai21_r = tl.load(Akk_p + (i_tc2 + o_i)[:, None] * (H * BT) + (BC + o_i)[None, :], mask=m_tc2[:, None] & ((BC + o_i)[None, :] < BT), other=0.0).to(tl.bfloat16)
            b_Ai31 = -tl.dot(b_M31, b_Ai11_r) - tl.dot(b_M32, b_Ai21_r)
            tl.store(Akk_p + (i_tc3 + o_i)[:, None] * (H * BT) + (BC + o_i)[None, :], b_Ai31.to(Akk_p.dtype.element_ty), mask=m_tc3[:, None] & ((BC + o_i)[None, :] < BT))

            b_Aqk30 = tl.zeros([BC, BC], dtype=tl.float32)
            b_Akk30 = tl.zeros([BC, BC], dtype=tl.float32)
            for i_k in range(tl.cdiv(K, BK)):
                o_k = i_k * BK + tl.arange(0, BK)
                m_k = o_k < K
                m_3 = m_tc3[:, None] & m_k[None, :]
                b_q3 = tl.load(q_p + (i_tc3 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_3, other=0.0).to(tl.float32)
                b_k3 = tl.load(k_p + (i_tc3 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_3, other=0.0).to(tl.float32)
                b_g3 = tl.load(g_slot + (i_tc3 + o_i)[:, None] * K + o_k[None, :], mask=m_3, other=0.0).to(tl.float32)
                b_b3 = tl.load(b_p + (i_tc3 + o_i)[:, None] * sb_t_i32 + o_k[None, :], mask=m_3, other=0.0).to(tl.float32)
                if FUSE_BW_SIGMOID:
                    b_b3 = B_SCALE * tl.sigmoid(b_b3)
                b_gn3 = tl.load(g_slot + i_tc3 * K + o_k, mask=m_k, other=0.0).to(tl.float32)
                b_gqn3 = tl.where(m_tc3[:, None], exp2(b_g3 - b_gn3[None, :]), 0.0)
                b_bkg3_bf = ((b_b3 * b_k3) * b_gqn3).to(tl.bfloat16)
                b_qg3_bf = (b_q3 * b_gqn3).to(tl.bfloat16)

                m_0 = m_tc0[:, None] & m_k[None, :]
                b_k0 = tl.load(k_p + (i_tc0 + o_i)[:, None] * (H * K) + o_k[None, :], mask=m_0, other=0.0).to(tl.float32)
                b_g0 = tl.load(g_slot + (i_tc0 + o_i)[:, None] * K + o_k[None, :], mask=m_0, other=0.0).to(tl.float32)
                b_kgt0_bf = tl.trans(b_k0 * exp2(b_gn3[None, :] - b_g0)).to(tl.bfloat16)
                b_Aqk30 = tl.dot(b_qg3_bf, b_kgt0_bf, b_Aqk30)
                b_Akk30 = tl.dot(b_bkg3_bf, b_kgt0_bf, b_Akk30)

            tl.store(Aqk_p + (i_tc3 + o_i)[:, None] * (H * BT) + o_i[None, :], (b_Aqk30 * scale).to(Aqk_p.dtype.element_ty), mask=m_tc3[:, None] & (o_i[None, :] < BT))
            b_Ai33_r = tl.load(Akk_p + (i_tc3 + o_i)[:, None] * (H * BT) + (3 * BC + o_i)[None, :], mask=m_tc3[:, None] & ((3 * BC + o_i)[None, :] < BT), other=0.0).to(tl.bfloat16)
            b_Ai10_r = tl.load(Akk_p + (i_tc1 + o_i)[:, None] * (H * BT) + o_i[None, :], mask=m_tc1[:, None] & (o_i[None, :] < BT), other=0.0).to(tl.bfloat16)
            b_Ai20_r = tl.load(Akk_p + (i_tc2 + o_i)[:, None] * (H * BT) + o_i[None, :], mask=m_tc2[:, None] & (o_i[None, :] < BT), other=0.0).to(tl.bfloat16)
            b_M30 = tl.dot(b_Ai33_r, b_Akk30.to(tl.bfloat16)).to(tl.bfloat16)
            b_Ai00_r = tl.load(Akk_p + (i_tc0 + o_i)[:, None] * (H * BT) + o_i[None, :], mask=m_tc0[:, None] & (o_i[None, :] < BT), other=0.0).to(tl.bfloat16)
            b_Ai30 = -tl.dot(b_M31, b_Ai10_r) - tl.dot(b_M32, b_Ai20_r) - tl.dot(b_M30, b_Ai00_r)
            tl.store(Akk_p + (i_tc3 + o_i)[:, None] * (H * BT) + o_i[None, :], b_Ai30.to(Akk_p.dtype.element_ty), mask=m_tc3[:, None] & (o_i[None, :] < BT))

        tl.debug_barrier()


@triton.jit(do_not_specialize=['T', 'sw_b', 'sw_t'])
def chunk_gdn2_fwd_kernel_wy_u_w(
    v,
    w_gate,
    kbg,
    A,
    w,
    u,
    sw_b,
    sw_t,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    FUSE_BW_SIGMOID: tl.constexpr,
):
    """Wave 17 Axis 3B Kernel B (Cand4B): General B>=1 WY u/w recompute paired with intra_qg_kg_kbg."""
    i_t, i_bh = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H
    bos = i_b * T
    o_t = i_t * BT + tl.arange(0, BT)
    o_A = tl.arange(0, BT)
    m_t = o_t < T
    m_A = m_t[:, None] & (o_A[None, :] < BT)

    b_A = tl.load(A + (bos * H + i_h) * BT + o_t[:, None] * (H * BT) + o_A[None, :], mask=m_A, other=0.0)
    base_w = i_b * sw_b + i_h * V
    sw_t_i32 = sw_t.to(tl.int32)

    for i_v in range(tl.cdiv(V, BV)):
        o_v = i_v * BV + tl.arange(0, BV)
        m_v = m_t[:, None] & (o_v[None, :] < V)
        v_off = (bos * H + i_h) * V + o_t[:, None] * (H * V) + o_v[None, :]
        b_v = tl.load(v + v_off, mask=m_v, other=0.0)
        b_wg = tl.load(w_gate + base_w + o_t[:, None] * sw_t_i32 + o_v[None, :], mask=m_v, other=0.0).to(tl.float32)
        if FUSE_BW_SIGMOID:
            b_wg = tl.sigmoid(b_wg)
        b_vb = (b_v.to(tl.float32) * b_wg).to(b_v.dtype)
        b_u = tl.dot(b_A, b_vb)
        tl.store(u + v_off, b_u.to(u.dtype.element_ty), mask=m_v)

    o_k = tl.arange(0, BK)
    m_kk = m_t[:, None] & (o_k[None, :] < K)
    k_off = (bos * H + i_h) * K + o_t[:, None] * (H * K) + o_k[None, :]
    b_kbg = tl.load(kbg + k_off, mask=m_kk, other=0.0)
    b_w = tl.dot(b_A, b_kbg)
    tl.store(w + k_off, b_w.to(w.dtype.element_ty), mask=m_kk)


@dispatch('gdn2')
def chunk_gdn2_fwd_intra(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gk: torch.Tensor | None,
    b: torch.Tensor,
    w_gate: torch.Tensor,
    scale: float,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
    safe_gate: bool = False,
    lower_bound: float | None = None,
    disable_recompute: bool = False,
    g_org: torch.Tensor | None = None,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    use_gate_in_kernel: bool = False,
    use_bw_sigmoid_in_kernel: bool = False,
    b_scale: float = 1.0,
    return_g_cumsum: bool = False,
    store_akk: bool = True,
    return_g_last_only: bool = False,
):
    """Build Aqk, Akk_inv, and WY auxiliaries with causal safe-gate anchors.

    Wave 9A: Off-diagonal and triangular-solve tl.dots run in BF16 when
    ``GDN2_INTRA_BF16_DOT=1`` (default) and ``k.dtype == torch.bfloat16``, while
    diagonal safe-gate blocks keep ``SAFE_GATE_DOT_PRECISION='bf16x3'``.
    Wave 9B: Optionally fuses ``b = b_scale * sigmoid(b_raw)`` and
    ``w = sigmoid(w_raw)`` in-kernel with strided ``b/w_gate`` views.
    Wave 9C: When ``GDN2_FUSED_FWD_INTRA_WY=1`` (default), fuses forward gate
    cumsum + intra-chunk solve + WY recompute into a single mega-kernel.
    """
    B, T, H, K = k.shape
    V = v.shape[-1]
    BT = chunk_size
    BC = 16
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)

    if b.stride(-1) != 1 or (H > 1 and b.stride(2) != K):
        b = b.contiguous()
    if w_gate.stride(-1) != 1 or (H > 1 and w_gate.stride(2) != V):
        w_gate = w_gate.contiguous()
    sb_b, sb_t = int(b.stride(0)), int(b.stride(1))
    sw_b, sw_t = int(w_gate.stride(0)), int(w_gate.stride(1))

    _use_bf16_dot = (
        os.environ.get("GDN2_INTRA_BF16_DOT", "1") == "1"
        and k.dtype == torch.bfloat16
    )
    _fuse_gate_cumsum = bool(
        use_gate_in_kernel
        and gk is None
        and g_org is not None
        and A_log is not None
        and cu_seqlens is None
        and chunk_indices is None
        and (dt_bias is None or dt_bias.numel() == H * K)
    )
    _use_fused_fwd_intra = (
        os.environ.get("GDN2_FUSED_FWD_INTRA", "1") == "1"
        and safe_gate
        and BT == 64
        and BC == 16
        and k.is_cuda
    )
    _use_fused_fwd_intra_wy = (
        _use_fused_fwd_intra
        and os.environ.get("GDN2_FUSED_FWD_INTRA_WY", "1") == "1"
        and cu_seqlens is None
        and chunk_indices is None
    )
    _want_pers_g = bool(return_g_last_only) and os.environ.get("GDN2_FWD_INTRA_PERSISTENT_G", "1") == "1"
    _can_pers_g = (
        _want_pers_g
        and _use_fused_fwd_intra_wy
        and _fuse_gate_cumsum
        and K <= 64
        and k.dtype == torch.bfloat16
    )
    if return_g_last_only and os.environ.get("GDN2_REQUIRE_WAVE17_FUSIONS", "0") == "1" and K <= 64 and not _can_pers_g:
        raise RuntimeError(
            "GDN2_REQUIRE_WAVE17_FUSIONS=1 but fwd persistent-g preconditions are not met: "
            f"want={_want_pers_g}, wy_fused={_use_fused_fwd_intra_wy}, fuse_gate={_fuse_gate_cumsum}, "
            f"K={K}, dtype={k.dtype}"
        )

    _, _tl_fwd_require = validate_tilelang_fwd_intra_wy_env()
    if _tl_fwd_require and not _can_pers_g:
        raise RuntimeError(
            "GDN2_REQUIRE_TILELANG_FWD_INTRA_WY=1 but fwd persistent-g preconditions are not met: "
            f"want={_want_pers_g}, wy_fused={_use_fused_fwd_intra_wy}, fuse_gate={_fuse_gate_cumsum}, "
            f"safe_gate={safe_gate}, BT={BT}, K={K}, dtype={k.dtype}"
        )

    Aqk = torch.empty(B, T, H, BT, device=k.device, dtype=k.dtype)

    if _can_pers_g:
        assert g_org is not None and A_log is not None
        w = torch.empty_like(k)
        u = torch.empty_like(v)
        qg = torch.empty_like(q)
        kg = torch.empty_like(k)
        g_last = torch.empty((B, NT, H, K), device=k.device, dtype=torch.float32)

        _use_tl_fwd, _tl_fwd_reason = can_use_tilelang_fwd_intra_wy(
            q=q,
            k=k,
            v=v,
            g_org=g_org,
            b=b,
            w_gate=w_gate,
            A_log=A_log,
            dt_bias=dt_bias,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            BT=BT,
            BC=BC,
            K=K,
            V=V,
            safe_gate=safe_gate,
        )
        if _use_tl_fwd:
            Akk = torch.empty(B, T, H, BT, device=k.device, dtype=k.dtype) if store_akk else None
            run_tilelang_fwd_intra_wy_into(
                q=q,
                k=k,
                v=v,
                g_org=g_org,
                b=b,
                w_gate=w_gate,
                A_log=A_log,
                dt_bias=dt_bias,
                Aqk=Aqk,
                Akk=Akk,
                w_wy=w,
                u_wy=u,
                qg=qg,
                kg=kg,
                g_last=g_last,
                scale=scale,
                lower_bound=lower_bound,
                b_scale=float(b_scale),
                BT=BT,
                fuse_bw_sigmoid=bool(use_bw_sigmoid_in_kernel),
                store_akk=bool(store_akk),
            )
            _GDN2_INTRA_STATS["fwd_intra_wy_tilelang_hits"] += 1
            _GDN2_INTRA_STATS["fwd_intra_persistent_g_hits"] += 1
            if K == 64:
                _GDN2_INTRA_STATS["fwd_intra_pers_bk64_hits"] += 1
            if not store_akk:
                _GDN2_INTRA_STATS["fwd_intra_persistent_g_skip_akk_hits"] += 1
            _GDN2_INTRA_STATS["fwd_intra_fused_hits"] += 1
            _GDN2_INTRA_STATS["fwd_intra_wy_fused_hits"] += 1
            _GDN2_INTRA_STATS["fwd_bf16_dot_hits"] += 1
            if use_bw_sigmoid_in_kernel:
                _GDN2_INTRA_STATS["fwd_bw_sigmoid_fused_hits"] += 1
            if return_g_cumsum:
                return w, u, qg, kg, Aqk, Akk, g_last
            return w, u, qg, kg, Aqk, Akk

        _GDN2_INTRA_STATS["fwd_intra_wy_tilelang_fallbacks"] += 1
        sm_count = int(torch.cuda.get_device_properties(k.device).multi_processor_count)
        num_ctas = max(1, 2 * sm_count)
        has_bias = dt_bias is not None
        use_lb = lower_bound is not None
        lb_val = float(lower_bound) if use_lb else -5.0
        gate_shift = (-float(lower_bound) if use_lb else 2.0) * RCP_LN2
        dummy_bias = A_log if dt_bias is None else dt_bias

        if B == 1 or (not store_akk):
            Akk = torch.empty(B, T, H, BT, device=k.device, dtype=k.dtype) if store_akk else None
            total_tasks = NT * H if B == 1 else NT * B * H
            g_scratch, akk_scratch = _get_wave17_persistent_scratch(
                k.device, num_ctas, BT, K, need_akk=True
            )
            assert akk_scratch is not None
            _bk64_fwd = _use_persistent_bk64(k.device)
            if _bk64_fwd:
                BK_c = min(64, triton.next_power_of_2(max(16, K)))
                BK_p2_c = min(32, BK_c)
                BV_c = min(64, triton.next_power_of_2(max(16, V)))
            else:
                BK_c = min(32, triton.next_power_of_2(max(16, K)))
                BK_p2_c = BK_c
                BV_c = min(32, triton.next_power_of_2(max(16, V)))
            chunk_gdn2_fwd_kernel_intra_wy_persistent[(min(num_ctas, total_tasks),)](
                q_ptr=q,
                k_ptr=k,
                v_ptr=v,
                g_org_ptr=g_org,
                b_ptr=b,
                w_gate_ptr=w_gate,
                A_log_ptr=A_log,
                dt_bias_ptr=dummy_bias,
                Aqk_ptr=Aqk,
                Akk_ptr=(Aqk if Akk is None else Akk),
                w_wy_ptr=w,
                u_wy_ptr=u,
                qg_ptr=qg,
                kg_ptr=kg,
                g_last_ptr=g_last,
                g_scratch_ptr=g_scratch,
                Akk_scratch_ptr=akk_scratch,
                scale=scale,
                lower_bound=lb_val,
                sb_b=sb_b,
                sb_t=sb_t,
                sw_b=sw_b,
                sw_t=sw_t,
                B=B,
                T=T,
                NT=NT,
                H=H,
                K=K,
                V=V,
                BT=BT,
                BC=BC,
                BK=BK_c,
                BK_P2=BK_p2_c,
                BV=BV_c,
                NUM_CTAS=num_ctas,
                GATE_SHIFT=gate_shift,
                HAS_BIAS=has_bias,
                USE_LOWER_BOUND=use_lb,
                FUSE_BW_SIGMOID=bool(use_bw_sigmoid_in_kernel),
                B_SCALE=float(b_scale),
                SAFE_GATE_PREC='ieee',
                STORE_AKK=bool(store_akk),
                SINGLE_BATCH=(B == 1),
                num_warps=4,
                num_stages=1,
            )
            _GDN2_INTRA_STATS["fwd_intra_persistent_g_hits"] += 1
            if BK_c == 64:
                _GDN2_INTRA_STATS["fwd_intra_pers_bk64_hits"] += 1
            if not store_akk:
                _GDN2_INTRA_STATS["fwd_intra_persistent_g_skip_akk_hits"] += 1
        else:
            # General B > 1 with STORE_AKK=True routes to Cand4B 2-kernel (0 spills for all B).
            Akk = torch.empty(B, T, H, BT, device=k.device, dtype=k.dtype)
            kbg = torch.empty_like(k)
            g_scratch, _ = _get_wave17_persistent_scratch(
                k.device, num_ctas, BT, K, need_akk=False
            )
            BK_a = min(32, triton.next_power_of_2(max(16, K)))
            BK_b = triton.next_power_of_2(max(16, K))
            BV_b = min(64, triton.next_power_of_2(max(16, V)))
            total_tasks = NT * B * H
            chunk_gdn2_fwd_kernel_intra_qg_kg_kbg[(min(num_ctas, total_tasks),)](
                q_ptr=q,
                k_ptr=k,
                g_org_ptr=g_org,
                b_ptr=b,
                A_log_ptr=A_log,
                dt_bias_ptr=dummy_bias,
                Aqk_ptr=Aqk,
                Akk_ptr=Akk,
                qg_ptr=qg,
                kg_ptr=kg,
                kbg_ptr=kbg,
                g_last_ptr=g_last,
                g_scratch_ptr=g_scratch,
                scale=scale,
                lower_bound=lb_val,
                sb_b=sb_b,
                sb_t=sb_t,
                B=B,
                T=T,
                NT=NT,
                H=H,
                K=K,
                BT=BT,
                BC=BC,
                BK=BK_a,
                NUM_CTAS=num_ctas,
                GATE_SHIFT=gate_shift,
                HAS_BIAS=has_bias,
                USE_LOWER_BOUND=use_lb,
                FUSE_BW_SIGMOID=bool(use_bw_sigmoid_in_kernel),
                B_SCALE=float(b_scale),
                SAFE_GATE_PREC='ieee',
                num_warps=4,
                num_stages=1,
            )
            chunk_gdn2_fwd_kernel_wy_u_w[(NT, B * H)](
                v=v,
                w_gate=w_gate,
                kbg=kbg,
                A=Akk,
                w=w,
                u=u,
                sw_b=sw_b,
                sw_t=sw_t,
                T=T,
                H=H,
                K=K,
                V=V,
                BT=BT,
                BK=BK_b,
                BV=BV_b,
                FUSE_BW_SIGMOID=bool(use_bw_sigmoid_in_kernel),
                num_warps=8,
                num_stages=2,
            )
            del kbg
            _GDN2_INTRA_STATS["fwd_intra_persistent_g_hits"] += 1
            _GDN2_INTRA_STATS["fwd_intra_cand4b_hits"] += 1

        _GDN2_INTRA_STATS["fwd_intra_fused_hits"] += 1
        _GDN2_INTRA_STATS["fwd_intra_wy_fused_hits"] += 1
        _GDN2_INTRA_STATS["fwd_bf16_dot_hits"] += 1
        if use_bw_sigmoid_in_kernel:
            _GDN2_INTRA_STATS["fwd_bw_sigmoid_fused_hits"] += 1
        if return_g_cumsum:
            return w, u, qg, kg, Aqk, Akk, g_last
        return w, u, qg, kg, Aqk, Akk

    if return_g_last_only and K <= 64:
        _GDN2_INTRA_STATS["fwd_intra_persistent_g_fallbacks"] += 1

    # Full lower-triangular inverse (upper triangle zeroed in-kernel).
    Akk = torch.empty(B, T, H, BT, device=k.device, dtype=k.dtype)

    if _use_fused_fwd_intra_wy:
        if _fuse_gate_cumsum:
            assert g_org is not None
            gk = torch.empty_like(g_org, dtype=torch.float32)
        else:
            assert gk is not None
        w = torch.empty_like(k)
        u = torch.empty_like(v)
        qg = torch.empty_like(q)
        kg = torch.empty_like(k)
        _fwd_bk_env = os.environ.get("GDN2_FWD_INTRA_BK", "auto").strip().lower()
        if _fwd_bk_env in ("16", "32", "64"):
            _max_tile = int(_fwd_bk_env)
        elif _fwd_bk_env == "auto":
            _max_tile = 64 if IS_NVIDIA_HOPPER else 32
        else:
            raise RuntimeError(f"GDN2_FWD_INTRA_BK must be auto|16|32|64, got {_fwd_bk_env!r}")
        _fwd_merge_env = os.environ.get("GDN2_FWD_INTRA_MERGE_STRIPS", "0").strip().lower()
        if _fwd_merge_env not in ("0", "1"):
            raise RuntimeError(
                f"GDN2_FWD_INTRA_MERGE_STRIPS must be 0|1, got {_fwd_merge_env!r}"
            )
        BK_m = min(_max_tile, triton.next_power_of_2(K))
        BV_m = min(_max_tile, triton.next_power_of_2(V))
        grid = (NT, B * H)
        chunk_gdn2_fwd_kernel_intra_wy_fused[grid](
            q=q,
            k=k,
            v=v,
            g_org=(g_org if _fuse_gate_cumsum else gk),
            g=gk,
            b=b,
            w_gate=w_gate,
            A_log=(A_log if _fuse_gate_cumsum else gk),
            dt_bias=(dt_bias if _fuse_gate_cumsum else None),
            Aqk=Aqk,
            Akk=Akk,
            w_wy=w,
            u_wy=u,
            qg=qg,
            kg=kg,
            scale=scale,
            lower_bound=lower_bound,
            sb_b=sb_b,
            sb_t=sb_t,
            sw_b=sw_b,
            sw_t=sw_t,
            T=T,
            H=H,
            K=K,
            V=V,
            BT=BT,
            BC=BC,
            BK=BK_m,
            BV=BV_m,
            GATE_SHIFT=(-lower_bound if lower_bound is not None else 2.) * RCP_LN2,
            FUSE_GATE_CUMSUM=_fuse_gate_cumsum,
            USE_BF16_DOT=_use_bf16_dot,
            FUSE_BW_SIGMOID=bool(use_bw_sigmoid_in_kernel),
            B_SCALE=float(b_scale),
            MERGE_STRIPS=(_fwd_merge_env == "1"),
        )
        _GDN2_INTRA_STATS["fwd_intra_fused_hits"] += 1
        _GDN2_INTRA_STATS["fwd_intra_wy_fused_hits"] += 1
        if _use_bf16_dot:
            _GDN2_INTRA_STATS["fwd_bf16_dot_hits"] += 1
        if use_bw_sigmoid_in_kernel:
            _GDN2_INTRA_STATS["fwd_bw_sigmoid_fused_hits"] += 1
        if return_g_cumsum:
            return w, u, qg, kg, Aqk, Akk, gk
        return w, u, qg, kg, Aqk, Akk

    if gk is None:
        if use_gate_in_kernel and g_org is not None:
            from fla.ops.kda.gate import kda_gate_chunk_cumsum
            gk = kda_gate_chunk_cumsum(
                g=g_org,
                A_log=A_log,
                dt_bias=dt_bias,
                scale=RCP_LN2,
                chunk_size=BT,
                cu_seqlens=cu_seqlens,
                chunk_indices=chunk_indices,
                lower_bound=lower_bound,
            )
        else:
            raise ValueError("chunk_gdn2_fwd_intra requires gk or (use_gate_in_kernel=True, g_org)")

    if _use_fused_fwd_intra:
        grid = (NT, B * H)
        chunk_gdn2_fwd_kernel_intra_fused[grid](
            q=q,
            k=k,
            g=gk,
            b=b,
            Aqk=Aqk,
            Akk=Akk,
            scale=scale,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            sb_b=sb_b,
            sb_t=sb_t,
            T=T,
            H=H,
            K=K,
            BT=BT,
            BC=BC,
            GATE_SHIFT=(-lower_bound if lower_bound is not None else 2.) * RCP_LN2,
            USE_BF16_DOT=_use_bf16_dot,
            FUSE_B_SIGMOID=bool(use_bw_sigmoid_in_kernel),
            B_SCALE=float(b_scale),
        )
        _GDN2_INTRA_STATS["fwd_intra_fused_hits"] += 1
        if _use_bf16_dot:
            _GDN2_INTRA_STATS["fwd_bf16_dot_hits"] += 1
        if use_bw_sigmoid_in_kernel:
            _GDN2_INTRA_STATS["fwd_bw_sigmoid_fused_hits"] += 1
    else:
        if use_bw_sigmoid_in_kernel:
            b_act = (float(b_scale) * torch.sigmoid(b.float())).to(k.dtype).contiguous()
            w_act = torch.sigmoid(w_gate.float()).to(v.dtype).contiguous()
        else:
            b_act = b.contiguous()
            w_act = w_gate
        Akkd = torch.empty(B, T, H, BC, device=k.device, dtype=torch.float32)
        if safe_gate:
            grid = (NT, triton.cdiv(BT, BC), B * H)
            BK = triton.next_power_of_2(K)
            chunk_gdn2_fwd_kernel_intra_sub_chunk[grid](
                q=q,
                k=k,
                g=gk,
                b=b_act,
                Aqk=Aqk,
                Akk=Akkd,
                scale=scale,
                cu_seqlens=cu_seqlens,
                chunk_indices=chunk_indices,
                T=T,
                H=H,
                K=K,
                BT=BT,
                BC=BC,
                BK=BK,
                USE_GATHER=IS_GATHER_SUPPORTED,
                GATE_SHIFT=(-lower_bound if lower_bound is not None else 2.) * RCP_LN2,
            )
        else:
            chunk_gdn2_fwd_intra_token_parallel(
                q=q,
                k=k,
                gk=gk,
                b=b_act,
                Aqk=Aqk,
                Akk=Akkd,
                scale=scale,
                cu_seqlens=cu_seqlens,
                chunk_size=BT,
                sub_chunk_size=BC,
            )

        # Fused inter-subchunk Akk + solve_tril → full Akk_inv.
        grid = (NT, B * H)
        chunk_gdn2_fwd_kernel_inter_solve_fused[grid](
            q=q,
            k=k,
            g=gk,
            b=b_act,
            Aqk=Aqk,
            Akkd=Akkd,
            Akk=Akk,
            scale=scale,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            T=T,
            H=H,
            K=K,
            BT=BT,
            BC=BC,
            USE_SAFE_GATE=safe_gate,
        )
        _GDN2_INTRA_STATS["fwd_intra_unfused_hits"] += 1
        b = b_act
        w_gate = w_act
        use_bw_sigmoid_in_kernel = False

    w, u, qg, kg = recompute_w_u_fwd_gdn2(
        k=k,
        v=v,
        b=b,
        w_gate=w_gate,
        A=Akk,
        q=q,
        gk=gk,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        use_bw_sigmoid_in_kernel=bool(use_bw_sigmoid_in_kernel),
        b_scale=float(b_scale),
    )
    if return_g_cumsum:
        return w, u, qg, kg, Aqk, Akk, gk
    return w, u, qg, kg, Aqk, Akk


def chunk_gdn2_bwd_intra_gate_fused(
    q: torch.Tensor,
    k: torch.Tensor,
    g: torch.Tensor,
    b: torch.Tensor,
    dAqk: torch.Tensor,
    dAkk: torch.Tensor,
    dq: torch.Tensor,
    dk: torch.Tensor,
    db: torch.Tensor,
    dg: torch.Tensor,
    g_org: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor | None,
    chunk_size: int = 64,
    safe_gate: bool = False,
    lower_bound: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Wave 3-P1B: Fused intra-chunk backward + reverse chunk-cumsum + raw gate backward."""
    B, T, H, K = k.shape
    BT = int(chunk_size)
    BC = min(16, BT)
    _bk_default = "64" if check_shared_mem('ada') else "32"
    _bk_raw = os.environ.get("GDN2_BWD_INTRA_BK", "auto").strip().lower()
    _bk_env = int(_bk_default) if _bk_raw in ("", "auto") else int(_bk_raw)
    if _bk_env not in (16, 32, 64):
        raise RuntimeError(f"GDN2_BWD_INTRA_BK must be 16|32|64, got {_bk_env}")
    BK = min(_bk_env, triton.next_power_of_2(K))
    NT = triton.cdiv(T, BT)
    NC = triton.cdiv(BT, BC)
    NK = triton.cdiv(K, BK)

    dq2 = torch.empty_like(q)
    dk2 = torch.empty_like(k)
    db2 = torch.empty_like(b)
    dg_out = torch.empty_like(g_org)
    dA_partial = A_log.new_empty((B, NK, NT, H), dtype=torch.float32)
    dbias_partial = (
        dt_bias.new_empty((B * NT, H * K), dtype=torch.float32)
        if dt_bias is not None
        else None
    )

    _use_bf16_dot = (
        os.environ.get("GDN2_INTRA_BF16_DOT", "1") == "1"
        and q.dtype == torch.bfloat16
    )
    grid = (NK * NT, B * H)
    chunk_gdn2_bwd_kernel_intra_gate_fused[grid](
        q=q,
        k=k,
        g=g,
        b=b,
        dAqk=dAqk,
        dAkk=dAkk,
        dq=dq,
        dq2=dq2,
        dk=dk,
        dk2=dk2,
        dg=dg,
        db=db,
        db2=db2,
        g_org=g_org,
        A_log=A_log,
        dt_bias=dt_bias,
        dg_out=dg_out,
        dA_partial=dA_partial,
        dbias_partial=dbias_partial,
        lower_bound=lower_bound,
        B=B,
        T=T,
        NT=NT,
        H=H,
        K=K,
        BT=BT,
        BC=BC,
        BK=BK,
        NC=NC,
        NK=NK,
        SAFE_GATE=safe_gate,
        GATE_SHIFT=(-lower_bound if lower_bound is not None else 2.) * RCP_LN2,
        USE_GATHER=IS_GATHER_SUPPORTED,
        USE_BF16_DOT=_use_bf16_dot,
    )
    dA_log, dt_bias_grad = _reduce_da_dbias(dA_partial, dbias_partial, A_log, dt_bias)
    _GDN2_INTRA_STATS["bwd_intra_gate_fused_hits"] += 1
    if _use_bf16_dot:
        _GDN2_INTRA_STATS["bwd_bf16_dot_hits"] += 1
    return dq2, dk2, db2, dg_out, dA_log, dt_bias_grad


@triton.heuristics({
    'USE_LOWER_BOUND': lambda args: args['lower_bound'] is not None,
    'HAS_BIAS': lambda args: args['dt_bias'] is not None,
})
@fla_cache_autotune(
    configs=_bwd_intra_gate_dqkg_configs(),
    key=['BK', 'NC', 'BT', 'USE_BF16_DOT', 'FUSE_B_SIGMOID'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['B', 'T', 'NT', 'sb_b', 'sb_t'])
def chunk_gdn2_bwd_kernel_intra_gate_dqkg(
    q,
    k,
    g,
    b,
    dAqk,
    dAkk,
    dq_raw,
    dk_raw,
    dkgb,
    s_last,
    dq2,
    dk2,
    db2,
    g_org,
    A_log,
    dt_bias,
    dg_out,
    dA_partial,
    dbias_partial,
    scale,
    lower_bound,
    sb_b,
    sb_t,
    B,
    T,
    NT,
    H: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BK: tl.constexpr,
    NC: tl.constexpr,
    NK: tl.constexpr,
    SAFE_GATE: tl.constexpr,
    GATE_SHIFT: tl.constexpr,
    USE_GATHER: tl.constexpr,
    USE_LOWER_BOUND: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    USE_BF16_DOT: tl.constexpr,
    FUSE_B_SIGMOID: tl.constexpr,
    B_SCALE: tl.constexpr,
    INV_B_SCALE: tl.constexpr,
):
    """Wave 8 Plan B Kernel 2 + Wave 9A/9B: Intra-chunk + inter-chunk/WY dq/dk/db/dg + reverse-cumsum + gate backward.

    Consumes lightweight (dq_raw, dk_raw, dkgb, s_last, dAkk) from chunk_gdn2_bwd_kernel_wy_kv_dA
    so q/k/g/b are read only in this kernel, the 80 MiB FP32 dg round-trip is eliminated, and no
    pre-pass is needed (b_carry initializes directly from s_last).
    Wave 9A runs off-diagonal dots in BF16 (preserving SAFE_GATE_DOT_PRECISION='bf16x3' on diagonals)
    and consumes BF16 dAqk/dAkk. Wave 9B optionally fuses b = B_SCALE * sigmoid(b_raw) + backward
    chain-rule directly on strided monolithic in_proj views.
    """
    i_k, i_t = unflatten_program_id(NK)
    i_bh = tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H
    t0 = i_t * BT
    if t0 >= T:
        return

    bos = i_b * T
    t_rem = T - t0
    last_loc = tl.minimum(BT, t_rem) - 1
    o_k = i_k * BK + tl.arange(0, BK)
    m_k = o_k < K
    o_i = tl.arange(0, BC)

    base_k = ((bos + t0) * H + i_h) * K
    base_a = ((bos + t0) * H + i_h) * BT
    q += base_k
    k += base_k
    g += base_k
    b += i_b * sb_b.to(tl.int64) + t0.to(tl.int64) * sb_t.to(tl.int64) + i_h * K
    sb_t_i32 = sb_t.to(tl.int32)
    dq_raw += base_k
    dk_raw += base_k
    dkgb += base_k
    dq2 += base_k
    dk2 += base_k
    db2 += base_k
    g_org += base_k
    dg_out += base_k
    dAqk += base_a
    dAkk += base_a

    b_A_log = tl.load(A_log + i_h).to(tl.float32)
    b_A_exp = exp(b_A_log)

    # Initialize reverse-cumsum carry directly from Kernel 1's exact chunk-end term s_last
    # (zero pre-pass in this kernel: m_last broadcasts s_last uniformly to all tokens in chunk).
    b_carry = tl.load(s_last + ((i_b * NT + i_t) * H + i_h) * K + o_k, mask=m_k, other=0.0).to(tl.float32)
    b_dbias_acc = tl.zeros([BK], dtype=tl.float32)
    b_dA_acc = tl.sum(tl.zeros([BK], dtype=tl.float32), axis=0)

    nc_eff = min(NC, tl.cdiv(t_rem, BC))
    for rev_i in range(NC):
        i_i = NC - 1 - rev_i
        i_ti_loc = i_i * BC
        if i_ti_loc < t_rem:
            o_c = i_ti_loc + o_i
            m_c = o_c < t_rem
            m_kc = m_c[:, None] & m_k[None, :]
            b_g = tl.load(g + o_c[:, None] * (H * K) + o_k[None, :], mask=m_kc, other=0.0).to(tl.float32)

            b_dq2 = tl.zeros([BC, BK], dtype=tl.float32)
            b_dk2 = tl.zeros([BC, BK], dtype=tl.float32)

            if i_i > 0:
                b_gn = tl.load(g + i_ti_loc * (H * K) + o_k, mask=m_k, other=0.0).to(tl.float32)[None, :]
                for i_j in range(0, i_i):
                    o_j = i_j * BC + o_i
                    m_j = o_j < t_rem
                    m_jk = m_j[:, None] & m_k[None, :]
                    m_dj = m_c[:, None] & (o_j[None, :] < BT)
                    b_kj = tl.load(k + o_j[:, None] * (H * K) + o_k[None, :], mask=m_jk, other=0.0)
                    b_gk = tl.load(g + o_j[:, None] * (H * K) + o_k[None, :], mask=m_jk, other=0.0)
                    b_kg = b_kj * exp2(b_gn - b_gk)
                    b_dAqk = tl.load(dAqk + o_c[:, None] * (H * BT) + o_j[None, :], mask=m_dj, other=0.0)
                    b_dAkk = tl.load(dAkk + o_c[:, None] * (H * BT) + o_j[None, :], mask=m_dj, other=0.0)
                    if USE_BF16_DOT:
                        b_kg_bf = b_kg.to(tl.bfloat16)
                        b_dq2 = tl.dot(b_dAqk.to(tl.bfloat16), b_kg_bf, b_dq2)
                        b_dk2 = tl.dot(b_dAkk.to(tl.bfloat16), b_kg_bf, b_dk2)
                    else:
                        b_dq2 = tl.dot(b_dAqk.to(tl.float32), b_kg, b_dq2)
                        b_dk2 = tl.dot(b_dAkk.to(tl.float32), b_kg, b_dk2)
                b_gqn = exp2(b_g - b_gn)
                b_dq2 *= b_gqn
                b_dk2 *= b_gqn

            b_q = tl.load(q + o_c[:, None] * (H * K) + o_k[None, :], mask=m_kc, other=0.0)
            b_k = tl.load(k + o_c[:, None] * (H * K) + o_k[None, :], mask=m_kc, other=0.0)

            # Diagonal sub-chunk: serialize dAqk and dAkk loads/dots and defer b_b load until after dAqk_d so BK=64 stays 0-spill.
            if SAFE_GATE:
                if USE_GATHER:
                    b_gn_d = gather(b_g, tl.zeros([1, BK], dtype=tl.int16), axis=0)
                else:
                    b_gn_d = tl.load(g + i_ti_loc * (H * K) + o_k, mask=m_k, other=0.0).to(tl.float32)[None, :]
                b_gn_d = b_gn_d - 0.5 * (BC - 1) * GATE_SHIFT
                m_dd = m_c[:, None] & (o_c[None, :] < BT)
                m_i_d = (o_i[:, None] >= o_i[None, :]) & m_c[:, None] & m_c[None, :]
                b_g_d = tl.where(m_c[:, None], b_g - b_gn_d, 0.0)
                exp_g_d = tl.where(m_c[:, None], exp2(b_g_d), 0.0)
                exp_ng_d = tl.where(m_c[:, None], exp2(-b_g_d), 0.0)
                b_k_exp_d = b_k * exp_ng_d

                b_dAqk_d = tl.load(dAqk + o_c[:, None] * (H * BT) + o_c[None, :], mask=m_dd, other=0.0).to(tl.float32)
                b_dAqk_d = tl.where(m_i_d, b_dAqk_d, 0.0)
                b_dq2 += tl.dot(b_dAqk_d, b_k_exp_d, input_precision=BWD_SAFE_GATE_DOT_PRECISION) * exp_g_d
                b_dkt = tl.dot(tl.trans(b_dAqk_d), b_q * exp_g_d, input_precision=BWD_SAFE_GATE_DOT_PRECISION)

                b_b = tl.load(b + o_c[:, None] * sb_t_i32 + o_k[None, :], mask=m_kc, other=0.0)
                if FUSE_B_SIGMOID:
                    b_b = B_SCALE * tl.sigmoid(b_b.to(tl.float32))
                b_dAkk_d = tl.load(dAkk + o_c[:, None] * (H * BT) + o_c[None, :], mask=m_dd, other=0.0).to(tl.float32)
                b_dAkk_d = tl.where(m_i_d, b_dAkk_d, 0.0)
                b_dk2 += tl.dot(b_dAkk_d, b_k_exp_d, input_precision=BWD_SAFE_GATE_DOT_PRECISION) * exp_g_d
                b_dkt = (
                    b_dkt
                    + tl.dot(tl.trans(b_dAkk_d), (b_k * b_b) * exp_g_d, input_precision=BWD_SAFE_GATE_DOT_PRECISION)
                ) * exp_ng_d
            else:
                b_b = tl.load(b + o_c[:, None] * sb_t_i32 + o_k[None, :], mask=m_kc, other=0.0)
                if FUSE_B_SIGMOID:
                    b_b = B_SCALE * tl.sigmoid(b_b.to(tl.float32))
                b_dkt = tl.zeros([BC, BK], dtype=tl.float32)
                for j in range(0, min(BC, t_rem - i_ti_loc)):
                    j_loc = i_ti_loc + j
                    b_dAqk_s = tl.load(dAqk + o_c * (H * BT) + j_loc, mask=m_c, other=0.0).to(tl.float32)
                    b_dAkk_s = tl.load(dAkk + o_c * (H * BT) + j_loc, mask=m_c, other=0.0).to(tl.float32)
                    b_qj_s = tl.load(q + j_loc * (H * K) + o_k, mask=m_k, other=0.0).to(tl.float32)
                    b_kj_s = tl.load(k + j_loc * (H * K) + o_k, mask=m_k, other=0.0).to(tl.float32)
                    b_bj_s = tl.load(b + j_loc * sb_t_i32 + o_k, mask=m_k, other=0.0).to(tl.float32)
                    if FUSE_B_SIGMOID:
                        b_bj_s = B_SCALE * tl.sigmoid(b_bj_s)
                    b_gkj_s = tl.load(g + j_loc * (H * K) + o_k, mask=m_k, other=0.0).to(tl.float32)
                    m_ge = o_i[:, None] >= j
                    b_gqk = exp2(b_g - b_gkj_s[None, :])
                    b_dq2 += tl.where(m_ge, b_dAqk_s[:, None] * b_kj_s[None, :] * b_gqk, 0.0)
                    b_dk2 += tl.where(m_ge, b_dAkk_s[:, None] * b_kj_s[None, :] * b_gqk, 0.0)
                    b_dAqk_t = tl.load(dAqk + j_loc * (H * BT) + o_c, mask=m_c, other=0.0).to(tl.float32)
                    b_dAkk_t = tl.load(dAkk + j_loc * (H * BT) + o_c, mask=m_c, other=0.0).to(tl.float32)
                    m_le = o_i[:, None] <= j
                    b_gkq = exp2(b_gkj_s[None, :] - b_g)
                    b_dkt += tl.where(m_le, b_dAqk_t[:, None] * b_qj_s[None, :] * b_gkq, 0.0)
                    b_dkt += tl.where(m_le, b_dAkk_t[:, None] * (b_kj_s * b_bj_s)[None, :] * b_gkq, 0.0)

            # Fuse inter-chunk dq_raw and WY dkgb here so b_q, b_b, b_dq2, b_db2 die before upper-tri loop!
            b_gk_exp = exp2(b_g)
            b_dq_r = tl.load(dq_raw + o_c[:, None] * (H * K) + o_k[None, :], mask=m_kc, other=0.0).to(tl.float32)
            b_dq2 = b_dq2 + b_dq_r * (b_gk_exp * scale)
            b_dg2 = b_q * b_dq2
            tl.store(dq2 + o_c[:, None] * (H * K) + o_k[None, :], b_dq2.to(dq2.dtype.element_ty), mask=m_kc)

            b_dkgb_r = tl.load(dkgb + o_c[:, None] * (H * K) + o_k[None, :], mask=m_kc, other=0.0).to(tl.float32)
            b_dk_comb = b_dk2 + b_dkgb_r * b_gk_exp
            b_db_out = b_dk_comb * b_k
            if FUSE_B_SIGMOID:
                b_db_out = b_db_out * b_b * (1.0 - b_b * INV_B_SCALE)
            tl.store(db2 + o_c[:, None] * (H * K) + o_k[None, :], b_db_out.to(db2.dtype.element_ty), mask=m_kc)
            b_dk_l = b_dk_comb * b_b

            # Upper-triangle off-diag (i_j > i_i)
            if i_i < nc_eff - 1:
                b_dkt_u = tl.zeros([BC, BK], dtype=tl.float32)
                b_gn_u = tl.load(g + (min(i_ti_loc + BC, t_rem) - 1) * (H * K) + o_k, mask=m_k, other=0.0).to(tl.float32)[None, :]
                for i_j in range(i_i + 1, nc_eff):
                    o_j = i_j * BC + o_i
                    m_j = o_j < t_rem
                    m_jk = m_j[:, None] & m_k[None, :]
                    m_dj = (o_c[:, None] < BT) & m_j[None, :]
                    b_gk = tl.load(g + o_j[:, None] * (H * K) + o_k[None, :], mask=m_jk, other=0.0).to(tl.float32)
                    b_gkn = tl.where(m_j[:, None], exp2(b_gk - b_gn_u), 0.0)

                    b_qj = tl.load(q + o_j[:, None] * (H * K) + o_k[None, :], mask=m_jk, other=0.0)
                    b_dAqk_u = tl.load(dAqk + o_c[:, None] + o_j[None, :] * (H * BT), mask=m_dj, other=0.0)
                    b_qg_u = b_qj * b_gkn
                    if USE_BF16_DOT:
                        b_dkt_u = tl.dot(b_dAqk_u.to(tl.bfloat16), b_qg_u.to(tl.bfloat16), b_dkt_u)
                    else:
                        b_dkt_u = tl.dot(b_dAqk_u.to(tl.float32), b_qg_u, b_dkt_u)

                    b_bj = tl.load(b + o_j[:, None] * sb_t_i32 + o_k[None, :], mask=m_jk, other=0.0)
                    if FUSE_B_SIGMOID:
                        b_bj = B_SCALE * tl.sigmoid(b_bj.to(tl.float32))
                    b_kbj = tl.load(k + o_j[:, None] * (H * K) + o_k[None, :], mask=m_jk, other=0.0) * b_bj
                    b_dAkk_u = tl.load(dAkk + o_c[:, None] + o_j[None, :] * (H * BT), mask=m_dj, other=0.0)
                    b_kbg_u = b_kbj * b_gkn
                    if USE_BF16_DOT:
                        b_dkt_u = tl.dot(b_dAkk_u.to(tl.bfloat16), b_kbg_u.to(tl.bfloat16), b_dkt_u)
                    else:
                        b_dkt_u = tl.dot(b_dAkk_u.to(tl.float32), b_kbg_u, b_dkt_u)
                b_dkt = b_dkt + b_dkt_u * exp2(b_gn_u - b_g)

            # Fuse inter-chunk dk_raw, finalize dk2 & dg2, and run reverse-cumsum + raw gate bwd
            # Reload L1-hot b_gn_chunk and b_bias lazily here instead of holding across the whole loop.
            b_gn_chunk = tl.load(g + last_loc * (H * K) + o_k, mask=m_k, other=0.0).to(tl.float32)
            b_dk_r = tl.load(dk_raw + o_c[:, None] * (H * K) + o_k[None, :], mask=m_kc, other=0.0).to(tl.float32)
            b_dk_inter = b_dk_r * tl.where(m_c[:, None], exp2(b_gn_chunk[None, :] - b_g), 0.0)
            b_dg2 = b_dg2 + (b_dk_l - b_dkt - b_dk_inter) * b_k
            b_dk2_out = b_dk_l + b_dk_inter + b_dkt
            tl.store(dk2 + o_c[:, None] * (H * K) + o_k[None, :], b_dk2_out.to(dk2.dtype.element_ty), mask=m_kc)

            b_dg2 = tl.where(m_kc, b_dg2, 0.0)
            b_dyg = tl.cumsum(b_dg2, axis=0, reverse=True) + b_carry[None, :]
            b_carry = b_carry + tl.sum(b_dg2, axis=0)

            b_gorg = tl.load(g_org + o_c[:, None] * (H * K) + o_k[None, :], mask=m_kc, other=0.0).to(tl.float32)
            if HAS_BIAS:
                b_bias = tl.load(dt_bias + i_h * K + o_k, mask=m_k, other=0.0).to(tl.float32)
                b_gorg = b_gorg + b_bias[None, :]
            if USE_LOWER_BOUND:
                b_sig = tl.sigmoid(b_A_exp * b_gorg)
                b_dg_out = (b_dyg * (lower_bound * b_sig * (1.0 - b_sig))) * b_A_exp
                b_dg_out = tl.where(m_kc, b_dg_out, 0.0)
                b_dA_acc = b_dA_acc + tl.sum(tl.sum(b_dg_out * b_gorg, axis=1), axis=0)
            else:
                b_neg_A = -b_A_exp
                b_yg = b_neg_A * softplus(b_gorg)
                b_dg_out = tl.where(m_kc, b_neg_A * (b_dyg * tl.sigmoid(b_gorg)), 0.0)
                b_dA_acc = b_dA_acc + tl.sum(tl.sum(tl.where(m_kc, b_dyg * b_yg, 0.0), axis=1), axis=0)

            if HAS_BIAS:
                b_dbias_acc = b_dbias_acc + tl.sum(b_dg_out, axis=0)
            tl.store(dg_out + o_c[:, None] * (H * K) + o_k[None, :], b_dg_out.to(dg_out.dtype.element_ty), mask=m_kc)

    tl.store(dA_partial + ((i_b * NK + i_k) * NT + i_t) * H + i_h, b_dA_acc)
    if HAS_BIAS:
        tl.store(dbias_partial + ((i_b * NT + i_t) * H + i_h) * K + o_k, b_dbias_acc, mask=m_k)


@triton.jit(do_not_specialize=['B', 'T', 'NT', 'sb_b', 'sb_t'])
def chunk_gdn2_bwd_kernel_intra_gate_dqkg_persistent_g(
    q_ptr,
    k_ptr,
    b_ptr,
    dAqk_ptr,
    dAkk_ptr,
    dq_raw_ptr,
    dk_raw_ptr,
    dkgb_ptr,
    s_last_ptr,
    dq2_ptr,
    dk2_ptr,
    db2_ptr,
    g_org_ptr,
    A_log_ptr,
    dt_bias_ptr,
    dg_out_ptr,
    dA_partial_ptr,
    dbias_partial_ptr,
    g_scratch_ptr,
    scale,
    lower_bound,
    sb_b,
    sb_t,
    B,
    T,
    NT,
    H: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BK: tl.constexpr,
    NC: tl.constexpr,
    NK: tl.constexpr,
    NUM_CTAS: tl.constexpr,
    GATE_SHIFT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    USE_LOWER_BOUND: tl.constexpr,
    FUSE_B_SIGMOID: tl.constexpr,
    B_SCALE: tl.constexpr,
    INV_B_SCALE: tl.constexpr,
    SAFE_GATE_PREC: tl.constexpr,
    SINGLE_BATCH: tl.constexpr,
):
    """Wave 17 Axis 4B (PersG v2): Persistent 2*SM CTA g-recompute intra-gate dq/dk/db/dg backward (0 spills)."""
    pid = tl.program_id(0).to(tl.int32)
    if NK == 1:
        total_tasks = (NT * H) if SINGLE_BATCH else (NT * B * H)
    else:
        total_tasks = (NK * NT * H) if SINGLE_BATCH else (NK * NT * B * H)
    g_slot = g_scratch_ptr + pid.to(tl.int64) * (BT * BK)
    o_i = tl.arange(0, BC)
    sb_t_i32 = sb_t.to(tl.int32)

    for task_id in tl.range(pid, total_tasks, NUM_CTAS, num_stages=1):
        if NK == 1:
            i_k = 0
            if SINGLE_BATCH:
                i_b = 0
                i_t = task_id // H
                i_h = task_id % H
                bos = 0
            else:
                i_t = task_id // (B * H)
                i_bh = task_id % (B * H)
                i_b = i_bh // H
                i_h = i_bh % H
                bos = i_b * T
            o_k = tl.arange(0, BK)
        else:
            if SINGLE_BATCH:
                i_b = 0
                i_kt = task_id // H
                i_h = task_id % H
                i_t = i_kt // NK
                i_k = i_kt % NK
                bos = 0
            else:
                i_kt = task_id // (B * H)
                i_bh = task_id % (B * H)
                i_t = i_kt // NK
                i_k = i_kt % NK
                i_b = i_bh // H
                i_h = i_bh % H
                bos = i_b * T
            o_k = i_k * BK + tl.arange(0, BK)

        t0 = i_t * BT
        t_rem = (T - t0).to(tl.int32)
        last_loc = tl.minimum(BT, t_rem) - 1
        m_k = o_k < K
        base_k = ((bos + t0).to(tl.int64) * H + i_h) * K

        # Phase 0: Gate cumsum -> L1-resident g_slot[pid]
        b_A_exp = exp(tl.load(A_log_ptr + i_h).to(tl.float32))
        if HAS_BIAS:
            b_bias_p0 = tl.load(dt_bias_ptr + i_h * K + o_k, mask=m_k, other=0.0).to(tl.float32)
        b_fwd_carry = tl.zeros([BK], dtype=tl.float32)
        for i_c in tl.range(0, NC, num_stages=1):
            o_r = i_c * BC + o_i
            m_r = o_r < t_rem
            m_rk = m_r[:, None] & m_k[None, :]
            b_gs = tl.load(g_org_ptr + base_k + o_r[:, None] * (H * K) + o_k[None, :], mask=m_rk, other=0.0).to(tl.float32)
            if HAS_BIAS:
                b_gs = b_gs + b_bias_p0[None, :]
            if USE_LOWER_BOUND:
                b_gate = lower_bound * tl.sigmoid(b_A_exp * b_gs)
            else:
                b_gate = -b_A_exp * softplus(b_gs)
            b_gate = tl.where(m_rk, b_gate, 0.0)
            b_cs = tl.cumsum(b_gate, axis=0) + b_fwd_carry[None, :]
            b_fwd_carry = b_fwd_carry + tl.sum(b_gate, axis=0)
            tl.store(g_slot + o_r[:, None] * BK + tl.arange(0, BK)[None, :], b_cs * 1.4426950408889634, mask=m_rk)

        tl.debug_barrier()

        base_a = base_k if K == BT else ((bos + t0).to(tl.int64) * H + i_h) * BT
        if SINGLE_BATCH:
            base_b = t0.to(tl.int64) * sb_t.to(tl.int64) + i_h * K
            s_last_idx = (i_t * H + i_h).to(tl.int64) * K + o_k
        else:
            base_b = i_b.to(tl.int64) * sb_b.to(tl.int64) + t0.to(tl.int64) * sb_t.to(tl.int64) + i_h * K
            s_last_idx = ((i_b * NT + i_t) * H + i_h).to(tl.int64) * K + o_k

        b_carry = tl.load(s_last_ptr + s_last_idx, mask=m_k, other=0.0).to(tl.float32)
        b_dbias_acc = tl.zeros([BK], dtype=tl.float32)
        b_dA_acc = tl.sum(tl.zeros([BK], dtype=tl.float32), axis=0)

        nc_eff = min(NC, tl.cdiv(t_rem, BC))
        for rev_i in range(NC):
            i_i = NC - 1 - rev_i
            i_ti_loc = i_i * BC
            if i_ti_loc < t_rem:
                o_c = i_ti_loc + o_i
                m_c = o_c < t_rem
                m_kc = m_c[:, None] & m_k[None, :]
                o_k_slot = tl.arange(0, BK)
                b_g = tl.load(g_slot + o_c[:, None] * BK + o_k_slot[None, :], mask=m_kc, other=0.0).to(tl.float32)
                b_gn = tl.load(g_slot + i_ti_loc * BK + o_k_slot, mask=m_k, other=0.0).to(tl.float32)[None, :]

                b_dq2 = tl.zeros([BC, BK], dtype=tl.float32)
                b_dk2 = tl.zeros([BC, BK], dtype=tl.float32)

                if i_i > 0:
                    for i_j in range(0, i_i):
                        o_j = i_j * BC + o_i
                        m_j = o_j < t_rem
                        m_jk = m_j[:, None] & m_k[None, :]
                        m_dj = m_c[:, None] & (o_j[None, :] < BT)
                        b_kj = tl.load(k_ptr + base_k + o_j[:, None] * (H * K) + o_k[None, :], mask=m_jk, other=0.0)
                        b_gk = tl.load(g_slot + o_j[:, None] * BK + o_k_slot[None, :], mask=m_jk, other=0.0)
                        b_kg_bf = (b_kj * exp2(b_gn - b_gk)).to(tl.bfloat16)
                        b_dAqk = tl.load(dAqk_ptr + base_a + o_c[:, None] * (H * BT) + o_j[None, :], mask=m_dj, other=0.0)
                        b_dAkk = tl.load(dAkk_ptr + base_a + o_c[:, None] * (H * BT) + o_j[None, :], mask=m_dj, other=0.0)
                        b_dq2 = tl.dot(b_dAqk.to(tl.bfloat16), b_kg_bf, b_dq2)
                        b_dk2 = tl.dot(b_dAkk.to(tl.bfloat16), b_kg_bf, b_dk2)
                    b_gqn = exp2(b_g - b_gn)
                    b_dq2 *= b_gqn
                    b_dk2 *= b_gqn

                b_q = tl.load(q_ptr + base_k + o_c[:, None] * (H * K) + o_k[None, :], mask=m_kc, other=0.0)
                b_k = tl.load(k_ptr + base_k + o_c[:, None] * (H * K) + o_k[None, :], mask=m_kc, other=0.0)

                b_gn_d = b_gn - 0.5 * (BC - 1) * GATE_SHIFT
                m_dd = m_c[:, None] & (o_c[None, :] < BT)
                m_i_d = (o_i[:, None] >= o_i[None, :]) & m_c[:, None] & m_c[None, :]
                b_g_d = tl.where(m_c[:, None], b_g - b_gn_d, 0.0)
                exp_g_d = tl.where(m_c[:, None], exp2(b_g_d), 0.0)
                exp_ng_d = tl.where(m_c[:, None], exp2(-b_g_d), 0.0)
                b_k_exp_d = b_k * exp_ng_d

                b_dAqk_d = tl.where(m_i_d, tl.load(dAqk_ptr + base_a + o_c[:, None] * (H * BT) + o_c[None, :], mask=m_dd, other=0.0).to(tl.float32), 0.0)
                b_dq2 += tl.dot(b_dAqk_d, b_k_exp_d, input_precision=SAFE_GATE_PREC) * exp_g_d
                b_dkt = tl.dot(tl.trans(b_dAqk_d), b_q * exp_g_d, input_precision=SAFE_GATE_PREC)

                b_b = tl.load(b_ptr + base_b + o_c[:, None] * sb_t_i32 + o_k[None, :], mask=m_kc, other=0.0).to(tl.float32)
                if FUSE_B_SIGMOID:
                    b_b = B_SCALE * tl.sigmoid(b_b)
                b_dAkk_d = tl.where(m_i_d, tl.load(dAkk_ptr + base_a + o_c[:, None] * (H * BT) + o_c[None, :], mask=m_dd, other=0.0).to(tl.float32), 0.0)
                b_dk2 += tl.dot(b_dAkk_d, b_k_exp_d, input_precision=SAFE_GATE_PREC) * exp_g_d
                b_dkt = (b_dkt + tl.dot(tl.trans(b_dAkk_d), (b_k * b_b) * exp_g_d, input_precision=SAFE_GATE_PREC)) * exp_ng_d

                b_gk_exp = exp2(b_g)
                b_dq_r = tl.load(dq_raw_ptr + base_k + o_c[:, None] * (H * K) + o_k[None, :], mask=m_kc, other=0.0).to(tl.float32)
                b_dq2 = b_dq2 + b_dq_r * (b_gk_exp * scale)
                b_dg2 = b_q * b_dq2
                tl.store(dq2_ptr + base_k + o_c[:, None] * (H * K) + o_k[None, :], b_dq2.to(dq2_ptr.dtype.element_ty), mask=m_kc)

                b_dkgb_r = tl.load(dkgb_ptr + base_k + o_c[:, None] * (H * K) + o_k[None, :], mask=m_kc, other=0.0).to(tl.float32)
                b_dk_comb = b_dk2 + b_dkgb_r * b_gk_exp
                b_db_out = b_dk_comb * b_k
                if FUSE_B_SIGMOID:
                    b_db_out = b_db_out * b_b * (1.0 - b_b * INV_B_SCALE)
                tl.store(db2_ptr + base_k + o_c[:, None] * (H * K) + o_k[None, :], b_db_out.to(db2_ptr.dtype.element_ty), mask=m_kc)
                b_dk_l = b_dk_comb * b_b

                if i_i < nc_eff - 1:
                    b_dkt_u = tl.zeros([BC, BK], dtype=tl.float32)
                    b_gn_u = tl.load(g_slot + (min(i_ti_loc + BC, t_rem) - 1) * BK + o_k_slot, mask=m_k, other=0.0).to(tl.float32)[None, :]
                    for i_j in range(i_i + 1, nc_eff):
                        o_j = i_j * BC + o_i
                        m_j = o_j < t_rem
                        m_jk = m_j[:, None] & m_k[None, :]
                        m_dj = (o_c[:, None] < BT) & m_j[None, :]
                        b_gk = tl.load(g_slot + o_j[:, None] * BK + o_k_slot[None, :], mask=m_jk, other=0.0).to(tl.float32)
                        b_gkn = tl.where(m_j[:, None], exp2(b_gk - b_gn_u), 0.0)
                        b_qj = tl.load(q_ptr + base_k + o_j[:, None] * (H * K) + o_k[None, :], mask=m_jk, other=0.0)
                        b_dAqk_u = tl.load(dAqk_ptr + base_a + o_c[:, None] + o_j[None, :] * (H * BT), mask=m_dj, other=0.0)
                        b_dkt_u = tl.dot(b_dAqk_u.to(tl.bfloat16), (b_qj * b_gkn).to(tl.bfloat16), b_dkt_u)

                        b_bj = tl.load(b_ptr + base_b + o_j[:, None] * sb_t_i32 + o_k[None, :], mask=m_jk, other=0.0).to(tl.float32)
                        if FUSE_B_SIGMOID:
                            b_bj = B_SCALE * tl.sigmoid(b_bj)
                        b_kbj = tl.load(k_ptr + base_k + o_j[:, None] * (H * K) + o_k[None, :], mask=m_jk, other=0.0) * b_bj
                        b_dAkk_u = tl.load(dAkk_ptr + base_a + o_c[:, None] + o_j[None, :] * (H * BT), mask=m_dj, other=0.0)
                        b_dkt_u = tl.dot(b_dAkk_u.to(tl.bfloat16), (b_kbj * b_gkn).to(tl.bfloat16), b_dkt_u)
                    b_dkt = b_dkt + b_dkt_u * exp2(b_gn_u - b_g)

                b_gn_chunk = tl.load(g_slot + last_loc * BK + o_k_slot, mask=m_k, other=0.0).to(tl.float32)
                b_dk_r = tl.load(dk_raw_ptr + base_k + o_c[:, None] * (H * K) + o_k[None, :], mask=m_kc, other=0.0).to(tl.float32)
                b_dk_inter = b_dk_r * tl.where(m_c[:, None], exp2(b_gn_chunk[None, :] - b_g), 0.0)
                b_dg2 = b_dg2 + (b_dk_l - b_dkt - b_dk_inter) * b_k
                b_dk2_out = b_dk_l + b_dk_inter + b_dkt
                tl.store(dk2_ptr + base_k + o_c[:, None] * (H * K) + o_k[None, :], b_dk2_out.to(dk2_ptr.dtype.element_ty), mask=m_kc)

                b_dg2 = tl.where(m_kc, b_dg2, 0.0)
                b_dyg = tl.cumsum(b_dg2, axis=0, reverse=True) + b_carry[None, :]
                b_carry = b_carry + tl.sum(b_dg2, axis=0)

                b_gorg = tl.load(g_org_ptr + base_k + o_c[:, None] * (H * K) + o_k[None, :], mask=m_kc, other=0.0).to(tl.float32)
                if HAS_BIAS:
                    b_bias = tl.load(dt_bias_ptr + i_h * K + o_k, mask=m_k, other=0.0).to(tl.float32)
                    b_gorg = b_gorg + b_bias[None, :]
                if USE_LOWER_BOUND:
                    b_sig = tl.sigmoid(b_A_exp * b_gorg)
                    b_dg_out = tl.where(m_kc, (b_dyg * (lower_bound * b_sig * (1.0 - b_sig))) * b_A_exp, 0.0)
                    b_dA_acc = b_dA_acc + tl.sum(tl.sum(b_dg_out * b_gorg, axis=1), axis=0)
                else:
                    b_neg_A = -b_A_exp
                    b_yg = b_neg_A * softplus(b_gorg)
                    b_dg_out = tl.where(m_kc, b_neg_A * (b_dyg * tl.sigmoid(b_gorg)), 0.0)
                    b_dA_acc = b_dA_acc + tl.sum(tl.sum(tl.where(m_kc, b_dyg * b_yg, 0.0), axis=1), axis=0)
                if HAS_BIAS:
                    b_dbias_acc = b_dbias_acc + tl.sum(b_dg_out, axis=0)
                tl.store(dg_out_ptr + base_k + o_c[:, None] * (H * K) + o_k[None, :], b_dg_out.to(dg_out_ptr.dtype.element_ty), mask=m_kc)

        if SINGLE_BATCH:
            if NK == 1:
                tl.store(dA_partial_ptr + i_t.to(tl.int64) * H + i_h, b_dA_acc)
            else:
                tl.store(dA_partial_ptr + (i_k * NT + i_t).to(tl.int64) * H + i_h, b_dA_acc)
            if HAS_BIAS:
                tl.store(dbias_partial_ptr + (i_t.to(tl.int64) * H + i_h) * K + o_k, b_dbias_acc, mask=m_k)
        else:
            if NK == 1:
                tl.store(dA_partial_ptr + (i_b * NT + i_t).to(tl.int64) * H + i_h, b_dA_acc)
            else:
                tl.store(dA_partial_ptr + ((i_b * NK + i_k) * NT + i_t).to(tl.int64) * H + i_h, b_dA_acc)
            if HAS_BIAS:
                tl.store(dbias_partial_ptr + ((i_b * NT + i_t).to(tl.int64) * H + i_h) * K + o_k, b_dbias_acc, mask=m_k)

        tl.debug_barrier()


def chunk_gdn2_bwd_intra_gate_dqkg_fused(
    q: torch.Tensor,
    k: torch.Tensor,
    g: torch.Tensor | None,
    b: torch.Tensor,
    dAqk: torch.Tensor,
    dAkk: torch.Tensor,
    dq_raw: torch.Tensor,
    dk_raw: torch.Tensor,
    dkgb: torch.Tensor,
    s_last: torch.Tensor,
    g_org: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor | None,
    scale: float,
    chunk_size: int = 64,
    safe_gate: bool = False,
    lower_bound: float | None = None,
    use_bw_sigmoid_in_kernel: bool = False,
    b_scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Wave 8 Plan B Kernel 2 + Wave 9A/9B wrapper: intra + WY/inter dq/dk/db/dg + reverse-cumsum + raw gate bwd."""
    _use_bf16_dot = (
        os.environ.get("GDN2_INTRA_BF16_DOT", "1") == "1"
        and q.dtype == torch.bfloat16
    )
    B, T, H, K = k.shape
    BT = int(chunk_size)
    BC = min(16, BT)
    _bk_default = "64" if (IS_NVIDIA_HOPPER or (check_shared_mem('ada') and _use_bf16_dot)) else "32"
    _bk_raw = os.environ.get("GDN2_BWD_INTRA_BK", "auto").strip().lower()
    _bk_env = int(_bk_default) if _bk_raw in ("", "auto") else int(_bk_raw)
    if _bk_env not in (16, 32, 64):
        raise RuntimeError(f"GDN2_BWD_INTRA_BK must be 16|32|64, got {_bk_env}")
    BK = min(_bk_env, triton.next_power_of_2(K))
    NT = triton.cdiv(T, BT)
    NC = triton.cdiv(BT, BC)
    NK = triton.cdiv(K, BK)

    if b.stride(-1) != 1 or (H > 1 and b.stride(2) != K):
        b = b.contiguous()
    sb_b, sb_t = int(b.stride(0)), int(b.stride(1))

    dq2 = torch.empty_like(q)
    dk2 = torch.empty_like(k)
    db2 = torch.empty((B, T, H, K), device=b.device, dtype=b.dtype)
    dg_out = torch.empty_like(g_org)
    b_scale_f = float(b_scale)
    inv_b_scale_f = 0.0 if b_scale_f == 0.0 else (1.0 / b_scale_f)

    _want_bwd_pers_g = os.environ.get("GDN2_BWD_INTRA_PERSISTENT_G", "1") == "1"
    _need_pers_for_missing_g = (g is None) or (g.shape[1] != T)
    _bk64_bwd = _use_persistent_bk64(k.device)
    _force_bwd_pers = os.environ.get("GDN2_BWD_INTRA_PERSISTENT_G_FORCE", "auto").strip().lower()
    if _force_bwd_pers not in ("auto", "0", "1"):
        raise RuntimeError(
            f"GDN2_BWD_INTRA_PERSISTENT_G_FORCE must be auto|0|1, got {_force_bwd_pers!r}"
        )
    _use_bwd_pers_g = (
        _want_bwd_pers_g
        and safe_gate
        and BT == 64
        and K <= 64
        and q.dtype == torch.bfloat16
        and (
            _force_bwd_pers == "1"
            or (_need_pers_for_missing_g and _force_bwd_pers != "0")
            or (_bk64_bwd and _force_bwd_pers != "0")
        )
    )
    if _use_bwd_pers_g:
        BK_p = min(64 if _bk64_bwd else 32, triton.next_power_of_2(max(16, K)))
        NK_p = triton.cdiv(K, BK_p)
        dA_partial = A_log.new_empty((B, NK_p, NT, H), dtype=torch.float32)
        dbias_partial = (
            dt_bias.new_empty((B * NT, H * K), dtype=torch.float32)
            if dt_bias is not None
            else None
        )
        sm_count = int(torch.cuda.get_device_properties(k.device).multi_processor_count)
        num_ctas = max(1, 2 * sm_count)
        g_scratch, _ = _get_wave17_persistent_scratch(k.device, num_ctas, BT, BK_p, need_akk=False)
        total_tasks = (NK_p * NT * H) if B == 1 else (NK_p * NT * B * H)
        use_lb = lower_bound is not None
        lb_val = float(lower_bound) if use_lb else -5.0
        gate_shift = (-float(lower_bound) if use_lb else 2.0) * RCP_LN2
        chunk_gdn2_bwd_kernel_intra_gate_dqkg_persistent_g[(min(num_ctas, total_tasks),)](
            q_ptr=q,
            k_ptr=k,
            b_ptr=b,
            dAqk_ptr=dAqk,
            dAkk_ptr=dAkk,
            dq_raw_ptr=dq_raw,
            dk_raw_ptr=dk_raw,
            dkgb_ptr=dkgb,
            s_last_ptr=s_last,
            dq2_ptr=dq2,
            dk2_ptr=dk2,
            db2_ptr=db2,
            g_org_ptr=g_org,
            A_log_ptr=A_log,
            dt_bias_ptr=(A_log if dt_bias is None else dt_bias),
            dg_out_ptr=dg_out,
            dA_partial_ptr=dA_partial,
            dbias_partial_ptr=(dA_partial if dbias_partial is None else dbias_partial),
            g_scratch_ptr=g_scratch,
            scale=scale,
            lower_bound=lb_val,
            sb_b=sb_b,
            sb_t=sb_t,
            B=B,
            T=T,
            NT=NT,
            H=H,
            K=K,
            BT=BT,
            BC=BC,
            BK=BK_p,
            NC=NC,
            NK=NK_p,
            NUM_CTAS=num_ctas,
            GATE_SHIFT=gate_shift,
            HAS_BIAS=(dt_bias is not None),
            USE_LOWER_BOUND=use_lb,
            FUSE_B_SIGMOID=bool(use_bw_sigmoid_in_kernel),
            B_SCALE=b_scale_f,
            INV_B_SCALE=inv_b_scale_f,
            SAFE_GATE_PREC='ieee',
            SINGLE_BATCH=(B == 1),
            num_warps=4,
            num_stages=(2 if B == 1 else 1),
        )
        dA_log, dt_bias_grad = _reduce_da_dbias(dA_partial, dbias_partial, A_log, dt_bias)
        _GDN2_INTRA_STATS["bwd_intra_persistent_g_hits"] += 1
        if BK_p == 64:
            _GDN2_INTRA_STATS["bwd_intra_pers_bk64_hits"] += 1
        _GDN2_INTRA_STATS["bwd_intra_gate_fused_hits"] += 1
        _GDN2_INTRA_STATS["bwd_intra_gate_dqkg_hits"] += 1
        _GDN2_INTRA_STATS["bwd_bf16_dot_hits"] += 1
        if use_bw_sigmoid_in_kernel:
            _GDN2_INTRA_STATS["bwd_bw_sigmoid_fused_hits"] += 1
        return dq2, dk2, db2, dg_out, dA_log, dt_bias_grad

    dA_partial = A_log.new_empty((B, NK, NT, H), dtype=torch.float32)
    dbias_partial = (
        dt_bias.new_empty((B * NT, H * K), dtype=torch.float32)
        if dt_bias is not None
        else None
    )

    if _need_pers_for_missing_g:
        _GDN2_INTRA_STATS["bwd_intra_persistent_g_fallbacks"] += 1
        if os.environ.get("GDN2_REQUIRE_WAVE17_FUSIONS", "0") == "1" and K <= 64:
            raise RuntimeError(
                "GDN2_REQUIRE_WAVE17_FUSIONS=1 but bwd persistent-g cannot run for missing full g: "
                f"want={_want_bwd_pers_g}, safe_gate={safe_gate}, BT={BT}, K={K}, dtype={q.dtype}"
            )
        from fla.ops.kda.gate import kda_gate_chunk_cumsum
        g = kda_gate_chunk_cumsum(
            g=g_org,
            A_log=A_log,
            dt_bias=dt_bias,
            scale=RCP_LN2,
            chunk_size=BT,
            lower_bound=lower_bound,
        )

    grid = (NK * NT, B * H)
    chunk_gdn2_bwd_kernel_intra_gate_dqkg[grid](
        q=q,
        k=k,
        g=g,
        b=b,
        dAqk=dAqk,
        dAkk=dAkk,
        dq_raw=dq_raw,
        dk_raw=dk_raw,
        dkgb=dkgb,
        s_last=s_last,
        dq2=dq2,
        dk2=dk2,
        db2=db2,
        g_org=g_org,
        A_log=A_log,
        dt_bias=dt_bias,
        dg_out=dg_out,
        dA_partial=dA_partial,
        dbias_partial=dbias_partial,
        scale=scale,
        lower_bound=lower_bound,
        sb_b=sb_b,
        sb_t=sb_t,
        B=B,
        T=T,
        NT=NT,
        H=H,
        K=K,
        BT=BT,
        BC=BC,
        BK=BK,
        NC=NC,
        NK=NK,
        SAFE_GATE=safe_gate,
        GATE_SHIFT=(-lower_bound if lower_bound is not None else 2.) * RCP_LN2,
        USE_GATHER=IS_GATHER_SUPPORTED,
        USE_BF16_DOT=_use_bf16_dot,
        FUSE_B_SIGMOID=bool(use_bw_sigmoid_in_kernel),
        B_SCALE=b_scale_f,
        INV_B_SCALE=inv_b_scale_f,
    )
    dA_log, dt_bias_grad = _reduce_da_dbias(dA_partial, dbias_partial, A_log, dt_bias)
    _GDN2_INTRA_STATS["bwd_intra_gate_fused_hits"] += 1
    _GDN2_INTRA_STATS["bwd_intra_gate_dqkg_hits"] += 1
    if _use_bf16_dot:
        _GDN2_INTRA_STATS["bwd_bf16_dot_hits"] += 1
    if use_bw_sigmoid_in_kernel:
        _GDN2_INTRA_STATS["bwd_bw_sigmoid_fused_hits"] += 1
    return dq2, dk2, db2, dg_out, dA_log, dt_bias_grad


def chunk_gdn2_bwd_intra(
    q: torch.Tensor,
    k: torch.Tensor,
    g: torch.Tensor,
    b: torch.Tensor,
    dAqk: torch.Tensor,
    dAkk: torch.Tensor,
    dq: torch.Tensor,
    dk: torch.Tensor,
    db: torch.Tensor,
    dg: torch.Tensor,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    chunk_size: int = 64,
    safe_gate: bool = False,
    lower_bound: float | None = None,
):
    """Intra-chunk backward: q, k, g, b contributions from dAqk, dAkk.

    Adds the intra-chunk piece of db (channel-wise, K-dim) to the running ``db``
    accumulator passed in.
    """
    B, T, H, K = k.shape
    BT = chunk_size
    BC = min(16, BT)
    BK = min(32, triton.next_power_of_2(K))

    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    NC = triton.cdiv(BT, BC)
    NK = triton.cdiv(K, BK)

    dq2 = torch.empty_like(q)
    dk2 = torch.empty_like(k)
    db2 = torch.empty_like(b)
    # Keep dg2 distinct from dg: chunk_gdn2_bwd_kernel_intra uses @fla_cache_autotune,
    # so mutating dg in-place without restore_value would accumulate across autotune trials.
    dg2 = torch.empty_like(dg, dtype=torch.float32)

    grid = (NK * NC * NT, B * H)
    chunk_gdn2_bwd_kernel_intra[grid](
        q=q,
        k=k,
        g=g,
        b=b,
        dAqk=dAqk,
        dAkk=dAkk,
        dq=dq,
        dq2=dq2,
        dk=dk,
        dk2=dk2,
        dg=dg,
        dg2=dg2,
        db=db,
        db2=db2,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        B=B,
        T=T,
        H=H,
        K=K,
        BT=BT,
        BC=BC,
        BK=BK,
        NC=NC,
        SAFE_GATE=safe_gate,
        USE_GATHER=IS_GATHER_SUPPORTED,
        GATE_SHIFT=(-lower_bound if lower_bound is not None else 2.) * RCP_LN2,
    )
    dq = dq2
    dk = dk2
    db = db2
    dg = dg2
    _GDN2_INTRA_STATS["bwd_intra_unfused_hits"] += 1
    return dq, dk, db, dg
