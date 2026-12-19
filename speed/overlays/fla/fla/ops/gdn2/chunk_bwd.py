# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

r"""
Backward pipeline for GDN-2 chunkwise training.

This file owns the GDN-2-specific WY-aware backward kernel and the end-to-end
backward orchestration. The inter-chunk state-recurrence backward
(``chunk_gated_delta_rule_bwd_dhu``) and the dAv backward
(``chunk_kda_bwd_dAv``) are shared with KDA and imported as-is.

The crux of the GDN-2 backward is the WY-aware vector-Jacobian product through
``A = (I + tril(T,-1))^{-1}``. For a scalar write strength ``beta`` the
contribution of ``u`` to ``dA`` factors as ``dU @ (beta * V)^T = beta * (dU @
V^T)``, so KDA can apply ``beta`` as a row-scalar post-multiply. GDN-2 replaces
``beta`` with two channel-wise gates ``b`` (key axis) and ``w_gate`` (value
axis) that live on different axes; no scalar post-scale can recover them. The
kernel therefore bakes the gates directly into the dA accumulation:

    dA += dU @ (w_gate * V)^T
    dA += dW @ (b * exp(gk) * K)^T

and produces the partial gradients db (channel-wise, K-dim) and dw (channel-
wise, V-dim) at the same time.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl

from fla.backends import dispatch
from fla.ops.common.chunk_delta_h import (
    _DELTA_H_WAVE17_STATS,
    chunk_gated_delta_rule_bwd_dhu,
    chunk_gated_delta_rule_fwd_h,
)
from fla.ops.cp.chunk_delta_h import chunk_gated_delta_rule_bwd_dhu_pre_process, expand_h0
from fla.ops.gdn2.chunk_intra import (
    _GDN2_INTRA_STATS,
    _reduce_da_dbias,
    chunk_gdn2_bwd_intra,
    chunk_gdn2_bwd_intra_gate_dqkg_fused,
    chunk_gdn2_bwd_intra_gate_fused,
)
from fla.ops.gdn2.wy_fast import recompute_w_u_fwd_gdn2
from fla.ops.gdn2.wy_intra_gate_tilelang import (
    can_skip_v_new_for_tilelang_wy_intra,
    can_use_tilelang_wy_intra_fused,
    run_tilelang_wy_intra_gate_bwd_into,
)
from fla.ops.kda.chunk_bwd import chunk_kda_bwd_dAv
from fla.ops.kda.gate import kda_gate_bwd, kda_gate_chunk_cumsum
try:
    from fla.ops.kda.gate import kda_gate_cumsum_bwd_d128
except Exception:
    kda_gate_cumsum_bwd_d128 = None
from fla.ops.utils import chunk_local_cumsum, prepare_chunk_indices
from fla.ops.utils.cache import fla_cache_autotune
from fla.ops.utils.constant import RCP_LN2
from fla.ops.utils.op import exp2
from fla.utils import IS_NVIDIA_HOPPER, TRITON_ABOVE_3_6_0, autotune_cache_kwargs, check_shared_mem

if TYPE_CHECKING:
    from fla.ops.cp import FLACPContext


_GDN2_BWD_STATS: dict[str, int] = {
    "wy_bf16_intermediate_hits": 0,
    "wy_fp32_intermediate_hits": 0,
    "wy_factored_hits": 0,
    "wy_legacy_hits": 0,
    "dA_bf16_hits": 0,
    "dA_fp32_hits": 0,
    "wy_bw_sigmoid_fused_hits": 0,
    "partial_h_only_recompute_hits": 0,
    "full_core_recompute_hits": 0,
    "bwd_fuse_dav_hits": 0,
    "bwd_fuse_dav_fallbacks": 0,
    "bwd_g_last_only_hits": 0,
    "bwd_g_last_materialized_fallbacks": 0,
    "bwd_core_recomp_g_compact_hits": 0,
    "wy_intra_cuda_fused_hits": 0,
    "wy_intra_cuda_fused_fallbacks": 0,
    "wy_intra_tilelang_fused_hits": 0,
    "wy_intra_tilelang_fused_fallbacks": 0,
}


def get_gdn2_bwd_stats(reset: bool = False) -> dict[str, int]:
    stats = dict(_GDN2_BWD_STATS)
    if reset:
        for k in _GDN2_BWD_STATS:
            _GDN2_BWD_STATS[k] = 0
    return stats


def _wy_dqkg_configs() -> list[triton.Config]:
    if IS_NVIDIA_HOPPER:
        return [
            triton.Config({'BK': BK, 'BV': BV}, num_warps=8, num_stages=num_stages)
            for BK, BV in [(16, 16), (16, 32), (32, 32), (32, 64), (64, 32)]
            for num_stages in [1, 2]
        ]
    # Wave 5-P0B: With 32x32 block-triangular dA updates (skipping the dead
    # upper-right 32x32 quadrant, 4x smaller dA accumulator), int32 local chunk
    # offsets, and immediate b_dkgb contraction before g/q/k/b loads,
    # (BK=32, BV=64/32, W=8, S=1) hit 0 register spills on Ada/SM120 with
    # 24 KiB SMEM (<= 48 KiB SM120 limit) and beat the spilled baseline.
    if check_shared_mem('ada'):
        return [
            triton.Config({'BK': 32, 'BV': 64 if TRITON_ABOVE_3_6_0 else 32}, num_warps=8, num_stages=1),
        ]
    return [
        triton.Config({'BK': BK, 'BV': BV}, num_warps=8, num_stages=1)
        for BK, BV in [(16, 16), (16, 32), (32, 32)]
    ]


@triton.jit
def _split_rows_halves(x, BH: tl.constexpr, BN: tl.constexpr):
    """Split a [2*BH, BN] tile into top [BH, BN] and bottom [BH, BN] halves in registers."""
    x3 = tl.reshape(x, [2, BH, BN])
    x3p = tl.permute(x3, [1, 2, 0])
    return tl.split(x3p)


@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@fla_cache_autotune(
    configs=_wy_dqkg_configs(),
    # NOTE: H is excluded on purpose -- it only scales the grid (NT, B * H) and
    # strides addressing, so it does not shape the work the BK/BV sweep tunes.
    key=['BT', 'K', 'V', 'STATE_V_FIRST'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def chunk_gdn2_bwd_kernel_wy_dqkg_fused(
    q,
    k,
    v,
    v_new,
    g,
    b,
    w_gate,
    A,
    h,
    do,
    dh,
    dq,
    dk,
    dv,
    dv2,
    dg,
    db,
    dw,
    dA,
    cu_seqlens,
    chunk_indices,
    scale,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    STATE_V_FIRST: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_t = tl.program_id(0)
    i_bh = tl.program_id(1)
    i_b, i_h = i_bh // H, i_bh % H

    if IS_VARLEN:
        i_tg = i_t.to(tl.int64)
        i_n, i_t_val = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(chunk_indices + i_t * 2 + 1).to(tl.int32)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = (eos - bos).to(tl.int32)
        t0 = i_t_val * BT
    else:
        NT = tl.cdiv(T, BT)
        i_tg = i_b.to(tl.int64) * NT + i_t.to(tl.int64)
        bos = i_b.to(tl.int64) * T
        t0 = i_t * BT

    if t0 >= T:
        return

    t_rem = T - t0
    last_loc = tl.minimum(BT, t_rem) - 1

    # Shift to chunk start once in scalar int64; all 2D offsets inside the chunk are int32!
    t_loc = tl.arange(0, BT)
    o_A = tl.arange(0, BT)
    m_t = t_loc < t_rem
    m_last = (t_loc == last_loc)
    m_AT = (o_A[:, None] < BT) & m_t[None, :]
    m_dA = m_t[:, None] & (o_A[None, :] < BT)

    base_k = ((bos + t0) * H + i_h) * K
    base_v = ((bos + t0) * H + i_h) * V
    base_a = ((bos + t0) * H + i_h) * BT
    base_h = (i_tg * H + i_h) * (K * V)

    a_off_t = o_A[:, None] + t_loc[None, :] * (H * BT)
    a_off = t_loc[:, None] * (H * BT) + o_A[None, :]

    USE_TRI_SPLIT: tl.constexpr = (BT >= 32) and ((BT % 2) == 0)
    BH: tl.constexpr = BT // 2 if USE_TRI_SPLIT else BT

    # Phase 1: Value-side WY backward (dv2, dw, and V-contribution to dA).
    # For BT>=32 (production BT=64), split dA into 3 lower-triangular [BH, BH]
    # blocks (skipping the dead upper-right quadrant, 4x smaller accumulator -> 0 spills).
    b_A_p1 = tl.load(A + base_a + a_off_t, mask=m_AT, other=0.0)
    if USE_TRI_SPLIT:
        o_h0 = tl.arange(0, BH)
        o_h1 = BH + tl.arange(0, BH)
        m_t0 = o_h0 < t_rem
        m_t1 = o_h1 < t_rem
        da00_off = o_h0[:, None] * (H * BT) + o_h0[None, :]
        da10_off = o_h1[:, None] * (H * BT) + o_h0[None, :]
        da11_off = o_h1[:, None] * (H * BT) + o_h1[None, :]
        m_da00 = m_t0[:, None] & (o_h0[None, :] < BT)
        m_da10 = m_t1[:, None] & (o_h0[None, :] < BT)
        m_da11 = m_t1[:, None] & (o_h1[None, :] < BT)

        b_dA00 = tl.zeros([BH, BH], dtype=tl.float32)
        b_dA10 = tl.zeros([BH, BH], dtype=tl.float32)
        b_dA11 = tl.zeros([BH, BH], dtype=tl.float32)
        for i_v in range(tl.cdiv(V, BV)):
            o_v = i_v * BV + tl.arange(0, BV)
            m_vv = m_t[:, None] & (o_v[None, :] < V)
            v_off = t_loc[:, None] * (H * V) + o_v[None, :]

            b_v = tl.load(v + base_v + v_off, mask=m_vv, other=0.0)
            b_dv = tl.load(dv + base_v + v_off, mask=m_vv, other=0.0)
            b_wg = tl.load(w_gate + base_v + v_off, mask=m_vv, other=0.0)
            b_vw = (b_v * b_wg).to(b_dv.dtype)
            dv0, dv1 = _split_rows_halves(b_dv, BH, BV)
            vw0, vw1 = _split_rows_halves(b_vw, BH, BV)
            b_dA00 = tl.dot(dv0, tl.trans(vw0), b_dA00)
            b_dA10 = tl.dot(dv1, tl.trans(vw0), b_dA10)
            b_dA11 = tl.dot(dv1, tl.trans(vw1), b_dA11)

            b_dvb = tl.dot(b_A_p1, b_dv)
            tl.store(dv2 + base_v + v_off, (b_dvb * b_wg).to(dv2.dtype.element_ty), mask=m_vv)
            tl.store(dw + base_v + v_off, (b_dvb * b_v).to(dw.dtype.element_ty), mask=m_vv)
        tl.store(dA + base_a + da00_off, b_dA00.to(dA.dtype.element_ty), mask=m_da00)
        tl.store(dA + base_a + da10_off, b_dA10.to(dA.dtype.element_ty), mask=m_da10)
        tl.store(dA + base_a + da11_off, b_dA11.to(dA.dtype.element_ty), mask=m_da11)
    else:
        b_dA = tl.zeros([BT, BT], dtype=tl.float32)
        for i_v in range(tl.cdiv(V, BV)):
            o_v = i_v * BV + tl.arange(0, BV)
            m_vv = m_t[:, None] & (o_v[None, :] < V)
            v_off = t_loc[:, None] * (H * V) + o_v[None, :]

            b_v = tl.load(v + base_v + v_off, mask=m_vv, other=0.0)
            b_dv = tl.load(dv + base_v + v_off, mask=m_vv, other=0.0)
            b_wg = tl.load(w_gate + base_v + v_off, mask=m_vv, other=0.0)
            b_dA = tl.dot(b_dv, tl.trans((b_v * b_wg).to(b_dv.dtype)), b_dA)

            b_dvb = tl.dot(b_A_p1, b_dv)
            tl.store(dv2 + base_v + v_off, (b_dvb * b_wg).to(dv2.dtype.element_ty), mask=m_vv)
            tl.store(dw + base_v + v_off, (b_dvb * b_v).to(dw.dtype.element_ty), mask=m_vv)
        tl.store(dA + base_a + a_off, b_dA.to(dA.dtype.element_ty), mask=m_dA)

    # Phase 2: Key-side inter-chunk + WY backward with minimal live register set.
    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = o_k < K
        m_kk = m_t[:, None] & m_k[None, :]

        b_dq = tl.zeros([BT, BK], dtype=tl.float32)
        b_dk = tl.zeros([BT, BK], dtype=tl.float32)
        b_dw_flow = tl.zeros([BT, BK], dtype=tl.float32)
        b_dgk = tl.zeros([BK], dtype=tl.float32)

        for i_v in range(tl.cdiv(V, BV)):
            o_v = i_v * BV + tl.arange(0, BV)
            m_vv = m_t[:, None] & (o_v[None, :] < V)
            m_hv = (o_v[:, None] < V) & m_k[None, :]
            v_off = t_loc[:, None] * (H * V) + o_v[None, :]
            if STATE_V_FIRST:
                h_off = o_v[:, None] * K + o_k[None, :]
            else:
                h_off = o_v[:, None] + o_k[None, :] * V

            b_h = tl.load(h + base_h + h_off, mask=m_hv, other=0.0)
            b_do = tl.load(do + base_v + v_off, mask=m_vv, other=0.0)
            b_dq = tl.dot(b_do, b_h.to(b_do.dtype), b_dq)
            b_dv = tl.load(dv + base_v + v_off, mask=m_vv, other=0.0)
            b_dw_flow = tl.dot(b_dv.to(b_do.dtype), b_h.to(b_do.dtype), b_dw_flow)
            b_dh = tl.load(dh + base_h + h_off, mask=m_hv, other=0.0)
            b_dgk += tl.sum(b_h * b_dh, axis=0)
            b_v_new = tl.load(v_new + base_v + v_off, mask=m_vv, other=0.0)
            b_dk = tl.dot(b_v_new, b_dh.to(b_v_new.dtype), b_dk)

        # Contract A @ (-dw_flow) BEFORE loading g/q/k/b so b_dw_flow shrinks to BF16
        # and b_A_k dies before any key-side tiles enter registers.
        b_dw_flow_t = (-b_dw_flow).to(A.dtype.element_ty)
        b_A_k = tl.load(A + base_a + a_off_t, mask=m_AT, other=0.0)
        b_dkgb = tl.dot(b_A_k, b_dw_flow_t)

        k_off = t_loc[:, None] * (H * K) + o_k[None, :]
        b_g = tl.load(g + base_k + k_off, mask=m_kk, other=0.0).to(tl.float32)
        b_gk_exp = exp2(b_g)
        b_dq = b_dq * b_gk_exp * scale
        tl.store(dq + base_k + k_off, b_dq.to(dq.dtype.element_ty), mask=m_kk)

        b_dg = tl.load(q + base_k + k_off, mask=m_kk, other=0.0) * b_dq
        b_gn = tl.load(g + base_k + last_loc * (H * K) + o_k, mask=m_k, other=0.0).to(tl.float32)
        b_dk = b_dk * tl.where(m_t[:, None], exp2(b_gn[None, :] - b_g), 0.0)
        b_k = tl.load(k + base_k + k_off, mask=m_kk, other=0.0)
        b_kdk = b_k * b_dk
        b_dg = b_dg - b_kdk + m_last[:, None] * (b_dgk * exp2(b_gn) + tl.sum(b_kdk, axis=0))

        b_gb = b_gk_exp * tl.load(b + base_k + k_off, mask=m_kk, other=0.0)
        tl.store(dk + base_k + k_off, (b_dk + b_dkgb * b_gb).to(dk.dtype.element_ty), mask=m_kk)
        tl.store(db + base_k + k_off, (b_dkgb * (b_k * b_gk_exp)).to(db.dtype.element_ty), mask=m_kk)
        b_kg_b = b_k * b_gb
        tl.store(dg + base_k + k_off, (b_dg + b_kg_b * b_dkgb).to(dg.dtype.element_ty), mask=m_kk)

        # Accumulate key-side dA using [BH, BH] lower-triangular blocks (4x smaller acc -> 0 spills).
        if USE_TRI_SPLIT:
            dw0, dw1 = _split_rows_halves(b_dw_flow_t, BH, BK)
            kg0, kg1 = _split_rows_halves(b_kg_b.to(A.dtype.element_ty), BH, BK)
            t00 = tl.load(dA + base_a + da00_off, mask=m_da00, other=0.0).to(tl.float32)
            t00 = tl.dot(dw0, tl.trans(kg0), t00)
            tl.store(dA + base_a + da00_off, t00.to(dA.dtype.element_ty), mask=m_da00)
            t10 = tl.load(dA + base_a + da10_off, mask=m_da10, other=0.0).to(tl.float32)
            t10 = tl.dot(dw1, tl.trans(kg0), t10)
            tl.store(dA + base_a + da10_off, t10.to(dA.dtype.element_ty), mask=m_da10)
            t11 = tl.load(dA + base_a + da11_off, mask=m_da11, other=0.0).to(tl.float32)
            t11 = tl.dot(dw1, tl.trans(kg1), t11)
            tl.store(dA + base_a + da11_off, t11.to(dA.dtype.element_ty), mask=m_da11)
        else:
            b_dA_k = tl.load(dA + base_a + a_off, mask=m_dA, other=0.0).to(tl.float32)
            b_dA_k = tl.dot(b_dw_flow_t, tl.trans(b_kg_b.to(A.dtype.element_ty)), b_dA_k)
            tl.store(dA + base_a + a_off, b_dA_k.to(dA.dtype.element_ty), mask=m_dA)

    # Mask the load with strictly lower-triangular m_A so the unwritten upper-right
    # quadrant of dA is never read (safe even against NaN-poisoned allocator buffers).
    m_A = (t_loc[:, None] > o_A[None, :]) & (m_t[:, None] & m_t[None, :])
    b_dA_fin = tl.load(dA + base_a + a_off, mask=m_A, other=0.0).to(tl.float32)
    b_A_fin = tl.load(A + base_a + a_off_t, mask=m_AT, other=0.0)
    b_dA_fin = tl.dot(b_dA_fin.to(b_A_fin.dtype), b_A_fin)
    b_dA_fin = tl.dot(b_A_fin, b_dA_fin.to(b_A_fin.dtype))
    b_dA_fin = tl.where(m_A, -b_dA_fin, 0.0)
    tl.store(dA + base_a + a_off, b_dA_fin.to(dA.dtype.element_ty), mask=m_dA)


@dispatch('gdn2')
def chunk_gdn2_bwd_wy_dqkg_fused(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    v_new: torch.Tensor,
    g: torch.Tensor,
    b: torch.Tensor,
    w_gate: torch.Tensor,
    A: torch.Tensor,
    h: torch.Tensor,
    do: torch.Tensor,
    dh: torch.Tensor,
    dv: torch.Tensor,
    scale: float | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
    state_v_first: bool = False,
):
    """Fused WY backward producing dq, dk, dv, db (K-dim), dw (V-dim), dg, dA."""
    B, T, H, K, V = *k.shape, v.shape[-1]
    BT = chunk_size

    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)

    use_bf16_inter = (
        os.environ.get("GDN2_BWD_INTERMEDIATE_BF16", "1") == "1"
        and q.dtype == torch.bfloat16
    )
    inter_dtype = torch.bfloat16 if use_bf16_inter else torch.float32
    if use_bf16_inter:
        _GDN2_BWD_STATS["wy_bf16_intermediate_hits"] += 1
    else:
        _GDN2_BWD_STATS["wy_fp32_intermediate_hits"] += 1
    _GDN2_BWD_STATS["wy_legacy_hits"] += 1

    dq = torch.empty_like(q, dtype=inter_dtype)
    dk = torch.empty_like(k, dtype=inter_dtype)
    dv2 = torch.empty_like(v)
    dg = torch.empty_like(g, dtype=torch.float32)
    db = torch.empty_like(b, dtype=inter_dtype)
    dw = torch.empty_like(w_gate)
    dA = torch.empty_like(A, dtype=torch.float32)

    grid = (NT, B * H)
    chunk_gdn2_bwd_kernel_wy_dqkg_fused[grid](
        q=q,
        k=k,
        v=v,
        v_new=v_new,
        g=g,
        b=b,
        w_gate=w_gate,
        A=A,
        h=h,
        do=do,
        dh=dh,
        dq=dq,
        dk=dk,
        dv=dv,
        dv2=dv2,
        dg=dg,
        db=db,
        dw=dw,
        dA=dA,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        scale=scale,
        T=T,
        H=H,
        K=K,
        V=V,
        BT=BT,
        STATE_V_FIRST=state_v_first,
    )
    dv = dv2
    return dq, dk, dv, db, dw, dg, dA


def _wy_kv_dA_configs() -> list[triton.Config]:
    if IS_NVIDIA_HOPPER:
        return [
            triton.Config({}, num_warps=num_warps, num_stages=num_stages)
            for num_warps in [4, 8]
            for num_stages in [1, 2]
        ]
    if check_shared_mem('ada'):
        # L4 (sm_89) / SM120 (99 KiB SMEM/CTA, 65536 regs/SM) specialization:
        #   BF16 production (V>=128): BK=32, BV=128, W=8, S=1 -> 255R, 0 spills, 24 KiB SMEM (single-pass V)
        #   BF16 smaller V (64<=V<128): BK=64, BV=64, W=8, S=1 -> 254R, 0 spills, 20 KiB SMEM
        #   FP32 diagnostic: BK=32, BV=64, W=8, S=1 -> 230R, 0 spills, 20 KiB SMEM
        return [
            triton.Config({}, num_warps=8, num_stages=1),
        ]
    return [
        triton.Config({}, num_warps=8, num_stages=1),
    ]


def resolve_wy_kv_dA_tile(inter_dtype: torch.dtype, K: int, V: int, override: str | None = None) -> tuple[int, int]:
    """Resolve architecture- and SMEM-specialized (BK, BV) tile for chunk_gdn2_bwd_kernel_wy_kv_dA."""
    raw = (os.environ.get("GDN2_BWD_WY_TILE", "auto") if override is None else override).strip().lower()
    if raw != "auto":
        parsed = {"32x128": (32, 128), "64x64": (64, 64), "32x64": (32, 64), "32x32": (32, 32)}
        if raw not in parsed:
            raise RuntimeError(f"GDN2_BWD_WY_TILE must be auto|32x128|64x64|32x64|32x32, got {raw!r}")
        bk, bv = parsed[raw]
        return min(bk, triton.next_power_of_2(max(16, K))), min(bv, triton.next_power_of_2(max(16, V)))
    if IS_NVIDIA_HOPPER or check_shared_mem('ada'):
        # (64, 64, W=8, S=1) is strictly 0-spill across all H (4/8/20) for BF16
        # (254R, 20 KiB SMEM); (32, 128) hits a 2-reg spill cliff at H=4/8 so it
        # remains opt-in via GDN2_BWD_WY_TILE=32x128. FP32 uses (32, 64) for 0 spills.
        if inter_dtype != torch.float32 and K >= 64 and V >= 64:
            return 64, 64
        return 32, (64 if V >= 64 else 32)
    return 32, 32


@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@fla_cache_autotune(
    configs=_wy_kv_dA_configs(),
    key=['BT', 'K', 'V', 'BK', 'BV', 'STATE_V_FIRST', 'FUSE_W_SIGMOID', 'GK_IS_LAST_ONLY', 'FUSE_DAQK'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T', 'sw_b', 'sw_t'])
def chunk_gdn2_bwd_kernel_wy_kv_dA(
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
    cu_seqlens,
    chunk_indices,
    scale,
    sw_b,
    sw_t,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    STATE_V_FIRST: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    FUSE_W_SIGMOID: tl.constexpr,
    GK_IS_LAST_ONLY: tl.constexpr = False,
    FUSE_DAQK: tl.constexpr = False,
):
    """Wave 8 Plan B Kernel 1 + Wave 9A/9B: Factored WY KV-state + exact dAkk + chunk-end carry s_last.

    Uses the exact lower-triangular WY identity:
        dAkk = -strict_tril(A^T @ dA_raw @ A^T)
             = -strict_tril((A^T @ dU) @ u_wy^T + (A^T @ dW) @ w_wy^T)
    and computes s_last = dgk * exp2(g_last) + sum_t(kg_t * dk_raw_t) directly while
    dk_raw and dgk are live in registers. Wave 9A emits BF16 dAkk (20 MiB vs 40 MiB);
    Wave 9B optionally fuses w = sigmoid(w_raw) + backward chain-rule directly on strided
    monolithic in_proj views.
    """
    i_t = tl.program_id(0)
    i_bh = tl.program_id(1)
    i_b, i_h = i_bh // H, i_bh % H

    if IS_VARLEN:
        i_tg = i_t.to(tl.int64)
        i_n, i_t_val = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(chunk_indices + i_t * 2 + 1).to(tl.int32)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = (eos - bos).to(tl.int32)
        t0 = i_t_val * BT
        base_w = (bos + t0.to(tl.int64)) * sw_t.to(tl.int64) + i_h.to(tl.int64) * V
    else:
        NT = tl.cdiv(T, BT)
        i_tg = i_b.to(tl.int64) * NT + i_t.to(tl.int64)
        bos = i_b.to(tl.int64) * T
        t0 = i_t * BT
        base_w = i_b.to(tl.int64) * sw_b.to(tl.int64) + t0.to(tl.int64) * sw_t.to(tl.int64) + i_h.to(tl.int64) * V

    if t0 >= T:
        return

    t_rem = T - t0
    last_loc = tl.minimum(BT, t_rem) - 1
    t_loc = tl.arange(0, BT)
    o_A = tl.arange(0, BT)
    m_t = t_loc < t_rem
    m_AT = (o_A[:, None] < BT) & m_t[None, :]
    m_dA = m_t[:, None] & (o_A[None, :] < BT)

    base_k = ((bos + t0) * H + i_h) * K
    base_v = ((bos + t0) * H + i_h) * V
    base_a = ((bos + t0) * H + i_h) * BT
    base_h = (i_tg * H + i_h) * (K * V)
    base_s = (i_tg * H + i_h) * K

    USE_TRI_SPLIT: tl.constexpr = (BT >= 32) and ((BT % 2) == 0)
    BH: tl.constexpr = BT // 2 if USE_TRI_SPLIT else BT

    # Phase 1: Value-side WY backward (dv2, dw, and factored V-side dA += dvb @ u_wy^T).
    # Store Phase 1 partial dA to L1-resident dA before Phase 2 so b_dA00/10/11 do not
    # compete with Phase 2's b_dq/b_dk/b_dw_flow accumulators (0 spills at BK=64, BV=64!).
    b_A_p1 = tl.load(A + base_a + (o_A[:, None] + t_loc[None, :] * (H * BT)), mask=m_AT, other=0.0)
    if USE_TRI_SPLIT:
        o_h0 = tl.arange(0, BH)
        o_h1 = BH + tl.arange(0, BH)
        m_t0 = o_h0 < t_rem
        m_t1 = o_h1 < t_rem

        b_dA00 = tl.zeros([BH, BH], dtype=tl.float32)
        b_dA10 = tl.zeros([BH, BH], dtype=tl.float32)
        b_dA11 = tl.zeros([BH, BH], dtype=tl.float32)
        for i_v in range(tl.cdiv(V, BV)):
            o_v = i_v * BV + tl.arange(0, BV)
            m_vv = m_t[:, None] & (o_v[None, :] < V)
            v_off = t_loc[:, None] * (H * V) + o_v[None, :]
            w_off = t_loc[:, None] * sw_t + o_v[None, :]

            b_dv = tl.load(dv + base_v + v_off, mask=m_vv, other=0.0)
            b_dvb = tl.dot(b_A_p1, b_dv)
            b_wg = tl.load(w_gate + base_w + w_off, mask=m_vv, other=0.0)
            if FUSE_W_SIGMOID:
                b_wg = tl.sigmoid(b_wg.to(tl.float32))
            tl.store(dv2 + base_v + v_off, (b_dvb * b_wg).to(dv2.dtype.element_ty), mask=m_vv)
            b_v = tl.load(v + base_v + v_off, mask=m_vv, other=0.0)
            b_dw = b_dvb * b_v
            if FUSE_W_SIGMOID:
                b_dw = b_dw * b_wg * (1.0 - b_wg)
            tl.store(dw + base_v + v_off, b_dw.to(dw.dtype.element_ty), mask=m_vv)

            b_u = tl.load(u_wy + base_v + v_off, mask=m_vv, other=0.0)
            dvb0, dvb1 = _split_rows_halves(b_dvb.to(b_u.dtype), BH, BV)
            u0, u1 = _split_rows_halves(b_u, BH, BV)
            b_dA00 = tl.dot(dvb0, tl.trans(u0), b_dA00)
            b_dA10 = tl.dot(dvb1, tl.trans(u0), b_dA10)
            b_dA11 = tl.dot(dvb1, tl.trans(u1), b_dA11)
        tl.store(dA + base_a + (o_h0[:, None] * (H * BT) + o_h0[None, :]), b_dA00.to(dA.dtype.element_ty), mask=m_t0[:, None] & (o_h0[None, :] < BT))
        tl.store(dA + base_a + (o_h0[:, None] * (H * BT) + o_h1[None, :]), tl.zeros([BH, BH], dtype=dA.dtype.element_ty), mask=m_t0[:, None] & (o_h1[None, :] < BT))
        tl.store(dA + base_a + (o_h1[:, None] * (H * BT) + o_h0[None, :]), b_dA10.to(dA.dtype.element_ty), mask=m_t1[:, None] & (o_h0[None, :] < BT))
        tl.store(dA + base_a + (o_h1[:, None] * (H * BT) + o_h1[None, :]), b_dA11.to(dA.dtype.element_ty), mask=m_t1[:, None] & (o_h1[None, :] < BT))
    else:
        a_off = t_loc[:, None] * (H * BT) + o_A[None, :]
        b_dA = tl.zeros([BT, BT], dtype=tl.float32)
        for i_v in range(tl.cdiv(V, BV)):
            o_v = i_v * BV + tl.arange(0, BV)
            m_vv = m_t[:, None] & (o_v[None, :] < V)
            v_off = t_loc[:, None] * (H * V) + o_v[None, :]
            w_off = t_loc[:, None] * sw_t + o_v[None, :]

            b_dv = tl.load(dv + base_v + v_off, mask=m_vv, other=0.0)
            b_dvb = tl.dot(b_A_p1, b_dv)
            b_wg = tl.load(w_gate + base_w + w_off, mask=m_vv, other=0.0)
            if FUSE_W_SIGMOID:
                b_wg = tl.sigmoid(b_wg.to(tl.float32))
            tl.store(dv2 + base_v + v_off, (b_dvb * b_wg).to(dv2.dtype.element_ty), mask=m_vv)
            b_v = tl.load(v + base_v + v_off, mask=m_vv, other=0.0)
            b_dw = b_dvb * b_v
            if FUSE_W_SIGMOID:
                b_dw = b_dw * b_wg * (1.0 - b_wg)
            tl.store(dw + base_v + v_off, b_dw.to(dw.dtype.element_ty), mask=m_vv)

            b_u = tl.load(u_wy + base_v + v_off, mask=m_vv, other=0.0)
            b_dA = tl.dot(b_dvb.to(b_u.dtype), tl.trans(b_u), b_dA)
        tl.store(dA + base_a + a_off, b_dA.to(dA.dtype.element_ty), mask=m_dA)

    # Phase 2: K-V state contractions + s_last carry + WY dkgb + finalized dAkk.
    NK_K: tl.constexpr = (K + BK - 1) // BK
    for i_k in range(NK_K):
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = o_k < K
        m_kk = m_t[:, None] & m_k[None, :]

        b_dq = tl.zeros([BT, BK], dtype=tl.float32)
        b_dk = tl.zeros([BT, BK], dtype=tl.float32)
        b_dw_flow = tl.zeros([BT, BK], dtype=tl.float32)
        b_dgk = tl.zeros([BK], dtype=tl.float32)

        for i_v in range(tl.cdiv(V, BV)):
            o_v = i_v * BV + tl.arange(0, BV)
            m_vv = m_t[:, None] & (o_v[None, :] < V)
            m_hv = (o_v[:, None] < V) & m_k[None, :]
            v_off = t_loc[:, None] * (H * V) + o_v[None, :]
            if STATE_V_FIRST:
                h_off = o_v[:, None] * K + o_k[None, :]
            else:
                h_off = o_v[:, None] + o_k[None, :] * V

            b_h = tl.load(h + base_h + h_off, mask=m_hv, other=0.0)
            b_do = tl.load(do + base_v + v_off, mask=m_vv, other=0.0)
            b_dq = tl.dot(b_do, b_h.to(b_do.dtype), b_dq)
            b_dv = tl.load(dv + base_v + v_off, mask=m_vv, other=0.0)
            b_dw_flow = tl.dot(b_dv.to(b_do.dtype), b_h.to(b_do.dtype), b_dw_flow)
            b_dh = tl.load(dh + base_h + h_off, mask=m_hv, other=0.0)
            b_dgk += tl.sum(b_h * b_dh, axis=0)
            b_v_new = tl.load(v_new + base_v + v_off, mask=m_vv, other=0.0)
            b_dk = tl.dot(b_v_new, b_dh.to(b_v_new.dtype), b_dk)

        k_off = t_loc[:, None] * (H * K) + o_k[None, :]
        # Shrink b_dw_flow to BF16 and kill b_dq BEFORE loading kg/gn so peak regs stay < 255 across all dtypes!
        tl.store(dq_raw + base_k + k_off, b_dq.to(dq_raw.dtype.element_ty), mask=m_kk)
        b_dw_flow_t = (-b_dw_flow).to(A.dtype.element_ty)
        tl.store(dk_raw + base_k + k_off, b_dk.to(dk_raw.dtype.element_ty), mask=m_kk)
        # Keep b_kg in native BF16 (auto-promoted in FMA with FP32 b_dk) to save 8 regs/thread!
        b_kg = tl.load(kg + base_k + k_off, mask=m_kk, other=0.0)
        if GK_IS_LAST_ONLY:
            b_gn = tl.load(g + base_s + o_k, mask=m_k, other=0.0).to(tl.float32)
        else:
            b_gn = tl.load(g + base_k + last_loc * (H * K) + o_k, mask=m_k, other=0.0).to(tl.float32)
        b_s_last = b_dgk * exp2(b_gn) + tl.sum(b_kg * b_dk, axis=0)
        tl.store(s_last + base_s + o_k, b_s_last, mask=m_k)

        b_A_k = tl.load(A + base_a + (o_A[:, None] + t_loc[None, :] * (H * BT)), mask=m_AT, other=0.0)
        b_dkgb = tl.dot(b_A_k, b_dw_flow_t)
        tl.store(dkgb + base_k + k_off, b_dkgb.to(dkgb.dtype.element_ty), mask=m_kk)

        b_w_tile = tl.load(w_wy + base_k + k_off, mask=m_kk, other=0.0)
        is_last_k = i_k == (NK_K - 1)
        if USE_TRI_SPLIT:
            da00_off = o_h0[:, None] * (H * BT) + o_h0[None, :]
            da10_off = o_h1[:, None] * (H * BT) + o_h0[None, :]
            da11_off = o_h1[:, None] * (H * BT) + o_h1[None, :]
            m_da00 = m_t0[:, None] & (o_h0[None, :] < BT)
            m_da10 = m_t1[:, None] & (o_h0[None, :] < BT)
            m_da11 = m_t1[:, None] & (o_h1[None, :] < BT)
            dk0, dk1 = _split_rows_halves(b_dkgb.to(b_w_tile.dtype), BH, BK)
            w0, w1 = _split_rows_halves(b_w_tile, BH, BK)
            t00 = tl.load(dA + base_a + da00_off, mask=m_da00, other=0.0).to(tl.float32)
            t00 = tl.dot(dk0, tl.trans(w0), t00)
            if is_last_k:
                m_s00 = (o_h0[:, None] > o_h0[None, :]) & m_t0[:, None] & m_t0[None, :]
                t00 = tl.where(m_s00, -t00, 0.0)
            tl.store(dA + base_a + da00_off, t00.to(dA.dtype.element_ty), mask=m_da00)
            t10 = tl.load(dA + base_a + da10_off, mask=m_da10, other=0.0).to(tl.float32)
            t10 = tl.dot(dk1, tl.trans(w0), t10)
            if is_last_k:
                m_s10 = m_t1[:, None] & m_t0[None, :]
                t10 = tl.where(m_s10, -t10, 0.0)
            tl.store(dA + base_a + da10_off, t10.to(dA.dtype.element_ty), mask=m_da10)
            t11 = tl.load(dA + base_a + da11_off, mask=m_da11, other=0.0).to(tl.float32)
            t11 = tl.dot(dk1, tl.trans(w1), t11)
            if is_last_k:
                m_s11 = (o_h1[:, None] > o_h1[None, :]) & m_t1[:, None] & m_t1[None, :]
                t11 = tl.where(m_s11, -t11, 0.0)
            tl.store(dA + base_a + da11_off, t11.to(dA.dtype.element_ty), mask=m_da11)
        else:
            a_off = t_loc[:, None] * (H * BT) + o_A[None, :]
            b_dA_k = tl.load(dA + base_a + a_off, mask=m_dA, other=0.0).to(tl.float32)
            b_dA_k = tl.dot(b_dkgb.to(b_w_tile.dtype), tl.trans(b_w_tile), b_dA_k)
            if is_last_k:
                m_A = (t_loc[:, None] > o_A[None, :]) & m_t[:, None] & m_t[None, :]
                b_dA_k = tl.where(m_A, -b_dA_k, 0.0)
            tl.store(dA + base_a + a_off, b_dA_k.to(dA.dtype.element_ty), mask=m_dA)

    if FUSE_DAQK:
        # Phase 3 (Wave 17 Axis 1): sequential L1/L2-hot dAqk = tril(do @ v_new^T * scale)
        # so zero Phase-2 accumulators compete for registers (254R, 0 spills!).
        if USE_TRI_SPLIT:
            b_dAqk00 = tl.zeros([BH, BH], dtype=tl.float32)
            b_dAqk10 = tl.zeros([BH, BH], dtype=tl.float32)
            b_dAqk11 = tl.zeros([BH, BH], dtype=tl.float32)
            for i_v in range(tl.cdiv(V, BV)):
                o_v = i_v * BV + tl.arange(0, BV)
                m_vv = m_t[:, None] & (o_v[None, :] < V)
                v_off = t_loc[:, None] * (H * V) + o_v[None, :]
                b_do = tl.load(do + base_v + v_off, mask=m_vv, other=0.0)
                b_vn = tl.load(v_new + base_v + v_off, mask=m_vv, other=0.0)
                do0, do1 = _split_rows_halves(b_do, BH, BV)
                vn0, vn1 = _split_rows_halves(b_vn, BH, BV)
                b_dAqk00 = tl.dot(do0, tl.trans(vn0), b_dAqk00)
                b_dAqk10 = tl.dot(do1, tl.trans(vn0), b_dAqk10)
                b_dAqk11 = tl.dot(do1, tl.trans(vn1), b_dAqk11)
            m_dq00 = (o_h0[:, None] >= o_h0[None, :]) & m_t0[:, None] & m_t0[None, :]
            m_dq10 = m_t1[:, None] & m_t0[None, :]
            m_dq11 = (o_h1[:, None] >= o_h1[None, :]) & m_t1[:, None] & m_t1[None, :]
            tl.store(dAqk + base_a + (o_h0[:, None] * (H * BT) + o_h0[None, :]), tl.where(m_dq00, b_dAqk00 * scale, 0.0).to(dAqk.dtype.element_ty), mask=m_t0[:, None] & (o_h0[None, :] < BT))
            tl.store(dAqk + base_a + (o_h0[:, None] * (H * BT) + o_h1[None, :]), tl.zeros([BH, BH], dtype=dAqk.dtype.element_ty), mask=m_t0[:, None] & (o_h1[None, :] < BT))
            tl.store(dAqk + base_a + (o_h1[:, None] * (H * BT) + o_h0[None, :]), tl.where(m_dq10, b_dAqk10 * scale, 0.0).to(dAqk.dtype.element_ty), mask=m_t1[:, None] & (o_h0[None, :] < BT))
            tl.store(dAqk + base_a + (o_h1[:, None] * (H * BT) + o_h1[None, :]), tl.where(m_dq11, b_dAqk11 * scale, 0.0).to(dAqk.dtype.element_ty), mask=m_t1[:, None] & (o_h1[None, :] < BT))


def chunk_gdn2_bwd_wy_kv_dA(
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
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
    state_v_first: bool = False,
    dA_dtype: torch.dtype | None = None,
    use_bw_sigmoid_in_kernel: bool = False,
    use_w_sigmoid_in_kernel: bool | None = None,
    fuse_dAqk: bool = False,
    scale: float = 1.0,
    g_is_last_only: bool | None = None,
):
    """Wave 8 Plan B + Wave 9A/9B + Wave 17 Kernel 1 wrapper returning (..., dAkk[, dAqk])."""
    B, T, H, K = w_wy.shape
    V = v.shape[-1]
    BT = chunk_size

    if w_gate.stride(-1) != 1 or (H > 1 and w_gate.stride(2) != V):
        w_gate = w_gate.contiguous()
    sw_b, sw_t = int(w_gate.stride(0)), int(w_gate.stride(1))

    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    if g_is_last_only is None:
        gk_last_only = bool(cu_seqlens is None and g.ndim == 4 and g.shape[1] == NT and NT < T)
    else:
        gk_last_only = bool(g_is_last_only)
    if fuse_dAqk and (cu_seqlens is not None or BT < 32 or (BT % 2) != 0):
        raise RuntimeError(f"fuse_dAqk=True requires non-varlen even BT>=32, got cu_seqlens={cu_seqlens is not None}, BT={BT}")

    use_bf16_inter = (
        os.environ.get("GDN2_BWD_INTERMEDIATE_BF16", "1") == "1"
        and w_wy.dtype == torch.bfloat16
    )
    inter_dtype = torch.bfloat16 if use_bf16_inter else torch.float32
    if use_bf16_inter:
        _GDN2_BWD_STATS["wy_bf16_intermediate_hits"] += 1
    else:
        _GDN2_BWD_STATS["wy_fp32_intermediate_hits"] += 1
    _GDN2_BWD_STATS["wy_factored_hits"] += 1
    _fuse_w_sigmoid = bool(use_bw_sigmoid_in_kernel) if use_w_sigmoid_in_kernel is None else bool(use_w_sigmoid_in_kernel)
    if _fuse_w_sigmoid:
        _GDN2_BWD_STATS["wy_bw_sigmoid_fused_hits"] += 1

    dv2 = torch.empty_like(v)
    dw = torch.empty((B, T, H, V), device=w_gate.device, dtype=w_gate.dtype)
    dq_raw = torch.empty_like(w_wy, dtype=inter_dtype)
    dk_raw = torch.empty_like(w_wy, dtype=inter_dtype)
    dkgb = torch.empty_like(w_wy, dtype=inter_dtype)
    s_last_shape = (NT, H, K) if cu_seqlens is not None else (B, NT, H, K)
    s_last = torch.empty(s_last_shape, device=w_wy.device, dtype=torch.float32)
    resolved_dA_dtype = torch.float32 if dA_dtype is None else dA_dtype
    dA = torch.empty_like(A, dtype=resolved_dA_dtype)
    dAqk = torch.empty((B, T, H, BT), device=v.device, dtype=resolved_dA_dtype) if fuse_dAqk else None
    BK, BV = resolve_wy_kv_dA_tile(inter_dtype, K, V)

    grid = (NT, B * H)
    chunk_gdn2_bwd_kernel_wy_kv_dA[grid](
        v=v,
        v_new=v_new,
        w_gate=w_gate,
        u_wy=u_wy,
        w_wy=w_wy,
        kg=kg,
        g=g,
        A=A,
        h=h,
        do=do,
        dh=dh,
        dv=dv,
        dv2=dv2,
        dw=dw,
        dq_raw=dq_raw,
        dk_raw=dk_raw,
        dkgb=dkgb,
        s_last=s_last,
        dA=dA,
        dAqk=(dA if dAqk is None else dAqk),
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        scale=scale,
        sw_b=sw_b,
        sw_t=sw_t,
        T=T,
        H=H,
        K=K,
        V=V,
        BT=BT,
        BK=BK,
        BV=BV,
        STATE_V_FIRST=state_v_first,
        FUSE_W_SIGMOID=_fuse_w_sigmoid,
        GK_IS_LAST_ONLY=gk_last_only,
        FUSE_DAQK=bool(fuse_dAqk),
    )
    if fuse_dAqk:
        return dv2, dw, dq_raw, dk_raw, dkgb, s_last, dA, dAqk
    return dv2, dw, dq_raw, dk_raw, dkgb, s_last, dA


def chunk_gdn2_bwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    b: torch.Tensor,
    w_gate: torch.Tensor,
    Aqk: torch.Tensor,
    Akk: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor | None,
    do: torch.Tensor,
    dht: torch.Tensor | None,
    g: torch.Tensor | None = None,
    g_org: torch.Tensor | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    chunk_size: int = 64,
    safe_gate: bool = False,
    lower_bound: float | None = None,
    use_gate_in_kernel: bool = False,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    state_v_first: bool = False,
    w_wy: torch.Tensor | None = None,
    u_wy: torch.Tensor | None = None,
    qg: torch.Tensor | None = None,
    kg: torch.Tensor | None = None,
    v_new: torch.Tensor | None = None,
    h: torch.Tensor | None = None,
    disable_recompute: bool = False,
    cp_context: FLACPContext | None = None,
    use_bw_sigmoid_in_kernel: bool = False,
    use_w_sigmoid_in_kernel: bool | None = None,
    b_scale: float = 1.0,
    beta_guard: bool = False,
    beta_guard_margin: float = 1.0,
    beta_guard_b_is_logits: bool = False,
    b_guarded: torch.Tensor | None = None,
    cp_cache: object | None = None,
    g_is_last_only: bool | None = None,
):
    """End-to-end GDN-2 backward.

    Returns (dq, dk, dv, db, dw, dg, dh0, dA_log, dt_bias_grad). ``db`` has
    shape [B, T, H, K] (channel-wise erase gate); ``dw`` has shape [B, T, H, V]
    (channel-wise write gate).
    """
    _beta_guard = bool(beta_guard)
    _fuse_b_sigmoid = bool(use_bw_sigmoid_in_kernel) and (not _beta_guard)
    _fuse_w_sigmoid = bool(use_bw_sigmoid_in_kernel) if use_w_sigmoid_in_kernel is None else bool(use_w_sigmoid_in_kernel)
    _b_guarded_cache: torch.Tensor | None = b_guarded

    def _get_b_guarded() -> torch.Tensor:
        nonlocal _b_guarded_cache
        if _b_guarded_cache is None:
            from speed.gdn2.triton.beta_guard import triton_beta_guard_fwd
            _b_guarded_cache = triton_beta_guard_fwd(
                b, k, g_org if use_gate_in_kernel else g,
                A_log=A_log, dt_bias=dt_bias,
                safe_gate=safe_gate, lower_bound=lower_bound,
                b_is_logits=bool(beta_guard_b_is_logits), g_is_raw=bool(use_gate_in_kernel),
                qk_l2normed=True, margin=float(beta_guard_margin),
            )
        return _b_guarded_cache

    _gqa_m1a_active = False
    _gqa_m1a_groups = 1
    _gqa_m1a_h = 0
    _gqa_m1a_b = 0
    _gqa_m1a_t = 0
    _gqa_m1a_k = 0
    _orig_q = q
    _orig_k = k
    _orig_b = b
    _orig_g_org = g_org
    _orig_g = g
    _orig_A_log = A_log
    _orig_dt_bias = dt_bias
    _orig_beta_guard = _beta_guard

    def _finish_beta_guard_fallback(dq_r, dk_r, dv_r, db_g, dw_r, dg_r, dh0_r, dA_r, dbias_r):
        nonlocal b, k, g_org, g, A_log, dt_bias, _beta_guard
        if _gqa_m1a_active:
            dq_r = dq_r.float().view(_gqa_m1a_b, _gqa_m1a_t, _gqa_m1a_h, _gqa_m1a_groups, _gqa_m1a_k).sum(dim=3).to(_orig_q.dtype)
            dk_r = dk_r.float().view(_gqa_m1a_b, _gqa_m1a_t, _gqa_m1a_h, _gqa_m1a_groups, _gqa_m1a_k).sum(dim=3).to(_orig_k.dtype)
            if db_g is not None:
                db_g = db_g.float().view(_gqa_m1a_b, _gqa_m1a_t, _gqa_m1a_h, _gqa_m1a_groups, _gqa_m1a_k).sum(dim=3).to(_orig_b.dtype)
            if dg_r is not None:
                dg_dtype = _orig_g_org.dtype if _orig_g_org is not None else dg_r.dtype
                dg_r = dg_r.float().view(_gqa_m1a_b, _gqa_m1a_t, _gqa_m1a_h, _gqa_m1a_groups, _gqa_m1a_k).sum(dim=3).to(dg_dtype)
            if dA_r is not None and _orig_A_log is not None:
                dA_r = dA_r.float().view(_gqa_m1a_h, _gqa_m1a_groups).sum(dim=1).to(_orig_A_log.dtype).view_as(_orig_A_log)
            if dbias_r is not None and _orig_dt_bias is not None:
                dbias_r = dbias_r.float().view(_gqa_m1a_h, _gqa_m1a_groups, _gqa_m1a_k).sum(dim=1).to(_orig_dt_bias.dtype).view_as(_orig_dt_bias)
            b = _orig_b
            k = _orig_k
            g_org = _orig_g_org
            g = _orig_g
            A_log = _orig_A_log
            dt_bias = _orig_dt_bias
            _beta_guard = _orig_beta_guard
        if not _beta_guard:
            return dq_r, dk_r, dv_r, db_g, dw_r, dg_r, dh0_r, dA_r, dbias_r
        from speed.gdn2.triton.beta_guard import triton_beta_guard_bwd
        db_r, dk_r, dg_r, dA_r, dbias_r = triton_beta_guard_bwd(
            db_g, b, k, g_org if use_gate_in_kernel else g,
            A_log=A_log, dt_bias=dt_bias,
            safe_gate=safe_gate, lower_bound=lower_bound,
            b_is_logits=bool(beta_guard_b_is_logits), g_is_raw=bool(use_gate_in_kernel),
            qk_l2normed=True, margin=float(beta_guard_margin),
            need_dA=(A_log is not None and use_gate_in_kernel),
            need_dbias=(dt_bias is not None and use_gate_in_kernel),
            dk_accum=dk_r, dg_accum=dg_r, dA_accum=dA_r, dbias_accum=dbias_r,
        )
        return dq_r, dk_r, dv_r, db_r, dw_r, dg_r, dh0_r, dA_r, dbias_r

    def _expand_gqa_to_hv() -> None:
        nonlocal q, k, b, g_org, g, qg, kg, w_wy, Aqk, Akk, A_log, dt_bias, _beta_guard
        nonlocal _gqa_m1a_active, _gqa_m1a_groups, _gqa_m1a_h, _gqa_m1a_b, _gqa_m1a_t, _gqa_m1a_k
        if (not _gqa_m1a_active) and v.ndim == 4 and q.ndim == 4 and int(v.shape[2]) > int(q.shape[2]):
            _gqa_m1a_b, _gqa_m1a_t, _gqa_m1a_h, _gqa_m1a_k = (int(x) for x in q.shape)
            _gqa_m1a_hv = int(v.shape[2])
            if _gqa_m1a_hv % _gqa_m1a_h != 0:
                raise ValueError(f"GQA requires HV ({_gqa_m1a_hv}) divisible by H ({_gqa_m1a_h})")
            _gqa_m1a_groups = _gqa_m1a_hv // _gqa_m1a_h
            _gqa_m1a_active = True
            if _beta_guard:
                b = _get_b_guarded().repeat_interleave(_gqa_m1a_groups, dim=2).contiguous()
                _beta_guard = False
            else:
                b = b.repeat_interleave(_gqa_m1a_groups, dim=2).contiguous()
            q = q.repeat_interleave(_gqa_m1a_groups, dim=2).contiguous()
            k = k.repeat_interleave(_gqa_m1a_groups, dim=2).contiguous()
            if g_org is not None:
                g_org = g_org.repeat_interleave(_gqa_m1a_groups, dim=2).contiguous()
            if g is not None and g.shape[2] == _gqa_m1a_h:
                g = g.repeat_interleave(_gqa_m1a_groups, dim=2).contiguous()
            if qg is not None and qg.shape[2] == _gqa_m1a_h:
                qg = qg.repeat_interleave(_gqa_m1a_groups, dim=2).contiguous()
            if kg is not None and kg.shape[2] == _gqa_m1a_h:
                kg = kg.repeat_interleave(_gqa_m1a_groups, dim=2).contiguous()
            if w_wy is not None and w_wy.shape[2] == _gqa_m1a_h:
                w_wy = w_wy.repeat_interleave(_gqa_m1a_groups, dim=2).contiguous()
            if Aqk is not None and Aqk.shape[2] == _gqa_m1a_h:
                Aqk = Aqk.repeat_interleave(_gqa_m1a_groups, dim=2).contiguous()
            if Akk is not None and Akk.shape[2] == _gqa_m1a_h:
                Akk = Akk.repeat_interleave(_gqa_m1a_groups, dim=2).contiguous()
            if A_log is not None:
                A_log = A_log.reshape(_gqa_m1a_h).repeat_interleave(_gqa_m1a_groups).contiguous()
            if dt_bias is not None:
                dt_bias = (
                    dt_bias.reshape(_gqa_m1a_h, _gqa_m1a_k)
                    .repeat_interleave(_gqa_m1a_groups, dim=0)
                    .reshape(-1)
                    .contiguous()
                )
    if cp_context is not None:
        initial_state = expand_h0(initial_state, context=cp_context)
    _eff_cp_cache = None if cp_context is not None else cp_cache

    T_seq = q.shape[1]
    NT_seq = triton.cdiv(T_seq, chunk_size)
    if g_is_last_only is None:
        g_is_last_only = bool(
            g is not None and cu_seqlens is None and g.ndim == 4 and g.shape[1] == NT_seq and NT_seq < T_seq
        )
    else:
        g_is_last_only = bool(g_is_last_only)
    if g is not None and cu_seqlens is None and g.ndim == 4 and NT_seq < T_seq:
        if g_is_last_only and int(g.shape[1]) != NT_seq:
            raise RuntimeError(
                f"chunk_gdn2_bwd: g_is_last_only=True requires g.shape[1]==NT ({NT_seq}), got {tuple(g.shape)} (T={T_seq})"
            )
        if (not g_is_last_only) and int(g.shape[1]) != T_seq:
            raise RuntimeError(
                f"chunk_gdn2_bwd: g_is_last_only=False requires g.shape[1]==T ({T_seq}), got {tuple(g.shape)} (NT={NT_seq})"
            )

    _cuda_bwd_skips_v_new = False
    if chunk_indices is None:
        try:
            from speed.gdn2.cuda_kernels import can_skip_v_new_for_cuda_wy_intra

            _cuda_bwd_skips_v_new = bool(
                can_skip_v_new_for_cuda_wy_intra(
                    q=q,
                    k=k,
                    v=v,
                    b=b,
                    w_gate=w_gate,
                    g_org=g_org,
                    A_log=A_log,
                    dt_bias=dt_bias,
                    cu_seqlens=cu_seqlens,
                    BT=chunk_size,
                    K=q.shape[-1],
                    V=v.shape[-1],
                    state_v_first=state_v_first,
                    safe_gate=safe_gate,
                    use_gate_in_kernel=use_gate_in_kernel,
                    cp_context=cp_context,
                )
            )
        except Exception:
            _cuda_bwd_skips_v_new = False

    _tl_bwd_skips_v_new = bool(
        _cuda_bwd_skips_v_new
        or (
            chunk_indices is None
            and can_skip_v_new_for_tilelang_wy_intra(
                q=q,
                k=k,
                v=v,
                b=b,
                w_gate=w_gate,
                g_org=g_org,
                A_log=A_log,
                dt_bias=dt_bias,
                cu_seqlens=cu_seqlens,
                BT=chunk_size,
                K=q.shape[-1],
                V=v.shape[-1],
                state_v_first=state_v_first,
                safe_gate=safe_gate,
                use_gate_in_kernel=use_gate_in_kernel,
                cp_context=cp_context,
            )
        )
    )

    if not disable_recompute:
        need_g = (g is None) and bool(use_gate_in_kernel)
        need_wu = (w_wy is None) or (u_wy is None) or (qg is None) or (kg is None)
        need_v_new_recomp = not _tl_bwd_skips_v_new
        need_h = (h is None) or (need_v_new_recomp and (v_new is None))

        _m3a_rec_used = False
        if (
            (need_g or need_wu)
            and bool(use_gate_in_kernel)
            and Akk is not None
            and g_org is not None
            and A_log is not None
            and cu_seqlens is None
            and chunk_indices is None
            and chunk_size == 64
            and (_tl_bwd_skips_v_new or need_g)
        ):
            from speed.gdn2.cuda_kernels import (
                can_use_cuda_recompute_gate_wy,
                parse_gdn2_cuda_env,
                record_gdn2_cuda_fallback,
                record_gdn2_cuda_hit,
                run_cuda_recompute_gate_wy,
            )

            _b_rec_in = _get_b_guarded() if _beta_guard else b
            _akk_rec = (
                Akk
                if (Akk.shape[2] == v.shape[2])
                else Akk.repeat_interleave(v.shape[2] // q.shape[2], dim=2).contiguous()
            )
            _rec_ok, _rec_reason = can_use_cuda_recompute_gate_wy(
                q=q,
                k=k,
                v=v,
                b=_b_rec_in,
                w_gate=w_gate,
                Akk=_akk_rec,
                g_org=g_org,
                A_log=A_log,
                dt_bias=dt_bias,
            )
            if _rec_ok:
                try:
                    w_wy, u_wy, qg, kg, g = run_cuda_recompute_gate_wy(
                        q=q,
                        k=k,
                        v=v,
                        b=_b_rec_in,
                        w_gate=w_gate,
                        Akk=_akk_rec,
                        g_org=g_org,
                        A_log=A_log,
                        dt_bias=dt_bias,
                        use_lower_bound=(lower_bound is not None),
                        lower_bound=float(lower_bound if lower_bound is not None else 0.0),
                        b_scale=float(b_scale),
                        use_bw_sigmoid=(False if _beta_guard else _fuse_b_sigmoid),
                        use_w_sigmoid=_fuse_w_sigmoid,
                    )
                    g_is_last_only = True
                    _m3a_rec_used = True
                    record_gdn2_cuda_hit("recompute_gate_wy")
                    if _tl_bwd_skips_v_new and NT_seq < T_seq:
                        _GDN2_BWD_STATS["bwd_core_recomp_g_compact_hits"] += 1
                except Exception as exc:
                    if parse_gdn2_cuda_env().recompute_gate_wy_require:
                        raise
                    record_gdn2_cuda_fallback("recompute_gate_wy", f"cuda_exec_failed:{type(exc).__name__}")
            elif not _rec_reason.startswith("disabled_by_env"):
                record_gdn2_cuda_fallback("recompute_gate_wy", _rec_reason)

        if not _m3a_rec_used:
            _rec_gqa_groups = (v.shape[2] // q.shape[2]) if (v.ndim == 4 and q.ndim == 4 and v.shape[2] > q.shape[2]) else 1
            if need_wu and _rec_gqa_groups > 1:
                _q_wu = q.repeat_interleave(_rec_gqa_groups, dim=2).contiguous()
                _k_wu = k.repeat_interleave(_rec_gqa_groups, dim=2).contiguous()
                _b_wu = (_get_b_guarded() if _beta_guard else b).repeat_interleave(_rec_gqa_groups, dim=2).contiguous()
                _g_org_wu = None if g_org is None else g_org.repeat_interleave(_rec_gqa_groups, dim=2).contiguous()
                _A_log_wu = None if A_log is None else A_log.reshape(q.shape[2]).repeat_interleave(_rec_gqa_groups).contiguous()
                _dt_bias_wu = None if dt_bias is None else dt_bias.reshape(q.shape[2], q.shape[3]).repeat_interleave(_rec_gqa_groups, dim=0).reshape(-1).contiguous()
                _akk_wu = Akk if Akk.shape[2] == v.shape[2] else Akk.repeat_interleave(_rec_gqa_groups, dim=2).contiguous()
                if need_g or g_is_last_only:
                    if g_is_last_only:
                        _GDN2_BWD_STATS["bwd_g_last_materialized_fallbacks"] += 1
                        if os.environ.get("GDN2_REQUIRE_WAVE17_FUSIONS", "0") == "1" and q.shape[-1] <= 64:
                            raise RuntimeError("GDN2_REQUIRE_WAVE17_FUSIONS=1 forbids materializing full g in backward")
                    g = kda_gate_chunk_cumsum(
                        g=_g_org_wu,
                        A_log=_A_log_wu,
                        dt_bias=_dt_bias_wu,
                        scale=RCP_LN2,
                        chunk_size=chunk_size,
                        cu_seqlens=cu_seqlens,
                        chunk_indices=chunk_indices,
                        lower_bound=lower_bound,
                    )
                    g_is_last_only = False
                elif g is not None and g.shape[2] == q.shape[2]:
                    g = g.repeat_interleave(_rec_gqa_groups, dim=2).contiguous()
                w_wy, u_wy, qg, kg = recompute_w_u_fwd_gdn2(
                    k=_k_wu,
                    v=v,
                    b=_b_wu,
                    w_gate=w_gate,
                    A=_akk_wu,
                    q=_q_wu,
                    gk=g,
                    cu_seqlens=cu_seqlens,
                    chunk_indices=chunk_indices,
                    use_bw_sigmoid_in_kernel=False if _beta_guard else _fuse_b_sigmoid,
                    use_w_sigmoid_in_kernel=_fuse_w_sigmoid,
                    b_scale=b_scale,
                )
                if (
                    _tl_bwd_skips_v_new
                    and (not g_is_last_only)
                    and g is not None
                    and cu_seqlens is None
                    and chunk_indices is None
                    and g.ndim == 4
                    and g.shape[1] == T_seq
                    and NT_seq < T_seq
                ):
                    _end_idx = torch.arange(
                        chunk_size - 1,
                        NT_seq * chunk_size,
                        chunk_size,
                        device=g.device,
                        dtype=torch.long,
                    ).clamp_max(T_seq - 1)
                    g = g.index_select(1, _end_idx).contiguous()
                    g_is_last_only = True
                    _GDN2_BWD_STATS["bwd_core_recomp_g_compact_hits"] += 1
            else:
                if need_g or (need_wu and g_is_last_only):
                    if g_is_last_only and need_wu:
                        _GDN2_BWD_STATS["bwd_g_last_materialized_fallbacks"] += 1
                        if os.environ.get("GDN2_REQUIRE_WAVE17_FUSIONS", "0") == "1" and q.shape[-1] <= 64:
                            raise RuntimeError("GDN2_REQUIRE_WAVE17_FUSIONS=1 forbids materializing full g in backward")
                    g = kda_gate_chunk_cumsum(
                        g=g_org,
                        A_log=A_log,
                        dt_bias=dt_bias,
                        scale=RCP_LN2,
                        chunk_size=chunk_size,
                        cu_seqlens=cu_seqlens,
                        chunk_indices=chunk_indices,
                        lower_bound=lower_bound,
                    )
                    g_is_last_only = False
                if need_wu:
                    w_wy, u_wy, qg, kg = recompute_w_u_fwd_gdn2(
                        k=k,
                        v=v,
                        b=(_get_b_guarded() if _beta_guard else b),
                        w_gate=w_gate,
                        A=Akk,
                        q=q,
                        gk=g,
                        cu_seqlens=cu_seqlens,
                        chunk_indices=chunk_indices,
                        use_bw_sigmoid_in_kernel=_fuse_b_sigmoid,
                        use_w_sigmoid_in_kernel=_fuse_w_sigmoid,
                        b_scale=b_scale,
                    )
                    # Phase 1 Bug 2 fix: once recompute_w_u_fwd_gdn2 has consumed full FP32 g,
                    # compact g -> g_last [B, NT, H, K] and free the 80 MiB buffer whenever
                    # downstream fused WY+intra backward (CUDA or TileLang) only needs g_last.
                    if (
                        _tl_bwd_skips_v_new
                        and (not g_is_last_only)
                        and g is not None
                        and cu_seqlens is None
                        and chunk_indices is None
                        and g.ndim == 4
                        and g.shape[1] == T_seq
                        and NT_seq < T_seq
                    ):
                        _end_idx = torch.arange(
                            chunk_size - 1,
                            NT_seq * chunk_size,
                            chunk_size,
                            device=g.device,
                            dtype=torch.long,
                        ).clamp_max(T_seq - 1)
                        g = g.index_select(1, _end_idx).contiguous()
                        g_is_last_only = True
                        _GDN2_BWD_STATS["bwd_core_recomp_g_compact_hits"] += 1
        if need_h:
            _hv_rec = int(v.shape[2])
            _h_rec = int(q.shape[2])
            if _hv_rec > _h_rec:
                _grp_rec = _hv_rec // _h_rec
                _kg_h_rec = kg.repeat_interleave(_grp_rec, dim=2).contiguous() if kg.shape[2] == _h_rec else kg
                _w_h_rec = w_wy.repeat_interleave(_grp_rec, dim=2).contiguous() if w_wy.shape[2] == _h_rec else w_wy
                _g_h_rec = (
                    g.repeat_interleave(_grp_rec, dim=2).contiguous()
                    if (g is not None and g.shape[2] == _h_rec)
                    else g
                )
            else:
                _kg_h_rec, _w_h_rec, _g_h_rec = kg, w_wy, g
            _recomp_cp_slot: list | None = [] if (_eff_cp_cache is None and cp_context is None) else None
            h, v_new, _ = chunk_gated_delta_rule_fwd_h(
                k=_kg_h_rec,
                w=_w_h_rec,
                u=u_wy,
                gk=_g_h_rec,
                initial_state=initial_state,
                output_final_state=False,
                cu_seqlens=cu_seqlens,
                chunk_indices=chunk_indices,
                chunk_size=chunk_size,
                save_new_value=need_v_new_recomp,
                state_v_first=state_v_first,
                gk_is_last_only=g_is_last_only,
                cp_cache_slot=_recomp_cp_slot,
                cp_cache=_eff_cp_cache,
                cp_cache_keep_fwd_h_init=False,
            )
            if _recomp_cp_slot:
                _eff_cp_cache = _recomp_cp_slot[0]
        if need_h and not need_wu and not need_g:
            _GDN2_BWD_STATS["partial_h_only_recompute_hits"] += 1
        elif need_wu or need_g:
            _GDN2_BWD_STATS["full_core_recompute_hits"] += 1
    elif (g is None) and bool(use_gate_in_kernel) and (g_org is not None):
        g = kda_gate_chunk_cumsum(
            g=g_org,
            A_log=A_log,
            dt_bias=dt_bias,
            scale=RCP_LN2,
            chunk_size=chunk_size,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            lower_bound=lower_bound,
        )
        g_is_last_only = False

    _want_factored_wy = os.environ.get("GDN2_BWD_FACTORED_WY", "1") == "1"
    _req_factored_wy = os.environ.get("GDN2_REQUIRE_BWD_FACTORED_WY", "0") == "1"
    _can_fused_bwd_intra_gate = (
        os.environ.get("GDN2_FUSED_BWD_INTRA_GATE", "1") == "1"
        and use_gate_in_kernel
        and cu_seqlens is None
        and chunk_indices is None
        and chunk_size == 64
        and g_org is not None
        and g_org.ndim == 4
        and A_log is not None
        and (dt_bias is None or dt_bias.numel() == g_org.shape[2] * g_org.shape[3])
        and g_org.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and g_org.is_cuda
    )
    _can_factored_wy = (
        _want_factored_wy
        and _can_fused_bwd_intra_gate
        and Akk is not None
        and u_wy is not None
        and w_wy is not None
        and kg is not None
        and g is not None
        and q.is_cuda
    )
    if _req_factored_wy and not _can_factored_wy:
        raise RuntimeError(
            "GDN2_REQUIRE_BWD_FACTORED_WY=1 but factored WY backward preconditions are not met: "
            f"want={_want_factored_wy}, fused_intra_gate={_can_fused_bwd_intra_gate}, "
            f"use_gate_in_kernel={use_gate_in_kernel}, chunk_size={chunk_size}, "
            f"cu_seqlens={cu_seqlens is not None}, u_wy={u_wy is not None}, w_wy={w_wy is not None}, "
            f"kg={kg is not None}, g={g is not None}, "
            f"g_org={None if g_org is None else (tuple(g_org.shape), g_org.dtype, g_org.is_cuda)}"
        )
    if (_fuse_b_sigmoid or _fuse_w_sigmoid) and not _can_factored_wy:
        raise RuntimeError(
            "use_bw_sigmoid_in_kernel/use_w_sigmoid_in_kernel=True requires the factored WY + fused intra gate backward path "
            f"(GDN2_BWD_FACTORED_WY=1, GDN2_FUSED_BWD_INTRA_GATE=1, use_gate_in_kernel=True, chunk_size=64, cu_seqlens=None); "
            f"got factored={_can_factored_wy}, fused_intra_gate={_can_fused_bwd_intra_gate}."
        )

    _can_bwd_pers_g = (
        os.environ.get("GDN2_BWD_INTRA_PERSISTENT_G", "1") == "1"
        and _can_factored_wy
        and safe_gate
        and q.shape[-1] <= 64
        and q.dtype == torch.bfloat16
    )
    if g_is_last_only and not _can_bwd_pers_g:
        _GDN2_BWD_STATS["bwd_g_last_materialized_fallbacks"] += 1
        if os.environ.get("GDN2_REQUIRE_WAVE17_FUSIONS", "0") == "1" and q.shape[-1] <= 64:
            raise RuntimeError(
                "GDN2_REQUIRE_WAVE17_FUSIONS=1 but bwd persistent-g cannot consume g_last: "
                f"factored_wy={_can_factored_wy}, safe_gate={safe_gate}, K={q.shape[-1]}, dtype={q.dtype}"
            )
        g = kda_gate_chunk_cumsum(
            g=g_org,
            A_log=A_log,
            dt_bias=dt_bias,
            scale=RCP_LN2,
            chunk_size=chunk_size,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            lower_bound=lower_bound,
        )
        g_is_last_only = False
    elif g_is_last_only:
        _GDN2_BWD_STATS["bwd_g_last_only_hits"] += 1

    _use_dA_bf16 = (
        os.environ.get("GDN2_BWD_DA_BF16", "1") == "1"
        and q.dtype == torch.bfloat16
        and _can_factored_wy
    )
    dA_dtype = torch.bfloat16 if _use_dA_bf16 else torch.float32
    if _use_dA_bf16:
        _GDN2_BWD_STATS["dA_bf16_hits"] += 1
    else:
        _GDN2_BWD_STATS["dA_fp32_hits"] += 1

    _want_fuse_dav = os.environ.get("GDN2_BWD_FUSE_DAV", "1") == "1"
    _req_fuse_dav = (
        os.environ.get("GDN2_REQUIRE_BWD_FUSE_DAV", "0") == "1"
        or os.environ.get("GDN2_REQUIRE_WAVE17_FUSIONS", "0") == "1"
    )
    _can_fuse_dav = (
        _want_fuse_dav
        and _can_factored_wy
        and q.shape[-1] <= 64
        and cp_context is None
        and cu_seqlens is None
        and chunk_indices is None
        and (not state_v_first)
        and chunk_size == 64
    )
    if _req_fuse_dav and q.shape[-1] <= 64 and not _can_fuse_dav:
        raise RuntimeError(
            "GDN2_REQUIRE_BWD_FUSE_DAV=1 but Wave 17 fused dAv backward preconditions are not met: "
            f"want={_want_fuse_dav}, factored={_can_factored_wy}, K={q.shape[-1]}, "
            f"cp={cp_context is not None}, varlen={cu_seqlens is not None}, state_v_first={state_v_first}, chunk={chunk_size}"
        )

    if not _can_fuse_dav:
        from speed.gdn2.cuda_kernels import parse_gdn2_cuda_env, record_gdn2_cuda_fallback

        _cuda_cfg = parse_gdn2_cuda_env()
        _bypass_reason = (
            f"fuse_dav_ineligible(want={_want_fuse_dav},factored={_can_factored_wy},"
            f"K={q.shape[-1]},cp={cp_context is not None},varlen={cu_seqlens is not None},"
            f"state_v_first={state_v_first},chunk={chunk_size})"
        )
        if _cuda_cfg.bwd_cp_fused_require:
            raise RuntimeError(
                f"GDN2_REQUIRE_CUDA_BWD_CP_FUSED=1 but CUDA bwd_cp_fused is ineligible: {_bypass_reason}"
            )
        if _cuda_cfg.wy_intra_require:
            raise RuntimeError(
                f"GDN2_REQUIRE_CUDA_WY_INTRA_BWD=1 but CUDA wy_intra_gate_bwd is ineligible: {_bypass_reason}"
            )
        if _cuda_cfg.bwd_cp_fused_mode != "0":
            record_gdn2_cuda_fallback("bwd_cp_fused", _bypass_reason)
        if _cuda_cfg.wy_intra_mode != "0" and not (
            _cuda_cfg.wy_intra_mode == "auto"
            and os.environ.get("GDN2_REQUIRE_TILELANG_WY_INTRA_FUSED", "0").strip() == "1"
        ):
            record_gdn2_cuda_fallback("wy_intra_bwd", _bypass_reason)
            _GDN2_BWD_STATS["wy_intra_cuda_fused_fallbacks"] += 1

    if _can_fuse_dav:
        # M1b: Wave-aligned CP-Fused Backward (fuses bwd_dhu + wy_intra_gate_bwd in 1 launch,
        # eliminating 160 MiB/layer HBM dh/dv round-trip when NT >= 32 and B*HV < sm_count).
        from speed.gdn2.cuda_kernels import (
            can_use_cuda_bwd_cp_fused,
            parse_gdn2_cuda_env,
            record_gdn2_cuda_fallback,
            record_gdn2_cuda_hit,
            run_cuda_bwd_cp_fused,
        )

        _m1b_cfg = parse_gdn2_cuda_env()
        if _m1b_cfg.bwd_cp_fused_mode != "0" or _m1b_cfg.bwd_cp_fused_require:
            _B_b, _T_b, _H_b, _K_b = q.shape
            _HV_b, _V_b = v.shape[2], v.shape[3]
            _NT_b = triton.cdiv(_T_b, chunk_size)
            _sm_count = (
                int(torch.cuda.get_device_properties(q.device).multi_processor_count)
                if q.is_cuda
                else 0
            )
            _heuristic_ok = (
                (_NT_b >= 32 and (_B_b * _HV_b) < _sm_count)
                or (_m1b_cfg.bwd_cp_fused_mode == "1")
                or _m1b_cfg.bwd_cp_fused_require
            )
            if not _heuristic_ok:
                _h_reason = "nt_lt_32" if _NT_b < 32 else "bh_saturates_sms"
                record_gdn2_cuda_fallback("bwd_cp_fused", _h_reason)
            elif h is None or g is None or qg is None or not safe_gate or not use_gate_in_kernel:
                _m1b_pre_reason = (
                    "missing_h"
                    if h is None
                    else (
                        "missing_g"
                        if g is None
                        else ("missing_qg" if qg is None else "unsafe_gate_or_no_gate")
                    )
                )
                if _m1b_cfg.bwd_cp_fused_require:
                    raise RuntimeError(
                        f"GDN2_REQUIRE_CUDA_BWD_CP_FUSED=1 but CUDA bwd_cp_fused is ineligible: {_m1b_pre_reason}"
                    )
                record_gdn2_cuda_fallback("bwd_cp_fused", _m1b_pre_reason)
            else:
                _qg_m1b = qg if (qg.shape[2] == _H_b and qg.is_contiguous()) else (
                    qg[:, :, :: (_HV_b // _H_b), :].contiguous() if qg.shape[2] == _HV_b else qg.contiguous()
                )
                _kg_m1b = kg if (kg.shape[2] == _H_b and kg.is_contiguous()) else (
                    kg[:, :, :: (_HV_b // _H_b), :].contiguous() if kg.shape[2] == _HV_b else kg.contiguous()
                )
                _b_m1b = _get_b_guarded() if _beta_guard else b
                _w_wy_m1b = (
                    w_wy
                    if (w_wy is None or (w_wy.shape[2] == _HV_b and w_wy.is_contiguous()))
                    else (
                        w_wy.contiguous()
                        if w_wy.shape[2] == _HV_b
                        else w_wy.repeat_interleave(_HV_b // _H_b, dim=2).contiguous()
                    )
                )
                # Pre-check base tensor eligibility before launching Stage 0-2 CP prepare so an
                # ineligible call (e.g., V=256 or non-BF16) never wastes prepare launches or
                # double-counts CPCache stats before falling back to bwd_dhu + M1a.
                _m1b_base_ok, _m1b_reason = can_use_cuda_bwd_cp_fused(
                    qg=_qg_m1b,
                    kg=_kg_m1b,
                    w_wy=_w_wy_m1b,
                    g_last=g,
                    gk_is_last_only=g_is_last_only,
                    Aqk=Aqk,
                    q=q,
                    k=k,
                    v=v,
                    b=_b_m1b,
                    w_gate=w_gate,
                    g_org=g_org,
                    Akk=Akk,
                    h=h,
                    do_tensor=do,
                    A_log=A_log,
                    dt_bias=dt_bias,
                    dh_init_cp=None,
                    bwd_win_len=None,
                    head_has_weak_bwd=None,
                    num_partitions=1,
                )
                _m1b_ok = False
                _dh_init_cp = None
                _bwd_win_cp = None
                _weak_bwd_cp = None
                _P_bwd = 1
                _cp_env = None
                if _m1b_base_ok:
                    from speed.gdn2.cuda_intracard_cp import (
                        GDN2IntraCPCache,
                        parse_intracard_cp_env,
                        prepare_bwd_boundary_states,
                    )

                    _cp_env = parse_intracard_cp_env()
                    try:
                        _cache_p_matches = (
                            _eff_cp_cache is not None
                            and isinstance(_eff_cp_cache, GDN2IntraCPCache)
                            and (
                                not isinstance(_cp_env.partitions_cfg, int)
                                or int(_eff_cp_cache.P) == min(_cp_env.partitions_cfg, _NT_b)
                            )
                        )
                        if (
                            _cache_p_matches
                            and _cp_env.enabled
                            and _cp_env.cache_enabled
                            and _eff_cp_cache.is_valid_for_bwd(
                                B=_B_b,
                                T=_T_b,
                                NT=_NT_b,
                                HV=_HV_b,
                                K=_K_b,
                                device=q.device,
                                gk_is_last_only=g_is_last_only,
                                tau_log2=_cp_env.tau_log2,
                            )
                        ):
                            _g_prep = g if g.shape[2] == _HV_b else g.repeat_interleave(_HV_b // _H_b, dim=2)
                            _aqk_prep = Aqk if Aqk.shape[2] == _HV_b else Aqk.repeat_interleave(_HV_b // _H_b, dim=2)
                            _P_bwd = int(_eff_cp_cache.P)
                            _dh_init_cp, _bwd_win_cp, _weak_bwd_cp = prepare_bwd_boundary_states(
                                _qg_m1b,
                                _kg_m1b,
                                _w_wy_m1b,
                                do,
                                None,
                                _aqk_prep,
                                _g_prep,
                                dht,
                                float(scale),
                                _P_bwd,
                                float(_cp_env.tau_log2),
                                bool(g_is_last_only),
                                skip_strong_in_prepare=True,
                                cp_cache=_eff_cp_cache,
                                use_v2=True,
                            )
                        else:
                            if _cp_env.enabled and isinstance(_cp_env.partitions_cfg, int):
                                _P_bwd = max(1, min(_cp_env.partitions_cfg, _NT_b))
                            else:
                                _max_w1_p = max(1, _sm_count // max(1, _B_b * _HV_b)) if _sm_count > 0 else 1
                                _P_bwd = max(1, min(8, _NT_b // 4 if _NT_b >= 8 else _NT_b, _max_w1_p))
                                if _cp_env.enabled and (_cp_env.required or _cp_env.force_cp) and _NT_b >= 2:
                                    _P_bwd = max(2, _P_bwd)
                            if _P_bwd >= 2:
                                _g_prep = g if g.shape[2] == _HV_b else g.repeat_interleave(_HV_b // _H_b, dim=2)
                                _aqk_prep = Aqk if Aqk.shape[2] == _HV_b else Aqk.repeat_interleave(_HV_b // _H_b, dim=2)
                                _dh_init_cp, _bwd_win_cp, _weak_bwd_cp = prepare_bwd_boundary_states(
                                    _qg_m1b,
                                    _kg_m1b,
                                    _w_wy_m1b,
                                    do,
                                    None,
                                    _aqk_prep,
                                    _g_prep,
                                    dht,
                                    float(scale),
                                    _P_bwd,
                                    float(_cp_env.tau_log2),
                                    bool(g_is_last_only),
                                    skip_strong_in_prepare=True,
                                    cp_cache=None,
                                    use_v2=True,
                                )
                            elif dht is not None:
                                _dh_init_cp = dht.unsqueeze(1).contiguous()
                    except Exception:
                        if _cp_env.required:
                            raise
                        _P_bwd = 1
                        _dh_init_cp = dht.unsqueeze(1).contiguous() if dht is not None else None
                        _bwd_win_cp = None
                        _weak_bwd_cp = None

                    if _cp_env.required and _P_bwd < 2:
                        raise RuntimeError(
                            f"GDN2_REQUIRE_INTRACARD_CP=1 but M1b resolved P_bwd={_P_bwd} < 2 "
                            f"(B={_B_b}, NT={_NT_b}, H={_H_b}, HV={_HV_b}, sm_count={_sm_count})"
                        )

                    _m1b_ok, _m1b_reason = can_use_cuda_bwd_cp_fused(
                        qg=_qg_m1b,
                        kg=_kg_m1b,
                        w_wy=_w_wy_m1b,
                        g_last=g,
                        gk_is_last_only=g_is_last_only,
                        Aqk=Aqk,
                        q=q,
                        k=k,
                        v=v,
                        b=_b_m1b,
                        w_gate=w_gate,
                        g_org=g_org,
                        Akk=Akk,
                        h=h,
                        do_tensor=do,
                        A_log=A_log,
                        dt_bias=dt_bias,
                        dh_init_cp=_dh_init_cp,
                        bwd_win_len=_bwd_win_cp,
                        head_has_weak_bwd=_weak_bwd_cp,
                        num_partitions=_P_bwd,
                    )
                if _m1b_ok:
                    try:
                        with torch.cuda.device(q.device):
                            dq2, dk2, dv2, db2, dw, dg_out, dA_log, dt_bias_grad, dh0_cu = run_cuda_bwd_cp_fused(
                                qg=_qg_m1b,
                                kg=_kg_m1b,
                                w_wy=_w_wy_m1b,
                                g_last=g,
                                gk_is_last_only=g_is_last_only,
                                Aqk=Aqk,
                                q=q,
                                k=k,
                                v=v,
                                b=_b_m1b,
                                w_gate=w_gate,
                                g_org=g_org,
                                Akk=Akk,
                                h=h,
                                do_tensor=do,
                                A_log=A_log,
                                dt_bias=dt_bias,
                                dh_init_cp=_dh_init_cp,
                                bwd_win_len=_bwd_win_cp,
                                head_has_weak_bwd=_weak_bwd_cp,
                                num_partitions=_P_bwd,
                                scale=scale,
                                use_lower_bound=(lower_bound is not None),
                                lower_bound=float(lower_bound if lower_bound is not None else 0.0),
                                b_scale=float(b_scale),
                                fuse_bw_sigmoid=_fuse_b_sigmoid,
                                fuse_w_sigmoid=_fuse_w_sigmoid,
                                need_dh0=(initial_state is not None),
                            )
                        record_gdn2_cuda_hit("bwd_cp_fused")
                        _DELTA_H_WAVE17_STATS["bwd_dhu_fused_dv_hits"] += 1
                        if g_is_last_only:
                            _DELTA_H_WAVE17_STATS["bwd_dhu_gk_last_only_hits"] += 1
                        if _cp_env is not None and _cp_env.enabled and _P_bwd >= 2:
                            _DELTA_H_WAVE17_STATS["intracard_cp_bwd_hits"] += 1
                        _GDN2_BWD_STATS["wy_intra_cuda_fused_hits"] += 1
                        _GDN2_BWD_STATS["wy_bf16_intermediate_hits"] += 1
                        _GDN2_BWD_STATS["wy_factored_hits"] += 1
                        _GDN2_BWD_STATS["bwd_fuse_dav_hits"] += 1
                        if _fuse_b_sigmoid or _fuse_w_sigmoid:
                            _GDN2_BWD_STATS["wy_bw_sigmoid_fused_hits"] += 1
                            _GDN2_INTRA_STATS["bwd_bw_sigmoid_fused_hits"] += 1
                        _GDN2_INTRA_STATS["bwd_intra_gate_fused_hits"] += 1
                        _GDN2_INTRA_STATS["bwd_intra_gate_dqkg_hits"] += 1
                        _GDN2_INTRA_STATS["bwd_bf16_dot_hits"] += 1
                        return _finish_beta_guard_fallback(
                            dq2, dk2, dv2, db2, dw, dg_out, dh0_cu, dA_log, dt_bias_grad
                        )
                    except Exception as exc:
                        if _m1b_cfg.bwd_cp_fused_require:
                            raise
                        record_gdn2_cuda_fallback("bwd_cp_fused", f"cuda_exec_failed:{type(exc).__name__}")
                elif not _m1b_reason.startswith("disabled_by_env"):
                    record_gdn2_cuda_fallback("bwd_cp_fused", _m1b_reason)

        # Expand H -> HV cleanly for M1a / TileLang / Triton fallback when GQA (HV > H).
        _expand_gqa_to_hv()

        # Wave 17 Axis 1: Delete chunk_kda_bwd_dAv by folding dv_init = Aqk^T @ do into bwd_dhu
        # and Phase-3 sequential dAqk = tril(do @ v_new^T * scale) into wy_kv_dA.
        dh, dh0, dv = chunk_gated_delta_rule_bwd_dhu(
            q=qg,
            k=kg,
            w=w_wy,
            gk=g,
            h0=initial_state,
            dht=dht,
            do=do,
            dv=None,
            A=Aqk,
            scale=scale,
            cu_seqlens=None,
            chunk_indices=None,
            chunk_size=chunk_size,
            state_v_first=False,
            gk_is_last_only=g_is_last_only,
            cp_cache=_eff_cp_cache,
        )
        _use_bf16_inter = (
            os.environ.get("GDN2_BWD_INTERMEDIATE_BF16", "1") == "1"
            and w_wy.dtype == torch.bfloat16
        )
        _inter_dtype = torch.bfloat16 if _use_bf16_inter else torch.float32

        # Phase 1 M1a: Pure CUDA fused WY+Intra backward (8 warps, <=45 KiB SMEM,
        # 2 CTAs/SM, full FP32 dq/dk/dw_flow in regs, direct L2 atomicAdd dA/dbias).
        from speed.gdn2.cuda_kernels import (
            can_use_cuda_wy_intra_bwd,
            parse_gdn2_cuda_env,
            record_gdn2_cuda_fallback,
            record_gdn2_cuda_hit,
            run_cuda_wy_intra_gate_bwd,
        )

        _use_cuda_fused, _cuda_fused_reason = can_use_cuda_wy_intra_bwd(
            q=q,
            k=k,
            v=v,
            b=b,
            w_gate=w_gate,
            g_org=g_org,
            Akk=Akk,
            h=h,
            do=do,
            dh=dh,
            dv=dv,
            A_log=A_log,
            dt_bias=dt_bias,
            cu_seqlens=cu_seqlens,
            BT=chunk_size,
            K=q.shape[-1],
            V=v.shape[-1],
            state_v_first=state_v_first,
            safe_gate=safe_gate,
            inter_dtype=_inter_dtype,
            dA_dtype=dA_dtype,
        )
        if _use_cuda_fused:
            try:
                dv2, dw, dq2, dk2, db2, dg_out, dA_log, dt_bias_grad = run_cuda_wy_intra_gate_bwd(
                    q=q,
                    k=k,
                    v=v,
                    b=(_get_b_guarded() if _beta_guard else b),
                    w_gate=w_gate,
                    g_org=g_org,
                    Akk=Akk,
                    h=h,
                    do=do,
                    dh=dh,
                    dv=dv,
                    A_log=A_log,
                    dt_bias=dt_bias,
                    scale=scale,
                    lower_bound=lower_bound,
                    b_scale=b_scale,
                    fuse_bw_sigmoid=_fuse_b_sigmoid,
                    fuse_w_sigmoid=_fuse_w_sigmoid,
                )
                record_gdn2_cuda_hit("wy_intra_bwd")
                _GDN2_BWD_STATS["wy_intra_cuda_fused_hits"] += 1
                _GDN2_BWD_STATS["wy_bf16_intermediate_hits"] += 1
                _GDN2_BWD_STATS["wy_factored_hits"] += 1
                _GDN2_BWD_STATS["bwd_fuse_dav_hits"] += 1
                if _fuse_b_sigmoid or _fuse_w_sigmoid:
                    _GDN2_BWD_STATS["wy_bw_sigmoid_fused_hits"] += 1
                    _GDN2_INTRA_STATS["bwd_bw_sigmoid_fused_hits"] += 1
                _GDN2_INTRA_STATS["bwd_intra_gate_fused_hits"] += 1
                _GDN2_INTRA_STATS["bwd_intra_gate_dqkg_hits"] += 1
                _GDN2_INTRA_STATS["bwd_bf16_dot_hits"] += 1
                return _finish_beta_guard_fallback(
                    dq2, dk2, dv2, db2, dw, dg_out, dh0, dA_log, dt_bias_grad
                )
            except Exception as exc:
                if parse_gdn2_cuda_env().wy_intra_require:
                    raise
                record_gdn2_cuda_fallback("wy_intra_bwd", f"cuda_exec_failed:{type(exc).__name__}")
                _GDN2_BWD_STATS["wy_intra_cuda_fused_fallbacks"] += 1
        elif _cuda_fused_reason != "disabled":
            record_gdn2_cuda_fallback("wy_intra_bwd", _cuda_fused_reason)
            _GDN2_BWD_STATS["wy_intra_cuda_fused_fallbacks"] += 1

        _use_tl_fused, _tl_fused_reason = can_use_tilelang_wy_intra_fused(
            q=q,
            k=k,
            v=v,
            v_new=v_new,
            b=b,
            w_gate=w_gate,
            u_wy=u_wy,
            w_wy=w_wy,
            g_org=g_org,
            Akk=Akk,
            h=h,
            do=do,
            dh=dh,
            dv=dv,
            A_log=A_log,
            dt_bias=dt_bias,
            cu_seqlens=cu_seqlens,
            BT=chunk_size,
            K=q.shape[-1],
            V=v.shape[-1],
            state_v_first=state_v_first,
            safe_gate=safe_gate,
            inter_dtype=_inter_dtype,
            dA_dtype=dA_dtype,
        )
        if _use_tl_fused:
            B_sz, T_len, H_sz, K_sz = q.shape
            V_sz = v.shape[-1]
            NT_sz = triton.cdiv(T_len, chunk_size)
            dv2 = torch.empty_like(v)
            dw = torch.empty((B_sz, T_len, H_sz, V_sz), device=w_gate.device, dtype=w_gate.dtype)
            dq2 = torch.empty_like(q)
            dk2 = torch.empty_like(k)
            db2 = torch.empty((B_sz, T_len, H_sz, K_sz), device=b.device, dtype=b.dtype)
            dg_out = torch.empty_like(g_org)
            dA_partial = A_log.new_empty((B_sz, 1, NT_sz, H_sz), dtype=torch.float32)
            dbias_partial = (
                dt_bias.new_empty((B_sz * NT_sz, H_sz * K_sz), dtype=torch.float32)
                if dt_bias is not None
                else None
            )
            run_tilelang_wy_intra_gate_bwd_into(
                q=q,
                k=k,
                v=v,
                v_new=v_new,
                b=(_get_b_guarded() if _beta_guard else b),
                w_gate=w_gate,
                u_wy=u_wy,
                w_wy=w_wy,
                g_org=g_org,
                Akk=Akk,
                h=h,
                do=do,
                dh=dh,
                dv=dv,
                A_log=A_log,
                dt_bias=dt_bias,
                dv2=dv2,
                dw=dw,
                dq2=dq2,
                dk2=dk2,
                db2=db2,
                dg_out=dg_out,
                dA_partial=dA_partial,
                dbias_partial=dbias_partial,
                scale=scale,
                lower_bound=lower_bound,
                b_scale=b_scale,
                BT=chunk_size,
                fuse_bw_sigmoid=_fuse_b_sigmoid,
                fuse_w_sigmoid=_fuse_w_sigmoid,
            )
            dA_log, dt_bias_grad = _reduce_da_dbias(dA_partial, dbias_partial, A_log, dt_bias)
            _GDN2_BWD_STATS["wy_intra_tilelang_fused_hits"] += 1
            _GDN2_BWD_STATS["wy_bf16_intermediate_hits"] += 1
            _GDN2_BWD_STATS["wy_factored_hits"] += 1
            _GDN2_BWD_STATS["bwd_fuse_dav_hits"] += 1
            if _fuse_b_sigmoid or _fuse_w_sigmoid:
                _GDN2_BWD_STATS["wy_bw_sigmoid_fused_hits"] += 1
                _GDN2_INTRA_STATS["bwd_bw_sigmoid_fused_hits"] += 1
            _GDN2_INTRA_STATS["bwd_intra_gate_fused_hits"] += 1
            _GDN2_INTRA_STATS["bwd_intra_gate_dqkg_hits"] += 1
            _GDN2_INTRA_STATS["bwd_bf16_dot_hits"] += 1
            return _finish_beta_guard_fallback(dq2, dk2, dv2, db2, dw, dg_out, dh0, dA_log, dt_bias_grad)

        _GDN2_BWD_STATS["wy_intra_tilelang_fused_fallbacks"] += 1
        if v_new is None:
            # Fail-safe recovery if caller skipped v_new in forward but later disabled TileLang bwd.
            _, v_new, _ = chunk_gated_delta_rule_fwd_h(
                k=kg,
                w=w_wy,
                u=u_wy,
                gk=g,
                initial_state=initial_state,
                output_final_state=False,
                cu_seqlens=cu_seqlens,
                chunk_indices=chunk_indices,
                chunk_size=chunk_size,
                save_new_value=True,
                state_v_first=state_v_first,
                gk_is_last_only=g_is_last_only,
                cp_cache=_eff_cp_cache,
            )
        dv, dw, dq_raw, dk_raw, dkgb, s_last, dAkk, dAqk = chunk_gdn2_bwd_wy_kv_dA(
            v=v,
            v_new=v_new,
            w_gate=w_gate,
            u_wy=u_wy,
            w_wy=w_wy,
            kg=kg,
            g=g,
            A=Akk,
            h=h,
            do=do,
            dh=dh,
            dv=dv,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            chunk_indices=chunk_indices,
            state_v_first=state_v_first,
            dA_dtype=dA_dtype,
            use_bw_sigmoid_in_kernel=_fuse_b_sigmoid,
            use_w_sigmoid_in_kernel=_fuse_w_sigmoid,
            fuse_dAqk=True,
            scale=scale,
            g_is_last_only=g_is_last_only,
        )
        _GDN2_BWD_STATS["bwd_fuse_dav_hits"] += 1
        dq, dk, db, dg, dA_log, dt_bias_grad = chunk_gdn2_bwd_intra_gate_dqkg_fused(
            q=q,
            k=k,
            g=(None if g_is_last_only else g),
            b=(_get_b_guarded() if _beta_guard else b),
            dAqk=dAqk,
            dAkk=dAkk,
            dq_raw=dq_raw,
            dk_raw=dk_raw,
            dkgb=dkgb,
            s_last=s_last,
            g_org=g_org,
            A_log=A_log,
            dt_bias=dt_bias,
            scale=scale,
            chunk_size=chunk_size,
            safe_gate=safe_gate,
            lower_bound=lower_bound,
            use_bw_sigmoid_in_kernel=_fuse_b_sigmoid,
            b_scale=b_scale,
        )
        return _finish_beta_guard_fallback(dq, dk, dv, db, dw, dg, dh0, dA_log, dt_bias_grad)

    if _want_fuse_dav and q.shape[-1] <= 64:
        _GDN2_BWD_STATS["bwd_fuse_dav_fallbacks"] += 1

    # Expand H -> HV cleanly for legacy (non-fused dAv) path when GQA (HV > H).
    _expand_gqa_to_hv()

    dAqk, dv = chunk_kda_bwd_dAv(
        q=q,
        k=k,
        v=v_new,
        do=do,
        A=Aqk,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        chunk_indices=chunk_indices,
        dA_dtype=dA_dtype,
    )

    if cp_context is not None:
        dht, initial_state = chunk_gated_delta_rule_bwd_dhu_pre_process(
            q=qg,
            k=kg,
            w=w_wy,
            do=do,
            dv=dv,
            gk=g,
            scale=scale,
            cu_seqlens=cu_seqlens,
            dht=dht,
            initial_state=initial_state,
            context=cp_context,
            chunk_size=chunk_size,
            state_v_first=state_v_first,
        )

    dh, dh0, dv = chunk_gated_delta_rule_bwd_dhu(
        q=qg,
        k=kg,
        w=w_wy,
        gk=g,
        h0=initial_state,
        dht=dht,
        do=do,
        dv=dv,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_size=chunk_size,
        state_v_first=state_v_first,
        gk_is_last_only=g_is_last_only,
        cp_cache=_eff_cp_cache,
    )

    dA_log, dt_bias_grad = None, None
    if _can_factored_wy:
        dv, dw, dq_raw, dk_raw, dkgb, s_last, dAkk = chunk_gdn2_bwd_wy_kv_dA(
            v=v,
            v_new=v_new,
            w_gate=w_gate,
            u_wy=u_wy,
            w_wy=w_wy,
            kg=kg,
            g=g,
            A=Akk,
            h=h,
            do=do,
            dh=dh,
            dv=dv,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            chunk_indices=chunk_indices,
            state_v_first=state_v_first,
            dA_dtype=dA_dtype,
            use_bw_sigmoid_in_kernel=_fuse_b_sigmoid,
            use_w_sigmoid_in_kernel=_fuse_w_sigmoid,
            g_is_last_only=g_is_last_only,
        )
        dq, dk, db, dg, dA_log, dt_bias_grad = chunk_gdn2_bwd_intra_gate_dqkg_fused(
            q=q,
            k=k,
            g=(None if g_is_last_only else g),
            b=(_get_b_guarded() if _beta_guard else b),
            dAqk=dAqk,
            dAkk=dAkk,
            dq_raw=dq_raw,
            dk_raw=dk_raw,
            dkgb=dkgb,
            s_last=s_last,
            g_org=g_org,
            A_log=A_log,
            dt_bias=dt_bias,
            scale=scale,
            chunk_size=chunk_size,
            safe_gate=safe_gate,
            lower_bound=lower_bound,
            use_bw_sigmoid_in_kernel=_fuse_b_sigmoid,
            b_scale=b_scale,
        )
        return _finish_beta_guard_fallback(dq, dk, dv, db, dw, dg, dh0, dA_log, dt_bias_grad)

    _b_legacy = _get_b_guarded() if _beta_guard else b
    dq, dk, dv, db, dw, dg, dAkk = chunk_gdn2_bwd_wy_dqkg_fused(
        q=q,
        k=k,
        v=v,
        v_new=v_new,
        g=g,
        b=_b_legacy,
        w_gate=w_gate,
        A=Akk,
        h=h,
        do=do,
        dh=dh,
        dv=dv,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        chunk_indices=chunk_indices,
        state_v_first=state_v_first,
    )

    if _can_fused_bwd_intra_gate and dg.dtype == torch.float32:
        dq, dk, db, dg, dA_log, dt_bias_grad = chunk_gdn2_bwd_intra_gate_fused(
            q=q,
            k=k,
            g=g,
            b=_b_legacy,
            dAqk=dAqk,
            dAkk=dAkk,
            dq=dq,
            dk=dk,
            db=db,
            dg=dg,
            g_org=g_org,
            A_log=A_log,
            dt_bias=dt_bias,
            chunk_size=chunk_size,
            safe_gate=safe_gate,
            lower_bound=lower_bound,
        )
    else:
        dq, dk, db, dg = chunk_gdn2_bwd_intra(
            q=q,
            k=k,
            g=g,
            b=_b_legacy,
            dAqk=dAqk,
            dAkk=dAkk,
            dq=dq,
            dk=dk,
            db=db,
            dg=dg,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            chunk_indices=chunk_indices,
            safe_gate=safe_gate,
            lower_bound=lower_bound,
        )

        _can_fused_gate_cumsum = (
            kda_gate_cumsum_bwd_d128 is not None
            and use_gate_in_kernel
            and cu_seqlens is None
            and chunk_indices is None
            and chunk_size in (16, 32, 64, 128)
            and g_org is not None
            and g_org.ndim == 4
            and A_log is not None
            and (dt_bias is None or dt_bias.numel() == g_org.shape[2] * g_org.shape[3])
            and g_org.dtype in (torch.bfloat16, torch.float16, torch.float32)
            and dg.dtype == torch.float32
            and g_org.is_cuda
        )
        if _can_fused_gate_cumsum:
            dg, dA_log, dt_bias_grad = kda_gate_cumsum_bwd_d128(
                g=g_org,
                A_log=A_log,
                dt_bias=dt_bias,
                dyg=dg,
                chunk_size=chunk_size,
                lower_bound=lower_bound,
            )
        else:
            dg = chunk_local_cumsum(
                dg,
                chunk_size=chunk_size,
                reverse=True,
                cu_seqlens=cu_seqlens,
                chunk_indices=chunk_indices,
            )
            if use_gate_in_kernel:
                dg, dA_log, dt_bias_grad = kda_gate_bwd(
                    g=g_org,
                    A_log=A_log,
                    dt_bias=dt_bias,
                    dyg=dg,
                    lower_bound=lower_bound,
                )

    return _finish_beta_guard_fallback(dq, dk, dv, db, dw, dg, dh0, dA_log, dt_bias_grad)
