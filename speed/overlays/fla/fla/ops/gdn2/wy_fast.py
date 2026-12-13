# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

# WY-representation recompute for GDN-2.
#
# Given the solved chunk inverse ``A = (I + tril(T,-1))^{-1}``, this kernel
# produces the two within-chunk auxiliaries consumed by the inter-chunk state
# recurrence:
#
#   u = A @ (w * v)            # write-side, V-axis
#   w = A @ (b * exp(gk) * k)  # erase-side, K-axis
#
# It optionally emits ``qg = q * exp(gk)`` and the tail-decayed key
# ``kg = k * exp(gn - gk)`` used by the inter-chunk update.
#
# Difference vs the KDA WY recompute: KDA uses a single scalar ``beta`` for both
# the u and w blocks. GDN-2 uses the channel-wise ``w_gate`` on the V axis for u
# and the channel-wise ``b`` on the K axis for w. These two gates live on
# different axes and cannot be reduced to a shared scalar; the kernel loads
# them per BV / BK block respectively.

import torch
import triton
import triton.language as tl

from fla.ops.utils import prepare_chunk_indices
from fla.ops.utils.cache import fla_cache_autotune
from fla.ops.utils.op import exp2
from fla.utils import IS_NVIDIA_HOPPER, autotune_cache_kwargs, check_shared_mem


@triton.heuristics({
    'STORE_QG': lambda args: args['qg'] is not None,
    'STORE_KG': lambda args: args['kg'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@fla_cache_autotune(
    configs=(
        [
            triton.Config({}, num_warps=8, num_stages=num_stages)
            for num_stages in [2, 3]
        ]
        if IS_NVIDIA_HOPPER
        else (
            # L4/Ada (sm_89) / SM120: W=8, num_stages=1 is strictly spill-free across BOTH
            # BK=BV=128 (216 regs, 0 spills, 32 KiB SMEM) and BK=BV=64 (128 regs, 0 spills, 16 KiB SMEM),
            # whereas num_stages=2 spills 2 registers on Triton 3.5.1 at K=64,V=128 (BK=BV=64).
            [
                triton.Config({}, num_warps=8, num_stages=1)
            ]
            if check_shared_mem('ada')
            else [triton.Config({}, num_warps=num_warps, num_stages=1) for num_warps in [4, 8]]
        )
    ),
    key=['H', 'K', 'V', 'BT', 'BK', 'BV', 'IS_VARLEN', 'FUSE_B_SIGMOID', 'FUSE_W_SIGMOID'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T', 'sb_b', 'sb_t', 'sw_b', 'sw_t'])
def recompute_w_u_fwd_gdn2_kernel(
    q,
    k,
    qg,
    kg,
    v,
    b,           # channel-wise erase gate (or raw logits if FUSE_B_SIGMOID), [B, T, H, K]
    w_gate,      # channel-wise write gate (or raw logits if FUSE_W_SIGMOID), [B, T, H, V]
    w,           # output: A @ (b * exp(gk) * k), [B, T, H, K]
    u,           # output: A @ (w_gate * v), [B, T, H, V]
    A,
    gk,
    cu_seqlens,
    chunk_indices,
    sb_b,
    sb_t,
    sw_b,
    sw_t,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    STORE_QG: tl.constexpr,
    STORE_KG: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    FUSE_B_SIGMOID: tl.constexpr,
    FUSE_W_SIGMOID: tl.constexpr,
    B_SCALE: tl.constexpr,
):
    i_t, i_bh = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H
    if IS_VARLEN:
        i_n, i_t = tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
        base_b = bos * sb_t + i_h * K
        base_w = bos * sw_t + i_h * V
    else:
        bos, eos = i_b * T, i_b * T + T
        base_b = i_b * sb_b + i_h * K
        base_w = i_b * sw_b + i_h * V

    o_t = i_t * BT + tl.arange(0, BT)
    o_A = tl.arange(0, BT)
    m_t = o_t < T
    m_A = m_t[:, None] & (o_A[None, :] < BT)
    p_A = A + (bos * H + i_h) * BT + o_t[:, None] * (H * BT) + o_A[None, :]
    b_A = tl.load(p_A, mask=m_A, other=0.0)

    for i_v in range(tl.cdiv(V, BV)):
        o_v = i_v * BV + tl.arange(0, BV)
        m_v = m_t[:, None] & (o_v[None, :] < V)
        p_v = v + (bos * H + i_h) * V + o_t[:, None] * (H * V) + o_v[None, :]
        p_u = u + (bos * H + i_h) * V + o_t[:, None] * (H * V) + o_v[None, :]
        p_wg = w_gate + base_w + o_t[:, None] * sw_t + o_v[None, :]
        b_v = tl.load(p_v, mask=m_v, other=0.0)
        b_wg = tl.load(p_wg, mask=m_v, other=0.0)
        if FUSE_W_SIGMOID:
            b_wg = tl.sigmoid(b_wg.to(tl.float32))
            b_vb = (b_v.to(tl.float32) * b_wg).to(b_v.dtype)
        else:
            b_vb = (b_v * b_wg).to(b_v.dtype)
        b_u = tl.dot(b_A, b_vb)
        tl.store(p_u, b_u.to(p_u.dtype.element_ty), mask=m_v)

    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_kk = m_t[:, None] & (o_k[None, :] < K)
        p_w = w + (bos * H + i_h) * K + o_t[:, None] * (H * K) + o_k[None, :]
        p_k = k + (bos * H + i_h) * K + o_t[:, None] * (H * K) + o_k[None, :]
        p_b = b + base_b + o_t[:, None] * sb_t + o_k[None, :]
        b_k = tl.load(p_k, mask=m_kk, other=0.0)
        b_b = tl.load(p_b, mask=m_kk, other=0.0)
        if FUSE_B_SIGMOID:
            b_b = B_SCALE * tl.sigmoid(b_b.to(tl.float32))
            b_kb = b_k.to(tl.float32) * b_b
        else:
            b_kb = b_k * b_b

        p_gk = gk + (bos * H + i_h) * K + o_t[:, None] * (H * K) + o_k[None, :]
        b_gk = tl.load(p_gk, mask=m_kk, other=0.0).to(tl.float32)
        b_gk_exp = exp2(b_gk)
        b_kb *= b_gk_exp

        if STORE_QG:
            p_q = q + (bos * H + i_h) * K + o_t[:, None] * (H * K) + o_k[None, :]
            p_qg = qg + (bos * H + i_h) * K + o_t[:, None] * (H * K) + o_k[None, :]
            b_q = tl.load(p_q, mask=m_kk, other=0.0)
            b_qg = b_q * b_gk_exp
            tl.store(p_qg, b_qg.to(p_qg.dtype.element_ty), mask=m_kk)

        if STORE_KG:
            last_idx = min(i_t * BT + BT, T) - 1
            o_k = i_k * BK + tl.arange(0, BK)
            m_k = o_k < K
            b_gn = tl.load(
                gk + ((bos + last_idx) * H + i_h) * K + o_k,
                mask=m_k, other=0.,
            ).to(tl.float32)
            b_kg = b_k * tl.where(
                (i_t * BT + tl.arange(0, BT) < T)[:, None],
                exp2(b_gn[None, :] - b_gk),
                0,
            )
            p_kg = kg + (bos * H + i_h) * K + o_t[:, None] * (H * K) + o_k[None, :]
            tl.store(p_kg, b_kg.to(p_kg.dtype.element_ty), mask=m_kk)

        b_w = tl.dot(b_A, b_kb.to(b_k.dtype))
        tl.store(p_w, b_w.to(p_w.dtype.element_ty), mask=m_kk)


def recompute_w_u_fwd_gdn2(
    k: torch.Tensor,
    v: torch.Tensor,
    b: torch.Tensor,
    w_gate: torch.Tensor,
    A: torch.Tensor,
    q: torch.Tensor | None = None,
    gk: torch.Tensor | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    use_bw_sigmoid_in_kernel: bool = False,
    use_w_sigmoid_in_kernel: bool | None = None,
    b_scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Produce GDN-2 WY auxiliaries from the solved chunk inverse ``A``.

    Returns ``(w, u, qg, kg)`` with shapes matching the inputs. ``qg`` is
    produced only when ``q`` is provided; ``kg`` only when ``gk`` is provided.
    Supports strided ``b`` / ``w_gate`` views (e.g. direct monolithic in_proj
    slices) when ``stride(-1) == 1`` and ``stride(2) == head_dim``.
    """
    B, T, H, K, V = *k.shape, v.shape[-1]
    BT = A.shape[-1]
    if b.stride(-1) != 1 or (H > 1 and b.stride(2) != K):
        b = b.contiguous()
    if w_gate.stride(-1) != 1 or (H > 1 and w_gate.stride(2) != V):
        w_gate = w_gate.contiguous()
    sb_b, sb_t = int(b.stride(0)), int(b.stride(1))
    sw_b, sw_t = int(w_gate.stride(0)), int(w_gate.stride(1))

    BK = 64 if check_shared_mem('ada') else 32
    BV = 64 if check_shared_mem('ada') else 32
    # L4/Ada/SM120/Hopper single-pass tile specialization when K,V >= 128 (32 KiB SMEM, 216 regs, 0 spills)
    if (IS_NVIDIA_HOPPER or check_shared_mem('ada')) and K >= 128 and V >= 128:
        BK = 128
        BV = 128

    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)

    fuse_b_sig = bool(use_bw_sigmoid_in_kernel)
    fuse_w_sig = fuse_b_sig if use_w_sigmoid_in_kernel is None else bool(use_w_sigmoid_in_kernel)

    w = torch.empty_like(k)
    u = torch.empty_like(v)
    qg = torch.empty_like(q) if q is not None else None
    kg = torch.empty_like(k) if gk is not None else None
    recompute_w_u_fwd_gdn2_kernel[(NT, B * H)](
        q=q,
        k=k,
        qg=qg,
        kg=kg,
        v=v,
        b=b,
        w_gate=w_gate,
        w=w,
        u=u,
        A=A,
        gk=gk,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        sb_b=sb_b,
        sb_t=sb_t,
        sw_b=sw_b,
        sw_t=sw_t,
        T=T,
        H=H,
        K=K,
        V=V,
        BT=BT,
        BK=BK,
        BV=BV,
        FUSE_B_SIGMOID=fuse_b_sig,
        FUSE_W_SIGMOID=fuse_w_sig,
        B_SCALE=float(b_scale),
    )
    return w, u, qg, kg
