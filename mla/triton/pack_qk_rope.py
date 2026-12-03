"""Fused MLA Q/K RoPE + packing — optimization for ``train.mla.native``.

Moved verbatim from the former monolithic ``train.py`` (fusion island A/B).
Fuses the split-half rotation of ``q_rope``/``k_rope`` with the noPE++rope pack
into a single forward launch, and emits the rotated ``k_rope`` needed by the
inference cache. Backward inverts the rotation and atomically accumulates the
shared rope gradient across heads.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _mla_pack_qk_rope_fwd_kernel(
    q_ptr, k_nope_ptr, k_rope_ptr, cos_ptr, sin_ptr,
    q_out_ptr, k_out_ptr, k_rope_rot_ptr,
    stride_q_token, stride_q_head, stride_q_dim,
    stride_kn_token, stride_kn_head, stride_kn_dim,
    stride_kr_token, stride_kr_dim,
    n_tokens: tl.constexpr, n_heads: tl.constexpr,
    nope_dim: tl.constexpr, rope_dim: tl.constexpr, qk_dim: tl.constexpr,
    seq_len: tl.constexpr, BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    token = pid // n_heads
    head = pid - token * n_heads
    pos = token % seq_len
    offs = tl.arange(0, BLOCK)
    valid = offs < qk_dim
    is_nope = offs < nope_dim
    rope_idx = offs - nope_dim
    half = rope_dim // 2
    pair = rope_idx % half
    first_half = rope_idx < half

    q_base = token * stride_q_token + head * stride_q_head
    q_nope = tl.load(q_ptr + q_base + offs * stride_q_dim, mask=valid & is_nope, other=0.0).to(tl.float32)
    q1 = tl.load(q_ptr + q_base + (nope_dim + pair) * stride_q_dim, mask=valid & (~is_nope), other=0.0).to(tl.float32)
    q2 = tl.load(q_ptr + q_base + (nope_dim + pair + half) * stride_q_dim, mask=valid & (~is_nope), other=0.0).to(tl.float32)

    k_nope_base = token * stride_kn_token + head * stride_kn_head
    kn = tl.load(k_nope_ptr + k_nope_base + offs * stride_kn_dim, mask=valid & is_nope, other=0.0).to(tl.float32)
    kr_base = token * stride_kr_token
    k1 = tl.load(k_rope_ptr + kr_base + pair * stride_kr_dim, mask=valid & (~is_nope), other=0.0).to(tl.float32)
    k2 = tl.load(k_rope_ptr + kr_base + (pair + half) * stride_kr_dim, mask=valid & (~is_nope), other=0.0).to(tl.float32)

    trig_off = pos * half + pair
    c = tl.load(cos_ptr + trig_off, mask=valid & (~is_nope), other=1.0).to(tl.float32)
    sn = tl.load(sin_ptr + trig_off, mask=valid & (~is_nope), other=0.0).to(tl.float32)
    qrot = tl.where(first_half, q1 * c - q2 * sn, q1 * sn + q2 * c)
    krot = tl.where(first_half, k1 * c - k2 * sn, k1 * sn + k2 * c)
    qv = tl.where(is_nope, q_nope, qrot)
    kv = tl.where(is_nope, kn, krot)
    out_base = token * n_heads * qk_dim + head * qk_dim
    tl.store(q_out_ptr + out_base + offs, qv, mask=valid)
    tl.store(k_out_ptr + out_base + offs, kv, mask=valid)
    tl.store(k_rope_rot_ptr + token * rope_dim + rope_idx, krot, mask=(head == 0) & valid & (~is_nope))


@triton.jit
def _mla_pack_qk_rope_bwd_kernel(
    grad_q_ptr, grad_k_ptr, cos_ptr, sin_ptr,
    grad_q_in_ptr, grad_k_nope_ptr, grad_k_rope_acc_ptr,
    n_tokens: tl.constexpr, n_heads: tl.constexpr,
    nope_dim: tl.constexpr, rope_dim: tl.constexpr, qk_dim: tl.constexpr,
    seq_len: tl.constexpr, BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    token = pid // n_heads
    head = pid - token * n_heads
    pos = token % seq_len
    offs = tl.arange(0, BLOCK)
    valid = offs < qk_dim
    is_nope = offs < nope_dim
    rope_idx = offs - nope_dim
    half = rope_dim // 2
    pair = rope_idx % half
    first_half = rope_idx < half
    base = token * n_heads * qk_dim + head * qk_dim

    gqn = tl.load(grad_q_ptr + base + offs, mask=valid & is_nope, other=0.0).to(tl.float32)
    gq1 = tl.load(grad_q_ptr + base + nope_dim + pair, mask=valid & (~is_nope), other=0.0).to(tl.float32)
    gq2 = tl.load(grad_q_ptr + base + nope_dim + pair + half, mask=valid & (~is_nope), other=0.0).to(tl.float32)
    gkn = tl.load(grad_k_ptr + base + offs, mask=valid & is_nope, other=0.0).to(tl.float32)
    gk1 = tl.load(grad_k_ptr + base + nope_dim + pair, mask=valid & (~is_nope), other=0.0).to(tl.float32)
    gk2 = tl.load(grad_k_ptr + base + nope_dim + pair + half, mask=valid & (~is_nope), other=0.0).to(tl.float32)
    trig_off = pos * half + pair
    c = tl.load(cos_ptr + trig_off, mask=valid & (~is_nope), other=1.0).to(tl.float32)
    sn = tl.load(sin_ptr + trig_off, mask=valid & (~is_nope), other=0.0).to(tl.float32)
    gqr = tl.where(first_half, gq1 * c + gq2 * sn, gq2 * c - gq1 * sn)
    gkr = tl.where(first_half, gk1 * c + gk2 * sn, gk2 * c - gk1 * sn)
    gq = tl.where(is_nope, gqn, gqr)
    tl.store(grad_q_in_ptr + base + offs, gq, mask=valid)
    kn_base = token * n_heads * nope_dim + head * nope_dim
    tl.store(grad_k_nope_ptr + kn_base + offs, gkn, mask=valid & is_nope)
    kr_off = token * rope_dim + rope_idx
    tl.atomic_add(grad_k_rope_acc_ptr + kr_off, gkr, mask=valid & (~is_nope))


class FusedMLAPackQKRoPEFunc(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k_nope, k_rope, cos, sin):
        cos = cos.contiguous()
        sin = sin.contiguous()
        B, T, H, Dq = q.shape
        Dn = k_nope.size(-1)
        Dr = k_rope.size(-1)
        if Dn + Dr != Dq:
            raise RuntimeError(f"MLA fused pack shape mismatch: {Dn}+{Dr}!={Dq}")
        q_out = torch.empty_like(q)
        k_out = torch.empty_like(q)
        k_rot = torch.empty((B, T, Dr), device=q.device, dtype=q.dtype)
        block = triton.next_power_of_2(Dq)
        _mla_pack_qk_rope_fwd_kernel[(B * T * H,)](
            q, k_nope, k_rope, cos, sin, q_out, k_out, k_rot,
            q.stride(1), q.stride(2), q.stride(3),
            k_nope.stride(1), k_nope.stride(2), k_nope.stride(3),
            k_rope.stride(1), k_rope.stride(3),
            B * T, H, Dn, Dr, Dq, T,
            BLOCK=block,
        )
        ctx.save_for_backward(cos, sin)
        ctx.shape = (B, T, H, Dn, Dr, Dq)
        return q_out, k_out, k_rot.unsqueeze(2)

    @staticmethod
    def backward(ctx, grad_q, grad_k, grad_k_rot_unused):
        cos, sin = ctx.saved_tensors
        B, T, H, Dn, Dr, Dq = ctx.shape
        grad_q = grad_q.contiguous()
        grad_k = grad_k.contiguous()
        gq = torch.empty_like(grad_q)
        gkn = torch.empty((B, T, H, Dn), device=grad_k.device, dtype=grad_k.dtype)
        gkr_acc = torch.zeros((B, T, Dr), device=grad_k.device, dtype=torch.float32)
        block = triton.next_power_of_2(Dq)
        _mla_pack_qk_rope_bwd_kernel[(B * T * H,)](
            grad_q, grad_k, cos, sin, gq, gkn, gkr_acc,
            B * T, H, Dn, Dr, Dq, T,
            BLOCK=block,
        )
        if grad_k_rot_unused is not None:
            cache_grad = grad_k_rot_unused.squeeze(2)
            half = Dr // 2
            c = cos.view(1, T, half).to(cache_grad.dtype)
            sn = sin.view(1, T, half).to(cache_grad.dtype)
            g1, g2 = cache_grad[..., :half], cache_grad[..., half:]
            inv = torch.cat((g1 * c + g2 * sn, g2 * c - g1 * sn), dim=-1)
            gkr_acc.add_(inv.float())
        return gq, gkn, gkr_acc.to(dtype=grad_k.dtype).unsqueeze(2), None, None


@torch._dynamo.disable
def fused_mla_pack_qk_rope(q, k_nope, k_rope, cos, sin):
    return FusedMLAPackQKRoPEFunc.apply(q, k_nope, k_rope, cos, sin)
