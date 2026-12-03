"""Fused MLA K packing (noPE ++ rope) — optimization for ``train.mla.native``.

Moved verbatim from the former monolithic ``train.py`` (fusion island A/B).
One launch packs the per-head noPE key channels and the shared rope channel
into the packed ``[B,T,H,Dn+Dr]`` key layout; backward scatters the noPE slice
and atomically accumulates the rope slice across heads.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _mla_pack_k_fwd_kernel(
    k_nope_ptr, k_rope_ptr, k_out_ptr,
    stride_kn_token, stride_kn_head, stride_kn_dim,
    stride_kr_token, stride_kr_dim,
    n_tokens: tl.constexpr, n_heads: tl.constexpr,
    nope_dim: tl.constexpr, rope_dim: tl.constexpr, qk_dim: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    token = pid // n_heads
    head = pid - token * n_heads
    offs = tl.arange(0, BLOCK)
    valid = offs < qk_dim
    is_nope = offs < nope_dim
    nope_off = token * stride_kn_token + head * stride_kn_head + offs * stride_kn_dim
    rope_off = token * stride_kr_token + (offs - nope_dim) * stride_kr_dim
    nope = tl.load(k_nope_ptr + nope_off, mask=valid & is_nope, other=0.0)
    rope = tl.load(k_rope_ptr + rope_off, mask=valid & (~is_nope), other=0.0)
    out = tl.where(is_nope, nope, rope)
    out_off = token * n_heads * qk_dim + head * qk_dim + offs
    tl.store(k_out_ptr + out_off, out, mask=valid)


@triton.jit
def _mla_pack_k_bwd_kernel(
    grad_out_ptr, grad_nope_ptr, grad_rope_acc_ptr,
    n_tokens: tl.constexpr, n_heads: tl.constexpr,
    nope_dim: tl.constexpr, rope_dim: tl.constexpr, qk_dim: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    token = pid // n_heads
    head = pid - token * n_heads
    offs = tl.arange(0, BLOCK)
    valid = offs < qk_dim
    grad_off = token * n_heads * qk_dim + head * qk_dim + offs
    grad = tl.load(grad_out_ptr + grad_off, mask=valid, other=0.0).to(tl.float32)
    is_nope = offs < nope_dim
    nope_off = token * n_heads * nope_dim + head * nope_dim + offs
    tl.store(grad_nope_ptr + nope_off, grad, mask=valid & is_nope)
    rope_idx = offs - nope_dim
    rope_off = token * rope_dim + rope_idx
    tl.atomic_add(grad_rope_acc_ptr + rope_off, grad, mask=valid & (~is_nope))


class FusedMLAPackKFunc(torch.autograd.Function):
    @staticmethod
    def forward(ctx, k_nope, k_rope):
        B, T, H, Dn = k_nope.shape
        Dr = k_rope.size(-1)
        Dq = Dn + Dr
        out = torch.empty((B, T, H, Dq), device=k_nope.device, dtype=k_nope.dtype)
        block = triton.next_power_of_2(Dq)
        _mla_pack_k_fwd_kernel[(B * T * H,)](
            k_nope, k_rope, out,
            k_nope.stride(1), k_nope.stride(2), k_nope.stride(3),
            k_rope.stride(1), k_rope.stride(3),
            B * T, H, Dn, Dr, Dq,
            BLOCK=block,
        )
        ctx.shape = (B, T, H, Dn, Dr)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        B, T, H, Dn, Dr = ctx.shape
        Dq = Dn + Dr
        grad_out = grad_out.contiguous()
        grad_nope = torch.empty((B, T, H, Dn), device=grad_out.device, dtype=grad_out.dtype)
        grad_rope_acc = torch.zeros((B, T, Dr), device=grad_out.device, dtype=torch.float32)
        block = triton.next_power_of_2(Dq)
        _mla_pack_k_bwd_kernel[(B * T * H,)](
            grad_out, grad_nope, grad_rope_acc,
            B * T, H, Dn, Dr, Dq,
            BLOCK=block,
        )
        return grad_nope, grad_rope_acc.to(dtype=grad_out.dtype).unsqueeze(2)


@torch._dynamo.disable
def fused_mla_pack_k(k_nope, k_rope):
    return FusedMLAPackKFunc.apply(k_nope, k_rope)
