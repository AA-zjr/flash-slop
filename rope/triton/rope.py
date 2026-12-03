"""Triton RoPE kernel — optimization layer, complements ``train.rope.native``.

Same split-half rotation convention as the reference implementation; the kernel
fuses the two halves and the trig table gather into a single launch and reuses
itself for backward via ``BACKWARD_FLAG``.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _rope_kernel(
    q_ptr, cos_ptr, sin_ptr, out_ptr,
    stride_batch, stride_head, stride_dim,
    stride_out_batch, stride_out_head, stride_out_dim,
    seq_len, head_dim,
    BACKWARD_FLAG: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid_batch = tl.program_id(0).to(tl.int64)
    pid_head = tl.program_id(1).to(tl.int64)
    row_idx = pid_batch * stride_batch + pid_head * stride_head
    out_row_idx = pid_batch * stride_out_batch + pid_head * stride_out_head
    token_pos = pid_batch % seq_len
    off_half = tl.arange(0, BLOCK_SIZE)
    mask = off_half < (head_dim // 2)
    idx_half1, idx_half2 = off_half, off_half + (head_dim // 2)

    q1 = tl.load(q_ptr + row_idx + idx_half1 * stride_dim, mask=mask, other=0.0).to(tl.float32)
    q2 = tl.load(q_ptr + row_idx + idx_half2 * stride_dim, mask=mask, other=0.0).to(tl.float32)

    cos_ptr_base = cos_ptr + token_pos * (head_dim // 2)
    sin_ptr_base = sin_ptr + token_pos * (head_dim // 2)
    c = tl.load(cos_ptr_base + off_half, mask=mask, other=1.0).to(tl.float32)
    s = tl.load(sin_ptr_base + off_half, mask=mask, other=0.0).to(tl.float32)

    if BACKWARD_FLAG:
        out1, out2 = q1 * c + q2 * s, q2 * c - q1 * s
    else:
        out1, out2 = q1 * c - q2 * s, q1 * s + q2 * c

    tl.store(out_ptr + out_row_idx + idx_half1 * stride_out_dim, out1, mask=mask)
    tl.store(out_ptr + out_row_idx + idx_half2 * stride_out_dim, out2, mask=mask)


def _merge_bs(x: torch.Tensor) -> torch.Tensor:
    B, S, H, D = x.shape
    if B == 1:
        return x[0]
    return x.reshape(B * S, H, D)


class TritonRoPEFunc(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, cos, sin):
        ctx.save_for_backward(cos, sin)
        B, S, H, D = x.shape
        x_3d = _merge_bs(x)
        out = torch.empty((B * S, H, D), device=x.device, dtype=x.dtype)
        block_size = triton.next_power_of_2(D // 2)
        _rope_kernel[(B * S, H)](
            x_3d, cos, sin, out,
            x_3d.stride(0), x_3d.stride(1), x_3d.stride(2),
            out.stride(0), out.stride(1), out.stride(2),
            S, D,
            BACKWARD_FLAG=False,
            BLOCK_SIZE=block_size,
            num_warps=1 if block_size <= 32 else 4,
        )
        return out.view(B, S, H, D)

    @staticmethod
    def backward(ctx, grad_output):
        cos, sin = ctx.saved_tensors
        B, S, H, D = grad_output.shape
        grad_3d = _merge_bs(grad_output)
        grad_input = torch.empty((B * S, H, D), device=grad_output.device, dtype=grad_output.dtype)
        block_size = triton.next_power_of_2(D // 2)
        _rope_kernel[(B * S, H)](
            grad_3d, cos, sin, grad_input,
            grad_3d.stride(0), grad_3d.stride(1), grad_3d.stride(2),
            grad_input.stride(0), grad_input.stride(1), grad_input.stride(2),
            S, D,
            BACKWARD_FLAG=True,
            BLOCK_SIZE=block_size,
            num_warps=1 if block_size <= 32 else 4,
        )
        return grad_input.view(B, S, H, D), None, None


def apply_rope_triton(x, cos, sin):
    """Drop-in replacement for ``train.rope.native.apply_rope``."""
    return TritonRoPEFunc.apply(x, cos, sin)
