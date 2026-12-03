"""Fused Triton RMSNorm — optimization layer, complements ``train.rmsnorm.native``.

One row per program in forward, fp32 accumulation, ``rstd`` cached for backward,
and row-grouped partial weight-gradient reduction (zero global atomic contention).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from ...common import next_power_of_2

MAX_FUSED_RMSNORM_COLS = 4096
_BWD_GROUP_M = 64


@triton.jit
def _rmsnorm_fwd_kernel(
    x_ptr,
    weight_ptr,
    out_ptr,
    rstd_ptr,
    n_cols: tl.constexpr,
    eps: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row_idx = tl.program_id(0).to(tl.int64)
    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_cols
    row_start = row_idx * n_cols

    x = tl.load(x_ptr + row_start + offsets, mask=mask, other=0.0).to(tl.float32)
    weight = tl.load(weight_ptr + offsets, mask=mask, other=0.0).to(tl.float32)

    variance = tl.sum(x * x, axis=0) / n_cols
    rstd = tl.rsqrt(variance + eps)
    out = x * rstd * weight

    tl.store(out_ptr + row_start + offsets, out, mask=mask)
    tl.store(rstd_ptr + row_idx, rstd)


@triton.jit
def _rmsnorm_bwd_kernel(
    grad_out_ptr,
    x_ptr,
    weight_ptr,
    rstd_ptr,
    grad_x_ptr,
    grad_weight_partial_ptr,
    n_rows,
    n_cols: tl.constexpr,
    GROUP_M: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_cols
    weight = tl.load(weight_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    dw_acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)

    row_begin = pid * GROUP_M
    for r in range(0, GROUP_M):
        row_idx = row_begin + r
        if row_idx < n_rows:
            row_start = row_idx * n_cols
            grad_out = tl.load(grad_out_ptr + row_start + offsets, mask=mask, other=0.0).to(tl.float32)
            x = tl.load(x_ptr + row_start + offsets, mask=mask, other=0.0).to(tl.float32)
            rstd = tl.load(rstd_ptr + row_idx).to(tl.float32)

            grad_norm = grad_out * weight
            dot = tl.sum(grad_norm * x, axis=0)
            rstd3 = rstd * rstd * rstd

            grad_x = rstd * grad_norm - x * rstd3 * dot / n_cols
            tl.store(grad_x_ptr + row_start + offsets, grad_x, mask=mask)
            dw_acc += grad_out * x * rstd

    tl.store(grad_weight_partial_ptr + pid * n_cols + offsets, dw_acc, mask=mask)


class FusedRMSNormFunc(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, eps, block_size):
        x = x.contiguous()
        weight = weight.contiguous()
        out = torch.empty_like(x)
        n_cols = x.size(-1)
        n_rows = x.numel() // n_cols
        rstd = torch.empty(n_rows, device=x.device, dtype=torch.float32)
        _rmsnorm_fwd_kernel[(n_rows,)](
            x,
            weight,
            out,
            rstd,
            n_cols,
            float(eps),
            BLOCK_SIZE=block_size,
        )
        ctx.save_for_backward(x, weight, rstd)
        ctx.n_cols = int(n_cols)
        ctx.block_size = int(block_size)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        x, weight, rstd = ctx.saved_tensors
        grad_out = grad_out.contiguous()
        grad_x = torch.empty_like(x)
        n_rows = x.numel() // ctx.n_cols
        n_programs = triton.cdiv(n_rows, _BWD_GROUP_M)
        grad_weight_partial = torch.empty(
            (n_programs, ctx.n_cols), device=weight.device, dtype=torch.float32
        )
        _rmsnorm_bwd_kernel[(n_programs,)](
            grad_out,
            x,
            weight,
            rstd,
            grad_x,
            grad_weight_partial,
            n_rows,
            ctx.n_cols,
            GROUP_M=_BWD_GROUP_M,
            BLOCK_SIZE=ctx.block_size,
        )
        grad_weight = grad_weight_partial.sum(dim=0).to(dtype=weight.dtype)
        return grad_x, grad_weight, None, None


@torch._dynamo.disable
def fused_rmsnorm(x, weight, eps):
    """Drop-in replacement for ``train.rmsnorm.native.rmsnorm``."""
    n_cols = int(x.size(-1))
    block_size = next_power_of_2(n_cols)
    return FusedRMSNormFunc.apply(x, weight, float(eps), block_size)


def can_use_fused_rmsnorm(x: torch.Tensor, weight: torch.Tensor, dim: int) -> bool:
    """Eligibility guard mirroring the production ``RMSNorm._can_use_fused``."""
    return (
        x.is_cuda
        and weight.is_cuda
        and x.size(-1) == dim
        and 0 < dim <= MAX_FUSED_RMSNORM_COLS
        and x.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and weight.dtype in (torch.float16, torch.bfloat16, torch.float32)
    )
