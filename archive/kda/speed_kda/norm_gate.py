"""Headwise RMSNorm with multiplicative sigmoid gate for KDA."""

from __future__ import annotations

import os
from typing import Any

import torch
from torch import nn

_HAS_TRITON = True
_TRITON_IMPORT_ERROR: Exception | None = None
try:
    import triton
    import triton.language as tl
except ImportError as _exc:
    _HAS_TRITON = False
    _TRITON_IMPORT_ERROR = _exc

    class _UnavailableTritonKernel:
        def __init__(self, name: str) -> None:
            self._name = name

        def _fail(self) -> None:
            raise RuntimeError(
                f"HeadwiseRMSNormGated Triton kernel {self._name!r} requires triton: "
                f"{_TRITON_IMPORT_ERROR}"
            )

        def __getitem__(self, _grid: Any) -> Any:
            self._fail()

        def __call__(self, *args: Any, **kwargs: Any) -> Any:
            self._fail()

    class _UnavailableTriton:
        @staticmethod
        def jit(fn: Any = None, **_kwargs: Any) -> Any:
            def _wrap(f: Any) -> Any:
                return _UnavailableTritonKernel(getattr(f, "__name__", "kernel"))
            return _wrap(fn) if fn is not None else _wrap

        @staticmethod
        def cdiv(a: int, b: int) -> int:
            return (a + b - 1) // b

    class _UnavailableTL:
        constexpr = Any

    triton = _UnavailableTriton()  # type: ignore[assignment]
    tl = _UnavailableTL()  # type: ignore[assignment]


def _next_power_of_2(x: int) -> int:
    return 1 << (int(x) - 1).bit_length()


KDA_NORM_GATE_BWD_SPLIT_REDUCTION = os.environ.get("KDA_NORM_GATE_BWD_SPLIT_REDUCTION", "0") == "1"
KDA_NORM_GATE_BWD_HIERARCHICAL = os.environ.get("KDA_NORM_GATE_BWD_HIERARCHICAL", "0") == "1"
MAX_FUSED_NORM_GATE_COLS = 1024


@triton.jit
def _headwise_rmsnorm_gate_fwd_kernel(
    x_ptr,
    gate_ptr,
    weight_ptr,
    out_ptr,
    rstd_ptr,
    n_cols: tl.constexpr,
    eps: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row_idx = tl.program_id(0)
    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_cols
    row_start = row_idx * n_cols

    x = tl.load(x_ptr + row_start + offsets, mask=mask, other=0.0).to(tl.float32)
    gate = tl.load(gate_ptr + row_start + offsets, mask=mask, other=0.0).to(tl.float32)
    weight = tl.load(weight_ptr + offsets, mask=mask, other=0.0).to(tl.float32)

    variance = tl.sum(x * x, axis=0) / n_cols
    rstd = tl.rsqrt(variance + eps)
    gate_sigmoid = 1.0 / (1.0 + tl.exp(-gate))
    out = x * rstd * weight * gate_sigmoid

    tl.store(out_ptr + row_start + offsets, out, mask=mask)
    tl.store(rstd_ptr + row_idx, rstd)


@triton.jit
def _headwise_rmsnorm_gate_bwd_kernel(
    grad_out_ptr,
    x_ptr,
    gate_ptr,
    weight_ptr,
    rstd_ptr,
    grad_x_ptr,
    grad_gate_ptr,
    grad_weight_ptr,
    n_cols: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row_idx = tl.program_id(0)
    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_cols
    row_start = row_idx * n_cols

    grad_out = tl.load(grad_out_ptr + row_start + offsets, mask=mask, other=0.0).to(tl.float32)
    x = tl.load(x_ptr + row_start + offsets, mask=mask, other=0.0).to(tl.float32)
    gate = tl.load(gate_ptr + row_start + offsets, mask=mask, other=0.0).to(tl.float32)
    weight = tl.load(weight_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.load(rstd_ptr + row_idx).to(tl.float32)

    gate_sigmoid = 1.0 / (1.0 + tl.exp(-gate))
    norm_scale = weight * gate_sigmoid
    grad_norm = grad_out * norm_scale
    dot = tl.sum(grad_norm * x, axis=0)
    rstd3 = rstd * rstd * rstd

    grad_x = rstd * grad_norm - x * rstd3 * dot / n_cols
    grad_gate = grad_out * x * rstd * weight * gate_sigmoid * (1.0 - gate_sigmoid)
    grad_weight = grad_out * x * rstd * gate_sigmoid

    tl.store(grad_x_ptr + row_start + offsets, grad_x, mask=mask)
    tl.store(grad_gate_ptr + row_start + offsets, grad_gate, mask=mask)
    tl.atomic_add(grad_weight_ptr + offsets, grad_weight, mask=mask)


@triton.jit
def _headwise_rmsnorm_gate_bwd_noweight_kernel(
    grad_out_ptr,
    x_ptr,
    gate_ptr,
    weight_ptr,
    rstd_ptr,
    grad_x_ptr,
    grad_gate_ptr,
    n_cols: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row_idx = tl.program_id(0)
    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_cols
    row_start = row_idx * n_cols

    grad_out = tl.load(grad_out_ptr + row_start + offsets, mask=mask, other=0.0).to(tl.float32)
    x = tl.load(x_ptr + row_start + offsets, mask=mask, other=0.0).to(tl.float32)
    gate = tl.load(gate_ptr + row_start + offsets, mask=mask, other=0.0).to(tl.float32)
    weight = tl.load(weight_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.load(rstd_ptr + row_idx).to(tl.float32)

    gate_sigmoid = 1.0 / (1.0 + tl.exp(-gate))
    norm_scale = weight * gate_sigmoid
    grad_norm = grad_out * norm_scale
    dot = tl.sum(grad_norm * x, axis=0)
    rstd3 = rstd * rstd * rstd

    grad_x = rstd * grad_norm - x * rstd3 * dot / n_cols
    grad_gate = grad_out * x * rstd * weight * gate_sigmoid * (1.0 - gate_sigmoid)

    tl.store(grad_x_ptr + row_start + offsets, grad_x, mask=mask)
    tl.store(grad_gate_ptr + row_start + offsets, grad_gate, mask=mask)


@triton.jit
def _headwise_rmsnorm_gate_grad_weight_reduce_kernel(
    grad_out_ptr,
    x_ptr,
    gate_ptr,
    rstd_ptr,
    grad_weight_ptr,
    n_rows,
    n_cols: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
):
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)
    rows = pid_r * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    cols = pid_c * BLOCK_COLS + tl.arange(0, BLOCK_COLS)
    mask_r = rows < n_rows
    mask_c = cols < n_cols
    offsets = rows[:, None] * n_cols + cols[None, :]
    mask = mask_r[:, None] & mask_c[None, :]

    grad_out = tl.load(grad_out_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    gate = tl.load(gate_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.load(rstd_ptr + rows, mask=mask_r, other=0.0).to(tl.float32)[:, None]
    gate_sigmoid = 1.0 / (1.0 + tl.exp(-gate))
    partial = tl.sum(grad_out * x * rstd * gate_sigmoid, axis=0)
    tl.atomic_add(grad_weight_ptr + cols, partial, mask=mask_c)


@triton.jit
def _headwise_rmsnorm_gate_bwd_hierarchical_kernel(
    grad_out_ptr,
    x_ptr,
    gate_ptr,
    weight_ptr,
    rstd_ptr,
    grad_x_ptr,
    grad_gate_ptr,
    partial_weight_ptr,
    n_rows,
    n_cols: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
):
    """Compute dx/dgate and one weight-gradient partial per row tile."""
    pid = tl.program_id(0)
    rows = pid * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    cols = tl.arange(0, BLOCK_COLS)
    mask_r = rows < n_rows
    mask_c = cols < n_cols
    offsets = rows[:, None] * n_cols + cols[None, :]
    mask = mask_r[:, None] & mask_c[None, :]

    grad_out = tl.load(grad_out_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    gate = tl.load(gate_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    weight = tl.load(weight_ptr + cols, mask=mask_c, other=0.0).to(tl.float32)[None, :]
    rstd = tl.load(rstd_ptr + rows, mask=mask_r, other=0.0).to(tl.float32)[:, None]

    gate_sigmoid = 1.0 / (1.0 + tl.exp(-gate))
    grad_norm = grad_out * weight * gate_sigmoid
    dot = tl.sum(grad_norm * x, axis=1)[:, None]
    rstd3 = rstd * rstd * rstd
    grad_x = rstd * grad_norm - x * rstd3 * dot / n_cols
    grad_gate = grad_out * x * rstd * weight * gate_sigmoid * (1.0 - gate_sigmoid)
    partial_weight = tl.sum(grad_out * x * rstd * gate_sigmoid, axis=0)

    tl.store(grad_x_ptr + offsets, grad_x, mask=mask)
    tl.store(grad_gate_ptr + offsets, grad_gate, mask=mask)
    tl.store(partial_weight_ptr + pid * n_cols + cols, partial_weight, mask=mask_c)


@triton.jit
def _headwise_rmsnorm_gate_partial_weight_reduce_kernel(
    partial_weight_ptr,
    grad_weight_ptr,
    n_partials,
    n_cols: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
):
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)
    rows = pid_r * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    cols = pid_c * BLOCK_COLS + tl.arange(0, BLOCK_COLS)
    mask_r = rows < n_partials
    mask_c = cols < n_cols
    offsets = rows[:, None] * n_cols + cols[None, :]
    values = tl.load(
        partial_weight_ptr + offsets,
        mask=mask_r[:, None] & mask_c[None, :],
        other=0.0,
    ).to(tl.float32)
    partial = tl.sum(values, axis=0)
    tl.atomic_add(grad_weight_ptr + cols, partial, mask=mask_c)


class FusedHeadwiseRMSNormGatedFunc(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gate, weight, eps, block_size):
        x = x.contiguous()
        gate = gate.contiguous()
        weight = weight.contiguous()
        out = torch.empty_like(x)
        n_cols = x.size(-1)
        n_rows = x.numel() // n_cols
        rstd = torch.empty(n_rows, device=x.device, dtype=torch.float32)
        _headwise_rmsnorm_gate_fwd_kernel[(n_rows,)](
            x,
            gate,
            weight,
            out,
            rstd,
            n_cols,
            float(eps),
            BLOCK_SIZE=block_size,
        )
        ctx.save_for_backward(x, gate, weight, rstd)
        ctx.n_cols = int(n_cols)
        ctx.block_size = int(block_size)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        x, gate, weight, rstd = ctx.saved_tensors
        grad_out = grad_out.contiguous()
        grad_x = torch.empty_like(x)
        grad_gate = torch.empty_like(gate)
        grad_weight = torch.zeros_like(weight, dtype=torch.float32)
        n_rows = x.numel() // ctx.n_cols
        if KDA_NORM_GATE_BWD_SPLIT_REDUCTION:
            if KDA_NORM_GATE_BWD_HIERARCHICAL:
                block_rows = 16
                n_partials = triton.cdiv(n_rows, block_rows)
                partial_weight = torch.empty(
                    (n_partials, ctx.n_cols),
                    device=x.device,
                    dtype=torch.float32,
                )
                _headwise_rmsnorm_gate_bwd_hierarchical_kernel[(n_partials,)](
                    grad_out,
                    x,
                    gate,
                    weight,
                    rstd,
                    grad_x,
                    grad_gate,
                    partial_weight,
                    n_rows,
                    ctx.n_cols,
                    BLOCK_ROWS=block_rows,
                    BLOCK_COLS=ctx.block_size,
                    num_warps=8,
                )
                reduce_rows = 256
                reduce_cols = 32
                reduce_grid = (
                    triton.cdiv(n_partials, reduce_rows),
                    triton.cdiv(ctx.n_cols, reduce_cols),
                )
                _headwise_rmsnorm_gate_partial_weight_reduce_kernel[reduce_grid](
                    partial_weight,
                    grad_weight,
                    n_partials,
                    ctx.n_cols,
                    BLOCK_ROWS=reduce_rows,
                    BLOCK_COLS=reduce_cols,
                    num_warps=8,
                )
            else:
                _headwise_rmsnorm_gate_bwd_noweight_kernel[(n_rows,)](
                    grad_out,
                    x,
                    gate,
                    weight,
                    rstd,
                    grad_x,
                    grad_gate,
                    ctx.n_cols,
                    BLOCK_SIZE=ctx.block_size,
                )
                block_rows = 32
                block_cols = 16
                grid = (triton.cdiv(n_rows, block_rows), triton.cdiv(ctx.n_cols, block_cols))
                _headwise_rmsnorm_gate_grad_weight_reduce_kernel[grid](
                    grad_out,
                    x,
                    gate,
                    rstd,
                    grad_weight,
                    n_rows,
                    ctx.n_cols,
                    BLOCK_ROWS=block_rows,
                    BLOCK_COLS=block_cols,
                    num_warps=4,
                )
        else:
            _headwise_rmsnorm_gate_bwd_kernel[(n_rows,)](
                grad_out,
                x,
                gate,
                weight,
                rstd,
                grad_x,
                grad_gate,
                grad_weight,
                ctx.n_cols,
                BLOCK_SIZE=ctx.block_size,
            )
        return grad_x, grad_gate, grad_weight.to(dtype=weight.dtype), None, None


@torch._dynamo.disable
def fused_headwise_rmsnorm_gated(x, gate, weight, eps):
    n_cols = int(x.size(-1))
    block_size = _next_power_of_2(n_cols)
    return FusedHeadwiseRMSNormGatedFunc.apply(x, gate, weight, float(eps), block_size)


class HeadwiseRMSNormGated(nn.Module):
    """RMSNorm over each KDA head, followed by sigmoid gate multiplication."""
    def __init__(self, head_dim, eps=1e-5, fuse_norm_gate=True, norm_dtype=torch.float32):
        super().__init__()
        if norm_dtype != torch.float32:
            raise RuntimeError(
                f"HeadwiseRMSNormGated currently supports norm_dtype=torch.float32 only, got {norm_dtype!r}"
            )
        self.head_dim = int(head_dim)
        self.weight = nn.Parameter(torch.ones(int(head_dim)))
        self.eps = float(eps)
        self.fuse_norm_gate = bool(fuse_norm_gate)
        self.norm_dtype = norm_dtype

    def _can_use_fused(self, x, gate):
        return (
            self.fuse_norm_gate
            and _HAS_TRITON
            and x.is_cuda
            and gate.is_cuda
            and self.weight.is_cuda
            and x.shape == gate.shape
            and x.size(-1) == self.head_dim
            and 0 < self.head_dim <= MAX_FUSED_NORM_GATE_COLS
            and x.dtype in (torch.float16, torch.bfloat16, torch.float32)
            and gate.dtype in (torch.float16, torch.bfloat16, torch.float32)
            and self.weight.dtype in (torch.float16, torch.bfloat16, torch.float32)
        )

    def forward(self, x, gate):
        if self._can_use_fused(x, gate):
            return fused_headwise_rmsnorm_gated(x, gate, self.weight, self.eps)
        y = x.float() * torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        y = y.to(dtype=x.dtype) * self.weight.to(dtype=x.dtype)
        return y * torch.sigmoid(gate).to(dtype=x.dtype)


def upgrade_norm_gate_to_fused(
    mod: nn.Module,
    *,
    fuse_norm_gate: bool = True,
) -> HeadwiseRMSNormGated:
    """Upgrade a pure NativeHeadwiseRMSNormGated to Triton-accelerated HeadwiseRMSNormGated."""
    if isinstance(mod, HeadwiseRMSNormGated):
        mod.fuse_norm_gate = bool(fuse_norm_gate)
        return mod
    acc = HeadwiseRMSNormGated(
        mod.head_dim,
        eps=mod.eps,
        fuse_norm_gate=bool(fuse_norm_gate),
        norm_dtype=getattr(mod, "norm_dtype", torch.float32),
    ).to(device=mod.weight.device, dtype=mod.weight.dtype)
    with torch.no_grad():
        acc.weight.copy_(mod.weight)
    acc.weight.requires_grad_(mod.weight.requires_grad)
    acc.train(mod.training)
    return acc
