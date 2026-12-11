"""Fused per-head RMSNorm + sigmoid gate — optimization for ``train.kda.native``.

Moved verbatim from the former monolithic ``train.py``. Normalizes each KDA head
independently and multiplies by ``sigmoid(gate)`` in one launch, caching ``rstd``
for backward. Three backward schedules are selectable:

  default       single kernel, atomic weight-gradient reduction
  split         separate dx/dgate kernel + tiled weight-gradient reduce
  hierarchical  row-tiled dx/dgate with per-tile partials, then a reduce pass
"""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

from ...common import next_power_of_2 as _next_power_of_2


KDA_NORM_GATE_BWD_SPLIT_REDUCTION = os.environ.get("KDA_NORM_GATE_BWD_SPLIT_REDUCTION", "1") == "1"
KDA_NORM_GATE_BWD_HIERARCHICAL = os.environ.get("KDA_NORM_GATE_BWD_HIERARCHICAL", "1") == "1"
MAX_FUSED_NORM_GATE_COLS = 1024


@triton.jit
def _headwise_rmsnorm_gate_fwd_tiled_kernel(
    x_ptr,
    gate_ptr,
    weight_ptr,
    out_ptr,
    rstd_ptr,
    n_rows,
    n_cols: tl.constexpr,
    eps: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
    STORE_RSTD: tl.constexpr = True,
):
    pid = tl.program_id(0).to(tl.int64)
    rows = pid * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS).to(tl.int64)
    cols = tl.arange(0, BLOCK_COLS).to(tl.int64)
    mask_r = rows < n_rows
    mask_c = cols < n_cols
    mask = mask_r[:, None] & mask_c[None, :]
    offsets = rows[:, None] * n_cols + cols[None, :]

    x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    gate = tl.load(gate_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    weight = tl.load(weight_ptr + cols, mask=mask_c, other=0.0).to(tl.float32)[None, :]

    variance = tl.sum(x * x, axis=1) / n_cols
    rstd = tl.rsqrt(variance + eps)
    gate_sigmoid = 1.0 / (1.0 + tl.exp(-gate))
    out = x * rstd[:, None] * weight * gate_sigmoid

    tl.store(out_ptr + offsets, out.to(out_ptr.dtype.element_ty), mask=mask)
    if STORE_RSTD:
        tl.store(rstd_ptr + rows, rstd, mask=mask_r)


def headwise_rmsnorm_gated_fwd_direct(
    x: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-5,
    *,
    store_rstd: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run the fused HeadwiseRMSNormGated forward directly with optional rstd skip."""
    x = x.contiguous()
    gate = gate.contiguous()
    weight = weight.contiguous()
    out = torch.empty_like(x)
    n_cols = int(x.size(-1))
    n_rows = x.numel() // n_cols
    block_size = _next_power_of_2(n_cols)
    rstd = torch.empty(n_rows, device=x.device, dtype=torch.float32) if store_rstd else None
    if store_rstd:
        block_rows, num_warps = (16 if n_rows >= 16 else 1), 4
    else:
        block_rows, num_warps = (32 if n_rows >= 32 else (16 if n_rows >= 16 else 1)), 8
    _headwise_rmsnorm_gate_fwd_tiled_kernel[(triton.cdiv(n_rows, block_rows),)](
        x,
        gate,
        weight,
        out,
        out if rstd is None else rstd,
        n_rows,
        n_cols,
        float(eps),
        BLOCK_ROWS=block_rows,
        BLOCK_COLS=block_size,
        STORE_RSTD=bool(store_rstd),
        num_warps=num_warps,
    )
    return out, rstd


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
    SUB_ROWS: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
):
    """Compute dx/dgate and one weight-gradient partial per row tile using low-reg sub-tile streaming."""
    pid = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_COLS)
    mask_c = cols < n_cols
    weight = tl.load(weight_ptr + cols, mask=mask_c, other=0.0).to(tl.float32)[None, :]
    pw_acc = tl.zeros([BLOCK_COLS], dtype=tl.float32)

    row_tile_base = pid * BLOCK_ROWS
    n_steps: tl.constexpr = BLOCK_ROWS // SUB_ROWS
    for step in range(0, n_steps):
        step_base = row_tile_base + step * SUB_ROWS
        if step_base < n_rows:
            sub_r = tl.arange(0, SUB_ROWS)
            rows = step_base + sub_r
            mask_r = rows < n_rows
            base_off = step_base * n_cols
            sub_offs = sub_r[:, None] * n_cols + cols[None, :]
            mask = mask_r[:, None] & mask_c[None, :]

            grad_out = tl.load(grad_out_ptr + base_off + sub_offs, mask=mask, other=0.0).to(tl.float32)
            x = tl.load(x_ptr + base_off + sub_offs, mask=mask, other=0.0).to(tl.float32)
            gate = tl.load(gate_ptr + base_off + sub_offs, mask=mask, other=0.0).to(tl.float32)
            rstd = tl.load(rstd_ptr + rows, mask=mask_r, other=0.0).to(tl.float32)[:, None]

            gate_sigmoid = 1.0 / (1.0 + tl.exp(-gate))
            grad_norm = grad_out * weight * gate_sigmoid
            dot = tl.sum(grad_norm * x, axis=1)[:, None]
            rstd3 = rstd * rstd * rstd
            grad_x = rstd * grad_norm - x * rstd3 * dot / n_cols
            grad_gate = grad_out * x * rstd * weight * gate_sigmoid * (1.0 - gate_sigmoid)
            pw_acc += tl.sum(grad_out * x * rstd * gate_sigmoid, axis=0)

            tl.store(grad_x_ptr + base_off + sub_offs, grad_x, mask=mask)
            tl.store(grad_gate_ptr + base_off + sub_offs, grad_gate, mask=mask)

    tl.store(partial_weight_ptr + pid * n_cols + cols, pw_acc, mask=mask_c)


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


def headwise_rmsnorm_gated_bwd_direct(
    grad_out: torch.Tensor,
    x: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    rstd: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run the fused HeadwiseRMSNormGated backward directly from saved (x, gate, weight, rstd)."""
    n_cols = int(x.size(-1))
    block_size = _next_power_of_2(n_cols)
    grad_out = grad_out.contiguous()
    x = x.contiguous()
    gate = gate.contiguous()
    weight = weight.contiguous()
    grad_x = torch.empty_like(x)
    grad_gate = torch.empty_like(gate)
    grad_weight = torch.zeros_like(weight, dtype=torch.float32)
    n_rows = x.numel() // n_cols
    if KDA_NORM_GATE_BWD_SPLIT_REDUCTION:
        if KDA_NORM_GATE_BWD_HIERARCHICAL:
            subtile_env = os.environ.get("GDN2_NORM_GATE_BWD_SUBTILE", "0").strip()
            if subtile_env not in ("0", "1"):
                raise ValueError(
                    f"Invalid GDN2_NORM_GATE_BWD_SUBTILE={subtile_env!r}; expected '0' or '1'"
                )
            block_rows = 32
            sub_rows = 4 if (subtile_env == "1" and block_rows >= 4) else block_rows
            n_partials = triton.cdiv(n_rows, block_rows)
            partial_weight = torch.empty(
                (n_partials, n_cols),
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
                n_cols,
                BLOCK_ROWS=block_rows,
                SUB_ROWS=sub_rows,
                BLOCK_COLS=block_size,
                num_warps=4,
            )
            if sub_rows < block_rows:
                from speed.fp8.compressed_mlp import record_wave20_hit

                record_wave20_hit("norm_gate_bwd_subtile_hits")
            reduce_rows = 256
            reduce_cols = 32
            reduce_grid = (
                triton.cdiv(n_partials, reduce_rows),
                triton.cdiv(n_cols, reduce_cols),
            )
            _headwise_rmsnorm_gate_partial_weight_reduce_kernel[reduce_grid](
                partial_weight,
                grad_weight,
                n_partials,
                n_cols,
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
                n_cols,
                BLOCK_SIZE=block_size,
            )
            block_rows = 32
            block_cols = 16
            grid = (triton.cdiv(n_rows, block_rows), triton.cdiv(n_cols, block_cols))
            _headwise_rmsnorm_gate_grad_weight_reduce_kernel[grid](
                grad_out,
                x,
                gate,
                rstd,
                grad_weight,
                n_rows,
                n_cols,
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
            n_cols,
            BLOCK_SIZE=block_size,
        )
    return grad_x, grad_gate, grad_weight.to(dtype=weight.dtype)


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
        block_rows = 16 if n_rows >= 16 else 1
        _headwise_rmsnorm_gate_fwd_tiled_kernel[(triton.cdiv(n_rows, block_rows),)](
            x,
            gate,
            weight,
            out,
            rstd,
            n_rows,
            n_cols,
            float(eps),
            BLOCK_ROWS=block_rows,
            BLOCK_COLS=block_size,
            num_warps=4,
        )
        ctx.save_for_backward(x, gate, weight, rstd)
        ctx.n_cols = int(n_cols)
        ctx.block_size = int(block_size)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        x, gate, weight, rstd = ctx.saved_tensors
        grad_x, grad_gate, grad_weight = headwise_rmsnorm_gated_bwd_direct(
            grad_out, x, gate, weight, rstd
        )
        return grad_x, grad_gate, grad_weight, None, None


@torch._dynamo.disable
def fused_headwise_rmsnorm_gated(x, gate, weight, eps):
    n_cols = int(x.size(-1))
    block_size = _next_power_of_2(n_cols)
    return FusedHeadwiseRMSNormGatedFunc.apply(x, gate, weight, float(eps), block_size)
