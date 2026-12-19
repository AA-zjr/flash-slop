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
            block_rows = 32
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
                SUB_ROWS=block_rows,
                BLOCK_COLS=block_size,
                num_warps=4,
            )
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


@triton.jit
def _headwise_rmsnorm_gate_lowrank_bwd_hierarchical_kernel(
    grad_out_ptr,
    x_ptr,
    g0_ptr,
    gw_ptr,
    gb_ptr,
    weight_ptr,
    rstd_ptr,
    grad_x_ptr,
    grad_gate_ptr,
    partial_weight_ptr,
    M,
    R,
    stride_g0m,
    stride_gwn,
    HV: tl.constexpr,
    n_cols: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
    BK: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    EVEN_R: tl.constexpr,
):
    """Fused low-rank gate recompute + HeadwiseRMSNormGated backward (zero gate_4d HBM)."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)
    rows_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
    cols = tl.arange(0, BLOCK_COLS).to(tl.int64)
    mask_m = rows_m < M
    mask_c = cols < n_cols
    mask = mask_m[:, None] & mask_c[None, :]

    offs_k = tl.arange(0, BK).to(tl.int64)
    g0_ptrs = g0_ptr + rows_m[:, None] * stride_g0m + offs_k[None, :]
    gw_ptrs = gw_ptr + (pid_h * n_cols + cols[:, None]) * stride_gwn + offs_k[None, :]
    gate_acc = tl.zeros((BLOCK_M, BLOCK_COLS), dtype=tl.float32)
    for k_start in range(0, R, BK):
        if EVEN_R:
            g0_tile = tl.load(g0_ptrs, mask=mask_m[:, None], other=0.0)
            gw_tile = tl.load(gw_ptrs, mask=mask_c[:, None], other=0.0)
        else:
            k_mask = (k_start + offs_k) < R
            g0_tile = tl.load(g0_ptrs, mask=mask_m[:, None] & k_mask[None, :], other=0.0)
            gw_tile = tl.load(gw_ptrs, mask=mask_c[:, None] & k_mask[None, :], other=0.0)
        gate_acc = tl.dot(g0_tile, tl.trans(gw_tile), gate_acc)
        g0_ptrs += BK
        gw_ptrs += BK
    if HAS_BIAS:
        gb = tl.load(gb_ptr + pid_h * n_cols + cols, mask=mask_c, other=0.0).to(tl.float32)[None, :]
        gate_acc = gate_acc + gb
    gate_bf = gate_acc.to(x_ptr.dtype.element_ty).to(tl.float32)
    gate_sigmoid = 1.0 / (1.0 + tl.exp(-gate_bf))

    row_idx = rows_m * HV + pid_h
    offsets = row_idx[:, None] * n_cols + cols[None, :]
    grad_out = tl.load(grad_out_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    weight = tl.load(weight_ptr + cols, mask=mask_c, other=0.0).to(tl.float32)[None, :]
    rstd = tl.load(rstd_ptr + row_idx, mask=mask_m, other=0.0).to(tl.float32)[:, None]

    # Exact algebraic liveness reduction (keeps <=3 [BLOCK_M, BLOCK_COLS] FP32 tiles live -> 0 spills):
    #   x_norm = x * rstd, go_sig = grad_out * gate_sigmoid
    #   grad_x = rstd * (go_sig * w - x_norm * sum(go_sig * w * x_norm) / n_cols)
    #   grad_gate = (go_sig * x_norm) * w * (1 - gate_sigmoid), pw = sum(go_sig * x_norm)
    x_norm = x * rstd
    go_sig = grad_out * gate_sigmoid
    grad_norm = go_sig * weight
    dot = tl.sum(grad_norm * x_norm, axis=1)[:, None] / n_cols
    grad_x = rstd * (grad_norm - x_norm * dot)
    tl.store(grad_x_ptr + offsets, grad_x.to(grad_x_ptr.dtype.element_ty), mask=mask)

    go_xn_sig = go_sig * x_norm
    pw_acc = tl.sum(go_xn_sig, axis=0)
    grad_gate = go_xn_sig * weight * (1.0 - gate_sigmoid)
    tl.store(grad_gate_ptr + offsets, grad_gate.to(grad_gate_ptr.dtype.element_ty), mask=mask)
    pid_p = pid_m * HV + pid_h
    tl.store(partial_weight_ptr + pid_p * n_cols + cols, pw_acc, mask=mask_c)


def headwise_rmsnorm_gated_lowrank_bwd_direct(
    grad_out: torch.Tensor,
    x: torch.Tensor,
    g0_2d: torch.Tensor,
    gw: torch.Tensor,
    gb: torch.Tensor | None,
    weight: torch.Tensor,
    rstd: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run fused low-rank gate recompute + HeadwiseRMSNormGated backward without materializing gate_4d."""
    B, T, HV, V = x.shape
    M = B * T
    R = int(g0_2d.shape[-1])
    block_cols = _next_power_of_2(V)
    if (
        x.dtype != torch.bfloat16
        or R < 16
        or (R % 16) != 0
        or block_cols < 16
        or not x.is_cuda
    ):
        gate_full = torch.nn.functional.linear(
            g0_2d.to(x.dtype),
            gw.to(x.dtype),
            None if gb is None else gb.to(x.dtype),
        ).view(B, T, HV, V)
        return headwise_rmsnorm_gated_bwd_direct(grad_out, x, gate_full, weight, rstd)

    grad_out = grad_out.contiguous()
    x = x.contiguous()
    if g0_2d.stride(-1) != 1:
        g0_2d = g0_2d.contiguous()
    if g0_2d.dtype != x.dtype:
        g0_2d = g0_2d.to(x.dtype)
    gw_c = gw if (gw.dtype == x.dtype and gw.stride(-1) == 1) else gw.to(x.dtype).contiguous()
    gb_c = None if gb is None else (gb if (gb.dtype == x.dtype and gb.is_contiguous()) else gb.to(x.dtype).contiguous())
    weight = weight.contiguous()

    grad_x = torch.empty_like(x)
    grad_gate = torch.empty_like(x)
    grad_weight = torch.zeros_like(weight, dtype=torch.float32)

    # BLOCK_M=32, BK=32, num_warps=4, num_stages=2 keeps SMEM ~20 KiB (<=32 KiB 3-CTA safe)
    # and eliminates the 255-reg / 90-spill cliff observed with BLOCK_M=64, BK=64, S=3 on SM89/SM120.
    bm = 32 if M >= 32 else 16
    bk = 32 if R >= 32 else 16
    num_m = triton.cdiv(M, bm)
    n_partials = num_m * HV
    partial_weight = torch.empty((n_partials, V), device=x.device, dtype=torch.float32)

    _headwise_rmsnorm_gate_lowrank_bwd_hierarchical_kernel[(num_m, HV)](
        grad_out,
        x,
        g0_2d,
        gw_c,
        weight if gb_c is None else gb_c,
        weight,
        rstd,
        grad_x,
        grad_gate,
        partial_weight,
        M,
        R,
        int(g0_2d.stride(0)),
        int(gw_c.stride(0)),
        HV=HV,
        n_cols=V,
        BLOCK_M=bm,
        BLOCK_COLS=block_cols,
        BK=bk,
        HAS_BIAS=(gb_c is not None),
        EVEN_R=(R % bk == 0),
        num_warps=4,
        num_stages=2,
    )
    reduce_rows = 256
    reduce_cols = 32
    reduce_grid = (
        triton.cdiv(n_partials, reduce_rows),
        triton.cdiv(V, reduce_cols),
    )
    _headwise_rmsnorm_gate_partial_weight_reduce_kernel[reduce_grid](
        partial_weight,
        grad_weight,
        n_partials,
        V,
        BLOCK_ROWS=reduce_rows,
        BLOCK_COLS=reduce_cols,
        num_warps=8,
    )
    return grad_x, grad_gate, grad_weight.to(dtype=weight.dtype)


def headwise_rmsnorm_gated_lowrank_bwd_5in1(
    grad_out: torch.Tensor,
    x: torch.Tensor,
    g0_2d: torch.Tensor,
    gw: torch.Tensor,
    gb: torch.Tensor | None,
    weight: torch.Tensor,
    rstd: torch.Tensor,
    *,
    dg0_out: torch.Tensor | None = None,
    out_gate_dtype: torch.dtype | None = None,
    g_param: Any = None,
    gb_param: Any = None,
    gw_dtype: torch.dtype | None = None,
    gb_dtype: torch.dtype | None = None,
    need_dg0: bool = True,
    need_nw: bool = True,
    need_dgw: bool = True,
    need_dgb: bool = False,
) -> tuple[
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    """Fail-closed M2 5-in-1 lowrank RMSNormGated backward returning ``(do_core, dg0, d_nw, d_gw, d_gb)``."""
    from speed.fp8.compressed_mlp import (
        bf16_bias_wgrad_inplace_or_return,
        can_accum_wgrad_inplace,
    )
    from speed.gdn2.cuda_kernels import (
        can_use_cuda_rmsnorm_gate_lowrank_bwd,
        parse_gdn2_cuda_env,
        record_gdn2_cuda_fallback,
        record_gdn2_cuda_hit,
        run_cuda_rmsnorm_gate_lowrank_bwd,
    )
    from .frontend_fusion import lowrank_dgrad_single, lowrank_wgrad_single

    run_dtype = x.dtype
    eff_gw_dtype = gw.dtype if gw_dtype is None else gw_dtype
    eff_gb_dtype = (None if gb is None else gb.dtype) if gb_dtype is None else gb_dtype

    dg_w_buf: torch.Tensor | None = None
    dg_w_alloc = False
    accum_w = False
    if need_dgw and g_param is not None and can_accum_wgrad_inplace(g_param, eff_gw_dtype):
        existing_w = g_param.grad
        if existing_w is None:
            dg_w_buf = torch.empty_like(g_param)
            dg_w_alloc = True
            accum_w = False
        elif (
            existing_w.dtype == eff_gw_dtype
            and existing_w.device == g_param.device
            and existing_w.shape == g_param.shape
            and existing_w.is_contiguous()
        ):
            dg_w_buf = existing_w
            accum_w = True

    dg_b_buf: torch.Tensor | None = None
    dg_b_alloc = False
    accum_b = False
    if need_dgb and gb is not None and gb_param is not None and eff_gb_dtype is not None and can_accum_wgrad_inplace(gb_param, eff_gb_dtype):
        existing_b = gb_param.grad
        if existing_b is None:
            dg_b_buf = torch.empty_like(gb_param)
            dg_b_alloc = True
            accum_b = False
        elif (
            existing_b.dtype == eff_gb_dtype
            and existing_b.device == gb_param.device
            and existing_b.shape == gb_param.shape
            and existing_b.is_contiguous()
        ):
            dg_b_buf = existing_b
            accum_b = True

    ok, reason = can_use_cuda_rmsnorm_gate_lowrank_bwd(
        do_tensor=grad_out,
        o_pre=x,
        g0=g0_2d,
        gw=gw,
        gb=gb,
        norm_weight=weight,
        rstd=rstd,
        dg0_out=dg0_out,
        dg_w_out=dg_w_buf,
        dg_b_out=dg_b_buf,
        need_dg0=need_dg0,
        need_nw=need_nw,
        need_dgw=need_dgw,
        need_dgb=need_dgb,
        accum_wgrad_inplace=accum_w,
        accum_bgrad_inplace=accum_b,
    )
    if ok:
        try:
            with torch.cuda.device(x.device):
                do_core, dg0_res, d_nw_res, dg_w_res, dg_b_res = run_cuda_rmsnorm_gate_lowrank_bwd(
                    do_tensor=grad_out,
                    o_pre=x,
                    g0=g0_2d,
                    gw=gw,
                    gb=gb,
                    norm_weight=weight,
                    rstd=rstd,
                    dg0_out=dg0_out,
                    dg_w_out=dg_w_buf,
                    dg_b_out=dg_b_buf,
                    need_dg0=need_dg0,
                    need_nw=need_nw,
                    need_dgw=need_dgw,
                    need_dgb=need_dgb,
                    accum_wgrad_inplace=accum_w,
                    accum_bgrad_inplace=accum_b,
                )
            if need_dgw and dg_w_buf is not None:
                if dg_w_alloc:
                    g_param.grad = dg_w_buf
                dg_w_res = None
            elif need_dgw and dg_w_res is not None and dg_w_res.dtype != eff_gw_dtype:
                dg_w_res = dg_w_res.to(eff_gw_dtype)

            if need_dgb and dg_b_buf is not None:
                if dg_b_alloc:
                    gb_param.grad = dg_b_buf
                dg_b_res = None
            elif need_dgb and dg_b_res is not None and eff_gb_dtype is not None and dg_b_res.dtype != eff_gb_dtype:
                dg_b_res = dg_b_res.to(eff_gb_dtype)

            if need_dg0 and dg0_out is None and dg0_res is not None and out_gate_dtype is not None and dg0_res.dtype != out_gate_dtype:
                dg0_res = dg0_res.to(out_gate_dtype)

            record_gdn2_cuda_hit("rmsnorm_gate_bwd")
            return do_core, dg0_res, d_nw_res, dg_w_res, dg_b_res
        except Exception as exc:
            if parse_gdn2_cuda_env().rmsnorm_gate_bwd_require:
                raise
            record_gdn2_cuda_fallback("rmsnorm_gate_bwd", f"cuda_exec_failed:{type(exc).__name__}")
    elif not reason.startswith("disabled_by_env"):
        record_gdn2_cuda_fallback("rmsnorm_gate_bwd", reason)

    B_s, T_s, HV_s, V_s = x.shape
    do_core, d_out_gate_full, d_out_norm_w = headwise_rmsnorm_gated_lowrank_bwd_direct(
        grad_out, x, g0_2d, gw, gb, weight, rstd
    )
    dg_out_2d = (
        d_out_gate_full if d_out_gate_full.dtype == run_dtype else d_out_gate_full.to(run_dtype)
    ).reshape(-1, HV_s * V_s)
    if dg_out_2d.stride(-1) != 1:
        dg_out_2d = dg_out_2d.contiguous()
    del d_out_gate_full

    if need_dg0:
        if dg0_out is not None:
            lowrank_dgrad_single(dg_out_2d, gw, out=dg0_out)
            dg0_res = dg0_out
        else:
            dg0_res = lowrank_dgrad_single(dg_out_2d, gw)
            if out_gate_dtype is not None and dg0_res.dtype != out_gate_dtype:
                dg0_res = dg0_res.to(out_gate_dtype)
    else:
        dg0_res = None

    if need_dgw:
        dg_w_res, dg_b_res = lowrank_wgrad_single(
            dg_out_2d,
            g0_2d,
            g_param,
            out_dtype=eff_gw_dtype,
            need_bias=need_dgb,
            bias_param=gb_param,
            bias_out_dtype=eff_gb_dtype,
        )
    else:
        dg_w_res = None
        dg_b_res = (
            bf16_bias_wgrad_inplace_or_return(dg_out_2d, gb_param, out_dtype=eff_gb_dtype)
            if need_dgb
            else None
        )
    return do_core, dg0_res, (d_out_norm_w if need_nw else None), dg_w_res, dg_b_res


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
