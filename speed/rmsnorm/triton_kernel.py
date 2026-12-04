from __future__ import annotations

from typing import Any

import torch

from speed.common import next_power_of_2 as _next_power_of_2

_dynamo_disable = getattr(getattr(torch, "_dynamo", None), "disable", lambda fn: fn)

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
                f"Fused RMSNorm Triton kernel {self._name!r} requires triton: "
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


MAX_FUSED_RMSNORM_COLS: int = 4096
_RMSNORM_BWD_GROUP_M: int = 64

_RMSNORM_FUSION_STATS: dict[str, int] = {
    "rmsnorm_fwd_hits": 0,
    "rmsnorm_bwd_hits": 0,
    "add_rmsnorm_fwd_hits": 0,
    "add_rmsnorm_bwd_hits": 0,
}


def get_rmsnorm_fusion_stats(reset: bool = False) -> dict[str, int]:
    stats = dict(_RMSNORM_FUSION_STATS)
    if reset:
        for k in _RMSNORM_FUSION_STATS:
            _RMSNORM_FUSION_STATS[k] = 0
    return stats


def _rmsnorm_num_warps(block_size: int) -> int:
    if block_size <= 256:
        return 4
    if block_size <= 1024:
        return 4
    return 8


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
def _add_rmsnorm_fwd_kernel(
    res_ptr,
    delta_ptr,
    weight_ptr,
    x_sum_ptr,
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

    res = tl.load(res_ptr + row_start + offsets, mask=mask, other=0.0).to(tl.float32)
    delta = tl.load(delta_ptr + row_start + offsets, mask=mask, other=0.0).to(tl.float32)
    # Match eager `x_sum = (res + delta)` dtype rounding before normalizing so
    # forward and backward share the exact same saved `x_sum` tensor.
    x_sum = (res + delta).to(x_sum_ptr.dtype.element_ty)
    tl.store(x_sum_ptr + row_start + offsets, x_sum, mask=mask)

    x_f32 = x_sum.to(tl.float32)
    weight = tl.load(weight_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    variance = tl.sum(x_f32 * x_f32, axis=0) / n_cols
    rstd = tl.rsqrt(variance + eps)
    out = (x_f32 * rstd * weight).to(out_ptr.dtype.element_ty)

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
            grad_out = tl.load(
                grad_out_ptr + row_start + offsets, mask=mask, other=0.0
            ).to(tl.float32)
            x = tl.load(x_ptr + row_start + offsets, mask=mask, other=0.0).to(tl.float32)
            rstd = tl.load(rstd_ptr + row_idx).to(tl.float32)

            grad_norm = grad_out * weight
            dot = tl.sum(grad_norm * x, axis=0)
            rstd3 = rstd * rstd * rstd

            grad_x = rstd * grad_norm - x * rstd3 * dot / n_cols
            tl.store(grad_x_ptr + row_start + offsets, grad_x, mask=mask)
            dw_acc += grad_out * x * rstd

    tl.store(grad_weight_partial_ptr + pid * n_cols + offsets, dw_acc, mask=mask)


@triton.jit
def _add_rmsnorm_bwd_kernel(
    grad_x_sum_ptr,
    grad_out_ptr,
    x_sum_ptr,
    weight_ptr,
    rstd_ptr,
    grad_in_ptr,
    grad_weight_partial_ptr,
    n_rows,
    n_cols: tl.constexpr,
    GROUP_M: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    HAS_DX_SUM: tl.constexpr,
    HAS_DY_NORM: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_cols
    weight = (
        tl.load(weight_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        if HAS_DY_NORM
        else tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    )
    dw_acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)

    row_begin = pid * GROUP_M
    for r in range(0, GROUP_M):
        row_idx = row_begin + r
        if row_idx < n_rows:
            row_start = row_idx * n_cols
            grad_total = (
                tl.load(grad_x_sum_ptr + row_start + offsets, mask=mask, other=0.0).to(tl.float32)
                if HAS_DX_SUM
                else tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
            )
            if HAS_DY_NORM:
                grad_out = tl.load(
                    grad_out_ptr + row_start + offsets, mask=mask, other=0.0
                ).to(tl.float32)
                x = tl.load(x_sum_ptr + row_start + offsets, mask=mask, other=0.0).to(tl.float32)
                rstd = tl.load(rstd_ptr + row_idx).to(tl.float32)
                grad_norm = grad_out * weight
                dot = tl.sum(grad_norm * x, axis=0)
                rstd3 = rstd * rstd * rstd
                grad_total = grad_total + (rstd * grad_norm - x * rstd3 * dot / n_cols)
                dw_acc += grad_out * x * rstd
            tl.store(
                grad_in_ptr + row_start + offsets,
                grad_total.to(grad_in_ptr.dtype.element_ty),
                mask=mask,
            )

    if HAS_DY_NORM:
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
        nw = _rmsnorm_num_warps(block_size)
        _rmsnorm_fwd_kernel[(n_rows,)](
            x,
            weight,
            out,
            rstd,
            n_cols,
            float(eps),
            BLOCK_SIZE=block_size,
            num_warps=nw,
        )
        _RMSNORM_FUSION_STATS["rmsnorm_fwd_hits"] += 1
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
        n_programs = triton.cdiv(n_rows, _RMSNORM_BWD_GROUP_M)
        grad_weight_partial = torch.empty(
            (n_programs, ctx.n_cols), device=weight.device, dtype=torch.float32
        )
        nw = _rmsnorm_num_warps(ctx.block_size)
        _rmsnorm_bwd_kernel[(n_programs,)](
            grad_out,
            x,
            weight,
            rstd,
            grad_x,
            grad_weight_partial,
            n_rows,
            ctx.n_cols,
            GROUP_M=_RMSNORM_BWD_GROUP_M,
            BLOCK_SIZE=ctx.block_size,
            num_warps=nw,
        )
        _RMSNORM_FUSION_STATS["rmsnorm_bwd_hits"] += 1
        grad_weight = grad_weight_partial.sum(dim=0).to(dtype=weight.dtype)
        return grad_x, grad_weight, None, None


class FusedAddRMSNormFunc(torch.autograd.Function):
    """Fused residual add + RMSNorm: returns (x_sum = residual + delta, rmsnorm(x_sum))."""

    @staticmethod
    def forward(ctx, residual, delta, weight, eps, block_size):
        ctx.set_materialize_grads(False)
        residual = residual.contiguous()
        delta = delta.contiguous()
        weight = weight.contiguous()
        x_sum = torch.empty_like(residual)
        out = torch.empty_like(residual)
        n_cols = residual.size(-1)
        n_rows = residual.numel() // n_cols
        rstd = torch.empty(n_rows, device=residual.device, dtype=torch.float32)
        if n_rows > 0:
            nw = _rmsnorm_num_warps(block_size)
            _add_rmsnorm_fwd_kernel[(n_rows,)](
                residual,
                delta,
                weight,
                x_sum,
                out,
                rstd,
                n_cols,
                float(eps),
                BLOCK_SIZE=block_size,
                num_warps=nw,
            )
            _RMSNORM_FUSION_STATS["add_rmsnorm_fwd_hits"] += 1
        ctx.save_for_backward(x_sum, weight, rstd)
        ctx.n_cols = int(n_cols)
        ctx.block_size = int(block_size)
        ctx.delta_dtype = delta.dtype
        return x_sum, out

    @staticmethod
    def backward(ctx, grad_x_sum, grad_out):
        x_sum, weight, rstd = ctx.saved_tensors
        has_dx_sum = grad_x_sum is not None
        has_dy_norm = grad_out is not None
        if not (has_dx_sum or has_dy_norm):
            return None, None, None, None, None
        n_rows = x_sum.numel() // ctx.n_cols
        if n_rows == 0:
            grad_in = torch.empty_like(x_sum)
            grad_w = torch.zeros_like(weight) if has_dy_norm else None
            grad_delta = grad_in if grad_in.dtype == ctx.delta_dtype else grad_in.to(ctx.delta_dtype)
            return grad_in, grad_delta, grad_w, None, None

        grad_x_sum_c = grad_x_sum.contiguous() if has_dx_sum else x_sum
        grad_out_c = grad_out.contiguous() if has_dy_norm else x_sum
        grad_in = torch.empty_like(x_sum)
        n_programs = triton.cdiv(n_rows, _RMSNORM_BWD_GROUP_M)
        grad_weight_partial = (
            torch.empty((n_programs, ctx.n_cols), device=weight.device, dtype=torch.float32)
            if has_dy_norm
            else torch.empty(1, device=weight.device, dtype=torch.float32)
        )
        nw = _rmsnorm_num_warps(ctx.block_size)
        _add_rmsnorm_bwd_kernel[(n_programs,)](
            grad_x_sum_c,
            grad_out_c,
            x_sum,
            weight,
            rstd,
            grad_in,
            grad_weight_partial,
            n_rows,
            ctx.n_cols,
            GROUP_M=_RMSNORM_BWD_GROUP_M,
            BLOCK_SIZE=ctx.block_size,
            HAS_DX_SUM=has_dx_sum,
            HAS_DY_NORM=has_dy_norm,
            num_warps=nw,
        )
        _RMSNORM_FUSION_STATS["add_rmsnorm_bwd_hits"] += 1
        grad_weight = (
            grad_weight_partial.sum(dim=0).to(dtype=weight.dtype) if has_dy_norm else None
        )
        grad_delta = grad_in if grad_in.dtype == ctx.delta_dtype else grad_in.to(ctx.delta_dtype)
        return grad_in, grad_delta, grad_weight, None, None


@_dynamo_disable
def fused_rmsnorm(x, weight, eps):
    n_cols = int(x.size(-1))
    block_size = _next_power_of_2(n_cols)
    return FusedRMSNormFunc.apply(x, weight, float(eps), block_size)


def can_fuse_add_rmsnorm(
    residual: torch.Tensor, delta: torch.Tensor, weight: torch.Tensor
) -> bool:
    return (
        _HAS_TRITON
        and residual.is_cuda
        and delta.is_cuda
        and weight.is_cuda
        and residual.device == delta.device == weight.device
        and residual.shape == delta.shape
        and residual.size(-1) == weight.numel()
        and 0 < int(residual.size(-1)) <= MAX_FUSED_RMSNORM_COLS
        and residual.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and delta.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and weight.dtype in (torch.float16, torch.bfloat16, torch.float32)
    )


@_dynamo_disable
def fused_add_rmsnorm(residual, delta, weight, eps):
    n_cols = int(residual.size(-1))
    block_size = _next_power_of_2(n_cols)
    return FusedAddRMSNormFunc.apply(residual, delta, weight, float(eps), block_size)
