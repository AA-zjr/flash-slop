from __future__ import annotations

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
except Exception:
    triton = None
    tl = None

USE_TRITON_SILU = triton is not None
_BLOCK = 1024
_TRITON_DTYPES = (torch.bfloat16, torch.float16, torch.float32)

if USE_TRITON_SILU:

    @triton.jit
    def _silu_fwd_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
        offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        xf = x.to(tl.float32)
        y = xf * tl.sigmoid(xf)
        tl.store(out_ptr + offs, y.to(x.dtype), mask=mask)

    @triton.jit
    def _dsilu_bwd_kernel(go_ptr, x_ptr, dx_ptr, n_elements, BLOCK: tl.constexpr):
        offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        mask = offs < n_elements
        go = tl.load(go_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        xf = x.to(tl.float32)
        sig = tl.sigmoid(xf)
        dx = go * sig * (1.0 + xf * (1.0 - sig))
        tl.store(dx_ptr + offs, dx.to(x.dtype), mask=mask)

else:
    _silu_fwd_kernel = None
    _dsilu_bwd_kernel = None


def fused_silu(x: torch.Tensor) -> torch.Tensor:
    if not (
        USE_TRITON_SILU
        and x.is_cuda
        and x.dtype in _TRITON_DTYPES
        and not (torch.is_grad_enabled() and x.requires_grad)
    ):
        return F.silu(x)
    n = x.numel()
    if n == 0:
        return torch.empty_like(x)
    x_c = x.contiguous()
    out = torch.empty_like(x_c)
    with torch.cuda.device(x_c.device):
        _silu_fwd_kernel[(triton.cdiv(n, _BLOCK),)](x_c, out, n, BLOCK=_BLOCK, num_warps=4)
    return out


def fused_dsilu(grad_out: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    if not (
        USE_TRITON_SILU
        and x.is_cuda
        and grad_out.device == x.device
        and x.dtype in _TRITON_DTYPES
        and grad_out.dtype in _TRITON_DTYPES
        and not (torch.is_grad_enabled() and (x.requires_grad or grad_out.requires_grad))
    ):
        acc_dtype = (
            torch.float64 if (x.dtype == torch.float64 or grad_out.dtype == torch.float64) else torch.float32
        )
        xf = x.to(acc_dtype)
        sig = torch.sigmoid(xf)
        return (grad_out.to(acc_dtype) * sig * (1.0 + xf * (1.0 - sig))).to(x.dtype)
    if grad_out.shape != x.shape:
        grad_out = grad_out.expand_as(x)
    n = x.numel()
    if n == 0:
        return torch.empty_like(x)
    go_c = grad_out.contiguous()
    x_c = x.contiguous()
    dx = torch.empty_like(x_c)
    with torch.cuda.device(x_c.device):
        _dsilu_bwd_kernel[(triton.cdiv(n, _BLOCK),)](go_c, x_c, dx, n, BLOCK=_BLOCK, num_warps=4)
    return dx
