from __future__ import annotations

import torch
from torch.autograd.function import once_differentiable
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["T", "sb0", "sb1", "sw0", "sw1"])
def _bw_sigmoid_fwd_kernel(
    b_in, w_in, b_out, w_out,
    sb0, sb1, sw0, sw1,
    T,
    KD: tl.constexpr, VD: tl.constexpr,
    B_SCALE: tl.constexpr, BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col_start = tl.program_id(1).to(tl.int64) * BLOCK
    col = col_start + tl.arange(0, BLOCK).to(tl.int64)
    i_b, i_t = row // T, row % T

    if col_start < KD:
        is_b = col < KD
        b_col = tl.where(is_b, col, 0)
        bx = tl.load(b_in + i_b * sb0 + i_t * sb1 + b_col, mask=is_b, other=0.0).to(tl.float32)
        by = B_SCALE * tl.sigmoid(bx)
        tl.store(b_out + row * KD + b_col, by.to(b_out.dtype.element_ty), mask=is_b)

    if col_start + BLOCK > KD:
        is_w = (col >= KD) & (col < KD + VD)
        w_col = tl.where(is_w, col - KD, 0)
        wx = tl.load(w_in + i_b * sw0 + i_t * sw1 + w_col, mask=is_w, other=0.0).to(tl.float32)
        wy = tl.sigmoid(wx)
        tl.store(w_out + row * VD + w_col, wy.to(w_out.dtype.element_ty), mask=is_w)


@triton.jit
def _bw_sigmoid_bwd_kernel(
    b_out, w_out, db_out, dw_out, db_in, dw_in,
    KD: tl.constexpr, VD: tl.constexpr,
    INV_B_SCALE: tl.constexpr, BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col_start = tl.program_id(1).to(tl.int64) * BLOCK
    col = col_start + tl.arange(0, BLOCK).to(tl.int64)

    if col_start < KD:
        is_b = col < KD
        b_col = tl.where(is_b, col, 0)
        by = tl.load(b_out + row * KD + b_col, mask=is_b, other=0.0).to(tl.float32)
        dby = tl.load(db_out + row * KD + b_col, mask=is_b, other=0.0).to(tl.float32)
        dbx = dby * by * (1.0 - by * INV_B_SCALE)
        tl.store(db_in + row * KD + b_col, dbx.to(db_in.dtype.element_ty), mask=is_b)

    if col_start + BLOCK > KD:
        is_w = (col >= KD) & (col < KD + VD)
        w_col = tl.where(is_w, col - KD, 0)
        wy = tl.load(w_out + row * VD + w_col, mask=is_w, other=0.0).to(tl.float32)
        dwy = tl.load(dw_out + row * VD + w_col, mask=is_w, other=0.0).to(tl.float32)
        dwx = dwy * wy * (1.0 - wy)
        tl.store(dw_in + row * VD + w_col, dwx.to(dw_in.dtype.element_ty), mask=is_w)


class _FusedBWSigmoidFunc(torch.autograd.Function):
    @staticmethod
    def forward(ctx, b_logits, w_logits, b_scale, out_dtype):
        b_scale = float(b_scale)
        if b_scale < 0.0:
            raise ValueError(f"b_scale must be non-negative, got {b_scale}")
        if (
            b_logits.ndim != 3
            or w_logits.ndim != 3
            or b_logits.shape[:2] != w_logits.shape[:2]
            or b_logits.device != w_logits.device
        ):
            raise ValueError(
                f"Expected matching 3D (B, T, *) tensors on same device, got "
                f"{tuple(b_logits.shape)}@{b_logits.device} vs {tuple(w_logits.shape)}@{w_logits.device}"
            )
        B, T, kd = b_logits.shape
        vd = w_logits.shape[-1]
        if b_logits.stride(-1) != 1:
            b_logits = b_logits.contiguous()
        if w_logits.stride(-1) != 1:
            w_logits = w_logits.contiguous()

        b_out = torch.empty((B, T, kd), device=b_logits.device, dtype=out_dtype)
        w_out = torch.empty((B, T, vd), device=w_logits.device, dtype=out_dtype)
        if B * T > 0 and kd + vd > 0:
            block = 256
            grid = (B * T, triton.cdiv(kd + vd, block))
            with torch.cuda.device(b_logits.device):
                _bw_sigmoid_fwd_kernel[grid](
                    b_logits, w_logits, b_out, w_out,
                    b_logits.stride(0), b_logits.stride(1),
                    w_logits.stride(0), w_logits.stride(1),
                    T, KD=kd, VD=vd, B_SCALE=b_scale, BLOCK=block, num_warps=4,
                )
        ctx.save_for_backward(b_out, w_out)
        ctx.meta = (b_scale, b_logits.dtype, w_logits.dtype)
        return b_out, w_out

    @staticmethod
    @once_differentiable
    def backward(ctx, db_out, dw_out):
        b_out, w_out = ctx.saved_tensors
        b_scale, b_in_dtype, w_in_dtype = ctx.meta
        B, T, kd = b_out.shape
        vd = w_out.shape[-1]

        db_out = torch.zeros_like(b_out) if db_out is None else db_out.contiguous()
        dw_out = torch.zeros_like(w_out) if dw_out is None else dw_out.contiguous()
        db_in = torch.empty((B, T, kd), device=b_out.device, dtype=b_in_dtype)
        dw_in = torch.empty((B, T, vd), device=w_out.device, dtype=w_in_dtype)
        if B * T > 0 and kd + vd > 0:
            block = 256
            grid = (B * T, triton.cdiv(kd + vd, block))
            inv_b_scale = 0.0 if b_scale == 0.0 else 1.0 / b_scale
            with torch.cuda.device(b_out.device):
                _bw_sigmoid_bwd_kernel[grid](
                    b_out, w_out, db_out, dw_out, db_in, dw_in,
                    KD=kd, VD=vd, INV_B_SCALE=inv_b_scale, BLOCK=block, num_warps=4,
                )
        return db_in, dw_in, None, None


@torch._dynamo.disable
def fused_bw_sigmoid(
    b_logits: torch.Tensor,
    w_logits: torch.Tensor,
    *,
    b_scale: float = 1.0,
    out_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    b_scale = float(b_scale)
    if b_scale < 0.0:
        raise ValueError(f"b_scale must be non-negative, got {b_scale}")
    dtype = b_logits.dtype if out_dtype is None else out_dtype
    return _FusedBWSigmoidFunc.apply(b_logits, w_logits, b_scale, dtype)


def can_fuse_bw_sigmoid(b_logits: torch.Tensor, w_logits: torch.Tensor) -> bool:
    return (
        b_logits.is_cuda
        and b_logits.device == w_logits.device
        and b_logits.ndim == 3
        and w_logits.ndim == 3
        and b_logits.shape[:2] == w_logits.shape[:2]
        and b_logits.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and w_logits.dtype in (torch.float16, torch.bfloat16, torch.float32)
    )
