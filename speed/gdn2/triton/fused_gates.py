from __future__ import annotations

import torch
from torch.autograd.function import once_differentiable
import triton
import triton.language as tl


_FUSED_BW_SIGMOID_STATS: dict[str, int] = {"fwd_hits": 0, "bwd_hits": 0}


def get_fused_bw_sigmoid_stats(reset: bool = False) -> dict[str, int]:
    stats = dict(_FUSED_BW_SIGMOID_STATS)
    if reset:
        _FUSED_BW_SIGMOID_STATS["fwd_hits"] = 0
        _FUSED_BW_SIGMOID_STATS["bwd_hits"] = 0
    return stats


@triton.jit(do_not_specialize=["T", "N_ROWS", "sb0", "sb1", "sw0", "sw1"])
def _bw_sigmoid_fwd_kernel(
    b_in, w_in, b_out, w_out,
    sb0, sb1, sw0, sw1,
    T, N_ROWS,
    KD: tl.constexpr, VD: tl.constexpr,
    B_SCALE: tl.constexpr, BLOCK_T: tl.constexpr, BLOCK_D: tl.constexpr,
):
    row_start = tl.program_id(0).to(tl.int64) * BLOCK_T
    rows = row_start + tl.arange(0, BLOCK_T)
    m_r = rows < N_ROWS
    col_start = tl.program_id(1) * BLOCK_D
    cols = col_start + tl.arange(0, BLOCK_D)
    i_b, i_t = rows // T, rows % T

    if col_start < KD:
        is_b = cols < KD
        b_col = tl.where(is_b, cols, 0)
        mask_b = m_r[:, None] & is_b[None, :]
        bx = tl.load(
            b_in + (i_b * sb0 + i_t * sb1)[:, None] + b_col[None, :],
            mask=mask_b,
            other=0.0,
        ).to(tl.float32)
        by = B_SCALE * tl.sigmoid(bx)
        tl.store(b_out + rows[:, None] * KD + b_col[None, :], by.to(b_out.dtype.element_ty), mask=mask_b)

    if col_start + BLOCK_D > KD:
        is_w = (cols >= KD) & (cols < KD + VD)
        w_col = tl.where(is_w, cols - KD, 0)
        mask_w = m_r[:, None] & is_w[None, :]
        wx = tl.load(
            w_in + (i_b * sw0 + i_t * sw1)[:, None] + w_col[None, :],
            mask=mask_w,
            other=0.0,
        ).to(tl.float32)
        wy = tl.sigmoid(wx)
        tl.store(w_out + rows[:, None] * VD + w_col[None, :], wy.to(w_out.dtype.element_ty), mask=mask_w)


@triton.jit(do_not_specialize=["N_ROWS"])
def _bw_sigmoid_bwd_kernel(
    b_out, w_out, db_out, dw_out, db_in, dw_in,
    N_ROWS,
    KD: tl.constexpr, VD: tl.constexpr,
    INV_B_SCALE: tl.constexpr, BLOCK_T: tl.constexpr, BLOCK_D: tl.constexpr,
):
    row_start = tl.program_id(0).to(tl.int64) * BLOCK_T
    rows = row_start + tl.arange(0, BLOCK_T)
    m_r = rows < N_ROWS
    col_start = tl.program_id(1) * BLOCK_D
    cols = col_start + tl.arange(0, BLOCK_D)

    if col_start < KD:
        is_b = cols < KD
        b_col = tl.where(is_b, cols, 0)
        mask_b = m_r[:, None] & is_b[None, :]
        off_b = rows[:, None] * KD + b_col[None, :]
        by = tl.load(b_out + off_b, mask=mask_b, other=0.0).to(tl.float32)
        dby = tl.load(db_out + off_b, mask=mask_b, other=0.0).to(tl.float32)
        dbx = dby * by * (1.0 - by * INV_B_SCALE)
        tl.store(db_in + off_b, dbx.to(db_in.dtype.element_ty), mask=mask_b)

    if col_start + BLOCK_D > KD:
        is_w = (cols >= KD) & (cols < KD + VD)
        w_col = tl.where(is_w, cols - KD, 0)
        mask_w = m_r[:, None] & is_w[None, :]
        off_w = rows[:, None] * VD + w_col[None, :]
        wy = tl.load(w_out + off_w, mask=mask_w, other=0.0).to(tl.float32)
        dwy = tl.load(dw_out + off_w, mask=mask_w, other=0.0).to(tl.float32)
        dwx = dwy * wy * (1.0 - wy)
        tl.store(dw_in + off_w, dwx.to(dw_in.dtype.element_ty), mask=mask_w)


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
        n_rows = B * T
        if n_rows > 0 and kd + vd > 0:
            # 8x128 / 128 threads = 8 elems/thread (~32 regs, 0 spills, 100% SM120 occ)
            # instead of 32x256 (64 elems/thread -> 254 regs, 16.7% SM120 occ).
            block_t = 8
            block_d = 128
            grid = (triton.cdiv(n_rows, block_t), triton.cdiv(kd + vd, block_d))
            with torch.cuda.device(b_logits.device):
                _bw_sigmoid_fwd_kernel[grid](
                    b_logits, w_logits, b_out, w_out,
                    b_logits.stride(0), b_logits.stride(1),
                    w_logits.stride(0), w_logits.stride(1),
                    T, n_rows, KD=kd, VD=vd, B_SCALE=b_scale,
                    BLOCK_T=block_t, BLOCK_D=block_d, num_warps=4,
                )
            _FUSED_BW_SIGMOID_STATS["fwd_hits"] += 1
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
        n_rows = B * T
        if n_rows > 0 and kd + vd > 0:
            block_t = 8
            block_d = 128
            grid = (triton.cdiv(n_rows, block_t), triton.cdiv(kd + vd, block_d))
            inv_b_scale = 0.0 if b_scale == 0.0 else 1.0 / b_scale
            with torch.cuda.device(b_out.device):
                _bw_sigmoid_bwd_kernel[grid](
                    b_out, w_out, db_out, dw_out, db_in, dw_in,
                    n_rows, KD=kd, VD=vd, INV_B_SCALE=inv_b_scale,
                    BLOCK_T=block_t, BLOCK_D=block_d, num_warps=4,
                )
            _FUSED_BW_SIGMOID_STATS["bwd_hits"] += 1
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
