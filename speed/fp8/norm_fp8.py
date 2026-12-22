"""Fused Triton RMSNorm -> BF16/E4M3 FP8 forward & backward primitives (shared by GDN-2 & MLA)."""

from __future__ import annotations

from typing import Any

import torch

from speed.common_wgrad import (
    TRITON_AVAILABLE,
    _WAVE19_DEFRAG_STATS,
    _WAVE23_FP8_STATS,
    _compressed_mlp_add_rmsnorm_bwd_kernel,
    _e4m3_transpose_2d_kernel,
    rmsnorm_dw_inplace_or_return,
    tl,
    triton,
)

from .runtime import USE_TE
from .scale_inv_cache import get_cached_fp8_scale_inv
from .te_compat import (
    TE_HELPERS_OK as _COMPRESSED_MLP_HELPERS_OK,
    _wrap_fp8_storage,
)


if TRITON_AVAILABLE:

    @triton.jit
    def _gdn2_rmsnorm_bf16_fp8_nograd_kernel(
        x_ptr,
        ln_w_ptr,
        scale_ptr,
        amax_i32_ptr,
        y_bf16_ptr,
        y_e4m3_ptr,
        n_cols: tl.constexpr,
        eps: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Single-pass no_grad RMSNorm -> (BF16, rowwise E4M3) with delayed-scaling amax update."""
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_C)
        mask = offs < n_cols
        base = row * n_cols

        xf = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(ln_w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.rsqrt(tl.sum(xf * xf, axis=0) / n_cols + eps)

        y_bf16 = (xf * rstd * w).to(y_bf16_ptr.dtype.element_ty)
        tl.store(y_bf16_ptr + base + offs, y_bf16, mask=mask)
        y_b = y_bf16.to(tl.float32)

        row_amax = tl.max(tl.where(mask, tl.abs(y_b), 0.0), axis=0)
        amax_i32 = row_amax.to(tl.int32, bitcast=True)
        if amax_i32 > tl.load(amax_i32_ptr, cache_modifier=".cg"):
            tl.atomic_max(amax_i32_ptr, amax_i32)

        scale = tl.load(scale_ptr).to(tl.float32)
        yq = tl.clamp(y_b * scale, -448.0, 448.0).to(y_e4m3_ptr.dtype.element_ty)
        tl.store(y_e4m3_ptr + base + offs, yq, mask=mask)

    @triton.jit
    def _gdn2_frontend_rmsnorm_fp8_fwd_kernel(
        x_ptr,
        ln_w_ptr,
        scale_ptr,
        amax_i32_ptr,
        y_bf16_ptr,
        y_e4m3_ptr,
        rstd_ptr,
        n_rows,
        n_cols: tl.constexpr,
        eps: tl.constexpr,
        GROUP_M: tl.constexpr,
        BLOCK_C: tl.constexpr,
        SAVE_BF16: tl.constexpr,
        SAVE_RSTD: tl.constexpr,
    ):
        """Grouped single-pass RMSNorm -> optional BF16 + optional rstd + Delayed-FP8 E4M3 rowwise."""
        pid = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_C)
        mask = offs < n_cols
        w = tl.load(ln_w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        scale = tl.load(scale_ptr).to(tl.float32)
        cta_amax = 0.0

        row_begin = pid * GROUP_M
        for r in range(0, GROUP_M):
            row = row_begin + r
            if row < n_rows:
                base = row * n_cols
                xf = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
                rstd = 1.0 / tl.sqrt(tl.sum(xf * xf, axis=0) / n_cols + eps)
                if SAVE_RSTD:
                    tl.store(rstd_ptr + row, rstd)

                y_bf16 = (xf * rstd * w).to(y_bf16_ptr.dtype.element_ty)
                if SAVE_BF16:
                    tl.store(y_bf16_ptr + base + offs, y_bf16, mask=mask)
                y_b = y_bf16.to(tl.float32)

                row_amax = tl.max(tl.where(mask, tl.abs(y_b), 0.0), axis=0)
                cta_amax = tl.maximum(cta_amax, row_amax)

                yq_u32 = tl.inline_asm_elementwise(
                    asm="{ .reg .b16 tmp; cvt.rn.satfinite.e4m3x2.f32 tmp, $1, $1; cvt.u32.u16 $0, tmp; }",
                    constraints="=r,f",
                    args=[y_b * scale],
                    dtype=tl.int32,
                    is_pure=True,
                    pack=1,
                )
                tl.store(y_e4m3_ptr + base + offs, yq_u32.to(tl.uint8), mask=mask)

        amax_i32 = cta_amax.to(tl.int32, bitcast=True)
        if amax_i32 > tl.load(amax_i32_ptr, cache_modifier=".cg"):
            tl.atomic_max(amax_i32_ptr, amax_i32)

    @triton.jit(do_not_specialize=["n_rows", "x_row_stride"])
    def _strided_rmsnorm_fp8_fwd_kernel(
        x_ptr,
        ln_w_ptr,
        scale_ptr,
        amax_i32_ptr,
        y_bf16_ptr,
        y_e4m3_ptr,
        rstd_ptr,
        n_rows,
        x_row_stride,
        n_cols: tl.constexpr,
        eps: tl.constexpr,
        GROUP_M: tl.constexpr,
        BLOCK_C: tl.constexpr,
        SAVE_BF16: tl.constexpr,
        SAVE_RSTD: tl.constexpr,
    ):
        """Zero-copy strided-input RMSNorm -> optional BF16 + optional rstd + Delayed-FP8 E4M3."""
        pid = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_C)
        mask = offs < n_cols
        w = tl.load(ln_w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        scale = tl.load(scale_ptr).to(tl.float32)
        cta_amax = 0.0

        row_begin = pid * GROUP_M
        for r in range(0, GROUP_M):
            row = row_begin + r
            if row < n_rows:
                x_base = row * x_row_stride
                out_base = row * n_cols
                xf = tl.load(x_ptr + x_base + offs, mask=mask, other=0.0).to(tl.float32)
                rstd = 1.0 / tl.sqrt(tl.sum(xf * xf, axis=0) / n_cols + eps)
                if SAVE_RSTD:
                    tl.store(rstd_ptr + row, rstd)

                y_bf16 = (xf * rstd * w).to(y_bf16_ptr.dtype.element_ty)
                if SAVE_BF16:
                    tl.store(y_bf16_ptr + out_base + offs, y_bf16, mask=mask)
                y_b = y_bf16.to(tl.float32)

                row_amax = tl.max(tl.where(mask, tl.abs(y_b), 0.0), axis=0)
                cta_amax = tl.maximum(cta_amax, row_amax)

                yq_u32 = tl.inline_asm_elementwise(
                    asm="{ .reg .b16 tmp; cvt.rn.satfinite.e4m3x2.f32 tmp, $1, $1; cvt.u32.u16 $0, tmp; }",
                    constraints="=r,f",
                    args=[y_b * scale],
                    dtype=tl.int32,
                    is_pure=True,
                    pack=1,
                )
                tl.store(y_e4m3_ptr + out_base + offs, yq_u32.to(tl.uint8), mask=mask)

        amax_i32 = cta_amax.to(tl.int32, bitcast=True)
        if amax_i32 > tl.load(amax_i32_ptr, cache_modifier=".cg"):
            tl.atomic_max(amax_i32_ptr, amax_i32)

    @triton.jit(do_not_specialize=["n_rows", "x_row_stride"])
    def _strided_rmsnorm_bwd_kernel(
        dx_norm_ptr,
        x_ptr,
        ln_w_ptr,
        rstd_ptr,
        dx_out_ptr,
        dw_part_ptr,
        n_rows,
        x_row_stride,
        n_cols: tl.constexpr,
        GROUP_M: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Zero-copy strided-input RMSNorm backward -> contiguous dx_out and partial dw_part."""
        pid = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_C)
        mask = offs < n_cols
        w = tl.load(ln_w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        dw_acc = tl.zeros((BLOCK_C,), dtype=tl.float32)

        row_begin = pid * GROUP_M
        for r in range(0, GROUP_M):
            row = row_begin + r
            if row < n_rows:
                x_base = row * x_row_stride
                out_base = row * n_cols
                x = tl.load(x_ptr + x_base + offs, mask=mask, other=0.0).to(tl.float32)
                g = tl.load(dx_norm_ptr + out_base + offs, mask=mask, other=0.0).to(tl.float32)
                rstd = tl.load(rstd_ptr + row).to(tl.float32)

                gw = g * w
                c_dot = tl.sum(gw * x, axis=0) * (rstd * rstd / n_cols)
                dx = rstd * (gw - x * c_dot)
                tl.store(dx_out_ptr + out_base + offs, dx.to(dx_out_ptr.dtype.element_ty), mask=mask)
                dw_acc += g * (x * rstd)

        tl.store(dw_part_ptr + pid * n_cols + offs, dw_acc, mask=mask)


def gdn2_frontend_rmsnorm_fp8_fwd(
    x2d: torch.Tensor,
    ln_w: torch.Tensor,
    eps: float,
    in_inp_q: Any,
    *,
    need_bf16: bool = True,
    need_rstd: bool = True,
    need_colwise: bool = False,
) -> tuple[torch.Tensor | None, Any, torch.Tensor | None]:
    """Single-pass GDN-2 frontend RMSNorm -> (y_bf16, TE Float8TensorStorage, rstd).

    Reads ``x2d`` once to compute ``rstd``, optional BF16 ``y_bf16``, delayed-scaling
    ``in_inp_q.amax`` update, and coalesced rowwise E4M3 ``y_e4m3``. When
    ``need_colwise=True``, produces the columnwise E4M3 transpose via the coalesced
    2D 1-byte Triton kernel ``_e4m3_transpose_2d_kernel`` (half the read traffic of
    BF16 ``cast_transpose`` and immune to TE 2.10's ``fp8_transpose`` GIL bug);
    when ``need_colwise=False``, performs zero transpose pass.
    """
    if not (USE_TE and _COMPRESSED_MLP_HELPERS_OK and TRITON_AVAILABLE):
        raise RuntimeError("gdn2_frontend_rmsnorm_fp8_fwd requires TE and Triton")
    if x2d.ndim == 2 and int(x2d.stride(1)) == 1:
        x_c = x2d
    else:
        x_c = x2d.contiguous()
    w_c = ln_w.contiguous()
    M, C = int(x_c.shape[0]), int(x_c.shape[1])
    x_row_stride = int(x_c.stride(0))
    block_c = max(128, 1 << (C - 1).bit_length())
    group_m = (16 if C <= 512 else 8) if M >= 128 else 1
    norm_warps = 8 if block_c >= 2048 else 4

    y_bf16 = (
        torch.empty((M, C), device=x_c.device, dtype=x_c.dtype)
        if need_bf16
        else torch.empty((1,), device=x_c.device, dtype=x_c.dtype)
    )
    rstd = (
        torch.empty((M,), device=x_c.device, dtype=torch.float32)
        if need_rstd
        else torch.empty((1,), device=x_c.device, dtype=torch.float32)
    )
    y_e4m3 = torch.empty((M, C), device=x_c.device, dtype=torch.float8_e4m3fn)
    scale_inv = get_cached_fp8_scale_inv(in_inp_q.scale, phase="fwd")

    if x_row_stride == C:
        _gdn2_frontend_rmsnorm_fp8_fwd_kernel[(triton.cdiv(M, group_m),)](
            x_c,
            w_c,
            in_inp_q.scale,
            in_inp_q.amax.view(torch.int32),
            y_bf16,
            y_e4m3.view(torch.uint8),
            rstd,
            M,
            n_cols=C,
            eps=float(eps),
            GROUP_M=group_m,
            BLOCK_C=block_c,
            SAVE_BF16=bool(need_bf16),
            SAVE_RSTD=bool(need_rstd),
            num_warps=norm_warps,
        )
    else:
        _strided_rmsnorm_fp8_fwd_kernel[(triton.cdiv(M, group_m),)](
            x_c,
            w_c,
            in_inp_q.scale,
            in_inp_q.amax.view(torch.int32),
            y_bf16,
            y_e4m3.view(torch.uint8),
            rstd,
            M,
            x_row_stride,
            n_cols=C,
            eps=float(eps),
            GROUP_M=group_m,
            BLOCK_C=block_c,
            SAVE_BF16=bool(need_bf16),
            SAVE_RSTD=bool(need_rstd),
            num_warps=norm_warps,
        )
    y_e4m3_col: torch.Tensor | None = None
    if need_colwise:
        y_e4m3_col = torch.empty((C, M), device=x_c.device, dtype=torch.float8_e4m3fn)
        _e4m3_transpose_2d_kernel[(triton.cdiv(M, 64), triton.cdiv(C, 64))](
            y_e4m3.view(torch.uint8),
            y_e4m3_col.view(torch.uint8),
            M,
            N=C,
            BM=64,
            BN=64,
            num_warps=4,
            num_stages=1,
        )
        _WAVE23_FP8_STATS["gdn2_frontend_fused_norm_fwd_colwise_hits"] += 1
    y_fp8 = _wrap_fp8_storage(y_e4m3, y_e4m3_col, in_inp_q, scale_inv, in_inp_q.dtype)
    _WAVE23_FP8_STATS["gdn2_frontend_fused_norm_fwd_hits"] += 1
    return (y_bf16 if need_bf16 else None), y_fp8, (rstd if need_rstd else None)


def gdn2_frontend_rmsnorm_bwd(
    dx_norm_2d: torch.Tensor,
    inp_2d: torch.Tensor,
    ln_w_cast: torch.Tensor,
    rstd: torch.Tensor,
    *,
    ln_weight_param: Any,
    ln_w_dtype: torch.dtype | None,
    requires_dgrad: bool,
    requires_ln_wgrad: bool,
    dx_residual: torch.Tensor | None = None,
    record_stats: bool = True,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Spill-free Triton RMSNorm backward with in-place ``ln_weight.grad`` accumulation.

    ``dx_residual`` (same ``[M, C]`` shape) is the block residual-stream gradient delivered by
    the residual pass-through (speed.model.residual_passthrough); it is added inside the kernel
    (``HAS_DX_SUM``) so the autograd fan-out ``CUDAFunctor_add`` pass disappears.
    """
    if not TRITON_AVAILABLE:
        raise RuntimeError("gdn2_frontend_rmsnorm_bwd requires Triton")
    dy_c = dx_norm_2d.contiguous()
    if inp_2d.ndim == 2 and int(inp_2d.stride(1)) == 1:
        x_c = inp_2d
    else:
        x_c = inp_2d.contiguous()
    has_res = dx_residual is not None
    if has_res:
        if not requires_dgrad:
            raise RuntimeError("gdn2_frontend_rmsnorm_bwd: dx_residual given but requires_dgrad=False")
        if tuple(dx_residual.shape) != tuple(x_c.shape):
            raise RuntimeError(
                f"gdn2_frontend_rmsnorm_bwd: dx_residual shape {tuple(dx_residual.shape)} != {tuple(x_c.shape)}"
            )
        res_c = dx_residual.contiguous()
    else:
        res_c = dy_c
    w_c = ln_w_cast.contiguous()
    rstd_c = rstd.contiguous()
    M, C = int(x_c.shape[0]), int(x_c.shape[1])
    x_row_stride = int(x_c.stride(0))
    group_m = 64 if (C <= 512 and x_row_stride != C and not has_res) else 32
    n_prog = triton.cdiv(M, group_m)
    block_c = max(128, 1 << (C - 1).bit_length())
    norm_warps = 8 if block_c >= 2048 else 4

    dx_2d = torch.empty((M, C), device=x_c.device, dtype=x_c.dtype)
    dw_part = torch.empty((n_prog, C), device=x_c.device, dtype=torch.float32)
    if x_row_stride == C or has_res:
        if x_row_stride != C:
            x_c = x_c.contiguous()
        _compressed_mlp_add_rmsnorm_bwd_kernel[(n_prog,)](
            res_c,
            dy_c,
            x_c,
            w_c,
            rstd_c,
            dx_2d,
            dw_part,
            M,
            n_cols=C,
            GROUP_M=group_m,
            BLOCK_C=block_c,
            HAS_DX_SUM=has_res,
            num_warps=norm_warps,
        )
    else:
        _strided_rmsnorm_bwd_kernel[(n_prog,)](
            dy_c,
            x_c,
            w_c,
            rstd_c,
            dx_2d,
            dw_part,
            M,
            x_row_stride,
            n_cols=C,
            GROUP_M=group_m,
            BLOCK_C=block_c,
            num_warps=norm_warps,
        )
    if record_stats:
        _WAVE23_FP8_STATS["gdn2_frontend_fused_norm_bwd_hits"] += 1
        if has_res:
            _WAVE23_FP8_STATS["gdn2_frontend_fused_norm_bwd_residual_hits"] += 1
    d_ln_w = None
    if requires_ln_wgrad and ln_w_dtype is not None:
        d_ln_w = rmsnorm_dw_inplace_or_return(
            dw_part,
            ln_weight_param,
            out_dtype=ln_w_dtype,
        )
        if d_ln_w is None and record_stats:
            _WAVE23_FP8_STATS["gdn2_frontend_fused_norm_bwd_dw_inplace_hits"] += 1
    return (dx_2d if requires_dgrad else None), d_ln_w


def gdn2_rmsnorm_bf16_fp8_nograd_fwd(
    x2d: torch.Tensor,
    ln_w: torch.Tensor,
    eps: float,
    in_inp_q: Any,
) -> tuple[torch.Tensor, Any]:
    """Single-pass no_grad RMSNorm returning (y_bf16, rowwise TE Float8TensorStorage)."""
    if not (USE_TE and _COMPRESSED_MLP_HELPERS_OK and TRITON_AVAILABLE):
        raise RuntimeError("gdn2_rmsnorm_bf16_fp8_nograd_fwd requires TE and Triton")
    x_c = x2d.contiguous()
    w_c = ln_w.contiguous()
    M, C = int(x_c.shape[0]), int(x_c.shape[1])
    block_c = max(128, 1 << (C - 1).bit_length())
    norm_warps = 4 if block_c <= 2048 else 8

    y_bf16 = torch.empty((M, C), device=x_c.device, dtype=x_c.dtype)
    y_e4m3 = torch.empty((M, C), device=x_c.device, dtype=torch.float8_e4m3fn)
    scale_inv = get_cached_fp8_scale_inv(in_inp_q.scale, phase="fwd")

    _gdn2_rmsnorm_bf16_fp8_nograd_kernel[(M,)](
        x_c,
        w_c,
        in_inp_q.scale,
        in_inp_q.amax.view(torch.int32),
        y_bf16,
        y_e4m3,
        n_cols=C,
        eps=float(eps),
        BLOCK_C=block_c,
        num_warps=norm_warps,
    )
    y_fp8 = _wrap_fp8_storage(y_e4m3, None, in_inp_q, scale_inv, in_inp_q.dtype)
    _WAVE19_DEFRAG_STATS["gdn2_nograd_rmsnorm_fp8_hits"] += 1
    return y_bf16, y_fp8




