"""TE-free BF16 in-place wgrad accumulators, Triton 2D reducers, and Wave 19/20/23 telemetry."""

from __future__ import annotations

import os
from typing import Any

import torch
import torch.nn as nn

try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
    TRITON_IMPORT_ERROR: str | None = None
except Exception as _exc:  # pragma: no cover - CPU-only hosts without Triton
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    TRITON_AVAILABLE = False
    TRITON_IMPORT_ERROR = repr(_exc)


_WAVE19_DEFRAG_STATS: dict[str, int] = {
    "bf16_mm_wgrad_inplace_hits": 0,
    "bf16_bias_wgrad_inplace_hits": 0,
    "rmsnorm_dw_inplace_hits": 0,
    "gdn2_nograd_rmsnorm_fp8_hits": 0,
    "fgbw_bwd_concat_hits": 0,
    "fgbw_bwd_zerocopy_hits": 0,
    "lowrank_up_fused_hits": 0,
}


def get_wave19_defrag_stats(reset: bool = False) -> dict[str, int]:
    """Return Wave 19 defragmentation hit counters."""
    stats = dict(_WAVE19_DEFRAG_STATS)
    if reset:
        for k in list(_WAVE19_DEFRAG_STATS):
            _WAVE19_DEFRAG_STATS[k] = 0
    return stats


def record_wave19_hit(key: str, n: int = 1) -> None:
    """Increment a Wave 19 defragmentation counter (fail-closed on unknown key)."""
    if key not in _WAVE19_DEFRAG_STATS:
        raise KeyError(f"Unknown Wave 19 counter: {key!r}")
    _WAVE19_DEFRAG_STATS[key] += int(n)


_WAVE20_BW_STATS: dict[str, int] = {
    "bias_wgrad_aten_fast_hits": 0,
    "mlp_k1_grouped_hits": 0,
    "mlp_k2_grouped_hits": 0,
    "mlp_k3_coalesced64_hits": 0,
    "mlp_k4_w8_hits": 0,
    "conv_pack_qk2_fwd_hits": 0,
    "conv_pack_qk2_bwd_hits": 0,
    "gdn2_skip_ckpt_orig_colwise_hits": 0,
}


def get_wave20_bw_stats(reset: bool = False) -> dict[str, int]:
    """Return Wave 20 bandwidth & COPY_MEM optimization hit counters."""
    stats = dict(_WAVE20_BW_STATS)
    if reset:
        for k in list(_WAVE20_BW_STATS):
            _WAVE20_BW_STATS[k] = 0
    return stats


def record_wave20_hit(key: str, n: int = 1) -> None:
    """Increment a Wave 20 counter (fail-closed on unknown key)."""
    if key not in _WAVE20_BW_STATS:
        raise KeyError(f"Unknown Wave 20 counter: {key!r}")
    _WAVE20_BW_STATS[key] += int(n)


def _fp8_mlp_bw_v2_enabled() -> bool:
    val = os.environ.get("FP8_MLP_BW_V2", "1").strip()
    if val not in ("0", "1"):
        raise ValueError(f"Invalid FP8_MLP_BW_V2={val!r}; expected '0' or '1'")
    return val == "1"


_WAVE23_FP8_STATS: dict[str, Any] = {
    "gdn2_frontend_fused_norm_fwd_hits": 0,
    "gdn2_frontend_fused_norm_fwd_colwise_hits": 0,
    "gdn2_frontend_fused_norm_fwd_skip_col_hits": 0,
    "gdn2_frontend_fused_norm_fwd_fallback_hits": 0,
    "gdn2_frontend_fused_norm_bwd_hits": 0,
    "gdn2_frontend_fused_norm_bwd_residual_hits": 0,
    "gdn2_frontend_fused_norm_bwd_dw_inplace_hits": 0,
    "te_linear_inplace_fwd_hits": 0,
    "te_linear_inplace_skip_col_hits": 0,
    "te_linear_inplace_bwd_hits": 0,
    "te_linear_inplace_wgrad_hits": 0,
    "te_linear_inplace_fallback_hits": 0,
    "mlp_k3_grouped_hits": 0,
    "gdn2_o_proj_fp8_e4m3_hits": 0,
    "gdn2_o_proj_fp8_e4m3_fallback_hits": 0,
    "gdn2_dqkv_fp8_e5m2_hits": 0,
    "gdn2_dqkv_fp8_e5m2_fallback_hits": 0,
    "last_fallback_reason": None,
}


def get_wave23_fp8_stats(reset: bool = False) -> dict[str, Any]:
    """Return Wave 23 FP8 frontend norm, TEManagedLinear in-place wgrad, and K3 stats."""
    stats = dict(_WAVE23_FP8_STATS)
    if reset:
        for k in list(_WAVE23_FP8_STATS):
            _WAVE23_FP8_STATS[k] = None if k == "last_fallback_reason" else 0
    return stats


def record_wave23_hit(key: str, n: int = 1) -> None:
    """Increment a Wave 23 integer counter (fail-closed on unknown/non-counter key)."""
    if key not in _WAVE23_FP8_STATS or key == "last_fallback_reason":
        raise KeyError(f"Unknown Wave 23 counter: {key!r}")
    _WAVE23_FP8_STATS[key] += int(n)


def record_wave23_fallback(key: str, reason: str) -> None:
    """Increment a Wave 23 fallback counter and store the reason string."""
    if key not in _WAVE23_FP8_STATS or key == "last_fallback_reason":
        raise KeyError(f"Unknown Wave 23 fallback counter: {key!r}")
    _WAVE23_FP8_STATS[key] += 1
    _WAVE23_FP8_STATS["last_fallback_reason"] = str(reason)


def _fp8_fused_gdn2_frontend_norm_enabled() -> bool:
    val = os.environ.get("FP8_FUSED_GDN2_FRONTEND_NORM", "1").strip()
    if val not in ("0", "1"):
        raise ValueError(
            f"Invalid FP8_FUSED_GDN2_FRONTEND_NORM={val!r}; expected '0' or '1'"
        )
    return val == "1"


def _fp8_te_linear_inplace_wgrad_enabled() -> bool:
    val = os.environ.get("FP8_TE_LINEAR_INPLACE_WGRAD", "1").strip()
    if val not in ("0", "1"):
        raise ValueError(
            f"Invalid FP8_TE_LINEAR_INPLACE_WGRAD={val!r}; expected '0' or '1'"
        )
    return val == "1"


def can_accum_wgrad_inplace(param: Any, expected_dtype: torch.dtype) -> bool:
    """Return True iff wgrad may accumulate directly into ``param.grad``."""
    if os.environ.get("FP8_WGRAD_ACCUM_INPLACE", "1").strip().lower() != "1":
        return False
    if not isinstance(param, nn.Parameter):
        return False
    if not (param.is_leaf and param.requires_grad and param.is_cuda):
        return False
    if param.dtype != expected_dtype or not param.is_contiguous():
        return False
    if getattr(param, "_backward_hooks", None) or getattr(param, "_post_accumulate_grad_hooks", None):
        return False
    return True


if TRITON_AVAILABLE:

    @triton.jit
    def _reduce_2d_cols_inplace_kernel(
        src_ptr,
        out_ptr,
        n_rows,
        n_cols: tl.constexpr,
        BLOCK_R: tl.constexpr,
        BLOCK_C: tl.constexpr,
        ACCUM: tl.constexpr,
    ):
        """Reduce ``src [n_rows, n_cols]`` along dim 0 into ``out [n_cols]`` (write or add)."""
        pid_c = tl.program_id(0).to(tl.int64)
        cols = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        c_mask = cols < n_cols
        acc = tl.zeros((BLOCK_C,), dtype=tl.float32)

        for r0 in range(0, n_rows, BLOCK_R):
            rows = r0 + tl.arange(0, BLOCK_R)
            r_mask = rows < n_rows
            vals = tl.load(
                src_ptr + rows[:, None] * n_cols + cols[None, :],
                mask=r_mask[:, None] & c_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            acc += tl.sum(vals, axis=0)

        if ACCUM:
            prev = tl.load(out_ptr + cols, mask=c_mask, other=0.0).to(tl.float32)
            acc = acc + prev
        tl.store(out_ptr + cols, acc.to(out_ptr.dtype.element_ty), mask=c_mask)

    @triton.jit
    def _e4m3_transpose_2d_kernel(
        src_ptr,
        dst_ptr,
        M,
        N: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
    ):
        """Coalesced 2D [BM, BN] 1-byte E4M3 transpose [M, N] -> [N, M]."""
        pid_m = tl.program_id(0).to(tl.int64)
        pid_n = tl.program_id(1).to(tl.int64)
        rows = pid_m * BM + tl.arange(0, BM)
        cols = pid_n * BN + tl.arange(0, BN)
        m_mask = rows < M
        n_mask = cols < N
        mask = m_mask[:, None] & n_mask[None, :]
        tmask = n_mask[:, None] & m_mask[None, :]
        tile = tl.load(src_ptr + rows[:, None] * N + cols[None, :], mask=mask, other=0)
        tl.store(dst_ptr + cols[:, None] * M + rows[None, :], tl.trans(tile), mask=tmask)

    @triton.jit
    def _compressed_mlp_add_rmsnorm_bwd_kernel(
        dy_ptr,
        dx_norm_ptr,
        x_sum_ptr,
        ln_w_ptr,
        rstd_ptr,
        dx_out_ptr,
        dw_part_ptr,
        n_rows,
        n_cols: tl.constexpr,
        GROUP_M: tl.constexpr,
        BLOCK_C: tl.constexpr,
        HAS_DX_SUM: tl.constexpr,
    ):
        """K4: Fused Add + RMSNorm backward returning total dx and partial dw_part [n_prog, C]."""
        pid = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_C)
        mask = offs < n_cols
        w = tl.load(ln_w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        dw_acc = tl.zeros((BLOCK_C,), dtype=tl.float32)

        row_begin = pid * GROUP_M
        for r in range(0, GROUP_M):
            row = row_begin + r
            if row < n_rows:
                base = row * n_cols
                x = tl.load(x_sum_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
                g = tl.load(dx_norm_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
                rstd = tl.load(rstd_ptr + row).to(tl.float32)

                gw = g * w
                c_dot = tl.sum(gw * x, axis=0) * (rstd * rstd / n_cols)
                dx = rstd * (gw - x * c_dot)
                if HAS_DX_SUM:
                    dy = tl.load(dy_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
                    dx = dx + dy
                tl.store(dx_out_ptr + base + offs, dx.to(dx_out_ptr.dtype.element_ty), mask=mask)
                dw_acc += g * (x * rstd)

        tl.store(dw_part_ptr + pid * n_cols + offs, dw_acc, mask=mask)
else:
    _reduce_2d_cols_inplace_kernel = None  # type: ignore[assignment]
    _e4m3_transpose_2d_kernel = None  # type: ignore[assignment]
    _compressed_mlp_add_rmsnorm_bwd_kernel = None  # type: ignore[assignment]


def transpose_e4m3_2d(src_u8: torch.Tensor) -> torch.Tensor:
    """Coalesced 2D 1-byte E4M3 transpose [M, N] -> [N, M] (immune to TE 2.10 fp8_transpose GIL bug)."""
    if not TRITON_AVAILABLE or _e4m3_transpose_2d_kernel is None:
        raise RuntimeError("transpose_e4m3_2d requires Triton")
    M, N = int(src_u8.shape[0]), int(src_u8.shape[1])
    dst = torch.empty((N, M), device=src_u8.device, dtype=torch.float8_e4m3fn)
    _e4m3_transpose_2d_kernel[(triton.cdiv(M, 64), triton.cdiv(N, 64))](
        src_u8.view(torch.uint8),
        dst.view(torch.uint8),
        M,
        N=N,
        BM=64,
        BN=64,
        num_warps=4,
        num_stages=1,
    )
    return dst


def bf16_mm_wgrad_inplace_or_return(
    lhs_2d: torch.Tensor,
    rhs_2d: torch.Tensor,
    param: Any,
    *,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor | None:
    """Compute ``lhs_2d @ rhs_2d`` directly into ``param.grad`` when safe, else return dW."""
    target_dtype = param.dtype if isinstance(param, nn.Parameter) else (out_dtype or lhs_2d.dtype)
    if (
        can_accum_wgrad_inplace(param, target_dtype)
        and lhs_2d.dtype == target_dtype
        and rhs_2d.dtype == target_dtype
        and lhs_2d.device == param.device
        and rhs_2d.device == param.device
        and tuple(param.shape) == (int(lhs_2d.shape[0]), int(rhs_2d.shape[1]))
    ):
        existing = param.grad
        if existing is None:
            out_buf = torch.empty_like(param)
            torch.mm(lhs_2d, rhs_2d, out=out_buf)
            param.grad = out_buf
            _WAVE19_DEFRAG_STATS["bf16_mm_wgrad_inplace_hits"] += 1
            return None
        if (
            existing.dtype == target_dtype
            and existing.device == param.device
            and existing.shape == param.shape
            and existing.is_contiguous()
        ):
            existing.addmm_(lhs_2d, rhs_2d, beta=1.0, alpha=1.0)
            _WAVE19_DEFRAG_STATS["bf16_mm_wgrad_inplace_hits"] += 1
            return None

    res = torch.mm(lhs_2d, rhs_2d)
    if out_dtype is not None and res.dtype != out_dtype:
        res = res.to(out_dtype)
    return res


def bf16_bias_wgrad_inplace_or_return(
    grad_2d: torch.Tensor,
    param: Any,
    *,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor | None:
    """Reduce ``grad_2d`` along dim 0 directly into ``param.grad`` when safe, else return dbias."""
    target_dtype = param.dtype if isinstance(param, nn.Parameter) else (out_dtype or grad_2d.dtype)
    n_rows = int(grad_2d.shape[0])
    n_cols = int(grad_2d.shape[1])
    if (
        can_accum_wgrad_inplace(param, target_dtype)
        and grad_2d.device == param.device
        and tuple(param.shape) == (n_cols,)
    ):
        existing = param.grad
        can_use_existing = (
            existing is not None
            and existing.dtype == target_dtype
            and existing.device == param.device
            and existing.shape == param.shape
            and existing.is_contiguous()
        )
        if TRITON_AVAILABLE and grad_2d.is_contiguous() and n_rows <= 256:
            if existing is None:
                out_buf = torch.empty_like(param)
                _reduce_2d_cols_inplace_kernel[(triton.cdiv(n_cols, 32),)](
                    grad_2d,
                    out_buf,
                    n_rows,
                    n_cols=n_cols,
                    BLOCK_R=32,
                    BLOCK_C=32,
                    ACCUM=False,
                    num_warps=4,
                )
                param.grad = out_buf
                _WAVE19_DEFRAG_STATS["bf16_bias_wgrad_inplace_hits"] += 1
                return None
            if can_use_existing:
                _reduce_2d_cols_inplace_kernel[(triton.cdiv(n_cols, 32),)](
                    grad_2d,
                    existing,
                    n_rows,
                    n_cols=n_cols,
                    BLOCK_R=32,
                    BLOCK_C=32,
                    ACCUM=True,
                    num_warps=4,
                )
                _WAVE19_DEFRAG_STATS["bf16_bias_wgrad_inplace_hits"] += 1
                return None
        else:
            if existing is None:
                out_buf = grad_2d.sum(dim=0, dtype=torch.float32).to(target_dtype)
                param.grad = out_buf
                _WAVE19_DEFRAG_STATS["bf16_bias_wgrad_inplace_hits"] += 1
                _WAVE20_BW_STATS["bias_wgrad_aten_fast_hits"] += 1
                return None
            if can_use_existing:
                existing.add_(grad_2d.sum(dim=0, dtype=torch.float32).to(target_dtype))
                _WAVE19_DEFRAG_STATS["bf16_bias_wgrad_inplace_hits"] += 1
                _WAVE20_BW_STATS["bias_wgrad_aten_fast_hits"] += 1
                return None

    res = grad_2d.sum(dim=0, dtype=torch.float32)
    dst_dtype = out_dtype if out_dtype is not None else target_dtype
    return res.to(dst_dtype) if res.dtype != dst_dtype else res


def rmsnorm_dw_inplace_or_return(
    dw_part: torch.Tensor,
    param: Any,
    *,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor | None:
    """Reduce K4 RMSNorm partial ``dw_part`` [n_prog, C] directly into ``param.grad`` when safe."""
    target_dtype = param.dtype if isinstance(param, nn.Parameter) else (out_dtype or dw_part.dtype)
    n_rows = int(dw_part.shape[0])
    n_cols = int(dw_part.shape[1])
    if (
        TRITON_AVAILABLE
        and dw_part.is_contiguous()
        and can_accum_wgrad_inplace(param, target_dtype)
        and dw_part.device == param.device
        and tuple(param.shape) == (n_cols,)
    ):
        existing = param.grad
        if existing is None:
            out_buf = torch.empty_like(param)
            _reduce_2d_cols_inplace_kernel[(triton.cdiv(n_cols, 32),)](
                dw_part,
                out_buf,
                n_rows,
                n_cols=n_cols,
                BLOCK_R=32,
                BLOCK_C=32,
                ACCUM=False,
                num_warps=4,
            )
            param.grad = out_buf
            _WAVE19_DEFRAG_STATS["rmsnorm_dw_inplace_hits"] += 1
            return None
        if (
            existing.dtype == target_dtype
            and existing.device == param.device
            and existing.shape == param.shape
            and existing.is_contiguous()
        ):
            _reduce_2d_cols_inplace_kernel[(triton.cdiv(n_cols, 32),)](
                dw_part,
                existing,
                n_rows,
                n_cols=n_cols,
                BLOCK_R=32,
                BLOCK_C=32,
                ACCUM=True,
                num_warps=4,
            )
            _WAVE19_DEFRAG_STATS["rmsnorm_dw_inplace_hits"] += 1
            return None

    res = dw_part.sum(dim=0)
    dst_dtype = out_dtype if out_dtype is not None else target_dtype
    return res.to(dst_dtype) if res.dtype != dst_dtype else res
