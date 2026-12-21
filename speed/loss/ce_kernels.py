"""Triton kernels, PyTorch fallbacks, and telemetry for Fused Chunked Linear Cross-Entropy."""

from __future__ import annotations

import os
from typing import Any

import torch
import torch.nn.functional as F

from speed.common_wgrad import (
    TRITON_AVAILABLE,
    TRITON_IMPORT_ERROR,
    tl,
    triton,
)


_FUSED_CHUNKED_CE_STATS: dict[str, Any] = {
    "triton_fwd_hits": 0,
    "triton_fwd_bwd_hits": 0,
    "triton_bwd_lse_hits": 0,
    "main_mtp_fused_hits": 0,
    "main_mtp_shared_dw_hits": 0,
    "fp8_hybrid_hits": 0,
    "fp8_full_hits": 0,
    "fp8_fallback_hits": 0,
    "sm120_fp8_fwd_hits": 0,
    "sm120_fp8_fwd_fallback_hits": 0,
    "sm120_fp8_fwd_last_fallback_reason": None,
    "sm120_fp8_dgrad_hits": 0,
    "sm120_fp8_wgrad_hits": 0,
    "sm120_fp8_fallback_hits": 0,
    "sm120_fp8_last_fallback_reason": None,
    "torch_fallback_hits": 0,
    "last_fallback_reason": None,
}


def get_fused_chunked_ce_stats(reset: bool = False) -> dict[str, Any]:
    stats = dict(_FUSED_CHUNKED_CE_STATS)
    if reset:
        for k in list(_FUSED_CHUNKED_CE_STATS):
            _FUSED_CHUNKED_CE_STATS[k] = (
                None
                if k in ("last_fallback_reason", "sm120_fp8_last_fallback_reason", "sm120_fp8_fwd_last_fallback_reason")
                else 0
            )
    return stats


if TRITON_AVAILABLE:

    @triton.jit
    def _combine_scaled_dw_inplace_kernel(
        dw1_ptr,
        dw2_ptr,
        s1_ptr,
        s2_ptr,
        n_elements,
        BLOCK_SIZE: tl.constexpr,
    ):
        """In-place dw1 = s1 * dw1 + s2 * dw2 in FP32 with zero host sync."""
        offs = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        s1 = tl.load(s1_ptr).to(tl.float32)
        s2 = tl.load(s2_ptr).to(tl.float32)
        v1 = tl.load(dw1_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        v2 = tl.load(dw2_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        out = v1 * s1 + v2 * s2
        tl.store(dw1_ptr + offs, out, mask=mask)

    @triton.jit
    def _fused_ce_inplace_kernel(
        logits_ptr,
        targets_ptr,
        loss_ptr,
        lse_ptr,
        grad_scale_ptr,
        stride_m,
        V,
        ignore_index,
        BLOCK_V: tl.constexpr,
        SINGLE_TILE: tl.constexpr,
        COMPUTE_GRAD: tl.constexpr,
        STORE_LSE: tl.constexpr,
        USE_GRAD_SCALE: tl.constexpr,
    ):
        """Row-parallel online-softmax CE; optionally overwrites logits with g_scale * (p - 1_y)."""
        row = tl.program_id(0).to(tl.int64)
        row_ptr = logits_ptr + row * stride_m
        target = tl.load(targets_ptr + row).to(tl.int64)
        is_valid = (target != ignore_index) & (target >= 0) & (target < V)

        if not is_valid:
            tl.store(loss_ptr + row, 0.0)
            if STORE_LSE:
                tl.store(lse_ptr + row, 0.0)
            if COMPUTE_GRAD:
                if SINGLE_TILE:
                    v_offs = tl.arange(0, BLOCK_V)
                    v_mask = v_offs < V
                    tl.store(
                        row_ptr + v_offs,
                        tl.zeros([BLOCK_V], dtype=row_ptr.dtype.element_ty),
                        mask=v_mask,
                    )
                else:
                    zeros = tl.zeros([BLOCK_V], dtype=row_ptr.dtype.element_ty)
                    for v_start in range(0, V, BLOCK_V):
                        v_offs = v_start + tl.arange(0, BLOCK_V)
                        v_mask = v_offs < V
                        tl.store(row_ptr + v_offs, zeros, mask=v_mask)
            return

        target_logit = tl.load(row_ptr + target).to(tl.float32)
        g_scale = tl.load(grad_scale_ptr).to(tl.float32) if (COMPUTE_GRAD and USE_GRAD_SCALE) else 1.0

        if SINGLE_TILE:
            v_offs = tl.arange(0, BLOCK_V)
            v_mask = v_offs < V
            x = tl.load(row_ptr + v_offs, mask=v_mask, other=-float("inf")).to(tl.float32)
            m_i = tl.max(x, axis=0)
            exp_x = tl.exp(x - m_i)
            d_i = tl.sum(exp_x, axis=0)
            lse = m_i + tl.log(d_i)
            tl.store(loss_ptr + row, lse - target_logit)
            if STORE_LSE:
                tl.store(lse_ptr + row, lse)
            if COMPUTE_GRAD:
                p = exp_x / d_i
                grad = tl.where(v_offs == target, p - 1.0, p)
                if USE_GRAD_SCALE:
                    grad = grad * g_scale
                tl.store(row_ptr + v_offs, grad.to(row_ptr.dtype.element_ty), mask=v_mask)
            return

        # Pass 1: streaming online max + sum_exp in FP32
        m_i = -float("inf")
        d_i = 0.0
        for v_start in range(0, V, BLOCK_V):
            v_offs = v_start + tl.arange(0, BLOCK_V)
            v_mask = v_offs < V
            x = tl.load(row_ptr + v_offs, mask=v_mask, other=-float("inf")).to(tl.float32)
            block_m = tl.max(x, axis=0)
            new_m = tl.maximum(m_i, block_m)
            # Avoid -inf - (-inf) = NaN when leading blocks are -inf
            old_scale = tl.where(m_i == -float("inf"), 0.0, tl.exp(m_i - new_m))
            cur_sum = tl.where(
                new_m == -float("inf"), 0.0, tl.sum(tl.exp(x - new_m), axis=0)
            )
            d_i = d_i * old_scale + cur_sum
            m_i = new_m

        lse = m_i + tl.log(d_i)
        tl.store(loss_ptr + row, lse - target_logit)
        if STORE_LSE:
            tl.store(lse_ptr + row, lse)

        # Pass 2: in-place overwrite logits[row, :] <- g_scale * (softmax(x) - 1_y)
        if COMPUTE_GRAD:
            for v_start in range(0, V, BLOCK_V):
                v_offs = v_start + tl.arange(0, BLOCK_V)
                v_mask = v_offs < V
                x = tl.load(row_ptr + v_offs, mask=v_mask, other=-float("inf")).to(
                    tl.float32
                )
                p = tl.exp(x - lse)
                grad = tl.where(v_offs == target, p - 1.0, p)
                if USE_GRAD_SCALE:
                    grad = grad * g_scale
                tl.store(
                    row_ptr + v_offs, grad.to(row_ptr.dtype.element_ty), mask=v_mask
                )

    @triton.jit
    def _fused_ce_bwd_from_lse_inplace_kernel(
        logits_ptr,
        targets_ptr,
        lse_ptr,
        grad_out_ptr,
        stride_m,
        V,
        ignore_index,
        BLOCK_V: tl.constexpr,
    ):
        """1-pass in-place backward for reduction='none' using precomputed FP32 LSE."""
        row = tl.program_id(0).to(tl.int64)
        row_ptr = logits_ptr + row * stride_m
        target = tl.load(targets_ptr + row).to(tl.int64)
        g_out = tl.load(grad_out_ptr + row).to(tl.float32)
        is_valid = (target != ignore_index) & (target >= 0) & (target < V) & (g_out != 0.0)

        if not is_valid:
            zeros = tl.zeros([BLOCK_V], dtype=row_ptr.dtype.element_ty)
            for v_start in range(0, V, BLOCK_V):
                v_offs = v_start + tl.arange(0, BLOCK_V)
                v_mask = v_offs < V
                tl.store(row_ptr + v_offs, zeros, mask=v_mask)
            return

        lse = tl.load(lse_ptr + row).to(tl.float32)
        for v_start in range(0, V, BLOCK_V):
            v_offs = v_start + tl.arange(0, BLOCK_V)
            v_mask = v_offs < V
            x = tl.load(row_ptr + v_offs, mask=v_mask, other=-float("inf")).to(tl.float32)
            p = tl.exp(x - lse)
            grad = tl.where(v_offs == target, p - 1.0, p) * g_out
            tl.store(row_ptr + v_offs, grad.to(row_ptr.dtype.element_ty), mask=v_mask)

    @triton.jit
    def _fused_ce_lse_loss_kernel(
        logits_ptr,
        targets_ptr,
        loss_ptr,
        lse_ptr,
        stride_m,
        V,
        ignore_index,
        BLOCK_V: tl.constexpr,
        SINGLE_TILE: tl.constexpr,
    ):
        """Row-parallel streaming LSE + CE loss in FP32 without mutating logits."""
        row = tl.program_id(0).to(tl.int64)
        row_ptr = logits_ptr + row * stride_m
        target = tl.load(targets_ptr + row).to(tl.int64)
        valid = (target != ignore_index) & (target >= 0) & (target < V)
        if not valid:
            tl.store(loss_ptr + row, 0.0)
            tl.store(lse_ptr + row, 0.0)
            return

        tgt_logit = tl.load(row_ptr + target).to(tl.float32)
        if SINGLE_TILE:
            vo = tl.arange(0, BLOCK_V)
            vm = vo < V
            x = tl.load(row_ptr + vo, mask=vm, other=-float("inf")).to(tl.float32)
            m_i = tl.max(x, axis=0)
            d_i = tl.sum(tl.exp(x - m_i), axis=0)
            lse = m_i + tl.log(d_i)
            tl.store(loss_ptr + row, lse - tgt_logit)
            tl.store(lse_ptr + row, lse)
            return

        m_i = -float("inf")
        d_i = 0.0
        for v_start in range(0, V, BLOCK_V):
            vo = v_start + tl.arange(0, BLOCK_V)
            vm = vo < V
            x = tl.load(row_ptr + vo, mask=vm, other=-float("inf")).to(tl.float32)
            bm = tl.max(x, axis=0)
            nm = tl.maximum(m_i, bm)
            os_v = tl.where(m_i == -float("inf"), 0.0, tl.exp(m_i - nm))
            cs_v = tl.where(nm == -float("inf"), 0.0, tl.sum(tl.exp(x - nm), axis=0))
            d_i = d_i * os_v + cs_v
            m_i = nm
        lse = m_i + tl.log(d_i)
        tl.store(loss_ptr + row, lse - tgt_logit)
        tl.store(lse_ptr + row, lse)

    @triton.jit
    def _fused_ce_dlogits_e5m2_col_kernel(
        logits_ptr,
        targets_ptr,
        lse_ptr,
        d_row_ptr,
        d_col_ptr,
        M_valid,
        M_pad,
        V,
        ignore_index,
        Q_SCALE: tl.constexpr,
        BM: tl.constexpr,
        BV: tl.constexpr,
    ):
        """Fused CE gradient -> E5M2 row + col layouts using analytical Q_SCALE."""
        pid_m = tl.program_id(0).to(tl.int64)
        pid_v = tl.program_id(1).to(tl.int64)
        rows = pid_m * BM + tl.arange(0, BM)
        cols = pid_v * BV + tl.arange(0, BV)
        m_valid_mask = rows < M_valid
        m_pad_mask = rows < M_pad
        v_mask = cols < V
        valid_mask = m_valid_mask[:, None] & v_mask[None, :]
        pad_mask = m_pad_mask[:, None] & v_mask[None, :]
        t_pad_mask = v_mask[:, None] & m_pad_mask[None, :]

        row_offs = rows[:, None] * V + cols[None, :]
        col_offs = cols[:, None] * M_pad + rows[None, :]

        t = tl.load(targets_ptr + rows, mask=m_valid_mask, other=ignore_index).to(tl.int64)
        valid = m_valid_mask & (t != ignore_index) & (t >= 0) & (t < V)
        lse = tl.load(lse_ptr + rows, mask=m_valid_mask, other=0.0).to(tl.float32)
        x = tl.load(logits_ptr + row_offs, mask=valid_mask, other=-float("inf")).to(tl.float32)

        p = tl.exp(x - lse[:, None])
        is_tgt = cols[None, :] == t[:, None]
        grad = tl.where(is_tgt, p - 1.0, p)
        grad = tl.where(valid[:, None], grad, 0.0) * Q_SCALE

        dq = tl.clamp(grad, -57344.0, 57344.0).to(d_row_ptr.dtype.element_ty)
        tl.store(d_row_ptr + row_offs, dq, mask=pad_mask)
        tl.store(d_col_ptr + col_offs, tl.trans(dq), mask=t_pad_mask)

    @triton.jit
    def _fused_ce_mask_quant_e4m3_kernel(
        h_ptr,
        valid_ptr,
        scale_ptr,
        h_row_ptr,
        h_col_ptr,
        M_valid,
        M_pad,
        D: tl.constexpr,
        BM: tl.constexpr,
        BD: tl.constexpr,
        WRITE_ROW: tl.constexpr,
        MAX_VAL: tl.constexpr = 448.0,
    ):
        """Mask ignored/padded hidden rows to 0 and quantize to E4M3 col (+ optional row)."""
        pid_m = tl.program_id(0).to(tl.int64)
        pid_d = tl.program_id(1).to(tl.int64)
        rows = pid_m * BM + tl.arange(0, BM)
        cols = pid_d * BD + tl.arange(0, BD)
        m_valid_mask = rows < M_valid
        m_pad_mask = rows < M_pad
        d_mask = cols < D
        valid_mask = m_valid_mask[:, None] & d_mask[None, :]
        pad_mask = m_pad_mask[:, None] & d_mask[None, :]
        t_pad_mask = d_mask[:, None] & m_pad_mask[None, :]

        row_offs = rows[:, None] * D + cols[None, :]
        col_offs = cols[:, None] * M_pad + rows[None, :]
        h = tl.load(h_ptr + row_offs, mask=valid_mask, other=0.0).to(tl.float32)
        v = tl.load(valid_ptr + rows, mask=m_valid_mask, other=0).to(tl.int32) != 0
        h = tl.where(v[:, None], h, 0.0)
        sc = tl.load(scale_ptr).to(tl.float32)
        hq = tl.clamp(h * sc, -MAX_VAL, MAX_VAL).to(h_col_ptr.dtype.element_ty)
        if WRITE_ROW:
            tl.store(h_row_ptr + row_offs, hq, mask=pad_mask)
        tl.store(h_col_ptr + col_offs, tl.trans(hq), mask=t_pad_mask)

    @triton.jit
    def _fused_ce_quant_w_col_e4m3_kernel(
        w_ptr,
        scale_ptr,
        w_col_ptr,
        V,
        D,
        stride_v,
        stride_d,
        BV: tl.constexpr,
        BD: tl.constexpr,
        MAX_VAL: tl.constexpr = 14.0,
    ):
        """Quantize & transpose lm_head weight [V, D] -> w_col [D, V] E4M3 capped at MAX_VAL."""
        pid_v = tl.program_id(0).to(tl.int64)
        pid_d = tl.program_id(1).to(tl.int64)
        vs = pid_v * BV + tl.arange(0, BV)
        ds = pid_d * BD + tl.arange(0, BD)
        vm = vs < V
        dm = ds < D
        w_offs = vs[:, None] * stride_v + ds[None, :] * stride_d
        w = tl.load(w_ptr + w_offs, mask=vm[:, None] & dm[None, :], other=0.0).to(tl.float32)
        sc = tl.load(scale_ptr).to(tl.float32)
        wq = tl.clamp(w * sc, -MAX_VAL, MAX_VAL).to(w_col_ptr.dtype.element_ty)
        col_offs = ds[:, None] * V + vs[None, :]
        tl.store(w_col_ptr + col_offs, tl.trans(wq), mask=dm[:, None] & vm[None, :])

    @triton.jit
    def _fused_ce_quant_w_row_e4m3_kernel(
        w_ptr,
        scale_ptr,
        w_row_ptr,
        V,
        D,
        stride_v,
        stride_d,
        BV: tl.constexpr,
        BD: tl.constexpr,
        MAX_VAL: tl.constexpr = 448.0,
    ):
        """Quantize lm_head weight [V, D] -> row-major w_row [V, D] E4M3 capped at MAX_VAL."""
        pid_v = tl.program_id(0).to(tl.int64)
        pid_d = tl.program_id(1).to(tl.int64)
        vs = pid_v * BV + tl.arange(0, BV)
        ds = pid_d * BD + tl.arange(0, BD)
        vm = vs < V
        dm = ds < D
        w_offs = vs[:, None] * stride_v + ds[None, :] * stride_d
        w = tl.load(w_ptr + w_offs, mask=vm[:, None] & dm[None, :], other=0.0).to(tl.float32)
        sc = tl.load(scale_ptr).to(tl.float32)
        wq = tl.clamp(w * sc, -MAX_VAL, MAX_VAL).to(w_row_ptr.dtype.element_ty)
        row_offs = vs[:, None] * D + ds[None, :]
        tl.store(w_row_ptr + row_offs, wq, mask=vm[:, None] & dm[None, :])


else:
    _combine_scaled_dw_inplace_kernel = None  # type: ignore[assignment]
    _fused_ce_inplace_kernel = None  # type: ignore[assignment]
    _fused_ce_bwd_from_lse_inplace_kernel = None  # type: ignore[assignment]
    _fused_ce_lse_loss_kernel = None  # type: ignore[assignment]
    _fused_ce_dlogits_e5m2_col_kernel = None  # type: ignore[assignment]
    _fused_ce_mask_quant_e4m3_kernel = None  # type: ignore[assignment]
    _fused_ce_quant_w_col_e4m3_kernel = None  # type: ignore[assignment]
    _fused_ce_quant_w_row_e4m3_kernel = None  # type: ignore[assignment]


def _select_block_v_and_warps(vocab_size: int) -> tuple[int, int, bool]:
    """Select power-of-2 tile width and warp count for 100% SM occupancy."""
    if vocab_size <= 4096:
        block_v = max(128, 1 << (vocab_size - 1).bit_length())
        num_warps = 4 if block_v <= 1024 else 8
        return block_v, num_warps, True
    return 4096, 8, False


def _ce_inplace_torch_fallback(
    logits: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int,
    *,
    compute_grad: bool,
    store_lse: bool,
    reason: str,
    grad_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Exact FP32 pure-PyTorch reference path for CPU or non-Triton hosts."""
    _FUSED_CHUNKED_CE_STATS["torch_fallback_hits"] += 1
    _FUSED_CHUNKED_CE_STATS["last_fallback_reason"] = reason

    M, V = logits.shape
    valid = (targets != ignore_index) & (targets >= 0) & (targets < V)
    safe_t = torch.where(valid, targets.to(torch.long), torch.zeros_like(targets, dtype=torch.long))
    lf = logits.float()
    lse = torch.logsumexp(lf, dim=-1)
    tgt_logit = lf.gather(1, safe_t.unsqueeze(1)).squeeze(1)
    row_loss = torch.where(valid, lse - tgt_logit, torch.zeros_like(lse))
    lse_out = torch.where(valid, lse, torch.zeros_like(lse)) if store_lse else None

    if compute_grad:
        p = torch.exp(lf - lse.unsqueeze(1))
        p.scatter_add_(
            1,
            safe_t.unsqueeze(1),
            torch.where(valid, -1.0, 0.0).to(p.dtype).unsqueeze(1),
        )
        grad = torch.where(valid.unsqueeze(1), p, torch.zeros_like(p))
        if grad_scale is not None:
            grad = grad * grad_scale.to(torch.float32)
        logits.copy_(grad.to(logits.dtype))

    return row_loss, lse_out


def _ce_bwd_lse_inplace_torch_fallback(
    logits: torch.Tensor,
    targets: torch.Tensor,
    lse: torch.Tensor,
    grad_out: torch.Tensor,
    ignore_index: int,
    *,
    reason: str,
) -> None:
    _FUSED_CHUNKED_CE_STATS["torch_fallback_hits"] += 1
    _FUSED_CHUNKED_CE_STATS["last_fallback_reason"] = reason

    _, V = logits.shape
    g_f = grad_out.float()
    valid = (targets != ignore_index) & (targets >= 0) & (targets < V) & (g_f != 0.0)
    safe_t = torch.where(valid, targets.to(torch.long), torch.zeros_like(targets, dtype=torch.long))
    lf = logits.float()
    p = torch.exp(lf - lse.float().unsqueeze(1))
    p.scatter_add_(
        1,
        safe_t.unsqueeze(1),
        torch.where(valid, -1.0, 0.0).to(p.dtype).unsqueeze(1),
    )
    grad = torch.where(valid.unsqueeze(1), p * g_f.unsqueeze(1), torch.zeros_like(p))
    logits.copy_(grad.to(logits.dtype))


def _run_ce_inplace(
    logits: torch.Tensor,
    targets: torch.Tensor,
    loss_buf: torch.Tensor,
    lse_buf: torch.Tensor | None,
    ignore_index: int,
    *,
    compute_grad: bool,
    store_lse: bool,
    require_triton: bool,
    grad_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    M, V = logits.shape
    use_grad_scale = bool(compute_grad and grad_scale is not None)
    if logits.is_cuda and TRITON_AVAILABLE:
        block_v, num_warps, single_tile = _select_block_v_and_warps(V)
        lse_arg = lse_buf if (store_lse and lse_buf is not None) else loss_buf
        scale_arg = grad_scale if use_grad_scale else loss_buf
        _fused_ce_inplace_kernel[(M,)](
            logits,
            targets,
            loss_buf,
            lse_arg,
            scale_arg,
            logits.stride(0),
            V,
            int(ignore_index),
            BLOCK_V=block_v,
            SINGLE_TILE=single_tile,
            COMPUTE_GRAD=compute_grad,
            STORE_LSE=store_lse,
            USE_GRAD_SCALE=use_grad_scale,
            num_warps=num_warps,
        )
        if compute_grad:
            _FUSED_CHUNKED_CE_STATS["triton_fwd_bwd_hits"] += 1
        else:
            _FUSED_CHUNKED_CE_STATS["triton_fwd_hits"] += 1
        return loss_buf, (lse_buf if store_lse else None)

    reason = (
        f"triton_unavailable:{TRITON_IMPORT_ERROR}"
        if not TRITON_AVAILABLE
        else f"non_cuda_device:{logits.device}"
    )
    if require_triton:
        raise RuntimeError(
            f"FUSED_CHUNKED_CE_REQUIRE_TRITON=1 but Triton fast path cannot run ({reason})"
        )
    row_loss, lse_out = _ce_inplace_torch_fallback(
        logits,
        targets,
        ignore_index,
        compute_grad=compute_grad,
        store_lse=store_lse,
        reason=reason,
        grad_scale=grad_scale,
    )
    loss_buf.copy_(row_loss)
    if store_lse and lse_buf is not None and lse_out is not None:
        lse_buf.copy_(lse_out)
    return loss_buf, (lse_buf if store_lse else None)


def _run_ce_bwd_from_lse_inplace(
    logits: torch.Tensor,
    targets: torch.Tensor,
    lse: torch.Tensor,
    grad_out: torch.Tensor,
    ignore_index: int,
    *,
    require_triton: bool,
) -> None:
    M, V = logits.shape
    if logits.is_cuda and TRITON_AVAILABLE:
        block_v, num_warps, _ = _select_block_v_and_warps(V)
        _fused_ce_bwd_from_lse_inplace_kernel[(M,)](
            logits,
            targets,
            lse,
            grad_out,
            logits.stride(0),
            V,
            int(ignore_index),
            BLOCK_V=block_v,
            num_warps=num_warps,
        )
        _FUSED_CHUNKED_CE_STATS["triton_bwd_lse_hits"] += 1
        return

    reason = (
        f"triton_unavailable:{TRITON_IMPORT_ERROR}"
        if not TRITON_AVAILABLE
        else f"non_cuda_device:{logits.device}"
    )
    if require_triton:
        raise RuntimeError(
            f"FUSED_CHUNKED_CE_REQUIRE_TRITON=1 but Triton backward fast path cannot run ({reason})"
        )
    _ce_bwd_lse_inplace_torch_fallback(
        logits, targets, lse, grad_out, ignore_index, reason=reason
    )


def _accumulate_dw_chunk(
    d_weight: torch.Tensor,
    d_logits: torch.Tensor,
    h_chunk: torch.Tensor,
    *,
    is_first: bool,
    dw_alpha: float,
) -> None:
    """Accumulate dw_alpha * (d_logits^T @ h_chunk) into d_weight with zero atomics."""
    if is_first:
        if dw_alpha == 1.0:
            torch.mm(d_logits.t(), h_chunk, out=d_weight)
        elif d_weight.is_cuda:
            torch.addmm(d_weight, d_logits.t(), h_chunk, beta=0.0, alpha=dw_alpha, out=d_weight)
        else:
            torch.mm(d_logits.t(), h_chunk, out=d_weight)
            d_weight.mul_(dw_alpha)
    else:
        torch.addmm(d_weight, d_logits.t(), h_chunk, beta=1.0, alpha=dw_alpha, out=d_weight)


def _scale_fp16_striped(
    src: torch.Tensor,
    scale_fp32: torch.Tensor,
    out_dtype: torch.dtype,
    strip_rows: int = 8192,
) -> torch.Tensor:
    """Scale a large FP16 tensor by an FP32 scalar in small strips (avoids 640 MiB FP32 spike and FP16 subnormal underflow)."""
    out = torch.empty(src.shape, device=src.device, dtype=out_dtype)
    rows = src.size(0)
    for start in range(0, rows, strip_rows):
        end = min(start + strip_rows, rows)
        out[start:end].copy_(src[start:end].float() * scale_fp32)
    return out


def _scale_grad_inplace_or_cast(
    grad: torch.Tensor,
    scale_fp32: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Scale private saved grad tensor in-place when safe (eliminates 160 MiB temp alloc)."""
    if grad.dtype == torch.float16:
        return _scale_fp16_striped(grad, scale_fp32, out_dtype)
    if grad.dtype == out_dtype:
        grad.mul_(scale_fp32.to(grad.dtype))
        return grad
    return (grad * scale_fp32.to(grad.dtype)).to(out_dtype)


def _combine_scaled_dw_inplace(
    dw1: torch.Tensor,
    dw2: torch.Tensor,
    s1_fp32: torch.Tensor,
    s2_fp32: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Combine s1 * dw1 + s2 * dw2 in a single pass (eliminates 2 muls + 1 add_ + 320 MiB temp)."""
    s1_f = s1_fp32.to(device=dw1.device, dtype=torch.float32)
    s2_f = s2_fp32.to(device=dw1.device, dtype=torch.float32)
    if TRITON_AVAILABLE and dw1.is_cuda and dw1.dtype == out_dtype and dw1.is_contiguous() and dw2.is_contiguous():
        n_elem = dw1.numel()
        _combine_scaled_dw_inplace_kernel[(triton.cdiv(n_elem, 1024),)](
            dw1,
            dw2,
            s1_f,
            s2_f,
            n_elem,
            BLOCK_SIZE=1024,
            num_warps=4,
        )
        return dw1
    out = torch.empty(dw1.shape, device=dw1.device, dtype=out_dtype)
    rows = dw1.size(0)
    for start in range(0, rows, 8192):
        end = min(start + 8192, rows)
        out[start:end].copy_(dw1[start:end].float() * s1_f + dw2[start:end].float() * s2_f)
    return out


