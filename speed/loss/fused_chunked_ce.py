"""Zero-atomic cuBLAS + Triton Fused Chunked Linear Cross-Entropy autograd entrypoints.

Core kernels live in ``speed.loss.ce_kernels`` and TE FP8 inline runners live in ``speed.loss.ce_fp8``.
"""

from __future__ import annotations

import os
from typing import Any

import torch

from .ce_fp8 import (
    _TE_FP8_CE_ERROR,
    _TE_FP8_CE_OK,
    _check_fp8_ce_eligibility,
    _fp8_run_head_inline,
    _prepare_fp8_ce_workspace,
    _release_fp8_ce_workspace,
    resolve_fp8_ce_mode,
)
from .ce_kernels import (
    TRITON_AVAILABLE,
    TRITON_IMPORT_ERROR,
    _FUSED_CHUNKED_CE_STATS,
    _accumulate_dw_chunk,
    _ce_bwd_lse_inplace_torch_fallback,
    _ce_inplace_torch_fallback,
    _combine_scaled_dw_inplace,
    _combine_scaled_dw_inplace_kernel,
    _fused_ce_bwd_from_lse_inplace_kernel,
    _fused_ce_dlogits_e5m2_col_kernel,
    _fused_ce_inplace_kernel,
    _fused_ce_lse_loss_kernel,
    _fused_ce_mask_quant_e4m3_kernel,
    _run_ce_bwd_from_lse_inplace,
    _run_ce_inplace,
    _scale_fp16_striped,
    _scale_grad_inplace_or_cast,
    _select_block_v_and_warps,
    get_fused_chunked_ce_stats,
)


class _FusedChunkedLinearCEFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        targets: torch.Tensor,
        ignore_index: int,
        reduction: str,
        chunk_size: int,
        require_triton: bool,
        fp8_mode: str | None = None,
        require_fp8: bool = False,
    ) -> torch.Tensor:
        if hidden.ndim != 2 or weight.ndim != 2 or targets.ndim != 1:
            raise ValueError(
                f"Expected hidden[N,D], weight[V,D], targets[N]; got "
                f"{tuple(hidden.shape)}, {tuple(weight.shape)}, {tuple(targets.shape)}"
            )
        N, D = hidden.shape
        V, Dw = weight.shape
        if D != Dw or targets.numel() != N:
            raise ValueError(
                f"Shape mismatch: hidden={tuple(hidden.shape)}, "
                f"weight={tuple(weight.shape)}, targets={tuple(targets.shape)}"
            )
        if reduction not in ("mean", "sum", "none"):
            raise ValueError(f"Unsupported reduction={reduction!r}")
        if N == 0 or V == 0:
            raise ValueError(f"Non-empty N and V required; got N={N}, V={V}")

        compute_dtype = hidden.dtype
        if compute_dtype not in (torch.bfloat16, torch.float16, torch.float32):
            raise TypeError(f"Unsupported hidden dtype={compute_dtype}")

        h_flat = hidden.contiguous()
        w_mat = (
            weight.contiguous()
            if weight.dtype == compute_dtype
            else weight.to(compute_dtype).contiguous()
        )
        t_flat = targets.contiguous()
        if t_flat.dtype not in (torch.int64, torch.int32):
            t_flat = t_flat.to(torch.int64)

        need_dh = bool(ctx.needs_input_grad[0])
        need_dw = bool(ctx.needs_input_grad[1])
        need_any_grad = need_dh or need_dw
        # For scalar reductions ("mean"/"sum"), compute gradients inline while the
        # [chunk_size, V] logits scratchpad is hot (3 GEMMs total, zero recompute).
        inline_bwd = need_any_grad and reduction in ("mean", "sum")

        eff_fp8_mode = resolve_fp8_ce_mode(fp8_mode)
        if eff_fp8_mode != "0":
            fp8_ok, fp8_reason = _check_fp8_ce_eligibility(
                h_flat, w_mat, reduction, fp8_mode=eff_fp8_mode
            )
            if fp8_ok:
                fp8_fwd = (eff_fp8_mode == "full")
                sm120_fwd_req = os.environ.get("SM120_FP8_CE_FWD", "0").strip() == "1"
                if inline_bwd or fp8_fwd or sm120_fwd_req:
                    ws = _prepare_fp8_ce_workspace(
                        w_mat,
                        max_n=N,
                        chunk_size=chunk_size,
                        fp8_fwd=fp8_fwd,
                        need_dh=bool(inline_bwd and need_dh),
                        need_dw=bool(inline_bwd and need_dw),
                        need_dh_pad=(N % 16 != 0 or N > int(chunk_size)),
                    )
                    chunk_cap = ws["chunk_cap"]
                    valid_all = (t_flat != ignore_index) & (t_flat >= 0) & (t_flat < V)
                    loss_out, d_hidden, d_weight, inv_denom, _ = _fp8_run_head_inline(
                        h_flat, t_flat, valid_all, ws["w_fp8"], w_mat.t(),
                        h_q=ws["h_q"], g_q=ws["g_q"],
                        logits_buf=ws["logits_buf"], lse_buf=ws["lse_buf"], loss_chunk_buf=ws["loss_chunk_buf"],
                        h_safe_buf=ws["h_safe_buf"], zero_scalar=ws["zero_scalar"],
                        drow_buf=ws["drow_buf"], dcol_flat=ws["dcol_flat"],
                        hrow_buf=ws["hrow_buf"], hcol_flat=ws["hcol_flat"], dh_pad_buf=ws["dh_pad_buf"],
                        ignore_index=ignore_index, chunk_cap=chunk_cap, fp8_fwd=fp8_fwd,
                        need_dh=(inline_bwd and need_dh), need_dw=(inline_bwd and need_dw),
                        dgrad_split_acc=ws["dgrad_sacc"], wgrad_split_acc=ws["wgrad_sacc"],
                        reduction=reduction,
                        sm120_ce=ws.get("sm120_ce"),
                    )
                    _release_fp8_ce_workspace(ws)
                    del ws

                    _FUSED_CHUNKED_CE_STATS["fp8_full_hits" if fp8_fwd else "fp8_hybrid_hits"] += 1
                    ctx.reduction = reduction
                    ctx.ignore_index = int(ignore_index)
                    ctx.chunk_size = chunk_cap
                    ctx.require_triton = bool(require_triton)
                    ctx.hidden_dtype = hidden.dtype
                    ctx.weight_dtype = weight.dtype
                    ctx.inline_bwd = inline_bwd
                    ctx.dw_unscale = 1.0
                    if inline_bwd:
                        ctx.save_for_backward(d_hidden, d_weight, inv_denom)
                    return loss_out
            else:
                if require_fp8:
                    raise RuntimeError(
                        f"FUSED_CHUNKED_CE_REQUIRE_FP8=1 but FP8 chunked CE cannot run ({fp8_reason})"
                    )
                _FUSED_CHUNKED_CE_STATS["fp8_fallback_hits"] += 1
                _FUSED_CHUNKED_CE_STATS["last_fallback_reason"] = str(fp8_reason)

        chunk_cap = min(N, max(1, int(chunk_size)))
        logits_buf = torch.empty((chunk_cap, V), device=h_flat.device, dtype=compute_dtype)
        loss_chunk_buf = torch.empty((chunk_cap,), device=h_flat.device, dtype=torch.float32)

        # Mask ignored hidden rows into a tiny L2-resident buffer to guarantee zero
        # NaN*0 contamination in d_weight if an ignored hidden row contains non-finite values.
        valid_all = (t_flat != ignore_index) & (t_flat >= 0) & (t_flat < V)
        h_safe_buf = (
            torch.empty((chunk_cap, D), device=h_flat.device, dtype=compute_dtype)
            if (inline_bwd and need_dw)
            else None
        )
        zero_scalar = (
            torch.zeros((), device=h_flat.device, dtype=compute_dtype)
            if h_safe_buf is not None
            else None
        )

        d_hidden = (
            torch.empty((N, D), device=h_flat.device, dtype=compute_dtype)
            if (inline_bwd and need_dh)
            else None
        )
        # Keep d_weight in compute_dtype (160 MiB at V=65536, zero extra dw_tmp buffer
        # and zero extra FP32 add_ kernel). On FP16, scale each addmm chunk by 1/n_chunks
        # in the cuBLAS epilogue so multi-chunk sums never overflow FP16 (max 65504),
        # then unscale by n_chunks in backward().
        n_chunks = (N + chunk_cap - 1) // chunk_cap
        dw_alpha = (1.0 / n_chunks) if compute_dtype == torch.float16 else 1.0
        d_weight = (
            torch.empty((V, D), device=h_flat.device, dtype=compute_dtype)
            if (inline_bwd and need_dw)
            else None
        )

        all_losses = (
            torch.empty((N,), device=h_flat.device, dtype=torch.float32)
            if reduction == "none"
            else None
        )
        all_lse = (
            torch.empty((N,), device=h_flat.device, dtype=torch.float32)
            if (reduction == "none" and need_any_grad)
            else None
        )
        total_loss = (
            torch.zeros((), device=h_flat.device, dtype=torch.float32)
            if reduction != "none"
            else None
        )

        w_t = w_mat.t()
        for start in range(0, N, chunk_cap):
            end = min(start + chunk_cap, N)
            m = end - start
            h_c = h_flat[start:end]
            t_c = t_flat[start:end]
            logits_c = logits_buf[:m]
            loss_c = loss_chunk_buf[:m]
            lse_c = all_lse[start:end] if all_lse is not None else None

            if h_safe_buf is not None and zero_scalar is not None:
                h_gemm = h_safe_buf[:m]
                torch.where(valid_all[start:end, None], h_c, zero_scalar, out=h_gemm)
            else:
                h_gemm = h_c

            # 1) Forward projection GEMM: [m, D] @ [D, V] -> [m, V]
            torch.mm(h_gemm, w_t, out=logits_c)

            # 2) In-place Triton CE (+ optional in-place overwrite logits_c <- p - 1_y)
            _run_ce_inplace(
                logits_c,
                t_c,
                loss_c,
                lse_c,
                ignore_index,
                compute_grad=inline_bwd,
                store_lse=(all_lse is not None),
                require_triton=require_triton,
            )

            if all_losses is not None:
                all_losses[start:end].copy_(loss_c)
            else:
                assert total_loss is not None
                total_loss.add_(loss_c.sum())

            # 3) Inline backward GEMMs while logits_c (now d_logits) is hot
            if inline_bwd:
                if d_hidden is not None:
                    torch.mm(logits_c, w_mat, out=d_hidden[start:end])
                if d_weight is not None:
                    _accumulate_dw_chunk(
                        d_weight,
                        logits_c,
                        h_gemm,
                        is_first=(start == 0),
                        dw_alpha=dw_alpha,
                    )

        # Free transient [chunk_cap, V] scratchpad immediately before saving ctx
        del logits_buf, loss_chunk_buf, h_safe_buf

        ctx.reduction = reduction
        ctx.ignore_index = int(ignore_index)
        ctx.chunk_size = chunk_cap
        ctx.require_triton = bool(require_triton)
        ctx.hidden_dtype = hidden.dtype
        ctx.weight_dtype = weight.dtype
        ctx.inline_bwd = inline_bwd
        ctx.dw_unscale = float(n_chunks) if compute_dtype == torch.float16 else 1.0

        if reduction == "none":
            assert all_losses is not None
            if need_any_grad:
                ctx.save_for_backward(h_flat, w_mat, t_flat, all_lse, valid_all)
            return all_losses

        assert total_loss is not None
        if reduction == "mean":
            valid_count = valid_all.sum().clamp_min(1).to(torch.float32)
            inv_denom = torch.reciprocal(valid_count)
            loss_out = total_loss * inv_denom
        else:
            inv_denom = torch.ones((), device=h_flat.device, dtype=torch.float32)
            loss_out = total_loss

        if inline_bwd:
            ctx.save_for_backward(d_hidden, d_weight, inv_denom)
        return loss_out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        need_dh = bool(ctx.needs_input_grad[0])
        need_dw = bool(ctx.needs_input_grad[1])
        if not (need_dh or need_dw):
            return (None,) * 9

        if ctx.inline_bwd:
            d_hidden, d_weight, inv_denom = ctx.saved_tensors
            eff_scale = grad_out.to(torch.float32) * inv_denom
            dh_out = None
            if need_dh and d_hidden is not None:
                dh_out = _scale_grad_inplace_or_cast(d_hidden, eff_scale, ctx.hidden_dtype)
            dw_out = None
            if need_dw and d_weight is not None:
                dw_scale = eff_scale * ctx.dw_unscale
                dw_out = _scale_grad_inplace_or_cast(d_weight, dw_scale, ctx.weight_dtype)
            return dh_out, dw_out, None, None, None, None, None, None, None

        # reduction == "none": 1-pass chunked backward using saved FP32 LSE
        h_flat, w_mat, t_flat, all_lse, valid_all = ctx.saved_tensors
        N, D = h_flat.shape
        V = w_mat.shape[0]
        compute_dtype = h_flat.dtype
        g_flat = grad_out.reshape(-1).contiguous()
        chunk_cap = min(N, int(ctx.chunk_size))

        logits_buf = torch.empty((chunk_cap, V), device=h_flat.device, dtype=compute_dtype)
        h_safe_buf = (
            torch.empty((chunk_cap, D), device=h_flat.device, dtype=compute_dtype)
            if need_dw
            else None
        )
        zero_scalar = (
            torch.zeros((), device=h_flat.device, dtype=compute_dtype)
            if h_safe_buf is not None
            else None
        )
        d_hidden = (
            torch.empty((N, D), device=h_flat.device, dtype=compute_dtype)
            if need_dh
            else None
        )
        n_chunks = (N + chunk_cap - 1) // chunk_cap
        dw_alpha = (1.0 / n_chunks) if compute_dtype == torch.float16 else 1.0
        d_weight = (
            torch.empty((V, D), device=h_flat.device, dtype=compute_dtype)
            if need_dw
            else None
        )

        w_t = w_mat.t()
        for start in range(0, N, chunk_cap):
            end = min(start + chunk_cap, N)
            m = end - start
            h_c = h_flat[start:end]
            t_c = t_flat[start:end]
            lse_c = all_lse[start:end]
            g_c = g_flat[start:end]
            logits_c = logits_buf[:m]

            if h_safe_buf is not None and zero_scalar is not None:
                h_gemm = h_safe_buf[:m]
                torch.where(valid_all[start:end, None], h_c, zero_scalar, out=h_gemm)
            else:
                h_gemm = h_c

            torch.mm(h_gemm, w_t, out=logits_c)
            _run_ce_bwd_from_lse_inplace(
                logits_c,
                t_c,
                lse_c,
                g_c,
                ctx.ignore_index,
                require_triton=ctx.require_triton,
            )
            if d_hidden is not None:
                torch.mm(logits_c, w_mat, out=d_hidden[start:end])
            if d_weight is not None:
                _accumulate_dw_chunk(
                    d_weight,
                    logits_c,
                    h_gemm,
                    is_first=(start == 0),
                    dw_alpha=dw_alpha,
                )

        dh_out = d_hidden.to(ctx.hidden_dtype) if d_hidden is not None else None
        if d_weight is not None:
            if dw_alpha != 1.0:
                unscale = torch.tensor(float(n_chunks), device=d_weight.device, dtype=torch.float32)
                dw_out = _scale_fp16_striped(d_weight, unscale, ctx.weight_dtype)
            else:
                dw_out = d_weight.to(ctx.weight_dtype)
        else:
            dw_out = None
        return dh_out, dw_out, None, None, None, None, None, None, None


def fused_chunked_linear_cross_entropy(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    ignore_index: int = -1,
    reduction: str = "mean",
    chunk_size: int = 1024,
    require_triton: bool = False,
    fp8_mode: str | None = None,
    require_fp8: bool = False,
) -> torch.Tensor:
    """Compute fused chunked linear cross entropy with zero atomics (BF16 or hybrid/full FP8).

    Args:
        hidden: Hidden states of shape ``[..., D]`` (BF16/FP16/FP32).
        weight: Classifier weight ``[V, D]`` (BF16/FP16/FP32).
        targets: Target token indices of shape ``[...]``.
        ignore_index: Label index ignored in loss and gradients.
        reduction: ``"mean"``, ``"sum"``, or ``"none"``.
        chunk_size: Token chunk size (1024 => 128 MiB scratchpad at V=65536 BF16).
        require_triton: Fail closed if Triton CUDA kernel cannot execute.
        fp8_mode: ``auto|0|hybrid|full`` (defaults to ``FUSED_CHUNKED_CE_FP8`` env).
        require_fp8: Fail closed if FP8 path cannot execute when requested.
    """
    orig_shape = targets.shape
    D = hidden.size(-1)
    if hidden.shape[:-1] != orig_shape:
        raise ValueError(
            f"hidden leading dims {tuple(hidden.shape[:-1])} != targets shape {tuple(orig_shape)}"
        )
    hidden_2d = hidden.reshape(-1, D)
    targets_1d = targets.reshape(-1)
    out = _FusedChunkedLinearCEFunction.apply(
        hidden_2d,
        weight,
        targets_1d,
        int(ignore_index),
        str(reduction),
        int(chunk_size),
        bool(require_triton),
        fp8_mode,
        bool(require_fp8),
    )
    if reduction == "none":
        return out.reshape(orig_shape)
    return out


def _run_inline_mean_head(
    h_flat: torch.Tensor,
    t_flat: torch.Tensor,
    w_mat: torch.Tensor,
    w_t: torch.Tensor,
    logits_buf: torch.Tensor,
    loss_chunk_buf: torch.Tensor,
    h_safe_buf: torch.Tensor | None,
    zero_scalar: torch.Tensor | None,
    *,
    ignore_index: int,
    chunk_cap: int,
    need_dh: bool,
    need_dw: bool,
    require_triton: bool,
    grad_scale: torch.Tensor | None = None,
    d_weight_out: torch.Tensor | None = None,
    d_weight_accum_into_existing: bool = False,
):
    N, D = h_flat.shape
    V = w_mat.shape[0]
    compute_dtype = h_flat.dtype
    inline_bwd = need_dh or need_dw
    valid_all = (t_flat != ignore_index) & (t_flat >= 0) & (t_flat < V)
    d_hidden = (
        torch.empty((N, D), device=h_flat.device, dtype=compute_dtype)
        if need_dh
        else None
    )
    n_chunks = (N + chunk_cap - 1) // chunk_cap
    dw_alpha = (1.0 / n_chunks) if compute_dtype == torch.float16 else 1.0
    if need_dw:
        d_weight = (
            d_weight_out
            if d_weight_out is not None
            else torch.empty((V, D), device=h_flat.device, dtype=compute_dtype)
        )
    else:
        d_weight = None
    total_loss = torch.zeros((), device=h_flat.device, dtype=torch.float32)

    for start in range(0, N, chunk_cap):
        end = min(start + chunk_cap, N)
        m = end - start
        h_c = h_flat[start:end]
        t_c = t_flat[start:end]
        logits_c = logits_buf[:m]
        loss_c = loss_chunk_buf[:m]
        if h_safe_buf is not None and zero_scalar is not None and need_dw:
            h_gemm = h_safe_buf[:m]
            torch.where(valid_all[start:end, None], h_c, zero_scalar, out=h_gemm)
        else:
            h_gemm = h_c

        torch.mm(h_gemm, w_t, out=logits_c)
        _run_ce_inplace(
            logits_c,
            t_c,
            loss_c,
            None,
            ignore_index,
            compute_grad=inline_bwd,
            store_lse=False,
            require_triton=require_triton,
            grad_scale=grad_scale,
        )
        total_loss.add_(loss_c.sum())
        if inline_bwd:
            if d_hidden is not None:
                torch.mm(logits_c, w_mat, out=d_hidden[start:end])
            if d_weight is not None:
                _accumulate_dw_chunk(
                    d_weight,
                    logits_c,
                    h_gemm,
                    is_first=(start == 0 and not d_weight_accum_into_existing),
                    dw_alpha=dw_alpha,
                )

    valid_count = valid_all.sum().clamp_min(1).to(torch.float32)
    inv_denom = torch.reciprocal(valid_count)
    loss_out = total_loss * inv_denom
    dw_unscale = float(n_chunks) if compute_dtype == torch.float16 else 1.0
    return loss_out, d_hidden, d_weight, inv_denom, dw_unscale


class _FusedChunkedMainMTPCEFunction(torch.autograd.Function):
    """Joint Main + MTP fused chunked linear CE sharing one logits scratchpad and
    combining dw_main/dw_mtp in a single in-place Triton pass during backward.

    Preserves the exact `(main_loss, mtp_loss)` return contract while eliminating
    two 160 MiB temporary dw allocations and one 480 MiB AccumulateGrad add_ pass.
    """

    @staticmethod
    def forward(
        ctx,
        main_hidden: torch.Tensor,
        mtp_hidden: torch.Tensor,
        weight: torch.Tensor,
        main_targets: torch.Tensor,
        mtp_targets: torch.Tensor,
        ignore_index: int,
        chunk_size: int,
        require_triton: bool,
        fp8_mode: str | None = None,
        require_fp8: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ctx.set_materialize_grads(False)
        compute_dtype = main_hidden.dtype
        if compute_dtype not in (torch.bfloat16, torch.float16, torch.float32):
            raise TypeError(f"Unsupported hidden dtype={compute_dtype}")
        N1, D = main_hidden.shape
        N2, D2 = mtp_hidden.shape
        V, Dw = weight.shape
        if D != Dw or D2 != Dw or main_targets.numel() != N1 or mtp_targets.numel() != N2:
            raise ValueError("Main/MTP shape mismatch in fused_chunked_main_mtp_linear_cross_entropy")

        h1 = main_hidden.contiguous()
        h2 = (
            mtp_hidden.contiguous()
            if mtp_hidden.dtype == compute_dtype
            else mtp_hidden.to(compute_dtype).contiguous()
        )
        w_mat = (
            weight.contiguous()
            if weight.dtype == compute_dtype
            else weight.to(compute_dtype).contiguous()
        )
        t1 = main_targets.contiguous()
        t2 = mtp_targets.contiguous()
        if t1.dtype not in (torch.int64, torch.int32):
            t1 = t1.to(torch.int64)
        if t2.dtype not in (torch.int64, torch.int32):
            t2 = t2.to(torch.int64)

        need_dh1 = bool(ctx.needs_input_grad[0])
        need_dh2 = bool(ctx.needs_input_grad[1])
        need_dw = bool(ctx.needs_input_grad[2])

        eff_fp8_mode = resolve_fp8_ce_mode(fp8_mode)
        if eff_fp8_mode != "0":
            fp8_ok, fp8_reason = _check_fp8_ce_eligibility(
                h1, w_mat, "mean", fp8_mode=eff_fp8_mode
            )
            sm120_fwd_req = os.environ.get("SM120_FP8_CE_FWD", "0").strip() == "1"
            if fp8_ok and (need_dh1 or need_dh2 or need_dw or eff_fp8_mode == "full" or sm120_fwd_req):
                fp8_fwd = (eff_fp8_mode == "full")
                ws = _prepare_fp8_ce_workspace(
                    w_mat,
                    max_n=max(N1, N2),
                    chunk_size=chunk_size,
                    fp8_fwd=fp8_fwd,
                    need_dh=bool(need_dh1 or need_dh2),
                    need_dw=bool(need_dw),
                    need_dh_pad=True,
                )
                w_t = w_mat.t()
                v1_mask = (t1 != ignore_index) & (t1 >= 0) & (t1 < V)
                v2_mask = (t2 != ignore_index) & (t2 >= 0) & (t2 < V)
                l1, dh1, dw1, inv1, unscale1 = _fp8_run_head_inline(
                    h1, t1, v1_mask, ws["w_fp8"], w_t,
                    h_q=ws["h_q"], g_q=ws["g_q"],
                    logits_buf=ws["logits_buf"], lse_buf=ws["lse_buf"], loss_chunk_buf=ws["loss_chunk_buf"],
                    h_safe_buf=ws["h_safe_buf"], zero_scalar=ws["zero_scalar"],
                    drow_buf=ws["drow_buf"], dcol_flat=ws["dcol_flat"],
                    hrow_buf=ws["hrow_buf"], hcol_flat=ws["hcol_flat"], dh_pad_buf=ws["dh_pad_buf"],
                    ignore_index=ignore_index, chunk_cap=ws["chunk_cap"], fp8_fwd=fp8_fwd,
                    need_dh=need_dh1, need_dw=need_dw,
                    dgrad_split_acc=ws["dgrad_sacc"], wgrad_split_acc=ws["wgrad_sacc"],
                    sm120_ce=ws.get("sm120_ce"),
                )
                l2, dh2, dw2, inv2, unscale2 = _fp8_run_head_inline(
                    h2, t2, v2_mask, ws["w_fp8"], w_t,
                    h_q=ws["h_q"], g_q=ws["g_q"],
                    logits_buf=ws["logits_buf"], lse_buf=ws["lse_buf"], loss_chunk_buf=ws["loss_chunk_buf"],
                    h_safe_buf=ws["h_safe_buf"], zero_scalar=ws["zero_scalar"],
                    drow_buf=ws["drow_buf"], dcol_flat=ws["dcol_flat"],
                    hrow_buf=ws["hrow_buf"], hcol_flat=ws["hcol_flat"], dh_pad_buf=ws["dh_pad_buf"],
                    ignore_index=ignore_index, chunk_cap=ws["chunk_cap"], fp8_fwd=fp8_fwd,
                    need_dh=need_dh2, need_dw=need_dw,
                    dgrad_split_acc=ws["dgrad_sacc"], wgrad_split_acc=ws["wgrad_sacc"],
                    sm120_ce=ws.get("sm120_ce"),
                )
                _release_fp8_ce_workspace(ws)
                del ws
                ctx.save_for_backward(dh1, dw1, inv1, dh2, dw2, inv2)
                ctx.h1_dtype = main_hidden.dtype
                ctx.h2_dtype = mtp_hidden.dtype
                ctx.w_dtype = weight.dtype
                ctx.unscale1 = unscale1
                ctx.unscale2 = unscale2
                _FUSED_CHUNKED_CE_STATS["main_mtp_fused_hits"] += 1
                _FUSED_CHUNKED_CE_STATS["fp8_full_hits" if fp8_fwd else "fp8_hybrid_hits"] += 1
                return l1, l2
            elif not fp8_ok:
                if require_fp8:
                    raise RuntimeError(
                        f"FUSED_CHUNKED_CE_REQUIRE_FP8=1 but FP8 Main+MTP CE cannot run ({fp8_reason})"
                    )
                _FUSED_CHUNKED_CE_STATS["fp8_fallback_hits"] += 1
                _FUSED_CHUNKED_CE_STATS["last_fallback_reason"] = str(fp8_reason)

        chunk_cap = min(max(N1, N2), max(1, int(chunk_size)))
        logits_buf = torch.empty((chunk_cap, V), device=h1.device, dtype=compute_dtype)
        loss_chunk_buf = torch.empty((chunk_cap,), device=h1.device, dtype=torch.float32)
        h_safe_buf = (
            torch.empty((chunk_cap, D), device=h1.device, dtype=compute_dtype)
            if need_dw
            else None
        )
        zero_scalar = (
            torch.zeros((), device=h1.device, dtype=compute_dtype)
            if h_safe_buf is not None
            else None
        )
        w_t = w_mat.t()

        l1, dh1, dw1, inv1, unscale1 = _run_inline_mean_head(
            h1, t1, w_mat, w_t, logits_buf, loss_chunk_buf, h_safe_buf, zero_scalar,
            ignore_index=ignore_index, chunk_cap=min(N1, chunk_cap),
            need_dh=need_dh1, need_dw=need_dw, require_triton=require_triton,
        )
        l2, dh2, dw2, inv2, unscale2 = _run_inline_mean_head(
            h2, t2, w_mat, w_t, logits_buf, loss_chunk_buf, h_safe_buf, zero_scalar,
            ignore_index=ignore_index, chunk_cap=min(N2, chunk_cap),
            need_dh=need_dh2, need_dw=need_dw, require_triton=require_triton,
        )
        del logits_buf, loss_chunk_buf, h_safe_buf

        ctx.save_for_backward(dh1, dw1, inv1, dh2, dw2, inv2)
        ctx.h1_dtype = main_hidden.dtype
        ctx.h2_dtype = mtp_hidden.dtype
        ctx.w_dtype = weight.dtype
        ctx.unscale1 = unscale1
        ctx.unscale2 = unscale2
        _FUSED_CHUNKED_CE_STATS["main_mtp_fused_hits"] += 1
        return l1, l2

    @staticmethod
    def backward(ctx, grad_main: torch.Tensor | None, grad_mtp: torch.Tensor | None):
        dh1, dw1, inv1, dh2, dw2, inv2 = ctx.saved_tensors
        need_dh1 = bool(ctx.needs_input_grad[0])
        need_dh2 = bool(ctx.needs_input_grad[1])
        need_dw = bool(ctx.needs_input_grad[2])

        eff1 = None if grad_main is None else (grad_main.to(torch.float32) * inv1)
        eff2 = None if grad_mtp is None else (grad_mtp.to(torch.float32) * inv2)

        dh1_out = (
            _scale_grad_inplace_or_cast(dh1, eff1, ctx.h1_dtype)
            if (need_dh1 and dh1 is not None and eff1 is not None)
            else None
        )
        dh2_out = (
            _scale_grad_inplace_or_cast(dh2, eff2, ctx.h2_dtype)
            if (need_dh2 and dh2 is not None and eff2 is not None)
            else None
        )

        dw_out = None
        if need_dw:
            if eff1 is not None and eff2 is not None and dw1 is not None and dw2 is not None:
                dw_out = _combine_scaled_dw_inplace(
                    dw1, dw2, eff1 * ctx.unscale1, eff2 * ctx.unscale2, ctx.w_dtype
                )
            elif eff1 is not None and dw1 is not None:
                dw_out = _scale_grad_inplace_or_cast(dw1, eff1 * ctx.unscale1, ctx.w_dtype)
            elif eff2 is not None and dw2 is not None:
                dw_out = _scale_grad_inplace_or_cast(dw2, eff2 * ctx.unscale2, ctx.w_dtype)

        return dh1_out, dh2_out, dw_out, None, None, None, None, None, None, None


def fused_chunked_main_mtp_linear_cross_entropy(
    main_hidden: torch.Tensor,
    main_targets: torch.Tensor,
    mtp_hidden: torch.Tensor,
    mtp_targets: torch.Tensor,
    weight: torch.Tensor,
    *,
    ignore_index: int = -1,
    chunk_size: int = 1024,
    require_triton: bool = False,
    fp8_mode: str | None = None,
    require_fp8: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    D = main_hidden.size(-1)
    return _FusedChunkedMainMTPCEFunction.apply(
        main_hidden.reshape(-1, D),
        mtp_hidden.reshape(-1, D),
        weight,
        main_targets.reshape(-1),
        mtp_targets.reshape(-1),
        int(ignore_index),
        int(chunk_size),
        bool(require_triton),
        fp8_mode,
        bool(require_fp8),
    )


class _FusedChunkedMainMTPCombinedCEFunction(torch.autograd.Function):
    """Joint Main + MTP fused chunked linear CE with a single shared ``dw_shared`` buffer.

    For BF16/FP32 when ``combined_loss = main_loss + mtp_loss_weight * mtp_loss``:
      - Head 1 accumulates ``dw_shared = dw1`` at O(1) magnitude (no extra scale).
      - Head 2 scales ``(p - 1_y)`` in-register inside ``_fused_ce_inplace_kernel`` by
        ``scale2 = mtp_loss_weight * (valid_1 / valid_2)`` (GPU scalar, zero host sync)
        and accumulates directly into the SAME ``dw_shared`` via cuBLAS ``addmm(beta=1)``.
      - Backward multiplies ``dh1``, ``dh2_scaled``, and ``dw_shared`` by one shared
        ``eff = grad_combined * (1 / valid_1)``, eliminating the second 160 MiB ``dw2``
        allocation and the 480 MiB ``_combine_scaled_dw_inplace_kernel`` HBM round-trip.
    """

    @staticmethod
    def forward(
        ctx,
        main_hidden: torch.Tensor,
        mtp_hidden: torch.Tensor,
        weight: torch.Tensor,
        main_targets: torch.Tensor,
        mtp_targets: torch.Tensor,
        mtp_loss_weight: float,
        ignore_index: int,
        chunk_size: int,
        require_triton: bool,
        fp8_mode: str | None = None,
        require_fp8: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ctx.set_materialize_grads(False)
        compute_dtype = main_hidden.dtype
        if compute_dtype not in (torch.bfloat16, torch.float16, torch.float32):
            raise TypeError(f"Unsupported hidden dtype={compute_dtype}")
        N1, D = main_hidden.shape
        N2, D2 = mtp_hidden.shape
        V, Dw = weight.shape
        if D != Dw or D2 != Dw or main_targets.numel() != N1 or mtp_targets.numel() != N2:
            raise ValueError(
                "Main/MTP shape mismatch in fused_chunked_main_mtp_combined_linear_cross_entropy"
            )

        h1 = main_hidden.contiguous()
        h2 = (
            mtp_hidden.contiguous()
            if mtp_hidden.dtype == compute_dtype
            else mtp_hidden.to(compute_dtype).contiguous()
        )
        w_mat = (
            weight.contiguous()
            if weight.dtype == compute_dtype
            else weight.to(compute_dtype).contiguous()
        )
        t1 = main_targets.contiguous()
        t2 = mtp_targets.contiguous()
        if t1.dtype not in (torch.int64, torch.int32):
            t1 = t1.to(torch.int64)
        if t2.dtype not in (torch.int64, torch.int32):
            t2 = t2.to(torch.int64)

        need_dh1 = bool(ctx.needs_input_grad[0])
        need_dh2 = bool(ctx.needs_input_grad[1])
        need_dw = bool(ctx.needs_input_grad[2])

        eff_fp8_mode = resolve_fp8_ce_mode(fp8_mode)
        if eff_fp8_mode != "0":
            fp8_ok, fp8_reason = _check_fp8_ce_eligibility(
                h1, w_mat, "mean", fp8_mode=eff_fp8_mode
            )
            sm120_fwd_req = os.environ.get("SM120_FP8_CE_FWD", "0").strip() == "1"
            if fp8_ok and (need_dh1 or need_dh2 or need_dw or eff_fp8_mode == "full" or sm120_fwd_req):
                fp8_fwd = (eff_fp8_mode == "full")
                ws = _prepare_fp8_ce_workspace(
                    w_mat,
                    max_n=max(N1, N2),
                    chunk_size=chunk_size,
                    fp8_fwd=fp8_fwd,
                    need_dh=bool(need_dh1 or need_dh2),
                    need_dw=bool(need_dw),
                    need_dh_pad=True,
                )
                w_t = w_mat.t()
                v1_mask = (t1 != ignore_index) & (t1 >= 0) & (t1 < V)
                v2_mask = (t2 != ignore_index) & (t2 >= 0) & (t2 < V)
                v1_cnt = v1_mask.sum().clamp_min(1).to(torch.float32)
                v2_cnt = v2_mask.sum().clamp_min(1).to(torch.float32)
                scale2 = (v1_cnt / v2_cnt) * float(mtp_loss_weight)

                l1, dh1, dw_shared, inv1, _ = _fp8_run_head_inline(
                    h1, t1, v1_mask, ws["w_fp8"], w_t,
                    h_q=ws["h_q"], g_q=ws["g_q"],
                    logits_buf=ws["logits_buf"], lse_buf=ws["lse_buf"], loss_chunk_buf=ws["loss_chunk_buf"],
                    h_safe_buf=ws["h_safe_buf"], zero_scalar=ws["zero_scalar"],
                    drow_buf=ws["drow_buf"], dcol_flat=ws["dcol_flat"],
                    hrow_buf=ws["hrow_buf"], hcol_flat=ws["hcol_flat"], dh_pad_buf=ws["dh_pad_buf"],
                    ignore_index=ignore_index, chunk_cap=ws["chunk_cap"], fp8_fwd=fp8_fwd,
                    need_dh=need_dh1, need_dw=need_dw,
                    dgrad_split_acc=ws["dgrad_sacc"], wgrad_split_acc=ws["wgrad_sacc"],
                    head_scale=1.0, d_weight_out=None, d_weight_accum_into_existing=False,
                    sm120_ce=ws.get("sm120_ce"),
                )
                l2, dh2, dw_shared, _inv2, _ = _fp8_run_head_inline(
                    h2, t2, v2_mask, ws["w_fp8"], w_t,
                    h_q=ws["h_q"], g_q=ws["g_q"],
                    logits_buf=ws["logits_buf"], lse_buf=ws["lse_buf"], loss_chunk_buf=ws["loss_chunk_buf"],
                    h_safe_buf=ws["h_safe_buf"], zero_scalar=ws["zero_scalar"],
                    drow_buf=ws["drow_buf"], dcol_flat=ws["dcol_flat"],
                    hrow_buf=ws["hrow_buf"], hcol_flat=ws["hcol_flat"], dh_pad_buf=ws["dh_pad_buf"],
                    ignore_index=ignore_index, chunk_cap=ws["chunk_cap"], fp8_fwd=fp8_fwd,
                    need_dh=need_dh2, need_dw=need_dw,
                    dgrad_split_acc=ws["dgrad_sacc"], wgrad_split_acc=ws["wgrad_sacc"],
                    head_scale=scale2, d_weight_out=dw_shared, d_weight_accum_into_existing=(dw_shared is not None),
                    sm120_ce=ws.get("sm120_ce"),
                )
                _release_fp8_ce_workspace(ws)
                del ws
                ctx.save_for_backward(dh1, dh2, dw_shared, inv1)
                ctx.use_shared_dw = True
                ctx.h1_dtype = main_hidden.dtype
                ctx.h2_dtype = mtp_hidden.dtype
                ctx.w_dtype = weight.dtype
                ctx.mtp_loss_weight = float(mtp_loss_weight)
                _FUSED_CHUNKED_CE_STATS["main_mtp_fused_hits"] += 1
                _FUSED_CHUNKED_CE_STATS["main_mtp_shared_dw_hits"] += 1
                _FUSED_CHUNKED_CE_STATS["fp8_full_hits" if fp8_fwd else "fp8_hybrid_hits"] += 1
                combined = l1 + float(mtp_loss_weight) * l2
                ctx.mark_non_differentiable(l1, l2)
                return combined, l1.detach(), l2.detach()
            elif not fp8_ok:
                if require_fp8:
                    raise RuntimeError(
                        f"FUSED_CHUNKED_CE_REQUIRE_FP8=1 but FP8 Main+MTP Combined CE cannot run ({fp8_reason})"
                    )
                _FUSED_CHUNKED_CE_STATS["fp8_fallback_hits"] += 1
                _FUSED_CHUNKED_CE_STATS["last_fallback_reason"] = str(fp8_reason)

        chunk_cap = min(max(N1, N2), max(1, int(chunk_size)))
        logits_buf = torch.empty((chunk_cap, V), device=h1.device, dtype=compute_dtype)
        loss_chunk_buf = torch.empty((chunk_cap,), device=h1.device, dtype=torch.float32)
        h_safe_buf = (
            torch.empty((chunk_cap, D), device=h1.device, dtype=compute_dtype)
            if need_dw
            else None
        )
        zero_scalar = (
            torch.zeros((), device=h1.device, dtype=compute_dtype)
            if h_safe_buf is not None
            else None
        )
        w_t = w_mat.t()

        # Single shared dw path for BF16/FP32 (full 8-bit exponent prevents any underflow/overflow).
        # FP16 stays on the 2-buffer path to avoid subnormal/overflow risk when valid_1 != valid_2.
        use_shared_dw = compute_dtype in (torch.bfloat16, torch.float32)
        if use_shared_dw:
            v1_cnt = (
                ((t1 != ignore_index) & (t1 >= 0) & (t1 < V))
                .sum()
                .clamp_min(1)
                .to(torch.float32)
            )
            v2_cnt = (
                ((t2 != ignore_index) & (t2 >= 0) & (t2 < V))
                .sum()
                .clamp_min(1)
                .to(torch.float32)
            )
            scale2 = (v1_cnt / v2_cnt) * float(mtp_loss_weight)

            l1, dh1, dw_shared, inv1, _ = _run_inline_mean_head(
                h1, t1, w_mat, w_t, logits_buf, loss_chunk_buf, h_safe_buf, zero_scalar,
                ignore_index=ignore_index, chunk_cap=min(N1, chunk_cap),
                need_dh=need_dh1, need_dw=need_dw, require_triton=require_triton,
                grad_scale=None,
                d_weight_out=None,
                d_weight_accum_into_existing=False,
            )
            l2, dh2, dw_shared, _inv2, _ = _run_inline_mean_head(
                h2, t2, w_mat, w_t, logits_buf, loss_chunk_buf, h_safe_buf, zero_scalar,
                ignore_index=ignore_index, chunk_cap=min(N2, chunk_cap),
                need_dh=need_dh2, need_dw=need_dw, require_triton=require_triton,
                grad_scale=scale2,
                d_weight_out=dw_shared,
                d_weight_accum_into_existing=(dw_shared is not None),
            )
            del logits_buf, loss_chunk_buf, h_safe_buf
            ctx.save_for_backward(dh1, dh2, dw_shared, inv1)
            ctx.use_shared_dw = True
            ctx.h1_dtype = main_hidden.dtype
            ctx.h2_dtype = mtp_hidden.dtype
            ctx.w_dtype = weight.dtype
            ctx.mtp_loss_weight = float(mtp_loss_weight)
            _FUSED_CHUNKED_CE_STATS["main_mtp_fused_hits"] += 1
            _FUSED_CHUNKED_CE_STATS["main_mtp_shared_dw_hits"] += 1
        else:
            l1, dh1, dw1, inv1, unscale1 = _run_inline_mean_head(
                h1, t1, w_mat, w_t, logits_buf, loss_chunk_buf, h_safe_buf, zero_scalar,
                ignore_index=ignore_index, chunk_cap=min(N1, chunk_cap),
                need_dh=need_dh1, need_dw=need_dw, require_triton=require_triton,
            )
            l2, dh2, dw2, inv2, unscale2 = _run_inline_mean_head(
                h2, t2, w_mat, w_t, logits_buf, loss_chunk_buf, h_safe_buf, zero_scalar,
                ignore_index=ignore_index, chunk_cap=min(N2, chunk_cap),
                need_dh=need_dh2, need_dw=need_dw, require_triton=require_triton,
            )
            del logits_buf, loss_chunk_buf, h_safe_buf
            ctx.save_for_backward(dh1, dw1, inv1, dh2, dw2, inv2)
            ctx.use_shared_dw = False
            ctx.h1_dtype = main_hidden.dtype
            ctx.h2_dtype = mtp_hidden.dtype
            ctx.w_dtype = weight.dtype
            ctx.mtp_loss_weight = float(mtp_loss_weight)
            ctx.unscale1 = unscale1
            ctx.unscale2 = unscale2
            _FUSED_CHUNKED_CE_STATS["main_mtp_fused_hits"] += 1

        combined = l1 + float(mtp_loss_weight) * l2
        ctx.mark_non_differentiable(l1, l2)
        return combined, l1.detach(), l2.detach()

    @staticmethod
    def backward(ctx, grad_combined: torch.Tensor | None, _grad_l1=None, _grad_l2=None):
        if grad_combined is None:
            return (None,) * 11
        need_dh1 = bool(ctx.needs_input_grad[0])
        need_dh2 = bool(ctx.needs_input_grad[1])
        need_dw = bool(ctx.needs_input_grad[2])

        if ctx.use_shared_dw:
            dh1, dh2, dw_shared, inv1 = ctx.saved_tensors
            eff = grad_combined.to(torch.float32) * inv1
            dh1_out = (
                _scale_grad_inplace_or_cast(dh1, eff, ctx.h1_dtype)
                if (need_dh1 and dh1 is not None)
                else None
            )
            dh2_out = (
                _scale_grad_inplace_or_cast(dh2, eff, ctx.h2_dtype)
                if (need_dh2 and dh2 is not None)
                else None
            )
            dw_out = (
                _scale_grad_inplace_or_cast(dw_shared, eff, ctx.w_dtype)
                if (need_dw and dw_shared is not None)
                else None
            )
            return dh1_out, dh2_out, dw_out, None, None, None, None, None, None, None, None

        dh1, dw1, inv1, dh2, dw2, inv2 = ctx.saved_tensors
        eff1 = grad_combined.to(torch.float32) * inv1
        eff2 = (grad_combined.to(torch.float32) * ctx.mtp_loss_weight) * inv2
        dh1_out = (
            _scale_grad_inplace_or_cast(dh1, eff1, ctx.h1_dtype)
            if (need_dh1 and dh1 is not None)
            else None
        )
        dh2_out = (
            _scale_grad_inplace_or_cast(dh2, eff2, ctx.h2_dtype)
            if (need_dh2 and dh2 is not None)
            else None
        )
        dw_out = None
        if need_dw:
            if dw1 is not None and dw2 is not None:
                dw_out = _combine_scaled_dw_inplace(
                    dw1, dw2, eff1 * ctx.unscale1, eff2 * ctx.unscale2, ctx.w_dtype
                )
            elif dw1 is not None:
                dw_out = _scale_grad_inplace_or_cast(dw1, eff1 * ctx.unscale1, ctx.w_dtype)
            elif dw2 is not None:
                dw_out = _scale_grad_inplace_or_cast(dw2, eff2 * ctx.unscale2, ctx.w_dtype)
        return dh1_out, dh2_out, dw_out, None, None, None, None, None, None, None, None


def fused_chunked_main_mtp_combined_linear_cross_entropy(
    main_hidden: torch.Tensor,
    main_targets: torch.Tensor,
    mtp_hidden: torch.Tensor,
    mtp_targets: torch.Tensor,
    weight: torch.Tensor,
    *,
    mtp_loss_weight: float = 0.1,
    ignore_index: int = -1,
    chunk_size: int = 1024,
    require_triton: bool = False,
    fp8_mode: str | None = None,
    require_fp8: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(combined_loss, main_loss_detached, mtp_loss_detached)`` using one shared ``dw`` buffer."""
    D = main_hidden.size(-1)
    return _FusedChunkedMainMTPCombinedCEFunction.apply(
        main_hidden.reshape(-1, D),
        mtp_hidden.reshape(-1, D),
        weight,
        main_targets.reshape(-1),
        mtp_targets.reshape(-1),
        float(mtp_loss_weight),
        int(ignore_index),
        int(chunk_size),
        bool(require_triton),
        fp8_mode,
        bool(require_fp8),
    )
