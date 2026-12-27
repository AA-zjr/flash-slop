"""Linear Cross Entropy and Main+MTP fused CutCE loss kernels & validation."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from speed.runtime.logging import log_rank0

from .backends import (
    CUTCE_BLOCKMAX_ACTIVE,
    CUTCE_DENSE_IGNORE,
    CUTCE_DENSE_IGNORE_GRAPH_AVAILABLE,
    CUTCE_DENSE_IGNORE_GRAPH_ERROR,
    CUTCE_FILTER_EPS,
    CUTCE_IS_LEGACY_FP32_ATOMIC_OVERLAY,
    CUTCE_SOURCE_KIND,
    CUTCE_ZERO_SPILL_CONFIG,
    CUTCE_ZERO_SPILL_ERROR,
    CUTCE_ZERO_SPILL_PATCHED,
    CUT_CE_VERSION,
    FUSED_CHUNKED_CE_CHUNK_SIZE,
    FUSED_CHUNKED_CE_REQUIRE_FP8,
    FUSED_CHUNKED_CE_REQUIRE_TRITON,
    LOSS_REQUIRE_BACKEND,
    LOSS_VALIDATION_ATOL,
    LOSS_VALIDATION_RTOL,
    USE_CUT_CE,
    USE_FUSED_CHUNKED_CE,
    cutce_call_kwargs,
    dense_ignore_linear_cross_entropy,
    fused_chunked_linear_cross_entropy,
    fused_chunked_main_mtp_combined_linear_cross_entropy,
    fused_chunked_main_mtp_linear_cross_entropy,
    get_fused_chunked_ce_stats,
    is_legacy_cutce_overlay_explicitly_allowed,
    linear_cross_entropy,
    resolve_default_fused_chunked_ce_chunk_size,
    resolve_fp8_ce_mode,
)

_dynamo_disable = getattr(getattr(torch, "_dynamo", None), "disable", lambda fn: fn)


@_dynamo_disable
def safe_chunked_linear_cross_entropy(
    lm_head: Any,
    hidden: torch.Tensor,
    targets: torch.Tensor,
    chunk_size: int = 512,
    ignore_index: int = -1,
    reduction: str = "mean",
) -> torch.Tensor:
    """Fallback CE kept outside torch.compile.

    This still materializes [chunk, vocab] logits, but avoids compiling/autotuning the
    large-vocab CE path. Prefer Liger FLCE or Cut Cross Entropy when available.
    """
    C = hidden.size(-1)
    hidden_flat = hidden.reshape(-1, C)
    targets_flat = targets.reshape(-1)
    valid_count = (targets_flat != ignore_index).sum().clamp_min(1)

    # Accumulate chunk sums in FP32: at T=8192, V=65536 the running sum reaches
    # ~90,900 where BF16 has 1 ULP = 512 (~0.0625-0.14 drift in mean loss).
    total_loss = torch.zeros((), device=hidden_flat.device, dtype=torch.float32)
    n_tokens = hidden_flat.size(0)
    chunk_size = max(1, int(chunk_size))

    for start in range(0, n_tokens, chunk_size):
        end = min(start + chunk_size, n_tokens)
        logits = lm_head(hidden_flat[start:end])
        total_loss = total_loss + F.cross_entropy(
            logits,
            targets_flat[start:end],
            ignore_index=ignore_index,
            reduction="sum",
        ).float()

    if reduction == "sum":
        return total_loss
    if reduction == "mean":
        return total_loss / valid_count.to(torch.float32)
    raise RuntimeError(
        f"Unsupported chunked CE reduction={reduction!r}; expected 'mean' or 'sum'"
    )


def _as_loss_scalar(loss_obj: Any) -> Any:
    """Return scalar loss from backends that may return loss or (loss, ...)."""
    if isinstance(loss_obj, (tuple, list)):
        return loss_obj[0]
    return loss_obj


_LOSS_BACKEND_STATE: dict[str, Any] = {
    "validated": False,
    "active": None,
    "disabled_reason": None,
}

_CUTCE_STATS: dict[str, Any] = {
    "single_hits": 0,
    "main_mtp_hits": 0,
    "dense_ignore_hits": 0,
    "standard_hits": 0,
    "fallback_hits": 0,
    "last_fallback_reason": None,
}


def get_cutce_stats(reset: bool = False) -> dict[str, Any]:
    stats = dict(_CUTCE_STATS)
    stats["source_kind"] = CUTCE_SOURCE_KIND
    stats["version"] = CUT_CE_VERSION
    stats["is_legacy_overlay"] = CUTCE_IS_LEGACY_FP32_ATOMIC_OVERLAY
    stats["block_max_active"] = CUTCE_BLOCKMAX_ACTIVE
    stats["zero_spill_patched"] = CUTCE_ZERO_SPILL_PATCHED
    stats["zero_spill_config"] = CUTCE_ZERO_SPILL_CONFIG
    stats["zero_spill_error"] = CUTCE_ZERO_SPILL_ERROR
    if reset:
        for k in list(_CUTCE_STATS):
            _CUTCE_STATS[k] = None if k == "last_fallback_reason" else 0
    return stats


def get_loss_backend_state() -> dict[str, Any]:
    state = dict(_LOSS_BACKEND_STATE)
    state["cutce"] = get_cutce_stats()
    state["fused_chunked_ce"] = get_fused_chunked_ce_stats()
    return state


def reset_loss_backend_state() -> None:
    _LOSS_BACKEND_STATE["validated"] = False
    _LOSS_BACKEND_STATE["active"] = None
    _LOSS_BACKEND_STATE["disabled_reason"] = None


@_dynamo_disable
def _validate_linear_ce_backend_once(
    model: Any,
    hidden_flat: torch.Tensor,
    targets_flat: torch.Tensor,
    requested_backend: str,
    liger_flce_loss: Any = None,
    ignore_index: int = -1,
    sanity_max: float = 50.0,
) -> None:
    """Validate fused/cut CE against a tiny reference CE before trusting it."""
    if _LOSS_BACKEND_STATE["validated"]:
        return

    weight = model.lm_head.weight

    # With masked/FIM objectives, the beginning of a sequence may be entirely
    # ignore_index. Validate on actual supervised tokens, otherwise reference CE
    # can become NaN and poison the backend decision.
    valid_idx = torch.nonzero(targets_flat != ignore_index, as_tuple=False).flatten()
    if valid_idx.numel() == 0:
        raise RuntimeError(
            "Loss backend validation found zero valid target tokens. Check the dataset loss mask."
        )
    valid_idx = valid_idx[: min(128, valid_idx.numel())]
    h = hidden_flat.index_select(0, valid_idx).detach()
    t = targets_flat.index_select(0, valid_idx).detach()

    # Cut CE backward requires embeddings to be fp16/bf16. Validate with the same dtype
    # that will be used in training, while computing the reference in fp32.
    h_ce = h if h.dtype in (torch.float16, torch.bfloat16) else h.to(torch.bfloat16)
    w_ce = (
        weight
        if weight.dtype in (torch.float16, torch.bfloat16)
        else weight.to(torch.bfloat16)
    )

    with torch.no_grad():
        ref_logits = F.linear(h.float(), weight.float())
        ref = F.cross_entropy(
            ref_logits, t, ignore_index=ignore_index, reduction="mean"
        ).float()
        if (not torch.isfinite(ref)) or ref.item() > sanity_max:
            raise RuntimeError(
                f"Reference CE sanity check failed: ref={ref.item():.4f} > {sanity_max}. "
                "Do not train/backward. Delete incompatible checkpoints or verify tied embedding init."
            )

        requested = str(requested_backend).lower()
        legacy_overlay_blocked = bool(
            CUTCE_IS_LEGACY_FP32_ATOMIC_OVERLAY
            and not is_legacy_cutce_overlay_explicitly_allowed()
        )
        if requested == "auto":
            candidates = ["fused_chunked"]
            if USE_CUT_CE and h_ce.is_cuda and not legacy_overlay_blocked:
                candidates.append("cut")
        elif requested == "cut" and (not h_ce.is_cuda) and (not LOSS_REQUIRE_BACKEND):
            _CUTCE_STATS["fallback_hits"] += 1
            _CUTCE_STATS["last_fallback_reason"] = f"non_cuda_device:{h_ce.device.type}"
            candidates = ["fused_chunked"]
        elif requested == "cut" and legacy_overlay_blocked:
            if LOSS_REQUIRE_BACKEND:
                raise RuntimeError(
                    "LOSS_BACKEND=cut with LOSS_REQUIRE_BACKEND=1 resolved to legacy CutCE 25.1.1 "
                    "FP32-atomic overlay (5.9-7.8x slower backward). Install PyPI "
                    "cut-cross-entropy>=25.9.3, use LOSS_BACKEND=fused_chunked, or set "
                    "CUTCE_ALLOW_LEGACY_OVERLAY=1."
                )
            _CUTCE_STATS["fallback_hits"] += 1
            _CUTCE_STATS["last_fallback_reason"] = "legacy_25.1.1_overlay_rejected"
            log_rank0(
                "⚠️ Rejecting legacy CutCE 25.1.1 FP32-atomic overlay; redirecting to "
                "zero-atomic fused_chunked CE (set CUTCE_ALLOW_LEGACY_OVERLAY=1 to override)."
            )
            candidates = ["fused_chunked"]
        else:
            candidates = [requested]
        failure_reasons: list[str] = []
        for name in candidates:
            try:
                if name == "liger":
                    if liger_flce_loss is None:
                        raise RuntimeError(
                            "Liger FusedLinearCrossEntropyLoss is not available"
                        )
                    cand = _as_loss_scalar(liger_flce_loss(w_ce, h_ce, t)).float()
                elif name == "cut":
                    if not USE_CUT_CE:
                        raise RuntimeError("cut-cross-entropy is not available")
                    if not h_ce.is_cuda:
                        raise RuntimeError(
                            f"cut-cross-entropy Triton kernel requires CUDA, got {h_ce.device}"
                        )
                    kwargs = cutce_call_kwargs(ignore_index, "mean")
                    if (
                        CUTCE_DENSE_IGNORE
                        and CUTCE_DENSE_IGNORE_GRAPH_AVAILABLE
                        and dense_ignore_linear_cross_entropy is not None
                    ):
                        cand = _as_loss_scalar(
                            dense_ignore_linear_cross_entropy(
                                h_ce,
                                w_ce,
                                t,
                                ignore_index=ignore_index,
                                reduction="mean",
                                filter_eps=CUTCE_FILTER_EPS,
                            )
                        ).float()
                    else:
                        cand = _as_loss_scalar(
                            linear_cross_entropy(h_ce, w_ce, t, **kwargs)
                        ).float()
                elif name == "fused_chunked":
                    if not USE_FUSED_CHUNKED_CE:
                        raise RuntimeError("fused_chunked CE is not available")
                    fp8_ce_m = resolve_fp8_ce_mode()
                    cand = fused_chunked_linear_cross_entropy(
                        h_ce,
                        w_ce,
                        t,
                        ignore_index=ignore_index,
                        reduction="mean",
                        chunk_size=resolve_default_fused_chunked_ce_chunk_size(
                            vocab_size=int(w_ce.shape[0]), fp8_mode=fp8_ce_m
                        ),
                        require_triton=FUSED_CHUNKED_CE_REQUIRE_TRITON and h_ce.is_cuda,
                        fp8_mode=fp8_ce_m,
                        require_fp8=False,
                    ).float()
                elif name == "chunked":
                    _LOSS_BACKEND_STATE["active"] = "chunked"
                    _LOSS_BACKEND_STATE["validated"] = True
                    log_rank0("🛟 Loss backend forced to safe chunked CE.")
                    return
                else:
                    raise RuntimeError(f"Unknown LOSS_BACKEND={name!r}")

                diff = (cand - ref).abs()
                tol = torch.maximum(
                    torch.tensor(LOSS_VALIDATION_ATOL, device=ref.device),
                    ref.abs() * LOSS_VALIDATION_RTOL,
                )
                if torch.isfinite(cand) and diff <= tol:
                    _LOSS_BACKEND_STATE["active"] = name
                    _LOSS_BACKEND_STATE["validated"] = True
                    log_rank0(
                        f"✅ Loss backend validated: {name} | ref={ref.item():.4f} | "
                        f"backend={cand.item():.4f} | diff={diff.item():.4f}"
                    )
                    return
                reason = (
                    f"ref={ref.item():.4f} backend={cand.item():.4f} "
                    f"diff={diff.item():.4f} tol={tol.item():.4f}"
                )
                failure_reasons.append(reason)
                log_rank0(f"⚠️ Loss backend rejected: {name} | {reason}")
            except Exception as e:
                failure_reasons.append(repr(e))
                log_rank0(f"⚠️ Loss backend validation failed: {name} | {repr(e)}")

        failure_summary = "; ".join(failure_reasons) or "unknown validation failure"
        if LOSS_REQUIRE_BACKEND:
            raise RuntimeError(
                f"LOSS_REQUIRE_BACKEND=1 but requested backend {requested!r} was not usable: "
                f"{failure_summary}"
            )
        _LOSS_BACKEND_STATE["active"] = "chunked"
        _LOSS_BACKEND_STATE["validated"] = True
        _LOSS_BACKEND_STATE["disabled_reason"] = (
            f"Requested backend {requested!r} failed validation ({failure_summary}); using safe chunked CE."
        )
        log_rank0(f"🛟 {_LOSS_BACKEND_STATE['disabled_reason']}")


@_dynamo_disable
def compute_lm_loss_eager(
    model: Any,
    hidden: torch.Tensor,
    targets: torch.Tensor,
    loss_backend: str = "auto",
    liger_flce_loss: Any = None,
    ignore_index: int = -1,
    sanity_max: float = 50.0,
    reduction: str = "mean",
) -> torch.Tensor:
    """Compute LM loss outside torch.compile."""
    weight = model.lm_head.weight
    hidden_flat = hidden.reshape(-1, hidden.size(-1))
    targets_flat = targets.reshape(-1)

    hidden_ce = (
        hidden_flat
        if hidden_flat.dtype in (torch.float16, torch.bfloat16)
        else hidden_flat.to(torch.bfloat16)
    )
    weight_ce = (
        weight
        if weight.dtype in (torch.float16, torch.bfloat16)
        else weight.to(torch.bfloat16)
    )

    if not _LOSS_BACKEND_STATE["validated"]:
        _validate_linear_ce_backend_once(
            model,
            hidden_ce,
            targets_flat,
            requested_backend=loss_backend,
            liger_flce_loss=liger_flce_loss,
            ignore_index=ignore_index,
            sanity_max=sanity_max,
        )
    active_backend = _LOSS_BACKEND_STATE["active"] or loss_backend

    # 1) Liger fused lm_head + CE. Public examples use: weight, input, target.
    if active_backend == "liger" and liger_flce_loss is not None and reduction == "mean":
        return _as_loss_scalar(liger_flce_loss(weight_ce, hidden_ce, targets_flat))

    # 2) Zero-atomic in-place Fused Chunked Linear CE (cuBLAS / TE FP8 + Triton).
    if active_backend == "fused_chunked" and USE_FUSED_CHUNKED_CE:
        fp8_ce_m = resolve_fp8_ce_mode()
        req_fp8 = FUSED_CHUNKED_CE_REQUIRE_FP8 and hidden_ce.is_cuda and fp8_ce_m != "0"
        eff_chunk = resolve_default_fused_chunked_ce_chunk_size(
            vocab_size=int(weight_ce.shape[0]),
            fp8_mode=fp8_ce_m,
        )
        return fused_chunked_linear_cross_entropy(
            hidden_ce,
            weight_ce,
            targets_flat,
            ignore_index=ignore_index,
            reduction=reduction,
            chunk_size=eff_chunk,
            require_triton=FUSED_CHUNKED_CE_REQUIRE_TRITON and hidden_ce.is_cuda,
            fp8_mode=fp8_ce_m,
            require_fp8=req_fp8,
        )

    # 3) Cut Cross Entropy (Apple CutCE — zero logits materialization).
    if active_backend == "cut" and USE_CUT_CE:
        kwargs = cutce_call_kwargs(ignore_index, reduction)
        _CUTCE_STATS["single_hits"] += 1
        if (
            CUTCE_DENSE_IGNORE
            and CUTCE_DENSE_IGNORE_GRAPH_AVAILABLE
            and dense_ignore_linear_cross_entropy is not None
            and hidden_ce.is_cuda
        ):
            _CUTCE_STATS["dense_ignore_hits"] += 1
            return _as_loss_scalar(
                dense_ignore_linear_cross_entropy(
                    hidden_ce,
                    weight_ce,
                    targets_flat,
                    ignore_index=ignore_index,
                    reduction=reduction,
                    filter_eps=CUTCE_FILTER_EPS,
                )
            )
        _CUTCE_STATS["standard_hits"] += 1
        return _as_loss_scalar(
            linear_cross_entropy(hidden_ce, weight_ce, targets_flat, **kwargs)
        )

    # 4) Last resort: safe chunked CE outside torch.compile.
    return safe_chunked_linear_cross_entropy(
        model.lm_head,
        hidden,
        targets,
        chunk_size=model.config.lm_head_chunk_size,
        ignore_index=ignore_index,
        reduction=reduction,
    )


@_dynamo_disable
def compute_main_mtp_cutce_eager(
    model: Any,
    main_hidden: torch.Tensor,
    main_targets: torch.Tensor,
    mtp_hidden: torch.Tensor,
    mtp_targets: torch.Tensor,
    loss_backend: str = "cut",
    liger_flce_loss: Any = None,
    ignore_index: int = -1,
    sanity_max: float = 50.0,
    dense_ignore_graph: bool = False,
    mtp_loss_weight: float | None = None,
) -> tuple[torch.Tensor, ...]:
    """Fuse main and depth-1 MTP CutCE into one exact per-token reduction.

    When ``mtp_loss_weight`` is provided, returns
    ``(combined_loss, main_loss_detached, mtp_loss_detached)`` and uses the
    single-buffer shared ``dw`` fast path on ``fused_chunked`` (saving 160 MiB
    VRAM and eliminating the separate dw combine kernel). When omitted, returns
    ``(main_loss, mtp_loss)`` for full backward compatibility.
    """
    weight = model.lm_head.weight
    main_hidden_flat = main_hidden.reshape(-1, main_hidden.size(-1))
    mtp_hidden_flat = mtp_hidden.reshape(-1, mtp_hidden.size(-1))
    main_targets_flat = main_targets.reshape(-1)
    mtp_targets_flat = mtp_targets.reshape(-1)

    if main_targets_flat.numel() == 0 or mtp_targets_flat.numel() == 0:
        raise RuntimeError(
            "CUTCE_FUSE_MAIN_MTP=1 requires non-empty main and MTP targets"
        )

    main_hidden_ce = (
        main_hidden_flat
        if main_hidden_flat.dtype in (torch.float16, torch.bfloat16)
        else main_hidden_flat.to(torch.bfloat16)
    )
    mtp_hidden_ce = (
        mtp_hidden_flat
        if mtp_hidden_flat.dtype in (torch.float16, torch.bfloat16)
        else mtp_hidden_flat.to(torch.bfloat16)
    )
    weight_ce = (
        weight
        if weight.dtype in (torch.float16, torch.bfloat16)
        else weight.to(torch.bfloat16)
    )

    if not _LOSS_BACKEND_STATE["validated"]:
        _validate_linear_ce_backend_once(
            model,
            main_hidden_ce,
            main_targets_flat,
            requested_backend=loss_backend,
            liger_flce_loss=liger_flce_loss,
            ignore_index=ignore_index,
            sanity_max=sanity_max,
        )
    active_backend = _LOSS_BACKEND_STATE["active"] or loss_backend
    if active_backend == "fused_chunked" and USE_FUSED_CHUNKED_CE:
        req_triton = FUSED_CHUNKED_CE_REQUIRE_TRITON and main_hidden_ce.is_cuda
        fp8_ce_m = resolve_fp8_ce_mode()
        req_fp8 = FUSED_CHUNKED_CE_REQUIRE_FP8 and main_hidden_ce.is_cuda and fp8_ce_m != "0"
        eff_chunk = resolve_default_fused_chunked_ce_chunk_size(
            vocab_size=int(weight_ce.shape[0]),
            fp8_mode=fp8_ce_m,
        )
        if mtp_loss_weight is not None:
            return fused_chunked_main_mtp_combined_linear_cross_entropy(
                main_hidden_ce,
                main_targets_flat,
                mtp_hidden_ce,
                mtp_targets_flat,
                weight_ce,
                mtp_loss_weight=float(mtp_loss_weight),
                ignore_index=ignore_index,
                chunk_size=eff_chunk,
                require_triton=req_triton,
                fp8_mode=fp8_ce_m,
                require_fp8=req_fp8,
            )
        return fused_chunked_main_mtp_linear_cross_entropy(
            main_hidden_ce,
            main_targets_flat,
            mtp_hidden_ce,
            mtp_targets_flat,
            weight_ce,
            ignore_index=ignore_index,
            chunk_size=eff_chunk,
            require_triton=req_triton,
            fp8_mode=fp8_ce_m,
            require_fp8=req_fp8,
        )
    if active_backend != "cut" or not USE_CUT_CE:
        raise RuntimeError(
            "CUTCE_FUSE_MAIN_MTP=1 requires the validated CutCE or fused_chunked backend; "
            f"active={active_backend!r}"
        )

    combined_hidden = torch.cat((main_hidden_ce, mtp_hidden_ce), dim=0)
    combined_targets = torch.cat((main_targets_flat, mtp_targets_flat), dim=0)
    kwargs = cutce_call_kwargs(ignore_index, "none")
    _CUTCE_STATS["main_mtp_hits"] += 1
    if dense_ignore_graph or CUTCE_DENSE_IGNORE:
        if (
            not CUTCE_DENSE_IGNORE_GRAPH_AVAILABLE
            or dense_ignore_linear_cross_entropy is None
        ):
            raise RuntimeError(
                "Graph-safe dense-ignore CutCE is unavailable: "
                f"{CUTCE_DENSE_IGNORE_GRAPH_ERROR}"
            )
        _CUTCE_STATS["dense_ignore_hits"] += 1
        token_losses = dense_ignore_linear_cross_entropy(
            combined_hidden,
            weight_ce,
            combined_targets,
            ignore_index=ignore_index,
            filter_eps=CUTCE_FILTER_EPS,
            reduction="none",
        ).reshape(-1)
    else:
        _CUTCE_STATS["standard_hits"] += 1
        token_losses = _as_loss_scalar(
            linear_cross_entropy(combined_hidden, weight_ce, combined_targets, **kwargs)
        ).reshape(-1)
    expected_losses = main_targets_flat.numel() + mtp_targets_flat.numel()
    if token_losses.numel() != expected_losses:
        raise RuntimeError(
            "CutCE reduction='none' returned an unexpected shape: "
            f"got={tuple(token_losses.shape)}, expected_tokens={expected_losses}"
        )

    main_rows = main_targets_flat.numel()
    main_valid = main_targets_flat.ne(ignore_index).sum().clamp_min(1)
    mtp_valid = mtp_targets_flat.ne(ignore_index).sum().clamp_min(1)
    token_losses_f32 = token_losses.float()
    main_loss = token_losses_f32[:main_rows].sum() / main_valid.to(torch.float32)
    mtp_loss = token_losses_f32[main_rows:].sum() / mtp_valid.to(torch.float32)
    if mtp_loss_weight is not None:
        return main_loss + float(mtp_loss_weight) * mtp_loss, main_loss.detach(), mtp_loss.detach()
    return main_loss, mtp_loss
