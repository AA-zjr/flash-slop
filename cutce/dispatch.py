"""Loss-backend router: validate once, then dispatch to the selected backend.

Moved verbatim from the former monolithic ``train.py``. This is the optimization
selector; ``train.cutce.native`` remains the reference the candidate backends are
validated against before they are ever trusted with a backward pass.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .native import safe_chunked_linear_cross_entropy
from .triton.cut_cross_entropy import (
    CUTCE_DENSE_IGNORE,
    CUTCE_DENSE_IGNORE_GRAPH_AVAILABLE,
    CUTCE_DENSE_IGNORE_GRAPH_ERROR,
    CUTCE_FILTER_EPS,
    CUT_CE_VERSION,
    LOSS_REQUIRE_BACKEND,
    LOSS_VALIDATION_ATOL,
    LOSS_VALIDATION_RTOL,
    USE_CUT_CE,
    cutce_call_kwargs,
    dense_ignore_linear_cross_entropy,
    linear_cross_entropy,
)


def _as_loss_scalar(loss_obj):
    """Return scalar loss from backends that may return loss or (loss, ...)."""
    if isinstance(loss_obj, (tuple, list)):
        return loss_obj[0]
    return loss_obj


_LOSS_BACKEND_STATE = {
    "validated": False,
    "active": None,
    "disabled_reason": None,
}


@torch._dynamo.disable
def _validate_linear_ce_backend_once(
    model,
    hidden_flat,
    targets_flat,
    requested_backend,
    liger_flce_loss=None,
    ignore_index=-1,
    sanity_max=50.0,
):
    """Validate fused/cut CE against a tiny reference CE before trusting it.

    This catches silent API/order mistakes before a long run.
    Note: run the tiny preflight outside the training process first.
    """
    if _LOSS_BACKEND_STATE["validated"]:
        return

    weight = model.lm_head.weight

    # With masked/FIM objectives, the beginning of a sequence may be entirely
    # ignore_index. Validate on actual supervised tokens, otherwise reference CE
    # can become NaN and poison the backend decision.
    valid_idx = torch.nonzero(targets_flat != ignore_index, as_tuple=False).flatten()
    if valid_idx.numel() == 0:
        raise RuntimeError("Loss backend validation found zero valid target tokens. Check the dataset loss mask.")
    valid_idx = valid_idx[:min(128, valid_idx.numel())]
    h = hidden_flat.index_select(0, valid_idx).detach()
    t = targets_flat.index_select(0, valid_idx).detach()

    # Cut CE backward requires embeddings to be fp16/bf16. Validate with the same dtype
    # that will be used in training, while computing the reference in fp32.
    h_ce = h if h.dtype in (torch.float16, torch.bfloat16) else h.to(torch.bfloat16)
    w_ce = weight if weight.dtype in (torch.float16, torch.bfloat16) else weight.to(torch.bfloat16)

    with torch.no_grad():
        ref_logits = F.linear(h.float(), weight.float())
        ref = F.cross_entropy(ref_logits, t, ignore_index=ignore_index, reduction="mean").float()
        # Backend agreement is not enough: if the reference CE itself is huge, the
        # model weights are unhealthy, usually because a bad tied-weight checkpoint
        # was loaded or embedding/lm_head init scale is wrong. Random init should be
        # near ln(vocab_size) ~= 11.76, and warm-start should usually be lower.
        if (not torch.isfinite(ref)) or ref.item() > sanity_max:
            raise RuntimeError(
                f"Reference CE sanity check failed: ref={ref.item():.4f} > {sanity_max}. "
                "Do not train/backward. Delete incompatible checkpoints or verify tied embedding init."
            )

        # Only validate the backend explicitly requested by config.
        # Never auto-try both Liger and Cut in the same CUDA process.
        requested = str(requested_backend).lower()
        candidates = [requested]
        failure_reasons = []
        for name in candidates:
            try:
                if name == "liger":
                    if liger_flce_loss is None:
                        raise RuntimeError("Liger FusedLinearCrossEntropyLoss is not available")
                    # Public Liger examples use: loss(weight, input, target).
                    cand = _as_loss_scalar(liger_flce_loss(w_ce, h_ce, t)).float()
                elif name == "cut":
                    if not USE_CUT_CE:
                        raise RuntimeError("cut-cross-entropy is not available")
                    kwargs = cutce_call_kwargs(ignore_index, "mean")
                    cand = _as_loss_scalar(linear_cross_entropy(h_ce, w_ce, t, **kwargs)).float()
                elif name == "chunked":
                    _LOSS_BACKEND_STATE["active"] = "chunked"
                    _LOSS_BACKEND_STATE["validated"] = True
                    print("🛟 Loss backend forced to safe chunked CE.")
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
                    print(f"✅ Loss backend validated: {name} | ref={ref.item():.4f} | backend={cand.item():.4f} | diff={diff.item():.4f}")
                    return
                else:
                    reason = (
                        f"ref={ref.item():.4f} backend={cand.item():.4f} "
                        f"diff={diff.item():.4f} tol={tol.item():.4f}"
                    )
                    failure_reasons.append(reason)
                    print(f"⚠️ Loss backend rejected: {name} | {reason}")
            except Exception as e:
                failure_reasons.append(repr(e))
                print(f"⚠️ Loss backend validation failed: {name} | {repr(e)}")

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
        print(f"🛟 {_LOSS_BACKEND_STATE['disabled_reason']}")


@torch._dynamo.disable
def compute_lm_loss_eager(model, hidden, targets, loss_backend="auto", liger_flce_loss=None, ignore_index=-1, sanity_max=50.0, reduction="mean"):
    """Compute LM loss outside torch.compile.

    Fused/Cut CE is called outside torch.compile.
    Cut CE signature: linear_cross_entropy(input_flat, weight, target_flat).
    Liger public examples use: loss(weight, input_flat, target_flat).
    """
    weight = model.lm_head.weight
    hidden_flat = hidden.reshape(-1, hidden.size(-1))
    targets_flat = targets.reshape(-1)

    # Custom fused/cut CE kernels expect fp16/bf16 embeddings in backward. RMSNorm and
    # autocast can leave hidden as fp32, so cast explicitly. Gradients still flow back
    # through the cast to the fp32 master parameters.
    hidden_ce = hidden_flat if hidden_flat.dtype in (torch.float16, torch.bfloat16) else hidden_flat.to(torch.bfloat16)
    weight_ce = weight if weight.dtype in (torch.float16, torch.bfloat16) else weight.to(torch.bfloat16)

    # Validate the explicitly selected backend once. Do not auto-try multiple CUDA kernels.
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

    # 2) Cut Cross Entropy.
    if active_backend == "cut" and USE_CUT_CE:
        kwargs = cutce_call_kwargs(ignore_index, reduction)
        return _as_loss_scalar(linear_cross_entropy(hidden_ce, weight_ce, targets_flat, **kwargs))

    # 3) Last resort: safe chunked CE outside torch.compile.
    return safe_chunked_linear_cross_entropy(
        model.lm_head,
        hidden,
        targets,
        chunk_size=model.config.lm_head_chunk_size,
        ignore_index=ignore_index,
        reduction=reduction,
    )


@torch._dynamo.disable
def compute_main_mtp_cutce_eager(
    model,
    main_hidden,
    main_targets,
    mtp_hidden,
    mtp_targets,
    loss_backend="cut",
    liger_flce_loss=None,
    ignore_index=-1,
    sanity_max=50.0,
    dense_ignore_graph=False,
):
    """Fuse main and depth-1 MTP CutCE into one exact per-token reduction."""
    weight = model.lm_head.weight
    main_hidden_flat = main_hidden.reshape(-1, main_hidden.size(-1))
    mtp_hidden_flat = mtp_hidden.reshape(-1, mtp_hidden.size(-1))
    main_targets_flat = main_targets.reshape(-1)
    mtp_targets_flat = mtp_targets.reshape(-1)

    if main_targets_flat.numel() == 0 or mtp_targets_flat.numel() == 0:
        raise RuntimeError("CUTCE_FUSE_MAIN_MTP=1 requires non-empty main and MTP targets")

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
    if active_backend != "cut" or not USE_CUT_CE:
        raise RuntimeError(
            "CUTCE_FUSE_MAIN_MTP=1 requires the validated CutCE backend; "
            f"active={active_backend!r}"
        )

    combined_hidden = torch.cat((main_hidden_ce, mtp_hidden_ce), dim=0)
    combined_targets = torch.cat((main_targets_flat, mtp_targets_flat), dim=0)
    kwargs = cutce_call_kwargs(ignore_index, "none")
    if dense_ignore_graph or CUTCE_DENSE_IGNORE:
        if not CUTCE_DENSE_IGNORE_GRAPH_AVAILABLE or dense_ignore_linear_cross_entropy is None:
            raise RuntimeError(
                "Graph-safe dense-ignore CutCE is unavailable: "
                f"{CUTCE_DENSE_IGNORE_GRAPH_ERROR}"
            )
        token_losses = dense_ignore_linear_cross_entropy(
            combined_hidden,
            weight_ce,
            combined_targets,
            ignore_index=ignore_index,
            filter_eps=CUTCE_FILTER_EPS,
            reduction="none",
        ).reshape(-1)
    else:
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
    main_loss = token_losses[:main_rows].sum() / main_valid.to(token_losses.dtype)
    mtp_loss = token_losses[main_rows:].sum() / mtp_valid.to(token_losses.dtype)
    return main_loss, mtp_loss


def backend_status() -> dict:
    """Report the resolved loss-backend state for logging/diagnostics."""
    return {
        "validated": bool(_LOSS_BACKEND_STATE["validated"]),
        "active": _LOSS_BACKEND_STATE["active"],
        "disabled_reason": _LOSS_BACKEND_STATE["disabled_reason"],
        "cut_ce_available": bool(USE_CUT_CE),
        "cut_ce_version": CUT_CE_VERSION,
    }
