"""MTP dense-target construction, masking, and standalone loss helper."""

from __future__ import annotations

from typing import Any, Callable

import torch

from speed.landmark.training import (
    local_compile_glue_should_run,
    record_local_compile_glue_fallback,
    record_local_compile_glue_hit,
)

_COMPILED_MTP_MASK_FN: Any = None


def _mtp_depth_mask_core(
    targets: torch.Tensor,
    idx: torch.Tensor,
    depth: int,
    length: int,
    ignore_index: int,
    vocab_size: int,
    use_chain_mask: bool,
    use_boundary_mask: bool,
    bos_token_id: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    depth_targets = targets[:, depth : depth + length]
    valid_mask = (
        depth_targets.ne(ignore_index)
        & depth_targets.ge(0)
        & depth_targets.lt(vocab_size)
    )
    if use_chain_mask:
        # Keep the teacher-forced chain inside the supervised region.
        for j in range(depth):
            chain_targets = targets[:, j : j + length]
            valid_mask = (
                valid_mask
                & chain_targets.ne(ignore_index)
                & chain_targets.ge(0)
                & chain_targets.lt(vocab_size)
            )
    if use_boundary_mask:
        # Prevent packed-document leakage such as EOS_docA + BOS_docB -> token_docB.
        for j in range(1, depth + 1):
            valid_mask = valid_mask & idx[:, j : j + length].ne(bos_token_id)
    masked_targets = torch.where(valid_mask, depth_targets, ignore_index)
    valid_count = valid_mask.sum()
    return masked_targets, valid_count


def build_mtp_depth_masked_targets(
    targets: torch.Tensor,
    idx: torch.Tensor,
    *,
    depth: int,
    length: int,
    ignore_index: int,
    vocab_size: int,
    use_chain_mask: bool,
    use_boundary_mask: bool,
    bos_token_id: int | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Construct ignore-index masked MTP targets and valid token count for one depth.

    Pure-PyTorch tensor glue (no autograd, no TE): fused into a single Inductor kernel
    when ``LOCAL_COMPILE_GLUE=1`` on CUDA, with fail-closed hit/fallback telemetry.
    """
    global _COMPILED_MTP_MASK_FN
    d_i = int(depth)
    l_i = int(length)
    ign_i = int(ignore_index)
    v_i = int(vocab_size)
    chain_b = bool(use_chain_mask)
    bound_b = bool(use_boundary_mask and bos_token_id is not None)
    bos_i = int(bos_token_id) if bound_b else -1

    use_compile, require = local_compile_glue_should_run(targets, site="mtp_mask")
    if use_compile:
        try:
            if _COMPILED_MTP_MASK_FN is None:
                _COMPILED_MTP_MASK_FN = torch.compile(
                    _mtp_depth_mask_core, fullgraph=True, dynamic=False
                )
            out = _COMPILED_MTP_MASK_FN(
                targets, idx, d_i, l_i, ign_i, v_i, chain_b, bound_b, bos_i
            )
            record_local_compile_glue_hit("mtp_mask_compiled_hits")
            return out
        except Exception as exc:
            record_local_compile_glue_fallback("mtp_mask", exc, require=require)
    return _mtp_depth_mask_core(
        targets, idx, d_i, l_i, ign_i, v_i, chain_b, bound_b, bos_i
    )


def compute_mtp_dense_targets(
    model: Any,
    idx: torch.Tensor,
    base_hidden: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int = -1,
    bos_token_id: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return dense MTP hidden states and ignore-index masked targets.

    Shapes:
      idx/targets: [B, T]
      base_hidden: [B, T, C]

    For depth d=1..D:
      input state length is T-d;
      module input at position i is h-proj(h_i^{d-1}) + e-proj(Emb(x_{i+d}));
      target is y_{i+d}, i.e. original token x_{i+d+1} under the script's
      shifted-label convention.
    """
    if not model.mtp_modules:
        return (
            base_hidden[:, :0, :],
            targets[:, :0],
            targets.new_zeros((), dtype=torch.long),
        )

    prev_hidden = base_hidden
    dense_hidden_parts: list[torch.Tensor] = []
    dense_target_parts: list[torch.Tensor] = []
    valid_count_parts: list[torch.Tensor] = []
    checkpoint_block = (
        model.training
        and bool(getattr(model.config, "mtp_checkpoint_block", True))
        and str(getattr(model.config, "activation_checkpoint_mode", "block")).lower()
        == "block"
    )
    use_chain_mask = bool(getattr(model.config, "mtp_chain_mask", True))
    use_boundary_mask = (
        bool(getattr(model.config, "mtp_boundary_mask", True))
        and bos_token_id is not None
    )
    vocab_size = int(
        getattr(model.config, "vocab_size", model.transformer.wte.num_embeddings)
    )

    if bool(getattr(model.config, "mtp_debug_validate_idx", False)) and torch.any(
        idx.lt(0) | idx.ge(vocab_size)
    ):
        bad_min = int(idx.min().item())
        bad_max = int(idx.max().item())
        raise RuntimeError(
            f"MTP input idx contains token ids outside [0, {vocab_size}): "
            f"min={bad_min}, max={bad_max}"
        )

    # Teacher-forced MTP inputs must come from real input tokens. The labels
    # in targets may be ignore_index under middle-only FIM and must not be
    # embedded, or masked prompt/suffix tokens would be replaced by a fake id.
    cached_tok_emb = getattr(model, "_mtp_cached_tok_emb", None)
    model._mtp_cached_tok_emb = None
    if (
        cached_tok_emb is not None
        and cached_tok_emb[0] is idx
        and cached_tok_emb[1].shape[:2] == idx.shape
    ):
        input_emb_cache = cached_tok_emb[1]
    else:
        input_emb_cache = model.transformer.wte(idx)

    for depth, module in enumerate(model.mtp_modules, start=1):
        if prev_hidden.size(1) <= 1 or targets.size(1) <= depth:
            break

        prev_slice = prev_hidden[:, :-1, :]
        L = min(prev_slice.size(1), targets.size(1) - depth)
        if L <= 0:
            break
        prev_slice = prev_slice[:, :L, :]
        future_emb = input_emb_cache[:, depth : depth + L, :]
        masked_targets, valid_count = build_mtp_depth_masked_targets(
            targets,
            idx,
            depth=depth,
            length=L,
            ignore_index=ignore_index,
            vocab_size=vocab_size,
            use_chain_mask=use_chain_mask,
            use_boundary_mask=use_boundary_mask,
            bos_token_id=bos_token_id,
        )

        pad_multiple = max(1, int(getattr(model.config, "mtp_pad_to_multiple", 1)))
        padded_L = ((L + pad_multiple - 1) // pad_multiple) * pad_multiple
        tail = max(0, padded_L - L)

        mtp_hidden_padded = module(
            prev_slice,
            future_emb,
            checkpoint_block=checkpoint_block,
            pad_tail=tail,
        )
        # Every active token mixer is causal. Appended tail positions cannot
        # affect [0:L), and slicing removes their output and gradient path.
        mtp_hidden = mtp_hidden_padded[:, :L, :]
        prev_hidden = mtp_hidden

        dense_hidden_parts.append(mtp_hidden)
        dense_target_parts.append(masked_targets)
        valid_count_parts.append(valid_count)

    if len(dense_hidden_parts) == 0:
        return (
            base_hidden[:, :0, :],
            targets[:, :0],
            targets.new_zeros((), dtype=torch.long),
        )
    if len(dense_hidden_parts) == 1:
        h0 = dense_hidden_parts[0]
        dense_hidden = h0 if h0.is_contiguous() else h0.contiguous()
        dense_targets = dense_target_parts[0]
        valid_tokens = valid_count_parts[0]
    else:
        dense_hidden = torch.cat(dense_hidden_parts, dim=1)
        dense_targets = torch.cat(dense_target_parts, dim=1)
        valid_tokens = torch.stack(valid_count_parts).sum()
    return dense_hidden, dense_targets, valid_tokens


def compute_mtp_loss(
    model: Any,
    idx: torch.Tensor,
    base_hidden: torch.Tensor,
    targets: torch.Tensor,
    *,
    loss_fn: Callable[..., torch.Tensor] | None = None,
    loss_backend: str = "auto",
    liger_flce_loss: Any = None,
    ignore_index: int = -1,
    sanity_max: float = 50.0,
    bos_token_id: int | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Compute DeepSeek-style MTP loss through the dense target path."""
    if (not model.mtp_modules) or float(
        getattr(model.config, "mtp_loss_weight", 0.0)
    ) <= 0.0:
        return base_hidden.new_zeros(()), {
            "valid_tokens": 0,
            "active_depths": 0,
            "depth_losses": [],
        }

    dense_hidden, dense_targets, valid_tokens = compute_mtp_dense_targets(
        model,
        idx,
        base_hidden,
        targets,
        ignore_index=ignore_index,
        bos_token_id=bos_token_id,
    )
    if dense_targets.numel() == 0:
        return base_hidden.new_zeros(()), {
            "valid_tokens": 0,
            "active_depths": 0,
            "depth_losses": [],
        }
    if loss_fn is None:
        from speed.loss import compute_lm_loss_eager

        loss_fn = compute_lm_loss_eager
    mtp_loss = loss_fn(
        model,
        dense_hidden,
        dense_targets,
        loss_backend=loss_backend,
        liger_flce_loss=liger_flce_loss,
        ignore_index=ignore_index,
        sanity_max=sanity_max,
        reduction="sum",
    )
    mtp_loss = mtp_loss / valid_tokens.clamp_min(1).to(mtp_loss.dtype)
    return mtp_loss, {
        "valid_tokens": valid_tokens,
        "active_depths": len(model.mtp_modules),
        "depth_losses": [],
    }
