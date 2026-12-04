"""CUDA-graph MTP+CutCE callable and torch.compile MTP forward helper."""

from __future__ import annotations

from typing import Any, Callable

import torch
import torch.nn as nn


class GraphedMTPAndCutCELoss(nn.Module):
    """Capture the fixed-shape MTP + shared-head CutCE island as one callable.

    The trunk stays in its already validated Transformer Engine graph.  Keeping
    this island separate lets its backward return ``d_hidden`` into that trunk
    while removing the repeated Python/kernel-launch path for the other 63
    accumulation microbatches.  This is opt-in and does not alter the loss.
    """

    def __init__(
        self,
        model: Any,
        *,
        bos_token_id: int,
        ignore_index: int = -1,
        sanity_max: float = 50.0,
        fused_loss_fn: Callable[..., tuple[torch.Tensor, torch.Tensor]] | None = None,
    ):
        super().__init__()
        self.model = model
        self.bos_token_id = int(bos_token_id)
        self.ignore_index = int(ignore_index)
        self.sanity_max = float(sanity_max)
        self.mtp_loss_weight = float(getattr(model.config, "mtp_loss_weight", 0.0))
        self._fused_loss_fn = fused_loss_fn

    def forward(
        self,
        idx: torch.Tensor,
        base_hidden: torch.Tensor,
        targets: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mtp_hidden, mtp_targets, mtp_valid_tokens = (
            self.model.compute_mtp_dense_targets(
                idx,
                base_hidden,
                targets,
                ignore_index=self.ignore_index,
                bos_token_id=self.bos_token_id,
            )
        )
        fused_loss_fn = self._fused_loss_fn
        if fused_loss_fn is None:
            from speed.loss import compute_main_mtp_cutce_eager

            fused_loss_fn = compute_main_mtp_cutce_eager
        main_loss, mtp_loss = fused_loss_fn(
            self.model,
            base_hidden,
            targets,
            mtp_hidden,
            mtp_targets,
            loss_backend=getattr(self.model.config, "loss_backend", "fused_chunked"),
            liger_flce_loss=None,
            ignore_index=self.ignore_index,
            sanity_max=self.sanity_max,
            dense_ignore_graph=True,
        )
        loss = main_loss + self.mtp_loss_weight * mtp_loss
        # Only the combined loss participates in autograd.  Detached diagnostics
        # are still refreshed by every graph replay and preserve logging exactly.
        return (
            loss,
            main_loss.detach(),
            mtp_loss.detach(),
            mtp_valid_tokens.detach(),
        )


def compile_mtp_forward(
    model: Any,
    config: Any,
    compile_options: dict[str, Any],
    *,
    compile_dynamic: bool = False,
) -> tuple[Callable[..., Any], bool]:
    """Return (mtp_forward_callable, use_mtp_compile) per config."""
    mtp_forward: Callable[..., Any] = model.compute_mtp_dense_targets
    use_mtp_compile = bool(getattr(config, "mtp_enabled", False)) and bool(
        getattr(config, "mtp_compile", True)
    )
    if use_mtp_compile:
        mtp_forward = torch.compile(
            model.compute_mtp_dense_targets,
            backend="inductor",
            dynamic=compile_dynamic,
            options=compile_options,
        )
    return mtp_forward, use_mtp_compile
