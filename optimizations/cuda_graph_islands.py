"""CUDA-graph capture islands.

``GraphedSlotChunk`` makes one logical-context slot graphable by flattening its
state tree to tensors (``make_graphed_callables`` accepts tensor-only args) and
rebuilding it from a structure template recorded during an eager warm pass.
``GraphedMTPAndCutCELoss`` captures the fixed-shape MTP + shared-head CutCE
island so its backward returns ``d_hidden`` into the already-captured trunk.
"""

from __future__ import annotations

import torch
from torch import nn

from ..common import (
    flatten_state_tensors as _flatten_state_tensors,
    rebuild_state_tree as _rebuild_state_tree,
)
from ..cutce.dispatch import compute_main_mtp_cutce_eager


class GraphedSlotChunk(nn.Module):
    """One logical chunk slot as a graphable callable (KDA_SLOT_GRAPH=1)."""

    def __init__(self, model, slot_idx, input_template):
        super().__init__()
        self.model = model
        self.slot_idx = int(slot_idx)
        self._input_template = input_template
        self.output_tree = None

    def forward(self, idx, *state_flat):
        if self._input_template is None:
            state = None
        else:
            state = _rebuild_state_tree(self._input_template, list(state_flat), [0])
        hidden, new_state = self.model.forward_logical_chunk(
            idx, state=state, is_first_microbatch=False
        )
        # Stash the next-state tree once, during capture: its tensors live in
        # the shared CUDA-graph pool and are refreshed in place on every replay.
        if torch.cuda.is_current_stream_capturing() and self.output_tree is None:
            self.output_tree = new_state
        flat_out = []
        _flatten_state_tensors(new_state, flat_out)
        return tuple([hidden] + flat_out)


class GraphedMTPAndCutCELoss(nn.Module):
    """Capture the fixed-shape MTP + shared-head CutCE island as one callable.

    Keeping this island separate from the trunk graph lets its backward return
    ``d_hidden`` into the trunk while removing the repeated Python/launch path
    for the other accumulation microbatches. Opt-in; does not alter the loss.
    """

    def __init__(self, model, *, bos_token_id, ignore_index=-1, sanity_max=50.0):
        super().__init__()
        self.model = model
        self.bos_token_id = int(bos_token_id)
        self.ignore_index = int(ignore_index)
        self.sanity_max = float(sanity_max)
        self.mtp_loss_weight = float(getattr(model.config, "mtp_loss_weight", 0.0))

    def forward(self, idx, base_hidden, targets):
        mtp_hidden, mtp_targets, mtp_valid_tokens = self.model.compute_mtp_dense_targets(
            idx,
            base_hidden,
            targets,
            ignore_index=self.ignore_index,
            bos_token_id=self.bos_token_id,
        )
        main_loss, mtp_loss = compute_main_mtp_cutce_eager(
            self.model,
            base_hidden,
            targets,
            mtp_hidden,
            mtp_targets,
            loss_backend="cut",
            liger_flce_loss=None,
            ignore_index=self.ignore_index,
            sanity_max=self.sanity_max,
            dense_ignore_graph=True,
        )
        latent_aux_loss = self.model.latent_moe_aux_loss()
        loss = main_loss + self.mtp_loss_weight * mtp_loss + latent_aux_loss
        # Only the combined loss participates in autograd; the detached
        # diagnostics keep logging exact across graph replays.
        return (
            loss,
            main_loss.detach(),
            mtp_loss.detach(),
            latent_aux_loss.detach(),
            mtp_valid_tokens.detach(),
        )
