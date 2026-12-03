"""DeepSeek-style sequential Multi-Token Prediction module."""

from __future__ import annotations

import torch.nn as nn
import torch.nn.functional as F

from ..rmsnorm import RMSNorm
from .block import Block
from .checkpointing import activation_checkpoint


class MTPModule(nn.Module):
    """DeepSeek-style sequential MTP module.

    For depth d, the module combines the previous-depth representation h_i^{d-1}
    with the shared embedding of the teacher-forced token x_{i+d}, runs one
    causal Transformer block, and uses the shared lm_head outside this module to
    predict x_{i+d+1}. Embedding and output head are physically shared with the
    main model.
    """

    def __init__(self, config, depth_idx):
        super().__init__()
        self.depth_idx = int(depth_idx)
        self.h_norm = RMSNorm(config.n_embd)
        self.e_norm = RMSNorm(config.n_embd)
        self.h_proj = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.e_proj = nn.Linear(config.n_embd, config.n_embd, bias=False)
        # Use the same token mixer family as the trunk. layer_idx is offset so
        # MTP modules do not accidentally alias the final trunk-layer schedule.
        self.block = Block(config, layer_idx=int(config.n_layer) + int(depth_idx))

    def forward(self, prev_hidden, future_emb, checkpoint_block=False, pad_tail=0):
        x = self.h_proj(self.h_norm(prev_hidden)) + self.e_proj(self.e_norm(future_emb))
        if int(pad_tail) > 0:
            x = F.pad(x, (0, 0, 0, int(pad_tail)))
        if checkpoint_block and self.training:
            return activation_checkpoint(self.block, x)
        return self.block(x)
