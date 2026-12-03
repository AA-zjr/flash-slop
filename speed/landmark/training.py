"""Training-time fixed geometry for virtual Landmark Attention tokens.

The production model keeps its CUDA-hot sequence length at 16,384 positions.
For a 64-position Landmark block, 63 positions are real language tokens and
one position is a differentiable virtual landmark.  This preserves all
sequence-length-specialized KDA/MLP kernels while keeping landmarks outside the
tokenizer and LM targets.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class LandmarkTrainingGeometry:
    model_length: int
    block_size: int
    num_blocks: int
    real_per_block: int
    real_length: int

    @classmethod
    def from_model_length(cls, *, model_length: int, block_size: int = 64):
        model_length = int(model_length)
        block_size = int(block_size)
        if block_size < 2:
            raise ValueError("block_size must be at least 2")
        if model_length <= 0:
            raise ValueError("model_length must be positive")
        if model_length % block_size:
            raise ValueError("model_length must be divisible by landmark block_size")
        num_blocks = model_length // block_size
        real_per_block = block_size - 1
        return cls(
            model_length=model_length,
            block_size=block_size,
            num_blocks=num_blocks,
            real_per_block=real_per_block,
            real_length=num_blocks * real_per_block,
        )


def augment_training_sequence(real_states: Tensor, landmark_state: Tensor, *, block_size: int = 64) -> Tensor:
    """Insert one virtual landmark after each group of real token states.

    Args:
        real_states: [B, real_length, C]
        landmark_state: [C], a shared differentiable initial landmark vector.
    Returns:
        [B, model_length, C] with layout ``real...real, landmark`` per block.
    """
    if real_states.ndim != 3:
        raise ValueError("real_states must have shape [batch, sequence, hidden]")
    if landmark_state.ndim != 1 or landmark_state.numel() != real_states.shape[-1]:
        raise ValueError("landmark_state must have shape [hidden]")
    real_per_block = int(block_size) - 1
    if real_per_block <= 0:
        raise ValueError("block_size must be at least 2")
    if real_states.shape[1] % real_per_block:
        raise ValueError("real sequence length must be divisible by block_size - 1")

    bsz, real_length, hidden = real_states.shape
    num_blocks = real_length // real_per_block
    grouped = real_states.reshape(bsz, num_blocks, real_per_block, hidden)
    landmark = landmark_state.to(device=real_states.device, dtype=real_states.dtype)
    landmark = landmark.view(1, 1, 1, hidden).expand(bsz, num_blocks, 1, hidden)
    return torch.cat((grouped, landmark), dim=2).reshape(
        bsz, num_blocks * int(block_size), hidden
    )


def gather_training_real_states(augmented: Tensor, *, block_size: int = 64) -> Tensor:
    """Drop virtual landmark positions without an index-select allocation."""
    if augmented.ndim != 3:
        raise ValueError("augmented must have shape [batch, sequence, hidden]")
    block_size = int(block_size)
    if block_size < 2 or augmented.shape[1] % block_size:
        raise ValueError("augmented sequence length must be divisible by block_size")
    bsz, model_length, hidden = augmented.shape
    return (
        augmented.reshape(bsz, model_length // block_size, block_size, hidden)
       [:, :, :-1, :]
        .reshape(bsz, (model_length // block_size) * (block_size - 1), hidden)
    )
