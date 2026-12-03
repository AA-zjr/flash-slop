"""Landmark Attention + HISA — MLA-private capability layer.

This subpackage is **not** part of ``train.mla``'s public interface and is not
re-exported by ``train/mla/__init__.py`` or ``train/__init__.py``. It exists so
that Landmark grouped-softmax attention and HISA sparse routing are separated
out of the MLA architecture instead of being inlined into it, while staying
callable only from MLA.

Sanctioned callers
------------------
``train.mla.native``
    Exact grouped-softmax reference (``reference.landmark_attention_factorized``).
``train.mla.triton``
    Sparse remote routing (``sparse_remote``) and the Triton kernels.
``train.model.config`` / ``train.model.gpt``
    Sequence-layout geometry only (``training.LandmarkTrainingGeometry``,
    ``augment_training_sequence``, ``gather_training_real_states``). The model
    skeleton owns landmark augmentation of the token stream, which is a layout
    concern rather than an attention concern.

Everything else must go through ``train.mla.MLAAttention``.

CUDA/Triton modules are intentionally lazy and are not imported here, so the
package remains importable on CPU-only validation hosts.
"""

from .api import exact_landmark_attention
from .hisa import HISAResult, TokenTopKResult, flat_token_topk, gather_selected_memory, hisa_token_topk, mean_pool_blocks
from .training import LandmarkTrainingGeometry, augment_training_sequence, gather_training_real_states
from .reference import (
    landmark_attention_explicit,
    landmark_attention_factorized,
    landmark_attention_weights_explicit,
)

__all__ = [
    "HISAResult",
    "TokenTopKResult",
    "exact_landmark_attention",
    "flat_token_topk",
    "gather_selected_memory",
    "hisa_token_topk",
    "landmark_attention_explicit",
    "landmark_attention_factorized",
    "landmark_attention_weights_explicit",
    "mean_pool_blocks",
    "LandmarkTrainingGeometry",
    "augment_training_sequence",
    "gather_training_real_states",
]
