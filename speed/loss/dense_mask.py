"""Fixed-shape ignore-index semantics, without host scalar reads or compaction."""
from __future__ import annotations
import torch
from torch import Tensor


def prepare_dense_inputs(e: Tensor, targets: Tensor, ignore_index: int):
    if e.ndim != 2 or targets.ndim != 1 or e.shape[0] != targets.numel():
        raise ValueError("Expected e[N,D] and targets[N]")
    valid = targets.ne(ignore_index)
    # Safe labels avoid negative gathers. Zeroing ignored rows also prevents
    # NaN*0 in classifier gradients if an ignored hidden row is non-finite.
    safe_targets = torch.where(valid, targets, 0)
    safe_e = torch.where(valid[:, None], e, 0)
    return safe_e, safe_targets, valid


def reduce_dense_losses(loss: Tensor, valid: Tensor, reduction: str):
    masked = torch.where(valid, loss, 0)
    if reduction == "none":
        return masked
    if reduction == "sum":
        return masked.sum()
    if reduction == "mean":
        # Define empty/all-ignore batches as connected zero, used by MTP.
        return masked.sum() / valid.sum().clamp_min(1).to(masked.dtype)
    raise ValueError(f"Unknown reduction: {reduction}")
