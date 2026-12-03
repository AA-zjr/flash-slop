"""Original (reference) large-vocab linear cross entropy.

Pure PyTorch, no third-party operator dependency. This is the numerical gold
standard for ``train.cutce.triton``.

Two entry points:

``linear_cross_entropy(hidden, weight, targets, ...)``
    Weight-tensor form, signature-compatible with CutCE's
    ``linear_cross_entropy`` so the two are directly interchangeable.

``safe_chunked_linear_cross_entropy(lm_head, hidden, targets, ...)``
    Module form used as the always-available fallback.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def linear_cross_entropy(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    chunk_size: int = 512,
    ignore_index: int = -1,
    reduction: str = "mean",
) -> torch.Tensor:
    """Chunked fused-linear + cross entropy without materializing full logits.

    Args:
        hidden: ``[N, C]`` or any shape whose last dim is ``C``.
        weight: ``[V, C]`` output-embedding matrix.
        targets: broadcastable to ``hidden.shape[:-1]``.
        chunk_size: rows per logits tile.
        reduction: ``"mean"`` divides by the number of non-ignored targets,
            ``"sum"`` returns the raw total, ``"none"`` returns per-token loss.
    """
    if reduction not in ("mean", "sum", "none"):
        raise RuntimeError(f"Unsupported reduction={reduction!r}; expected 'mean', 'sum' or 'none'")

    hidden_flat = hidden.reshape(-1, hidden.size(-1))
    targets_flat = targets.reshape(-1)
    if hidden_flat.size(0) != targets_flat.numel():
        raise RuntimeError(
            f"hidden/target token count mismatch: {hidden_flat.size(0)} vs {targets_flat.numel()}"
        )

    chunk_size = max(1, int(chunk_size))
    n_tokens = hidden_flat.size(0)
    pieces = []
    for start in range(0, n_tokens, chunk_size):
        end = min(start + chunk_size, n_tokens)
        logits = F.linear(hidden_flat[start:end], weight)
        pieces.append(
            F.cross_entropy(
                logits.float(),
                targets_flat[start:end],
                ignore_index=ignore_index,
                reduction="none",
            )
        )
    token_losses = torch.cat(pieces) if pieces else hidden_flat.new_zeros((0,))

    if reduction == "none":
        return token_losses
    total_loss = token_losses.sum()
    if reduction == "sum":
        return total_loss
    valid_count = targets_flat.ne(ignore_index).sum().clamp_min(1)
    return total_loss / valid_count.to(total_loss.dtype)


@torch._dynamo.disable
def safe_chunked_linear_cross_entropy(lm_head, hidden, targets, chunk_size=512, ignore_index=-1, reduction="mean"):
    """Fallback CE kept outside torch.compile.

    This still materializes [chunk, vocab] logits, but avoids compiling/autotuning the
    large-vocab CE path. Prefer Liger FLCE or Cut Cross Entropy when available.
    """
    C = hidden.size(-1)
    hidden_flat = hidden.reshape(-1, C)
    targets_flat = targets.reshape(-1)
    valid_count = (targets_flat != ignore_index).sum().clamp_min(1)

    total_loss = hidden_flat.new_zeros(())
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
        )

    if reduction == "sum":
        return total_loss
    if reduction == "mean":
        return total_loss / valid_count.to(total_loss.dtype)
    raise RuntimeError(f"Unsupported chunked CE reduction={reduction!r}; expected 'mean' or 'sum'")
