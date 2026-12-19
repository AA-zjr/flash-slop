"""Reference two-stage HISA indexer.

This module only selects candidate token indices.  It never changes Landmark
Grouped Softmax or downstream attention semantics.  The deterministic path is
an audit oracle; optimized implementations may use faster non-stable top-k.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
from torch import Tensor


@dataclass(frozen=True)
class TokenTopKResult:
    token_indices: Tensor
    token_scores: Tensor


@dataclass(frozen=True)
class HISAResult(TokenTopKResult):
    block_indices: Tensor
    candidate_recall: Optional[Tensor] = None


def _validate(q: Tensor, k: Tensor) -> None:
    if q.ndim != 4 or k.ndim != 4:
        raise ValueError("q and k must have shape [batch, heads, sequence, dim]")
    if q.shape[:2] != k.shape[:2] or q.shape[-1] != k.shape[-1]:
        raise ValueError("q and k batch, head, and feature dimensions must match")
    if q.device != k.device:
        raise ValueError("q and k must be on the same device")
    if not q.is_floating_point() or not k.is_floating_point():
        raise ValueError("q and k must be floating-point tensors")


def _stable_topk(scores: Tensor, k: int) -> tuple[Tensor, Tensor]:
    if k <= 0 or k > scores.shape[-1]:
        raise ValueError(f"top-k={k} is invalid for {scores.shape[-1]} candidates")
    order = torch.argsort(scores, dim=-1, descending=True, stable=True)
    indices = order[..., :k]
    return scores.gather(-1, indices), indices


def _topk(scores: Tensor, k: int, deterministic: bool) -> tuple[Tensor, Tensor]:
    if deterministic:
        return _stable_topk(scores, k)
    if k <= 0 or k > scores.shape[-1]:
        raise ValueError(f"top-k={k} is invalid for {scores.shape[-1]} candidates")
    return torch.topk(scores, k=k, dim=-1, largest=True, sorted=True)


def mean_pool_blocks(k: Tensor, *, block_size: int) -> Tensor:
    if k.ndim != 4:
        raise ValueError("k must have shape [batch, heads, sequence, dim]")
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    if k.shape[-2] % block_size:
        raise ValueError("key sequence length must be divisible by block_size")
    batch, heads, sequence, dim = k.shape
    return k.reshape(batch, heads, sequence // block_size, block_size, dim).mean(dim=-2)



def gather_selected_memory(memory: Tensor, token_indices: Tensor) -> Tensor:
    """Gather downstream K/V or latent memory using indexer token IDs.

    ``memory`` is ``[batch, heads, memory_tokens, feature]`` and indices are
    ``[batch, heads, queries, selected_tokens]``.  The result is
    ``[batch, heads, queries, selected_tokens, feature]``.
    """

    if memory.ndim != 4 or token_indices.ndim != 4:
        raise ValueError("memory and token_indices must be rank-4 tensors")
    if memory.shape[:2] != token_indices.shape[:2]:
        raise ValueError("memory and token_indices batch/head dimensions must match")
    if token_indices.dtype not in (torch.int32, torch.int64):
        raise ValueError("token_indices must be an integer tensor")
    if token_indices.numel() and (token_indices.min() < 0 or token_indices.max() >= memory.shape[-2]):
        raise ValueError("token_indices contain an out-of-range memory position")
    batch, heads, queries, selected = token_indices.shape
    feature = memory.shape[-1]
    expanded = memory.unsqueeze(2).expand(batch, heads, queries, memory.shape[-2], feature)
    return torch.gather(
        expanded,
        dim=3,
        index=token_indices.unsqueeze(-1).expand(batch, heads, queries, selected, feature),
    )

def flat_token_topk(
    q: Tensor,
    k: Tensor,
    *,
    token_top_k: int,
    scale: Optional[float] = None,
    deterministic: bool = False,
) -> TokenTopKResult:
    _validate(q, k)
    if scale is None:
        scale = 1.0 / math.sqrt(q.shape[-1])
    scores = torch.einsum("bhqd,bhkd->bhqk", q, k) * scale
    values, indices = _topk(scores, token_top_k, deterministic)
    return TokenTopKResult(token_indices=indices, token_scores=values)


def hisa_token_topk(
    q: Tensor,
    k: Tensor,
    *,
    block_size: int,
    block_top_m: int,
    token_top_k: int,
    scale: Optional[float] = None,
    deterministic: bool = False,
    audit_flat: bool = False,
) -> HISAResult:
    """Select tokens with HISA block filtering followed by exact refinement.

    ``k`` must contain memory tokens that are causally eligible for every
    query in ``q``.  The always-visible local/current block is handled by the
    caller and must not be mixed into this remote-memory index without a mask.
    """

    _validate(q, k)
    pooled = mean_pool_blocks(k, block_size=block_size)
    num_blocks = pooled.shape[-2]
    if block_top_m <= 0 or block_top_m > num_blocks:
        raise ValueError(f"block_top_m={block_top_m} is invalid for {num_blocks} blocks")
    candidate_count = block_top_m * block_size
    if token_top_k <= 0 or token_top_k > candidate_count:
        raise ValueError(
            f"token_top_k={token_top_k} is invalid for {candidate_count} candidate tokens"
        )
    if scale is None:
        scale = 1.0 / math.sqrt(q.shape[-1])

    block_scores = torch.einsum("bhqd,bhmd->bhqm", q, pooled) * scale
    _, block_indices = _topk(block_scores, block_top_m, deterministic)

    offsets = torch.arange(block_size, device=k.device, dtype=block_indices.dtype)
    candidate_indices = (
        block_indices.unsqueeze(-1) * block_size + offsets
    ).flatten(start_dim=-2)
    if deterministic:
        candidate_indices = torch.sort(candidate_indices, dim=-1, stable=True).values

    batch, heads, queries, _ = q.shape
    dim = k.shape[-1]
    expanded_k = k.unsqueeze(2).expand(batch, heads, queries, k.shape[-2], dim)
    candidate_k = torch.gather(
        expanded_k,
        dim=3,
        index=candidate_indices.unsqueeze(-1).expand(-1, -1, -1, -1, dim),
    )
    candidate_scores = (q.unsqueeze(-2) * candidate_k).sum(dim=-1) * scale
    selected_scores, selected_offsets = _topk(
        candidate_scores, token_top_k, deterministic
    )
    selected_tokens = candidate_indices.gather(-1, selected_offsets)

    candidate_recall: Optional[Tensor] = None
    if audit_flat:
        flat = flat_token_topk(
            q,
            k,
            token_top_k=token_top_k,
            scale=scale,
            deterministic=True,
        )
        membership = flat.token_indices.unsqueeze(-1).eq(candidate_indices.unsqueeze(-2))
        candidate_recall = membership.any(dim=-1).to(torch.float32).mean(dim=-1)

    return HISAResult(
        token_indices=selected_tokens,
        token_scores=selected_scores,
        block_indices=block_indices,
        candidate_recall=candidate_recall,
    )
