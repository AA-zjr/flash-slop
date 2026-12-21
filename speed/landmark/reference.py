"""Mathematically explicit Landmark Attention references.

The implementation follows the grouped-softmax construction from
"Landmark Attention: Random-Access Infinite Context Length for Transformers".
It intentionally favors clarity over speed and is the numerical oracle for
optimized kernels.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
from torch import Tensor


def _validate_qk(q: Tensor, k: Tensor, block_size: int, query_start: Optional[int]) -> int:
    if block_size < 2:
        raise ValueError("block_size must be at least 2")
    if q.ndim != 4 or k.ndim != 4:
        raise ValueError("q and k must have shape [batch, heads, sequence, dim]")
    if q.shape[:2] != k.shape[:2]:
        raise ValueError("q and k must have the same batch and head dimensions")
    if q.shape[-1] != k.shape[-1]:
        raise ValueError("q and k must have the same head dimension")
    if q.device != k.device:
        raise ValueError("q and k must be on the same device")
    if not q.is_floating_point() or not k.is_floating_point():
        raise ValueError("q and k must be floating-point tensors")
    if query_start is None:
        query_start = k.shape[-2] - q.shape[-2]
    if query_start < 0 or query_start + q.shape[-2] > k.shape[-2]:
        raise ValueError("query_start must place every query inside the key sequence")
    return int(query_start)


def _validate_qkv(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    block_size: int,
    query_start: Optional[int],
) -> int:
    query_start = _validate_qk(q, k, block_size, query_start)
    if v.ndim != 4:
        raise ValueError("v must have shape [batch, heads, sequence, value_dim]")
    if v.shape[:3] != k.shape[:3]:
        raise ValueError("k and v must have the same batch, head, and sequence dimensions")
    if v.device != q.device:
        raise ValueError("q, k, and v must be on the same device")
    if not v.is_floating_point():
        raise ValueError("v must be a floating-point tensor")
    return query_start


def _expanded_indices(indices: Tensor, batch: int, heads: int) -> Tensor:
    return indices.view(1, 1, -1).expand(batch, heads, -1)


def _query_partition(
    absolute_query_position: int,
    key_length: int,
    block_size: int,
    device: torch.device,
    *,
    strict_causal: bool = False,
) -> Tuple[Tensor, list[Tensor], Tensor]:
    """Return direct-current tokens, past-block token groups, and landmarks.

    A landmark occupies the last position of each complete block.  A landmark
    query is assigned an effective causal position one step earlier, so it
    cannot attend to its own key/value.  Landmark values never enter the final
    weighted sum; prior landmarks only supply outer grouped-softmax gates.

    When ``strict_causal=True`` (used by U-MoLT MoLA strict-prefix sequence
    attention, ``j < t``), every query at ``t`` sees only keys strictly before
    ``t`` (all prior blocks plus ``[direct_start, min(t, direct_start + block_size - 1))``).
    At ``t == 0`` with no prefix, both ``direct`` and ``landmarks`` are empty.
    """

    query_block = absolute_query_position // block_size
    query_offset = absolute_query_position % block_size
    direct_start = query_block * block_size
    if strict_causal:
        direct_stop = min(absolute_query_position, direct_start + block_size - 1, key_length)
    else:
        effective_position = (
            absolute_query_position - 1
            if query_offset == block_size - 1
            else absolute_query_position
        )
        direct_stop = min(effective_position + 1, direct_start + block_size - 1, key_length)
    direct = torch.arange(direct_start, max(direct_start, direct_stop), device=device, dtype=torch.long)

    block_tokens: list[Tensor] = []
    landmark_positions: list[int] = []
    for block in range(query_block):
        block_start = block * block_size
        landmark_position = block_start + block_size - 1
        if landmark_position >= key_length:
            break
        block_tokens.append(
            torch.arange(block_start, landmark_position, device=device, dtype=torch.long)
        )
        landmark_positions.append(landmark_position)

    landmarks = torch.tensor(landmark_positions, device=device, dtype=torch.long)
    if not strict_causal and direct.numel() == 0 and landmarks.numel() == 0:
        raise ValueError("a query has no causally visible ordinary token")
    return direct, block_tokens, landmarks


def landmark_attention_weights_explicit(
    q: Tensor,
    k: Tensor,
    *,
    block_size: int = 64,
    scale: Optional[float] = None,
    query_start: Optional[int] = None,
) -> Tensor:
    """Materialize exact grouped-softmax token weights for auditing.

    This function is O(QK) in memory and should only be used for tests and
    small numerical audits.  Landmark positions always receive zero final
    value weight even though prior landmark logits participate in the outer
    softmax.
    """

    query_start = _validate_qk(q, k, block_size, query_start)
    if scale is None:
        scale = 1.0 / math.sqrt(q.shape[-1])
    scores = torch.matmul(q, k.transpose(-1, -2)) * scale
    batch, heads, query_length, key_length = scores.shape
    rows: list[Tensor] = []

    for local_query in range(query_length):
        absolute_query = query_start + local_query
        direct, token_groups, landmarks = _query_partition(
            absolute_query, key_length, block_size, q.device
        )
        outer_indices = torch.cat((direct, landmarks), dim=0)
        outer_logits = scores[..., local_query, :].index_select(-1, outer_indices)
        outer_probabilities = torch.softmax(outer_logits, dim=-1)

        row = torch.zeros_like(scores[..., local_query, :])
        direct_count = direct.numel()
        if direct_count:
            row = row.scatter(
                -1,
                _expanded_indices(direct, batch, heads),
                outer_probabilities[..., :direct_count],
            )

        for block_offset, token_indices in enumerate(token_groups):
            token_logits = scores[..., local_query, :].index_select(-1, token_indices)
            conditional = torch.softmax(token_logits, dim=-1)
            gate = outer_probabilities[..., direct_count + block_offset].unsqueeze(-1)
            row = row.scatter(
                -1,
                _expanded_indices(token_indices, batch, heads),
                gate * conditional,
            )
        rows.append(row)

    return torch.stack(rows, dim=-2)


def landmark_attention_explicit(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    block_size: int = 64,
    scale: Optional[float] = None,
    query_start: Optional[int] = None,
) -> Tensor:
    """Exact attention through explicitly materialized grouped weights."""

    _validate_qkv(q, k, v, block_size, query_start)
    weights = landmark_attention_weights_explicit(
        q,
        k,
        block_size=block_size,
        scale=scale,
        query_start=query_start,
    )
    return torch.matmul(weights.to(v.dtype), v)


def landmark_attention_factorized(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    block_size: int = 64,
    scale: Optional[float] = None,
    query_start: Optional[int] = None,
    strict_causal: bool = False,
    return_lse: bool = False,
):
    """Exact grouped-softmax attention without materializing Q-by-K weights.

    For each prior block, ordinary-token attention is normalized inside the
    block to produce a conditional block value.  That value then competes in
    an outer softmax using the corresponding landmark logit.  Current-block
    ordinary tokens compete directly in the same outer softmax.

    When ``strict_causal=True``, query at ``t`` only attends to keys strictly
    before ``t`` (``j < t``); if no keys are visible (``t == 0``), output is
    zeros and natural-log LSE is ``-inf``.
    """

    query_start = _validate_qkv(q, k, v, block_size, query_start)
    if scale is None:
        scale = 1.0 / math.sqrt(q.shape[-1])
    batch, heads, query_length, _ = q.shape
    key_length = k.shape[-2]
    v_dim = v.shape[-1]
    acc_dt = torch.float64 if q.dtype == torch.float64 else torch.float32
    outputs: list[Tensor] = []
    lses: list[Tensor] = []

    for local_query in range(query_length):
        absolute_query = query_start + local_query
        direct, token_groups, landmarks = _query_partition(
            absolute_query,
            key_length,
            block_size,
            q.device,
            strict_causal=bool(strict_causal),
        )
        query = q[..., local_query, :].to(acc_dt)
        direct_count = direct.numel()

        if direct_count == 0 and landmarks.numel() == 0:
            outputs.append(torch.zeros((batch, heads, v_dim), device=q.device, dtype=q.dtype))
            if return_lse:
                lses.append(
                    torch.full((batch, heads), -float("inf"), device=q.device, dtype=acc_dt)
                )
            continue

        direct_logits = (
            torch.einsum("bhd,bhnd->bhn", query, k.index_select(-2, direct).to(acc_dt)) * scale
            if direct_count > 0
            else query.new_empty((batch, heads, 0))
        )

        block_values: list[Tensor] = []
        landmark_logits: list[Tensor] = []
        for token_indices, landmark_position in zip(token_groups, landmarks.unbind()):
            token_keys = k.index_select(-2, token_indices).to(acc_dt)
            token_values = v.index_select(-2, token_indices).to(acc_dt)
            token_logits = torch.einsum("bhd,bhnd->bhn", query, token_keys) * scale
            conditional = torch.softmax(token_logits, dim=-1)
            block_values.append(torch.einsum("bhn,bhnv->bhv", conditional, token_values))

            landmark_key = k[..., landmark_position, :].to(acc_dt)
            landmark_logits.append((query * landmark_key).sum(dim=-1) * scale)

        if landmark_logits and direct_count > 0:
            outer_logits = torch.cat(
                (direct_logits, torch.stack(landmark_logits, dim=-1)), dim=-1
            )
        elif landmark_logits:
            outer_logits = torch.stack(landmark_logits, dim=-1)
        else:
            outer_logits = direct_logits

        if return_lse:
            lses.append(torch.logsumexp(outer_logits, dim=-1).to(acc_dt))
        outer_probabilities = torch.softmax(outer_logits, dim=-1)

        if direct_count > 0:
            direct_values = v.index_select(-2, direct).to(acc_dt)
            output = torch.einsum(
                "bhn,bhnv->bhv",
                outer_probabilities[..., :direct_count],
                direct_values,
            )
        else:
            output = torch.zeros((batch, heads, v_dim), device=q.device, dtype=acc_dt)
        for block_offset, block_value in enumerate(block_values):
            gate = outer_probabilities[..., direct_count + block_offset]
            output = output + gate.unsqueeze(-1) * block_value
        outputs.append(output.to(q.dtype))

    out_tensor = torch.stack(outputs, dim=-2).reshape(batch, heads, query_length, v_dim)
    if return_lse:
        lse_tensor = torch.stack(lses, dim=-1)  # [B, H, Tq]
        return out_tensor, lse_tensor
    return out_tensor
