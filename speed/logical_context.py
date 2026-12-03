"""Logical-context geometry and detached streaming-memory helpers.

``BLOCK_SIZE`` remains the fixed CUDA-hot model chunk.  A larger logical
context is represented as an integral number of those chunks.  Historical
state is detached between chunks: the forward pass can use prior chunks, while
the autograd graph is bounded to the current physical chunk (truncated BPTT).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional

import torch
from torch import Tensor


@dataclass(frozen=True)
class LogicalContextGeometry:
    """Separate total logical context from the physical model chunk."""

    chunk_model_positions: int
    chunk_real_tokens: int
    total_model_positions: int
    chunks: int
    total_real_tokens: int

    @classmethod
    def from_total_model_positions(
        cls,
        *,
        chunk_model_positions: int,
        chunk_real_tokens: int,
        total_model_positions: int,
    ) -> "LogicalContextGeometry":
        chunk_model_positions = int(chunk_model_positions)
        chunk_real_tokens = int(chunk_real_tokens)
        total_model_positions = int(total_model_positions)
        if chunk_model_positions <= 0:
            raise ValueError("chunk_model_positions must be positive")
        if chunk_real_tokens <= 0 or chunk_real_tokens > chunk_model_positions:
            raise ValueError("chunk_real_tokens must be in [1, chunk_model_positions]")
        if total_model_positions < chunk_model_positions:
            raise ValueError("logical context must contain at least one chunk")
        if total_model_positions % chunk_model_positions:
            raise ValueError(
                "LOGICAL_CONTEXT_SIZE must be a multiple of chunk_model_positions"
            )
        chunks = total_model_positions // chunk_model_positions
        return cls(
            chunk_model_positions=chunk_model_positions,
            chunk_real_tokens=chunk_real_tokens,
            total_model_positions=total_model_positions,
            chunks=chunks,
            total_real_tokens=chunks * chunk_real_tokens,
        )

    @property
    def enabled(self) -> bool:
        return self.chunks > 1

    @property
    def history_model_positions(self) -> int:
        return self.total_model_positions - self.chunk_model_positions

    @property
    def history_real_tokens(self) -> int:
        return self.total_real_tokens - self.chunk_real_tokens

    def validate_gradient_accumulation(self, grad_accum_steps: int) -> None:
        grad_accum_steps = int(grad_accum_steps)
        if grad_accum_steps <= 0:
            raise ValueError("GRAD_ACCUM_STEPS must be positive")
        if grad_accum_steps % self.chunks:
            raise ValueError(
                "logical-context chunk count must divide GRAD_ACCUM_STEPS so a "
                "logical sequence never crosses an optimizer update"
            )



def normalize_dao_conv_initial_state(
    cache: Optional[Tensor],
    reference_bcl: Tensor,
    *,
    state_width: int,
) -> Tensor:
    """Return a Dao causal-conv initial state with channel-fast strides.

    ``causal_conv1d`` requires state shape ``[B, C, W]`` *and*
    ``stride(1) == 1`` when ``initial_states`` is supplied.  A normal
    contiguous ``[B, C, W]`` tensor has ``stride(1) == W`` and is rejected.
    Construct/repack through ``[B, W, C]`` so the logical channel axis is
    contiguous without changing values or the public shape.
    """
    if reference_bcl.ndim != 3:
        raise ValueError("reference_bcl must have shape [B, C, L]")
    state_width = int(state_width)
    if state_width <= 0:
        raise ValueError("state_width must be positive")

    batch, channels, _ = reference_bcl.shape
    if cache is None:
        return reference_bcl.new_zeros((batch, state_width, channels)).transpose(1, 2)

    if cache.ndim != 3 or cache.shape[0] != batch or cache.shape[1] != channels:
        raise ValueError(
            "Dao causal-conv cache must have shape [B, C, W] matching the input"
        )
    if cache.shape[-1] < state_width:
        raise ValueError(
            f"Dao causal-conv cache width {cache.shape[-1]} is smaller than required {state_width}"
        )

    state = cache.to(dtype=reference_bcl.dtype, device=reference_bcl.device)
    if state.shape[-1] != state_width:
        state = state[:, :, -state_width:]
    if state.stride(1) != 1:
        state = state.transpose(1, 2).contiguous().transpose(1, 2)
    return state

def packed_lm_chunk_advance(chunk_tokens: int, *, continuous_history: bool) -> int:
    """Return how many packed-stream tokens to consume after one LM chunk.

    A chunk with ``T`` inputs requires ``T+1`` buffered tokens to form shifted
    labels.  When recurrent/logical history continues into the next chunk, the
    final target must remain as the next chunk's first input, so only ``T``
    tokens are consumed.  Independent chunks retain the historical ``T+1``
    behavior.
    """
    chunk_tokens = int(chunk_tokens)
    if chunk_tokens <= 0:
        raise ValueError("chunk_tokens must be positive")
    return chunk_tokens if bool(continuous_history) else chunk_tokens + 1


def detach_state_tree(value: Any) -> Any:
    """Recursively detach tensor state without changing its container shape."""
    if torch.is_tensor(value):
        return value.detach()
    if isinstance(value, dict):
        return {k: detach_state_tree(v) for k, v in value.items()}
    if isinstance(value, list):
        return [detach_state_tree(v) for v in value]
    if isinstance(value, tuple):
        return tuple(detach_state_tree(v) for v in value)
    return value


def append_detached_kv_memory(
    memory: Optional[Mapping[str, Tensor]],
    current_k: Tensor,
    current_v: Tensor,
    *,
    max_history_tokens: int,
) -> dict[str, Tensor]:
    """Append the current block to detached K/V history and cap its length.

    Tensors use ``[..., sequence, dim]`` layout.  Returned tensors never carry
    gradients into earlier physical chunks.  ``max_history_tokens`` is the
    amount retained *for the next chunk*; a zero budget returns empty history.
    """
    if current_k.ndim < 2 or current_v.ndim < 2:
        raise ValueError("current_k/current_v must contain sequence and feature axes")
    if current_k.shape[:-1] != current_v.shape[:-1]:
        raise ValueError("current_k/current_v must share all axes except feature dim")
    max_history_tokens = int(max_history_tokens)
    if max_history_tokens < 0:
        raise ValueError("max_history_tokens must be non-negative")

    k = current_k.detach()
    v = current_v.detach()
    if memory is not None:
        old_k = memory.get("k")
        old_v = memory.get("v")
        if old_k is None or old_v is None:
            raise ValueError("logical K/V memory must contain both 'k' and 'v'")
        if old_k.shape[:-2] != k.shape[:-2] or old_v.shape[:-2] != v.shape[:-2]:
            raise ValueError("logical K/V memory batch/head geometry changed")
        if old_k.shape[-1] != k.shape[-1] or old_v.shape[-1] != v.shape[-1]:
            raise ValueError("logical K/V memory feature dimensions changed")
        k = torch.cat((old_k.detach(), k), dim=-2)
        v = torch.cat((old_v.detach(), v), dim=-2)

    if max_history_tokens == 0:
        return {"k": k[..., :0, :], "v": v[..., :0, :]}
    if k.shape[-2] > max_history_tokens:
        k = k[..., -max_history_tokens:, :]
        v = v[..., -max_history_tokens:, :]
    return {"k": k.contiguous().detach(), "v": v.contiguous().detach()}


def retain_detached_kv_tail(
    combined_k: Tensor,
    combined_v: Tensor,
    *,
    max_history_tokens: int,
) -> dict[str, Tensor]:
    """Return a detached tail view over already-combined K/V storage.

    Unlike :func:`append_detached_kv_memory`, this helper performs no concat.
    It is intended for the hot path where the attention call already materialized
    ``prefix + current`` and that exact buffer can become the next chunk's memory.
    """
    if combined_k.ndim < 2 or combined_v.ndim < 2:
        raise ValueError("combined_k/combined_v must contain sequence and feature axes")
    if combined_k.shape[:-1] != combined_v.shape[:-1]:
        raise ValueError("combined_k/combined_v must share all axes except feature dim")
    max_history_tokens = int(max_history_tokens)
    if max_history_tokens < 0:
        raise ValueError("max_history_tokens must be non-negative")
    if max_history_tokens == 0:
        return {
            "k": combined_k[..., :0, :].detach(),
            "v": combined_v[..., :0, :].detach(),
        }
    start = max(0, int(combined_k.shape[-2]) - max_history_tokens)
    return {
        "k": combined_k[..., start:, :].detach(),
        "v": combined_v[..., start:, :].detach(),
    }


__all__ = [
    "LogicalContextGeometry",
    "packed_lm_chunk_advance",
    "normalize_dao_conv_initial_state",
    "append_detached_kv_memory",
    "detach_state_tree",
    "retain_detached_kv_tail",
]
