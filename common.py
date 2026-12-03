"""Shared helpers for the architecture reference package.

Kept dependency-free so every ``native`` module stays importable without
triton, fla, Transformer Engine, flash-attn or causal-conv1d.
"""

from __future__ import annotations

import contextlib
import os
from dataclasses import dataclass
from typing import Any

import torch

NSYS_NVTX = os.environ.get("NSYS_NVTX", "0") == "1"


def next_power_of_2(x: int) -> int:
    return 1 << (int(x) - 1).bit_length()


@contextlib.contextmanager
def nvtx_range(name):
    """Push/pop an NVTX range; inert unless NSYS_NVTX=1."""
    if NSYS_NVTX and torch.cuda.is_available():
        torch.cuda.nvtx.range_push(str(name))
        try:
            yield
        finally:
            torch.cuda.nvtx.range_pop()
    else:
        yield


def detach_state_tree(value: Any) -> Any:
    """Detach every tensor in a nested dict/list/tuple state tree."""
    if isinstance(value, torch.Tensor):
        return value.detach()
    if isinstance(value, dict):
        return {key: detach_state_tree(item) for key, item in value.items()}
    if isinstance(value, list):
        return [detach_state_tree(item) for item in value]
    if isinstance(value, tuple):
        return tuple(detach_state_tree(item) for item in value)
    return value


def state_tree_template(value: Any) -> Any:
    """Structure template for a state tree; tensor slots become None."""
    if isinstance(value, torch.Tensor):
        return None
    if isinstance(value, dict):
        return {key: state_tree_template(item) for key, item in value.items()}
    if isinstance(value, list):
        return [state_tree_template(item) for item in value]
    if isinstance(value, tuple):
        return tuple(state_tree_template(item) for item in value)
    return value


def flatten_state_tensors(value: Any, out: list) -> None:
    if isinstance(value, torch.Tensor):
        out.append(value)
    elif isinstance(value, dict):
        for item in value.values():
            flatten_state_tensors(item, out)
    elif isinstance(value, (list, tuple)):
        for item in value:
            flatten_state_tensors(item, out)


def rebuild_state_tree(template: Any, tensors: list, cursor: list) -> Any:
    if template is None:
        value = tensors[cursor[0]]
        cursor[0] += 1
        return value
    if isinstance(template, dict):
        return {key: rebuild_state_tree(item, tensors, cursor) for key, item in template.items()}
    if isinstance(template, list):
        return [rebuild_state_tree(item, tensors, cursor) for item in template]
    if isinstance(template, tuple):
        return tuple(rebuild_state_tree(item, tensors, cursor) for item in template)
    return template


def resolve_inference_dtype(dtype):
    """Normalize inference dtype arguments used by KV-cache helpers.

    Accepted values: None, torch.dtype, or strings: bf16/bfloat16, fp16/float16, fp32/float32.
    None means use the model's current dtype / caller's autocast context.
    """
    if dtype is None:
        return None
    if isinstance(dtype, torch.dtype):
        return dtype
    text = str(dtype).lower()
    if text in ("bf16", "bfloat16", "torch.bfloat16"):
        return torch.bfloat16
    if text in ("fp16", "float16", "half", "torch.float16"):
        return torch.float16
    if text in ("fp32", "float32", "torch.float32"):
        return torch.float32
    raise ValueError(f"Unknown inference dtype: {dtype!r}")


def autocast_context_for_tensor(tensor, inference_dtype=None):
    dtype = resolve_inference_dtype(inference_dtype)
    enabled = tensor.device.type == "cuda" and dtype is not None and dtype != torch.float32
    if enabled:
        return torch.amp.autocast(device_type="cuda", dtype=dtype, enabled=True)
    return contextlib.nullcontext()


def validate_cache_capacity(max_cache_len, prompt_len, hard_limit, name):
    max_cache_len = hard_limit if max_cache_len is None else int(max_cache_len)
    if max_cache_len < int(prompt_len):
        raise RuntimeError(f"{name} max_cache_len={max_cache_len} is smaller than prompt length {prompt_len}")
    if max_cache_len > int(hard_limit):
        raise RuntimeError(f"{name} max_cache_len={max_cache_len} exceeds block_size cache {hard_limit}")
    return max_cache_len


# ---------------------------------------------------------------------------
# Logical-context helpers — package-local copies so ``train`` never imports
# ``speed``; the reference modules must stay usable from a checkout without it.
# ---------------------------------------------------------------------------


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
    cache,
    reference_bcl,
    *,
    state_width: int,
):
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


def retain_detached_kv_tail(
    combined_k,
    combined_v,
    *,
    max_history_tokens: int,
) -> dict:
    """Return a detached tail view over already-combined K/V storage.

    No concat happens here; for the hot path where the attention call already
    materialized ``prefix + current`` and that exact buffer becomes the next
    chunk's memory.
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
