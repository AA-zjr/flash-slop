"""Shared pure-PyTorch runtime helpers for ``train.py`` and ``speed.*`` packages."""

from __future__ import annotations

import contextlib
import os
from typing import Any

import torch

from .logical_context import (
    LogicalContextGeometry,
    normalize_dao_conv_initial_state,
    retain_detached_kv_tail,
)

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


def is_kimi_kda_layer(config, layer_idx) -> bool:
    """Layerwise Kimi Linear schedule: ratio linear-attn (GDN-2) layers followed by 1 MLA layer."""
    if not bool(getattr(config, "kimi_linear_enabled", False)):
        return False
    ratio = max(1, int(getattr(config, "kda_to_mla_ratio", 3)))
    layer_no = int(layer_idx) + 1
    if layer_no == int(getattr(config, "n_layer", layer_no)):
        return False
    return (layer_no % (ratio + 1)) != 0


__all__ = [
    "NSYS_NVTX",
    "LogicalContextGeometry",
    "is_kimi_kda_layer",
    "next_power_of_2",
    "nvtx_range",
    "detach_state_tree",
    "state_tree_template",
    "flatten_state_tensors",
    "rebuild_state_tree",
    "resolve_inference_dtype",
    "autocast_context_for_tensor",
    "validate_cache_capacity",
    "normalize_dao_conv_initial_state",
    "retain_detached_kv_tail",
]
