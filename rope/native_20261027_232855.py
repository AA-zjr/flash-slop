"""Original (reference) rotary position embedding.

Pure PyTorch, no third-party operator dependency. This is the numerical
gold standard for ``train.rope.triton.rope``.

Layout matches the production kernel: the head dimension is split in half and
the two halves form the rotation pairs, i.e. ``[x1, x2]`` with
``x1 = x[..., :D//2]`` and ``x2 = x[..., D//2:]``.
"""

from __future__ import annotations

import torch


def rope_cos_sin(seq_len: int, head_dim: int, *, theta: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Build ``[seq_len, head_dim // 2]`` cos/sin tables for split-half RoPE."""
    if head_dim <= 0 or head_dim % 2:
        raise ValueError(f"head_dim must be a positive even integer, got {head_dim}")
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    freqs = torch.outer(torch.arange(seq_len).float(), inv_freq)
    return torch.cos(freqs), torch.sin(freqs)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate ``x`` with precomputed split-half cos/sin tables.

    Args:
        x: ``[B, S, H, D]``
        cos: ``[S, D // 2]``
        sin: ``[S, D // 2]``
    """
    head_dim = x.size(-1)
    half = head_dim // 2
    if head_dim % 2:
        raise ValueError(f"apply_rope requires an even head_dim, got {head_dim}")
    if cos.shape[-1] != half or sin.shape[-1] != half:
        raise ValueError(
            f"cos/sin last dim {cos.shape[-1]}/{sin.shape[-1]} does not match head_dim//2={half}"
        )
    if cos.size(0) < x.size(1):
        raise ValueError(f"cos table covers {cos.size(0)} positions, input needs {x.size(1)}")

    x1 = x[..., :half]
    x2 = x[..., half:]
    c = cos[: x.size(1)].to(dtype=x.dtype).unsqueeze(0).unsqueeze(2)
    s = sin[: x.size(1)].to(dtype=x.dtype).unsqueeze(0).unsqueeze(2)
    return torch.cat((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1)


def build_rope_cache(seq_len: int, head_dim: int, *, theta: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Alias of :func:`rope_cos_sin` used by modules that register buffers."""
    return rope_cos_sin(seq_len, head_dim, theta=theta)
