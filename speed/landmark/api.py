"""Narrow public dispatch API with no implicit backend fallback."""

from __future__ import annotations

from typing import Literal, Optional

from torch import Tensor

from .reference import landmark_attention_factorized


def exact_landmark_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    block_size: int = 64,
    scale: Optional[float] = None,
    backend: Literal["reference", "triton"] = "triton",
) -> Tensor:
    if backend == "reference":
        return landmark_attention_factorized(
            q, k, v, block_size=block_size, scale=scale
        )
    if backend == "triton":
        from .triton_exact import triton_landmark_attention

        return triton_landmark_attention(
            q, k, v, block_size=block_size, scale=scale
        )
    raise ValueError(f"unknown Landmark Attention backend: {backend!r}")
