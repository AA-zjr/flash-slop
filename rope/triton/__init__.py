"""RoPE Triton optimization layer. Import explicitly to opt in."""

from .rope import TritonRoPEFunc, apply_rope_triton

__all__ = ["apply_rope_triton", "TritonRoPEFunc"]
