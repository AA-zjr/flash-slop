"""RoPE for the reference architectures.

Single public interface: :func:`apply_rope` (pure PyTorch).
The Triton kernel lives in :mod:`train.rope.triton` and is opt-in.
"""

from .native import apply_rope, build_rope_cache, rope_cos_sin

__all__ = ["apply_rope", "rope_cos_sin", "build_rope_cache"]
