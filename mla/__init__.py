"""Multi-head Latent Attention.

Single public interface: :class:`MLAAttention` — the original implementation,
pure PyTorch. Optimizations live in :mod:`train.mla.triton`, one module per
optimization, and are opt-in.
"""

from .native import MLAAttention

__all__ = ["MLAAttention"]
