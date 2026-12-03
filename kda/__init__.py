"""Kimi Delta Attention.

Single public interface: :class:`KDAAttention` — the original implementation,
pure PyTorch. Everything else (the eager recurrence, the gated norm, the short
conv) is reachable through ``train.kda.native`` / ``train.kda.short_conv``;
optimizations live in :mod:`train.kda.triton`, one module per optimization.
"""

from .native import KDAAttention

__all__ = ["KDAAttention"]
