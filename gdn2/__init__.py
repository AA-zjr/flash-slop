"""Gated DeltaNet 2.

Single public interface: :class:`GDN2Attention` — the original implementation,
pure PyTorch. Everything else (the eager recurrence, the per-head gated norm,
the short conv) is reachable through ``train.gdn2.native`` /
``train.gdn2.short_conv``; optimizations live in
:mod:`train.gdn2.triton`, one module per optimization.
"""

from .native import GDN2Attention

__all__ = ["GDN2Attention"]
