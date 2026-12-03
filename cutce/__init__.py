"""Large-vocab linear cross entropy.

Single public interface: :func:`linear_cross_entropy` (pure PyTorch chunked
reference). Optimized backends live in :mod:`train.cutce.triton` and the
validate-then-dispatch router in :mod:`train.cutce.dispatch`; both are opt-in.
"""

from .native import linear_cross_entropy, safe_chunked_linear_cross_entropy

__all__ = ["linear_cross_entropy", "safe_chunked_linear_cross_entropy"]
