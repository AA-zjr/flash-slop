"""RMSNorm for the reference architectures.

Single public interface: :class:`RMSNorm` (pure PyTorch).
The fused Triton kernel lives in :mod:`train.rmsnorm.triton` and is opt-in.
"""

from .native import RMSNorm, rmsnorm

__all__ = ["RMSNorm", "rmsnorm"]
