"""RMSNorm Triton optimization layer. Import explicitly to opt in."""

from .rmsnorm import (
    MAX_FUSED_RMSNORM_COLS,
    FusedRMSNormFunc,
    can_use_fused_rmsnorm,
    fused_rmsnorm,
)

__all__ = [
    "fused_rmsnorm",
    "FusedRMSNormFunc",
    "can_use_fused_rmsnorm",
    "MAX_FUSED_RMSNORM_COLS",
]
