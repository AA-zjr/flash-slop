from __future__ import annotations

from .module import (
    RMSNorm,
    TE_RMSNORM_BACKEND,
    TE_RMSNORM_IMPORT_ERROR,
    USE_TE_RMSNORM,
    install_rmsnorm_optimizations,
    resolve_effective_rmsnorm_backend,
    validate_rmsnorm_backend,
)
from .native import NativeRMSNorm, rmsnorm_ref
from .triton_kernel import (
    FusedRMSNormFunc,
    MAX_FUSED_RMSNORM_COLS,
    _RMSNORM_BWD_GROUP_M,
    fused_rmsnorm,
)

RMSNORM_SOURCE_FILES: tuple[str, ...] = (
    "speed/rmsnorm/__init__.py",
    "speed/rmsnorm/native.py",
    "speed/rmsnorm/triton_kernel.py",
    "speed/rmsnorm/module.py",
)

__all__ = [
    "FusedRMSNormFunc",
    "MAX_FUSED_RMSNORM_COLS",
    "NativeRMSNorm",
    "RMSNORM_SOURCE_FILES",
    "RMSNorm",
    "TE_RMSNORM_BACKEND",
    "TE_RMSNORM_IMPORT_ERROR",
    "USE_TE_RMSNORM",
    "_RMSNORM_BWD_GROUP_M",
    "fused_rmsnorm",
    "install_rmsnorm_optimizations",
    "resolve_effective_rmsnorm_backend",
    "rmsnorm_ref",
    "validate_rmsnorm_backend",
]
