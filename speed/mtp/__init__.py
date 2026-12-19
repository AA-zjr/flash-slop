from __future__ import annotations

from .module import MTPModule, build_mtp_modules
from .targets import compute_mtp_dense_targets, compute_mtp_loss

MTP_SOURCE_FILES: tuple[str, ...] = (
    "speed/mtp/__init__.py",
    "speed/mtp/module.py",
    "speed/mtp/targets.py",
)

__all__ = [
    "MTPModule",
    "MTP_SOURCE_FILES",
    "build_mtp_modules",
    "compute_mtp_dense_targets",
    "compute_mtp_loss",
]
