from __future__ import annotations

from .graphed import GraphedMTPAndCutCELoss, compile_mtp_forward
from .module import MTPModule, build_mtp_modules
from .targets import compute_mtp_dense_targets, compute_mtp_loss

MTP_SOURCE_FILES: tuple[str, ...] = (
    "speed/mtp/__init__.py",
    "speed/mtp/module.py",
    "speed/mtp/targets.py",
    "speed/mtp/graphed.py",
)

__all__ = [
    "GraphedMTPAndCutCELoss",
    "MTPModule",
    "MTP_SOURCE_FILES",
    "build_mtp_modules",
    "compile_mtp_forward",
    "compute_mtp_dense_targets",
    "compute_mtp_loss",
]
