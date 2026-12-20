"""Top-level public facade for the ``speed`` LLM pretraining & operator library.

Uses PEP 562 lazy attribute loading so importing ``speed`` or stdlib-only
runtime modules (such as ``speed.runtime.bootstrap``) never triggers premature
``torch`` or CUDA initialization.
"""

from __future__ import annotations

import importlib
from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # Core model & architecture
    "GPTConfig": ("speed.model", "GPTConfig"),
    "GPT": ("speed.model", "GPT"),
    "Block": ("speed.model", "Block"),
    "GDN2Attention": ("speed.gdn2", "GDN2Attention"),
    "NativeMLASelfAttention": ("speed.mla", "NativeMLASelfAttention"),
    "RMSNorm": ("speed.rmsnorm", "RMSNorm"),
    "MTPModule": ("speed.mtp", "MTPModule"),
    # Optimization & precision installation
    "install_model_optimizations": ("speed.optimize", "install_model_optimizations"),
    "install_fused_mlp_optimizations": ("speed.optimize", "install_fused_mlp_optimizations"),
    "apply_fp8_training_if_enabled": ("speed.fp8", "apply_fp8_training_if_enabled"),
    # Optimizer & LR schedule
    "build_optimizer": ("speed.optim", "build_optimizer"),
    "get_lr": ("speed.optim", "get_lr"),
    "CompositeOptimizer": ("speed.optim", "CompositeOptimizer"),
    "R17PinnedHostMuon": ("speed.optim", "R17PinnedHostMuon"),
    # Data, runtime & experiment tracking
    "open_train_stream": ("speed.data", "open_train_stream"),
    "StructuredOnlinePacker": ("speed.data", "StructuredOnlinePacker"),
    "prepare_runtime": ("speed.runtime", "prepare_runtime"),
    "create_experiment_tracker": ("speed.runtime.tracking", "create_experiment_tracker"),
}

__all__ = list(_LAZY_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module 'speed' has no attribute {name!r}")
    mod_name, attr_name = target
    mod = importlib.import_module(mod_name)
    value = getattr(mod, attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals().keys()) | set(__all__))
