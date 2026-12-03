from __future__ import annotations

from .native import TorchRMSNormSiLUMLP, bf16_swiglu

_LAZY = {
    "build_bf16_trunk_mlp": ".optimized.install",
    "install_bf16_te_linears": ".optimized.install",
    "install_bf16_fast_linears": ".optimized.install",
    "verify_bf16_gemm_model": ".optimized.install",
    "FastBF16RMSNormSiLUMLP": ".optimized.recompute_mlp",
    "FastBF16Linear": ".optimized.fast_linear",
    "FastBF16RMSNormLinear": ".optimized.fast_linear",
    "materialize_bf16_accumulated_grads": ".optimized.wgrad_runtime",
    "reset_bf16_accumulated_grads": ".optimized.wgrad_runtime",
    "snapshot_bf16_capture_state": ".optimized.wgrad_runtime",
    "restore_bf16_capture_state": ".optimized.wgrad_runtime",
}

__all__ = ["TorchRMSNormSiLUMLP", "bf16_swiglu", *_LAZY]


def __getattr__(name: str):
    target = _LAZY.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    return getattr(importlib.import_module(target, __name__), name)
