from __future__ import annotations

_SUBMODULES = (
    "te_backend",
    "te_linear",
    "fused_rmsnorm_silu_mlp",
    "module_utils",
    "wgrad_runtime",
    "triton_silu",
    "fast_linear",
    "recompute_mlp",
    "install",
    "dense_mlp_compile",
)

__all__ = list(_SUBMODULES)


def __getattr__(name: str):
    if name in _SUBMODULES:
        import importlib

        return importlib.import_module(f"{__name__}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
