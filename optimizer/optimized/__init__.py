"""Muon + Lion-8bit optimizer optimizations. Import explicitly to opt in.

``compiled_newton_schulz``  torch.compile'd NS5 with a configurable input dtype
``pinned_host_muon``        raw-FP32 pinned-host Muon with two CUDA staging slabs
``inventory``               frozen production-order tensor inventory + SHA contract

Importing ``compiled_newton_schulz`` mutates global torch matmul-precision and
dynamo recompile-limit settings, as the original inline code did.
"""

from __future__ import annotations

_SUBMODULES = ("compiled_newton_schulz", "pinned_host_muon", "inventory")

__all__ = list(_SUBMODULES)


def __getattr__(name: str):
    if name in _SUBMODULES:
        import importlib

        return importlib.import_module(f"{__name__}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
