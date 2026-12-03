"""Muon + Lion-8bit optimizer recipe.

Single public interface: :func:`build_optimizer` — the production factory that
pairs Muon (hidden 2D matrices) with bitsandbytes Lion-8bit (everything else)
behind one ``CompositeOptimizer``.

Layers
------
``native.py``
    The original implementation: quintic Newton-Schulz orthogonalization, the
    Muon optimizer, the composite wrapper and the Muon/aux parameter split.
    Pure PyTorch — no ``torch.compile``, no pinned-host staging, no
    bitsandbytes.
``lion8bit.py``
    The Lion half: optional bitsandbytes probe. Lion-8bit itself is supplied by
    ``bnb.optim.Lion8bit``; there is no reference reimplementation.
``build.py``
    ``build_optimizer``, the factory.
``optimized/``
    Optimizations, one module per optimization, opt-in:
    ``compiled_newton_schulz`` (drop-in ``zeropower_via_newtonschulz5``),
    ``pinned_host_muon`` (``R17PinnedHostMuon``), ``inventory`` (the frozen
    production tensor-order contract pinned-host Muon replays against).

``native.py`` never imports ``optimized/``; the dependency runs one way.

Every name below resolves lazily, so ``import train.optimizer`` has no side
effects. Importing ``build_optimizer`` deliberately does: it pulls in
``optimized.compiled_newton_schulz``, which raises global matmul precision and
the dynamo recompile limit. Import ``native`` directly for the side-effect-free
reference.
"""

from __future__ import annotations

_LAZY = {
    "build_optimizer": ".build",
    "Muon": ".native",
    "CompositeOptimizer": ".native",
    "newton_schulz5": ".native",
    "zeropower_via_newtonschulz5": ".native",
    "split_muon_aux_params": ".native",
}

__all__ = list(_LAZY)


def __getattr__(name: str):
    target = _LAZY.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    return getattr(importlib.import_module(target, __name__), name)
