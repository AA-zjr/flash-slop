# R24 bridge: exact FLA v0.5.1 backend registry plus project-local TileLang D128 override.
from __future__ import annotations

import os
from pathlib import Path

_source = os.environ.get("SOURCE_SITE", "").strip()
if _source:
    _p = str(Path(_source) / "fla" / "ops" / "kda" / "backends")
    if _p not in __path__:
        __path__.append(_p)
_bundled = Path(__file__).resolve().parents[7] / "fla" / "fla" / "ops" / "kda" / "backends"
if _bundled.is_dir():
    _bp = str(_bundled)
    if _bp not in __path__:
        __path__.append(_bp)

try:
    from fla.ops.backends import BackendRegistry, dispatch
except ModuleNotFoundError:
    from fla.backends import BackendRegistry, dispatch
try:
    from fla.ops.kda.backends.flashkda import FlashKDABackend
except ModuleNotFoundError:
    FlashKDABackend = None
from fla.ops.kda.backends.tilelang import KDATileLangBackend

kda_registry = BackendRegistry("kda")
if FlashKDABackend is not None:
    kda_registry.register(FlashKDABackend())
kda_registry.register(KDATileLangBackend())

__all__ = ["dispatch", "kda_registry"]
