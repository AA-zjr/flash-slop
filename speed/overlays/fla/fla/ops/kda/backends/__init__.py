# R24 bridge: exact FLA v0.5.1 backend registry plus project-local TileLang D128 override.
from __future__ import annotations

import os
from pathlib import Path

_source = os.environ.get("SOURCE_SITE", "").strip()
if _source:
    _p = str(Path(_source) / "fla" / "ops" / "kda" / "backends")
    if _p not in __path__:
        __path__.append(_p)

from fla.ops.backends import BackendRegistry, dispatch
from fla.ops.kda.backends.flashkda import FlashKDABackend
from fla.ops.kda.backends.tilelang import KDATileLangBackend

kda_registry = BackendRegistry("kda")
kda_registry.register(FlashKDABackend())
kda_registry.register(KDATileLangBackend())

__all__ = ["dispatch", "kda_registry"]
