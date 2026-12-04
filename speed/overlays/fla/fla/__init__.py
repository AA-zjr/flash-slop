"""Project-local thin overlay for the installed FLA 0.5.1 package."""
from __future__ import annotations

import os
from importlib import metadata
from pathlib import Path

_source = os.environ.get("SOURCE_SITE")
if _source:
    _p = str(Path(_source) / "fla")
    if _p not in __path__:
        __path__.append(_p)

_bundled = Path(__file__).resolve().parents[4] / "fla" / "fla"
if _bundled.is_dir():
    _bp = str(_bundled)
    if _bp not in __path__:
        __path__.append(_bp)

try:
    __version__ = metadata.version("fla-core")
except metadata.PackageNotFoundError:
    __version__ = "unknown"
