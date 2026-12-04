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
    try:
        __version__ = metadata.version("flash-linear-attention")
    except metadata.PackageNotFoundError:
        __version__ = "0.6.0"
        _bundled_init = _bundled / "__init__.py"
        if _bundled_init.is_file():
            for _line in _bundled_init.read_text(encoding="utf-8", errors="ignore").splitlines():
                _line = _line.strip()
                if _line.startswith("__version__") and "=" in _line:
                    _cand = _line.split("=", 1)[1].strip().strip("\"'")
                    if _cand:
                        __version__ = _cand
                    break
