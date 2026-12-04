import os
from pathlib import Path
_source = os.environ.get("SOURCE_SITE")
if _source:
    _p = str(Path(_source) / "fla" / "ops")
    if _p not in __path__:
        __path__.append(_p)

_bundled = Path(__file__).resolve().parents[5] / "fla" / "fla" / "ops"
if _bundled.is_dir():
    _bp = str(_bundled)
    if _bp not in __path__:
        __path__.append(_bp)
