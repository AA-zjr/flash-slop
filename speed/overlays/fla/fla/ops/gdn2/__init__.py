import os
from pathlib import Path

_source = os.environ.get("SOURCE_SITE")
if _source:
    _p = str(Path(_source) / "fla" / "ops" / "gdn2")
    if _p not in __path__:
        __path__.append(_p)
_bundled = Path(__file__).resolve().parents[6] / "fla" / "fla" / "ops" / "gdn2"
if _bundled.is_dir():
    _bp = str(_bundled)
    if _bp not in __path__:
        __path__.append(_bp)

from .chunk import chunk_gdn2
from .fused_recurrent import fused_recurrent_gdn2
from .naive import naive_chunk_gdn2, naive_recurrent_gdn2

__all__ = [
    "chunk_gdn2",
    "fused_recurrent_gdn2",
    "naive_chunk_gdn2",
    "naive_recurrent_gdn2",
]
