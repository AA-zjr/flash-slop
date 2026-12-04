import os
from pathlib import Path
_source = os.environ.get("SOURCE_SITE")
if _source:
    _p = str(Path(_source) / "fla" / "ops" / "gla")
    if _p not in __path__:
        __path__.append(_p)
_bundled = Path(__file__).resolve().parents[6] / "fla" / "fla" / "ops" / "gla"
if _bundled.is_dir():
    _bp = str(_bundled)
    if _bp not in __path__:
        __path__.append(_bp)
from .chunk import chunk_gla
from .fused_chunk import fused_chunk_gla
from .fused_recurrent import fused_recurrent_gla
__all__ = ["chunk_gla", "fused_chunk_gla", "fused_recurrent_gla"]
