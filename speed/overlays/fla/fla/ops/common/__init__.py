import os
from pathlib import Path
_source = os.environ.get("SOURCE_SITE")
if _source:
    _p = str(Path(_source) / "fla" / "ops" / "common")
    if _p not in __path__:
        __path__.append(_p)
