import os
from pathlib import Path

_source = os.environ.get("SOURCE_SITE")
if _source:
    _p = str(Path(_source) / "fla" / "modules" / "norm")
    if _p not in __path__:
        __path__.append(_p)
_bundled = Path(__file__).resolve().parents[6] / "fla" / "fla" / "modules" / "norm"
if _bundled.is_dir():
    _bp = str(_bundled)
    if _bp not in __path__:
        __path__.append(_bp)

for _base in list(__path__)[1:]:
    _upstream_init = Path(_base) / "__init__.py"
    if _upstream_init.is_file():
        exec(compile(_upstream_init.read_text(encoding="utf-8"), str(_upstream_init), "exec"), globals())
        break
