import os
import sys
from importlib import import_module
from importlib.machinery import ModuleSpec
from pathlib import Path
from types import ModuleType

_source = os.environ.get("SOURCE_SITE")
if _source:
    _p = str(Path(_source) / "fla" / "modules")
    if _p not in __path__:
        __path__.append(_p)
_bundled = Path(__file__).resolve().parents[5] / "fla" / "fla" / "modules"
if _bundled.is_dir():
    _bp = str(_bundled)
    if _bp not in __path__:
        __path__.append(_bp)

# Delegate initialization to upstream fla/modules/__init__.py if present so all
# aliases (e.g. fla.modules.l2norm -> fla.modules.norm.l2norm) stay exact.
for _base in list(__path__)[1:]:
    _upstream_init = Path(_base) / "__init__.py"
    if _upstream_init.is_file():
        exec(compile(_upstream_init.read_text(encoding="utf-8"), str(_upstream_init), "exec"), globals())
        break
