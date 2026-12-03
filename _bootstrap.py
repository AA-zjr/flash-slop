from __future__ import annotations

import os
import sys
from pathlib import Path

_PKG_DIR = Path(__file__).resolve().parent
_OVERLAY_ROOT = _PKG_DIR / "speed" if (_PKG_DIR / "speed").is_dir() else _PKG_DIR.parent / "speed"
_REPO_ROOT = _OVERLAY_ROOT.parent


def repo_root() -> Path:
    return _REPO_ROOT


def _find_fla_source_site() -> str:
    import importlib.machinery
    import importlib.util

    fla_overlay = os.path.realpath(_OVERLAY_ROOT / "overlays" / "fla")
    cand: Path | None = None
    try:
        import importlib.metadata as md

        cand = Path(md.distribution("fla-core").locate_file("")).resolve()
        if (cand / "fla").is_dir() and os.path.realpath(cand) != fla_overlay:
            return str(cand)
    except Exception:
        pass

    for spec in (
        importlib.util.find_spec("fla"),
        importlib.machinery.PathFinder.find_spec(
            "fla", [p for p in sys.path if p and os.path.realpath(p) != fla_overlay]
        ),
    ):
        if spec is None:
            continue
        locs = list(spec.submodule_search_locations or ())
        if spec.origin and spec.origin != "namespace":
            locs.insert(0, str(Path(spec.origin).resolve().parent))
        for loc in locs:
            parent = Path(loc).resolve().parent
            if (parent / "fla").is_dir() and os.path.realpath(parent) != fla_overlay:
                return str(parent)
    return str(cand) if cand is not None and cand.is_dir() else ""


def resolve_source_site() -> str:
    cached = os.environ.get("SOURCE_SITE", "").strip()
    if cached:
        return cached
    source_site = _find_fla_source_site()
    if source_site:
        os.environ["SOURCE_SITE"] = source_site
    return source_site


def overlay_paths() -> list[Path]:
    desired = [
        _OVERLAY_ROOT / "overlays" / "fla",
        _OVERLAY_ROOT / "overlays" / "cutce",
        _OVERLAY_ROOT / "overlays" / "flash",
        _OVERLAY_ROOT / "lib",
    ]
    return [path for path in desired if path.is_dir()]


def install_overlay_paths() -> list[str]:
    source_site = resolve_source_site()
    overlays = [str(p) for p in overlay_paths()]
    overlay_reals = {os.path.realpath(p) for p in overlays}
    sys.path[:] = overlays + [p for p in sys.path if not (p and os.path.realpath(p) in overlay_reals)]

    installed = list(overlays)
    if source_site and Path(source_site).is_dir():
        source_real = os.path.realpath(source_site)
        if source_real not in {os.path.realpath(p) for p in sys.path if p}:
            sys.path.append(source_site)
        installed.append(source_site)

    fla_overlay = _OVERLAY_ROOT / "overlays" / "fla"
    if fla_overlay.is_dir():
        os.environ.setdefault("KDA_D128_OVERLAY", str(fla_overlay))
    return installed
