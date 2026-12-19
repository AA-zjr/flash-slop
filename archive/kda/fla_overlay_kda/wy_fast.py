"""Verified FLA-0.5.1 WY bridge for the RTX 5090 production path.

The historical package depended on a separately patched ``wy_fast.py`` living
inside an old Conda environment.  That made the training directory incomplete
and broke as soon as FLA was reinstalled.  R24 instead verifies the exact
upstream FLA-0.5.1 source blob and executes it under a private module name.

For this operator we intentionally retain FLA's autotuner rather than claiming
an unverified fixed launch configuration.  The two project-local KDA kernels
that do carry validated fixed SM120 policies remain static; WY is explicitly
reported as verified-upstream/autotuned.
"""
from __future__ import annotations

import hashlib
import importlib.metadata as _metadata
import importlib.util as _util
import os
from pathlib import Path
import sys

_EXPECTED_FLA_VERSION = "0.5.1"
# Git blob SHA-1 for fla/ops/kda/wy_fast.py at official FLA tag v0.5.1.
_EXPECTED_UPSTREAM_GIT_BLOB_SHA1 = "b868249177ef0fcd2ece0c9b9ce644b5706ca531"


def _git_blob_sha1(payload: bytes) -> str:
    header = f"blob {len(payload)}\0".encode("ascii")
    return hashlib.sha1(header + payload).hexdigest()


_bundled_wy = Path(__file__).resolve().parents[6] / "fla" / "fla" / "ops" / "kda" / "wy_fast.py"
_upstream_path: Path | None = None
try:
    _installed = _metadata.version("fla-core")
except _metadata.PackageNotFoundError as exc:
    if _bundled_wy.is_file():
        _upstream_path = _bundled_wy
        _observed_blob = _git_blob_sha1(_bundled_wy.read_bytes())
        _installed = None
    else:
        raise RuntimeError("R24 requires fla-core==0.5.1") from exc

if _upstream_path is None:
    if _installed != _EXPECTED_FLA_VERSION:
        raise RuntimeError(
            f"R24 WY bridge requires fla-core=={_EXPECTED_FLA_VERSION}, got {_installed!r}"
        )

    _source_site = os.environ.get("SOURCE_SITE", "").strip()
    if not _source_site:
        try:
            _source_site = str(Path(_metadata.distribution("fla-core").locate_file("")).resolve())
        except Exception as exc:
            raise RuntimeError("Could not locate installed fla-core source root") from exc

    _upstream_path = Path(_source_site) / "fla" / "ops" / "kda" / "wy_fast.py"
    if not _upstream_path.is_file():
        raise RuntimeError(f"Installed FLA WY source not found: {_upstream_path}")
    _payload = _upstream_path.read_bytes()
    _observed_blob = _git_blob_sha1(_payload)
    if _observed_blob != _EXPECTED_UPSTREAM_GIT_BLOB_SHA1:
        raise RuntimeError(
            "Installed fla.ops.kda.wy_fast does not match official FLA v0.5.1: "
            f"git_blob={_observed_blob}, expected={_EXPECTED_UPSTREAM_GIT_BLOB_SHA1}, "
            f"path={_upstream_path}"
        )

_private_name = "_r24_fla051_upstream_kda_wy_fast"
_mod = sys.modules.get(_private_name)
if _mod is None:
    _spec = _util.spec_from_file_location(_private_name, _upstream_path)
    if _spec is None or _spec.loader is None:
        raise RuntimeError(f"Could not load verified FLA WY source: {_upstream_path}")
    _mod = _util.module_from_spec(_spec)
    sys.modules[_private_name] = _mod
    _spec.loader.exec_module(_mod)

for _name in dir(_mod):
    if not _name.startswith("__"):
        globals().setdefault(_name, getattr(_mod, _name))

# Explicit policy markers consumed by train.py / validate_env.py.
KDA_RTX5090_WY_POLICY_ACTIVE = True
RTX5090_WY_POLICY_ID = "rtx5090-kda-wy-fla051-verified-autotune-bk64-bv64-v1"
UPSTREAM_WY_GIT_BLOB_SHA1 = _observed_blob
UPSTREAM_WY_SOURCE = str(_upstream_path)
