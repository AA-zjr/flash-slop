"""NVIDIA Transformer Engine probe, microbatch protocol and FP8 runtime state.

Lowest layer of the BF16 GEMM stack: it owns the single
``import transformer_engine.pytorch`` attempt and every piece of mutable TE
global state.

``TE_FIRST_MICROBATCH`` and the ``TE_FP8_*`` trio are written through ``global``
statements, so this module is their **single owner**. Readers must go through
the module object (``te_backend.TE_FIRST_MICROBATCH``) rather than
``from ... import TE_FIRST_MICROBATCH``, which would capture a snapshot and
never observe an update.

FP8 recipe construction and the in-place Linear conversion live in
``train.optimizations.te_fp8_backend``, which imports this probe rather than
repeating it. With no FP8 autocast active, everything here is a plain BF16 path.
"""

from __future__ import annotations

import contextlib
import os

import torch

USE_TE = False
TE_IMPORT_ERROR = None
TE_VERSION = None
TE_FP8_RUNTIME_ENABLED = False
TE_FP8_RECIPE_OBJECT = None
TE_FP8_CACHE_WEIGHTS = True
TE_FIRST_MICROBATCH = None
FUSED_MLP_STATE_MIGRATED = False
TE_RMSNORM_BACKEND = os.environ.get("RMSNORM_BACKEND", "auto").lower()

# Bound unconditionally so ``from .te_backend import USE_TE, te`` resolves even
# when Transformer Engine is missing. Downstream modules pair these with their
# own ``None`` fallbacks, which is the documented "callers must check" contract;
# leaving them unbound instead turned a missing optional dependency into an
# ImportError that bypassed every fail-closed RuntimeError below it.
te = None
TEFormat = None
TEDelayedScaling = None
TEFloat8CurrentScaling = None
TEMXFP8BlockScaling = None

try:
    import transformer_engine.pytorch as te
    from transformer_engine.common.recipe import Format as TEFormat
    from transformer_engine.common.recipe import DelayedScaling as TEDelayedScaling
    try:
        from transformer_engine.common.recipe import Float8CurrentScaling as TEFloat8CurrentScaling
    except Exception:
        TEFloat8CurrentScaling = None
    try:
        from transformer_engine.common.recipe import MXFP8BlockScaling as TEMXFP8BlockScaling
    except Exception:
        TEMXFP8BlockScaling = None
    try:
        from importlib.metadata import version as _package_version
        TE_VERSION = _package_version("transformer-engine")
    except Exception:
        TE_VERSION = "unknown"
    USE_TE = True
    print(f"✅ NVIDIA Transformer Engine detected: version={TE_VERSION}.")
except Exception as e:
    TE_IMPORT_ERROR = repr(e)
    print(f"⚠️ NVIDIA Transformer Engine unavailable: {TE_IMPORT_ERROR}")


def set_te_first_microbatch(is_first):
    """Tell TE Linear whether weights may be reused across grad-accum microbatches."""
    global TE_FIRST_MICROBATCH
    if TE_FP8_RUNTIME_ENABLED and TE_FP8_CACHE_WEIGHTS:
        TE_FIRST_MICROBATCH = bool(is_first)
    else:
        TE_FIRST_MICROBATCH = None


def te_fp8_autocast_context():
    """Version-compatible TE quantization autocast context."""
    if not (USE_TE and TE_FP8_RUNTIME_ENABLED):
        return contextlib.nullcontext()
    if hasattr(te, "autocast"):
        return te.autocast(enabled=True, recipe=TE_FP8_RECIPE_OBJECT)
    return te.fp8_autocast(enabled=True, fp8_recipe=TE_FP8_RECIPE_OBJECT)
