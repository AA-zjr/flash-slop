"""Cut Cross Entropy backend — optimization layer for ``train.cutce.native``.

Moved verbatim from the former monolithic ``train.py`` ("Optional fused / cut
cross entropy backends"). CutCE computes linear cross entropy without ever
materializing the full ``[N, vocab]`` logits tensor.

Priority:
  1) Explicit fused CE backend selected by LOSS_BACKEND env var.
  2) Cut Cross Entropy: computes linear CE without materializing full logits.
  3) Safe eager chunked CE fallback: not ideal, but kept outside torch.compile.
"""

from __future__ import annotations

import inspect
import importlib.metadata as importlib_metadata
import os

LOSS_REQUIRE_BACKEND = os.environ.get("LOSS_REQUIRE_BACKEND", "0") == "1"
LOSS_VALIDATION_ATOL = float(os.environ.get("LOSS_VALIDATION_ATOL", "0.05"))
LOSS_VALIDATION_RTOL = float(os.environ.get("LOSS_VALIDATION_RTOL", "0.01"))

USE_CUT_CE = False
CUT_CE_IMPORT_ERROR = None
CUT_CE_VERSION = None
CUT_CE_SOURCE = None
CUTCE_SM120_STATIC_TUNED = False
CUTCE_SM120_STATIC_TUNING_ID = None
try:
    from cut_cross_entropy import linear_cross_entropy, LinearCrossEntropyImpl
    from cut_cross_entropy import tl_autotune as _cutce_tl_autotune
    CUT_CE_VERSION = importlib_metadata.version("cut-cross-entropy")
    CUT_CE_SOURCE = inspect.getsourcefile(linear_cross_entropy)
    CUTCE_SM120_STATIC_TUNED = bool(
        getattr(_cutce_tl_autotune, "SM120_STATIC_TUNED", False)
    )
    CUTCE_SM120_STATIC_TUNING_ID = getattr(
        _cutce_tl_autotune, "SM120_STATIC_TUNING_ID", None
    )
    USE_CUT_CE = True
    print(
        f"✅ Cut Cross Entropy detected: version={CUT_CE_VERSION} | "
        f"source={CUT_CE_SOURCE} | sm120_static={CUTCE_SM120_STATIC_TUNED}."
    )
except Exception as e:
    linear_cross_entropy = None
    LinearCrossEntropyImpl = None
    CUT_CE_IMPORT_ERROR = repr(e)
    print(f"⚠️ Cut Cross Entropy unavailable: {CUT_CE_IMPORT_ERROR}")

try:
    from cut_cross_entropy.dense import dense_ignore_linear_cross_entropy
    CUTCE_DENSE_IGNORE_GRAPH_AVAILABLE = True
    CUTCE_DENSE_IGNORE_GRAPH_ERROR = None
except Exception as e:
    dense_ignore_linear_cross_entropy = None
    CUTCE_DENSE_IGNORE_GRAPH_AVAILABLE = False
    CUTCE_DENSE_IGNORE_GRAPH_ERROR = repr(e)

CUTCE_IMPL = os.environ.get("CUTCE_IMPL", "cce").strip().lower()
CUTCE_REQUIRE_SM120_STATIC = os.environ.get("CUTCE_REQUIRE_SM120_STATIC", "0") == "1"
CUTCE_REQUIRED_SM120_TUNING_ID = os.environ.get(
    "CUTCE_REQUIRED_SM120_TUNING_ID", ""
).strip()
CUTCE_FUSE_MAIN_MTP = os.environ.get("CUTCE_FUSE_MAIN_MTP", "0") == "1"
_CUTCE_DENSE_IGNORE_RAW = os.environ.get("CUTCE_DENSE_IGNORE", "1")
if _CUTCE_DENSE_IGNORE_RAW not in ("0", "1"):
    raise RuntimeError("CUTCE_DENSE_IGNORE must be 0 or 1")
CUTCE_DENSE_IGNORE = _CUTCE_DENSE_IGNORE_RAW == "1"
if CUTCE_DENSE_IGNORE and not CUTCE_DENSE_IGNORE_GRAPH_AVAILABLE:
    raise RuntimeError(f"Dense-ignore CutCE required but unavailable: {CUTCE_DENSE_IGNORE_GRAPH_ERROR}")
if CUTCE_REQUIRE_SM120_STATIC and not CUTCE_SM120_STATIC_TUNED:
    raise RuntimeError(
        "CUTCE_REQUIRE_SM120_STATIC=1 but the validated RTX 5090 CutCE overlay "
        "was not imported; refusing the generic heuristic path"
    )
if (
    CUTCE_REQUIRE_SM120_STATIC
    and CUTCE_REQUIRED_SM120_TUNING_ID
    and CUTCE_SM120_STATIC_TUNING_ID != CUTCE_REQUIRED_SM120_TUNING_ID
):
    raise RuntimeError(
        "CutCE SM120 tuning ID mismatch: "
        f"expected={CUTCE_REQUIRED_SM120_TUNING_ID!r}, "
        f"actual={CUTCE_SM120_STATIC_TUNING_ID!r}"
    )
_cutce_filter_raw = os.environ.get("CUTCE_FILTER_EPS", "high").strip().lower()
if _cutce_filter_raw in ("high", "auto"):
    CUTCE_FILTER_EPS = _cutce_filter_raw
elif _cutce_filter_raw in ("none", "null", "off"):
    CUTCE_FILTER_EPS = None
else:
    try:
        CUTCE_FILTER_EPS = float(_cutce_filter_raw)
    except ValueError as exc:
        raise RuntimeError(
            "CUTCE_FILTER_EPS must be high, auto, none, or a non-negative float"
        ) from exc
    if CUTCE_FILTER_EPS < 0:
        raise RuntimeError("CUTCE_FILTER_EPS must be non-negative")


def cutce_call_kwargs(ignore_index, reduction):
    """Return an explicit, version-stable CutCE execution policy."""
    if not USE_CUT_CE:
        raise RuntimeError("Cut Cross Entropy is unavailable")
    signature = inspect.signature(linear_cross_entropy)
    missing = [name for name in ("impl", "filter_eps") if name not in signature.parameters]
    if missing:
        raise RuntimeError(
            "Installed CutCE lacks required explicit controls: " + ", ".join(missing)
        )
    available_impls = {member.name.lower() for member in LinearCrossEntropyImpl}
    if CUTCE_IMPL not in available_impls:
        raise RuntimeError(
            f"CUTCE_IMPL={CUTCE_IMPL!r} is unavailable in CutCE {CUT_CE_VERSION}; "
            f"available={sorted(available_impls)}"
        )
    return {
        "ignore_index": ignore_index,
        "reduction": reduction,
        "impl": CUTCE_IMPL,
        "filter_eps": CUTCE_FILTER_EPS,
    }
