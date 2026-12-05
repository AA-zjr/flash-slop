"""Optional fused / Cut Cross Entropy backends and fail-closed policy controls.

Priority:
  1) Explicit fused CE backend selected by LOSS_BACKEND env var.
  2) Cut Cross Entropy: computes linear CE without materializing full logits.
  3) Safe eager chunked CE fallback: not ideal, but kept outside torch.compile.
"""

from __future__ import annotations

import importlib.metadata as importlib_metadata
import inspect
import os
from typing import Any

from .fused_chunked_ce import (
    TRITON_AVAILABLE as _FUSED_CHUNKED_CE_TRITON_AVAILABLE,
    TRITON_IMPORT_ERROR as _FUSED_CHUNKED_CE_TRITON_ERROR,
    fused_chunked_linear_cross_entropy,
    fused_chunked_main_mtp_combined_linear_cross_entropy,
    fused_chunked_main_mtp_linear_cross_entropy,
    get_fused_chunked_ce_stats,
)

LOSS_REQUIRE_BACKEND: bool = os.environ.get("LOSS_REQUIRE_BACKEND", "0") == "1"
LOSS_VALIDATION_ATOL: float = float(os.environ.get("LOSS_VALIDATION_ATOL", "0.05"))
LOSS_VALIDATION_RTOL: float = float(os.environ.get("LOSS_VALIDATION_RTOL", "0.01"))


def resolve_default_fused_chunked_ce_chunk_size(
    raw_value: str | int | None = None,
    *,
    vocab_size: int = 65536,
    total_vram_bytes: int | None = None,
) -> int:
    """Resolve safe, high-throughput chunk size for zero-atomic Fused Chunked CE.

    On >=20 GiB GPUs (L4 22G, RTX 4090/5090 24-32G, A100/H100/H200 40-141G) with
    V<=65536, chunk_size=4096 cuts [V, D] d_weight read-modify-write traffic by 4x
    (-32.7 ms/step on L4) for a 512 MiB transient logits buffer freed before backward.
    Larger vocabs or <20 GiB GPUs automatically scale down to keep scratchpad bounded.
    """
    raw = (
        os.environ.get("FUSED_CHUNKED_CE_CHUNK_SIZE", "auto")
        if raw_value is None
        else str(raw_value)
    ).strip().lower()
    if raw not in ("", "auto"):
        val = int(raw)
        if val < 1:
            raise RuntimeError("FUSED_CHUNKED_CE_CHUNK_SIZE must be >= 1")
        return val
    vram = total_vram_bytes
    if vram is None:
        try:
            import torch

            if torch.cuda.is_available():
                vram = int(torch.cuda.get_device_properties(0).total_memory)
        except Exception:
            vram = None
    if vram is None or int(vram) < (20 << 30):
        return 1024
    # Cap transient BF16 logits scratchpad at <= 512 MiB (4096 rows at V=65536).
    max_scratch_bytes = 512 << 20
    row_bytes = max(1, int(vocab_size)) * 2
    for cand in (4096, 2048, 1024):
        if cand * row_bytes <= max_scratch_bytes:
            return cand
    return 1024


USE_FUSED_CHUNKED_CE: bool = True
FUSED_CHUNKED_CE_TRITON_AVAILABLE: bool = bool(_FUSED_CHUNKED_CE_TRITON_AVAILABLE)
FUSED_CHUNKED_CE_TRITON_ERROR: str | None = _FUSED_CHUNKED_CE_TRITON_ERROR
FUSED_CHUNKED_CE_CHUNK_SIZE: int = resolve_default_fused_chunked_ce_chunk_size(
    vocab_size=int(os.environ.get("VOCAB_SIZE", "65536"))
)
FUSED_CHUNKED_CE_REQUIRE_TRITON: bool = (
    os.environ.get("FUSED_CHUNKED_CE_REQUIRE_TRITON", "0") == "1"
)

USE_LIGER_FLCE: bool = False
LIGER_FLCE_IMPORT_ERROR: str | None = None
LigerFusedLinearCrossEntropyLoss: Any = None
try:
    from liger_kernel.transformers import (
        LigerFusedLinearCrossEntropyLoss as _LigerFLCE,
    )

    LigerFusedLinearCrossEntropyLoss = _LigerFLCE
    USE_LIGER_FLCE = True
    print("✅ Liger FusedLinearCrossEntropyLoss detected.")
except Exception as _exc:
    LigerFusedLinearCrossEntropyLoss = None
    USE_LIGER_FLCE = False
    LIGER_FLCE_IMPORT_ERROR = repr(_exc)
    print(f"⚠️ Liger FusedLinearCrossEntropyLoss unavailable: {LIGER_FLCE_IMPORT_ERROR}")

USE_CUT_CE: bool = False
CUT_CE_IMPORT_ERROR: str | None = None
CUT_CE_VERSION: str | None = None
CUT_CE_SOURCE: str | None = None
CUTCE_SM120_STATIC_TUNED: bool = False
CUTCE_SM120_STATIC_TUNING_ID: str | None = None
linear_cross_entropy: Any = None
LinearCrossEntropyImpl: Any = None
try:
    from cut_cross_entropy import (
        LinearCrossEntropyImpl as _LinearCrossEntropyImpl,
        linear_cross_entropy as _linear_cross_entropy,
    )
    from cut_cross_entropy import tl_autotune as _cutce_tl_autotune

    linear_cross_entropy = _linear_cross_entropy
    LinearCrossEntropyImpl = _LinearCrossEntropyImpl
    try:
        CUT_CE_VERSION = importlib_metadata.version("cut-cross-entropy")
    except Exception:
        CUT_CE_VERSION = "unknown"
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
except Exception as _exc:
    linear_cross_entropy = None
    LinearCrossEntropyImpl = None
    USE_CUT_CE = False
    CUT_CE_IMPORT_ERROR = repr(_exc)
    print(f"⚠️ Cut Cross Entropy unavailable: {CUT_CE_IMPORT_ERROR}")

dense_ignore_linear_cross_entropy: Any = None
CUTCE_DENSE_IGNORE_GRAPH_AVAILABLE: bool = False
CUTCE_DENSE_IGNORE_GRAPH_ERROR: str | None = None
try:
    from cut_cross_entropy.dense import (
        dense_ignore_linear_cross_entropy as _dense_ignore_lce,
    )

    dense_ignore_linear_cross_entropy = _dense_ignore_lce
    CUTCE_DENSE_IGNORE_GRAPH_AVAILABLE = True
    CUTCE_DENSE_IGNORE_GRAPH_ERROR = None
except Exception as _exc:
    dense_ignore_linear_cross_entropy = None
    CUTCE_DENSE_IGNORE_GRAPH_AVAILABLE = False
    CUTCE_DENSE_IGNORE_GRAPH_ERROR = repr(_exc)

CUTCE_IMPL: str = os.environ.get("CUTCE_IMPL", "cce").strip().lower()
CUTCE_REQUIRE_SM120_STATIC: bool = (
    os.environ.get("CUTCE_REQUIRE_SM120_STATIC", "0") == "1"
)
CUTCE_REQUIRED_SM120_TUNING_ID: str = os.environ.get(
    "CUTCE_REQUIRED_SM120_TUNING_ID", ""
).strip()
CUTCE_FUSE_MAIN_MTP: bool = os.environ.get("CUTCE_FUSE_MAIN_MTP", "0") == "1"

_CUTCE_DENSE_IGNORE_RAW: str = os.environ.get("CUTCE_DENSE_IGNORE", "1")
if _CUTCE_DENSE_IGNORE_RAW not in ("0", "1"):
    raise RuntimeError("CUTCE_DENSE_IGNORE must be 0 or 1")
CUTCE_DENSE_IGNORE: bool = _CUTCE_DENSE_IGNORE_RAW == "1"


def _validate_cutce_contracts() -> None:
    """Enforce fail-closed CutCE overlay contracts whenever CutCE is selected."""
    if CUTCE_DENSE_IGNORE and not CUTCE_DENSE_IGNORE_GRAPH_AVAILABLE:
        raise RuntimeError(
            f"Dense-ignore CutCE required but unavailable: {CUTCE_DENSE_IGNORE_GRAPH_ERROR}"
        )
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

_cutce_filter_raw: str = os.environ.get("CUTCE_FILTER_EPS", "high").strip().lower()
CUTCE_FILTER_EPS: str | float | None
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


def cutce_call_kwargs(ignore_index: int, reduction: str) -> dict[str, Any]:
    """Return an explicit, version-stable CutCE execution policy."""
    _validate_cutce_contracts()
    if not USE_CUT_CE or linear_cross_entropy is None or LinearCrossEntropyImpl is None:
        raise RuntimeError("Cut Cross Entropy is unavailable")
    signature = inspect.signature(linear_cross_entropy)
    missing = [
        name for name in ("impl", "filter_eps") if name not in signature.parameters
    ]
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


def build_liger_flce_loss(ignore_index: int = -1) -> Any:
    if not USE_LIGER_FLCE or LigerFusedLinearCrossEntropyLoss is None:
        return None
    # Liger versions differ slightly across releases. Try the most useful init first.
    for kwargs in (
        {"ignore_index": ignore_index, "reduction": "mean"},
        {"ignore_index": ignore_index},
        {},
    ):
        try:
            return LigerFusedLinearCrossEntropyLoss(**kwargs)
        except TypeError:
            continue
    return None


def validate_loss_backend_config(loss_backend: str) -> None:
    """Fail closed at startup if the requested loss backend is invalid or unavailable."""
    backend = str(loss_backend).lower()
    if backend not in ("cut", "fused_chunked", "liger", "chunked"):
        raise RuntimeError(
            "LOSS_BACKEND must be one of: cut, fused_chunked, liger, chunked"
        )
    if LOSS_REQUIRE_BACKEND:
        if backend == "cut" and not USE_CUT_CE:
            raise RuntimeError(
                f"LOSS_BACKEND=cut is required but unavailable: {CUT_CE_IMPORT_ERROR}"
            )
        if backend == "liger" and not USE_LIGER_FLCE:
            raise RuntimeError(
                f"LOSS_BACKEND=liger is required but unavailable: {LIGER_FLCE_IMPORT_ERROR}"
            )
        if (
            backend == "fused_chunked"
            and FUSED_CHUNKED_CE_REQUIRE_TRITON
            and not FUSED_CHUNKED_CE_TRITON_AVAILABLE
        ):
            raise RuntimeError(
                "LOSS_BACKEND=fused_chunked with FUSED_CHUNKED_CE_REQUIRE_TRITON=1 "
                f"requires Triton: {FUSED_CHUNKED_CE_TRITON_ERROR}"
            )
    if backend == "cut" and USE_CUT_CE:
        # Fail during startup instead of silently changing implementation or
        # filtering policy on a CutCE package upgrade.
        cutce_call_kwargs(ignore_index=-1, reduction="mean")
    elif backend == "cut" and LOSS_REQUIRE_BACKEND:
        _validate_cutce_contracts()
