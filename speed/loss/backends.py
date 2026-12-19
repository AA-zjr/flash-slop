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
import sys
from pathlib import Path
from typing import Any

from .fused_chunked_ce import (
    TRITON_AVAILABLE as _FUSED_CHUNKED_CE_TRITON_AVAILABLE,
    TRITON_IMPORT_ERROR as _FUSED_CHUNKED_CE_TRITON_ERROR,
    fused_chunked_linear_cross_entropy,
    fused_chunked_main_mtp_combined_linear_cross_entropy,
    fused_chunked_main_mtp_linear_cross_entropy,
    get_fused_chunked_ce_stats,
    resolve_fp8_ce_mode,
)

LOSS_REQUIRE_BACKEND: bool = os.environ.get("LOSS_REQUIRE_BACKEND", "0") == "1"
LOSS_VALIDATION_ATOL: float = float(os.environ.get("LOSS_VALIDATION_ATOL", "0.05"))
LOSS_VALIDATION_RTOL: float = float(os.environ.get("LOSS_VALIDATION_RTOL", "0.01"))


def resolve_default_fused_chunked_ce_chunk_size(
    raw_value: str | int | None = None,
    *,
    vocab_size: int = 65536,
    total_vram_bytes: int | None = None,
    fp8_mode: str | None = None,
) -> int:
    """Resolve safe, high-throughput chunk size for zero-atomic Fused Chunked CE.

    On >=20 GiB GPUs (L4 22G, RTX 4090/5090 24-32G, A100/H100/H200 40-141G) with
    V<=65536:
      - BF16 mode: chunk_size=4096 (512 MiB transient logits buffer).
      - Hybrid/Full FP8 mode: chunk_size=2048 (accounts for E5M2 row/col scratchpads).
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
    # Cap transient scratchpad at <= 512 MiB (2B/elem BF16 => 4096 rows; 4B/elem FP8 => 2048 rows at V=65536).
    max_scratch_bytes = 512 << 20
    eff_fp8 = resolve_fp8_ce_mode(fp8_mode) if fp8_mode is not None else "0"
    bytes_per_vocab_elem = 4 if eff_fp8 in ("hybrid", "full") else 2
    row_bytes = max(1, int(vocab_size)) * bytes_per_vocab_elem
    for cand in (4096, 2048, 1024):
        if cand * row_bytes <= max_scratch_bytes:
            return cand
    return 1024


USE_FUSED_CHUNKED_CE: bool = True
FUSED_CHUNKED_CE_TRITON_AVAILABLE: bool = bool(_FUSED_CHUNKED_CE_TRITON_AVAILABLE)
FUSED_CHUNKED_CE_TRITON_ERROR: str | None = _FUSED_CHUNKED_CE_TRITON_ERROR
FUSED_CHUNKED_CE_FP8_MODE_RAW: str = resolve_fp8_ce_mode(
    os.environ.get("FUSED_CHUNKED_CE_FP8", "auto")
    if os.environ.get("FUSED_CHUNKED_CE_FP8", "auto").strip().lower() not in ("", "auto")
    else "0"
)
FUSED_CHUNKED_CE_REQUIRE_FP8: bool = (
    os.environ.get("FUSED_CHUNKED_CE_REQUIRE_FP8", "0") == "1"
)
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
CUTCE_SOURCE_KIND: str | None = None
CUTCE_IS_LEGACY_FP32_ATOMIC_OVERLAY: bool = False
CUTCE_BLOCKMAX_ACTIVE: bool = False
linear_cross_entropy: Any = None
LinearCrossEntropyImpl: Any = None


def _parse_cutce_allow_legacy_overlay_flag() -> bool:
    raw = os.environ.get("CUTCE_ALLOW_LEGACY_OVERLAY", "0").strip().lower()
    if raw not in ("0", "1"):
        raise RuntimeError(f"CUTCE_ALLOW_LEGACY_OVERLAY must be 0 or 1, got {raw!r}")
    return raw == "1"


CUTCE_ALLOW_LEGACY_OVERLAY: bool = _parse_cutce_allow_legacy_overlay_flag()


def _should_prefer_cutce_overlay() -> bool:
    """Prefer official PyPI CutCE (>=25.9.3 tile-locked BF16) on ALL GPUs including SM120.

    Only prepend the bundled legacy 25.1.1 FP32-atomic overlay when explicitly opted in via
    ``CUTCE_USE_OVERLAY=1`` or ``CUTCE_REQUIRE_SM120_STATIC=1``.
    """
    if os.environ.get("CUTCE_DISABLE_OVERLAY", "0") == "1":
        return False
    raw = os.environ.get("CUTCE_USE_OVERLAY", "auto").strip().lower()
    if raw == "1":
        return True
    if raw == "0":
        return False
    if os.environ.get("CUTCE_REQUIRE_SM120_STATIC", "0") == "1":
        return True
    return False


_bundled_cutce_overlay = Path(__file__).resolve().parents[1] / "overlays" / "cutce"
_has_bundled_cutce_overlay = (
    _bundled_cutce_overlay / "cut_cross_entropy" / "__init__.py"
).is_file()
_overlay_str = str(_bundled_cutce_overlay)

if _has_bundled_cutce_overlay and _should_prefer_cutce_overlay():
    if _overlay_str not in sys.path:
        sys.path.insert(0, _overlay_str)
elif _has_bundled_cutce_overlay and os.environ.get("CUTCE_DISABLE_OVERLAY", "0") != "1":
    # Prefer official PyPI cut-cross-entropy (faster tile-lock BF16 bwd on non-SM120),
    # keeping bundled overlay at the tail as an automatic zero-dep fallback.
    if _overlay_str not in sys.path:
        sys.path.append(_overlay_str)

CUTCE_ZERO_SPILL_PATCHED: bool = False
CUTCE_ZERO_SPILL_CONFIG: str | None = None
CUTCE_ZERO_SPILL_ERROR: str | None = None


def _parse_cutce_zero_spill_flag() -> bool:
    raw = os.environ.get("CUTCE_ZERO_SPILL", "1").strip().lower()
    if raw not in ("0", "1"):
        raise RuntimeError(f"CUTCE_ZERO_SPILL must be 0 or 1, got {raw!r}")
    return raw == "1"


def _apply_cutce_zero_spill_patch() -> tuple[bool, str | None, str | None]:
    """Patch Apple CutCE forward/backward Triton configs to verified 0-spill tiles.

    PyPI cut-cross-entropy 25.9.3 defaults to BLOCK_B=128, BLOCK_V=128, BLOCK_D=32,
    num_warps=4, num_stages=4, which hits 255 regs + 30/24 spills on Triton 3.9+.
    Switching BF16/FP16 tiles to BLOCK_B=128, BLOCK_V=64, BLOCK_D=32, num_warps=4,
    num_stages=3 eliminates all 54 spills (200/216 regs, 32 KiB SMEM -> 3-CTA safe
    on Ada/SM120) at equal-or-faster latency and identical 41 MiB VRAM footprint.
    """
    if not _parse_cutce_zero_spill_flag():
        return False, None, "disabled_by_env:CUTCE_ZERO_SPILL=0"
    if os.environ.get("CUTCE_REQUIRE_SM120_STATIC", "0") == "1":
        return False, None, "skipped:CUTCE_REQUIRE_SM120_STATIC=1"
    try:
        import torch
        from triton import Config
        from cut_cross_entropy import cce_backward as _cce_bwd_mod
        from cut_cross_entropy import cce_lse_forward as _cce_fwd_mod

        is_bundled_overlay = bool(
            getattr(_cutce_tl_autotune, "SM120_STATIC_TUNED", False)
        )
        # Bundled overlay's BlockMax prefilter asserts BLOCK_B=128, BLOCK_V=128 (fwd)
        # and BLOCK_B=128, BLOCK_V=64 (bwd), so use W=8 0-spill configs there;
        # PyPI 25.9.3 tile-locked BF16 uses W=4 128x64x32 S=3 (0 spills, 173.96ms!).
        if is_bundled_overlay:
            fwd_low = dict(BLOCK_B=128, BLOCK_V=128, BLOCK_D=32, num_warps=8, num_stages=3)
            bwd_low = dict(BLOCK_B=128, BLOCK_V=64, BLOCK_D=32, num_warps=8, num_stages=2)
            cfg_tag = "overlay_128x128_w8s3_bwd_128x64_w8s2"
        else:
            fwd_low = dict(BLOCK_B=128, BLOCK_V=64, BLOCK_D=32, num_warps=4, num_stages=3)
            bwd_low = dict(BLOCK_B=128, BLOCK_V=64, BLOCK_D=32, num_warps=4, num_stages=3)
            cfg_tag = "pypi_128x64x32_w4_s3"
        fp32_kw = dict(BLOCK_B=32, BLOCK_V=128, BLOCK_D=32, num_warps=4, num_stages=3)

        def _patch_kernel(fn: Any, low_kw: dict[str, int]) -> bool:
            if hasattr(fn, "values") and isinstance(fn.values, dict):
                for k in ("BLOCK_B", "BLOCK_V", "BLOCK_D", "num_warps", "num_stages"):
                    vl = low_kw[k]
                    vf = fp32_kw[k]
                    fn.values[k] = (
                        lambda args, _vl=vl, _vf=vf: _vf
                        if getattr(args.get("E"), "dtype", None) == torch.float32
                        else _vl
                    )
                if "maxnreg" in fn.values:
                    fn.values["maxnreg"] = lambda args: None
                return True
            if hasattr(fn, "configs"):
                fn.configs = [
                    Config(
                        {
                            "BLOCK_B": low_kw["BLOCK_B"],
                            "BLOCK_V": low_kw["BLOCK_V"],
                            "BLOCK_D": low_kw["BLOCK_D"],
                        },
                        num_warps=low_kw["num_warps"],
                        num_stages=low_kw["num_stages"],
                    )
                ]
                if hasattr(fn, "prune_configs_by"):
                    fn.prune_configs_by = None
                if hasattr(fn, "cache"):
                    fn.cache.clear()
                return True
            return False

        ok_f = _patch_kernel(_cce_fwd_mod._cce_lse_forward_kernel, fwd_low)
        ok_b = _patch_kernel(_cce_bwd_mod._cce_backward_kernel, bwd_low)
        if not (ok_f and ok_b):
            return False, None, f"unrecognized_triton_wrapper:fwd={ok_f},bwd={ok_b}"
        return True, cfg_tag, None
    except Exception as exc:
        return False, None, repr(exc)


CUTCE_ZERO_SPILL_ENABLED: bool = _parse_cutce_zero_spill_flag()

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
        CUT_CE_VERSION = "bundled-overlay"
    CUT_CE_SOURCE = inspect.getsourcefile(linear_cross_entropy)
    CUTCE_SM120_STATIC_TUNED = bool(
        getattr(_cutce_tl_autotune, "SM120_STATIC_TUNED", False)
    )
    CUTCE_SM120_STATIC_TUNING_ID = getattr(
        _cutce_tl_autotune, "SM120_STATIC_TUNING_ID", None
    )
    _is_from_bundled_overlay = False
    if CUT_CE_SOURCE is not None:
        try:
            _is_from_bundled_overlay = (
                Path(CUT_CE_SOURCE).resolve().is_relative_to(_bundled_cutce_overlay.resolve())
            )
        except Exception:
            _is_from_bundled_overlay = CUTCE_SM120_STATIC_TUNED
    elif CUTCE_SM120_STATIC_TUNED:
        _is_from_bundled_overlay = True
    CUTCE_SOURCE_KIND = "overlay" if _is_from_bundled_overlay else "pypi"
    CUTCE_IS_LEGACY_FP32_ATOMIC_OVERLAY = bool(_is_from_bundled_overlay)
    try:
        from cut_cross_entropy import cce as _cutce_cce_mod

        _bm_fn = getattr(_cutce_cce_mod, "_use_sm120_blockmax_prefilter", None)
        CUTCE_BLOCKMAX_ACTIVE = bool(_is_from_bundled_overlay and callable(_bm_fn) and _bm_fn())
    except Exception:
        CUTCE_BLOCKMAX_ACTIVE = False
    (
        CUTCE_ZERO_SPILL_PATCHED,
        CUTCE_ZERO_SPILL_CONFIG,
        CUTCE_ZERO_SPILL_ERROR,
    ) = _apply_cutce_zero_spill_patch()
    USE_CUT_CE = True
    print(
        f"✅ Cut Cross Entropy detected: version={CUT_CE_VERSION} | "
        f"kind={CUTCE_SOURCE_KIND} | source={CUT_CE_SOURCE} | "
        f"sm120_static={CUTCE_SM120_STATIC_TUNED} | blockmax={CUTCE_BLOCKMAX_ACTIVE} | "
        f"zero_spill={CUTCE_ZERO_SPILL_PATCHED}({CUTCE_ZERO_SPILL_CONFIG})."
    )
except Exception as _exc:
    linear_cross_entropy = None
    LinearCrossEntropyImpl = None
    USE_CUT_CE = False
    CUT_CE_IMPORT_ERROR = repr(_exc)
    print(f"⚠️ Cut Cross Entropy unavailable: {CUT_CE_IMPORT_ERROR}")

if (
    USE_CUT_CE
    and os.environ.get("CUTCE_REQUIRE_ZERO_SPILL", "0") == "1"
    and not CUTCE_ZERO_SPILL_PATCHED
):
    raise RuntimeError(
        f"CUTCE_REQUIRE_ZERO_SPILL=1 but zero-spill patch failed: {CUTCE_ZERO_SPILL_ERROR}"
    )

dense_ignore_linear_cross_entropy: Any = None
CUTCE_DENSE_IGNORE_GRAPH_AVAILABLE: bool = False
CUTCE_DENSE_IGNORE_GRAPH_ERROR: str | None = None
if USE_CUT_CE:
    try:
        from cut_cross_entropy.dense import (
            dense_ignore_linear_cross_entropy as _dense_ignore_lce,
        )

        dense_ignore_linear_cross_entropy = _dense_ignore_lce
        CUTCE_DENSE_IGNORE_GRAPH_AVAILABLE = True
        CUTCE_DENSE_IGNORE_GRAPH_ERROR = None
    except Exception as _exc:
        # Universal sync-free dense-ignore wrapper over official PyPI Apple CutCE:
        # masks ignored labels + zeroes ignored hidden rows (prevents NaN*0 poisoning)
        # without host scalar reads or dynamic compaction.
        try:
            from speed.losses.dense_mask import prepare_dense_inputs, reduce_dense_losses

            def _dense_ignore_pypi_adapter(
                e: Any,
                c: Any,
                targets: Any,
                *,
                ignore_index: int = -1,
                reduction: str = "none",
                filter_eps: Any = "auto",
                softcap: float | None = None,
                shift: bool = False,
            ) -> Any:
                if shift:
                    raise ValueError("Dense adapter expects pre-shifted targets (shift=False)")
                orig_shape = targets.shape
                safe_e, safe_t, valid = prepare_dense_inputs(
                    e.reshape(-1, e.shape[-1]), targets.reshape(-1), ignore_index
                )
                losses = linear_cross_entropy(
                    safe_e.contiguous(),
                    c,
                    safe_t,
                    ignore_index=-100,
                    softcap=softcap,
                    reduction="none",
                    shift=False,
                    filter_eps=filter_eps,
                    impl=CUTCE_IMPL,
                )
                result = reduce_dense_losses(losses.float().reshape(-1), valid, reduction)
                return result.reshape(orig_shape) if reduction == "none" else result

            dense_ignore_linear_cross_entropy = _dense_ignore_pypi_adapter
            CUTCE_DENSE_IGNORE_GRAPH_AVAILABLE = True
            CUTCE_DENSE_IGNORE_GRAPH_ERROR = None
        except Exception as _exc2:
            dense_ignore_linear_cross_entropy = None
            CUTCE_DENSE_IGNORE_GRAPH_AVAILABLE = False
            CUTCE_DENSE_IGNORE_GRAPH_ERROR = f"{_exc!r}; adapter={_exc2!r}"

CUTCE_IMPL: str = os.environ.get("CUTCE_IMPL", "cce").strip().lower()
CUTCE_REQUIRE_SM120_STATIC: bool = (
    os.environ.get("CUTCE_REQUIRE_SM120_STATIC", "0") == "1"
)
CUTCE_REQUIRED_SM120_TUNING_ID: str = os.environ.get(
    "CUTCE_REQUIRED_SM120_TUNING_ID", ""
).strip()
CUTCE_FUSE_MAIN_MTP: bool = os.environ.get("CUTCE_FUSE_MAIN_MTP", "1") == "1"

_CUTCE_DENSE_IGNORE_RAW: str = (
    os.environ.get("CUTCE_DENSE_IGNORE", "auto").strip().lower()
)
if _CUTCE_DENSE_IGNORE_RAW not in ("auto", "0", "1"):
    raise RuntimeError("CUTCE_DENSE_IGNORE must be auto, 0, or 1")
CUTCE_DENSE_IGNORE_REQUIRED: bool = _CUTCE_DENSE_IGNORE_RAW == "1"
CUTCE_DENSE_IGNORE: bool = (
    CUTCE_DENSE_IGNORE_GRAPH_AVAILABLE
    if _CUTCE_DENSE_IGNORE_RAW == "auto"
    else (_CUTCE_DENSE_IGNORE_RAW == "1")
)


def _validate_cutce_contracts() -> None:
    """Enforce fail-closed CutCE overlay contracts whenever CutCE is selected."""
    if CUTCE_DENSE_IGNORE_REQUIRED and not CUTCE_DENSE_IGNORE_GRAPH_AVAILABLE:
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

_cutce_filter_raw: str = os.environ.get("CUTCE_FILTER_EPS", "auto").strip().lower()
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


def is_legacy_cutce_overlay_explicitly_allowed() -> bool:
    """Return True iff the caller explicitly opted into the legacy 25.1.1 FP32-atomic overlay."""
    return bool(
        CUTCE_ALLOW_LEGACY_OVERLAY
        or CUTCE_REQUIRE_SM120_STATIC
        or os.environ.get("CUTCE_ALLOW_LEGACY_OVERLAY", "0").strip().lower() == "1"
        or os.environ.get("CUTCE_USE_OVERLAY", "auto").strip().lower() == "1"
        or os.environ.get("CUTCE_REQUIRE_SM120_STATIC", "0").strip() == "1"
    )


def validate_loss_backend_config(loss_backend: str) -> None:
    """Fail closed at startup if the requested loss backend is invalid or unavailable."""
    backend = str(loss_backend).lower()
    if backend not in ("auto", "cut", "fused_chunked", "liger", "chunked"):
        raise RuntimeError(
            "LOSS_BACKEND must be one of: auto, cut, fused_chunked, liger, chunked"
        )
    if LOSS_REQUIRE_BACKEND:
        if backend == "cut" and not USE_CUT_CE:
            raise RuntimeError(
                f"LOSS_BACKEND=cut is required but unavailable: {CUT_CE_IMPORT_ERROR}"
            )
        if (
            backend == "cut"
            and CUTCE_IS_LEGACY_FP32_ATOMIC_OVERLAY
            and not is_legacy_cutce_overlay_explicitly_allowed()
        ):
            raise RuntimeError(
                "LOSS_BACKEND=cut with LOSS_REQUIRE_BACKEND=1 resolved to the legacy vendored "
                "CutCE 25.1.1 FP32-atomic overlay (5.9-7.8x slower backward). Install official "
                "PyPI cut-cross-entropy>=25.9.3, switch to LOSS_BACKEND=fused_chunked, or "
                "explicitly opt in with CUTCE_ALLOW_LEGACY_OVERLAY=1."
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
        if (
            CUTCE_IS_LEGACY_FP32_ATOMIC_OVERLAY
            and not is_legacy_cutce_overlay_explicitly_allowed()
        ):
            print(
                "⚠️ LOSS_BACKEND=cut resolved to legacy vendored CutCE 25.1.1 FP32-atomic "
                "overlay (5.9-7.8x slower backward); validation will fall back to zero-atomic "
                "fused_chunked unless CUTCE_ALLOW_LEGACY_OVERLAY=1 is set."
            )
        # Fail during startup instead of silently changing implementation or
        # filtering policy on a CutCE package upgrade.
        cutce_call_kwargs(ignore_index=-1, reduction="mean")
    elif backend == "cut" and LOSS_REQUIRE_BACKEND:
        _validate_cutce_contracts()
