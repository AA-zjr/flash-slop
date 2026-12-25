from __future__ import annotations

import contextlib
import os
import types
from typing import Any, Callable

# ===========================================================================
# Optional NVIDIA Transformer Engine backend & encapsulated FP8 runtime state
#   - fused RMSNorm in BF16/FP16
#   - TE Linear / LayerNormMLP / LayerNormLinear modules under TE FP8 autocast
# ===========================================================================
USE_TE: bool = False
TE_IMPORT_ERROR: str | None = None
TE_VERSION: str | None = None
te: Any = None
TEFormat: Any = None
TEDelayedScaling: Any = None
TEFloat8CurrentScaling: Any = None
TEMXFP8BlockScaling: Any = None
_TEMMParams: Any = None
_te_in_fp8_activation_recompute_phase: Callable[[], bool] | None = None
TE_RMSNORM_BACKEND: str = os.environ.get("RMSNORM_BACKEND", "auto").lower()

try:
    import transformer_engine.pytorch as _te_mod
    from transformer_engine.common.recipe import Format as _TEFormat
    from transformer_engine.common.recipe import DelayedScaling as _TEDelayedScaling

    te = _te_mod
    TEFormat = _TEFormat
    TEDelayedScaling = _TEDelayedScaling
    try:
        from transformer_engine.common.recipe import (
            Float8CurrentScaling as _TEFloat8CurrentScaling,
        )

        TEFloat8CurrentScaling = _TEFloat8CurrentScaling
    except Exception:
        TEFloat8CurrentScaling = None
    try:
        from transformer_engine.common.recipe import (
            MXFP8BlockScaling as _TEMXFP8BlockScaling,
        )

        TEMXFP8BlockScaling = _TEMXFP8BlockScaling
    except Exception:
        TEMXFP8BlockScaling = None
    try:
        from transformer_engine.common.recipe import MMParams as _TEMMParamsCls

        _TEMMParams = _TEMMParamsCls
    except Exception:
        _TEMMParams = None
    try:
        from transformer_engine.pytorch.distributed import (
            in_fp8_activation_recompute_phase as _te_in_fp8_recompute_fn,
        )

        _te_in_fp8_activation_recompute_phase = _te_in_fp8_recompute_fn
    except Exception:
        _te_in_fp8_activation_recompute_phase = None
    TE_VERSION = "unknown"
    try:
        from importlib.metadata import PackageNotFoundError as _PkgNotFound
        from importlib.metadata import version as _package_version

        for _dist_name in (
            "transformer-engine",
            "transformer-engine-cu12",
            "transformer-engine-torch",
        ):
            try:
                TE_VERSION = _package_version(_dist_name)
                if TE_VERSION:
                    break
            except _PkgNotFound:
                continue
        if TE_VERSION == "unknown":
            import transformer_engine as _te_root

            TE_VERSION = str(getattr(_te_root, "__version__", "unknown"))
    except Exception:
        TE_VERSION = "unknown"
    USE_TE = True
    print(f"✅ NVIDIA Transformer Engine detected: version={TE_VERSION}.")
except Exception as _exc:
    te = None
    TEFormat = None
    TEDelayedScaling = None
    TEFloat8CurrentScaling = None
    TEMXFP8BlockScaling = None
    _te_in_fp8_activation_recompute_phase = None
    USE_TE = False
    TE_IMPORT_ERROR = repr(_exc)
    print(f"⚠️ NVIDIA Transformer Engine unavailable: {TE_IMPORT_ERROR}")


# Encapsulated mutable FP8 runtime state (always access via getters/setters).
_fp8_runtime_enabled: bool = False
_fp8_recipe_object: Any = None
_fp8_cache_weights: bool = True
_te_first_microbatch: bool | None = None
_te_microbatch_is_first: bool | None = None
_first_microbatch_listeners: list[Callable[[bool | None], None]] = []


def is_fp8_runtime_enabled() -> bool:
    """Return True iff Transformer Engine is available and FP8 runtime is active."""
    return bool(USE_TE and _fp8_runtime_enabled)


def get_fp8_recipe() -> Any:
    """Return the active TE FP8 recipe object, or None when inactive."""
    return _fp8_recipe_object


def parse_te_fp8_reduce_amax_env(raw: str | None = None) -> bool:
    """Resolve TE DelayedScaling ``reduce_amax`` setting (fail-closed).

    Under pure DDP (no tensor parallelism), every rank holds identical weights after
    gradient AllReduce (so weight amaxes already match across ranks), whereas local
    per-rank activation/gradient amaxes eliminate ~990 redundant cross-rank NCCL
    ``all_reduce`` calls per step (including nested ``te.checkpoint`` recompute exits)
    and provide tighter per-rank FP8 dynamic range.
    """
    val = (
        os.environ.get("TE_FP8_REDUCE_AMAX", "auto")
        if raw is None
        else str(raw)
    ).strip().lower()
    if val in ("", "auto", "0", "off", "false"):
        return False
    if val in ("1", "on", "true"):
        return True
    raise RuntimeError(
        f"Invalid TE_FP8_REDUCE_AMAX={val!r}; expected one of: auto, 0, 1, off, on, false, true"
    )


def get_fp8_reduce_amax_active() -> bool | None:
    """Return active recipe's ``reduce_amax`` flag, or None if unavailable/inactive."""
    recipe = _fp8_recipe_object
    if recipe is None or not hasattr(recipe, "reduce_amax"):
        return None
    return bool(getattr(recipe, "reduce_amax"))


def get_fp8_recipe_margin() -> int | None:
    """Return active TE DelayedScaling margin, or None if unavailable/non-delayed."""
    recipe = _fp8_recipe_object
    if recipe is None:
        return None
    is_delayed = bool(callable(getattr(recipe, "delayed", None)) and recipe.delayed())
    if not is_delayed and not hasattr(recipe, "margin"):
        return None
    return int(getattr(recipe, "margin", 0))


def set_fp8_recipe_margin(new_margin: int) -> int:
    """Hot-update TE DelayedScaling ``margin`` on the active FP8 recipe in-place.

    Mutates ``margin`` in-place on ``_fp8_recipe_object`` AND synchronizes any active
    DelayedScaling recipe references stored in TE's ``FP8GlobalStateManager``
    (``FP8_RECIPE`` and ``autocast_arguments``). In TE 2.10+, each module registers its
    ``amax_history``/``scale`` tensors into ``global_amax_buffer`` once and
    ``reduce_and_update_fp8_tensors`` reads ``recipe.margin`` from
    ``autocast_arguments[autocast_key]`` — mutating in-place updates the fused scale
    update kernel immediately without wiping ``amax_history`` or leaking stale buffer keys.

    Invalidates cached FP8 weights via ``set_te_first_microbatch(True)`` and returns the
    previous margin, or ``-1`` if no DelayedScaling recipe is active.
    """
    if isinstance(new_margin, bool) or not isinstance(new_margin, int) or new_margin < 0:
        raise ValueError(f"new_margin must be a non-negative int, got {new_margin!r}")
    recipe = _fp8_recipe_object
    if recipe is None:
        return -1
    is_delayed = bool(callable(getattr(recipe, "delayed", None)) and recipe.delayed())
    if not is_delayed:
        return -1
    prev_margin = int(getattr(recipe, "margin", 0))
    if prev_margin == new_margin:
        return prev_margin

    object.__setattr__(recipe, "margin", int(new_margin))

    # Keep TE 2.x FP8GlobalStateManager's cached recipe references in sync so
    # tex.fused_amax_and_scale_update_after_reduction immediately sees new_margin.
    if USE_TE:
        try:
            from transformer_engine.pytorch.fp8 import FP8GlobalStateManager

            active_r = getattr(FP8GlobalStateManager, "FP8_RECIPE", None)
            if active_r is not None and callable(getattr(active_r, "delayed", None)) and active_r.delayed():
                object.__setattr__(active_r, "margin", int(new_margin))
            ac_args = getattr(FP8GlobalStateManager, "autocast_arguments", None)
            if isinstance(ac_args, dict):
                for entry in ac_args.values():
                    arg_r = entry[0] if isinstance(entry, (tuple, list)) and entry else None
                    if (
                        arg_r is not None
                        and callable(getattr(arg_r, "delayed", None))
                        and arg_r.delayed()
                    ):
                        object.__setattr__(arg_r, "margin", int(new_margin))
        except Exception:
            pass

    if _fp8_runtime_enabled:
        set_te_first_microbatch(True)
    try:
        from .scale_inv_cache import invalidate_fp8_scale_inv_cache

        invalidate_fp8_scale_inv_cache()
    except Exception:
        pass
    return prev_margin


def get_fp8_cache_weights() -> bool:
    """Return whether FP8 weight caching across microbatches is enabled."""
    return bool(_fp8_cache_weights)


def get_te_first_microbatch() -> bool | None:
    """Return the current effective is_first_microbatch flag for TE modules."""
    return _te_first_microbatch


def get_te_root_first_microbatch() -> bool | None:
    """Return the root microbatch flag before loop-pass overrides."""
    return _te_microbatch_is_first


def register_first_microbatch_listener(listener: Callable[[bool | None], None]) -> None:
    """Register a callback invoked whenever effective is_first_microbatch changes."""
    if listener not in _first_microbatch_listeners:
        _first_microbatch_listeners.append(listener)


def _notify_first_microbatch_listeners(value: bool | None) -> None:
    for listener in tuple(_first_microbatch_listeners):
        listener(value)


def set_te_first_microbatch(is_first: bool | None, *, update_root: bool = True) -> None:
    """Tell TE modules whether quantized weights may be reused across microbatches."""
    global _te_first_microbatch, _te_microbatch_is_first
    if update_root:
        _te_microbatch_is_first = bool(is_first)
    if _fp8_runtime_enabled and _fp8_cache_weights:
        _te_first_microbatch = bool(is_first)
    else:
        _te_first_microbatch = None
    _notify_first_microbatch_listeners(_te_first_microbatch)


def configure_fp8_runtime(
    *,
    enabled: bool,
    recipe: Any = None,
    cache_weights: bool = True,
) -> None:
    """Configure encapsulated TE FP8 runtime state (fail-closed if TE unavailable)."""
    global _fp8_runtime_enabled, _fp8_recipe_object, _fp8_cache_weights, _te_first_microbatch
    if enabled and not USE_TE:
        raise RuntimeError(
            f"Cannot enable TE FP8 runtime without Transformer Engine: {TE_IMPORT_ERROR}"
        )
    _fp8_runtime_enabled = bool(enabled)
    _fp8_recipe_object = recipe if enabled else None
    _fp8_cache_weights = bool(cache_weights)
    if enabled:
        set_te_first_microbatch(True)
    else:
        _te_first_microbatch = None
        _notify_first_microbatch_listeners(None)
    try:
        from .scale_inv_cache import invalidate_fp8_scale_inv_cache

        invalidate_fp8_scale_inv_cache()
    except Exception:
        pass


def reset_fp8_runtime_state() -> None:
    """Reset all encapsulated TE FP8 runtime state to initial defaults."""
    global _fp8_runtime_enabled, _fp8_recipe_object, _fp8_cache_weights
    global _te_first_microbatch, _te_microbatch_is_first
    _fp8_runtime_enabled = False
    _fp8_recipe_object = None
    _fp8_cache_weights = True
    _te_first_microbatch = None
    _te_microbatch_is_first = None
    _notify_first_microbatch_listeners(None)
    try:
        from .scale_inv_cache import reset_fp8_scale_inv_cache

        reset_fp8_scale_inv_cache()
    except Exception:
        pass


def set_te_is_first_fp8_module(flag: bool) -> bool | None:
    """Explicitly set TE's FP8GlobalStateManager.IS_FIRST_FP8_MODULE (returns prior value).

    Used by U-MoLT Loop Forcing (UMOLT_DETACH_LOOP_FEEDBACK=1) so intermediate loops
    running inside a single microbatch-wide ``te_fp8_autocast_context()`` do not arm
    premature ``reduce_and_update_fp8_tensors(forward=False)`` calls before the final
    loop's backward finishes.
    """
    if not (USE_TE and _fp8_runtime_enabled):
        return None
    try:
        from transformer_engine.pytorch.fp8 import FP8GlobalStateManager

        prev = bool(FP8GlobalStateManager.IS_FIRST_FP8_MODULE)
        FP8GlobalStateManager.IS_FIRST_FP8_MODULE = bool(flag)
        return prev
    except Exception:
        return None


def te_fp8_autocast_context(*, local_only: bool = False):
    """Version-compatible TE quantization autocast context.

    When ``local_only=True`` (e.g. rank-0-only external evaluation under DDP), disables
    cross-rank amax reduction and calibrates locally so non-zero ranks waiting at a barrier
    cannot deadlock NCCL.
    """
    if not (USE_TE and _fp8_runtime_enabled):
        return contextlib.nullcontext()
    recipe = _fp8_recipe_object
    if local_only and recipe is not None:
        import copy as _copy

        try:
            recipe = _copy.copy(recipe)
            if hasattr(recipe, "reduce_amax"):
                object.__setattr__(recipe, "reduce_amax", False)
        except Exception:
            recipe = _fp8_recipe_object
    if hasattr(te, "autocast"):
        kwargs: dict[str, Any] = {"enabled": True, "recipe": recipe}
        if local_only:
            kwargs["calibrating"] = True
        return te.autocast(**kwargs)
    return te.fp8_autocast(enabled=True, fp8_recipe=recipe)


def in_te_fp8_recompute_phase() -> bool:
    """Return True if currently inside TE FP8 activation checkpoint recompute."""
    if not (USE_TE and _fp8_runtime_enabled):
        return False
    if _te_in_fp8_activation_recompute_phase is None:
        return False
    return bool(_te_in_fp8_activation_recompute_phase())


def get_fp8_gemm_accum_config() -> dict[str, bool]:
    """Return active Wave 14 FP8 fast-accum overrides (default: DGRAD=1, WGRAD=0)."""
    return {
        "dgrad_fast_accum": os.environ.get("TE_FP8_DGRAD_FAST_ACCUM", "1") == "1",
        "wgrad_fast_accum": os.environ.get("TE_FP8_WGRAD_FAST_ACCUM", "0") == "1",
    }


def _apply_gemm_accum_overrides(recipe: Any) -> Any:
    """Apply Wave 14 FP8 GEMM accumulator overrides (default DGRAD=1, WGRAD=0 opt-in)."""
    cfg = get_fp8_gemm_accum_config()
    dgrad_fast = cfg["dgrad_fast_accum"]
    wgrad_fast = cfg["wgrad_fast_accum"]
    if not (dgrad_fast or wgrad_fast):
        return recipe
    mm_params = (
        _TEMMParams(use_split_accumulator=False)
        if _TEMMParams is not None
        else types.SimpleNamespace(use_split_accumulator=False)
    )
    if dgrad_fast:
        object.__setattr__(recipe, "fp8_gemm_dgrad", mm_params)
    if wgrad_fast:
        object.__setattr__(recipe, "fp8_gemm_wgrad", mm_params)
    return recipe


def _resolve_effective_fp8_margin(config: Any) -> int:
    """Resolve TE DelayedScaling margin, enforcing overflow-free floor for SM120 FP8-FP16acc."""
    margin = int(getattr(config, "fp8_margin", 0))
    from .sm120_gemm import MODE_F32_CTRL, parse_sm120_fp8_gemm_env, required_fp8_margin_for_mode

    sm120_cfg = parse_sm120_fp8_gemm_env()
    if not sm120_cfg.enabled:
        return margin
    active_modes = [sm120_cfg.mode_for_layout(lay) for lay in sm120_cfg.allowed_layouts]
    req_margin = max((required_fp8_margin_for_mode(m) for m in active_modes), default=0)
    if req_margin <= 0 or all(m == MODE_F32_CTRL for m in active_modes):
        return margin
    if margin >= req_margin:
        return margin
    explicit_env = os.environ.get("TE_FP8_MARGIN", "").strip()
    if margin == 0 and explicit_env == "":
        print(
            f"ℹ️ SM120_FP8_GEMM={sm120_cfg.scope} ({sm120_cfg.mode_name}) auto-raised "
            f"TE DelayedScaling margin: 0 -> {req_margin} "
            f"(E4M3 cap {448.0 / float(1 << req_margin):.1f})."
        )
        return req_margin
    if sm120_cfg.require:
        raise RuntimeError(
            f"SM120_REQUIRE_FP8_GEMM=1 with SM120_FP8_GEMM_MODE={sm120_cfg.mode_name} "
            f"requires TE DelayedScaling margin >= {req_margin} (got margin={margin})."
        )
    print(
        f"⚠️ TE DelayedScaling margin={margin} < {req_margin} required for "
        f"SM120_FP8_GEMM_MODE={sm120_cfg.mode_name}; SM120 FP8 GEMM will bypass to TE cuBLASLt."
    )
    return margin


def build_te_fp8_recipe(config: Any) -> tuple[Any, str]:
    """Construct and normalize a Transformer Engine FP8 scaling recipe."""
    if not USE_TE or TEFormat is None or TEDelayedScaling is None:
        raise RuntimeError(
            "Cannot build TE FP8 recipe because NVIDIA Transformer Engine is unavailable: "
            f"{TE_IMPORT_ERROR}"
        )

    recipe_name = str(getattr(config, "fp8_recipe", "delayed")).lower()
    format_name = str(getattr(config, "fp8_format", "hybrid")).lower()
    if format_name in ("hybrid", "e4m3_e5m2"):
        fp8_format = TEFormat.HYBRID
    elif format_name in ("e4m3", "e4m3_only"):
        fp8_format = TEFormat.E4M3
    else:
        raise RuntimeError("TE_FP8_FORMAT must be one of: hybrid, e4m3")

    eff_margin = _resolve_effective_fp8_margin(config)
    reduce_amax = parse_te_fp8_reduce_amax_env(getattr(config, "fp8_reduce_amax", None))

    if recipe_name in ("delayed", "delayed_scaling", "hybrid", "tensorwise"):
        return _apply_gemm_accum_overrides(
            TEDelayedScaling(
                margin=eff_margin,
                fp8_format=fp8_format,
                amax_history_len=max(1, int(getattr(config, "fp8_amax_history_len", 16))),
                amax_compute_algo=str(getattr(config, "fp8_amax_compute_algo", "max")),
                reduce_amax=reduce_amax,
            )
        ), "delayed"
    if recipe_name in ("current", "current_scaling", "rowwise", "rowwise_with_gw_hp"):
        if TEFloat8CurrentScaling is None:
            if os.environ.get("TE_REQUIRE_CURRENT_SCALING", "0") == "1":
                raise RuntimeError(
                    "This Transformer Engine build does not provide Float8CurrentScaling"
                )
            print(
                "⚠️ TE Float8CurrentScaling unavailable in this TE build; "
                "falling back to TEDelayedScaling (set TE_REQUIRE_CURRENT_SCALING=1 to fail closed)."
            )
            return _apply_gemm_accum_overrides(
                TEDelayedScaling(
                    margin=eff_margin,
                    fp8_format=fp8_format,
                    amax_history_len=max(1, int(getattr(config, "fp8_amax_history_len", 16))),
                    amax_compute_algo=str(getattr(config, "fp8_amax_compute_algo", "max")),
                    reduce_amax=reduce_amax,
                )
            ), "delayed"
        return _apply_gemm_accum_overrides(TEFloat8CurrentScaling(fp8_format=fp8_format)), "current"
    if recipe_name in ("mxfp8", "mx", "block32"):
        if TEMXFP8BlockScaling is None:
            raise RuntimeError(
                "This Transformer Engine build does not provide MXFP8BlockScaling"
            )
        return _apply_gemm_accum_overrides(TEMXFP8BlockScaling(fp8_format=TEFormat.E4M3)), "mxfp8"
    raise RuntimeError("TE_FP8_RECIPE must be one of: delayed, current, mxfp8")
