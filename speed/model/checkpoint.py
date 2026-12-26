"""Shared activation-checkpoint wrapper and architecture validation/summary helpers.

Legacy Sandwich Core and Full-Stack Loop2 runtime code has been archived on git branch
``archive`` under ``archive/loop2_legacy/``. Main supports single-pass (``LOOP_STEPS=1``)
and U-MoLT-CT1 (``UMOLT_ENABLED=1``) architectures only.
"""

from __future__ import annotations

import contextlib
import inspect
import os
from typing import Any, Callable

_LEGACY_LOOP2_MSG = (
    "Legacy Sandwich/Full-Stack Loop2 has been archived on git branch 'archive' "
    "(archive/loop2_legacy/); use single-pass (LOOP_STEPS=1) or U-MoLT-CT1 (UMOLT_ENABLED=1)."
)


def reject_legacy_loop2_if_configured(config: Any = None) -> None:
    """Fail closed if legacy Sandwich or Full-Stack Loop2 env vars or config fields are enabled."""
    raw_steps = os.environ.get("LOOP_STEPS", "").strip()
    if raw_steps and int(raw_steps) != 1:
        raise RuntimeError(f"LOOP_STEPS={raw_steps} is no longer supported on main. {_LEGACY_LOOP2_MSG}")
    if os.environ.get("LOOP_RESIDUAL_GATE", "0").strip() == "1":
        raise RuntimeError(f"LOOP_RESIDUAL_GATE=1 is no longer supported on main. {_LEGACY_LOOP2_MSG}")
    if os.environ.get("LONG_TRAIN_ALLOW_LOOP_EXPANSION", "0").strip() == "1":
        raise RuntimeError(
            f"LONG_TRAIN_ALLOW_LOOP_EXPANSION=1 is no longer supported on main. {_LEGACY_LOOP2_MSG}"
        )
    raw_start = os.environ.get("LOOP_CORE_START", "").strip()
    if raw_start and int(raw_start) != 0:
        raise RuntimeError(f"LOOP_CORE_START={raw_start} is no longer supported on main. {_LEGACY_LOOP2_MSG}")
    raw_end = os.environ.get("LOOP_CORE_END", "").strip()
    n_layer_cfg = int(getattr(config, "n_layer", 0)) if config is not None else 0
    if raw_end and int(raw_end) > 0 and (n_layer_cfg <= 0 or int(raw_end) != n_layer_cfg):
        raise RuntimeError(f"LOOP_CORE_END={raw_end} is no longer supported on main. {_LEGACY_LOOP2_MSG}")

    if config is not None:
        loops = int(getattr(config, "loop_steps", 1))
        if loops != 1:
            raise RuntimeError(f"config.loop_steps={loops} is no longer supported on main. {_LEGACY_LOOP2_MSG}")
        if bool(getattr(config, "loop_residual_gate", False)):
            raise RuntimeError(f"config.loop_residual_gate=True is no longer supported on main. {_LEGACY_LOOP2_MSG}")


def build_architecture_checkpoint_metadata(config: Any) -> dict[str, Any]:
    """Return checkpoint config metadata for single-pass / U-MoLT architectures."""
    reject_legacy_loop2_if_configured(config)
    n_layer = int(getattr(config, "n_layer", 0))
    return {
        "loop_steps": 1,
        "loop_effective_layers": n_layer,
    }


def validate_resume_loop_architecture(saved_config: Any, config: Any) -> None:
    """Fail closed if attempting to resume an archived Loop2 (loop_steps>1) checkpoint on main."""
    reject_legacy_loop2_if_configured(config)
    saved = saved_config or {}
    old_loops = int(saved.get("loop_steps", 1))
    if old_loops != 1:
        raise RuntimeError(
            f"Cannot resume archived LOOP_STEPS={old_loops} checkpoint on main. "
            f"{_LEGACY_LOOP2_MSG} Use MODEL_WARMSTART for explicit weights-only initialization."
        )


def format_architecture_summary(
    config: Any,
    *,
    kda_layers: int,
    mla_layers: int,
) -> str:
    """Format the startup U-MoLT / linear architecture summary banner."""
    if bool(getattr(config, "umolt_enabled", False)):
        n_layer = int(getattr(config, "n_layer", 0))
        enc_l = int(getattr(config, "umolt_encoder_layers", n_layer // 2))
        dec_l = n_layer - enc_l
        n_loops = int(getattr(config, "umolt_num_loops", 2))
        weights = getattr(config, "umolt_loop_loss_weights", (1.0, 2.0))
        detach_fb = bool(getattr(config, "umolt_detach_loop_feedback", True))
        qk_norm = bool(getattr(config, "umolt_qk_norm", True))
        depth_src = str(getattr(config, "umolt_depth_sources", "all"))
        dec_gdn2 = str(getattr(config, "umolt_decoder_gdn2_mode", "ct1"))
        return (
            f"U-MoLT architecture | mode=U-MoLT-{dec_gdn2.upper()} | stored_layers={n_layer} "
            f"(Enc={enc_l}, Dec={dec_l}) | umolt_loops={n_loops} | "
            f"effective_layers={n_layer * n_loops} (peak_vram={'1x' if detach_fb else f'{n_loops}x'}) | "
            f"loop_weights={list(weights)} | detach_feedback={detach_fb} | "
            f"qk_norm={qk_norm} | depth_sources={depth_src} | "
            f"decode_modes=fixed_loop,mol(1x),mol_hybrid(1x)"
        )
    n_layer = int(getattr(config, "n_layer", 0))
    return (
        f"Architecture | mode=linear | stored_layers={n_layer} | "
        f"effective_layers={n_layer} | GDN2={kda_layers} | MLA={mla_layers} | "
        f"MTP_calls=1 | time_gradient=chunk_TBPTT"
    )


def _checkpoint_env_flags() -> tuple[bool, bool, str]:
    use_reentrant = os.environ.get("CHECKPOINT_USE_REENTRANT", "0") == "1"
    preserve_rng = os.environ.get("CHECKPOINT_PRESERVE_RNG_STATE", "0") == "1"
    det_default = "none" if os.environ.get("USE_TORCH_COMPILE", "1") == "1" else "default"
    determinism = os.environ.get("CHECKPOINT_DETERMINISM_CHECK", det_default).lower()
    return use_reentrant, preserve_rng, determinism


_TE_CKPT_CONTEXT_FN_CACHE: dict[int, bool] = {}


def _te_checkpoint_supports_context_fn(ckpt_fn: Any) -> bool:
    key = id(ckpt_fn)
    cached = _TE_CKPT_CONTEXT_FN_CACHE.get(key)
    if cached is not None:
        return cached
    sig = inspect.signature(ckpt_fn)
    supported = ("context_fn" in sig.parameters) or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )
    _TE_CKPT_CONTEXT_FN_CACHE[key] = supported
    return supported


def _default_replay_context_fn() -> tuple[Any, Any]:
    try:
        from fla.ops.kda.replay_cache import checkpoint_replay_contexts

        return checkpoint_replay_contexts()
    except ImportError:
        return contextlib.nullcontext(), contextlib.nullcontext()


def activation_checkpoint(fn: Callable[..., Any], *args: Any):
    """Unified TE-FP8 + replay-cache-aware activation checkpoint helper."""
    import torch.utils.checkpoint as _torch_ckpt
    from speed.fp8 import is_fp8_runtime_enabled, te

    use_reentrant, preserve_rng, determinism = _checkpoint_env_flags()

    if is_fp8_runtime_enabled() and te is not None and hasattr(te, "checkpoint"):
        if use_reentrant:
            return te.checkpoint(fn, *args, use_reentrant=True)
        if _te_checkpoint_supports_context_fn(te.checkpoint):
            return te.checkpoint(
                fn, *args, use_reentrant=False, context_fn=_default_replay_context_fn
            )
        orig_ctx, replay_ctx = _default_replay_context_fn()
        call_phase = [0]

        def _te_phase_wrapped(*w_args):
            ctx = orig_ctx if call_phase[0] == 0 else replay_ctx
            call_phase[0] += 1
            with ctx:
                return fn(*w_args)

        return te.checkpoint(_te_phase_wrapped, *args, use_reentrant=False)

    if use_reentrant:
        return _torch_ckpt.checkpoint(
            fn,
            *args,
            use_reentrant=True,
            preserve_rng_state=preserve_rng,
        )
    kwargs: dict[str, Any] = {
        "use_reentrant": False,
        "preserve_rng_state": preserve_rng,
        "context_fn": _default_replay_context_fn,
    }
    if determinism in ("default", "none"):
        kwargs["determinism_check"] = determinism
    return _torch_ckpt.checkpoint(fn, *args, **kwargs)


__all__ = [
    "activation_checkpoint",
    "build_architecture_checkpoint_metadata",
    "format_architecture_summary",
    "reject_legacy_loop2_if_configured",
    "validate_resume_loop_architecture",
]
