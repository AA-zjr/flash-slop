"""Loop2 checkpoint-context capture, temporal-slot audit, and config/resume validation."""

from __future__ import annotations

import contextlib
import os
from typing import Any, Callable

import torch

from .context import (
    LOOP_RUNTIME_SCHEMA,
    LOOP_SUPERBLOCK_SIZE,
    _LOOP_DEPTH_CONTEXT,
    _loop_depth_scope,
    _loop_slot_plan,
)


@contextlib.contextmanager
def loop_combined_checkpoint_scope(phase: Any, slot: tuple[int, int, int] | None):
    with _loop_depth_scope(slot), phase:
        yield


_loop_combined_checkpoint_scope = loop_combined_checkpoint_scope


def make_loop_checkpoint_context_fn(
    base_context_fn: Callable[[], tuple[Any, Any]],
) -> Callable[[], Callable[[], tuple[Any, Any]]]:
    """Return a checkpoint context_fn factory that captures Loop2 depth eagerly.

    A backward worker does not inherit the forward thread's ContextVars.
    Capture the active depth slot now, not when checkpoint later invokes replay.
    """

    def _checkpoint_context_fn():
        slot = _LOOP_DEPTH_CONTEXT.get()
        if slot is None:
            return base_context_fn

        def _contexts():
            original, replay = base_context_fn()
            return (
                loop_combined_checkpoint_scope(original, slot),
                loop_combined_checkpoint_scope(replay, slot),
            )

        return _contexts

    return _checkpoint_context_fn


def loop_check_temporal_slots(memories: list[Any]) -> None:
    """Check the first logical span without transferring tensor contents to host."""
    storage_owner: dict[tuple[str, int], int] = {}

    def _tensors(value: Any):
        if isinstance(value, torch.Tensor):
            yield value
        elif isinstance(value, dict):
            for item in value.values():
                yield from _tensors(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                yield from _tensors(item)

    for effective, memory in enumerate(memories):
        for value in _tensors(memory):
            if value.requires_grad or value.grad_fn is not None:
                raise RuntimeError(
                    "Loop2 historical state must be detached at chunk boundaries"
                )
            if not value.numel():
                continue
            key = (str(value.device), int(value.untyped_storage().data_ptr()))
            previous = storage_owner.setdefault(key, effective)
            if previous != effective:
                raise RuntimeError(
                    f"Loop2 temporal memory aliases effective slots {previous}/{effective}"
                )


_loop_check_temporal_slots = loop_check_temporal_slots


def loop_checkpoint_metadata(config: Any) -> dict[str, Any]:
    """Return checkpoint config metadata describing the active Loop architecture."""
    loops = int(getattr(config, "loop_steps", 1))
    n_layer = int(getattr(config, "n_layer", 0))
    return {
        "loop_steps": loops,
        "loop_superblock_size": LOOP_SUPERBLOCK_SIZE,
        "loop_runtime_schema": LOOP_RUNTIME_SCHEMA,
        "loop_effective_layers": n_layer * loops,
    }


def loop_validate_resume_architecture(saved_config: Any, config: Any) -> None:
    saved = saved_config or {}
    wanted = int(getattr(config, "loop_steps", 1))
    old = int(saved.get("loop_steps", 1))
    if old != wanted:
        raise RuntimeError(
            f"Cannot resume LOOP_STEPS={old} checkpoint as LOOP_STEPS={wanted}. "
            "Use a NEW RUN_DIR; MODEL_WARMSTART allows explicit weights-only initialization."
        )
    if wanted == 2 and saved.get("loop_runtime_schema") != LOOP_RUNTIME_SCHEMA:
        raise RuntimeError(
            "Loop2 resume requires matching effective-depth/runtime schema"
        )


_loop_validate_resume_architecture = loop_validate_resume_architecture


def loop_validate_config(
    config: Any,
    *,
    uses_sm120_fp4: bool | None = None,
) -> None:
    """Validate Loop2 Score architecture and runtime constraints (fail-closed)."""
    loops = int(getattr(config, "loop_steps", 1))
    _loop_slot_plan(int(config.n_layer), loops)
    if loops == 1:
        return
    if (int(config.n_layer), int(config.n_head), int(config.n_embd)) != (32, 20, 1280):
        raise RuntimeError("Loop2 Score requires 32 stored layers / H20 / D1280")
    if not bool(config.landmark_enabled) or not bool(config.mla_use_nope):
        raise RuntimeError("Loop2 Score requires the NoPE Landmark backend")
    if bool(config.hisa_enabled):
        from speed.landmark.hisa_training import validate_hisa_config

        validate_hisa_config(config)
    if (
        os.environ.get("USE_TORCH_COMPILE", "0") == "1"
        or os.environ.get("CUDA_GRAPH_MODEL", "0") == "1"
    ):
        raise RuntimeError(
            "Loop2 runtime requires eager execution, not compile/CUDA Graphs"
        )
    if os.environ.get("CHECKPOINT_USE_REENTRANT", "0") == "1":
        raise RuntimeError(
            "Loop2 requires non-reentrant checkpointing with captured depth context"
        )
    if os.environ.get("KDA_STRICT_AUDIT", "0") == "1":
        raise RuntimeError(
            "Legacy 32-invocation memo audit cannot certify Loop2; use the built-in Loop2 audits"
        )
    fp4_active = (
        bool(uses_sm120_fp4)
        if uses_sm120_fp4 is not None
        else (
            bool(getattr(config, "sm120_fp4_enabled", False))
            and not bool(getattr(config, "fp8_enabled", False))
        )
    )
    if fp4_active and os.environ.get("SM120_FP4_MANUAL_GRAD_ACCUMULATION", "1") != "1":
        raise RuntimeError(
            "Loop2 production requires shared-bank manual FP4 gradient accumulation"
        )
    if os.environ.get("KDA_MODE", "r29_fused") != "r29_fused":
        raise RuntimeError(
            "Loop2 Score is restricted to the validated r29_fused operator family"
        )


_loop_validate_config = loop_validate_config


def require_non_looped_cached_decode(config: Any, *, context: str = "prefill") -> None:
    """Fail closed if cached prefill/decode is invoked on a looped model."""
    if int(getattr(config, "loop_steps", 1)) > 1:
        if context == "decode":
            raise RuntimeError(
                "Loop2 cached decode is not implemented; no silent single-pass fallback"
            )
        raise RuntimeError(
            "Loop2 cached decode is not implemented; use training forward for now"
        )


_LOGICAL_KDA_HOOKS_CONFIGURED = False


def _checkpoint_env_flags() -> tuple[bool, bool, str]:
    use_reentrant = os.environ.get("CHECKPOINT_USE_REENTRANT", "0") == "1"
    preserve_rng = os.environ.get("CHECKPOINT_PRESERVE_RNG_STATE", "0") == "1"
    det_default = "none" if os.environ.get("USE_TORCH_COMPILE", "1") == "1" else "default"
    determinism = os.environ.get("CHECKPOINT_DETERMINISM_CHECK", det_default).lower()
    return use_reentrant, preserve_rng, determinism


def _default_loop_context_fn_factory():
    from speed.kda.memo import _r26_native_checkpoint_context_fn

    return make_loop_checkpoint_context_fn(_r26_native_checkpoint_context_fn)


def ensure_logical_kda_checkpoint_hooks() -> None:
    """Bind speed.kda logical checkpoint hooks directly to speed.loop2 + speed.fp8."""
    global _LOGICAL_KDA_HOOKS_CONFIGURED
    if _LOGICAL_KDA_HOOKS_CONFIGURED:
        return
    from speed.fp8 import is_fp8_runtime_enabled
    from speed.kda.memo import configure_logical_kda_checkpoint_hooks

    use_reentrant, preserve_rng, determinism = _checkpoint_env_flags()
    configure_logical_kda_checkpoint_hooks(
        fallback_checkpoint_fn=activation_checkpoint,
        base_context_fn_factory=_default_loop_context_fn_factory(),
        use_reentrant=use_reentrant,
        preserve_rng_state=preserve_rng,
        determinism_check=determinism,
        te_fp8_active_fn=is_fp8_runtime_enabled,
    )
    _LOGICAL_KDA_HOOKS_CONFIGURED = True


def activation_checkpoint(fn: Callable[..., Any], *args: Any):
    """Unified Loop2 + TE-FP8 + KDA-replay-aware activation checkpoint helper."""
    import inspect
    import torch.utils.checkpoint as _torch_ckpt
    from speed.fp8 import is_fp8_runtime_enabled, te

    use_reentrant, preserve_rng, determinism = _checkpoint_env_flags()
    ctx_factory = _default_loop_context_fn_factory()

    if is_fp8_runtime_enabled() and te is not None and hasattr(te, "checkpoint"):
        if use_reentrant:
            return te.checkpoint(fn, *args, use_reentrant=True)
        ctx_fn = ctx_factory()
        sig = inspect.signature(te.checkpoint)
        supports_context_fn = ("context_fn" in sig.parameters) or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
        if supports_context_fn:
            return te.checkpoint(fn, *args, use_reentrant=False, context_fn=ctx_fn)
        orig_ctx, replay_ctx = ctx_fn()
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
        "context_fn": ctx_factory(),
    }
    if determinism in ("default", "none"):
        kwargs["determinism_check"] = determinism
    else:
        raise RuntimeError("CHECKPOINT_DETERMINISM_CHECK must be one of: default, none")
    return _torch_ckpt.checkpoint(fn, *args, **kwargs)
