"""Activation checkpointing and profiling ranges for the reference skeleton.

Pure PyTorch. The production ``train.py`` routes this through Transformer
Engine's ``te.checkpoint`` when FP8 is active so TE's quantization global state
survives recompute; the reference always uses torch's non-reentrant checkpoint,
which is the correct path when no quantization state exists.
"""

from __future__ import annotations

import contextlib
import os

import torch.utils.checkpoint as checkpoint

from ..common import nvtx_range
from ..loop import checkpoint_context_fn as _loop_checkpoint_context_fn

CHECKPOINT_DETERMINISM_CHECK = os.environ.get(
    "CHECKPOINT_DETERMINISM_CHECK",
    "none" if os.environ.get("USE_TORCH_COMPILE", "1") == "1" else "default",
).lower()
CHECKPOINT_PRESERVE_RNG_STATE = os.environ.get("CHECKPOINT_PRESERVE_RNG_STATE", "0") == "1"
CHECKPOINT_USE_REENTRANT = os.environ.get("CHECKPOINT_USE_REENTRANT", "0") == "1"


def _native_checkpoint_context_fn():
    """Reuse KDA/GDN2 replay cache across checkpoint recompute when available."""
    if os.environ.get("KDA_REPLAY_REUSE", "1") == "1":
        try:
            from fla.ops.kda.replay_cache import checkpoint_replay_contexts
            return checkpoint_replay_contexts()
        except Exception:
            pass
    return contextlib.nullcontext(), contextlib.nullcontext()


def activation_checkpoint(fn, *args):
    if CHECKPOINT_USE_REENTRANT:
        return checkpoint.checkpoint(
            fn,
            *args,
            use_reentrant=True,
            preserve_rng_state=CHECKPOINT_PRESERVE_RNG_STATE,
        )
    kwargs = {
        "use_reentrant": False,
        "preserve_rng_state": CHECKPOINT_PRESERVE_RNG_STATE,
        # A backward worker does not inherit the forward thread's ContextVars, so
        # the depth-loop slot must be captured into the recompute context now.
        "context_fn": _loop_checkpoint_context_fn(_native_checkpoint_context_fn),
    }
    if CHECKPOINT_DETERMINISM_CHECK in ("default", "none"):
        kwargs["determinism_check"] = CHECKPOINT_DETERMINISM_CHECK
    else:
        raise RuntimeError("CHECKPOINT_DETERMINISM_CHECK must be one of: default, none")
    return checkpoint.checkpoint(fn, *args, **kwargs)
