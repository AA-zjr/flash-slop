"""Original (reference) two-pass KKKM weight-bank depth recurrence.

Pure Python/PyTorch — no FP4, no third-party operator dependency. This module
owns the *semantics* of Loop2-Score v1: which stored layer runs at which
effective depth, how the depth context is threaded through activation
checkpointing, and what the cross-chunk memory contract is.

The execution-owner machinery that makes two depth passes share one parameter
bank without duplicating Parameters or gradients is the optimization layer and
lives in ``train.loop.optimized``.
"""

from __future__ import annotations

import contextlib
import contextvars
from typing import Any, Callable, Iterable, Sequence

import torch

LOOP_RUNTIME_SCHEMA = 'kkkm_loop2_runtime_v1'

DEPTH_CONTEXT: contextvars.ContextVar = contextvars.ContextVar(
    'loop2_effective_depth', default=None
)


def slot_plan(stored_layers: int, loop_steps: int) -> tuple[tuple[int, int, int], ...]:
    """Return (parameter-bank layer, pass, effective layer) in causal depth order."""
    stored_layers, loop_steps = int(stored_layers), int(loop_steps)
    if stored_layers <= 0 or stored_layers % 4:
        raise ValueError('Looped KKKM requires a positive multiple of four stored layers')
    if loop_steps not in (1, 2):
        raise ValueError('LOOP_STEPS must be 1 (baseline) or 2 (score candidate)')
    result = []
    for first in range(0, stored_layers, 4):
        for pass_index in range(loop_steps):
            for bank_index in range(first, first + 4):
                result.append((bank_index, pass_index, len(result)))
    return tuple(result)


@contextlib.contextmanager
def depth_scope(slot):
    token = DEPTH_CONTEXT.set(slot)
    try:
        yield
    finally:
        DEPTH_CONTEXT.reset(token)


@contextlib.contextmanager
def combined_checkpoint_scope(phase, slot):
    with depth_scope(slot), phase:
        yield


def checkpoint_context_fn(native_context_fn: Callable[[], tuple[Any, Any]]):
    """Capture the depth slot now, not when checkpoint replays the forward.

    A backward worker does not inherit the forward thread's ContextVars, so the
    non-reentrant checkpoint ``context_fn`` must close over the slot eagerly.
    """
    slot = DEPTH_CONTEXT.get()
    if slot is None:
        return native_context_fn

    def contexts():
        original, replay = native_context_fn()
        return (combined_checkpoint_scope(original, slot),
                combined_checkpoint_scope(replay, slot))
    return contexts


def check_temporal_slots(memories: Iterable[Any]) -> None:
    """Check the first logical span without transferring tensor contents to host."""
    storage_owner = {}

    def tensors(value):
        if isinstance(value, torch.Tensor):
            yield value
        elif isinstance(value, dict):
            for item in value.values():
                yield from tensors(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                yield from tensors(item)

    for effective, memory in enumerate(memories):
        for value in tensors(memory):
            if value.requires_grad or value.grad_fn is not None:
                raise RuntimeError('Loop2 historical state must be detached at chunk boundaries')
            if not value.numel():
                continue
            key = (str(value.device), int(value.untyped_storage().data_ptr()))
            previous = storage_owner.setdefault(key, effective)
            if previous != effective:
                raise RuntimeError(f'Loop2 temporal memory aliases effective slots {previous}/{effective}')


def validate_config(config) -> None:
    """Reject configurations whose depth-loop semantics are not qualified."""
    loops = int(getattr(config, 'loop_steps', 1))
    slot_plan(int(config.n_layer), loops)
    if loops == 1:
        return
    if not bool(config.landmark_enabled) or not bool(config.mla_use_nope):
        raise RuntimeError('Loop2 Score requires the NoPE Landmark backend')


def validate_resume_architecture(saved_config, config) -> None:
    saved = saved_config or {}
    wanted = int(getattr(config, 'loop_steps', 1))
    old = int(saved.get('loop_steps', 1))
    if old != wanted:
        raise RuntimeError(
            f'Cannot resume LOOP_STEPS={old} checkpoint as LOOP_STEPS={wanted}. '
            'Use a NEW RUN_DIR; MODEL_WARMSTART allows explicit weights-only initialization.'
        )
    if wanted == 2 and saved.get('loop_runtime_schema') != LOOP_RUNTIME_SCHEMA:
        raise RuntimeError('Loop2 resume requires matching effective-depth/runtime schema')


def run_depth_loop(
    blocks: Sequence[Any],
    x: torch.Tensor,
    layer_memories: list,
    plan: Sequence[tuple[int, int, int]],
    *,
    max_history_tokens: int = 0,
    detach_memory: Callable[[Any], Any],
    memory_ops: Any = None,
    nvtx: Callable[[str], Any] = lambda _name: contextlib.nullcontext(),
) -> tuple[torch.Tensor, list]:
    """Execute the effective-depth schedule over a shared bank of blocks.

    Both depth passes belong to one autograd graph, so ``x`` is never detached
    here. Per-slot memories *are* detached: history crosses chunk boundaries,
    not depth passes.

    ``memory_ops`` is the opt-in cross-chunk memory implementation; ``None``
    keeps every block on its own pure-PyTorch path. This module never imports
    an optimization layer — the caller injects it.
    """
    new_memories = []
    for bank_index, pass_index, effective_index in plan:
        block = blocks[bank_index]
        memory = layer_memories[effective_index]
        slot = (bank_index, pass_index, effective_index)
        with depth_scope(slot):
            with nvtx(f"LOOP/B{bank_index:02d}/R{pass_index}/E{effective_index:02d}"):
                x, new_memory = block.forward_logical_chunk(
                    x,
                    memory=memory,
                    max_history_tokens=max_history_tokens,
                    memory_ops=memory_ops,
                )
        new_memories.append(detach_memory(new_memory))
        # Each old MLA prefix can be released as soon as that layer has
        # materialized prefix+current K/V.  Keeping all prefixes until the end
        # of the model forward needlessly doubles the logical memory peak.
        layer_memories[effective_index] = None
    return x, new_memories
