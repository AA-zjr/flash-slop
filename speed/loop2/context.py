"""Loop2 effective-depth context, superblock schedule, owner hooks, and graph probe.

Kept strictly pure-stdlib (zero ``torch``, zero ``speed.*`` imports) so every
package (including ``speed.nvfp4``) can depend on it without circular imports.
"""

from __future__ import annotations

import contextlib
import contextvars
import os
import traceback
from typing import Any

LOOP_SUPERBLOCK_SIZE: int = 4
LOOP_RUNTIME_SCHEMA: str = "kkkm_loop2_runtime_v1"
_LOOP_RUNTIME_SCHEMA: str = LOOP_RUNTIME_SCHEMA

_LOOP_DEPTH_CONTEXT: contextvars.ContextVar = contextvars.ContextVar(
    "loop2_effective_depth", default=None
)

# KDA_GRAPH_PROBE=1: CUDA-graph feasibility probe.  Verifies (a) bank Parameter
# storage addresses never change within a run and (b) optimizer updates are
# in-place across steps.  Both are prerequisites for per-slot graph replay.
_LOOP_GRAPH_PROBE: bool = os.environ.get("KDA_GRAPH_PROBE", "0") == "1"
_LOOP_PROBE: dict[str, Any] = {
    "step_sig": None,
    "steps": 0,
    "slot_sigs": {},
    "step_boundary_changes": 0,
}


def reset_loop_graph_probe_state() -> None:
    """Reset CUDA-graph probe counters in place (for tests or clean restarts)."""
    _LOOP_PROBE.clear()
    _LOOP_PROBE.update(
        {
            "step_sig": None,
            "steps": 0,
            "slot_sigs": {},
            "step_boundary_changes": 0,
        }
    )


def _loop_probe_slot_check(bank: Any, pass_index: int) -> None:
    sig = {
        name: (id(p), p.data_ptr(), str(p.dtype), tuple(p.shape))
        for name, p in bank.named_parameters()
    }
    key = (id(bank), int(bank._loop_bank_index), int(pass_index))
    current_step = _LOOP_PROBE["steps"]
    entry = _LOOP_PROBE["slot_sigs"].get(key)
    if entry is None or entry["step"] != current_step:
        if entry is not None and entry["sig"] != sig:
            _LOOP_PROBE["step_boundary_changes"] += 1
        _LOOP_PROBE["slot_sigs"][key] = {"step": current_step, "sig": sig}
        return
    if entry["sig"] != sig:
        added = sorted(set(sig) - set(entry["sig"]))
        removed = sorted(set(entry["sig"]) - set(sig))
        changed = [
            n for n in sig if n in entry["sig"] and entry["sig"][n] != sig[n]
        ]
        print(
            f"KDA_GRAPH_PROBE mutation | {key} | params appeared: {added} "
            f"| disappeared: {removed} | changed: {changed}"
        )
        for n in changed:
            old_id, old_ptr, _, _ = entry["sig"][n]
            new_id, new_ptr, new_dt, new_shape = sig[n]
            print(
                f"KDA_GRAPH_PROBE mutation | {key} {n}: "
                f"param_object {'REPLACED' if old_id != new_id else 'same, .data swapped'} "
                f"| ptr {old_ptr}->{new_ptr} | {new_dt} {new_shape}"
            )
        print(
            "KDA_GRAPH_PROBE mutation site:\n"
            + "".join(traceback.format_stack()[-7:-1])
        )
        raise RuntimeError(
            f"KDA_GRAPH_PROBE: storage changed WITHIN step for {key}: "
            f"appeared={added} removed={removed} changed={changed}"
        )


def record_loop_graph_probe_step(model: Any, *, enabled: bool | None = None) -> None:
    """Verify Parameter storage addresses remain in-place across optimizer steps."""
    active = _LOOP_GRAPH_PROBE if enabled is None else bool(enabled)
    if not active:
        return
    sig = tuple(p.data_ptr() for p in model.parameters())
    if _LOOP_PROBE["step_sig"] is None:
        _LOOP_PROBE["step_sig"] = sig
    elif sig != _LOOP_PROBE["step_sig"]:
        raise RuntimeError(
            "KDA_GRAPH_PROBE: Parameter storage addresses changed across optimizer steps "
            "(update is not in-place)"
        )
    _LOOP_PROBE["steps"] += 1
    _LOOP_PROBE["warmup_done"] = True


def print_loop_graph_probe_verdict(*, enabled: bool | None = None) -> None:
    """Emit the final KDA_GRAPH_PROBE summary when enabled."""
    active = _LOOP_GRAPH_PROBE if enabled is None else bool(enabled)
    if not active:
        return
    print(
        f"KDA_GRAPH_PROBE verdict | optimizer_steps={_LOOP_PROBE['steps']} "
        f"| distinct_slot_banks={len(_LOOP_PROBE['slot_sigs'])} "
        f"| storage changes at step boundaries: {_LOOP_PROBE['step_boundary_changes']} "
        "| within-step changes: 0 (would have raised)"
    )


def resolve_loop_core_bounds(
    stored_layers: int,
    core_start: int | None = 0,
    core_end: int | None = None,
) -> tuple[int, int]:
    """Validate and normalize Sandwich/full-stack recurrent core bounds [start, end)."""
    n_layer = int(stored_layers)
    if n_layer <= 0 or n_layer % LOOP_SUPERBLOCK_SIZE:
        raise ValueError(
            "Looped KKKM requires a positive multiple of four stored layers"
        )
    start = 0 if core_start is None else int(core_start)
    end = n_layer if core_end is None or int(core_end) <= 0 else int(core_end)
    if not (0 <= start < end <= n_layer):
        raise ValueError(
            f"LOOP_CORE_START/END must satisfy 0 <= start < end <= n_layer ({n_layer}), "
            f"got [{start}, {end})"
        )
    if start % LOOP_SUPERBLOCK_SIZE != 0 or end % LOOP_SUPERBLOCK_SIZE != 0:
        raise ValueError(
            f"LOOP_CORE_START/END must be multiples of {LOOP_SUPERBLOCK_SIZE} "
            f"(3:1 GDN2+MLA superblock alignment), got [{start}, {end})"
        )
    return start, end


def is_sandwich_loop(
    stored_layers: int,
    core_start: int | None = 0,
    core_end: int | None = None,
) -> bool:
    """Return True iff only a proper interior sub-stack [core_start, core_end) is looped."""
    start, end = resolve_loop_core_bounds(stored_layers, core_start, core_end)
    return start > 0 or end < int(stored_layers)


def loop_slot_plan(
    stored_layers: int,
    loop_steps: int,
    *,
    core_start: int | None = 0,
    core_end: int | None = None,
    whole_core: bool = False,
) -> tuple[tuple[int, int, int], ...]:
    """Return (parameter-bank layer, pass, effective layer) in causal depth order.

    - ``loop_steps == 1``: linear pass 0..L-1.
    - Legacy full-stack (``core_start=0, core_end=L, whole_core=False``): repeats each
      4-layer superblock ``loop_steps`` times in place (exact backward compatibility).
    - Sandwich / whole-core (``core_start > 0`` or ``core_end < L`` or ``whole_core=True``):
      Prelude ``0..core_start-1`` (once) -> Core ``core_start..core_end-1`` (``loop_steps``
      coherent passes) -> Coda ``core_end..L-1`` (once).
    """
    stored_layers, loop_steps = int(stored_layers), int(loop_steps)
    start, end = resolve_loop_core_bounds(stored_layers, core_start, core_end)
    if loop_steps not in (1, 2):
        raise ValueError("LOOP_STEPS must be 1 (baseline) or 2 (score candidate)")
    if loop_steps == 1:
        return tuple((idx, 0, idx) for idx in range(stored_layers))

    use_core_schedule = bool(whole_core) or (start > 0 or end < stored_layers)
    result: list[tuple[int, int, int]] = []
    if use_core_schedule:
        for bank_index in range(0, start):
            result.append((bank_index, 0, len(result)))
        for pass_index in range(loop_steps):
            for bank_index in range(start, end):
                result.append((bank_index, pass_index, len(result)))
        for bank_index in range(end, stored_layers):
            result.append((bank_index, 0, len(result)))
        return tuple(result)

    for first in range(0, stored_layers, LOOP_SUPERBLOCK_SIZE):
        for pass_index in range(loop_steps):
            for bank_index in range(first, first + LOOP_SUPERBLOCK_SIZE):
                result.append((bank_index, pass_index, len(result)))
    return tuple(result)


_loop_slot_plan = loop_slot_plan


def get_loop_depth_slot() -> tuple[int, int, int] | None:
    """Return the active (bank_index, pass_index, effective_index) slot or None."""
    return _LOOP_DEPTH_CONTEXT.get()


@contextlib.contextmanager
def loop_depth_scope(slot: tuple[int, int, int] | None):
    token = _LOOP_DEPTH_CONTEXT.set(slot)
    try:
        yield
    finally:
        _LOOP_DEPTH_CONTEXT.reset(token)


_loop_depth_scope = loop_depth_scope


def loop_parameter_bank(owner: Any) -> Any:
    ref = getattr(owner, "_loop_bank_ref", None)
    if ref is None:
        return owner
    bank = ref()
    if bank is None:
        raise RuntimeError("Loop FP4 runtime outlived its parameter bank")
    return bank


_loop_parameter_bank = loop_parameter_bank


def loop_resolve_owner(bank: Any) -> Any:
    owners = getattr(bank, "_loop_runtime_owners", None)
    if owners is None:
        return bank
    slot = _LOOP_DEPTH_CONTEXT.get()
    if slot is None:
        raise RuntimeError("Loop2 FP4 invocation has no effective-depth context")
    bank_index, pass_index, _ = slot
    if bank_index != bank._loop_bank_index or not 0 <= pass_index < len(owners):
        raise RuntimeError(
            f"Loop2 FP4 slot mismatch: {slot}, bank={bank._loop_bank_index}"
        )
    owner = owners[pass_index]
    # Python-only counters. They do not introduce scalar D2H synchronizations.
    owner._loop_forward_calls += 1
    if _LOOP_GRAPH_PROBE:
        _loop_probe_slot_check(bank, pass_index)
    return owner


_loop_resolve_fp4_owner = loop_resolve_owner


def loop_record_backward(owner: Any) -> None:
    if hasattr(owner, "_loop_backward_calls"):
        owner._loop_backward_calls += 1


_loop_record_fp4_backward = loop_record_backward


class _LoopBankView:
    """Legacy 32-bank audits see banks, not additional parameter-free owners.

    Runtime owners are independently audited by _loop_audit_runtime, and all
    owners are exported by capture_sm120_fp4_training_state. This adapter must
    never be used for runtime-state export.
    """

    def __init__(self, model: Any):
        self._model = model

    def __getattr__(self, name: str) -> Any:
        return getattr(self._model, name)

    def named_modules(self, *args: Any, **kwargs: Any):
        return (
            (name, module)
            for name, module in self._model.named_modules(*args, **kwargs)
            if not getattr(module, "_loop_is_replica", False)
        )

    def modules(self):
        return (module for _, module in self.named_modules())


def loop_bank_view(model: Any) -> Any:
    if isinstance(model, _LoopBankView):
        return model
    if getattr(model, "_loop_runtime_installed", False):
        return _LoopBankView(model)
    return model


_loop_bank_view = loop_bank_view
