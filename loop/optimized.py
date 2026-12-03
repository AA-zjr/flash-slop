"""Weight-bank execution-owner runtime — optimization layer for ``train.loop.native``.

Moved from the former monolithic ``train.py``. Two depth passes must share one
parameter bank without registering duplicate Parameters, duplicate gradient
accumulators or duplicate quantization workspaces. This module implements that
sharing and the audits that prove it held.

The concrete per-pass runtime object is produced by a caller-supplied factory,
so this layer stays independent of the SM120 NVFP4 module family (deferred to a
later phase and still inlined in ``train.py``).
"""

from __future__ import annotations

import weakref
from typing import Any, Callable

import torch
import torch.nn as nn

from .native import DEPTH_CONTEXT, slot_plan


def parameter_bank(owner):
    """Resolve an execution owner back to the Parameter bank it borrows from."""
    ref = getattr(owner, '_loop_bank_ref', None)
    if ref is None:
        return owner
    bank = ref()
    if bank is None:
        raise RuntimeError('Loop FP4 runtime outlived its parameter bank')
    return bank


def resolve_runtime_owner(bank):
    """Pick the execution owner for the current effective depth."""
    owners = getattr(bank, '_loop_runtime_owners', None)
    if owners is None:
        return bank
    slot = DEPTH_CONTEXT.get()
    if slot is None:
        raise RuntimeError('Loop2 FP4 invocation has no effective-depth context')
    bank_index, pass_index, _ = slot
    if bank_index != bank._loop_bank_index or not 0 <= pass_index < len(owners):
        raise RuntimeError(f'Loop2 FP4 slot mismatch: {slot}, bank={bank._loop_bank_index}')
    owner = owners[pass_index]
    # Python-only counters. They do not introduce scalar D2H synchronizations.
    owner._loop_forward_calls += 1
    return owner


def record_backward(owner):
    if hasattr(owner, '_loop_backward_calls'):
        owner._loop_backward_calls += 1


def install_mlp_observer(owner):
    """Install the mandatory custom-backward callback for a parameter-free slot.

    Original model banks retain the legacy R20 observer. This independent
    callback gives a new execution owner an auditable count, not a no-op.
    """
    if hasattr(owner, '_loop_mlp_observed_backwards'):
        return
    if callable(getattr(owner, '_r20_mlp_backward_observer', None)):
        raise RuntimeError('Refusing to replace an existing MLP backward observer')
    owner._loop_mlp_observed_backwards = 0
    ref = weakref.ref(owner)

    def observe():
        target = ref()
        if target is None:
            raise RuntimeError('MLP backward observer outlived its execution slot')
        target._loop_mlp_observed_backwards += 1

    owner._r20_mlp_backward_observer = observe


class BankView:
    """Legacy per-bank audits see banks, not additional parameter-free owners.

    Runtime owners are independently audited by :func:`audit_runtime`, and all
    owners are exported by the training-state capture. This adapter must never
    be used for runtime-state export.
    """

    def __init__(self, model):
        self._model = model

    def __getattr__(self, name):
        return getattr(self._model, name)

    def named_modules(self, *args, **kwargs):
        return ((name, module) for name, module in self._model.named_modules(*args, **kwargs)
                if not getattr(module, '_loop_is_replica', False))

    def modules(self):
        return (module for _, module in self.named_modules())


def bank_view(model):
    if isinstance(model, BankView):
        return model
    if getattr(model, '_loop_runtime_installed', False):
        return BankView(model)
    return model


def borrow_parameters(replica, bank):
    """Borrow references without registering duplicate model/optimizer entries."""
    values = dict(bank._parameters)
    replica._parameters.clear()
    for name, value in values.items():
        # nn.Module.__setattr__ would register a second Parameter owner.
        object.__setattr__(replica, name, value)
    object.__setattr__(replica, '_loop_bank_ref', weakref.ref(bank))
    replica._loop_is_replica = True
    if list(replica.parameters()):
        raise RuntimeError('Loop FP4 execution owner must not own Parameters')


def attach_owner_pair(bank, bank_index: int, replica):
    bank._loop_bank_index = int(bank_index)
    bank._loop_forward_calls = 0
    bank._loop_backward_calls = 0
    bank._loop_audited_backward_calls = 0
    # A plain tuple is intentional: self-reference must not register a module cycle.
    object.__setattr__(bank, '_loop_runtime_owners', (bank, replica))


def new_runtime(bank, pass_index: int, runtime_factory: Callable[[Any, int], Any], *, is_mlp: Callable[[Any], bool]):
    """Build a fresh parameter-free execution owner for one depth pass."""
    replica = runtime_factory(bank, pass_index)
    borrow_parameters(replica, bank)
    if is_mlp(replica):
        install_mlp_observer(replica)
    replica._loop_forward_calls = 0
    replica._loop_backward_calls = 0
    replica._loop_audited_backward_calls = 0
    replica.train(bank.training)
    return replica


def install_runtime(model, banks: dict[str, Any], runtime_factory: Callable[[Any, int], Any], *, is_mlp: Callable[[Any], bool]) -> int:
    """Attach one parameter-free execution owner per bank for depth pass 1.

    ``banks`` maps an owner name to ``(bank_index, suffix, module)`` triples, or
    is a mapping of name -> module when ``model`` carries the plan.
    """
    loops = int(getattr(model.config, 'loop_steps', 1))
    model._loop_execution_plan = slot_plan(len(model.transformer.h), loops)
    if loops == 1:
        return 0
    if getattr(model, '_loop_runtime_installed', False):
        raise RuntimeError('Loop2 runtime cannot be installed twice')
    before = {id(p): p.numel() for p in model.parameters()}
    owners = nn.ModuleDict()
    owner_pairs = []
    for name, (bank_index, module) in banks.items():
        replica = new_runtime(module, 1, runtime_factory, is_mlp=is_mlp)
        attach_owner_pair(module, bank_index, replica)
        owners[name] = replica
        owner_pairs.append((module, replica))
    model.loop_fp4_slots = owners
    model._loop_fp4_owner_pairs = tuple(owner_pairs)
    model._loop_runtime_installed = True
    model._loop_topology_audited = False
    model._loop_forward_chunks = 0
    model._loop_audited_forward_chunks = 0
    after = {id(p): p.numel() for p in model.parameters()}
    if before != after:
        raise RuntimeError('Loop2 installation changed unique model Parameters')
    audit_runtime(model, check_buffers=False)
    return len(owners)


def audit_runtime(model, *, check_buffers: bool):
    """Prove banks and replicas share Parameters but own separate depth state."""
    if int(getattr(model.config, 'loop_steps', 1)) == 1:
        return
    if not getattr(model, '_loop_runtime_installed', False):
        raise RuntimeError('Loop2 was configured but its runtime was not installed')
    plan = model._loop_execution_plan
    if plan != slot_plan(len(model.transformer.h), int(getattr(model.config, 'loop_steps', 1))):
        raise RuntimeError('Loop2 effective-depth schedule drifted')
    for bank, replica in model._loop_fp4_owner_pairs:
        if parameter_bank(replica) is not bank or list(replica.parameters()):
            raise RuntimeError('Loop2 parameter bank alias contract failed')
        for name, p in bank._parameters.items():
            if getattr(replica, name) is not p:
                raise RuntimeError(f'Loop2 Parameter reference was replaced: {name}')
        if check_buffers and hasattr(bank, '_quant_buffers'):
            if bank._quant_buffers is replica._quant_buffers:
                raise RuntimeError('Loop2 amax/workspace dictionaries alias across depth')
    if check_buffers:
        model._loop_topology_audited = True


def audit_optimizer_boundary(model, microbatches: int):
    """Every slot must backward exactly once per gradient-accumulation step."""
    if int(getattr(model.config, 'loop_steps', 1)) == 1:
        return
    count = int(microbatches)
    if model._loop_forward_chunks - model._loop_audited_forward_chunks != count:
        raise RuntimeError('Loop2 did not execute exactly one full-depth trunk per microbatch')
    for bank, replica in model._loop_fp4_owner_pairs:
        for owner in (bank, replica):
            observed = owner._loop_backward_calls - owner._loop_audited_backward_calls
            if observed != count:
                raise RuntimeError(
                    f'Loop2 missing/duplicate backward: {type(owner).__name__} '
                    f'bank={bank._loop_bank_index} observed={observed}, expected={count}'
                )
            if hasattr(owner, '_loop_mlp_observed_backwards') and owner._loop_mlp_observed_backwards != owner._loop_backward_calls:
                raise RuntimeError('Loop2 MLP callback and autograd invocation counts disagree')
            owner._loop_audited_backward_calls = owner._loop_backward_calls
    model._loop_audited_forward_chunks = model._loop_forward_chunks
    if not model._loop_topology_audited:
        audit_runtime(model, check_buffers=True)


def state_tree_is_detached(memories) -> bool:
    """Cheap predicate form of ``native.check_temporal_slots`` for assertions."""
    def tensors(value):
        if isinstance(value, torch.Tensor):
            yield value
        elif isinstance(value, dict):
            for item in value.values():
                yield from tensors(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                yield from tensors(item)

    return all(
        not (value.requires_grad or value.grad_fn is not None)
        for memory in memories
        for value in tensors(memory)
    )
