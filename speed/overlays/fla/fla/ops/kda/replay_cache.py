"""Graph-owned, transient native KDA intermediates for checkpoint replay.

The ContextVar carries only the currently executing checkpoint scope. Original
KDA autograd contexts own entries; a slot holds weak references so unused nodes
and abandoned graphs cannot leave retained tensors in a global cache.
"""
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from functools import partial
import os
import weakref

import torch
from torch.utils.checkpoint import _StopRecomputationError


_ACTIVE_REPLAY = ContextVar('kda_native_replay_slot', default=None)


class _ReplayEntry:
    def __init__(self):
        self.payload = None
        self.saved_o = None
        self.saved_cp_cache = None
        self.generation = None

    def take(self):
        payload, self.payload = self.payload, None
        self.generation = None
        return payload

    def take_saved_o(self):
        saved_o, self.saved_o = self.saved_o, None
        return saved_o

    def take_saved_cp_cache(self):
        saved_cp_cache, self.saved_cp_cache = self.saved_cp_cache, None
        return saved_cp_cache


def _release_generation(entries, generation):
    # A queued callback owns weak refs and a tensor-free token only. An older
    # graph task must not clear a payload published by a newer replay.
    for ref in entries:
        entry = ref()
        if entry is not None and entry.generation is generation:
            entry.take()
            entry.take_saved_o()
            entry.take_saved_cp_cache()


class _ReplaySlot:
    def __init__(self):
        self.entries = []

    def clear(self):
        for ref in self.entries:
            entry = ref()
            if entry is not None:
                entry.take()

    def clear_all(self):
        for ref in self.entries:
            entry = ref()
            if entry is not None:
                entry.take()
                entry.take_saved_o()
                entry.take_saved_cp_cache()

    @contextmanager
    def phase(self, replay):
        if replay:
            self.clear()
        scope = _ReplayScope(self, replay)
        token = _ACTIVE_REPLAY.set(scope)
        try:
            if replay:
                # A partial autograd.grad can stop at the downstream projection
                # without visiting KDA backward. Release such unconsumed data at
                # the native engine's graph-task boundary, not at graph GC.
                entries = tuple(self.entries)
                callback = partial(_release_generation, entries, scope.generation)
                # The engine discards (without running) completion callbacks if
                # a consumer backward raises after successful checkpoint replay.
                # The finalizer must not strongly own the callback, graph nodes or tensors;
                # `entries` contains weak refs only. Success/discard is idempotent
                # through the same generation guard.
                weakref.finalize(callback, _release_generation, entries, scope.generation)
                torch.autograd.Variable._execution_engine.queue_callback(callback)
            yield
        except _StopRecomputationError:
            # PyTorch's normal early-stop may occur in a downstream consumer.
            # Keep the payload until the original KDA node begins backward.
            raise
        except BaseException:
            self.clear_all()
            raise
        finally:
            _ACTIVE_REPLAY.reset(token)


class _ReplayScope:
    def __init__(self, slot, replay):
        self.slot = slot
        self.replay = replay
        self.cursor = 0
        self.generation = object()

    def next_entry(self):
        index = self.cursor
        self.cursor += 1
        if not self.replay:
            entry = _ReplayEntry()
            self.slot.entries.append(weakref.ref(entry))
            return entry
        if index >= len(self.slot.entries):
            raise RuntimeError('KDA checkpoint replay has more eligible calls than its forward')
        return self.slot.entries[index]()


def checkpoint_replay_contexts():
    """Return independent original/replay contexts; disabled mode is native."""
    enabled = os.environ.get('KDA_REPLAY_REUSE', '1')
    if enabled not in ('0', '1'):
        raise ValueError('KDA_REPLAY_REUSE must be 0 or 1')
    if enabled == '0':
        return nullcontext(), nullcontext()
    slot = _ReplaySlot()
    return slot.phase(False), slot.phase(True)


def checkpoint_replay_entry(eligible):
    """Associate by checkpoint invocation order, never by tensor addresses."""
    scope = _ACTIVE_REPLAY.get()
    if not eligible or scope is None:
        return None, False
    entry = scope.next_entry()
    if scope.replay and entry is not None:
        entry.generation = scope.generation
    return entry, scope.replay and entry is not None


def checkpoint_replay_is_original(eligible):
    """Return True only when inside a non-replay checkpoint forward scope."""
    scope = _ACTIVE_REPLAY.get()
    return bool(eligible and scope is not None and not scope.replay)
