"""Opt-in Triton layer for ``train.loop.native``.

One kernel family today: :mod:`train.loop.triton.rolling_kv`, the per-slot
cross-chunk K/V rolling window that every effective-depth MLA slot rebuilds
once per physical chunk.

This layer is opt-in and never imported by ``train.loop.native``. It is reached
through the ``memory_ops`` hook that ``train.model.gpt`` builds here and injects
into ``run_depth_loop``. Enable it with ``LOOP_TRITON=1``; without Triton (or
with the flag unset) :func:`build_logical_memory_ops` returns the pure-PyTorch
implementation, so the reference path keeps working unchanged.
"""

from __future__ import annotations

from .rolling_kv import (
    USE_LOOP_TRITON,
    LogicalMemoryOps,
    build_logical_memory_ops,
)

__all__ = [
    "USE_LOOP_TRITON",
    "LogicalMemoryOps",
    "build_logical_memory_ops",
]
