"""Thin compatibility bridge from ``speed.nvfp4`` to ``speed.loop2.context``.

Imports strictly from Layer-0 stdlib-only ``speed.loop2.context`` so
``speed.nvfp4`` remains free of circular imports and ``torch`` dependencies
at hook level.
"""

from __future__ import annotations

from speed.loop2.context import (
    _LOOP_DEPTH_CONTEXT,
    _LOOP_GRAPH_PROBE,
    _LOOP_PROBE,
    _LOOP_RUNTIME_SCHEMA,
    _LoopBankView,
    _loop_bank_view,
    _loop_depth_scope,
    _loop_parameter_bank,
    _loop_probe_slot_check,
    _loop_record_fp4_backward,
    _loop_resolve_fp4_owner,
    _loop_slot_plan,
)

__all__ = [
    "_LOOP_DEPTH_CONTEXT",
    "_LOOP_GRAPH_PROBE",
    "_LOOP_PROBE",
    "_LOOP_RUNTIME_SCHEMA",
    "_LoopBankView",
    "_loop_bank_view",
    "_loop_depth_scope",
    "_loop_parameter_bank",
    "_loop_probe_slot_check",
    "_loop_record_fp4_backward",
    "_loop_resolve_fp4_owner",
    "_loop_slot_plan",
]
