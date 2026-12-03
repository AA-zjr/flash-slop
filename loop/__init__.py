"""Two-pass KKKM weight-bank depth recurrence (Loop2-Score v1).

Single public interface: :mod:`train.loop.native`'s schedule and driver,
re-exported here as :func:`run_depth_loop`. The weight-bank execution-owner
runtime is the optimization layer in :mod:`train.loop.optimized` and is opt-in.
"""

from .native import (
    DEPTH_CONTEXT,
    LOOP_RUNTIME_SCHEMA,
    check_temporal_slots,
    checkpoint_context_fn,
    combined_checkpoint_scope,
    depth_scope,
    run_depth_loop,
    slot_plan,
    validate_config,
    validate_resume_architecture,
)

__all__ = [
    "run_depth_loop",
    "slot_plan",
    "depth_scope",
    "DEPTH_CONTEXT",
    "combined_checkpoint_scope",
    "checkpoint_context_fn",
    "check_temporal_slots",
    "validate_config",
    "validate_resume_architecture",
    "LOOP_RUNTIME_SCHEMA",
]
