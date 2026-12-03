"""Capture / stage of FP4 runtime state across a long-train checkpoint.

Delayed-amax history and stochastic-rounding offsets are live GPU state
that a checkpoint must carry. Staging defers the actual restore until each
quantization slot is next used, so a terminal resume that performs no further
forward/backward is still lossless.
"""

from __future__ import annotations

import torch

from .release_adapter import (
    SM120ReleaseKDAOFP4Linear,
    SM120ReleaseKDAQKVFP4Linear,
    SM120ReleaseTrunkFP4MLP,
    _EXPECTED_KDA_O_LAYERS,
    _EXPECTED_KDA_QKV_LAYERS,
    _EXPECTED_TRUNK_LAYERS,
)
from .slot_resume import (
    _longtrain_fp4_module_state,
    _longtrain_module_expected_slots,
)

@torch.no_grad()
def capture_sm120_fp4_training_state(model: nn.Module) -> dict[str, Any]:
    """Persist numerical FP4 state needed to continue the next optimizer step exactly.

    Packed activation/gradient data and cached quantized weights are intentionally
    excluded: they are scratch and are fully consumed at an optimizer-step boundary.
    Delayed amax and stochastic-rounding offsets are persistent numerical state.
    """
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    found = {
        name: module
        for name, module in model.named_modules()
        if isinstance(
            module,
            (SM120ReleaseTrunkFP4MLP, SM120ReleaseKDAQKVFP4Linear, SM120ReleaseKDAOFP4Linear),
        )
    }
    expected_count = (_EXPECTED_TRUNK_LAYERS + _EXPECTED_KDA_QKV_LAYERS + _EXPECTED_KDA_O_LAYERS) * int(getattr(model.config, "loop_steps", 1))
    if len(found) != expected_count:
        raise RuntimeError(
            f"long-train FP4 checkpoint expected {expected_count} owners, found {len(found)}"
        )
    return {
        "schema": "sm120_fp4_training_state_v1",
        "modules": {name: _longtrain_fp4_module_state(module) for name, module in found.items()},
    }


@torch.no_grad()
def stage_sm120_fp4_training_state(model: nn.Module, state: dict[str, Any]) -> int:
    if not isinstance(state, dict) or state.get("schema") != "sm120_fp4_training_state_v1":
        raise RuntimeError("unsupported or missing long-train FP4 runtime-state schema")
    saved = state.get("modules")
    if not isinstance(saved, dict):
        raise RuntimeError("long-train FP4 runtime state has no module map")
    found = {
        name: module
        for name, module in model.named_modules()
        if isinstance(
            module,
            (SM120ReleaseTrunkFP4MLP, SM120ReleaseKDAQKVFP4Linear, SM120ReleaseKDAOFP4Linear),
        )
    }
    if set(saved) != set(found):
        raise RuntimeError(
            "long-train FP4 runtime-state scope mismatch: "
            f"missing={sorted(set(found) - set(saved))[:8]} "
            f"unexpected={sorted(set(saved) - set(found))[:8]}"
        )
    for name, module in found.items():
        module_state = saved[name]
        if module_state.get("class") != type(module).__name__:
            raise RuntimeError(
                f"long-train FP4 class mismatch at {name}: "
                f"{module_state.get('class')!r} != {type(module).__name__!r}"
            )
        expected_slots = _longtrain_module_expected_slots(module)
        if set(module_state.get("slots", {})) != expected_slots:
            raise RuntimeError(
                f"long-train FP4 slot mismatch at {name}: "
                f"{sorted(module_state.get('slots', {}))} != {sorted(expected_slots)}"
            )
        module._longtrain_pending_runtime_state = module_state
        # Diagnostic counters are session-local.  The SR *numerical* offset is
        # restored lazily with each slot, while audit baselines start at that
        # restored value so the next-step delta remains exact.
        if isinstance(module, SM120ReleaseTrunkFP4MLP):
            module._r20_quantize_counts.clear()
            module._r20_commit_counts.clear()
            module._r20_last_audited_quantize_counts.clear()
            module._r20_last_audited_commit_counts.clear()
            module._r20_last_audited_sr_offsets.clear()
    return len(found)
