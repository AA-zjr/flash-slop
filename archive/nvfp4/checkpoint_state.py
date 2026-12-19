"""Persistent SM120 NVFP4 training state capture and lazy resume staging.

Preserves the exact ``sm120_fp4_training_state_v1`` checkpoint schema and class
names so existing checkpoints remain 100% compatible.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from .policy import (
    _longtrain_module_expected_slots,
    _longtrain_restore_fp4_slot_if_pending,
)
from .release_adapter import (
    SM120ReleaseKDAOFP4Linear,
    SM120ReleaseKDAQKVFP4Linear,
    SM120ReleaseTrunkFP4MLP,
    _EXPECTED_KDA_O_LAYERS,
    _EXPECTED_KDA_QKV_LAYERS,
    _EXPECTED_TRUNK_LAYERS,
    _kda_o_nvfp4_enabled,
    _kda_qkv_nvfp4_enabled,
    _model_uses_gdn2,
    _model_uses_sm120_fp4,
)


def _longtrain_fp4_module_state(module):
    # Runtime FP4 state is restored lazily after resume: stage_sm120_fp4_training_state()
    # first stores it in _longtrain_pending_runtime_state, then each quantization slot
    # materializes only when that slot is used again.  A terminal resume (for example
    # loading step=500 with max_steps=500) performs no further forward/backward, so the
    # live _quant_buffers may legitimately still be empty when final.pt is written.
    # Merge live state with any untouched pending state so checkpoint -> load ->
    # checkpoint is lossless even without executing another microbatch.
    slots = {}
    for slot, buffers in module._quant_buffers.items():
        slots[slot] = {
            "row_amax": buffers.row_amax.detach().cpu().clone(),
            "column_amax": buffers.column_amax.detach().cpu().clone(),
            "row_amax_next": buffers.row_amax_next.detach().cpu().clone(),
            "column_amax_next": buffers.column_amax_next.detach().cpu().clone(),
            "delayed_initialized": bool(module._delayed_initialized.get(slot, False)),
        }

    pending = getattr(module, "_longtrain_pending_runtime_state", None)
    pending_slots = pending.get("slots", {}) if isinstance(pending, dict) else {}
    for slot, saved in pending_slots.items():
        if slot in slots:
            continue
        slots[slot] = {
            "row_amax": saved["row_amax"].detach().cpu().clone(),
            "column_amax": saved["column_amax"].detach().cpu().clone(),
            "row_amax_next": saved["row_amax_next"].detach().cpu().clone(),
            "column_amax_next": saved["column_amax_next"].detach().cpu().clone(),
            "delayed_initialized": bool(saved.get("delayed_initialized", False)),
        }

    expected_slots = _longtrain_module_expected_slots(module)
    if expected_slots and set(slots) != expected_slots:
        raise RuntimeError(
            f"long-train FP4 checkpoint expected slots={sorted(expected_slots)}, "
            f"got={sorted(slots)} for {type(module).__name__}"
        )

    sr_offsets = {
        slot: tensor.detach().cpu().clone()
        for slot, tensor in module._sr_offset_tensors.items()
    }
    pending_sr_offsets = pending.get("sr_offsets", {}) if isinstance(pending, dict) else {}
    for slot, tensor in pending_sr_offsets.items():
        if slot not in sr_offsets:
            sr_offsets[slot] = tensor.detach().cpu().clone()

    return {
        "class": type(module).__name__,
        "slots": slots,
        "sr_offsets": sr_offsets,
    }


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
    cfg = getattr(model, "config", None)
    if not _model_uses_sm120_fp4(model):
        per_loop_expected = 0
    elif _model_uses_gdn2(model):
        per_loop_expected = _EXPECTED_TRUNK_LAYERS
    else:
        qkv_expected = (
            _EXPECTED_KDA_QKV_LAYERS
            if (cfg is None or _kda_qkv_nvfp4_enabled(cfg))
            else 0
        )
        o_expected = (
            _EXPECTED_KDA_O_LAYERS
            if (cfg is None or _kda_o_nvfp4_enabled(cfg))
            else 0
        )
        per_loop_expected = _EXPECTED_TRUNK_LAYERS + qkv_expected + o_expected
    expected_count = per_loop_expected * int(getattr(model.config, "loop_steps", 1))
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

