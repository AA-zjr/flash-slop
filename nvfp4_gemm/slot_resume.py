"""Lazy FP4 quantization-slot resume.

Kept below the Release classes in the import graph because the FP4 operator
modules call ``_longtrain_restore_fp4_slot_if_pending`` from inside their
custom backwards. The Release-class edge is therefore resolved at call time.
"""

from __future__ import annotations

import torch



def _release_adapter():
    """Resolve the Release-class edge at call time (see module docstring)."""
    from . import release_adapter

    return release_adapter


def _longtrain_module_expected_slots(module):
    if isinstance(module, _release_adapter().SM120ReleaseTrunkFP4MLP):
        return {"fc2_input", "fc2_grad", "fc1_grad"}
    if isinstance(module, _release_adapter().SM120ReleaseKDAQKVFP4Linear):
        return {"input", "output_grad"}
    if isinstance(module, _release_adapter().SM120ReleaseKDAOFP4Linear):
        return {"input", "output_grad"}
    return set()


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
def _longtrain_restore_fp4_slot_if_pending(module, slot: str) -> None:
    pending = getattr(module, "_longtrain_pending_runtime_state", None)
    if not pending:
        return
    slots = pending.get("slots", {})
    if slot not in slots:
        raise RuntimeError(
            f"long-train FP4 resume has no saved state for {type(module).__name__}/{slot}"
        )
    buffers = module._quant_buffers[slot]
    saved = slots[slot]
    for name in ("row_amax", "column_amax", "row_amax_next", "column_amax_next"):
        target = getattr(buffers, name)
        value = saved[name]
        if not isinstance(value, torch.Tensor) or value.numel() != target.numel():
            raise RuntimeError(
                f"long-train FP4 saved {name} mismatch for {type(module).__name__}/{slot}"
            )
        target.copy_(value.to(device=target.device, dtype=target.dtype))
    module._delayed_initialized[slot] = bool(saved.get("delayed_initialized", False))
    saved_sr = pending.get("sr_offsets", {}).get(slot)
    if saved_sr is not None:
        offset = module._sr_offset_tensor(slot, buffers.row_amax.device)
        offset.copy_(saved_sr.to(device=offset.device, dtype=offset.dtype))
        if isinstance(module, _release_adapter().SM120ReleaseTrunkFP4MLP):
            module._r20_last_audited_sr_offsets[slot] = int(saved_sr.item())
    restored = set(pending.get("_restored_slots", ()))
    restored.add(slot)
    pending["_restored_slots"] = sorted(restored)
    if restored == _longtrain_module_expected_slots(module):
        module._longtrain_pending_runtime_state = None
