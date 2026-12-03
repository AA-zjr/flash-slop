"""R20/R22 CUDA memory envelope audit, light sampler.

``sample_r20_memory_budget_light`` reads only the torch allocator counters
(no driver ``mem_get_info`` call, no console output), so it is cheap enough to
call per microbatch. The full driver-level envelope lives in the train.py
main driver.
"""

from __future__ import annotations

from typing import Any

import torch

_REPORTS: list[dict[str, Any]] = []
_AUDIT_CALL_COUNT = 0
_MEMORY_STABILITY_BASELINE: dict[str, float | int] | None = None


def sample_r20_memory_budget_light() -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("R22 light memory sample requires CUDA")
    device = torch.device("cuda:0")
    current_allocated_gib = torch.cuda.memory_allocated(device) / 1024**3
    current_reserved_gib = torch.cuda.memory_reserved(device) / 1024**3
    peak_allocated_gib = torch.cuda.max_memory_allocated(device) / 1024**3
    peak_reserved_gib = torch.cuda.max_memory_reserved(device) / 1024**3
    last = _REPORTS[-1] if _REPORTS else {}
    return {
        "call_index": int(_AUDIT_CALL_COUNT),
        "physical_gib": float(last.get("physical_gib", torch.cuda.get_device_properties(device).total_memory / 1024**3)),
        "driver_total_gib": float(last.get("driver_total_gib", 0.0)),
        "driver_free_gib": float(last.get("driver_free_gib", 0.0)),
        "current_allocated_gib": current_allocated_gib,
        "current_reserved_gib": current_reserved_gib,
        "peak_allocated_gib": peak_allocated_gib,
        "peak_reserved_gib": peak_reserved_gib,
        "light_sample": True,
    }
