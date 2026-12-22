"""Checkpoint saving orchestration with dependency-injected runtime hooks."""

from __future__ import annotations

import time
from typing import Any, Callable

import torch

from .io import (
    LONGTRAIN_CHECKPOINT_SCHEMA,
    atomic_torch_save,
    capture_rng_state,
    maybe_create_milestone,
)


def save_checkpoint(
    model,
    optimizer,
    step: int,
    path: str = "checkpoint.pt",
    *,
    dataset: Any = None,
    dataset_state: dict[str, Any] | None = None,
    checkpoint_config: dict[str, Any] | None = None,
    long_train: bool = False,
    prepare_optimizer: Callable[[Any], None] | None = None,
    check_fp8_export: Callable[[Any], None] | None = None,
    capture_fp4_state: Callable[[Any], Any] | None = None,
    capture_runtime_state: Callable[[int, Any, Any], dict[str, Any]] | None = None,
    code_sha256: str | Callable[[], str] | None = None,
    fp8_precision_recovery_state: dict[str, Any] | None = None,
) -> None:
    """Commit a checkpoint at an optimizer-step boundary."""
    if prepare_optimizer is None and long_train:
        from speed.optim import prepare_r17_muon_checkpoint

        prepare_optimizer = prepare_r17_muon_checkpoint
    if prepare_optimizer is not None:
        prepare_optimizer(optimizer)
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    raw = model._orig_mod if hasattr(model, "_orig_mod") else model
    if long_train:
        if check_fp8_export is None:
            from speed.fp8 import require_te_fp8_state_export

            check_fp8_export = lambda m: require_te_fp8_state_export(m, enabled=True)
        check_fp8_export(raw)
        fp4_runtime = capture_fp4_state(raw) if capture_fp4_state is not None else None
        runtime_state = (
            capture_runtime_state(int(step), optimizer, raw)
            if capture_runtime_state is not None
            else None
        )
    else:
        fp4_runtime = None
        runtime_state = None

    payload: dict[str, Any] = {
        "checkpoint_schema": LONGTRAIN_CHECKPOINT_SCHEMA if long_train else 1,
        "step": int(step),
        "model": raw.state_dict(),
        "opt": optimizer.state_dict(),
        "rng": capture_rng_state(),
    }
    if long_train:
        payload["fp4_runtime"] = fp4_runtime
        payload["runtime_state"] = runtime_state
        payload["code_sha256"] = code_sha256() if callable(code_sha256) else code_sha256
        payload["saved_unix_time"] = time.time()
    if dataset_state is not None:
        payload["dataset"] = dataset_state
    elif dataset is not None:
        payload["dataset"] = dataset.state_dict()
    if checkpoint_config is not None:
        payload["config"] = checkpoint_config
    if fp8_precision_recovery_state is not None:
        payload["fp8_precision_recovery"] = fp8_precision_recovery_state

    if long_train:
        atomic_torch_save(payload, path)
        maybe_create_milestone(path, int(step), long_train=True)
    else:
        torch.save(payload, path)
    print(f"💾 Step {step} saved atomically={int(long_train)} -> {path}")
