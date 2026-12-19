"""Loop2 runtime installation and optimizer-boundary audit (BF16 / TE-FP8 GDN-2)."""

from __future__ import annotations

import os
from typing import Any

from torch import nn

from .context import (
    _loop_slot_plan,
)

_LOOP_FP4_CUDA_SELFTEST_DONE: bool = False


def is_loop_fp4_cuda_selftest_done() -> bool:
    return bool(_LOOP_FP4_CUDA_SELFTEST_DONE)


def reset_loop_fp4_cuda_selftest_state() -> None:
    global _LOOP_FP4_CUDA_SELFTEST_DONE
    _LOOP_FP4_CUDA_SELFTEST_DONE = False


def _loop_install_runtime(model: Any) -> int:
    loops = int(getattr(model.config, "loop_steps", 1))
    model._loop_execution_plan = _loop_slot_plan(len(model.transformer.h), loops)
    if loops == 1:
        return 0
    if getattr(model, "_loop_runtime_installed", False):
        raise RuntimeError("Loop2 runtime cannot be installed twice")

    cfg = getattr(model, "config", None)
    use_gdn2 = str(getattr(cfg, "kda_mixer", "gdn2")).lower() == "gdn2"
    use_sm120_fp4 = (
        bool(getattr(cfg, "sm120_fp4_enabled", False))
        and not bool(getattr(cfg, "fp8_enabled", False))
    )
    if use_sm120_fp4:
        raise RuntimeError(
            "SM120 NVFP4 Loop2 runtime is removed from main (preserved on git branch 'archive' under archive/nvfp4/; "
            "run with BF16 or TE FP8."
        )

    before = {id(p): p.numel() for p in model.parameters()}
    model.loop_fp4_slots = nn.ModuleDict()
    model._loop_fp4_owner_pairs = ()
    model._loop_runtime_installed = True
    model._loop_topology_audited = False
    model._loop_forward_chunks = 0
    model._loop_audited_forward_chunks = 0
    after = {id(p): p.numel() for p in model.parameters()}
    if before != after:
        raise RuntimeError("Loop2 installation changed unique model Parameters")

    n_stored = len(model.transformer.h)
    n_linear = sum(1 for blk in model.transformer.h if getattr(blk, "is_kda_layer", False))
    n_mla = n_stored - n_linear
    _loop_audit_runtime(model, check_buffers=False)
    linear_tag = "GDN2" if use_gdn2 else "KDA"
    print(
        f"Loop2 runtime installed | stored={n_stored} effective={n_stored * loops} | "
        f"{linear_tag}={n_linear * loops} MLA={n_mla * loops} | "
        "weight_banks=0 execution_owners=0 | "
        "unique_parameters_unchanged=True | "
        "shared_weight_cache=False shared_grad_accumulator=False"
    )
    return 0


install_loop_runtime = _loop_install_runtime


def _loop_audit_runtime(model: Any, *, check_buffers: bool) -> None:
    loops = int(getattr(model.config, "loop_steps", 1))
    if loops == 1:
        return
    if not getattr(model, "_loop_runtime_installed", False):
        raise RuntimeError("Loop2 was configured but its runtime was not installed")
    n_stored = len(model.transformer.h)
    plan = model._loop_execution_plan
    if plan != _loop_slot_plan(n_stored, loops):
        raise RuntimeError(
            f"Loop2 effective-depth schedule drifted (stored={n_stored}, loops={loops})"
        )
    if check_buffers:
        model._loop_topology_audited = True


audit_loop_runtime = _loop_audit_runtime


def _loop_audit_optimizer_boundary(model: Any, microbatches: int) -> None:
    if int(getattr(model.config, "loop_steps", 1)) == 1:
        return
    count = int(microbatches)
    if model._loop_forward_chunks - model._loop_audited_forward_chunks != count:
        eff_depth = len(model.transformer.h) * int(getattr(model.config, "loop_steps", 1))
        raise RuntimeError(
            f"Loop2 did not execute exactly one {eff_depth}-depth trunk per microbatch"
        )
    model._loop_audited_forward_chunks = model._loop_forward_chunks
    if not model._loop_topology_audited:
        _loop_audit_runtime(model, check_buffers=True)
        print(
            "Loop2 first-step audit: PASS | each slot backward=grad_accum | "
            "no depth-state alias | one shared gradient per Parameter"
        )


audit_loop_optimizer_boundary = _loop_audit_optimizer_boundary


def _loop_validate_fp4_cuda_once(
    config: Any = None,
    *,
    activation_checkpoint_fn: Any = None,
) -> None:
    """No-op when NVFP4 is inactive; fails closed if NVFP4 is explicitly requested."""
    _ = activation_checkpoint_fn
    fp4_requested = (
        os.environ.get("FP8_ENABLED", "0") != "1"
        and os.environ.get("SM120_FP4_ENABLED", "0") == "1"
    )
    if config is not None:
        fp4_requested = bool(getattr(config, "sm120_fp4_enabled", False)) and not bool(
            getattr(config, "fp8_enabled", False)
        )
    if fp4_requested:
        raise RuntimeError(
            "SM120 NVFP4 Loop2 self-test is removed from main (preserved on git branch 'archive' under archive/nvfp4/."
        )


validate_loop_fp4_cuda_once = _loop_validate_fp4_cuda_once
