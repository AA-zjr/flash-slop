"""Standalone optimizer package: pinned-host Muon + Lion8bit composite + LR schedule."""

from __future__ import annotations

from .composite import (
    CompositeOptimizer,
    build_optimizer,
    get_lr,
    split_muon_aux_params,
)
from .inventory import (
    PRODUCTION_MUON_TENSORS,
    inventory_sha256,
    validate_inventory,
)
from .muon_offload import (
    R17PinnedHostMuon,
    R22_MUON_GROUP_MAX_MIN_DIM,
    R22_MUON_GROUP_SIZE,
    RAW_CHECKPOINT_SCHEMA,
    muon_group_size_for_shape,
    prefetch_r17_muon_h2d,
    prepare_r17_muon_checkpoint,
    r17_muon_diagnostics,
    verify_r17_optimizer_topology,
)
from .newton_schulz import (
    fused_muon_step_2d,
    get_muon_triton_stats,
    zeropower_via_newtonschulz5,
)

OPTIM_SOURCE_FILES = (
    "speed/optim/__init__.py",
    "speed/optim/composite.py",
    "speed/optim/inventory.py",
    "speed/optim/muon_offload.py",
    "speed/optim/newton_schulz.py",
)

__all__ = [
    "OPTIM_SOURCE_FILES",
    "CompositeOptimizer",
    "PRODUCTION_MUON_TENSORS",
    "R17PinnedHostMuon",
    "R22_MUON_GROUP_MAX_MIN_DIM",
    "R22_MUON_GROUP_SIZE",
    "RAW_CHECKPOINT_SCHEMA",
    "build_optimizer",
    "fused_muon_step_2d",
    "get_lr",
    "get_muon_triton_stats",
    "inventory_sha256",
    "muon_group_size_for_shape",
    "prefetch_r17_muon_h2d",
    "prepare_r17_muon_checkpoint",
    "r17_muon_diagnostics",
    "split_muon_aux_params",
    "validate_inventory",
    "verify_r17_optimizer_topology",
    "zeropower_via_newtonschulz5",
]
