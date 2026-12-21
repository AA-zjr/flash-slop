"""Standalone checkpoint saving, atomic resume, RNG, and weight-migration package."""

from __future__ import annotations

from .compat import build_checkpoint_config, validate_resume_config
from .io import (
    LONGTRAIN_BACKEND_STATE_SCHEMA,
    LONGTRAIN_CHECKPOINT_SCHEMA,
    capture_rng_state,
    compute_code_sha256,
    load_checkpoint,
    load_checkpoint_file,
    restore_rng_state,
    sha256_file,
    validate_checkpoint_payload,
)
from .save import save_checkpoint
from .weights import (
    adapt_loop1_state_dict_to_umolt,
    load_matching_model_weights,
    load_model_state_for_resume,
    migrate_legacy_mlp_state_for_fusion,
    was_fused_mlp_state_migrated,
)

CHECKPOINT_SOURCE_FILES = (
    "speed/checkpoint/__init__.py",
    "speed/checkpoint/compat.py",
    "speed/checkpoint/io.py",
    "speed/checkpoint/save.py",
    "speed/checkpoint/weights.py",
)

__all__ = [
    "CHECKPOINT_SOURCE_FILES",
    "LONGTRAIN_BACKEND_STATE_SCHEMA",
    "LONGTRAIN_CHECKPOINT_SCHEMA",
    "adapt_loop1_state_dict_to_umolt",
    "build_checkpoint_config",
    "capture_rng_state",
    "compute_code_sha256",
    "load_checkpoint",
    "load_checkpoint_file",
    "load_matching_model_weights",
    "load_model_state_for_resume",
    "migrate_legacy_mlp_state_for_fusion",
    "restore_rng_state",
    "save_checkpoint",
    "sha256_file",
    "validate_checkpoint_payload",
    "validate_resume_config",
    "was_fused_mlp_state_migrated",
]
