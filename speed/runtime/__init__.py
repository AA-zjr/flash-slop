"""Training runtime package (bootstrap, validation, compile/graph, long-train, profiling).

IMPORTANT: This package ``__init__.py`` and ``speed/runtime/bootstrap.py`` are
strictly Python-stdlib-only at import time so ``train.py`` can call
``prepare_runtime()`` before importing ``torch`` or any GPU/accelerator package.
"""

from __future__ import annotations

from .bootstrap import (
    FORBIDDEN_RUNTIME_ENV,
    LOCKED_MTP_ENV,
    LOCKED_OPTIMIZER_ENV,
    REPO_ROOT,
    TRAIN_PRESETS,
    acquire_gpu_lock,
    apply_gdn2_runtime_defaults,
    apply_production_defaults,
    bootstrap_package_paths,
    is_long_train,
    prepare_run_controls,
    prepare_runtime,
    resolve_default_structured_data_path,
    resolve_default_tokenizer_path,
    suppress_pynvml_deprecation_warning,
    verify_local_runtime_files,
)
from .config_loader import (
    LoadedCurriculumConfig,
    LoadedRunPlan,
    apply_config_files_to_env,
    load_curriculum_config,
    load_model_plan_config,
    select_stage,
    stage_to_env_overrides,
)
from .logging import is_rank0, is_verbose_logging, log_rank0, log_verbose

RUNTIME_SOURCE_FILES: tuple[str, ...] = (
    "speed/runtime/__init__.py",
    "speed/runtime/act_offload.py",
    "speed/runtime/bootstrap.py",
    "speed/runtime/config_loader.py",
    "speed/runtime/distributed.py",
    "speed/runtime/env.py",
    "speed/runtime/gpu_tier.py",
    "speed/runtime/grad_accum.py",
    "speed/runtime/logging.py",
    "speed/runtime/longtrain.py",
    "speed/runtime/profiling.py",
    "speed/runtime/step_ops.py",
    "speed/runtime/tracking.py",
    "speed/runtime/validation.py",
)

__all__ = [
    "FORBIDDEN_RUNTIME_ENV",
    "LOCKED_MTP_ENV",
    "LOCKED_OPTIMIZER_ENV",
    "LoadedCurriculumConfig",
    "LoadedRunPlan",
    "REPO_ROOT",
    "RUNTIME_SOURCE_FILES",
    "TRAIN_PRESETS",
    "acquire_gpu_lock",
    "apply_config_files_to_env",
    "apply_gdn2_runtime_defaults",
    "apply_production_defaults",
    "bootstrap_package_paths",
    "is_long_train",
    "is_rank0",
    "is_verbose_logging",
    "load_curriculum_config",
    "load_model_plan_config",
    "log_rank0",
    "log_verbose",
    "prepare_run_controls",
    "prepare_runtime",
    "resolve_default_structured_data_path",
    "resolve_default_tokenizer_path",
    "select_stage",
    "stage_to_env_overrides",
    "suppress_pynvml_deprecation_warning",
    "verify_local_runtime_files",
]
