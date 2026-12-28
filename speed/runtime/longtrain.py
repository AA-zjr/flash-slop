"""Long-train lifecycle: signals, code/runtime signatures, checkpointing, data & holdout."""

from __future__ import annotations

import functools
import hashlib
import importlib.metadata as importlib_metadata
import json
import os
import signal
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from speed.checkpoint import (
    CHECKPOINT_SOURCE_FILES,
    LONGTRAIN_BACKEND_STATE_SCHEMA,
    build_checkpoint_config,
    compute_code_sha256,
    load_checkpoint,
    load_checkpoint_file as _torch_load_checkpoint_file,
    load_matching_model_weights,
    load_model_state_for_resume,
    save_checkpoint as _save_checkpoint_impl,
    sha256_file as _sha256_file,
    validate_resume_config,
)
from speed.data import DATA_SOURCE_FILES
from speed.fp8 import FP8_SOURCE_FILES, TE_VERSION
from speed.gdn2 import GDN2_SOURCE_FILES
from speed.gdn2.triton.chunk_gdn2 import FLA_PACKAGE_VERSIONS
from speed.loss import CUT_CE_VERSION, LOSS_SOURCE_FILES
from speed.mla import MLA_SOURCE_FILES
from speed.model import MODEL_SOURCE_FILES
from speed.model.checkpoint import (
    build_architecture_checkpoint_metadata,
    validate_resume_loop_architecture,
)
from speed.mtp import MTP_SOURCE_FILES
from speed.optim import (
    OPTIM_SOURCE_FILES,
    R22_MUON_GROUP_MAX_MIN_DIM,
    R22_MUON_GROUP_SIZE,
    r17_muon_diagnostics,
)
from speed.optimize import OPTIMIZE_SOURCE_FILES
from speed.rmsnorm import RMSNORM_SOURCE_FILES, TE_RMSNORM_BACKEND
from speed.runtime import RUNTIME_SOURCE_FILES
from speed.runtime.bootstrap import REPO_ROOT, is_long_train
from speed.runtime.logging import log_rank0
from speed.runtime.validation import TrainOptions, parse_csv_floats


def _distribution_version(name: str) -> str | None:
    try:
        return importlib_metadata.version(name)
    except importlib_metadata.PackageNotFoundError:
        return None

_LONGTRAIN_STOP_REQUESTED = False
_LONGTRAIN_STOP_SIGNAL: int | None = None


def is_stop_requested() -> bool:
    return bool(_LONGTRAIN_STOP_REQUESTED)


def get_stop_signal() -> int | None:
    return _LONGTRAIN_STOP_SIGNAL


def _longtrain_signal_handler(signum: int, _frame: Any) -> None:
    global _LONGTRAIN_STOP_REQUESTED, _LONGTRAIN_STOP_SIGNAL
    if _LONGTRAIN_STOP_REQUESTED and signum == signal.SIGINT:
        # Second Ctrl-C forces immediate interruption so operators are never stuck mid-step.
        raise KeyboardInterrupt("Second SIGINT received; aborting immediately.")
    _LONGTRAIN_STOP_REQUESTED = True
    _LONGTRAIN_STOP_SIGNAL = int(signum)
    log_rank0(
        f"graceful stop requested by signal {signum}; "
        "will commit clean exit at the next optimizer-step boundary (press Ctrl-C again to abort now)"
    )


def install_longtrain_signal_handlers(*, always: bool = True) -> None:
    if not always and not is_long_train():
        return
    signal.signal(signal.SIGTERM, _longtrain_signal_handler)
    signal.signal(signal.SIGINT, _longtrain_signal_handler)


def capture_longtrain_runtime_state(
    step: int, optimizer: Any, *, use_gdn2: bool = True, use_sm120_fp4: bool = False
) -> dict[str, Any]:
    del use_gdn2, use_sm120_fp4
    muon_diag = r17_muon_diagnostics(optimizer)
    if int(muon_diag.get("steps", -1)) != int(step):
        raise RuntimeError(
            f"checkpoint step/Muon mismatch: step={step} muon={muon_diag.get('steps')}"
        )
    return {
        "step": int(step),
        "muon_steps": int(muon_diag["steps"]),
    }


def restore_longtrain_runtime_step(step: int, state: dict[str, Any] | None = None) -> None:
    step = int(step)
    if state is not None:
        for key in ("step", "muon_steps"):
            if int(state.get(key, step)) != step:
                raise RuntimeError(
                    f"long-train runtime checkpoint mismatch: {key}={state.get(key)} step={step}"
                )


def append_longtrain_metric(record: dict[str, Any]) -> None:
    if not is_long_train():
        return
    from speed.training_metrics import write_metric

    metric_path = os.environ.get("LONG_TRAIN_METRICS_PATH", "").strip()
    if not metric_path:
        metric_path = os.environ["CHECKPOINT_PATH"] + ".metrics.jsonl"
    fsync_interval = int(os.environ.get("LONG_TRAIN_METRICS_FSYNC_INTERVAL", "10"))
    write_metric(metric_path, record, fsync_interval=fsync_interval)


@functools.lru_cache(maxsize=4)
def compute_longtrain_code_sha256(repo_root: Path | None = None) -> str:
    root = Path(repo_root).resolve() if repo_root is not None else REPO_ROOT
    rel_paths = (
        "train.py",
        *MODEL_SOURCE_FILES,
        *RUNTIME_SOURCE_FILES,
        *GDN2_SOURCE_FILES,
        *FP8_SOURCE_FILES,
        *MLA_SOURCE_FILES,
        *RMSNORM_SOURCE_FILES,
        *LOSS_SOURCE_FILES,
        *MTP_SOURCE_FILES,
        *DATA_SOURCE_FILES,
        *OPTIM_SOURCE_FILES,
        *CHECKPOINT_SOURCE_FILES,
        *OPTIMIZE_SOURCE_FILES,
        "speed/sbstruct_worker.py",
        "speed/training_metrics.py",
        "speed/landmark/mla_prefix.py",
        "speed/landmark/reference.py",
        "speed/landmark/training.py",
    )
    return compute_code_sha256(root, rel_paths)


def save_training_checkpoint(
    model: Any,
    optimizer: Any,
    step: int,
    path: str = "checkpoint.pt",
    dataset: Any = None,
    checkpoint_config: dict[str, Any] | None = None,
    *,
    dataset_state: dict[str, Any] | None = None,
    repo_root: Path | None = None,
    fp8_precision_recovery_state: dict[str, Any] | None = None,
) -> None:
    _save_checkpoint_impl(
        model,
        optimizer,
        step,
        path,
        dataset=dataset,
        dataset_state=dataset_state,
        checkpoint_config=checkpoint_config,
        long_train=bool(is_long_train()),
        capture_runtime_state=lambda s, opt, _raw: capture_longtrain_runtime_state(
            s,
            opt,
            use_gdn2=True,
            use_sm120_fp4=False,
        ),
        code_sha256=lambda: compute_longtrain_code_sha256(repo_root),
        fp8_precision_recovery_state=fp8_precision_recovery_state,
    )


def longtrain_runtime_signature(repo_root: Path | None = None) -> dict[str, Any]:
    root = Path(repo_root).resolve() if repo_root is not None else REPO_ROOT
    try:
        import triton as _triton
        triton_ver = str(getattr(_triton, "__version__", "unknown"))
    except Exception:
        triton_ver = "unknown"

    return {
        "python": sys.version,
        "torch": str(torch.__version__),
        "torch_cuda": str(torch.version.cuda),
        "triton": triton_ver,
        "transformer_engine": str(TE_VERSION),
        "fla_core": FLA_PACKAGE_VERSIONS.get("fla-core"),
        "flash_linear_attention": FLA_PACKAGE_VERSIONS.get("flash-linear-attention"),
        "cut_cross_entropy": CUT_CE_VERSION,
        "causal_conv1d": _distribution_version("causal-conv1d"),
        "datasets": _distribution_version("datasets"),
        "pyarrow": _distribution_version("pyarrow"),
        "tokenizers": _distribution_version("tokenizers"),
        "sm120_nvfp4_ext_path": "disabled",
        "sm120_nvfp4_ext_sha256": "disabled",
        "r29_split_conv_ext_path": "disabled",
        "r29_split_conv_ext_sha256": "disabled",
        "r29_fc1_producer_policy": "disabled",
        "landmark_training_sha256": _sha256_file(str(root / "speed" / "landmark" / "training.py")),
        "landmark_mla_prefix_sha256": _sha256_file(str(root / "speed" / "landmark" / "mla_prefix.py")),
        "mla_fused_pipeline_sha256": _sha256_file(str(root / "speed" / "mla" / "fused_pipeline.py")),
        "train_sha256": _sha256_file(str(root / "train.py")),
        "hisa_enabled": os.environ.get("HISA_ENABLED", "1") == "1",
        "hisa_block_top_m": int(os.environ.get("HISA_BLOCK_TOP_M", "32")),
        "hisa_token_top_k": int(os.environ.get("HISA_TOKEN_TOP_K", "0")),
        "landmark_remote_top_m": int(os.environ.get("LANDMARK_REMOTE_TOP_M", "32")),
        "landmark_remote_route_tile": int(os.environ.get("LANDMARK_REMOTE_ROUTE_TILE", "64")),
        "landmark_remote_route_query_chunk": int(os.environ.get("LANDMARK_REMOTE_ROUTE_QUERY_CHUNK", "2048")),
    }


def resume_or_warmstart(
    model: Any, optimizer: Any, config: Any, checkpoint_path: str
) -> tuple[int, dict[str, Any] | None]:
    """Resume full training state from checkpoint, warm-start model weights, or fresh init."""
    long_train = is_long_train()
    start_step = 0
    resume_ckpt = None
    checkpoint_available = os.path.exists(checkpoint_path) or (
        long_train and os.path.exists(checkpoint_path + ".prev")
    )
    if checkpoint_available:
        resume_ckpt = load_checkpoint(
            checkpoint_path, map_location="cpu", long_train=long_train
        )
        validate_resume_loop_architecture(resume_ckpt.get("config"), config)
        saved_cfg = resume_ckpt.get("config") or {}
        if bool(getattr(config, "fp8_enabled", False)) and isinstance(saved_cfg, dict):
            saved_qkv = str(saved_cfg.get("mla_qkv_a_precision", "bf16")).lower()
            cur_qkv = str(getattr(config, "mla_qkv_a_precision", "bf16")).lower()
            saved_sm120 = str(saved_cfg.get("sm120_fp8_gemm", "0")).lower()
            cur_sm120 = os.environ.get("SM120_FP8_GEMM", "0").strip().lower()
            if saved_qkv != cur_qkv or (
                cur_qkv == "fp8" and (saved_sm120 != "0") != (cur_sm120 != "0")
            ):
                raise RuntimeError(
                    "Checkpoint MLA qkv_a_proj padding/precision mismatch before state_dict load: "
                    f"saved=(mla_qkv_a_precision={saved_qkv!r}, sm120_fp8_gemm={saved_sm120!r}) vs "
                    f"current=(mla_qkv_a_precision={cur_qkv!r}, sm120_fp8_gemm={cur_sm120!r}). "
                    "Match MLA_QKV_A_PRECISION and SM120_FP8_GEMM (548 vs 560 vs 576 padded rows) "
                    "or use MODEL_WARMSTART for cross-shape migration."
                )
        schema = int(resume_ckpt.get("checkpoint_schema", 1))
        allow_umolt_adapt = os.environ.get("LONG_TRAIN_ALLOW_UMOLT_ADAPTATION", "0") == "1"
        load_model_state_for_resume(
            model,
            resume_ckpt["model"],
            require_backend_state=(long_train and schema >= LONGTRAIN_BACKEND_STATE_SCHEMA),
            forbid_fused_mlp_migration=True,
            allow_umolt_adaptation=allow_umolt_adapt,
        )
        optimizer.load_state_dict(
            resume_ckpt["opt"],
            allow_umolt_adaptation=allow_umolt_adapt,
        )
        start_step = int(resume_ckpt["step"])
        if long_train and schema >= LONGTRAIN_BACKEND_STATE_SCHEMA:
            restore_longtrain_runtime_step(start_step, resume_ckpt.get("runtime_state"))
        elif long_train:
            restore_longtrain_runtime_step(start_step, None)
        log_rank0(f"🔄 Resumed from {checkpoint_path} at step {start_step} schema={schema}")
        append_longtrain_metric({
            "event": "resume",
            "step": int(start_step),
            "schema": int(schema),
            "checkpoint": os.path.abspath(checkpoint_path),
        })
    else:
        model_warmstart = os.environ.get("MODEL_WARMSTART", "").strip()
        if model_warmstart:
            if not os.path.exists(model_warmstart):
                raise FileNotFoundError(
                    f"MODEL_WARMSTART was set, but file does not exist: {model_warmstart}"
                )
            ckpt = _torch_load_checkpoint_file(model_warmstart, map_location="cpu")
            state = ckpt.get("model", ckpt)
            missing, unexpected, skipped = load_matching_model_weights(model, state)
            log_rank0(
                f"🌱 Model-only warm-started matching weights from {model_warmstart}; "
                "optimizer state was intentionally reset."
            )
            log_rank0(f"   Loaded keys: {len(state) - len(skipped)} | Skipped keys: {len(skipped)}")
            if missing:
                log_rank0(f"   Missing keys during model warm-start: {missing[:20]}{' ...' if len(missing) > 20 else ''}")
            if unexpected:
                log_rank0(f"   Unexpected keys during model warm-start: {unexpected[:20]}{' ...' if len(unexpected) > 20 else ''}")
        else:
            log_rank0("🌱 Fresh init for fixed full-MLA Muon curriculum recipe.")
    return start_step, resume_ckpt


@dataclass
class DataSourcesSpec:
    raw_mode: bool
    sources: list[str]
    raw_source_weights: list[float] | None
    structured_data_path: str
    validation_path: str
    validation_info: dict[str, Any] | None
    validation_groups: int
    validation_seed: int
    curriculum_source_sampling: str
    curriculum_boundary_fracs: tuple[float, ...]
    curriculum_phase_weights: list[list[float]]
    curriculum_fim_ratios: list[list[float]]
    curriculum_transition_frac: float = 0.05
    curriculum_structural_margin_frac: float = 0.02


def resolve_data_and_holdout(config: Any, opts: TrainOptions) -> DataSourcesSpec:
    """Resolve SBSTRUCT1 vs raw multi-source datasets, holdout split, and FIM ratios."""
    raw_data_env = os.environ.get("RAW_DATA_SOURCES", "0").strip()
    raw_mode = raw_data_env not in ("0", "false", "False")
    from .bootstrap import REPO_ROOT, resolve_default_structured_data_path

    structured_data_path = str(
        Path(resolve_default_structured_data_path(REPO_ROOT)).expanduser().resolve()
    )
    raw_source_weights: list[float] | None = None
    if raw_mode:
        raise RuntimeError(
            "RAW_DATA_SOURCES=1 (LegacyMultiSourceDataset) is archived under "
            "archive/data_legacy/raw.py; use SBSTRUCT1 structured data."
        )
    if not os.path.isdir(structured_data_path):
        raise RuntimeError(f"STRUCTURED_DATA_PATH does not exist: {structured_data_path}")
    sources = [structured_data_path]
    log_rank0(f"Training data: SBSTRUCT1={structured_data_path}")

    validation_path = os.environ.get("LONG_TRAIN_VALIDATION_PATH", "").strip()
    if validation_path and raw_mode:
        log_rank0("⚠️ RAW_DATA_SOURCES mode: structured web-holdout validation unavailable; ignoring LONG_TRAIN_VALIDATION_PATH")
        validation_path = ""
    validation_info = None
    validation_groups = int(os.environ.get("LONG_TRAIN_VALIDATION_GROUPS", "4"))
    validation_seed = int(os.environ.get("LONG_TRAIN_VALIDATION_SEED", "1234"))
    if validation_path:
        if not is_long_train() or validation_groups <= 0:
            raise RuntimeError("holdout validation requires LONG_TRAIN=1 and positive validation groups")
        if os.environ.get("MODEL_WARMSTART", "").strip():
            raise RuntimeError("holdout validation requires fresh initialization, not a model warm-start")
        from speed.data import dataset_manifest as _dataset_manifest_signature
        from speed.training_metrics import paired_web_holdout

        validation_path = str(Path(validation_path).expanduser().resolve())
        validation_info = paired_web_holdout(structured_data_path, validation_path)
        if validation_info["validation_base_tokens"] < validation_groups * opts.logical_geometry.total_real_tokens:
            raise RuntimeError("holdout has fewer base tokens than the requested full logical groups")
        validation_info["dataset_manifest"] = _dataset_manifest_signature(validation_path)
        validation_info["logical_groups"] = validation_groups
        validation_info["data_seed"] = validation_seed
        log_rank0(
            f"Fixed web-only holdout: split={validation_info['split_id'][:12]} "
            f"groups={validation_groups} tokens~={validation_groups * opts.logical_geometry.total_real_tokens:,} "
            f"path={validation_path}"
        )

    curriculum_source_sampling = str(
        getattr(config, "curriculum_source_sampling", "weighted")
    ).strip().lower()
    raw_boundaries = str(getattr(config, "curriculum_boundary_fracs", "0.75")).strip()
    curriculum_boundary_fracs = tuple(
        float(x.strip()) for x in raw_boundaries.split(",") if x.strip()
    )
    curriculum_transition_frac = float(getattr(config, "curriculum_transition_frac", 0.05))
    curriculum_structural_margin_frac = float(getattr(config, "curriculum_structural_margin_frac", 0.02))
    n_phases = len(curriculum_boundary_fracs) + 1
    weight_attrs = (
        ("curriculum_phase0_weights", "CURRICULUM_PHASE0_WEIGHTS"),
        ("curriculum_phase1_weights", "CURRICULUM_PHASE1_WEIGHTS"),
        ("curriculum_phase2_weights", "CURRICULUM_PHASE2_WEIGHTS"),
        ("curriculum_phase3_weights", "CURRICULUM_PHASE3_WEIGHTS"),
    )
    fim_attrs = (
        ("curriculum_phase0_fim", "CURRICULUM_PHASE0_FIM"),
        ("curriculum_phase1_fim", "CURRICULUM_PHASE1_FIM"),
        ("curriculum_phase2_fim", "CURRICULUM_PHASE2_FIM"),
        ("curriculum_phase3_fim", "CURRICULUM_PHASE3_FIM"),
    )
    if n_phases > len(weight_attrs):
        raise RuntimeError(
            f"CURRICULUM_BOUNDARY_FRACS defines {n_phases} phases, max supported is {len(weight_attrs)}"
        )
    curriculum_phase_weights = [
        parse_csv_floats(getattr(config, attr), 3, env_name)
        for attr, env_name in weight_attrs[:n_phases]
    ]
    curriculum_fim_ratios = [
        parse_csv_floats(getattr(config, attr), 3, env_name)
        for attr, env_name in fim_attrs[:n_phases]
    ]
    if raw_mode:
        curriculum_fim_ratios = [[c, w, m, m, 0.0, 0.0] for c, w, m in curriculum_fim_ratios]

    return DataSourcesSpec(
        raw_mode=raw_mode,
        sources=sources,
        raw_source_weights=raw_source_weights,
        structured_data_path=structured_data_path,
        validation_path=validation_path,
        validation_info=validation_info,
        validation_groups=validation_groups,
        validation_seed=validation_seed,
        curriculum_source_sampling=curriculum_source_sampling,
        curriculum_boundary_fracs=curriculum_boundary_fracs,
        curriculum_phase_weights=curriculum_phase_weights,
        curriculum_fim_ratios=curriculum_fim_ratios,
        curriculum_transition_frac=curriculum_transition_frac,
        curriculum_structural_margin_frac=curriculum_structural_margin_frac,
    )


def build_full_checkpoint_config(
    config: Any,
    opts: TrainOptions,
    tok_info: Any,
    data_spec: DataSourcesSpec,
    *,
    repo_root: Path | None = None,
) -> tuple[dict[str, Any], int, str | None]:
    """Assemble full checkpoint metadata dictionary, data seed, and raw data manifest hash."""
    from speed.data import StructuredOnlinePacker

    checkpoint_config = build_checkpoint_config(
        config,
        str(tok_info.path),
        data_spec.sources,
        loop_metadata=build_architecture_checkpoint_metadata(config),
        rmsnorm_backend=TE_RMSNORM_BACKEND,
    )
    if data_spec.raw_mode:
        checkpoint_config["structured_data"] = {
            "schema": "RAW_MULTISOURCE_V1",
            "fim_policy": "online_training",
            "source_mix": "rebuild250b_quotas_code20_web45_math25_acad7_wiki3",
            "tokenizer_sha256": tok_info.sha256,
            "special_token_ids": {k: int(v) for k, v in tok_info.special_ids.items()},
        }
    else:
        checkpoint_config["structured_data"] = {
            "schema": "SBSTRUCT1",
            "fim_policy": "online_training",
            "source_mix": (
                "curriculum_weighted_token_quota"
                if data_spec.curriculum_source_sampling == "weighted"
                else "fixed_dataset_code39_nl37_math25"
            ),
            "curriculum_source_sampling": data_spec.curriculum_source_sampling,
            "curriculum_boundary_fracs": list(data_spec.curriculum_boundary_fracs),
            "curriculum_transition_frac": float(data_spec.curriculum_transition_frac),
            "curriculum_phase_weights": [list(row) for row in data_spec.curriculum_phase_weights],
            "tokenizer_sha256": tok_info.sha256,
            "special_token_ids": {k: int(v) for k, v in tok_info.special_ids.items()},
        }
    checkpoint_config["training"] = {
        "micro_batch_size": int(opts.micro_batch_size),
        "gradient_accumulation_steps": int(opts.gradient_accumulation_steps),
        "max_steps": int(opts.max_steps),
        "learning_rate": float(opts.learning_rate),
        "min_lr": float(opts.min_lr),
        "warmup_steps": int(opts.warmup_steps),
        "lr_schedule": str(opts.lr_schedule),
        "lr_decay_frac": float(opts.lr_decay_frac),
        "lr_decay_steps": int(opts.lr_decay_steps),
        "lr_decay_shape": str(opts.lr_decay_shape),
        "grad_clip_norm": float(opts.grad_clip_norm),
        "muon_lr": float(config.muon_lr),
        "muon_momentum": float(config.muon_momentum),
        "muon_ns_steps": int(config.muon_ns_steps),
        "muon_nesterov": bool(config.muon_nesterov),
        "muon_weight_decay": float(config.muon_weight_decay),
        "muon_aux_weight_decay": float(config.muon_aux_weight_decay),
        "lion_beta1": float(getattr(config, "lion_beta1", 0.9)),
        "lion_beta2": float(getattr(config, "lion_beta2", 0.99)),
        "bnb_min_8bit_size": int(config.bnb_min_8bit_size),
        "r22_muon_group_size": int(R22_MUON_GROUP_SIZE),
        "r22_muon_group_max_min_dim": int(R22_MUON_GROUP_MAX_MIN_DIM),
        "kda_mixer": str(getattr(config, "kda_mixer", "gdn2")),
        "fp8_enabled": bool(config.fp8_enabled),
        "long_train_exact_data": True,
        "data_pipeline": StructuredOnlinePacker.PIPELINE_ID,
    }
    if int(getattr(opts, "world_size", 1)) > 1:
        checkpoint_config["training"]["world_size"] = int(opts.world_size)
        checkpoint_config["training"]["global_gradient_accumulation_steps"] = int(
            opts.global_gradient_accumulation_steps
        )
    if int(getattr(opts, "lr_rewarmup_steps", 0)) > 0:
        checkpoint_config["training"]["lr_rewarmup_start_step"] = int(opts.lr_rewarmup_start_step)
        checkpoint_config["training"]["lr_rewarmup_steps"] = int(opts.lr_rewarmup_steps)
    data_pipeline_seed = int(os.environ.get("LONG_TRAIN_DATA_SEED", os.environ.get("SEED", "42")))
    checkpoint_config["training"]["data_pipeline_seed"] = int(data_pipeline_seed)
    checkpoint_config["tokenizer_runtime"] = dict(tok_info.runtime_signature)
    run_data_manifest_sha256: str | None = None
    if is_long_train():
        from speed.data import dataset_manifest as _dataset_manifest_signature

        checkpoint_config["data_manifest"] = [_dataset_manifest_signature(p) for p in data_spec.sources]
        if data_spec.raw_mode:
            run_data_manifest_sha256 = hashlib.sha256(
                json.dumps(checkpoint_config["data_manifest"], sort_keys=True).encode("utf-8")
            ).hexdigest()
        checkpoint_config["runtime_signature"] = longtrain_runtime_signature(repo_root)
        if data_spec.validation_info is not None:
            checkpoint_config["holdout_validation"] = data_spec.validation_info
    return checkpoint_config, data_pipeline_seed, run_data_manifest_sha256


def validate_resume_if_needed(
    resume_ckpt: dict[str, Any] | None,
    checkpoint_config: dict[str, Any],
    *,
    repo_root: Path | None = None,
    start_step: int | None = None,
    opts: TrainOptions | None = None,
    data_spec: DataSourcesSpec | None = None,
) -> None:
    if resume_ckpt is not None and is_long_train():
        root = Path(repo_root).resolve() if repo_root is not None else REPO_ROOT
        saved_cfg = resume_ckpt.get("config")
        validate_resume_config(
            saved_cfg,
            checkpoint_config,
            long_train=True,
            code_sha256=lambda: compute_longtrain_code_sha256(root),
            repo_root=root,
        )
        # Fail closed if a resumed structural (U-MoLT) or context-extension switch lands
        # inside or adjacent to a curriculum data-mix transition ramp window.
        if isinstance(saved_cfg, dict) and opts is not None and data_spec is not None:
            ctx_changed = (
                int(saved_cfg.get("block_size", -1)) != int(checkpoint_config.get("block_size", -1))
                or int(saved_cfg.get("logical_context_size", -1))
                != int(checkpoint_config.get("logical_context_size", -1))
            )
            umolt_changed = (
                bool(saved_cfg.get("umolt_enabled", False))
                != bool(checkpoint_config.get("umolt_enabled", False))
                or int(saved_cfg.get("umolt_num_loops", 1))
                != int(checkpoint_config.get("umolt_num_loops", 1))
            )
            if ctx_changed or umolt_changed:
                from speed.data.curriculum import validate_structural_data_switch_separation

                reasons = []
                if umolt_changed:
                    reasons.append("umolt_architecture_switch")
                if ctx_changed:
                    reasons.append("context_extension")
                sw_step = int(resume_ckpt.get("step", 0)) if start_step is None else int(start_step)
                span = int(opts.lr_rewarmup_steps) if int(opts.lr_rewarmup_start_step) == sw_step else 0
                validate_structural_data_switch_separation(
                    switch_step=sw_step,
                    curriculum_total_steps=int(opts.curriculum_total_steps),
                    boundary_fracs=data_spec.curriculum_boundary_fracs,
                    transition_frac=float(data_spec.curriculum_transition_frac),
                    switch_span_steps=span,
                    margin_frac=float(data_spec.curriculum_structural_margin_frac),
                    reason="+".join(reasons),
                )


def log_longtrain_run_start(
    start_step: int,
    config: Any,
    opts: TrainOptions,
    data_spec: DataSourcesSpec,
    *,
    tokenizer_sha256: str,
    data_pipeline_seed: int,
    dataset: Any,
    run_data_manifest_sha256: str | None,
    previous_data_counters: Any,
    repo_root: Path | None = None,
) -> None:
    if not is_long_train():
        return
    logical_geometry = opts.logical_geometry
    append_longtrain_metric({
        "event": "run_start",
        "step": int(start_step),
        "config": {
            "code_sha256": compute_longtrain_code_sha256(repo_root),
            "dataset_manifest_sha256": (
                run_data_manifest_sha256 if data_spec.raw_mode else dataset.index.manifest_sha256
            ),
            "tokenizer_sha256": tokenizer_sha256,
            "model_seed": int(os.environ["SEED"]),
            "data_seed": int(data_pipeline_seed),
            "max_steps": int(opts.max_steps),
            "warmup_steps": int(opts.warmup_steps),
            "learning_rate": float(opts.learning_rate),
            "min_lr": float(opts.min_lr),
            "muon_lr": float(config.muon_lr),
            "mtp_loss_weight": float(config.mtp_loss_weight),
            "micro_batch_size": int(opts.micro_batch_size),
            "grad_accum_steps": int(opts.gradient_accumulation_steps),
            "raw_tokens_per_step": int(opts.tokens_per_step),
            "physical_model_positions": int(logical_geometry.chunk_model_positions),
            "physical_real_tokens": int(logical_geometry.chunk_real_tokens),
            "logical_model_positions": int(logical_geometry.total_model_positions),
            "logical_real_tokens": int(logical_geometry.total_real_tokens),
            "logical_chunks": int(logical_geometry.chunks),
            "curriculum_source_sampling": data_spec.curriculum_source_sampling,
            "curriculum_boundary_fracs": list(data_spec.curriculum_boundary_fracs),
            "curriculum_transition_frac": float(data_spec.curriculum_transition_frac),
            "curriculum_phase_weights": [list(row) for row in data_spec.curriculum_phase_weights],
            "curriculum_fim_ratios": [list(row) for row in data_spec.curriculum_fim_ratios],
            "hisa_enabled": bool(config.hisa_enabled),
            "hisa_block_top_m": int(config.hisa_block_top_m),
            "hisa_token_top_k": int(config.hisa_token_top_k),
            "kda_mixer": str(getattr(config, "kda_mixer", "gdn2")),
            "step_timing": os.environ.get("STEP_TIMING", "0") == "1",
            "model_warmstart": os.environ.get("MODEL_WARMSTART", "").strip() or None,
            "holdout_validation": data_spec.validation_info,
        },
        "data_counters": previous_data_counters,
    })


def run_holdout_validation(
    model: Any,
    config: Any,
    opts: TrainOptions,
    data_spec: DataSourcesSpec,
    *,
    tokenizer: Any,
    tokenizer_sha256: str,
    step: int,
    loss_fn: Any,
) -> dict[str, Any] | None:
    """Verify holdout split integrity and run final logical-context holdout evaluation."""
    if data_spec.validation_info is None:
        return None
    from speed.data import evaluate_holdout as evaluate_logical_holdout
    from speed.training_metrics import paired_web_holdout

    if paired_web_holdout(data_spec.structured_data_path, data_spec.validation_path) != {
        key: data_spec.validation_info[key]
        for key in ("split_id", "validation_trainpack_sha256", "validation_base_tokens", "validation_records")
    }:
        raise RuntimeError("holdout split changed during training")

    result = evaluate_logical_holdout(
        model,
        config,
        tokenizer,
        data_spec.validation_path,
        tokenizer_sha256,
        logical_geometry=opts.logical_geometry,
        groups=data_spec.validation_groups,
        seed=data_spec.validation_seed,
        max_steps=opts.max_steps,
        curriculum_fim_ratios=data_spec.curriculum_fim_ratios,
        curriculum_boundary_fracs=data_spec.curriculum_boundary_fracs,
        curriculum_phase_weights=data_spec.curriculum_phase_weights,
        curriculum_transition_frac=data_spec.curriculum_transition_frac,
        loss_fn=loss_fn,
    )
    append_longtrain_metric({
        "event": "validation",
        "step": int(step),
        **result,
        "split_id": data_spec.validation_info["split_id"],
        "validation_trainpack_sha256": data_spec.validation_info["validation_trainpack_sha256"],
    })
    log_rank0(
        f"Holdout step {step} | val_main_loss={result['val_main_loss']:.6f} | "
        f"valid_tokens={result['valid_loss_tokens']:,} | "
        f"logical_groups={data_spec.validation_groups}"
    )
    return result


def load_external_val_if_configured(
    config: Any,
    opts: TrainOptions,
    *,
    tokenizer_sha256: str,
) -> Any | None:
    """Fail-closed load and verify the static EXTVAL1 pack once at training startup."""
    if not opts.external_val_dir:
        return None
    from speed.data.external_val import load_external_val_pack

    suite = load_external_val_pack(
        opts.external_val_dir,
        expected_tokenizer_sha256=tokenizer_sha256,
        expected_chunk_real_tokens=int(opts.logical_geometry.chunk_real_tokens),
        expected_chunks_per_group=int(opts.logical_geometry.chunks),
        verify_sha256=True,
    )
    axis_desc = ", ".join(
        f"{name}({pack.num_groups}g)" for name, pack in suite.axes.items()
    )
    log_rank0(
        f"📊 External EXTVAL1 suite verified: dir={suite.root} | "
        f"axes=[{axis_desc}] | eval_interval={opts.eval_interval} | "
        f"max_groups={opts.eval_max_groups or 'all'}"
    )
    return suite


def run_external_validation(
    model: Any,
    config: Any,
    opts: TrainOptions,
    suite: Any | None,
    *,
    step: int,
    loss_fn: Any,
) -> dict[str, Any] | None:
    """Run multi-axis external validation, log console & JSONL summary, return result dict."""
    if suite is None:
        return None
    from speed.data.external_val import evaluate_external_val

    result = evaluate_external_val(
        model,
        config,
        suite,
        logical_geometry=opts.logical_geometry,
        loss_fn=loss_fn,
        device=opts.device,
        max_groups_per_axis=int(opts.eval_max_groups),
    )
    append_longtrain_metric({
        "event": "external_validation",
        "step": int(step),
        **result,
    })
    axis_parts: list[str] = []
    for axis_name, entry in result.get("axes", {}).items():
        bpb_s = f"{entry['bpb']:.4f}" if entry.get("bpb") is not None else "n/a"
        extra = ""
        if axis_name == "longctx" and entry.get("gain_c0_to_last") is not None:
            extra = f",c0->last={entry['gain_c0_to_last']:+.4f}"
        axis_parts.append(f"{axis_name}={entry['loss']:.4f}(bpb={bpb_s}{extra})")
    macro_bpb_s = f"{result['val_macro_bpb']:.4f}" if result.get("val_macro_bpb") is not None else "n/a"
    log_rank0(
        f"🧪 ExternalVal step {step} ({result['elapsed_seconds']:.1f}s) | "
        f"macro_loss={result['val_macro_loss']:.4f} macro_bpb={macro_bpb_s} | "
        + " | ".join(axis_parts)
    )
    return result
