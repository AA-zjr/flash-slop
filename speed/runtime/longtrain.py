"""Long-train lifecycle: signals, code/runtime signatures, checkpointing, data & holdout."""

from __future__ import annotations

import functools
import hashlib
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
from speed.data import (
    DATA_SOURCE_FILES,
    LegacyMultiSourceDataset,
    StructuredOnlinePacker,
    dataset_manifest as _dataset_manifest_signature,
    evaluate_holdout as evaluate_logical_holdout,
)
from speed.fp8 import FP8_SOURCE_FILES, TE_VERSION
from speed.gdn2 import GDN2_SOURCE_FILES
from speed.kda import (
    FLA_PACKAGE_VERSIONS,
    KDA_SOURCE_FILES,
    _BWD_BT,
    _BWD_WARPS,
    _KDA_LOGICAL_A_MEMO,
    _KDA_LOGICAL_FUSED_CONV,
    _R26_KDA_MEMO_RECOMPUTE_LAYERS,
    _R27_KDA_TRI,
    _R27_PACK_KDA_TRI_MEMO,
    _R29_SPLIT_CONV_BWD,
    _R29_SPLIT_CONV_EXT,
    _TRACKER,
    _distribution_version,
    reset_exact_kda_tracker,
)
from speed.loop2 import (
    LOOP2_SOURCE_FILES,
    _loop_validate_resume_architecture,
    loop_checkpoint_metadata,
)
from speed.loss import CUT_CE_VERSION, LOSS_SOURCE_FILES
from speed.mla import MLA_SOURCE_FILES
from speed.model import MODEL_SOURCE_FILES
from speed.mtp import MTP_SOURCE_FILES
from speed.nvfp4 import (
    NVFP4_SOURCE_FILES,
    _R22_FP4_WEIGHT_PREFETCH,
    _R22_FP4_WGRAD_GEMM_ACCUM,
    _R26_EPHEMERAL_MLP_FC2_INPUT,
    _R26_EPHEMERAL_MLP_Q_LN,
    _R26_RECOMPUTE_KDA_O_INPUT,
    _R28_KDA_O_WGRAD_ONLY,
    _R28_MLA_MLP_OUTER_CHECKPOINT,
    _R29_FUSED_FC1_SILU_FP4,
    _WGRAD_LANES,
    _model_uses_gdn2,
    _model_uses_sm120_fp4,
    get_mlp_audit_step,
    get_nvfp4_ext_path,
    is_sm120_fp4_env_enabled,
    reset_nvfp4_audit_state,
    stage_sm120_fp4_training_state,
)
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
from speed.runtime.r20_audit import reset_r20_runtime_audit
from speed.runtime.validation import TrainOptions, parse_csv_floats

_LONGTRAIN_STOP_REQUESTED = False
_LONGTRAIN_STOP_SIGNAL: int | None = None


def is_stop_requested() -> bool:
    return bool(_LONGTRAIN_STOP_REQUESTED)


def get_stop_signal() -> int | None:
    return _LONGTRAIN_STOP_SIGNAL


def _longtrain_signal_handler(signum: int, _frame: Any) -> None:
    global _LONGTRAIN_STOP_REQUESTED, _LONGTRAIN_STOP_SIGNAL
    _LONGTRAIN_STOP_REQUESTED = True
    _LONGTRAIN_STOP_SIGNAL = int(signum)
    print(
        f"long-train graceful stop requested by signal {signum}; "
        "checkpoint will be committed at the next optimizer-step boundary"
    )


def install_longtrain_signal_handlers() -> None:
    if not is_long_train():
        return
    signal.signal(signal.SIGTERM, _longtrain_signal_handler)
    signal.signal(signal.SIGINT, _longtrain_signal_handler)


def capture_longtrain_runtime_state(
    step: int, optimizer: Any, *, use_gdn2: bool = False, use_sm120_fp4: bool = True
) -> dict[str, Any]:
    if _TRACKER.live:
        raise RuntimeError("cannot checkpoint with live exact-KDA memos")
    if not use_gdn2 and use_sm120_fp4 and int(_TRACKER.optimizer_step) != int(step):
        raise RuntimeError(
            f"checkpoint step/tracker mismatch: step={step} tracker={_TRACKER.optimizer_step}"
        )
    muon_diag = r17_muon_diagnostics(optimizer)
    if int(muon_diag.get("steps", -1)) != int(step):
        raise RuntimeError(
            f"checkpoint step/Muon mismatch: step={step} muon={muon_diag.get('steps')}"
        )
    state: dict[str, Any] = {
        "step": int(step),
        "mlp_audit_step": get_mlp_audit_step(),
        "muon_steps": int(muon_diag["steps"]),
    }
    if not use_gdn2 and use_sm120_fp4:
        state["exact_kda_optimizer_step"] = int(_TRACKER.optimizer_step)
    return state


def restore_longtrain_runtime_step(step: int, state: dict[str, Any] | None = None) -> None:
    step = int(step)
    reset_exact_kda_tracker(step)
    reset_nvfp4_audit_state(step)
    reset_r20_runtime_audit(step)
    if state is not None:
        for key in ("step", "exact_kda_optimizer_step", "mlp_audit_step", "muon_steps"):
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
        *NVFP4_SOURCE_FILES,
        *KDA_SOURCE_FILES,
        *GDN2_SOURCE_FILES,
        *FP8_SOURCE_FILES,
        *MLA_SOURCE_FILES,
        *RMSNORM_SOURCE_FILES,
        *LOOP2_SOURCE_FILES,
        *LOSS_SOURCE_FILES,
        *MTP_SOURCE_FILES,
        *DATA_SOURCE_FILES,
        *OPTIM_SOURCE_FILES,
        *CHECKPOINT_SOURCE_FILES,
        *OPTIMIZE_SOURCE_FILES,
        "speed/sbstruct_worker.py",
        "speed/training_metrics.py",
        "speed/landmark/api.py",
        "speed/landmark/training.py",
        "speed/landmark/triton_exact.py",
        "speed/landmark/triton_hisa.py",
        "speed/landmark/hisa_training.py",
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
    repo_root: Path | None = None,
) -> None:
    _save_checkpoint_impl(
        model,
        optimizer,
        step,
        path,
        dataset=dataset,
        checkpoint_config=checkpoint_config,
        long_train=bool(is_long_train()),
        capture_runtime_state=lambda s, opt, raw: capture_longtrain_runtime_state(
            s,
            opt,
            use_gdn2=_model_uses_gdn2(raw),
            use_sm120_fp4=_model_uses_sm120_fp4(raw),
        ),
        code_sha256=lambda: compute_longtrain_code_sha256(repo_root),
    )


def longtrain_runtime_signature(repo_root: Path | None = None) -> dict[str, Any]:
    root = Path(repo_root).resolve() if repo_root is not None else REPO_ROOT
    try:
        import triton as _triton
        triton_ver = str(getattr(_triton, "__version__", "unknown"))
    except Exception:
        triton_ver = "unknown"

    ext_path = get_nvfp4_ext_path()
    ext_hash = (
        _sha256_file(ext_path)
        if ext_path and os.path.isfile(ext_path)
        else ("disabled" if not is_sm120_fp4_env_enabled() else "unavailable")
    )
    split_ext_path = (
        str(getattr(_R29_SPLIT_CONV_EXT, "__file__", ""))
        if _R29_SPLIT_CONV_EXT is not None
        else ""
    )
    split_ext_hash = (
        _sha256_file(split_ext_path)
        if split_ext_path and os.path.isfile(split_ext_path)
        else "disabled" if not _R29_SPLIT_CONV_BWD else "unavailable"
    )
    return {
        "python": sys.version,
        "torch": str(torch.__version__),
        "torch_cuda": str(torch.version.cuda),
        "triton": triton_ver,
        "transformer_engine": str(TE_VERSION),
        "fla_core": FLA_PACKAGE_VERSIONS.get("fla-core"),
        "flash_linear_attention": FLA_PACKAGE_VERSIONS.get("flash-linear-attention"),
        "tilelang": FLA_PACKAGE_VERSIONS.get("tilelang"),
        "cut_cross_entropy": CUT_CE_VERSION,
        "causal_conv1d": _distribution_version("causal-conv1d"),
        "datasets": _distribution_version("datasets"),
        "pyarrow": _distribution_version("pyarrow"),
        "tokenizers": _distribution_version("tokenizers"),
        "sm120_nvfp4_ext_path": os.path.realpath(ext_path) if ext_path else ("disabled" if not is_sm120_fp4_env_enabled() else "unavailable"),
        "sm120_nvfp4_ext_sha256": ext_hash,
        "r29_split_conv_ext_path": os.path.realpath(split_ext_path) if split_ext_path else ("disabled" if not _R29_SPLIT_CONV_BWD else "unavailable"),
        "r29_split_conv_ext_sha256": split_ext_hash,
        "r29_fc1_producer_policy": (
            "r29-triton-dot-scaled-bm128-bn128-bk256-bf16-boundary-silu-row-nvfp4-v1"
            if _R29_FUSED_FC1_SILU_FP4
            else "disabled"
        ),
        "landmark_training_sha256": _sha256_file(str(root / "speed" / "landmark" / "training.py")),
        "landmark_triton_exact_sha256": _sha256_file(str(root / "speed" / "landmark" / "triton_exact.py")),
        "landmark_triton_hisa_sha256": _sha256_file(str(root / "speed" / "landmark" / "triton_hisa.py")),
        "landmark_hisa_training_sha256": _sha256_file(str(root / "speed" / "landmark" / "hisa_training.py")),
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
        _loop_validate_resume_architecture(resume_ckpt.get("config"), config)
        schema = int(resume_ckpt.get("checkpoint_schema", 1))
        load_model_state_for_resume(
            model,
            resume_ckpt["model"],
            require_backend_state=(long_train and schema >= LONGTRAIN_BACKEND_STATE_SCHEMA),
            forbid_fused_mlp_migration=True,
        )
        optimizer.load_state_dict(resume_ckpt["opt"])
        start_step = int(resume_ckpt["step"])
        if long_train and schema >= LONGTRAIN_BACKEND_STATE_SCHEMA:
            stage_sm120_fp4_training_state(model, resume_ckpt["fp4_runtime"])
            restore_longtrain_runtime_step(start_step, resume_ckpt.get("runtime_state"))
        elif long_train:
            restore_longtrain_runtime_step(start_step, None)
            print(
                "⚠️ Legacy long-train resume: FP4 delayed-amax/SR state starts fresh; "
                "this migration is not bit-exact."
            )
        print(f"🔄 Resumed from {checkpoint_path} at step {start_step} schema={schema}")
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
            print(
                f"🌱 Model-only warm-started matching weights from {model_warmstart}; "
                "optimizer state was intentionally reset."
            )
            print(f"   Loaded keys: {len(state) - len(skipped)} | Skipped keys: {len(skipped)}")
            if missing:
                print(f"   Missing keys during model warm-start: {missing[:20]}{' ...' if len(missing) > 20 else ''}")
            if unexpected:
                print(f"   Unexpected keys during model warm-start: {unexpected[:20]}{' ...' if len(unexpected) > 20 else ''}")
        else:
            print("🌱 Fresh init for fixed full-MLA Muon curriculum recipe.")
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
    curriculum_fim_ratios: list[list[float]]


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
        sources = [
            "/mnt/D/data/stack-v3",
            "/mnt/D/data/fineweb-edu-ms-200B/sample/350BT",
            "/mnt/D/data/raw/Nemotron-CC-Math-v1/4plus_MIND",
            "/mnt/D/data/raw/finemath/finemath-3plus",
            "/mnt/D/data/raw/pes2o/data/v3",
            "/mnt/D/data/raw/wikipedia/snapshots/master/20231101.en",
        ]
        missing = [p for p in sources if not os.path.isdir(p)]
        if missing:
            raise RuntimeError(f"RAW_DATA_SOURCES directories missing: {missing}")
        raw_source_weights = [0.20, 0.45, 0.125, 0.125, 0.07, 0.03]
        print(f"Training data: RAW multi-source mode ({len(sources)} datasets, RAW_DATA_SOURCES=1)")
        for p in sources:
            print(f"  - {p}")
    else:
        if not os.path.isdir(structured_data_path):
            raise RuntimeError(f"STRUCTURED_DATA_PATH does not exist: {structured_data_path}")
        sources = [structured_data_path]
        print(f"Training data: SBSTRUCT1={structured_data_path}")

    validation_path = os.environ.get("LONG_TRAIN_VALIDATION_PATH", "").strip()
    if validation_path and raw_mode:
        print("⚠️ RAW_DATA_SOURCES mode: structured web-holdout validation unavailable; ignoring LONG_TRAIN_VALIDATION_PATH")
        validation_path = ""
    validation_info = None
    validation_groups = int(os.environ.get("LONG_TRAIN_VALIDATION_GROUPS", "4"))
    validation_seed = int(os.environ.get("LONG_TRAIN_VALIDATION_SEED", "1234"))
    if validation_path:
        if not is_long_train() or validation_groups <= 0:
            raise RuntimeError("holdout validation requires LONG_TRAIN=1 and positive validation groups")
        if os.environ.get("MODEL_WARMSTART", "").strip():
            raise RuntimeError("holdout validation requires fresh initialization, not a model warm-start")
        from speed.training_metrics import paired_web_holdout

        validation_path = str(Path(validation_path).expanduser().resolve())
        validation_info = paired_web_holdout(structured_data_path, validation_path)
        if validation_info["validation_base_tokens"] < validation_groups * opts.logical_geometry.total_real_tokens:
            raise RuntimeError("holdout has fewer base tokens than the requested full logical groups")
        validation_info["dataset_manifest"] = _dataset_manifest_signature(validation_path)
        validation_info["logical_groups"] = validation_groups
        validation_info["data_seed"] = validation_seed
        print(
            f"Fixed web-only holdout: split={validation_info['split_id'][:12]} "
            f"groups={validation_groups} tokens~={validation_groups * opts.logical_geometry.total_real_tokens:,} "
            f"path={validation_path}"
        )

    curriculum_fim_ratios = [
        parse_csv_floats(config.curriculum_phase0_fim, 3, "CURRICULUM_PHASE0_FIM"),
        parse_csv_floats(config.curriculum_phase1_fim, 3, "CURRICULUM_PHASE1_FIM"),
        parse_csv_floats(config.curriculum_phase2_fim, 3, "CURRICULUM_PHASE2_FIM"),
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
        curriculum_fim_ratios=curriculum_fim_ratios,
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
    checkpoint_config = build_checkpoint_config(
        config,
        str(tok_info.path),
        data_spec.sources,
        loop_metadata=loop_checkpoint_metadata(config),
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
            "source_mix": "fixed_dataset_code20_web55_math25",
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
        "muon_lr": float(config.muon_lr),
        "muon_momentum": float(config.muon_momentum),
        "muon_ns_steps": int(config.muon_ns_steps),
        "muon_nesterov": bool(config.muon_nesterov),
        "muon_weight_decay": float(config.muon_weight_decay),
        "muon_aux_weight_decay": float(config.muon_aux_weight_decay),
        "bnb_min_8bit_size": int(config.bnb_min_8bit_size),
        "r22_muon_group_size": int(R22_MUON_GROUP_SIZE),
        "r22_muon_group_max_min_dim": int(R22_MUON_GROUP_MAX_MIN_DIM),
        "r22_fp4_wgrad_lanes": int(_WGRAD_LANES),
        "r22_fp4_weight_prefetch": bool(_R22_FP4_WEIGHT_PREFETCH),
        "r22_fp4_wgrad_gemm_accum": bool(_R22_FP4_WGRAD_GEMM_ACCUM),
        "r22_kda_conv_pack_bt": int(_BWD_BT),
        "r22_kda_conv_pack_warps": int(_BWD_WARPS),
        "r26_ephemeral_mlp_q_ln": bool(_R26_EPHEMERAL_MLP_Q_LN),
        "r26_ephemeral_mlp_fc2_input": bool(_R26_EPHEMERAL_MLP_FC2_INPUT),
        "r26_recompute_kda_o_input": bool(_R26_RECOMPUTE_KDA_O_INPUT),
        "r28_kda_o_wgrad_only": bool(_R28_KDA_O_WGRAD_ONLY),
        "r28_mla_mlp_outer_checkpoint": bool(_R28_MLA_MLP_OUTER_CHECKPOINT),
        "r29_split_conv_bwd": bool(_R29_SPLIT_CONV_BWD),
        "r29_fused_fc1_silu_fp4": bool(_R29_FUSED_FC1_SILU_FP4),
        "r26_kda_memo_recompute_layers": tuple(sorted(_R26_KDA_MEMO_RECOMPUTE_LAYERS)),
        "r27_kda_triangle_memo": bool(_R27_PACK_KDA_TRI_MEMO),
        "r27_kda_triangle_values": int(_R27_KDA_TRI),
        "kda_precision": config.kda_precision_config.to_dict(),
        "fp8_enabled": bool(config.fp8_enabled),
        "long_train_exact_data": True,
        "data_pipeline": (
            LegacyMultiSourceDataset.PIPELINE_ID
            if data_spec.raw_mode
            else StructuredOnlinePacker.PIPELINE_ID
        ),
    }
    data_pipeline_seed = int(os.environ.get("LONG_TRAIN_DATA_SEED", os.environ.get("SEED", "42")))
    checkpoint_config["training"]["data_pipeline_seed"] = int(data_pipeline_seed)
    checkpoint_config["tokenizer_runtime"] = dict(tok_info.runtime_signature)
    run_data_manifest_sha256: str | None = None
    if is_long_train():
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
) -> None:
    if resume_ckpt is not None and is_long_train():
        root = Path(repo_root).resolve() if repo_root is not None else REPO_ROOT
        validate_resume_config(
            resume_ckpt.get("config"),
            checkpoint_config,
            long_train=True,
            code_sha256=lambda: compute_longtrain_code_sha256(root),
            repo_root=root,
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
            "hisa_enabled": bool(config.hisa_enabled),
            "hisa_block_top_m": int(config.hisa_block_top_m),
            "hisa_token_top_k": int(config.hisa_token_top_k),
            "kda_logical_fused_conv": bool(_KDA_LOGICAL_FUSED_CONV),
            "kda_logical_a_memo": bool(_KDA_LOGICAL_A_MEMO),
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
) -> None:
    """Verify holdout split integrity and run final logical-context holdout evaluation."""
    if data_spec.validation_info is None:
        return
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
        loss_fn=loss_fn,
    )
    append_longtrain_metric({
        "event": "validation",
        "step": int(step),
        **result,
        "split_id": data_spec.validation_info["split_id"],
        "validation_trainpack_sha256": data_spec.validation_info["validation_trainpack_sha256"],
    })
    print(
        f"Holdout step {step} | val_main_loss={result['val_main_loss']:.6f} | "
        f"valid_tokens={result['valid_loss_tokens']:,} | "
        f"logical_groups={data_spec.validation_groups}"
    )
