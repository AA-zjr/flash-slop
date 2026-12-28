"""Training configuration validation, backend resolution, and startup summary banners."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Any

import torch

from speed.common import is_kimi_kda_layer
from speed.fp8 import TE_IMPORT_ERROR, TE_VERSION, USE_TE
from speed.gdn2.triton.chunk_gdn2 import FLA_PACKAGE_VERSIONS
from speed.logical_context import LogicalContextGeometry
from speed.model.checkpoint import format_architecture_summary, reject_legacy_loop2_if_configured
from speed.loss import (
    CUTCE_DENSE_IGNORE,
    CUTCE_FILTER_EPS,
    CUTCE_FUSE_MAIN_MTP,
    CUTCE_IMPL,
    CUTCE_SM120_STATIC_TUNED,
    CUTCE_SM120_STATIC_TUNING_ID,
    CUT_CE_VERSION,
    FUSED_CHUNKED_CE_CHUNK_SIZE,
    FUSED_CHUNKED_CE_TRITON_AVAILABLE,
    LOSS_REQUIRE_BACKEND,
    USE_CUT_CE,
    USE_FUSED_CHUNKED_CE,
    build_liger_flce_loss,
    validate_loss_backend_config,
)
from speed.mla import (
    effective_remote_top_m,
    hisa_token_prune_active,
    normalize_gated_attention_config,
)
from speed.mla.config import validate_hisa_config
from speed.optim import R22_MUON_GROUP_MAX_MIN_DIM, R22_MUON_GROUP_SIZE
from speed.rmsnorm import (
    TE_RMSNORM_BACKEND,
    resolve_effective_rmsnorm_backend,
    validate_rmsnorm_backend,
)
from speed.runtime.bootstrap import (
    PINNED_TE_VERSION,
    PINNED_TRITON_VERSION,
    validate_te_version,
    validate_triton_version,
)
from speed.runtime.logging import log_rank0, log_verbose
from speed.runtime.profiling import (
    CHECKPOINT_DETERMINISM_CHECK,
    CHECKPOINT_PRESERVE_RNG_STATE,
    CHECKPOINT_USE_REENTRANT,
)


def parse_csv_floats(text: Any, expected_len: int, name: str) -> list[float]:
    vals = [float(x.strip()) for x in str(text).split(",") if x.strip()]
    if len(vals) != expected_len:
        raise ValueError(f"{name} must contain {expected_len} comma-separated floats, got {text!r}")
    return vals


def resolve_model_dtype(name: Any, device: str) -> tuple[torch.dtype, str]:
    """Return the parameter dtype for model main weights."""
    norm = str(name).lower().strip()
    if norm in ("bf16", "bfloat16"):
        if not str(device).startswith("cuda"):
            raise RuntimeError("MODEL_DTYPE=bf16 is only supported for CUDA training in this script")
        return torch.bfloat16, "bf16"
    if norm in ("fp32", "float32", "float"):
        return torch.float32, "fp32"
    raise RuntimeError("MODEL_DTYPE must be one of: bf16, bfloat16, fp32, float32")


@dataclass
class TrainOptions:
    device: str
    model_dtype: torch.dtype
    model_dtype_label: str
    micro_batch_size: int
    gradient_accumulation_steps: int
    max_steps: int
    warmup_steps: int
    checkpoint_interval: int
    save_final_checkpoint: bool
    log_interval: int
    learning_rate: float
    min_lr: float
    lr_schedule: str
    lr_decay_frac: float
    lr_decay_steps: int
    lr_decay_shape: str
    grad_clip_norm: float
    tokens_per_step: int
    use_torch_compile: bool
    use_cuda_graph_model: bool
    kda_slot_graph: bool
    use_cuda_graph_mtp_cutce: bool
    cuda_graph_cache_quantized_params: bool
    cuda_graph_warmup_iters: int
    torch_compile_granularity: str
    use_compile_cudagraphs: bool
    use_compile_max_autotune: bool
    use_compile_coordinate_descent: bool
    use_compile_dynamic: bool
    compile_dense_mlp: bool
    compile_dense_mlp_include_mtp: bool
    compile_dense_mlp_fullgraph: bool
    compile_dense_mlp_fp8_policy: str
    compile_dense_mlp_static_tokens: int
    compile_fp8_attention_linears: bool
    compile_fp8_attention_scope: str
    disable_compile_lru_cache: bool
    pin_memory: bool
    non_blocking_transfer: bool
    dataloader_num_workers: int
    dataloader_prefetch_factor: int
    dataloader_persistent_workers: bool
    checkpoint_path: str
    final_checkpoint_path: str
    external_val_dir: str
    eval_interval: int
    eval_max_groups: int
    save_best_checkpoint: bool
    best_checkpoint_path: str
    fp32_grad_flush_interval: int
    logical_geometry: LogicalContextGeometry
    logical_context_enabled: bool
    use_gdn2: bool
    hisa_prune_active: bool
    kda_layers: int
    mla_layers: int
    kda_block_ckpt_layers: int
    kda_block_stride: int
    kda_block_offset: int
    effective_kda_gate_beta_fusion: bool
    effective_kda_norm_gate_fusion: bool
    effective_kda_causal_conv1d: bool
    effective_kda_fused_conv_l2norm: bool
    effective_kda_conv_backend: str
    effective_mla_attention_backend: str
    effective_rmsnorm_backend: str
    world_size: int = 1
    global_gradient_accumulation_steps: int = 1
    lr_rewarmup_start_step: int = -1
    lr_rewarmup_steps: int = 0
    ddp_bucket_mb: float = 64.0
    curriculum_total_steps: int = 0
    fp32_grad_accum_storage: str = "auto"


def validate_training_config(config: Any, *, long_train: bool) -> TrainOptions:
    """Validate production invariants, backend requirements, and runtime controls."""
    use_gdn2 = str(getattr(config, "kda_mixer", "gdn2")).lower() == "gdn2"
    if not use_gdn2:
        raise RuntimeError(
            f"Legacy KDA mixer ({getattr(config, 'kda_mixer', None)!r}) is archived under "
            "archive/kda/speed_kda/; set KDA_MIXER=gdn2."
        )
    if (
        (os.environ.get("SM120_FP4_ENABLED", "0") == "1" or bool(getattr(config, "sm120_fp4_enabled", False)))
        and not bool(getattr(config, "fp8_enabled", False))
    ):
        raise RuntimeError(
            "SM120 NVFP4 is removed from main (preserved on git branch 'archive' under archive/nvfp4/; run with TE_FP8=1 or BF16."
        )
    reject_legacy_loop2_if_configured(config)
    if bool(getattr(config, "umolt_enabled", False)):
        if int(getattr(config, "loop_steps", 1)) > 1:
            raise RuntimeError("UMOLT_ENABLED=1 requires LOOP_STEPS=1")
        if (
            os.environ.get("USE_TORCH_COMPILE", "0") == "1"
            or os.environ.get("CUDA_GRAPH_MODEL", "0") == "1"
        ):
            raise RuntimeError("U-MoLT runtime requires eager execution, not compile/CUDA Graphs")

    production_locked_config = (
        int(config.vocab_size_multiple), int(config.vocab_size_requested),
        int(config.vocab_size), bool(config.mtp_chain_mask),
        bool(config.mtp_boundary_mask), bool(config.mla_use_nope),
        int(config.fim_min_tokens), float(config.fim_middle_min_frac),
        float(config.fim_middle_max_frac), config.fim_prefix_token,
        config.fim_suffix_token, config.fim_middle_token,
        float(config.loss_sanity_max),
        int(config.kda_short_conv_kernel_size), bool(config.kda_use_causal_conv1d),
        bool(config.kda_use_fla), str(config.kda_conv_backend),
        int(config.mla_kv_rank), int(config.mla_q_rank),
        int(config.mla_qk_nope_head_dim), int(config.mla_qk_rope_head_dim),
        int(config.mla_v_head_dim), bool(config.mtp_debug_validate_idx),
        bool(config.mtp_compile), str(config.fp8_scope),
        bool(config.landmark_enabled), str(config.landmark_backend),
        int(config.landmark_block_size),
    )
    if production_locked_config != (
        128, 65536, 65536, True, True, True,
        512, 0.10, 0.40, "<|fim_prefix|>",
        "<|fim_suffix|>", "<|fim_middle|>",
        50.0, 4, True, True, "dao", 256, 256, 48, 16, 64,
        False, False, "mlp_mla_kda_qkv_o",
        True, "triton", 64,
    ):
        raise RuntimeError(f"Production config drifted: {production_locked_config}")
    eff_blk = int(config.block_size)
    expected_real_ctx = (eff_blk // 64) * 63
    if eff_blk not in (4096, 8192, 16384) or int(config.training_real_context_size) != expected_real_ctx:
        raise RuntimeError(
            f"Unsupported progressive context geometry: block_size={eff_blk}, "
            f"training_real_context_size={config.training_real_context_size} (expected {expected_real_ctx})"
        )
    if int(config.mtp_pad_to_multiple) not in (eff_blk, 16384) or int(config.mtp_pad_to_multiple) % 16 != 0:
        raise RuntimeError(
            f"Unsupported mtp_pad_to_multiple={config.mtp_pad_to_multiple} for block_size={eff_blk}"
        )
    if int(config.bnb_min_8bit_size) < 1:
        raise RuntimeError(f"BNB_MIN_8BIT_SIZE must be >= 1, got {config.bnb_min_8bit_size!r}")
    if not (math.isfinite(float(config.init_std)) and float(config.init_std) > 0.0):
        raise RuntimeError(f"INIT_STD must be finite and > 0, got {config.init_std!r}")
    if str(config.loss_backend).lower() not in ("fused_chunked", "cut"):
        raise RuntimeError(
            f"Production loss_backend must be 'fused_chunked' or 'cut', got {config.loss_backend!r}"
        )

    device = os.environ.get("DEVICE", "cuda")
    if device != "cuda":
        raise RuntimeError("Production training requires DEVICE=cuda")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("DEVICE=cuda requested but CUDA is not available")
    model_dtype_env = os.environ.get("MODEL_DTYPE", "bf16" if str(device).startswith("cuda") else "fp32")
    model_dtype, model_dtype_label = resolve_model_dtype(model_dtype_env, device)
    config.model_dtype = model_dtype_label
    validate_loss_backend_config(config.loss_backend)

    if config.fla_expected_version:
        for distribution_name in ("fla-core", "flash-linear-attention"):
            actual_version = FLA_PACKAGE_VERSIONS.get(distribution_name)
            if actual_version != config.fla_expected_version:
                raise RuntimeError(
                    f"FLA_REQUIRE_VERSION={config.fla_expected_version}, but "
                    f"{distribution_name}={actual_version!r}"
                )
    validate_triton_version(getattr(config, "triton_expected_version", ""))
    validate_te_version(actual_version=TE_VERSION if USE_TE else None)
    log_verbose(
        "Strict backend requirements: "
        f"mixer=gdn2 | "
        f"loss_backend={LOSS_REQUIRE_BACKEND}"
    )
    validate_rmsnorm_backend(TE_RMSNORM_BACKEND, use_te=USE_TE)

    if config.activation_checkpoint_mode not in ("selective", "attention", "block", "off", "none", "false", "0"):
        raise RuntimeError("ACTIVATION_CHECKPOINT_MODE must be one of: selective, attention, block, off")
    if config.activation_checkpoint_mode in ("none", "false", "0"):
        config.activation_checkpoint_mode = "off"
    if config.kda_checkpoint_scope in ("attn", "attention-only", "attention_only"):
        config.kda_checkpoint_scope = "attention"
    if config.kda_checkpoint_scope in ("full", "full-block", "full_block"):
        config.kda_checkpoint_scope = "block"
    if config.kda_checkpoint_scope not in ("attention", "block", "mlp"):
        raise RuntimeError("KDA_CHECKPOINT_SCOPE must be one of: attention, block, mlp")
    if int(config.kda_block_checkpoint_stride) < 1:
        raise RuntimeError("KDA_BLOCK_CHECKPOINT_STRIDE must be >= 1")
    config.kda_block_checkpoint_stride = int(config.kda_block_checkpoint_stride)
    config.kda_block_checkpoint_offset = int(config.kda_block_checkpoint_offset) % int(config.kda_block_checkpoint_stride)
    if config.kda_conv_backend in ("causal_conv1d", "causal-conv1d"):
        config.kda_conv_backend = "dao"
    if config.kda_conv_backend in ("pytorch", "eager"):
        config.kda_conv_backend = "torch"
    if config.kda_conv_backend not in ("fla", "dao", "torch", "auto"):
        raise RuntimeError("KDA_CONV_BACKEND must be one of: fla, dao, torch, auto")
    if config.mla_attention_backend not in ("flash", "sdpa", "auto"):
        raise RuntimeError("MLA_ATTENTION_BACKEND must be one of: flash, sdpa, auto")
    if config.landmark_enabled:
        if config.landmark_backend not in ("triton", "reference"):
            raise RuntimeError("LANDMARK_BACKEND must be one of: triton, reference")
        if int(config.block_size) % int(config.landmark_block_size):
            raise RuntimeError("BLOCK_SIZE must be divisible by LANDMARK_BLOCK_SIZE")
        expected_real_lm = (int(config.block_size) // int(config.landmark_block_size)) * (int(config.landmark_block_size) - 1)
        if int(config.training_real_context_size) != expected_real_lm:
            raise RuntimeError(
                f"Production Landmark geometry drifted: real_context={config.training_real_context_size} "
                f"(expected {expected_real_lm} for block_size={config.block_size})"
            )
        if config.landmark_backend != "triton":
            raise RuntimeError("Production Landmark training requires LANDMARK_BACKEND=triton")
    if config.hisa_enabled:
        validate_hisa_config(config)

    _gate_cfg = normalize_gated_attention_config(
        enabled=config.gated_attention_enabled,
        position=config.gated_attention_position,
        granularity=config.gated_attention_granularity,
        head_specific=config.gated_attention_head_specific,
        activation=config.gated_attention_activation,
    )
    config.gated_attention_position = _gate_cfg.position
    config.gated_attention_granularity = _gate_cfg.granularity
    config.gated_attention_activation = _gate_cfg.activation

    if config.fp8_recipe in ("tensorwise", "hybrid"):
        config.fp8_recipe = "delayed"
    if config.fp8_recipe in ("rowwise", "rowwise_with_gw_hp"):
        config.fp8_recipe = "current"
    if config.fused_mlp_backend not in ("te",):
        raise RuntimeError("FUSED_MLP_BACKEND must be 'te'")
    if config.fused_mlp_enabled and not USE_TE:
        raise RuntimeError(f"FUSED_MLP=1 requires Transformer Engine: {TE_IMPORT_ERROR}")
    if config.fp8_recipe not in ("delayed", "current", "mxfp8"):
        raise RuntimeError("TE_FP8_RECIPE must be one of: delayed, current, mxfp8")
    if config.fp8_format not in ("hybrid", "e4m3", "e4m3_e5m2", "e4m3_only"):
        raise RuntimeError("TE_FP8_FORMAT must be one of: hybrid, e4m3")
    if config.fp8_amax_compute_algo not in ("max", "most_recent"):
        raise RuntimeError("TE_FP8_AMAX_COMPUTE_ALGO must be one of: max, most_recent")
    if config.fp8_amax_history_len < 1:
        raise RuntimeError("TE_FP8_AMAX_HISTORY_LEN must be >= 1")
    if config.fp8_scope not in (
        "mlp", "mla_proj", "mlp_mla", "kda_qkv_o",
        "mlp_kda_qkv_o", "mlp_mla_kda_qkv_o", "attn_proj", "all_linear",
    ):
        raise RuntimeError(
            "FP8_SCOPE must be one of: mlp, mla_proj, mlp_mla, kda_qkv_o, "
            "mlp_kda_qkv_o, mlp_mla_kda_qkv_o, attn_proj, all_linear"
        )
    if config.compile_fp8_attention_scope in ("native_mla", "mla-only", "mla_only"):
        config.compile_fp8_attention_scope = "mla"
    if config.compile_fp8_attention_scope in ("kda", "kda-qkv-o", "kda_qkv_o_only"):
        config.compile_fp8_attention_scope = "kda_qkv_o"
    if config.compile_fp8_attention_scope in ("mla+kda", "mla_kda", "mla-kda-qkv-o"):
        config.compile_fp8_attention_scope = "mla_kda_qkv_o"
    if config.compile_fp8_attention_scope not in ("mla", "kda_qkv_o", "mla_kda_qkv_o", "all_attn"):
        raise RuntimeError("COMPILE_FP8_ATTENTION_SCOPE must be one of: mla, kda_qkv_o, mla_kda_qkv_o, all_attn")
    if config.mla_attention_backend == "flash" and not config.landmark_enabled:
        raise RuntimeError(
            "Non-landmark flash-attn backend is removed from main (preserved on git branch 'archive' under archive/landmark_mla_legacy/mla/backends.py; "
            "enable LANDMARK_ENABLED=1 or use MLA_ATTENTION_BACKEND=sdpa."
        )

    if config.mtp_depth < 0:
        raise RuntimeError("MTP_DEPTH must be >= 0")
    if config.mtp_enabled and config.mtp_depth <= 0:
        raise RuntimeError("MTP_ENABLED=1 requires MTP_DEPTH >= 1")
    if config.mtp_loss_weight < 0:
        raise RuntimeError("MTP_LOSS_WEIGHT must be >= 0")
    if int(config.mtp_pad_to_multiple) < 1:
        raise RuntimeError("MTP_PAD_TO_MULTIPLE must be >= 1")

    micro_batch_size = int(os.environ.get("MICRO_BATCH_SIZE", "2"))
    world_size = max(1, int(os.environ.get("WORLD_SIZE", "1")))
    global_gradient_accumulation_steps = int(os.environ.get("GRAD_ACCUM_STEPS", "32"))
    if global_gradient_accumulation_steps < 1:
        raise RuntimeError(f"GRAD_ACCUM_STEPS must be >= 1, got {global_gradient_accumulation_steps!r}")
    if global_gradient_accumulation_steps % world_size != 0:
        raise RuntimeError(
            f"GRAD_ACCUM_STEPS={global_gradient_accumulation_steps} must be divisible by "
            f"WORLD_SIZE={world_size} so every rank executes the same number of microbatches."
        )
    gradient_accumulation_steps = global_gradient_accumulation_steps // world_size
    max_steps = int(os.environ.get("MAX_STEPS", "50"))
    raw_curr_total = int(os.environ.get("CURRICULUM_TOTAL_STEPS", "0"))
    if raw_curr_total < 0:
        raise RuntimeError(f"CURRICULUM_TOTAL_STEPS must be >= 0, got {raw_curr_total!r}")
    curriculum_total_steps = raw_curr_total if raw_curr_total > 0 else max_steps
    warmup_steps = int(os.environ.get("WARMUP_STEPS", "10"))
    lr_rewarmup_start_step = int(os.environ.get("LR_REWARMUP_START_STEP", "-1"))
    lr_rewarmup_steps = int(os.environ.get("LR_REWARMUP_STEPS", "0"))
    ddp_bucket_mb = float(os.environ.get("DDP_BUCKET_MB", "64"))
    if lr_rewarmup_steps < 0:
        raise RuntimeError(f"LR_REWARMUP_STEPS must be >= 0, got {lr_rewarmup_steps!r}")
    if not (math.isfinite(ddp_bucket_mb) and ddp_bucket_mb > 0.0):
        raise RuntimeError(f"DDP_BUCKET_MB must be finite and > 0, got {ddp_bucket_mb!r}")
    checkpoint_interval = int(os.environ.get("CHECKPOINT_INTERVAL", "25"))
    save_final_checkpoint = os.environ.get("SAVE_FINAL_CHECKPOINT", "1") == "1"
    log_interval = int(os.environ.get("LOG_INTERVAL", "10"))
    learning_rate = float(os.environ.get("LEARNING_RATE", "1e-4"))
    min_lr = float(os.environ.get("MIN_LR", "1e-5"))
    lr_schedule = os.environ.get("LR_SCHEDULE", "cosine").strip().lower()
    lr_decay_frac = float(os.environ.get("LR_DECAY_FRAC", "0.20"))
    lr_decay_steps = int(os.environ.get("LR_DECAY_STEPS", "0"))
    lr_decay_shape = os.environ.get("LR_DECAY_SHAPE", "cosine").strip().lower()
    grad_clip_norm = float(os.environ.get("GRAD_CLIP_NORM", "1.0"))
    if gradient_accumulation_steps < 1:
        raise RuntimeError(f"GRAD_ACCUM_STEPS must be >= 1, got {gradient_accumulation_steps!r}")
    if warmup_steps < 0:
        raise RuntimeError(f"WARMUP_STEPS must be >= 0, got {warmup_steps!r}")
    if lr_schedule not in ("cosine", "wsd", "constant"):
        raise RuntimeError(f"LR_SCHEDULE must be one of cosine|wsd|constant, got {lr_schedule!r}")
    if lr_decay_shape not in ("cosine", "linear", "rsqrt"):
        raise RuntimeError(f"LR_DECAY_SHAPE must be one of cosine|linear|rsqrt, got {lr_decay_shape!r}")
    if not (0.0 <= lr_decay_frac <= 1.0):
        raise RuntimeError(f"LR_DECAY_FRAC must be in [0, 1], got {lr_decay_frac!r}")
    if lr_decay_steps < 0:
        raise RuntimeError(f"LR_DECAY_STEPS must be >= 0, got {lr_decay_steps!r}")
    if not (grad_clip_norm == grad_clip_norm and grad_clip_norm >= 0.0 and grad_clip_norm != float("inf")):
        raise RuntimeError(f"GRAD_CLIP_NORM must be finite and >= 0, got {grad_clip_norm!r}")
    if not (learning_rate > 0.0 and 0.0 <= min_lr <= learning_rate):
        raise RuntimeError(
            f"Require LEARNING_RATE > 0 and 0 <= MIN_LR <= LEARNING_RATE; "
            f"got LEARNING_RATE={learning_rate!r}, MIN_LR={min_lr!r}"
        )
    if not (0.0 < float(getattr(config, "lion_beta1", 0.9)) < 1.0 and 0.0 < float(getattr(config, "lion_beta2", 0.99)) < 1.0):
        raise RuntimeError(
            f"LION_BETA1/LION_BETA2 must be in (0, 1), got "
            f"({getattr(config, 'lion_beta1', None)!r}, {getattr(config, 'lion_beta2', None)!r})"
        )
    if float(getattr(config, "muon_lr", 0.0)) <= 0.0:
        raise RuntimeError(f"MUON_LR must be > 0, got {getattr(config, 'muon_lr', None)!r}")
    if not (0.0 <= float(getattr(config, "muon_momentum", 0.95)) < 1.0):
        raise RuntimeError(f"MUON_MOMENTUM must be in [0, 1), got {getattr(config, 'muon_momentum', None)!r}")
    if float(getattr(config, "muon_weight_decay", 0.0)) < 0.0 or float(getattr(config, "muon_aux_weight_decay", 0.0)) < 0.0:
        raise RuntimeError(
            f"MUON_WEIGHT_DECAY and MUON_AUX_WEIGHT_DECAY must be >= 0, got "
            f"({getattr(config, 'muon_weight_decay', None)!r}, {getattr(config, 'muon_aux_weight_decay', None)!r})"
        )
    curr_sampling = str(getattr(config, "curriculum_source_sampling", "weighted")).strip().lower()
    if curr_sampling not in ("weighted", "fixed"):
        raise RuntimeError(
            f"CURRICULUM_SOURCE_SAMPLING must be 'weighted' or 'fixed', got {curr_sampling!r}"
        )
    raw_curr_bounds = str(getattr(config, "curriculum_boundary_fracs", "0.75")).strip()
    try:
        curr_bounds = [float(x.strip()) for x in raw_curr_bounds.split(",") if x.strip()]
    except ValueError as exc:
        raise RuntimeError(f"Invalid CURRICULUM_BOUNDARY_FRACS={raw_curr_bounds!r}") from exc
    if not curr_bounds or len(curr_bounds) > 3:
        raise RuntimeError(
            f"CURRICULUM_BOUNDARY_FRACS must have 1..3 fractions, got {raw_curr_bounds!r}"
        )
    curr_trans_frac = float(getattr(config, "curriculum_transition_frac", 0.05))
    curr_struct_margin = float(getattr(config, "curriculum_structural_margin_frac", 0.02))
    from speed.data.curriculum import (
        compute_curriculum_transition_windows,
        validate_structural_data_switch_separation,
    )
    try:
        compute_curriculum_transition_windows(curr_bounds, curr_trans_frac)
    except ValueError as exc:
        raise RuntimeError(str(exc)) from exc
    if not (math.isfinite(curr_struct_margin) and 0.0 <= curr_struct_margin < 0.5):
        raise RuntimeError(
            f"CURRICULUM_STRUCTURAL_MARGIN_FRAC must be finite and in [0, 0.5), got {curr_struct_margin!r}"
        )
    # Fail closed if a configured structural/context re-warmup switch overlaps a data-mix ramp window.
    _allow_struct_switch = (
        os.environ.get("LONG_TRAIN_ALLOW_UMOLT_ADAPTATION", "0") == "1"
        or os.environ.get("LONG_TRAIN_ALLOW_CONTEXT_EXTENSION", "0") == "1"
    )
    if _allow_struct_switch and lr_rewarmup_start_step >= 0:
        validate_structural_data_switch_separation(
            switch_step=lr_rewarmup_start_step,
            curriculum_total_steps=curriculum_total_steps,
            boundary_fracs=curr_bounds,
            transition_frac=curr_trans_frac,
            switch_span_steps=lr_rewarmup_steps,
            margin_frac=curr_struct_margin,
            reason="configured_stage_rewarmup",
        )
    for p_idx in range(len(curr_bounds) + 1):
        w_vals = parse_csv_floats(
            getattr(config, f"curriculum_phase{p_idx}_weights"),
            3,
            f"CURRICULUM_PHASE{p_idx}_WEIGHTS",
        )
        if any((not math.isfinite(v)) or v < 0.0 for v in w_vals) or sum(w_vals) <= 0.0:
            raise RuntimeError(f"CURRICULUM_PHASE{p_idx}_WEIGHTS must be non-negative with sum > 0, got {w_vals!r}")
        f_vals = parse_csv_floats(
            getattr(config, f"curriculum_phase{p_idx}_fim"),
            3,
            f"CURRICULUM_PHASE{p_idx}_FIM",
        )
        if any((not math.isfinite(v)) or not (0.0 <= v <= 1.0) for v in f_vals):
            raise RuntimeError(f"CURRICULUM_PHASE{p_idx}_FIM entries must be in [0, 1], got {f_vals!r}")
    use_torch_compile = os.environ.get("USE_TORCH_COMPILE", "1") == "1"
    use_cuda_graph_model = os.environ.get("CUDA_GRAPH_MODEL", "0") == "1"
    kda_slot_graph = os.environ.get("KDA_SLOT_GRAPH", "0") == "1"

    logical_geometry = LogicalContextGeometry.from_total_model_positions(
        chunk_model_positions=int(config.block_size),
        chunk_real_tokens=int(config.training_real_context_size),
        total_model_positions=int(config.logical_context_size),
    )
    logical_geometry.validate_gradient_accumulation(gradient_accumulation_steps)
    logical_context_enabled = logical_geometry.enabled
    if logical_context_enabled:
        if micro_batch_size < 1:
            raise RuntimeError(f"MICRO_BATCH_SIZE must be >= 1, got {micro_batch_size}")
        if not bool(config.landmark_enabled) or config.landmark_backend != "triton":
            raise RuntimeError("Logical-context training requires exact Triton Landmark Attention")
        if not bool(config.mla_use_nope):
            raise RuntimeError("Logical-context training currently requires MLA_USE_NOPE=1")
        if bool(config.hisa_enabled):
            validate_hisa_config(config)
        if use_torch_compile or use_cuda_graph_model:
            raise RuntimeError(
                "Logical-context stateful training requires USE_TORCH_COMPILE=0 and CUDA_GRAPH_MODEL=0"
            )
        if int(config.logical_history_model_positions) % int(config.landmark_block_size):
            raise RuntimeError("Logical-context history must be Landmark-block aligned")

        remote_top_m = int(getattr(config, "landmark_remote_top_m", 0))
        remote_route_tile = int(getattr(config, "landmark_remote_route_tile", 64))
        remote_route_query_chunk = int(getattr(config, "landmark_remote_route_query_chunk", 2048))
        if remote_top_m not in (0, 16, 32, 64):
            raise RuntimeError("LANDMARK_REMOTE_TOP_M must be one of: 0, 16, 32, 64")
        if remote_route_tile not in (16, 32, 64):
            raise RuntimeError("LANDMARK_REMOTE_ROUTE_TILE must be one of: 16, 32, 64")
        if int(config.block_size) % remote_route_tile:
            raise RuntimeError("LANDMARK_REMOTE_ROUTE_TILE must divide BLOCK_SIZE")
        if remote_route_query_chunk <= 0:
            raise RuntimeError("LANDMARK_REMOTE_ROUTE_QUERY_CHUNK must be positive")
        if remote_top_m > 0:
            if os.environ.get("LANDMARK_BWD_IMPL", "split").lower() != "split":
                raise RuntimeError("Sparse remote Landmark requires LANDMARK_BWD_IMPL=split")
            if str(config.landmark_backend).lower() != "triton":
                raise RuntimeError("Sparse remote Landmark requires LANDMARK_BACKEND=triton")
            if int(config.landmark_block_size) != 64:
                raise RuntimeError("Sparse remote Landmark is qualified only for LANDMARK_BLOCK_SIZE=64")
            if not bool(config.mla_use_nope):
                raise RuntimeError("Sparse remote Landmark currently requires MLA_USE_NOPE=1")
            packed_qk_dim = int(config.mla_qk_nope_head_dim) + int(config.mla_qk_rope_head_dim)
            if packed_qk_dim != 64 or int(config.mla_v_head_dim) != 64:
                raise RuntimeError("Sparse remote Landmark requires packed Q/K and V head dimensions of 64")
            if bool(config.hisa_enabled):
                validate_hisa_config(config)
            effective_top_m = effective_remote_top_m(
                config.hisa_enabled, config.hisa_block_top_m, remote_top_m
            )
            first_remote_blocks = int(config.block_size) // int(config.landmark_block_size)
            if effective_top_m > first_remote_blocks:
                raise RuntimeError(
                    f"effective remote top_m={effective_top_m} exceeds the first remote prefix "
                    f"capacity of {first_remote_blocks} blocks"
                )
            if not str(device).startswith("cuda"):
                raise RuntimeError("Sparse remote Landmark requires DEVICE=cuda")

    if config.fp8_enabled:
        main_linear_rows = int(micro_batch_size) * int(config.block_size)
        if main_linear_rows % 16 != 0:
            raise RuntimeError(
                "Transformer Engine FP8 requires the flattened Linear input rows to be divisible by 16; "
                f"MICRO_BATCH_SIZE*BLOCK_SIZE={main_linear_rows}."
            )
        if config.fp8_include_mtp and config.mtp_enabled:
            bad_depths = [
                depth for depth in range(1, int(config.mtp_depth) + 1)
                if (
                    int(micro_batch_size)
                    * (
                        (
                            int(config.block_size) - depth
                            + int(config.mtp_pad_to_multiple) - 1
                        )
                        // int(config.mtp_pad_to_multiple)
                        * int(config.mtp_pad_to_multiple)
                    )
                ) % 16 != 0
            ]
            if bad_depths:
                raise RuntimeError(
                    "FP8_INCLUDE_MTP=1 is incompatible with the padded MTP token counts at depths "
                    f"{bad_depths}; set MTP_PAD_TO_MULTIPLE to a TE-compatible value such as 16."
                )

    use_cuda_graph_mtp_cutce = os.environ.get("CUDA_GRAPH_MTP_CUTCE", "0") == "1"
    cuda_graph_cache_quantized_params = (
        os.environ.get("CUDA_GRAPH_CACHE_QUANTIZED_PARAMS", "0") == "1"
    )
    cuda_graph_warmup_iters = int(os.environ.get("CUDA_GRAPH_WARMUP_ITERS", "2"))
    if cuda_graph_warmup_iters < 1:
        raise RuntimeError("CUDA_GRAPH_WARMUP_ITERS must be >= 1")
    if use_cuda_graph_model:
        if device != "cuda":
            raise RuntimeError("CUDA_GRAPH_MODEL=1 requires DEVICE=cuda")
        if not (USE_TE and config.fp8_enabled):
            raise RuntimeError("CUDA_GRAPH_MODEL=1 requires Transformer Engine FP8")
        if use_torch_compile:
            raise RuntimeError("CUDA_GRAPH_MODEL=1 must be tested independently with USE_TORCH_COMPILE=0")
    if use_cuda_graph_mtp_cutce:
        if not use_cuda_graph_model:
            raise RuntimeError("CUDA_GRAPH_MTP_CUTCE=1 requires CUDA_GRAPH_MODEL=1")
        if not CUTCE_FUSE_MAIN_MTP:
            raise RuntimeError("CUDA_GRAPH_MTP_CUTCE=1 requires CUTCE_FUSE_MAIN_MTP=1")
        if not (config.mtp_enabled and config.mtp_depth == 1 and config.mtp_loss_weight > 0.0):
            raise RuntimeError(
                "CUDA_GRAPH_MTP_CUTCE=1 is restricted to the validated depth-1 MTP objective"
            )
    if cuda_graph_cache_quantized_params:
        if not use_cuda_graph_model:
            raise RuntimeError(
                "CUDA_GRAPH_CACHE_QUANTIZED_PARAMS=1 requires CUDA_GRAPH_MODEL=1"
            )
        if use_cuda_graph_mtp_cutce:
            raise RuntimeError(
                "CUDA_GRAPH_CACHE_QUANTIZED_PARAMS must be tested independently from "
                "the rejected MTP/CutCE graph path"
            )
        if not bool(config.fp8_cache_weights):
            raise RuntimeError(
                "CUDA_GRAPH_CACHE_QUANTIZED_PARAMS=1 requires TE_FP8_CACHE_WEIGHTS=1"
            )
        if not str(TE_VERSION or "").startswith(PINNED_TE_VERSION) or torch.cuda.get_device_capability() != (12, 0):
            raise RuntimeError(
                "CUDA_GRAPH_CACHE_QUANTIZED_PARAMS is restricted to the validated "
                f"TE {PINNED_TE_VERSION} / SM120 configuration, got TE={TE_VERSION} "
                f"capability={torch.cuda.get_device_capability()}"
            )

    torch_compile_granularity = os.environ.get("TORCH_COMPILE_GRANULARITY", "block").lower()
    if torch_compile_granularity in ("layer", "layers", "layerwise", "layer-wise", "blocks"):
        torch_compile_granularity = "block"
    if torch_compile_granularity in ("whole", "full", "module"):
        torch_compile_granularity = "model"
    if torch_compile_granularity not in ("block", "model"):
        raise RuntimeError("TORCH_COMPILE_GRANULARITY must be one of: block, model")
    use_compile_cudagraphs = os.environ.get("TORCH_COMPILE_CUDAGRAPHS", "1") == "1"
    use_compile_max_autotune = os.environ.get("TORCH_COMPILE_MAX_AUTOTUNE", "1") == "1"
    use_compile_coordinate_descent = os.environ.get("TORCH_COMPILE_COORDINATE_DESCENT", "1") == "1"
    use_compile_dynamic = os.environ.get("TORCH_COMPILE_DYNAMIC", "0") == "1"
    compile_dense_mlp = bool(getattr(config, "compile_dense_mlp", False))
    compile_dense_mlp_include_mtp = bool(getattr(config, "compile_dense_mlp_include_mtp", False))
    compile_dense_mlp_fullgraph = bool(getattr(config, "compile_dense_mlp_fullgraph", True))
    compile_dense_mlp_fp8_policy = str(getattr(config, "compile_dense_mlp_fp8_policy", "skip")).lower()
    compile_fp8_attention_linears = bool(getattr(config, "compile_fp8_attention_linears", False))
    compile_fp8_attention_scope = str(getattr(config, "compile_fp8_attention_scope", "mla")).lower()
    if compile_dense_mlp_fp8_policy in ("static", "static-2d", "static_2d", "split", "split_static"):
        compile_dense_mlp_fp8_policy = "static_split"
    if compile_dense_mlp_fp8_policy not in ("static_split", "linears", "skip", "error", "allow"):
        raise RuntimeError("COMPILE_DENSE_MLP_FP8_POLICY must be one of: static_split, linears, skip, error, allow")
    compile_dense_mlp_static_tokens = int(getattr(config, "compile_dense_mlp_static_tokens", 0))
    if compile_dense_mlp_static_tokens < 0:
        raise RuntimeError("COMPILE_DENSE_MLP_STATIC_TOKENS must be >= 0")
    disable_compile_lru_cache = os.environ.get("TORCH_COMPILE_DISABLE_LRU_CACHE", "1") == "1"

    pin_memory = device == "cuda" and os.environ.get("PIN_MEMORY", "1") == "1"
    non_blocking_transfer = device == "cuda" and os.environ.get("NON_BLOCKING_TRANSFER", "1") == "1"
    dataloader_num_workers = int(os.environ.get("DATALOADER_NUM_WORKERS", "4"))
    dataloader_prefetch_factor = max(1, int(os.environ.get("DATALOADER_PREFETCH_FACTOR", "2")))
    if not long_train and (dataloader_num_workers < 1 or dataloader_prefetch_factor < 1):
        raise RuntimeError("DATALOADER_NUM_WORKERS and DATALOADER_PREFETCH_FACTOR must be >= 1")
    if long_train and os.environ.get("LONG_TRAIN_EXACT_DATA", "1") == "1":
        if dataloader_num_workers < 1:
            raise RuntimeError("LONG_TRAIN_EXACT_DATA=1 requires at least one stateless data worker")
    dataloader_persistent_workers = os.environ.get("DATALOADER_PERSISTENT_WORKERS", "1") == "1"
    if dataloader_num_workers < 0:
        raise RuntimeError("DATALOADER_NUM_WORKERS must be >= 0")
    if use_compile_cudagraphs and config.activation_checkpoint_mode != "off":
        if use_torch_compile:
            log_rank0(
                "⚠️ Disabling torch.compile CUDA Graphs because activation checkpointing "
                f"({config.activation_checkpoint_mode}) re-enters forward during backward and can overwrite graph outputs."
            )
        use_compile_cudagraphs = False

    precision_tag = (
        f"tefp8_{config.fp8_recipe}_{config.fp8_scope}"
        if config.fp8_enabled
        else f"{model_dtype_label}"
    )
    shape_tag = f"L{config.n_layer}_D{config.n_embd}_H{config.n_head}"
    if bool(getattr(config, "umolt_enabled", False)):
        shape_tag += f"_umolt_e{config.umolt_encoder_layers}_n{config.umolt_num_loops}"
    if config.kimi_linear_enabled:
        mixer_tag = "gdn2" if use_gdn2 else "kda"
        mixer_hd = config.gdn2_head_dim if use_gdn2 else config.kda_head_dim
        recipe_tag = (
            f"kimi_{mixer_tag}{config.kda_to_mla_ratio}_hd{mixer_hd}_"
            f"mla_r{config.mla_kv_rank}_nope{int(config.mla_use_nope)}_"
            f"gattn{int(config.gated_attention_enabled)}_{config.gated_attention_granularity}_"
            f"{shape_tag}_{precision_tag}_muon_currfim"
        )
    else:
        recipe_tag = (
            f"mla_r{config.mla_kv_rank}_qr{config.mla_q_rank}_"
            f"d{config.mla_qk_nope_head_dim}_{config.mla_qk_rope_head_dim}_"
            f"gattn{int(config.gated_attention_enabled)}_{config.gated_attention_granularity}_"
            f"{shape_tag}_{precision_tag}_muon_currfim"
        )
    checkpoint_path = os.environ.get(
        "CHECKPOINT_PATH",
        f"checkpoint_{recipe_tag}_chunk{config.block_size}_lctx{config.logical_context_size}_mb{micro_batch_size}.pt",
    )
    final_checkpoint_path = os.environ.get(
        "FINAL_CHECKPOINT_PATH",
        f"experiment_{recipe_tag}_chunk{config.block_size}_lctx{config.logical_context_size}_mb{micro_batch_size}.pt",
    )
    external_val_dir = os.environ.get("EXTERNAL_VAL_DIR", "").strip()
    eval_interval = int(os.environ.get("EVAL_INTERVAL", "0"))
    eval_max_groups = int(os.environ.get("EVAL_MAX_GROUPS", "0"))
    save_best_checkpoint = os.environ.get("SAVE_BEST_CHECKPOINT", "1") == "1"
    if eval_interval < 0:
        raise RuntimeError(f"EVAL_INTERVAL must be >= 0, got {eval_interval!r}")
    if eval_max_groups < 0:
        raise RuntimeError(f"EVAL_MAX_GROUPS must be >= 0, got {eval_max_groups!r}")
    if eval_interval > 0 and not external_val_dir:
        raise RuntimeError(
            f"EVAL_INTERVAL={eval_interval} requires EXTERNAL_VAL_DIR to point to a packed EXTVAL1 directory"
        )
    best_checkpoint_path = os.environ.get("BEST_CHECKPOINT_PATH", "").strip()
    if not best_checkpoint_path:
        ckpt_base, ckpt_ext = os.path.splitext(checkpoint_path)
        best_checkpoint_path = f"{ckpt_base}_best{ckpt_ext or '.pt'}"
    from speed.runtime.grad_accum import resolve_fp32_grad_flush_interval

    bwd_passes_per_microbatch = (
        int(getattr(config, "umolt_num_loops", 2))
        if bool(getattr(config, "umolt_enabled", False))
        else max(1, int(getattr(config, "loop_steps", 1)))
    )
    fp32_grad_flush_interval = resolve_fp32_grad_flush_interval(
        os.environ.get("FP32_GRAD_FLUSH_INTERVAL", "auto"),
        grad_accum_steps=gradient_accumulation_steps,
        model_dtype_label=model_dtype_label,
        bwd_passes_per_microbatch=bwd_passes_per_microbatch,
    )
    fp32_grad_accum_storage = os.environ.get("FP32_GRAD_ACCUM_STORAGE", "auto").strip().lower() or "auto"
    if fp32_grad_accum_storage not in ("auto", "host", "gpu"):
        raise RuntimeError(
            f"FP32_GRAD_ACCUM_STORAGE must be one of auto|host|gpu, got {fp32_grad_accum_storage!r}"
        )
    tokens_per_step = micro_batch_size * global_gradient_accumulation_steps * int(
        getattr(config, "training_real_context_size", config.block_size)
    )

    kda_layers = sum(1 for i in range(config.n_layer) if is_kimi_kda_layer(config, i))
    mla_layers = config.n_layer - kda_layers
    kda_block_stride = max(1, int(getattr(config, "kda_block_checkpoint_stride", 1)))
    kda_block_offset = int(getattr(config, "kda_block_checkpoint_offset", 0)) % kda_block_stride
    kda_block_ckpt_layers = (
        sum(1 for i in range(kda_layers) if (i % kda_block_stride) == kda_block_offset)
        if bool(getattr(config, "kda_block_checkpoint", False))
        else 0
    )
    effective_kda_gate_beta_fusion = False
    effective_kda_norm_gate_fusion = False
    effective_kda_causal_conv1d = False
    effective_kda_fused_conv_l2norm = False
    effective_kda_conv_backend = "gdn2_cuda_triton"
    effective_mla_attention_backend = (
        f"landmark_{config.landmark_backend}" if config.landmark_enabled else "sdpa"
    )
    max_rmsnorm_dim = max(int(config.n_embd), int(config.mla_kv_rank), int(config.mla_q_rank))
    effective_rmsnorm_backend = resolve_effective_rmsnorm_backend(
        fuse_rmsnorm=bool(config.fuse_rmsnorm),
        max_dim=max_rmsnorm_dim,
        device=device,
        backend=TE_RMSNORM_BACKEND,
        use_te=USE_TE,
    )
    hisa_prune_active = hisa_token_prune_active(
        config.hisa_enabled,
        config.hisa_block_top_m,
        config.hisa_token_top_k,
        config.landmark_block_size,
    )

    return TrainOptions(
        device=device,
        model_dtype=model_dtype,
        model_dtype_label=model_dtype_label,
        micro_batch_size=micro_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        max_steps=max_steps,
        warmup_steps=warmup_steps,
        checkpoint_interval=checkpoint_interval,
        save_final_checkpoint=save_final_checkpoint,
        log_interval=log_interval,
        learning_rate=learning_rate,
        min_lr=min_lr,
        lr_schedule=lr_schedule,
        lr_decay_frac=lr_decay_frac,
        lr_decay_steps=lr_decay_steps,
        lr_decay_shape=lr_decay_shape,
        grad_clip_norm=grad_clip_norm,
        tokens_per_step=tokens_per_step,
        use_torch_compile=use_torch_compile,
        use_cuda_graph_model=use_cuda_graph_model,
        kda_slot_graph=kda_slot_graph,
        use_cuda_graph_mtp_cutce=use_cuda_graph_mtp_cutce,
        cuda_graph_cache_quantized_params=cuda_graph_cache_quantized_params,
        cuda_graph_warmup_iters=cuda_graph_warmup_iters,
        torch_compile_granularity=torch_compile_granularity,
        use_compile_cudagraphs=use_compile_cudagraphs,
        use_compile_max_autotune=use_compile_max_autotune,
        use_compile_coordinate_descent=use_compile_coordinate_descent,
        use_compile_dynamic=use_compile_dynamic,
        compile_dense_mlp=compile_dense_mlp,
        compile_dense_mlp_include_mtp=compile_dense_mlp_include_mtp,
        compile_dense_mlp_fullgraph=compile_dense_mlp_fullgraph,
        compile_dense_mlp_fp8_policy=compile_dense_mlp_fp8_policy,
        compile_dense_mlp_static_tokens=compile_dense_mlp_static_tokens,
        compile_fp8_attention_linears=compile_fp8_attention_linears,
        compile_fp8_attention_scope=compile_fp8_attention_scope,
        disable_compile_lru_cache=disable_compile_lru_cache,
        pin_memory=pin_memory,
        non_blocking_transfer=non_blocking_transfer,
        dataloader_num_workers=dataloader_num_workers,
        dataloader_prefetch_factor=dataloader_prefetch_factor,
        dataloader_persistent_workers=dataloader_persistent_workers,
        checkpoint_path=checkpoint_path,
        final_checkpoint_path=final_checkpoint_path,
        external_val_dir=external_val_dir,
        eval_interval=eval_interval,
        eval_max_groups=eval_max_groups,
        save_best_checkpoint=save_best_checkpoint,
        best_checkpoint_path=best_checkpoint_path,
        fp32_grad_flush_interval=fp32_grad_flush_interval,
        logical_geometry=logical_geometry,
        logical_context_enabled=logical_context_enabled,
        use_gdn2=use_gdn2,
        hisa_prune_active=hisa_prune_active,
        kda_layers=kda_layers,
        mla_layers=mla_layers,
        kda_block_ckpt_layers=kda_block_ckpt_layers,
        kda_block_stride=kda_block_stride,
        kda_block_offset=kda_block_offset,
        effective_kda_gate_beta_fusion=effective_kda_gate_beta_fusion,
        effective_kda_norm_gate_fusion=effective_kda_norm_gate_fusion,
        effective_kda_causal_conv1d=effective_kda_causal_conv1d,
        effective_kda_fused_conv_l2norm=effective_kda_fused_conv_l2norm,
        effective_kda_conv_backend=effective_kda_conv_backend,
        effective_mla_attention_backend=effective_mla_attention_backend,
        effective_rmsnorm_backend=effective_rmsnorm_backend,
        world_size=world_size,
        global_gradient_accumulation_steps=global_gradient_accumulation_steps,
        lr_rewarmup_start_step=lr_rewarmup_start_step,
        lr_rewarmup_steps=lr_rewarmup_steps,
        ddp_bucket_mb=ddp_bucket_mb,
        curriculum_total_steps=curriculum_total_steps,
        fp32_grad_accum_storage=fp32_grad_accum_storage,
    )


def print_startup_summary(config: Any, opts: TrainOptions) -> None:
    """Print concise pre-model-build summary on rank 0 (full dump under LOG_VERBOSE=1)."""
    logical_geometry = opts.logical_geometry
    global_batch_size = opts.micro_batch_size * opts.global_gradient_accumulation_steps
    ddp_s = (
        f" (global={opts.global_gradient_accumulation_steps} across {opts.world_size} GPUs)"
        if opts.world_size > 1
        else ""
    )
    rw_s = (
        f", ReWarmup={opts.lr_rewarmup_steps}@{opts.lr_rewarmup_start_step}"
        if opts.lr_rewarmup_steps > 0 and opts.lr_rewarmup_start_step >= 0
        else ""
    )
    curr_s = (
        f", CurrSteps={opts.curriculum_total_steps}"
        if opts.curriculum_total_steps > 0 and opts.curriculum_total_steps != opts.max_steps
        else ""
    )
    sched_s = (
        f"{opts.lr_schedule}(decay={opts.lr_decay_steps or opts.lr_decay_frac},{opts.lr_decay_shape})"
        if opts.lr_schedule == "wsd"
        else str(opts.lr_schedule)
    )
    from speed.runtime.gpu_tier import detect_active_gpu_tier

    _gpu_det = detect_active_gpu_tier(opts.device)
    if _gpu_det is not None:
        _gp, _gi = _gpu_det
        log_rank0(
            f"🖥️  Hardware tier: {_gp.tier}({_gp.variant}) | {_gi['name']} "
            f"(CC {_gi['cc_major']}.{_gi['cc_minor']}, {_gi['sm_count']} SMs, {_gi['vram_gib']:.1f} GiB) | "
            f"rec_4k_mb={_gp.recommended_4k_micro_batch} | gpu_fp32_grad_pref={int(_gp.prefer_gpu_fp32_grad_accum)}"
        )
    log_rank0(
        f"🔧 Config: Steps={opts.max_steps}{curr_s} | "
        f"MicroBatch={opts.micro_batch_size}, GradAccum={opts.gradient_accumulation_steps}{ddp_s} | "
        f"GlobalBatch={global_batch_size} ({opts.tokens_per_step:,} tok/step) | "
        f"LR={opts.learning_rate}->{opts.min_lr} {sched_s} Warmup={opts.warmup_steps}{rw_s} "
        f"Clip={opts.grad_clip_norm} | FP32GradFlush={opts.fp32_grad_flush_interval}"
    )
    log_rank0(format_architecture_summary(config, kda_layers=opts.kda_layers, mla_layers=opts.mla_layers))
    log_rank0(
        f"🧠 Stack: chunk={logical_geometry.chunk_real_tokens} (pos={logical_geometry.chunk_model_positions}) "
        f"x{logical_geometry.chunks} -> logical={logical_geometry.total_real_tokens} | "
        f"dtype={opts.model_dtype_label} fp8={int(bool(config.fp8_enabled))}({config.fp8_recipe}/{config.fp8_format}) | "
        f"rmsnorm={opts.effective_rmsnorm_backend} | loss={config.loss_backend} | "
        f"mtp=d{config.mtp_depth}(w={config.mtp_loss_weight}) | vocab={config.vocab_size}"
    )
    curr_sampling = str(getattr(config, "curriculum_source_sampling", "weighted")).strip().lower()
    curr_bounds = [
        float(x.strip())
        for x in str(getattr(config, "curriculum_boundary_fracs", "0.75")).split(",")
        if x.strip()
    ]
    curr_trans = float(getattr(config, "curriculum_transition_frac", 0.05))
    edges = [0.0, *curr_bounds, 1.0]
    phase_names = ("MAIN", "ANNEAL") if len(edges) - 1 == 2 else ("NL", "CODE", "MATH", "ANNEAL")
    phase_strs = []
    cum_mix = [0.0, 0.0, 0.0]
    for p_idx in range(len(edges) - 1):
        dur = edges[p_idx + 1] - edges[p_idx]
        w_raw = parse_csv_floats(
            getattr(config, f"curriculum_phase{p_idx}_weights"),
            3,
            f"CURRICULUM_PHASE{p_idx}_WEIGHTS",
        )
        w_sum = sum(w_raw)
        w_norm = [v / w_sum for v in w_raw]
        for g in range(3):
            cum_mix[g] += dur * w_norm[g]
        f_raw = parse_csv_floats(
            getattr(config, f"curriculum_phase{p_idx}_fim"),
            3,
            f"CURRICULUM_PHASE{p_idx}_FIM",
        )
        pname = phase_names[p_idx] if p_idx < len(phase_names) else f"P{p_idx}"
        phase_strs.append(
            f"P{p_idx}({pname}) {int(round(edges[p_idx]*100))}-{int(round(edges[p_idx+1]*100))}% "
            f"W(c/n/m)={int(round(w_norm[0]*100))}/{int(round(w_norm[1]*100))}/{int(round(w_norm[2]*100))} "
            f"FIM={f_raw[0]:.2f}/{f_raw[1]:.2f}/{f_raw[2]:.2f}"
        )
    ramp_tag = f", ramp={curr_trans*100:.1f}%" if curr_trans > 0.0 else ", ramp=hard"
    log_rank0(
        f"📚 Curriculum [{curr_sampling}{ramp_tag}] (cum code/NL/math="
        f"{cum_mix[0]*100:.1f}%/{cum_mix[1]*100:.1f}%/{cum_mix[2]*100:.1f}%): "
        + " | ".join(phase_strs)
    )
    _rp_summary = getattr(config, "recompute_plan_summary", None)
    if isinstance(_rp_summary, dict):
        log_rank0(
            "🧮 Recompute planner: "
            f"budget={_rp_summary.get('budget_gib')}GiB (frac={_rp_summary.get('budget_frac')}) | "
            f"est_peak={_rp_summary.get('est_peak_gib')}GiB | "
            f"gdn2_tiers={_rp_summary.get('trunk_gdn2_tiers')} | "
            f"outer_save_o={_rp_summary.get('outer_save_o_count')} | "
            f"mtp={_rp_summary.get('mtp_tier')} | "
            f"fp8_mlp_outer_ckpt={_rp_summary.get('fp8_mlp_outer_ckpt_count')} | "
            f"mla_recomp_prefix={_rp_summary.get('mla_recompute_prefix')}"
        )

    # Full detailed startup dump gated behind LOG_VERBOSE=1
    log_verbose(
        "🧠 Logical context: "
        f"total_model_pos={logical_geometry.total_model_positions} | "
        f"total_real_tok={logical_geometry.total_real_tokens} | "
        f"physical_chunk_model_pos={logical_geometry.chunk_model_positions} | "
        f"physical_chunk_real_tok={logical_geometry.chunk_real_tokens} | "
        f"chunks={logical_geometry.chunks} | "
        f"history_model_pos={logical_geometry.history_model_positions} | "
        f"tbptt={'detached-chunk' if opts.logical_context_enabled else 'single-chunk'} | "
        f"remote_top_m={int(getattr(config, 'landmark_remote_top_m', 0))} | "
        f"remote_route_tile={int(getattr(config, 'landmark_remote_route_tile', 16))}"
    )
    log_verbose(
        f"🧠 Attention: Kimi Linear hybrid={config.kimi_linear_enabled} | GDN2={opts.kda_layers} | MLA={opts.mla_layers} | "
        f"layers={config.n_layer} | n_head={config.n_head} | n_embd={config.n_embd} | "
        f"gdn2_head_dim={config.gdn2_head_dim} | gdn2_conv={config.kda_short_conv_kernel_size} | "
        f"rmsnorm={opts.effective_rmsnorm_backend} | "
        f"activation_ckpt={config.activation_checkpoint_mode} | "
        f"gdn2_block_ckpt={opts.kda_block_ckpt_layers}/{opts.kda_layers} | "
        f"gdn2_ckpt_scope={config.kda_checkpoint_scope} | "
        f"gdn2_block_stride={opts.kda_block_stride} | gdn2_block_offset={opts.kda_block_offset} | "
        f"mla_attn_backend={config.mla_attention_backend} | mla_attn_effective={opts.effective_mla_attention_backend} | "
        f"landmark={config.landmark_enabled}/{config.landmark_backend}/block{config.landmark_block_size} | "
        f"gated_attn={config.gated_attention_enabled} | gate={config.gated_attention_position}/"
        f"{config.gated_attention_granularity}/head_specific={config.gated_attention_head_specific}/"
        f"{config.gated_attention_activation} | "
        f"mla_nope={config.mla_use_nope} | mla_kv_rank={config.mla_kv_rank} | mla_q_rank={config.mla_q_rank} | "
        f"mla_qk_nope={config.mla_qk_nope_head_dim} | mla_qk_extra={config.mla_qk_rope_head_dim} | mla_v_dim={config.mla_v_head_dim}"
    )
    log_verbose(
        f"🔗 Weight tying: {config.tie_embeddings} | init_std={config.init_std} | "
        f"Vocab={config.vocab_size_requested}->{config.vocab_size} (multiple={config.vocab_size_multiple}) | "
        f"Loss backend={config.loss_backend} | fallback chunk={config.lm_head_chunk_size}"
    )
    log_verbose(
        f"🧩 FIM fixed: enabled=True | loss_mode={config.fim_loss_mode} | score_eos={config.fim_score_eos} | "
        f"tokens={config.fim_prefix_token},{config.fim_suffix_token},{config.fim_middle_token}"
    )
    log_verbose(
        f"🔭 MTP: enabled={config.mtp_enabled} | depth={config.mtp_depth} | "
        f"weight={config.mtp_loss_weight} | chain_mask={config.mtp_chain_mask} | "
        f"boundary_mask={config.mtp_boundary_mask} | compile={config.mtp_compile} | "
        f"checkpoint_block={config.mtp_checkpoint_block} | pad_to_multiple={config.mtp_pad_to_multiple} | "
        f"debug_validate_idx={config.mtp_debug_validate_idx} | shared_embedding=True | shared_lm_head=True"
    )
    log_verbose(
        f"🧱 MLA checkpoint: block={bool(getattr(config, 'mla_block_checkpoint', True))} | "
        f"MLA layers={opts.mla_layers}"
    )
    log_verbose(
        f"🔢 Transformer Engine: available={USE_TE} | version={TE_VERSION} | "
        f"FP8={config.fp8_enabled} | recipe={config.fp8_recipe}/{config.fp8_format} | "
        f"scope={config.fp8_scope} | cache_weights={config.fp8_cache_weights} | "
        f"include_mtp={config.fp8_include_mtp} | RMSNorm={opts.effective_rmsnorm_backend}"
    )
    log_verbose(
        "⚡ Active dataflow: "
        f"mixer=GDN2 | precision={'TE_FP8' if config.fp8_enabled else opts.model_dtype_label} | "
        f"muon_schedule={os.environ.get('MUON_MATRIX_SCHEDULE', 'production')}/group={R22_MUON_GROUP_SIZE}(max_min_dim={R22_MUON_GROUP_MAX_MIN_DIM}) | "
        f"grouped_muon={'on' if R22_MUON_GROUP_SIZE > 1 else 'off'}"
    )
    log_verbose(
        f"🧬 Fusion islands: MLP={config.fused_mlp_enabled}:{config.fused_mlp_backend} | "
        f"MLA_QK_RoPE_pack={config.mla_fuse_qkv_rope_pack} | "
        f"MLA_gate_o_proj={config.mla_fuse_gate_o_proj}"
    )
    log_verbose(
        f"🧱 DenseMLP compile: enabled={opts.compile_dense_mlp} | "
        f"include_mtp={opts.compile_dense_mlp_include_mtp} | fullgraph={opts.compile_dense_mlp_fullgraph} | "
        f"fp8_policy={opts.compile_dense_mlp_fp8_policy} | "
        f"fp8_attn_compile={opts.compile_fp8_attention_linears}:{opts.compile_fp8_attention_scope}"
    )
    log_verbose(f"📦 Global Batch Size = {global_batch_size}")


def verify_model_layout_and_contract(model: Any, config: Any, opts: TrainOptions) -> None:
    """Verify the 24-linear / 8-MLA layout and log the Kimi Linear shape contract under LOG_VERBOSE=1."""
    actual_kda = sum(1 for block in model.transformer.h if getattr(block.attn, "attention_kind", "") == "kda")
    actual_gdn2 = sum(1 for block in model.transformer.h if getattr(block.attn, "attention_kind", "") == "gdn2")
    actual_mla = sum(1 for block in model.transformer.h if getattr(block.attn, "attention_kind", "") == "native_mla")
    actual_linear = actual_gdn2 if opts.use_gdn2 else actual_kda
    linear_label = "GDN2" if opts.use_gdn2 else "KDA"
    if (actual_linear, actual_mla) != (24, 8):
        raise RuntimeError(
            f"Production attention layout mismatch: actual {linear_label}/MLA={actual_linear}/{actual_mla}, expected 24/8"
        )
    log_verbose(f"🧠 Actual attention layers: {linear_label}={actual_linear} | Native-MLA={actual_mla} / {config.n_layer}")
    log_verbose(f"🧱 Actual FFN layers: DenseMLP={config.n_layer} / {config.n_layer}")
    if opts.use_gdn2:
        if str(opts.device).startswith("cuda"):
            from speed.gdn2.triton.chunk_gdn2 import FLA_GDN2_IMPORT_ERROR, USE_FLA_GDN2
            if not USE_FLA_GDN2:
                raise RuntimeError(
                    f"GDN2 startup requires fla-core GDN-2 kernels on CUDA, "
                    f"but USE_FLA_GDN2=False ({FLA_GDN2_IMPORT_ERROR})"
                )
        gdn2_v_dim = int(config.gdn2_head_dim * config.gdn2_expand_v)
        gdn2_v_heads = int(config.gdn2_num_v_heads or config.n_head)
        log_verbose(
            "🔬 Kimi Linear shape contract: "
            f"GDN2 q/k=[B,T,{config.n_head},{config.gdn2_head_dim}], v=[B,T,{gdn2_v_heads},{gdn2_v_dim}], "
            f"state=[B,{gdn2_v_heads},{config.gdn2_head_dim},{gdn2_v_dim}], "
            f"bw_rank={int(getattr(config, 'gdn2_bw_rank', 0))}, fused={config.gdn2_fused}, "
            f"fuse_in_norm={config.gdn2_fuse_in_norm} | "
            f"MLA q=[B,T,{config.n_head},{config.mla_qk_nope_head_dim + config.mla_qk_rope_head_dim}], "
            f"compressed_kv=[B,T,{config.mla_kv_rank}], "
            f"k_extra=[B,T,1,{config.mla_qk_rope_head_dim}], "
            f"v=[B,T,{config.n_head},{config.mla_v_head_dim}], NoPE={config.mla_use_nope}, "
            f"SDPA_G1_gate={'[B,T,H,Dv]' if config.gated_attention_granularity == 'elementwise' and config.gated_attention_head_specific else '[broadcast]'} "
            f"fused_into_query_side_projection=True"
        )
    else:
        log_verbose(
            "🔬 Kimi Linear shape contract: "
            f"KDA q/k/v=[B,T,{config.n_head},{config.kda_head_dim}], state=[B,{config.n_head},{config.kda_head_dim},{config.kda_head_dim}] | "
            f"MLA q=[B,T,{config.n_head},{config.mla_qk_nope_head_dim + config.mla_qk_rope_head_dim}], "
            f"compressed_kv=[B,T,{config.mla_kv_rank}], "
            f"k_extra=[B,T,1,{config.mla_qk_rope_head_dim}], "
            f"v=[B,T,{config.n_head},{config.mla_v_head_dim}], NoPE={config.mla_use_nope}, "
            f"SDPA_G1_gate={'[B,T,H,Dv]' if config.gated_attention_granularity == 'elementwise' and config.gated_attention_head_specific else '[broadcast]'} "
            f"fused_into_query_side_projection=True"
        )


def log_post_optimization_summary(
    model: Any, config: Any, opts: TrainOptions, opt_summary: dict[str, Any]
) -> None:
    """Log active precision backend and HISA status under LOG_VERBOSE=1."""
    del opt_summary
    active_precision_backend = "TE_FP8" if bool(config.fp8_enabled) else "BF16"
    padded_te_linears = int(getattr(model, "_te_fp8_padded_linear_count", 0))
    if not bool(getattr(config, "hisa_enabled", False)):
        hisa_status = "disabled"
    elif opts.hisa_prune_active:
        hisa_status = (
            f"fine_token_top_k={int(config.hisa_token_top_k)} "
            f"(block_top_m={int(config.hisa_block_top_m)}, route_tile={int(config.landmark_remote_route_tile)})"
        )
    else:
        hisa_status = (
            f"coarse_block_only (token_prune=inactive, block_top_m={int(config.hisa_block_top_m)}, "
            f"token_top_k={int(config.hisa_token_top_k)}, route_tile={int(config.landmark_remote_route_tile)})"
        )
    log_verbose(
        f"🎯 Active precision backend: {active_precision_backend} | "
        f"fp8_mlp_checkpoint={getattr(config, 'fp8_mlp_checkpoint', 'auto')} | "
        f"padded_te_linears={padded_te_linears} | "
        f"HISA={hisa_status}"
    )


def select_loss_backend(config: Any, device: str) -> Any:
    """Build optional Liger FLCE module and log selected loss backend under LOG_VERBOSE=1."""
    liger_flce_loss = build_liger_flce_loss(ignore_index=-1)
    if config.loss_backend == "liger" and liger_flce_loss is not None:
        liger_flce_loss = liger_flce_loss.to(device)
        log_verbose("🧩 Loss selected: Liger FusedLinearCrossEntropyLoss.")
    elif config.loss_backend == "fused_chunked" and USE_FUSED_CHUNKED_CE:
        log_verbose(
            "🧩 Loss selected: Fused Chunked Linear CE (zero-atomic cuBLAS + Triton) | "
            f"chunk_size={FUSED_CHUNKED_CE_CHUNK_SIZE} | "
            f"triton={FUSED_CHUNKED_CE_TRITON_AVAILABLE} | "
            f"fuse_main_mtp={CUTCE_FUSE_MAIN_MTP}."
        )
    elif config.loss_backend == "cut" and USE_CUT_CE:
        log_verbose(
            "🧩 Loss selected: Cut Cross Entropy "
            f"version={CUT_CE_VERSION} | impl={CUTCE_IMPL} | filter_eps={CUTCE_FILTER_EPS} | "
            f"sm120_static={CUTCE_SM120_STATIC_TUNED}:{CUTCE_SM120_STATIC_TUNING_ID} | "
            f"fuse_main_mtp={CUTCE_FUSE_MAIN_MTP}."
        )
    else:
        log_verbose("🧩 Loss selected: safe eager chunked CE outside torch.compile.")
    return liger_flce_loss


def verify_and_log_model_stats(model: Any, config: Any, opts: TrainOptions) -> None:
    """Verify production parameter-count bounds and log consolidated storage stats."""
    from speed.runtime_contracts import production_parameter_bounds

    n_params = sum(p.numel() for p in model.parameters())
    if not opts.use_gdn2:
        contract_low, contract_high = production_parameter_bounds(
            model.transformer.wte.num_embeddings,
            model.transformer.wte.embedding_dim,
            model.lm_head.weight is model.transformer.wte.weight,
        )
        if not (contract_low <= n_params <= contract_high):
            raise RuntimeError(
                f"Production parameter-count contract failed: {n_params:,} is outside "
                f"[{contract_low:,}, {contract_high:,}]"
            )

    eff_remote_top_m = effective_remote_top_m(
        config.hisa_enabled,
        config.hisa_block_top_m,
        int(getattr(config, "landmark_remote_top_m", 0)),
    )
    if int(getattr(config, "landmark_remote_top_m", 0)) == 0:
        remote_backend_tag = "exact"
    elif opts.hisa_prune_active:
        remote_backend_tag = (
            f"hisa_blocks{config.hisa_block_top_m}_tokens{config.hisa_token_top_k}_"
            f"tile{config.landmark_remote_route_tile}"
        )
    else:
        remote_backend_tag = (
            f"sparse_top{eff_remote_top_m}_"
            f"tile{int(config.landmark_remote_route_tile)}"
        )
    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    param_dtype_counts: dict[str, int] = {}
    for p in model.parameters():
        key = str(p.dtype).replace("torch.", "")
        param_dtype_counts[key] = param_dtype_counts.get(key, 0) + p.numel()
    param_dtype_s = ", ".join(f"{k}:{v / 1e6:.2f}M" for k, v in sorted(param_dtype_counts.items()))
    log_rank0(f"📏 Model: {n_params / 1e6:.2f}M params ({param_bytes / 1024**3:.2f}GB: {param_dtype_s})")
    log_verbose(
        "Performance backends | landmark_bwd=" + os.environ.get("LANDMARK_BWD_IMPL", "split")
        + f" | landmark_remote={remote_backend_tag}"
        + f" | cutce_dense_ignore={CUTCE_DENSE_IGNORE} | filter_eps={CUTCE_FILTER_EPS}"
        + " | mixer=gdn2"
    )
    with torch.no_grad():
        emb_std = model.transformer.wte.weight.detach().float().std().item()
        emb_absmax = model.transformer.wte.weight.detach().float().abs().max().item()
        log_verbose(f"🔎 Embedding/lm_head stats before load: std={emb_std:.5f} | absmax={emb_absmax:.5f}")


def verify_post_load_embedding_stats(model: Any) -> None:
    """Verify tied embedding weight scale after checkpoint resume or warmstart."""
    with torch.no_grad():
        emb_std = model.transformer.wte.weight.detach().float().std().item()
        emb_absmax = model.transformer.wte.weight.detach().float().abs().max().item()
        log_verbose(f"🔎 Embedding/lm_head stats after load: std={emb_std:.5f} | absmax={emb_absmax:.5f}")
        if emb_std > 0.10:
            raise RuntimeError(
                f"Embedding std is too large for tied lm_head: std={emb_std:.5f}. "
                "This usually means an old untied checkpoint or bad initialization was loaded."
            )


def print_training_start_banner(config: Any, opts: TrainOptions, *, use_mtp_compile: bool) -> None:
    """Print the concise training-start banner (detailed legacy telemetry under LOG_VERBOSE=1)."""
    log_rank0(
        f"🚀 Training Started | log_every={opts.log_interval} steps | "
        f"{opts.tokens_per_step:,} tok/step"
    )
    linear_tag = "GDN2" if opts.use_gdn2 else "KDA"
    log_verbose(
        f"📊 Logging: every {opts.log_interval} optimizer steps | "
        f"tokens/step={opts.tokens_per_step:,} | micro_batch={opts.micro_batch_size} | "
        f"grad_accum={opts.gradient_accumulation_steps} (global={opts.global_gradient_accumulation_steps}) | "
        f"attn=KimiLinear({linear_tag}={opts.kda_layers}, MLA={opts.mla_layers}, heads={config.n_head}, "
        f"rmsnorm={opts.effective_rmsnorm_backend}, "
        f"activation_ckpt={config.activation_checkpoint_mode}, "
        f"block_ckpt={opts.kda_block_ckpt_layers}/{opts.kda_layers}, "
        f"ckpt_scope={config.kda_checkpoint_scope}, "
        f"mla_attn={opts.effective_mla_attention_backend}, "
        f"mla_kv_rank={config.mla_kv_rank}, mla_nope={config.mla_use_nope}, "
        f"gated_attn={config.gated_attention_enabled}:{config.gated_attention_granularity}:"
        f"head_specific={config.gated_attention_head_specific}) | "
        f"mtp=enabled:{config.mtp_enabled},depth:{config.mtp_depth},weight:{config.mtp_loss_weight},"
        f"compile:{use_mtp_compile},ckpt:{config.mtp_checkpoint_block} | "
        f"optimizer=Muon+Lion8bitAux | fim_loss_mode={config.fim_loss_mode} | loss_backend={config.loss_backend} | "
        f"fallback_chunk={config.lm_head_chunk_size} | pin_memory={opts.pin_memory} | "
        f"non_blocking_transfer={opts.non_blocking_transfer} | "
        f"ckpt_reentrant={CHECKPOINT_USE_REENTRANT} | "
        f"ckpt_determinism={CHECKPOINT_DETERMINISM_CHECK} | "
        f"ckpt_preserve_rng={CHECKPOINT_PRESERVE_RNG_STATE} | "
        f"dataloader_workers={opts.dataloader_num_workers} | "
        f"prefetch={opts.dataloader_prefetch_factor if opts.dataloader_num_workers > 0 else 0} | "
        f"persistent_workers={opts.dataloader_persistent_workers if opts.dataloader_num_workers > 0 else False} | "
        f"compile_granularity={opts.torch_compile_granularity if opts.use_torch_compile else 'off'} | "
        f"compile_dynamic={opts.use_compile_dynamic if opts.use_torch_compile else False} | "
        f"compile_disable_lru_cache={opts.disable_compile_lru_cache if opts.use_torch_compile else False} | "
        f"compile_cudagraphs={opts.use_compile_cudagraphs if opts.use_torch_compile else False} | "
        f"compile_max_autotune={opts.use_compile_max_autotune if opts.use_torch_compile else False} | "
        f"te_cuda_graph={opts.use_cuda_graph_model}:warmup={opts.cuda_graph_warmup_iters if opts.use_cuda_graph_model else 0}:"
        f"cache_quantized_params={opts.cuda_graph_cache_quantized_params}:"
        f"mtp_cutce={opts.use_cuda_graph_mtp_cutce}"
    )
