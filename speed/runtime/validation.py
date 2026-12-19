"""Training configuration validation, backend resolution, and startup summary banners."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import torch

from speed.fp8 import TE_IMPORT_ERROR, TE_VERSION, USE_TE
from speed.kda import (
    CAUSAL_CONV1D_IMPORT_ERROR,
    FLA_BACKEND_DISPATCH_DISABLED,
    FLA_CONV_IMPORT_ERROR,
    FLA_KDA_API_SIGNATURE,
    FLA_KDA_IMPORT_ERROR,
    FLA_KDA_SUPPORTS_DISABLE_RECOMPUTE,
    FLA_KDA_SUPPORTS_GATE_BETA_FUSION,
    FLA_KDA_SUPPORTS_PRECOMPUTED_QK_NORM,
    FLA_KDA_TILELANG_AVAILABLE,
    FLA_KDA_TILELANG_ERROR,
    FLA_PACKAGE_VERSIONS,
    FLA_TILELANG_ENABLED,
    KDAPrecisionConfig,
    KDA_FUSED_CONV_L2NORM_IMPORT_ERROR,
    KDA_FUSED_CONV_L2NORM_TUNING_ID,
    MAX_FUSED_NORM_GATE_COLS,
    USE_CAUSAL_CONV1D,
    USE_FLA_CONV,
    USE_FLA_KDA,
    USE_KDA_FUSED_CONV_L2NORM_D128,
    _BWD_BT,
    _BWD_WARPS,
    _KDA_LOGICAL_A_MEMO,
    _KDA_LOGICAL_FUSED_CONV,
    _R26_KDA_MEMO_RECOMPUTE_LAYERS,
    _R29_SPLIT_CONV_BWD,
    attach_kda_precision_to_config,
    is_kimi_kda_layer,
)
from speed.logical_context import LogicalContextGeometry
from speed.loop2 import _loop_validate_config, format_loop_architecture_summary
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
    FLASH_ATTN_IMPORT_ERROR,
    USE_FLASH_ATTN,
    _effective_remote_top_m,
    _hisa_token_prune_active,
    _validate_sparse_remote_cuda_once,
    normalize_gated_attention_config,
)
from speed.nvfp4 import (
    _R22_FP4_WEIGHT_PREFETCH,
    _R26_EPHEMERAL_MLP_FC2_INPUT,
    _R26_EPHEMERAL_MLP_Q_LN,
    _R26_RECOMPUTE_KDA_O_INPUT,
    _R28_KDA_O_WGRAD_ONLY,
    _R28_MLA_MLP_OUTER_CHECKPOINT,
    _R29_FUSED_FC1_SILU_FP4,
    _WGRAD_LANES,
    _use_sm120_fp4,
)
from speed.optim import R22_MUON_GROUP_MAX_MIN_DIM, R22_MUON_GROUP_SIZE
from speed.rmsnorm import (
    TE_RMSNORM_BACKEND,
    resolve_effective_rmsnorm_backend,
    validate_rmsnorm_backend,
)
from speed.runtime.bootstrap import PINNED_TRITON_VERSION, validate_triton_version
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


def validate_training_config(config: Any, *, long_train: bool) -> TrainOptions:
    """Validate production invariants, backend requirements, and runtime controls."""
    attach_kda_precision_to_config(config, KDAPrecisionConfig.from_env_and_config(config))
    use_gdn2 = str(getattr(config, "kda_mixer", "gdn2")).lower() == "gdn2"
    _loop_validate_config(config, uses_sm120_fp4=_use_sm120_fp4(config))

    production_locked_config = (
        int(config.bnb_min_8bit_size), float(config.init_std),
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
        int(config.landmark_block_size), int(config.training_real_context_size),
        int(config.mtp_pad_to_multiple),
    )
    if production_locked_config != (
        4096, 0.02, 128, 65536, 65536, True, True, True,
        512, 0.10, 0.40, "<|fim_prefix|>",
        "<|fim_suffix|>", "<|fim_middle|>",
        50.0, 4, True, True, "dao", 256, 256, 48, 16, 64,
        False, False, "mlp_mla_kda_qkv_o",
        True, "triton", 64, 16128, 16384,
    ):
        raise RuntimeError(f"Production config drifted: {production_locked_config}")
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
    if not use_gdn2:
        if config.kda_require_fla:
            if not config.kda_use_fla:
                raise RuntimeError("KDA_REQUIRE_FLA=1 conflicts with KDA_USE_FLA=0")
            if not USE_FLA_KDA:
                raise RuntimeError(f"KDA_REQUIRE_FLA=1 but fla-core KDA import failed: {FLA_KDA_IMPORT_ERROR}")
        if config.kda_require_gate_beta_fusion:
            if not config.kda_fuse_gate_beta:
                raise RuntimeError("KDA_REQUIRE_GATE_BETA_FUSION=1 conflicts with KDA_FUSE_GATE_BETA=0")
            if not (USE_FLA_KDA and FLA_KDA_SUPPORTS_GATE_BETA_FUSION):
                raise RuntimeError(
                    "KDA_REQUIRE_GATE_BETA_FUSION=1 but chunk_kda does not expose the required "
                    f"explicit API; observed signature chain: {FLA_KDA_API_SIGNATURE}"
                )
        if config.kda_require_disable_recompute:
            if not config.kda_disable_internal_recompute:
                raise RuntimeError("KDA_REQUIRE_DISABLE_RECOMPUTE=1 requires KDA_DISABLE_INTERNAL_RECOMPUTE=1")
            if not FLA_KDA_SUPPORTS_DISABLE_RECOMPUTE:
                raise RuntimeError("KDA_REQUIRE_DISABLE_RECOMPUTE=1 but chunk_kda lacks disable_recompute")
        if config.fla_require_tilelang:
            if FLA_BACKEND_DISPATCH_DISABLED:
                raise RuntimeError("FLA_REQUIRE_TILELANG=1 conflicts with FLA_DISABLE_BACKEND_DISPATCH=1")
            if not FLA_TILELANG_ENABLED:
                raise RuntimeError("FLA_REQUIRE_TILELANG=1 conflicts with FLA_TILELANG=0")
            if FLA_PACKAGE_VERSIONS.get("tilelang") is None:
                raise RuntimeError("FLA_REQUIRE_TILELANG=1 but the tilelang distribution is not installed")
            if not FLA_KDA_TILELANG_AVAILABLE:
                raise RuntimeError(
                    "FLA_REQUIRE_TILELANG=1 but FLA reports the KDA TileLang backend unavailable; "
                    f"detail={FLA_KDA_TILELANG_ERROR!r}. Check CUDA_HOME and nvcc."
                )

    print(
        "Strict backend requirements: "
        f"mixer={'gdn2' if use_gdn2 else 'kda'} | "
        f"kda_fla={config.kda_require_fla and not use_gdn2} | "
        f"gate_beta_fusion={config.kda_require_gate_beta_fusion and not use_gdn2} | "
        f"tilelang={config.fla_require_tilelang and not use_gdn2} | "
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
    if not use_gdn2:
        if config.kda_require_fused_conv_l2norm_d128 and not config.kda_fused_conv_l2norm_d128:
            raise RuntimeError(
                "KDA_REQUIRE_FUSED_CONV_L2NORM_D128=1 requires KDA_FUSED_CONV_L2NORM_D128=1"
            )
        if config.kda_fused_conv_l2norm_d128:
            if not USE_KDA_FUSED_CONV_L2NORM_D128:
                raise RuntimeError(
                    "KDA_FUSED_CONV_L2NORM_D128=1 but the operator import failed: "
                    f"{KDA_FUSED_CONV_L2NORM_IMPORT_ERROR}"
                )
            expected = {
                "block_size": 16384,
                "n_head": 20,
                "kda_head_dim": 128,
                "kda_short_conv_kernel_size": 4,
            }
            mismatches = [
                f"{name}={getattr(config, name)!r} (expected {value!r})"
                for name, value in expected.items()
                if getattr(config, name) != value
            ]
            if mismatches:
                raise RuntimeError(
                    "Fused KDA conv+L2Norm production-shape mismatch: " + "; ".join(mismatches)
                )
            if not str(device).startswith("cuda") or model_dtype != torch.bfloat16:
                raise RuntimeError("Fused KDA conv+L2Norm requires CUDA BF16 training")
            if not config.kda_use_fla or not USE_FLA_KDA:
                raise RuntimeError("Fused KDA conv+L2Norm requires the FLA KDA core")
            if not FLA_KDA_SUPPORTS_PRECOMPUTED_QK_NORM:
                raise RuntimeError(
                    "Fused KDA conv+L2Norm requires explicit FLA q_rstd_precomputed/"
                    "k_rstd_precomputed support so FP32 KDA gradients are normalized before casting"
                )
            if config.kda_conv_backend not in ("dao", "auto") or not USE_CAUSAL_CONV1D:
                raise RuntimeError(
                    "Fused KDA conv+L2Norm backward requires KDA_CONV_BACKEND=dao/auto "
                    "and the Dao causal-conv1d extension"
                )
            print(
                "Verified fused KDA conv+L2Norm operator: "
                f"{KDA_FUSED_CONV_L2NORM_TUNING_ID}"
            )
    if config.mla_attention_backend not in ("flash", "sdpa", "auto"):
        raise RuntimeError("MLA_ATTENTION_BACKEND must be one of: flash, sdpa, auto")
    if config.landmark_enabled:
        if config.landmark_backend not in ("triton", "reference"):
            raise RuntimeError("LANDMARK_BACKEND must be one of: triton, reference")
        if int(config.block_size) % int(config.landmark_block_size):
            raise RuntimeError("BLOCK_SIZE must be divisible by LANDMARK_BLOCK_SIZE")
        if int(config.training_real_context_size) != 16128:
            raise RuntimeError(
                f"Production Landmark geometry drifted: real_context={config.training_real_context_size}"
            )
        if config.landmark_backend != "triton":
            raise RuntimeError("Production Landmark training requires LANDMARK_BACKEND=triton")
    if config.hisa_enabled:
        from speed.landmark.hisa_training import validate_hisa_config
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
        if not USE_FLASH_ATTN:
            raise RuntimeError(f"MLA_ATTENTION_BACKEND=flash requested but flash-attn is unavailable: {FLASH_ATTN_IMPORT_ERROR}")
        mla_q_head_dim = int(config.mla_qk_nope_head_dim) + int(config.mla_qk_rope_head_dim)
        if int(config.mla_v_head_dim) != mla_q_head_dim:
            raise RuntimeError(
                "MLA_ATTENTION_BACKEND=flash requires MLA_V_HEAD_DIM == "
                f"MLA_QK_NOPE_HEAD_DIM + MLA_QK_ROPE_HEAD_DIM ({config.mla_v_head_dim} != {mla_q_head_dim})"
            )
    if config.kimi_linear_enabled and (not use_gdn2) and device.startswith("cuda"):
        if config.kda_conv_backend == "fla" and not USE_FLA_CONV:
            raise RuntimeError(f"KDA_CONV_BACKEND=fla requested but fla-core causal_conv1d is unavailable: {FLA_CONV_IMPORT_ERROR}")
        if config.kda_conv_backend == "dao" and not USE_CAUSAL_CONV1D:
            raise RuntimeError(f"KDA_CONV_BACKEND=dao requested but Dao causal-conv1d is unavailable: {CAUSAL_CONV1D_IMPORT_ERROR}")
    if bool(getattr(config, "kda_disable_internal_recompute", False)) and not FLA_KDA_SUPPORTS_DISABLE_RECOMPUTE:
        print(
            "⚠️ KDA_DISABLE_INTERNAL_RECOMPUTE=1 requested, but installed flash-linear-attention "
            "does not expose chunk_kda(disable_recompute=...). Keeping FLA internal recompute enabled."
        )
    if bool(getattr(config, "kda_fuse_gate_beta", True)) and USE_FLA_KDA and not FLA_KDA_SUPPORTS_GATE_BETA_FUSION:
        print(
            "⚠️ Installed flash-linear-attention lacks KDA in-kernel gate/beta fusion; "
            "raw gate/beta are being precomputed in PyTorch. Upgrade FLA for lower memory/overhead."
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
    gradient_accumulation_steps = int(os.environ.get("GRAD_ACCUM_STEPS", "32"))
    max_steps = int(os.environ.get("MAX_STEPS", "50"))
    warmup_steps = int(os.environ.get("WARMUP_STEPS", "10"))
    checkpoint_interval = int(os.environ.get("CHECKPOINT_INTERVAL", "25"))
    save_final_checkpoint = os.environ.get("SAVE_FINAL_CHECKPOINT", "1") == "1"
    log_interval = int(os.environ.get("LOG_INTERVAL", "10"))
    learning_rate = float(os.environ.get("LEARNING_RATE", "1e-4"))
    min_lr = float(os.environ.get("MIN_LR", "1e-5"))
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
        if micro_batch_size != 1:
            raise RuntimeError("Logical-context training is qualified only for MICRO_BATCH_SIZE=1")
        if not bool(config.landmark_enabled) or config.landmark_backend != "triton":
            raise RuntimeError("Logical-context training requires exact Triton Landmark Attention")
        if not bool(config.mla_use_nope):
            raise RuntimeError("Logical-context training currently requires MLA_USE_NOPE=1")
        if bool(config.hisa_enabled):
            from speed.landmark.hisa_training import validate_hisa_config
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
                from speed.landmark.hisa_training import validate_hisa_config
                validate_hisa_config(config)
            effective_top_m = _effective_remote_top_m(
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
            _validate_sparse_remote_cuda_once(
                top_m=effective_top_m, route_tile=remote_route_tile
            )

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
        if TE_VERSION != "2.17.1" or torch.cuda.get_device_capability() != (12, 0):
            raise RuntimeError(
                "CUDA_GRAPH_CACHE_QUANTIZED_PARAMS is restricted to the validated "
                f"TE 2.17.1 / SM120 experiment, got TE={TE_VERSION} "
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
    if not long_train and (dataloader_num_workers, dataloader_prefetch_factor) != (4, 4):
        raise RuntimeError("R17 requires dataloader workers/prefetch=4/4")
    if long_train and os.environ.get("LONG_TRAIN_EXACT_DATA", "1") == "1":
        if dataloader_num_workers < 1:
            raise RuntimeError("LONG_TRAIN_EXACT_DATA=1 requires at least one stateless data worker")
    dataloader_persistent_workers = os.environ.get("DATALOADER_PERSISTENT_WORKERS", "1") == "1"
    if dataloader_num_workers < 0:
        raise RuntimeError("DATALOADER_NUM_WORKERS must be >= 0")
    if use_compile_cudagraphs and config.activation_checkpoint_mode != "off":
        print(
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
    tokens_per_step = micro_batch_size * gradient_accumulation_steps * int(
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
    effective_kda_gate_beta_fusion = (
        bool(config.kda_fuse_gate_beta)
        and USE_FLA_KDA
        and FLA_KDA_SUPPORTS_GATE_BETA_FUSION
        and device.startswith("cuda")
    )
    effective_kda_norm_gate_fusion = (
        bool(config.kda_fuse_norm_gate)
        and device.startswith("cuda")
        and 0 < int(config.kda_head_dim) <= MAX_FUSED_NORM_GATE_COLS
    )
    effective_kda_causal_conv1d = (
        config.kda_conv_backend in ("dao", "auto")
        and bool(config.kda_use_causal_conv1d)
        and USE_CAUSAL_CONV1D
        and device.startswith("cuda")
        and int(config.kda_short_conv_kernel_size) in (2, 3, 4)
    )
    effective_kda_fused_conv_l2norm = (
        bool(getattr(config, "kda_fused_conv_l2norm_d128", False))
        and USE_KDA_FUSED_CONV_L2NORM_D128
        and device.startswith("cuda")
    )
    effective_kda_fla_conv = (
        config.kda_conv_backend in ("fla", "auto")
        and USE_FLA_CONV
        and device.startswith("cuda")
    )
    effective_kda_conv_backend = (
        "fla" if effective_kda_fla_conv
        else "dao" if effective_kda_causal_conv1d
        else "torch"
    )
    effective_mla_flash_attn = (
        config.mla_attention_backend in ("flash", "auto")
        and USE_FLASH_ATTN
        and device.startswith("cuda")
        and int(config.mla_v_head_dim) == int(config.mla_qk_nope_head_dim) + int(config.mla_qk_rope_head_dim)
    )
    effective_mla_attention_backend = (
        f"landmark_{config.landmark_backend}" if config.landmark_enabled
        else ("flash" if effective_mla_flash_attn else "sdpa")
    )
    max_rmsnorm_dim = max(int(config.n_embd), int(config.mla_kv_rank), int(config.mla_q_rank))
    effective_rmsnorm_backend = resolve_effective_rmsnorm_backend(
        fuse_rmsnorm=bool(config.fuse_rmsnorm),
        max_dim=max_rmsnorm_dim,
        device=device,
        backend=TE_RMSNORM_BACKEND,
        use_te=USE_TE,
    )
    hisa_prune_active = _hisa_token_prune_active(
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
    )


def print_startup_summary(config: Any, opts: TrainOptions) -> None:
    """Print pre-model-build configuration and backend summary banners."""
    logical_geometry = opts.logical_geometry
    print(
        f"🔧 Config: MicroBatch={opts.micro_batch_size}, "
        f"GradAccum={opts.gradient_accumulation_steps}, LR={opts.learning_rate}, MinLR={opts.min_lr}"
    )
    print(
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
    print(
        f"🧠 Attention: Kimi Linear hybrid={config.kimi_linear_enabled} | KDA={opts.kda_layers} | MLA={opts.mla_layers} | "
        f"layers={config.n_layer} | n_head={config.n_head} | n_embd={config.n_embd} | "
        f"kda_head_dim={config.kda_head_dim} | kda_conv={config.kda_short_conv_kernel_size} | kda_chunk={config.kda_chunk_size} | "
        f"kda_conv_backend={config.kda_conv_backend} | kda_conv_effective={opts.effective_kda_conv_backend} | "
        f"kda_dao_causal_conv1d={opts.effective_kda_causal_conv1d} | "
        f"kda_fused_conv_l2norm={opts.effective_kda_fused_conv_l2norm} | "
        f"kda_gate_beta_fuse={opts.effective_kda_gate_beta_fusion} | "
        f"kda_norm_gate_fuse={opts.effective_kda_norm_gate_fusion} | "
        f"kda_inner_recompute_disabled={bool(getattr(config, 'kda_disable_internal_recompute', False)) and FLA_KDA_SUPPORTS_DISABLE_RECOMPUTE} | "
        f"rmsnorm={opts.effective_rmsnorm_backend} | "
        f"activation_ckpt={config.activation_checkpoint_mode} | "
        f"kda_block_ckpt={opts.kda_block_ckpt_layers}/{opts.kda_layers} | "
        f"kda_ckpt_scope={config.kda_checkpoint_scope} | "
        f"kda_block_stride={opts.kda_block_stride} | kda_block_offset={opts.kda_block_offset} | "
        f"kda_strided_uncheckpointed={config.kda_strided_uncheckpointed} | "
        f"mla_attn_backend={config.mla_attention_backend} | mla_attn_effective={opts.effective_mla_attention_backend} | "
        f"landmark={config.landmark_enabled}/{config.landmark_backend}/block{config.landmark_block_size} | "
        f"chunk_real_ctx={config.training_real_context_size}/chunk_model_pos={config.block_size} | "
        f"logical_real_ctx={config.logical_real_context_size}/logical_model_pos={config.logical_context_size} | "
        f"gated_attn={config.gated_attention_enabled} | gate={config.gated_attention_position}/"
        f"{config.gated_attention_granularity}/head_specific={config.gated_attention_head_specific}/"
        f"{config.gated_attention_activation} | "
        f"mla_nope={config.mla_use_nope} | mla_kv_rank={config.mla_kv_rank} | mla_q_rank={config.mla_q_rank} | "
        f"mla_qk_nope={config.mla_qk_nope_head_dim} | mla_qk_extra={config.mla_qk_rope_head_dim} | mla_v_dim={config.mla_v_head_dim}"
    )
    print(
        f"🔗 Weight tying: {config.tie_embeddings} | init_std={config.init_std} | "
        f"Vocab={config.vocab_size_requested}->{config.vocab_size} (multiple={config.vocab_size_multiple}) | "
        f"Loss backend={config.loss_backend} | fallback chunk={config.lm_head_chunk_size}"
    )
    print(
        "📚 Curriculum fixed: "
        "P0 0-20% W=45/35/20 FIM=0.50/0.00/0.25 | "
        "P1 20-50% W=50/30/20 FIM=0.75/0.00/0.50 | "
        "P2 50-100% W=50/25/25 FIM=1.00/0.00/1.00"
    )
    print(
        f"🧩 FIM fixed: enabled=True | loss_mode={config.fim_loss_mode} | score_eos={config.fim_score_eos} | "
        f"tokens={config.fim_prefix_token},{config.fim_suffix_token},{config.fim_middle_token}"
    )
    print(
        f"🔭 MTP: enabled={config.mtp_enabled} | depth={config.mtp_depth} | "
        f"weight={config.mtp_loss_weight} | chain_mask={config.mtp_chain_mask} | "
        f"boundary_mask={config.mtp_boundary_mask} | compile={config.mtp_compile} | "
        f"checkpoint_block={config.mtp_checkpoint_block} | pad_to_multiple={config.mtp_pad_to_multiple} | "
        f"debug_validate_idx={config.mtp_debug_validate_idx} | shared_embedding=True | shared_lm_head=True"
    )
    print(
        f"🧱 MLA checkpoint: block={bool(getattr(config, 'mla_block_checkpoint', True))} | "
        f"MLA layers={opts.mla_layers}"
    )
    print("🧲 Optimizer fixed: Muon + Lion8bit aux")
    print(f"🧮 Model main weight dtype: {opts.model_dtype_label}")
    print(
        f"🔢 Transformer Engine: available={USE_TE} | version={TE_VERSION} | "
        f"FP8={config.fp8_enabled} | recipe={config.fp8_recipe}/{config.fp8_format} | "
        f"scope={config.fp8_scope} | cache_weights={config.fp8_cache_weights} | "
        f"include_mtp={config.fp8_include_mtp} | RMSNorm={opts.effective_rmsnorm_backend}"
    )
    kda_o_memory_mode = (
        "shared-replay" if _R26_RECOMPUTE_KDA_O_INPUT
        else ("row-shared+column-retained" if _R28_KDA_O_WGRAD_ONLY else "private-full")
    )
    print(
        "🧠 R29 memory: "
        f"MLP_q_ln={'ephemeral' if _R26_EPHEMERAL_MLP_Q_LN else 'retained'} | "
        f"MLP_fc2={'shared-recompute' if _R26_EPHEMERAL_MLP_FC2_INPUT else 'legacy'} | "
        f"MLA_MLP_outer_ckpt={int(_R28_MLA_MLP_OUTER_CHECKPOINT)} | "
        f"KDA_O={kda_o_memory_mode} | "
        f"KDA_memo_cache={24 - len(_R26_KDA_MEMO_RECOMPUTE_LAYERS)}/24/tri-packed(2080/4096) | "
        f"FP8={'off' if not config.fp8_enabled else 'on'}"
    )
    print(
        "⚡ R29 dataflow: "
        f"wgrad_lanes={_WGRAD_LANES} | weight_prefetch={int(_R22_FP4_WEIGHT_PREFETCH)} | "
        f"conv_bwd={'split-dqdkdv/no-dconv' if _R29_SPLIT_CONV_BWD else f'legacy-pack-BT{_BWD_BT}/W{_BWD_WARPS}'} | "
        f"fc1_producer={'dot_scaled+bf16+silu+fp4' if _R29_FUSED_FC1_SILU_FP4 else 'legacy-cublas+quant'} | "
        f"muon_schedule={os.environ.get('MUON_MATRIX_SCHEDULE', 'production')}/group={R22_MUON_GROUP_SIZE}(max_min_dim={R22_MUON_GROUP_MAX_MIN_DIM}) | "
        f"grouped_muon={'on' if R22_MUON_GROUP_SIZE > 1 else 'off'} | speculative_prefetch/BT32=off"
    )
    print(
        f"🧬 Fusion islands: MLP={config.fused_mlp_enabled}:{config.fused_mlp_backend} | "
        f"MLA_QK_RoPE_pack={config.mla_fuse_qkv_rope_pack} | "
        f"MLA_gate_o_proj={config.mla_fuse_gate_o_proj}"
    )
    print(
        f"🧱 DenseMLP compile: enabled={opts.compile_dense_mlp} | "
        f"include_mtp={opts.compile_dense_mlp_include_mtp} | fullgraph={opts.compile_dense_mlp_fullgraph} | "
        f"fp8_policy={opts.compile_dense_mlp_fp8_policy} | "
        f"fp8_attn_compile={opts.compile_fp8_attention_linears}:{opts.compile_fp8_attention_scope}"
    )
    print(f"📦 Global Batch Size = {opts.micro_batch_size * opts.gradient_accumulation_steps}")
    print(format_loop_architecture_summary(config, kda_layers=opts.kda_layers, mla_layers=opts.mla_layers))
    print(f"🧮 Tokens/Step = {opts.tokens_per_step:,}")
    print(f"🎯 Target Steps: {opts.max_steps}")


def verify_model_layout_and_contract(model: Any, config: Any, opts: TrainOptions) -> None:
    """Verify the 24-linear / 8-MLA layout and print the Kimi Linear shape contract."""
    actual_kda = sum(1 for block in model.transformer.h if getattr(block.attn, "attention_kind", "") == "kda")
    actual_gdn2 = sum(1 for block in model.transformer.h if getattr(block.attn, "attention_kind", "") == "gdn2")
    actual_mla = sum(1 for block in model.transformer.h if getattr(block.attn, "attention_kind", "") == "native_mla")
    actual_linear = actual_gdn2 if opts.use_gdn2 else actual_kda
    linear_label = "GDN2" if opts.use_gdn2 else "KDA"
    if (actual_linear, actual_mla) != (24, 8):
        raise RuntimeError(
            f"Production attention layout mismatch: actual {linear_label}/MLA={actual_linear}/{actual_mla}, expected 24/8"
        )
    print(f"🧠 Actual attention layers: {linear_label}={actual_linear} | Native-MLA={actual_mla} / {config.n_layer}")
    print(f"🧱 Actual FFN layers: DenseMLP={config.n_layer} / {config.n_layer}")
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
        print(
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
        print(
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
    """Log active precision backend, HISA status, and KDA precision verification."""
    active_precision_backend = (
        "TE_FP8" if bool(config.fp8_enabled)
        else ("SM120_NVFP4" if _use_sm120_fp4(config) else "BF16")
    )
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
    print(
        f"🎯 Active precision backend: {active_precision_backend} | "
        f"fp8_mlp_checkpoint={getattr(config, 'fp8_mlp_checkpoint', 'auto')} | "
        f"padded_te_linears={padded_te_linears} | "
        f"HISA={hisa_status}"
    )
    kda_precision_summary = opt_summary.get("kda_precision")
    if not opts.use_gdn2 and kda_precision_summary is not None:
        print(
            "🎯 KDA precision verified: "
            f"qkv={config.kda_precision_config.qkv_precision}({kda_precision_summary['qkv_classes']}) | "
            f"o={config.kda_precision_config.o_precision}({kda_precision_summary['o_classes']}) | "
            f"gate_proj={config.kda_precision_config.gate_proj_precision} | "
            f"compute={config.kda_precision_config.compute_dtype} | "
            f"gate={config.kda_precision_config.gate_dtype} | "
            f"state={config.kda_precision_config.state_dtype} | "
            f"norm={config.kda_precision_config.norm_dtype}"
        )


def select_loss_backend(config: Any, device: str) -> Any:
    """Build optional Liger FLCE module and log selected loss backend."""
    liger_flce_loss = build_liger_flce_loss(ignore_index=-1)
    if config.loss_backend == "liger" and liger_flce_loss is not None:
        liger_flce_loss = liger_flce_loss.to(device)
        print("🧩 Loss selected: Liger FusedLinearCrossEntropyLoss.")
    elif config.loss_backend == "fused_chunked" and USE_FUSED_CHUNKED_CE:
        print(
            "🧩 Loss selected: Fused Chunked Linear CE (zero-atomic cuBLAS + Triton) | "
            f"chunk_size={FUSED_CHUNKED_CE_CHUNK_SIZE} | "
            f"triton={FUSED_CHUNKED_CE_TRITON_AVAILABLE} | "
            f"fuse_main_mtp={CUTCE_FUSE_MAIN_MTP}."
        )
    elif config.loss_backend == "cut" and USE_CUT_CE:
        print(
            "🧩 Loss selected: Cut Cross Entropy "
            f"version={CUT_CE_VERSION} | impl={CUTCE_IMPL} | filter_eps={CUTCE_FILTER_EPS} | "
            f"sm120_static={CUTCE_SM120_STATIC_TUNED}:{CUTCE_SM120_STATIC_TUNING_ID} | "
            f"fuse_main_mtp={CUTCE_FUSE_MAIN_MTP}."
        )
    else:
        print("🧩 Loss selected: safe eager chunked CE outside torch.compile.")
    return liger_flce_loss


def verify_and_log_model_stats(model: Any, config: Any, opts: TrainOptions) -> None:
    """Verify production parameter-count bounds and log storage/embedding stats."""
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
    else:
        print(
            f"📏 GDN2 parameter count: {n_params:,} "
            "(KDA production_parameter_bounds bypassed for KDA_MIXER=gdn2)"
        )

    effective_remote_top_m = _effective_remote_top_m(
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
            f"sparse_top{effective_remote_top_m}_"
            f"tile{int(config.landmark_remote_route_tile)}"
        )
    print(
        "Performance backends | landmark_bwd=" + os.environ.get("LANDMARK_BWD_IMPL", "split")
        + f" | landmark_remote={remote_backend_tag}"
        + f" | cutce_dense_ignore={CUTCE_DENSE_IGNORE} | filter_eps={CUTCE_FILTER_EPS}"
        + " | kda_logical_conv="
        + ("fused_l2norm+split_dao_bwd" if (_KDA_LOGICAL_FUSED_CONV and config.kda_fused_conv_l2norm_d128)
           else "dao+l2norm")
        + f" | kda_logical_a_memo={int(_KDA_LOGICAL_A_MEMO)}"
    )
    print(f"📏 Parameters: {n_params / 1e6:.2f}M")
    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    param_dtype_counts: dict[str, int] = {}
    for p in model.parameters():
        key = str(p.dtype).replace("torch.", "")
        param_dtype_counts[key] = param_dtype_counts.get(key, 0) + p.numel()
    param_dtype_s = ", ".join(f"{k}:{v / 1e6:.2f}M" for k, v in sorted(param_dtype_counts.items()))
    print(f"📏 Parameter storage: {param_bytes / 1024**3:.2f}GB | dtypes={param_dtype_s}")
    with torch.no_grad():
        emb_std = model.transformer.wte.weight.detach().float().std().item()
        emb_absmax = model.transformer.wte.weight.detach().float().abs().max().item()
        print(f"🔎 Embedding/lm_head stats before load: std={emb_std:.5f} | absmax={emb_absmax:.5f}")


def verify_post_load_embedding_stats(model: Any) -> None:
    """Verify tied embedding weight scale after checkpoint resume or warmstart."""
    with torch.no_grad():
        emb_std = model.transformer.wte.weight.detach().float().std().item()
        emb_absmax = model.transformer.wte.weight.detach().float().abs().max().item()
        print(f"🔎 Embedding/lm_head stats after load: std={emb_std:.5f} | absmax={emb_absmax:.5f}")
        if emb_std > 0.10:
            raise RuntimeError(
                f"Embedding std is too large for tied lm_head: std={emb_std:.5f}. "
                "This usually means an old untied checkpoint or bad initialization was loaded."
            )


def print_training_start_banner(config: Any, opts: TrainOptions, *, use_mtp_compile: bool) -> None:
    """Print the consolidated training-start logging summary."""
    print("🚀 Training Started...")
    print(
        f"📊 Logging: every {opts.log_interval} optimizer steps | "
        f"tokens/step={opts.tokens_per_step:,} | micro_batch={opts.micro_batch_size} | grad_accum={opts.gradient_accumulation_steps} | "
        f"attn=KimiLinear(KDA={opts.kda_layers}, MLA={opts.mla_layers}, heads={config.n_head}, kda_d={config.kda_head_dim}, "
        f"kda_conv={opts.effective_kda_conv_backend}, "
        f"kda_dao_causal_conv1d={opts.effective_kda_causal_conv1d}, "
        f"kda_fused_conv_l2norm={opts.effective_kda_fused_conv_l2norm}, "
        f"kda_gate_beta_fuse={opts.effective_kda_gate_beta_fusion}, "
        f"kda_norm_gate_fuse={opts.effective_kda_norm_gate_fusion}, "
        f"rmsnorm={opts.effective_rmsnorm_backend}, "
        f"activation_ckpt={config.activation_checkpoint_mode}, "
        f"kda_block_ckpt={opts.kda_block_ckpt_layers}/{opts.kda_layers}, "
        f"kda_ckpt_scope={config.kda_checkpoint_scope}, "
        f"kda_block_stride={opts.kda_block_stride}, "
        f"kda_strided_uncheckpointed={config.kda_strided_uncheckpointed}, "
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
