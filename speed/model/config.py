"""Pure-native GPT model configuration."""

from __future__ import annotations

import os

from speed.landmark.training import LandmarkTrainingGeometry
from speed.logical_context import LogicalContextGeometry

from .recompute_planner import (
    parse_recompute_layer_selection,
    plan_fine_grained_recompute_schedule,
    resolve_default_gdn2_checkpoint_policy,
    resolve_default_gdn2_checkpoint_stride,
    resolve_muon_offload_cpu,
    resolve_recompute_vram_budget_frac,
)


class GPTConfig:
    """Fixed winning recipe config.

    Fixed by design:
      - Kimi Linear hybrid uses KDA layers plus periodic Native MLA layers
      - Native MLA layers include the paper's SDPA-output gated attention by default
      - optimizer recipe is Muon + Lion8bit auxiliary params
      - FIM is always enabled with middle-only loss and EOS scoring
      - SBSTRUCT1 source mix is fixed by validated preprocessing at code/web/math=20/55/25
      - online semantic FIM curriculum is always enabled:
          phase0 0%-20%:  FIM=0.50/0.00/0.25
          phase1 20%-50%: FIM=0.75/0.00/0.50
          phase2 50%-100%:FIM=1.00/0.00/1.00

    Kept variable via env only for things that are still useful to sweep:
      model scale, context length, MLA dimensions, Muon hyperparams, loss backend,
      fallback CE chunk size, FIM span sizing/debugging, and bnb min_8bit_size.
    """

    vocab_size_requested = int(os.environ.get("VOCAB_SIZE", "65536"))
    vocab_size_multiple = max(1, int(os.environ.get("VOCAB_SIZE_MULTIPLE", "128")))
    vocab_size = ((vocab_size_requested + vocab_size_multiple - 1) // vocab_size_multiple) * vocab_size_multiple
    block_size = int(os.environ.get("BLOCK_SIZE", "8192"))
    n_layer = int(os.environ.get("N_LAYER", "24"))
    n_head = int(os.environ.get("N_HEAD", "16"))
    n_embd = int(os.environ.get("N_EMBD", "1024"))
    loop_steps = int(os.environ.get("LOOP_STEPS", "1"))
    from .checkpoint import reject_legacy_loop2_if_configured as _reject_legacy_loop2_if_configured

    _reject_legacy_loop2_if_configured()

    # U-MoLT-CT1 (Mixture-of-Loops Transformer, arXiv:2611.34923):
    # Half-Encoder (MoLA strict-prefix Memory KV + current-loop depth KV) +
    # Half-Decoder (CT1: GDN-2 self residual, MLA re-proj causal cross-attention from z^r).
    umolt_enabled = os.environ.get("UMOLT_ENABLED", "0") == "1"
    _umolt_enc_raw = int(os.environ.get("UMOLT_ENCODER_LAYERS", "0"))
    umolt_encoder_layers = _umolt_enc_raw if _umolt_enc_raw > 0 else (n_layer // 2)
    umolt_num_loops = int(os.environ.get("UMOLT_NUM_LOOPS", "2"))
    _umolt_w_raw = os.environ.get("UMOLT_LOOP_LOSS_WEIGHTS", "1,2").strip()
    umolt_loop_loss_weights: tuple[float, ...] = tuple(
        float(tok.strip()) for tok in _umolt_w_raw.split(",") if tok.strip()
    )
    umolt_detach_loop_feedback = os.environ.get("UMOLT_DETACH_LOOP_FEEDBACK", "1") == "1"
    umolt_qk_norm = os.environ.get("UMOLT_QK_NORM", "1") == "1"
    umolt_depth_sources = os.environ.get("UMOLT_DEPTH_SOURCES", "all").strip().lower()
    umolt_decoder_gdn2_mode = os.environ.get("UMOLT_DECODER_GDN2_MODE", "ct1").strip().lower()
    if umolt_enabled:
        if loop_steps > 1:
            raise RuntimeError(
                "UMOLT_ENABLED=1 is mutually exclusive with legacy LOOP_STEPS>1; "
                "set LOOP_STEPS=1 and configure UMOLT_NUM_LOOPS instead."
            )
        if not (1 <= umolt_encoder_layers < n_layer):
            raise RuntimeError(
                f"UMOLT_ENCODER_LAYERS={umolt_encoder_layers} must satisfy 1 <= L_E < n_layer={n_layer}"
            )
        if umolt_num_loops < 2:
            raise RuntimeError(
                f"UMOLT_NUM_LOOPS must be >= 2 when UMOLT_ENABLED=1 (got {umolt_num_loops}); "
                "use UMOLT_ENABLED=0 for 1-pass non-recurrent models."
            )
        if len(umolt_loop_loss_weights) != umolt_num_loops or any(
            w < 0.0 for w in umolt_loop_loss_weights
        ) or sum(umolt_loop_loss_weights) <= 0.0:
            raise RuntimeError(
                f"UMOLT_LOOP_LOSS_WEIGHTS={_umolt_w_raw!r} must have {umolt_num_loops} non-negative weights with sum > 0"
            )
        if umolt_depth_sources not in ("all", "first"):
            raise RuntimeError(
                f"UMOLT_DEPTH_SOURCES must be 'all' or 'first', got {umolt_depth_sources!r}"
            )
        if umolt_decoder_gdn2_mode != "ct1":
            raise RuntimeError(
                f"UMOLT_DECODER_GDN2_MODE must be 'ct1', got {umolt_decoder_gdn2_mode!r}"
            )
    # Stored-layer count stays 32; this flag changes executed depth only.
    dropout = 0.0
    bias = False
    tie_embeddings = True
    init_std = float(os.environ.get("INIT_STD", "0.02"))

    # NVIDIA Transformer Engine FP8 Linear training. MODEL_DTYPE remains BF16;
    # TE internally quantizes selected GEMMs and maintains scaling metadata.
    _fp8_env = os.environ.get("FP8_ENABLED")
    _sm120_env = os.environ.get("SM120_FP4_ENABLED")
    if _fp8_env is not None:
        fp8_enabled = _fp8_env == "1"
    elif _sm120_env is not None:
        fp8_enabled = _sm120_env != "1"
    else:
        fp8_enabled = True
    sm120_fp4_enabled = (
        (_sm120_env == "1") if _sm120_env is not None else (not fp8_enabled)
    )
    if fp8_enabled and sm120_fp4_enabled:
        raise RuntimeError(
            "FP8_ENABLED=1 and SM120_FP4_ENABLED=1 are mutually exclusive; "
            "choose either TE FP8 or SM120 NVFP4"
        )

    # Large-vocab CE. Default is zero-atomic fused_chunked everywhere (cuBLAS BF16 or
    # TE FP8 hybrid E4M3/E5M2 backward GEMMs with exact BF16 forward loss), avoiding the
    # 5.9-7.8x FP32-atomic backward trap of legacy vendored CutCE 25.1.1 overlays.
    loss_backend = os.environ.get("LOSS_BACKEND", "fused_chunked").lower()
    lm_head_chunk_size = int(os.environ.get("LM_HEAD_CHUNK_SIZE", "512"))
    loss_sanity_max = float(os.environ.get("LOSS_SANITY_MAX", "50.0"))

    # Fixed optimizer recipe: Muon hidden matrices + Lion8bit auxiliary params.
    optimizer_backend = "muon_lion8bit"
    bnb_min_8bit_size = int(os.environ.get("BNB_MIN_8BIT_SIZE", "4096"))
    muon_lr = float(os.environ.get("MUON_LR", "0.01"))
    muon_momentum = float(os.environ.get("MUON_MOMENTUM", "0.95"))
    muon_ns_steps = int(os.environ.get("MUON_NS_STEPS", "5"))
    muon_nesterov = os.environ.get("MUON_NESTEROV", "1") == "1"
    muon_weight_decay = float(os.environ.get("MUON_WEIGHT_DECAY", "0.0"))
    muon_aux_weight_decay = float(os.environ.get("MUON_AUX_WEIGHT_DECAY", "0.0"))
    lion_beta1 = float(os.environ.get("LION_BETA1", "0.9"))
    lion_beta2 = float(os.environ.get("LION_BETA2", "0.99"))
    fp8_mlp_checkpoint = os.environ.get("FP8_MLP_CHECKPOINT", "auto").lower()
    if fp8_mlp_checkpoint not in ("0", "1", "auto"):
        raise RuntimeError(
            f"FP8_MLP_CHECKPOINT must be one of '0', '1', 'auto'; got {fp8_mlp_checkpoint!r}"
        )
    fp8_mlp_compress_act = os.environ.get("FP8_MLP_COMPRESS_ACT", "1") == "1"
    fp8_mlp_fuse_residual_add = os.environ.get("FP8_MLP_FUSE_RESIDUAL_ADD", "1") == "1"
    fp8_wgrad_accum_inplace = os.environ.get("FP8_WGRAD_ACCUM_INPLACE", "1") == "1"
    fp8_recipe = os.environ.get("TE_FP8_RECIPE", os.environ.get("FP8_RECIPE", "delayed")).lower()
    fp8_format = os.environ.get("TE_FP8_FORMAT", "hybrid").lower()
    fp8_margin = int(os.environ.get("TE_FP8_MARGIN", "0"))
    fp8_amax_history_len = int(os.environ.get("TE_FP8_AMAX_HISTORY_LEN", "16"))
    fp8_amax_compute_algo = os.environ.get("TE_FP8_AMAX_COMPUTE_ALGO", "max").lower()
    # By default convert large MLP, MLA, GDN-2/KDA QKV+O+BW, and MTP projections, while
    # keeping GDN-2 gates, embeddings, and the tied LM head in BF16.
    _fp8_scope_env = (os.environ.get("FP8_SCOPE") or "").strip().lower()
    fp8_scope = _fp8_scope_env if _fp8_scope_env else "mlp_mla_kda_qkv_o"
    _mla_in_fp8 = fp8_enabled and fp8_scope in (
        "mla_proj", "mlp_mla", "mlp_mla_kda_qkv_o", "attn_proj", "all_linear"
    )
    fp8_include_mtp = os.environ.get("FP8_INCLUDE_MTP", "1" if fp8_enabled else "0") == "1"
    fp8_cache_weights = os.environ.get("TE_FP8_CACHE_WEIGHTS", "1") == "1"
    fp8_require_full_coverage = os.environ.get("FP8_REQUIRE_FULL_COVERAGE", "0") == "1"
    _mla_qkv_a_env = (os.environ.get("MLA_QKV_A_PRECISION") or "").strip().lower()
    mla_qkv_a_precision = _mla_qkv_a_env if _mla_qkv_a_env else "bf16"
    _gdn2_fgbw_env = (os.environ.get("GDN2_FGBW_DOWN_PRECISION") or "").strip().lower()
    gdn2_fgbw_down_precision = _gdn2_fgbw_env if _gdn2_fgbw_env else "bf16"
    mla_recompute_prefix = os.environ.get("MLA_RECOMPUTE_PREFIX", "auto").strip().lower()
    gdn2_checkpoint_exclude_o_proj = os.environ.get("GDN2_CHECKPOINT_EXCLUDE_O_PROJ", "auto").strip().lower()
    gdn2_recompute_lowrank_gates = os.environ.get("GDN2_RECOMPUTE_LOWRANK_GATES", "auto").strip().lower()
    gdn2_outer_save_o_for_replay = os.environ.get("GDN2_OUTER_SAVE_O_FOR_REPLAY", "auto").strip().lower()
    gdn2_disable_internal_recompute = os.environ.get("GDN2_DISABLE_INTERNAL_RECOMPUTE", "auto").strip().lower()
    gdn2_internal_recompute_mode = os.environ.get("GDN2_INTERNAL_RECOMPUTE_MODE", "auto").strip().lower()
    gdn2_outer_ckpt_layers = os.environ.get("GDN2_OUTER_CKPT_LAYERS", "auto").strip().lower()
    mlp_recompute_fc1 = os.environ.get("MLP_RECOMPUTE_FC1", "auto").strip().lower()
    mlp_recompute_fc1_layers = os.environ.get("MLP_RECOMPUTE_FC1_LAYERS", "auto").strip().lower()
    _recompute_vram_bytes: int | None = None
    try:
        import torch as _torch_cfg_probe

        if _torch_cfg_probe.cuda.is_available():
            _recompute_vram_bytes = int(_torch_cfg_probe.cuda.get_device_properties(0).total_memory)
    except Exception:
        _recompute_vram_bytes = None
    recompute_vram_budget_frac = resolve_recompute_vram_budget_frac(
        os.environ.get("RECOMPUTE_VRAM_BUDGET_FRAC", "auto"),
        _recompute_vram_bytes,
    )
    gdn2_outer_ckpt_ordinals: tuple[int, ...] | None = None
    gdn2_outer_save_o_ordinals: tuple[int, ...] | None = None
    gdn2_recompute_lowrank_gates_active: bool = False
    gdn2_internal_recompute_modes: tuple[str, ...] | None = None
    mtp_gdn2_internal_recompute_mode: str | None = None
    mlp_recompute_fc1_blocks: tuple[int, ...] | None = None
    fp8_mlp_outer_ckpt_blocks: tuple[int, ...] | None = None
    act_offload_mlp: str = os.environ.get("ACT_OFFLOAD_MLP", "auto").strip().lower()
    act_offload_prefetch_horizon: int = int(os.environ.get("ACT_OFFLOAD_PREFETCH_HORIZON", "2"))
    act_offload_mlp_blocks: tuple[int, ...] | None = None
    recompute_plan_summary: dict[str, object] | None = None

    # Optional local compile islands. TE modules already launch optimized kernels;
    # these remain opt-in and are mainly for testing current torch/TE integration.
    compile_fp8_attention_linears = os.environ.get(
        "COMPILE_TE_ATTENTION_LINEARS",
        os.environ.get("COMPILE_FP8_ATTENTION_LINEARS", "0"),
    ) == "1"
    compile_fp8_attention_scope = os.environ.get(
        "COMPILE_TE_ATTENTION_SCOPE",
        os.environ.get("COMPILE_FP8_ATTENTION_SCOPE", "mla"),
    ).lower()

    compile_dense_mlp = os.environ.get("COMPILE_DENSE_MLP", "0") == "1"
    compile_dense_mlp_include_mtp = os.environ.get("COMPILE_DENSE_MLP_INCLUDE_MTP", "0") == "1"
    compile_dense_mlp_fullgraph = os.environ.get("COMPILE_DENSE_MLP_FULLGRAPH", "1") == "1"
    # Nested compilation around TE modules can be version-sensitive. Global block
    # compile remains available; local MLP compilation defaults to skip for TE MLPs.
    compile_dense_mlp_fp8_policy = os.environ.get("COMPILE_DENSE_MLP_FP8_POLICY", "skip").lower()
    compile_dense_mlp_static_tokens = int(os.environ.get("COMPILE_DENSE_MLP_STATIC_TOKENS", "0"))

    # Explicit fusion islands. Each feature is independently switchable and has
    # a matching numerical/gradient smoke test in test_train_te_fusions.py.
    fused_mlp_enabled = os.environ.get("FUSED_MLP", "1") == "1"
    fused_mlp_backend = os.environ.get("FUSED_MLP_BACKEND", "te").lower()
    mla_fuse_qkv_rope_pack = os.environ.get("MLA_FUSE_QKV_ROPE_PACK", "1") == "1"
    mla_fuse_gate_o_proj = os.environ.get(
        "MLA_FUSE_GATE_O_PROJ", "0" if _mla_in_fp8 else "1"
    ) == "1"

    # 4-phase curriculum recipe (NL -> Code -> Math -> Annealing), calibrated to
    # conserve the zzzibbr/250b-clean-pretrain natural token mix (code 38.7% / NL 36.6% / math 24.7%).
    curriculum_enabled = True
    curriculum_source_sampling = os.environ.get("CURRICULUM_SOURCE_SAMPLING", "weighted").strip().lower()
    curriculum_boundary_fracs = os.environ.get("CURRICULUM_BOUNDARY_FRACS", "0.33,0.66,0.85").strip()
    _parsed_b = [float(x.strip()) for x in curriculum_boundary_fracs.split(",") if x.strip()]
    curriculum_boundary1_frac = _parsed_b[0] if len(_parsed_b) >= 1 else 0.33
    curriculum_boundary2_frac = _parsed_b[1] if len(_parsed_b) >= 2 else 0.66
    curriculum_boundary3_frac = _parsed_b[2] if len(_parsed_b) >= 3 else 0.85
    # Weights order per phase: code, web(NL: general+academic+wiki), math(nemotron+finemath)
    curriculum_phase0_weights = os.environ.get("CURRICULUM_PHASE0_WEIGHTS", "15,75,10").strip()
    curriculum_phase1_weights = os.environ.get("CURRICULUM_PHASE1_WEIGHTS", "75,15,10").strip()
    curriculum_phase2_weights = os.environ.get("CURRICULUM_PHASE2_WEIGHTS", "20,10,70").strip()
    curriculum_phase3_weights = os.environ.get("CURRICULUM_PHASE3_WEIGHTS", "35,33,32").strip()
    # Progressive online FIM ratios per phase (code, web/NL, math)
    curriculum_phase0_fim = os.environ.get("CURRICULUM_PHASE0_FIM", "0.25,0.00,0.15").strip()
    curriculum_phase1_fim = os.environ.get("CURRICULUM_PHASE1_FIM", "0.75,0.00,0.50").strip()
    curriculum_phase2_fim = os.environ.get("CURRICULUM_PHASE2_FIM", "0.85,0.00,0.90").strip()
    curriculum_phase3_fim = os.environ.get("CURRICULUM_PHASE3_FIM", "0.80,0.00,0.80").strip()

    # Fixed FIM objective. Span sizing/debug can still be adjusted.
    fim_enabled = True
    fim_ratio_code = 1.00  # ignored by curriculum, kept for older helpers/logs
    fim_ratio_web = 0.00   # ignored by curriculum, kept for older helpers/logs
    fim_ratio_math = 1.00  # ignored by curriculum, kept for older helpers/logs
    fim_min_tokens = int(os.environ.get("FIM_MIN_TOKENS", "512"))
    fim_middle_min_frac = float(os.environ.get("FIM_MIDDLE_MIN_FRAC", "0.10"))
    fim_middle_max_frac = float(os.environ.get("FIM_MIDDLE_MAX_FRAC", "0.40"))
    fim_debug_samples = int(os.environ.get("FIM_DEBUG_SAMPLES", "2"))
    fim_prefix_token = os.environ.get("FIM_PREFIX_TOKEN", "<|fim_prefix|>")
    fim_suffix_token = os.environ.get("FIM_SUFFIX_TOKEN", "<|fim_suffix|>")
    fim_middle_token = os.environ.get("FIM_MIDDLE_TOKEN", "<|fim_middle|>")
    fim_loss_mode = os.environ.get("FIM_LOSS_MODE", "middle_only").lower()
    fim_score_eos = True

    # Kimi Linear hybrid token mixer: 3 KDA layers followed by 1 MLA layer.
    # MLA layers use NoPE in the Kimi Linear recipe; KDA carries position/recency.
    kimi_linear_enabled = os.environ.get("KIMI_LINEAR", "1") == "1"
    kda_to_mla_ratio = int(os.environ.get("KDA_TO_MLA_RATIO", "3"))
    kda_head_dim = int(os.environ.get("KDA_HEAD_DIM", "128"))
    kda_short_conv_kernel_size = int(os.environ.get("KDA_SHORT_CONV_KERNEL", "4"))
    kda_chunk_size = int(os.environ.get("KDA_CHUNK_SIZE", "64"))
    kda_use_fla = os.environ.get("KDA_USE_FLA", "1") == "1"
    kda_conv_backend = os.environ.get(
        "KDA_CONV_BACKEND",
        os.environ.get("KDA_FRONTEND_CONV_BACKEND", "fla"),
    ).lower()
    kda_use_causal_conv1d = os.environ.get("KDA_USE_CAUSAL_CONV1D", "1") == "1"
    kda_fused_conv_l2norm_d128 = os.environ.get(
        "KDA_FUSED_CONV_L2NORM_D128", "0"
    ) == "1"
    kda_require_fused_conv_l2norm_d128 = os.environ.get(
        "KDA_REQUIRE_FUSED_CONV_L2NORM_D128", "0"
    ) == "1"
    kda_fuse_gate_beta = os.environ.get("KDA_FUSE_GATE_BETA", "1") == "1"
    kda_safe_gate = os.environ.get("KDA_SAFE_GATE", "0") == "1"
    kda_gate_lower_bound = float(os.environ.get("KDA_GATE_LOWER_BOUND", "-5"))
    if kda_safe_gate and not (-5.0 <= kda_gate_lower_bound < 0.0):
        raise RuntimeError(
            f"KDA_SAFE_GATE=1 requires KDA_GATE_LOWER_BOUND in [-5,0), got {kda_gate_lower_bound}"
        )
    kda_precision = os.environ.get("KDA_PRECISION", "bf16").strip().lower()
    kda_qkv_precision = os.environ.get("KDA_QKV_PRECISION", "").strip().lower()
    kda_o_precision = os.environ.get("KDA_O_PRECISION", "").strip().lower()
    kda_gate_proj_precision = os.environ.get("KDA_GATE_PROJ_PRECISION", "bf16").strip().lower()
    kda_compute_dtype = os.environ.get("KDA_COMPUTE_DTYPE", "bf16").strip().lower()
    kda_gate_dtype = os.environ.get("KDA_GATE_DTYPE", "fp32").strip().lower()
    kda_state_dtype = os.environ.get("KDA_STATE_DTYPE", "fp32").strip().lower()
    kda_norm_dtype = os.environ.get("KDA_NORM_DTYPE", "fp32").strip().lower()
    kda_mixer = os.environ.get("KDA_MIXER", "gdn2").strip().lower()
    if kda_mixer not in ("kda", "gdn2"):
        raise RuntimeError(f"KDA_MIXER must be one of: kda, gdn2; got {kda_mixer!r}")
    gdn2_head_dim = int(os.environ.get("GDN2_HEAD_DIM", "64"))
    gdn2_expand_v = float(os.environ.get("GDN2_EXPAND_V", "2.0"))
    gdn2_num_v_heads = int(os.environ.get("GDN2_NUM_V_HEADS", "0"))
    gdn2_bw_rank = int(os.environ.get("GDN2_BW_RANK", "128"))
    if gdn2_bw_rank < 0:
        raise RuntimeError(f"GDN2_BW_RANK must be >= 0, got {gdn2_bw_rank}")
    gdn2_short_conv_kernel_size = int(os.environ.get("GDN2_SHORT_CONV_KERNEL", "4"))
    gdn2_use_short_conv = os.environ.get("GDN2_USE_SHORT_CONV", "1") == "1"
    gdn2_allow_neg_eigval = os.environ.get("GDN2_ALLOW_NEG_EIGVAL", "0") == "1"
    gdn2_safe_gate = os.environ.get("GDN2_SAFE_GATE", "1") == "1"
    gdn2_gate_lower_bound = float(os.environ.get("GDN2_GATE_LOWER_BOUND", "-5"))
    gdn2_beta_guard = os.environ.get("GDN2_BETA_GUARD", "0") == "1"
    gdn2_beta_guard_margin = float(os.environ.get("GDN2_BETA_GUARD_MARGIN", "1.0"))
    if not (0.0 < gdn2_beta_guard_margin <= 1.0):
        raise RuntimeError(
            f"GDN2_BETA_GUARD_MARGIN must be in (0, 1], got {gdn2_beta_guard_margin}"
        )
    if gdn2_beta_guard and gdn2_allow_neg_eigval:
        raise RuntimeError(
            "GDN2_BETA_GUARD=1 is incompatible with GDN2_ALLOW_NEG_EIGVAL=1"
        )
    gdn2_fused = os.environ.get("GDN2_FUSED", "1") == "1"
    gdn2_fuse_in_norm = os.environ.get("GDN2_FUSE_IN_NORM", "1") == "1"
    gdn2_decay_precision = os.environ.get("GDN2_DECAY_PRECISION", "bf16").strip().lower()
    gdn2_bw_precision = os.environ.get("GDN2_BW_PRECISION", "fp8").strip().lower()
    gdn2_out_gate_precision = os.environ.get("GDN2_OUT_GATE_PRECISION", "bf16").strip().lower()
    kda_fuse_norm_gate = os.environ.get("KDA_FUSE_NORM_GATE", "1") == "1"
    kda_require_fla = os.environ.get("KDA_REQUIRE_FLA", "0") == "1"
    kda_require_gate_beta_fusion = os.environ.get("KDA_REQUIRE_GATE_BETA_FUSION", "0") == "1"
    kda_require_disable_recompute = os.environ.get("KDA_REQUIRE_DISABLE_RECOMPUTE", "0") == "1"
    fla_require_tilelang = os.environ.get("FLA_REQUIRE_TILELANG", "0") == "1"
    fla_expected_version = os.environ.get("FLA_REQUIRE_VERSION", "").strip()
    triton_expected_version = os.environ.get("TRITON_REQUIRE_VERSION", "").strip()
    # FLA KDA itself recomputes internal intermediates during backward by default.
    # When the outer Transformer block is already activation-checkpointed, disabling
    # this *inner* recompute can improve speed at a local (per-block) memory cost.
    kda_disable_internal_recompute = os.environ.get("KDA_DISABLE_INTERNAL_RECOMPUTE", "0") == "1"
    fuse_rmsnorm = os.environ.get("FUSE_RMSNORM", "1") == "1"
    mla_use_nope = os.environ.get("MLA_USE_NOPE", "1") == "1"
    mla_attention_backend = os.environ.get("MLA_ATTENTION_BACKEND", "flash").lower()

    # Landmark Attention (arXiv:2305.16300).  The CUDA-hot model length remains
    # BLOCK_SIZE; every LANDMARK_BLOCK_SIZE-th model position is a virtual
    # landmark, so tokenizer/data length is reduced by one position per block.
    landmark_enabled = os.environ.get("LANDMARK_ATTENTION", "0") == "1"
    landmark_backend = os.environ.get("LANDMARK_BACKEND", "triton").lower()
    landmark_block_size = int(os.environ.get("LANDMARK_BLOCK_SIZE", "64"))
    if landmark_enabled:
        _landmark_geometry = LandmarkTrainingGeometry.from_model_length(
            model_length=block_size, block_size=landmark_block_size
        )
        training_real_context_size = int(_landmark_geometry.real_length)
        landmark_num_blocks = int(_landmark_geometry.num_blocks)
    else:
        training_real_context_size = int(block_size)
        landmark_num_blocks = 0
    hisa_enabled = os.environ.get("HISA_ENABLED", "1") == "1"
    hisa_block_top_m = int(os.environ.get("HISA_BLOCK_TOP_M", "32"))
    hisa_token_top_k = int(os.environ.get("HISA_TOKEN_TOP_K", "0"))
    # Logical-context MLA keeps the current 16K chunk exact and sparsifies only
    # detached remote Landmark blocks.  Zero is the exact 64K oracle.
    landmark_remote_top_m = int(os.environ.get("LANDMARK_REMOTE_TOP_M", "32"))
    landmark_remote_route_tile = int(os.environ.get("LANDMARK_REMOTE_ROUTE_TILE", "64"))
    landmark_remote_route_query_chunk = int(
        os.environ.get("LANDMARK_REMOTE_ROUTE_QUERY_CHUNK", "2048")
    )

    # Total logical context is independent from the fixed CUDA-hot BLOCK_SIZE.
    # Historical chunks are visible through detached KDA recurrent state and
    # exact Landmark KV prefixes; autograd remains bounded to one physical chunk.
    logical_context_size = int(os.environ.get("LOGICAL_CONTEXT_SIZE", str(block_size)))
    _logical_geometry = LogicalContextGeometry.from_total_model_positions(
        chunk_model_positions=block_size,
        chunk_real_tokens=training_real_context_size,
        total_model_positions=logical_context_size,
    )
    logical_context_chunks = int(_logical_geometry.chunks)
    logical_real_context_size = int(_logical_geometry.total_real_tokens)
    logical_history_model_positions = int(_logical_geometry.history_model_positions)

    # Gated Attention (Qiu et al., 2025): apply a query-dependent,
    # head-specific, multiplicative sigmoid gate immediately after the SDPA
    # value aggregation and before Wo. The gate input is the attention module's
    # pre-normalized hidden state X, because Block passes ln_1(x) into attention.
    gated_attention_enabled = os.environ.get("GATED_ATTENTION", os.environ.get("GATED_ATTN", "1")) == "1"
    gated_attention_granularity = os.environ.get("GATED_ATTENTION_GRANULARITY", "elementwise").lower()
    gated_attention_head_specific = os.environ.get("GATED_ATTENTION_HEAD_SPECIFIC", "1") == "1"
    gated_attention_activation = os.environ.get("GATED_ATTENTION_ACTIVATION", "sigmoid").lower()
    gated_attention_position = "sdpa"

    activation_checkpoint_mode = os.environ.get("ACTIVATION_CHECKPOINT_MODE", "block").lower()
    kda_block_checkpoint_stride_env = os.environ.get("KDA_BLOCK_CHECKPOINT_STRIDE")
    _kda_ckpt_env = os.environ.get("KDA_BLOCK_CHECKPOINT")
    _kda_stride_raw = (kda_block_checkpoint_stride_env or "").strip().lower()
    _mtp_ckpt_raw = os.environ.get("MTP_CHECKPOINT_BLOCK", "auto").strip().lower()
    _use_fine_grained_auto = (
        kda_mixer == "gdn2"
        and not sm120_fp4_enabled
        and activation_checkpoint_mode not in ("off", "none", "false", "0")
        and (_kda_ckpt_env is None or _kda_ckpt_env.strip().lower() == "auto")
        and _kda_stride_raw in ("", "auto")
    )
    _eff_fp8_mlp_compress = bool(
        fp8_enabled
        and fused_mlp_enabled
        and str(fused_mlp_backend).lower() == "te"
        and fp8_mlp_compress_act
        and fp8_recipe in ("delayed", "delayed_scaling", "hybrid", "tensorwise")
    )
    _eff_ce_extra_b = (
        (480 << 20)
        if (
            loss_backend == "fused_chunked"
            and fp8_enabled
            and os.environ.get("FUSED_CHUNKED_CE_FP8", "auto").strip().lower() not in ("0", "off", "false")
        )
        else 0
    )
    _mla_fused_pipe_env = (os.environ.get("MLA_FUSED_PIPELINE") or "1").strip().lower()
    _mla_slim_act_env = (os.environ.get("MLA_SLIM_SAVED_ACT") or "auto").strip().lower()
    _eff_mla_fp8_slim_act = bool(
        _mla_fused_pipe_env not in ("0", "off", "false")
        and _mla_slim_act_env not in ("0", "off", "false")
        and (_mla_in_fp8 or _mla_slim_act_env in ("1", "true", "on"))
    )
    mla_fp8_slim_act = _eff_mla_fp8_slim_act
    _muon_offload_raw = os.environ.get("MUON_OFFLOAD_CPU", "auto").strip().lower()
    if _use_fine_grained_auto:
        _planner_loop_steps = (
            (1 if umolt_detach_loop_feedback else max(1, umolt_num_loops))
            if umolt_enabled
            else loop_steps
        )
        muon_offload_cpu, _fg_plan = resolve_muon_offload_cpu(
            _muon_offload_raw,
            grad_accum_steps=int(os.environ.get("GRAD_ACCUM_STEPS", "1")),
            kda_mixer=kda_mixer,
            sm120_fp4_enabled=sm120_fp4_enabled,
            n_layer=n_layer,
            n_embd=n_embd,
            n_head=n_head,
            head_dim=gdn2_head_dim,
            kda_to_mla_ratio=kda_to_mla_ratio,
            batch_size=int(os.environ.get("MICRO_BATCH_SIZE", "1")),
            seq_len=block_size,
            logical_chunks=logical_context_chunks,
            loop_steps=_planner_loop_steps,
            mtp_enabled=(os.environ.get("MTP_ENABLED", "0") == "1"),
            budget_frac=recompute_vram_budget_frac,
            gdn2_outer_ckpt_layers=gdn2_outer_ckpt_layers,
            gdn2_internal_recompute_mode=gdn2_internal_recompute_mode,
            mlp_recompute_fc1=mlp_recompute_fc1,
            mlp_recompute_fc1_layers=mlp_recompute_fc1_layers,
            mlp_fc1_supported=not (bool(fused_mlp_enabled) and str(fused_mlp_backend).lower() == "te"),
            mla_recompute_prefix=mla_recompute_prefix,
            mtp_checkpoint_block=_mtp_ckpt_raw if _mtp_ckpt_raw else "auto",
            gdn2_exclude_o_proj=gdn2_checkpoint_exclude_o_proj,
            gdn2_recompute_lowrank_gates=gdn2_recompute_lowrank_gates,
            gdn2_outer_save_o=gdn2_outer_save_o_for_replay,
            expand_v=gdn2_expand_v,
            gdn2_bw_rank=gdn2_bw_rank,
            fp8_mlp_compress_act=_eff_fp8_mlp_compress,
            extra_ce_scratch_b=_eff_ce_extra_b,
            gdn2_skip_core_tier=os.environ.get("GDN2_RECOMPUTE_SKIP_CORE", "auto"),
            mla_fp8_slim_act=_eff_mla_fp8_slim_act,
            fp8_mlp_checkpoint=fp8_mlp_checkpoint,
            sm120_fp8_mlp_epilogue=(os.environ.get("SM120_FP8_MLP_EPILOGUE", "0").strip() == "1"),
            umolt_enabled=umolt_enabled,
            umolt_num_loops=umolt_num_loops,
            umolt_detach_loop_feedback=umolt_detach_loop_feedback,
            umolt_encoder_layers=umolt_encoder_layers,
            act_offload_mlp=act_offload_mlp,
            act_offload_prefetch_horizon=act_offload_prefetch_horizon,
        )
        _outer_ords = _fg_plan["gdn2_outer_ckpt_ordinals"]
        gdn2_outer_ckpt_ordinals = _outer_ords if _outer_ords else None
        _save_o_ords = _fg_plan["gdn2_outer_save_o_ordinals"]
        gdn2_outer_save_o_ordinals = _save_o_ords if _save_o_ords else None
        gdn2_recompute_lowrank_gates_active = bool(_fg_plan["gdn2_recompute_lowrank_gates_active"])
        gdn2_internal_recompute_modes = (
            _fg_plan["gdn2_internal_recompute_modes"]
            if _fg_plan["summary"]["budget_gib"] is not None
            else None
        )
        mtp_gdn2_internal_recompute_mode = (
            _fg_plan["mtp_gdn2_internal_recompute_mode"]
            if _fg_plan["summary"]["budget_gib"] is not None
            else None
        )
        _mlp_blks = _fg_plan["mlp_recompute_fc1_blocks"]
        mlp_recompute_fc1_blocks = _mlp_blks if _mlp_blks else None
        fp8_mlp_outer_ckpt_blocks = (
            _fg_plan["fp8_mlp_outer_ckpt_blocks"]
            if _fg_plan["summary"]["budget_gib"] is not None
            else None
        )
        _ao_blks = _fg_plan.get("act_offload_mlp_blocks") or ()
        act_offload_mlp_blocks = _ao_blks if _ao_blks else None
        mla_recompute_prefix = _fg_plan["mla_recompute_prefix"]
        gdn2_checkpoint_exclude_o_proj = _fg_plan["gdn2_exclude_o_proj"]
        recompute_plan_summary = _fg_plan["summary"]
        kda_block_checkpoint = len(_outer_ords) > 0
        kda_block_checkpoint_stride = 1
        mtp_checkpoint_block = bool(_fg_plan["mtp_checkpoint_block"])
    else:
        muon_offload_cpu = False if _muon_offload_raw in ("0", "false", "no") else True
        _auto_gdn2_policy = resolve_default_gdn2_checkpoint_policy(
            kda_mixer=kda_mixer,
            sm120_fp4_enabled=sm120_fp4_enabled,
            n_layer=n_layer,
            kda_to_mla_ratio=kda_to_mla_ratio,
            batch_size=int(os.environ.get("MICRO_BATCH_SIZE", "1")),
            seq_len=block_size,
            n_head=n_head,
            head_dim=gdn2_head_dim if kda_mixer == "gdn2" else kda_head_dim,
            mtp_enabled=(os.environ.get("MTP_ENABLED", "0") == "1"),
        )
        if _kda_ckpt_env is not None and _kda_ckpt_env.strip().lower() != "auto":
            kda_block_checkpoint = _kda_ckpt_env.strip().lower() == "1"
        elif _kda_stride_raw not in ("", "auto"):
            kda_block_checkpoint = True
        elif _kda_ckpt_env is not None and _kda_ckpt_env.strip().lower() == "auto":
            kda_block_checkpoint = _auto_gdn2_policy[0]
        else:
            kda_block_checkpoint = False
        if _kda_stride_raw in ("", "auto"):
            kda_block_checkpoint_stride = _auto_gdn2_policy[1] if kda_block_checkpoint else 1
        else:
            kda_block_checkpoint_stride = int(_kda_stride_raw)
        if _mtp_ckpt_raw in ("", "auto"):
            mtp_checkpoint_block = _auto_gdn2_policy[2]
        else:
            mtp_checkpoint_block = _mtp_ckpt_raw == "1"
    # Scope used for KDA layers selected by KDA_BLOCK_CHECKPOINT[_STRIDE].
    #   attention: recompute only the KDA attention residual; keep TE FP8 MLP activations.
    #   block:     recompute the complete KDA block (original behavior, lowest memory).
    #   mlp:       recompute only the MLP residual.
    kda_checkpoint_scope = os.environ.get("KDA_CHECKPOINT_SCOPE", "attention").lower()
    kda_block_checkpoint_offset = int(os.environ.get("KDA_BLOCK_CHECKPOINT_OFFSET", "0"))
    kda_strided_uncheckpointed = os.environ.get("KDA_STRIDED_UNCHECKPOINTED", "1") == "1"
    mla_block_checkpoint = os.environ.get("MLA_BLOCK_CHECKPOINT", "1") == "1"

    # Multi-Token Prediction (DeepSeek-style sequential MTP). Depth=1 means
    # every supervised position also predicts one additional future token.
    mtp_enabled = os.environ.get("MTP_ENABLED", "0") == "1"
    mtp_depth = int(os.environ.get("MTP_DEPTH", "1"))
    mtp_loss_weight = float(os.environ.get("MTP_LOSS_WEIGHT", "0.1"))
    mtp_chain_mask = os.environ.get("MTP_CHAIN_MASK", "1") == "1"
    mtp_boundary_mask = os.environ.get("MTP_BOUNDARY_MASK", "1") == "1"
    # Eager is the validated formal path. Compilation remains an explicit A/B
    # switch because it regressed this fixed 16K workload on RTX 5090.
    mtp_compile = os.environ.get("MTP_COMPILE", "0") == "1"
    mtp_debug_validate_idx = os.environ.get("MTP_DEBUG_VALIDATE_IDX", "0") == "1"
    # Optional causal tail padding lets MTP token rows meet TE FP8 alignment.
    # Padded outputs are discarded, so the supervised T-d positions are unchanged.
    mtp_pad_to_multiple = int(os.environ.get("MTP_PAD_TO_MULTIPLE", "1"))

    # Native MLA dimensions used by the periodic full-attention layers.
    mla_kv_rank = int(os.environ.get("MLA_KV_RANK", "256"))
    mla_q_rank = int(os.environ.get("MLA_Q_RANK", "256"))
    mla_qk_nope_head_dim = int(os.environ.get("MLA_QK_NOPE_HEAD_DIM", "48"))
    mla_qk_rope_head_dim = int(os.environ.get("MLA_QK_ROPE_HEAD_DIM", "16"))
    mla_v_head_dim = int(os.environ.get("MLA_V_HEAD_DIM", str(n_embd // n_head)))
