"""Pure-native GPT model configuration."""

from __future__ import annotations

import os

from speed.landmark.training import LandmarkTrainingGeometry
from speed.logical_context import LogicalContextGeometry


def resolve_default_gdn2_checkpoint_stride(
    *,
    kda_mixer: str,
    sm120_fp4_enabled: bool,
    n_layer: int,
    kda_to_mla_ratio: int,
    batch_size: int,
    seq_len: int,
    n_head: int,
    head_dim: int,
    total_vram_bytes: int | None = None,
) -> int:
    """Resolve safe default GDN-2 block-checkpoint stride (1 or 2) from device VRAM.

    Empirically measured on NVIDIA L4 (T=8192, H=20, D=128): one uncheckpointed
    GDN-2 attention layer retains ~584 MiB (~29.2 * B * T * H * D bytes). Using a
    conservative 32 * B * T * H * D estimate and capping extra SavedAct at <=25%
    of device VRAM enables stride=2 wherever safe (e.g., 8L@8k on L4 22G,
    32L@8k on RTX 5090 32G, 32L@16k on H100 80G) while keeping stride=1 on
    tighter footprints (T4 16G, 32L@16k on 32G, 32L@8k on 24G, or SM120 FP4).
    """
    if str(kda_mixer).lower() != "gdn2" or bool(sm120_fp4_enabled):
        return 1
    if total_vram_bytes is None:
        try:
            import torch

            if torch.cuda.is_available():
                total_vram_bytes = int(torch.cuda.get_device_properties(0).total_memory)
            else:
                return 1
        except Exception:
            return 1
    if int(total_vram_bytes) < (20 << 30):
        return 1
    interval = max(1, int(kda_to_mla_ratio) + 1)
    n_mla = sum(1 for i in range(int(n_layer)) if ((i + 1) % interval) == 0)
    n_lin = max(0, int(n_layer) - n_mla)
    unckpt_layers = n_lin // 2
    if unckpt_layers <= 0:
        return 1
    extra_bytes = (
        unckpt_layers * 32 * max(1, int(batch_size)) * int(seq_len) * int(n_head) * int(head_dim)
    )
    return 2 if extra_bytes <= int(0.25 * int(total_vram_bytes)) else 1


def resolve_default_gdn2_checkpoint_policy(
    *,
    kda_mixer: str,
    sm120_fp4_enabled: bool,
    n_layer: int,
    kda_to_mla_ratio: int,
    batch_size: int,
    seq_len: int,
    n_head: int,
    head_dim: int,
    mtp_enabled: bool = True,
    total_vram_bytes: int | None = None,
) -> tuple[bool, int, bool]:
    """Resolve full VRAM-aware GDN-2 checkpoint policy: ``(kda_ckpt, stride, mtp_ckpt)``.

    Calibrated on NVIDIA L4 (8L@8K BF16, B=1, H=20, D=128):
      - All checkpointed (stride=1):  7.05 GiB peak
      - Half checkpointed (stride=2): 10.03 GiB peak
      - Zero checkpointing (off):     13.29 GiB peak (+892 MiB/unckpt GDN-2 layer
        including direct internal retain, -103.8 ms / -5.8% faster per step).

    Using a conservative 51 * B * T * H * D (~1020 MiB/layer at 8K) estimate plus
    base non-GDN2 footprint (5.0 GiB + 0.30 GiB * n_layer) capped strictly at <=72%
    of device VRAM (leaving >=28% free headroom):
      - Disables redundant GDN-2 + MTP recompute when full activations safely fit
        (e.g., 8L@8K on L4 22G, 32L@8K BF16 on H100 80G, 32L@16K BF16 on H200 141G);
      - Falls back to stride=2 or stride=1 on tighter envelopes (e.g., 32L@8K on 5090
        32G stays stride=2, 32L@8K on 24G / T4 16G / SM120 FP4 stays stride=1).
    """
    if str(kda_mixer).lower() != "gdn2" or bool(sm120_fp4_enabled):
        return True, 1, True
    vram = total_vram_bytes
    if vram is None:
        try:
            import torch

            if torch.cuda.is_available():
                vram = int(torch.cuda.get_device_properties(0).total_memory)
            else:
                return True, 1, True
        except Exception:
            return True, 1, True
    vram = int(vram)
    if vram < (20 << 30):
        return True, 1, True

    interval = max(1, int(kda_to_mla_ratio) + 1)
    n_mla = sum(1 for i in range(int(n_layer)) if ((i + 1) % interval) == 0)
    n_lin = max(0, int(n_layer) - n_mla)
    n_mtp = 1 if bool(mtp_enabled) else 0
    per_layer_bytes = 51 * max(1, int(batch_size)) * int(seq_len) * int(n_head) * int(head_dim)
    base_bytes = (5 << 30) + int(n_layer) * (307 << 20)

    if base_bytes + (n_lin + n_mtp) * per_layer_bytes <= int(0.72 * vram):
        return False, 1, False

    stride = resolve_default_gdn2_checkpoint_stride(
        kda_mixer=kda_mixer,
        sm120_fp4_enabled=sm120_fp4_enabled,
        n_layer=n_layer,
        kda_to_mla_ratio=kda_to_mla_ratio,
        batch_size=batch_size,
        seq_len=seq_len,
        n_head=n_head,
        head_dim=head_dim,
        total_vram_bytes=vram,
    )
    unckpt_trunk = (n_lin // 2) if stride == 2 else 0
    mtp_fits = (base_bytes + (unckpt_trunk + n_mtp) * per_layer_bytes) <= int(0.68 * vram)
    return True, stride, (False if (n_mtp > 0 and mtp_fits) else True)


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
    loop_steps = int(os.environ.get("LOOP_STEPS", "2"))
    # Stored-layer count stays 32; this flag changes executed depth only.
    dropout = 0.0
    bias = False
    tie_embeddings = True
    init_std = float(os.environ.get("INIT_STD", "0.02"))

    # Large-vocab CE. Default is Apple Cut Cross-Entropy (zero logits materialization,
    # bundled overlay with sync-free dense_ignore), with fused_chunked / liger / chunked
    # overrides available via LOSS_BACKEND.
    loss_backend = os.environ.get("LOSS_BACKEND", "cut").lower()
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
    fp8_mlp_checkpoint = os.environ.get("FP8_MLP_CHECKPOINT", "auto").lower()
    if fp8_mlp_checkpoint not in ("0", "1", "auto"):
        raise RuntimeError(
            f"FP8_MLP_CHECKPOINT must be one of '0', '1', 'auto'; got {fp8_mlp_checkpoint!r}"
        )
    fp8_recipe = os.environ.get("TE_FP8_RECIPE", os.environ.get("FP8_RECIPE", "current")).lower()
    fp8_format = os.environ.get("TE_FP8_FORMAT", "hybrid").lower()
    fp8_margin = int(os.environ.get("TE_FP8_MARGIN", "0"))
    fp8_amax_history_len = int(os.environ.get("TE_FP8_AMAX_HISTORY_LEN", "16"))
    fp8_amax_compute_algo = os.environ.get("TE_FP8_AMAX_COMPUTE_ALGO", "max").lower()
    # By default convert the large MLP and attention projection GEMMs, but keep
    # gate/beta auxiliaries, embeddings, and the tied LM head in BF16.
    fp8_scope = os.environ.get("FP8_SCOPE", "mlp_mla_kda_qkv_o").lower()
    fp8_include_mtp = os.environ.get("FP8_INCLUDE_MTP", "1" if fp8_enabled else "0") == "1"
    fp8_cache_weights = os.environ.get("TE_FP8_CACHE_WEIGHTS", "1") == "1"
    fp8_require_full_coverage = os.environ.get("FP8_REQUIRE_FULL_COVERAGE", "0") == "1"
    mla_qkv_a_precision = os.environ.get("MLA_QKV_A_PRECISION", "bf16").strip().lower()
    mla_recompute_prefix = os.environ.get("MLA_RECOMPUTE_PREFIX", "auto").strip().lower()
    gdn2_checkpoint_exclude_o_proj = os.environ.get("GDN2_CHECKPOINT_EXCLUDE_O_PROJ", "auto").strip().lower()
    gdn2_disable_internal_recompute = os.environ.get("GDN2_DISABLE_INTERNAL_RECOMPUTE", "auto").strip().lower()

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
        "MLA_FUSE_GATE_O_PROJ", "0" if fp8_enabled else "1"
    ) == "1"

    # Fixed curriculum recipe.
    curriculum_enabled = True
    curriculum_boundary1_frac = 0.20
    curriculum_boundary2_frac = 0.50
    curriculum_phase0_weights = "20,55,25"
    curriculum_phase1_weights = "20,55,25"
    curriculum_phase2_weights = "20,55,25"
    curriculum_phase0_fim = "0.50,0.00,0.25"
    curriculum_phase1_fim = "0.75,0.00,0.50"
    curriculum_phase2_fim = "1.00,0.00,1.00"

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
    gdn2_head_dim = int(os.environ.get("GDN2_HEAD_DIM", "128"))
    gdn2_expand_v = float(os.environ.get("GDN2_EXPAND_V", "1.0"))
    gdn2_num_v_heads = int(os.environ.get("GDN2_NUM_V_HEADS", "0"))
    gdn2_short_conv_kernel_size = int(os.environ.get("GDN2_SHORT_CONV_KERNEL", "4"))
    gdn2_use_short_conv = os.environ.get("GDN2_USE_SHORT_CONV", "1") == "1"
    gdn2_allow_neg_eigval = os.environ.get("GDN2_ALLOW_NEG_EIGVAL", "0") == "1"
    gdn2_safe_gate = os.environ.get("GDN2_SAFE_GATE", "1") == "1"
    gdn2_gate_lower_bound = float(os.environ.get("GDN2_GATE_LOWER_BOUND", "-5"))
    gdn2_fused = os.environ.get("GDN2_FUSED", "1") == "1"
    gdn2_fuse_in_norm = os.environ.get("GDN2_FUSE_IN_NORM", "1") == "1"
    gdn2_decay_precision = os.environ.get("GDN2_DECAY_PRECISION", "bf16").strip().lower()
    gdn2_bw_precision = os.environ.get("GDN2_BW_PRECISION", "fp8").strip().lower()
    gdn2_out_gate_precision = os.environ.get("GDN2_OUT_GATE_PRECISION", "fp8").strip().lower()
    kda_fuse_norm_gate = os.environ.get("KDA_FUSE_NORM_GATE", "1") == "1"
    kda_require_fla = os.environ.get("KDA_REQUIRE_FLA", "0") == "1"
    kda_require_gate_beta_fusion = os.environ.get("KDA_REQUIRE_GATE_BETA_FUSION", "0") == "1"
    kda_require_disable_recompute = os.environ.get("KDA_REQUIRE_DISABLE_RECOMPUTE", "0") == "1"
    fla_require_tilelang = os.environ.get("FLA_REQUIRE_TILELANG", "0") == "1"
    fla_expected_version = os.environ.get("FLA_REQUIRE_VERSION", "").strip()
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
    # Scope used for KDA layers selected by KDA_BLOCK_CHECKPOINT[_STRIDE].
    #   attention: recompute only the KDA attention residual; keep TE FP8 MLP activations.
    #   block:     recompute the complete KDA block (original behavior, lowest memory).
    #   mlp:       recompute only the MLP residual.
    kda_checkpoint_scope = os.environ.get("KDA_CHECKPOINT_SCOPE", "attention").lower()
    if _kda_stride_raw in ("", "auto"):
        kda_block_checkpoint_stride = _auto_gdn2_policy[1] if kda_block_checkpoint else 1
    else:
        kda_block_checkpoint_stride = int(_kda_stride_raw)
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
    _mtp_ckpt_raw = os.environ.get("MTP_CHECKPOINT_BLOCK", "auto").strip().lower()
    if _mtp_ckpt_raw in ("", "auto"):
        mtp_checkpoint_block = _auto_gdn2_policy[2]
    else:
        mtp_checkpoint_block = _mtp_ckpt_raw == "1"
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
