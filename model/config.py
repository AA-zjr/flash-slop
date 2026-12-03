"""Model configuration for the GPT hybrid architecture (KDA / GDN-2 + Native MLA)."""

from __future__ import annotations

import os

from ..common import LogicalContextGeometry
from ..mla.landmark.training import LandmarkTrainingGeometry


class GPTConfig:
    """Kimi Linear hybrid: KDA or GDN-2 layers interleaved with Native MLA."""

    vocab_size_requested = int(os.environ.get("VOCAB_SIZE", "65536"))
    vocab_size_multiple = max(1, int(os.environ.get("VOCAB_SIZE_MULTIPLE", "128")))
    vocab_size = ((vocab_size_requested + vocab_size_multiple - 1) // vocab_size_multiple) * vocab_size_multiple
    block_size = int(os.environ.get("BLOCK_SIZE", "8192"))
    n_layer = int(os.environ.get("N_LAYER", "24"))
    n_head = int(os.environ.get("N_HEAD", "16"))
    n_embd = int(os.environ.get("N_EMBD", "1024"))
    loop_steps = int(os.environ.get("LOOP_STEPS", "2"))
    dropout = 0.0
    bias = False
    tie_embeddings = True
    init_std = float(os.environ.get("INIT_STD", "0.02"))

    loss_backend = os.environ.get("LOSS_BACKEND", "cut").lower()
    lm_head_chunk_size = int(os.environ.get("LM_HEAD_CHUNK_SIZE", "512"))
    loss_sanity_max = float(os.environ.get("LOSS_SANITY_MAX", "50.0"))

    # Trunk fused RMSNorm+SiLU MLP (MTP blocks stay unfused; FUSED_MLP=0 uses plain RMSNorm+MLP).
    fused_mlp_enabled = os.environ.get("FUSED_MLP", "1") == "1"
    fused_mlp_backend = os.environ.get("FUSED_MLP_BACKEND", "bf16_gemm").lower()

    # Kimi Linear schedule: ratio KDA/GDN-2 layers per 1 Native MLA (NoPE) layer.
    kimi_linear_enabled = os.environ.get("KIMI_LINEAR", "1") == "1"
    kda_to_mla_ratio = int(os.environ.get("KDA_TO_MLA_RATIO", "3"))
    kda_head_dim = int(os.environ.get("KDA_HEAD_DIM", "128"))
    kda_short_conv_kernel_size = int(os.environ.get("KDA_SHORT_CONV_KERNEL", "4"))
    kda_chunk_size = int(os.environ.get("KDA_CHUNK_SIZE", "64"))
    kda_safe_gate = os.environ.get("KDA_SAFE_GATE", "0") == "1"
    kda_gate_lower_bound = float(os.environ.get("KDA_GATE_LOWER_BOUND", "-5"))
    if kda_safe_gate and not (-5.0 <= kda_gate_lower_bound < 0.0):
        raise RuntimeError(
            f"KDA_SAFE_GATE=1 requires KDA_GATE_LOWER_BOUND in [-5,0), got {kda_gate_lower_bound}"
        )
    kda_mixer = os.environ.get("KDA_MIXER", "kda").strip().lower()
    if kda_mixer not in ("kda", "gdn2"):
        raise RuntimeError(f"KDA_MIXER must be one of: kda, gdn2; got {kda_mixer!r}")
    gdn2_head_dim = int(os.environ.get("GDN2_HEAD_DIM", "128"))
    gdn2_expand_v = float(os.environ.get("GDN2_EXPAND_V", "1.0"))
    gdn2_num_v_heads = int(os.environ.get("GDN2_NUM_V_HEADS", "0"))
    gdn2_short_conv_kernel_size = int(os.environ.get("GDN2_SHORT_CONV_KERNEL", "4"))
    gdn2_use_short_conv = os.environ.get("GDN2_USE_SHORT_CONV", "1") == "1"
    gdn2_allow_neg_eigval = os.environ.get("GDN2_ALLOW_NEG_EIGVAL", "0") == "1"
    gdn2_safe_gate = os.environ.get("GDN2_SAFE_GATE", "0") == "1"
    gdn2_gate_lower_bound = float(os.environ.get("GDN2_GATE_LOWER_BOUND", "-5"))
    gdn2_fused = os.environ.get("GDN2_FUSED", "1") == "1"
    gdn2_fuse_in_norm = os.environ.get("GDN2_FUSE_IN_NORM", "1") == "1"

    mla_use_nope = os.environ.get("MLA_USE_NOPE", "1") == "1"
    mla_kv_rank = int(os.environ.get("MLA_KV_RANK", "256"))
    mla_q_rank = int(os.environ.get("MLA_Q_RANK", "256"))
    mla_qk_nope_head_dim = int(os.environ.get("MLA_QK_NOPE_HEAD_DIM", "48"))
    mla_qk_rope_head_dim = int(os.environ.get("MLA_QK_ROPE_HEAD_DIM", "16"))
    mla_v_head_dim = int(os.environ.get("MLA_V_HEAD_DIM", str(n_embd // n_head)))

    gated_attention_enabled = os.environ.get("GATED_ATTENTION", os.environ.get("GATED_ATTN", "1")) == "1"
    gated_attention_granularity = os.environ.get("GATED_ATTENTION_GRANULARITY", "elementwise").lower()
    gated_attention_head_specific = os.environ.get("GATED_ATTENTION_HEAD_SPECIFIC", "1") == "1"
    gated_attention_activation = os.environ.get("GATED_ATTENTION_ACTIVATION", "sigmoid").lower()
    gated_attention_position = "sdpa"

    landmark_enabled = os.environ.get("LANDMARK_ATTENTION", "0") == "1"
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

    # Logical context carries detached KDA/GDN-2 state and Landmark KV prefixes across chunks.
    logical_context_size = int(os.environ.get("LOGICAL_CONTEXT_SIZE", str(block_size)))
    _logical_geometry = LogicalContextGeometry.from_total_model_positions(
        chunk_model_positions=block_size,
        chunk_real_tokens=training_real_context_size,
        total_model_positions=logical_context_size,
    )
    logical_context_chunks = int(_logical_geometry.chunks)
    logical_real_context_size = int(_logical_geometry.total_real_tokens)
    logical_history_model_positions = int(_logical_geometry.history_model_positions)

    mtp_enabled = os.environ.get("MTP_ENABLED", "0") == "1"
    mtp_depth = int(os.environ.get("MTP_DEPTH", "1"))
    mtp_loss_weight = float(os.environ.get("MTP_LOSS_WEIGHT", "0.1"))
    mtp_chain_mask = os.environ.get("MTP_CHAIN_MASK", "1") == "1"
    mtp_boundary_mask = os.environ.get("MTP_BOUNDARY_MASK", "1") == "1"
    mtp_checkpoint_block = os.environ.get("MTP_CHECKPOINT_BLOCK", "1") == "1"
    mtp_debug_validate_idx = os.environ.get("MTP_DEBUG_VALIDATE_IDX", "0") == "1"
    mtp_pad_to_multiple = int(os.environ.get("MTP_PAD_TO_MULTIPLE", "1"))

    activation_checkpoint_mode = os.environ.get("ACTIVATION_CHECKPOINT_MODE", "block").lower()
    kda_block_checkpoint_stride_env = os.environ.get("KDA_BLOCK_CHECKPOINT_STRIDE")
    kda_block_checkpoint = os.environ.get(
        "KDA_BLOCK_CHECKPOINT",
        "1" if kda_block_checkpoint_stride_env is not None else "0",
    ) == "1"
    # Checkpoint scope for KDA/GDN-2 layers: attention | block | mlp.
    kda_checkpoint_scope = os.environ.get("KDA_CHECKPOINT_SCOPE", "attention").lower()
    kda_block_checkpoint_stride = int(kda_block_checkpoint_stride_env or "1")
    kda_block_checkpoint_offset = int(os.environ.get("KDA_BLOCK_CHECKPOINT_OFFSET", "0"))
    kda_strided_uncheckpointed = os.environ.get("KDA_STRIDED_UNCHECKPOINTED", "1") == "1"
    mla_block_checkpoint = os.environ.get("MLA_BLOCK_CHECKPOINT", "1") == "1"


def is_kimi_kda_layer(config, layer_idx) -> bool:
    """True for KDA/GDN-2 slots (ratio recurrent layers per 1 MLA layer; final layer is MLA)."""
    if not bool(getattr(config, "kimi_linear_enabled", False)):
        return False
    ratio = max(1, int(getattr(config, "kda_to_mla_ratio", 3)))
    layer_no = int(layer_idx) + 1
    if layer_no == int(getattr(config, "n_layer", layer_no)):
        return False
    return (layer_no % (ratio + 1)) != 0
