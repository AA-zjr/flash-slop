"""End-to-end GPT KV-cache prefill/decode equivalence smoke test."""

from __future__ import annotations

import pytest

try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]

from tests.helpers import assert_parity, compute_parity_metrics, require_cuda, require_triton


def _make_gpt_cfg(
    *,
    n_layer: int,
    kimi_linear_enabled: bool,
    kda_to_mla_ratio: int = 1,
    landmark_enabled: bool = False,
    block_size: int = 64,
    landmark_block_size: int = 16,
):
    from speed.landmark.training import LandmarkTrainingGeometry
    from speed.model.config import GPTConfig

    cfg = GPTConfig()
    if landmark_enabled:
        geom = LandmarkTrainingGeometry.from_model_length(
            model_length=block_size, block_size=landmark_block_size
        )
        real_len = int(geom.real_length)
        num_blocks = int(geom.num_blocks)
    else:
        real_len = int(block_size)
        num_blocks = 0

    for attr, val in (
        ("vocab_size", 256),
        ("n_layer", int(n_layer)),
        ("n_embd", 128),
        ("n_head", 4),
        ("block_size", int(block_size)),
        ("tie_embeddings", True),
        ("kimi_linear_enabled", bool(kimi_linear_enabled)),
        ("kda_to_mla_ratio", int(kda_to_mla_ratio)),
        ("kda_mixer", "gdn2"),
        ("gdn2_head_dim", 32),
        ("gdn2_expand_v", 1.0),
        ("gdn2_num_v_heads", 4),
        ("gdn2_bw_rank", 32),
        ("gdn2_short_conv_kernel_size", 4),
        ("gdn2_use_short_conv", True),
        ("gdn2_allow_neg_eigval", False),
        ("gdn2_safe_gate", True),
        ("gdn2_gate_lower_bound", -5.0),
        ("gdn2_beta_guard", False),
        ("gdn2_fused", False),
        ("gdn2_fuse_in_norm", False),
        ("mla_q_rank", 64),
        ("mla_kv_rank", 32),
        ("mla_qk_nope_head_dim", 16),
        ("mla_qk_rope_head_dim", 16),
        ("mla_v_head_dim", 32),
        ("mla_use_nope", True),
        ("mla_attention_backend", "sdpa"),
        ("landmark_enabled", bool(landmark_enabled)),
        ("landmark_backend", "reference"),
        ("landmark_block_size", int(landmark_block_size)),
        ("training_real_context_size", real_len),
        ("landmark_num_blocks", num_blocks),
        ("logical_context_size", int(block_size)),
        ("logical_context_chunks", 1),
        ("logical_real_context_size", real_len),
        ("logical_history_model_positions", 0),
        ("hisa_enabled", False),
        ("mtp_enabled", False),
        ("loop_steps", 1),
        ("activation_checkpoint_mode", "off"),
        ("kda_block_checkpoint", False),
        ("fp8_enabled", False),
        ("sm120_fp4_enabled", False),
    ):
        setattr(cfg, attr, val)
    return cfg


@pytest.mark.integration
@pytest.mark.gpu
@pytest.mark.triton
def test_gpt_kv_cache_prefill_decode_equivalence() -> None:
    device = require_cuda()
    require_triton()

    from speed.model.gpt import GPT

    cfg = _make_gpt_cfg(
        n_layer=2,
        kimi_linear_enabled=False,
        landmark_enabled=False,
        block_size=64,
    )
    torch.manual_seed(99)
    model = GPT(cfg).to(device=device, dtype=torch.bfloat16).eval()

    prompt = torch.randint(0, 256, (1, 12), device=device, dtype=torch.long)
    next_tok = torch.randint(0, 256, (1, 1), device=device, dtype=torch.long)
    full_seq = torch.cat([prompt, next_tok], dim=1)

    with torch.no_grad():
        full_hidden = model(full_seq)
        full_logits = model.lm_head(full_hidden)
        expected_last = full_logits[:, -1:, :]

        _prefill_logits, cache = model.prefill_kv_cache(prompt)
        step_logits, _cache2 = model.decode_step(next_tok, cache)

    print(
        f"[gpt_kv_cache] decode={compute_parity_metrics(step_logits, expected_last)}",
        flush=True,
    )
    assert_parity(
        step_logits,
        expected_last,
        atol=3e-2,
        rtol=3e-2,
        min_cos=0.998,
        name="kv_cache_decode_logits",
    )
