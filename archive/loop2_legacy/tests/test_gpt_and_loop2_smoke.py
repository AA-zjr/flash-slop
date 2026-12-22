"""End-to-end GPT Loop-2 unrolled oracle parity, audit, and KV-cache smoke tests."""

from __future__ import annotations

import pytest

try:
    import torch
    import torch.nn.functional as F
except ImportError:
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

from tests.helpers import assert_parity, compute_parity_metrics, require_cuda, require_triton


def _make_gpt_cfg(
    *,
    n_layer: int,
    loop_steps: int,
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
        ("loop_steps", int(loop_steps)),
        ("activation_checkpoint_mode", "off"),
        ("kda_block_checkpoint", False),
        ("fp8_enabled", False),
        ("sm120_fp4_enabled", False),
    ):
        setattr(cfg, attr, val)
    return cfg


def _keep_gdn2_fp32_params(model) -> None:
    for blk in model.transformer.h:
        if hasattr(blk.attn, "A_log"):
            blk.attn.A_log.data = blk.attn.A_log.data.float()
        if hasattr(blk.attn, "dt_bias"):
            blk.attn.dt_bias.data = blk.attn.dt_bias.data.float()


def _make_loop2_pair(device: torch.device):
    """Build a 4-layer Loop-2 GPT and an identical unrolled 8-layer GPT oracle."""
    from speed.loop2 import install_loop_runtime
    from speed.model.gpt import GPT

    # kda_to_mla_ratio=1 yields (GDN2, MLA, GDN2, MLA) for n_layer=4 and *2 for n_layer=8
    cfg_loop = _make_gpt_cfg(
        n_layer=4,
        loop_steps=2,
        kimi_linear_enabled=True,
        kda_to_mla_ratio=1,
        landmark_enabled=True,
        block_size=64,
        landmark_block_size=16,
    )
    cfg_unrolled = _make_gpt_cfg(
        n_layer=8,
        loop_steps=1,
        kimi_linear_enabled=True,
        kda_to_mla_ratio=1,
        landmark_enabled=True,
        block_size=64,
        landmark_block_size=16,
    )

    torch.manual_seed(77)
    model_loop = GPT(cfg_loop).to(device=device, dtype=torch.bfloat16)
    _keep_gdn2_fp32_params(model_loop)
    install_loop_runtime(model_loop)

    model_ref = GPT(cfg_unrolled).to(device=device, dtype=torch.bfloat16)
    _keep_gdn2_fp32_params(model_ref)

    assert [b.mixer_kind for b in model_loop.transformer.h] == ["GDN2", "MLA", "GDN2", "MLA"]
    assert [b.mixer_kind for b in model_ref.transformer.h] == ["GDN2", "MLA", "GDN2", "MLA"] * 2

    # Copy shared parameters into both passes of the unrolled oracle
    with torch.no_grad():
        model_ref.transformer.wte.weight.copy_(model_loop.transformer.wte.weight)
        model_ref.transformer.ln_f.weight.copy_(model_loop.transformer.ln_f.weight)
        model_ref.landmark_embedding.copy_(model_loop.landmark_embedding)
        if not cfg_loop.tie_embeddings:
            model_ref.lm_head.weight.copy_(model_loop.lm_head.weight)
        for idx in range(4):
            sd = model_loop.transformer.h[idx].state_dict()
            model_ref.transformer.h[idx].load_state_dict(sd)
            model_ref.transformer.h[idx + 4].load_state_dict(sd)

    return model_loop, model_ref


@pytest.mark.integration
@pytest.mark.gpu
@pytest.mark.triton
def test_gpt_loop2_vs_unrolled_oracle_parity_and_audit() -> None:
    device = require_cuda()
    require_triton()

    from speed.loop2 import audit_loop_optimizer_boundary, audit_loop_runtime

    model_loop, model_ref = _make_loop2_pair(device)
    model_loop.train()
    model_ref.train()

    torch.manual_seed(88)
    B = 2
    T_real = int(model_loop.config.training_real_context_size)
    idx = torch.randint(0, 256, (B, T_real), device=device, dtype=torch.long)
    targets = torch.randint(0, 256, (B, T_real), device=device, dtype=torch.long)

    # Forward/backward on unrolled 8-layer oracle
    hidden_ref = model_ref(idx)
    logits_ref = model_ref.lm_head(hidden_ref)
    loss_ref = F.cross_entropy(logits_ref.reshape(-1, logits_ref.size(-1)).float(), targets.reshape(-1))
    loss_ref.backward()

    # Forward/backward on 4-layer Loop-2 model via full forward
    model_loop.zero_grad(set_to_none=True)
    hidden_loop = model_loop(idx)
    logits_loop = model_loop.lm_head(hidden_loop)
    loss_loop = F.cross_entropy(logits_loop.reshape(-1, logits_loop.size(-1)).float(), targets.reshape(-1))
    loss_loop.backward()

    print(
        f"[gpt_loop2] loss_loop={float(loss_loop.item()):.6f} loss_ref={float(loss_ref.item()):.6f} "
        f"hidden={compute_parity_metrics(hidden_loop, hidden_ref)}",
        flush=True,
    )

    assert_parity(
        loss_loop.unsqueeze(0),
        loss_ref.unsqueeze(0),
        atol=2e-2,
        rtol=2e-2,
        min_cos=0.9999,
        name="loop2_loss",
    )

    # Every shared physical block parameter grad must equal sum of pass-0 and pass-1 grads
    for b_idx in range(4):
        for (name, p_loop), (_, p_r0), (_, p_r1) in zip(
            model_loop.transformer.h[b_idx].named_parameters(),
            model_ref.transformer.h[b_idx].named_parameters(),
            model_ref.transformer.h[b_idx + 4].named_parameters(),
        ):
            if p_loop.grad is None:
                continue
            expected_grad = p_r0.grad + p_r1.grad
            assert_parity(
                p_loop.grad,
                expected_grad,
                atol=6e-2,
                rtol=6e-2,
                min_cos=0.99,
                name=f"loop2_blk{b_idx}_{name}",
            )

    # Runtime audit passes on valid Loop-2 model (raises RuntimeError on violation)
    audit_loop_runtime(model_loop, check_buffers=False)

    # Optimizer boundary audit passes for 1 microbatch, and fails closed for mismatched count
    audit_loop_optimizer_boundary(model_loop, microbatches=1)
    with pytest.raises(RuntimeError):
        audit_loop_optimizer_boundary(model_loop, microbatches=1)


@pytest.mark.integration
@pytest.mark.gpu
@pytest.mark.triton
def test_gpt_kv_cache_prefill_decode_equivalence() -> None:
    device = require_cuda()
    require_triton()

    from speed.model.gpt import GPT

    cfg = _make_gpt_cfg(
        n_layer=2,
        loop_steps=1,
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
