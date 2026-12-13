"""End-to-end GPT Loop-2 unrolled oracle parity, audit, and KV-cache smoke tests."""

from __future__ import annotations

import pytest
import torch

from tests.helpers import assert_parity, require_cuda, require_triton


def _make_loop2_pair(device: torch.device):
    """Build a 4-layer Loop-2 GPT and an identical unrolled 8-layer GPT oracle."""
    from speed.loop2 import install_loop_runtime
    from speed.model.config import GPTConfig
    from speed.model.gpt import GPT

    base_pattern = ("gdn", "mla", "gdn", "mla")
    common_kwargs = dict(
        vocab_size=256,
        n_embd=128,
        n_head=4,
        n_kv_head=4,
        mlp_hidden=256,
        block_size=64,
        gdn_n_heads=4,
        gdn_head_dim=32,
        gdn_value_dim=32,
        mla_q_lora_rank=64,
        mla_kv_lora_rank=32,
        mla_qk_nope_head_dim=16,
        mla_qk_rope_head_dim=16,
        mla_v_head_dim=32,
        mtp_num_tokens=0,
    )

    cfg_loop = GPTConfig(
        n_layer=4,
        layer_types=base_pattern,
        loop_steps=2,
        **common_kwargs,
    )
    cfg_unrolled = GPTConfig(
        n_layer=8,
        layer_types=base_pattern * 2,
        loop_steps=1,
        **common_kwargs,
    )

    torch.manual_seed(77)
    model_loop = GPT(cfg_loop).to(device=device, dtype=torch.bfloat16)
    install_loop_runtime(model_loop)
    model_ref = GPT(cfg_unrolled).to(device=device, dtype=torch.bfloat16)

    # Copy shared parameters into both passes of the unrolled oracle
    with torch.no_grad():
        model_ref.transformer.wte.weight.copy_(model_loop.transformer.wte.weight)
        model_ref.transformer.ln_f.weight.copy_(model_loop.transformer.ln_f.weight)
        if not cfg_loop.tie_word_embeddings:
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
    B, T = 2, 32
    idx = torch.randint(0, 256, (B, T), device=device, dtype=torch.long)
    targets = torch.randint(0, 256, (B, T), device=device, dtype=torch.long)

    # Forward/backward on unrolled 8-layer oracle
    loss_ref = model_ref(idx, targets=targets)
    if isinstance(loss_ref, tuple):
        loss_ref = loss_ref[0]
    loss_ref.backward()

    # Forward/backward on 4-layer Loop-2 model via full forward
    model_loop.zero_grad(set_to_none=True)
    loss_loop = model_loop(idx, targets=targets)
    if isinstance(loss_loop, tuple):
        loss_loop = loss_loop[0]
    loss_loop.backward()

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

    from speed.model.config import GPTConfig
    from speed.model.gpt import GPT

    cfg = GPTConfig(
        vocab_size=256,
        n_layer=2,
        n_embd=128,
        n_head=4,
        n_kv_head=4,
        mlp_hidden=256,
        block_size=64,
        layer_types=("mla", "mla"),
        mla_q_lora_rank=64,
        mla_kv_lora_rank=32,
        mla_qk_nope_head_dim=16,
        mla_qk_rope_head_dim=16,
        mla_v_head_dim=32,
        mtp_num_tokens=0,
        loop_steps=1,
    )
    torch.manual_seed(99)
    model = GPT(cfg).to(device=device, dtype=torch.bfloat16).eval()

    prompt = torch.randint(0, 256, (1, 12), device=device, dtype=torch.long)
    next_tok = torch.randint(0, 256, (1, 1), device=device, dtype=torch.long)
    full_seq = torch.cat([prompt, next_tok], dim=1)

    with torch.no_grad():
        full_logits = model(full_seq)
        if isinstance(full_logits, tuple):
            full_logits = full_logits[0]
        expected_last = full_logits[:, -1:, :]

        _prefill_logits, cache = model.prefill_kv_cache(prompt)
        step_logits, _cache2 = model.decode_step(next_tok, cache)

    assert_parity(
        step_logits,
        expected_last,
        atol=3e-2,
        rtol=3e-2,
        min_cos=0.998,
        name="kv_cache_decode_logits",
    )
