"""Block-level forward/backward parity with Wave 26 residual passthrough."""

from __future__ import annotations

import copy
import os
from unittest.mock import patch

import pytest
import torch

from tests.helpers import assert_parity, require_cuda, require_te, require_triton


def _make_small_cfg(*, layer_types: tuple[str, ...]):
    from speed.model.config import GPTConfig

    return GPTConfig(
        vocab_size=512,
        n_layer=len(layer_types),
        n_embd=256,
        n_head=4,
        n_kv_head=4,
        mlp_hidden=512,
        block_size=128,
        layer_types=layer_types,
        gdn_n_heads=4,
        gdn_head_dim=64,
        gdn_value_dim=64,
        mla_q_lora_rank=128,
        mla_kv_lora_rank=64,
        mla_qk_nope_head_dim=32,
        mla_qk_rope_head_dim=32,
        mla_v_head_dim=64,
        mtp_num_tokens=0,
        loop_steps=1,
    )


@pytest.mark.integration
@pytest.mark.gpu
@pytest.mark.triton
def test_mla_block_residual_passthrough_parity() -> None:
    device = require_cuda()
    require_triton()

    from speed.model.block import Block
    from speed.model.residual_passthrough import get_residual_passthrough_stats

    torch.manual_seed(101)
    cfg = _make_small_cfg(layer_types=("mla",))
    blk_ref = Block(cfg, layer_idx=0).to(device=device, dtype=torch.bfloat16)
    blk_pt = copy.deepcopy(blk_ref)

    B, T, C = 2, 64, cfg.n_embd
    x = torch.randn(B, T, C, device=device, dtype=torch.bfloat16) * 0.5
    dy = torch.randn(B, T, C, device=device, dtype=torch.bfloat16) * 0.5

    # Baseline: RESIDUAL_GRAD_PASSTHROUGH=0
    with patch.dict(os.environ, {"RESIDUAL_GRAD_PASSTHROUGH": "0"}, clear=False):
        x_ref = x.detach().clone().requires_grad_(True)
        y_ref = blk_ref(x_ref)
        y_ref.backward(dy)

    # Passthrough: RESIDUAL_GRAD_PASSTHROUGH=1
    get_residual_passthrough_stats(reset=True)
    with patch.dict(os.environ, {"RESIDUAL_GRAD_PASSTHROUGH": "1"}, clear=False):
        x_pt = x.detach().clone().requires_grad_(True)
        y_pt = blk_pt(x_pt)
        y_pt.backward(dy)

    stats = get_residual_passthrough_stats()
    assert stats["fast_path_hits"] > 0, f"Expected residual passthrough fast_path_hits > 0, got {stats}"

    assert_parity(y_pt, y_ref, atol=2e-2, rtol=2e-2, min_cos=0.999, name="mla_blk_y")
    assert_parity(x_pt.grad, x_ref.grad, atol=3e-2, rtol=3e-2, min_cos=0.998, name="mla_blk_dx")
    for (n_ref, p_ref), (_n_pt, p_pt) in zip(
        blk_ref.named_parameters(), blk_pt.named_parameters()
    ):
        if p_ref.grad is None:
            assert p_pt.grad is None, f"Unexpected grad for {n_ref}"
            continue
        assert p_pt.grad is not None, f"Missing grad for {n_ref}"
        assert_parity(
            p_pt.grad, p_ref.grad, atol=5e-2, rtol=5e-2, min_cos=0.995, name=f"mla_blk_grad_{n_ref}"
        )


@pytest.mark.integration
@pytest.mark.gpu
@pytest.mark.te
@pytest.mark.triton
def test_gdn2_block_fp8_residual_passthrough_parity() -> None:
    device = require_cuda()
    require_triton()
    require_te()

    from transformer_engine.pytorch.fp8 import FP8GlobalStateManager

    from speed.fp8.converter import apply_fp8_training_if_enabled
    from speed.fp8.runtime import (
        build_te_fp8_recipe,
        configure_fp8_runtime,
        set_te_first_microbatch,
        te_fp8_autocast_context,
    )
    from speed.gdn2 import install_gdn2_optimizations
    from speed.model.block import Block
    from speed.model.residual_passthrough import get_residual_passthrough_stats

    FP8GlobalStateManager.reset()
    configure_fp8_runtime(enabled=True, backend="te")
    recipe = build_te_fp8_recipe()

    torch.manual_seed(202)
    cfg = _make_small_cfg(layer_types=("gdn",))
    cfg.fp8_enabled = True
    cfg.fp8_scope = "mlp_kda_qkv_o"
    blk_ref = Block(cfg, layer_idx=0).to(device=device, dtype=torch.bfloat16)
    blk_pt = copy.deepcopy(blk_ref)

    apply_fp8_training_if_enabled(blk_ref, cfg)
    apply_fp8_training_if_enabled(blk_pt, cfg)
    install_gdn2_optimizations(blk_ref)
    install_gdn2_optimizations(blk_pt)

    B, T, C = 2, 64, cfg.n_embd
    x = torch.randn(B, T, C, device=device, dtype=torch.bfloat16) * 0.5
    dy = torch.randn(B, T, C, device=device, dtype=torch.bfloat16) * 0.5

    with patch.dict(os.environ, {"RESIDUAL_GRAD_PASSTHROUGH": "0"}, clear=False):
        x_ref = x.detach().clone().requires_grad_(True)
        set_te_first_microbatch(True)
        with te_fp8_autocast_context(enabled=True, fp8_recipe=recipe):
            y_ref = blk_ref(x_ref)
        y_ref.backward(dy)

    FP8GlobalStateManager.reset()
    get_residual_passthrough_stats(reset=True)
    with patch.dict(os.environ, {"RESIDUAL_GRAD_PASSTHROUGH": "1"}, clear=False):
        x_pt = x.detach().clone().requires_grad_(True)
        set_te_first_microbatch(True)
        with te_fp8_autocast_context(enabled=True, fp8_recipe=recipe):
            y_pt = blk_pt(x_pt)
        y_pt.backward(dy)

    stats = get_residual_passthrough_stats()
    assert stats["fast_path_hits"] > 0, f"Expected GDN-2 residual passthrough fast_path_hits > 0, got {stats}"

    assert_parity(y_pt, y_ref, atol=5e-2, rtol=5e-2, min_cos=0.995, dtype="fp8", name="gdn2_blk_y")
    assert_parity(
        x_pt.grad, x_ref.grad, atol=8e-2, rtol=8e-2, min_cos=0.99, dtype="fp8", name="gdn2_blk_dx"
    )
    for (n_ref, p_ref), (_n_pt, p_pt) in zip(
        blk_ref.named_parameters(), blk_pt.named_parameters()
    ):
        if p_ref.grad is None:
            assert p_pt.grad is None, f"Unexpected grad for {n_ref}"
            continue
        assert p_pt.grad is not None, f"Missing grad for {n_ref}"
        assert_parity(
            p_pt.grad,
            p_ref.grad,
            atol=1e-1,
            rtol=1e-1,
            min_cos=0.985,
            dtype="fp8",
            name=f"gdn2_blk_grad_{n_ref}",
        )
