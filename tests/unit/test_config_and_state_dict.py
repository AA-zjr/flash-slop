"""Unit tests for GPTConfig defaults, Block state_dict invariance, and NativeRMSNorm isolation."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from speed.gdn2.native import GDN2Attention
from speed.gdn2.triton.frontend_fusion import export_unfused_frontend, fuse_gdn2_frontend
from speed.mla import NativeMLASelfAttention, install_mla_optimizations
from speed.model.block import Block
from speed.model.config import GPTConfig
from speed.rmsnorm import NativeRMSNorm, RMSNorm, install_rmsnorm_optimizations


def _small_block_cfg() -> SimpleNamespace:
    return SimpleNamespace(
        n_embd=64,
        n_head=4,
        n_layer=2,
        kimi_linear_enabled=True,
        kda_to_mla_ratio=3,
        kda_mixer="gdn2",
        gdn2_head_dim=16,
        gdn2_expand_v=1.0,
        gdn2_num_v_heads=4,
        gdn2_bw_rank=0,
        gdn2_short_conv_kernel_size=4,
        gdn2_use_short_conv=True,
        gdn2_allow_neg_eigval=False,
        gdn2_safe_gate=True,
        gdn2_gate_lower_bound=-5.0,
        fuse_rmsnorm=True,
        fp8_enabled=False,
        sm120_fp4_enabled=False,
        loop_steps=1,
        activation_checkpoint_mode="off",
        kda_block_checkpoint=False,
    )


@pytest.mark.cpu
def test_gpt_config_wave15_defaults() -> None:
    cfg = GPTConfig()
    assert cfg.gdn2_head_dim == 64
    assert cfg.gdn2_expand_v == 2.0
    assert cfg.gdn2_bw_rank == 128


@pytest.mark.cpu
def test_block_rmsnorm_upgrade_preserves_state_dict_and_native_isolation() -> None:
    cfg = _small_block_cfg()
    blk = Block(cfg, layer_idx=0)
    assert type(blk.ln_2) is NativeRMSNorm
    assert not hasattr(blk.ln_2, "forward_add")

    sd_before = {k: v.detach().clone() for k, v in blk.state_dict().items()}
    upgraded = install_rmsnorm_optimizations(blk, fuse_rmsnorm=True)
    assert upgraded == 2
    assert isinstance(blk.ln_2, RMSNorm)
    assert hasattr(blk.ln_2, "forward_add")

    sd_after = {k: v for k, v in blk.state_dict().items() if not k.endswith("._extra_state")}
    assert list(sd_before.keys()) == list(sd_after.keys())
    for key, ref_val in sd_before.items():
        assert torch.equal(ref_val, sd_after[key]), f"Weight drift on {key}"


@pytest.mark.cpu
@pytest.mark.parametrize(
    ("k_dim", "expand_v", "bw_rank", "split_te"),
    [
        (32, 2.0, 0, False),
        (32, 2.0, 16, False),
        (32, 2.0, 16, True),
    ],
)
def test_gdn2_frontend_export_roundtrip_and_cpu_parity(
    k_dim: int, expand_v: float, bw_rank: int, split_te: bool
) -> None:
    cfg = GPTConfig()
    for attr, val in (
        ("n_layer", 4),
        ("n_embd", 64),
        ("n_head", 2),
        ("block_size", 32),
        ("kimi_linear_enabled", True),
        ("kda_to_mla_ratio", 3),
        ("kda_mixer", "gdn2"),
        ("gdn2_head_dim", k_dim),
        ("gdn2_expand_v", expand_v),
        ("gdn2_num_v_heads", 2),
        ("gdn2_bw_rank", bw_rank),
        ("gdn2_short_conv_kernel_size", 4),
        ("gdn2_use_short_conv", True),
        ("gdn2_fused", True),
        ("gdn2_fuse_in_norm", False),
        ("fp8_enabled", False),
        ("sm120_fp4_enabled", False),
    ):
        setattr(cfg, attr, val)

    torch.manual_seed(2027 + k_dim + bw_rank + int(split_te))
    ref = GDN2Attention(cfg, layer_idx=0)
    tst = GDN2Attention(cfg, layer_idx=0)
    tst.load_state_dict(ref.state_dict())
    fuse_gdn2_frontend(tst, split_decay=True, split_bw=(not split_te), split_te_outputs=split_te)

    exported = export_unfused_frontend(tst)
    ref_sd = ref.state_dict()
    for name, tensor in exported.items():
        assert torch.equal(tensor, ref_sd[name]), f"Export mismatch on {name}"

    x_r = torch.randn((2, 16, 64), dtype=torch.float32, requires_grad=True)
    x_t = x_r.detach().clone().requires_grad_(True)
    y_r = ref(x_r)
    y_t = tst(x_t)
    torch.testing.assert_close(y_t, y_r, rtol=1e-4, atol=1e-4)

    dy = torch.randn_like(y_r)
    y_r.backward(dy)
    y_t.backward(dy)
    torch.testing.assert_close(x_t.grad, x_r.grad, rtol=1e-4, atol=1e-4)


@pytest.mark.cpu
def test_mla_optimization_preserves_state_dict_keys() -> None:
    cfg = GPTConfig()
    for attr, val in (
        ("n_layer", 4),
        ("n_embd", 128),
        ("n_head", 2),
        ("block_size", 128),
        ("mla_kv_rank", 64),
        ("mla_q_rank", 64),
        ("mla_qk_nope_head_dim", 48),
        ("mla_qk_rope_head_dim", 16),
        ("mla_v_head_dim", 64),
        ("mla_use_nope", True),
        ("landmark_enabled", True),
        ("landmark_backend", "triton"),
        ("landmark_block_size", 64),
        ("gated_attention_enabled", True),
        ("gated_attention_granularity", "elementwise"),
        ("gated_attention_head_specific", True),
        ("gated_attention_activation", "sigmoid"),
        ("fuse_rmsnorm", False),
        ("bias", False),
        ("hisa_enabled", False),
    ):
        setattr(cfg, attr, val)

    mla = NativeMLASelfAttention(cfg, layer_idx=0)
    keys_before = list(mla.state_dict().keys())
    info = install_mla_optimizations(mla, cfg)
    assert info["fused_pipeline"] is True
    keys_after = [k for k in mla.state_dict().keys() if not k.endswith("._extra_state")]
    assert keys_after == keys_before
