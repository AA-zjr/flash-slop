"""Core GDN-2 chunked Triton/FLA attention forward & backward numerical parity tests."""

from __future__ import annotations

from contextlib import contextmanager
import os

import pytest
import torch

from tests.helpers import assert_parity, require_cuda, require_triton


@contextmanager
def _temp_env(overrides: dict[str, str | None]):
    prev = {k: os.environ.get(k) for k in overrides}
    try:
        for k, v in overrides.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        yield
    finally:
        for k, v in prev.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


@pytest.mark.gpu
@pytest.mark.parametrize("seq_len", [128, 197])
def test_gdn2_fused_triton_vs_unfused_flags_parity(seq_len: int) -> None:
    """Verify GDN2Attention fwd+bwd parity with all Triton intra/WY/o_norm fusions ON vs OFF."""
    device = require_cuda()
    require_triton()

    from speed.gdn2 import GDN2Attention, install_gdn2_optimizations
    from speed.gdn2.triton.chunk_gdn2 import USE_FLA_GDN2
    from speed.model.config import GPTConfig

    if not USE_FLA_GDN2:
        pytest.skip("FLA GDN-2 overlay unavailable")

    dtype = torch.bfloat16
    B, C = 1, 256
    cfg = GPTConfig()
    for attr, val in (
        ("n_layer", 2),
        ("n_embd", C),
        ("n_head", 4),
        ("block_size", max(256, seq_len)),
        ("kimi_linear_enabled", True),
        ("kda_to_mla_ratio", 3),
        ("kda_mixer", "gdn2"),
        ("gdn2_head_dim", 64),
        ("gdn2_expand_v", 2.0),
        ("gdn2_num_v_heads", 4),
        ("gdn2_bw_rank", 64),
        ("gdn2_short_conv_kernel_size", 4),
        ("gdn2_use_short_conv", True),
        ("gdn2_allow_neg_eigval", False),
        ("gdn2_safe_gate", True),
        ("gdn2_gate_lower_bound", -5.0),
        ("gdn2_fused", True),
        ("gdn2_fuse_in_norm", False),
        ("gdn2_disable_internal_recompute", "1"),
        ("fp8_enabled", False),
        ("sm120_fp4_enabled", False),
    ):
        setattr(cfg, attr, val)

    torch.manual_seed(2500 + seq_len)
    base = GDN2Attention(cfg, layer_idx=0).to(device=device, dtype=dtype)
    base.A_log.data = base.A_log.data.float()
    base.dt_bias.data = base.dt_bias.data.float()
    base_sd = {k: v.detach().clone() for k, v in base.state_dict().items()}
    del base

    x0 = (torch.randn(B, seq_len, C, device=device) * 0.25).to(dtype)
    dy0 = (torch.randn(B, seq_len, C, device=device) * 0.25).to(dtype)

    def _run(fused_flag: str):
        env = {
            "GDN2_FUSED_BW_IN_KERNEL": fused_flag,
            "GDN2_BWD_FACTORED_WY": fused_flag,
            "GDN2_FUSED_BWD_INTRA_GATE": fused_flag,
            "GDN2_FUSED_FWD_O_NORM": fused_flag,
            "GDN2_TILELANG_WY_INTRA_FUSED": "0",
            "GDN2_TILELANG_CONV_NORM": "0",
        }
        with _temp_env(env):
            mod = GDN2Attention(cfg, layer_idx=0).to(device=device, dtype=dtype)
            mod.A_log.data = mod.A_log.data.float()
            mod.dt_bias.data = mod.dt_bias.data.float()
            mod.load_state_dict(base_sd)
            install_gdn2_optimizations(mod, cfg)
            mod.train()
            mod.zero_grad(set_to_none=True)
            xi = x0.clone().requires_grad_(True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                yi = mod(xi)
                yi.backward(dy0)
            grads = {n: p.grad.detach().clone() for n, p in mod.named_parameters() if p.grad is not None}
            return yi.detach().clone(), xi.grad.detach().clone(), grads

    y_off, dx_off, grads_off = _run("0")
    y_on, dx_on, grads_on = _run("1")

    assert_parity(y_on, y_off, atol=3e-2, rtol=3e-2, min_cos=0.999, name=f"gdn2_core.T{seq_len}.y")
    assert_parity(dx_on, dx_off, atol=5e-2, rtol=5e-2, min_cos=0.997, name=f"gdn2_core.T{seq_len}.dx")
    assert set(grads_on.keys()) == set(grads_off.keys())
    for k in grads_off:
        assert_parity(grads_on[k], grads_off[k], atol=6e-2, rtol=6e-2, min_cos=0.996, name=f"gdn2_core.T{seq_len}.{k}")
