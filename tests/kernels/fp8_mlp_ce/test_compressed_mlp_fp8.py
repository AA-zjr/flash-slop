"""FP8 compressed MLP, GDN-2 frontend RMSNorm FP8, and TE GEMM accum tests."""

from __future__ import annotations

import os
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from tests.helpers import assert_parity, require_cuda, require_te


EXPECTED_WAVE23_FP8_STATS_KEYS = {
    "compressed_mlp_hits",
    "compressed_mlp_fallback_hits",
    "fused_rmsnorm_linear_hits",
    "fused_rmsnorm_linear_fallback_hits",
    "gdn2_frontend_rmsnorm_fp8_hits",
    "gdn2_frontend_rmsnorm_fp8_fallback_hits",
    "gdn2_qkv_proj_fp8_e4m3_hits",
    "gdn2_qkv_proj_fp8_e4m3_fallback_hits",
    "gdn2_o_proj_fp8_e4m3_hits",
    "gdn2_o_proj_fp8_e4m3_fallback_hits",
    "gdn2_dqkv_fp8_e5m2_hits",
    "gdn2_dqkv_fp8_e5m2_fallback_hits",
    "wgrad_inplace_accum_hits",
    "wgrad_return_fallback_hits",
    "te_fused_norm_linear_hits",
    "te_fused_norm_linear_fallback_hits",
    "gemm_accum_override_hits",
}


def _reset_te_fp8_state() -> None:
    from transformer_engine.pytorch.fp8 import FP8GlobalStateManager

    FP8GlobalStateManager.reset()


@pytest.mark.unit
def test_wave23_fp8_stats_keys_and_reset() -> None:
    from speed.fp8.compressed_mlp import get_wave23_fp8_stats

    get_wave23_fp8_stats(reset=True)
    stats = get_wave23_fp8_stats()
    assert set(stats.keys()) == EXPECTED_WAVE23_FP8_STATS_KEYS
    assert all(v == 0 for v in stats.values())


@pytest.mark.unit
def test_gemm_accum_override_config_parsing() -> None:
    from speed.fp8.runtime import get_fp8_gemm_accum_config

    with patch.dict(
        os.environ,
        {
            "FP8_GEMM_ACCUM_MODE": "bf16",
            "FP8_GEMM_ACCUM_WGRAD_BF16": "1",
        },
        clear=False,
    ):
        cfg = get_fp8_gemm_accum_config()
        assert isinstance(cfg, dict)
        assert len(cfg) > 0


@pytest.mark.gpu
@pytest.mark.te
def test_gdn2_frontend_rmsnorm_fp8_fwd_bwd_parity() -> None:
    device = require_cuda()
    require_te()
    _reset_te_fp8_state()

    from speed.fp8.compressed_mlp import (
        gdn2_frontend_rmsnorm_bwd,
        gdn2_frontend_rmsnorm_fp8_fwd,
    )
    from speed.fp8.runtime import (
        build_te_fp8_recipe,
        configure_fp8_runtime,
        set_te_first_microbatch,
        te_fp8_autocast_context,
    )
    from transformer_engine.pytorch.module.linear import Linear as TELinear

    configure_fp8_runtime(enabled=True, backend="te")
    recipe = build_te_fp8_recipe()

    torch.manual_seed(42)
    M, C = 128, 256
    eps = 1e-5
    x = torch.randn(M, C, device=device, dtype=torch.bfloat16, requires_grad=True)
    ln_w = torch.nn.Parameter(torch.randn(C, device=device, dtype=torch.bfloat16) * 0.2 + 1.0)
    dy = torch.randn(M, C, device=device, dtype=torch.bfloat16)
    dx_res = torch.randn(M, C, device=device, dtype=torch.bfloat16)

    # Reference FP32 RMSNorm + residual dx
    x_ref = x.detach().float().requires_grad_(True)
    w_ref = ln_w.detach().float().requires_grad_(True)
    rms = torch.rsqrt(x_ref.pow(2).mean(dim=-1, keepdim=True) + eps)
    y_ref = x_ref * rms * w_ref
    y_ref.backward(dy.float())
    dx_ref = x_ref.grad + dx_res.float()
    dw_ref = w_ref.grad

    dummy_lin = TELinear(C, C, bias=False, params_dtype=torch.bfloat16).to(device)
    set_te_first_microbatch(True)
    with te_fp8_autocast_context(enabled=True, fp8_recipe=recipe):
        # Warm up quantizer state once via a forward pass on dummy_lin
        _ = dummy_lin(x.detach())
        in_inp_q = dummy_lin.quantizers["scaling_fwd"][0]
        y_bf16, y_fp8, rstd = gdn2_frontend_rmsnorm_fp8_fwd(
            x.detach(),
            ln_w.detach(),
            eps,
            in_inp_q,
            need_bf16=True,
            need_rstd=True,
            need_colwise=False,
        )
        assert y_fp8 is not None
        assert y_bf16 is not None
        assert rstd is not None
        dx_2d, d_ln_w = gdn2_frontend_rmsnorm_bwd(
            dy,
            x.detach(),
            ln_w.detach(),
            rstd,
            ln_weight_param=ln_w,
            ln_w_dtype=ln_w.dtype,
            requires_dgrad=True,
            requires_ln_wgrad=True,
            dx_residual=dx_res,
        )

    assert_parity(y_bf16, y_ref, atol=2e-2, rtol=2e-2, min_cos=0.999, name="gdn2_rmsnorm_y")
    assert_parity(dx_2d, dx_ref, atol=3e-2, rtol=3e-2, min_cos=0.998, name="gdn2_rmsnorm_dx")
    assert_parity(d_ln_w, dw_ref, atol=5e-2, rtol=5e-2, min_cos=0.998, name="gdn2_rmsnorm_dw")


@pytest.mark.gpu
@pytest.mark.te
def test_fused_rmsnorm_silu_mlp_fp8_fwd_bwd_parity() -> None:
    device = require_cuda()
    require_te()
    _reset_te_fp8_state()

    from speed.fp8.compressed_mlp import get_wave23_fp8_stats
    from speed.fp8.modules import FusedRMSNormSiLUMLP
    from speed.fp8.runtime import (
        build_te_fp8_recipe,
        configure_fp8_runtime,
        set_te_first_microbatch,
        te_fp8_autocast_context,
    )

    configure_fp8_runtime(enabled=True, backend="te")
    recipe = build_te_fp8_recipe()

    torch.manual_seed(123)
    B, T, C, H = 2, 64, 256, 512
    eps = 1e-5

    mod = FusedRMSNormSiLUMLP(C, H, eps=eps, bias=False).to(device=device, dtype=torch.bfloat16)
    mod.reset_fused_parameters(0.02)

    x = torch.randn(B, T, C, device=device, dtype=torch.bfloat16, requires_grad=True)
    delta = torch.randn(B, T, C, device=device, dtype=torch.bfloat16, requires_grad=True)
    dy = torch.randn(B, T, C, device=device, dtype=torch.bfloat16)

    # Reference FP32 computation
    x_ref = x.detach().float().requires_grad_(True)
    d_ref = delta.detach().float().requires_grad_(True)
    ln_w_ref = mod.ln_weight.detach().float().requires_grad_(True)
    w_up_ref = mod.w_up.detach().float().requires_grad_(True)
    w_down_ref = mod.w_down.detach().float().requires_grad_(True)

    x_sum = x_ref + d_ref
    h_norm = x_sum * torch.rsqrt(x_sum.pow(2).mean(dim=-1, keepdim=True) + eps) * ln_w_ref
    mid = F.silu(F.linear(h_norm, w_up_ref))
    y_ref = F.linear(mid, w_down_ref)
    y_ref.backward(dy.float())

    get_wave23_fp8_stats(reset=True)
    # Two steps so TE delayed scaling amax history is populated and exercised
    for step in range(2):
        mod.zero_grad(set_to_none=True)
        x_in = x.detach().clone().requires_grad_(True)
        d_in = delta.detach().clone().requires_grad_(True)
        set_te_first_microbatch(step == 0)
        with te_fp8_autocast_context(enabled=True, fp8_recipe=recipe):
            y_out, _x_merged = mod.forward_residual(x_in, d_in)
        y_out.backward(dy)

    stats = get_wave23_fp8_stats()
    assert stats["compressed_mlp_hits"] > 0, f"Expected compressed_mlp_hits > 0, got {stats}"

    assert_parity(y_out, y_ref, atol=8e-2, rtol=8e-2, min_cos=0.99, dtype="fp8", name="mlp_y")
    assert_parity(x_in.grad, x_ref.grad, atol=8e-2, rtol=8e-2, min_cos=0.99, dtype="fp8", name="mlp_dx")
    assert_parity(
        mod.w_down.grad, w_down_ref.grad, atol=2e-1, rtol=1e-1, min_cos=0.985, dtype="fp8", name="mlp_dw_down"
    )
    assert_parity(
        mod.w_up.grad, w_up_ref.grad, atol=2e-1, rtol=1e-1, min_cos=0.985, dtype="fp8", name="mlp_dw_up"
    )
    assert_parity(
        mod.ln_weight.grad, ln_w_ref.grad, atol=2e-1, rtol=1e-1, min_cos=0.985, dtype="fp8", name="mlp_dln_w"
    )


@pytest.mark.gpu
@pytest.mark.te
def test_te_managed_linear_fp8_fwd_bwd_parity() -> None:
    device = require_cuda()
    require_te()
    _reset_te_fp8_state()

    from speed.fp8.modules import TEManagedLinear
    from speed.fp8.runtime import (
        build_te_fp8_recipe,
        configure_fp8_runtime,
        set_te_first_microbatch,
        te_fp8_autocast_context,
    )

    configure_fp8_runtime(enabled=True, backend="te")
    recipe = build_te_fp8_recipe()

    torch.manual_seed(7)
    M, K, N = 128, 256, 128
    lin = TEManagedLinear(K, N, bias=False, params_dtype=torch.bfloat16).to(device)
    x = torch.randn(M, K, device=device, dtype=torch.bfloat16)
    dy = torch.randn(M, N, device=device, dtype=torch.bfloat16)

    x_ref = x.detach().float().requires_grad_(True)
    w_ref = lin.weight.detach().float().requires_grad_(True)
    y_ref = F.linear(x_ref, w_ref)
    y_ref.backward(dy.float())

    for step in range(2):
        lin.zero_grad(set_to_none=True)
        x_in = x.detach().clone().requires_grad_(True)
        set_te_first_microbatch(step == 0)
        with te_fp8_autocast_context(enabled=True, fp8_recipe=recipe):
            y_out = lin(x_in)
        y_out.backward(dy)

    assert_parity(y_out, y_ref, atol=8e-2, rtol=8e-2, min_cos=0.99, dtype="fp8", name="te_lin_y")
    assert_parity(x_in.grad, x_ref.grad, atol=8e-2, rtol=8e-2, min_cos=0.99, dtype="fp8", name="te_lin_dx")
    assert_parity(lin.weight.grad, w_ref.grad, atol=2e-1, rtol=1e-1, min_cos=0.985, dtype="fp8", name="te_lin_dw")
