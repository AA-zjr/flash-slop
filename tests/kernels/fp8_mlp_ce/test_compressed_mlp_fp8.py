"""FP8 compressed MLP, GDN-2 frontend RMSNorm FP8, and TE GEMM accum tests."""

from __future__ import annotations

import inspect
import os
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from tests.helpers import (
    assert_grad_parity,
    assert_parity,
    compute_parity_metrics,
    poison_cuda_allocator,
    require_cuda,
    require_te,
    require_triton,
)


EXPECTED_WAVE23_FP8_STATS_KEYS = {
    "gdn2_frontend_fused_norm_fwd_hits",
    "gdn2_frontend_fused_norm_fwd_colwise_hits",
    "gdn2_frontend_fused_norm_fwd_skip_col_hits",
    "gdn2_frontend_fused_norm_fwd_fallback_hits",
    "gdn2_frontend_fused_norm_bwd_hits",
    "gdn2_frontend_fused_norm_bwd_residual_hits",
    "gdn2_frontend_fused_norm_bwd_dw_inplace_hits",
    "te_linear_inplace_fwd_hits",
    "te_linear_inplace_skip_col_hits",
    "te_linear_inplace_bwd_hits",
    "te_linear_inplace_wgrad_hits",
    "te_linear_inplace_fallback_hits",
    "mlp_k3_grouped_hits",
    "gdn2_o_proj_fp8_e4m3_hits",
    "gdn2_o_proj_fp8_e4m3_fallback_hits",
    "gdn2_dqkv_fp8_e5m2_hits",
    "gdn2_dqkv_fp8_e5m2_fallback_hits",
    "last_fallback_reason",
}


def _reset_te_fp8_state() -> None:
    from transformer_engine.pytorch.quantization import FP8GlobalStateManager

    FP8GlobalStateManager.reset()


@pytest.mark.cpu
@pytest.mark.unit
def test_fp8_frontend_stats_keys_and_reset() -> None:
    from speed.fp8.compressed_mlp import get_wave23_fp8_stats, record_wave23_hit

    get_wave23_fp8_stats(reset=True)
    stats = get_wave23_fp8_stats()
    assert set(stats.keys()) == EXPECTED_WAVE23_FP8_STATS_KEYS
    for k, v in stats.items():
        if k == "last_fallback_reason":
            assert v is None
        else:
            assert v == 0

    record_wave23_hit("gdn2_frontend_fused_norm_bwd_residual_hits")
    assert get_wave23_fp8_stats()["gdn2_frontend_fused_norm_bwd_residual_hits"] == 1
    get_wave23_fp8_stats(reset=True)
    assert get_wave23_fp8_stats()["gdn2_frontend_fused_norm_bwd_residual_hits"] == 0


@pytest.mark.cpu
@pytest.mark.unit
def test_gemm_accum_override_config_parsing() -> None:
    from speed.fp8.runtime import get_fp8_gemm_accum_config

    with patch.dict(
        os.environ,
        {
            "TE_FP8_DGRAD_FAST_ACCUM": "0",
            "TE_FP8_WGRAD_FAST_ACCUM": "1",
        },
        clear=False,
    ):
        cfg = get_fp8_gemm_accum_config()
        assert cfg == {"dgrad_fast_accum": False, "wgrad_fast_accum": True}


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

    from types import SimpleNamespace

    recipe, _ = build_te_fp8_recipe(SimpleNamespace(fp8_recipe="delayed", fp8_format="hybrid"))
    configure_fp8_runtime(enabled=True, recipe=recipe)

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
    with te_fp8_autocast_context():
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
    dw_actual = ln_w.grad if d_ln_w is None else d_ln_w
    assert dw_actual is not None, "Expected in-place ln_w.grad or returned d_ln_w"
    assert_parity(dw_actual, dw_ref, atol=5e-2, rtol=5e-2, min_cos=0.998, name="gdn2_rmsnorm_dw")


@pytest.mark.gpu
@pytest.mark.te
def test_fused_rmsnorm_silu_mlp_fp8_fwd_bwd_parity() -> None:
    device = require_cuda()
    require_te()
    _reset_te_fp8_state()

    from speed.fp8.compressed_mlp import get_compressed_mlp_stats
    from speed.fp8.modules import FusedRMSNormSiLUMLP
    from speed.fp8.runtime import (
        build_te_fp8_recipe,
        configure_fp8_runtime,
        set_te_first_microbatch,
        te_fp8_autocast_context,
    )

    from types import SimpleNamespace

    recipe, _ = build_te_fp8_recipe(SimpleNamespace(fp8_recipe="delayed", fp8_format="hybrid"))
    configure_fp8_runtime(enabled=True, recipe=recipe)

    torch.manual_seed(123)
    B, T, C, H = 2, 64, 256, 512
    eps = 1e-5

    mod = FusedRMSNormSiLUMLP(C, H, eps=eps, bias=False).to(device=device, dtype=torch.bfloat16)
    mod.reset_fused_parameters(0.02)

    x = torch.randn(B, T, C, device=device, dtype=torch.bfloat16, requires_grad=True) * 0.25
    delta = torch.randn(B, T, C, device=device, dtype=torch.bfloat16, requires_grad=True) * 0.25
    dy = torch.randn(B, T, C, device=device, dtype=torch.bfloat16) * 0.25

    ln_w_p = mod.norm_weight_parameter()
    w_up_p = mod.fc1_weight_parameter()
    w_down_p = mod.fc2_weight_parameter()
    assert ln_w_p is not None and w_up_p is not None and w_down_p is not None

    # Reference FP32 computation (forward_residual computes x_sum + fc2(silu(fc1(rmsnorm(x_sum)))))
    x_ref = x.detach().float().requires_grad_(True)
    d_ref = delta.detach().float().requires_grad_(True)
    ln_w_ref = ln_w_p.detach().float().requires_grad_(True)
    w_up_ref = w_up_p.detach().float().requires_grad_(True)
    w_down_ref = w_down_p.detach().float().requires_grad_(True)

    x_sum = x_ref + d_ref
    h_norm = x_sum * torch.rsqrt(x_sum.pow(2).mean(dim=-1, keepdim=True) + eps) * ln_w_ref
    mid = F.silu(F.linear(h_norm, w_up_ref))
    y_ref = x_sum + F.linear(mid, w_down_ref)
    y_ref.backward(dy.float())

    get_compressed_mlp_stats(reset=True)
    # Two steps so TE delayed scaling amax history is populated and exercised
    for step in range(2):
        mod.zero_grad(set_to_none=True)
        x_in = x.detach().clone().requires_grad_(True)
        d_in = delta.detach().clone().requires_grad_(True)
        set_te_first_microbatch(step == 0)
        with te_fp8_autocast_context():
            y_out = mod.forward_residual(x_in, d_in)
        y_out.backward(dy)

    stats = get_compressed_mlp_stats()
    print(f"[compressed_mlp] stats={stats}")
    assert stats["fwd_hits"] > 0 and stats["bwd_hits"] > 0, f"Expected compressed MLP hits > 0, got {stats}"
    assert stats["fwd_fused_add_hits"] > 0, f"Expected residual-add fusion hits > 0, got {stats}"

    assert_parity(y_out, y_ref, atol=8e-2, rtol=8e-2, min_cos=0.99, dtype="fp8", name="mlp_y")
    assert_parity(x_in.grad, x_ref.grad, atol=8e-2, rtol=8e-2, min_cos=0.99, dtype="fp8", name="mlp_dx")
    assert_parity(d_in.grad, d_ref.grad, atol=8e-2, rtol=8e-2, min_cos=0.99, dtype="fp8", name="mlp_ddelta")
    assert_parity(
        w_down_p.grad, w_down_ref.grad, atol=2e-1, rtol=1e-1, min_cos=0.985, dtype="fp8", name="mlp_dw_down"
    )
    assert_parity(
        w_up_p.grad, w_up_ref.grad, atol=2e-1, rtol=1e-1, min_cos=0.985, dtype="fp8", name="mlp_dw_up"
    )
    assert_parity(
        ln_w_p.grad, ln_w_ref.grad, atol=2e-1, rtol=1e-1, min_cos=0.985, dtype="fp8", name="mlp_dln_w"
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

    from types import SimpleNamespace

    recipe, _ = build_te_fp8_recipe(SimpleNamespace(fp8_recipe="delayed", fp8_format="hybrid"))
    configure_fp8_runtime(enabled=True, recipe=recipe)

    torch.manual_seed(7)
    M, K, N = 128, 256, 128
    lin = TEManagedLinear(K, N, bias=False, params_dtype=torch.bfloat16).to(device)
    x = torch.randn(M, K, device=device, dtype=torch.bfloat16) * 0.25
    dy = torch.randn(M, N, device=device, dtype=torch.bfloat16) * 0.25

    x_ref = x.detach().float().requires_grad_(True)
    w_ref = lin.weight.detach().float().requires_grad_(True)
    y_ref = F.linear(x_ref, w_ref)
    y_ref.backward(dy.float())

    for step in range(2):
        lin.zero_grad(set_to_none=True)
        x_in = x.detach().clone().requires_grad_(True)
        set_te_first_microbatch(step == 0)
        with te_fp8_autocast_context():
            y_out = lin(x_in)
        y_out.backward(dy)

    assert_parity(y_out, y_ref, atol=8e-2, rtol=8e-2, min_cos=0.99, dtype="fp8", name="te_lin_y")
    assert_parity(x_in.grad, x_ref.grad, atol=8e-2, rtol=8e-2, min_cos=0.99, dtype="fp8", name="te_lin_dx")
    assert_parity(lin.weight.grad, w_ref.grad, atol=2e-1, rtol=1e-1, min_cos=0.985, dtype="fp8", name="te_lin_dw")


class _GDN2AttnHolder(nn.Module):
    """Minimal `.attn` wrapper so `apply_fp8_training_if_enabled` resolves GDN-2 FQNs."""

    def __init__(self, attn: nn.Module) -> None:
        super().__init__()
        self.attn = attn

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.attn(x)


def _te_non_reentrant_ckpt_with_replay(te_mod, fn, x: torch.Tensor) -> torch.Tensor:
    """Wrap `fn(x)` in `te.checkpoint(..., use_reentrant=False)` with KDA/GDN-2 replay contexts."""
    from fla.ops.kda.replay_cache import checkpoint_replay_contexts

    sig = inspect.signature(te_mod.checkpoint)
    supports_context_fn = ("context_fn" in sig.parameters) or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )
    if supports_context_fn:
        return te_mod.checkpoint(fn, x, use_reentrant=False, context_fn=checkpoint_replay_contexts)

    orig_ctx, replay_ctx = checkpoint_replay_contexts()
    call_phase = [0]

    def _wrapped(inp: torch.Tensor) -> torch.Tensor:
        ctx = orig_ctx if call_phase[0] == 0 else replay_ctx
        call_phase[0] += 1
        with ctx:
            return fn(inp)

    return te_mod.checkpoint(_wrapped, x, use_reentrant=False)


@pytest.mark.gpu
@pytest.mark.fp8
@pytest.mark.te
@pytest.mark.triton
def test_gdn2_outer_ckpt_conv_bwd_e5m2_arming_fp8_parity() -> None:
    """P0-2 L2 GPU: outer-ckpt GDN2Attention (bw_rank=128, short_conv=True) arms E5M2 conv bwd."""
    device = require_cuda()
    require_triton()
    require_te()
    cc = torch.cuda.get_device_capability(device)
    if cc < (8, 9) or cc[0] == 10:
        pytest.skip(f"Fused E5M2 dqkv conv backward targets SM89/SM90/SM120, got sm_{cc[0]}{cc[1]}")

    import transformer_engine.pytorch as te

    from speed.fp8.compressed_mlp import get_wave23_fp8_stats
    from speed.fp8.converter import apply_fp8_training_if_enabled
    from speed.fp8.modules import is_te_linear
    from speed.fp8.runtime import (
        build_te_fp8_recipe,
        configure_fp8_runtime,
        set_te_first_microbatch,
        te_fp8_autocast_context,
    )
    from speed.gdn2 import GDN2Attention, install_gdn2_optimizations
    from speed.gdn2.triton.chunk_gdn2 import USE_FLA_GDN2
    from speed.model.config import GPTConfig

    if not USE_FLA_GDN2:
        pytest.skip("FLA GDN-2 overlay unavailable")

    B, T, C, H = 1, 128, 256, 4
    cfg = GPTConfig()
    for attr, val in (
        ("n_layer", 2),
        ("n_embd", C),
        ("n_head", H),
        ("block_size", max(256, T)),
        ("kimi_linear_enabled", True),
        ("kda_to_mla_ratio", 3),
        ("kda_mixer", "gdn2"),
        ("gdn2_head_dim", 64),
        ("gdn2_expand_v", 2.0),
        ("gdn2_num_v_heads", H),
        ("gdn2_bw_rank", 128),
        ("gdn2_short_conv_kernel_size", 4),
        ("gdn2_use_short_conv", True),
        ("gdn2_allow_neg_eigval", False),
        ("gdn2_safe_gate", True),
        ("gdn2_gate_lower_bound", -5.0),
        ("gdn2_beta_guard", False),
        ("gdn2_fused", True),
        ("gdn2_fuse_in_norm", False),
        ("gdn2_internal_recompute_mode", "none"),
        ("gdn2_disable_internal_recompute", "1"),
        ("gdn2_recompute_lowrank_gates", "0"),
        ("activation_checkpoint_mode", "off"),
        ("kda_block_checkpoint", False),
        ("fp8_enabled", True),
        ("fp8_scope", "mlp_kda_qkv_o"),
        ("fp8_recipe", "delayed"),
        ("fp8_format", "hybrid"),
        ("sm120_fp4_enabled", False),
    ):
        setattr(cfg, attr, val)

    torch.manual_seed(2702)
    base = GDN2Attention(cfg, layer_idx=0).to(device=device, dtype=torch.bfloat16)
    base.A_log.data = torch.zeros_like(base.A_log.data, dtype=torch.float32)
    # Realistic mixed decay distribution: 3 strong-decay heads (75%) + 1 weak-decay head (25%)
    dt_view = base.dt_bias.data.float().view(H, 64)
    dt_view[:3].fill_(-4.0)
    dt_view[3:].fill_(-8.0)
    base.dt_bias.data = dt_view.reshape_as(base.dt_bias.data).contiguous()
    base_sd = {k: v.detach().clone() for k, v in base.state_dict().items()}
    del base

    xs = [(torch.randn(B, T, C, device=device) * 0.25).to(torch.bfloat16) for _ in range(2)]
    dys = [(torch.randn(B, T, C, device=device) * 0.25).to(torch.bfloat16) for _ in range(2)]

    env = {
        "GDN2_FUSED_DQKV_FP8_E5M2": "1",
        "GDN2_REQUIRE_FUSED_DQKV_FP8_E5M2": "1",
        "GDN2_FP8_SPLIT_IN_PROJ": "1",
        "GDN2_FP8_FUSE_FG_DOWN": "1",
        "GDN2_FP8_FUSED_SPLIT_FRONTEND": "1",
        "GDN2_REQUIRE_FP8_FUSED_FRONTEND": "1",
        "GDN2_FUSED_O_PROJ_FP8_E4M3": "1",
        "GDN2_TILELANG_CONV_NORM": "0",
        "GDN2_TILELANG_WY_INTRA_FUSED": "0",
        "GDN2_INTRACARD_CP": "0",
        "GDN2_REQUIRE_INTRACARD_CP": "0",
        "KDA_REPLAY_REUSE": "1",
        "RESIDUAL_GRAD_PASSTHROUGH": "0",
    }

    def _build_holder() -> _GDN2AttnHolder:
        attn = GDN2Attention(cfg, layer_idx=0).to(device=device, dtype=torch.bfloat16)
        attn.A_log.data = attn.A_log.data.float()
        attn.dt_bias.data = attn.dt_bias.data.float()
        attn.load_state_dict(base_sd)
        holder = _GDN2AttnHolder(attn)
        install_gdn2_optimizations(holder, cfg)
        apply_fp8_training_if_enabled(holder, cfg)
        assert is_te_linear(holder.attn.in_proj), "Expected GDN-2 in_proj converted to TE FP8 linear"
        assert holder.attn.bw_rank == 128 and holder.attn.use_short_conv is True
        holder.train()
        return holder

    def _run(use_outer_ckpt: bool):
        _reset_te_fp8_state()
        recipe, _ = build_te_fp8_recipe(cfg)
        configure_fp8_runtime(enabled=True, recipe=recipe)
        get_wave23_fp8_stats(reset=True)
        poison_cuda_allocator(device, num_chunks=2, chunk_mb=8)

        y_last = None
        dx_last = None
        with patch.dict(os.environ, env, clear=False):
            holder = _build_holder()
            configure_fp8_runtime(enabled=True, recipe=recipe)
            # 2 steps to exercise TE DelayedScaling amax history steady-state transition
            for step in range(2):
                holder.zero_grad(set_to_none=True)
                xi = xs[step].detach().clone().requires_grad_(True)
                set_te_first_microbatch(step == 0)
                with te_fp8_autocast_context():
                    if use_outer_ckpt:
                        yi = _te_non_reentrant_ckpt_with_replay(te, holder.attn, xi)
                    else:
                        yi = holder.attn(xi)
                yi.backward(dys[step])
                y_last = yi.detach().clone()
                dx_last = xi.grad.detach().clone()
        grads = {
            n: p.grad.detach().clone()
            for n, p in holder.attn.named_parameters()
            if p.grad is not None
        }
        return y_last, dx_last, grads, get_wave23_fp8_stats()

    try:
        y_ref, dx_ref, grads_ref, stats_ref = _run(use_outer_ckpt=False)
        y_ckpt, dx_ckpt, grads_ckpt, stats_ckpt = _run(use_outer_ckpt=True)
    finally:
        configure_fp8_runtime(enabled=False, recipe=None)
        _reset_te_fp8_state()

    print(
        f"[gdn2_outer_ckpt_dqkv_e5m2] ref_stats={stats_ref} ckpt_stats={stats_ckpt} "
        f"y={compute_parity_metrics(y_ckpt, y_ref)} dx={compute_parity_metrics(dx_ckpt, dx_ref)}",
        flush=True,
    )
    assert stats_ref["gdn2_dqkv_fp8_e5m2_hits"] >= 2
    assert stats_ref["gdn2_dqkv_fp8_e5m2_fallback_hits"] == 0
    assert stats_ckpt["gdn2_dqkv_fp8_e5m2_hits"] >= 2, (
        f"Outer-ckpt GDN-2 failed to arm E5M2 conv bwd: {stats_ckpt}"
    )
    assert stats_ckpt["gdn2_dqkv_fp8_e5m2_fallback_hits"] == 0, (
        f"Unexpected E5M2 conv bwd fallback under outer-ckpt: {stats_ckpt}"
    )

    assert_parity(y_ckpt, y_ref, atol=6e-2, rtol=6e-2, min_cos=0.995, dtype="fp8", name="outer_ckpt_e5m2.y")
    assert_parity(dx_ckpt, dx_ref, atol=8e-2, rtol=8e-2, min_cos=0.99, dtype="fp8", name="outer_ckpt_e5m2.dx")
    assert set(grads_ckpt.keys()) == set(grads_ref.keys())
    for k in sorted(grads_ref.keys()):
        assert_grad_parity(
            grads_ckpt[k],
            grads_ref[k],
            atol=1e-1,
            rtol=1e-1,
            min_cos=0.985,
            max_rel_l2=8e-2,
            ulp_mult=4.0,
            dtype="fp8",
            name=f"outer_ckpt_e5m2.{k}",
        )
