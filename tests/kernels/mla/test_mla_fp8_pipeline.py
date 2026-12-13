"""Wave 24 MLA FP8 fused pipeline tests (CPU contracts + SM89 TE DelayedScaling parity)."""

from __future__ import annotations

from contextlib import contextmanager
import copy
import os
from typing import Any

import pytest
import torch
import torch.nn as nn

from tests.helpers import assert_parity, require_cuda, require_te, require_triton


@contextmanager
def _env_override(**kwargs: str | None):
    saved = {k: os.environ.get(k) for k in kwargs}
    try:
        for k, v in kwargs.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        yield
    finally:
        for k, prev in saved.items():
            if prev is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = prev


def _make_mla_block_cfg(
    *,
    n_embd: int = 1280,
    n_head: int = 20,
    q_rank: int = 256,
    kv_rank: int = 256,
    block_size: int = 256,
    granularity: str = "headwise",
    mla_qkv_a_precision: str = "fp8",
    fp8_enabled: bool = False,
    landmark_backend: str = "triton",
    remote_top_m: int = 16,
):
    from speed.model.config import GPTConfig

    cfg = GPTConfig()
    for k, v in (
        ("n_layer", 4),
        ("n_embd", n_embd),
        ("n_head", n_head),
        ("block_size", block_size),
        ("kimi_linear_enabled", True),
        ("kda_to_mla_ratio", 3),
        ("kda_mixer", "gdn2"),
        ("mla_kv_rank", kv_rank),
        ("mla_q_rank", q_rank),
        ("mla_qk_nope_head_dim", 48),
        ("mla_qk_rope_head_dim", 16),
        ("mla_v_head_dim", 64),
        ("mla_use_nope", True),
        ("mla_attention_backend", "sdpa"),
        ("mla_fuse_qkv_rope_pack", True),
        ("mla_fuse_gate_o_proj", False),
        ("mla_qkv_a_precision", mla_qkv_a_precision),
        ("mla_recompute_prefix", "1"),
        ("landmark_enabled", True),
        ("landmark_backend", landmark_backend),
        ("landmark_block_size", 64),
        ("landmark_remote_top_m", remote_top_m),
        ("landmark_remote_route_tile", 64),
        ("landmark_remote_route_query_chunk", 2048),
        ("hisa_enabled", False),
        ("hisa_block_top_m", remote_top_m),
        ("hisa_token_top_k", 0),
        ("gated_attention_enabled", True),
        ("gated_attention_position", "sdpa"),
        ("gated_attention_granularity", granularity),
        ("gated_attention_head_specific", True),
        ("gated_attention_activation", "sigmoid"),
        ("fuse_rmsnorm", False),
        ("bias", False),
        ("fp8_enabled", fp8_enabled),
        ("fp8_scope", "mla_proj"),
        ("fp8_recipe", "delayed"),
        ("fp8_format", "hybrid"),
        ("fp8_cache_weights", True),
        ("fp8_mlp_checkpoint", "0"),
        ("sm120_fp4_enabled", False),
        ("loop_steps", 1),
        ("activation_checkpoint_mode", "off"),
        ("kda_block_checkpoint", False),
    ):
        setattr(cfg, k, v)
    return cfg


@pytest.mark.cpu
def test_mla_block_state_dict_invariance_and_cpu_fallback() -> None:
    """Verify block.attn_fuses_norm=True preserves state_dict keys and CPU fwd/bwd/prefill/decode parity."""
    from speed.mla.optimize import install_mla_optimizations
    from speed.model.block import Block

    torch.manual_seed(2401)
    cfg = _make_mla_block_cfg(
        n_embd=128, n_head=2, q_rank=64, kv_rank=64, block_size=128,
        granularity="headwise", fp8_enabled=False, landmark_backend="reference", remote_top_m=0,
    )
    blk_ref = Block(cfg, layer_idx=3)
    assert blk_ref.mixer_kind == "MLA"
    blk_opt = copy.deepcopy(blk_ref)

    sd_before = {k: v.detach().clone() for k, v in blk_opt.state_dict().items()}
    with _env_override(MLA_FUSED_PIPELINE="1", MLA_FUSE_IN_NORM="1", MLA_REQUIRE_FUSED="0", MLA_REQUIRE_FP8_FUSED_PIPELINE="0"):
        summary = install_mla_optimizations(blk_opt, cfg)
    assert summary["fused_pipeline"] is True and blk_opt.attn_fuses_norm is True
    assert "ln_1" not in blk_opt.attn._modules

    sd_after = {k: v for k, v in blk_opt.state_dict().items() if not k.endswith("._extra_state")}
    assert list(sd_before.keys()) == list(sd_after.keys())

    x = torch.randn(1, 64, 128)
    dy = torch.randn_like(x)
    with _env_override(MLA_FUSED_PIPELINE="1", MLA_FUSE_IN_NORM="1", MLA_REQUIRE_FUSED="0", MLA_REQUIRE_FP8_FUSED_PIPELINE="0"):
        xr, xo = x.clone().requires_grad_(True), x.clone().requires_grad_(True)
        yr, yo = blk_ref(xr), blk_opt(xo)
        yr.backward(dy)
        yo.backward(dy)
        assert_parity(yo, yr, dtype="fp32", name="mla_cpu_fallback.y")
        assert_parity(xo.grad, xr.grad, dtype="fp32", name="mla_cpu_fallback.dx")
        assert_parity(blk_opt.ln_1.weight.grad, blk_ref.ln_1.weight.grad, dtype="fp32", name="mla_cpu_fallback.dln1")

        blk_ref.eval()
        blk_opt.eval()
        with torch.no_grad():
            xp = torch.randn(1, 64, 128)
            yp_r, cache_r = blk_ref.forward_prefill(xp, max_cache_len=128)
            yp_o, cache_o = blk_opt.forward_prefill(xp, max_cache_len=128)
            assert_parity(yp_o, yp_r, dtype="fp32", name="mla_cpu_prefill.y")
            xd = torch.randn(1, 1, 128)
            yd_r, _ = blk_ref.decode_step(xd, cache=cache_r)
            yd_o, _ = blk_opt.decode_step(xd, cache=cache_o)
            assert_parity(yd_o, yd_r, dtype="fp32", name="mla_cpu_decode.y")


@pytest.mark.cpu
def test_mla_fail_closed_flags_and_stats_contract() -> None:
    """Verify MLA env validators, legacy 12-key stats, Wave 24 stats reset, and fail-closed CPU error."""
    from speed.mla.fused_pipeline import (
        _MLA_PIPELINE_STATS,
        _resolve_mla_fp8_fused_pipeline,
        _resolve_mla_fuse_in_norm_policy,
        _resolve_mla_require_fp8_fused_pipeline,
        _resolve_mla_slim_saved_act,
        get_mla_pipeline_stats,
        get_wave24_mla_stats,
    )
    from speed.mla.native import NativeMLASelfAttention
    from speed.mla.optimize import install_mla_optimizations

    assert len(_MLA_PIPELINE_STATS) == 12
    get_wave24_mla_stats(reset=True)
    st_clean = get_wave24_mla_stats(reset=False)
    assert all((v is None) if k == "last_fallback_reason" else (v == 0) for k, v in st_clean.items())

    for env_key, fn in (
        ("MLA_FP8_FUSED_PIPELINE", _resolve_mla_fp8_fused_pipeline),
        ("MLA_REQUIRE_FP8_FUSED_PIPELINE", _resolve_mla_require_fp8_fused_pipeline),
        ("MLA_FUSE_IN_NORM", _resolve_mla_fuse_in_norm_policy),
        ("MLA_SLIM_SAVED_ACT", _resolve_mla_slim_saved_act),
    ):
        with _env_override(**{env_key: "bogus_value"}):
            with pytest.raises(RuntimeError):
                fn()

    cfg = _make_mla_block_cfg(n_embd=128, n_head=2, q_rank=64, kv_rank=64, block_size=128)
    mla = NativeMLASelfAttention(cfg, layer_idx=0)
    with _env_override(MLA_FUSED_PIPELINE="1", MLA_REQUIRE_FP8_FUSED_PIPELINE="1", MLA_REQUIRE_FUSED="0"):
        install_mla_optimizations(mla, cfg)
        get_mla_pipeline_stats(reset=True)
        get_wave24_mla_stats(reset=True)
        with pytest.raises(RuntimeError, match="MLA_REQUIRE_FP8_FUSED_PIPELINE=1"):
            mla(torch.randn(1, 64, 128))
        get_mla_pipeline_stats(reset=True)
        get_wave24_mla_stats(reset=True)


@pytest.mark.gpu
@pytest.mark.fp8
@pytest.mark.parametrize("granularity,qkv_a_prec", [("headwise", "fp8"), ("elementwise", "fp8")])
def test_mla_fp8_2step_delayed_scaling_parity(granularity: str, qkv_a_prec: str) -> None:
    """Verify 2-step DelayedScaling TE FP8 MLA fused vs unfused parity (local + remote + padded 548->560)."""
    device = require_cuda()
    require_triton()
    require_te()
    if torch.cuda.get_device_capability(0) < (8, 9):
        pytest.skip("SM8.9+ required for TE FP8 MLA pipeline")

    from transformer_engine.pytorch.quantization import FP8GlobalStateManager
    from speed.fp8.converter import apply_fp8_training_if_enabled, verify_fp8_precision_contract
    from speed.fp8.runtime import build_te_fp8_recipe, configure_fp8_runtime, set_te_first_microbatch, te
    from speed.mla.fused_pipeline import get_mla_pipeline_stats, get_wave24_mla_stats
    from speed.mla.optimize import install_mla_optimizations
    from speed.model.block import Block

    C, H, R, T, NP = 1280, 20, 256, 256, 1536
    torch.manual_seed(2400 + (0 if granularity == "headwise" else 10))
    cfg = _make_mla_block_cfg(
        n_embd=C, n_head=H, q_rank=R, kv_rank=R, block_size=T,
        granularity=granularity, mla_qkv_a_precision=qkv_a_prec, fp8_enabled=True,
    )
    base = Block(cfg, layer_idx=3).to(device=device, dtype=torch.bfloat16)
    base_sd = {k: v.detach().clone() for k, v in base.state_dict().items()}
    del base

    step_inputs = []
    for _ in range(2):
        x0 = torch.randn((1, T, C), device=device, dtype=torch.bfloat16) * 0.5
        dy0 = torch.randn_like(x0) * 0.5
        mem_in = {
            "compressed_kv": torch.randn((1, NP, R), device=device, dtype=torch.bfloat16) * 0.5,
            "k_rope": torch.randn((1, NP, 1, 16), device=device, dtype=torch.bfloat16) * 0.5,
        }
        x1 = torch.randn((1, T, C), device=device, dtype=torch.bfloat16) * 0.5
        dy1 = torch.randn_like(x1) * 0.5
        step_inputs.append(((x0, dy0, None), (x1, dy1, mem_in)))

    def _run_traj(fused: bool) -> dict[tuple[int, int], dict[str, Any]]:
        FP8GlobalStateManager.reset()
        recipe, _ = build_te_fp8_recipe(cfg)
        configure_fp8_runtime(enabled=True, recipe=recipe, cache_weights=True)
        blk = Block(cfg, layer_idx=3).to(device=device, dtype=torch.bfloat16)
        blk.load_state_dict(base_sd)
        env_kw = (
            {
                "MLA_FUSED_PIPELINE": "1",
                "MLA_FP8_FUSED_PIPELINE": "1",
                "MLA_FUSE_IN_NORM": "1",
                "MLA_SLIM_SAVED_ACT": "1",
                "MLA_REQUIRE_FUSED": "1",
                "MLA_REQUIRE_FP8_FUSED_PIPELINE": "1",
            }
            if fused
            else {
                "MLA_FUSED_PIPELINE": "0",
                "MLA_FP8_FUSED_PIPELINE": "0",
                "MLA_FUSE_IN_NORM": "0",
                "MLA_REQUIRE_FUSED": "0",
                "MLA_REQUIRE_FP8_FUSED_PIPELINE": "0",
            }
        )
        with _env_override(**env_kw):
            install_mla_optimizations(blk, cfg)
            apply_fp8_training_if_enabled(blk, cfg)
            verify_fp8_precision_contract(blk, cfg)
            out: dict[tuple[int, int], dict[str, Any]] = {}
            for s_idx, chunks in enumerate(step_inputs):
                for c_idx, (xc, dyc, mem_arg) in enumerate(chunks):
                    blk.zero_grad(set_to_none=True)
                    xi = xc.clone().requires_grad_(True)
                    set_te_first_microbatch(c_idx == 0)
                    with te.fp8_autocast(enabled=True, fp8_recipe=recipe):
                        yi, _ = blk.forward_logical_chunk(xi, memory=mem_arg, max_history_tokens=NP)
                    yi.backward(dyc)
                    if fused and granularity == "headwise" and qkv_a_prec == "fp8":
                        gq = blk.attn.qkv_a_proj.weight.grad
                        assert gq is not None and torch.isfinite(gq).all()
                        assert (gq[548:] == 0).all(), "Non-zero grad in padded rows 548:560"
                    out[(s_idx, c_idx)] = {"y": yi.detach().clone(), "dx": xi.grad.detach().clone()}
            set_te_first_microbatch(None)
            return out

    get_mla_pipeline_stats(reset=True)
    get_wave24_mla_stats(reset=True)
    ref_out = _run_traj(fused=False)
    fus_out = _run_traj(fused=True)

    st_w24 = get_wave24_mla_stats(reset=False)
    assert st_w24["fp8_fused_fwd_hits"] >= 4 and st_w24["fp8_fused_bwd_hits"] >= 4 and st_w24["fp8_fallback_hits"] == 0

    for key in ref_out:
        assert_parity(fus_out[key]["y"], ref_out[key]["y"], atol=8e-2, rtol=8e-2, min_cos=0.995, dtype="fp8", name=f"{granularity}.{key}.y")
        assert_parity(fus_out[key]["dx"], ref_out[key]["dx"], atol=1e-1, rtol=1e-1, min_cos=0.99, dtype="fp8", name=f"{granularity}.{key}.dx")
