"""Block-level forward/backward parity (Wave 26 residual passthrough & GDN-2 Intra-Card CP)."""

from __future__ import annotations

import copy
import os
from unittest.mock import patch

import pytest

try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]

from tests.helpers import (
    assert_grad_parity,
    assert_parity,
    compute_parity_metrics,
    poison_cuda_allocator,
    require_cuda,
    require_te,
    require_triton,
)


def _make_small_cfg(
    *,
    mixer: str = "mla",
    seq_len: int = 128,
    fp8_enabled: bool = False,
    fp8_scope: str = "mlp_kda_qkv_o",
    outer_ckpt: bool = False,
    recompute_mode: str = "core",
    gdn2_fuse_in_norm: bool = False,
):
    from speed.model.config import GPTConfig

    cfg = GPTConfig()
    is_gdn2 = mixer == "gdn2"
    for attr, val in (
        ("vocab_size", 512),
        ("n_layer", 2),
        ("n_embd", 256),
        ("n_head", 4),
        ("block_size", max(128, int(seq_len))),
        ("kimi_linear_enabled", is_gdn2),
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
        ("gdn2_beta_guard", False),
        ("gdn2_fused", True),
        ("gdn2_fuse_in_norm", bool(gdn2_fuse_in_norm)),
        ("gdn2_internal_recompute_mode", recompute_mode),
        ("gdn2_disable_internal_recompute", "1" if recompute_mode == "none" else "0"),
        ("gdn2_recompute_lowrank_gates", "0"),
        ("gdn2_checkpoint_exclude_o_proj", "1" if outer_ckpt else "0"),
        ("gdn2_outer_save_o_for_replay", "0"),
        ("mla_q_rank", 64),
        ("mla_kv_rank", 64),
        ("mla_qk_nope_head_dim", 48),
        ("mla_qk_rope_head_dim", 16),
        ("mla_v_head_dim", 64),
        ("mla_use_nope", True),
        ("mla_attention_backend", "sdpa"),
        ("landmark_enabled", not is_gdn2),
        ("landmark_backend", "triton"),
        ("landmark_block_size", 64),
        ("gated_attention_enabled", True),
        ("bias", False),
        ("hisa_enabled", False),
        ("mtp_enabled", False),
        ("loop_steps", 1),
        ("activation_checkpoint_mode", "block" if outer_ckpt else "off"),
        ("kda_block_checkpoint", bool(outer_ckpt)),
        ("kda_block_checkpoint_stride", 1),
        ("fp8_enabled", bool(fp8_enabled)),
        ("fp8_scope", fp8_scope),
        ("fp8_mlp_checkpoint", "0"),
        ("sm120_fp4_enabled", False),
    ):
        setattr(cfg, attr, val)
    return cfg


def _keep_gdn2_fp32_params(blk) -> None:
    if hasattr(blk, "attn") and hasattr(blk.attn, "A_log"):
        blk.attn.A_log.data = blk.attn.A_log.data.float()
    if hasattr(blk, "attn") and hasattr(blk.attn, "dt_bias"):
        blk.attn.dt_bias.data = blk.attn.dt_bias.data.float()


@pytest.mark.integration
@pytest.mark.gpu
@pytest.mark.triton
def test_mla_block_residual_passthrough_parity() -> None:
    device = require_cuda()
    require_triton()

    from speed.mla import install_mla_optimizations
    from speed.model.block import Block
    from speed.model.residual_passthrough import get_residual_passthrough_stats

    torch.manual_seed(101)
    mla_env = {
        "MLA_FUSED_PIPELINE": "1",
        "MLA_FUSE_IN_NORM": "1",
        "LANDMARK_BWD_IMPL": "split",
        "LANDMARK_MLA_UNIFIED": "0",
    }
    cfg = _make_small_cfg(mixer="mla", seq_len=128)
    with patch.dict(os.environ, mla_env, clear=False):
        blk_ref = Block(cfg, layer_idx=0).to(device=device, dtype=torch.bfloat16)
        blk_pt = copy.deepcopy(blk_ref)
        install_mla_optimizations(blk_ref, cfg)
        install_mla_optimizations(blk_pt, cfg)
    assert blk_ref.mixer_kind == "MLA" and blk_pt.attn_fuses_norm, (
        f"Expected MLA with attn_fuses_norm=True, got mixer={blk_pt.mixer_kind} fuses={blk_pt.attn_fuses_norm}"
    )

    B, T, C = 2, 128, cfg.n_embd
    x = torch.randn(B, T, C, device=device, dtype=torch.bfloat16) * 0.5
    dy = torch.randn(B, T, C, device=device, dtype=torch.bfloat16) * 0.5

    # Baseline: RESIDUAL_GRAD_PASSTHROUGH=0
    with patch.dict(os.environ, {**mla_env, "RESIDUAL_GRAD_PASSTHROUGH": "0"}, clear=False):
        x_ref = x.detach().clone().requires_grad_(True)
        y_ref = blk_ref(x_ref)
        y_ref.backward(dy)

    # Passthrough: RESIDUAL_GRAD_PASSTHROUGH=1
    get_residual_passthrough_stats(reset=True)
    with patch.dict(os.environ, {**mla_env, "RESIDUAL_GRAD_PASSTHROUGH": "1"}, clear=False):
        x_pt = x.detach().clone().requires_grad_(True)
        y_pt = blk_pt(x_pt)
        y_pt.backward(dy)

    stats = get_residual_passthrough_stats()
    print(
        f"[mla_blk_passthrough] stats={stats} "
        f"y={compute_parity_metrics(y_pt, y_ref)} dx={compute_parity_metrics(x_pt.grad, x_ref.grad)}",
        flush=True,
    )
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

    torch.manual_seed(202)
    cfg = _make_small_cfg(
        mixer="gdn2",
        seq_len=64,
        fp8_enabled=True,
        fp8_scope="mlp_kda_qkv_o",
        outer_ckpt=False,
        recompute_mode="none",
        gdn2_fuse_in_norm=True,
    )

    FP8GlobalStateManager.reset()
    recipe, _ = build_te_fp8_recipe(cfg)
    configure_fp8_runtime(enabled=True, recipe=recipe)

    blk_ref = Block(cfg, layer_idx=0).to(device=device, dtype=torch.bfloat16)
    _keep_gdn2_fp32_params(blk_ref)
    blk_pt = copy.deepcopy(blk_ref)

    # Production install order (speed/optimize.py): GDN-2 frontend fusion BEFORE TE FP8 conversion
    install_gdn2_optimizations(blk_ref, cfg)
    install_gdn2_optimizations(blk_pt, cfg)
    apply_fp8_training_if_enabled(blk_ref, cfg)
    apply_fp8_training_if_enabled(blk_pt, cfg)
    assert blk_pt.mixer_kind == "GDN2" and blk_pt.attn_fuses_norm

    B, T, C = 2, 64, cfg.n_embd
    x = torch.randn(B, T, C, device=device, dtype=torch.bfloat16) * 0.5
    dy = torch.randn(B, T, C, device=device, dtype=torch.bfloat16) * 0.5

    env_base = {
        "GDN2_TILELANG_WY_INTRA_FUSED": "0",
        "GDN2_TILELANG_CONV_NORM": "0",
        "GDN2_INTRACARD_CP": "0",
        "GDN2_REQUIRE_INTRACARD_CP": "0",
    }
    try:
        with patch.dict(os.environ, {**env_base, "RESIDUAL_GRAD_PASSTHROUGH": "0"}, clear=False):
            x_ref = x.detach().clone().requires_grad_(True)
            set_te_first_microbatch(True)
            with te_fp8_autocast_context():
                y_ref = blk_ref(x_ref)
            y_ref.backward(dy)

        FP8GlobalStateManager.reset()
        get_residual_passthrough_stats(reset=True)
        with patch.dict(os.environ, {**env_base, "RESIDUAL_GRAD_PASSTHROUGH": "1"}, clear=False):
            x_pt = x.detach().clone().requires_grad_(True)
            set_te_first_microbatch(True)
            with te_fp8_autocast_context():
                y_pt = blk_pt(x_pt)
            y_pt.backward(dy)
    finally:
        configure_fp8_runtime(enabled=False, recipe=None)

    stats = get_residual_passthrough_stats()
    print(
        f"[gdn2_blk_fp8_passthrough] stats={stats} "
        f"y={compute_parity_metrics(y_pt, y_ref)} dx={compute_parity_metrics(x_pt.grad, x_ref.grad)}",
        flush=True,
    )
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


@pytest.mark.integration
@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.parametrize("outer_ckpt", [False, True])
def test_gdn2_block_intracard_cp_fwd_bwd_parity(outer_ckpt: bool) -> None:
    """L3 GDN-2 Block: CP ON (P=4) vs OFF fwd/bwd parity at T=512 with core recompute & outer_ckpt."""
    device = require_cuda()
    require_triton()

    from fla.ops.common.chunk_delta_h import get_delta_h_wave17_stats
    from speed.gdn2 import install_gdn2_optimizations
    from speed.gdn2.cuda_intracard_cp import get_intracard_cp_stats
    from speed.gdn2.triton.chunk_gdn2 import USE_FLA_GDN2
    from speed.model.block import Block

    if not USE_FLA_GDN2:
        pytest.skip("FLA GDN-2 overlay unavailable")

    B, T, C = 1, 512, 256
    cfg = _make_small_cfg(
        mixer="gdn2",
        seq_len=T,
        fp8_enabled=False,
        outer_ckpt=outer_ckpt,
        recompute_mode="core",
        gdn2_fuse_in_norm=False,
    )

    torch.manual_seed(303 + (1 if outer_ckpt else 0))
    base_blk = Block(cfg, layer_idx=0).to(device=device, dtype=torch.bfloat16)
    _keep_gdn2_fp32_params(base_blk)
    assert base_blk.mixer_kind == "GDN2"
    base_sd = {k: v.detach().clone() for k, v in base_blk.state_dict().items()}
    del base_blk

    x0 = (torch.randn(B, T, C, device=device) * 0.25).to(torch.bfloat16)
    dy0 = (torch.randn(B, T, C, device=device) * 0.25).to(torch.bfloat16)

    def _run(cp_on: bool):
        poison_cuda_allocator(device, num_chunks=2, chunk_mb=8)
        get_intracard_cp_stats(reset=True)
        get_delta_h_wave17_stats(reset=True)
        env = {
            "GDN2_FUSED_BW_IN_KERNEL": "1",
            "GDN2_BWD_FACTORED_WY": "1",
            "GDN2_FUSED_BWD_INTRA_GATE": "1",
            "GDN2_FUSED_FWD_O_NORM": "1",
            "GDN2_FWD_FUSE_H_O_PRE": "1",
            "GDN2_FWD_INTRA_PERSISTENT_G": "1",
            "GDN2_BWD_INTRA_PERSISTENT_G": "1",
            "GDN2_BWD_FUSE_DAV": "1",
            "GDN2_TILELANG_WY_INTRA_FUSED": "0",
            "GDN2_TILELANG_CONV_NORM": "0",
            "GDN2_INTRACARD_CP": "1" if cp_on else "0",
            "GDN2_REQUIRE_INTRACARD_CP": "1" if cp_on else "0",
            "GDN2_INTRACARD_CP_PARTITIONS": "4",
            "GDN2_INTRACARD_CP_CACHE": "1" if cp_on else "0",
            "GDN2_INTRACARD_CP_REUSE_REPLAY": "1",
            "GDN2_INTRACARD_CP_FORCE": "0",
            "RESIDUAL_GRAD_PASSTHROUGH": "0",
        }
        with patch.dict(os.environ, env, clear=False):
            blk = Block(cfg, layer_idx=0).to(device=device, dtype=torch.bfloat16)
            _keep_gdn2_fp32_params(blk)
            blk.load_state_dict(base_sd)
            install_gdn2_optimizations(blk, cfg)
            blk.train()
            blk.zero_grad(set_to_none=True)
            xi = x0.detach().clone().requires_grad_(True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                if outer_ckpt:
                    yi, mem = blk.forward_logical_chunk(xi, memory=None, output_final_state=True)
                    rec_state = mem["recurrent_state"].detach().clone()
                else:
                    yi = blk(xi)
                    rec_state = None
                yi.backward(dy0)
            grads = {n: p.grad.detach().clone() for n, p in blk.named_parameters() if p.grad is not None}
            return (
                yi.detach().clone(),
                rec_state,
                xi.grad.detach().clone(),
                grads,
                get_intracard_cp_stats(),
                get_delta_h_wave17_stats(),
            )

    y_off, st_off, dx_off, grads_off, _cp_off, w17_off = _run(False)
    y_on, st_on, dx_on, grads_on, cp_on, w17_on = _run(True)

    tag = f"gdn2_blk_cp.outer_ckpt={int(outer_ckpt)}"
    worst_cos = 1.0
    worst_name = ""
    for k in sorted(grads_off.keys()):
        if k in grads_on:
            c = compute_parity_metrics(grads_on[k], grads_off[k])["cos_sim"]
            if c < worst_cos:
                worst_cos, worst_name = c, k
    print(
        f"[{tag}] cp_stats={cp_on} w17_stats={w17_on} off_cp_fwd={w17_off['intracard_cp_fwd_hits']}",
        flush=True,
    )
    print(
        f"[{tag}] y={compute_parity_metrics(y_on, y_off)} dx={compute_parity_metrics(dx_on, dx_off)} "
        f"worst_grad_cos={worst_cos:.6f} ({worst_name})",
        flush=True,
    )
    if outer_ckpt:
        print(f"[{tag}] state={compute_parity_metrics(st_on, st_off)}", flush=True)

    assert w17_off["intracard_cp_fwd_hits"] == 0 and w17_off["intracard_cp_bwd_hits"] == 0
    assert cp_on["fallback_hits"] == 0, f"Unexpected CP fallbacks: {cp_on}"
    assert cp_on["cp_cache_misses"] == 0, f"Unexpected CPCache misses: {cp_on}"
    assert w17_on["intracard_cp_fallbacks"] == 0, f"Unexpected Wave17 CP fallbacks: {w17_on}"
    assert w17_on["intracard_cp_fwd_hits"] >= 1
    assert w17_on["intracard_cp_bwd_hits"] >= 1
    assert cp_on["cp_cache_bwd_hits"] >= 1
    if outer_ckpt:
        assert w17_on["fwd_h_o_pre_orig_hits"] >= 1, f"Expected orig_fwd hit under outer_ckpt: {w17_on}"
        assert w17_on["fwd_h_o_pre_replay_skip_y_hits"] >= 1, (
            f"Expected replay_skip_y hit under outer_ckpt: {w17_on}"
        )
        assert cp_on["fwd_hits"] == 1, (
            f"outer_ckpt replay must reuse orig_fwd CPCache (fwd_hits==1), got {cp_on}"
        )
        assert cp_on["cp_cache_outer_replay_hits"] == 1, (
            f"Expected cp_cache_outer_replay_hits == 1 under outer_ckpt, got {cp_on}"
        )
        assert cp_on["cp_cache_fwd_recompute_hits"] == cp_on["cp_cache_outer_replay_hits"], (
            f"outer_ckpt replay saves h and backward should not invoke extra fwd_h recompute: {cp_on}"
        )
    else:
        assert cp_on["cp_cache_outer_replay_hits"] == 0, f"Unexpected outer replay hit: {cp_on}"
        assert cp_on["cp_cache_fwd_recompute_hits"] >= 1, (
            f"uncheckpointed core mode must hit CPCache fwd recompute: {cp_on}"
        )

    assert_parity(y_on, y_off, atol=3e-2, rtol=3e-2, min_cos=0.999, name=f"{tag}.y")
    assert_parity(dx_on, dx_off, atol=5e-2, rtol=5e-2, min_cos=0.997, name=f"{tag}.dx")
    if outer_ckpt:
        assert_parity(st_on, st_off, atol=3e-2, rtol=3e-2, min_cos=0.999, name=f"{tag}.state")
    assert set(grads_on.keys()) == set(grads_off.keys())
    for k in sorted(grads_off.keys()):
        assert_grad_parity(
            grads_on[k],
            grads_off[k],
            atol=6e-2,
            rtol=6e-2,
            min_cos=0.998,
            max_rel_l2=3e-2,
            ulp_mult=4.0,
            dtype="bf16",
            name=f"{tag}.{k}",
        )


@pytest.mark.integration
@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.parametrize("seq_len", [197, 256])
def test_gdn2_block_phase2_cuda_checkpoint_block_parity(seq_len: int) -> None:
    """L3 GDN-2 Block (checkpoint_mode='block'): Phase 1+2 CUDA ON vs OFF across 2 logical chunks."""
    device = require_cuda()
    require_triton()

    from fla.ops.common.chunk_delta_h import get_delta_h_wave17_stats
    from speed.gdn2 import install_gdn2_optimizations
    from speed.gdn2.cuda_kernels import get_gdn2_cuda_stats
    from speed.gdn2.triton.chunk_gdn2 import USE_FLA_GDN2
    from speed.model.block import Block

    if not USE_FLA_GDN2:
        pytest.skip("FLA GDN-2 overlay unavailable")

    B, C = 1, 256
    cfg = _make_small_cfg(
        mixer="gdn2",
        seq_len=seq_len,
        fp8_enabled=False,
        outer_ckpt=True,
        recompute_mode="core",
        gdn2_fuse_in_norm=False,
    )
    assert cfg.activation_checkpoint_mode == "block" and cfg.kda_block_checkpoint is True

    torch.manual_seed(700 + seq_len)
    base_blk = Block(cfg, layer_idx=0).to(device=device, dtype=torch.bfloat16)
    _keep_gdn2_fp32_params(base_blk)
    assert base_blk.mixer_kind == "GDN2"
    if hasattr(base_blk.attn, "A_log"):
        a_log = torch.empty_like(base_blk.attn.A_log.data)
        n_strong = max(1, a_log.numel() - 1)
        a_log[:n_strong] = torch.linspace(0.65, 1.2, n_strong, device=device, dtype=a_log.dtype)
        if a_log.numel() > n_strong:
            a_log[n_strong:] = -0.55
        base_blk.attn.A_log.data = a_log
    base_sd = {k: v.detach().clone() for k, v in base_blk.state_dict().items()}
    del base_blk

    x0 = (torch.randn(B, seq_len, C, device=device) * 0.25).to(torch.bfloat16)
    x1 = (torch.randn(B, seq_len, C, device=device) * 0.25).to(torch.bfloat16)
    dy0 = (torch.randn(B, seq_len, C, device=device) * 0.25).to(torch.bfloat16)
    dy1 = (torch.randn(B, seq_len, C, device=device) * 0.25).to(torch.bfloat16)

    def _run(*, cuda_on: bool):
        poison_cuda_allocator(device, num_chunks=2, chunk_mb=8)
        get_gdn2_cuda_stats(reset=True)
        get_delta_h_wave17_stats(reset=True)
        flag = "1" if cuda_on else "0"
        env = {
            "GDN2_FUSED_BW_IN_KERNEL": "1",
            "GDN2_BWD_FACTORED_WY": "1",
            "GDN2_FUSED_BWD_INTRA_GATE": "1",
            "GDN2_FUSED_FWD_O_NORM": "1",
            "GDN2_FWD_FUSE_H_O_PRE": "1",
            "GDN2_FWD_INTRA_PERSISTENT_G": "1",
            "GDN2_BWD_INTRA_PERSISTENT_G": "1",
            "GDN2_BWD_FUSE_DAV": "1",
            "GDN2_CUDA_CONV_NORM_FWD": flag,
            "GDN2_REQUIRE_CUDA_CONV_NORM_FWD": flag,
            "GDN2_CUDA_CONV_NORM_BWD": flag,
            "GDN2_REQUIRE_CUDA_CONV_NORM_BWD": flag,
            "GDN2_CUDA_WY_INTRA_BWD": flag,
            "GDN2_REQUIRE_CUDA_WY_INTRA_BWD": flag,
            "GDN2_CUDA_BWD_DHU": flag,
            "GDN2_REQUIRE_CUDA_BWD_DHU": flag,
            "GDN2_TILELANG_WY_INTRA_FUSED": "0",
            "GDN2_REQUIRE_TILELANG_WY_INTRA_FUSED": "0",
            "GDN2_TILELANG_CONV_NORM": "0",
            "GDN2_REQUIRE_TILELANG_CONV_NORM": "0",
            "GDN2_CUDA_CONV_LOWRANK_INTRA_WY": "0",
            "GDN2_CUDA_RECOMPUTE_GATE_WY": "0",
            "GDN2_CUDA_RMSNORM_GATE_BWD": "0",
            "GDN2_CUDA_FWD_H_O_RMSNORM": "0",
            "GDN2_CUDA_BWD_CP_FUSED": "0",
            "GDN2_INTRACARD_CP": "0",
            "GDN2_REQUIRE_INTRACARD_CP": "0",
            "RESIDUAL_GRAD_PASSTHROUGH": "0",
        }
        with patch.dict(os.environ, env, clear=False):
            blk = Block(cfg, layer_idx=0).to(device=device, dtype=torch.bfloat16)
            _keep_gdn2_fp32_params(blk)
            blk.load_state_dict(base_sd)
            install_gdn2_optimizations(blk, cfg)
            blk.train()
            blk.zero_grad(set_to_none=True)
            c0 = x0.detach().clone().requires_grad_(True)
            c1 = x1.detach().clone().requires_grad_(True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                y0, mem0 = blk.forward_logical_chunk(c0, memory=None, output_final_state=True)
                y1, mem1 = blk.forward_logical_chunk(c1, memory=mem0, output_final_state=True)
                loss = (y0 * dy0).sum() + (y1 * dy1).sum()
                loss.backward()
            grads = {n: p.grad.detach().clone() for n, p in blk.named_parameters() if p.grad is not None}
            return (
                y0.detach().clone(),
                y1.detach().clone(),
                mem0["recurrent_state"].detach().clone(),
                mem1["recurrent_state"].detach().clone(),
                c0.grad.detach().clone(),
                c1.grad.detach().clone(),
                grads,
                get_gdn2_cuda_stats(),
                get_delta_h_wave17_stats(),
            )

    y0_off, y1_off, s0_off, s1_off, dx0_off, dx1_off, grads_off, cu_off, w17_off = _run(cuda_on=False)
    y0_on, y1_on, s0_on, s1_on, dx0_on, dx1_on, grads_on, cu_on, w17_on = _run(cuda_on=True)

    # Pure FP32 unfused Block oracle so CUDA is never penalized for Triton's BF16 truncation drift
    cfg_fp32 = copy.deepcopy(cfg)
    cfg_fp32.gdn2_fused = False
    cfg_fp32.activation_checkpoint_mode = "off"
    cfg_fp32.kda_block_checkpoint = False
    blk_fp32 = Block(cfg_fp32, layer_idx=0).to(device=device, dtype=torch.float32)
    blk_fp32.load_state_dict({k: v.float() for k, v in base_sd.items()})
    blk_fp32.train()
    blk_fp32.zero_grad(set_to_none=True)
    c0_f = x0.detach().float().requires_grad_(True)
    c1_f = x1.detach().float().requires_grad_(True)
    y0_f, mem0_f = blk_fp32.forward_logical_chunk(c0_f, memory=None, output_final_state=True)
    y1_f, mem1_f = blk_fp32.forward_logical_chunk(c1_f, memory=mem0_f, output_final_state=True)
    ((y0_f * dy0.float()).sum() + (y1_f * dy1.float()).sum()).backward()
    grads_fp32 = {n: p.grad.detach().clone() for n, p in blk_fp32.named_parameters() if p.grad is not None}

    tag = f"gdn2_blk_phase2_ckpt.T{seq_len}"
    assert all(
        cu_off[k] == 0
        for k in ("conv_fwd_hits", "conv_bwd_bf16_hits", "wy_intra_bwd_hits", "bwd_dhu_hits")
    ), cu_off
    assert w17_off["bwd_dhu_cuda_hits"] == 0

    assert cu_on["conv_fwd_hits"] >= 4, f"{tag}: expected >=4 conv_fwd_hits (2 chunks x orig+replay), got {cu_on}"
    assert cu_on["conv_fwd_fallback_hits"] == 0, f"{tag}: unexpected conv_fwd fallback: {cu_on}"
    assert cu_on["conv_bwd_bf16_hits"] >= 2, f"{tag}: expected >=2 conv_bwd_bf16_hits, got {cu_on}"
    assert cu_on["conv_bwd_fallback_hits"] == 0, f"{tag}: unexpected conv_bwd fallback: {cu_on}"
    assert cu_on["wy_intra_bwd_hits"] >= 2, f"{tag}: expected >=2 wy_intra_bwd_hits, got {cu_on}"
    assert cu_on["wy_intra_bwd_fallback_hits"] == 0, f"{tag}: unexpected wy_intra fallback: {cu_on}"
    assert cu_on["bwd_dhu_hits"] >= 2, f"{tag}: expected >=2 bwd_dhu_hits, got {cu_on}"
    assert cu_on["bwd_dhu_fallback_hits"] == 0, f"{tag}: unexpected bwd_dhu fallback: {cu_on}"
    assert w17_on["bwd_dhu_cuda_hits"] >= 2 and w17_on["bwd_dhu_cuda_fallbacks"] == 0, w17_on

    assert_parity(y0_on, y0_off, atol=3e-2, rtol=3e-2, min_cos=0.999, name=f"{tag}.y0")
    assert_parity(y1_on, y1_off, atol=3e-2, rtol=3e-2, min_cos=0.999, name=f"{tag}.y1")
    assert_parity(s0_on, s0_off, atol=3e-2, rtol=3e-2, min_cos=0.999, name=f"{tag}.state0")
    assert_parity(s1_on, s1_off, atol=3e-2, rtol=3e-2, min_cos=0.999, name=f"{tag}.state1")
    assert_parity(dx0_on, dx0_off, atol=5e-2, rtol=5e-2, min_cos=0.998, name=f"{tag}.dx0")
    assert_parity(dx1_on, dx1_off, atol=5e-2, rtol=5e-2, min_cos=0.998, name=f"{tag}.dx1")
    assert set(grads_on.keys()) == set(grads_off.keys())
    for k in sorted(grads_off.keys()):
        if k in ("attn.A_log", "attn.dt_bias") and k in grads_fp32:
            assert_grad_parity(
                grads_on[k],
                grads_fp32[k],
                atol=6e-2,
                rtol=6e-2,
                min_cos=0.998,
                max_rel_l2=3e-2,
                ulp_mult=4.0,
                dtype="bf16",
                name=f"{tag}.{k}_vs_fp32",
            )
            m_cu = compute_parity_metrics(grads_on[k], grads_fp32[k])
            m_tr = compute_parity_metrics(grads_off[k], grads_fp32[k])
            m_ct = compute_parity_metrics(grads_on[k], grads_off[k])
            assert m_cu["rel_l2"] <= m_tr["rel_l2"] + 1e-2, (
                f"{tag}.{k}: CUDA regressed vs Triton against FP32 ({m_cu['rel_l2']:.6g} > {m_tr['rel_l2']:.6g})"
            )
            assert m_ct["cos_sim"] >= 0.998, f"{tag}.{k}: CUDA vs Triton cos_sim={m_ct['cos_sim']:.6f}"
        else:
            assert_grad_parity(
                grads_on[k],
                grads_off[k],
                atol=6e-2,
                rtol=6e-2,
                min_cos=0.998,
                max_rel_l2=3e-2,
                ulp_mult=4.0,
                dtype="bf16",
                name=f"{tag}.{k}",
            )


@pytest.mark.integration
@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.parametrize(
    ("mode_tag", "outer_ckpt", "recompute_mode", "seq_len"),
    [
        ("block_core", True, "core", 2048),
        ("unckpt_core", False, "core", 1024),
        ("h_only", False, "h_only", 1024),
        ("direct_retain", False, "none", 1024),
    ],
)
def test_gdn2_block_phase3_all_cuda_multistep_parity(
    mode_tag: str,
    outer_ckpt: bool,
    recompute_mode: str,
    seq_len: int,
) -> None:
    """L3 multi-step Block parity covering Phase 1+2+3 CUDA stack + AutoCP across ckpt modes."""
    device = require_cuda()
    require_triton()

    from speed.gdn2 import install_gdn2_optimizations
    from speed.gdn2.cuda_kernels import get_gdn2_cuda_stats
    from speed.gdn2.triton.chunk_gdn2 import USE_FLA_GDN2
    from speed.model.block import Block

    if not USE_FLA_GDN2:
        pytest.skip("FLA GDN-2 overlay unavailable")

    B, C = 1, 256
    cfg = _make_small_cfg(
        mixer="gdn2",
        seq_len=seq_len,
        fp8_enabled=False,
        outer_ckpt=outer_ckpt,
        recompute_mode=recompute_mode,
        gdn2_fuse_in_norm=False,
    )
    cfg.gdn2_recompute_lowrank_gates = "1"
    cfg.gdn2_num_v_heads = cfg.n_head

    torch.manual_seed(900 + seq_len + len(mode_tag))
    base_blk = Block(cfg, layer_idx=0).to(device=device, dtype=torch.bfloat16)
    _keep_gdn2_fp32_params(base_blk)
    assert base_blk.mixer_kind == "GDN2"
    if hasattr(base_blk.attn, "A_log"):
        a_log = torch.empty_like(base_blk.attn.A_log.data)
        n_strong = max(1, a_log.numel() - 2)
        a_log[:n_strong] = torch.linspace(0.55, 1.15, n_strong, device=device, dtype=a_log.dtype)
        a_log[n_strong:] = -0.60
        base_blk.attn.A_log.data = a_log
    base_sd = {k: v.detach().clone() for k, v in base_blk.state_dict().items()}
    del base_blk

    steps = []
    for s in range(2):
        steps.append(
            (
                (torch.randn(B, seq_len, C, device=device) * 0.25).to(torch.bfloat16),
                (torch.randn(B, seq_len, C, device=device) * 0.25).to(torch.bfloat16),
                (torch.randn(B, seq_len, C, device=device) * 0.25).to(torch.bfloat16),
                (torch.randn(B, seq_len, C, device=device) * 0.25).to(torch.bfloat16),
            )
        )

    def _run_multistep(*, cuda_on: bool):
        poison_cuda_allocator(device, num_chunks=2, chunk_mb=8)
        get_gdn2_cuda_stats(reset=True)
        flag = "1" if cuda_on else "0"
        need_recompute_gate_wy = flag if (outer_ckpt or recompute_mode != "none") else "0"
        env = {
            "GDN2_FUSED_BW_IN_KERNEL": "1",
            "GDN2_BWD_FACTORED_WY": "1",
            "GDN2_FUSED_BWD_INTRA_GATE": "1",
            "GDN2_FUSED_FWD_O_NORM": "1",
            "GDN2_FWD_FUSE_H_O_PRE": "1",
            "GDN2_FWD_INTRA_PERSISTENT_G": "1",
            "GDN2_BWD_INTRA_PERSISTENT_G": "1",
            "GDN2_BWD_FUSE_DAV": "1",
            "GDN2_CUDA_CONV_NORM_FWD": flag,
            "GDN2_REQUIRE_CUDA_CONV_NORM_FWD": flag,
            "GDN2_CUDA_CONV_NORM_BWD": flag,
            "GDN2_REQUIRE_CUDA_CONV_NORM_BWD": flag,
            "GDN2_CUDA_WY_INTRA_BWD": flag,
            "GDN2_REQUIRE_CUDA_WY_INTRA_BWD": "0",
            "GDN2_CUDA_BWD_DHU": flag,
            "GDN2_REQUIRE_CUDA_BWD_DHU": "0",
            "GDN2_CUDA_RMSNORM_GATE_BWD": flag,
            "GDN2_REQUIRE_CUDA_RMSNORM_GATE_BWD": flag,
            "GDN2_CUDA_CONV_LOWRANK_INTRA_WY": flag,
            "GDN2_REQUIRE_CUDA_CONV_LOWRANK_INTRA_WY": flag,
            "GDN2_CUDA_RECOMPUTE_GATE_WY": need_recompute_gate_wy,
            "GDN2_REQUIRE_CUDA_RECOMPUTE_GATE_WY": need_recompute_gate_wy,
            "GDN2_CUDA_FWD_H_O_RMSNORM": flag,
            "GDN2_REQUIRE_CUDA_FWD_H_O_RMSNORM": flag,
            "GDN2_CUDA_BWD_CP_FUSED": (flag if seq_len >= 2048 else ("auto" if cuda_on else "0")),
            "GDN2_REQUIRE_CUDA_BWD_CP_FUSED": (flag if seq_len >= 2048 else "0"),
            "GDN2_TILELANG_WY_INTRA_FUSED": "0",
            "GDN2_REQUIRE_TILELANG_WY_INTRA_FUSED": "0",
            "GDN2_TILELANG_CONV_NORM": "0",
            "GDN2_REQUIRE_TILELANG_CONV_NORM": "0",
            "GDN2_INTRACARD_CP": flag,
            "GDN2_INTRACARD_CP_PARTITIONS": "auto",
            "GDN2_REQUIRE_INTRACARD_CP": "0",
            "RESIDUAL_GRAD_PASSTHROUGH": "0",
        }
        with patch.dict(os.environ, env, clear=False):
            blk = Block(cfg, layer_idx=0).to(device=device, dtype=torch.bfloat16)
            _keep_gdn2_fp32_params(blk)
            blk.load_state_dict(base_sd)
            install_gdn2_optimizations(blk, cfg)
            blk.train()
            opt = torch.optim.AdamW(blk.parameters(), lr=1e-3, weight_decay=0.0)
            step_records = []
            for x0_s, x1_s, dy0_s, dy1_s in steps:
                opt.zero_grad(set_to_none=True)
                c0 = x0_s.detach().clone().requires_grad_(True)
                c1 = x1_s.detach().clone().requires_grad_(True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    y0, mem0 = blk.forward_logical_chunk(c0, memory=None, output_final_state=True)
                    y1, mem1 = blk.forward_logical_chunk(c1, memory=mem0, output_final_state=True)
                    loss = (y0 * dy0_s).sum() + (y1 * dy1_s).sum()
                    loss.backward()
                grads = {n: p.grad.detach().clone() for n, p in blk.named_parameters() if p.grad is not None}
                opt.step()
                step_records.append(
                    (
                        y0.detach().clone(),
                        y1.detach().clone(),
                        mem0["recurrent_state"].detach().clone(),
                        mem1["recurrent_state"].detach().clone(),
                        c0.grad.detach().clone(),
                        c1.grad.detach().clone(),
                        grads,
                    )
                )
            return step_records, get_gdn2_cuda_stats()

    recs_off, cu_off = _run_multistep(cuda_on=False)
    recs_on, cu_on = _run_multistep(cuda_on=True)

    # Pure FP32 unfused oracle across the same 2 optimizer steps
    cfg_fp32 = copy.deepcopy(cfg)
    cfg_fp32.gdn2_fused = False
    cfg_fp32.activation_checkpoint_mode = "off"
    cfg_fp32.kda_block_checkpoint = False
    blk_fp32 = Block(cfg_fp32, layer_idx=0).to(device=device, dtype=torch.float32)
    blk_fp32.load_state_dict({k: v.float() for k, v in base_sd.items()})
    blk_fp32.train()
    opt_fp32 = torch.optim.AdamW(blk_fp32.parameters(), lr=1e-3, weight_decay=0.0)
    recs_fp32 = []
    for x0_s, x1_s, dy0_s, dy1_s in steps:
        opt_fp32.zero_grad(set_to_none=True)
        c0_f = x0_s.detach().float().requires_grad_(True)
        c1_f = x1_s.detach().float().requires_grad_(True)
        y0_f, mem0_f = blk_fp32.forward_logical_chunk(c0_f, memory=None, output_final_state=True)
        y1_f, mem1_f = blk_fp32.forward_logical_chunk(c1_f, memory=mem0_f, output_final_state=True)
        ((y0_f * dy0_s.float()).sum() + (y1_f * dy1_s.float()).sum()).backward()
        grads_f = {n: p.grad.detach().clone() for n, p in blk_fp32.named_parameters() if p.grad is not None}
        opt_fp32.step()
        recs_fp32.append(
            (
                c0_f.grad.detach().clone(),
                c1_f.grad.detach().clone(),
                grads_f,
            )
        )

    assert all(
        cu_off[k] == 0
        for k in (
            "conv_fwd_hits",
            "conv_bwd_bf16_hits",
            "rmsnorm_gate_bwd_hits",
            "conv_lowrank_intra_wy_orig_hits",
            "conv_lowrank_intra_wy_retain_hits",
            "recompute_gate_wy_hits",
            "fwd_h_o_rmsnorm_bf16_hits",
            "bwd_cp_fused_hits",
        )
    ), cu_off

    assert cu_on["rmsnorm_gate_bwd_hits"] > 0 and cu_on["rmsnorm_gate_bwd_fallback_hits"] == 0, cu_on
    assert cu_on["fwd_h_o_rmsnorm_bf16_hits"] > 0 and cu_on["fwd_h_o_rmsnorm_fallback_hits"] == 0, cu_on
    assert cu_on["conv_lowrank_intra_wy_fallback_hits"] == 0, cu_on
    assert cu_on["conv_bwd_bf16_hits"] > 0 and cu_on["conv_bwd_fallback_hits"] == 0, cu_on
    if seq_len >= 2048:
        assert cu_on["bwd_cp_fused_hits"] > 0 and cu_on["bwd_cp_fused_fallback_hits"] == 0, cu_on
    else:
        assert cu_on["bwd_cp_fused_fallback_hits"] > 0, cu_on
    if outer_ckpt:
        assert cu_on["conv_lowrank_intra_wy_orig_hits"] > 0, cu_on
        assert cu_on["conv_lowrank_intra_wy_retain_hits"] > 0, cu_on
        assert cu_on["recompute_gate_wy_hits"] == 0, cu_on
    else:
        assert cu_on["conv_lowrank_intra_wy_retain_hits"] > 0, cu_on
        if recompute_mode == "core":
            assert cu_on["recompute_gate_wy_hits"] > 0 and cu_on["recompute_gate_wy_fallback_hits"] == 0, cu_on
        else:
            assert cu_on["recompute_gate_wy_hits"] == 0, cu_on

    for s_idx, (
        (y0_off, y1_off, s0_off, s1_off, dx0_off, dx1_off, grads_off),
        (y0_on, y1_on, s0_on, s1_on, dx0_on, dx1_on, grads_on),
        (dx0_fp32, dx1_fp32, grads_fp32),
    ) in enumerate(zip(recs_off, recs_on, recs_fp32, strict=True)):
        tag = f"gdn2_blk_phase3.{mode_tag}.T{seq_len}.step{s_idx}"
        for name, a, b in (
            ("y0", y0_on, y0_off),
            ("y1", y1_on, y1_off),
            ("state0", s0_on, s0_off),
            ("state1", s1_on, s1_off),
            ("dx0", dx0_on, dx0_off),
            ("dx1", dx1_on, dx1_off),
        ):
            assert_grad_parity(
                a, b, atol=6e-2, rtol=6e-2, min_cos=0.998, max_rel_l2=3e-2, ulp_mult=4.0, dtype="bf16", name=f"{tag}.{name}"
            )
        if s_idx == 0:
            for dx_name, dx_cu, dx_tr, dx_f in (
                ("dx0", dx0_on, dx0_off, dx0_fp32),
                ("dx1", dx1_on, dx1_off, dx1_fp32),
            ):
                assert_grad_parity(
                    dx_cu,
                    dx_f,
                    atol=7e-2,
                    rtol=7e-2,
                    min_cos=0.997,
                    max_rel_l2=3.5e-2,
                    ulp_mult=4.0,
                    dtype="bf16",
                    name=f"{tag}.{dx_name}_vs_fp32",
                )
                m_cu_dx = compute_parity_metrics(dx_cu, dx_f)
                m_tr_dx = compute_parity_metrics(dx_tr, dx_f)
                assert m_cu_dx["rel_l2"] <= max(m_tr_dx["rel_l2"] + 1.5e-2, 3e-2), (
                    f"{tag}.{dx_name}: CUDA regressed vs Triton against FP32 ({m_cu_dx['rel_l2']:.6g} > {m_tr_dx['rel_l2']:.6g})"
                )

        _in_proj_parts = (
            "q_proj.weight",
            "k_proj.weight",
            "v_proj.weight",
            "f_proj.0.weight",
            "b_proj.0.weight",
            "w_proj.0.weight",
            "g_proj.0.weight",
        )
        assert set(grads_on) == set(grads_off)
        for k in sorted(grads_on):
            fp32_k = "attn.f_proj.1.weight" if (k == "attn.f_up.weight" and "attn.f_proj.1.weight" in grads_fp32) else k
            ref_fp32 = None
            if k == "attn.in_proj.weight" and all(("attn." + p) in grads_fp32 for p in _in_proj_parts):
                ref_fp32 = torch.cat([grads_fp32["attn." + p] for p in _in_proj_parts], dim=0)
            elif k in ("attn.A_log", "attn.dt_bias", "attn.f_up.weight") and fp32_k in grads_fp32:
                ref_fp32 = grads_fp32[fp32_k]

            if ref_fp32 is not None:
                ref_max = float(ref_fp32.detach().abs().max().item())
                if k == "attn.A_log":
                    eff_atol, eff_rtol, eff_max_rel_l2 = 7e-2, 7e-2, 8e-2
                elif k == "attn.in_proj.weight":
                    eff_atol, eff_rtol, eff_max_rel_l2 = 7e-2, 7e-2, 3.5e-2
                elif ref_max < 0.1:
                    eff_atol, eff_rtol, eff_max_rel_l2 = 6e-2, 6e-2, 6e-2
                else:
                    eff_atol, eff_rtol, eff_max_rel_l2 = 6e-2, 6e-2, 3.5e-2
                m_cu_p = assert_grad_parity(
                    grads_on[k],
                    ref_fp32,
                    atol=eff_atol,
                    rtol=eff_rtol,
                    min_cos=0.997,
                    max_rel_l2=eff_max_rel_l2,
                    ulp_mult=4.0,
                    dtype="bf16",
                    name=f"{tag}.{k}_vs_fp32",
                )
                if ref_max < 0.1:
                    assert m_cu_p["max_abs"] <= 1e-2, (
                        f"{tag}.{k}: small-norm max_abs={m_cu_p['max_abs']:.6g} > 1e-2"
                    )
                m_cu = compute_parity_metrics(grads_on[k], ref_fp32)
                m_tr = compute_parity_metrics(grads_off[k], ref_fp32)
                m_ct = compute_parity_metrics(grads_on[k], grads_off[k])
                assert m_cu["rel_l2"] <= max(m_tr["rel_l2"] + 1.5e-2, 3e-2), (
                    f"{tag}.{k}: CUDA regressed vs Triton against FP32 ({m_cu['rel_l2']:.6g} > {m_tr['rel_l2']:.6g})"
                )
                if k == "attn.in_proj.weight":
                    min_ct_cos = 0.998
                elif k in ("attn.A_log", "attn.dt_bias"):
                    min_ct_cos = 0.995
                else:
                    min_ct_cos = 0.99
                assert m_ct["cos_sim"] >= min_ct_cos, f"{tag}.{k}: CUDA vs Triton cos_sim={m_ct['cos_sim']:.6f}"
            else:
                assert_grad_parity(
                    grads_on[k],
                    grads_off[k],
                    atol=6e-2,
                    rtol=6e-2,
                    min_cos=0.998,
                    max_rel_l2=3e-2,
                    ulp_mult=4.0,
                    dtype="bf16",
                    name=f"{tag}.{k}",
                )
