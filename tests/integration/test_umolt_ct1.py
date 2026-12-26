"""Integration and contract tests for U-MoLT-CT1 encoder/decoder loops, MoLA, and FP8 runtime."""

from __future__ import annotations

import copy
import importlib
import os
from pathlib import Path
from typing import Any

import pytest
import torch

from speed.checkpoint.weights import load_matching_model_weights
from speed.mla.gating import get_fused_gate_stats
from speed.mla.kernels_bshd import get_wave24_mla_stats
from speed.mla.mola import (
    get_mola_stats,
    mola_attention,
    mola_joint_attention_eager,
    umolt_pack_kv_qknorm,
    umolt_rmsnorm64,
)
from speed.mla.optimize import install_mla_optimizations
from speed.mla.sm120_fp8_attn import (
    can_use_mola_sm120_fp8_bwd,
    can_use_mola_sm120_fp8_fwd,
    get_mla_sm120_fp8_attn_stats,
)
import speed.model.config as cfg_mod
from speed.model.config import GPTConfig
from speed.model.gpt import GPT
from speed.model.recompute_planner import plan_fine_grained_recompute_schedule
from speed.model.residual_passthrough import get_residual_passthrough_stats
from tests.helpers import compute_parity_metrics, poison_cuda_allocator, require_cuda, require_te, require_triton


def _tiny_umolt_config(
    *,
    umolt_enabled: bool = True,
    umolt_num_loops: int = 2,
    umolt_detach_loop_feedback: bool = True,
    umolt_depth_sources: str = "all",
    landmark_enabled: bool = False,
    fp8_enabled: bool = False,
    n_layer: int = 8,
    n_embd: int = 256,
    n_head: int = 4,
    block_size: int = 128,
    mtp_enabled: bool = False,
) -> GPTConfig:
    cfg = GPTConfig()
    for attr, val in (
        ("vocab_size", 512),
        ("block_size", int(block_size)),
        ("n_layer", int(n_layer)),
        ("n_head", int(n_head)),
        ("n_embd", int(n_embd)),
        ("bias", False),
        ("tie_embeddings", True),
        ("kimi_linear_enabled", True),
        ("kda_mixer", "gdn2"),
        ("kda_to_mla_ratio", 3),
        ("gdn2_head_dim", int(n_embd // n_head)),
        ("gdn2_expand_v", 1.0),
        ("gdn2_num_v_heads", int(n_head)),
        ("gdn2_bw_rank", 64),
        ("gdn2_short_conv_kernel_size", 4),
        ("gdn2_use_short_conv", True),
        ("gdn2_allow_neg_eigval", False),
        ("gdn2_safe_gate", True),
        ("gdn2_gate_lower_bound", -5.0),
        ("gdn2_beta_guard", False),
        ("mla_enabled", True),
        ("mla_use_nope", True),
        ("mla_q_rank", 64),
        ("mla_kv_rank", 64),
        ("mla_qk_nope_head_dim", 48),
        ("mla_qk_rope_head_dim", 16),
        ("mla_v_head_dim", 64),
        ("gated_attention_enabled", True),
        ("gated_attention_position", "sdpa"),
        ("gated_attention_granularity", "elementwise"),
        ("gated_attention_head_specific", True),
        ("gated_attention_activation", "sigmoid"),
        ("landmark_enabled", bool(landmark_enabled)),
        ("landmark_block_size", 64),
        ("hisa_enabled", False),
        ("training_real_context_size", int(block_size)),
        ("loop_steps", 1),
        ("loop_core_start", 0),
        ("loop_core_end", int(n_layer)),
        ("umolt_enabled", bool(umolt_enabled)),
        ("umolt_encoder_layers", int(n_layer // 2)),
        ("umolt_num_loops", int(umolt_num_loops)),
        ("umolt_detach_loop_feedback", bool(umolt_detach_loop_feedback)),
        ("umolt_depth_sources", str(umolt_depth_sources)),
        ("umolt_qk_norm", True),
        ("umolt_decoder_gdn2_mode", "ct1"),
        ("fp8_enabled", bool(fp8_enabled)),
        ("sm120_fp4_enabled", False),
        ("mtp_enabled", bool(mtp_enabled)),
        ("mtp_depth", 1 if mtp_enabled else 0),
        ("fuse_rmsnorm", True),
        ("activation_checkpoint_mode", "off"),
        ("kda_block_checkpoint", False),
        ("gdn2_outer_ckpt_ordinals", None),
        ("gdn2_outer_save_o_ordinals", None),
        ("fp8_mlp_outer_ckpt_blocks", None),
        ("mlp_recompute_fc1_blocks", None),
        ("fp8_mlp_checkpoint", "0"),
    ):
        setattr(cfg, attr, val)
    return cfg


# =============================================================================
# Gate 0: CPU / Contract Tests (run in local preflight)
# =============================================================================


@pytest.mark.cpu
@pytest.mark.contract
def test_umolt_num_loops_ge_2_fail_closed_and_legacy_zero_regression():
    saved = dict(os.environ)
    try:
        # P0-5: UMOLT_ENABLED=1 with UMOLT_NUM_LOOPS=1 must fail closed before Step-1 optimizer crash.
        os.environ["UMOLT_ENABLED"] = "1"
        os.environ["UMOLT_NUM_LOOPS"] = "1"
        os.environ["UMOLT_LOOP_LOSS_WEIGHTS"] = "1"
        os.environ["LOOP_STEPS"] = "1"
        with pytest.raises(RuntimeError, match="UMOLT_NUM_LOOPS must be >= 2"):
            importlib.reload(cfg_mod)

        # Valid UMOLT_NUM_LOOPS=2 passes.
        os.environ["UMOLT_NUM_LOOPS"] = "2"
        os.environ["UMOLT_LOOP_LOSS_WEIGHTS"] = "1,2"
        importlib.reload(cfg_mod)
        assert cfg_mod.GPTConfig.umolt_enabled is True
        assert cfg_mod.GPTConfig.umolt_num_loops == 2

        # Zero regression when UMOLT_ENABLED=0: UMOLT_NUM_LOOPS=1 is ignored.
        os.environ["UMOLT_ENABLED"] = "0"
        os.environ["UMOLT_NUM_LOOPS"] = "1"
        os.environ["LOOP_STEPS"] = "1"
        importlib.reload(cfg_mod)
        assert cfg_mod.GPTConfig.umolt_enabled is False
    finally:
        os.environ.clear()
        os.environ.update(saved)
        importlib.reload(cfg_mod)


@pytest.mark.cpu
@pytest.mark.contract
def test_umolt_recompute_planner_accounting_and_no_silent_cap():
    common = dict(
        kda_mixer="gdn2",
        sm120_fp4_enabled=False,
        n_layer=32,
        n_embd=2048,
        n_head=32,
        head_dim=64,
        kda_to_mla_ratio=3,
        batch_size=1,
        seq_len=16384,
        logical_chunks=4,
        mtp_enabled=True,
        total_vram_bytes=32 << 30,
        budget_frac="auto",
        fp8_mlp_compress_act=True,
        mla_fp8_slim_act=True,
    )
    plan_legacy = plan_fine_grained_recompute_schedule(
        **common, loop_steps=1, umolt_enabled=False
    )
    plan_detach = plan_fine_grained_recompute_schedule(
        **common,
        loop_steps=1,
        umolt_enabled=True,
        umolt_num_loops=2,
        umolt_detach_loop_feedback=True,
        umolt_encoder_layers=16,
    )
    plan_nodetach3 = plan_fine_grained_recompute_schedule(
        **common,
        loop_steps=3,
        umolt_enabled=True,
        umolt_num_loops=3,
        umolt_detach_loop_feedback=False,
        umolt_encoder_layers=16,
    )
    # No-detach with 3 loops must NOT be silently capped at 2!
    assert plan_nodetach3["summary"]["loop_steps"] == 3
    assert plan_nodetach3["summary"]["effective_layers"] == 3 * 32
    # Check unconstrained 80 GiB peak directly: U-MoLT overhead must strictly increase est_peak_gib!
    common_80g = dict(common, total_vram_bytes=80 << 30)
    plan_leg_80g = plan_fine_grained_recompute_schedule(
        **common_80g, loop_steps=1, umolt_enabled=False
    )
    plan_det_80g = plan_fine_grained_recompute_schedule(
        **common_80g,
        loop_steps=1,
        umolt_enabled=True,
        umolt_num_loops=2,
        umolt_detach_loop_feedback=True,
        umolt_encoder_layers=16,
    )
    assert plan_det_80g["summary"]["est_peak_gib"] > plan_leg_80g["summary"]["est_peak_gib"]

    # Check 32 GiB RTX 5090 tight budget: planner stays within budget and tightens tiers for U-MoLT.
    assert plan_detach["summary"]["est_peak_gib"] <= plan_detach["summary"]["budget_gib"]
    assert (
        plan_detach["summary"]["outer_save_o_count"] < plan_legacy["summary"]["outer_save_o_count"]
        or plan_detach["summary"]["outer_ckpt_count"] > plan_legacy["summary"]["outer_ckpt_count"]
        or plan_detach["summary"]["fp8_mlp_outer_ckpt_count"] > plan_legacy["summary"]["fp8_mlp_outer_ckpt_count"]
        or plan_detach["summary"]["mlp_fc1_recompute_count"] > plan_legacy["summary"]["mlp_fc1_recompute_count"]
        or plan_detach["summary"]["gdn2_recompute_lowrank_gates"] != plan_legacy["summary"]["gdn2_recompute_lowrank_gates"]
    )
    # 3-loop no-detach must be strictly tighter (higher peak or more checkpointing) than 2-loop detach.
    assert (
        plan_nodetach3["summary"]["est_peak_gib"] >= plan_detach["summary"]["est_peak_gib"]
        or plan_nodetach3["summary"]["outer_ckpt_count"] >= plan_detach["summary"]["outer_ckpt_count"]
        or plan_nodetach3["summary"]["fp8_mlp_outer_ckpt_count"] >= plan_detach["summary"]["fp8_mlp_outer_ckpt_count"]
    )


@pytest.mark.cpu
@pytest.mark.contract
def test_umolt_warmstart_adaptation_and_distributed_world_size_guard():
    # P1-5: distributed.py must recognize LONG_TRAIN_ALLOW_UMOLT_ADAPTATION=1 alongside LOOP_EXPANSION.
    dist_src = Path("speed/runtime/distributed.py").read_text(encoding="utf-8")
    assert dist_src.count("LONG_TRAIN_ALLOW_UMOLT_ADAPTATION") >= 2

    # P2-3: load_matching_model_weights must adapt Loop-1 checkpoint into UMOLT_ENABLED=1 GPT.
    torch.manual_seed(7)
    cfg_l1 = _tiny_umolt_config(umolt_enabled=False)
    cfg_um = _tiny_umolt_config(umolt_enabled=True)
    m_l1 = GPT(cfg_l1)
    m_um = GPT(cfg_um)
    sd_l1 = copy.deepcopy(m_l1.state_dict())
    missing, unexpected, skipped = load_matching_model_weights(m_um, sd_l1)
    assert unexpected == []
    # Only tied lm_head.weight (if skipped) is allowed in skipped; zero shape mismatches!
    assert all(reason == "tied_lm_head_skip" for _, _, reason in skipped), f"Unexpected skips: {skipped}"
    assert missing == [] or missing == ["lm_head.weight"], f"Unexpected missing keys: {missing}"

    # Decoder layer 7 (MLA) q_a_proj and kv_a_proj_with_mqa must match Loop-1 qkv_a_proj slices!
    dec_mla = m_um.transformer.h[7].attn
    l1_qkv_w = sd_l1["transformer.h.7.attn.qkv_a_proj.weight"]
    q_rank = cfg_l1.mla_q_rank
    kv_rope = cfg_l1.mla_kv_rank + cfg_l1.mla_qk_rope_head_dim
    gate_dim = dec_mla.sdpa_output_gate_dim
    expected_qa = torch.cat((l1_qkv_w[:q_rank], l1_qkv_w[q_rank + kv_rope : q_rank + kv_rope + gate_dim]), dim=0)
    expected_kva = l1_qkv_w[q_rank : q_rank + kv_rope]
    assert torch.allclose(dec_mla.q_a_proj.weight, expected_qa, atol=1e-6)
    assert torch.allclose(dec_mla.kv_a_proj_with_mqa.weight, expected_kva, atol=1e-6)


@pytest.mark.cpu
@pytest.mark.contract
def test_umolt_cpu_end_to_end_contracts_depth_first_and_cached_prefill():
    torch.manual_seed(11)
    cfg = _tiny_umolt_config(umolt_enabled=True, landmark_enabled=False, mtp_enabled=True)
    model = GPT(cfg)
    summary = install_mla_optimizations(model, cfg)
    # Truthful install summary: U-MoLT MLA layers do not use legacy fused_pipeline.
    assert summary["umolt_mla_layers"] == 2
    assert summary["fused_pipeline_layers"] == 0
    assert summary["fused_pipeline"] is False
    assert summary["fused_in_norm"] == 2

    idx = torch.randint(0, cfg.vocab_size, (1, 16), dtype=torch.long)

    # P2-1: cache_tok_emb_for_mtp=False must leave _mtp_cached_tok_emb as None.
    hidden0, z0, _ = model.forward_umolt_loop(
        idx,
        loop_idx=0,
        prev_z=None,
        run_decoder=False,
        cache_tok_emb_for_mtp=False,
    )
    assert hidden0 is None
    assert z0.shape == (1, 16, cfg.n_embd)
    assert model._mtp_cached_tok_emb is None

    # Loop 1 with cache_tok_emb_for_mtp=True populates cache and produces finite hidden states.
    hidden1, z1, _ = model.forward_umolt_loop(
        idx,
        loop_idx=1,
        prev_z=z0.detach(),
        run_decoder=True,
        cache_tok_emb_for_mtp=True,
    )
    assert hidden1 is not None and torch.isfinite(hidden1).all()
    assert model._mtp_cached_tok_emb is not None

    # P2-1: cached prefill matches training forward logits!
    model.eval()
    with torch.no_grad():
        logits_train = model.lm_head(model(idx))
        logits_cached, _state = model.umolt_fixed_loop_step(idx, num_loops=2)
    m = compute_parity_metrics(logits_cached, logits_train)
    assert m["max_abs"] < 1e-4, f"Cached prefill diverged from training forward: {m}"

    # P1-3: depth_sources='first' skips redundant own_kv on subsequent Encoder MLA layers
    # when prev_z is not None and prev_depth_kv is non-empty.
    enc_mla = model.transformer.h[3].attn
    x_in = torch.randn(1, 16, cfg.n_embd)
    prev_z_in = torch.randn(1, 16, cfg.n_embd)
    d0 = (torch.randn(1, 16, cfg.n_head, 64), torch.randn(1, 16, cfg.n_head, 64))
    with torch.no_grad():
        out_skip, own_kv_skip, _ = enc_mla.forward_umolt_encoder(
            x_in, prev_z=prev_z_in, prev_depth_kv=[d0], depth_sources="first"
        )
    assert own_kv_skip is None
    assert torch.isfinite(out_skip).all()


@pytest.mark.cpu
@pytest.mark.contract
def test_mola_and_sm120_fp8_fail_closed_validation():
    saved = dict(os.environ)
    try:
        os.environ["MOLA_BACKEND"] = "triton"
        os.environ["MOLA_REQUIRE_TRITON"] = "1"
        q = torch.randn(1, 64, 4, 64, dtype=torch.bfloat16)
        k = torch.randn_like(q)
        v = torch.randn_like(q)
        bad_dv = torch.randn(1, 64, 4, 32, dtype=torch.bfloat16)
        with pytest.raises(RuntimeError, match="MOLA_REQUIRE_TRITON=1"):
            mola_attention(q, k, v, depth_kv=[(k, bad_dv)], strict=True, landmark_enabled=True)

        os.environ["MLA_SM120_FP8_ATTN"] = "all"
        os.environ["MLA_REQUIRE_SM120_FP8_ATTN"] = "0"
        ok_f, reason_f = can_use_mola_sm120_fp8_fwd(q, k, v, has_remote=False)
        assert not ok_f and reason_f == "non_cuda"
        lse = torch.zeros(1, 4, 64, dtype=torch.float32)
        ok_b, reason_b = can_use_mola_sm120_fp8_bwd(q, k, v, q, q, lse, has_remote=False)
        assert not ok_b and reason_b == "non_cuda"
    finally:
        os.environ.clear()
        os.environ.update(saved)


# =============================================================================
# Gate 1 / 2 / 3: GPU Verification Tests (run on single-boot RTX 5090 sm_120a)
# =============================================================================


@pytest.mark.gpu
def test_gpu_umolt_pack_kv_qknorm_parity_and_bwd():
    dev = require_cuda()
    require_triton()
    poison_cuda_allocator(dev, num_chunks=2, chunk_mb=8)
    torch.manual_seed(123)

    B, T, H = 2, 128, 8
    kv_ref = torch.randn(B, T, H, 112, device=dev, dtype=torch.bfloat16, requires_grad=True)
    kr_ref = torch.randn(B, T, 1, 16, device=dev, dtype=torch.bfloat16, requires_grad=True)
    w_ref = torch.randn(64, device=dev, dtype=torch.bfloat16, requires_grad=True)
    eps = 1e-6

    kv_opt = kv_ref.detach().clone().requires_grad_(True)
    kr_opt = kr_ref.detach().clone().requires_grad_(True)
    w_opt = w_ref.detach().clone().requires_grad_(True)

    # Eager golden reference
    kn_r, v_r = kv_ref.split([48, 64], dim=-1)
    k_cat = torch.cat((kn_r, kr_ref.expand(B, T, H, 16)), dim=-1)
    kf = k_cat.float()
    rstd = torch.rsqrt(kf.pow(2).mean(dim=-1, keepdim=True) + eps)
    k_r = (kf * rstd * w_ref.float()).to(torch.bfloat16)
    v_r = v_r.contiguous()

    class _DummyNorm:
        def __init__(self, w: torch.Tensor, e: float):
            self.weight = w
            self.eps = e
            self.zero_centered_gamma = False

    get_mola_stats(reset=True)
    res = umolt_pack_kv_qknorm(kv_opt, kr_opt, _DummyNorm(w_opt, eps), qk_nope_head_dim=48, v_head_dim=64)
    assert res is not None
    k_o, v_o = res
    assert get_mola_stats()["fused_pack_kv_qknorm_hits"] == 1

    gk = torch.randn_like(k_r)
    gv = torch.randn_like(v_r)
    (k_r * gk + v_r * gv).sum().backward()
    (k_o * gk + v_o * gv).sum().backward()

    for name, a, r in (
        ("k_out", k_o, k_r),
        ("v_out", v_o, v_r),
        ("dkv", kv_opt.grad, kv_ref.grad),
        ("dk_rope", kr_opt.grad, kr_ref.grad),
        ("dw", w_opt.grad, w_ref.grad),
    ):
        m = compute_parity_metrics(a, r)
        print(f"[pack_kv_qknorm] {name}: {m}")
        assert m["cos_sim"] > 0.999 and m["rel_l2"] < 2e-2, f"{name} mismatch: {m}"


@pytest.mark.gpu
@pytest.mark.parametrize("strict_causal", [True, False])
@pytest.mark.parametrize("with_remote", [False, True])
def test_gpu_mola_sm120_fp8_fwd_bwd_parity_and_prefix_recompute(strict_causal: bool, with_remote: bool):
    dev = require_cuda()
    require_triton()
    cc = torch.cuda.get_device_capability(dev)
    if cc < (12, 0):
        pytest.skip(f"SM120a test requires cc >= 12.0, got {cc}")

    poison_cuda_allocator(dev, num_chunks=2, chunk_mb=16)
    torch.manual_seed(42 + int(strict_causal) * 10 + int(with_remote) * 100)

    B, T, H, D = 1, 192, 4, 64
    num_slots = 2 if strict_causal else 0
    q_ref = (torch.randn(B, T, H, D, device=dev, dtype=torch.bfloat16) * 0.4).requires_grad_(True)
    k_ref = (torch.randn(B, T, H, D, device=dev, dtype=torch.bfloat16) * 0.4).requires_grad_(True)
    v_ref = (torch.randn(B, T, H, D, device=dev, dtype=torch.bfloat16) * 0.4).requires_grad_(True)
    dk_refs = [(torch.randn(B, T, H, D, device=dev, dtype=torch.bfloat16) * 0.4).requires_grad_(True) for _ in range(num_slots)]
    dv_refs = [(torch.randn(B, T, H, D, device=dev, dtype=torch.bfloat16) * 0.4).requires_grad_(True) for _ in range(num_slots)]

    q_opt = q_ref.detach().clone().requires_grad_(True)
    k_opt = k_ref.detach().clone().requires_grad_(True)
    v_opt = v_ref.detach().clone().requires_grad_(True)
    dk_opts = [t.detach().clone().requires_grad_(True) for t in dk_refs]
    dv_opts = [t.detach().clone().requires_grad_(True) for t in dv_refs]

    prefix_compressed = None
    routes = None
    top_m = 0
    pk_ref = pv_ref = None
    if with_remote:
        # Use NP=128 (2 blocks) with top_m=2 so sparse routing covers the exact same blocks as full eager ref!
        NP, R = 128, 64
        pc = torch.randn(B, NP, R, device=dev, dtype=torch.bfloat16) * 0.3
        pr = torch.randn(B, NP, 1, 16, device=dev, dtype=torch.bfloat16) * 0.3
        w_kv_b = torch.randn(H * 112, R, device=dev, dtype=torch.bfloat16) * 0.1
        kn_w = (torch.ones(64, device=dev, dtype=torch.bfloat16) + 0.1 * torch.randn(64, device=dev, dtype=torch.bfloat16))
        top_m = 2
        routes = torch.tensor([0, 1], device=dev, dtype=torch.int32).view(1, 1, 1, 2).expand(B, H, T // 64, 2).contiguous()
        active_mask = torch.ones((B * H, 2), device=dev, dtype=torch.uint8)
        prefix_compressed = (pc, pr, w_kv_b, active_mask, kn_w, 1e-6, 48)

        from speed.landmark.mla_prefix import expand_mla_prefix

        with torch.no_grad():
            pk_ref, pv_ref = expand_mla_prefix(
                pc, pr, w_kv_b, n_head=H, qk_nope_head_dim=48, v_head_dim=64, k_norm_weight=kn_w, k_norm_eps=1e-6
            )

    # Independent golden oracle (exact FP32 eager Landmark + MoLA depth merge)
    if with_remote:
        assert pk_ref is not None and pv_ref is not None
        k_full = torch.cat((pk_ref.transpose(1, 2), k_ref), dim=1)
        v_full = torch.cat((pv_ref.transpose(1, 2), v_ref), dim=1)
        out_ref = mola_joint_attention_eager(
            q_ref,
            k_full,
            v_full,
            depth_kv=list(zip(dk_refs, dv_refs)),
            strict=strict_causal,
            landmark_enabled=True,
            landmark_block_size=64,
            query_start=int(pk_ref.size(2)),
        )
    else:
        out_ref = mola_joint_attention_eager(
            q_ref,
            k_ref,
            v_ref,
            depth_kv=list(zip(dk_refs, dv_refs)),
            strict=strict_causal,
            landmark_enabled=True,
            landmark_block_size=64,
        )

    go = torch.randn_like(out_ref)
    (out_ref * go).sum().backward()

    saved = dict(os.environ)
    try:
        os.environ["MOLA_BACKEND"] = "triton"
        os.environ["MOLA_REQUIRE_TRITON"] = "1"
        os.environ["MLA_SM120_FP8_ATTN"] = "all"
        os.environ["MLA_SM120_FP8_ACCUM"] = "f32"
        os.environ["MLA_REQUIRE_SM120_FP8_ATTN"] = "1"

        get_mola_stats(reset=True)
        get_mla_sm120_fp8_attn_stats(reset=True)

        # Hook saved tensors to prove recompute_prefix=True does NOT retain expanded prefix_k/v!
        saved_shapes: list[tuple[int, ...]] = []

        def _pack(t: torch.Tensor) -> torch.Tensor:
            saved_shapes.append(tuple(t.shape))
            return t

        with torch.autograd.graph.saved_tensors_hooks(_pack, lambda x: x):
            out_opt = mola_attention(
                q_opt,
                k_opt,
                v_opt,
                depth_kv=list(zip(dk_opts, dv_opts)),
                strict=strict_causal,
                landmark_enabled=True,
                landmark_block_size=64,
                prefix_compressed=prefix_compressed,
                recompute_prefix=with_remote,
                routes=routes,
                top_m=top_m,
            )
        (out_opt * go).sum().backward()

        m_stats = get_mola_stats()
        s_stats = get_mla_sm120_fp8_attn_stats()
        print(f"[mola_sm120_fp8 strict={strict_causal} remote={with_remote}] mola={m_stats} sm120={s_stats}")

        assert s_stats["mola_fwd_hits"] == 1
        assert s_stats["mola_bwd_dq_hits"] == 1
        assert s_stats["mola_bwd_dkdv_hits"] == 1
        assert s_stats["fallback_hits"] == 0
        assert m_stats["sm120_fp8_landmark_hits"] == 1
        if num_slots > 0:
            assert m_stats["depth_merge_direct_hits"] == 1
        if with_remote:
            assert m_stats["prefix_recompute_hits"] == 1
            assert (B, H, 128, 64) not in saved_shapes, f"Expanded prefix leaked into saved_tensors: {saved_shapes}"

        checks = [
            ("out", out_opt, out_ref, 0.995, 0.08),
            ("dq", q_opt.grad, q_ref.grad, 0.99, 0.12),
            ("dk_seq", k_opt.grad, k_ref.grad, 0.99, 0.12),
            ("dv_seq", v_opt.grad, v_ref.grad, 0.99, 0.12),
        ]
        for i in range(num_slots):
            checks.append((f"dk_d{i}", dk_opts[i].grad, dk_refs[i].grad, 0.99, 0.12))
            checks.append((f"dv_d{i}", dv_opts[i].grad, dv_refs[i].grad, 0.99, 0.12))

        for name, a, r, min_cos, max_rl2 in checks:
            m = compute_parity_metrics(a, r)
            print(f"  {name}: cos={m['cos_sim']:.6f} rel_l2={m['rel_l2']:.5f} max_abs={m['max_abs']:.5f}")
            assert torch.isfinite(a).all(), f"{name} has non-finite values!"
            assert m["cos_sim"] >= min_cos and m["rel_l2"] <= max_rl2, f"{name} parity failed: {m}"
    finally:
        os.environ.clear()
        os.environ.update(saved)


@pytest.mark.gpu
def test_gpu_umolt_te_fp8_mem_kv_cache_and_single_amax_reduce():
    dev = require_cuda()
    require_triton()
    require_te()
    torch.manual_seed(99)

    from speed.fp8.runtime import (
        set_te_first_microbatch,
        set_te_is_first_fp8_module,
        te_fp8_autocast_context,
    )
    from speed.fp8.te_compat import _te_FP8GlobalStateManager
    from speed.optimize import install_model_optimizations

    saved = dict(os.environ)
    try:
        os.environ["FP8_ENABLED"] = "1"
        os.environ["TE_FP8_CACHE_WEIGHTS"] = "1"
        os.environ["MLA_SM120_FP8_ATTN"] = "all" if torch.cuda.get_device_capability(dev) >= (12, 0) else "0"
        os.environ["RESIDUAL_GRAD_PASSTHROUGH"] = "1"
        os.environ["REQUIRE_RESIDUAL_GRAD_PASSTHROUGH"] = "1"

        cfg = _tiny_umolt_config(
            umolt_enabled=True,
            umolt_num_loops=2,
            landmark_enabled=False,
            fp8_enabled=True,
            n_layer=8,
            n_embd=256,
            n_head=4,
            block_size=128,
        )
        model = GPT(cfg).to(device=dev, dtype=torch.bfloat16)
        install_model_optimizations(model, cfg)
        model.train()

        idx = torch.randint(0, cfg.vocab_size, (1, 128), device=dev, dtype=torch.long)

        # --- P0-4 + P1-1: Count FP8 amax reductions & verify fused gate/residual_passthrough ---
        orig_reduce = _te_FP8GlobalStateManager.reduce_and_update_fp8_tensors
        counts = {"fwd": 0, "bwd": 0}

        def _counting_reduce(*args: Any, **kwargs: Any):
            is_fwd = kwargs.get("forward", args[0] if args else True)
            counts["fwd" if is_fwd else "bwd"] += 1
            return orig_reduce(*args, **kwargs)

        _te_FP8GlobalStateManager.reduce_and_update_fp8_tensors = staticmethod(_counting_reduce)
        try:
            for detach_fb in (True, False):
                counts["fwd"] = 0
                counts["bwd"] = 0
                get_wave24_mla_stats(reset=True)
                get_fused_gate_stats(reset=True)
                get_residual_passthrough_stats(reset=True)
                model.zero_grad(set_to_none=True)

                prev_z = None
                deferred = None
                joint = None
                with te_fp8_autocast_context():
                    for r in range(2):
                        if detach_fb:
                            set_te_is_first_fp8_module(r == 1)
                        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                            h_r, z_r, _ = model.forward_umolt_loop(
                                idx,
                                loop_idx=r,
                                prev_z=prev_z,
                                is_first_microbatch=True,
                                run_decoder=True,
                                is_first_decoder_pass=(r == 0),
                                cache_tok_emb_for_mtp=False,
                            )
                            loss_r = h_r.float().pow(2).mean()
                        if detach_fb:
                            prev_z = z_r.detach()
                            if r == 1:
                                deferred = loss_r
                            else:
                                loss_r.backward()
                        else:
                            prev_z = z_r
                            joint = loss_r if joint is None else (joint + loss_r)

                if detach_fb:
                    assert deferred is not None
                    deferred.backward()
                else:
                    assert joint is not None
                    joint.backward()

                w24 = get_wave24_mla_stats()
                rpt = get_residual_passthrough_stats()
                print(f"[P0-4 detach={detach_fb}] amax_reduce={counts} fp8_gate_fwd={w24['fp8_gate_fwd_hits']} fp8_gate_bwd={w24['fp8_gate_bwd_col_hits']} rpt={rpt}")
                assert counts["fwd"] == 1, f"Expected exactly 1 fwd amax reduce per microbatch, got {counts}"
                assert counts["bwd"] == 1, f"Expected exactly 1 bwd amax reduce per microbatch, got {counts}"
                assert w24["fp8_gate_fwd_hits"] > 0
                assert w24["fp8_gate_bwd_col_hits"] > 0
                assert rpt["fast_path_hits"] > 0 and rpt["bwd_fused_hits"] > 0
                assert "umolt_enc_mla" in rpt["claims_by_owner"]
                assert "umolt_dec_mla" in rpt["claims_by_owner"]
        finally:
            _te_FP8GlobalStateManager.reduce_and_update_fp8_tensors = orig_reduce

        # --- P0-1: Mutate kv_mem_b_proj & Decoder q_a_proj after step 0 and prove Step-1 refresh! ---
        def _run_two_loop_forward(m: GPT, first_mb: bool) -> torch.Tensor:
            with torch.no_grad():
                with te_fp8_autocast_context():
                    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                        _, z0, _ = m.forward_umolt_loop(
                            idx, loop_idx=0, prev_z=None, is_first_microbatch=first_mb, run_decoder=False
                        )
                        h1, _, _ = m.forward_umolt_loop(
                            idx, loop_idx=1, prev_z=z0, is_first_microbatch=first_mb, run_decoder=True, is_first_decoder_pass=True
                        )
            assert h1 is not None
            return h1

        # Step 0 populates FP8 weight cache (first_mb=True -> then False)
        _ = _run_two_loop_forward(model, first_mb=True)
        _ = _run_two_loop_forward(model, first_mb=False)

        # Simulate optimizer step mutating kv_mem_b_proj and Decoder q_a_proj significantly!
        with torch.no_grad():
            enc_mla = model.transformer.h[3].attn
            dec_mla = model.transformer.h[7].attn
            enc_mla.kv_mem_b_proj.weight.add_(0.35)
            dec_mla.q_a_proj.weight.add_(0.35)

        # Clone model and disable TE weight caching on reference clone
        model_nocache = copy.deepcopy(model)
        h_cached_step1 = _run_two_loop_forward(model, first_mb=True)
        os.environ["TE_FP8_CACHE_WEIGHTS"] = "0"
        set_te_first_microbatch(None)
        h_nocache_step1 = _run_two_loop_forward(model_nocache, first_mb=True)

        m_p01 = compute_parity_metrics(h_cached_step1, h_nocache_step1)
        print(f"[P0-1 mem_kv/decoder cache refresh] {m_p01}")
        assert m_p01["cos_sim"] > 0.9999 and m_p01["rel_l2"] < 5e-3, f"P0-1 stale FP8 weight cache detected: {m_p01}"
    finally:
        set_te_first_microbatch(None)
        os.environ.clear()
        os.environ.update(saved)


@pytest.mark.gpu
def test_gpu_muon_gpu_resident_vs_cpu_offload_bit_exact() -> None:
    """Verify R17PinnedHostMuon(offload_to_cpu=False) matches CPU-offloaded R17 bit-exact across
    single and grouped shapes, and round-trips RAW_CHECKPOINT_SCHEMA seamlessly in both directions."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    import torch.nn as nn
    from speed.optim.muon_offload import R17PinnedHostMuon
    from speed.optim.newton_schulz import zeropower_via_newtonschulz5

    torch.manual_seed(77)
    # Mix of large 1280-wide (single-group path) and skinny 256x1280 (batched group=4 path)
    shapes = [(1280, 1280), (1280, 1280), (256, 1280), (256, 1280), (256, 1280), (256, 1280)]
    names = [f"layer.{i}.weight" for i in range(len(shapes))]
    init_w = [torch.randn(s, device="cuda", dtype=torch.bfloat16) * 0.02 for s in shapes]
    p_cpu = [nn.Parameter(w.clone()) for w in init_w]
    p_gpu = [nn.Parameter(w.clone()) for w in init_w]

    opt_cpu = R17PinnedHostMuon(
        p_cpu,
        param_names=names,
        ns_callable=zeropower_via_newtonschulz5,
        lr=0.01,
        momentum=0.95,
        weight_decay=0.01,
        ns_steps=5,
        nesterov=True,
        offload_to_cpu=True,
    )
    opt_gpu = R17PinnedHostMuon(
        p_gpu,
        param_names=names,
        ns_callable=zeropower_via_newtonschulz5,
        lr=0.01,
        momentum=0.95,
        weight_decay=0.01,
        ns_steps=5,
        nesterov=True,
        offload_to_cpu=False,
    )
    for opt in (opt_cpu, opt_gpu):
        opt.param_groups[0]["role"] = "muon"
        opt.param_groups[0]["base_lr"] = 0.01

    for step_idx in range(3):
        grads = [torch.randn(s, device="cuda", dtype=torch.bfloat16) * 0.05 for s in shapes]
        for p1, p2, g in zip(p_cpu, p_gpu, grads):
            p1.grad = g.clone()
            p2.grad = g.clone()
        opt_cpu.step()
        opt_gpu.step()
        torch.cuda.synchronize()
        for name, a, b in zip(names, p_cpu, p_gpu):
            diff = float((a.float() - b.float()).abs().max().item())
            assert diff == 0.0, f"step {step_idx} {name} param drift: max_abs={diff}"

    d_cpu = opt_cpu.diagnostics()
    d_gpu = opt_gpu.diagnostics()
    assert d_cpu["offload_to_cpu"] is True and d_cpu["host_pinned_gib"] > 0.0 and d_cpu["gpu_resident_gib"] == 0.0
    assert d_gpu["offload_to_cpu"] is False and d_gpu["host_pinned_gib"] == 0.0 and d_gpu["gpu_resident_gib"] > 0.0
    assert opt_gpu.state_vram_bytes() > 0 and opt_cpu.state_vram_bytes() == 0

    sd_cpu = opt_cpu.state_dict()
    sd_gpu = opt_gpu.state_dict()
    for r1, r2 in zip(sd_cpu["states"], sd_gpu["states"]):
        m_diff = float((r1["momentum_buffer_fp32"] - r2["momentum_buffer_fp32"]).abs().max().item())
        assert m_diff == 0.0, f"momentum state drift on {r1['name']}: max_abs={m_diff}"

    # Cross-resume: load GPU checkpoint into CPU-offloaded optimizer and vice versa, run 1 more step!
    opt_cpu2 = R17PinnedHostMuon(
        [nn.Parameter(w.detach().clone()) for w in p_gpu],
        param_names=names,
        ns_callable=zeropower_via_newtonschulz5,
        lr=0.01,
        momentum=0.95,
        weight_decay=0.01,
        ns_steps=5,
        nesterov=True,
        offload_to_cpu=True,
    )
    opt_cpu2.param_groups[0]["role"] = "muon"
    opt_cpu2.param_groups[0]["base_lr"] = 0.01
    opt_cpu2.load_state_dict(sd_gpu)

    opt_gpu2 = R17PinnedHostMuon(
        [nn.Parameter(w.detach().clone()) for w in p_cpu],
        param_names=names,
        ns_callable=zeropower_via_newtonschulz5,
        lr=0.01,
        momentum=0.95,
        weight_decay=0.01,
        ns_steps=5,
        nesterov=True,
        offload_to_cpu=False,
    )
    opt_gpu2.param_groups[0]["role"] = "muon"
    opt_gpu2.param_groups[0]["base_lr"] = 0.01
    opt_gpu2.load_state_dict(sd_cpu)

    grads_next = [torch.randn(s, device="cuda", dtype=torch.bfloat16) * 0.05 for s in shapes]
    for p1, p2, g in zip(opt_cpu2._parameters, opt_gpu2._parameters, grads_next):
        p1.grad = g.clone()
        p2.grad = g.clone()
    opt_cpu2.step()
    opt_gpu2.step()
    torch.cuda.synchronize()
    for name, a, b in zip(names, opt_cpu2._parameters, opt_gpu2._parameters):
        diff = float((a.float() - b.float()).abs().max().item())
        assert diff == 0.0, f"cross-resumed {name} param drift: max_abs={diff}"


# =============================================================================
# P1: MoLA CUDA Glue, Gate dO_fp8 Handoff, Depth-Bank Passthrough & FP8 Frontend
# =============================================================================


@pytest.mark.cpu
@pytest.mark.contract
def test_mola_and_mla_frontend_env_fail_closed_and_bootstrap_registry() -> None:
    from speed.fp8.modules import _as_strided_2d_last_contig, parse_umolt_fused_mla_frontend_env
    from speed.mla.sm120_fp8_attn import can_use_mola_cuda_glue_device, parse_mola_cuda_glue_env
    from speed.runtime import bootstrap

    src = Path(bootstrap.__file__).read_text(encoding="utf-8")
    for flag in (
        "MOLA_CUDA_GLUE",
        "MOLA_REQUIRE_CUDA_GLUE",
        "UMOLT_FUSED_MLA_FRONTEND",
        "UMOLT_REQUIRE_FUSED_MLA_FRONTEND",
    ):
        assert src.count(f'"{flag}"') >= 2, f"{flag} must appear in both fixed and caller_overrides in bootstrap.py"

    saved = dict(os.environ)
    try:
        os.environ["MOLA_CUDA_GLUE"] = "bad_mode"
        with pytest.raises(ValueError, match="MOLA_CUDA_GLUE"):
            parse_mola_cuda_glue_env()
        os.environ["MOLA_CUDA_GLUE"] = "0"
        os.environ["MOLA_REQUIRE_CUDA_GLUE"] = "1"
        with pytest.raises(RuntimeError, match="conflicts"):
            parse_mola_cuda_glue_env()
        os.environ["MOLA_CUDA_GLUE"] = "auto"
        os.environ["MOLA_REQUIRE_CUDA_GLUE"] = "0"
        assert can_use_mola_cuda_glue_device(torch.device("cpu")) == (False, "non_cuda")

        os.environ["UMOLT_FUSED_MLA_FRONTEND"] = "invalid"
        with pytest.raises(ValueError, match="UMOLT_FUSED_MLA_FRONTEND"):
            parse_umolt_fused_mla_frontend_env()
        os.environ["UMOLT_FUSED_MLA_FRONTEND"] = "0"
        os.environ["UMOLT_REQUIRE_FUSED_MLA_FRONTEND"] = "1"
        with pytest.raises(RuntimeError, match="conflicts"):
            parse_umolt_fused_mla_frontend_env()
        os.environ["UMOLT_FUSED_MLA_FRONTEND"] = "auto"
        os.environ["UMOLT_REQUIRE_FUSED_MLA_FRONTEND"] = "0"
        assert parse_umolt_fused_mla_frontend_env() == ("auto", False)
    finally:
        os.environ.clear()
        os.environ.update(saved)

    # Zero-copy strided 2D view invariant for split slices of [B, T, 548]
    for B in (1, 2):
        buf = torch.randn(B, 16, 548, dtype=torch.bfloat16)
        q_lat, kv_lat = buf[..., :256], buf[..., 256:512]
        q2d = _as_strided_2d_last_contig(q_lat, 256)
        kv2d = _as_strided_2d_last_contig(kv_lat, 256)
        assert q2d.shape == (B * 16, 256) and q2d.stride() == (548, 1) and q2d.data_ptr() == q_lat.data_ptr()
        assert kv2d.shape == (B * 16, 256) and kv2d.stride() == (548, 1) and kv2d.data_ptr() == kv_lat.data_ptr()
        assert torch.equal(q2d, q_lat.contiguous().view(B * 16, 256))
        assert torch.equal(kv2d, kv_lat.contiguous().view(B * 16, 256))


@pytest.mark.gpu
@pytest.mark.parametrize("shape_cfg", [(1, 65, 20), (2, 128, 8)])
@pytest.mark.parametrize("w_dtype", [torch.float32, torch.bfloat16])
def test_gpu_umolt_pack_qknorm_and_rmsnorm64_cuda_parity(
    shape_cfg: tuple[int, int, int], w_dtype: torch.dtype
) -> None:
    dev = require_cuda()
    if torch.cuda.get_device_capability(dev) < (9, 0):
        pytest.skip("SM90+ required for mla_landmark_sm120 CUDA glue")
    poison_cuda_allocator(dev, num_chunks=2, chunk_mb=8)
    torch.manual_seed(301 + shape_cfg[1])

    B, T, H = shape_cfg
    eps = 1e-6

    class _DummyNorm:
        def __init__(self, w: torch.Tensor, e: float):
            self.weight = w
            self.eps = e
            self.zero_centered_gamma = False

    saved = dict(os.environ)
    try:
        os.environ["MOLA_CUDA_GLUE"] = "1"
        os.environ["MOLA_REQUIRE_CUDA_GLUE"] = "1"
        os.environ["FP8_WGRAD_ACCUM_INPLACE"] = "1"

        # 1) umolt_pack_kv_qknorm (including FP32 nn.Parameter in-place accumulation across 2 microbatches)
        w_init = (torch.ones(64, device=dev, dtype=w_dtype) + 0.1 * torch.randn(64, device=dev, dtype=w_dtype))
        w_ref_p = torch.nn.Parameter(w_init.clone())
        w_opt_p = torch.nn.Parameter(w_init.clone())
        get_mola_stats(reset=True)
        for mb in range(2):
            kv_ref = torch.randn(B, T, H, 112, device=dev, dtype=torch.bfloat16, requires_grad=True)
            kr_ref = torch.randn(B, T, 1, 16, device=dev, dtype=torch.bfloat16, requires_grad=True)
            kv_opt = kv_ref.detach().clone().requires_grad_(True)
            kr_opt = kr_ref.detach().clone().requires_grad_(True)

            kn_r, v_r = kv_ref.split([48, 64], dim=-1)
            k_cat = torch.cat((kn_r, kr_ref.expand(B, T, H, 16)), dim=-1).float()
            rstd = 1.0 / torch.sqrt(k_cat.pow(2).mean(dim=-1, keepdim=True) + eps)
            k_r = (k_cat * rstd * w_ref_p.float()).to(torch.bfloat16)
            v_r = v_r.contiguous()

            res = umolt_pack_kv_qknorm(kv_opt, kr_opt, _DummyNorm(w_opt_p, eps), qk_nope_head_dim=48, v_head_dim=64)
            assert res is not None
            k_o, v_o = res

            gk = torch.randn_like(k_r)
            gv = torch.randn_like(v_r)
            (k_r * gk + v_r * gv).sum().backward()
            (k_o * gk + v_o * gv).sum().backward()

            for name, a, r in (("k_out", k_o, k_r), ("v_out", v_o, v_r), ("dkv", kv_opt.grad, kv_ref.grad), ("dkr", kr_opt.grad, kr_ref.grad)):
                m = compute_parity_metrics(a, r)
                assert torch.isfinite(a).all() and m["cos_sim"] > 0.9998 and m["rel_l2"] < 1e-2, f"mb={mb} {name}: {m}"

        mw = compute_parity_metrics(w_opt_p.grad, w_ref_p.grad)
        assert torch.isfinite(w_opt_p.grad).all() and mw["cos_sim"] > 0.9998 and mw["rel_l2"] < 1e-2, f"pack dw: {mw}"

        # Also test HAS_NORM=False
        kv_nn_r = torch.randn(B, T, H, 112, device=dev, dtype=torch.bfloat16, requires_grad=True)
        kr_nn_r = torch.randn(B, T, 1, 16, device=dev, dtype=torch.bfloat16, requires_grad=True)
        kv_nn_o = kv_nn_r.detach().clone().requires_grad_(True)
        kr_nn_o = kr_nn_r.detach().clone().requires_grad_(True)
        kn_r2, v_r2 = kv_nn_r.split([48, 64], dim=-1)
        k_r2 = torch.cat((kn_r2, kr_nn_r.expand(B, T, H, 16)), dim=-1)
        res_nn = umolt_pack_kv_qknorm(kv_nn_o, kr_nn_o, None, qk_nope_head_dim=48, v_head_dim=64)
        assert res_nn is not None
        k_o2, v_o2 = res_nn
        gk2, gv2 = torch.randn_like(k_r2), torch.randn_like(v_r2)
        (k_r2 * gk2 + v_r2 * gv2).sum().backward()
        (k_o2 * gk2 + v_o2 * gv2).sum().backward()
        assert torch.equal(k_o2, k_r2) and torch.equal(v_o2, v_r2)
        assert compute_parity_metrics(kv_nn_o.grad, kv_nn_r.grad)["max_abs"] == 0.0
        assert compute_parity_metrics(kr_nn_o.grad, kr_nn_r.grad)["rel_l2"] < 1e-2

        # 2) umolt_rmsnorm64 (q_qk_norm)
        qw_ref = torch.nn.Parameter(w_init.clone())
        qw_opt = torch.nn.Parameter(w_init.clone())
        for mb in range(2):
            q_r = torch.randn(B, T, H, 64, device=dev, dtype=torch.bfloat16, requires_grad=True)
            q_o = q_r.detach().clone().requires_grad_(True)
            qf = q_r.float()
            y_r = (qf * (1.0 / torch.sqrt(qf.pow(2).mean(dim=-1, keepdim=True) + eps)) * qw_ref.float()).to(torch.bfloat16)
            y_o = umolt_rmsnorm64(q_o, _DummyNorm(qw_opt, eps))
            assert y_o is not None
            gy = torch.randn_like(y_r)
            (y_r * gy).sum().backward()
            (y_o * gy).sum().backward()
            for name, a, r in (("q_out", y_o, y_r), ("dq", q_o.grad, q_r.grad)):
                m = compute_parity_metrics(a, r)
                assert torch.isfinite(a).all() and m["cos_sim"] > 0.9998 and m["rel_l2"] < 1e-2, f"mb={mb} {name}: {m}"

        mqw = compute_parity_metrics(qw_opt.grad, qw_ref.grad)
        assert torch.isfinite(qw_opt.grad).all() and mqw["cos_sim"] > 0.9998 and mqw["rel_l2"] < 1e-2, f"q_norm dw: {mqw}"

        st = get_mola_stats()
        assert st["fused_pack_kv_qknorm_cuda_hits"] == 3
        assert st["fused_q_qknorm64_cuda_hits"] == 2
        assert st["cuda_glue_fallback_hits"] == 0
    finally:
        os.environ.clear()
        os.environ.update(saved)


@pytest.mark.gpu
@pytest.mark.parametrize("loop0_own_is_seq", [True, False])
def test_gpu_mola_depth_merge_cuda_passthrough_and_do_handoff(loop0_own_is_seq: bool) -> None:
    dev = require_cuda()
    require_triton()
    if torch.cuda.get_device_capability(dev) < (12, 0):
        pytest.skip("SM120a required for P1 MoLA FP8 + CUDA depth merge test")
    poison_cuda_allocator(dev, num_chunks=2, chunk_mb=16)
    torch.manual_seed(404 + int(loop0_own_is_seq))

    from speed.mla.gating import project_gated_output

    B, T, H, D = 1, 128, 4, 64
    n_layers = 3
    o_projs_ref = [torch.nn.Linear(H * D, H * D, bias=False, device=dev, dtype=torch.bfloat16) for _ in range(n_layers)]
    o_projs_opt = [copy.deepcopy(m) for m in o_projs_ref]
    qs_ref = [(torch.randn(B, T, H, D, device=dev, dtype=torch.bfloat16) * 0.4).requires_grad_(True) for _ in range(n_layers)]
    ks_ref = [(torch.randn(B, T, H, D, device=dev, dtype=torch.bfloat16) * 0.4).requires_grad_(True) for _ in range(n_layers)]
    vs_ref = [(torch.randn(B, T, H, D, device=dev, dtype=torch.bfloat16) * 0.4).requires_grad_(True) for _ in range(n_layers)]
    kseq_ref = ks_ref if loop0_own_is_seq else [(torch.randn(B, T, H, D, device=dev, dtype=torch.bfloat16) * 0.4).requires_grad_(True) for _ in range(n_layers)]
    vseq_ref = vs_ref if loop0_own_is_seq else [(torch.randn(B, T, H, D, device=dev, dtype=torch.bfloat16) * 0.4).requires_grad_(True) for _ in range(n_layers)]
    gs_ref = [(torch.randn(B, T, H, 1, device=dev, dtype=torch.bfloat16) * 0.5).requires_grad_(True) for _ in range(n_layers)]

    qs_opt = [t.detach().clone().requires_grad_(True) for t in qs_ref]
    ks_opt = [t.detach().clone().requires_grad_(True) for t in ks_ref]
    vs_opt = [t.detach().clone().requires_grad_(True) for t in vs_ref]
    kseq_opt = ks_opt if loop0_own_is_seq else [t.detach().clone().requires_grad_(True) for t in kseq_ref]
    vseq_opt = vs_opt if loop0_own_is_seq else [t.detach().clone().requires_grad_(True) for t in vseq_ref]
    gs_opt = [t.detach().clone().requires_grad_(True) for t in gs_ref]
    g_outs = [torch.randn(B, T, H * D, device=dev, dtype=torch.bfloat16) for _ in range(n_layers)]

    saved = dict(os.environ)
    try:
        os.environ["MOLA_BACKEND"] = "triton"
        os.environ["MOLA_REQUIRE_TRITON"] = "1"
        os.environ["MLA_SM120_FP8_ATTN"] = "all"
        os.environ["MLA_SM120_FP8_ACCUM"] = "f32"
        os.environ["MLA_REQUIRE_SM120_FP8_ATTN"] = "1"

        # Baseline: P1 CUDA glue OFF, no passthrough, no do_handoff
        os.environ["MOLA_CUDA_GLUE"] = "0"
        os.environ["MOLA_REQUIRE_CUDA_GLUE"] = "0"
        bank_ref: list[tuple[torch.Tensor, torch.Tensor]] = []
        loss_ref = None
        outs_ref = []
        for i in range(n_layers):
            eff_dkv = [*bank_ref, (ks_ref[i], vs_ref[i])]
            y_i = mola_attention(
                qs_ref[i], kseq_ref[i], vseq_ref[i], depth_kv=eff_dkv, strict=True, landmark_enabled=True
            )
            o_i = project_gated_output(
                y_i, gs_ref[i], o_projs_ref[i],
                fuse_gate_o_proj=True, n_head=H, v_head_dim=D,
                granularity="headwise", head_specific=True, activation="sigmoid",
            )
            bank_ref.append((ks_ref[i], vs_ref[i]))
            outs_ref.append(o_i)
            term = (o_i * g_outs[i]).sum()
            loss_ref = term if loss_ref is None else (loss_ref + term)
        assert loss_ref is not None
        loss_ref.backward()

        # Optimized: P1 CUDA glue ON + passthrough chain + do_handoff
        os.environ["MOLA_CUDA_GLUE"] = "1"
        os.environ["MOLA_REQUIRE_CUDA_GLUE"] = "1"
        get_mola_stats(reset=True)
        get_mla_sm120_fp8_attn_stats(reset=True)
        get_fused_gate_stats(reset=True)

        bank_opt: list[tuple[torch.Tensor, torch.Tensor]] = []
        loss_opt = None
        outs_opt = []
        for i in range(n_layers):
            eff_dkv = [*bank_opt, (ks_opt[i], vs_opt[i])]
            handoff: list[Any] = [448.0, None]
            want_pt = i < (n_layers - 1)
            res = mola_attention(
                qs_opt[i],
                kseq_opt[i],
                vseq_opt[i],
                depth_kv=eff_dkv,
                strict=True,
                landmark_enabled=True,
                do_handoff=handoff,
                return_depth_passthrough=want_pt,
            )
            if want_pt:
                y_i, bank_opt = res
            else:
                y_i = res
            o_i = project_gated_output(
                y_i, gs_opt[i], o_projs_opt[i],
                fuse_gate_o_proj=True, n_head=H, v_head_dim=D,
                granularity="headwise", head_specific=True, activation="sigmoid",
                do_handoff=handoff,
            )
            outs_opt.append(o_i)
            term = (o_i * g_outs[i]).sum()
            loss_opt = term if loss_opt is None else (loss_opt + term)
        assert loss_opt is not None
        loss_opt.backward()

        ms = get_mola_stats()
        ss = get_mla_sm120_fp8_attn_stats()
        gs = get_fused_gate_stats()
        print(f"[P1 chain own_is_seq={loop0_own_is_seq}] mola={ms} sm120={ss} gate={gs}")
        assert ms["depth_merge_cuda_hits"] == n_layers
        assert ms["depth_merge_bwd_cuda_hits"] == n_layers
        assert ms["depth_merge_passthrough_hits"] == n_layers - 1
        assert ms["depth_merge_own_seq_merge_hits"] == (n_layers if loop0_own_is_seq else 0)
        assert ms["bwd_do_handoff_hits"] == n_layers
        assert ms["cuda_glue_fallback_hits"] == 0
        assert ss["bwd_fused_do_fp8_hits"] == n_layers
        assert ss["fallback_hits"] == 0
        assert gs["bwd_fused_do_fp8_hits"] == n_layers
        assert gs["bwd_fused_delta_hits"] == n_layers

        for i in range(n_layers):
            for tag, a, r in (
                (f"out_{i}", outs_opt[i], outs_ref[i]),
                (f"dq_{i}", qs_opt[i].grad, qs_ref[i].grad),
                (f"dk_{i}", ks_opt[i].grad, ks_ref[i].grad),
                (f"dv_{i}", vs_opt[i].grad, vs_ref[i].grad),
                (f"dg_{i}", gs_opt[i].grad, gs_ref[i].grad),
                (f"dw_o_{i}", o_projs_opt[i].weight.grad, o_projs_ref[i].weight.grad),
            ):
                m = compute_parity_metrics(a, r)
                assert torch.isfinite(a).all() and m["cos_sim"] > 0.9995 and m["rel_l2"] < 1.5e-2, f"{tag}: {m}"
            if not loop0_own_is_seq:
                for tag, a, r in (
                    (f"dkseq_{i}", kseq_opt[i].grad, kseq_ref[i].grad),
                    (f"dvseq_{i}", vseq_opt[i].grad, vseq_ref[i].grad),
                ):
                    m = compute_parity_metrics(a, r)
                    assert torch.isfinite(a).all() and m["cos_sim"] > 0.9995 and m["rel_l2"] < 1.5e-2, f"{tag}: {m}"
    finally:
        os.environ.clear()
        os.environ.update(saved)


@pytest.mark.gpu
def test_gpu_umolt_full_model_on_vs_off_differential() -> None:
    """Gate 2 differential: 8L U-MoLT FP8+Landmark across 2 loops x 2 chunks (P1 ON vs OFF)."""
    dev = require_cuda()
    require_triton()
    require_te()
    if torch.cuda.get_device_capability(dev) < (12, 0):
        pytest.skip("SM120a required for full P1 U-MoLT differential test")
    poison_cuda_allocator(dev, num_chunks=2, chunk_mb=16)
    torch.manual_seed(515)

    from speed.fp8.runtime import set_te_first_microbatch, set_te_is_first_fp8_module, te_fp8_autocast_context
    from speed.optimize import install_model_optimizations

    cfg = _tiny_umolt_config(
        umolt_enabled=True,
        umolt_num_loops=2,
        landmark_enabled=True,
        fp8_enabled=True,
        n_layer=16,
        n_embd=256,
        n_head=4,
        block_size=1024,
    )
    cfg.training_real_context_size = 1008  # 16 landmark blocks (1008 real + 16 landmarks = 1024)
    cfg.logical_context_size = 2048
    cfg.logical_history_model_positions = 1024
    cfg.hisa_enabled = False
    cfg.landmark_remote_top_m = 16
    cfg.landmark_remote_route_tile = 64
    cfg.fp8_format = "e4m3"
    cfg.fp8_margin = 5
    cfg.mla_qkv_a_precision = "fp8"

    saved = dict(os.environ)
    try:
        os.environ["FP8_ENABLED"] = "1"
        os.environ["SM120_FP8_GEMM"] = "all"
        os.environ["TE_FP8_FORMAT"] = "e4m3"
        os.environ["TE_FP8_MARGIN"] = "5"
        os.environ["MLA_QKV_A_PRECISION"] = "fp8"
        os.environ["TE_FP8_CACHE_WEIGHTS"] = "1"

        model_off = GPT(cfg).to(device=dev, dtype=torch.bfloat16)
        model_on = copy.deepcopy(model_off)
        install_model_optimizations(model_off, cfg)
        install_model_optimizations(model_on, cfg)
        model_off.train()
        model_on.train()

        chunks = [
            torch.randint(0, cfg.vocab_size, (1, 1008), device=dev, dtype=torch.long),
            torch.randint(0, cfg.vocab_size, (1, 1008), device=dev, dtype=torch.long),
        ]

        def _run_model(m: GPT, p1_on: bool) -> tuple[float, dict[str, torch.Tensor]]:
            os.environ["FP8_ENABLED"] = "1"
            os.environ["SM120_FP8_GEMM"] = "all"
            os.environ["TE_FP8_FORMAT"] = "e4m3"
            os.environ["TE_FP8_MARGIN"] = "5"
            os.environ["TE_FP8_CACHE_WEIGHTS"] = "1"
            os.environ["MLA_SM120_FP8_ATTN"] = "all"
            os.environ["MLA_SM120_FP8_ACCUM"] = "f32"
            os.environ["MLA_REQUIRE_SM120_FP8_ATTN"] = "1"
            os.environ["MOLA_BACKEND"] = "triton"
            os.environ["MOLA_REQUIRE_TRITON"] = "1"
            os.environ["RESIDUAL_GRAD_PASSTHROUGH"] = "1"
            os.environ["REQUIRE_RESIDUAL_GRAD_PASSTHROUGH"] = "1"
            os.environ["MOLA_CUDA_GLUE"] = "1" if p1_on else "0"
            os.environ["MOLA_REQUIRE_CUDA_GLUE"] = "1" if p1_on else "0"
            os.environ["UMOLT_FUSED_MLA_FRONTEND"] = "1" if p1_on else "0"
            os.environ["UMOLT_REQUIRE_FUSED_MLA_FRONTEND"] = "1" if p1_on else "0"

            get_mola_stats(reset=True)
            get_mla_sm120_fp8_attn_stats(reset=True)
            get_fused_gate_stats(reset=True)
            get_wave24_mla_stats(reset=True)
            get_residual_passthrough_stats(reset=True)
            m.zero_grad(set_to_none=True)

            loop_states: list[Any] = [None, None]
            total_loss = 0.0
            for ci, idx_c in enumerate(chunks):
                prev_z = None
                deferred = None
                with te_fp8_autocast_context():
                    for r in range(2):
                        set_te_is_first_fp8_module(r == 1)
                        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                            h_r, z_r, loop_states[r] = m.forward_umolt_loop(
                                idx_c,
                                loop_idx=r,
                                prev_z=prev_z,
                                loop_state=loop_states[r],
                                chunks_seen=ci,
                                total_chunks=len(chunks),
                                is_first_microbatch=(ci == 0),
                                run_decoder=True,
                                is_first_decoder_pass=(r == 0),
                                cache_tok_emb_for_mtp=False,
                            )
                            assert h_r is not None
                            loss_r = h_r.float().pow(2).mean(dim=-1).sum() * 0.5
                        total_loss += float(loss_r.item())
                        prev_z = z_r.detach()
                        if r == 1:
                            deferred = loss_r
                        else:
                            loss_r.backward()
                assert deferred is not None
                deferred.backward()

            grads = {
                name: p.grad.detach().float().clone()
                for name, p in m.named_parameters()
                if p.grad is not None
            }
            return total_loss, grads

        loss_off, grads_off = _run_model(model_off, p1_on=False)
        loss_on, grads_on = _run_model(model_on, p1_on=True)

        ms = get_mola_stats()
        ss = get_mla_sm120_fp8_attn_stats()
        gs = get_fused_gate_stats()
        w24 = get_wave24_mla_stats()
        rpt = get_residual_passthrough_stats()
        print(f"[P1 full diff] loss_off={loss_off:.6f} loss_on={loss_on:.6f}")
        print(f"[P1 full diff] mola={ms}")
        print(f"[P1 full diff] sm120={ss} gate={gs}")
        print(f"[P1 full diff] wave24={w24} rpt={rpt}")

        assert ms["fused_pack_kv_qknorm_cuda_hits"] > 0
        assert ms["fused_q_qknorm64_cuda_hits"] > 0
        assert ms["depth_merge_cuda_hits"] > 0
        assert ms["depth_merge_bwd_cuda_hits"] > 0
        assert ms["depth_merge_passthrough_hits"] > 0
        assert ms["depth_merge_own_seq_merge_hits"] > 0
        assert ms["bwd_do_handoff_hits"] > 0
        assert ms["cuda_glue_fallback_hits"] == 0
        assert ms["fallback_hits"] == 0
        assert ss["bwd_fused_do_fp8_hits"] > 0
        assert ss["fallback_hits"] == 0
        assert gs["bwd_fused_do_fp8_hits"] > 0
        assert gs["bwd_fused_delta_hits"] > 0
        assert w24["umolt_fp8_norm_linear_hits"] > 0
        assert w24["umolt_fp8_norm_linear_strided_hits"] > 0
        assert w24["umolt_fp8_norm_linear_fallback_hits"] == 0
        assert rpt["fallback_hits"] == 0

        assert abs(loss_on - loss_off) / max(abs(loss_off), 1e-6) < 2e-3
        assert set(grads_on.keys()) == set(grads_off.keys())
        all_on = torch.cat([grads_on[k].reshape(-1) for k in sorted(grads_on)])
        all_off = torch.cat([grads_off[k].reshape(-1) for k in sorted(grads_off)])
        gm = compute_parity_metrics(all_on, all_off)
        print(f"[P1 full diff] global grad parity: {gm}")
        assert torch.isfinite(all_on).all()
        assert gm["cos_sim"] > 0.999 and gm["rel_l2"] < 3e-2, f"P1 full-model grad drift: {gm}"
    finally:
        set_te_first_microbatch(None)
        os.environ.clear()
        os.environ.update(saved)
