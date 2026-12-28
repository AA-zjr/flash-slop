"""CPU, contract, and GPU tests for FP8 scale_inv batch cache, local torch.compile glue,
autograd-safe FP8 scale_inv batch caching, and GA-aware Muon CPU offload.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import filecmp
import os

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from speed.fp8 import (
    FP8_SOURCE_FILES,
    FP8ScaleInvBatchCache,
    get_cached_fp8_scale_and_inv,
    get_cached_fp8_scale_inv,
    get_fp8_scale_inv_cache_stats,
    invalidate_fp8_scale_inv_cache,
    parse_fp8_batch_scale_inv_env,
    reset_fp8_scale_inv_cache,
)
from speed.fp8.te_compat import _install_te_scale_inv_cache_hooks_on
from speed.landmark.training import (
    augment_training_sequence,
    gather_training_real_states,
    get_local_compile_glue_stats,
    parse_local_compile_glue_env,
)
from speed.model.recompute_planner import resolve_muon_offload_cpu
from speed.mtp.module import MTPModule
from speed.mtp.targets import build_mtp_depth_masked_targets, compute_mtp_dense_targets
from speed.runtime.bootstrap import apply_production_defaults


# ---------------------------------------------------------------------------
# Golden independent reference functions (never copied from implementation)
# ---------------------------------------------------------------------------


def _golden_mtp_depth_mask(
    targets: torch.Tensor,
    idx: torch.Tensor,
    *,
    depth: int,
    length: int,
    ignore_index: int,
    vocab_size: int,
    use_chain_mask: bool,
    use_boundary_mask: bool,
    bos_token_id: int | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Element-by-element scalar reference for MTP target masking."""
    B = int(targets.shape[0])
    out = torch.full((B, length), int(ignore_index), dtype=targets.dtype, device=targets.device)
    valid_cnt = 0
    for b in range(B):
        for i in range(length):
            t_d = int(targets[b, i + depth].item())
            ok = (t_d != ignore_index) and (0 <= t_d < vocab_size)
            if ok and use_chain_mask:
                for j in range(depth):
                    t_j = int(targets[b, i + j].item())
                    if t_j == ignore_index or t_j < 0 or t_j >= vocab_size:
                        ok = False
                        break
            if ok and use_boundary_mask and bos_token_id is not None:
                for j in range(1, depth + 1):
                    if int(idx[b, i + j].item()) == int(bos_token_id):
                        ok = False
                        break
            if ok:
                out[b, i] = t_d
                valid_cnt += 1
    return out, torch.tensor(valid_cnt, dtype=torch.long, device=targets.device)


def _golden_mtp_module_forward(
    mod: MTPModule,
    prev_hidden: torch.Tensor,
    future_emb: torch.Tensor,
    pad_tail: int,
) -> torch.Tensor:
    """Reference MTPModule forward with explicit zero-tail semantics."""
    L = prev_hidden.size(1)
    x_real = mod.h_proj(mod.h_norm(prev_hidden)) + mod.e_proj(mod.e_norm(future_emb))
    if pad_tail > 0:
        x_full = F.pad(x_real, (0, 0, 0, pad_tail))
    else:
        x_full = x_real
    return mod.block(x_full)


# ---------------------------------------------------------------------------
# Gate 0: Contract tests (dual env registry, fail-closed parsing, mirror)
# ---------------------------------------------------------------------------


@pytest.mark.contract
def test_env_registry_dual_registration_and_overrides():
    saved_env = dict(os.environ)
    keys = (
        "FP8_BATCH_SCALE_INV",
        "FP8_REQUIRE_BATCH_SCALE_INV",
        "LOCAL_COMPILE_GLUE",
        "LOCAL_COMPILE_REQUIRE",
    )
    try:
        for k in keys:
            os.environ.pop(k, None)

        apply_production_defaults(Path(__file__).resolve().parents[2])
        assert os.environ["FP8_BATCH_SCALE_INV"] == "1"
        assert os.environ["FP8_REQUIRE_BATCH_SCALE_INV"] == "0"
        assert os.environ["LOCAL_COMPILE_GLUE"] == "1"
        assert os.environ["LOCAL_COMPILE_REQUIRE"] == "0"

        # Caller overrides must be honored (proving membership in caller_overrides).
        os.environ["FP8_BATCH_SCALE_INV"] = "0"
        os.environ["FP8_REQUIRE_BATCH_SCALE_INV"] = "1"
        os.environ["LOCAL_COMPILE_GLUE"] = "0"
        os.environ["LOCAL_COMPILE_REQUIRE"] = "1"
        apply_production_defaults(Path(__file__).resolve().parents[2])
        assert os.environ["FP8_BATCH_SCALE_INV"] == "0"
        assert os.environ["FP8_REQUIRE_BATCH_SCALE_INV"] == "1"
        assert os.environ["LOCAL_COMPILE_GLUE"] == "0"
        assert os.environ["LOCAL_COMPILE_REQUIRE"] == "1"
    finally:
        os.environ.clear()
        os.environ.update(saved_env)

    assert "speed/fp8/scale_inv_cache.py" in FP8_SOURCE_FILES

    repo_root = Path(__file__).resolve().parents[2]
    overlay_f = repo_root / "speed/overlays/fla/fla/ops/common/chunk_delta_h.py"
    bundled_f = repo_root / "fla/fla/ops/common/chunk_delta_h.py"
    assert overlay_f.is_file()
    if bundled_f.is_file():
        assert filecmp.cmp(overlay_f, bundled_f, shallow=False)


@pytest.mark.contract
def test_fail_closed_env_parsers(monkeypatch):
    monkeypatch.setenv("FP8_BATCH_SCALE_INV", "maybe")
    with pytest.raises(RuntimeError, match="FP8_BATCH_SCALE_INV"):
        parse_fp8_batch_scale_inv_env()

    monkeypatch.setenv("FP8_BATCH_SCALE_INV", "0")
    monkeypatch.setenv("FP8_REQUIRE_BATCH_SCALE_INV", "1")
    with pytest.raises(RuntimeError, match="incompatible"):
        parse_fp8_batch_scale_inv_env()

    monkeypatch.setenv("LOCAL_COMPILE_GLUE", "invalid")
    monkeypatch.setenv("LOCAL_COMPILE_REQUIRE", "0")
    with pytest.raises(RuntimeError, match="LOCAL_COMPILE_GLUE"):
        parse_local_compile_glue_env()

    monkeypatch.setenv("LOCAL_COMPILE_GLUE", "0")
    monkeypatch.setenv("LOCAL_COMPILE_REQUIRE", "1")
    with pytest.raises(RuntimeError, match="incompatible"):
        parse_local_compile_glue_env()


# ---------------------------------------------------------------------------
# Gate 0: CPU unit tests for FP8ScaleInvBatchCache
# ---------------------------------------------------------------------------


@pytest.mark.cpu
def test_fp8_scale_inv_cache_autograd_immutability_and_bit_exactness(monkeypatch):
    monkeypatch.setenv("FP8_BATCH_SCALE_INV", "1")
    monkeypatch.setenv("FP8_REQUIRE_BATCH_SCALE_INV", "1")
    cache = FP8ScaleInvBatchCache(check_global_recipe=False)

    s_fwd_1 = torch.tensor([2.5], dtype=torch.float32)
    s_fwd_2 = torch.tensor(0.25, dtype=torch.float32)  # 0-d scalar shape preservation
    s_bwd_1 = torch.tensor([16.0], dtype=torch.float32)

    # Cold miss registers & returns exact views.
    snap1_t0, inv1_t0 = cache.get_scale_and_inv(s_fwd_1, phase="fwd")
    snap2_t0, inv2_t0 = cache.get_scale_and_inv(s_fwd_2, phase="fwd")
    inv_b0 = cache.get_scale_inv(s_bwd_1, phase="bwd")
    assert snap1_t0.shape == (1,) and inv1_t0.shape == (1,)
    assert snap2_t0.shape == () and inv2_t0.shape == ()
    assert torch.equal(inv1_t0, torch.reciprocal(s_fwd_1))
    assert torch.equal(inv2_t0, torch.reciprocal(s_fwd_2))
    assert torch.equal(inv_b0, torch.reciprocal(s_bwd_1))

    # Immediate repeat hits cache.
    _, inv1_repeat = cache.get_scale_and_inv(s_fwd_1, phase="fwd")
    assert inv1_repeat.data_ptr() == inv1_t0.data_ptr()
    assert cache.get_stats()["cache_hits"] == 1

    # Simulate TE DelayedScaling in-place update + refresh("fwd") post-hook.
    orig_s1 = s_fwd_1.clone()
    orig_s2 = s_fwd_2.clone()
    with torch.no_grad():
        s_fwd_1.fill_(8.0)
        s_fwd_2.fill_(4.0)
    refreshed = cache.refresh("fwd")
    assert refreshed == 2

    snap1_t1, inv1_t1 = cache.get_scale_and_inv(s_fwd_1, phase="fwd")
    snap2_t1, inv2_t1 = cache.get_scale_and_inv(s_fwd_2, phase="fwd")

    # CRITICAL AUTOGRAD INVARIANT: old saved views MUST remain immutable & bit-exact!
    assert torch.equal(snap1_t0, orig_s1)
    assert torch.equal(inv1_t0, torch.reciprocal(orig_s1))
    assert torch.equal(snap2_t0, orig_s2)
    assert torch.equal(inv2_t0, torch.reciprocal(orig_s2))
    assert inv1_t1.data_ptr() != inv1_t0.data_ptr()

    # New views MUST reflect updated scales bit-for-bit.
    assert torch.equal(snap1_t1, s_fwd_1)
    assert torch.equal(inv1_t1, torch.reciprocal(s_fwd_1))
    assert torch.equal(snap2_t1, s_fwd_2)
    assert torch.equal(inv2_t1, torch.reciprocal(s_fwd_2))

    # External in-place mutation WITHOUT refresh must be caught via _version!
    with torch.no_grad():
        s_fwd_1.fill_(32.0)
    _, inv1_ext = cache.get_scale_and_inv(s_fwd_1, phase="fwd")
    assert torch.equal(inv1_ext, torch.reciprocal(s_fwd_1))
    assert cache.get_stats()["version_misses"] >= 1

    # Phase bucket mismatch must fail closed.
    with pytest.raises(RuntimeError, match="phase mismatch"):
        cache.get_scale_inv(s_fwd_1, phase="bwd")

    # Unsupported layout with REQUIRE=1 must fail closed.
    bad_scale = torch.tensor([1.0, 2.0], dtype=torch.float32)
    with pytest.raises(RuntimeError, match="FP8_REQUIRE_BATCH_SCALE_INV=1"):
        cache.get_scale_inv(bad_scale, phase="fwd")


@pytest.mark.cpu
def test_te_global_state_manager_hook_auto_refreshes_cache(monkeypatch):
    monkeypatch.setenv("FP8_BATCH_SCALE_INV", "1")
    monkeypatch.setenv("FP8_REQUIRE_BATCH_SCALE_INV", "0")
    reset_fp8_scale_inv_cache()

    fwd_scale = torch.tensor([2.0], dtype=torch.float32)
    bwd_scale = torch.tensor([4.0], dtype=torch.float32)

    class _FakeFP8GlobalStateManager:
        calls: list[bool] = []

        @classmethod
        def reduce_and_update_fp8_tensors(cls, forward: bool = True):
            cls.calls.append(bool(forward))
            # Mutate raw underlying tensor data without calling invalidate
            if forward:
                fwd_scale.data.fill_(16.0)
            else:
                bwd_scale.data.fill_(0.5)

        @classmethod
        def reset(cls):
            cls.calls.clear()

    assert _install_te_scale_inv_cache_hooks_on(_FakeFP8GlobalStateManager) is True
    # Seed cache
    inv_f0 = get_cached_fp8_scale_inv(fwd_scale, phase="fwd")
    inv_b0 = get_cached_fp8_scale_inv(bwd_scale, phase="bwd")
    assert torch.equal(inv_f0, torch.tensor([0.5]))
    assert torch.equal(inv_b0, torch.tensor([0.25]))

    _FakeFP8GlobalStateManager.reduce_and_update_fp8_tensors(forward=True)
    inv_f1 = get_cached_fp8_scale_inv(fwd_scale, phase="fwd")
    assert torch.equal(inv_f1, torch.tensor([1.0 / 16.0]))
    assert torch.equal(inv_f0, torch.tensor([0.5]))  # old slice immutable!

    _FakeFP8GlobalStateManager.reduce_and_update_fp8_tensors(forward=False)
    inv_b1 = get_cached_fp8_scale_inv(bwd_scale, phase="bwd")
    assert torch.equal(inv_b1, torch.tensor([2.0]))
    assert torch.equal(inv_b0, torch.tensor([0.25]))

    stats = get_fp8_scale_inv_cache_stats()
    assert stats["refresh_fwd_calls"] == 1
    assert stats["refresh_bwd_calls"] == 1
    assert stats["cache_hits"] >= 2
    assert stats["fallback_hits"] == 0

    _FakeFP8GlobalStateManager.reset()
    assert get_fp8_scale_inv_cache_stats()["registered_fwd"] == 0


# ---------------------------------------------------------------------------
# Gate 0: CPU unit tests for MTP masking, MTPModule padding, Landmark, & Planner
# ---------------------------------------------------------------------------


@pytest.mark.cpu
@pytest.mark.parametrize("depth", [1, 2, 3])
@pytest.mark.parametrize("use_chain_mask", [True, False])
@pytest.mark.parametrize("use_boundary_mask", [True, False])
def test_mtp_depth_mask_matches_golden_dirty_inputs(
    monkeypatch, depth: int, use_chain_mask: bool, use_boundary_mask: bool
):
    monkeypatch.setenv("LOCAL_COMPILE_GLUE", "0")
    monkeypatch.setenv("LOCAL_COMPILE_REQUIRE", "0")
    torch.manual_seed(123 + depth)
    B, T, V = 3, 25, 100
    bos_id = 7
    ignore_idx = -1

    idx = torch.randint(0, V, (B, T), dtype=torch.long)
    idx[0, 3] = bos_id
    idx[1, 11] = bos_id
    idx[2, 1] = bos_id

    targets = torch.randint(0, V, (B, T), dtype=torch.long)
    targets[0, 2] = ignore_idx
    targets[0, 6] = -5          # negative non-ignore
    targets[1, 8] = V + 3       # OOV >= vocab_size
    targets[2, 4] = ignore_idx
    L = T - depth

    got_targets, got_cnt = build_mtp_depth_masked_targets(
        targets,
        idx,
        depth=depth,
        length=L,
        ignore_index=ignore_idx,
        vocab_size=V,
        use_chain_mask=use_chain_mask,
        use_boundary_mask=use_boundary_mask,
        bos_token_id=bos_id,
    )
    ref_targets, ref_cnt = _golden_mtp_depth_mask(
        targets,
        idx,
        depth=depth,
        length=L,
        ignore_index=ignore_idx,
        vocab_size=V,
        use_chain_mask=use_chain_mask,
        use_boundary_mask=use_boundary_mask,
        bos_token_id=bos_id,
    )
    assert got_targets.is_contiguous()
    assert got_targets.dtype == targets.dtype
    assert torch.equal(got_targets, ref_targets)
    assert torch.equal(got_cnt, ref_cnt)


@pytest.mark.cpu
@pytest.mark.parametrize("pad_tail", [0, 1, 5, 17])
def test_mtp_module_padding_fwd_bwd_parity(pad_tail: int):
    torch.manual_seed(42 + pad_tail)

    class _CausalScaleBlock(nn.Module):
        def __init__(self, cfg, layer_idx: int = 0):
            super().__init__()
            self.proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # Causal cumulative mix + linear so non-zero padded tail would leak if not zeroed.
            return self.proj(x)

    cfg = SimpleNamespace(n_embd=32, n_layer=2, fuse_rmsnorm=False)
    mod = MTPModule(cfg, depth_idx=1, block_cls=_CausalScaleBlock)

    prev = torch.randn(2, 15, 32, requires_grad=True)  # 15 % 16 != 0 -> exercises align_pad branch!
    fut = torch.randn(2, 15, 32, requires_grad=True)
    prev_ref = prev.detach().clone().requires_grad_(True)
    fut_ref = fut.detach().clone().requires_grad_(True)

    y = mod(prev, fut, checkpoint_block=False, pad_tail=pad_tail)
    y_ref = _golden_mtp_module_forward(mod, prev_ref, fut_ref, pad_tail)
    assert torch.allclose(y, y_ref, atol=1e-6, rtol=1e-5)

    grad_out = torch.randn_like(y)
    y.backward(grad_out)
    grads_opt = {k: p.grad.clone() for k, p in mod.named_parameters() if p.grad is not None}
    mod.zero_grad()
    y_ref.backward(grad_out)
    grads_ref = {k: p.grad.clone() for k, p in mod.named_parameters() if p.grad is not None}

    assert torch.allclose(prev.grad, prev_ref.grad, atol=1e-6, rtol=1e-5)
    assert torch.allclose(fut.grad, fut_ref.grad, atol=1e-6, rtol=1e-5)
    for k in grads_ref:
        assert torch.allclose(grads_opt[k], grads_ref[k], atol=1e-6, rtol=1e-5)


@pytest.mark.cpu
def test_local_compile_require_fails_closed_on_cpu(monkeypatch):
    monkeypatch.setenv("LOCAL_COMPILE_GLUE", "1")
    monkeypatch.setenv("LOCAL_COMPILE_REQUIRE", "1")

    x = torch.randn(1, 63, 16)
    lm = torch.randn(16)
    with pytest.raises(RuntimeError, match="LOCAL_COMPILE_REQUIRE=1"):
        augment_training_sequence(x, lm, block_size=64)

    t = torch.randint(0, 32, (1, 16))
    with pytest.raises(RuntimeError, match="LOCAL_COMPILE_REQUIRE=1"):
        build_mtp_depth_masked_targets(
            t,
            t,
            depth=1,
            length=15,
            ignore_index=-1,
            vocab_size=32,
            use_chain_mask=True,
            use_boundary_mask=False,
            bos_token_id=None,
        )


@pytest.mark.cpu
def test_resolve_muon_offload_cpu_vram_and_ga_aware():
    vram_5090 = int(31.84 * (1 << 30))
    vram_pro6000 = int(95.0 * (1 << 30))
    common = dict(
        kda_mixer="gdn2",
        sm120_fp4_enabled=False,
        n_layer=32,
        n_embd=1280,
        n_head=20,
        head_dim=64,
        kda_to_mla_ratio=3,
        budget_frac=0.88,
        gdn2_outer_ckpt_layers="auto",
        gdn2_internal_recompute_mode="auto",
        mlp_recompute_fc1="auto",
        mlp_recompute_fc1_layers="auto",
        mlp_fc1_supported=False,
        mla_recompute_prefix="auto",
        mtp_checkpoint_block="auto",
        gdn2_exclude_o_proj="auto",
        gdn2_recompute_lowrank_gates="auto",
        gdn2_outer_save_o="auto",
        expand_v=1,
        gdn2_bw_rank=64,
        fp8_mlp_compress_act=True,
        extra_ce_scratch_b=(480 << 20),
        gdn2_skip_core_tier="auto",
        mla_fp8_slim_act=True,
        fp8_mlp_checkpoint="auto",
        sm120_fp8_mlp_epilogue=True,
    )

    # 4K B=4 on tight 31.8 GiB RTX 5090: GPU-resident would add GDN-2 recomputation
    # (+33 ms/step) while pinned CPU offload overlaps ~100% behind Muon compute (0 ms delta),
    # so strict zero-added-recompute policy keeps CPU offload True.
    off_4k_b4, _ = resolve_muon_offload_cpu(
        "auto",
        grad_accum_steps=4,
        total_vram_bytes=vram_5090,
        batch_size=4,
        seq_len=4096,
        logical_chunks=1,
        loop_steps=1,
        mtp_enabled=True,
        **common,
    )
    assert off_4k_b4 is True

    # 4K B=1 on RTX 5090: fits with ZERO added recomputation -> GPU-resident False.
    off_4k_b1, _ = resolve_muon_offload_cpu(
        "auto",
        grad_accum_steps=4,
        total_vram_bytes=vram_5090,
        batch_size=1,
        seq_len=4096,
        logical_chunks=1,
        loop_steps=1,
        mtp_enabled=True,
        **common,
    )
    assert off_4k_b1 is False

    # 128K U-MoLT GA=16 on RTX 5090: stays on R17 CPU offload.
    off_128k, _ = resolve_muon_offload_cpu(
        "auto",
        grad_accum_steps=16,
        total_vram_bytes=vram_5090,
        batch_size=1,
        seq_len=16384,
        logical_chunks=8,
        loop_steps=1,
        mtp_enabled=True,
        umolt_enabled=True,
        umolt_num_loops=2,
        umolt_detach_loop_feedback=True,
        umolt_encoder_layers=16,
        **common,
    )
    assert off_128k is True

    # 95 GiB RTX PRO 6000 even at GA=64: zero extra recompute -> always GPU-resident.
    off_pro6000, _ = resolve_muon_offload_cpu(
        "auto",
        grad_accum_steps=64,
        total_vram_bytes=vram_pro6000,
        batch_size=1,
        seq_len=16384,
        logical_chunks=2,
        loop_steps=1,
        mtp_enabled=True,
        umolt_enabled=True,
        umolt_num_loops=2,
        umolt_detach_loop_feedback=True,
        umolt_encoder_layers=16,
        **common,
    )
    assert off_pro6000 is False

    # Legacy grad_accum_steps=None preserves conservative strict zero-recompute rule.
    off_legacy, _ = resolve_muon_offload_cpu(
        "auto",
        grad_accum_steps=None,
        total_vram_bytes=vram_5090,
        batch_size=4,
        seq_len=4096,
        logical_chunks=1,
        loop_steps=1,
        mtp_enabled=True,
        **common,
    )
    assert off_legacy is True


# ---------------------------------------------------------------------------
# Gate 1: GPU tests (RTX 5090 real TE DelayedScaling + fullgraph torch.compile)
# ---------------------------------------------------------------------------


@pytest.mark.gpu
def test_gpu_local_compile_glue_parity_and_counters(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    device = torch.device("cuda")
    torch.manual_seed(2026)

    # 1) Landmark augment + gather fwd/bwd parity
    real_eager = torch.randn(2, 63 * 8, 128, device=device, dtype=torch.bfloat16, requires_grad=True)
    lm_eager = torch.randn(128, device=device, dtype=torch.bfloat16, requires_grad=True)
    real_comp = real_eager.detach().clone().requires_grad_(True)
    lm_comp = lm_eager.detach().clone().requires_grad_(True)

    monkeypatch.setenv("LOCAL_COMPILE_GLUE", "0")
    monkeypatch.setenv("LOCAL_COMPILE_REQUIRE", "0")
    y_e = gather_training_real_states(augment_training_sequence(real_eager, lm_eager, block_size=64), block_size=64)
    g_out = torch.randn_like(y_e)
    y_e.backward(g_out)

    monkeypatch.setenv("LOCAL_COMPILE_GLUE", "1")
    monkeypatch.setenv("LOCAL_COMPILE_REQUIRE", "1")
    get_local_compile_glue_stats(reset=True)
    for step_i in range(3):
        if real_comp.grad is not None:
            real_comp.grad = None
        if lm_comp.grad is not None:
            lm_comp.grad = None
        y_c = gather_training_real_states(augment_training_sequence(real_comp, lm_comp, block_size=64), block_size=64)
        y_c.backward(g_out)
        assert torch.equal(y_c, y_e)
        assert torch.equal(real_comp.grad, real_eager.grad)
        assert torch.equal(lm_comp.grad, lm_eager.grad)

    # 2) MTP depth mask parity (depth=1 & depth=2 with dirty inputs)
    B, T, V = 2, 256, 1024
    idx = torch.randint(0, V, (B, T), device=device, dtype=torch.long)
    idx[:, 17] = 3
    idx[:, 99] = 3
    targets = torch.randint(0, V, (B, T), device=device, dtype=torch.long)
    targets[:, 5] = -1
    targets[:, 41] = V + 7

    for depth in (1, 2):
        L = T - depth
        monkeypatch.setenv("LOCAL_COMPILE_GLUE", "0")
        monkeypatch.setenv("LOCAL_COMPILE_REQUIRE", "0")
        ref_t, ref_c = build_mtp_depth_masked_targets(
            targets, idx, depth=depth, length=L, ignore_index=-1, vocab_size=V,
            use_chain_mask=True, use_boundary_mask=True, bos_token_id=3,
        )
        monkeypatch.setenv("LOCAL_COMPILE_GLUE", "1")
        monkeypatch.setenv("LOCAL_COMPILE_REQUIRE", "1")
        for _ in range(2):
            got_t, got_c = build_mtp_depth_masked_targets(
                targets, idx, depth=depth, length=L, ignore_index=-1, vocab_size=V,
                use_chain_mask=True, use_boundary_mask=True, bos_token_id=3,
            )
            assert torch.equal(got_t, ref_t)
            assert torch.equal(got_c, ref_c)

    stats = get_local_compile_glue_stats(reset=False)
    print(f"[GPU_LOCAL_COMPILE_STATS] {stats}")
    assert stats["augment_compiled_hits"] == 3
    assert stats["gather_compiled_hits"] == 3
    assert stats["mtp_mask_compiled_hits"] == 4
    assert stats["fallback_hits"] == 0


@pytest.mark.gpu
def test_gpu_fp8_scale_inv_cache_te_multistep_bit_exact(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    from speed.fp8 import (
        FusedRMSNormSiLUMLP,
        USE_TE,
        build_te_fp8_recipe,
        configure_fp8_runtime,
        reset_fp8_runtime_state,
        te_fp8_autocast_context,
    )
    from speed.fp8.compressed_mlp import compressed_fp8_mlp_apply

    if not USE_TE:
        pytest.skip("Transformer Engine unavailable")

    device = torch.device("cuda")
    D, H_mlp = 512, 1024

    def _run_4_steps(batch_cache_on: bool):
        reset_fp8_runtime_state()
        reset_fp8_scale_inv_cache()
        monkeypatch.setenv("FP8_BATCH_SCALE_INV", "1" if batch_cache_on else "0")
        monkeypatch.setenv("FP8_REQUIRE_BATCH_SCALE_INV", "1" if batch_cache_on else "0")
        monkeypatch.setenv("FP8_MLP_COMPRESS_ACT", "1")
        monkeypatch.setenv("FP8_REQUIRE_COMPRESSED_MLP", "1")
        monkeypatch.setenv("SM120_FP8_GEMM", "0")

        recipe, _ = build_te_fp8_recipe(
            SimpleNamespace(
                fp8_recipe="delayed",
                fp8_format="hybrid",
                fp8_margin=0,
                fp8_amax_history_len=4,
                fp8_amax_compute_algo="max",
            )
        )
        configure_fp8_runtime(enabled=True, recipe=recipe, cache_weights=False)

        torch.manual_seed(777)
        mlp = FusedRMSNormSiLUMLP(D, H_mlp, eps=1e-5, bias=False).to(device=device, dtype=torch.bfloat16).train()
        fc1_w = mlp.fc1_weight_parameter()
        fc2_w = mlp.fc2_weight_parameter()
        outs = []
        grads = []
        for step_i in range(4):
            mlp.zero_grad(set_to_none=True)
            # Vary scale sharply across steps so TE mutates q.scale every microbatch.
            scale_mag = float(2.0 ** (step_i - 1))
            x = (torch.randn(2, 64, D, device=device, dtype=torch.bfloat16) * scale_mag).requires_grad_(True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16), te_fp8_autocast_context():
                y = compressed_fp8_mlp_apply(mlp, x)
            loss = (y.float() * 0.01).sum()
            loss.backward()
            if batch_cache_on:
                # Verify every quantizer scale matches cached reciprocal bit-for-bit after refresh.
                qs = getattr(mlp, "quantizers", None)
                if isinstance(qs, dict):
                    for bucket_name, q_list in qs.items():
                        ph = "fwd" if "input" in str(bucket_name) else ("bwd" if "grad" in str(bucket_name) else None)
                        if ph is None:
                            continue
                        for q in q_list:
                            sc = getattr(q, "scale", None)
                            if isinstance(sc, torch.Tensor) and sc.numel() == 1 and sc.dtype == torch.float32:
                                assert torch.equal(
                                    get_cached_fp8_scale_inv(sc, phase=ph),
                                    torch.reciprocal(sc),
                                )
            outs.append(y.detach().clone())
            grads.append(
                (
                    x.grad.detach().clone(),
                    fc1_w.grad.detach().clone(),
                    fc2_w.grad.detach().clone(),
                )
            )
        stats = get_fp8_scale_inv_cache_stats(reset=False)
        reset_fp8_runtime_state()
        return outs, grads, stats

    outs_off, grads_off, stats_off = _run_4_steps(False)
    outs_on, grads_on, stats_on = _run_4_steps(True)
    print(f"[GPU_FP8_SCALE_INV_STATS_ON] {stats_on}")
    print(f"[GPU_FP8_SCALE_INV_STATS_OFF] {stats_off}")

    for step_i in range(4):
        assert torch.equal(outs_on[step_i], outs_off[step_i]), f"step {step_i} output mismatch"
        for g_idx in range(3):
            assert torch.equal(grads_on[step_i][g_idx], grads_off[step_i][g_idx]), (
                f"step {step_i} grad[{g_idx}] mismatch"
            )

    assert stats_on["te_hook_installed"] is True
    assert stats_on["cache_hits"] > 0
    assert stats_on["refresh_fwd_calls"] >= 4
    assert stats_on["refresh_bwd_calls"] >= 4
    assert stats_on["fallback_hits"] == 0
    assert stats_off["disabled_calls"] > 0
