"""Anti-cheating CPU & contract tests for Sandwich Loop-2, Zero-Init Gate, 2B presets, and multi-GPU DDP."""

from __future__ import annotations

import copy
import os
import socket
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn

from speed.checkpoint.compat import validate_resume_config
from speed.checkpoint.weights import load_model_state_for_resume
from speed.loop2 import (
    format_loop_architecture_summary,
    get_loop_gate_stats,
    is_sandwich_loop,
    loop_checkpoint_metadata,
    loop_slot_plan,
    loop_validate_config,
    loop_validate_resume_architecture,
    reset_loop_gate_stats,
    resolve_loop_core_bounds,
    run_loop_logical_blocks,
)
from speed.model.recompute_planner import plan_fine_grained_recompute_schedule
from speed.optim.composite import CompositeOptimizer, get_lr
from speed.runtime.bootstrap import TRAIN_PRESETS, apply_production_defaults
from speed.runtime.distributed import (
    DistContext,
    allreduce_model_grads,
    allreduce_step_scalars,
    broadcast_model_params,
    extract_rank_dataset_state,
    get_ddp_stats,
    reset_ddp_stats,
)
from speed.runtime.step_ops import clip_and_scale_gradients


class _TinyLogicalBlock(nn.Module):
    """Minimal differentiable block implementing forward_logical_chunk for CPU parity tests."""

    def __init__(self, dim: int, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.is_kda_layer = (layer_idx + 1) % 4 != 0
        self.lin1 = nn.Linear(dim, dim, bias=False)
        self.lin2 = nn.Linear(dim, dim, bias=False)

    def forward_logical_chunk(self, x, *, memory=None, max_history_tokens=0, output_final_state=True):
        _ = memory, max_history_tokens, output_final_state
        y = x + self.lin2(nn.functional.silu(self.lin1(x)))
        # Return detached dummy state tensor with unique storage per call
        state = y[:, -1:, :].detach().clone()
        return y, {"state": state}


@pytest.mark.cpu
def test_sandwich_loop_slot_plan_and_validation() -> None:
    # 1. Legacy full-stack 32L schedule unchanged (4-layer superblocks repeated in place)
    legacy = loop_slot_plan(32, 2, core_start=0, core_end=32, whole_core=False)
    assert len(legacy) == 64
    assert legacy[:8] == (
        (0, 0, 0), (1, 0, 1), (2, 0, 2), (3, 0, 3),
        (0, 1, 4), (1, 1, 5), (2, 1, 6), (3, 1, 7),
    )
    assert not is_sandwich_loop(32, 0, 32)

    # 2. Sandwich 32L core=[8:24] -> Prelude(8) + Core(16)x2 + Coda(8) = 48 effective layers
    plan = loop_slot_plan(32, 2, core_start=8, core_end=24)
    assert is_sandwich_loop(32, 8, 24)
    assert len(plan) == 48
    # Prelude: 0..7 pass=0
    assert [b for b, p, _ in plan[:8]] == list(range(8))
    assert all(p == 0 for _, p, _ in plan[:8])
    # Core pass 0: 8..23 pass=0
    assert [b for b, p, _ in plan[8:24]] == list(range(8, 24))
    assert all(p == 0 for _, p, _ in plan[8:24])
    # Core pass 1: 8..23 pass=1
    assert [b for b, p, _ in plan[24:40]] == list(range(8, 24))
    assert all(p == 1 for _, p, _ in plan[24:40])
    # Coda: 24..31 pass=0
    assert [b for b, p, _ in plan[40:48]] == list(range(24, 32))
    assert all(p == 0 for _, p, _ in plan[40:48])
    # Effective indices strictly 0..47
    assert [e for _, _, e in plan] == list(range(48))

    # 3. Fail-closed invalid core bounds (unaligned or empty/reversed)
    with pytest.raises(ValueError, match="multiples of 4"):
        resolve_loop_core_bounds(32, 6, 24)
    with pytest.raises(ValueError, match="0 <= start < end"):
        resolve_loop_core_bounds(32, 24, 8)
    with pytest.raises(ValueError, match="0 <= start < end"):
        resolve_loop_core_bounds(32, 8, 36)

    # 4. Capability-based loop_validate_config accepts 2B (32L, H=32, D=2048, Sandwich [8:24])
    cfg_2b = SimpleNamespace(
        loop_steps=2,
        n_layer=32,
        n_head=32,
        n_embd=2048,
        loop_core_start=8,
        loop_core_end=24,
        loop_residual_gate=True,
        kda_to_mla_ratio=3,
        landmark_enabled=True,
        mla_use_nope=True,
        hisa_enabled=False,
        sm120_fp4_enabled=False,
        fp8_enabled=True,
    )
    loop_validate_config(cfg_2b, uses_sm120_fp4=False)
    meta = loop_checkpoint_metadata(cfg_2b)
    assert meta["loop_effective_layers"] == 48
    assert meta["loop_core_start"] == 8
    assert meta["loop_core_end"] == 24
    assert meta["loop_residual_gate"] is True
    banner = format_loop_architecture_summary(cfg_2b, kda_layers=24, mla_layers=8)
    assert "sandwich[8:24]" in banner
    assert "effective_layers=48" in banner
    assert "residual_gate=on" in banner

    # Rejects bad head_dim != 64
    cfg_bad = SimpleNamespace(**{**cfg_2b.__dict__, "n_head": 16})
    with pytest.raises(RuntimeError, match="head_dim=64"):
        loop_validate_config(cfg_bad, uses_sm120_fp4=False)


@pytest.mark.cpu
def test_sandwich_zero_init_gate_exact_identity_and_step0_gradient() -> None:
    """Proves Stage-1 (loop=1) -> Stage-2 (Sandwich Loop-2, gate=0) has 0.0 forward diff,
    non-zero step-0 gradient on loop_residual_gate, all params receive grads (DDP-safe),
    and opening gate != 0 strictly diverges from loop=1."""
    torch.manual_seed(1234)
    dim = 16
    n_layer = 12  # Prelude 0..3, Core 4..7, Coda 8..11
    blocks_s1 = nn.ModuleList([_TinyLogicalBlock(dim, i) for i in range(n_layer)])
    blocks_s2 = copy.deepcopy(blocks_s1)
    gate = nn.Parameter(torch.zeros(dim))
    x_in = torch.randn(2, 6, dim)
    target = torch.randn(2, 6, dim)

    # Stage 1: loop=1 reference
    plan_s1 = loop_slot_plan(n_layer, 1)
    y_s1, mem_s1 = run_loop_logical_blocks(
        blocks_s1,
        x_in.clone(),
        [None] * len(plan_s1),
        plan=plan_s1,
        loops=1,
        max_history_tokens=0,
    )
    assert len(mem_s1) == 12

    # Stage 2: Sandwich Core[4:8] loop=2 with zero-init gate
    reset_loop_gate_stats()
    plan_s2 = loop_slot_plan(n_layer, 2, core_start=4, core_end=8)
    assert len(plan_s2) == 16  # 4 + 4*2 + 4
    y_s2, mem_s2 = run_loop_logical_blocks(
        blocks_s2,
        x_in.clone(),
        [None] * len(plan_s2),
        plan=plan_s2,
        loops=2,
        max_history_tokens=0,
        core_start=4,
        core_end=8,
        loop_residual_gate=gate,
    )
    assert len(mem_s2) == 16
    assert get_loop_gate_stats()["gate_hits"] == 1

    # 1. Exact bitwise identity at gate == 0
    max_diff = (y_s1 - y_s2).abs().max().item()
    assert max_diff == 0.0, f"Expected exact 0.0 diff at gate=0, got {max_diff}"

    # 2. Backward at step 0: gate receives non-zero gradient, and EVERY block param receives grad
    loss_s2 = (y_s2 - target).pow(2).mean()
    loss_s2.backward()
    assert gate.grad is not None and torch.isfinite(gate.grad).all()
    assert gate.grad.abs().sum().item() > 1e-5, "Zero-init gate must receive non-zero gradient on step 0"
    for name, p in blocks_s2.named_parameters():
        assert p.grad is not None, f"Parameter {name} received None grad (would break DDP)"
        assert torch.isfinite(p.grad).all()

    # 3. Stage-1 vs Stage-2 block gradients at gate=0 must match Stage-1 reference
    loss_s1 = (y_s1 - target).pow(2).mean()
    loss_s1.backward()
    for (n1, p1), (n2, p2) in zip(blocks_s1.named_parameters(), blocks_s2.named_parameters()):
        assert n1 == n2
        assert torch.allclose(p1.grad, p2.grad, atol=1e-6, rtol=1e-5), f"Grad mismatch on {n1}"

    # 4. Opening gate != 0 genuinely activates pass 1 and changes output
    with torch.no_grad():
        gate.fill_(0.25)
    y_s2_open, _ = run_loop_logical_blocks(
        blocks_s2,
        x_in.clone(),
        [None] * len(plan_s2),
        plan=plan_s2,
        loops=2,
        max_history_tokens=0,
        core_start=4,
        core_end=8,
        loop_residual_gate=gate,
    )
    open_diff = (y_s1.detach() - y_s2_open.detach()).abs().max().item()
    assert open_diff > 1e-3, f"Expected pass-1 refinement to change output when gate=0.25, got {open_diff}"


@pytest.mark.cpu
def test_loop_expansion_resume_compat_weights_optimizer_and_rewarmup(monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. Config resume compat: fails closed by default, accepts under LONG_TRAIN_ALLOW_LOOP_EXPANSION=1
    saved = {
        "n_layer": 32,
        "n_embd": 2048,
        "n_head": 32,
        "vocab_size": 65536,
        "block_size": 4096,
        "logical_context_size": 4096,
        "loop_steps": 1,
        "loop_effective_layers": 32,
        "kda_block_checkpoint": False,
        "training": {
            "micro_batch_size": 2,
            "gradient_accumulation_steps": 64,
            "max_steps": 33000,
        },
    }
    stage2 = copy.deepcopy(saved)
    stage2.update(
        {
            "loop_steps": 2,
            "loop_core_start": 8,
            "loop_core_end": 24,
            "loop_effective_layers": 48,
            "loop_residual_gate": True,
            "kda_block_checkpoint": True,
        }
    )
    stage2["training"]["max_steps"] = 37000
    stage2["training"]["lr_rewarmup_start_step"] = 33000
    stage2["training"]["lr_rewarmup_steps"] = 300

    monkeypatch.setenv("LONG_TRAIN_ALLOW_LOOP_EXPANSION", "0")
    monkeypatch.setenv("LONG_TRAIN_ALLOW_CONTEXT_EXTENSION", "0")
    with pytest.raises(RuntimeError, match="exact continuation refused"):
        validate_resume_config(saved, stage2, long_train=True)

    cfg_s2 = SimpleNamespace(
        loop_steps=2, n_layer=32, loop_core_start=8, loop_core_end=24, loop_residual_gate=True
    )
    with pytest.raises(RuntimeError, match="LONG_TRAIN_ALLOW_LOOP_EXPANSION=1"):
        loop_validate_resume_architecture(saved, cfg_s2)

    monkeypatch.setenv("LONG_TRAIN_ALLOW_LOOP_EXPANSION", "1")
    loop_validate_resume_architecture(saved, cfg_s2)
    validate_resume_config(saved, stage2, long_train=True)

    # Still fails closed if model width (n_embd) drifted!
    stage2_bad = copy.deepcopy(stage2)
    stage2_bad["n_embd"] = 1280
    with pytest.raises(RuntimeError, match="exact continuation refused"):
        validate_resume_config(saved, stage2_bad, long_train=True)

    # 2. Model weights resume: allows missing loop_residual_gate and zeros it; rejects other missing keys
    class _MiniStage1(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.randn(8, 8))
            self.norm = nn.Parameter(torch.ones(8))

    class _MiniStage2(_MiniStage1):
        def __init__(self) -> None:
            super().__init__()
            self.loop_residual_gate = nn.Parameter(torch.full((8,), 9.0))  # non-zero poison!

    m1 = _MiniStage1()
    m2 = _MiniStage2()
    with pytest.raises(RuntimeError, match="incomplete"):
        load_model_state_for_resume(m2, m1.state_dict(), require_backend_state=True, allow_new_loop_gate=False)

    load_model_state_for_resume(m2, m1.state_dict(), require_backend_state=True, allow_new_loop_gate=True)
    assert torch.equal(m2.w, m1.w)
    assert torch.equal(m2.loop_residual_gate, torch.zeros(8))

    # Missing another key must still raise even with allow_new_loop_gate=True
    bad_sd = {k: v for k, v in m1.state_dict().items() if k != "norm"}
    with pytest.raises(RuntimeError, match="incomplete"):
        load_model_state_for_resume(m2, bad_sd, require_backend_state=True, allow_new_loop_gate=True)

    # 3. CompositeOptimizer aux_lion8bit state load with newly appended trailing 1D gate param
    opt1_muon = torch.optim.SGD([m1.w], lr=0.01)
    opt1_aux = torch.optim.AdamW([{"params": [m1.norm], "lr": 1e-4, "weight_decay": 0.0}])
    m1.w.grad = torch.ones_like(m1.w)
    m1.norm.grad = torch.ones_like(m1.norm)
    opt1_muon.step()
    opt1_aux.step()
    comp1 = CompositeOptimizer([("muon", opt1_muon), ("aux_lion8bit", opt1_aux)])
    sd1 = comp1.state_dict()

    opt2_muon = torch.optim.SGD([m2.w], lr=0.01)
    opt2_aux = torch.optim.AdamW([{"params": [m2.norm, m2.loop_residual_gate], "lr": 1e-4, "weight_decay": 0.0}])
    comp2 = CompositeOptimizer([("muon", opt2_muon), ("aux_lion8bit", opt2_aux)])
    with pytest.raises(ValueError):
        comp2.load_state_dict(sd1, allow_new_aux_params=False)
    comp2.load_state_dict(sd1, allow_new_aux_params=True)
    # Existing norm state preserved, new gate starts fresh and steps cleanly
    assert m2.norm in opt2_aux.state
    assert m2.loop_residual_gate not in opt2_aux.state
    m2.norm.grad = torch.ones_like(m2.norm)
    m2.loop_residual_gate.grad = torch.ones_like(m2.loop_residual_gate)
    opt2_aux.step()
    assert m2.loop_residual_gate in opt2_aux.state

    # 4. LR Re-Warmup check
    lr_before = get_lr(32999, 37000, learning_rate=1.2e-4, min_lr=1.2e-5, warmup_steps=800, schedule="wsd", decay_frac=0.0, rewarmup_start_step=33000, rewarmup_steps=300)
    lr_start = get_lr(33000, 37000, learning_rate=1.2e-4, min_lr=1.2e-5, warmup_steps=800, schedule="wsd", decay_frac=0.0, rewarmup_start_step=33000, rewarmup_steps=300)
    lr_mid = get_lr(33149, 37000, learning_rate=1.2e-4, min_lr=1.2e-5, warmup_steps=800, schedule="wsd", decay_frac=0.0, rewarmup_start_step=33000, rewarmup_steps=300)
    lr_end = get_lr(33299, 37000, learning_rate=1.2e-4, min_lr=1.2e-5, warmup_steps=800, schedule="wsd", decay_frac=0.0, rewarmup_start_step=33000, rewarmup_steps=300)
    assert abs(lr_before - 1.2e-4) < 1e-12
    assert lr_start < lr_mid < lr_end
    assert abs(lr_end - 1.2e-4) < 1e-12


@pytest.mark.cpu
def test_recompute_planner_2b_width_and_sandwich_rtx5090() -> None:
    """Verify parameterized width static VRAM and Sandwich pass counts for 1.96B (32L d2048 H32) on RTX 5090."""
    rtx5090_vram_b = int(32110.9 * (1 << 20))
    base_2b = dict(
        kda_mixer="gdn2",
        sm120_fp4_enabled=False,
        n_layer=32,
        n_embd=2048,
        n_head=32,
        head_dim=64,
        expand_v=2.0,
        gdn2_bw_rank=128,
        kda_to_mla_ratio=3,
        mtp_enabled=True,
        total_vram_bytes=rtx5090_vram_b,
        budget_frac="auto",
        muon_offload_cpu=True,
        mlp_fc1_supported=False,
        fp8_mlp_compress_act=True,
        mla_fp8_slim_act=True,
        extra_ce_scratch_b=0,
        sm120_fp8_mlp_epilogue=True,
    )
    # Stage 1: 4K mb=2, loop=1 -> 32 eff layers, 0 MLP outer ckpt, fits comfortably under 27.91 GiB
    p_s1 = plan_fine_grained_recompute_schedule(
        batch_size=2, seq_len=4096, logical_chunks=1, loop_steps=1, **base_2b
    )
    assert p_s1["summary"]["effective_layers"] == 32
    assert p_s1["summary"]["est_peak_gib"] <= p_s1["summary"]["budget_gib"]
    assert p_s1["fp8_mlp_outer_ckpt_blocks"] == ()

    # Stage 2: 4K mb=2, Sandwich [8:24] loop=2 -> 48 eff layers, 0 MLP outer ckpt
    p_s2 = plan_fine_grained_recompute_schedule(
        batch_size=2, seq_len=4096, logical_chunks=1, loop_steps=2,
        loop_core_start=8, loop_core_end=24, **base_2b,
    )
    assert p_s2["summary"]["effective_layers"] == 48
    assert p_s2["summary"]["est_peak_gib"] <= p_s2["summary"]["budget_gib"]
    assert p_s2["fp8_mlp_outer_ckpt_blocks"] == ()

    # Stage 3: 16K/64K mb=1, Sandwich [8:24] loop=2 -> 48 eff layers fits under budget with far fewer
    # FP8 MLP outer checkpoints than full-stack 64L loop=2.
    p_s3 = plan_fine_grained_recompute_schedule(
        batch_size=1, seq_len=16384, logical_chunks=4, loop_steps=2,
        loop_core_start=8, loop_core_end=24, **base_2b,
    )
    p_s3_full = plan_fine_grained_recompute_schedule(
        batch_size=1, seq_len=16384, logical_chunks=4, loop_steps=2,
        loop_core_start=0, loop_core_end=32, **base_2b,
    )
    assert p_s3["summary"]["effective_layers"] == 48
    assert p_s3["summary"]["est_peak_gib"] <= p_s3["summary"]["budget_gib"]
    assert p_s3_full["summary"]["effective_layers"] == 64
    assert len(p_s3["fp8_mlp_outer_ckpt_blocks"]) < len(p_s3_full["fp8_mlp_outer_ckpt_blocks"])


def _free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _ddp_worker_fn(rank: int, world_size: int, port: int, out_dir: str) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        ctx = DistContext(rank=rank, local_rank=rank, world_size=world_size, enabled=True, backend="gloo")
        # Deliberately different initial weights per rank to test broadcast_model_params!
        # Use sizes > 1 MiB so bucket_mb=1.0 genuinely exercises multi-bucket async pipelining!
        torch.manual_seed(100 + rank)
        model = nn.Module()
        model.wte = nn.Embedding(512, 512)       # 1.0 MiB FP32
        model.proj = nn.Linear(512, 512, bias=False)  # 1.0 MiB FP32
        model.scale = nn.Parameter(torch.ones(512))   # 2 KiB FP32 (coalesced into bucket 2)
        model.lm_head = nn.Linear(512, 512, bias=False)
        model.lm_head.weight = model.wte.weight  # Tied weight! Must NOT double-allreduce!
        broadcast_model_params(model, ctx, src=0)

        # Deterministic inputs per rank with DIFFERENT valid token counts (simulating FIM masking)
        torch.manual_seed(777)
        x_all = torch.randint(0, 512, (2, 10))
        y_all = torch.randint(0, 512, (2, 10))
        y_all[0, 7:] = -1  # rank 0 has 7 valid tokens
        y_all[1, 4:] = -1  # rank 1 has 4 valid tokens

        x = x_all[rank : rank + 1]
        y = y_all[rank : rank + 1]
        valid = int((y != -1).sum().item())
        logits = model.lm_head(nn.functional.silu(model.proj(model.wte(x))) * model.scale)
        loss_mean = nn.functional.cross_entropy(logits.view(-1, 512), y.view(-1), ignore_index=-1)
        loss_weighted = loss_mean * float(valid)
        loss_weighted.backward()

        reset_ddp_stats()
        allreduce_model_grads(model, ctx, bucket_mb=1.0)
        stats = get_ddp_stats()
        assert stats["allreduce_steps"] == 1
        assert stats["buckets_reduced"] >= 2
        assert stats["bytes_reduced"] == (512 * 512 + 512 * 512 + 512) * 4

        synced = allreduce_step_scalars(
            ctx,
            device="cpu",
            train_loss_accum=loss_mean.detach().float() * float(valid),
            main_loss_accum=loss_mean.detach().float() * float(valid),
            mtp_loss_accum=torch.zeros(()),
            mtp_valid_tokens_accum=torch.zeros((), dtype=torch.long),
            valid_tokens=valid,
            fim_valid_tokens=valid,
            normal_valid_tokens=0,
        )
        grad_denom = synced["valid_tokens"]
        assert grad_denom == 11
        grad_norm, _ = clip_and_scale_gradients(
            model, grad_denom=grad_denom, device="cpu", will_log_this_step=False, max_grad_norm=1.0
        )
        torch.save(
            {
                "loss": float(synced["train_loss_accum"].item()) / grad_denom,
                "grad_norm": float(grad_norm.item()),
                "wte_grad": model.wte.weight.grad.detach().clone(),
                "proj_grad": model.proj.weight.grad.detach().clone(),
                "wte_weight": model.wte.weight.detach().clone(),
            },
            Path(out_dir) / f"rank{rank}.pt",
        )
    finally:
        dist.destroy_process_group()


@pytest.mark.cpu
def test_ddp_2rank_gloo_exact_parity_with_tied_weights_and_variable_fim_tokens() -> None:
    """Real 2-process Gloo DDP test proving exact token-weighted loss, grad_norm, and
    tied-weight gradient parity against a single-rank reference."""
    port = _free_tcp_port()
    with tempfile.TemporaryDirectory() as td:
        mp.spawn(_ddp_worker_fn, args=(2, port, td), nprocs=2, join=True)
        r0 = torch.load(Path(td) / "rank0.pt", weights_only=True)
        r1 = torch.load(Path(td) / "rank1.pt", weights_only=True)

        # Rank 0 and Rank 1 must have bitwise-identical weights and synced gradients
        assert torch.equal(r0["wte_weight"], r1["wte_weight"])
        assert torch.allclose(r0["wte_grad"], r1["wte_grad"], atol=1e-6, rtol=1e-6)
        assert torch.allclose(r0["proj_grad"], r1["proj_grad"], atol=1e-6, rtol=1e-6)

        # Single-rank exact golden reference (same initial weights as rank 0, full batch of 2)
        torch.manual_seed(100)
        ref = nn.Module()
        ref.wte = nn.Embedding(512, 512)
        ref.proj = nn.Linear(512, 512, bias=False)
        ref.scale = nn.Parameter(torch.ones(512))
        ref.lm_head = nn.Linear(512, 512, bias=False)
        ref.lm_head.weight = ref.wte.weight

        torch.manual_seed(777)
        x_all = torch.randint(0, 512, (2, 10))
        y_all = torch.randint(0, 512, (2, 10))
        y_all[0, 7:] = -1
        y_all[1, 4:] = -1
        logits = ref.lm_head(nn.functional.silu(ref.proj(ref.wte(x_all))) * ref.scale)
        loss_sum = nn.functional.cross_entropy(logits.view(-1, 512), y_all.view(-1), ignore_index=-1, reduction="sum")
        loss_sum.backward()
        ref_gn, _ = clip_and_scale_gradients(
            ref, grad_denom=11, device="cpu", will_log_this_step=False, max_grad_norm=1.0
        )

        ref_loss = loss_sum.item() / 11.0
        assert abs(r0["loss"] - ref_loss) / max(1.0, abs(ref_loss)) < 1e-6
        assert abs(r0["grad_norm"] - ref_gn.item()) < 1e-5
        assert torch.allclose(r0["wte_grad"], ref.wte.weight.grad, atol=1e-5, rtol=1e-5)
        assert torch.allclose(r0["proj_grad"], ref.proj.weight.grad, atol=1e-5, rtol=1e-5)


@pytest.mark.cpu
def test_ddp_sbstruct_dataset_sharding_and_world_size_migration(monkeypatch: pytest.MonkeyPatch) -> None:
    # Verify stride-sharding math gives 100% disjoint indices across 4 ranks
    n = 100
    seen_per_rank = []
    for rank in range(4):
        idxs = [c * 4 + rank for c in range(25)]
        seen_per_rank.append(set(idxs))
    union = set().union(*seen_per_rank)
    assert len(union) == n
    for i in range(4):
        for j in range(i + 1, 4):
            assert seen_per_rank[i].isdisjoint(seen_per_rank[j])

    # Verify extract_rank_dataset_state exact match + world-size migration
    saved_4rank = {
        "ddp_multi_rank_dataset": True,
        "world_size": 4,
        "ranks": [
            {"documents_consumed": 10 + r, "committed_group_cursors": [5 + r, 8 + r, 3 + r], "rank": r, "world_size": 4}
            for r in range(4)
        ],
    }
    ctx_r2 = DistContext(rank=2, local_rank=2, world_size=4, enabled=True, backend="gloo")
    st2 = extract_rank_dataset_state(saved_4rank, ctx_r2)
    assert st2 is not None and st2["documents_consumed"] == 12 and st2["committed_group_cursors"] == [7, 10, 5]

    # Fails closed when world_size changes without migration flag
    ctx_8 = DistContext(rank=3, local_rank=3, world_size=8, enabled=True, backend="gloo")
    monkeypatch.setenv("LONG_TRAIN_ALLOW_CONTEXT_EXTENSION", "0")
    monkeypatch.setenv("LONG_TRAIN_ALLOW_LOOP_EXPANSION", "0")
    with pytest.raises(RuntimeError, match="Cannot resume world_size=4"):
        extract_rank_dataset_state(saved_4rank, ctx_8)

    # Migrates cleanly past all previously consumed global docs without duplicates under flag
    monkeypatch.setenv("LONG_TRAIN_ALLOW_LOOP_EXPANSION", "1")
    mig = extract_rank_dataset_state(saved_4rank, ctx_8)
    assert mig is not None
    # Max old global doc was rank 3 at doc 13 -> 13*4 + 3 = 55; new cursor on ws=8 must map >= 56 for rank 0!
    assert mig["documents_consumed"] * 8 >= 56
    assert mig["committed_group_cursors"][0] * 8 >= (8 * 4 + 3) + 1


@pytest.mark.cpu
def test_2b_progressive_presets_and_multigpu_bootstrap_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    # Verify all 3 2B progressive presets exist and preserve their dims/flags through bootstrap
    for name in ("2b_s1_4k_loop1", "2b_s2_4k_loop2", "2b_s3_64k_loop2"):
        assert name in TRAIN_PRESETS
        p = TRAIN_PRESETS[name]
        assert p["N_LAYER"] == "32" and p["N_EMBD"] == "2048" and p["N_HEAD"] == "32"

    # Test apply_production_defaults under 2b_s2_4k_loop2 + WORLD_SIZE=4 (must NOT clobber CUDA_VISIBLE_DEVICES!)
    keys_to_clear = [
        "TRAIN_PRESET", "N_LAYER", "N_EMBD", "N_HEAD", "LOOP_STEPS", "LOOP_CORE_START",
        "LOOP_CORE_END", "LOOP_RESIDUAL_GATE", "LONG_TRAIN_ALLOW_LOOP_EXPANSION",
        "LR_REWARMUP_START_STEP", "LR_REWARMUP_STEPS", "BLOCK_SIZE", "LOGICAL_CONTEXT_SIZE",
        "HISA_ENABLED", "CUDA_VISIBLE_DEVICES", "WORLD_SIZE",
    ]
    for k in keys_to_clear:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("TRAIN_PRESET", "2b_s2_4k_loop2")
    monkeypatch.setenv("WORLD_SIZE", "4")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3")

    apply_production_defaults()
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0,1,2,3"
    assert os.environ["N_EMBD"] == "2048"
    assert os.environ["N_HEAD"] == "32"
    assert os.environ["LOOP_STEPS"] == "2"
    assert os.environ["LOOP_CORE_START"] == "8"
    assert os.environ["LOOP_CORE_END"] == "24"
    assert os.environ["LOOP_RESIDUAL_GATE"] == "1"
    assert os.environ["LONG_TRAIN_ALLOW_LOOP_EXPANSION"] == "1"
    assert os.environ["LR_REWARMUP_START_STEP"] == "33000"
    assert os.environ["LR_REWARMUP_STEPS"] == "300"
    assert os.environ["HISA_ENABLED"] == "0"
