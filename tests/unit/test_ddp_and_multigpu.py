"""Anti-cheating CPU & contract tests for multi-GPU DDP, 2B U-MoLT presets, and fail-closed legacy Loop2 guard."""

from __future__ import annotations

import os
import socket
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn

from speed.model.checkpoint import (
    build_architecture_checkpoint_metadata,
    format_architecture_summary,
    reject_legacy_loop2_if_configured,
    validate_resume_loop_architecture,
)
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
        model.wte = nn.Embedding(512, 512)  # 1.0 MiB FP32
        model.proj = nn.Linear(512, 512, bias=False)  # 1.0 MiB FP32
        model.scale = nn.Parameter(torch.ones(512))  # 2 KiB FP32 (coalesced into bucket 2)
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
    monkeypatch.setenv("LONG_TRAIN_ALLOW_UMOLT_ADAPTATION", "0")
    with pytest.raises(RuntimeError, match="Cannot resume world_size=4"):
        extract_rank_dataset_state(saved_4rank, ctx_8)

    # Migrates cleanly past all previously consumed global docs without duplicates under flag
    monkeypatch.setenv("LONG_TRAIN_ALLOW_UMOLT_ADAPTATION", "1")
    mig = extract_rank_dataset_state(saved_4rank, ctx_8)
    assert mig is not None
    # Max old global doc was rank 3 at doc 13 -> 13*4 + 3 = 55; new cursor on ws=8 must map >= 56 for rank 0!
    assert mig["documents_consumed"] * 8 >= 56
    assert mig["committed_group_cursors"][0] * 8 >= (8 * 4 + 3) + 1


@pytest.mark.cpu
def test_2b_progressive_presets_and_multigpu_bootstrap_contract() -> None:
    # Verify all 3 active 2B progressive presets exist and legacy Sandwich Loop-2 presets were archived
    for name in ("2b_s1_4k_loop1", "2b_s2_4k_umolt", "2b_s3_64k_umolt"):
        assert name in TRAIN_PRESETS
        p = TRAIN_PRESETS[name]
        assert p["N_LAYER"] == "32" and p["N_EMBD"] == "2048" and p["N_HEAD"] == "32"
        assert p["LOOP_STEPS"] == "1"
    for archived in ("2b_s2_4k_loop2", "2b_s3_64k_loop2"):
        assert archived not in TRAIN_PRESETS

    # Test apply_production_defaults under 2b_s2_4k_umolt + WORLD_SIZE=4 (must NOT clobber CUDA_VISIBLE_DEVICES!)
    # Snapshot and restore full os.environ because apply_production_defaults() sets many runtime defaults.
    saved_env = dict(os.environ)
    try:
        keys_to_clear = [
            "TRAIN_PRESET", "N_LAYER", "N_EMBD", "N_HEAD", "LOOP_STEPS",
            "UMOLT_ENABLED", "UMOLT_ENCODER_LAYERS", "UMOLT_NUM_LOOPS",
            "LONG_TRAIN_ALLOW_UMOLT_ADAPTATION",
            "LR_REWARMUP_START_STEP", "LR_REWARMUP_STEPS", "BLOCK_SIZE", "LOGICAL_CONTEXT_SIZE",
            "HISA_ENABLED", "CUDA_VISIBLE_DEVICES", "WORLD_SIZE",
        ]
        for k in keys_to_clear:
            os.environ.pop(k, None)
        os.environ["TRAIN_PRESET"] = "2b_s2_4k_umolt"
        os.environ["WORLD_SIZE"] = "4"
        os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,3"

        apply_production_defaults()
        assert os.environ["CUDA_VISIBLE_DEVICES"] == "0,1,2,3"
        assert os.environ["N_EMBD"] == "2048"
        assert os.environ["N_HEAD"] == "32"
        assert os.environ["LOOP_STEPS"] == "1"
        assert os.environ["UMOLT_ENABLED"] == "1"
        assert os.environ["UMOLT_ENCODER_LAYERS"] == "16"
        assert os.environ["UMOLT_NUM_LOOPS"] == "2"
        assert os.environ["LONG_TRAIN_ALLOW_UMOLT_ADAPTATION"] == "1"
        assert os.environ["LR_REWARMUP_START_STEP"] == "33000"
        assert os.environ["LR_REWARMUP_STEPS"] == "300"
        assert os.environ["HISA_ENABLED"] == "0"
    finally:
        os.environ.clear()
        os.environ.update(saved_env)


@pytest.mark.cpu
def test_legacy_loop2_fail_closed_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify legacy Sandwich / Full-Stack Loop2 env vars and archived checkpoints fail closed on main."""
    for k in ("LOOP_STEPS", "LOOP_RESIDUAL_GATE", "LONG_TRAIN_ALLOW_LOOP_EXPANSION", "LOOP_CORE_START", "LOOP_CORE_END"):
        monkeypatch.delenv(k, raising=False)

    cfg_ok = SimpleNamespace(n_layer=32, loop_steps=1, umolt_enabled=False)
    reject_legacy_loop2_if_configured(cfg_ok)
    meta = build_architecture_checkpoint_metadata(cfg_ok)
    assert meta == {"loop_steps": 1, "loop_effective_layers": 32}
    assert "mode=linear" in format_architecture_summary(cfg_ok, kda_layers=24, mla_layers=8)

    for env_key, env_val in (
        ("LOOP_STEPS", "2"),
        ("LOOP_RESIDUAL_GATE", "1"),
        ("LONG_TRAIN_ALLOW_LOOP_EXPANSION", "1"),
        ("LOOP_CORE_START", "8"),
        ("LOOP_CORE_END", "24"),
    ):
        monkeypatch.setenv(env_key, env_val)
        with pytest.raises(RuntimeError, match="archive/loop2_legacy/"):
            reject_legacy_loop2_if_configured(cfg_ok)
        monkeypatch.delenv(env_key, raising=False)

    # Config-level loop_steps > 1 also fails closed
    with pytest.raises(RuntimeError, match="archive/loop2_legacy/"):
        reject_legacy_loop2_if_configured(SimpleNamespace(n_layer=32, loop_steps=2))

    # Resuming an archived loop_steps=2 checkpoint fails closed with clear pointer
    with pytest.raises(RuntimeError, match="archive/loop2_legacy/"):
        validate_resume_loop_architecture({"loop_steps": 2}, cfg_ok)
