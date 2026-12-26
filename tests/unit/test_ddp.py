"""CPU and contract tests for multi-GPU DDP, 2B U-MoLT presets, and archived Loop2 guards."""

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
        model.wte = nn.Embedding(512, 512)  # 1.0 MiB FP32 (bucket 0)
        model.proj = nn.Linear(512, 512, bias=False)  # 1.0 MiB FP32 (bucket 1)
        model.proj2 = nn.Linear(512, 512, bias=False)  # 1.0 MiB FP32 (bucket 2 -> triggers sliding window drain!)
        model.scale = nn.Parameter(torch.ones(512))  # 2 KiB FP32 (bucket 3 coalesced with bias2 -> exercises _foreach_copy_)
        model.bias2 = nn.Parameter(torch.zeros(512))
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
        h = nn.functional.silu(model.proj2(nn.functional.silu(model.proj(model.wte(x))))) * model.scale + model.bias2
        logits = model.lm_head(h)
        loss_mean = nn.functional.cross_entropy(logits.view(-1, 512), y.view(-1), ignore_index=-1)
        loss_weighted = loss_mean * float(valid)
        loss_weighted.backward()

        reset_ddp_stats()
        allreduce_model_grads(model, ctx, bucket_mb=1.0, max_in_flight=2)
        stats = get_ddp_stats()
        assert stats["allreduce_steps"] == 1
        assert stats["buckets_reduced"] >= 3
        assert stats["bytes_reduced"] == (512 * 512 * 3 + 512 * 2) * 4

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
                "proj2_grad": model.proj2.weight.grad.detach().clone(),
                "scale_grad": model.scale.grad.detach().clone(),
                "bias2_grad": model.bias2.grad.detach().clone(),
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
        ref.proj2 = nn.Linear(512, 512, bias=False)
        ref.scale = nn.Parameter(torch.ones(512))
        ref.bias2 = nn.Parameter(torch.zeros(512))
        ref.lm_head = nn.Linear(512, 512, bias=False)
        ref.lm_head.weight = ref.wte.weight

        torch.manual_seed(777)
        x_all = torch.randint(0, 512, (2, 10))
        y_all = torch.randint(0, 512, (2, 10))
        y_all[0, 7:] = -1
        y_all[1, 4:] = -1
        h_ref = nn.functional.silu(ref.proj2(nn.functional.silu(ref.proj(ref.wte(x_all))))) * ref.scale + ref.bias2
        logits = ref.lm_head(h_ref)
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
        assert torch.allclose(r0["proj2_grad"], ref.proj2.weight.grad, atol=1e-5, rtol=1e-5)
        assert torch.allclose(r0["scale_grad"], ref.scale.grad, atol=1e-5, rtol=1e-5)
        assert torch.allclose(r0["bias2_grad"], ref.bias2.grad, atol=1e-5, rtol=1e-5)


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


@pytest.mark.cpu
def test_e2e_multigpu_ddp_report_nvml_and_nccl_categorization(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify multi-GPU E2E CLI, NVML physical-index remapping, NCCL kernel bucketing,
    cross-process CUDA JIT lock contract, and cluster report/diagnosis formatting."""
    import dataclasses
    import inspect

    import bench as prof_cli
    from scripts import audit_kernel_fragmentation as akf
    from scripts.bench import SM120_REF, categorize_kernel_name, diagnose_bottlenecks, format_report, resolve_nvml_device_index
    from speed.gdn2 import cuda_build

    # 1. CLI --ddp-bucket-mb flag
    parsed = prof_cli.parse_args(["--suite", "e2e", "--grad-accum", "4", "--ddp-bucket-mb", "32"])
    assert parsed.grad_accum == 4
    assert parsed.ddp_bucket_mb == 32.0

    # 2. Physical NVML device index resolution under remapped CUDA_VISIBLE_DEVICES
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert resolve_nvml_device_index(2) == 2
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3")
    assert [resolve_nvml_device_index(i) for i in range(4)] == [0, 1, 2, 3]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,3,5,7")
    assert [resolve_nvml_device_index(i) for i in range(4)] == [2, 3, 5, 7]

    # 3. NCCL collective kernels bucket as COMM_NCCL (must NOT be misclassified as COPY_MEM!)
    for kname in (
        "ncclDevKernel_AllReduce_Sum_bf16_RING_LL(ncclDevKernelArgsStorage<4096ul>)",
        "ncclDevKernel_AllGather_RING_LL",
        "ncclDevKernel_ReduceScatter_Sum_bf16_RING_LL",
    ):
        assert categorize_kernel_name(kname) == "COMM_NCCL"
        assert akf.canonical_categorize_kernel(kname) == "COMM_NCCL"

    # 4. Cross-process fcntl.flock guard in CudaExtensionLoader.load (prevents multi-rank nvcc races)
    src_build = inspect.getsource(cuda_build.CudaExtensionLoader.load)
    assert "fcntl.flock" in src_build and ".build.lock" in src_build

    # 5. Multi-GPU E2E report formatting + DDP_COMM & DDP_SKEW diagnosis
    def _make_ddp_report(*, ar_ms: float, ar_pct: float, skew_pct: float, max_ms: float) -> dict:
        return {
            "gpu": dataclasses.asdict(SM120_REF),
            "meta": {"python": "3.10", "torch": "2.6", "cuda": "12.9", "triton": "3.6.0", "dtype": "bfloat16"},
            "env": {"overlay_has_bundled_fallback": True, "overlay_shadow_collision_detected": False, "backends": {}},
            "e2e": {
                "status": "ok",
                "config": {
                    "mixer": "gdn2",
                    "n_layer": 32,
                    "n_embd": 1280,
                    "n_head": 20,
                    "batch_size": 1,
                    "grad_accum": 4,
                    "global_grad_accum": 16,
                    "world_size": 4,
                    "effective_batch_tokens": 2097152,
                    "seq_len": 16384,
                    "real_seq_len": 16128,
                    "logical_chunks": 8,
                    "logical_context_size": 131072,
                    "loop_steps": 1,
                    "umolt_enabled": True,
                    "umolt_encoder_layers": 16,
                    "umolt_num_loops": 2,
                    "umolt_detach_loop_feedback": True,
                    "umolt_loop_loss_weights": [1.0, 2.0],
                    "checkpoint_mode": "block",
                    "mtp_enabled": True,
                    "hisa_top_k": 0,
                    "route_tile": 64,
                    "effective_precision": "fp8",
                    "loss_backend": "fused_chunked",
                    "optimizer": "r17_pinned_host_muon_lion8bit",
                    "total_params_m": 1005.0,
                },
                "distributed": {
                    "enabled": True,
                    "world_size": 4,
                    "backend": "nccl",
                    "bucket_mb": 64.0,
                    "allreduce_ms_median": ar_ms,
                    "allreduce_pct_of_step": ar_pct,
                    "bytes_reduced_per_step": 2_000_000_000,
                    "mib_reduced_per_step": 1907.35,
                    "buckets_per_step": 30.0,
                    "algbw_gbs": 12.5,
                    "busbw_gbs": 18.75,
                    "step_ms_min": 1000.0,
                    "step_ms_max": max_ms,
                    "straggler_skew_pct": skew_pct,
                    "ranks": [
                        {
                            "rank": r,
                            "local_rank": r,
                            "nvml_device_index": r,
                            "step_ms_median": 1000.0 if r < 3 else max_ms,
                            "ddp_allreduce_ms": ar_ms,
                            "optimizer_step_ms": 125.0,
                            "peak_alloc_mib": 22100.0,
                            "driver_used_mib": 26400.0,
                            "sm_clock_mean_mhz": 2650.0,
                            "power_mean_w": 510.0,
                            "temp_max_c": 74.0,
                        }
                        for r in range(4)
                    ],
                },
                "flops_model": {"n_linear_layers": 24, "n_mla_layers": 8, "recompute_overhead_pct": 12.0},
                "step_timing": {
                    "step_ms_median": 1000.0,
                    "global_step_ms_median": max_ms,
                    "model_tok_per_s": 524288.0,
                    "real_tok_per_s": 516096.0,
                    "cluster_model_tok_per_s": 2097152.0,
                    "cluster_real_tok_per_s": 2064384.0,
                    "eff_useful_tflops": 210.0,
                    "eff_executed_tflops": 235.0,
                    "cluster_eff_useful_tflops": 840.0,
                    "e2e_mfu_peak_pct": 48.0,
                    "e2e_mfu_calib_pct": 55.0,
                    "e2e_hfu_peak_pct": 53.0,
                    "phases_ms": {"ddp_allreduce": ar_ms, "optimizer_step": 125.0},
                    "phases_pct": {"ddp_allreduce": ar_pct, "optimizer_step": 12.5},
                },
            },
        }

    bad_rep = _make_ddp_report(ar_ms=180.0, ar_pct=18.0, skew_pct=10.5, max_ms=1105.0)
    bad_diag = diagnose_bottlenecks(bad_rep)
    bad_areas = {d["area"] for d in bad_diag}
    assert "DDP_COMM" in bad_areas
    assert "DDP_SKEW" in bad_areas
    txt = format_report(bad_rep)
    assert "World    : DDP world_size=4 (nccl, bucket=64.0 MiB)" in txt
    assert "Cluster  :" in txt and "busbw=18.75 GB/s" in txt
    assert "DDP AllReduce (NCCL Grads + Sync)" in txt
    assert "Per-Rank Multi-GPU Telemetry" in txt

    good_rep = _make_ddp_report(ar_ms=40.0, ar_pct=4.0, skew_pct=1.2, max_ms=1012.0)
    good_areas = {d["area"] for d in diagnose_bottlenecks(good_rep)}
    assert "DDP_COMM" not in good_areas
    assert "DDP_SKEW" not in good_areas


@pytest.mark.cpu
def test_log_longtrain_optimizer_step_ddp_local_vs_global_valid_tokens(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """In 4-GPU DDP --long-train, rank-0 dataset counters track local valid tokens while
    step_valid_loss_tokens holds the all-reduced global sum across all ranks."""
    import json

    from speed.runtime.step_ops import log_longtrain_optimizer_step
    from speed.training_metrics import dataset_counters

    metrics_file = tmp_path / "metrics.jsonl"
    monkeypatch.setenv("LONG_TRAIN", "1")
    monkeypatch.setenv("LONG_TRAIN_METRICS_PATH", str(metrics_file))
    monkeypatch.setattr("speed.runtime.bootstrap.LONG_TRAIN", True)

    class _FakeDataset:
        def __init__(self, valid_total: int) -> None:
            self.documents_consumed = 10
            self.fim_docs = 3
            self.normal_docs = 7
            self.short_docs = 0
            self.valid_tokens_total = valid_total
            self.total_label_tokens = valid_total
            self.fim_valid_tokens_total = valid_total // 4
            self.normal_valid_tokens_total = valid_total - self.fim_valid_tokens_total
            self.source_tokens_total = [valid_total, 0, 0]
            self.fim_by_source = [3, 0, 0]
            self.normal_by_source = [7, 0, 0]
            self.mode_docs = {"clm": 7, "fim": 3}

    ds = _FakeDataset(valid_total=1000)
    prev_counters = dataset_counters(ds)
    # Rank 0 processed 516096 local valid tokens; 4 ranks summed to 2064384 global valid tokens
    ds.valid_tokens_total += 516_096
    ds.total_label_tokens += 516_096
    ds.fim_valid_tokens_total += 100_000
    ds.normal_valid_tokens_total += 416_096

    fake_opt = SimpleNamespace(
        named_optimizers=[("muon", SimpleNamespace(param_groups=[{"lr": 0.012}]))]
    )
    fake_cfg = SimpleNamespace(mtp_loss_weight=0.1)
    mem_rep = {
        "current_allocated_gib": 10.0,
        "current_reserved_gib": 12.0,
        "peak_allocated_gib": 20.0,
        "peak_reserved_gib": 22.0,
    }

    # Without local_valid_loss_tokens, passing 4x global tokens must still fail closed!
    with pytest.raises(RuntimeError, match="logged dataset valid tokens disagree"):
        log_longtrain_optimizer_step(
            step=1, max_steps=10, config=fake_cfg, optimizer=fake_opt, lr=1.2e-4,
            train_loss=5.0, train_main_loss=4.8, train_mtp_loss=2.0, ema_loss=5.0,
            step_grad_norm=1.0, step_attn_grad=0.1, just_logged=True,
            tokens_per_step=2_064_384, step_valid_loss_tokens=2_064_384,
            step_mtp_valid_tokens=2_000_000, step_fim_valid_tokens=400_000,
            step_normal_valid_tokens=1_664_384, loss_token_ratio=1.0,
            curriculum_phase_used=0, fim_ratios_used=(0.25, 0.0, 0.15),
            step_chunks=None, dataset=ds, previous_data_counters=prev_counters,
            hisa_stats=None, memory_report=mem_rep, interval_metrics=None,
        )

    # With local_valid_loss_tokens=516_096, DDP step logs cleanly and records loop losses + FP8 state
    cur = log_longtrain_optimizer_step(
        step=1, max_steps=10, config=fake_cfg, optimizer=fake_opt, lr=1.2e-4,
        train_loss=5.0, train_main_loss=4.8, train_mtp_loss=2.0, ema_loss=5.0,
        step_grad_norm=1.0, step_attn_grad=0.1, just_logged=True,
        tokens_per_step=2_064_384, step_valid_loss_tokens=2_064_384,
        local_valid_loss_tokens=516_096,
        umolt_loop_losses=(5.1, 4.7),
        fp8_precision_state={"fp8_recovery/level": 0},
        step_mtp_valid_tokens=2_000_000, step_fim_valid_tokens=400_000,
        step_normal_valid_tokens=1_664_384, loss_token_ratio=1.0,
        curriculum_phase_used=0, fim_ratios_used=(0.25, 0.0, 0.15),
        step_chunks=None, dataset=ds, previous_data_counters=prev_counters,
        hisa_stats=None, memory_report=mem_rep, interval_metrics=None,
    )
    assert cur["valid_loss_tokens"] == 517_096
    rec = json.loads(metrics_file.read_text(encoding="utf-8").strip().splitlines()[-1])
    assert rec["valid_loss_tokens"] == 2_064_384
    assert rec["local_valid_loss_tokens"] == 516_096
    assert rec["umolt_loop_losses"] == [5.1, 4.7]
    assert rec["fp8_precision_state"] == {"fp8_recovery/level": 0}


@pytest.mark.cpu
def test_te_fp8_autocast_local_only_disables_reduce_amax_without_calibration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """local_only=True must disable reduce_amax on a copied recipe WITHOUT enabling
    calibrating=True (which would bypass fused MLA FP8 kernels into Python reference)."""
    import contextlib

    import speed.fp8.runtime as fp8_rt

    captured: dict[str, object] = {}

    class _FakeRecipe:
        def __init__(self) -> None:
            self.reduce_amax = True

    class _FakeTE:
        @staticmethod
        def autocast(**kwargs: object):
            captured.update(kwargs)
            return contextlib.nullcontext()

    orig_recipe = _FakeRecipe()
    monkeypatch.setattr(fp8_rt, "USE_TE", True)
    monkeypatch.setattr(fp8_rt, "te", _FakeTE())
    monkeypatch.setattr(fp8_rt, "_fp8_runtime_enabled", True)
    monkeypatch.setattr(fp8_rt, "_fp8_recipe_object", orig_recipe)

    with fp8_rt.te_fp8_autocast_context(local_only=True):
        pass

    assert captured.get("enabled") is True
    assert "calibrating" not in captured
    assert captured["recipe"] is not orig_recipe
    assert getattr(captured["recipe"], "reduce_amax") is False
    assert orig_recipe.reduce_amax is True


@pytest.mark.cpu
def test_umolt_adaptation_whitelists_te_rmsnorm_extra_state() -> None:
    """Loop-1 -> U-MoLT adaptation must whitelist TE RMSNorm ._extra_state keys for
    newly created umolt_loop_output_norm, kv_mem_a_layernorm, and QK norms."""
    from speed.checkpoint.weights import adapt_loop1_state_dict_to_umolt

    class _FakeTENorm(nn.Module):
        def __init__(self, dim: int) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.ones(dim))

        def get_extra_state(self):
            return b"te_norm_extra"

        def set_extra_state(self, state):
            del state

    enc_attn = nn.Module()
    enc_attn.umolt_role = "encoder"
    enc_attn.q_rank = 4
    enc_attn.kv_rank = 4
    enc_attn.qk_rope_head_dim = 2
    enc_attn.sdpa_output_gate_dim = 0
    enc_attn.q_qk_norm = _FakeTENorm(4)
    enc_attn.k_loc_qk_norm = _FakeTENorm(4)
    enc_attn.k_mem_qk_norm = _FakeTENorm(4)
    enc_attn.kv_mem_a_layernorm = _FakeTENorm(4)
    enc_attn.kv_mem_a_proj = nn.Linear(8, 6, bias=False)
    enc_attn.kv_mem_b_proj = nn.Linear(4, 8, bias=False)

    dec_attn = nn.Module()
    dec_attn.umolt_role = "decoder"
    dec_attn.q_rank = 4
    dec_attn.kv_rank = 4
    dec_attn.qk_rope_head_dim = 2
    dec_attn.sdpa_output_gate_dim = 0
    dec_attn.q_qk_norm = _FakeTENorm(4)
    dec_attn.k_enc_qk_norm = _FakeTENorm(4)
    dec_attn.q_a_proj = nn.Linear(8, 4, bias=False)
    dec_attn.kv_a_proj_with_mqa = nn.Linear(8, 6, bias=False)

    model = nn.Module()
    model.umolt_enabled = True
    model.umolt_loop_output_norm = _FakeTENorm(8)
    model.transformer = nn.Module()
    blk0 = nn.Module()
    blk0.attn = enc_attn
    blk1 = nn.Module()
    blk1.attn = dec_attn
    model.transformer.h = nn.ModuleList([blk0, blk1])

    stage1_state = {
        "transformer.h.0.attn.qkv_a_proj.weight": torch.randn(10, 8),
        "transformer.h.0.attn.kv_a_layernorm.weight": torch.ones(4),
        "transformer.h.0.attn.kv_b_proj.weight": torch.randn(8, 4),
        "transformer.h.1.attn.qkv_a_proj.weight": torch.randn(10, 8),
    }
    adapted, allowed_extra = adapt_loop1_state_dict_to_umolt(model, stage1_state)
    expected_extra = {
        "umolt_loop_output_norm._extra_state",
        "transformer.h.0.attn.q_qk_norm._extra_state",
        "transformer.h.0.attn.k_loc_qk_norm._extra_state",
        "transformer.h.0.attn.k_mem_qk_norm._extra_state",
        "transformer.h.0.attn.kv_mem_a_layernorm._extra_state",
        "transformer.h.1.attn.q_qk_norm._extra_state",
        "transformer.h.1.attn.k_enc_qk_norm._extra_state",
    }
    assert expected_extra.issubset(allowed_extra)
    assert "umolt_loop_output_norm.weight" in adapted
    assert "transformer.h.0.attn.kv_mem_a_layernorm.weight" in adapted


@pytest.mark.cpu
def test_configure_ddp_cpu_threads_caps_oversubscribed_container_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Multi-GPU bootstrap must cap container OMP/MKL/OPENBLAS=64 to prevent 4x64 thrashing."""
    import speed.runtime.bootstrap as boot

    monkeypatch.setattr(boot, "_visible_cpu_count", lambda: 64)
    thread_vars = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")

    # 1) Single-GPU: untouched
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "1")
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("DDP_CPU_THREADS_PER_RANK", "auto")
    for v in thread_vars:
        monkeypatch.setenv(v, "64")
    assert boot.configure_ddp_cpu_threads() is None
    assert os.environ["OMP_NUM_THREADS"] == "64"

    # 2) 4-GPU on 64 vCPU with container OMP=64 -> capped to 8 (64 // (2*4))
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "4")
    monkeypatch.setenv("WORLD_SIZE", "4")
    assert boot.configure_ddp_cpu_threads() == 8
    for v in thread_vars:
        assert os.environ[v] == "8"

    # 3) Smaller caller-specified OMP_NUM_THREADS=4 is preserved
    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    assert boot.configure_ddp_cpu_threads() == 4
    assert os.environ["OMP_NUM_THREADS"] == "4"

    # 4) Explicit numeric override
    monkeypatch.setenv("DDP_CPU_THREADS_PER_RANK", "6")
    assert boot.configure_ddp_cpu_threads() == 6
    for v in thread_vars:
        assert os.environ[v] == "6"

    # 5) Disabled override leaves env untouched
    monkeypatch.setenv("DDP_CPU_THREADS_PER_RANK", "0")
    monkeypatch.setenv("OMP_NUM_THREADS", "64")
    assert boot.configure_ddp_cpu_threads() is None
    assert os.environ["OMP_NUM_THREADS"] == "64"

    # 6) Invalid policy fails closed
    monkeypatch.setenv("DDP_CPU_THREADS_PER_RANK", "bogus")
    with pytest.raises(RuntimeError, match="DDP_CPU_THREADS_PER_RANK"):
        boot.configure_ddp_cpu_threads()


@pytest.mark.cpu
def test_build_external_val_local_code_clm_parses_jsonl_without_json_wrapper(
    tmp_path: Path,
) -> None:
    """_iter_local_dir(..., repo_format=True) must unwrap .jsonl text fields cleanly."""
    import importlib.util
    import json

    spec = importlib.util.spec_from_file_location(
        "build_external_val_mod",
        Path(__file__).resolve().parents[2] / "scripts" / "data" / "build_external_val.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    code_dir = tmp_path / "code"
    code_dir.mkdir()
    sample_code = "def compute_sum(xs):\n    total = 0\n    for x in xs:\n        total += x * 2\n    return total\n" * 3
    (code_dir / "holdout.jsonl").write_text(
        json.dumps({"text": sample_code}) + "\n",
        encoding="utf-8",
    )

    docs = list(mod._iter_local_dir(code_dir, source_tag="local:code", repo_format=True))
    assert len(docs) == 1
    text, ans, src = docs[0]
    assert ans is None
    assert src == "local:code:holdout.jsonl"
    assert "<|repo_start|>" in text and "<|file_start|>" in text and "<|repo_end|>" in text
    assert "def compute_sum(xs):" in text
    assert '{"text":' not in text
