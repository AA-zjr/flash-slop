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

    import colab_profile_gdn2_landmark as prof_cli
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
def test_p0_sm120_fp8_e4m3_and_mlp_epilogue_e2e_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify _build_e2e_config aligns RTX 5090 (SM120) FP8 defaults with train.py
    (e4m3, margin=5, SM120_FP8_MLP_EPILOGUE=1) while leaving SM89 (L40S) untouched."""
    from scripts.bench import SM120_REF, _lookup_gpu_spec
    from scripts.bench.e2e import _build_e2e_config

    l40s_ref = _lookup_gpu_spec("NVIDIA L40S", 8, 9, 142, 46.0)

    for k in (
        "TE_FP8_FORMAT",
        "TE_FP8_MARGIN",
        "SM120_FP8_GEMM",
        "SM120_FP8_MLP_EPILOGUE",
        "UMOLT_ENABLED",
        "UMOLT_ENCODER_LAYERS",
        "UMOLT_NUM_LOOPS",
        "UMOLT_DETACH_LOOP_FEEDBACK",
        "FP8_MLP_CHECKPOINT",
    ):
        monkeypatch.delenv(k, raising=False)

    common = dict(
        mixer="gdn2",
        n_layer=32,
        n_embd=2048,
        n_head=32,
        batch_size=1,
        seq_len=16384,
        logical_chunks=8,
        loop_steps=1,
        checkpoint_mode="auto",
        precision="fp8",
        mtp_enabled=True,
        block_size=64,
        block_top_m=32,
        hisa_top_k=0,
        route_tile=64,
        gdn2_fuse_in_norm=True,
        use_te=True,
        use_flash=True,
        use_cutce=False,
        use_liger=False,
        muon_offload_cpu="auto",
        grad_accum_steps=4,
    )

    # 1. RTX 5090 (SM120): defaults to e4m3, margin=5, fused MLP epilogue ON
    monkeypatch.setenv("UMOLT_ENABLED", "1")
    monkeypatch.setenv("ACT_OFFLOAD_MLP", "0")
    cfg_sm120, _ = _build_e2e_config(gpu=SM120_REF, **common)
    assert cfg_sm120.fp8_format == "e4m3"
    assert cfg_sm120.fp8_margin == 5

    # Compare against explicit SM120_FP8_MLP_EPILOGUE=0 to prove planner reacts to default=ON
    monkeypatch.setenv("SM120_FP8_MLP_EPILOGUE", "0")
    cfg_sm120_no_epi, _ = _build_e2e_config(gpu=SM120_REF, **common)
    assert len(cfg_sm120.fp8_mlp_outer_ckpt_blocks or ()) < len(
        cfg_sm120_no_epi.fp8_mlp_outer_ckpt_blocks or ()
    )
    monkeypatch.delenv("ACT_OFFLOAD_MLP", raising=False)

    # Explicit TE_FP8_FORMAT / TE_FP8_MARGIN overrides are preserved
    monkeypatch.setenv("TE_FP8_FORMAT", "hybrid")
    monkeypatch.setenv("TE_FP8_MARGIN", "0")
    cfg_override, _ = _build_e2e_config(gpu=SM120_REF, **common)
    assert cfg_override.fp8_format == "hybrid"
    assert cfg_override.fp8_margin == 0

    # 2. L40S (SM89): untouched (hybrid, margin=0)
    monkeypatch.delenv("TE_FP8_FORMAT", raising=False)
    monkeypatch.delenv("TE_FP8_MARGIN", raising=False)
    monkeypatch.delenv("SM120_FP8_MLP_EPILOGUE", raising=False)
    cfg_l40s, _ = _build_e2e_config(gpu=l40s_ref, **common)
    assert cfg_l40s.fp8_format == "hybrid"
    assert cfg_l40s.fp8_margin == 0

    # 3. Verify both entrypoints delegate to the single shared SM120/GDN-2 default helper
    import inspect
    import colab_profile_gdn2_landmark as prof_cli
    from scripts.bench.e2e import run_e2e_anatomy
    from speed.runtime.bootstrap import apply_gdn2_runtime_defaults

    for fn in (prof_cli.main, run_e2e_anatomy):
        assert "apply_gdn2_runtime_defaults(" in inspect.getsource(fn)

    expected_sm120_defaults = {
        "SM120_FP8_GEMM": "all",
        "TE_FP8_FORMAT": "e4m3",
        "TE_FP8_MARGIN": "5",
        "SM120_FP8_MLP_EPILOGUE": "1",
        "MLA_SM120_FP8_ATTN": "all",
        "TE_FP8_REDUCE_AMAX": "auto",
        "STEP_BOUNDARY_GC": "1",
        "ACT_OFFLOAD_MLP": "auto",
    }
    for key in expected_sm120_defaults:
        monkeypatch.delenv(key, raising=False)
    apply_gdn2_runtime_defaults(is_sm120=True, use_fp8=True)
    for key, val in expected_sm120_defaults.items():
        assert os.environ.get(key) == val, f"apply_gdn2_runtime_defaults missing {key}={val!r}"
    monkeypatch.setenv("TE_FP8_MARGIN", "0")
    apply_gdn2_runtime_defaults(is_sm120=True, use_fp8=True)
    assert os.environ["TE_FP8_MARGIN"] == "0"


@pytest.mark.cpu
def test_p1_te_fp8_reduce_amax_fail_closed_and_bootstrap(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify TE_FP8_REDUCE_AMAX fail-closed parsing, TEDelayedScaling forwarding,
    truthful active telemetry, and bootstrap dual registration (fixed + caller_overrides)."""
    import speed.fp8.runtime as fp8_rt

    # 1. Fail-closed parsing
    monkeypatch.delenv("TE_FP8_REDUCE_AMAX", raising=False)
    assert fp8_rt.parse_te_fp8_reduce_amax_env() is False
    for raw_false in ("auto", "0", "off", "false", "AUTO"):
        assert fp8_rt.parse_te_fp8_reduce_amax_env(raw_false) is False
    for raw_true in ("1", "on", "true", "TRUE"):
        assert fp8_rt.parse_te_fp8_reduce_amax_env(raw_true) is True
    with pytest.raises(RuntimeError, match="Invalid TE_FP8_REDUCE_AMAX"):
        fp8_rt.parse_te_fp8_reduce_amax_env("invalid_mode")

    # 2. Forwarding into TEDelayedScaling + truthful get_fp8_reduce_amax_active()
    recorded_kwargs: list[dict] = []

    class _FakeDelayedScaling:
        def __init__(self, **kwargs):
            recorded_kwargs.append(dict(kwargs))
            for k, v in kwargs.items():
                setattr(self, k, v)

        def delayed(self) -> bool:
            return True

    fake_fmt = SimpleNamespace(HYBRID="HYBRID", E4M3="E4M3")
    monkeypatch.setattr(fp8_rt, "USE_TE", True)
    monkeypatch.setattr(fp8_rt, "TEFormat", fake_fmt)
    monkeypatch.setattr(fp8_rt, "TEDelayedScaling", _FakeDelayedScaling)
    monkeypatch.setenv("SM120_FP8_GEMM", "0")
    try:
        monkeypatch.setenv("TE_FP8_REDUCE_AMAX", "auto")
        r_auto, kind = fp8_rt.build_te_fp8_recipe(SimpleNamespace(fp8_recipe="delayed", fp8_format="e4m3", fp8_margin=5))
        assert kind == "delayed"
        assert recorded_kwargs[-1]["reduce_amax"] is False
        fp8_rt.configure_fp8_runtime(enabled=True, recipe=r_auto, cache_weights=True)
        assert fp8_rt.get_fp8_reduce_amax_active() is False

        monkeypatch.setenv("TE_FP8_REDUCE_AMAX", "1")
        r_on, _ = fp8_rt.build_te_fp8_recipe(SimpleNamespace(fp8_recipe="delayed", fp8_format="e4m3", fp8_margin=5))
        assert recorded_kwargs[-1]["reduce_amax"] is True
        fp8_rt.configure_fp8_runtime(enabled=True, recipe=r_on, cache_weights=True)
        assert fp8_rt.get_fp8_reduce_amax_active() is True
    finally:
        fp8_rt.reset_fp8_runtime_state()

    # 3. Bootstrap dual-registry contract (default 'auto', caller override '1' preserved)
    saved_env = dict(os.environ)
    try:
        os.environ.pop("TE_FP8_REDUCE_AMAX", None)
        apply_production_defaults()
        assert os.environ["TE_FP8_REDUCE_AMAX"] == "auto"

        os.environ["TE_FP8_REDUCE_AMAX"] = "1"
        apply_production_defaults()
        assert os.environ["TE_FP8_REDUCE_AMAX"] == "1"
    finally:
        os.environ.clear()
        os.environ.update(saved_env)


@pytest.mark.cpu
def test_p2_step_boundary_gc_exception_safe_and_bootstrap(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify StepBoundaryGC suppresses mid-step GC, collects at step boundaries,
    restores GC unconditionally on exceptions, fails closed on bad env, and registers in bootstrap."""
    import gc

    from speed.runtime.step_ops import StepBoundaryGC, parse_step_boundary_gc_env

    # 1. Fail-closed parsing
    monkeypatch.delenv("STEP_BOUNDARY_GC", raising=False)
    monkeypatch.delenv("STEP_BOUNDARY_GC_INTERVAL", raising=False)
    assert parse_step_boundary_gc_env() == (True, 50)
    assert parse_step_boundary_gc_env("0", "0") == (False, 0)
    with pytest.raises(RuntimeError, match="Invalid STEP_BOUNDARY_GC="):
        parse_step_boundary_gc_env("maybe", "50")
    with pytest.raises(RuntimeError, match="Invalid STEP_BOUNDARY_GC_INTERVAL"):
        parse_step_boundary_gc_env("1", "-5")
    with pytest.raises(RuntimeError, match="Invalid STEP_BOUNDARY_GC_INTERVAL"):
        parse_step_boundary_gc_env("1", "not_an_int")

    # 2. Normal lifecycle + boundary interval collection
    gc.enable()
    assert gc.isenabled() is True
    sgc = StepBoundaryGC(enabled=True, interval=3)
    with sgc:
        assert gc.isenabled() is False
        assert sgc.on_step_end(1) is False
        assert sgc.on_step_end(2) is False
        assert sgc.on_step_end(3) is True
        assert sgc.on_step_end(4) is False
        assert gc.isenabled() is False
    assert gc.isenabled() is True
    st = sgc.get_stats()
    assert st["enabled"] is True and st["active"] is False
    assert st["steps_seen"] == 4
    assert st["gc_suppressed_steps"] == 3
    assert st["boundary_collections"] == 1

    # 3. Exception safety: GC MUST be restored even when body raises
    with pytest.raises(ValueError, match="simulated_step_crash"):
        with StepBoundaryGC(enabled=True, interval=50):
            assert gc.isenabled() is False
            raise ValueError("simulated_step_crash")
    assert gc.isenabled() is True

    # 4. Disabled mode leaves GC untouched
    sgc_off = StepBoundaryGC(enabled=False, interval=50)
    with sgc_off:
        assert gc.isenabled() is True
        assert sgc_off.on_step_end(50) is False
    assert sgc_off.get_stats()["disabled_noop_steps"] == 1

    # 5. Bootstrap dual-registry contract
    saved_env = dict(os.environ)
    try:
        os.environ.pop("STEP_BOUNDARY_GC", None)
        os.environ.pop("STEP_BOUNDARY_GC_INTERVAL", None)
        apply_production_defaults()
        assert os.environ["STEP_BOUNDARY_GC"] == "1"
        assert os.environ["STEP_BOUNDARY_GC_INTERVAL"] == "50"

        os.environ["STEP_BOUNDARY_GC"] = "0"
        os.environ["STEP_BOUNDARY_GC_INTERVAL"] = "25"
        apply_production_defaults()
        assert os.environ["STEP_BOUNDARY_GC"] == "0"
        assert os.environ["STEP_BOUNDARY_GC_INTERVAL"] == "25"
    finally:
        os.environ.clear()
        os.environ.update(saved_env)


@pytest.mark.cpu
def test_improvement1_act_offload_mlp_contract_planner_and_block(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify fine-grained async MLP activation offloading: fail-closed env parsing,
    PCIe/RAM host budget capping, bootstrap dual registration, Pareto planner upgrades
    on 1B/2B 128K (zero overhead at 4K), and Block tail-prefetch trigger placement."""
    from speed.model.block import Block
    from speed.model.recompute_planner import plan_fine_grained_recompute_schedule, resolve_muon_offload_cpu
    from speed.runtime.act_offload import (
        parse_act_offload_env,
        resolve_act_offload_max_host_bytes,
    )

    # 1. Fail-closed env parsing
    for k in (
        "ACT_OFFLOAD_MLP",
        "ACT_OFFLOAD_PREFETCH_HORIZON",
        "ACT_OFFLOAD_MIN_MIB",
        "ACT_OFFLOAD_MAX_GIB",
        "ACT_OFFLOAD_REQUIRE",
    ):
        monkeypatch.delenv(k, raising=False)

    cfg_def = parse_act_offload_env()
    assert cfg_def.mode == "auto"
    assert cfg_def.prefetch_horizon == 2
    assert cfg_def.min_bytes == (8 << 20)
    assert cfg_def.max_host_gib_raw == "auto"
    assert cfg_def.require is False

    with pytest.raises(RuntimeError, match="Invalid ACT_OFFLOAD_MLP"):
        parse_act_offload_env(mode_raw="invalid_mode")
    with pytest.raises(RuntimeError, match="ACT_OFFLOAD_PREFETCH_HORIZON"):
        parse_act_offload_env(horizon_raw="0")
    with pytest.raises(RuntimeError, match="ACT_OFFLOAD_MIN_MIB"):
        parse_act_offload_env(min_mib_raw="-1")
    with pytest.raises(RuntimeError, match="ACT_OFFLOAD_MAX_GIB"):
        parse_act_offload_env(max_gib_raw="-2.5")
    with pytest.raises(RuntimeError, match="ACT_OFFLOAD_REQUIRE=1 conflicts"):
        parse_act_offload_env(mode_raw="0", require_raw="1")

    # 2. PCIe Gen5 & multi-GPU host RAM cap
    assert resolve_act_offload_max_host_bytes("auto", local_world_size=4, avail_host_gib=200.0) == int(round(7.0 * (1 << 30)))
    assert resolve_act_offload_max_host_bytes("auto", local_world_size=4, avail_host_gib=58.0) == int(round(5.0 * (1 << 30)))
    assert resolve_act_offload_max_host_bytes("4.5", local_world_size=4, avail_host_gib=200.0) == int(round(4.5 * (1 << 30)))

    # 3. Bootstrap dual registration (fixed + caller_overrides)
    saved_env = dict(os.environ)
    try:
        for k in (
            "ACT_OFFLOAD_MLP",
            "ACT_OFFLOAD_PREFETCH_HORIZON",
            "ACT_OFFLOAD_MIN_MIB",
            "ACT_OFFLOAD_MAX_GIB",
            "ACT_OFFLOAD_REQUIRE",
        ):
            os.environ.pop(k, None)
        apply_production_defaults()
        assert os.environ["ACT_OFFLOAD_MLP"] == "auto"
        assert os.environ["ACT_OFFLOAD_PREFETCH_HORIZON"] == "2"
        assert os.environ["ACT_OFFLOAD_MIN_MIB"] == "8"
        assert os.environ["ACT_OFFLOAD_MAX_GIB"] == "auto"
        assert os.environ["ACT_OFFLOAD_REQUIRE"] == "0"

        os.environ["ACT_OFFLOAD_MLP"] = "0"
        os.environ["ACT_OFFLOAD_PREFETCH_HORIZON"] = "3"
        apply_production_defaults()
        assert os.environ["ACT_OFFLOAD_MLP"] == "0"
        assert os.environ["ACT_OFFLOAD_PREFETCH_HORIZON"] == "3"
    finally:
        os.environ.clear()
        os.environ.update(saved_env)

    # 4. Planner: 2B U-MoLT 128K on RTX 5090 (31.36 GiB usable) eliminates ALL 11 MLP outer ckpts
    #    and upgrades ALL 24 GDN-2 layers from outer_full -> outer_no_o / h_only!
    vram_5090 = int(31.36 * (1 << 30))
    plan_2b_common = dict(
        kda_mixer="gdn2",
        sm120_fp4_enabled=False,
        n_layer=32,
        n_embd=2048,
        n_head=32,
        head_dim=64,
        kda_to_mla_ratio=3,
        batch_size=1,
        seq_len=16384,
        logical_chunks=8,
        loop_steps=1,
        mtp_enabled=True,
        total_vram_bytes=vram_5090,
        budget_frac="auto",
        muon_offload_cpu=True,
        mlp_fc1_supported=False,
        expand_v=2.0,
        gdn2_bw_rank=128,
        fp8_mlp_compress_act=True,
        extra_ce_scratch_b=(480 << 20),
        mla_fp8_slim_act=True,
        sm120_fp8_mlp_epilogue=True,
        umolt_enabled=True,
        umolt_num_loops=2,
        umolt_detach_loop_feedback=True,
        umolt_encoder_layers=16,
        act_offload_max_host_bytes=int(7.0 * (1 << 30)),
    )
    p2b_off = plan_fine_grained_recompute_schedule(act_offload_mlp="0", **plan_2b_common)
    p2b_on = plan_fine_grained_recompute_schedule(act_offload_mlp="auto", **plan_2b_common)
    assert p2b_off["summary"]["fp8_mlp_outer_ckpt_count"] > 0
    assert p2b_off["summary"]["exclude_o_proj"] is False
    assert p2b_off["summary"]["act_offload_mlp_count"] == 0

    assert p2b_on["summary"]["act_offload_mlp_count"] == 30
    assert p2b_on["summary"]["fp8_mlp_outer_ckpt_count"] == 0
    assert p2b_on["summary"]["exclude_o_proj"] is True
    assert p2b_on["summary"]["outer_ckpt_count"] < p2b_off["summary"]["outer_ckpt_count"] or (
        p2b_on["summary"]["outer_save_o_count"] > p2b_off["summary"]["outer_save_o_count"]
    )
    assert p2b_on["summary"]["est_peak_gib"] <= p2b_on["summary"]["budget_gib"]
    assert not (set(p2b_on["act_offload_mlp_blocks"]) & set(p2b_on["fp8_mlp_outer_ckpt_blocks"]))

    # 5. Planner: 1B U-MoLT 128K on RTX 5090 strictly reduces GDN-2 outer checkpoints
    plan_1b_common = dict(plan_2b_common, n_embd=1280, n_head=20)
    p1b_off = plan_fine_grained_recompute_schedule(act_offload_mlp="0", **plan_1b_common)
    p1b_on = plan_fine_grained_recompute_schedule(act_offload_mlp="auto", **plan_1b_common)
    assert p1b_on["summary"]["act_offload_mlp_count"] > 0
    assert p1b_on["summary"]["outer_ckpt_count"] < p1b_off["summary"]["outer_ckpt_count"]

    # 6. Planner: 4K context fits easily in 32 GiB -> zero layers offloaded!
    p1b_4k = plan_fine_grained_recompute_schedule(
        act_offload_mlp="auto",
        **dict(plan_1b_common, seq_len=4096, logical_chunks=1),
    )
    assert p1b_4k["summary"]["act_offload_mlp_count"] == 0

    # 7. resolve_muon_offload_cpu never drops R17 Muon offload if doing so forces extra act_offload
    use_cpu_offload, _ = resolve_muon_offload_cpu("auto", act_offload_mlp="auto", **plan_1b_common)
    assert use_cpu_offload is True

    # 8. Block wiring: offloaded block disables MLP checkpointing; tail trigger sits at max(offload)+horizon
    tiny_cfg = SimpleNamespace(
        n_layer=8,
        n_embd=64,
        n_head=2,
        block_size=64,
        bias=False,
        dropout=0.0,
        kda_to_mla_ratio=3,
        kimi_linear_enabled=True,
        kda_mixer="gdn2",
        gdn2_head_dim=32,
        gdn2_expand_v=1.0,
        gdn2_num_v_heads=2,
        gdn2_bw_rank=0,
        gdn2_short_conv_kernel_size=4,
        gdn2_use_short_conv=False,
        gdn2_allow_neg_eigval=False,
        gdn2_safe_gate=True,
        gdn2_gate_lower_bound=-5.0,
        gdn2_fused=False,
        gdn2_fuse_in_norm=False,
        gdn2_decay_precision="bf16",
        gdn2_bw_precision="bf16",
        gdn2_out_gate_precision="bf16",
        mla_use_nope=True,
        mla_attention_backend="sdpa",
        mla_kv_rank=32,
        mla_q_rank=32,
        mla_qk_nope_head_dim=16,
        mla_qk_rope_head_dim=16,
        mla_v_head_dim=32,
        mla_fuse_qkv_rope_pack=False,
        mla_fuse_gate_o_proj=False,
        gated_attention_enabled=False,
        fuse_rmsnorm=False,
        fp8_enabled=True,
        sm120_fp4_enabled=False,
        fp8_mlp_checkpoint="1",
        act_offload_mlp_blocks=(0, 1, 2, 3),
        act_offload_prefetch_horizon=2,
    )
    b3 = Block(tiny_cfg, layer_idx=3)
    b5 = Block(tiny_cfg, layer_idx=5)
    b7 = Block(tiny_cfg, layer_idx=7)
    assert b3._act_offload_mlp is True and b3._act_offload_tail_trigger is False
    assert b3._should_checkpoint_fp8_mlp(torch.zeros(1)) is False
    assert b5._act_offload_mlp is False and b5._act_offload_tail_trigger is True
    assert b7._act_offload_mlp is False and b7._act_offload_tail_trigger is False

    # 9. Tensor subclass (simulating TE Float8Tensor/QuantizedTensor with invalid storage)
    #    is safely bypassed without touching untyped_storage().data_ptr().
    from speed.runtime.act_offload import FineGrainedActivationOffloader, _OffloadGroup

    class _FakeTETensorSubclass(torch.Tensor):
        @staticmethod
        def __new__(cls, shape):
            return torch.Tensor._make_wrapper_subclass(cls, shape, dtype=torch.float32)

        @classmethod
        def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
            return NotImplemented

    off_cpu = FineGrainedActivationOffloader(device="cpu")
    sub = _FakeTETensorSubclass((16, 16))
    grp = _OffloadGroup(0)
    assert off_cpu._pack_tensor(sub, grp, strict_allowlist=True) is sub
    assert off_cpu.stats["skip_param_or_unallowed_hits"] == 1

    # 10. Event-gated D2H drain avoids CUDACachingAllocator record_stream limbo fragmentation
    class _FakeEv:
        def __init__(self, done: bool):
            self._done = done
        def query(self) -> bool:
            return self._done

    class _FakeStream:
        def __init__(self):
            self.waited: list[object] = []
        def wait_event(self, ev) -> None:
            self.waited.append(ev)

    ev0, ev1, ev2, ev3 = _FakeEv(True), _FakeEv(False), _FakeEv(False), _FakeEv(False)
    fs = _FakeStream()
    off_cpu._inflight_d2h.append(([torch.zeros(4)], ev0))
    off_cpu._inflight_d2h.append(([torch.zeros(4)], ev1))
    off_cpu._inflight_d2h.append(([torch.zeros(4)], ev2))
    off_cpu._inflight_d2h.append(([torch.zeros(4)], ev3))
    off_cpu._drain_inflight_d2h(fs, max_keep=2)
    assert len(off_cpu._inflight_d2h) == 2
    assert fs.waited == [ev1]  # ev0 was already done (no wait); ev1 exceeded max_keep=2 -> waited!
    off_cpu._drain_inflight_d2h(fs, max_keep=0)
    assert len(off_cpu._inflight_d2h) == 0
    assert fs.waited == [ev1, ev2, ev3]


@pytest.mark.cpu
def test_improvement2_gdn2_bwd_cp_fused_static_contract() -> None:
    """Verify gdn2_bwd_cp_fused.cu uses triangular-skip MMAs on Akk & diagonal blk0/blk2,
    statically proves s_dh_f32_stash disjointness from s_do, and reuses s_do for Phase-2 k/q."""
    cu_path = Path(__file__).resolve().parents[2] / "speed" / "src" / "gdn2_cuda" / "gdn2_bwd_cp_fused.cu"
    src = cu_path.read_text(encoding="utf-8")

    # 1. Triangular-skip MMA helpers exist and are wired to Akk + all 16 diagonal blk0/blk2 calls
    assert "void warp_mma_nn_tril(" in src
    assert "void warp_mma_tn_tril(" in src
    assert "warp_mma_tn_tril<kCpBwdBT, kCpBwdBV, kCpBwdBT, 1>(r_work[0], s_wy_A" in src
    assert "warp_mma_nn_tril<kCpBwdBT, kCpBwdBV, kCpBwdBT, 1>(r_work[0], s_wy_A" in src
    assert "warp_mma_tn_tril<kCpBwdBT, K_DIM, kCpBwdBT, WN_K>(tmp, s_wy_A" in src
    assert src.count("warp_mma_nn_tril<32, K_DIM, 32, WN_K>") == 8
    assert src.count("warp_mma_tn_tril<32, K_DIM, 32, WN_K>") == 8
    # Zero dense 32x32 MMA calls remaining on diagonal blk0/blk2
    assert "warp_mma_nn<32, K_DIM, 32, WN_K>(f_dkt, s_p2_blk2_" not in src
    assert "warp_mma_nn<32, K_DIM, 32, WN_K>(f_dq2, s_p2_blk0_" not in src
    assert "warp_mma_tn<32, K_DIM, 32, WN_K>(f_dkt, s_p2_blk2_" not in src
    assert "warp_mma_tn<32, K_DIM, 32, WN_K>(f_dkt, s_p2_blk0_" not in src

    # 2. s_do SMEM reuse is statically verified disjoint from s_dh_f32_stash with +0 B SMEM
    assert "s_dh_f32_stash must remain disjoint from s_do" in src
    assert "constexpr bool kCacheKInDo = (kDoBytes >= kTile64KBytes);" in src
    assert "constexpr bool kCacheQInDo = (kDoBytes >= 2 * kTile64KBytes);" in src
    assert "load_bf16_64xC_swz<K_DIM>(s_p2_k_all" in src
    assert "load_bf16_64xC_swz<K_DIM>(s_p2_q_all" in src
