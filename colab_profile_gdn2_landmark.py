#!/usr/bin/env python3
"""Standalone End-to-End Training Step Anatomy, Real Hardware Utilization & Deep
Operator Profiler for the Kimi/GDN-2 + Landmark/MLA Hybrid Training Stack.

Zero external dataset, checkpoint, or SSH setup required.
Supports Google Colab (T4 15GB / L4 24GB / A100 40-80GB), H100/H200, and RTX 5090 (SM120).

Coverage:
  [0] Hardware Empirical Micro-Calibration (HBM BW, BF16/FP16/TF32 GEMM TFLOPS,
      PCIe H2D/D2H BW, CUDA kernel launch latency floor)
  [1] Environment, Overlay & Full-Stack Backend Diagnostics
  [2] End-to-End Training Step Anatomy (real speed.model.GPT + install_model_optimizations):
      - Per-phase & per-component CUDA-Event timing (H2D, Embed/Landmark, LinearAttn,
        MLA, MLP, MTP, Loss/CutCE, Checkpoint Recompute, Net Bwd, Grad Clip, Optim)
      - Per-chunk timing (Chunk 0 local vs Chunk 1+ remote Landmark/HISA)
      - Real CUPTI kernel anatomy (true GPU active %, CPU/launch bubble %, multi-stream
        overlap gain, kernel category shares, micro-kernel ratio, Top-20 hottest kernels)
      - Live NVML hardware telemetry (SM util %, HBM controller %, Power W / TDP %,
        SM/Mem clocks, Temp C, Throttle reasons, Driver VRAM)
      - Real VRAM anatomy (weights, grads, optim GPU/pinned, allocator fragmentation,
        driver overhead, autograd saved_tensors Top-12 ledger, 32-layer projection)
      - Honest E2E MFU (useful FLOPs vs datasheet peak & calibrated GEMM ceiling)
  [3] GDN-2 Deep Operator & Parity Suite (contiguous, fused conv+norm, bw sigmoid,
      chunk_gdn2 2x2 matrix, headwise_rmsnorm_gated, GDN2Attention fwd/logical/decode)
  [4] KDA + Triton RMSNorm + Triton RoPE Suite (grouped-bwd RMSNorm & RoPE A/B + parity)
  [5] Landmark / HISA / Block-Sparse MLA Suite (prefix expand, block-only top_k=0 vs
      HISA top_k=1024, route_tile=16 vs 64, de-fused vs legacy router, split_backward,
      LANDMARK_MLA_UNIFIED=0 vs 1)
  [6] Loss (CutCE vs Liger vs Chunked CE) & MTP Fused CutCE Suite (+ parity & VRAM)
  [7] Optimizer Suite (Muon batched NS5 group=1 vs 4 across real shapes + PCIe overlap)
  [8] Transformer Engine FP8 vs BF16 Big-Ticket GEMM Suite (+ parity & MFU)
  [9] Expanded Triton Over-Fusion & SM120 Occupancy Inspector
  [10] Automated Top-N Bottleneck Diagnosis & Actionable Recommendations

Usage:
    python3 colab_profile_gdn2_landmark.py
    python3 colab_profile_gdn2_landmark.py --suite calib,e2e --mixer gdn2 --e2e-layers 16
    python3 colab_profile_gdn2_landmark.py --seq-len 16384 --prefix-len 49152 --trace-out e2e.json --json-out audit.json
    python3 colab_profile_gdn2_landmark.py --dry-run-check
"""

from __future__ import annotations

import argparse
import argparse
import json
import os
import platform
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

# Ensure repo root is on sys.path when invoked directly as a script
_THIS_REPO_ROOT = str(Path(__file__).resolve().parent)
if _THIS_REPO_ROOT not in sys.path:
    sys.path.insert(0, _THIS_REPO_ROOT)

from scripts.bench import (  # noqa: E402,F401
    GpuSpec,
    NVMLHardwareMonitor,
    SM120_REF,
    _SimpleGPUMuonAdamW,
    _auto_e2e_preset,
    _build_e2e_config,
    _cleanup_cuda,
    _extract_kernel_stats,
    _lookup_gpu_spec,
    _parse_cupti_profiler,
    categorize_kernel_name,
    check_parity,
    classify_roofline,
    compute_mixed_precision_roofline,
    compute_occupancy,
    diagnose_bottlenecks,
    estimate_model_flops_per_step,
    format_report,
    inspect_triton_kernels,
    make_bench_runner,
    merge_intervals,
    run_dry_run_check,
    run_e2e_anatomy,
    run_gdn2_suite,
    run_hardware_calibration,
    run_kda_rmsnorm_rope_suite,
    run_landmark_suite,
    run_loss_mtp_suite,
    run_optimizer_suite,
    run_te_fp8_suite,
    setup_repo_paths,
)


# ===========================================================================
# 11. CLI & Entrypoint
# ===========================================================================

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="End-to-End Training Anatomy, Real Hardware Telemetry & Deep Operator Profiler (Colab / H100 / RTX 5090)"
    )
    p.add_argument("--suite", type=str, default="all",
                   help="Comma-separated suites: all,calib,e2e,gdn2,kda,landmark,loss,optim,fp8 (default: all)")
    p.add_argument("--mixer", type=str, default="gdn2", choices=["gdn2", "kda"], help="E2E linear attention mixer (default: gdn2)")
    p.add_argument("--e2e-layers", type=int, default=0, help="E2E trunk layers (0 = auto by VRAM, e.g. 4/8/16/32)")
    p.add_argument("--logical-chunks", type=int, default=0, help="E2E logical chunks per step (0 = auto by VRAM, e.g. 1/2/4)")
    p.add_argument("--loop-steps", type=int, default=1, help="E2E recurrent depth loop steps (1 or 2)")
    p.add_argument("--checkpoint-mode", type=str, default="auto", choices=["auto", "block", "off"], help="E2E activation checkpoint mode")
    p.add_argument("--precision", type=str, default="auto", choices=["auto", "bf16", "fp16", "fp8", "nvfp4"], help="E2E precision mode")
    p.add_argument("--mtp", action=argparse.BooleanOptionalAction, default=True, help="Enable/disable MTP in E2E anatomy")
    p.add_argument("--batch-size", type=int, default=1, help="Micro-batch size per GPU (default: 1)")
    p.add_argument("--grad-accum", type=int, default=1, help="Gradient accumulation micro-steps per GPU per optimizer step (default: 1)")
    p.add_argument("--ddp-bucket-mb", type=float, default=float(os.environ.get("DDP_BUCKET_MB", "64")), help="DDP coalesced AllReduce bucket size in MiB under torchrun (default: 64)")
    p.add_argument("--muon-offload", type=str, default="auto", choices=["auto", "0", "1"], help="Offload Muon momentum buffers to pinned CPU RAM via R17 (auto=SM120 only, 1=force on)")
    p.add_argument("--aggressive", action="store_true", default=False, help="Enable aggressive zero-spill throughput preset (131K eff batch, budget=0.88, Turbo-Muon AOL 3-step, ns_cost_desc offload on tight 32L, CUTCE_ZERO_SPILL=1)")
    p.add_argument("--seq-len", type=int, default=0, help="Physical chunk seq length (0 = auto by VRAM, max 16384)")
    p.add_argument("--prefix-len", type=int, default=0, help="Landmark remote prefix length NP (0 = auto by VRAM, max 49152)")
    p.add_argument("--d-model", type=int, default=1280, help="Model hidden dim (default: 1280)")
    p.add_argument("--heads", type=int, default=20, help="Attention heads (default: 20)")
    p.add_argument("--head-dim", type=int, default=128, help="GDN-2 / KDA head dim (default: 128)")
    p.add_argument("--block-size", type=int, default=64, help="Landmark block size (default: 64)")
    p.add_argument("--block-top-m", type=int, default=32, help="Remote Top-M blocks (default: 32)")
    p.add_argument("--top-k", type=int, default=0, help="HISA token top_k for E2E (0 = production block-only, 1024 = HISA token-pruned)")
    p.add_argument("--route-tile", type=int, default=64, help="Remote route tile size (default: 64; Landmark suite also A/Bs 16 vs 64)")
    p.add_argument("--gdn2-fuse-in-norm", action=argparse.BooleanOptionalAction, default=False, help="Enable TE LayerNormLinear in_proj fusion in GDN-2")
    p.add_argument("--dtype", type=str, default="auto", choices=["auto", "bf16", "fp16"], help="Compute dtype (default: auto)")
    p.add_argument("--warmup", type=int, default=3, help="Warmup iterations for operator benchmarks (default: 3)")
    p.add_argument("--iters", type=int, default=10, help="Timed iterations for operator benchmarks (default: 10)")
    p.add_argument("--e2e-warmup", type=int, default=1, help="Warmup steps for E2E anatomy (default: 1)")
    p.add_argument("--e2e-steps", type=int, default=3, help="Timed steps for E2E anatomy (default: 3)")
    p.add_argument("--muon-compile", action="store_true", default=False, help="Allow torch.compile max-autotune in speed.optim.newton_schulz (slow first-run on Colab)")
    p.add_argument("--no-cupti", action="store_true", default=False, help="Disable CUPTI torch.profiler pass in E2E anatomy")
    p.add_argument("--no-nvml", action="store_true", default=False, help="Disable live NVML hardware monitor thread")
    p.add_argument("--real-data", action="store_true", default=False, help="Feed real SBSTRUCT1 + 64K tokenizer pipeline in E2E (auto-fetches online ModelScope slice if ./data/ is missing)")
    p.add_argument("--fetch-mb", type=float, default=2.0, help="MB per shard to auto-stream from ModelScope when --real-data has no local dataset (default: 2.0)")
    p.add_argument("--trace-out", type=str, default=None, help="Optional Chrome trace JSON output path from CUPTI E2E step")
    p.add_argument("--json-out", type=str, default=None, help="Optional structured JSON report output path")
    p.add_argument("--dry-run-check", action="store_true", default=False, help="Run CPU/macOS self-verification without CUDA")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    repo_root = Path(__file__).resolve().parent

    if args.dry_run_check:
        return run_dry_run_check(repo_root)

    # Guard against multi-minute torch.compile(max_autotune) stalls on Colab unless requested
    if not args.muon_compile:
        os.environ.setdefault("MUON_COMPILE", "0")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    try:
        import torch  # type: ignore
    except Exception as exc:
        print(f"ERROR: PyTorch is required for GPU profiling ({exc!r}). Use --dry-run-check on CPU.", file=sys.stderr)
        return 2

    if not torch.cuda.is_available():
        print("ERROR: No CUDA GPU detected. Run on Google Colab / GPU host, or pass --dry-run-check.", file=sys.stderr)
        return 2

    from speed.runtime.distributed import dist_barrier, init_distributed

    dist_ctx = init_distributed(device="cuda")
    is_main = bool(dist_ctx.is_main)

    props = torch.cuda.get_device_properties(dist_ctx.local_rank)
    gpu = _lookup_gpu_spec(
        props.name,
        int(props.major),
        int(props.minor),
        int(props.multi_processor_count),
        float(props.total_memory) / (1024.0 ** 3),
    )
    # Disable SM120 NVFP4 env default on non-SM120 GPUs before importing any speed.* module
    if (gpu.cc_major, gpu.cc_minor) != (12, 0) or args.precision != "nvfp4":
        os.environ.setdefault("SM120_FP4_ENABLED", "0")

    selected_suites = {s.strip().lower() for s in args.suite.split(",") if s.strip()}
    run_all = "all" in selected_suites
    want = lambda name: run_all or (name in selected_suites)
    if want("e2e") and str(args.mixer).strip().lower() == "gdn2":
        # Match production speed/runtime/bootstrap.py defaults without overriding explicit user env vars.
        os.environ.setdefault("GDN2_INTRACARD_CP", "1")
        os.environ.setdefault("GDN2_INTRACARD_CP_CACHE", "1")
        os.environ.setdefault("GDN2_INTRACARD_CP_PARTITIONS", "auto")
        os.environ.setdefault("GDN2_INTRACARD_CP_REUSE_REPLAY", "1")
        os.environ.setdefault("LOCAL_COMPILE_GLUE", "1")
        os.environ.setdefault("FP8_BATCH_SCALE_INV", "1")
        os.environ.setdefault("TE_FP8_REDUCE_AMAX", "auto")
        os.environ.setdefault("STEP_BOUNDARY_GC", "1")
        os.environ.setdefault("STEP_BOUNDARY_GC_INTERVAL", "50")
        os.environ.setdefault("ACT_OFFLOAD_MLP", "auto")
        os.environ.setdefault("ACT_OFFLOAD_PREFETCH_HORIZON", "2")
        os.environ.setdefault("ACT_OFFLOAD_MIN_MIB", "8")
        os.environ.setdefault("ACT_OFFLOAD_MAX_GIB", "auto")
        os.environ.setdefault("ACT_OFFLOAD_REQUIRE", "0")
        if (
            (gpu.cc_major, gpu.cc_minor) == (12, 0)
            and str(args.precision).strip().lower() in ("auto", "fp8")
        ):
            os.environ.setdefault("SM120_FP8_GEMM", "all")
            if os.environ.get("SM120_FP8_GEMM", "0").strip().lower() != "0":
                os.environ.setdefault("SM120_FP8_GEMM_MODE", "p8_k256")
                os.environ.setdefault("TE_FP8_FORMAT", "e4m3")
                os.environ.setdefault("TE_FP8_MARGIN", "5")
                os.environ.setdefault("SM120_FP8_MLP_EPILOGUE", "1")
                os.environ.setdefault("MLA_SM120_FP8_ATTN", "all")
                os.environ.setdefault("SM120_FP8_CE_FWD", "1")
                os.environ.setdefault("SM120_FP8_CE_FWD_MODE", "f32_ctrl")

    env_diag = setup_repo_paths(repo_root)

    if args.dtype == "auto":
        dtype = torch.bfloat16 if (gpu.cc_major, gpu.cc_minor) >= (8, 0) and torch.cuda.is_bf16_supported() else torch.float16
    elif args.dtype == "bf16":
        dtype = torch.bfloat16
    else:
        dtype = torch.float16
    dtype_str = str(dtype).replace("torch.", "")

    # Align MUON_NS_DTYPE between single & batched NS5 for apples-to-apples A/B unless user overrides
    os.environ.setdefault("MUON_NS_DTYPE", "bf16" if dtype == torch.bfloat16 else "fp32")

    # Resolve auto geometry safely by GPU VRAM
    preset = _auto_e2e_preset(gpu)
    seq_len = int(args.seq_len) if args.seq_len > 0 else int(preset["seq_len"])
    if seq_len % args.block_size != 0:
        seq_len = max(args.block_size, (seq_len // args.block_size) * args.block_size)
    prefix_len = int(args.prefix_len) if args.prefix_len > 0 else (49152 if gpu.vram_gib >= 28.0 else (24576 if gpu.vram_gib >= 20.0 else 12288))
    if prefix_len % args.block_size != 0:
        prefix_len = max(args.block_size, (prefix_len // args.block_size) * args.block_size)
    e2e_layers = int(args.e2e_layers) if args.e2e_layers > 0 else int(preset["layers"])
    os.environ.setdefault("N_LAYER", str(e2e_layers))
    umolt_on = os.environ.get("UMOLT_ENABLED", "0").strip() == "1"
    if int(args.loop_steps) > 1:
        raise RuntimeError(
            "Legacy --loop-steps > 1 (Sandwich/Full-Stack Loop2) has been archived on git branch "
            "'archive' (archive/loop2_legacy/); use --loop-steps 1 or UMOLT_ENABLED=1."
        )
    os.environ["LOOP_STEPS"] = "1"
    logical_chunks = int(args.logical_chunks) if args.logical_chunks > 0 else int(preset["logical_chunks"])
    ckpt_mode = preset["checkpoint_mode"] if args.checkpoint_mode == "auto" else args.checkpoint_mode
    eff_batch_size = int(args.batch_size)
    eff_grad_accum = int(args.grad_accum)
    eff_muon_offload = str(args.muon_offload)
    if umolt_on:
        _u_enc = int(os.environ.get("UMOLT_ENCODER_LAYERS", "0") or "0") or (e2e_layers // 2)
        _u_loops = max(2, int(os.environ.get("UMOLT_NUM_LOOPS", "2") or "2"))
        _u_w_raw = os.environ.get("UMOLT_LOOP_LOSS_WEIGHTS", "1,2").strip()
        _u_ws = tuple(float(tok.strip()) for tok in _u_w_raw.split(",") if tok.strip())
        _u_dec_passes = sum(
            1 for r in range(_u_loops)
            if (r < len(_u_ws) and _u_ws[r] > 0.0) or ((r == _u_loops - 1) and bool(args.mtp))
        )
        eff_layers = _u_enc * _u_loops + (e2e_layers - _u_enc) * _u_dec_passes
    else:
        eff_layers = e2e_layers * max(1, int(args.loop_steps))
    if args.aggressive:
        os.environ.setdefault("MUON_NS_ALGO", "turbo_aol")
        os.environ.setdefault("MUON_TURBO_STEPS", "3")
        os.environ.setdefault("MUON_MATRIX_SCHEDULE", "ns_cost_desc")
        os.environ.setdefault("CUTCE_ZERO_SPILL", "1")
        os.environ.setdefault("CUTCE_FUSE_MAIN_MTP", "1")
        os.environ.setdefault("RECOMPUTE_VRAM_BUDGET_FRAC", "0.88")
        if eff_layers >= 24 and gpu.vram_gib <= 26.0:
            if eff_grad_accum == 1:
                eff_grad_accum = 8
        else:
            if eff_batch_size == 1 and gpu.vram_gib >= 28.0:
                eff_batch_size = 2
            if eff_grad_accum == 1:
                eff_grad_accum = 4 if eff_batch_size >= 2 else 8

    triton_ver = env_diag.get("backends", {}).get("triton", {}).get("version") or "unavailable"
    from speed.runtime.bootstrap import PINNED_TRITON_VERSION, validate_triton_version

    expected_triton = os.environ.get("TRITON_REQUIRE_VERSION", PINNED_TRITON_VERSION).strip()
    if expected_triton:
        validate_triton_version(
            expected_triton,
            actual_version=None if triton_ver == "unavailable" else str(triton_ver),
        )
    report: dict[str, Any] = {
        "gpu": asdict(gpu),
        "meta": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "triton": triton_ver,
            "triton_pinned": PINNED_TRITON_VERSION,
            "dtype": dtype_str,
            "suites": sorted(selected_suites),
            "seq_len": seq_len,
            "prefix_len": prefix_len,
            "e2e_layers": e2e_layers,
            "loop_steps": int(args.loop_steps),
            "effective_layers": eff_layers,
            "logical_chunks": logical_chunks,
            "aggressive": bool(args.aggressive),
            "batch_size": eff_batch_size,
            "grad_accum": eff_grad_accum,
            "world_size": int(dist_ctx.world_size),
            "ddp_backend": str(dist_ctx.backend),
            "ddp_bucket_mb": float(args.ddp_bucket_mb),
            "muon_offload": eff_muon_offload,
            "cutce_zero_spill": os.environ.get("CUTCE_ZERO_SPILL", "1"),
            "muon_matrix_schedule": os.environ.get("MUON_MATRIX_SCHEDULE", "ns_cost_desc"),
        },
        "env": env_diag,
    }

    if is_main:
        world_tag = f" x {dist_ctx.world_size} GPUs (DDP {dist_ctx.backend})" if dist_ctx.enabled else ""
        print(f"[profiler] Active GPU: {gpu.name}{world_tag} (CC {gpu.cc_major}.{gpu.cc_minor}, {gpu.vram_gib:.1f} GiB) | dtype={dtype_str} | T={seq_len} NP={prefix_len}")

    # [0] Hardware Calibration (run uncontended on rank 0, then broadcast to all ranks under DDP)
    calib: dict[str, Any] = {}
    if want("calib") or want("e2e"):
        if is_main:
            print("[profiler] [0/9] Running empirical hardware micro-calibration (HBM, GEMM, PCIe, Launch)...")
            calib = run_hardware_calibration(torch, gpu, dtype)
        if dist_ctx.enabled:
            obj_list = [calib]
            torch.distributed.broadcast_object_list(obj_list, src=0)
            calib = obj_list[0]
            dist_barrier(dist_ctx)
        report["calibration"] = calib

    bench = make_bench_runner(torch, gpu, calib, dtype_str, warmup=args.warmup, iters=args.iters)

    # [2] Full End-to-End Training Step Anatomy (all ranks run in lockstep under torchrun DDP)
    if want("e2e"):
        _loop_banner = (
            f"U-MoLT enc={os.environ.get('UMOLT_ENCODER_LAYERS', e2e_layers // 2)} x loops={os.environ.get('UMOLT_NUM_LOOPS', 2)}"
            if umolt_on
            else f"loop={args.loop_steps}"
        )
        if is_main:
            ddp_tag = f", DDP={dist_ctx.world_size}xGA{eff_grad_accum}={dist_ctx.world_size * eff_grad_accum}" if dist_ctx.enabled else ""
            print(f"[profiler] [2/9] Running E2E training step anatomy ({args.mixer}, {e2e_layers}L {_loop_banner} = {eff_layers}L eff, T={seq_len}x{logical_chunks}, ckpt={ckpt_mode}{ddp_tag})...")
        report["e2e"] = run_e2e_anatomy(
            torch, gpu, calib, env_diag,
            mixer=args.mixer,
            e2e_layers=e2e_layers,
            n_embd=args.d_model,
            n_head=args.heads,
            batch_size=eff_batch_size,
            grad_accum=eff_grad_accum,
            muon_offload=eff_muon_offload,
            seq_len=seq_len,
            logical_chunks=logical_chunks,
            loop_steps=args.loop_steps,
            checkpoint_mode=ckpt_mode,
            precision=args.precision,
            mtp_enabled=args.mtp,
            block_size=args.block_size,
            block_top_m=args.block_top_m,
            hisa_top_k=args.top_k,
            route_tile=args.route_tile,
            gdn2_fuse_in_norm=args.gdn2_fuse_in_norm,
            dtype=dtype,
            warmup_steps=args.e2e_warmup,
            timed_steps=args.e2e_steps,
            enable_cupti=not args.no_cupti,
            enable_nvml=not args.no_nvml,
            trace_out=args.trace_out,
            real_data=args.real_data,
            fetch_mb=args.fetch_mb,
            repo_root=repo_root,
            dist_ctx=dist_ctx,
            ddp_bucket_mb=args.ddp_bucket_mb,
        )

    # [3]-[8] Single-GPU deep operator micro-suites (run on rank 0 only under DDP)
    if is_main:
        if want("gdn2"):
            print("[profiler] [3/9] Running GDN-2 deep operator & parity suite...")
            report["gdn2"] = run_gdn2_suite(
                torch, bench,
                B=args.batch_size, T=seq_len, D=args.d_model, H=args.heads,
                K=args.head_dim, V=args.head_dim,
                gdn2_fuse_in_norm=args.gdn2_fuse_in_norm, dtype=dtype,
            )

        if want("kda"):
            print("[profiler] [4/9] Running KDA + Triton RMSNorm + Triton RoPE suite...")
            report["kda_norm_rope"] = run_kda_rmsnorm_rope_suite(
                torch, bench,
                B=args.batch_size, T=seq_len, D=args.d_model, H=args.heads,
                K=args.head_dim, mla_rope_dim=16, dtype=dtype,
            )

        if want("landmark"):
            print("[profiler] [5/9] Running Landmark / HISA / Block-Sparse MLA A/B suite...")
            report["landmark"] = run_landmark_suite(
                torch, bench,
                B=args.batch_size, T=seq_len, NP=prefix_len, D_model=args.d_model, H=args.heads,
                mla_kv_rank=256, mla_nope_dim=48, mla_rope_dim=16, mla_v_dim=64,
                block_size=args.block_size, block_top_m=args.block_top_m,
                top_k=args.top_k, route_tile=args.route_tile, dtype=dtype,
            )

        if want("loss"):
            print("[profiler] [6/9] Running CutCE / Liger / Chunked CE & MTP suite...")
            report["loss_mtp"] = run_loss_mtp_suite(
                torch, bench, env_diag,
                B=args.batch_size, T=seq_len, D=args.d_model, vocab_size=65536, dtype=dtype,
            )

        if want("optim"):
            print("[profiler] [7/9] Running Muon batched NS5 (group=1 vs 4) & PCIe overlap suite...")
            report["optimizer"] = run_optimizer_suite(torch, bench, gpu, D=args.d_model, dtype=dtype)

        if want("fp8"):
            print("[profiler] [8/9] Running TE FP8 vs BF16 big-ticket GEMM suite...")
            report["te_fp8"] = run_te_fp8_suite(torch, bench, gpu=gpu, B=args.batch_size, T=seq_len, D_model=args.d_model, dtype=dtype)

        # [9] Expanded Triton Over-Fusion Inspector
        print("[profiler] [9/9] Inspecting compiled Triton kernel cache & synthesizing diagnosis...")
        report["triton_kernels"] = inspect_triton_kernels(gpu)
        report["diagnosis"] = diagnose_bottlenecks(report)

        text_report = format_report(report)
        print("\n" + text_report)

        if args.json_out:
            out_path = Path(args.json_out)
            out_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
            print(f"\n[profiler] Wrote JSON report to {out_path}")

    if dist_ctx.enabled:
        dist_barrier(dist_ctx)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
