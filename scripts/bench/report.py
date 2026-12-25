"""Automated bottleneck diagnosis, text report formatter, and CPU-safe --dry-run-check."""

from __future__ import annotations

import contextlib
import gc
import importlib.util
import json
import math
import os
import platform
import re
import statistics
import subprocess
import sys
import threading
import time
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable


from .e2e import _parse_cupti_profiler
from .hardware import (
    GpuSpec,
    SM120_REF,
    categorize_kernel_name,
    classify_roofline,
    compute_occupancy,
    estimate_model_flops_per_step,
    merge_intervals,
    setup_repo_paths,
)


# ===========================================================================
# 8. Automated Top-N Bottleneck Diagnosis ([10])
# ===========================================================================

def diagnose_bottlenecks(report: dict[str, Any]) -> list[dict[str, str]]:
    """Synthesize ranked [P0/P1/P2] hardware & software bottlenecks from all collected data."""
    findings: list[dict[str, str]] = []

    def _add(sev: str, area: str, title: str, detail: str):
        findings.append({"severity": sev, "area": area, "title": title, "detail": detail})

    # 1) Parity & Silent Fallback checks (fail-closed P0!)
    all_parity: list[dict[str, Any]] = []
    for skey in ("gdn2", "kda_norm_rope", "landmark", "loss_mtp", "optimizer", "te_fp8"):
        all_parity.extend(report.get(skey, {}).get("parity", []))
    failed_parity = [p for p in all_parity if not p.get("passed", False)]
    if failed_parity:
        names = ", ".join(p.get("label", "?") for p in failed_parity[:5])
        _add("P0", "CORRECTNESS", f"{len(failed_parity)} numerical parity check(s) FAILED", f"Failing gates: {names}")

    env = report.get("env", {})
    if env.get("overlay_shadow_collision_detected"):
        _add("P0", "OVERLAY", "FLA overlay namespace collision detected", env.get("overlay_shadow_note", ""))

    # 2) E2E CUPTI Hardware Anatomy (GPU bubble, launch tax, dominant family)
    e2e = report.get("e2e", {})
    cupti = e2e.get("cupti", {})
    if cupti.get("total_kernel_launches", 0) > 0:
        bubble = float(cupti.get("cpu_bubble_pct", 0.0))
        if bubble >= 20.0:
            _add("P0", "CPU_BUBBLE", f"Severe GPU idle / CPU launch bubble ({bubble:.1f}%)",
                 f"GPU active={cupti.get('gpu_active_pct')}%, launches={cupti.get('total_kernel_launches')}, avg={cupti.get('avg_kernel_us')}us, micro(<10us)={cupti.get('micro_kernel_lt10us_pct')}%. Investigate Python overhead, host syncs, or CUDA Graph capture.")
        elif bubble >= 10.0:
            _add("P1", "CPU_BUBBLE", f"Moderate GPU idle bubble ({bubble:.1f}%)",
                 f"Launches={cupti.get('total_kernel_launches')}, micro(<10us)={cupti.get('micro_kernel_lt10us_pct')}%. Fuse small elementwise/copy kernels or reduce syncs.")

        cats = cupti.get("categories", [])
        if cats:
            top_cat = cats[0]
            _add("P2", "DOMINANT_OP", f"Dominant GPU kernel family: {top_cat['category']} ({top_cat['share_pct']}%)",
                 f"{top_cat['total_ms']} ms across {top_cat['calls']} kernel calls in 1 E2E step.")
            copy_cat = next((c for c in cats if c["category"] == "COPY_MEM"), None)
            if copy_cat and copy_cat["share_pct"] >= 8.0:
                _add("P1", "MEMORY_COPY", f"High copy/layout-overhead share ({copy_cat['share_pct']}% of GPU time)",
                     f"COPY_MEM takes {copy_cat['total_ms']} ms ({copy_cat['calls']} calls). Audit .contiguous(), split/cat, and non-strided kernel inputs.")

    # 3) Live NVML Hardware Telemetry (throttling, power cap, SM underutilization)
    nvml = e2e.get("nvml", {})
    if nvml.get("samples", 0) > 0:
        throt = nvml.get("throttle_events", {})
        if throt:
            _add("P0" if any(k in throt for k in ("HwThermal", "SwThermal", "HwSlowdown")) else "P1",
                 "HW_THROTTLE", f"GPU clock throttling active during training: {throt}",
                 f"Mean SM clock={nvml.get('sm_clock_mhz', {}).get('mean')} MHz ({nvml.get('sm_clock_pct_of_max')}% of max), Temp max={nvml.get('temp_c', {}).get('max')}C, Power={nvml.get('power_w', {}).get('mean')}W.")
        sm_mean = nvml.get("sm_util_pct", {}).get("mean")
        if sm_mean is not None and sm_mean < 70.0:
            _add("P1", "SM_UNDERUTIL", f"Low NVML SM utilization ({sm_mean:.1f}% mean)",
                 f"HBM controller util={nvml.get('mem_util_pct', {}).get('mean')}%, Power/TDP={nvml.get('power_tdp_pct')}%. Indicates launch bubbles, sync stalls, or small-grid kernels.")

    # 4) E2E Step Phase Anatomy (Recompute tax, MFU, VRAM headroom)
    st = e2e.get("step_timing", {})
    if st:
        mfu_cal = float(st.get("e2e_mfu_calib_pct", 0.0))
        mfu_pk = float(st.get("e2e_mfu_peak_pct", 0.0))
        if mfu_cal > 0 and mfu_cal < 35.0:
            _add("P1", "LOW_MFU", f"Low E2E MFU ({mfu_pk:.1f}% peak / {mfu_cal:.1f}% of calibrated GEMM)",
                 f"Effective useful={st.get('eff_useful_tflops')} TFLOPS, executed={st.get('eff_executed_tflops')} TFLOPS. Workload is dominated by memory-bound attention/norms/recompute or launch overhead.")
        phases_pct = st.get("phases_pct", {})
        recomp_pct = float(phases_pct.get("recompute_total", 0.0))
        if recomp_pct >= 18.0:
            _add("P1", "RECOMPUTE", f"Activation checkpoint recomputation takes {recomp_pct:.1f}% of step time",
                 f"recompute={st.get('phases_ms', {}).get('recompute_total')} ms; check if VRAM headroom allows relaxing checkpoint scope or excluding o_proj.")
        opt_pct = float(phases_pct.get("optimizer_step", 0.0))
        if opt_pct >= 12.0:
            _add("P1", "OPTIMIZER", f"Optimizer step takes {opt_pct:.1f}% of E2E step ({st.get('phases_ms', {}).get('optimizer_step')} ms)",
                 "Verify R22_MUON_GROUP_SIZE=4 batched NS5 and PCIe H2D/D2H dual-stream overlap.")

    ddp = e2e.get("distributed", {})
    if ddp and ddp.get("enabled"):
        ar_pct = float(ddp.get("allreduce_pct_of_step", 0.0) or 0.0)
        if ar_pct >= 15.0:
            _add(
                "P1",
                "DDP_COMM",
                f"DDP AllReduce takes {ar_pct:.1f}% of step ({ddp.get('allreduce_ms_median')} ms)",
                f"world_size={ddp.get('world_size')}, payload={ddp.get('mib_reduced_per_step')} MiB, "
                f"algbw={ddp.get('algbw_gbs')} GB/s, busbw={ddp.get('busbw_gbs')} GB/s, bucket={ddp.get('bucket_mb')} MiB. "
                "Consider increasing grad_accum per GPU or tuning --ddp-bucket-mb / NCCL_P2P_LEVEL.",
            )
        skew = float(ddp.get("straggler_skew_pct", 0.0) or 0.0)
        if skew >= 8.0:
            _add(
                "P1",
                "DDP_SKEW",
                f"Multi-GPU straggler skew detected ({skew:.1f}% spread across ranks)",
                f"step_ms min={ddp.get('step_ms_min')} ms vs max={ddp.get('step_ms_max')} ms across {ddp.get('world_size')} ranks. "
                "Inspect per-rank SM clock, thermal throttling, and CPU/PCIe NUMA affinity.",
            )

    vram = e2e.get("vram", {})
    if vram:
        hr = float(vram.get("headroom_mib", 99999.0))
        if hr < 1536.0:
            _add("P0", "VRAM_TIGHT", f"Tight VRAM headroom ({hr:.0f} MiB remaining)",
                 f"Allocated={vram.get('step_peak_allocated_mib')} MiB, Reserved={vram.get('step_peak_reserved_mib')} MiB, Driver={vram.get('driver_used_mib')} MiB.")
        frag = float(vram.get("allocator_frag_pct", 0.0))
        if frag >= 18.0:
            _add("P2", "VRAM_FRAG", f"High PyTorch allocator fragmentation ({frag:.1f}% / {vram.get('allocator_frag_mib')} MiB)",
                 "Consider PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True.")
        astats = vram.get("allocator_stats") or {}
        retries = int(astats.get("num_alloc_retries_delta", 0) or 0)
        if retries > 0:
            _add("P0", "ALLOC_RETRY", f"CUDA allocator triggered {retries} synchronous retry/reclaim storm(s) during timed steps",
                 f"per_step={astats.get('alloc_retries_per_step')}, seg_alloc={astats.get('segment_alloc_per_step')}, seg_free={astats.get('segment_free_per_step')}, alloc_conf={astats.get('alloc_conf')}.")

    # 5) Triton Over-Fusion flags
    tk = report.get("triton_kernels", [])
    smem_fail = [k for k in tk if k.get("sm120_smem_overflow")]
    spills = [
        k for k in tk
        if (k.get("ptx_local_ops", -1) > 0)
        or (k.get("n_spills", 0) > 0 and k.get("ptx_local_ops", -1) != 0)
    ]
    if smem_fail:
        _add("P0", "TRITON_SM120", f"{len(smem_fail)} Triton kernel(s) exceed SM120 99 KiB SMEM limit!",
             ", ".join(f"{k['symbol']}({k['shared_bytes']//1024}KiB)" for k in smem_fail[:4]))
    if spills:
        _add("P1", "TRITON_SPILLS", f"{len(spills)} Triton kernel(s) have register spills to local memory",
             ", ".join(f"{k['symbol']}(spills={k['n_spills']},regs={k['n_regs']})" for k in spills[:4]))

    # 6) Key Operator A/B insights
    lm_ab = report.get("landmark", {}).get("ab_comparisons", {})
    rt_sp = lm_ab.get("route_tile_64_vs_16_attn_speedup_x")
    if rt_sp is not None and rt_sp > 1.15:
        _add("P2", "LANDMARK_AB", f"LANDMARK_REMOTE_ROUTE_TILE=64 beats tile=16 by {rt_sp:.2f}x on remote sparse attn",
             f"Router speedup={lm_ab.get('route_tile_64_vs_16_router_speedup_x')}x; confirms 4x gather amplification elimination.")
    bo_sp = lm_ab.get("block_only_vs_hisa_fb_speedup_x")
    if bo_sp is not None and bo_sp > 1.05:
        _add("P2", "HISA_AB", f"Block-only sparse Landmark (top_k=0) beats HISA token-masking by {bo_sp:.2f}x",
             "Avoids uncompacted block masked-load overhead & Stage 2 token top-k sorting.")

    sev_rank = {"P0": 0, "P1": 1, "P2": 2}
    findings.sort(key=lambda f: sev_rank.get(f["severity"], 9))
    return findings


# ===========================================================================
# 9. Human-Readable Report Formatter
# ===========================================================================

def _fmt_bench_table(rows: list[dict[str, Any]]) -> list[str]:
    if not rows:
        return ["  (no benchmarks recorded)"]
    hdr = f"  {'Benchmark':<52} {'Med ms':>8} {'P90 ms':>8} {'TFLOPS':>7} {'MFU%':>6} {'BW GB/s':>8} {'BW%':>6} {'Bound':>11} {'VRAM+MiB':>9}"
    lines = [hdr, "  " + "-" * (len(hdr) - 2)]
    for b in rows:
        tf_s = f"{b.get('eff_tflops', 0):.1f}" if b.get("eff_tflops", 0) > 0 else "-"
        mfu_s = f"{b.get('mfu_peak_pct', 0):.1f}%" if b.get("mfu_peak_pct", 0) > 0 else "-"
        bw_s = f"{b.get('eff_bw_gbs', 0):.1f}" if b.get("eff_bw_gbs", 0) > 0 else "-"
        bwp_s = f"{b.get('peak_bw_pct', 0):.1f}%" if b.get("peak_bw_pct", 0) > 0 else "-"
        lines.append(
            f"  {b['name'][:52]:<52} {b['median_ms']:>8.3f} {b['p90_ms']:>8.3f} "
            f"{tf_s:>7} {mfu_s:>6} {bw_s:>8} {bwp_s:>6} {str(b.get('bound', '-')):>11} {b.get('peak_vram_delta_mib', 0):>9.1f}"
        )
    return lines


def _fmt_parity(rows: list[dict[str, Any]]) -> list[str]:
    if not rows:
        return []
    lines = ["  Numerical Parity Gates:"]
    for p in rows:
        tag = "PASS" if p.get("passed") else "FAIL"
        if "reason" in p:
            lines.append(f"    [{tag}] {p['label']}: {p['reason']}")
        else:
            lines.append(
                f"    [{tag}] {p['label']:<44} max_abs={p['max_abs_err']:.5f}  "
                f"rel_l2={p['rel_l2_err']:.5f}  cos={p['cos_sim']:.6f}"
            )
    return lines


def format_report(report: dict[str, Any]) -> str:
    lines: list[str] = []
    bar = "=" * 116
    sub = "-" * 116
    gpu = report["gpu"]
    lines.append(bar)
    lines.append("  END-TO-END TRAINING ANATOMY, REAL HARDWARE UTILIZATION & DEEP OPERATOR PROFILER")
    lines.append(bar)
    lines.append(
        f"  GPU        : {gpu['name']} (CC {gpu['cc_major']}.{gpu['cc_minor']}, {gpu['sm_count']} SMs, "
        f"{gpu['vram_gib']:.1f} GiB VRAM, TDP {gpu.get('tdp_w', 0):.0f}W)"
    )
    fp8_f16_s = (
        f" | FP8(F16)={gpu.get('peak_fp8_f16_tflops', 0):.1f} TF"
        if float(gpu.get("peak_fp8_f16_tflops") or 0.0) > float(gpu.get("peak_fp8_tflops") or 0.0)
        else ""
    )
    lines.append(
        f"  Datasheet  : Peak BW={gpu['peak_bw_gbs']:.0f} GB/s | BF16={gpu.get('peak_bf16_tflops', 0):.1f} TF | "
        f"FP16={gpu.get('peak_fp16_tflops', 0):.1f} TF | FP8(F32)={gpu.get('peak_fp8_tflops', 0):.1f} TF{fp8_f16_s} | "
        f"SMEM/CTA={gpu['max_smem_per_cta'] // 1024} KiB"
    )
    lines.append(
        f"  Runtime    : Python {report['meta'].get('python')} | PyTorch {report['meta'].get('torch')} | "
        f"CUDA {report['meta'].get('cuda')} | Triton {report['meta'].get('triton')} | dtype={report['meta'].get('dtype')}"
    )

    # [0] Hardware Empirical Micro-Calibration
    calib = report.get("calibration", {})
    if calib:
        lines.append("\n[0] HARDWARE EMPIRICAL MICRO-CALIBRATION (TRUE HARDWARE CEILINGS)")
        lines.append(sub)
        lines.append(
            f"  HBM Streaming Copy : {calib.get('hbm_bw_gbs', 0)} GB/s "
            f"({calib.get('hbm_bw_pct_of_peak', 0)}% of {gpu['peak_bw_gbs']:.0f} GB/s datasheet)"
        )
        lines.append(
            f"  Dense GEMM 4096^3  : {calib.get('gemm_tflops', 0)} TFLOPS ({calib.get('dtype')}, "
            f"{calib.get('gemm_pct_of_peak', 0)}% of datasheet) | TF32/FP32={calib.get('gemm_fp32_tf32_tflops', 0)} TFLOPS"
        )
        if calib.get("gemm_fp8_f32_tflops") or calib.get("gemm_fp8_f16_tflops"):
            fp8_parts = []
            if calib.get("gemm_fp8_f32_tflops"):
                fp8_parts.append(
                    f"FP8-F32={calib.get('gemm_fp8_f32_tflops')} TF ({calib.get('gemm_fp8_f32_pct_of_peak', 0)}%)"
                )
            if calib.get("gemm_fp8_f16_tflops"):
                fp8_parts.append(
                    f"FP8-F16={calib.get('gemm_fp8_f16_tflops')} TF ({calib.get('gemm_fp8_f16_pct_of_peak', 0)}%)"
                )
            lines.append("  Dense FP8 4096^3   : " + " | ".join(fp8_parts))
        lines.append(
            f"  PCIe Pinned BW     : H2D={calib.get('pcie_h2d_gbs', 0)} GB/s ({calib.get('pcie_h2d_pct_of_link', 0)}% link) | "
            f"D2H={calib.get('pcie_d2h_gbs', 0)} GB/s"
        )
        lines.append(f"  CUDA Launch Floor  : {calib.get('kernel_launch_us', 0)} us / tiny kernel")
        for e in calib.get("errors", []):
            lines.append(f"  [ERROR] {e}")

    # [1] Environment & Full-Stack Backends
    env = report.get("env", {})
    lines.append("\n[1] ENVIRONMENT, OVERLAY & BACKEND STACK")
    lines.append(sub)
    lines.append(f"  Overlay bundled fallback : {env.get('overlay_has_bundled_fallback')} (collision={env.get('overlay_shadow_collision_detected')})")
    if env.get("overlay_shadow_note"):
        lines.append(f"  Overlay note             : {env['overlay_shadow_note']}")
    backends = env.get("backends", {})
    if backends:
        b_tags = []
        for k, v in backends.items():
            mark = "OK" if v.get("available") else "NO"
            ver = f"({v['version']})" if v.get("version") else ""
            b_tags.append(f"{k}:{mark}{ver}")
        lines.append("  Backends                 : " + " | ".join(b_tags))

    # [2] End-to-End Training Step Anatomy
    e2e = report.get("e2e", {})
    if e2e and e2e.get("status") != "skipped":
        cfg = e2e.get("config", {})
        st = e2e.get("step_timing", {})
        fl = e2e.get("flops_model", {})
        lines.append("\n[2] END-TO-END TRAINING STEP ANATOMY [MEASURED]")
        lines.append(sub)
        lines.append(
            f"  Model    : mixer={cfg.get('mixer')} | L={cfg.get('n_layer')} (lin={fl.get('n_linear_layers')}, mla={fl.get('n_mla_layers')}) | "
            f"D={cfg.get('n_embd')} H={cfg.get('n_head')} | params={cfg.get('total_params_m')}M | prec={cfg.get('effective_precision')}"
        )
        loop_lbl = (
            f"umolt=enc{cfg.get('umolt_encoder_layers')}x{cfg.get('umolt_num_loops')}"
            f"(detach={cfg.get('umolt_detach_loop_feedback')},w={cfg.get('umolt_loop_loss_weights')})"
            if cfg.get("umolt_enabled")
            else f"loops={cfg.get('loop_steps')}"
        )
        lines.append(
            f"  Context  : B={cfg.get('batch_size')} | chunk={cfg.get('seq_len')} (real={cfg.get('real_seq_len')}) x "
            f"{cfg.get('logical_chunks')} chunks = {cfg.get('logical_context_size')} | {loop_lbl} | "
            f"ckpt={cfg.get('checkpoint_mode')} | mtp={cfg.get('mtp_enabled')} | top_k={cfg.get('hisa_top_k')} tile={cfg.get('route_tile')}"
        )
        lines.append(
            f"  Stack    : loss={cfg.get('loss_backend')} | optim={cfg.get('optimizer')} | "
            f"fused_mlp={cfg.get('fused_mlp_enabled')} | gdn2_fuse_in_norm={cfg.get('gdn2_fuse_in_norm')}"
        )
        ddp = e2e.get("distributed", {})
        if ddp and ddp.get("enabled"):
            lines.append(
                f"  World    : DDP world_size={ddp.get('world_size')} ({ddp.get('backend')}, bucket={ddp.get('bucket_mb')} MiB) | "
                f"per-GPU GA={cfg.get('grad_accum')} -> global GA={cfg.get('global_grad_accum')} | "
                f"global_batch={cfg.get('effective_batch_tokens')} tok/step"
            )
        dp = e2e.get("data_pipeline", {})
        if dp:
            if dp.get("mode") == "real_sbstruct1":
                lines.append(
                    f"  Data     : REAL SBSTRUCT1 ({dp.get('records_indexed')} docs, tok={dp.get('tokenizer_sha256')}) | "
                    f"wait={dp.get('data_wait_ms_per_step', 0)} ms/step ({dp.get('data_wait_pct_of_step', 0)}% of step, "
                    f"chunk_med={dp.get('chunk_wait_ms_median', 0)} ms)"
                )
            else:
                lines.append("  Data     : synthetic pinned batches (pass --real-data for live ModelScope SBSTRUCT1 + tokenizer)")
        if st:
            lines.append(
                f"  Step     : {st.get('step_ms_median')} ms/step | {st.get('model_tok_per_s')} model tok/s/GPU "
                f"({st.get('real_tok_per_s')} real tok/s/GPU)"
                if (ddp and ddp.get("enabled"))
                else f"  Step     : {st.get('step_ms_median')} ms/step | {st.get('model_tok_per_s')} model tok/s "
                f"({st.get('real_tok_per_s')} real tok/s)"
            )
            if ddp and ddp.get("enabled"):
                lines.append(
                    f"  Cluster  : {st.get('cluster_model_tok_per_s')} model tok/s ({st.get('cluster_real_tok_per_s')} real tok/s) | "
                    f"Useful={st.get('cluster_eff_useful_tflops')} TFLOPS (global_step={st.get('global_step_ms_median')} ms, "
                    f"skew={ddp.get('straggler_skew_pct')}%) | AllReduce={ddp.get('allreduce_ms_median')} ms "
                    f"({ddp.get('allreduce_pct_of_step')}%, payload={ddp.get('mib_reduced_per_step')} MiB, "
                    f"algbw={ddp.get('algbw_gbs')} GB/s, busbw={ddp.get('busbw_gbs')} GB/s)"
                )
            peak_den = st.get("mixed_peak_tflops")
            cal_den = st.get("mixed_calib_tflops")
            peak_lbl = f"mixed_peak={peak_den} TF" if peak_den else "datasheet"
            cal_lbl = f"mixed_calib={cal_den} TF" if cal_den else "calibrated GEMM"
            lines.append(
                f"  MFU/HFU  : Useful={st.get('eff_useful_tflops')} TFLOPS => MFU={st.get('e2e_mfu_peak_pct')}% ({peak_lbl}) "
                f"/ {st.get('e2e_mfu_calib_pct')}% ({cal_lbl}) | Executed(w/recomp)={st.get('eff_executed_tflops')} TF "
                f"(HFU={st.get('e2e_hfu_peak_pct')}%, recomp FLOPs=+{fl.get('recompute_overhead_pct', 0)}%)"
            )
            pmix = st.get("useful_share_by_precision_pct") or {}
            if pmix:
                mix_s = ", ".join(f"{k}={v}%" for k, v in pmix.items())
                ref_parts = []
                if st.get("ref_bf16_peak_mfu_pct"):
                    ref_parts.append(f"pure-BF16={st['ref_bf16_peak_mfu_pct']}%")
                if st.get("ref_fp8_f32_peak_mfu_pct"):
                    ref_parts.append(f"pure-FP8F32={st['ref_fp8_f32_peak_mfu_pct']}%")
                if st.get("ref_fp8_f16_peak_mfu_pct"):
                    ref_parts.append(f"pure-FP8F16={st['ref_fp8_f16_peak_mfu_pct']}%")
                ref_s = f" | Ref MFU: {', '.join(ref_parts)}" if ref_parts else ""
                lines.append(f"  PrecMix  : {mix_s}{ref_s}")
            p_ms = st.get("phases_ms", {})
            p_pct = st.get("phases_pct", {})
            lines.append("\n  Phase Breakdown (CUDA Events, forward vs checkpoint-recompute separated):")
            phase_order = [
                ("h2d", "H2D Batch Copy"),
                ("embed_norm_landmark_fwd", "Embed / Landmark Aug / ln_f (Fwd)"),
                ("linear_attn_fwd", "Linear Attention (Fwd)"),
                ("mla_attn_fwd", "MLA + Landmark/HISA (Fwd)"),
                ("mlp_fwd", "MLP (Fwd)"),
                ("mtp_fwd", "MTP Block (Fwd)"),
                ("loss_ce_fwd", "LM Head + CE Loss (Fwd)"),
                ("recompute_linear_attn", "Checkpoint Recompute: Linear Attn"),
                ("recompute_mla_attn", "Checkpoint Recompute: MLA"),
                ("recompute_mlp", "Checkpoint Recompute: MLP"),
                ("trunk_bwd_net", "Backward Net (excl. Recompute)"),
                ("ddp_allreduce", "DDP AllReduce (NCCL Grads + Sync)"),
                ("grad_clip_scale", "Grad Clip & Scale"),
                ("optimizer_step", "Optimizer Step (Muon + Aux)"),
            ]
            lines.append(f"  {'Phase':<38} {'Time (ms)':>10} {'Share %':>9}")
            lines.append("  " + "-" * 60)
            for k, label in phase_order:
                if k in p_ms:
                    lines.append(f"  {label:<38} {p_ms[k]:>10.2f} {p_pct.get(k, 0.0):>8.1f}%")
            if e2e.get("per_chunk_ms"):
                lines.append("\n  Per-Logical-Chunk Cost (Local Chunk 0 vs Remote Prefix Chunks 1+):")
                for c in e2e["per_chunk_ms"]:
                    lines.append(f"    Chunk {c['chunk_idx']} ({c['role']:<22}) : {c['median_ms']:>8.2f} ms")
            if ddp and ddp.get("enabled") and ddp.get("ranks"):
                lines.append("\n  Per-Rank Multi-GPU Telemetry (Straggler / Thermal / VRAM Audit):")
                lines.append(
                    f"    {'Rank':>4} {'GPU':>4} {'Step ms':>9} {'AllRed ms':>10} {'Opt ms':>8} "
                    f"{'Alloc MiB':>10} {'Drv MiB':>9} {'SM MHz':>8} {'Power W':>8} {'Temp C':>7}"
                )
                lines.append("    " + "-" * 86)
                for r in ddp["ranks"]:
                    drv_s = f"{r['driver_used_mib']:.0f}" if r.get("driver_used_mib") is not None else "-"
                    clk_s = f"{r['sm_clock_mean_mhz']:.0f}" if r.get("sm_clock_mean_mhz") is not None else "-"
                    pw_s = f"{r['power_mean_w']:.0f}" if r.get("power_mean_w") is not None else "-"
                    tmp_s = f"{r['temp_max_c']:.0f}" if r.get("temp_max_c") is not None else "-"
                    lines.append(
                        f"    {int(r['rank']):>4d} {int(r.get('nvml_device_index', r['local_rank'])):>4d} "
                        f"{float(r['step_ms_median']):>9.2f} {float(r['ddp_allreduce_ms']):>10.2f} "
                        f"{float(r['optimizer_step_ms']):>8.2f} {float(r['peak_alloc_mib']):>10.1f} "
                        f"{drv_s:>9} {clk_s:>8} {pw_s:>8} {tmp_s:>7}"
                    )
            proj = e2e.get("projected_32l", {})
            if proj.get("is_projected"):
                lines.append(
                    f"\n  [PROJECTED 32L from {proj['source_layers']}L x {proj['scale_factor']}]: "
                    f"~{proj['projected_step_ms']} ms/step | ~{proj['projected_model_tok_per_s']} model tok/s "
                    f"(~{proj['projected_real_tok_per_s']} real tok/s)"
                )

        # Real CUPTI Hardware Anatomy
        cupti = e2e.get("cupti", {})
        if cupti:
            lines.append("\n  [2A] REAL CUPTI HARDWARE EXECUTION ANATOMY (1 Clean Steady-State Step):")
            lines.append(
                f"    Wall={cupti.get('wall_ms')} ms | GPU Merged Busy={cupti.get('gpu_merged_busy_ms')} ms "
                f"({cupti.get('gpu_active_pct')}% ACTIVE) | CPU/Launch Bubble={cupti.get('cpu_bubble_pct')}%"
            )
            lines.append(
                f"    Sum Kernel Time={cupti.get('sum_kernel_ms')} ms | Multi-Stream Overlap={cupti.get('stream_overlap_ratio')}x | "
                f"Launches={cupti.get('total_kernel_launches')} | Avg={cupti.get('avg_kernel_us')} us | "
                f"Micro(<10us)={cupti.get('micro_kernel_lt10us_pct')}%"
            )
            if cupti.get("categories"):
                lines.append(f"    {'Kernel Family':<18} {'GPU ms':>10} {'Share %':>9} {'Calls':>8}")
                lines.append("    " + "-" * 48)
                for c in cupti["categories"]:
                    lines.append(f"    {c['category']:<18} {c['total_ms']:>10.2f} {c['share_pct']:>8.1f}% {c['calls']:>8d}")
            if cupti.get("top_kernels"):
                lines.append(f"\n    Top-{min(15, len(cupti['top_kernels']))} Hottest CUDA Kernels:")
                lines.append(f"    {'Kernel':<58} {'Cat':<13} {'Calls':>6} {'Tot ms':>8} {'Share':>6} {'Avg us':>8}")
                lines.append("    " + "-" * 104)
                for k in cupti["top_kernels"][:15]:
                    lines.append(
                        f"    {k['name'][:58]:<58} {k['category']:<13} {k['calls']:>6d} "
                        f"{k['total_ms']:>8.2f} {k['share_pct']:>5.1f}% {k['avg_us']:>8.1f}"
                    )

        # Live NVML Telemetry
        nvml = e2e.get("nvml", {})
        if nvml:
            lines.append(f"\n  [2B] LIVE NVML HARDWARE TELEMETRY (backend={nvml.get('backend')}, samples={nvml.get('samples', 0)}):")
            if nvml.get("samples", 0) > 0:
                sm = nvml.get("sm_util_pct", {})
                mem = nvml.get("mem_util_pct", {})
                pw = nvml.get("power_w", {})
                clk = nvml.get("sm_clock_mhz", {})
                tmp = nvml.get("temp_c", {})
                lines.append(
                    f"    SM Util    : mean={sm.get('mean')}% (p50={sm.get('p50')}%, max={sm.get('max')}%) | "
                    f"HBM Ctrl Util: mean={mem.get('mean')}% (max={mem.get('max')}%)"
                )
                lines.append(
                    f"    Power      : mean={pw.get('mean')}W / limit={nvml.get('power_limit_w')}W ({nvml.get('power_tdp_pct')}% TDP, max={pw.get('max')}W)"
                )
                lines.append(
                    f"    Clocks/Tmp : SM={clk.get('mean')} MHz ({nvml.get('sm_clock_pct_of_max')}% of max {nvml.get('max_sm_clock_mhz')} MHz) | "
                    f"Temp mean={tmp.get('mean')}C (max={tmp.get('max')}C) | Throttling={nvml.get('throttle_events') or 'None'}"
                )
            elif nvml.get("error"):
                lines.append(f"    (NVML unavailable: {nvml['error']})")

        # Real VRAM Anatomy
        vram = e2e.get("vram", {})
        if vram:
            lines.append("\n  [2C] REAL VRAM ANATOMY (PyTorch Allocator + Driver Overhead + Autograd Saved Tensors):")
            lines.append(
                f"    Static     : Weights={vram.get('weights_mib')} MiB | Grads={vram.get('grads_mib')} MiB | "
                f"Optim(GPU)={vram.get('optim_gpu_state_mib')} MiB | Optim(Pinned Host)={vram.get('optim_pinned_host_mib')} MiB"
            )
            lines.append(
                f"    Step Peak  : FwdPeak={vram.get('fwd_peak_alloc_mib')} MiB | BwdPeak={vram.get('bwd_peak_alloc_mib')} MiB | "
                f"Allocated={vram.get('step_peak_allocated_mib')} MiB | Reserved={vram.get('step_peak_reserved_mib')} MiB "
                f"(Frag={vram.get('allocator_frag_mib')} MiB / {vram.get('allocator_frag_pct')}%)"
            )
            lines.append(
                f"    Driver     : DriverUsed={vram.get('driver_used_mib')} MiB | DriverOverhead={vram.get('driver_overhead_mib')} MiB | "
                f"Headroom={vram.get('headroom_mib')} MiB / {vram.get('total_vram_mib')} MiB"
            )
        sv = e2e.get("saved_tensors", {})
        if sv:
            lines.append(
                f"    SavedAct   : Chunk0 unique={sv.get('unique_cuda_storages_chunk0')} storages, "
                f"total={sv.get('total_saved_mib')} MiB ([PROJECTED 32L] ~{sv.get('projected_32l_saved_gib')} GiB)"
            )
            for t in sv.get("top_storages", [])[:6]:
                lines.append(f"      - shape={str(t['shape']):<28} dtype={t['dtype']:<10} {t['mib']:>8.2f} MiB")

        astats = (vram.get("allocator_stats") or {}) if vram else {}
        hh = e2e.get("host_health") or {}
        cuda_apis = cupti.get("cuda_api_summary") or [] if cupti else []
        idle_gaps = cupti.get("idle_gaps") or {} if cupti else {}
        if astats or hh or cuda_apis or idle_gaps.get("count_gt_1ms", 0):
            lines.append("\n  [2D] ALLOCATOR CHURN, CUPTI CPU RUNTIME API, GPU IDLE GAPS & HOST HEALTH:")
            if astats:
                lines.append(
                    f"    Allocator  : conf={astats.get('alloc_conf')} | retries_delta={astats.get('num_alloc_retries_delta')} "
                    f"(per_step={astats.get('alloc_retries_per_step')}, total={astats.get('num_alloc_retries_total')}) | "
                    f"seg_alloc={astats.get('segment_alloc_per_step')} seg_free={astats.get('segment_free_per_step')} | "
                    f"inactive_split_peak={astats.get('inactive_split_bytes_peak_mib')} MiB ({astats.get('inactive_split_count_peak')})"
                )
            if hh:
                mi = hh.get("meminfo_mib") or {}
                lines.append(
                    f"    Host/GC    : cpu_bench={hh.get('cpu_microbench_ms')} ms | "
                    f"cgroup_throttled={hh.get('cgroup_nr_throttled_delta', 'n/a')} ({hh.get('cgroup_throttled_ms_delta', 'n/a')} ms) | "
                    f"host_cpu_busy={hh.get('host_cpu_busy_pct', 'n/a')}% steal={hh.get('host_cpu_steal_pct', 'n/a')}% | "
                    f"gc_delta={hh.get('gc_collections_delta')} ({hh.get('gc_pause_ms')} ms) | "
                    f"ram_avail={mi.get('mem_avail_mib', 'n/a')} MiB mlocked={mi.get('mlocked_mib', 'n/a')} MiB"
                )
            if idle_gaps.get("count_gt_1ms", 0) > 0:
                lines.append(
                    f"    Idle Gaps  : >1ms={idle_gaps.get('count_gt_1ms')} (>10ms={idle_gaps.get('count_gt_10ms')}), "
                    f"sum={idle_gaps.get('total_gt_1ms_ms')} ms | Top gaps:"
                )
                for g in (idle_gaps.get("top_gaps") or [])[:6]:
                    lines.append(
                        f"      - t={g['offset_ms']:>7.1f}ms gap={g['gap_ms']:>7.2f}ms | {g['before_kernel'][:36]} -> {g['after_kernel'][:36]}"
                    )
            if cuda_apis:
                lines.append("    CUDA APIs  : " + " | ".join(
                    f"{a['name']}={a['total_ms']:.1f}ms({a['calls']}x,max={a['max_us']:.0f}us)"
                    for a in cuda_apis[:6]
                ))

        if e2e.get("runtime_counters"):
            lines.append(f"  Runtime Counters (Fail-Closed Check): {json.dumps(e2e['runtime_counters'])}")
        for e in e2e.get("errors", []):
            lines.append(f"  [ERROR] {e}")

    # [3] - [8] Deep Operator Suites
    suite_titles = [
        ("gdn2", "[3] GDN-2 DEEP OPERATOR & PARITY SUITE"),
        ("kda_norm_rope", "[4] KDA + TRITON RMSNORM + TRITON ROPE SUITE"),
        ("landmark", "[5] LANDMARK / HISA / BLOCK-SPARSE MLA SUITE"),
        ("loss_mtp", "[6] LOSS (CUTCE / LIGER / CHUNKED CE) & MTP SUITE"),
        ("optimizer", "[7] OPTIMIZER SUITE (MUON BATCHED NS5 GROUP=1 VS 4 & PCIE OVERLAP)"),
        ("te_fp8", "[8] TRANSFORMER ENGINE FP8 VS BF16 BIG-TICKET GEMM SUITE"),
    ]
    for skey, title in suite_titles:
        sdata = report.get(skey)
        if not sdata or sdata.get("status") == "skipped":
            if sdata and sdata.get("reason"):
                lines.append(f"\n{title}")
                lines.append(sub)
                lines.append(f"  SKIPPED: {sdata['reason']}")
            continue
        lines.append(f"\n{title}")
        lines.append(sub)
        lines.extend(_fmt_bench_table(sdata.get("benchmarks", [])))
        if sdata.get("ab_comparisons"):
            lines.append(f"  A/B Speedups: {json.dumps(sdata['ab_comparisons'])}")
        if sdata.get("speedups"):
            lines.append(f"  Speedups    : {json.dumps(sdata['speedups'])}")
        if sdata.get("unified_comparison"):
            uc = sdata["unified_comparison"]
            if "local_speedup_x" in uc:
                lines.append(f"  LANDMARK_MLA_UNIFIED local speedup: {uc['local_speedup_x']}x")
            if "local_unified_1_error" in uc:
                lines.append(f"  [WARN] unified=1 local error : {uc['local_unified_1_error']}")
            if "remote_unified_1_error" in uc:
                lines.append(f"  [WARN] unified=1 remote error: {uc['remote_unified_1_error']}")
        if sdata.get("saved_tensors"):
            sv = sdata["saved_tensors"]
            lines.append(
                f"  Single-layer saved_tensors: {sv.get('total_saved_mib')} MiB "
                f"([PROJECTED 24L] {sv.get('projected_24_layers_gib')} GiB)"
            )
        lines.extend(_fmt_parity(sdata.get("parity", [])))
        for e in sdata.get("errors", []):
            lines.append(f"  [ERROR] {e}")

    # [9] Expanded Triton Over-Fusion Inspector
    tk = report.get("triton_kernels", [])
    lines.append(f"\n[9] EXPANDED TRITON OVER-FUSION & SM120 OCCUPANCY INSPECTOR ({len(tk)} compiled kernels)")
    lines.append(sub)
    if tk:
        hdr = f"  {'Module:Symbol':<48} {'Regs':>5} {'Spill':>5} {'SMEM B':>8} {'W':>2} {'St':>2} {'ActOcc%':>8} {'SM120%':>7}  Flags"
        lines.append(hdr)
        lines.append("  " + "-" * (len(hdr) - 2))
        for k in tk:
            ms = f"{k['module'].split('.')[-1]}:{k['symbol']}"[:48]
            fl_s = ",".join(k["flags"]) if k["flags"] else "OK"
            lines.append(
                f"  {ms:<48} {k['n_regs']:>5d} {k['n_spills']:>5d} {k['shared_bytes']:>8d} "
                f"{k['num_warps']:>2d} {k['num_stages']:>2d} {k['active_occ_pct']:>7.1f}% "
                f"{k['sm120_occ_pct']:>6.1f}%  {fl_s}"
            )
    else:
        lines.append("  (no compiled Triton kernels found in cache)")

    # [10] Automated Top-N Bottleneck Diagnosis
    diag_list = report.get("diagnosis", [])
    lines.append(f"\n[10] AUTOMATED TOP-{len(diag_list)} BOTTLENECK DIAGNOSIS")
    lines.append(sub)
    if diag_list:
        for idx, d in enumerate(diag_list, 1):
            lines.append(f"  {idx:2d}. [{d['severity']}][{d['area']}] {d['title']}")
            lines.append(f"      -> {d['detail']}")
    else:
        lines.append("  No critical bottlenecks or contract violations flagged.")

    lines.append(bar)
    return "\n".join(lines)


# ===========================================================================
# 10. CPU-Safe --dry-run-check Self-Verification
# ===========================================================================

def run_dry_run_check(repo_root: Path) -> int:
    """Verify pure-Python math, occupancy, CUPTI union, Roofline, diagnosis & overlay without GPU."""
    print("[dry-run-check] Verifying pure-Python profiler internals & repo overlays (no CUDA required)...")

    # 1) Occupancy model checks
    occ_ok = compute_occupancy(SM120_REF, n_regs=64, shared_bytes=32768, num_warps=4)
    assert occ_ok["active_ctas"] > 0 and not occ_ok["smem_overflow"], f"Unexpected SM120 occ: {occ_ok}"
    occ_fail = compute_occupancy(SM120_REF, n_regs=64, shared_bytes=120000, num_warps=4)
    assert occ_fail["smem_overflow"] and occ_fail["occ_eff_pct"] == 0.0, f"SMEM overflow failed: {occ_fail}"

    # 2) CUPTI interval union math + mock Kineto & FunctionEvent parser checks
    merged, indiv, span = merge_intervals([(0.0, 10.0), (5.0, 15.0), (20.0, 30.0)])
    assert abs(merged - 25.0) < 1e-6 and abs(indiv - 30.0) < 1e-6 and abs(span - 30.0) < 1e-6
    assert abs((indiv / merged) - 1.2) < 1e-6  # 1.2x multi-stream overlap

    class _MockKinetoEv:
        def __init__(self, name, dev, start_ns, dur_ns):
            self._n, self._d, self._s, self._dur = name, dev, start_ns, dur_ns
        def name(self): return self._n
        def device_type(self): return self._d
        def start_ns(self): return self._s
        def duration_ns(self): return self._dur

    mock_prof = SimpleNamespace(
        profiler=SimpleNamespace(
            kineto_results=SimpleNamespace(
                events=lambda: [
                    _MockKinetoEv("cudaLaunchKernel", "DeviceType.CPU", 0, 5_000_000),
                    _MockKinetoEv("sm120_gemm_bf16", "DeviceType.CUDA", 10_000_000, 20_000_000),
                    _MockKinetoEv("chunk_gdn2_fwd", "DeviceType.CUDA", 20_000_000, 20_000_000),
                    _MockKinetoEv("_hisa_merge_fwd_kernel", "DeviceType.CUDA", 50_000_000, 5_000_000),
                ]
            )
        )
    )
    parsed = _parse_cupti_profiler(mock_prof, wall_ms=50.0)  # 50 ms wall
    assert parsed["exact_interval_union"] is True
    assert parsed["total_kernel_launches"] == 3
    assert abs(parsed["gpu_merged_busy_ms"] - 35.0) < 1e-3  # [10,40]=30ms + [50,55]=5ms = 35ms
    assert abs(parsed["stream_overlap_ratio"] - (45.0 / 35.0)) < 1e-2
    assert parsed["gpu_active_pct"] == 70.0 and parsed["cpu_bubble_pct"] == 30.0
    assert parsed["cuda_api_summary"] and parsed["cuda_api_summary"][0]["name"] == "cudaLaunchKernel"
    assert parsed["idle_gaps"]["count_gt_1ms"] == 1 and abs(parsed["idle_gaps"]["top_gaps"][0]["gap_ms"] - 10.0) < 1e-2

    # 3) Roofline classifier & kernel categorizer
    assert classify_roofline(eff_tflops=150.0, eff_bw_gbs=500.0, peak_tflops=200.0, peak_bw_gbs=1800.0, ai_flops_per_byte=300.0, med_ms=2.0) == "COMPUTE"
    assert classify_roofline(eff_tflops=5.0, eff_bw_gbs=1200.0, peak_tflops=200.0, peak_bw_gbs=1800.0, ai_flops_per_byte=4.0, med_ms=1.5) == "MEM"
    assert classify_roofline(eff_tflops=1.0, eff_bw_gbs=50.0, peak_tflops=200.0, peak_bw_gbs=1800.0, ai_flops_per_byte=20.0, med_ms=0.02) == "LAUNCH"
    assert categorize_kernel_name("sm90_xmma_gemm_bf16") == "GEMM_TC"
    assert categorize_kernel_name("ncclDevKernel_AllReduce_Sum_bf16_RING_LL") == "COMM_NCCL"
    assert categorize_kernel_name("_hisa_merge_fwd_kernel") == "MLA_LANDMARK"
    assert categorize_kernel_name("chunk_gdn2_fwd_kernel") == "LINEAR_ATTN"
    assert categorize_kernel_name("cce_lse_forward_kernel") == "LOSS_CUTCE"

    # 4) Analytical FLOPs model check (32-layer production)
    fl = estimate_model_flops_per_step(
        batch_size=1, seq_len=16384, real_seq_len=16128, logical_chunks=4, loop_steps=1,
        n_layer=32, n_embd=1280, n_head=20, vocab_size=65536, mixer="gdn2",
    )
    assert fl["n_linear_layers"] == 24 and fl["n_mla_layers"] == 8 and fl["useful_total_tflops"] > 0

    # 5) Repo overlay check
    env = setup_repo_paths(repo_root)

    # 6) Synthetic end-to-end report + diagnosis + formatting smoke test
    syn_report = {
        "gpu": asdict(SM120_REF),
        "meta": {"python": platform.python_version(), "torch": "dry-run", "cuda": "none", "triton": "none", "dtype": "bfloat16"},
        "calibration": {"hbm_bw_gbs": 1520.0, "hbm_bw_pct_of_peak": 84.8, "gemm_tflops": 182.0, "gemm_pct_of_peak": 86.9, "gemm_fp32_tf32_tflops": 95.0, "pcie_h2d_gbs": 48.0, "pcie_h2d_pct_of_link": 85.7, "pcie_d2h_gbs": 46.5, "kernel_launch_us": 4.2, "dtype": "bfloat16"},
        "env": env,
        "e2e": {
            "status": "ok",
            "config": {"mixer": "gdn2", "n_layer": 16, "n_embd": 1280, "n_head": 20, "batch_size": 1, "seq_len": 16384, "real_seq_len": 16128, "logical_chunks": 2, "logical_context_size": 32768, "loop_steps": 1, "checkpoint_mode": "block", "mtp_enabled": True, "hisa_top_k": 0, "route_tile": 64, "effective_precision": "bf16", "loss_backend": "cut", "optimizer": "r17_pinned_host_muon_adamw", "total_params_m": 420.5},
            "flops_model": fl,
            "step_timing": {
                "step_ms_median": 420.0, "model_tok_per_s": 78019.0, "real_tok_per_s": 76800.0,
                "eff_useful_tflops": 88.5, "eff_executed_tflops": 102.0,
                "e2e_mfu_peak_pct": 42.2, "e2e_mfu_calib_pct": 48.6, "e2e_hfu_peak_pct": 48.7,
                "phases_ms": {"h2d": 1.2, "linear_attn_fwd": 68.0, "mla_attn_fwd": 26.0, "mlp_fwd": 34.0, "loss_ce_fwd": 18.0, "recompute_total": 82.0, "recompute_linear_attn": 82.0, "trunk_bwd_net": 152.0, "grad_clip_scale": 6.8, "optimizer_step": 32.0},
                "phases_pct": {"h2d": 0.3, "linear_attn_fwd": 16.2, "mla_attn_fwd": 6.2, "mlp_fwd": 8.1, "loss_ce_fwd": 4.3, "recompute_total": 19.5, "recompute_linear_attn": 19.5, "trunk_bwd_net": 36.2, "grad_clip_scale": 1.6, "optimizer_step": 7.6},
            },
            "per_chunk_ms": [{"chunk_idx": 0, "role": "local_only", "median_ms": 185.0}, {"chunk_idx": 1, "role": "remote_prefix_16384", "median_ms": 196.0}],
            "projected_32l": {"is_projected": True, "source_layers": 16, "scale_factor": 2.0, "projected_step_ms": 815.0, "projected_model_tok_per_s": 40206.0, "projected_real_tok_per_s": 39578.0},
            "cupti": {"wall_ms": 425.0, "gpu_merged_busy_ms": 374.0, "sum_kernel_ms": 395.0, "gpu_active_pct": 88.0, "cpu_bubble_pct": 12.0, "stream_overlap_ratio": 1.056, "total_kernel_launches": 1420, "avg_kernel_us": 278.2, "micro_kernel_lt10us_pct": 18.4, "categories": [{"category": "GEMM_TC", "total_ms": 190.0, "share_pct": 48.1, "calls": 320}], "top_kernels": [{"name": "sm120_gemm_bf16", "category": "GEMM_TC", "calls": 120, "total_ms": 95.0, "share_pct": 24.1, "avg_us": 791.7}]},
            "nvml": {"backend": "pynvml", "samples": 8, "power_limit_w": 575.0, "max_sm_clock_mhz": 2900, "sm_util_pct": {"mean": 92.0, "p50": 94.0, "max": 99.0}, "mem_util_pct": {"mean": 68.0, "max": 85.0}, "power_w": {"mean": 485.0, "max": 540.0}, "power_tdp_pct": 84.3, "sm_clock_mhz": {"mean": 2760.0}, "sm_clock_pct_of_max": 95.2, "temp_c": {"mean": 68.0, "max": 72.0}, "throttle_events": {}},
            "vram": {"total_vram_mib": 32768.0, "weights_mib": 841.0, "grads_mib": 841.0, "optim_gpu_state_mib": 120.0, "optim_pinned_host_mib": 780.0, "fwd_peak_alloc_mib": 8200.0, "bwd_peak_alloc_mib": 14100.0, "step_peak_allocated_mib": 14200.0, "step_peak_reserved_mib": 16000.0, "allocator_frag_mib": 1800.0, "allocator_frag_pct": 11.2, "driver_used_mib": 17100.0, "driver_overhead_mib": 1100.0, "headroom_mib": 15668.0},
            "saved_tensors": {"unique_cuda_storages_chunk0": 42, "total_saved_mib": 1850.0, "projected_32l_saved_gib": 3.61, "top_storages": [{"shape": [1, 16384, 1280], "dtype": "bfloat16", "mib": 40.0}]},
        },
        "triton_kernels": [{"module": "speed.rmsnorm.triton_kernel", "symbol": "_rmsnorm_bwd_kernel", "n_regs": 48, "n_spills": 0, "shared_bytes": 16384, "num_warps": 4, "num_stages": 2, "active_occ_pct": 100.0, "sm120_occ_pct": 100.0, "sm120_smem_overflow": False, "over_fused": False, "flags": []}],
    }
    syn_report["diagnosis"] = diagnose_bottlenecks(syn_report)
    txt = format_report(syn_report)
    assert "[0] HARDWARE EMPIRICAL MICRO-CALIBRATION" in txt
    assert "[2] END-TO-END TRAINING STEP ANATOMY" in txt
    assert "[10] AUTOMATED TOP-" in txt
    print(f"[dry-run-check] PASS! All assertions green. Overlay bundled={env['overlay_has_bundled_fallback']}, diagnosis_items={len(syn_report['diagnosis'])}.")
    return 0


