#!/usr/bin/env python3
"""Standalone zero-GPU kernel fragmentation auditor for training performance reports.

Queries E2E performance reports (e.g. `l40s_wave18_e2e.json`), companion X-ray
trace summaries (e.g. `l40s_wave17_xray_summary.json`), operator Roofline suite
reports (e.g. `audit_l40s_fp8_32l_loop2_64k.json`), and optional raw/gzipped
Chrome CUPTI traces (`trace_*.json[.gz]`).

Key design:
  1. Computes hardware-calibrated Roofline ridge points directly from the
     report's `gpu`, `calibration`, and `e2e.nvml` telemetry.
  2. Rigorously identifies and EXCLUDES operators/kernels that have crossed the
     performance inflection point (dense compute-bound Tensor Core GEMMs and
     main MLA Flash/Landmark Tensor Core attention kernels, plus above-ridge
     `COMPUTE` suite benchmarks).
  3. Audits all remaining below-ridge kernels with exact time/launch
     conservation, exposing the hidden "dark-matter" long tail outside
     `top_kernels[:20]` (skinny low-rank GEMMs, `splitKreduce`, unfused
     elementwise/norm/add kernels, and `COPY_MEM` storms).
  4. Reconciles companion Wave 17 X-ray caller attributions against Wave 18
     runtime counters (flagging superseded `_LayerNormMLP` kernels and
     dual-stream overlapped optimizer PCIe DMA).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import gzip
import json
import math
from pathlib import Path
import sys
from typing import Any


_MLA_COMPUTE_KERNELS: tuple[str, ...] = (
    "_mla_landmark_bshd_fwd_kernel",
    "_mla_landmark_bshd_dq_kernel",
    "_mla_landmark_bshd_dkdv_kernel",
    "mla_landmark_bwd",
    "flash_fwd_",
    "flash_bwd_",
    "fmha_",
)

_NORM_ACT_TOKENS: tuple[str, ...] = (
    "rmsnorm",
    "rms_norm",
    "layer_norm",
    "layernorm",
    "unary_kernel",
    "silu",
    "sigmoid",
    "gelu",
    "elementwise",
    "reduce_kernel",
    "softmax",
    "dropout",
    "quantize",
    "amax",
)

_GEMM_TC_TOKENS: tuple[str, ...] = (
    "gemm",
    "cutlass",
    "cublas",
    "xmma",
    "nvjet",
    "sgemm",
    "hgemm",
    "bgemm",
    "bmm",
    "addmm",
    "cublaslt",
    "ampere_bf16",
    "hopper_",
    "blackwell_",
    "sm80_",
    "sm89_",
    "sm90_",
    "sm120_",
)


def canonical_categorize_kernel(name: str) -> str:
    """Canonical kernel family bucketing (matches fixed colab_profile_gdn2_landmark)."""
    n = str(name or "").lower()
    if any(
        k in n
        for k in (
            "nccl",
            "rccl",
            "allreduce",
            "all_reduce",
            "allgather",
            "reduce_scatter",
            "broadcast_kernel",
        )
    ):
        return "COMM_NCCL"
    if any(
        k in n
        for k in (
            "memcpy",
            "memset",
            "catarray",
            "direct_copy",
            "index_select",
            "gather",
            "scatter",
            "transpose",
        )
    ):
        return "COPY_MEM"
    if any(
        k in n
        for k in (
            "cce_",
            "cut_cross_entropy",
            "_fused_ce_",
            "liger",
            "cross_entropy",
            "nll_loss",
            "log_softmax",
            "vocab_parallel",
        )
    ):
        return "LOSS_CUTCE"
    if any(
        k in n
        for k in (
            "gdn2",
            "kda",
            "chunk_",
            "fla_",
            "wy_",
            "solve_tril",
            "fused_qkv_conv",
            "fused_bw",
            "headwise_rmsnorm",
            "causal_conv",
            "chunk_bwd",
            "chunk_fwd",
        )
    ):
        return "LINEAR_ATTN"
    if any(
        k in n
        for k in (
            "landmark",
            "hisa",
            "flash_fwd",
            "flash_bwd",
            "fmha",
            "sdpa",
            "remote_sparse",
            "candidate_",
            "mla_pack",
            "_mla_",
            "_fused_gate_",
            "mla_landmark",
            "mla_topk",
            "mla_remote",
            "rope",
            "split_",
            "_delta_kernel",
            "_dq_kernel",
            "_dkdv_kernel",
        )
    ):
        return "MLA_LANDMARK"
    if any(
        k in n
        for k in (
            "muon",
            "newtonschulz",
            "lion",
            "adam",
            "foreach_",
            "multi_tensor",
            "clip_grad",
            "vector_norm",
            "l2_norm",
        )
    ):
        return "OPTIM_CLIP"
    if "splitkreduce" in n:
        return "NORM_ACT_ELEM"
    if "gemm" not in n and any(k in n for k in _NORM_ACT_TOKENS):
        return "NORM_ACT_ELEM"
    if any(k in n for k in _GEMM_TC_TOKENS):
        return "GEMM_TC"
    return "OTHER"


def fragmentation_class(avg_us: float) -> str:
    """Bucket average kernel duration into fragmentation granularity tiers."""
    if avg_us < 10.0:
        return "MICRO (<10us)"
    if avg_us < 50.0:
        return "FINE (10-50us)"
    if avg_us < 250.0:
        return "MEDIUM (50-250us)"
    return "COARSE (>=250us)"


def compute_hardware_roofline(report: dict[str, Any]) -> dict[str, Any]:
    """Derive hardware-calibrated Roofline ceilings and ridge points from report telemetry."""
    gpu = report.get("gpu") or {}
    calib = report.get("calibration") or {}
    e2e = report.get("e2e") or {}
    nvml = e2e.get("nvml") or {}

    peak_bw_gbs = float(gpu.get("peak_bw_gbs") or 864.0)
    calib_bw_gbs = float(calib.get("hbm_bw_gbs") or (0.73 * peak_bw_gbs))
    peak_bf16_tflops = float(gpu.get("peak_bf16_tflops") or 362.0)
    calib_bf16_tflops = float(calib.get("gemm_tflops") or (0.73 * peak_bf16_tflops))
    peak_fp8_tflops = float(gpu.get("peak_fp8_tflops") or 0.0)
    calib_fp8_tflops_est = (2.0 * calib_bf16_tflops) if peak_fp8_tflops > 0.0 else 0.0

    sm_clk_obj = nvml.get("sm_clock_mhz") or {}
    sm_clock_mean_mhz = float(sm_clk_obj.get("mean") or 0.0) if isinstance(sm_clk_obj, dict) else 0.0
    max_sm_clock_mhz = float(nvml.get("max_sm_clock_mhz") or 0.0)
    if sm_clock_mean_mhz > 0.0 and max_sm_clock_mhz > 0.0:
        clock_throttle_ratio = sm_clock_mean_mhz / max_sm_clock_mhz
    else:
        clock_throttle_ratio = 1.0

    eff_bf16_tflops_throttled = calib_bf16_tflops * clock_throttle_ratio
    kernel_launch_us = float(calib.get("kernel_launch_us") or 4.5)

    bf16_ridge_spec = (peak_bf16_tflops * 1000.0) / max(1.0, peak_bw_gbs)
    bf16_ridge_calib_boost = (calib_bf16_tflops * 1000.0) / max(1.0, calib_bw_gbs)
    bf16_ridge_throttled = (eff_bf16_tflops_throttled * 1000.0) / max(1.0, calib_bw_gbs)
    fp8_ridge_spec = (
        (peak_fp8_tflops * 1000.0) / max(1.0, peak_bw_gbs) if peak_fp8_tflops > 0.0 else 0.0
    )
    fp8_ridge_calib_throttled = (
        (calib_fp8_tflops_est * clock_throttle_ratio * 1000.0) / max(1.0, calib_bw_gbs)
        if calib_fp8_tflops_est > 0.0
        else 0.0
    )

    return {
        "gpu_name": str(gpu.get("name") or "Unknown GPU"),
        "peak_bw_gbs": round(peak_bw_gbs, 2),
        "calib_bw_gbs": round(calib_bw_gbs, 2),
        "peak_bf16_tflops": round(peak_bf16_tflops, 2),
        "calib_bf16_tflops": round(calib_bf16_tflops, 2),
        "peak_fp8_tflops": round(peak_fp8_tflops, 2),
        "calib_fp8_tflops_est": round(calib_fp8_tflops_est, 2),
        "sm_clock_mean_mhz": round(sm_clock_mean_mhz, 1),
        "max_sm_clock_mhz": round(max_sm_clock_mhz, 1),
        "clock_throttle_ratio": round(clock_throttle_ratio, 4),
        "eff_bf16_tflops_throttled": round(eff_bf16_tflops_throttled, 2),
        "kernel_launch_us": round(kernel_launch_us, 2),
        "bf16_ridge_spec_flop_per_byte": round(bf16_ridge_spec, 1),
        "bf16_ridge_calib_boost_flop_per_byte": round(bf16_ridge_calib_boost, 1),
        "bf16_ridge_throttled_flop_per_byte": round(bf16_ridge_throttled, 1),
        "fp8_ridge_spec_flop_per_byte": round(fp8_ridge_spec, 1),
        "fp8_ridge_calib_throttled_flop_per_byte": round(fp8_ridge_calib_throttled, 1),
    }


def classify_kernel_inflection(
    name: str,
    reported_category: str,
    avg_us: float,
    *,
    gemm_ridge_min_avg_us: float = 150.0,
) -> tuple[str, str, str]:
    """Classify an E2E/trace kernel as CROSSED_RIDGE (exclude) or BELOW_RIDGE (retain).

    Returns ``(status, canonical_category, reason)``.
    """
    canon = canonical_categorize_kernel(name) if name else (reported_category or "OTHER")
    n = str(name or "").lower()

    if canon == "GEMM_TC":
        if avg_us >= gemm_ridge_min_avg_us:
            return (
                "CROSSED_RIDGE",
                canon,
                f"Dense Tensor Core GEMM (avg={avg_us:.1f}us >= {gemm_ridge_min_avg_us:.0f}us)",
            )
        return (
            "BELOW_RIDGE",
            canon,
            f"Skinny/low-rank GEMM below ridge duration threshold (avg={avg_us:.1f}us < {gemm_ridge_min_avg_us:.0f}us)",
        )

    if canon == "MLA_LANDMARK" and any(tok in n for tok in _MLA_COMPUTE_KERNELS):
        return (
            "CROSSED_RIDGE",
            canon,
            "Compute-bound MLA/Flash Tensor Core attention kernel",
        )

    if reported_category == "GEMM_TC" and canon != "GEMM_TC":
        return (
            "BELOW_RIDGE",
            canon,
            f"Misclassified as GEMM_TC in legacy report; canonical={canon} (non-GEMM memory/reduction op)",
        )

    if canon == "MLA_LANDMARK":
        return ("BELOW_RIDGE", canon, "Auxiliary MLA routing/prefix-expand/pack/norm kernel")
    if canon == "LINEAR_ATTN":
        return ("BELOW_RIDGE", canon, "GDN-2 linear-attention recurrence (core AI <= ~38 FLOP/B << ridge)")
    if canon == "NORM_ACT_ELEM":
        return ("BELOW_RIDGE", canon, "Zero-FLOP / elementwise / norm / reduction bandwidth kernel")
    if canon == "COPY_MEM":
        return ("BELOW_RIDGE", canon, "Data movement / cast-transpose / copy / memset kernel")
    if canon == "LOSS_CUTCE":
        return ("BELOW_RIDGE", canon, "Loss auxiliary Triton kernel (quant/LSE/dlogits)")
    if canon == "OPTIM_CLIP":
        return ("BELOW_RIDGE", canon, "Optimizer/grad-clip auxiliary kernel")
    return ("BELOW_RIDGE", canon, "Uncategorized auxiliary kernel")


def classify_ops_benchmark(
    bench: dict[str, Any],
    roofline: dict[str, Any],
) -> tuple[str, str]:
    """Classify an operator suite microbenchmark as CROSSED_RIDGE or BELOW_RIDGE."""
    bound = str(bench.get("bound") or "-")
    ai = float(bench.get("ai") or 0.0)
    eff_tflops = float(bench.get("eff_tflops") or 0.0)
    ridge_throttled = float(roofline.get("bf16_ridge_throttled_flop_per_byte") or 350.0)
    eff_bf16_throttled = float(roofline.get("eff_bf16_tflops_throttled") or 220.0)

    if bound == "COMPUTE":
        if ai >= 0.85 * ridge_throttled:
            return (
                "CROSSED_RIDGE",
                f"bound=COMPUTE and AI={ai:.1f} >= 0.85*ridge({ridge_throttled:.1f})",
            )
        if ai <= 0.0 and eff_tflops >= 0.35 * eff_bf16_throttled:
            return (
                "CROSSED_RIDGE",
                f"bound=COMPUTE and eff_tflops={eff_tflops:.1f} >= 0.35*calib_throttled({eff_bf16_throttled:.1f})",
            )
    return ("BELOW_RIDGE", f"bound={bound}, AI={ai:.1f}, eff_tflops={eff_tflops:.1f}")


def _load_json(path: Path) -> dict[str, Any]:
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as fp:
            return json.load(fp)
    return json.loads(path.read_text(encoding="utf-8"))


def _short_kernel(name: str) -> str:
    s = " ".join(str(name).split())
    if s.startswith("void "):
        s = s[5:]
    paren = s.find("(")
    if paren > 0 and not s.startswith("triton_"):
        head = s[:paren]
        if "vectorized_elementwise_kernel" in head or "unrolled_elementwise_kernel" in head:
            end_ang = s.find(">")
            if end_ang > 0:
                return s[: min(len(s), end_ang + 1)]
        return head
    return s[:120]


def _simplify_scope(name: str) -> str:
    s = str(name)
    if s.startswith("autograd::engine::evaluate_function: "):
        s = "BWD:" + s[len("autograd::engine::evaluate_function: ") :]
    if len(s) > 72:
        s = s[:69] + "..."
    return s


def parse_chrome_trace(
    trace_path: Path,
    *,
    gemm_ridge_min_avg_us: float = 150.0,
    top_n: int = 30,
) -> dict[str, Any]:
    """Parse a raw or gzipped Chrome CUPTI trace with exact O(N) caller attribution."""
    raw = _load_json(trace_path)
    events = raw.get("traceEvents", []) if isinstance(raw, dict) else raw

    gpu_events: list[tuple[str, str, float, float, Any]] = []
    runtime_by_corr: dict[Any, tuple[Any, Any, float, float]] = {}
    flow_start_by_id: dict[Any, tuple[Any, Any, float]] = {}
    cpu_spans_by_tid: dict[tuple[Any, Any], list[tuple[float, float, str, str]]] = defaultdict(list)

    for ev in events:
        if not isinstance(ev, dict):
            continue
        ph = ev.get("ph")
        cat = str(ev.get("cat") or "")
        if ph == "X":
            ts = float(ev.get("ts") or 0.0)
            dur = float(ev.get("dur") or 0.0)
            name = str(ev.get("name") or "")
            args = ev.get("args") or {}
            if cat in ("kernel", "gpu_memcpy", "gpu_memset"):
                if dur > 0.0:
                    gpu_events.append((cat, name, ts, dur, args.get("correlation")))
            elif cat in ("cuda_runtime", "cuda_driver"):
                corr = args.get("correlation")
                if corr is not None:
                    runtime_by_corr[corr] = (ev.get("pid"), ev.get("tid"), ts, ts + dur)
            elif cat in ("cpu_op", "user_annotation", "python_function"):
                cpu_spans_by_tid[(ev.get("pid"), ev.get("tid"))].append((ts, ts + dur, cat, name))
        elif cat == "ac2g" and ph == "s":
            fid = ev.get("id")
            if fid is not None:
                flow_start_by_id[fid] = (ev.get("pid"), ev.get("tid"), float(ev.get("ts") or 0.0))

    for spans in cpu_spans_by_tid.values():
        spans.sort(key=lambda x: (x[0], -(x[1] - x[0])))

    queries_by_tid: dict[tuple[Any, Any], list[tuple[float, Any]]] = defaultdict(list)
    corr_result: dict[Any, tuple[str, str]] = {}
    all_corrs = {corr for (_c, _n, _t, _d, corr) in gpu_events if corr is not None}
    for corr in all_corrs:
        rt = runtime_by_corr.get(corr)
        if rt is not None:
            pid, tid, r_ts, r_end = rt
            queries_by_tid[(pid, tid)].append((0.5 * (r_ts + r_end), corr))
        elif corr in flow_start_by_id:
            pid, tid, probe_ts = flow_start_by_id[corr]
            queries_by_tid[(pid, tid)].append((probe_ts, corr))
        else:
            corr_result[corr] = ("<unmatched_corr>", "<unmatched_corr>")

    for tk, queries in queries_by_tid.items():
        spans = cpu_spans_by_tid.get(tk)
        if not spans:
            for _pts, corr in queries:
                corr_result[corr] = ("<no_cpu_spans>", "<no_cpu_spans>")
            continue
        queries.sort(key=lambda q: q[0])
        sp_idx = 0
        n_sp = len(spans)
        active: list[tuple[float, float, str, str]] = []
        for probe_ts, corr in queries:
            while sp_idx < n_sp and spans[sp_idx][0] <= probe_ts:
                if spans[sp_idx][1] >= probe_ts:
                    active.append(spans[sp_idx])
                sp_idx += 1
            if active:
                active = [a for a in active if a[1] >= probe_ts]
            if not active:
                corr_result[corr] = ("<outside_cpu_op>", "<outside_cpu_op>")
                continue
            cpu_ops = [x for x in active if x[2] == "cpu_op"]
            inner_cpu = _simplify_scope(cpu_ops[-1][3] if cpu_ops else active[-1][3])
            outer_scope = inner_cpu
            for x in cpu_ops:
                if x[3].startswith("autograd::engine::evaluate_function:"):
                    outer_scope = _simplify_scope(x[3])
                    break
            corr_result[corr] = (inner_cpu, outer_scope)

    kernel_agg: dict[str, dict[str, Any]] = {}
    caller_agg: dict[tuple[str, str, str], dict[str, Any]] = {}
    total_us = 0.0
    micro_calls = 0

    for _ev_cat, name, _ts, dur, corr in gpu_events:
        total_us += dur
        if dur < 10.0:
            micro_calls += 1
        cat = canonical_categorize_kernel(name)
        rec = kernel_agg.get(name)
        if rec is None:
            rec = {
                "name": name,
                "category": cat,
                "calls": 0,
                "total_us": 0.0,
                "micro_lt10us_calls": 0,
                "sub50us_calls": 0,
            }
            kernel_agg[name] = rec
        rec["calls"] += 1
        rec["total_us"] += dur
        if dur < 10.0:
            rec["micro_lt10us_calls"] += 1
        if dur < 50.0:
            rec["sub50us_calls"] += 1

        inner_cpu, outer_scope = corr_result.get(corr, ("<unmatched>", "<unmatched>"))
        ckey = (_short_kernel(name), inner_cpu, outer_scope)
        crec = caller_agg.get(ckey)
        if crec is None:
            crec = {
                "kernel": ckey[0],
                "category": cat,
                "inner_cpu_op": inner_cpu,
                "outer_scope": outer_scope,
                "calls": 0,
                "total_us": 0.0,
            }
            caller_agg[ckey] = crec
        crec["calls"] += 1
        crec["total_us"] += dur

    excluded_us = 0.0
    excluded_calls = 0
    below_ridge_kernels: list[dict[str, Any]] = []
    for rec in sorted(kernel_agg.values(), key=lambda r: -r["total_us"]):
        avg_us = rec["total_us"] / max(1, rec["calls"])
        status, canon_cat, reason = classify_kernel_inflection(
            rec["name"], rec["category"], avg_us, gemm_ridge_min_avg_us=gemm_ridge_min_avg_us
        )
        if status == "CROSSED_RIDGE":
            excluded_us += rec["total_us"]
            excluded_calls += rec["calls"]
        else:
            below_ridge_kernels.append(
                {
                    "name": rec["name"][:140],
                    "category": canon_cat,
                    "calls": rec["calls"],
                    "total_ms": round(rec["total_us"] / 1000.0, 3),
                    "avg_us": round(avg_us, 2),
                    "micro_lt10us_calls": rec["micro_lt10us_calls"],
                    "sub50us_calls": rec["sub50us_calls"],
                    "frag_class": fragmentation_class(avg_us),
                    "reason": reason,
                }
            )

    below_ridge_callers: list[dict[str, Any]] = []
    for crec in sorted(caller_agg.values(), key=lambda r: -r["total_us"]):
        avg_us = crec["total_us"] / max(1, crec["calls"])
        status, canon_cat, _ = classify_kernel_inflection(
            crec["kernel"], crec["category"], avg_us, gemm_ridge_min_avg_us=gemm_ridge_min_avg_us
        )
        if status == "BELOW_RIDGE":
            below_ridge_callers.append(
                {
                    "kernel": crec["kernel"],
                    "category": canon_cat,
                    "inner_cpu_op": crec["inner_cpu_op"],
                    "outer_scope": crec["outer_scope"],
                    "calls": crec["calls"],
                    "total_ms": round(crec["total_us"] / 1000.0, 3),
                    "avg_us": round(avg_us, 2),
                    "frag_class": fragmentation_class(avg_us),
                }
            )

    return {
        "trace_path": str(trace_path),
        "gpu_events_total": len(gpu_events),
        "sum_kernel_ms": round(total_us / 1000.0, 3),
        "micro_lt10us_calls": micro_calls,
        "micro_lt10us_pct": round(100.0 * micro_calls / max(1, len(gpu_events)), 2),
        "excluded_crossed_ridge_ms": round(excluded_us / 1000.0, 3),
        "excluded_crossed_ridge_calls": excluded_calls,
        "below_ridge_ms": round((total_us - excluded_us) / 1000.0, 3),
        "below_ridge_calls": len(gpu_events) - excluded_calls,
        "below_ridge_top_kernels": below_ridge_kernels[:top_n],
        "below_ridge_top_callers": below_ridge_callers[:top_n],
    }


def _reconcile_xray(
    xray_report: dict[str, Any],
    *,
    e2e_report: dict[str, Any],
    gemm_ridge_min_avg_us: float = 150.0,
) -> dict[str, Any]:
    """Extract below-ridge caller attributions from companion X-ray JSON, reconciled with Wave 18."""
    tb = xray_report.get("trace_breakdown") or {}
    if not tb:
        return {}

    e2e = e2e_report.get("e2e") or {}
    counters = e2e.get("runtime_counters") or {}
    comp_mlp = counters.get("compressed_mlp") or {}
    loss_cnt = counters.get("loss") or {}
    wave18_compressed_mlp = int(comp_mlp.get("fwd_hits") or 0) > 0
    wave18_fp8_ce = int(loss_cnt.get("fp8_hybrid_hits") or 0) > 0
    optimizer_wall_ms = float(
        ((e2e.get("step_timing") or {}).get("phases_ms") or {}).get("optimizer_step") or 0.0
    )

    def _tag_entry(kernel_name: str, scope: str) -> list[str]:
        tags: list[str] = []
        kn = str(kernel_name or "")
        sc = str(scope or "")
        if wave18_compressed_mlp and ("_LayerNormMLP" in sc or "cast_transpose_fusion_kernel" in kn):
            tags.append("SUPERSEDED_IN_WAVE18_BY_COMPRESSED_MLP")
        if wave18_fp8_ce and ("cce_" in kn.lower() or "cut_cross_entropy" in sc.lower()):
            tags.append("SUPERSEDED_IN_WAVE18_BY_FP8_HYBRID_CE")
        if ("Memcpy DtoH" in kn or "Memcpy HtoD" in kn) and "R17PinnedHostMuon" in sc:
            tags.append("DUAL_STREAM_OVERLAPPED_DMA")
        return tags

    # 1) GEMM_TC below-ridge tail (skinny low-rank GEMMs + misclassified TE unary/norm + splitKreduce)
    gemm_below_ridge_kernels: list[dict[str, Any]] = []
    gemm_excluded_ms = 0.0
    gemm_excluded_calls = 0
    gemm_below_ms = 0.0
    gemm_below_calls = 0
    for r in tb.get("gemm_tc_top25") or []:
        avg_us = float(r.get("avg_us") or 0.0)
        ms = float(r.get("total_ms") or 0.0)
        calls = int(r.get("calls") or 0)
        name = str(r.get("name") or "")
        status, canon_cat, reason = classify_kernel_inflection(
            name, "GEMM_TC", avg_us, gemm_ridge_min_avg_us=gemm_ridge_min_avg_us
        )
        if status == "CROSSED_RIDGE":
            gemm_excluded_ms += ms
            gemm_excluded_calls += calls
        else:
            gemm_below_ms += ms
            gemm_below_calls += calls
            tags = []
            if wave18_compressed_mlp and "unary_kernel" in name and "silu" in name:
                tags.append("SUPERSEDED_IN_WAVE18_BY_COMPRESSED_MLP")
            gemm_below_ridge_kernels.append(
                {
                    "name": name,
                    "canonical_category": canon_cat,
                    "calls": calls,
                    "total_ms": round(ms, 3),
                    "avg_us": round(avg_us, 2),
                    "frag_class": fragmentation_class(avg_us),
                    "reason": reason,
                    "reconciliation_tags": tags,
                }
            )

    gemm_below_callers: list[dict[str, Any]] = []
    for r in tb.get("gemm_by_caller") or []:
        avg_us = float(r.get("avg_us") or 0.0)
        if avg_us < gemm_ridge_min_avg_us:
            outer = str(r.get("outer_scope") or "")
            gemm_below_callers.append(
                {
                    "inner_cpu_op": str(r.get("inner_cpu_op") or ""),
                    "outer_scope": outer,
                    "calls": int(r.get("calls") or 0),
                    "total_ms": round(float(r.get("total_ms") or 0.0), 3),
                    "avg_us": round(avg_us, 2),
                    "frag_class": fragmentation_class(avg_us),
                    "reconciliation_tags": _tag_entry("", outer),
                }
            )

    # 2) COPY_MEM caller attribution with Wave 18 reconciliation + DMA overlap tagging
    copy_callers: list[dict[str, Any]] = []
    copy_dma_ms = 0.0
    copy_superseded_ms = 0.0
    copy_active_sm_ms = 0.0
    for r in tb.get("copy_mem_by_caller") or []:
        kn = str(r.get("kernel") or "")
        outer = str(r.get("outer_scope") or "")
        ms = float(r.get("total_ms") or 0.0)
        calls = int(r.get("calls") or 0)
        avg_us = float(r.get("avg_us") or 0.0)
        tags = _tag_entry(kn, outer)
        if "DUAL_STREAM_OVERLAPPED_DMA" in tags:
            copy_dma_ms += ms
        elif "SUPERSEDED_IN_WAVE18_BY_COMPRESSED_MLP" in tags:
            copy_superseded_ms += ms
        else:
            copy_active_sm_ms += ms
        copy_callers.append(
            {
                "kernel": kn,
                "inner_cpu_op": str(r.get("inner_cpu_op") or ""),
                "outer_scope": outer,
                "calls": calls,
                "total_ms": round(ms, 3),
                "avg_us": round(avg_us, 2),
                "frag_class": fragmentation_class(avg_us),
                "reconciliation_tags": tags,
            }
        )

    # 3) NORM_ACT_ELEM top30 & BF16 add callers
    norm_items: list[dict[str, Any]] = []
    for r in tb.get("norm_act_elem_top30") or []:
        avg_us = float(r.get("avg_us") or 0.0)
        norm_items.append(
            {
                "name": str(r.get("name") or ""),
                "calls": int(r.get("calls") or 0),
                "total_ms": round(float(r.get("total_ms") or 0.0), 3),
                "avg_us": round(avg_us, 2),
                "frag_class": fragmentation_class(avg_us),
            }
        )

    bf16_add_callers: list[dict[str, Any]] = []
    bf16_add_superseded_ms = 0.0
    bf16_add_active_ms = 0.0
    for r in tb.get("bf16_add_by_caller") or []:
        outer = str(r.get("outer_scope") or "")
        ms = float(r.get("total_ms") or 0.0)
        avg_us = float(r.get("avg_us") or 0.0)
        tags = _tag_entry("", outer)
        if "SUPERSEDED_IN_WAVE18_BY_COMPRESSED_MLP" in tags:
            bf16_add_superseded_ms += ms
        else:
            bf16_add_active_ms += ms
        bf16_add_callers.append(
            {
                "inner_cpu_op": str(r.get("inner_cpu_op") or ""),
                "outer_scope": outer,
                "calls": int(r.get("calls") or 0),
                "total_ms": round(ms, 3),
                "avg_us": round(avg_us, 2),
                "frag_class": fragmentation_class(avg_us),
                "reconciliation_tags": tags,
            }
        )

    return {
        "wave18_compressed_mlp_active": wave18_compressed_mlp,
        "wave18_fp8_hybrid_ce_active": wave18_fp8_ce,
        "optimizer_step_wall_ms": round(optimizer_wall_ms, 3),
        "gemm_below_ridge_in_xray_top25": {
            "excluded_dense_ms": round(gemm_excluded_ms, 3),
            "excluded_dense_calls": gemm_excluded_calls,
            "retained_below_ridge_ms": round(gemm_below_ms, 3),
            "retained_below_ridge_calls": gemm_below_calls,
            "kernels": gemm_below_ridge_kernels,
        },
        "gemm_below_ridge_callers": gemm_below_callers,
        "copy_mem_reconciliation": {
            "overlapped_optimizer_dma_ms": round(copy_dma_ms, 3),
            "optimizer_wall_ms": round(optimizer_wall_ms, 3),
            "superseded_compressed_mlp_ms": round(copy_superseded_ms, 3),
            "active_non_dma_copy_ms": round(copy_active_sm_ms, 3),
            "callers": copy_callers,
        },
        "norm_act_elem_top": norm_items,
        "bf16_add_reconciliation": {
            "total": tb.get("bf16_add_total") or {},
            "superseded_mlp_add_ms": round(bf16_add_superseded_ms, 3),
            "active_add_ms": round(bf16_add_active_ms, 3),
            "callers": bf16_add_callers,
        },
    }


def _audit_ops_suites(
    ops_report: dict[str, Any],
    roofline: dict[str, Any],
) -> dict[str, Any]:
    """Filter operator microbenchmark suites, excluding above-ridge COMPUTE ops."""
    suites = ("gdn2", "kda_norm_rope", "landmark", "loss_mtp", "optimizer", "te_fp8")
    excluded: list[dict[str, Any]] = []
    retained: list[dict[str, Any]] = []

    for suite in suites:
        block = ops_report.get(suite)
        if not isinstance(block, dict):
            continue
        for b in block.get("benchmarks") or []:
            status, reason = classify_ops_benchmark(b, roofline)
            entry = {
                "suite": suite,
                "name": str(b.get("name") or ""),
                "median_ms": round(float(b.get("median_ms") or 0.0), 3),
                "eff_tflops": round(float(b.get("eff_tflops") or 0.0), 2),
                "eff_bw_gbs": round(float(b.get("eff_bw_gbs") or 0.0), 1),
                "ai": round(float(b.get("ai") or 0.0), 1),
                "bound": str(b.get("bound") or "-"),
                "reason": reason,
            }
            if status == "CROSSED_RIDGE":
                excluded.append(entry)
            else:
                retained.append(entry)

    # Sort retained: UNDERUTIL/LAUNCH first, then highest median_ms
    priority = {"LAUNCH": 0, "UNDERUTIL-M": 1, "UNDERUTIL-C": 2, "UNDERUTIL": 3, "-": 4, "MEM": 5, "MIXED": 6}
    retained.sort(key=lambda r: (priority.get(r["bound"], 9), -r["median_ms"]))
    return {
        "excluded_count": len(excluded),
        "retained_count": len(retained),
        "excluded_crossed_ridge": excluded,
        "retained_below_ridge": retained,
    }


def audit_e2e_report(
    e2e_report: dict[str, Any],
    *,
    xray_report: dict[str, Any] | None = None,
    ops_report: dict[str, Any] | None = None,
    trace_path: Path | None = None,
    gemm_ridge_min_avg_us: float = 150.0,
    top_n: int = 30,
) -> dict[str, Any]:
    """Run the complete below-ridge kernel fragmentation audit."""
    roofline = compute_hardware_roofline(e2e_report)
    e2e = e2e_report.get("e2e") or {}
    cupti = e2e.get("cupti") or {}

    sum_kernel_ms = float(cupti.get("sum_kernel_ms") or 0.0)
    total_launches = int(cupti.get("total_kernel_launches") or 0)
    micro_lt10us_pct = float(cupti.get("micro_kernel_lt10us_pct") or 0.0)
    est_micro_lt10us_launches = int(round(total_launches * micro_lt10us_pct / 100.0))
    launch_us = float(roofline["kernel_launch_us"])

    categories_raw = cupti.get("categories") or []
    cat_totals: dict[str, dict[str, Any]] = {}
    for c in categories_raw:
        cat_name = str(c.get("category") or "OTHER")
        cat_totals[cat_name] = {
            "total_ms": float(c.get("total_ms") or 0.0),
            "calls": int(c.get("calls") or 0),
            "share_pct": float(c.get("share_pct") or 0.0),
        }

    # Prefer lossless all_kernels if present; otherwise fall back to top_kernels[:20]
    has_all_kernels = bool(cupti.get("all_kernels"))
    kernel_list = list(cupti.get("all_kernels") or cupti.get("top_kernels") or [])

    excluded_kernels: list[dict[str, Any]] = []
    visible_below_ridge_kernels: list[dict[str, Any]] = []

    excl_by_rep_cat: dict[str, dict[str, float]] = defaultdict(lambda: {"ms": 0.0, "calls": 0})
    vis_below_by_rep_cat: dict[str, dict[str, float]] = defaultdict(lambda: {"ms": 0.0, "calls": 0})

    for k in kernel_list:
        name = str(k.get("name") or "")
        rep_cat = str(k.get("category") or "OTHER")
        calls = int(k.get("calls") or 0)
        total_ms = float(k.get("total_ms") or 0.0)
        avg_us = float(k.get("avg_us") or ((total_ms * 1000.0 / calls) if calls > 0 else 0.0))

        status, canon_cat, reason = classify_kernel_inflection(
            name, rep_cat, avg_us, gemm_ridge_min_avg_us=gemm_ridge_min_avg_us
        )
        row = {
            "name": name,
            "reported_category": rep_cat,
            "canonical_category": canon_cat,
            "calls": calls,
            "total_ms": round(total_ms, 3),
            "share_pct": round(100.0 * total_ms / max(1e-6, sum_kernel_ms), 2),
            "avg_us": round(avg_us, 2),
            "frag_class": fragmentation_class(avg_us),
            "status": status,
            "reason": reason,
        }
        if status == "CROSSED_RIDGE":
            excluded_kernels.append(row)
            excl_by_rep_cat[rep_cat]["ms"] += total_ms
            excl_by_rep_cat[rep_cat]["calls"] += calls
        else:
            visible_below_ridge_kernels.append(row)
            vis_below_by_rep_cat[rep_cat]["ms"] += total_ms
            vis_below_by_rep_cat[rep_cat]["calls"] += calls

    # Exact category-level conservation & dark-matter long-tail accounting
    category_breakdown: list[dict[str, Any]] = []
    excluded_total_ms = 0.0
    excluded_total_calls = 0
    vis_below_total_ms = 0.0
    vis_below_total_calls = 0
    dark_total_ms = 0.0
    dark_total_calls = 0

    for cat_name, tot in sorted(cat_totals.items(), key=lambda kv: -kv[1]["total_ms"]):
        c_ms = tot["total_ms"]
        c_calls = tot["calls"]
        ex_ms = excl_by_rep_cat[cat_name]["ms"]
        ex_calls = int(excl_by_rep_cat[cat_name]["calls"])
        vb_ms = vis_below_by_rep_cat[cat_name]["ms"]
        vb_calls = int(vis_below_by_rep_cat[cat_name]["calls"])

        dk_ms = max(0.0, c_ms - ex_ms - vb_ms)
        dk_calls = max(0, c_calls - ex_calls - vb_calls)
        dk_avg_us = (dk_ms * 1000.0 / dk_calls) if dk_calls > 0 else 0.0

        below_ms = max(0.0, c_ms - ex_ms)
        below_calls = max(0, c_calls - ex_calls)
        below_avg_us = (below_ms * 1000.0 / below_calls) if below_calls > 0 else 0.0

        excluded_total_ms += ex_ms
        excluded_total_calls += ex_calls
        vis_below_total_ms += vb_ms
        vis_below_total_calls += vb_calls
        dark_total_ms += dk_ms
        dark_total_calls += dk_calls

        category_breakdown.append(
            {
                "category": cat_name,
                "total_ms": round(c_ms, 3),
                "total_calls": c_calls,
                "excluded_crossed_ridge_ms": round(ex_ms, 3),
                "excluded_crossed_ridge_calls": ex_calls,
                "below_ridge_ms": round(below_ms, 3),
                "below_ridge_calls": below_calls,
                "below_ridge_avg_us": round(below_avg_us, 2),
                "below_ridge_frag_class": fragmentation_class(below_avg_us) if below_calls > 0 else "-",
                "visible_below_ridge_ms": round(vb_ms, 3),
                "visible_below_ridge_calls": vb_calls,
                "dark_matter_ms": round(dk_ms, 3),
                "dark_matter_calls": dk_calls,
                "dark_matter_avg_us": round(dk_avg_us, 2),
                "dark_matter_frag_class": fragmentation_class(dk_avg_us) if dk_calls > 0 else "-",
            }
        )

    below_ridge_total_ms = max(0.0, sum_kernel_ms - excluded_total_ms)
    below_ridge_total_calls = max(0, total_launches - excluded_total_calls)
    below_ridge_avg_us = (below_ridge_total_ms * 1000.0 / below_ridge_total_calls) if below_ridge_total_calls > 0 else 0.0

    # Build prioritized actionable de-fragmentation targets
    cat_map = {c["category"]: c for c in category_breakdown}
    recomp_plan = (e2e.get("config") or {}).get("recompute_plan") or {}
    core_tiers = int(((recomp_plan.get("trunk_gdn2_tiers") or {}).get("core") or 0))
    optimizer_wall_ms = float(
        ((e2e.get("step_timing") or {}).get("phases_ms") or {}).get("optimizer_step") or 0.0
    )

    actionable_targets: list[dict[str, Any]] = []
    if "GEMM_TC" in cat_map and cat_map["GEMM_TC"]["below_ridge_ms"] > 0:
        g = cat_map["GEMM_TC"]
        actionable_targets.append(
            {
                "rank_key_ms": g["below_ridge_ms"],
                "cluster": "GEMM_TC Skinny/Low-Rank Tail & Split-K Reductions",
                "below_ridge_ms": g["below_ridge_ms"],
                "calls": g["below_ridge_calls"],
                "avg_us": g["below_ridge_avg_us"],
                "root_cause": (
                    "GDN-2 low-rank gate projections (f/g/b/w rank=128) + MLA rank=256 skinny BF16 matmuls "
                    "(AI ~115 FLOP/B << L40S 354-420 FLOP/B ridge) + ~3,392 cublasLt::splitKreduce_kernel (<3us) "
                    "+ legacy-misclassified TE FP8 rmsnorm kernels."
                ),
                "defrag_action": (
                    "Fuse/pack GDN-2 low-rank down/up gate projections into grouped/concatenated GEMMs "
                    "(e.g. [f_down,g_down,b_down,w_down] single projection) and eliminate core-tier replay."
                ),
            }
        )
    if "LINEAR_ATTN" in cat_map and cat_map["LINEAR_ATTN"]["below_ridge_ms"] > 0:
        la = cat_map["LINEAR_ATTN"]
        actionable_targets.append(
            {
                "rank_key_ms": la["below_ridge_ms"],
                "cluster": "GDN-2 Multi-Kernel Recurrence Chain & Recompute Penalty",
                "below_ridge_ms": la["below_ridge_ms"],
                "calls": la["below_ridge_calls"],
                "avg_us": la["below_ridge_avg_us"],
                "root_cause": (
                    f"Core AI <= ~38 FLOP/B across ~10 kernels/layer; {core_tiers} layers on `core` tier "
                    "trigger recompute_w_u (266.7ms) + non-persistent intra_gate_dqkg (272.0ms); "
                    "persistent kernels constrained to BK=32 by Triton IR n_spills==0 gate."
                ),
                "defrag_action": (
                    "Skip `core` tier in recompute planner (promote outer_no_o -> none) and relax Gate 3 "
                    "spill check to real PTX ptx_local_ops==0 to unlock BK=64 persistent configs."
                ),
            }
        )
    if "NORM_ACT_ELEM" in cat_map and cat_map["NORM_ACT_ELEM"]["below_ridge_ms"] > 0:
        na = cat_map["NORM_ACT_ELEM"]
        actionable_targets.append(
            {
                "rank_key_ms": na["below_ridge_ms"],
                "cluster": "Elementwise / Norm / Activation & 19.8k-Call Long-Tail Storm",
                "below_ridge_ms": na["below_ridge_ms"],
                "calls": na["below_ridge_calls"],
                "avg_us": na["below_ridge_avg_us"],
                "root_cause": (
                    f"4 visible fused kernels ({na['visible_below_ridge_ms']:.1f}ms / {na['visible_below_ridge_calls']} calls: "
                    "compressed_mlp silu/dsilu + qkv_conv fwd/bwd) PLUS "
                    f"{na['dark_matter_ms']:.1f}ms across {na['dark_matter_calls']} fragmented calls "
                    f"(avg={na['dark_matter_avg_us']:.1f}us: BF16 residual/AccumulateGrad add_, standalone rmsnorm, reduce_kernel, FillFunctor)."
                ),
                "defrag_action": (
                    "Fuse residual add + RMSNorm on GDN-2/MLA boundaries, fold AccumulateGrad BF16 adds into "
                    "in-place wgrad accumulation, and audit compressed_mlp 819ms encode/decode net ROI."
                ),
            }
        )
    if "COPY_MEM" in cat_map and cat_map["COPY_MEM"]["below_ridge_ms"] > 0:
        cm = cat_map["COPY_MEM"]
        actionable_targets.append(
            {
                "rank_key_ms": cm["below_ridge_ms"],
                "cluster": "FP8 Cast-Transpose, Overlapped Muon DMA & Micro-Copy Storm",
                "below_ridge_ms": cm["below_ridge_ms"],
                "calls": cm["below_ridge_calls"],
                "avg_us": cm["below_ridge_avg_us"],
                "root_cause": (
                    f"100% hidden outside Top-20 ({cm['below_ridge_calls']} calls, avg={cm['below_ridge_avg_us']:.1f}us). "
                    f"Includes dual-stream overlapped R17PinnedHostMuon PCIe DtoH+HtoD DMA inside {optimizer_wall_ms:.1f}ms "
                    "optimizer wall window, remaining GDN-2/_Linear TE cast_transpose, and ~8.5k <5us DtoD/direct_copy/cat/memset."
                ),
                "defrag_action": (
                    "Separate overlapped optimizer DMA from SM budget; eliminate remaining redundant .contiguous()/.clone()/cat "
                    "and GDN-2 split-frontend cast_transpose calls."
                ),
            }
        )
    if "MLA_LANDMARK" in cat_map and cat_map["MLA_LANDMARK"]["below_ridge_ms"] > 0:
        ma = cat_map["MLA_LANDMARK"]
        actionable_targets.append(
            {
                "rank_key_ms": ma["below_ridge_ms"],
                "cluster": "MLA Auxiliary Prefix-Expand / Routing / Pack / Dual-RMSNorm",
                "below_ridge_ms": ma["below_ridge_ms"],
                "calls": ma["below_ridge_calls"],
                "avg_us": ma["below_ridge_avg_us"],
                "root_cause": (
                    "Non-TC MLA plumbing (prefix expand MEM-bound, remote_score, pack_k, dual_rmsnorm, cast_routes, dual_dw_reduce) "
                    "retained after excluding the 3 compute-bound MLA fwd/dq/dkdv kernels."
                ),
                "defrag_action": "Fuse MLA routing/pack/dual-norm micro-kernels where shared across remote chunks.",
            }
        )
    other_ms = sum(
        cat_map[c]["below_ridge_ms"] for c in ("LOSS_CUTCE", "OTHER", "OPTIM_CLIP") if c in cat_map
    )
    other_calls = sum(
        cat_map[c]["below_ridge_calls"] for c in ("LOSS_CUTCE", "OTHER", "OPTIM_CLIP") if c in cat_map
    )
    if other_ms > 0:
        actionable_targets.append(
            {
                "rank_key_ms": round(other_ms, 3),
                "cluster": "Loss Auxiliary + Misc + Optimizer Clip",
                "below_ridge_ms": round(other_ms, 3),
                "calls": other_calls,
                "avg_us": round(other_ms * 1000.0 / max(1, other_calls), 2),
                "root_cause": "Hybrid FP8 CE 3 Triton sub-kernels + OTHER (~1.99k calls) + OPTIM_CLIP (~1.21k calls).",
                "defrag_action": "Batch grad-clip/foreach vector norms; low priority relative to Clusters 1-4.",
            }
        )

    actionable_targets.sort(key=lambda t: -t["rank_key_ms"])
    for idx, t in enumerate(actionable_targets, 1):
        t["rank"] = idx
        t.pop("rank_key_ms", None)

    result: dict[str, Any] = {
        "schema_version": 1,
        "roofline": roofline,
        "filter_policy": {
            "gemm_ridge_min_avg_us": gemm_ridge_min_avg_us,
            "excluded_mla_tc_kernels": list(_MLA_COMPUTE_KERNELS),
            "source_has_all_kernels": has_all_kernels,
        },
        "conservation_summary": {
            "sum_kernel_ms": round(sum_kernel_ms, 3),
            "total_kernel_launches": total_launches,
            "excluded_crossed_ridge_ms": round(excluded_total_ms, 3),
            "excluded_crossed_ridge_pct": round(100.0 * excluded_total_ms / max(1e-6, sum_kernel_ms), 2),
            "excluded_crossed_ridge_calls": excluded_total_calls,
            "excluded_crossed_ridge_calls_pct": round(
                100.0 * excluded_total_calls / max(1, total_launches), 2
            ),
            "below_ridge_ms": round(below_ridge_total_ms, 3),
            "below_ridge_pct": round(100.0 * below_ridge_total_ms / max(1e-6, sum_kernel_ms), 2),
            "below_ridge_calls": below_ridge_total_calls,
            "below_ridge_calls_pct": round(
                100.0 * below_ridge_total_calls / max(1, total_launches), 2
            ),
            "below_ridge_avg_us": round(below_ridge_avg_us, 2),
            "visible_below_ridge_ms": round(vis_below_total_ms, 3),
            "visible_below_ridge_calls": vis_below_total_calls,
            "dark_matter_below_ridge_ms": round(dark_total_ms, 3),
            "dark_matter_below_ridge_pct": round(100.0 * dark_total_ms / max(1e-6, sum_kernel_ms), 2),
            "dark_matter_below_ridge_calls": dark_total_calls,
            "dark_matter_below_ridge_calls_pct": round(
                100.0 * dark_total_calls / max(1, total_launches), 2
            ),
            "micro_lt10us_pct": round(micro_lt10us_pct, 2),
            "est_micro_lt10us_launches": est_micro_lt10us_launches,
            "est_all_below_ridge_launch_floor_ms": round(below_ridge_total_calls * launch_us / 1000.0, 2),
            "est_micro_lt10us_launch_floor_ms": round(est_micro_lt10us_launches * launch_us / 1000.0, 2),
        },
        "excluded_crossed_ridge_kernels": excluded_kernels,
        "visible_below_ridge_kernels": visible_below_ridge_kernels[:top_n],
        "category_breakdown": category_breakdown,
        "actionable_targets": actionable_targets,
    }

    if xray_report is not None:
        result["xray_reconciliation"] = _reconcile_xray(
            xray_report, e2e_report=e2e_report, gemm_ridge_min_avg_us=gemm_ridge_min_avg_us
        )
    if ops_report is not None:
        result["ops_suites_audit"] = _audit_ops_suites(ops_report, roofline)
    if trace_path is not None:
        result["trace_audit"] = parse_chrome_trace(
            trace_path, gemm_ridge_min_avg_us=gemm_ridge_min_avg_us, top_n=top_n
        )
    return result


def format_text_report(audit: dict[str, Any], *, top_n: int = 20) -> str:
    """Format a concise human-readable terminal report."""
    rf = audit["roofline"]
    cs = audit["conservation_summary"]
    lines: list[str] = []
    lines.append("=" * 108)
    lines.append(f"KERNEL FRAGMENTATION AUDIT (BELOW-RIDGE ONLY) — {rf['gpu_name']}")
    lines.append("=" * 108)
    lines.append(
        f"Roofline: calib_BW={rf['calib_bw_gbs']} GB/s | calib_BF16={rf['calib_bf16_tflops']} TF/s "
        f"(clk={rf['sm_clock_mean_mhz']}/{rf['max_sm_clock_mhz']} MHz = {rf['clock_throttle_ratio']*100:.1f}%, "
        f"eff_BF16={rf['eff_bf16_tflops_throttled']} TF/s)"
    )
    lines.append(
        f"Ridge Points: BF16_calib@boost={rf['bf16_ridge_calib_boost_flop_per_byte']} FLOP/B | "
        f"BF16_throttled={rf['bf16_ridge_throttled_flop_per_byte']} FLOP/B | "
        f"FP8_spec={rf['fp8_ridge_spec_flop_per_byte']} FLOP/B | launch_us={rf['kernel_launch_us']} us"
    )
    lines.append("")
    lines.append("[1] INFLECTION-POINT FILTER & EXACT CONSERVATION")
    lines.append(
        f"  Total GPU kernel time : {cs['sum_kernel_ms']:9.2f} ms across {cs['total_kernel_launches']:6d} launches"
    )
    lines.append(
        f"  EXCLUDED (Crossed)    : {cs['excluded_crossed_ridge_ms']:9.2f} ms ({cs['excluded_crossed_ridge_pct']:5.1f}%) | "
        f"{cs['excluded_crossed_ridge_calls']:6d} launches ({cs['excluded_crossed_ridge_calls_pct']:5.1f}%)"
    )
    lines.append(
        f"  RETAINED (Below-Ridge): {cs['below_ridge_ms']:9.2f} ms ({cs['below_ridge_pct']:5.1f}%) | "
        f"{cs['below_ridge_calls']:6d} launches ({cs['below_ridge_calls_pct']:5.1f}%) | avg={cs['below_ridge_avg_us']:.1f} us"
    )
    lines.append(
        f"    ├─ Visible in report: {cs['visible_below_ridge_ms']:9.2f} ms | {cs['visible_below_ridge_calls']:6d} launches"
    )
    lines.append(
        f"    └─ Dark-matter tail : {cs['dark_matter_below_ridge_ms']:9.2f} ms ({cs['dark_matter_below_ridge_pct']:5.1f}%) | "
        f"{cs['dark_matter_below_ridge_calls']:6d} launches ({cs['dark_matter_below_ridge_calls_pct']:5.1f}%)"
    )
    lines.append(
        f"  Micro-kernels (<10us) : ~{cs['est_micro_lt10us_launches']} launches ({cs['micro_lt10us_pct']:.1f}% of all launches) | "
        f"pure dispatch floor ~{cs['est_micro_lt10us_launch_floor_ms']:.1f} ms (all below-ridge floor ~{cs['est_all_below_ridge_launch_floor_ms']:.1f} ms)"
    )

    lines.append("")
    lines.append("[2] EXCLUDED CROSSED-RIDGE KERNELS (COMPUTE-BOUND)")
    for k in audit["excluded_crossed_ridge_kernels"]:
        lines.append(
            f"  - {k['total_ms']:8.2f} ms ({k['share_pct']:4.1f}%) | calls={k['calls']:5d} avg={k['avg_us']:7.1f} us | "
            f"{k['canonical_category']:12s} | {k['name'][:72]}"
        )

    lines.append("")
    lines.append("[3] BELOW-RIDGE CATEGORY & DARK-MATTER BREAKDOWN")
    lines.append(
        f"  {'Category':14s} | {'Total ms':>9s} | {'Excl ms':>8s} | {'Below ms':>9s} | {'Below Calls':>11s} | "
        f"{'Dark ms':>8s} | {'Dark Calls':>10s} | {'Dark Avg':>9s}"
    )
    lines.append("  " + "-" * 102)
    for c in audit["category_breakdown"]:
        lines.append(
            f"  {c['category']:14s} | {c['total_ms']:9.2f} | {c['excluded_crossed_ridge_ms']:8.2f} | "
            f"{c['below_ridge_ms']:9.2f} | {c['below_ridge_calls']:11d} | "
            f"{c['dark_matter_ms']:8.2f} | {c['dark_matter_calls']:10d} | {c['dark_matter_avg_us']:7.1f} us"
        )

    lines.append("")
    lines.append("[4] PRIORITIZED BELOW-RIDGE FRAGMENTATION CLUSTERS")
    for t in audit["actionable_targets"]:
        lines.append(
            f"  #{t['rank']} {t['cluster']}: {t['below_ridge_ms']:.1f} ms | {t['calls']} calls (avg={t['avg_us']:.1f} us)"
        )
        lines.append(f"      Cause : {t['root_cause']}")
        lines.append(f"      Action: {t['defrag_action']}")

    xr = audit.get("xray_reconciliation")
    if xr:
        lines.append("")
        lines.append("[5] COMPANION X-RAY CALLER RECONCILIATION (WAVE 17 -> WAVE 18)")
        gb = xr["gemm_below_ridge_in_xray_top25"]
        lines.append(
            f"  GEMM_TC X-ray below-ridge tail: {gb['retained_below_ridge_ms']:.2f} ms across "
            f"{gb['retained_below_ridge_calls']} calls (excluded {gb['excluded_dense_ms']:.2f} ms dense TC GEMMs)"
        )
        for k in gb["kernels"][:10]:
            tag_s = f" [{','.join(k['reconciliation_tags'])}]" if k["reconciliation_tags"] else ""
            lines.append(
                f"    - {k['total_ms']:7.2f} ms | calls={k['calls']:5d} avg={k['avg_us']:6.1f} us | "
                f"{k['canonical_category']:13s} | {k['name'][:64]}{tag_s}"
            )
        cm = xr["copy_mem_reconciliation"]
        lines.append(
            f"  COPY_MEM reconciliation: overlapped_optimizer_DMA={cm['overlapped_optimizer_dma_ms']:.1f} ms "
            f"(inside {cm['optimizer_wall_ms']:.1f} ms wall) | superseded_MLP={cm['superseded_compressed_mlp_ms']:.1f} ms | "
            f"active_non_DMA_SM_copy={cm['active_non_dma_copy_ms']:.1f} ms"
        )
        ba = xr["bf16_add_reconciliation"]
        lines.append(
            f"  BF16 add_ reconciliation: active={ba['active_add_ms']:.1f} ms | "
            f"superseded_MLP_add={ba['superseded_mlp_add_ms']:.1f} ms"
        )

    ops = audit.get("ops_suites_audit")
    if ops:
        lines.append("")
        lines.append(
            f"[6] OPERATOR ROOFLINE SUITES: excluded {ops['excluded_count']} CROSSED_RIDGE, "
            f"retained {ops['retained_count']} BELOW_RIDGE"
        )
        for b in ops["retained_below_ridge"][: min(top_n, 15)]:
            lines.append(
                f"  - [{b['suite']:13s}] {b['bound']:11s} | {b['median_ms']:6.3f} ms | "
                f"BW={b['eff_bw_gbs']:5.1f} GB/s | TF={b['eff_tflops']:5.1f} | {b['name']}"
            )

    tr = audit.get("trace_audit")
    if tr:
        lines.append("")
        lines.append(
            f"[7] CHROME TRACE AUDIT ({tr['trace_path']}): "
            f"excluded={tr['excluded_crossed_ridge_ms']:.2f} ms ({tr['excluded_crossed_ridge_calls']} calls) | "
            f"retained={tr['below_ridge_ms']:.2f} ms ({tr['below_ridge_calls']} calls) | "
            f"micro<10us={tr['micro_lt10us_pct']:.1f}%"
        )

    lines.append("=" * 108)
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Standalone below-ridge kernel fragmentation auditor for training performance reports."
    )
    parser.add_argument(
        "--e2e-report",
        type=Path,
        default=Path("runs/modal_l40s_fp8/l40s_wave18_e2e.json"),
        help="Path to E2E performance report JSON.",
    )
    parser.add_argument("--xray-report", type=Path, default=None, help="Optional companion X-ray JSON.")
    parser.add_argument("--ops-report", type=Path, default=None, help="Optional operator suites Roofline JSON.")
    parser.add_argument("--trace", type=Path, default=None, help="Optional raw/gzipped Chrome CUPTI trace.")
    parser.add_argument(
        "--no-companions",
        action="store_true",
        help="Disable auto-discovery of sibling xray/ops companion reports.",
    )
    parser.add_argument("--json-out", type=Path, default=None, help="Optional path to write JSON audit.")
    parser.add_argument("--top-n", type=int, default=30, help="Max kernels/callers to include in detail lists.")
    parser.add_argument(
        "--gemm-ridge-min-avg-us",
        type=float,
        default=150.0,
        help="Minimum avg_us for GEMM_TC kernels to be classified as dense CROSSED_RIDGE (default: 150.0).",
    )
    args = parser.parse_args(argv)

    if not args.e2e_report.is_file():
        print(f"ERROR: E2E report not found: {args.e2e_report}", file=sys.stderr)
        return 2

    e2e_report = _load_json(args.e2e_report)

    xray_path = args.xray_report
    ops_path = args.ops_report
    if not args.no_companions:
        parent = args.e2e_report.parent
        if xray_path is None:
            cand = parent / "l40s_wave17_xray_summary.json"
            if cand.is_file():
                xray_path = cand
        if ops_path is None:
            cand = parent / "audit_l40s_fp8_32l_loop2_64k.json"
            if cand.is_file():
                ops_path = cand

    xray_report = _load_json(xray_path) if (xray_path is not None and xray_path.is_file()) else None
    ops_report = _load_json(ops_path) if (ops_path is not None and ops_path.is_file()) else None

    audit = audit_e2e_report(
        e2e_report,
        xray_report=xray_report,
        ops_report=ops_report,
        trace_path=args.trace,
        gemm_ridge_min_avg_us=args.gemm_ridge_min_avg_us,
        top_n=args.top_n,
    )

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(audit, indent=2), encoding="utf-8")

    print(format_text_report(audit, top_n=args.top_n))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
