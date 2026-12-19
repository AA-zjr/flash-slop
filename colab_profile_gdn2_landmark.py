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


# ===========================================================================
# 1. Hardware Specs, Occupancy Modeling, Roofline & CUPTI Interval Math
# ===========================================================================

@dataclass
class GpuSpec:
    name: str
    cc_major: int
    cc_minor: int
    sm_count: int
    vram_gib: float
    peak_bw_gbs: float
    peak_bf16_tflops: float   # Dense TC with FP32 accumulation (training standard)
    peak_fp16_tflops: float   # Dense TC with FP32 accumulation
    peak_fp8_tflops: float    # Dense FP8 TC
    tdp_w: float
    pcie_gen_bw_gbs: float    # Practical single-dir PCIe ceiling
    max_warps_per_sm: int
    regs_per_sm: int
    max_regs_per_thread: int
    max_smem_per_sm: int
    max_smem_per_cta: int
    max_ctas_per_sm: int


SM120_REF = GpuSpec(
    name="RTX 5090 (sm_120a ref)",
    cc_major=12,
    cc_minor=0,
    sm_count=170,
    vram_gib=32.0,
    peak_bw_gbs=1792.0,
    peak_bf16_tflops=209.5,   # FP32-accum dense BF16 TC (419.0 with FP16 accum)
    peak_fp16_tflops=209.5,
    peak_fp8_tflops=838.0,
    tdp_w=575.0,
    pcie_gen_bw_gbs=56.0,     # PCIe 5.0 x16 practical ceiling
    max_warps_per_sm=48,
    regs_per_sm=65536,
    max_regs_per_thread=255,
    max_smem_per_sm=131072,   # 128 KiB unified L1+SMEM
    max_smem_per_cta=101376,  # 99 KiB max dynamic SMEM/CTA
    max_ctas_per_sm=24,
)


def _lookup_gpu_spec(name: str, cc_major: int, cc_minor: int, sm_count: int, vram_gib: float) -> GpuSpec:
    u = name.upper()
    if "5090" in u or (cc_major == 12 and cc_minor == 0):
        bw, bf16, fp16, fp8, tdp, pcie = 1792.0, 209.5, 209.5, 838.0, 575.0, 56.0
        warps, smem_sm, smem_cta, ctas = 48, 131072, 101376, 24
    elif "H200" in u:
        bw, bf16, fp16, fp8, tdp, pcie = 4800.0, 989.0, 989.0, 1979.0, 700.0, 56.0
        warps, smem_sm, smem_cta, ctas = 64, 233472, 232448, 32
    elif "H100" in u or (cc_major == 9 and cc_minor == 0):
        is_sxm = ("SXM" in u) or (vram_gib >= 78.0 and sm_count >= 128)
        bw = 3350.0 if is_sxm else 2000.0
        bf16 = 989.0 if is_sxm else 756.0
        fp16 = bf16
        fp8 = 1979.0 if is_sxm else 1513.0
        tdp = 700.0 if is_sxm else 350.0
        pcie = 56.0
        warps, smem_sm, smem_cta, ctas = 64, 233472, 232448, 32
    elif "A100" in u or (cc_major == 8 and cc_minor == 0):
        bw = 2039.0 if vram_gib >= 70.0 else 1555.0
        bf16, fp16, fp8, tdp, pcie = 312.0, 312.0, 0.0, (400.0 if vram_gib >= 70.0 else 250.0), 26.0
        warps, smem_sm, smem_cta, ctas = 64, 167936, 166912, 32
    elif "4090" in u:
        bw, bf16, fp16, fp8, tdp, pcie = 1008.0, 165.2, 165.2, 660.6, 450.0, 26.0
        warps, smem_sm, smem_cta, ctas = 48, 102400, 101376, 24
    elif "L40" in u:
        bw, bf16, fp16, fp8, tdp, pcie = 864.0, 362.0, 362.0, 724.0, 350.0, 26.0
        warps, smem_sm, smem_cta, ctas = 48, 102400, 101376, 24
    elif "L4" in u or (cc_major == 8 and cc_minor == 9):
        bw, bf16, fp16, fp8, tdp, pcie = 300.0, 121.0, 121.0, 242.0, 72.0, 24.0
        warps, smem_sm, smem_cta, ctas = 48, 102400, 101376, 24
    elif "T4" in u or (cc_major == 7 and cc_minor == 5):
        bw, bf16, fp16, fp8, tdp, pcie = 320.0, 0.0, 65.0, 0.0, 70.0, 12.0
        warps, smem_sm, smem_cta, ctas = 32, 65536, 65536, 16
    elif "V100" in u or (cc_major == 7 and cc_minor == 0):
        bw, bf16, fp16, fp8, tdp, pcie = 900.0, 0.0, 125.0, 0.0, 300.0, 12.0
        warps, smem_sm, smem_cta, ctas = 64, 98304, 98304, 32
    elif cc_major == 8 and cc_minor == 6:
        bw, bf16, fp16, fp8, tdp, pcie = 600.0, 142.0, 142.0, 0.0, 350.0, 26.0
        warps, smem_sm, smem_cta, ctas = 48, 102400, 101376, 16
    else:
        bw, bf16, fp16, fp8, tdp, pcie = 500.0, 100.0, 100.0, 0.0, 250.0, 24.0
        warps, smem_sm, smem_cta, ctas = 48, 102400, 101376, 16
    return GpuSpec(
        name=name,
        cc_major=cc_major,
        cc_minor=cc_minor,
        sm_count=sm_count,
        vram_gib=vram_gib,
        peak_bw_gbs=bw,
        peak_bf16_tflops=bf16,
        peak_fp16_tflops=fp16,
        peak_fp8_tflops=fp8,
        tdp_w=tdp,
        pcie_gen_bw_gbs=pcie,
        max_warps_per_sm=warps,
        regs_per_sm=65536,
        max_regs_per_thread=255,
        max_smem_per_sm=smem_sm,
        max_smem_per_cta=smem_cta,
        max_ctas_per_sm=ctas,
    )


def _gpu_peak_tflops_for_dtype(spec: GpuSpec, dtype_str: str) -> float:
    d = str(dtype_str).lower()
    if "fp8" in d and spec.peak_fp8_tflops > 0:
        return spec.peak_fp8_tflops
    if "bf16" in d or "bfloat16" in d:
        return spec.peak_bf16_tflops if spec.peak_bf16_tflops > 0 else spec.peak_fp16_tflops
    return spec.peak_fp16_tflops if spec.peak_fp16_tflops > 0 else spec.peak_bf16_tflops


def _align_up(val: int, align: int) -> int:
    return ((val + align - 1) // align) * align


def compute_occupancy(
    spec: GpuSpec,
    n_regs: int,
    shared_bytes: int,
    num_warps: int,
) -> dict[str, Any]:
    """Compute exact register-limited & SMEM-limited occupancy % for a target GPU."""
    num_warps = max(1, int(num_warps))
    n_regs = max(0, int(n_regs))
    shared_bytes = max(0, int(shared_bytes))

    ctas_warp = min(spec.max_ctas_per_sm, spec.max_warps_per_sm // num_warps)
    if n_regs == 0:
        ctas_reg = ctas_warp
    elif n_regs > spec.max_regs_per_thread:
        ctas_reg = 0
    else:
        # NVIDIA warp register allocation granularity: 256 regs per warp.
        regs_per_warp = _align_up(n_regs * 32, 256)
        regs_per_cta = regs_per_warp * num_warps
        ctas_reg = min(ctas_warp, spec.regs_per_sm // max(1, regs_per_cta))

    smem_overflow = shared_bytes > spec.max_smem_per_cta
    if smem_overflow:
        ctas_smem = 0
    elif shared_bytes == 0:
        ctas_smem = ctas_warp
    else:
        smem_alloc = _align_up(shared_bytes, 128)
        ctas_smem = min(ctas_warp, spec.max_smem_per_sm // max(1, smem_alloc))

    active_ctas = min(ctas_warp, ctas_reg, ctas_smem)
    occ_reg_pct = 100.0 * min(ctas_warp, ctas_reg) * num_warps / spec.max_warps_per_sm
    occ_smem_pct = 100.0 * min(ctas_warp, ctas_smem) * num_warps / spec.max_warps_per_sm
    occ_eff_pct = 100.0 * active_ctas * num_warps / spec.max_warps_per_sm

    return {
        "active_ctas": active_ctas,
        "ctas_reg": ctas_reg,
        "ctas_smem": ctas_smem,
        "occ_reg_pct": round(occ_reg_pct, 1),
        "occ_smem_pct": round(occ_smem_pct, 1),
        "occ_eff_pct": round(occ_eff_pct, 1),
        "smem_overflow": smem_overflow,
    }


def merge_intervals(intervals: list[tuple[float, float]]) -> tuple[float, float, float]:
    """Union overlapping [start, end] intervals to compute true GPU busy time.

    Returns:
        (merged_busy, sum_individual, total_span)
    """
    valid = [(float(s), float(e)) for s, e in intervals if e > s]
    if not valid:
        return 0.0, 0.0, 0.0
    valid.sort(key=lambda x: (x[0], x[1]))
    sum_indiv = sum(e - s for s, e in valid)
    cur_s, cur_e = valid[0]
    min_s = cur_s
    max_e = cur_e
    merged_busy = 0.0
    for s, e in valid[1:]:
        if e > max_e:
            max_e = e
        if s <= cur_e:
            if e > cur_e:
                cur_e = e
        else:
            merged_busy += cur_e - cur_s
            cur_s, cur_e = s, e
    merged_busy += cur_e - cur_s
    return merged_busy, sum_indiv, max(0.0, max_e - min_s)


def classify_roofline(
    *,
    eff_tflops: float,
    eff_bw_gbs: float,
    peak_tflops: float,
    peak_bw_gbs: float,
    ai_flops_per_byte: float,
    med_ms: float,
) -> str:
    """Classify an operator against the hardware Roofline ceiling."""
    if med_ms <= 0.0:
        return "UNKNOWN"
    mfu = (100.0 * eff_tflops / peak_tflops) if (eff_tflops > 0 and peak_tflops > 0) else 0.0
    bwu = (100.0 * eff_bw_gbs / peak_bw_gbs) if (eff_bw_gbs > 0 and peak_bw_gbs > 0) else 0.0
    if med_ms < 0.08 and mfu < 35.0 and bwu < 35.0:
        return "LAUNCH"
    if eff_tflops > 0 and eff_bw_gbs > 0 and peak_tflops > 0 and peak_bw_gbs > 0:
        ridge = (peak_tflops * 1000.0) / peak_bw_gbs
        if ai_flops_per_byte >= ridge * 1.15:
            return "COMPUTE" if mfu >= 25.0 else "UNDERUTIL-C"
        if ai_flops_per_byte <= ridge * 0.85:
            return "MEM" if bwu >= 30.0 else "UNDERUTIL-M"
        return "MIXED" if max(mfu, bwu) >= 30.0 else "UNDERUTIL"
    if eff_tflops > 0:
        return "COMPUTE" if mfu >= 25.0 else "UNDERUTIL-C"
    if eff_bw_gbs > 0:
        return "MEM" if bwu >= 30.0 else "UNDERUTIL-M"
    return "-"


def categorize_kernel_name(name: str) -> str:
    """Bucket a raw CUDA/Triton/cuBLAS/CUTLASS kernel name into an anatomical family."""
    n = name.lower()
    if any(k in n for k in ("memcpy", "memset", "catarray", "direct_copy", "index_select", "gather", "scatter", "transpose")):
        return "COPY_MEM"
    if any(k in n for k in ("cce_", "cut_cross_entropy", "_fused_ce_", "liger", "cross_entropy", "nll_loss", "log_softmax", "vocab_parallel")):
        return "LOSS_CUTCE"
    if any(k in n for k in ("gdn2", "kda", "chunk_", "fla_", "wy_", "solve_tril", "fused_qkv_conv", "fused_bw", "headwise_rmsnorm", "causal_conv", "chunk_bwd", "chunk_fwd")):
        return "LINEAR_ATTN"
    if any(k in n for k in ("landmark", "hisa", "flash_fwd", "flash_bwd", "fmha", "sdpa", "remote_sparse", "candidate_", "mla_pack", "_mla_", "_fused_gate_", "mla_landmark", "mla_topk", "mla_remote", "rope", "split_", "_delta_kernel", "_dq_kernel", "_dkdv_kernel")):
        return "MLA_LANDMARK"
    if any(k in n for k in ("muon", "newtonschulz", "lion", "adam", "foreach_", "multi_tensor", "clip_grad", "vector_norm", "l2_norm")):
        return "OPTIM_CLIP"
    if "splitkreduce" in n:
        return "NORM_ACT_ELEM"
    if "gemm" not in n and any(
        k in n
        for k in (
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
    ):
        return "NORM_ACT_ELEM"
    if any(k in n for k in ("gemm", "cutlass", "cublas", "xmma", "nvjet", "sgemm", "hgemm", "bgemm", "bmm", "addmm", "cublaslt", "ampere_bf16", "hopper_", "blackwell_", "sm80_", "sm89_", "sm90_", "sm120_")):
        return "GEMM_TC"
    return "OTHER"


def estimate_model_flops_per_step(
    *,
    batch_size: int,
    seq_len: int,
    real_seq_len: int,
    logical_chunks: int,
    loop_steps: int,
    n_layer: int,
    n_embd: int,
    n_head: int,
    vocab_size: int,
    mixer: str,
    kda_to_mla_ratio: int = 3,
    linear_head_dim: int = 128,
    linear_expand_v: float = 1.0,
    gdn2_bw_rank: int = 0,
    mla_kv_rank: int = 256,
    mla_q_rank: int = 256,
    mla_nope_dim: int = 48,
    mla_rope_dim: int = 16,
    mla_v_dim: int = 64,
    mla_gate_dim: int | None = None,
    landmark_block_size: int = 64,
    remote_top_m: int = 32,
    mtp_enabled: bool = True,
    checkpoint_linear_attn: bool = True,
    checkpoint_linear_attn_stride: int = 1,
    checkpoint_linear_attn_offset: int = 0,
    checkpoint_linear_attn_count: int | None = None,
    checkpoint_mla_mlp: bool = False,
    mlp_fc1_recompute_trunk_count: int = 0,
    mlp_fc1_recompute_mtp: bool = False,
    grad_accum: int = 1,
) -> dict[str, Any]:
    """Analytical FLOPs model per optimizer step (separating useful 3x from recompute +1x)."""
    # Count layer split matching is_kimi_kda_layer: (i + 1) % (ratio + 1) != 0 -> linear, else MLA
    stride = max(1, int(kda_to_mla_ratio) + 1)
    n_mla = sum(1 for i in range(n_layer) if (i + 1) % stride == 0)
    n_lin = n_layer - n_mla
    eff_passes = max(1, int(loop_steps))
    n_tok_chunk = batch_size * seq_len
    n_real_chunk = batch_size * real_seq_len
    D = n_embd
    H = n_head
    Dk = linear_head_dim
    V_lin = max(1, int(round(linear_head_dim * float(linear_expand_v)))) if mixer.lower() == "gdn2" else linear_head_dim
    kd = H * Dk
    vd = H * V_lin

    # Forward FLOPs per chunk (1 pass)
    # 1) Linear attention layer (GDN-2 or KDA)
    if mixer.lower() == "gdn2":
        bw_r = max(0, int(gdn2_bw_rank))
        if bw_r > 0:
            # in_proj (Q,K,V): 2*kd+vd; f_down/g_down: 2*V_lin; b_down/w_down: 2*bw_r; ups; o_proj
            lin_proj_params = (
                D * (2 * kd + vd + 2 * V_lin + 2 * bw_r)
                + V_lin * (kd + vd)
                + bw_r * (kd + vd)
                + vd * D
            )
        else:
            # in_proj: D -> 3*kd + 2*vd + 2*V_lin; f_up: V_lin->kd; g_up: V_lin->vd; o_proj: vd->D
            lin_proj_params = D * (3 * kd + 2 * vd + 2 * V_lin) + V_lin * (kd + vd) + vd * D
    else:
        # KDA: q,k,v (3*kd), f_a/f_b, beta, g_a/g_b, o_proj
        lin_proj_params = D * (3 * kd + 2 * V_lin + H) + V_lin * (kd + vd) + vd * D
    lin_proj_fwd = 2.0 * n_tok_chunk * lin_proj_params
    # Chunk recurrence core (BT=64): intra-chunk QK/KV + inter-chunk state matmuls ~ 4*B*T*H*Dk*(Dk + V_lin)
    lin_core_fwd = 4.0 * n_tok_chunk * H * Dk * (Dk + V_lin)
    one_lin_fwd = lin_proj_fwd + lin_core_fwd

    # 2) MLA layer
    mla_dqk = mla_nope_dim + mla_rope_dim
    eff_mla_gate_dim = H if mla_gate_dim is None else max(0, int(mla_gate_dim))
    mla_proj_params = (
        D * (mla_q_rank + mla_kv_rank + mla_rope_dim + eff_mla_gate_dim)
        + mla_q_rank * (H * mla_dqk)
        + mla_kv_rank * (H * (mla_nope_dim + mla_v_dim))
        + (H * mla_v_dim) * D
    )
    mla_proj_fwd = 2.0 * n_tok_chunk * mla_proj_params
    # Causal local attention: 2 * (1/2) * 2 * B * H * T^2 * D_qk = 2 * B * H * T^2 * D_qk (QK^T + PV)
    mla_local_attn_fwd = 2.0 * batch_size * H * (seq_len ** 2) * mla_dqk
    # Remote sparse Landmark attention (for chunks > 0): 4 * B * H * T * (top_m * BLK) * D_qk
    mla_remote_attn_fwd = 4.0 * batch_size * H * seq_len * (remote_top_m * landmark_block_size) * mla_dqk
    one_mla_local_fwd = mla_proj_fwd + mla_local_attn_fwd

    # 3) MLP layer (D -> 4D -> D)
    one_mlp_fwd = 2.0 * n_tok_chunk * (2 * D * 4 * D)

    # 4) LM head (+ MTP)
    lm_head_fwd = 2.0 * n_real_chunk * D * vocab_size
    mtp_fwd = 0.0
    if mtp_enabled:
        # 1 MTP block (linear attn + MLP) + eh_proj (2D->D) + MTP lm_head
        mtp_fwd = one_lin_fwd + one_mlp_fwd + 2.0 * n_real_chunk * (2 * D * D) + lm_head_fwd

    total_useful_fwd = 0.0
    total_recompute_fwd = 0.0
    for c_idx in range(logical_chunks):
        has_remote = (c_idx > 0) and (logical_chunks > 1)
        prefix_len = min(c_idx * seq_len, max(0, (logical_chunks - 1) * seq_len))
        # Prefix expansion GEMM on remote chunks: B * NP * kv_rank * H * (nope + v) * 2
        mla_prefix_expand_fwd = (
            2.0 * batch_size * prefix_len * mla_kv_rank * H * (mla_nope_dim + mla_v_dim)
            if has_remote else 0.0
        )
        chunk_lin = eff_passes * n_lin * one_lin_fwd
        chunk_mla = eff_passes * n_mla * (
            one_mla_local_fwd + (mla_remote_attn_fwd + mla_prefix_expand_fwd if has_remote else 0.0)
        )
        chunk_mlp = eff_passes * n_layer * one_mlp_fwd
        total_useful_fwd += chunk_lin + chunk_mla + chunk_mlp + lm_head_fwd + mtp_fwd
        if checkpoint_linear_attn:
            if checkpoint_linear_attn_count is not None:
                _n_lin_ckpt = max(0, min(n_lin, int(checkpoint_linear_attn_count)))
            else:
                _l_stride = max(1, int(checkpoint_linear_attn_stride))
                _l_off = int(checkpoint_linear_attn_offset) % _l_stride
                _n_lin_ckpt = sum(1 for _k in range(n_lin) if (_k % _l_stride) == _l_off)
            total_recompute_fwd += eff_passes * _n_lin_ckpt * one_lin_fwd
        if checkpoint_mla_mlp:
            total_recompute_fwd += eff_passes * n_mla * one_mlp_fwd
        if mlp_fc1_recompute_trunk_count > 0:
            total_recompute_fwd += eff_passes * min(n_layer, int(mlp_fc1_recompute_trunk_count)) * 0.5 * one_mlp_fwd
        if mtp_enabled and mlp_fc1_recompute_mtp:
            total_recompute_fwd += 0.5 * one_mlp_fwd

    ga = max(1, int(grad_accum))
    total_useful_fwd *= ga
    total_recompute_fwd *= ga
    # Standard training FLOPs (MFU convention): 3x forward (1x fwd + 2x bwd)
    useful_total_flops = 3.0 * total_useful_fwd
    executed_total_flops = useful_total_flops + total_recompute_fwd
    return {
        "n_linear_layers": n_lin,
        "n_mla_layers": n_mla,
        "mla_gate_dim": eff_mla_gate_dim,
        "useful_fwd_tflops": round(total_useful_fwd / 1e12, 4),
        "useful_total_tflops": round(useful_total_flops / 1e12, 4),
        "recompute_tflops": round(total_recompute_fwd / 1e12, 4),
        "executed_total_tflops": round(executed_total_flops / 1e12, 4),
        "recompute_overhead_pct": round(100.0 * total_recompute_fwd / max(1.0, useful_total_flops), 1),
    }


# ===========================================================================
# 2. Live NVML Hardware Monitor (SM%, Mem%, Power, Clocks, Temp, Throttle)
# ===========================================================================

_NVML_THROTTLE_BITS = (
    (0x0000000000000001, "GpuIdle"),
    (0x0000000000000002, "AppsClocksSetting"),
    (0x0000000000000004, "SwPowerCap"),
    (0x0000000000000008, "HwSlowdown"),
    (0x0000000000000010, "SyncBoost"),
    (0x0000000000000020, "SwThermal"),
    (0x0000000000000040, "HwThermal"),
    (0x0000000000000080, "HwPowerBrake"),
)


def decode_nvml_throttle_mask(mask: int) -> list[str]:
    reasons = [label for bit, label in _NVML_THROTTLE_BITS if mask & bit]
    return reasons if reasons else ["None"]


class NVMLHardwareMonitor:
    """Background daemon polling real GPU hardware counters during E2E execution."""

    def __init__(self, device_index: int = 0, interval_s: float = 0.05, enabled: bool = True):
        self.device_index = int(device_index)
        self.interval_s = float(interval_s)
        self.enabled = bool(enabled)
        self._backend = "disabled"
        self._pynvml = None
        self._handle = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._samples: list[dict[str, Any]] = []
        self._static: dict[str, Any] = {}
        self._error: str | None = None

        if not self.enabled:
            return

        # 1) Prefer pynvml (zero subprocess overhead, ~50ms resolution)
        try:
            import pynvml  # type: ignore

            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_index)
            self._pynvml = pynvml
            self._handle = handle
            self._backend = "pynvml"
            try:
                self._static["power_limit_w"] = round(pynvml.nvmlDeviceGetEnforcedPowerLimit(handle) / 1000.0, 1)
            except Exception:
                try:
                    self._static["power_limit_w"] = round(pynvml.nvmlDeviceGetPowerManagementLimit(handle) / 1000.0, 1)
                except Exception:
                    self._static["power_limit_w"] = None
            try:
                self._static["max_sm_clock_mhz"] = int(pynvml.nvmlDeviceGetMaxClockInfo(handle, pynvml.NVML_CLOCK_SM))
            except Exception:
                self._static["max_sm_clock_mhz"] = None
            try:
                self._static["max_mem_clock_mhz"] = int(pynvml.nvmlDeviceGetMaxClockInfo(handle, pynvml.NVML_CLOCK_MEM))
            except Exception:
                self._static["max_mem_clock_mhz"] = None
            try:
                mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
                self._static["driver_total_vram_mib"] = round(mem.total / (1024.0 ** 2), 1)
            except Exception:
                self._static["driver_total_vram_mib"] = None
            return
        except Exception as exc:
            self._error = f"pynvml unavailable ({exc!r}); trying nvidia-smi"

        # 2) Fallback: nvidia-smi CSV query (coarser interval to avoid CPU interference)
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    f"--id={self.device_index}",
                    "--query-gpu=power.limit,clocks.max.sm,clocks.max.memory,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=3.0,
            ).strip()
            parts = [p.strip() for p in out.split(",")]
            if len(parts) >= 4:
                self._static["power_limit_w"] = _safe_float(parts[0])
                self._static["max_sm_clock_mhz"] = _safe_float(parts[1])
                self._static["max_mem_clock_mhz"] = _safe_float(parts[2])
                self._static["driver_total_vram_mib"] = _safe_float(parts[3])
            self._backend = "nvidia-smi"
            self.interval_s = max(self.interval_s, 0.25)
            self._error = None
        except Exception as exc2:
            self._backend = "unavailable"
            self._error = f"{self._error}; nvidia-smi failed ({exc2!r})"

    def sample_once(self) -> dict[str, Any] | None:
        if self._backend == "pynvml" and self._pynvml is not None and self._handle is not None:
            nv = self._pynvml
            h = self._handle
            rec: dict[str, Any] = {"ts": time.monotonic()}
            try:
                u = nv.nvmlDeviceGetUtilizationRates(h)
                rec["sm_util_pct"] = float(u.gpu)
                rec["mem_util_pct"] = float(u.memory)
            except Exception:
                pass
            try:
                rec["power_w"] = float(nv.nvmlDeviceGetPowerUsage(h)) / 1000.0
            except Exception:
                pass
            try:
                rec["sm_clock_mhz"] = float(nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_SM))
                rec["mem_clock_mhz"] = float(nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_MEM))
            except Exception:
                pass
            try:
                rec["temp_c"] = float(nv.nvmlDeviceGetTemperature(h, nv.NVML_TEMPERATURE_GPU))
            except Exception:
                pass
            try:
                mem = nv.nvmlDeviceGetMemoryInfo(h)
                rec["driver_vram_used_mib"] = float(mem.used) / (1024.0 ** 2)
            except Exception:
                pass
            try:
                mask = int(nv.nvmlDeviceGetCurrentClocksThrottleReasons(h))
                rec["throttle_mask"] = mask
                rec["throttle_reasons"] = decode_nvml_throttle_mask(mask)
            except Exception:
                pass
            return rec
        if self._backend == "nvidia-smi":
            try:
                out = subprocess.check_output(
                    [
                        "nvidia-smi",
                        f"--id={self.device_index}",
                        "--query-gpu=utilization.gpu,utilization.memory,power.draw,clocks.current.sm,clocks.current.memory,temperature.gpu,memory.used",
                        "--format=csv,noheader,nounits",
                    ],
                    text=True,
                    timeout=2.0,
                ).strip()
                parts = [p.strip() for p in out.split(",")]
                if len(parts) >= 7:
                    return {
                        "ts": time.monotonic(),
                        "sm_util_pct": _safe_float(parts[0]),
                        "mem_util_pct": _safe_float(parts[1]),
                        "power_w": _safe_float(parts[2]),
                        "sm_clock_mhz": _safe_float(parts[3]),
                        "mem_clock_mhz": _safe_float(parts[4]),
                        "temp_c": _safe_float(parts[5]),
                        "driver_vram_used_mib": _safe_float(parts[6]),
                    }
            except Exception:
                return None
        return None

    def start(self) -> None:
        if self._backend not in ("pynvml", "nvidia-smi"):
            return
        self._samples.clear()
        self._stop.clear()

        def _loop():
            while not self._stop.is_set():
                s = self.sample_once()
                if s is not None:
                    self._samples.append(s)
                self._stop.wait(self.interval_s)

        self._thread = threading.Thread(target=_loop, name="nvml-monitor", daemon=True)
        self._thread.start()

    def stop(self) -> dict[str, Any]:
        if self._thread is not None:
            self._stop.set()
            self._thread.join(timeout=2.0)
            self._thread = None
        # Take one final point if window was shorter than interval
        if not self._samples and self._backend in ("pynvml", "nvidia-smi"):
            s = self.sample_once()
            if s is not None:
                self._samples.append(s)
        return self.summarize()

    def current_driver_vram_mib(self) -> float | None:
        s = self.sample_once()
        if s is None:
            return None
        v = s.get("driver_vram_used_mib")
        return round(float(v), 1) if v is not None else None

    def summarize(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "backend": self._backend,
            "samples": len(self._samples),
            "error": self._error,
            **self._static,
        }
        if not self._samples:
            return out

        def _stat(key: str) -> dict[str, float] | None:
            vals = [float(s[key]) for s in self._samples if s.get(key) is not None]
            if not vals:
                return None
            vals.sort()
            return {
                "mean": round(sum(vals) / len(vals), 1),
                "p50": round(vals[len(vals) // 2], 1),
                "p90": round(vals[min(len(vals) - 1, int(0.9 * len(vals)))], 1),
                "min": round(vals[0], 1),
                "max": round(vals[-1], 1),
            }

        for k in ("sm_util_pct", "mem_util_pct", "power_w", "sm_clock_mhz", "mem_clock_mhz", "temp_c", "driver_vram_used_mib"):
            st = _stat(k)
            if st is not None:
                out[k] = st

        if out.get("power_w") and self._static.get("power_limit_w"):
            out["power_tdp_pct"] = round(100.0 * out["power_w"]["mean"] / float(self._static["power_limit_w"]), 1)
        if out.get("sm_clock_mhz") and self._static.get("max_sm_clock_mhz"):
            out["sm_clock_pct_of_max"] = round(100.0 * out["sm_clock_mhz"]["mean"] / float(self._static["max_sm_clock_mhz"]), 1)

        # Aggregate active non-idle throttle flags
        throttle_counts: dict[str, int] = {}
        for s in self._samples:
            for r in s.get("throttle_reasons", []):
                if r not in ("None", "GpuIdle"):
                    throttle_counts[r] = throttle_counts.get(r, 0) + 1
        out["throttle_events"] = throttle_counts
        return out


def _safe_float(s: str) -> float | None:
    try:
        return float(s)
    except Exception:
        return None


# ===========================================================================
# 3. Empirical Hardware Micro-Calibration ([0])
# ===========================================================================

def run_hardware_calibration(torch_mod, gpu: GpuSpec, dtype) -> dict[str, Any]:
    """Measure true achievable HBM BW, GEMM TFLOPS, PCIe H2D/D2H BW, and launch floor."""
    calib: dict[str, Any] = {
        "status": "ok",
        "dtype": str(dtype).replace("torch.", ""),
        "errors": [],
    }

    def _time_cuda_fn(fn: Callable[[], Any], warmup: int = 5, iters: int = 15) -> float:
        torch_mod.cuda.synchronize()
        for _ in range(warmup):
            fn()
        torch_mod.cuda.synchronize()
        ts: list[float] = []
        for _ in range(iters):
            s = torch_mod.cuda.Event(enable_timing=True)
            e = torch_mod.cuda.Event(enable_timing=True)
            s.record()
            fn()
            e.record()
            e.synchronize()
            ts.append(float(s.elapsed_time(e)))
        ts.sort()
        return ts[len(ts) // 2]

    # (a) HBM streaming copy bandwidth (read + write)
    try:
        n_bytes = (128 if gpu.vram_gib < 20.0 else 256) * 1024 * 1024
        n_elems = n_bytes // 4
        src = torch_mod.empty(n_elems, device="cuda", dtype=torch_mod.float32)
        dst = torch_mod.empty_like(src)
        med_ms = _time_cuda_fn(lambda: dst.copy_(src), warmup=5, iters=15)
        bw_gbs = (2.0 * n_bytes) / (med_ms * 1e-3) / 1e9
        calib["hbm_copy_ms"] = round(med_ms, 3)
        calib["hbm_bw_gbs"] = round(bw_gbs, 1)
        calib["hbm_bw_pct_of_peak"] = round(100.0 * bw_gbs / max(1.0, gpu.peak_bw_gbs), 1)
        del src, dst
        _cleanup_cuda(torch_mod)
    except Exception as exc:
        calib["errors"].append(f"hbm_calib: {exc!r}")

    # (b) Dense GEMM TFLOPS (4096^3 in active dtype + TF32/FP32)
    try:
        N = 4096
        a = torch_mod.randn((N, N), device="cuda", dtype=dtype)
        b = torch_mod.randn((N, N), device="cuda", dtype=dtype)
        med_ms = _time_cuda_fn(lambda: torch_mod.mm(a, b), warmup=6, iters=15)
        tflops = (2.0 * (N ** 3)) / (med_ms * 1e-3) / 1e12
        peak_t = _gpu_peak_tflops_for_dtype(gpu, str(dtype))
        calib["gemm_4096_ms"] = round(med_ms, 3)
        calib["gemm_tflops"] = round(tflops, 1)
        calib["gemm_pct_of_peak"] = round(100.0 * tflops / max(1e-6, peak_t), 1) if peak_t > 0 else 0.0
        del a, b

        a32 = torch_mod.randn((N, N), device="cuda", dtype=torch_mod.float32)
        b32 = torch_mod.randn((N, N), device="cuda", dtype=torch_mod.float32)
        med32_ms = _time_cuda_fn(lambda: torch_mod.mm(a32, b32), warmup=4, iters=10)
        calib["gemm_fp32_tf32_tflops"] = round((2.0 * (N ** 3)) / (med32_ms * 1e-3) / 1e12, 1)
        del a32, b32
        _cleanup_cuda(torch_mod)
    except Exception as exc:
        calib["errors"].append(f"gemm_calib: {exc!r}")

    # (c) Pinned Host <-> GPU PCIe bandwidth (critical for Muon CPU offload)
    try:
        p_bytes = 128 * 1024 * 1024
        host_pin = torch_mod.empty(p_bytes // 4, dtype=torch_mod.float32, pin_memory=True)
        dev_buf = torch_mod.empty(p_bytes // 4, dtype=torch_mod.float32, device="cuda")
        h2d_ms = _time_cuda_fn(lambda: dev_buf.copy_(host_pin, non_blocking=True), warmup=3, iters=10)
        d2h_ms = _time_cuda_fn(lambda: host_pin.copy_(dev_buf, non_blocking=True), warmup=3, iters=10)
        calib["pcie_h2d_gbs"] = round((p_bytes / (h2d_ms * 1e-3)) / 1e9, 2)
        calib["pcie_d2h_gbs"] = round((p_bytes / (d2h_ms * 1e-3)) / 1e9, 2)
        calib["pcie_h2d_pct_of_link"] = round(100.0 * calib["pcie_h2d_gbs"] / max(1.0, gpu.pcie_gen_bw_gbs), 1)
        del host_pin, dev_buf
        _cleanup_cuda(torch_mod)
    except Exception as exc:
        calib["errors"].append(f"pcie_calib: {exc!r}")

    # (d) CPU->GPU tiny kernel launch latency floor
    try:
        tiny = torch_mod.zeros((1,), device="cuda", dtype=torch_mod.float32)
        n_launches = 200
        torch_mod.cuda.synchronize()
        for _ in range(20):
            tiny.add_(1.0)
        torch_mod.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n_launches):
            tiny.add_(1.0)
        torch_mod.cuda.synchronize()
        dt_us = (time.perf_counter() - t0) * 1e6 / n_launches
        calib["kernel_launch_us"] = round(dt_us, 2)
        del tiny
    except Exception as exc:
        calib["errors"].append(f"launch_calib: {exc!r}")

    return calib


# ===========================================================================
# 4. Repo Path Setup, Full-Stack Probing & Triton Over-Fusion Inspector
# ===========================================================================

def setup_repo_paths(repo_root: Path) -> dict[str, Any]:
    """Configure sys.path matching train.py overlays and probe full backend stack."""
    diag: dict[str, Any] = {
        "repo_root": str(repo_root),
        "overlay_dir_exists": (repo_root / "speed" / "overlays" / "fla").is_dir(),
        "local_fla_dir_exists": (repo_root / "fla" / "fla" / "ops" / "gdn2").is_dir(),
        "source_site_env_before": os.environ.get("SOURCE_SITE"),
        "overlay_has_bundled_fallback": False,
        "overlay_shadow_collision_detected": False,
        "overlay_shadow_note": "",
        "fla_file": None,
        "fla_path": None,
        "fla_gdn2_spec": None,
        "fla_gdn2_file": None,
        "fla_gdn2_import_error": None,
        "backends": {},
    }

    overlay_fla = repo_root / "speed" / "overlays" / "fla"
    overlay_cutce = repo_root / "speed" / "overlays" / "cutce"
    overlay_flash = repo_root / "speed" / "overlays" / "flash"
    local_fla_dir = repo_root / "fla"

    overlay_init = overlay_fla / "fla" / "__init__.py"
    overlay_ops_init = overlay_fla / "fla" / "ops" / "__init__.py"
    if overlay_init.is_file() and overlay_ops_init.is_file():
        txt_root = overlay_init.read_text(encoding="utf-8", errors="ignore")
        txt_ops = overlay_ops_init.read_text(encoding="utf-8", errors="ignore")
        has_bundled = ("_bundled" in txt_root) and ("_bundled" in txt_ops)
        diag["overlay_has_bundled_fallback"] = has_bundled
        if not has_bundled and "SOURCE_SITE" in txt_root and not os.environ.get("SOURCE_SITE"):
            diag["overlay_shadow_collision_detected"] = True
            diag["overlay_shadow_note"] = (
                "speed/overlays/fla/fla/__init__.py only appends SOURCE_SITE/fla to __path__; "
                "prepending speed/overlays/fla without SOURCE_SITE shadows fla.ops.gdn2!"
            )
        elif has_bundled:
            diag["overlay_shadow_note"] = (
                "speed/overlays/fla appends bundled repo fla/fla and fla/fla/ops to __path__ "
                "(safe even when SOURCE_SITE is unset)."
            )

    ordered_paths = [str(repo_root)]
    prefer_cutce_overlay = (
        os.environ.get("CUTCE_DISABLE_OVERLAY", "0") != "1"
        and (
            os.environ.get("CUTCE_USE_OVERLAY", "auto").strip().lower() == "1"
            or os.environ.get("CUTCE_REQUIRE_SM120_STATIC", "0") == "1"
        )
    )
    for d in (overlay_fla, overlay_flash, local_fla_dir):
        if d.is_dir():
            ordered_paths.append(str(d))
    if overlay_cutce.is_dir() and os.environ.get("CUTCE_DISABLE_OVERLAY", "0") != "1":
        if prefer_cutce_overlay:
            ordered_paths.insert(2, str(overlay_cutce))
        elif str(overlay_cutce) not in sys.path:
            # Prefer official PyPI cut-cross-entropy on ALL GPUs (incl. SM120); keep overlay as tail fallback
            sys.path.append(str(overlay_cutce))
    for p in reversed(ordered_paths):
        if p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)

    try:
        spec = importlib.util.find_spec("fla.ops.gdn2")
        diag["fla_gdn2_spec"] = spec.origin if spec is not None else None
        if "fla" in sys.modules:
            fla_mod = sys.modules["fla"]
            diag["fla_file"] = getattr(fla_mod, "__file__", None)
            diag["fla_path"] = list(getattr(fla_mod, "__path__", []))
    except Exception as exc:
        diag["fla_gdn2_import_error"] = repr(exc)

    def _probe(mod_name: str) -> dict[str, Any]:
        try:
            m = __import__(mod_name, fromlist=["*"])
            return {
                "available": True,
                "version": getattr(m, "__version__", None),
                "file": getattr(m, "__file__", None),
            }
        except Exception as exc:
            return {"available": False, "error": repr(exc)}

    for key, mname in (
        ("torch", "torch"),
        ("triton", "triton"),
        ("fla_gdn2", "fla.ops.gdn2"),
        ("fla_kda", "fla.ops.kda"),
        ("flash_attn", "flash_attn"),
        ("cut_cross_entropy", "cut_cross_entropy"),
        ("liger_kernel", "liger_kernel"),
        ("transformer_engine", "transformer_engine.pytorch"),
        ("bitsandbytes", "bitsandbytes"),
        ("pynvml", "pynvml"),
    ):
        res = _probe(mname)
        diag["backends"][key] = res
        if key == "fla_gdn2":
            if res["available"]:
                diag["fla_gdn2_file"] = res["file"]
                if "fla" in sys.modules:
                    diag["fla_file"] = getattr(sys.modules["fla"], "__file__", None)
                    diag["fla_path"] = list(getattr(sys.modules["fla"], "__path__", []))
            else:
                diag["fla_gdn2_import_error"] = res.get("error")

    diag["source_site_env_after"] = os.environ.get("SOURCE_SITE")
    return diag


def _unwrap_triton_jit(obj: Any) -> Any:
    seen = set()
    cur = obj
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        cls_name = type(cur).__name__
        if cls_name == "JITFunction" or (hasattr(cur, "cache") and hasattr(cur, "fn") and not hasattr(cur, "configs")):
            return cur
        if hasattr(cur, "fn"):
            cur = cur.fn
        else:
            break
    return None


def _iter_compiled_kernels(cache_obj: Any, _depth: int = 0):
    if cache_obj is None or _depth > 6:
        return
    if isinstance(cache_obj, dict):
        for v in cache_obj.values():
            yield from _iter_compiled_kernels(v, _depth + 1)
    elif isinstance(cache_obj, (tuple, list)):
        for v in cache_obj:
            yield from _iter_compiled_kernels(v, _depth + 1)
    elif hasattr(cache_obj, "n_regs") or hasattr(cache_obj, "metadata"):
        yield cache_obj


def _extract_kernel_stats(ck: Any) -> dict[str, Any]:
    meta = getattr(ck, "metadata", None)
    n_regs = getattr(ck, "n_regs", None)
    if n_regs is None and meta is not None:
        n_regs = getattr(meta, "n_regs", 0)
    n_spills = getattr(ck, "n_spills", None)
    if n_spills is None and meta is not None:
        n_spills = getattr(meta, "n_spills", 0)
    shared = getattr(meta, "shared", None) if meta is not None else None
    if shared is None:
        shared = getattr(ck, "shared", 0)
    num_warps = getattr(meta, "num_warps", None) if meta is not None else None
    if num_warps is None:
        num_warps = getattr(ck, "num_warps", 4)
    num_stages = getattr(meta, "num_stages", None) if meta is not None else None
    if num_stages is None:
        num_stages = getattr(ck, "num_stages", 1)
    kname = getattr(meta, "name", None) if meta is not None else None
    if not kname:
        kname = getattr(ck, "name", "<unknown>")
    asm = getattr(ck, "asm", None) or {}
    ptx_text = asm.get("ptx") if isinstance(asm, dict) else None
    if isinstance(ptx_text, str) and ptx_text:
        ptx_local_ops = len(re.findall(r"\b(?:ld|st)\.local\b", ptx_text))
    else:
        ptx_local_ops = -1
    return {
        "kernel_name": str(kname),
        "n_regs": int(n_regs or 0),
        "n_spills": int(n_spills or 0),
        "ptx_local_ops": int(ptx_local_ops),
        "shared": int(shared or 0),
        "num_warps": int(num_warps or 4),
        "num_stages": int(num_stages or 1),
    }


def inspect_triton_kernels(active_gpu: GpuSpec) -> list[dict[str, Any]]:
    """Scan all loaded speed.*, fla.*, and cut_cross_entropy.* modules for compiled Triton kernels."""
    records: list[dict[str, Any]] = []
    seen_ck_ids: set[int] = set()

    target_prefixes = (
        "speed.gdn2",
        "speed.landmark",
        "speed.mla",
        "speed.kda",
        "speed.rmsnorm",
        "speed.fp8",
        "speed.nvfp4",
        "speed.loss",
        "fla.ops",
        "fla.modules",
        "cut_cross_entropy",
    )
    for mod_name, mod in list(sys.modules.items()):
        if mod is None or not mod_name.startswith(target_prefixes):
            continue
        try:
            attrs = list(vars(mod).items())
        except Exception:
            continue
        for attr_name, obj in attrs:
            jit_fn = _unwrap_triton_jit(obj)
            if jit_fn is None:
                continue
            cache_sources = []
            for cname in ("cache", "device_caches"):
                cval = getattr(jit_fn, cname, None)
                if cval:
                    cache_sources.append(cval)
            if not cache_sources:
                continue
            for csrc in cache_sources:
                for ck in _iter_compiled_kernels(csrc):
                    if id(ck) in seen_ck_ids:
                        continue
                    seen_ck_ids.add(id(ck))
                    st = _extract_kernel_stats(ck)
                    occ_active = compute_occupancy(active_gpu, st["n_regs"], st["shared"], st["num_warps"])
                    occ_sm120 = compute_occupancy(SM120_REF, st["n_regs"], st["shared"], st["num_warps"])
                    flags: list[str] = []
                    ptx_loc = int(st.get("ptx_local_ops", -1))
                    if ptx_loc > 0:
                        flags.append(f"PTX_LOCAL_SPILLS={ptx_loc}")
                    elif st["n_spills"] > 0 and ptx_loc == 0:
                        flags.append(f"IR_SPILLS={st['n_spills']}_PTX_LOCAL=0")
                    elif st["n_spills"] > 0:
                        flags.append(f"SPILLS={st['n_spills']}")
                    if st["n_regs"] > 128:
                        flags.append(f"REGS={st['n_regs']}>128")
                    if st["shared"] > SM120_REF.max_smem_per_cta:
                        flags.append(f"SMEM={st['shared']}>99KiB_SM120_FAIL")
                    elif st["shared"] > 99328:
                        flags.append(f"SMEM={st['shared']}>97KiB")
                    elif st["shared"] > 49152:
                        flags.append(f"SMEM={st['shared']}>48KiB")
                    if occ_sm120["occ_eff_pct"] < 25.0:
                        flags.append(f"SM120_OCC={occ_sm120['occ_eff_pct']}%<25%")
                    records.append({
                        "module": mod_name,
                        "symbol": attr_name,
                        "kernel_name": st["kernel_name"],
                        "n_regs": st["n_regs"],
                        "n_spills": st["n_spills"],
                        "ptx_local_ops": st["ptx_local_ops"],
                        "shared_bytes": st["shared"],
                        "num_warps": st["num_warps"],
                        "num_stages": st["num_stages"],
                        "active_occ_pct": occ_active["occ_eff_pct"],
                        "active_occ_reg_pct": occ_active["occ_reg_pct"],
                        "active_occ_smem_pct": occ_active["occ_smem_pct"],
                        "sm120_occ_pct": occ_sm120["occ_eff_pct"],
                        "sm120_occ_reg_pct": occ_sm120["occ_reg_pct"],
                        "sm120_occ_smem_pct": occ_sm120["occ_smem_pct"],
                        "sm120_smem_overflow": occ_sm120["smem_overflow"],
                        "over_fused": len(flags) > 0,
                        "flags": flags,
                    })

    records.sort(key=lambda r: (not r["over_fused"], -r["n_spills"], -r["shared_bytes"], -r["n_regs"], r["module"], r["symbol"]))
    return records


# ===========================================================================
# 5. Roofline CUDA Timing Harness & Numerical Parity Helper
# ===========================================================================

def _cleanup_cuda(torch_mod):
    gc.collect()
    if torch_mod.cuda.is_available():
        torch_mod.cuda.empty_cache()


def make_bench_runner(torch_mod, gpu: GpuSpec, calib: dict[str, Any], dtype_str: str, warmup: int, iters: int):
    l2_elems = (16 if gpu.vram_gib < 20.0 else 32) * 1024 * 1024
    l2_buf = torch_mod.empty(l2_elems, dtype=torch_mod.int32, device="cuda")
    peak_tflops = _gpu_peak_tflops_for_dtype(gpu, dtype_str)
    calib_tflops = float(calib.get("gemm_tflops") or 0.0)
    calib_bw = float(calib.get("hbm_bw_gbs") or 0.0)

    def bench(
        name: str,
        fn: Callable[[], Any],
        *,
        est_bytes: int = 0,
        est_flops: float = 0.0,
        precision_hint: str | None = None,
        setup_each: Callable[[], None] | None = None,
    ) -> dict[str, Any]:
        torch_mod.cuda.synchronize()
        for _ in range(warmup):
            if setup_each is not None:
                setup_each()
            fn()
        torch_mod.cuda.synchronize()

        torch_mod.cuda.reset_peak_memory_stats()
        base_alloc = torch_mod.cuda.memory_allocated()

        times_ms: list[float] = []
        for _ in range(iters):
            if setup_each is not None:
                setup_each()
            l2_buf.zero_()
            ev_s = torch_mod.cuda.Event(enable_timing=True)
            ev_e = torch_mod.cuda.Event(enable_timing=True)
            ev_s.record()
            fn()
            ev_e.record()
            ev_e.synchronize()
            times_ms.append(float(ev_s.elapsed_time(ev_e)))

        peak_alloc = torch_mod.cuda.max_memory_allocated()
        times_sorted = sorted(times_ms)
        med_ms = times_sorted[len(times_sorted) // 2]
        p90_ms = times_sorted[min(len(times_sorted) - 1, int(0.9 * len(times_sorted)))]
        sec = med_ms * 1e-3

        eff_bw_gbs = (est_bytes / sec / 1e9) if (est_bytes > 0 and sec > 0) else 0.0
        peak_bw_pct = (100.0 * eff_bw_gbs / gpu.peak_bw_gbs) if (eff_bw_gbs > 0 and gpu.peak_bw_gbs > 0) else 0.0
        calib_bw_pct = (100.0 * eff_bw_gbs / calib_bw) if (eff_bw_gbs > 0 and calib_bw > 0) else 0.0

        eff_tflops = (est_flops / sec / 1e12) if (est_flops > 0 and sec > 0) else 0.0
        ref_peak_tf = _gpu_peak_tflops_for_dtype(gpu, precision_hint) if precision_hint else peak_tflops
        mfu_peak_pct = (100.0 * eff_tflops / ref_peak_tf) if (eff_tflops > 0 and ref_peak_tf > 0) else 0.0
        mfu_calib_pct = (100.0 * eff_tflops / calib_tflops) if (eff_tflops > 0 and calib_tflops > 0 and not precision_hint) else 0.0

        ai = (est_flops / est_bytes) if (est_flops > 0 and est_bytes > 0) else 0.0
        bound = classify_roofline(
            eff_tflops=eff_tflops,
            eff_bw_gbs=eff_bw_gbs,
            peak_tflops=calib_tflops if (calib_tflops > 0 and not precision_hint) else ref_peak_tf,
            peak_bw_gbs=calib_bw if calib_bw > 0 else gpu.peak_bw_gbs,
            ai_flops_per_byte=ai,
            med_ms=med_ms,
        )
        peak_delta_mib = max(0, peak_alloc - base_alloc) / (1024.0 ** 2)
        return {
            "name": name,
            "median_ms": round(med_ms, 3),
            "p90_ms": round(p90_ms, 3),
            "est_flops_g": round(est_flops / 1e9, 2),
            "eff_tflops": round(eff_tflops, 2),
            "mfu_peak_pct": round(mfu_peak_pct, 1),
            "mfu_calib_pct": round(mfu_calib_pct, 1),
            "est_bytes_mib": round(est_bytes / (1024.0 ** 2), 2),
            "eff_bw_gbs": round(eff_bw_gbs, 1),
            "peak_bw_pct": round(peak_bw_pct, 1),
            "calib_bw_pct": round(calib_bw_pct, 1),
            "ai": round(ai, 1),
            "bound": bound,
            "peak_vram_delta_mib": round(peak_delta_mib, 2),
        }

    return bench


def check_parity(
    torch_mod,
    ref,
    test,
    *,
    label: str,
    max_rel_l2: float = 0.05,
    min_cos: float = 0.995,
) -> dict[str, Any]:
    """Anti-cheating numerical parity gate comparing reference vs optimized tensor(s)."""
    def _flatten(obj):
        if isinstance(obj, (tuple, list)):
            parts = [t.detach().float().reshape(-1) for t in obj if t is not None]
            return torch_mod.cat(parts) if parts else None
        return obj.detach().float().reshape(-1) if obj is not None else None

    r = _flatten(ref)
    t = _flatten(test)
    if r is None or t is None or r.numel() == 0 or r.shape != t.shape:
        return {
            "label": label,
            "passed": False,
            "reason": f"shape mismatch or None (ref={None if r is None else tuple(r.shape)}, test={None if t is None else tuple(t.shape)})",
        }
    nan_inf = bool((~torch_mod.isfinite(r)).any().item() or (~torch_mod.isfinite(t)).any().item())
    diff = (r - t).abs()
    max_abs = float(diff.max().item())
    r_norm = float(torch_mod.linalg.vector_norm(r).item())
    d_norm = float(torch_mod.linalg.vector_norm(r - t).item())
    rel_l2 = d_norm / max(1e-8, r_norm)
    t_norm = float(torch_mod.linalg.vector_norm(t).item())
    if r_norm > 1e-12 and t_norm > 1e-12:
        cos_sim = float((torch_mod.dot(r, t) / (r_norm * t_norm)).item())
    else:
        cos_sim = 1.0 if max_abs < 1e-6 else 0.0
    passed = (not nan_inf) and (rel_l2 <= max_rel_l2) and (cos_sim >= min_cos)
    return {
        "label": label,
        "max_abs_err": round(max_abs, 6),
        "rel_l2_err": round(rel_l2, 6),
        "cos_sim": round(cos_sim, 6),
        "nan_or_inf": nan_inf,
        "passed": passed,
    }


# ===========================================================================
# 6. End-to-End Training Step Anatomy ([2])
# ===========================================================================

def _auto_e2e_preset(gpu: GpuSpec) -> dict[str, Any]:
    """Select safe, representative E2E model geometry based on GPU VRAM."""
    v = gpu.vram_gib
    if v >= 70.0:
        return {"layers": 32, "seq_len": 16384, "logical_chunks": 4, "checkpoint_mode": "block", "mtp": True}
    if v >= 38.0:
        return {"layers": 16, "seq_len": 16384, "logical_chunks": 2, "checkpoint_mode": "block", "mtp": True}
    if v >= 28.0:
        # RTX 5090 32GB: 16L@16K*2chunks fits comfortably with full optimizer + CUPTI headroom;
        # pass --e2e-layers 32 --logical-chunks 4 for full production envelope.
        return {"layers": 16, "seq_len": 16384, "logical_chunks": 2, "checkpoint_mode": "block", "mtp": True}
    if v >= 20.0:
        # L4 / 4090 24GB
        return {"layers": 8, "seq_len": 8192, "logical_chunks": 2, "checkpoint_mode": "block", "mtp": True}
    # T4 / V100 15-16GB
    return {"layers": 4, "seq_len": 4096, "logical_chunks": 2, "checkpoint_mode": "block", "mtp": True}


class _SimpleGPUMuonAdamW:
    """Portable Muon (fused Triton + batched NS5) + Lion8bit (or fused AdamW fallback) optimizer."""

    def __init__(
        self,
        torch_mod,
        muon_params,
        aux_params,
        *,
        lr: float = 1e-4,
        muon_lr: float = 0.01,
        group_size: int = 4,
        group_max_min_dim: int | None = None,
    ):
        from speed.optim.muon_offload import R22_MUON_GROUP_MAX_MIN_DIM, muon_group_size_for_shape

        self.torch = torch_mod
        self.muon_params = list(muon_params)
        self.aux_params = list(aux_params)
        self.lr = lr
        self.muon_lr = muon_lr
        self.group_size = max(1, int(group_size))
        self.group_max_min_dim = int(
            R22_MUON_GROUP_MAX_MIN_DIM if group_max_min_dim is None else group_max_min_dim
        )
        self.momentum = 0.95
        self.bufs: dict[int, Any] = {}
        self.aux_opt = None
        self.aux_opt_kind = "none"
        if self.aux_params:
            try:
                import bitsandbytes as bnb  # type: ignore[import-not-found]

                if hasattr(bnb.optim, "Lion8bit"):
                    self.aux_opt = bnb.optim.Lion8bit(
                        self.aux_params, lr=lr, betas=(0.9, 0.99), weight_decay=0.0, min_8bit_size=4096
                    )
                    self.aux_opt_kind = "bnb_lion8bit"
            except Exception:
                self.aux_opt = None
            if self.aux_opt is None:
                use_fused = all(p.is_cuda for p in self.aux_params)
                try:
                    self.aux_opt = torch_mod.optim.AdamW(
                        self.aux_params, lr=lr, betas=(0.9, 0.95), weight_decay=0.0, fused=use_fused
                    )
                    self.aux_opt_kind = "adamw_fused_fallback" if use_fused else "adamw_fallback"
                except Exception:
                    self.aux_opt = torch_mod.optim.AdamW(
                        self.aux_params, lr=lr, betas=(0.9, 0.95), weight_decay=0.0
                    )
                    self.aux_opt_kind = "adamw_fallback"
        # Pre-group Muon params by (shape, dtype), honoring R22_MUON_GROUP_MAX_MIN_DIM
        # so large 1280-wide matrices run single-matrix addmm instead of slower baddbmm.
        buckets: dict[tuple[tuple[int, ...], Any], list[Any]] = {}
        for p in self.muon_params:
            buckets.setdefault((tuple(p.shape), p.dtype), []).append(p)
        self.groups: list[list[Any]] = []
        self._batched_groups = 0
        self._single_groups = 0
        self._max_batched_min_dim = 0
        for (shape, _dt), plist in buckets.items():
            eff_gs = muon_group_size_for_shape(
                shape, group_size=self.group_size, max_min_dim=self.group_max_min_dim
            )
            for i in range(0, len(plist), eff_gs):
                grp = plist[i : i + eff_gs]
                self.groups.append(grp)
                if len(grp) > 1:
                    self._batched_groups += 1
                    self._max_batched_min_dim = max(
                        self._max_batched_min_dim, min(int(shape[0]), int(shape[1]))
                    )
                else:
                    self._single_groups += 1

    def get_stats(self) -> dict[str, Any]:
        return {
            "group_size": self.group_size,
            "group_max_min_dim": self.group_max_min_dim,
            "group_count": len(self.groups),
            "batched_groups": self._batched_groups,
            "single_groups": self._single_groups,
            "max_batched_min_dim": self._max_batched_min_dim,
            "aux_opt_kind": self.aux_opt_kind,
        }

    def zero_grad(self, set_to_none: bool = True):
        for p in self.muon_params:
            p.grad = None if set_to_none else (p.grad.zero_() if p.grad is not None else None)
        if self.aux_opt is not None:
            self.aux_opt.zero_grad(set_to_none=set_to_none)

    def step(self):
        from speed.optim.newton_schulz import (
            batched_zeropower_via_newtonschulz5,
            fused_muon_step_2d,
            zeropower_via_newtonschulz5,
        )

        with self.torch.no_grad():
            for grp in self.groups:
                active = [p for p in grp if p.grad is not None]
                if not active:
                    continue
                if len(active) == 1:
                    p = active[0]
                    g = p.grad
                    buf = self.bufs.get(id(p))
                    if buf is None:
                        buf = self.torch.zeros_like(p)
                        self.bufs[id(p)] = buf
                    if not fused_muon_step_2d(
                        p,
                        g,
                        buf,
                        lr=self.muon_lr,
                        momentum=self.momentum,
                        weight_decay=0.0,
                        nesterov=True,
                        steps=5,
                    ):
                        buf.mul_(self.momentum).add_(g)
                        upd = zeropower_via_newtonschulz5(
                            g.add(buf, alpha=self.momentum), steps=5, out_dtype=p.dtype
                        )
                        scale = max(1.0, p.shape[0] / max(1, p.shape[1])) ** 0.5
                        p.add_(upd, alpha=-self.muon_lr * scale)
                else:
                    ns_in = []
                    for p in active:
                        g = p.grad
                        buf = self.bufs.get(id(p))
                        if buf is None:
                            buf = g.detach().clone()
                            self.bufs[id(p)] = buf
                        else:
                            buf.mul_(self.momentum).add_(g)
                        ns_in.append(g.add(buf, alpha=self.momentum))
                    stacked = self.torch.stack(ns_in, dim=0)
                    upds = batched_zeropower_via_newtonschulz5(stacked, steps=5, out_dtype=active[0].dtype)
                    scale = max(1.0, active[0].shape[0] / max(1, active[0].shape[1])) ** 0.5
                    for idx, p in enumerate(active):
                        p.add_(upds[idx], alpha=-self.muon_lr * scale)
        if self.aux_opt is not None:
            self.aux_opt.step()

    def state_vram_bytes(self) -> int:
        total = sum(b.numel() * b.element_size() for b in self.bufs.values())
        if self.aux_opt is not None:
            for st in self.aux_opt.state.values():
                for v in st.values():
                    if self.torch.is_tensor(v) and v.is_cuda:
                        total += v.numel() * v.element_size()
        return total


def _build_e2e_config(
    *,
    gpu: GpuSpec,
    mixer: str,
    n_layer: int,
    n_embd: int,
    n_head: int,
    batch_size: int = 1,
    seq_len: int,
    logical_chunks: int,
    loop_steps: int,
    checkpoint_mode: str,
    precision: str,
    mtp_enabled: bool,
    block_size: int,
    block_top_m: int,
    hisa_top_k: int,
    route_tile: int,
    gdn2_fuse_in_norm: bool,
    use_te: bool,
    use_flash: bool,
    use_cutce: bool,
    use_liger: bool,
    muon_offload_cpu: bool = False,
) -> tuple[Any, dict[str, Any]]:
    """Construct a valid GPTConfig instance adapted cleanly to the active GPU."""
    from speed.landmark.training import LandmarkTrainingGeometry
    from speed.logical_context import LogicalContextGeometry
    from speed.model.config import GPTConfig

    cfg = GPTConfig()
    cc = (gpu.cc_major, gpu.cc_minor)
    can_fp8 = bool(use_te and cc >= (8, 9))
    can_nvfp4 = bool(cc == (12, 0) and n_layer == 32 and n_embd == 1280 and mixer == "kda")

    prec = precision.lower()
    if prec == "auto":
        if can_nvfp4:
            eff_prec = "nvfp4"
        elif can_fp8:
            eff_prec = "fp8"
        else:
            eff_prec = "bf16" if cc >= (8, 0) else "fp16"
    else:
        eff_prec = prec

    if eff_prec == "nvfp4" and not can_nvfp4:
        eff_prec = "fp8" if can_fp8 else ("bf16" if cc >= (8, 0) else "fp16")
    if eff_prec == "fp8" and not can_fp8:
        eff_prec = "bf16" if cc >= (8, 0) else "fp16"

    cfg.vocab_size_requested = 65536
    cfg.vocab_size_multiple = 128
    cfg.vocab_size = 65536
    cfg.block_size = int(seq_len)
    cfg.n_layer = int(n_layer)
    cfg.n_head = int(n_head)
    cfg.n_embd = int(n_embd)
    cfg.loop_steps = int(loop_steps)
    cfg.dropout = 0.0
    cfg.bias = False
    cfg.tie_embeddings = True

    cfg.kimi_linear_enabled = True
    cfg.kda_to_mla_ratio = 3
    cfg.kda_mixer = mixer.lower()
    cfg.gdn2_head_dim = int(os.environ.get("GDN2_HEAD_DIM", "64"))
    cfg.gdn2_expand_v = float(os.environ.get("GDN2_EXPAND_V", "2.0"))
    cfg.gdn2_num_v_heads = int(os.environ.get("GDN2_NUM_V_HEADS", "0") or n_head)
    cfg.gdn2_bw_rank = int(os.environ.get("GDN2_BW_RANK", "128"))
    cfg.gdn2_short_conv_kernel_size = 4
    cfg.gdn2_use_short_conv = True
    cfg.gdn2_allow_neg_eigval = False
    cfg.gdn2_safe_gate = True
    cfg.gdn2_gate_lower_bound = -5.0
    cfg.gdn2_fused = True
    cfg.gdn2_fuse_in_norm = bool(gdn2_fuse_in_norm and use_te)
    cfg.gdn2_decay_precision = "bf16"
    cfg.gdn2_bw_precision = "fp8" if eff_prec == "fp8" else "bf16"
    _out_gate_env = (os.environ.get("GDN2_OUT_GATE_PRECISION") or "").strip().lower()
    cfg.gdn2_out_gate_precision = (
        (_out_gate_env if _out_gate_env else "bf16") if eff_prec == "fp8" else "bf16"
    )
    cfg.kda_head_dim = 128
    cfg.kda_use_fla = True
    cfg.kda_require_fla = False

    # Landmark & logical context geometry (exact train.py calculation)
    cfg.landmark_enabled = True
    cfg.landmark_backend = "triton"
    cfg.landmark_block_size = int(block_size)
    lm_geom = LandmarkTrainingGeometry.from_model_length(
        model_length=cfg.block_size, block_size=cfg.landmark_block_size
    )
    cfg.training_real_context_size = int(lm_geom.real_length)
    cfg.landmark_num_blocks = int(lm_geom.num_blocks)
    cfg.hisa_enabled = True
    cfg.hisa_block_top_m = int(block_top_m)
    cfg.hisa_token_top_k = int(hisa_top_k)
    cfg.landmark_remote_top_m = int(block_top_m)
    cfg.landmark_remote_route_tile = int(route_tile)
    cfg.landmark_remote_route_query_chunk = 2048

    cfg.logical_context_size = int(seq_len) * int(logical_chunks)
    lc_geom = LogicalContextGeometry.from_total_model_positions(
        chunk_model_positions=cfg.block_size,
        chunk_real_tokens=cfg.training_real_context_size,
        total_model_positions=cfg.logical_context_size,
    )
    cfg.logical_context_chunks = int(lc_geom.chunks)
    cfg.logical_real_context_size = int(lc_geom.total_real_tokens)
    cfg.logical_history_model_positions = int(lc_geom.history_model_positions)

    # MLA dimensions
    cfg.mla_use_nope = True
    cfg.mla_attention_backend = "flash" if use_flash else "sdpa"
    cfg.mla_kv_rank = 256
    cfg.mla_q_rank = 256
    cfg.mla_qk_nope_head_dim = 48
    cfg.mla_qk_rope_head_dim = 16
    cfg.mla_v_head_dim = 64
    cfg.mla_fuse_qkv_rope_pack = True
    cfg.mla_recompute_prefix = "auto"
    cfg.gated_attention_enabled = os.environ.get("GATED_ATTENTION", "1").strip() == "1"
    cfg.gated_attention_position = "sdpa"
    cfg.gated_attention_granularity = (os.environ.get("GATED_ATTENTION_GRANULARITY") or "headwise").strip().lower()
    cfg.gated_attention_head_specific = os.environ.get("GATED_ATTENTION_HEAD_SPECIFIC", "1").strip() == "1"
    cfg.gated_attention_activation = (os.environ.get("GATED_ATTENTION_ACTIVATION") or "sigmoid").strip().lower()

    # Precision & fusion flags (mutually exclusive & Colab-safe)
    cfg.fp8_enabled = (eff_prec == "fp8")
    cfg.sm120_fp4_enabled = (eff_prec == "nvfp4")
    _fp8_recipe_env = (os.environ.get("TE_FP8_RECIPE") or "").strip().lower()
    cfg.fp8_recipe = _fp8_recipe_env if _fp8_recipe_env else "delayed"
    cfg.fp8_format = "hybrid"
    _fp8_scope_env = (os.environ.get("FP8_SCOPE") or "").strip().lower()
    cfg.fp8_scope = _fp8_scope_env if _fp8_scope_env else "mlp_mla_kda_qkv_o"
    _mla_in_fp8 = (eff_prec == "fp8") and (
        cfg.fp8_scope in ("mla_proj", "mlp_mla", "mlp_mla_kda_qkv_o", "attn_proj", "all_linear")
    )
    cfg.mla_qkv_a_precision = (
        os.environ.get("MLA_QKV_A_PRECISION") or "bf16"
    ).strip().lower()
    _mla_fused_pipe_env = (os.environ.get("MLA_FUSED_PIPELINE") or "1").strip().lower()
    _mla_slim_act_env = (os.environ.get("MLA_SLIM_SAVED_ACT") or "auto").strip().lower()
    _eff_mla_fp8_slim_act = bool(
        _mla_fused_pipe_env not in ("0", "off", "false")
        and _mla_slim_act_env not in ("0", "off", "false")
        and (_mla_in_fp8 or _mla_slim_act_env in ("1", "true", "on"))
    )
    cfg.mla_fp8_slim_act = _eff_mla_fp8_slim_act
    _mla_gate_env = (os.environ.get("MLA_FUSE_GATE_O_PROJ") or "").strip().lower()
    cfg.mla_fuse_gate_o_proj = (
        (_mla_gate_env in ("1", "true", "yes")) if _mla_gate_env else (not _mla_in_fp8)
    )
    cfg.fp8_include_mtp = (eff_prec == "fp8")
    cfg.fp8_cache_weights = True
    cfg.fp8_require_full_coverage = False
    cfg.fused_mlp_enabled = bool(use_te)
    cfg.fused_mlp_backend = "te"
    cfg.fp8_mlp_compress_act = os.environ.get("FP8_MLP_COMPRESS_ACT", "1") == "1"
    cfg.fp8_mlp_fuse_residual_add = os.environ.get("FP8_MLP_FUSE_RESIDUAL_ADD", "1") == "1"
    cfg.fp8_wgrad_accum_inplace = os.environ.get("FP8_WGRAD_ACCUM_INPLACE", "1") == "1"
    cfg.fuse_rmsnorm = True
    cfg.compile_dense_mlp = False
    cfg.compile_fp8_attention_linears = False

    req_loss = os.environ.get(
        "LOSS_BACKEND", "fused_chunked"
    ).strip().lower()
    if req_loss == "cut" and not use_cutce:
        req_loss = "fused_chunked"
    elif req_loss == "liger" and not use_liger:
        req_loss = "fused_chunked"
    cfg.loss_backend = req_loss
    cfg.lm_head_chunk_size = 512

    # Activation checkpointing (fine-grained Pareto recompute planner when checkpoint_mode='auto')
    ckpt_req = checkpoint_mode.strip().lower()
    ckpt_on = ckpt_req not in ("off", "none", "0", "false")
    _stride_env = (os.environ.get("KDA_BLOCK_CHECKPOINT_STRIDE") or "").strip().lower()
    _kda_ckpt_env = (os.environ.get("KDA_BLOCK_CHECKPOINT") or "").strip().lower()
    _mtp_ckpt_env = (os.environ.get("MTP_CHECKPOINT_BLOCK") or "").strip().lower()
    _gdn2_outer_env = (os.environ.get("GDN2_OUTER_CKPT_LAYERS") or "auto").strip().lower()
    _gdn2_int_mode_env = (os.environ.get("GDN2_INTERNAL_RECOMPUTE_MODE") or "auto").strip().lower()
    _mlp_fc1_env = (os.environ.get("MLP_RECOMPUTE_FC1") or "auto").strip().lower()
    _mlp_fc1_layers_env = (os.environ.get("MLP_RECOMPUTE_FC1_LAYERS") or "auto").strip().lower()
    _mla_pref_env = (os.environ.get("MLA_RECOMPUTE_PREFIX") or "auto").strip().lower()
    _excl_o_env = (os.environ.get("GDN2_CHECKPOINT_EXCLUDE_O_PROJ") or "auto").strip().lower()
    _lr_gates_env = (os.environ.get("GDN2_RECOMPUTE_LOWRANK_GATES") or "auto").strip().lower()
    _save_o_env = (os.environ.get("GDN2_OUTER_SAVE_O_FOR_REPLAY") or "auto").strip().lower()
    from speed.model.config import resolve_recompute_vram_budget_frac

    _budget_raw = os.environ.get("RECOMPUTE_VRAM_BUDGET_FRAC", "auto")
    _budget_frac = resolve_recompute_vram_budget_frac(_budget_raw, int(gpu.vram_gib * (1 << 30)))

    cfg.gdn2_internal_recompute_mode = _gdn2_int_mode_env
    cfg.gdn2_outer_ckpt_layers = _gdn2_outer_env
    cfg.gdn2_recompute_lowrank_gates = _lr_gates_env
    cfg.gdn2_outer_save_o_for_replay = _save_o_env
    cfg.mlp_recompute_fc1 = _mlp_fc1_env
    cfg.mlp_recompute_fc1_layers = _mlp_fc1_layers_env
    cfg.recompute_vram_budget_frac = _budget_frac
    cfg.gdn2_outer_ckpt_ordinals = None
    cfg.gdn2_outer_save_o_ordinals = None
    cfg.gdn2_recompute_lowrank_gates_active = False
    cfg.gdn2_internal_recompute_modes = None
    cfg.mtp_gdn2_internal_recompute_mode = None
    cfg.mlp_recompute_fc1_blocks = None
    cfg.recompute_plan_summary = None

    if not ckpt_on:
        cfg.activation_checkpoint_mode = "off"
        cfg.kda_block_checkpoint = False
        cfg.kda_block_checkpoint_stride = 1
        cfg.mtp_checkpoint_block = False
        cfg.mla_recompute_prefix = "0" if _mla_pref_env in ("", "auto") else _mla_pref_env
        cfg.mlp_recompute_fc1 = "0" if _mlp_fc1_env in ("", "auto") else _mlp_fc1_env
    elif (
        ckpt_req in ("auto", "block")
        and _stride_env in ("", "auto")
        and _kda_ckpt_env in ("", "auto")
        and mixer.lower() == "gdn2"
        and eff_prec != "nvfp4"
    ):
        from speed.model.config import plan_fine_grained_recompute_schedule

        _eff_fp8_mlp_compress = bool(
            cfg.fp8_enabled
            and cfg.fused_mlp_enabled
            and str(cfg.fused_mlp_backend).lower() == "te"
            and cfg.fp8_mlp_compress_act
            and cfg.fp8_recipe in ("delayed", "delayed_scaling", "hybrid", "tensorwise")
        )
        _eff_ce_extra_b = (
            (480 << 20)
            if (
                cfg.loss_backend == "fused_chunked"
                and cfg.fp8_enabled
                and os.environ.get("FUSED_CHUNKED_CE_FP8", "auto").strip().lower() not in ("0", "off", "false")
            )
            else 0
        )
        plan = plan_fine_grained_recompute_schedule(
            kda_mixer=mixer,
            sm120_fp4_enabled=(eff_prec == "nvfp4"),
            n_layer=cfg.n_layer,
            n_embd=cfg.n_embd,
            n_head=cfg.n_head,
            head_dim=cfg.gdn2_head_dim,
            kda_to_mla_ratio=cfg.kda_to_mla_ratio,
            batch_size=batch_size,
            seq_len=seq_len,
            logical_chunks=cfg.logical_context_chunks,
            loop_steps=cfg.loop_steps,
            mtp_enabled=bool(mtp_enabled),
            total_vram_bytes=int(gpu.vram_gib * (1 << 30)),
            budget_frac=_budget_frac,
            gdn2_outer_ckpt_layers=_gdn2_outer_env,
            gdn2_internal_recompute_mode=_gdn2_int_mode_env,
            mlp_recompute_fc1=_mlp_fc1_env,
            mlp_recompute_fc1_layers=_mlp_fc1_layers_env,
            mlp_fc1_supported=not (bool(cfg.fused_mlp_enabled) and str(cfg.fused_mlp_backend).lower() == "te"),
            mla_recompute_prefix=_mla_pref_env,
            mtp_checkpoint_block=_mtp_ckpt_env if _mtp_ckpt_env else "auto",
            gdn2_exclude_o_proj=_excl_o_env,
            gdn2_recompute_lowrank_gates=_lr_gates_env,
            gdn2_outer_save_o=_save_o_env,
            muon_offload_cpu=bool(muon_offload_cpu),
            expand_v=cfg.gdn2_expand_v,
            gdn2_bw_rank=cfg.gdn2_bw_rank,
            fp8_mlp_compress_act=_eff_fp8_mlp_compress,
            extra_ce_scratch_b=_eff_ce_extra_b,
            gdn2_skip_core_tier=os.environ.get("GDN2_RECOMPUTE_SKIP_CORE", "auto"),
            mla_fp8_slim_act=_eff_mla_fp8_slim_act,
        )
        outer_ords = plan["gdn2_outer_ckpt_ordinals"]
        cfg.gdn2_outer_ckpt_ordinals = outer_ords if outer_ords else None
        save_o_ords = plan["gdn2_outer_save_o_ordinals"]
        cfg.gdn2_outer_save_o_ordinals = save_o_ords if save_o_ords else None
        cfg.gdn2_recompute_lowrank_gates_active = bool(plan["gdn2_recompute_lowrank_gates_active"])
        cfg.gdn2_internal_recompute_modes = plan["gdn2_internal_recompute_modes"]
        cfg.mtp_gdn2_internal_recompute_mode = plan["mtp_gdn2_internal_recompute_mode"]
        mlp_blks = plan["mlp_recompute_fc1_blocks"]
        cfg.mlp_recompute_fc1_blocks = mlp_blks if mlp_blks else None
        cfg.mla_recompute_prefix = plan["mla_recompute_prefix"]
        cfg.gdn2_checkpoint_exclude_o_proj = plan["gdn2_exclude_o_proj"]
        cfg.mtp_checkpoint_block = bool(plan["mtp_checkpoint_block"])
        cfg.kda_block_checkpoint = len(outer_ords) > 0
        cfg.kda_block_checkpoint_stride = 1
        cfg.activation_checkpoint_mode = (
            "block" if (cfg.kda_block_checkpoint or cfg.mtp_checkpoint_block) else "off"
        )
        cfg.recompute_plan_summary = plan["summary"]
    else:
        cfg.activation_checkpoint_mode = "block"
        cfg.kda_block_checkpoint = True if _kda_ckpt_env in ("", "auto") else (_kda_ckpt_env == "1")
        if _stride_env not in ("", "auto"):
            cfg.kda_block_checkpoint_stride = max(1, int(_stride_env))
        elif mixer.lower() == "gdn2" and eff_prec != "nvfp4":
            from speed.model.config import resolve_default_gdn2_checkpoint_stride
            cfg.kda_block_checkpoint_stride = resolve_default_gdn2_checkpoint_stride(
                kda_mixer=mixer,
                sm120_fp4_enabled=(eff_prec == "nvfp4"),
                n_layer=cfg.n_layer,
                kda_to_mla_ratio=cfg.kda_to_mla_ratio,
                batch_size=batch_size,
                seq_len=seq_len,
                n_head=cfg.n_head,
                head_dim=cfg.gdn2_head_dim,
            )
        else:
            cfg.kda_block_checkpoint_stride = 1
        cfg.mtp_checkpoint_block = True if _mtp_ckpt_env in ("", "auto") else (_mtp_ckpt_env == "1")
        cfg.mla_recompute_prefix = _mla_pref_env if _mla_pref_env else "auto"
        cfg.gdn2_checkpoint_exclude_o_proj = _excl_o_env if _excl_o_env else "auto"
    cfg.kda_block_checkpoint_offset = int(os.environ.get("KDA_BLOCK_CHECKPOINT_OFFSET", "0")) % cfg.kda_block_checkpoint_stride
    cfg.mla_block_checkpoint = bool(cfg.activation_checkpoint_mode != "off")
    cfg.fp8_mlp_checkpoint = os.environ.get(
        "FP8_MLP_CHECKPOINT",
        "auto" if cfg.activation_checkpoint_mode != "off" else "0",
    ).strip().lower()

    # MTP & Loss
    cfg.mtp_enabled = bool(mtp_enabled)
    cfg.mtp_depth = 1
    cfg.mtp_loss_weight = 0.1
    cfg.mtp_compile = False
    _mtp_pad_default = 16 if (cfg.fp8_enabled and cfg.fp8_include_mtp) else 1
    _mtp_pad = max(1, int(os.environ.get("MTP_PAD_TO_MULTIPLE", str(_mtp_pad_default))))
    if cfg.fp8_enabled and cfg.fp8_include_mtp and (_mtp_pad % 16 != 0):
        _mtp_pad = ((_mtp_pad + 15) // 16) * 16
    cfg.mtp_pad_to_multiple = _mtp_pad

    meta = {
        "effective_precision": eff_prec,
        "fp8_scope": cfg.fp8_scope,
        "mla_qkv_a_precision": cfg.mla_qkv_a_precision,
        "mla_fp8_slim_act": cfg.mla_fp8_slim_act,
        "gated_attention_granularity": cfg.gated_attention_granularity,
        "loss_backend": cfg.loss_backend,
        "fused_mlp_enabled": cfg.fused_mlp_enabled,
        "gdn2_fuse_in_norm": cfg.gdn2_fuse_in_norm,
        "gdn2_head_dim": cfg.gdn2_head_dim,
        "gdn2_expand_v": cfg.gdn2_expand_v,
        "gdn2_bw_rank": cfg.gdn2_bw_rank,
        "training_real_context_size": cfg.training_real_context_size,
        "logical_context_size": cfg.logical_context_size,
        "logical_context_chunks": cfg.logical_context_chunks,
        "checkpoint_mode": cfg.activation_checkpoint_mode,
        "kda_block_checkpoint": cfg.kda_block_checkpoint,
        "kda_block_checkpoint_stride": cfg.kda_block_checkpoint_stride,
        "mtp_checkpoint_block": cfg.mtp_checkpoint_block,
        "recompute_plan": cfg.recompute_plan_summary,
    }
    return cfg, meta


def _parse_cupti_profiler(prof, wall_ms: float) -> dict[str, Any]:
    """Extract true GPU busy %, CPU bubble %, overlap gain, category shares & Top-20 kernels."""
    intervals: list[tuple[float, float]] = []
    cat_us: dict[str, float] = {}
    cat_calls: dict[str, int] = {}
    kernel_agg: dict[str, dict[str, Any]] = {}
    micro_launches = 0
    total_launches = 0

    def _record_kernel(name: str, s_us: float, e_us: float) -> None:
        nonlocal micro_launches, total_launches
        ev_dur = e_us - s_us
        if ev_dur <= 0.0:
            return
        intervals.append((s_us, e_us))
        total_launches += 1
        if ev_dur < 10.0:
            micro_launches += 1
        cat = categorize_kernel_name(name)
        cat_us[cat] = cat_us.get(cat, 0.0) + ev_dur
        cat_calls[cat] = cat_calls.get(cat, 0) + 1
        rec = kernel_agg.get(name)
        if rec is None:
            rec = {
                "name": name,
                "category": cat,
                "calls": 0,
                "total_us": 0.0,
                "min_us": ev_dur,
                "max_us": ev_dur,
                "micro_lt10us_calls": 0,
                "sub50us_calls": 0,
            }
            kernel_agg[name] = rec
        rec["calls"] += 1
        rec["total_us"] += ev_dur
        if ev_dur < rec["min_us"]:
            rec["min_us"] = ev_dur
        if ev_dur > rec["max_us"]:
            rec["max_us"] = ev_dur
        if ev_dur < 10.0:
            rec["micro_lt10us_calls"] += 1
        if ev_dur < 50.0:
            rec["sub50us_calls"] += 1

    # 1) Prefer raw Kineto device events (exact GPU hardware timestamps across PyTorch 2.1-2.7+)
    kineto_events = []
    try:
        inner = getattr(prof, "profiler", prof)
        kres = getattr(inner, "kineto_results", None)
        if kres is not None and hasattr(kres, "events"):
            kineto_events = list(kres.events())
    except Exception:
        kineto_events = []

    for ev in kineto_events:
        try:
            dt_obj = ev.device_type() if callable(getattr(ev, "device_type", None)) else getattr(ev, "device_type", "")
            if "CUDA" not in str(dt_obj).upper():
                continue
            if callable(getattr(ev, "start_ns", None)) and callable(getattr(ev, "duration_ns", None)):
                s_us = float(ev.start_ns()) / 1000.0
                dur_us = float(ev.duration_ns()) / 1000.0
            elif callable(getattr(ev, "start_us", None)) and callable(getattr(ev, "duration_us", None)):
                s_us = float(ev.start_us())
                dur_us = float(ev.duration_us())
            else:
                continue
            if dur_us <= 0.0:
                continue
            name_attr = getattr(ev, "name", "<unknown>")
            name = str(name_attr() if callable(name_attr) else name_attr)
            # Skip synthetic PyTorch CPU/multi-stream annotation ranges mis-tagged as CUDA
            if name.startswith("Optimizer.step#"):
                continue
            _record_kernel(name, s_us, s_us + dur_us)
        except Exception:
            continue

    # 2) Fallback: torch.profiler FunctionEvents (prof.events())
    if total_launches == 0:
        try:
            raw_events = list(prof.events())
        except Exception:
            raw_events = []
        for ev in raw_events:
            dev_type = str(getattr(ev, "device_type", ""))
            is_cuda_ev = ("CUDA" in dev_type.upper()) or getattr(ev, "is_cuda", False)
            if not is_cuda_ev:
                continue
            tr = getattr(ev, "time_range", None)
            if tr is not None and tr.end > tr.start:
                name = str(getattr(ev, "name", "<unknown>"))
                _record_kernel(name, float(tr.start), float(tr.end))

    # 3) Last-resort fallback: key_averages() (no exact interval overlap info)
    if total_launches == 0:
        try:
            for ka in prof.key_averages():
                cuda_us = float(getattr(ka, "self_device_time_total", getattr(ka, "self_cuda_time_total", 0.0)) or 0.0)
                if cuda_us <= 0:
                    continue
                name = str(getattr(ka, "key", "<unknown>"))
                calls = int(getattr(ka, "count", 1) or 1)
                cat = categorize_kernel_name(name)
                cat_us[cat] = cat_us.get(cat, 0.0) + cuda_us
                cat_calls[cat] = cat_calls.get(cat, 0) + calls
                total_launches += calls
                avg_us = cuda_us / max(1, calls)
                if avg_us < 10.0:
                    micro_launches += calls
                kernel_agg[name] = {
                    "name": name,
                    "category": cat,
                    "calls": calls,
                    "total_us": cuda_us,
                    "min_us": avg_us,
                    "max_us": avg_us,
                    "micro_lt10us_calls": calls if avg_us < 10.0 else 0,
                    "sub50us_calls": calls if avg_us < 50.0 else 0,
                }
        except Exception:
            pass

    merged_busy_us, sum_kernel_us, span_us = merge_intervals(intervals)
    if sum_kernel_us <= 0:
        sum_kernel_us = sum(cat_us.values())
    wall_us = max(wall_ms * 1000.0, span_us, merged_busy_us, 1.0)

    if merged_busy_us > 0:
        gpu_active_pct = min(100.0, 100.0 * merged_busy_us / wall_us)
        cpu_bubble_pct = max(0.0, 100.0 - gpu_active_pct)
        overlap_ratio = sum_kernel_us / merged_busy_us
        exact_intervals = True
    else:
        gpu_active_pct = min(100.0, 100.0 * sum_kernel_us / wall_us)
        cpu_bubble_pct = max(0.0, 100.0 - gpu_active_pct)
        overlap_ratio = 1.0
        exact_intervals = False

    sum_k_safe = max(1.0, sum_kernel_us)
    categories = []
    for cat, us in sorted(cat_us.items(), key=lambda kv: -kv[1]):
        categories.append({
            "category": cat,
            "total_ms": round(us / 1000.0, 3),
            "share_pct": round(100.0 * us / sum_k_safe, 1),
            "calls": cat_calls.get(cat, 0),
        })

    sorted_kernels = sorted(kernel_agg.values(), key=lambda r: -r["total_us"])
    top_kernels = []
    for rec in sorted_kernels[:20]:
        top_kernels.append({
            "name": rec["name"][:96],
            "category": rec["category"],
            "calls": rec["calls"],
            "total_ms": round(rec["total_us"] / 1000.0, 3),
            "share_pct": round(100.0 * rec["total_us"] / sum_k_safe, 1),
            "avg_us": round(rec["total_us"] / max(1, rec["calls"]), 1),
        })

    all_kernels = []
    for rec in sorted_kernels:
        all_kernels.append({
            "name": rec["name"][:160],
            "category": rec["category"],
            "calls": rec["calls"],
            "total_ms": round(rec["total_us"] / 1000.0, 3),
            "share_pct": round(100.0 * rec["total_us"] / sum_k_safe, 2),
            "avg_us": round(rec["total_us"] / max(1, rec["calls"]), 2),
            "min_us": round(float(rec.get("min_us", 0.0)), 2),
            "max_us": round(float(rec.get("max_us", 0.0)), 2),
            "micro_lt10us_calls": int(rec.get("micro_lt10us_calls", 0)),
            "sub50us_calls": int(rec.get("sub50us_calls", 0)),
        })

    return {
        "exact_interval_union": exact_intervals,
        "wall_ms": round(wall_us / 1000.0, 3),
        "gpu_merged_busy_ms": round(merged_busy_us / 1000.0, 3),
        "sum_kernel_ms": round(sum_kernel_us / 1000.0, 3),
        "gpu_active_pct": round(gpu_active_pct, 1),
        "cpu_bubble_pct": round(cpu_bubble_pct, 1),
        "stream_overlap_ratio": round(overlap_ratio, 3),
        "total_kernel_launches": total_launches,
        "avg_kernel_us": round(sum_kernel_us / max(1, total_launches), 1),
        "micro_kernel_lt10us_pct": round(100.0 * micro_launches / max(1, total_launches), 1),
        "categories": categories,
        "top_kernels": top_kernels,
        "all_kernels": all_kernels,
    }


def run_e2e_anatomy(
    torch_mod,
    gpu: GpuSpec,
    calib: dict[str, Any],
    env_diag: dict[str, Any],
    *,
    mixer: str,
    e2e_layers: int,
    n_embd: int,
    n_head: int,
    batch_size: int,
    grad_accum: int = 1,
    muon_offload: str = "auto",
    seq_len: int,
    logical_chunks: int,
    loop_steps: int,
    checkpoint_mode: str,
    precision: str,
    mtp_enabled: bool,
    block_size: int,
    block_top_m: int,
    hisa_top_k: int,
    route_tile: int,
    gdn2_fuse_in_norm: bool,
    dtype,
    warmup_steps: int,
    timed_steps: int,
    enable_cupti: bool,
    enable_nvml: bool,
    trace_out: str | None,
    real_data: bool = False,
    fetch_mb: float = 2.0,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Run a real end-to-end training step anatomy with Event breakdown, CUPTI, NVML, and VRAM."""
    res: dict[str, Any] = {
        "status": "ok",
        "errors": [],
        "config": {},
        "install_summary": {},
        "data_pipeline": {},
        "flops_model": {},
        "step_timing": {},
        "per_chunk_ms": [],
        "projected_32l": {},
        "cupti": {},
        "nvml": {},
        "vram": {},
        "saved_tensors": {},
        "runtime_counters": {},
    }

    backends = env_diag.get("backends", {})
    use_te = bool(backends.get("transformer_engine", {}).get("available"))
    use_flash = bool(backends.get("flash_attn", {}).get("available"))
    use_cutce = bool(backends.get("cut_cross_entropy", {}).get("available"))
    use_liger = bool(backends.get("liger_kernel", {}).get("available"))

    model = None
    optimizer = None
    real_stream = None
    nvml = NVMLHardwareMonitor(device_index=0, interval_s=0.05, enabled=enable_nvml)

    if str(mixer).strip().lower() == "gdn2":
        # Match production speed/runtime/bootstrap.py:503-509 defaults without overriding explicit user env vars.
        os.environ.setdefault("GDN2_INTRACARD_CP", "1")
        os.environ.setdefault("GDN2_INTRACARD_CP_CACHE", "1")
        os.environ.setdefault("GDN2_INTRACARD_CP_PARTITIONS", "auto")
        os.environ.setdefault("GDN2_INTRACARD_CP_REUSE_REPLAY", "1")

    try:
        from speed.loss.linear_ce import (
            compute_lm_loss_eager,
            compute_main_mtp_cutce_eager,
            get_loss_backend_state,
            reset_loss_backend_state,
        )
        from speed.model.gpt import GPT
        from speed.optim.composite import split_muon_aux_params
        from speed.optimize import install_model_optimizations
        from speed.runtime.step_ops import clip_and_scale_gradients

        reset_loss_backend_state()

        use_muon_offload = (
            (muon_offload == "1")
            or (muon_offload == "auto" and (gpu.cc_major, gpu.cc_minor) == (12, 0))
        )
        grad_accum = max(1, int(grad_accum))

        cfg, cfg_meta = _build_e2e_config(
            gpu=gpu,
            mixer=mixer,
            n_layer=e2e_layers,
            n_embd=n_embd,
            n_head=n_head,
            batch_size=batch_size,
            seq_len=seq_len,
            logical_chunks=logical_chunks,
            loop_steps=loop_steps,
            checkpoint_mode=checkpoint_mode,
            precision=precision,
            mtp_enabled=mtp_enabled,
            block_size=block_size,
            block_top_m=block_top_m,
            hisa_top_k=hisa_top_k,
            route_tile=route_tile,
            gdn2_fuse_in_norm=gdn2_fuse_in_norm,
            use_te=use_te,
            use_flash=use_flash,
            use_cutce=use_cutce,
            use_liger=use_liger,
            muon_offload_cpu=use_muon_offload,
        )
        res["config"] = {
            "mixer": cfg.kda_mixer,
            "n_layer": cfg.n_layer,
            "n_embd": cfg.n_embd,
            "n_head": cfg.n_head,
            "batch_size": batch_size,
            "grad_accum": grad_accum,
            "effective_batch_tokens": batch_size * grad_accum * cfg.block_size * cfg.logical_context_chunks,
            "muon_ns_algo": os.environ.get("MUON_NS_ALGO", "turbo_aol"),
            "muon_turbo_steps": os.environ.get("MUON_TURBO_STEPS", "auto"),
            "seq_len": cfg.block_size,
            "real_seq_len": cfg.training_real_context_size,
            "logical_chunks": cfg.logical_context_chunks,
            "loop_steps": cfg.loop_steps,
            "effective_layers": int(cfg.n_layer) * max(1, int(cfg.loop_steps)),
            "mtp_enabled": cfg.mtp_enabled,
            "hisa_top_k": cfg.hisa_token_top_k,
            "block_top_m": cfg.landmark_remote_top_m,
            "route_tile": cfg.landmark_remote_route_tile,
            **cfg_meta,
        }

        _cleanup_cuda(torch_mod)
        torch_mod.cuda.reset_peak_memory_stats()
        vram_before_model = torch_mod.cuda.memory_allocated()

        model = GPT(cfg).to(device="cuda", dtype=dtype)
        # Keep FP32 gate scalars matching train.py
        for m in model.modules():
            if hasattr(m, "A_log") and torch_mod.is_tensor(m.A_log):
                m.A_log.data = m.A_log.data.float()
            if hasattr(m, "dt_bias") and torch_mod.is_tensor(m.dt_bias):
                m.dt_bias.data = m.dt_bias.data.float()

        install_summary = install_model_optimizations(model, cfg)
        res["install_summary"] = install_summary
        model.train()

        # Model weight VRAM
        total_params = sum(p.numel() for p in model.parameters())
        param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
        vram_after_model = torch_mod.cuda.memory_allocated()

        # Build optimizer (real R17PinnedHostMuon + Lion8bit on SM120 if available, else portable GPU Muon + Lion8bit/fused AdamW)
        muon_params, aux_params, muon_names, _aux_names = split_muon_aux_params(model)
        opt_kind = "gpu_muon_triton_ns5_aux"
        opt_pinned_host_bytes = 0
        if use_muon_offload:
            try:
                from speed.optim.composite import CompositeOptimizer
                from speed.optim.muon_offload import R17PinnedHostMuon
                from speed.optim.newton_schulz import zeropower_via_newtonschulz5

                r17 = R17PinnedHostMuon(
                    muon_params,
                    param_names=muon_names,
                    ns_callable=zeropower_via_newtonschulz5,
                    lr=cfg.muon_lr,
                    momentum=cfg.muon_momentum,
                    ns_steps=cfg.muon_ns_steps,
                    nesterov=cfg.muon_nesterov,
                    allow_dynamic_inventory=True,
                )
                r17.param_groups[0]["role"] = "muon"
                r17.param_groups[0]["base_lr"] = float(cfg.muon_lr)
                try:
                    import bitsandbytes as bnb  # type: ignore[import-not-found]
                    aux_opt = bnb.optim.Lion8bit(aux_params, lr=1e-4, betas=(0.9, 0.99), min_8bit_size=4096)
                    opt_kind = "r17_pinned_host_muon_lion8bit"
                except Exception:
                    aux_opt = torch_mod.optim.AdamW(aux_params, lr=1e-4, betas=(0.9, 0.95), fused=True)
                    opt_kind = "r17_pinned_host_muon_adamw_fused_fallback"
                optimizer = CompositeOptimizer([("muon", r17), ("aux_lion8bit", aux_opt)])
                opt_pinned_host_bytes = sum(p.numel() * p.element_size() for p in muon_params)
            except Exception as exc:
                if muon_offload == "1":
                    raise RuntimeError(f"--muon-offload 1 requested but R17PinnedHostMuon failed: {exc!r}") from exc
                res["errors"].append(f"r17_muon_fallback: {exc!r}")
                optimizer = _SimpleGPUMuonAdamW(torch_mod, muon_params, aux_params, group_size=4)
                opt_kind = f"gpu_muon_triton_ns5_{optimizer.aux_opt_kind}"
        else:
            optimizer = _SimpleGPUMuonAdamW(torch_mod, muon_params, aux_params, group_size=4)
            opt_kind = f"gpu_muon_triton_ns5_{optimizer.aux_opt_kind}"

        res["config"]["optimizer"] = opt_kind
        res["config"]["total_params_m"] = round(total_params / 1e6, 2)

        # Data source: real SBSTRUCT1 stream (with optional online ModelScope fetch) OR synthetic pinned batches
        real_T = cfg.training_real_context_size
        use_logical = (cfg.logical_context_chunks > 1) or (cfg.loop_steps > 1)
        data_iter = None
        bos_token_id = None
        data_wait_ms_samples: list[float] = []
        host_batches_x: list[Any] = []
        host_batches_y: list[Any] = []

        if real_data:
            from speed.data import load_tokenizer, open_train_stream
            from speed.runtime.bootstrap import (
                resolve_default_structured_data_path,
                resolve_default_tokenizer_path,
            )

            tok_path = Path(resolve_default_tokenizer_path(repo_root))
            data_path = Path(resolve_default_structured_data_path(repo_root))
            if not (tok_path.is_file() and (data_path / "processing_report.json").is_file()):
                print(
                    f"[e2e] Local SBSTRUCT1/tokenizer not found ({data_path}); "
                    f"streaming online slice from ModelScope ({fetch_mb} MB/shard)..."
                )
                import fetch_modelscope_sbstruct as _fetcher

                _fetcher.main(["--mb-per-shard", str(fetch_mb)])
                tok_path = Path(resolve_default_tokenizer_path(repo_root))
                data_path = Path(resolve_default_structured_data_path(repo_root))

            tok_bundle = load_tokenizer(tok_path, vocab_size=int(cfg.vocab_size), require_fast=True)
            bos_token_id = int(tok_bundle.tokenizer.bos_token_id)
            real_stream = open_train_stream(
                tok_bundle.tokenizer,
                real_T,
                str(data_path),
                raw_mode=False,
                micro_batch_size=batch_size,
                num_workers=max(1, min(4, os.cpu_count() or 2)),
                prefetch_factor=2,
                pin_memory=True,
                start_step=0,
                data_seed=42,
                tokenizer_sha256=tok_bundle.sha256,
                fim_token_ids=tok_bundle.fim_token_ids,
                fim_loss_mode=cfg.fim_loss_mode,
                fim_score_eos=cfg.fim_score_eos,
                logical_continuation=use_logical,
                register_atexit=False,
            )
            data_iter = iter(real_stream)
            res["data_pipeline"] = {
                "mode": "real_sbstruct1",
                "pipeline_id": real_stream.pipeline_id,
                "data_path": str(data_path),
                "tokenizer_path": str(tok_path),
                "tokenizer_sha256": tok_bundle.sha256[:16],
                "records_indexed": len(real_stream.dataset.index),
            }
            # Prime one batch pair for Phase B saved_tensors probe
            bx0, by0, _, _, _ = next(data_iter)
            host_batches_x = [bx0]
            host_batches_y = [by0]
        else:
            host_batches_x = [
                torch_mod.randint(0, cfg.vocab_size, (batch_size, real_T), dtype=torch_mod.long, pin_memory=True)
                for _ in range(cfg.logical_context_chunks)
            ]
            host_batches_y = [
                torch_mod.randint(0, cfg.vocab_size, (batch_size, real_T), dtype=torch_mod.long, pin_memory=True)
                for _ in range(cfg.logical_context_chunks)
            ]
            res["data_pipeline"] = {"mode": "synthetic_pinned"}

        # Build TE FP8 autocast context helper if fp8 is active
        fp8_ctx_factory = contextlib.nullcontext
        if cfg.fp8_enabled:
            try:
                from speed.fp8 import te_fp8_autocast_context
                fp8_ctx_factory = te_fp8_autocast_context
            except Exception:
                fp8_ctx_factory = contextlib.nullcontext

        # Build Liger fused linear CE callable if Liger is the selected loss backend
        liger_flce_loss = None
        if cfg.loss_backend == "liger":
            try:
                from speed.loss.backends import build_liger_flce_loss
                liger_flce_loss = build_liger_flce_loss(ignore_index=-1)
            except Exception:
                liger_flce_loss = None

        # Compute analytical FLOPs model
        from speed.mla import compute_sdpa_output_gate_dim

        _mla_gate_dim = compute_sdpa_output_gate_dim(
            bool(getattr(cfg, "gated_attention_enabled", True)),
            str(getattr(cfg, "gated_attention_granularity", "headwise")),
            bool(getattr(cfg, "gated_attention_head_specific", True)),
            int(cfg.n_head),
            int(cfg.mla_v_head_dim),
        )
        flops_info = estimate_model_flops_per_step(
            batch_size=batch_size,
            seq_len=cfg.block_size,
            real_seq_len=real_T,
            logical_chunks=cfg.logical_context_chunks,
            loop_steps=cfg.loop_steps,
            n_layer=cfg.n_layer,
            n_embd=cfg.n_embd,
            n_head=cfg.n_head,
            vocab_size=cfg.vocab_size,
            mixer=cfg.kda_mixer,
            kda_to_mla_ratio=cfg.kda_to_mla_ratio,
            linear_head_dim=cfg.gdn2_head_dim if cfg.kda_mixer == "gdn2" else cfg.kda_head_dim,
            linear_expand_v=cfg.gdn2_expand_v if cfg.kda_mixer == "gdn2" else 1.0,
            gdn2_bw_rank=cfg.gdn2_bw_rank if cfg.kda_mixer == "gdn2" else 0,
            mla_kv_rank=cfg.mla_kv_rank,
            mla_q_rank=cfg.mla_q_rank,
            mla_nope_dim=cfg.mla_qk_nope_head_dim,
            mla_rope_dim=cfg.mla_qk_rope_head_dim,
            mla_v_dim=cfg.mla_v_head_dim,
            mla_gate_dim=_mla_gate_dim,
            landmark_block_size=cfg.landmark_block_size,
            remote_top_m=cfg.landmark_remote_top_m,
            mtp_enabled=cfg.mtp_enabled,
            checkpoint_linear_attn=cfg.kda_block_checkpoint,
            checkpoint_linear_attn_stride=cfg.kda_block_checkpoint_stride,
            checkpoint_linear_attn_offset=cfg.kda_block_checkpoint_offset,
            checkpoint_linear_attn_count=(
                len(cfg.gdn2_outer_ckpt_ordinals)
                if getattr(cfg, "gdn2_outer_ckpt_ordinals", None) is not None
                else None
            ),
            checkpoint_mla_mlp=bool(
                cfg.fp8_enabled
                and (
                    cfg.fp8_mlp_checkpoint == "1"
                    or (cfg.fp8_mlp_checkpoint == "auto" and gpu.vram_gib < 40.0)
                )
            ),
            mlp_fc1_recompute_trunk_count=sum(
                1 for idx in (getattr(cfg, "mlp_recompute_fc1_blocks", None) or ()) if int(idx) < int(cfg.n_layer)
            ),
            mlp_fc1_recompute_mtp=any(
                int(idx) >= int(cfg.n_layer) for idx in (getattr(cfg, "mlp_recompute_fc1_blocks", None) or ())
            ),
            grad_accum=grad_accum,
        )
        res["flops_model"] = flops_info

        # Single-step executor (parameterized with optional event recorder)
        def _run_one_step(ev_log: dict[str, list[tuple[Any, Any]]] | None, state_flags: dict[str, Any] | None):
            def _mark(bucket: str):
                if ev_log is None:
                    return None
                s = torch_mod.cuda.Event(enable_timing=True)
                s.record()
                return (bucket, s)

            def _end(tok):
                if tok is None or ev_log is None:
                    return
                bucket, s = tok
                e = torch_mod.cuda.Event(enable_timing=True)
                e.record()
                ev_log.setdefault(bucket, []).append((s, e))

            logical_state = None
            total_valid = 0
            chunk_events: list[tuple[Any, Any]] = []

            for _ga_idx in range(grad_accum):
                logical_state = None
                for c_idx in range(cfg.logical_context_chunks):
                    cs_ev = torch_mod.cuda.Event(enable_timing=True) if (ev_log is not None and _ga_idx == 0) else None
                    if cs_ev is not None:
                        cs_ev.record()

                    if data_iter is not None:
                        t_data0 = time.perf_counter()
                        bx, by, bvalid, _, _ = next(data_iter)
                        t_data_ms = (time.perf_counter() - t_data0) * 1000.0
                        if ev_log is not None:
                            data_wait_ms_samples.append(t_data_ms)
                        chunk_valid = max(1, int(bvalid.sum().item()))
                    else:
                        bx = host_batches_x[c_idx]
                        by = host_batches_y[c_idx]
                        chunk_valid = int(by.numel())

                    t_h2d = _mark("h2d")
                    x_dev = bx.to("cuda", non_blocking=True)
                    y_dev = by.to("cuda", non_blocking=True)
                    _end(t_h2d)

                    if state_flags is not None:
                        state_flags["in_backward"] = False

                    is_first = (_ga_idx == 0 and c_idx == 0)
                    t_fwd = _mark("trunk_fwd_total")
                    with fp8_ctx_factory():
                        if use_logical:
                            hidden, logical_state = model.forward_logical_chunk(
                                x_dev, state=logical_state, is_first_microbatch=is_first
                            )
                        else:
                            hidden = model.forward(x_dev, is_first_microbatch=is_first)
                    _end(t_fwd)

                    # MTP + Loss (matching train.py fused main+MTP CutCE when available)
                    mtp_hidden = None
                    mtp_targets = None
                    mtp_valid = None
                    if cfg.mtp_enabled and getattr(model, "mtp_modules", None):
                        t_mtp = _mark("mtp_fwd")
                        with fp8_ctx_factory():
                            mtp_hidden, mtp_targets, mtp_valid = model.compute_mtp_dense_targets(
                                x_dev, hidden, y_dev, ignore_index=-1, bos_token_id=bos_token_id
                            )
                        _end(t_mtp)

                    t_loss = _mark("loss_ce_fwd")
                    if mtp_hidden is not None and mtp_targets is not None and mtp_targets.numel() > 0 and cfg.loss_backend in ("cut", "fused_chunked"):
                        loss, main_loss, mtp_loss = compute_main_mtp_cutce_eager(
                            model,
                            hidden,
                            y_dev,
                            mtp_hidden,
                            mtp_targets,
                            loss_backend=cfg.loss_backend,
                            ignore_index=-1,
                            sanity_max=cfg.loss_sanity_max,
                            mtp_loss_weight=float(cfg.mtp_loss_weight),
                        )
                    else:
                        main_loss = compute_lm_loss_eager(
                            model,
                            hidden,
                            y_dev,
                            loss_backend=cfg.loss_backend,
                            liger_flce_loss=liger_flce_loss,
                            ignore_index=-1,
                            sanity_max=cfg.loss_sanity_max,
                        )
                        if mtp_hidden is not None and mtp_targets is not None and mtp_targets.numel() > 0:
                            mtp_loss_sum = compute_lm_loss_eager(
                                model,
                                mtp_hidden,
                                mtp_targets,
                                loss_backend=cfg.loss_backend,
                                liger_flce_loss=liger_flce_loss,
                                ignore_index=-1,
                                sanity_max=cfg.loss_sanity_max,
                                reduction="sum",
                            )
                            mtp_loss = mtp_loss_sum / mtp_valid.clamp_min(1).to(mtp_loss_sum.dtype)
                            loss = main_loss + float(cfg.mtp_loss_weight) * mtp_loss
                        else:
                            loss = main_loss
                    _end(t_loss)

                    total_valid += chunk_valid
                    scaled_loss = loss * (
                        float(chunk_valid) / float(grad_accum * batch_size * real_T * cfg.logical_context_chunks)
                    )

                    if state_flags is not None:
                        state_flags["in_backward"] = True
                    t_bwd = _mark("trunk_bwd_total")
                    scaled_loss.backward()
                    _end(t_bwd)
                    if state_flags is not None:
                        state_flags["in_backward"] = False

                    if cs_ev is not None:
                        ce_ev = torch_mod.cuda.Event(enable_timing=True)
                        ce_ev.record()
                        chunk_events.append((cs_ev, ce_ev))

            logical_state = None
            t_clip = _mark("grad_clip_scale")
            clip_and_scale_gradients(model, grad_denom=1, device="cuda", will_log_this_step=False)
            _end(t_clip)

            t_opt = _mark("optimizer_step")
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            _end(t_opt)
            if int(cfg.loop_steps) > 1:
                from speed.loop2 import audit_loop_optimizer_boundary

                audit_loop_optimizer_boundary(model, microbatches=grad_accum * cfg.logical_context_chunks)
            return chunk_events

        # --- Phase A: Warmup ---
        for _ in range(max(1, warmup_steps)):
            _run_one_step(None, None)
        torch_mod.cuda.synchronize()

        # --- Phase B: Reset runtime counters & run saved_tensors + VRAM anatomy probe ---
        try:
            from speed.gdn2 import get_gdn2_runtime_stats
            get_gdn2_runtime_stats(reset=True)
        except Exception:
            pass
        try:
            from fla.ops.common.chunk_delta_h import get_delta_h_wave17_stats
            get_delta_h_wave17_stats(reset=True)
        except Exception:
            pass
        try:
            from speed.gdn2.cuda_intracard_cp import get_intracard_cp_stats
            get_intracard_cp_stats(reset=True)
        except Exception:
            pass
        try:
            from speed.gdn2.cuda_kernels import get_gdn2_cuda_stats
            get_gdn2_cuda_stats(reset=True)
        except Exception:
            pass
        try:
            from fla.ops.gdn2.chunk_intra import get_gdn2_intra_stats
            get_gdn2_intra_stats(reset=True)
        except Exception:
            pass
        try:
            from fla.ops.gdn2.chunk_bwd import get_gdn2_bwd_stats
            get_gdn2_bwd_stats(reset=True)
        except Exception:
            pass
        try:
            from fla.ops.gla.chunk import get_gla_fwd_o_norm_stats
            get_gla_fwd_o_norm_stats(reset=True)
        except Exception:
            pass
        try:
            from speed.loss.linear_ce import get_cutce_stats
            get_cutce_stats(reset=True)
        except Exception:
            pass
        try:
            from speed.loss.fused_chunked_ce import get_fused_chunked_ce_stats
            get_fused_chunked_ce_stats(reset=True)
        except Exception:
            pass
        try:
            from speed.landmark.hisa_training import get_hisa_runtime_stats
            get_hisa_runtime_stats(reset=True)
        except Exception:
            pass
        try:
            from speed.fp8 import get_compressed_mlp_stats, get_wave19_defrag_stats, get_wave20_bw_stats
            get_compressed_mlp_stats(reset=True)
            get_wave19_defrag_stats(reset=True)
            get_wave20_bw_stats(reset=True)
        except Exception:
            pass
        try:
            from speed.mla.fused_pipeline import get_wave24_mla_stats
            get_wave24_mla_stats(reset=True)
        except Exception:
            pass
        try:
            from speed.mla.remote_router_triton import get_mla_remote_router_stats
            get_mla_remote_router_stats(reset=True)
        except Exception:
            pass

        saved_records: list[tuple[int, int, tuple[int, ...], str]] = []
        seen_ptrs: set[int] = set()

        def _pack_hook(t):
            if isinstance(t, torch_mod.Tensor) and t.is_cuda:
                try:
                    raw = getattr(t, "_data", None)
                    stor_t = raw if isinstance(raw, torch_mod.Tensor) else t
                    ptr = stor_t.untyped_storage().data_ptr()
                    if ptr not in seen_ptrs:
                        seen_ptrs.add(ptr)
                        dt_label = (
                            f"{type(t).__name__}({str(stor_t.dtype).replace('torch.', '')})"
                            if raw is not None
                            else str(t.dtype).replace("torch.", "")
                        )
                        saved_records.append(
                            (ptr, stor_t.numel() * stor_t.element_size(), tuple(t.shape), dt_label)
                        )
                except Exception:
                    pass
            return t

        torch_mod.cuda.reset_peak_memory_stats()
        x0 = host_batches_x[0].to("cuda", non_blocking=False)
        y0 = host_batches_y[0].to("cuda", non_blocking=False)
        with torch_mod.autograd.graph.saved_tensors_hooks(_pack_hook, lambda t: t):
            with fp8_ctx_factory():
                if use_logical:
                    h0, _ = model.forward_logical_chunk(x0, state=None, is_first_microbatch=True)
                else:
                    h0 = model.forward(x0, is_first_microbatch=True)
            l0 = compute_lm_loss_eager(
                model,
                h0,
                y0,
                loss_backend=cfg.loss_backend,
                liger_flce_loss=liger_flce_loss,
                ignore_index=-1,
            )
        fwd_peak_alloc = torch_mod.cuda.max_memory_allocated()
        l0.backward()
        bwd_peak_alloc = torch_mod.cuda.max_memory_allocated()
        grad_bytes = sum(p.grad.numel() * p.grad.element_size() for p in model.parameters() if p.grad is not None)
        optimizer.zero_grad(set_to_none=True)
        del x0, y0, h0, l0
        if int(cfg.loop_steps) > 1:
            model._loop_audited_forward_chunks = int(getattr(model, "_loop_forward_chunks", 0))
        torch_mod.cuda.synchronize()

        total_saved_bytes = sum(r[1] for r in saved_records)
        scale_32 = 32.0 / max(1, cfg.n_layer)
        res["saved_tensors"] = {
            "unique_cuda_storages_chunk0": len(saved_records),
            "total_saved_mib": round(total_saved_bytes / (1024.0 ** 2), 2),
            "projected_32l_saved_gib": round((total_saved_bytes * scale_32) / (1024.0 ** 3), 2),
            "top_storages": [
                {"shape": list(r[2]), "dtype": r[3], "mib": round(r[1] / (1024.0 ** 2), 2)}
                for r in sorted(saved_records, key=lambda r: -r[1])[:12]
            ],
        }

        # --- Phase C: Instrumented Per-Component CUDA-Event Timing + Live NVML ---
        state_flags = {"in_backward": False}
        active_ev_log: dict[str, list[tuple[Any, Any]]] = {}
        orig_methods: list[tuple[Any, str, bool, Any]] = []

        # Instrument each Block's attn & mlp calls so forward AND checkpoint recompute are separated,
        # using a per-attn re-entrancy depth guard so nested calls (e.g. GDN2 forward_logical_chunk
        # -> forward_pre_o_logical_chunk) are NEVER double-counted.
        for blk in list(model.transformer.h):
            is_lin = bool(getattr(blk, "is_kda_layer", False))
            attn_tag = "linear_attn" if is_lin else "mla_attn"
            attn_depth = {"n": 0}

            for mname in ("forward_logical_chunk", "forward_pre_o_logical_chunk", "forward"):
                orig = getattr(blk.attn, mname, None)
                if orig is None:
                    continue
                had_attr = mname in blk.attn.__dict__
                orig_methods.append((blk.attn, mname, had_attr, blk.attn.__dict__.get(mname)))

                def _make_attn_wrap(orig_fn, tag, depth_box):
                    def _wrapped(*args, **kwargs):
                        outer = depth_box["n"] == 0
                        depth_box["n"] += 1
                        if outer:
                            bucket = f"recompute_{tag}" if state_flags["in_backward"] else f"{tag}_fwd"
                            s = torch_mod.cuda.Event(enable_timing=True)
                            e = torch_mod.cuda.Event(enable_timing=True)
                            s.record()
                        try:
                            out = orig_fn(*args, **kwargs)
                        finally:
                            depth_box["n"] -= 1
                        if outer:
                            e.record()
                            active_ev_log.setdefault(bucket, []).append((s, e))
                        return out
                    return _wrapped

                setattr(blk.attn, mname, _make_attn_wrap(orig, attn_tag, attn_depth))

            # Also wrap blk.attn.o_proj.forward under the SAME attn_depth guard so
            # GDN2 exclude_o_proj=True attributes o_proj to linear_attn_fwd (not embed_misc)
            # without double-counting when o_proj executes inside forward_logical_chunk.
            o_proj_mod = getattr(blk.attn, "o_proj", None)
            if is_lin and o_proj_mod is not None and hasattr(o_proj_mod, "forward"):
                had_op = "forward" in o_proj_mod.__dict__
                orig_methods.append((o_proj_mod, "forward", had_op, o_proj_mod.__dict__.get("forward")))
                setattr(o_proj_mod, "forward", _make_attn_wrap(o_proj_mod.forward, attn_tag, attn_depth))

            # Wrap blk._mlp_residual
            orig_mlp = getattr(blk, "_mlp_residual", None)
            if orig_mlp is not None:
                had_mlp = "_mlp_residual" in blk.__dict__
                orig_methods.append((blk, "_mlp_residual", had_mlp, blk.__dict__.get("_mlp_residual")))

                def _make_mlp_wrap(orig_fn):
                    def _wrapped(*args, **kwargs):
                        bucket = "recompute_mlp" if state_flags["in_backward"] else "mlp_fwd"
                        s = torch_mod.cuda.Event(enable_timing=True)
                        e = torch_mod.cuda.Event(enable_timing=True)
                        s.record()
                        out = orig_fn(*args, **kwargs)
                        e.record()
                        active_ev_log.setdefault(bucket, []).append((s, e))
                        return out
                    return _wrapped

                setattr(blk, "_mlp_residual", _make_mlp_wrap(orig_mlp))

        step_totals_ms: list[float] = []
        bucket_per_step: dict[str, list[float]] = {}
        chunks_per_step: list[list[float]] = []

        torch_mod.cuda.reset_peak_memory_stats()
        nvml.start()
        try:
            for _ in range(max(1, timed_steps)):
                active_ev_log = {}
                s_step = torch_mod.cuda.Event(enable_timing=True)
                e_step = torch_mod.cuda.Event(enable_timing=True)
                s_step.record()
                chunk_evs = _run_one_step(active_ev_log, state_flags)
                e_step.record()
                torch_mod.cuda.synchronize()

                step_ms = float(s_step.elapsed_time(e_step))
                step_totals_ms.append(step_ms)
                chunks_per_step.append([float(cs.elapsed_time(ce)) for cs, ce in chunk_evs])
                for bname, pairs in active_ev_log.items():
                    total_b = sum(float(s.elapsed_time(e)) for s, e in pairs)
                    bucket_per_step.setdefault(bname, []).append(total_b)
        finally:
            nvml_summary = nvml.stop()
            # Restore original methods cleanly before CUPTI so zero Python/Event overhead enters CUPTI!
            for obj, mname, had_attr, orig_val in orig_methods:
                if had_attr:
                    setattr(obj, mname, orig_val)
                elif mname in obj.__dict__:
                    delattr(obj, mname)

        peak_alloc_step = torch_mod.cuda.max_memory_allocated()
        peak_reserved_step = torch_mod.cuda.max_memory_reserved()
        driver_used_mib = nvml.current_driver_vram_mib() or (
            nvml_summary.get("driver_vram_used_mib", {}).get("max") if isinstance(nvml_summary.get("driver_vram_used_mib"), dict) else None
        )

        # Aggregate median timings
        med_step_ms = statistics.median(step_totals_ms)
        phases_ms = {k: round(statistics.median(v), 3) for k, v in bucket_per_step.items()}
        recompute_total_ms = round(
            phases_ms.get("recompute_linear_attn", 0.0)
            + phases_ms.get("recompute_mla_attn", 0.0)
            + phases_ms.get("recompute_mlp", 0.0),
            3,
        )
        trunk_bwd_net_ms = round(max(0.0, phases_ms.get("trunk_bwd_total", 0.0) - recompute_total_ms), 3)
        embed_misc_fwd_ms = round(
            max(
                0.0,
                phases_ms.get("trunk_fwd_total", 0.0)
                - phases_ms.get("linear_attn_fwd", 0.0)
                - phases_ms.get("mla_attn_fwd", 0.0)
                - phases_ms.get("mlp_fwd", 0.0),
            ),
            3,
        )
        phases_ms["embed_norm_landmark_fwd"] = embed_misc_fwd_ms
        phases_ms["recompute_total"] = recompute_total_ms
        phases_ms["trunk_bwd_net"] = trunk_bwd_net_ms

        total_model_tokens = grad_accum * batch_size * cfg.block_size * cfg.logical_context_chunks
        total_real_tokens = grad_accum * batch_size * real_T * cfg.logical_context_chunks
        step_sec = max(1e-6, med_step_ms * 1e-3)
        model_tok_s = total_model_tokens / step_sec
        real_tok_s = total_real_tokens / step_sec
        eff_useful_tflops = flops_info["useful_total_tflops"] / step_sec
        eff_exec_tflops = flops_info["executed_total_tflops"] / step_sec
        peak_t = _gpu_peak_tflops_for_dtype(gpu, cfg_meta["effective_precision"])
        calib_t = float(calib.get("gemm_tflops") or 0.0)

        res["step_timing"] = {
            "timed_steps": len(step_totals_ms),
            "step_ms_median": round(med_step_ms, 2),
            "step_ms_all": [round(x, 2) for x in step_totals_ms],
            "model_tok_per_s": round(model_tok_s, 1),
            "real_tok_per_s": round(real_tok_s, 1),
            "eff_useful_tflops": round(eff_useful_tflops, 2),
            "eff_executed_tflops": round(eff_exec_tflops, 2),
            "e2e_mfu_peak_pct": round(100.0 * eff_useful_tflops / max(1e-6, peak_t), 1) if peak_t > 0 else 0.0,
            "e2e_mfu_calib_pct": round(100.0 * eff_useful_tflops / max(1e-6, calib_t), 1) if calib_t > 0 else 0.0,
            "e2e_hfu_peak_pct": round(100.0 * eff_exec_tflops / max(1e-6, peak_t), 1) if peak_t > 0 else 0.0,
            "phases_ms": phases_ms,
            "phases_pct": {
                k: round(100.0 * v / max(1e-6, med_step_ms), 1)
                for k, v in phases_ms.items()
            },
        }

        if chunks_per_step:
            n_c = len(chunks_per_step[0])
            res["per_chunk_ms"] = [
                {
                    "chunk_idx": ci,
                    "role": "local_only" if ci == 0 else f"remote_prefix_{ci * cfg.block_size}",
                    "median_ms": round(statistics.median(step[ci] for step in chunks_per_step), 2),
                }
                for ci in range(n_c)
            ]

        # 32-layer projection when profiled with fewer layers (clearly labeled!).
        # Account accurately for where LM-head backward executes:
        # - `fused_chunked` computes LM-head backward inline inside `loss_ce_fwd`, so
        #   `trunk_bwd_net_ms` is 100% trunk backward (`fixed_loss_bwd_est = 0.0`).
        # - Other backends (e.g. `cut`, `chunked`) run LM-head backward inside
        #   `trunk_bwd_net_ms`; refine with CUPTI `_cce_backward_kernel` once available.
        def _compute_projected_32l(cupti_info: dict[str, Any] | None = None) -> dict[str, Any]:
            if cfg.n_layer == 32:
                return {"is_projected": False, "source_layers": 32}
            s32 = 32.0 / max(1, cfg.n_layer)
            scaled_trunk_fwd = (
                phases_ms.get("linear_attn_fwd", 0.0)
                + phases_ms.get("mla_attn_fwd", 0.0)
                + phases_ms.get("mlp_fwd", 0.0)
            ) * s32
            scaled_recomp = recompute_total_ms * s32
            active_loss = ""
            try:
                active_loss = str(get_loss_backend_state().get("active") or "")
            except Exception:
                active_loss = str(res["config"].get("loss_backend") or "")
            if active_loss == "fused_chunked":
                fixed_loss_bwd_est = 0.0
            else:
                measured_cce_bwd = 0.0
                if cupti_info:
                    for tk in cupti_info.get("top_kernels", []):
                        if "_cce_backward_kernel" in str(tk.get("name", "")):
                            measured_cce_bwd += float(tk.get("total_ms", 0.0))
                if measured_cce_bwd > 0.0:
                    fixed_loss_bwd_est = min(trunk_bwd_net_ms, measured_cce_bwd)
                else:
                    fixed_loss_bwd_est = min(trunk_bwd_net_ms, phases_ms.get("loss_ce_fwd", 0.0) * 1.5)
            scaled_bwd_net = max(0.0, trunk_bwd_net_ms - fixed_loss_bwd_est) * s32 + fixed_loss_bwd_est
            scaled_opt = phases_ms.get("optimizer_step", 0.0) * s32
            fixed_parts = (
                phases_ms.get("h2d", 0.0)
                + embed_misc_fwd_ms
                + phases_ms.get("mtp_fwd", 0.0)
                + phases_ms.get("loss_ce_fwd", 0.0)
                + phases_ms.get("grad_clip_scale", 0.0) * (0.5 + 0.5 * s32)
            )
            proj_step_ms = scaled_trunk_fwd + scaled_recomp + scaled_bwd_net + scaled_opt + fixed_parts
            return {
                "is_projected": True,
                "source_layers": cfg.n_layer,
                "scale_factor": round(s32, 2),
                "fixed_loss_bwd_est_ms": round(fixed_loss_bwd_est, 2),
                "projected_step_ms": round(proj_step_ms, 2),
                "projected_model_tok_per_s": round(total_model_tokens / max(1e-6, proj_step_ms * 1e-3), 1),
                "projected_real_tok_per_s": round(total_real_tokens / max(1e-6, proj_step_ms * 1e-3), 1),
            }

        res["projected_32l"] = _compute_projected_32l(None)

        if data_wait_ms_samples:
            n_st = max(1, len(step_totals_ms))
            per_step_data_ms = sum(data_wait_ms_samples) / n_st
            res["data_pipeline"]["data_wait_ms_per_step"] = round(per_step_data_ms, 2)
            res["data_pipeline"]["data_wait_pct_of_step"] = round(100.0 * per_step_data_ms / max(1e-6, med_step_ms), 1)
            res["data_pipeline"]["chunk_wait_ms_median"] = round(statistics.median(data_wait_ms_samples), 2)

        res["nvml"] = nvml_summary

        # VRAM Anatomy
        opt_gpu_bytes = optimizer.state_vram_bytes() if hasattr(optimizer, "state_vram_bytes") else 0
        peak_alloc_mib = peak_alloc_step / (1024.0 ** 2)
        peak_res_mib = peak_reserved_step / (1024.0 ** 2)
        total_vram_mib = gpu.vram_gib * 1024.0
        driver_overhead_mib = max(0.0, float(driver_used_mib) - peak_res_mib) if driver_used_mib is not None else None
        headroom_mib = (
            max(0.0, total_vram_mib - float(driver_used_mib))
            if driver_used_mib is not None
            else max(0.0, total_vram_mib - peak_res_mib)
        )
        res["vram"] = {
            "total_vram_mib": round(total_vram_mib, 1),
            "weights_mib": round(param_bytes / (1024.0 ** 2), 1),
            "model_alloc_delta_mib": round(max(0, vram_after_model - vram_before_model) / (1024.0 ** 2), 1),
            "grads_mib": round(grad_bytes / (1024.0 ** 2), 1),
            "optim_gpu_state_mib": round(opt_gpu_bytes / (1024.0 ** 2), 1),
            "optim_pinned_host_mib": round(opt_pinned_host_bytes / (1024.0 ** 2), 1),
            "fwd_peak_alloc_mib": round(fwd_peak_alloc / (1024.0 ** 2), 1),
            "bwd_peak_alloc_mib": round(bwd_peak_alloc / (1024.0 ** 2), 1),
            "step_peak_allocated_mib": round(peak_alloc_mib, 1),
            "step_peak_reserved_mib": round(peak_res_mib, 1),
            "allocator_frag_mib": round(max(0.0, peak_res_mib - peak_alloc_mib), 1),
            "allocator_frag_pct": round(100.0 * max(0.0, peak_res_mib - peak_alloc_mib) / max(1.0, peak_res_mib), 1),
            "driver_used_mib": round(float(driver_used_mib), 1) if driver_used_mib is not None else None,
            "driver_overhead_mib": round(driver_overhead_mib, 1) if driver_overhead_mib is not None else None,
            "headroom_mib": round(headroom_mib, 1),
        }

        # --- Phase D: Clean Steady-State CUPTI Hardware Anatomy ---
        if enable_cupti:
            try:
                from torch.profiler import ProfilerActivity, profile

                torch_mod.cuda.synchronize()
                with profile(
                    activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                    record_shapes=False,
                    profile_memory=False,
                    with_stack=False,
                ) as prof:
                    t0 = time.perf_counter()
                    _run_one_step(None, None)
                    torch_mod.cuda.synchronize()
                    wall_ms = (time.perf_counter() - t0) * 1000.0
                res["cupti"] = _parse_cupti_profiler(prof, wall_ms=wall_ms)
                res["projected_32l"] = _compute_projected_32l(res["cupti"])
                if trace_out:
                    prof.export_chrome_trace(trace_out)
                    res["cupti"]["trace_out"] = trace_out
            except Exception as exc:
                res["errors"].append(f"cupti: {exc!r}")

        # Collect fail-closed fast-path hit counters
        try:
            from speed.optim.newton_schulz import get_muon_triton_stats
            res["runtime_counters"]["muon_triton"] = get_muon_triton_stats(reset=False)
        except Exception:
            pass
        try:
            from speed.gdn2 import get_gdn2_runtime_stats
            res["runtime_counters"]["gdn2"] = get_gdn2_runtime_stats(reset=False)
        except Exception:
            pass
        try:
            from speed.landmark.hisa_training import get_hisa_runtime_stats
            res["runtime_counters"]["hisa"] = get_hisa_runtime_stats(reset=False)
        except Exception:
            pass
        try:
            res["runtime_counters"]["loss"] = get_loss_backend_state()
        except Exception:
            pass
        try:
            from speed.rmsnorm.triton_kernel import get_rmsnorm_fusion_stats
            res["runtime_counters"]["rmsnorm"] = get_rmsnorm_fusion_stats(reset=False)
        except Exception:
            pass
        try:
            from speed.mla.gating import get_fused_gate_stats
            res["runtime_counters"]["mla_gate"] = get_fused_gate_stats(reset=False)
        except Exception:
            pass
        try:
            if hasattr(optimizer, "get_stats"):
                res["runtime_counters"]["muon"] = optimizer.get_stats()
        except Exception:
            pass
        try:
            from speed.gdn2.triton.frontend_fusion import get_gdn2_frontend_stats
            res["runtime_counters"]["gdn2_frontend"] = get_gdn2_frontend_stats(reset=False)
        except Exception:
            pass
        try:
            from speed.fp8 import (
                get_compressed_mlp_stats,
                get_fp8_gemm_accum_config,
                get_wave19_defrag_stats,
                get_wave20_bw_stats,
                get_wave23_fp8_stats,
            )
            res["runtime_counters"]["fp8_gemm_accum"] = get_fp8_gemm_accum_config()
            res["runtime_counters"]["compressed_mlp"] = get_compressed_mlp_stats(reset=False)
            res["runtime_counters"]["wave19_defrag"] = get_wave19_defrag_stats(reset=False)
            res["runtime_counters"]["wave20_bw"] = get_wave20_bw_stats(reset=False)
            res["runtime_counters"]["wave23_fp8"] = get_wave23_fp8_stats(reset=False)
        except Exception:
            pass
        try:
            from speed.mla.rope import get_rope_stats
            res["runtime_counters"]["rope"] = get_rope_stats(reset=False)
        except Exception:
            pass
        try:
            from speed.landmark.mla_unified.router import get_hisa_router_stats
            res["runtime_counters"]["hisa_router"] = get_hisa_router_stats(reset=False)
        except Exception:
            pass
        try:
            from speed.mlp import get_fused_mlp_stats
            res["runtime_counters"]["fused_mlp"] = get_fused_mlp_stats(reset=False)
        except Exception:
            pass
        res["runtime_counters"]["loop2"] = {
            "installed": bool(getattr(model, "_loop_runtime_installed", False)),
            "loop_steps": int(cfg.loop_steps),
            "stored_layers": int(cfg.n_layer),
            "effective_layers": int(cfg.n_layer) * max(1, int(cfg.loop_steps)),
            "forward_chunks": int(getattr(model, "_loop_forward_chunks", 0)),
            "audited_forward_chunks": int(getattr(model, "_loop_audited_forward_chunks", 0)),
            "topology_audited": bool(getattr(model, "_loop_topology_audited", False)),
        }
        try:
            from fla.ops.kda.gate import get_kda_gate_bwd_stats
            res["runtime_counters"]["kda_gate_bwd"] = get_kda_gate_bwd_stats(reset=False)
        except Exception:
            pass
        try:
            from fla.ops.gdn2.chunk_intra import get_gdn2_intra_stats
            res["runtime_counters"]["gdn2_intra"] = get_gdn2_intra_stats(reset=False)
        except Exception:
            pass
        try:
            from fla.ops.gdn2.chunk_bwd import get_gdn2_bwd_stats
            res["runtime_counters"]["gdn2_bwd"] = get_gdn2_bwd_stats(reset=False)
        except Exception:
            pass
        try:
            from fla.ops.common.chunk_delta_h import get_delta_h_wave17_stats
            res["runtime_counters"]["gdn2_delta_h"] = get_delta_h_wave17_stats(reset=False)
        except Exception:
            pass
        try:
            from speed.gdn2.cuda_intracard_cp import get_intracard_cp_stats
            res["runtime_counters"]["gdn2_intracard_cp"] = get_intracard_cp_stats(reset=False)
        except Exception:
            pass
        try:
            from speed.gdn2.cuda_kernels import get_gdn2_cuda_stats
            res["runtime_counters"]["gdn2_cuda"] = get_gdn2_cuda_stats(reset=False)
        except Exception:
            pass
        try:
            from fla.ops.gla.chunk import get_gla_fwd_o_norm_stats
            res["runtime_counters"]["gla_fwd_o_norm"] = get_gla_fwd_o_norm_stats(reset=False)
        except Exception:
            pass
        try:
            from speed.gdn2.triton.fused_conv_norm import get_fused_conv_norm_stats
            res["runtime_counters"]["gdn2_conv_norm"] = get_fused_conv_norm_stats(reset=False)
        except Exception:
            pass
        try:
            from speed.gdn2.triton.conv_norm_tilelang import get_tilelang_conv_norm_stats
            res["runtime_counters"]["gdn2_tl_conv_norm"] = get_tilelang_conv_norm_stats(reset=False)
        except Exception:
            pass
        try:
            from speed.mla import get_mla_pipeline_stats
            res["runtime_counters"]["mla_pipeline"] = get_mla_pipeline_stats(reset=False)
        except Exception:
            pass
        try:
            from speed.mla.fused_pipeline import get_wave24_mla_stats
            res["runtime_counters"]["wave24_mla"] = get_wave24_mla_stats(reset=False)
        except Exception:
            pass
        try:
            from speed.mla.remote_router_triton import get_mla_remote_router_stats
            res["runtime_counters"]["mla_remote_router"] = get_mla_remote_router_stats(reset=False)
        except Exception:
            pass

    except Exception as exc:
        res["status"] = "error"
        res["errors"].append(f"e2e_anatomy: {exc!r}\n{traceback.format_exc()}")
    finally:
        if real_stream is not None:
            try:
                real_stream.close()
            except Exception:
                pass
        del model, optimizer
        _cleanup_cuda(torch_mod)

    return res


# ===========================================================================
# 7. Deep Operator & Ablation Suites ([3] - [8])
# ===========================================================================

def run_gdn2_suite(
    torch_mod,
    bench,
    *,
    B: int,
    T: int,
    D: int,
    H: int,
    K: int,
    V: int,
    gdn2_fuse_in_norm: bool,
    dtype,
) -> dict[str, Any]:
    results: dict[str, Any] = {"status": "ok", "benchmarks": [], "parity": [], "saved_tensors": {}, "errors": []}
    elem_sz = torch_mod.empty((), dtype=dtype).element_size()
    kd = H * K
    vd = H * V
    hv = V

    # (a) .contiguous() slice-copy overhead
    try:
        in_out = 3 * kd + 2 * vd + 2 * hv
        proj = torch_mod.randn((B, T, in_out), device="cuda", dtype=dtype)
        qkv_raw, f0, b_flat, w_flat, g0 = proj.split([2 * kd + vd, hv, kd, vd, hv], dim=-1)
        q_s, k_s, v_s = qkv_raw.split([kd, kd, vd], dim=-1)
        bytes_fg = 2 * (f0.numel() + g0.numel()) * elem_sz
        bytes_all6 = 2 * (q_s.numel() + k_s.numel() + v_s.numel() + b_flat.numel() + w_flat.numel() + f0.numel() + g0.numel()) * elem_sz
        results["benchmarks"].append(bench("gdn2.contiguous_f0_g0_only", lambda: (f0.contiguous(), g0.contiguous()), est_bytes=bytes_fg))
        results["benchmarks"].append(bench("gdn2.contiguous_qkv_bw_fg_slices", lambda: (q_s.contiguous(), k_s.contiguous(), v_s.contiguous(), b_flat.contiguous(), w_flat.contiguous(), f0.contiguous(), g0.contiguous()), est_bytes=bytes_all6))
        del proj, qkv_raw, f0, b_flat, w_flat, g0, q_s, k_s, v_s
        _cleanup_cuda(torch_mod)
    except Exception as exc:
        results["errors"].append(f"gdn2.contiguous: {exc!r}")

    # (b) fused_qkv_conv_silu_l2norm vs unfused + fwd/bwd parity
    try:
        from speed.gdn2.short_conv import CausalDepthwiseShortConv1d
        from speed.gdn2.triton.fused_conv_norm import fused_qkv_conv_silu_l2norm

        C_qkv = 2 * kd + vd
        W_conv = 4
        x_qkv = torch_mod.randn((B, T, C_qkv), device="cuda", dtype=dtype, requires_grad=True)
        conv_mod = CausalDepthwiseShortConv1d(C_qkv, W_conv).to(device="cuda", dtype=dtype)
        w_conv = conv_mod.conv.weight.squeeze(1).detach().clone().requires_grad_(True)
        b_conv = conv_mod.conv.bias.detach().clone().requires_grad_(True)
        dq_g = torch_mod.randn((B, T, H, K), device="cuda", dtype=dtype)
        dk_g = torch_mod.randn((B, T, H, K), device="cuda", dtype=dtype)
        dv_g = torch_mod.randn((B, T, H, V), device="cuda", dtype=dtype)

        def _l2n(t):
            tf = t.float()
            return (tf * torch_mod.rsqrt((tf * tf).sum(dim=-1, keepdim=True) + 1e-6)).to(t.dtype)

        def _unfused_conv_fwd():
            y = conv_mod(x_qkv, activation="silu")
            q, k, v = y.split([kd, kd, vd], dim=-1)
            return _l2n(q.view(B, T, H, K)), _l2n(k.view(B, T, H, K)), v.view(B, T, H, V)

        def _fused_conv_fwd():
            return fused_qkv_conv_silu_l2norm(
                x_qkv, w_conv, b_conv, num_heads=H, num_v_heads=H, head_k_dim=K, head_v_dim=V,
            )

        def _clear_conv():
            x_qkv.grad = None
            w_conv.grad = None
            b_conv.grad = None
            conv_mod.zero_grad(set_to_none=True)

        # Numerical parity gate (fwd + bwd)
        _clear_conv()
        ref_out = _unfused_conv_fwd()
        torch_mod.autograd.backward(ref_out, (dq_g, dk_g, dv_g))
        ref_dx = x_qkv.grad.detach().clone()
        _clear_conv()
        tst_out = _fused_conv_fwd()
        torch_mod.autograd.backward(tst_out, (dq_g, dk_g, dv_g))
        tst_dx = x_qkv.grad.detach().clone()
        results["parity"].append(check_parity(torch_mod, ref_out, tst_out, label="gdn2.conv_silu_l2norm.fwd"))
        results["parity"].append(check_parity(torch_mod, ref_dx, tst_dx, label="gdn2.conv_silu_l2norm.dx"))
        del ref_out, tst_out, ref_dx, tst_dx

        bytes_conv_fwd = 2 * B * T * C_qkv * elem_sz
        bytes_conv_fb = 5 * B * T * C_qkv * elem_sz
        with torch_mod.no_grad():
            results["benchmarks"].append(bench("gdn2.conv_silu_l2norm.fused_fwd", _fused_conv_fwd, est_bytes=bytes_conv_fwd))
            results["benchmarks"].append(bench("gdn2.conv_silu_l2norm.unfused_fwd", _unfused_conv_fwd, est_bytes=bytes_conv_fwd))
        results["benchmarks"].append(bench("gdn2.conv_silu_l2norm.fused_fwd_bwd", lambda: torch_mod.autograd.backward(_fused_conv_fwd(), (dq_g, dk_g, dv_g)), est_bytes=bytes_conv_fb, setup_each=_clear_conv))
        results["benchmarks"].append(bench("gdn2.conv_silu_l2norm.unfused_fwd_bwd", lambda: torch_mod.autograd.backward(_unfused_conv_fwd(), (dq_g, dk_g, dv_g)), est_bytes=bytes_conv_fb, setup_each=_clear_conv))
        del x_qkv, conv_mod, w_conv, b_conv, dq_g, dk_g, dv_g
        _cleanup_cuda(torch_mod)
    except Exception as exc:
        results["errors"].append(f"gdn2.conv_silu_l2norm: {exc!r}")

    # (c) fused_bw_sigmoid vs eager + parity
    try:
        from speed.gdn2.triton.fused_gates import fused_bw_sigmoid

        b_in = torch_mod.randn((B, T, kd), device="cuda", dtype=dtype, requires_grad=True)
        w_in = torch_mod.randn((B, T, vd), device="cuda", dtype=dtype, requires_grad=True)
        db_g = torch_mod.randn_like(b_in)
        dw_g = torch_mod.randn_like(w_in)

        def _clear_bw():
            b_in.grad = None
            w_in.grad = None

        def _fused_bw_fwd():
            return fused_bw_sigmoid(b_in, w_in, b_scale=1.0, out_dtype=dtype)

        def _eager_bw_fwd():
            return torch_mod.sigmoid(b_in.float()).to(dtype), torch_mod.sigmoid(w_in.float()).to(dtype)

        _clear_bw()
        ro = _eager_bw_fwd()
        torch_mod.autograd.backward(ro, (db_g, dw_g))
        rg = (b_in.grad.detach().clone(), w_in.grad.detach().clone())
        _clear_bw()
        to = _fused_bw_fwd()
        torch_mod.autograd.backward(to, (db_g, dw_g))
        tg = (b_in.grad.detach().clone(), w_in.grad.detach().clone())
        results["parity"].append(check_parity(torch_mod, ro, to, label="gdn2.bw_sigmoid.fwd"))
        results["parity"].append(check_parity(torch_mod, rg, tg, label="gdn2.bw_sigmoid.bwd"))
        del ro, to, rg, tg

        bytes_bw_fwd = 2 * B * T * (kd + vd) * elem_sz
        bytes_bw_fb = 5 * B * T * (kd + vd) * elem_sz
        with torch_mod.no_grad():
            results["benchmarks"].append(bench("gdn2.bw_sigmoid.fused_fwd", _fused_bw_fwd, est_bytes=bytes_bw_fwd))
            results["benchmarks"].append(bench("gdn2.bw_sigmoid.eager_fwd", _eager_bw_fwd, est_bytes=bytes_bw_fwd))
        results["benchmarks"].append(bench("gdn2.bw_sigmoid.fused_fwd_bwd", lambda: torch_mod.autograd.backward(_fused_bw_fwd(), (db_g, dw_g)), est_bytes=bytes_bw_fb, setup_each=_clear_bw))
        results["benchmarks"].append(bench("gdn2.bw_sigmoid.eager_fwd_bwd", lambda: torch_mod.autograd.backward(_eager_bw_fwd(), (db_g, dw_g)), est_bytes=bytes_bw_fb, setup_each=_clear_bw))
        del b_in, w_in, db_g, dw_g
        _cleanup_cuda(torch_mod)
    except Exception as exc:
        results["errors"].append(f"gdn2.bw_sigmoid: {exc!r}")

    # (d) chunk_gdn2 2x2 fusion matrix + parity + FLOPs
    try:
        from fla.ops.gdn2 import chunk_gdn2
        from speed.gdn2.native import gdn2_log_gate

        q = torch_mod.randn((B, T, H, K), device="cuda", dtype=dtype, requires_grad=True)
        k = torch_mod.randn((B, T, H, K), device="cuda", dtype=dtype, requires_grad=True)
        # GDN-2's Householder erase step (I - k (b*k)^T) mathematically requires ||k||_2 = 1;
        # when use_qk_l2norm_in_kernel=False, callers must supply pre-normalized q, k (matching
        # GDN2Attention's fused_conv_silu_l2norm frontend and FLA's official test_gdn2.py).
        q_norm = torch_mod.nn.functional.normalize(q.detach().float(), p=2, dim=-1).to(dtype).requires_grad_(True)
        k_norm = torch_mod.nn.functional.normalize(k.detach().float(), p=2, dim=-1).to(dtype).requires_grad_(True)
        v = torch_mod.randn((B, T, H, V), device="cuda", dtype=dtype, requires_grad=True)
        g_raw = torch_mod.randn((B, T, H, K), device="cuda", dtype=dtype, requires_grad=True)
        b_gate = torch_mod.rand((B, T, H, K), device="cuda", dtype=dtype, requires_grad=True)
        w_gate = torch_mod.rand((B, T, H, V), device="cuda", dtype=dtype, requires_grad=True)
        A_log = torch_mod.log(torch_mod.empty((H,), device="cuda", dtype=torch_mod.float32).uniform_(1.0, 16.0)).requires_grad_(True)
        dt_bias = torch_mod.zeros((H * K,), device="cuda", dtype=torch_mod.float32, requires_grad=True)
        do_g = torch_mod.randn((B, T, H, V), device="cuda", dtype=dtype)

        def _clear_chunk():
            for t in (q, k, q_norm, k_norm, v, g_raw, b_gate, w_gate, A_log, dt_bias):
                t.grad = None

        bytes_chunk_fb = 21 * B * T * H * K * elem_sz
        # Approximate FLOPs for fwd+bwd chunk recurrence (~3 * 8 * B * T * H * K^2)
        flops_chunk_fb = 24.0 * B * T * H * K * K

        # Parity check gate1 vs gate0 (with L2-normalized q_norm, k_norm and l2=0 so inputs are valid & identical)
        _clear_chunk()
        o_g1, _ = chunk_gdn2(q_norm, k_norm, v, g_raw, b_gate, w_gate, scale=K ** -0.5, output_final_state=False, use_qk_l2norm_in_kernel=False, use_gate_in_kernel=True, A_log=A_log, dt_bias=dt_bias)
        o_g1.backward(do_g)
        dq_g1 = q_norm.grad.detach().clone()
        dg_g1 = g_raw.grad.detach().clone()
        _clear_chunk()
        g_act = gdn2_log_gate(g_raw, A_log, dt_bias, lower_bound=None)
        o_g0, _ = chunk_gdn2(q_norm, k_norm, v, g_act, b_gate, w_gate, scale=K ** -0.5, output_final_state=False, use_qk_l2norm_in_kernel=False, use_gate_in_kernel=False)
        o_g0.backward(do_g)
        dq_g0 = q_norm.grad.detach().clone()
        dg_g0 = g_raw.grad.detach().clone()
        results["parity"].append(check_parity(torch_mod, o_g0, o_g1, label="gdn2.chunk_gdn2.gate1_vs_gate0.fwd"))
        results["parity"].append(check_parity(torch_mod, dq_g0, dq_g1, label="gdn2.chunk_gdn2.gate1_vs_gate0.dq"))
        results["parity"].append(check_parity(torch_mod, dg_g0, dg_g1, label="gdn2.chunk_gdn2.gate1_vs_gate0.dg"))
        del o_g1, o_g0, dq_g1, dq_g0, dg_g1, dg_g0, g_act

        for use_gate in (True, False):
            for use_l2 in (True, False):
                label = f"gdn2.chunk_gdn2.gate{int(use_gate)}_l2{int(use_l2)}_fwd_bwd"

                def _run_chunk(ug=use_gate, ul2=use_l2):
                    qi, ki = (q, k) if ul2 else (q_norm, k_norm)
                    if ug:
                        o, _ = chunk_gdn2(
                            qi, ki, v, g_raw, b_gate, w_gate,
                            scale=K ** -0.5, output_final_state=False,
                            use_qk_l2norm_in_kernel=ul2, use_gate_in_kernel=True,
                            A_log=A_log, dt_bias=dt_bias,
                        )
                    else:
                        ga = gdn2_log_gate(g_raw, A_log, dt_bias, lower_bound=None)
                        o, _ = chunk_gdn2(
                            qi, ki, v, ga, b_gate, w_gate,
                            scale=K ** -0.5, output_final_state=False,
                            use_qk_l2norm_in_kernel=ul2, use_gate_in_kernel=False,
                        )
                    o.backward(do_g)

                results["benchmarks"].append(bench(label, _run_chunk, est_bytes=bytes_chunk_fb, est_flops=flops_chunk_fb, setup_each=_clear_chunk))

        del q, k, q_norm, k_norm, v, g_raw, b_gate, w_gate, A_log, dt_bias, do_g
        _cleanup_cuda(torch_mod)
    except Exception as exc:
        results["errors"].append(f"gdn2.chunk_gdn2: {exc!r}")

    # (e) headwise_rmsnorm_gated fused vs unfused + parity
    try:
        from speed.gdn2.native import HeadwiseRMSNormGated
        from speed.gdn2.triton.headwise_rmsnorm_gated import fused_headwise_rmsnorm_gated

        x_n = torch_mod.randn((B, T, H, V), device="cuda", dtype=dtype, requires_grad=True)
        g_n = torch_mod.randn((B, T, H, V), device="cuda", dtype=dtype, requires_grad=True)
        do_n = torch_mod.randn((B, T, H, V), device="cuda", dtype=dtype)
        norm_mod = HeadwiseRMSNormGated(V, eps=1e-5).to(device="cuda", dtype=dtype)

        def _clear_norm():
            x_n.grad = None
            g_n.grad = None
            norm_mod.zero_grad(set_to_none=True)

        _clear_norm()
        yr = norm_mod(x_n, g_n)
        yr.backward(do_n)
        gr = (x_n.grad.detach().clone(), g_n.grad.detach().clone())
        _clear_norm()
        yt = fused_headwise_rmsnorm_gated(x_n, g_n, norm_mod.weight, norm_mod.eps)
        yt.backward(do_n)
        gt = (x_n.grad.detach().clone(), g_n.grad.detach().clone())
        results["parity"].append(check_parity(torch_mod, yr, yt, label="gdn2.headwise_rmsnorm_gated.fwd"))
        results["parity"].append(check_parity(torch_mod, gr, gt, label="gdn2.headwise_rmsnorm_gated.bwd"))
        del yr, yt, gr, gt

        bytes_n_fwd = 3 * B * T * H * V * elem_sz
        bytes_n_fb = 7 * B * T * H * V * elem_sz
        with torch_mod.no_grad():
            results["benchmarks"].append(bench("gdn2.headwise_rmsnorm_gated.fused_fwd", lambda: fused_headwise_rmsnorm_gated(x_n, g_n, norm_mod.weight, norm_mod.eps), est_bytes=bytes_n_fwd))
            results["benchmarks"].append(bench("gdn2.headwise_rmsnorm_gated.unfused_fwd", lambda: norm_mod(x_n, g_n), est_bytes=bytes_n_fwd))
        results["benchmarks"].append(bench("gdn2.headwise_rmsnorm_gated.fused_fwd_bwd", lambda: fused_headwise_rmsnorm_gated(x_n, g_n, norm_mod.weight, norm_mod.eps).backward(do_n), est_bytes=bytes_n_fb, setup_each=_clear_norm))
        results["benchmarks"].append(bench("gdn2.headwise_rmsnorm_gated.unfused_fwd_bwd", lambda: norm_mod(x_n, g_n).backward(do_n), est_bytes=bytes_n_fb, setup_each=_clear_norm))
        del x_n, g_n, do_n, norm_mod
        _cleanup_cuda(torch_mod)
    except Exception as exc:
        results["errors"].append(f"gdn2.headwise_rmsnorm_gated: {exc!r}")

    # (f) Full GDN2Attention: forward, forward_logical_chunk (with state), decode_step + saved_tensors
    try:
        from speed.gdn2 import GDN2Attention, install_gdn2_optimizations

        cfg = SimpleNamespace(
            n_embd=D,
            n_head=H,
            n_layer=32,
            gdn2_head_dim=K,
            gdn2_expand_v=float(V) / float(K),
            gdn2_num_v_heads=H,
            gdn2_short_conv_kernel_size=4,
            gdn2_use_short_conv=True,
            gdn2_allow_neg_eigval=False,
            gdn2_safe_gate=True,
            gdn2_gate_lower_bound=-5.0,
            gdn2_fused=True,
            gdn2_fuse_in_norm=bool(gdn2_fuse_in_norm),
            fp8_enabled=False,
            gdn2_decay_precision="bf16",
            gdn2_bw_precision="bf16",
            gdn2_out_gate_precision="bf16",
        )
        attn = GDN2Attention(cfg, layer_idx=0).to(device="cuda", dtype=dtype)
        install_gdn2_optimizations(attn, cfg)
        attn.A_log.data = attn.A_log.data.float()
        attn.dt_bias.data = attn.dt_bias.data.float()

        x_full = torch_mod.randn((B, T, D), device="cuda", dtype=dtype, requires_grad=True)
        dy_full = torch_mod.randn((B, T, D), device="cuda", dtype=dtype)

        saved_records: list[tuple[int, int, tuple[int, ...], str]] = []
        seen_ptrs: set[int] = set()

        def _pack_hook(t):
            if isinstance(t, torch_mod.Tensor) and t.is_cuda:
                try:
                    raw = getattr(t, "_data", None)
                    stor_t = raw if isinstance(raw, torch_mod.Tensor) else t
                    ptr = stor_t.untyped_storage().data_ptr()
                    if ptr not in seen_ptrs:
                        seen_ptrs.add(ptr)
                        dt_label = (
                            f"{type(t).__name__}({str(stor_t.dtype).replace('torch.', '')})"
                            if raw is not None
                            else str(t.dtype).replace("torch.", "")
                        )
                        saved_records.append(
                            (ptr, stor_t.numel() * stor_t.element_size(), tuple(t.shape), dt_label)
                        )
                except Exception:
                    pass
            return t

        attn.zero_grad(set_to_none=True)
        x_full.grad = None
        with torch_mod.autograd.graph.saved_tensors_hooks(_pack_hook, lambda t: t):
            y_probe = attn(x_full)
        y_probe.backward(dy_full)
        del y_probe
        total_saved_bytes = sum(r[1] for r in saved_records)
        results["saved_tensors"] = {
            "unique_cuda_tensors": len(saved_records),
            "total_saved_mib": round(total_saved_bytes / (1024.0 ** 2), 2),
            "projected_24_layers_gib": round(24.0 * total_saved_bytes / (1024.0 ** 3), 2),
            "top_tensors": [
                {"shape": list(r[2]), "dtype": r[3], "mib": round(r[1] / (1024.0 ** 2), 2)}
                for r in sorted(saved_records, key=lambda r: -r[1])[:8]
            ],
        }

        def _clear_full():
            x_full.grad = None
            attn.zero_grad(set_to_none=True)

        # Analytic layer FLOPs: projections + chunk core
        proj_params = D * (3 * kd + 2 * vd + 2 * hv) + hv * (kd + vd) + vd * D
        layer_fwd_flops = 2.0 * B * T * proj_params + 8.0 * B * T * H * K * K

        with torch_mod.no_grad():
            results["benchmarks"].append(bench("gdn2.GDN2Attention.fwd", lambda: attn(x_full), est_flops=layer_fwd_flops))
            _, mem0 = attn.forward_logical_chunk(x_full, memory=None)
        results["benchmarks"].append(bench("gdn2.GDN2Attention.fwd_bwd", lambda: attn(x_full).backward(dy_full), est_flops=3.0 * layer_fwd_flops, setup_each=_clear_full))
        results["benchmarks"].append(bench("gdn2.GDN2Attention.logical_chunk_with_state_fb", lambda: attn.forward_logical_chunk(x_full, memory=mem0)[0].backward(dy_full), est_flops=3.0 * layer_fwd_flops, setup_each=_clear_full))

        # Single-token decode_step latency
        x_dec = torch_mod.randn((B, 1, D), device="cuda", dtype=dtype)
        with torch_mod.no_grad():
            _, dec_cache = attn.decode_step(x_dec, cache=None)
            results["benchmarks"].append(bench("gdn2.GDN2Attention.decode_step_t1", lambda: attn.decode_step(x_dec, cache=dec_cache)))
        del attn, x_full, dy_full, mem0, x_dec, dec_cache
        _cleanup_cuda(torch_mod)
    except Exception as exc:
        results["errors"].append(f"gdn2.GDN2Attention: {exc!r}")

    return results


def run_kda_rmsnorm_rope_suite(
    torch_mod,
    bench,
    *,
    B: int,
    T: int,
    D: int,
    H: int,
    K: int,
    mla_rope_dim: int,
    dtype,
) -> dict[str, Any]:
    """Benchmark Triton grouped-bwd RMSNorm, Triton RoPE, and KDA (if FLA KDA available)."""
    results: dict[str, Any] = {"status": "ok", "benchmarks": [], "parity": [], "errors": []}
    elem_sz = torch_mod.empty((), dtype=dtype).element_size()

    # (a) Triton grouped-bwd RMSNorm vs PyTorch reference (+ parity)
    try:
        from speed.rmsnorm.native import rmsnorm_ref
        from speed.rmsnorm.triton_kernel import fused_rmsnorm

        for dim_name, dim_val in (("D1280", D), ("D256_mla_latent", 256)):
            x = torch_mod.randn((B * T, dim_val), device="cuda", dtype=dtype, requires_grad=True)
            w = torch_mod.ones((dim_val,), device="cuda", dtype=dtype, requires_grad=True)
            dy = torch_mod.randn_like(x)

            def _clr(xx=x, ww=w):
                xx.grad = None
                ww.grad = None

            _clr()
            yr = rmsnorm_ref(x, w, 1e-5)
            yr.backward(dy)
            gr = (x.grad.detach().clone(), w.grad.detach().clone())
            _clr()
            yt = fused_rmsnorm(x, w, 1e-5)
            yt.backward(dy)
            gt = (x.grad.detach().clone(), w.grad.detach().clone())
            results["parity"].append(check_parity(torch_mod, yr, yt, label=f"rmsnorm.{dim_name}.fwd"))
            results["parity"].append(check_parity(torch_mod, gr[0], gt[0], label=f"rmsnorm.{dim_name}.dx"))
            results["parity"].append(check_parity(torch_mod, gr[1], gt[1], label=f"rmsnorm.{dim_name}.dw"))
            del yr, yt, gr, gt

            bytes_fwd = 2 * B * T * dim_val * elem_sz
            bytes_fb = 5 * B * T * dim_val * elem_sz
            with torch_mod.no_grad():
                results["benchmarks"].append(bench(f"rmsnorm.{dim_name}.triton_fwd", lambda xx=x, ww=w: fused_rmsnorm(xx, ww, 1e-5), est_bytes=bytes_fwd))
                results["benchmarks"].append(bench(f"rmsnorm.{dim_name}.ref_fwd", lambda xx=x, ww=w: rmsnorm_ref(xx, ww, 1e-5), est_bytes=bytes_fwd))
            results["benchmarks"].append(bench(f"rmsnorm.{dim_name}.triton_fwd_bwd", lambda xx=x, ww=w, d=dy: fused_rmsnorm(xx, ww, 1e-5).backward(d), est_bytes=bytes_fb, setup_each=_clr))
            results["benchmarks"].append(bench(f"rmsnorm.{dim_name}.ref_fwd_bwd", lambda xx=x, ww=w, d=dy: rmsnorm_ref(xx, ww, 1e-5).backward(d), est_bytes=bytes_fb, setup_each=_clr))
            del x, w, dy
        _cleanup_cuda(torch_mod)
    except Exception as exc:
        results["errors"].append(f"rmsnorm: {exc!r}")

    # (b) Triton RoPE vs PyTorch reference (+ parity)
    try:
        from speed.mla.native import apply_rope_ref
        from speed.mla.rope import apply_rope_triton

        for rname, rdim in ((f"D{mla_rope_dim}_mla", mla_rope_dim), ("D64_full", 64)):
            x = torch_mod.randn((B, T, H, rdim), device="cuda", dtype=dtype, requires_grad=True)
            dy = torch_mod.randn_like(x)
            pos = torch_mod.arange(T, device="cuda", dtype=torch_mod.float32)
            inv_freq = 1.0 / (10000.0 ** (torch_mod.arange(0, rdim, 2, device="cuda", dtype=torch_mod.float32) / rdim))
            freqs = torch_mod.outer(pos, inv_freq)
            cos = freqs.cos().to(dtype)
            sin = freqs.sin().to(dtype)

            def _clr_r(xx=x):
                xx.grad = None

            _clr_r()
            yr = apply_rope_ref(x, cos, sin)
            yr.backward(dy)
            dx_r = x.grad.detach().clone()
            _clr_r()
            yt = apply_rope_triton(x, cos, sin)
            yt.backward(dy)
            dx_t = x.grad.detach().clone()
            results["parity"].append(check_parity(torch_mod, yr, yt, label=f"rope.{rname}.fwd"))
            results["parity"].append(check_parity(torch_mod, dx_r, dx_t, label=f"rope.{rname}.dx"))
            del yr, yt, dx_r, dx_t

            bytes_fwd = 2 * B * T * H * rdim * elem_sz
            bytes_fb = 4 * B * T * H * rdim * elem_sz
            with torch_mod.no_grad():
                results["benchmarks"].append(bench(f"rope.{rname}.triton_fwd", lambda xx=x, c=cos, s=sin: apply_rope_triton(xx, c, s), est_bytes=bytes_fwd))
                results["benchmarks"].append(bench(f"rope.{rname}.ref_fwd", lambda xx=x, c=cos, s=sin: apply_rope_ref(xx, c, s), est_bytes=bytes_fwd))
            results["benchmarks"].append(bench(f"rope.{rname}.triton_fwd_bwd", lambda xx=x, c=cos, s=sin, d=dy: apply_rope_triton(xx, c, s).backward(d), est_bytes=bytes_fb, setup_each=_clr_r))
            results["benchmarks"].append(bench(f"rope.{rname}.ref_fwd_bwd", lambda xx=x, c=cos, s=sin, d=dy: apply_rope_ref(xx, c, s).backward(d), est_bytes=bytes_fb, setup_each=_clr_r))
            del x, dy, pos, inv_freq, freqs, cos, sin
        _cleanup_cuda(torch_mod)
    except Exception as exc:
        results["errors"].append(f"rope: {exc!r}")

    # (c) KDA kernel & module benchmark (if fla.ops.kda is available)
    try:
        from speed.kda import (
            USE_FLA_KDA,
            KimiDeltaAttention,
            install_kda_optimizations,
        )

        if USE_FLA_KDA:
            cfg_k = SimpleNamespace(
                n_embd=D,
                n_head=H,
                n_layer=32,
                kimi_linear_enabled=True,
                kda_to_mla_ratio=3,
                kda_mixer="kda",
                kda_head_dim=K,
                kda_short_conv_kernel_size=4,
                kda_chunk_size=64,
                kda_use_fla=True,
                kda_conv_backend="fla",
                kda_use_causal_conv1d=False,
                kda_fused_conv_l2norm_d128=False,
                kda_require_fused_conv_l2norm_d128=False,
                kda_fuse_gate_beta=True,
                kda_safe_gate=False,
                kda_gate_lower_bound=-5.0,
                kda_fuse_norm_gate=True,
                kda_require_fla=False,
                kda_require_gate_beta_fusion=False,
                kda_require_disable_recompute=False,
                kda_disable_internal_recompute=False,
                kda_precision="fp32" if dtype == torch_mod.float16 else "bf16",
                kda_qkv_precision="fp32" if dtype == torch_mod.float16 else "bf16",
                kda_o_precision="fp32" if dtype == torch_mod.float16 else "bf16",
                kda_gate_proj_precision="fp32" if dtype == torch_mod.float16 else "bf16",
                kda_compute_dtype="fp32" if dtype == torch_mod.float16 else "bf16",
                kda_gate_dtype="fp32",
                kda_state_dtype="fp32",
                kda_norm_dtype="fp32",
                fp8_enabled=False,
                sm120_fp4_enabled=False,
            )
            kda_mod = KimiDeltaAttention(cfg_k, layer_idx=0).to(device="cuda", dtype=dtype)
            install_kda_optimizations(kda_mod, cfg_k, apply_precision=False)
            if hasattr(kda_mod, "A_log"):
                kda_mod.A_log.data = kda_mod.A_log.data.float()
            if hasattr(kda_mod, "dt_bias"):
                kda_mod.dt_bias.data = kda_mod.dt_bias.data.float()
            xk = torch_mod.randn((B, T, D), device="cuda", dtype=dtype, requires_grad=True)
            dyk = torch_mod.randn_like(xk)
            kd = H * K
            kda_fwd_flops = 2.0 * B * T * (D * (3 * kd + 2 * K + H) + 2 * K * kd + kd * D) + 8.0 * B * T * H * K * K

            def _clr_k():
                xk.grad = None
                kda_mod.zero_grad(set_to_none=True)

            with torch_mod.no_grad():
                results["benchmarks"].append(bench("kda.KimiDeltaAttention.fwd", lambda: kda_mod(xk), est_flops=kda_fwd_flops))
            results["benchmarks"].append(bench("kda.KimiDeltaAttention.fwd_bwd", lambda: kda_mod(xk).backward(dyk), est_flops=3.0 * kda_fwd_flops, setup_each=_clr_k))
            del kda_mod, xk, dyk
            _cleanup_cuda(torch_mod)
        else:
            results["kda_note"] = "USE_FLA_KDA=False (fla.ops.kda unavailable); skipped KDA module bench."
    except Exception as exc:
        results["errors"].append(f"kda.module: {exc!r}")

    return results


def run_landmark_suite(
    torch_mod,
    bench,
    *,
    B: int,
    T: int,
    NP: int,
    D_model: int,
    H: int,
    mla_kv_rank: int,
    mla_nope_dim: int,
    mla_rope_dim: int,
    mla_v_dim: int,
    block_size: int,
    block_top_m: int,
    top_k: int,
    route_tile: int,
    dtype,
) -> dict[str, Any]:
    import torch.nn.functional as F

    elem_sz = torch_mod.empty((), dtype=dtype).element_size()
    D_qk = mla_nope_dim + mla_rope_dim
    eff_top_m = min(block_top_m, max(1, NP // block_size))
    eff_top_m = 1 << max(0, eff_top_m.bit_length() - 1)
    hisa_k_ab = min(max(top_k, 1024) if top_k == 0 else top_k, eff_top_m * (block_size - 1))
    attended_tokens = min(eff_top_m * block_size, NP) if top_k == 0 else min(top_k, NP)

    results: dict[str, Any] = {
        "status": "ok",
        "geometry": {
            "B": B, "T": T, "NP": NP, "H": H,
            "mla_kv_rank": mla_kv_rank,
            "mla_qk_dim": mla_nope_dim + mla_rope_dim,
            "mla_v_dim": mla_v_dim,
            "block_size": block_size, "block_top_m": block_top_m,
            "top_k": top_k, "route_tile": route_tile,
        },
        "benchmarks": [],
        "parity": [],
        "ab_comparisons": {},
        "prefix_waste_ratio_pct": round(100.0 * (1.0 - attended_tokens / max(1, NP)), 2),
        "unified_comparison": {},
        "errors": [],
    }

    # (a) Prefix expansion GEMMs (full NP vs K-only vs selected topK theoretical floor)
    pk = pv = prefix_c = prefix_r = kv_b_w = None
    try:
        from speed.landmark.mla_prefix import expand_mla_k_only, expand_mla_prefix

        prefix_c = torch_mod.randn((B, NP, mla_kv_rank), device="cuda", dtype=dtype)
        prefix_r = torch_mod.randn((B, NP, 1, mla_rope_dim), device="cuda", dtype=dtype)
        kv_b_w = torch_mod.randn((H * (mla_nope_dim + mla_v_dim), mla_kv_rank), device="cuda", dtype=dtype)
        sel_idx = torch_mod.randint(0, NP, (min(hisa_k_ab, NP),), device="cuda", dtype=torch_mod.int64)

        flops_full = 2.0 * B * NP * mla_kv_rank * H * (mla_nope_dim + mla_v_dim)
        flops_konly = 2.0 * B * NP * mla_kv_rank * H * mla_nope_dim
        k_sel_len = int(sel_idx.numel())
        flops_sel = 2.0 * B * k_sel_len * mla_kv_rank * H * (mla_nope_dim + mla_v_dim)

        bytes_full = (prefix_c.numel() + prefix_r.numel() + kv_b_w.numel() + 2 * B * H * NP * D_qk) * elem_sz
        bytes_k_only = (prefix_c.numel() + prefix_r.numel() + H * mla_nope_dim * mla_kv_rank + B * H * NP * D_qk) * elem_sz
        bytes_sel = (B * k_sel_len * (mla_kv_rank + mla_rope_dim) + kv_b_w.numel() + 2 * B * H * k_sel_len * D_qk) * elem_sz

        with torch_mod.no_grad():
            results["benchmarks"].append(bench("landmark.expand_mla_prefix.fused_TC_full_NP", lambda: expand_mla_prefix(prefix_c, prefix_r, kv_b_w, n_head=H, qk_nope_head_dim=mla_nope_dim, v_head_dim=mla_v_dim), est_bytes=bytes_full, est_flops=flops_full))
            results["benchmarks"].append(bench("landmark.expand_mla_k_only.fused_TC_full_NP", lambda: expand_mla_k_only(prefix_c, prefix_r, kv_b_w, n_head=H, qk_nope_head_dim=mla_nope_dim, v_head_dim=mla_v_dim), est_bytes=bytes_k_only, est_flops=flops_konly))
            results["benchmarks"].append(bench("landmark.expand_mla_prefix.selected_topK_floor", lambda: expand_mla_prefix(prefix_c.index_select(1, sel_idx), prefix_r.index_select(1, sel_idx), kv_b_w, n_head=H, qk_nope_head_dim=mla_nope_dim, v_head_dim=mla_v_dim), est_bytes=bytes_sel, est_flops=flops_sel))
            pk, pv = expand_mla_prefix(prefix_c, prefix_r, kv_b_w, n_head=H, qk_nope_head_dim=mla_nope_dim, v_head_dim=mla_v_dim)
        del sel_idx
        _cleanup_cuda(torch_mod)
    except Exception as exc:
        results["errors"].append(f"landmark.expand_mla_prefix: {exc!r}")

    # Shared Q/K/V for remote & local attention suites
    q = torch_mod.randn((B, H, T, D_qk), device="cuda", dtype=dtype, requires_grad=True)
    k = torch_mod.randn((B, H, T, D_qk), device="cuda", dtype=dtype, requires_grad=True)
    v = torch_mod.randn((B, H, T, mla_v_dim), device="cuda", dtype=dtype, requires_grad=True)
    if pk is None:
        pk = torch_mod.randn((B, H, NP, D_qk), device="cuda", dtype=dtype)
        pv = torch_mod.randn((B, H, NP, mla_v_dim), device="cuda", dtype=dtype)
    scale = D_qk ** -0.5

    # (b) PRODUCTION A/B: Block-Only _SparseRemoteLogicalLandmarkAttention (top_k=0)
    #     route_tile=16 vs route_tile=64 (verifies 4x gather amplification fix!)
    #     AND Block-Only vs Two-Stage HISA (top_k=1024)
    routes_hisa = selected_hisa = None
    try:
        from speed.landmark.hisa_training import build_hisa_routes, hisa_remote_attention
        from speed.mla.sparse_landmark import (
            _SparseRemoteLogicalLandmarkAttention,
            _build_causal_tile_remote_routes_cuda,
        )

        do_ab = torch_mod.randn((B, H, T, mla_v_dim), device="cuda", dtype=dtype)

        def _clr_qkv():
            q.grad = None
            k.grad = None
            v.grad = None

        # Analytic FLOPs for local + remote sparse attention (fwd+bwd ~ 3x fwd)
        flops_loc_rem_fb = 3.0 * (2.0 * B * H * T * T * D_qk + 4.0 * B * H * T * (eff_top_m * block_size) * D_qk)

        if prefix_c is not None and prefix_r is not None and kv_b_w is not None:
            rt_timings: dict[int, dict[str, Any]] = {}
            for rt in (16, 64):
                if T % rt != 0:
                    continue
                route_ids = _build_causal_tile_remote_routes_cuda(
                    q.detach(), prefix_c, prefix_r, kv_b_w,
                    n_head=H, qk_nope_head_dim=mla_nope_dim, v_head_dim=mla_v_dim,
                    block_size=block_size, top_m=eff_top_m, route_tile=rt, query_chunk=2048,
                )

                def _run_block_only_route(r=rt):
                    return _build_causal_tile_remote_routes_cuda(
                        q.detach(), prefix_c, prefix_r, kv_b_w,
                        n_head=H, qk_nope_head_dim=mla_nope_dim, v_head_dim=mla_v_dim,
                        block_size=block_size, top_m=eff_top_m, route_tile=r, query_chunk=2048,
                    )

                def _run_block_only_fb(r_ids=route_ids, r=rt):
                    out = _SparseRemoteLogicalLandmarkAttention.apply(
                        q, k, v, prefix_c, prefix_r, kv_b_w, r_ids,
                        H, mla_nope_dim, mla_v_dim, block_size, r, scale, False,
                    )
                    out.backward(do_ab)

                b_route = bench(f"landmark.block_only.route_cuda.tile{rt}", _run_block_only_route)
                b_fb = bench(f"landmark.block_only.sparse_remote_attn.tile{rt}_fb", _run_block_only_fb, est_flops=flops_loc_rem_fb, setup_each=_clr_qkv)
                results["benchmarks"].extend([b_route, b_fb])
                rt_timings[rt] = {"route": b_route, "attn_fb": b_fb}
                del route_ids

            if 16 in rt_timings and 64 in rt_timings:
                results["ab_comparisons"]["route_tile_64_vs_16_attn_speedup_x"] = round(
                    rt_timings[16]["attn_fb"]["median_ms"] / max(1e-6, rt_timings[64]["attn_fb"]["median_ms"]), 3
                )
                results["ab_comparisons"]["route_tile_64_vs_16_router_speedup_x"] = round(
                    rt_timings[16]["route"]["median_ms"] / max(1e-6, rt_timings[64]["route"]["median_ms"]), 3
                )

        # HISA two-stage route + remote attention (for A/B against block-only!)
        routes_hisa, selected_hisa = build_hisa_routes(
            q, pk,
            block_size=block_size, block_top_m=eff_top_m, token_top_k=hisa_k_ab,
            route_tile=route_tile, query_chunk=2048,
        )
        b_hisa_route = bench(
            f"landmark.hisa.build_routes_expanded_K.tile{route_tile}_k{hisa_k_ab}",
            lambda: build_hisa_routes(q, pk, block_size=block_size, block_top_m=eff_top_m, token_top_k=hisa_k_ab, route_tile=route_tile, query_chunk=2048),
            est_bytes=(pk.numel() + q[:, :, ::route_tile, :].numel()) * elem_sz,
        )
        results["benchmarks"].append(b_hisa_route)

        if prefix_c is not None and prefix_r is not None and kv_b_w is not None:
            b_hisa_lat = bench(
                f"landmark.hisa.build_routes_latent_pool.tile{route_tile}_k{hisa_k_ab}",
                lambda: build_hisa_routes(
                    q, pk, block_size=block_size, block_top_m=eff_top_m, token_top_k=hisa_k_ab,
                    route_tile=route_tile, query_chunk=2048,
                    prefix_compressed_kv=prefix_c, prefix_k_rope=prefix_r, kv_b_weight=kv_b_w,
                    qk_nope_head_dim=mla_nope_dim, v_head_dim=mla_v_dim,
                ),
                est_bytes=(prefix_c.numel() + prefix_r.numel() + q[:, :, ::route_tile, :].numel()) * elem_sz,
            )
            results["benchmarks"].append(b_hisa_lat)

        b_hisa_fwd = bench(
            f"landmark.hisa_remote_attention.tile{route_tile}_k{hisa_k_ab}_fwd",
            lambda: hisa_remote_attention(q, k, v, pk, pv, routes_hisa, selected_hisa, route_tile=route_tile, block_size=block_size, scale=scale),
            est_flops=flops_loc_rem_fb / 3.0,
        )
        b_hisa_fb = bench(
            f"landmark.hisa_remote_attention.tile{route_tile}_k{hisa_k_ab}_fb",
            lambda: hisa_remote_attention(q, k, v, pk, pv, routes_hisa, selected_hisa, route_tile=route_tile, block_size=block_size, scale=scale).backward(do_ab),
            est_flops=flops_loc_rem_fb,
            setup_each=_clr_qkv,
        )
        results["benchmarks"].extend([b_hisa_fwd, b_hisa_fb])

        # Record Block-Only vs HISA A/B ratio if both ran at matching route_tile
        if prefix_c is not None and route_tile in (16, 64) and "route_tile_64_vs_16_attn_speedup_x" in results["ab_comparisons"]:
            bo_ms = next((b["median_ms"] for b in results["benchmarks"] if b["name"] == f"landmark.block_only.sparse_remote_attn.tile{route_tile}_fb"), None)
            if bo_ms:
                results["ab_comparisons"]["block_only_vs_hisa_fb_speedup_x"] = round(b_hisa_fb["median_ms"] / max(1e-6, bo_ms), 3)

        del do_ab
        _cleanup_cuda(torch_mod)
    except Exception as exc:
        results["errors"].append(f"landmark.remote_ab: {exc!r}")

    # (c) De-fused vs legacy HISA candidate scoring + isolated remote kernels
    try:
        import triton
        from speed.landmark.hisa_training import _hisa_dq_kernel, _hisa_merge_fwd_kernel
        from speed.landmark.triton_hisa import (
            _candidate_block_score_tiled_kernel,
            _candidate_scores_topk_pack_kernel,
            _fused_candidate_topk_packed,
        )

        if routes_hisa is not None and selected_hisa is not None:
            bh = B * H
            nq_ab = min(T // route_tile, 256)
            qv_ab = q[:, :, ::route_tile, :].detach()[:, :, :nq_ab, :].contiguous().view(bh, nq_ab, D_qk)
            kv_ab = pk.detach().contiguous().view(bh, NP, D_qk)
            ids_ab = routes_hisa[:, :, :nq_ab, :].contiguous().view(bh, nq_ab, eff_top_m).to(torch_mod.int64)
            mask_ab = torch_mod.empty((bh, nq_ab, eff_top_m * block_size // 8), device="cuda", dtype=torch_mod.uint8)
            cs_ab = torch_mod.empty((bh, nq_ab, eff_top_m * block_size), device="cuda", dtype=torch_mod.float32)
            bpc = min(4, eff_top_m)

            def _cand_defused():
                _candidate_block_score_tiled_kernel[(bh * nq_ab, triton.cdiv(eff_top_m, bpc))](
                    qv_ab, kv_ab, ids_ab, cs_ab,
                    qv_ab.stride(0), qv_ab.stride(1), kv_ab.stride(0), kv_ab.stride(1),
                    ids_ab.stride(0), ids_ab.stride(1), cs_ab.stride(0), cs_ab.stride(1),
                    NQ=nq_ab, M=eff_top_m, BLK=block_size, D=D_qk,
                    BLOCKS_PER_CTA=bpc, SCALE=scale, num_warps=2,
                )
                _candidate_scores_topk_pack_kernel[(bh * nq_ab,)](
                    cs_ab, mask_ab,
                    cs_ab.stride(0), cs_ab.stride(1), mask_ab.stride(0), mask_ab.stride(1),
                    NQ=nq_ab, TOPK=hisa_k_ab, M=eff_top_m, BLK=block_size,
                    BISECT=25, num_warps=4,
                )

            def _cand_legacy():
                _fused_candidate_topk_packed[(bh * nq_ab,)](
                    qv_ab, kv_ab, ids_ab, mask_ab,
                    qv_ab.stride(0), qv_ab.stride(1), kv_ab.stride(0), kv_ab.stride(1),
                    ids_ab.stride(0), ids_ab.stride(1), mask_ab.stride(0), mask_ab.stride(1),
                    NQ=nq_ab, TOPK=hisa_k_ab, M=eff_top_m, BLK=block_size, D=D_qk,
                    SCALE=scale, BISECT=28, num_warps=4,
                )

            results["benchmarks"].append(bench("landmark.hisa.cand_score_topk.defused_2stage", _cand_defused))
            results["benchmarks"].append(bench("landmark.hisa.cand_score_topk.legacy_fused", _cand_legacy))

            # Isolated remote merge & dQ kernels
            out_tmp = torch_mod.zeros_like(q)
            l_tmp = torch_mod.ones((B * H, T), device="cuda", dtype=torch_mod.float32)
            m_tmp = torch_mod.zeros((B * H, T), device="cuda", dtype=torch_mod.float32)
            delta_tmp = torch_mod.zeros((B * H, T), device="cuda", dtype=torch_mod.float32)
            dq_tmp = torch_mod.zeros_like(q)
            do_tmp = torch_mod.randn_like(q)
            topm = int(routes_hisa.size(-1))
            grid_rem = (T // route_tile, B * H)
            nw = 4
            rem_flops = 4.0 * B * H * T * (topm * block_size) * D_qk

            results["benchmarks"].append(bench(
                "landmark.hisa._hisa_merge_fwd_kernel_only",
                lambda: _hisa_merge_fwd_kernel[grid_rem](
                    q, pk, pv, routes_hisa, selected_hisa, out_tmp, l_tmp, m_tmp,
                    NQ=T, NP=NP, D=D_qk, BLK=block_size, ROUTE_TILE=route_tile, TOPM=topm, SCALE=scale,
                    num_warps=nw, num_stages=3 if route_tile == 16 else 1,
                ),
                est_flops=rem_flops,
            ))
            results["benchmarks"].append(bench(
                "landmark.hisa._hisa_dq_kernel_only",
                lambda: _hisa_dq_kernel[grid_rem](
                    q, pk, pv, routes_hisa, selected_hisa, delta_tmp, do_tmp, l_tmp, m_tmp, dq_tmp,
                    NQ=T, NP=NP, D=D_qk, BLK=block_size, ROUTE_TILE=route_tile, TOPM=topm, SCALE=scale,
                    num_warps=nw, num_stages=2 if route_tile == 16 else 1,
                ),
                est_flops=2.0 * rem_flops,
            ))
            del qv_ab, kv_ab, ids_ab, mask_ab, cs_ab, out_tmp, l_tmp, m_tmp, delta_tmp, dq_tmp, do_tmp
        _cleanup_cuda(torch_mod)
    except Exception as exc:
        results["errors"].append(f"landmark.hisa_kernels: {exc!r}")

    # Free compressed prefix tensors now that block-only & router are done
    del prefix_c, prefix_r, kv_b_w
    prefix_c = prefix_r = kv_b_w = None

    # (d) Exact local forward + split_backward (delta / dQ / dKdV)
    try:
        from speed.landmark import triton_exact as exact
        from speed.landmark.triton_exact import triton_landmark_attention
        from speed.landmark.triton_split import (
            _delta_kernel,
            _dkdv_kernel,
            _dq_kernel,
            _split_launch_configs,
            split_backward,
            split_launch_plan,
        )

        do = torch_mod.randn_like(q)
        out_loc = torch_mod.empty_like(q)
        l_loc = torch_mod.empty((B * H, T), device="cuda", dtype=torch_mod.float32)
        m_loc = torch_mod.empty_like(l_loc)
        loc_fwd_flops = 2.0 * B * H * T * T * D_qk

        def _clr2():
            q.grad = None
            k.grad = None
            v.grad = None

        def _exact_fwd():
            exact._fwd_kernel[(T // block_size, B * H, 1)](
                q, k, v, float(scale), out_loc,
                *q.stride(), *k.stride(), *v.stride(), *out_loc.stride(),
                l_loc, m_loc, B, H, T, T,
                BLOCK=block_size, BLOCK_DMODEL=D_qk, N_PREFIX_Q=0,
                num_warps=4, num_stages=2,
            )

        results["benchmarks"].append(bench("landmark.split_local.fwd_only", _exact_fwd, est_flops=loc_fwd_flops))
        _exact_fwd()
        results["benchmarks"].append(bench("landmark.split_local.split_backward_total", lambda: split_backward(q, k, v, out_loc, do, l_loc, m_loc, block_size=block_size, scale=scale, return_delta=True), est_flops=2.5 * loc_fwd_flops))

        plan = split_launch_plan(B, H, T, T, block_size, D_qk)
        dq_cfg, dkdv_cfg = _split_launch_configs(q, k, v, out_loc, do, block_size)
        dq_b = torch_mod.empty_like(q)
        dk_b = torch_mod.empty_like(k)
        dv_b = torch_mod.empty_like(v)
        delta_b = torch_mod.empty_like(l_loc)
        meta = dict(NQ=T, NK=T, D=D_qk, PREFIX=0, BLK=block_size, SCALE=scale)

        results["benchmarks"].append(bench("landmark.split_local.bwd_delta_only", lambda: _delta_kernel[plan["dq_grid"]](out_loc, do, delta_b, T, D_qk, 32, num_warps=4, num_stages=1), est_bytes=2 * B * H * T * D_qk * elem_sz))
        results["benchmarks"].append(bench("landmark.split_local.bwd_dq_only", lambda: _dq_kernel[(T // dq_cfg[0], B * H)](q, k, v, do, l_loc, m_loc, delta_b, dq_b, QT=dq_cfg[0], num_warps=dq_cfg[1], num_stages=dq_cfg[2], **meta), est_flops=1.0 * loc_fwd_flops))
        results["benchmarks"].append(bench("landmark.split_local.bwd_dkdv_only", lambda: _dkdv_kernel[plan["dkdv_grid"]](q, k, v, do, l_loc, m_loc, delta_b, dk_b, dv_b, QT=dkdv_cfg[0], HAS_PREFIX=False, num_warps=dkdv_cfg[1], num_stages=dkdv_cfg[2], **meta), est_flops=1.5 * loc_fwd_flops))
        results["benchmarks"].append(bench("landmark.triton_landmark_attention.fwd_bwd", lambda: triton_landmark_attention(q, k, v, block_size=block_size, scale=scale, backward_impl="split").backward(do), est_flops=3.5 * loc_fwd_flops, setup_each=_clr2))
        del do, out_loc, l_loc, m_loc, dq_b, dk_b, dv_b, delta_b
        _cleanup_cuda(torch_mod)
    except Exception as exc:
        results["errors"].append(f"landmark.split_local: {exc!r}")

    # (e) LANDMARK_MLA_UNIFIED=0 vs 1 (+ parity)
    try:
        from speed.landmark.mla_unified.operator import mla as unified_mla
        from speed.landmark.triton_exact import triton_landmark_attention

        if dtype != torch_mod.bfloat16:
            results["unified_comparison"] = {"status": "skipped", "reason": f"mla_unified requires BF16 (active dtype={dtype})."}
        else:
            r = mla_kv_rank
            x_u = torch_mod.randn((B, T, D_model), device="cuda", dtype=dtype, requires_grad=True)
            wa = torch_mod.randn((2 * r + mla_rope_dim + H, D_model), device="cuda", dtype=dtype, requires_grad=True)
            wq = torch_mod.randn((H * D_qk, r), device="cuda", dtype=dtype, requires_grad=True)
            wkv = torch_mod.randn((H * (mla_nope_dim + mla_v_dim), r), device="cuda", dtype=dtype, requires_grad=True)
            wo = torch_mod.randn((D_model, H * mla_v_dim), device="cuda", dtype=dtype, requires_grad=True)
            nq = torch_mod.ones((r,), device="cuda", dtype=dtype, requires_grad=True)
            nkv = torch_mod.ones((r,), device="cuda", dtype=dtype, requires_grad=True)
            dy_u = torch_mod.randn((B, T, D_model), device="cuda", dtype=dtype)

            def _clear_u():
                for t in (x_u, wa, wq, wkv, wo, nq, nkv):
                    t.grad = None

            def _rms(t, w, eps=1e-5):
                tf = t.float()
                return (tf * torch_mod.rsqrt(tf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(t.dtype) * w

            def _eager_mla_fwd():
                a = F.linear(x_u, wa)
                qc, kvc, kr, gs = a.split([r, r, mla_rope_dim, H], dim=-1)
                qn = _rms(qc, nq)
                kn = _rms(kvc, nkv)
                qq = F.linear(qn, wq).view(B, T, H, D_qk).transpose(1, 2).contiguous()
                kvp = F.linear(kn, wkv).view(B, T, H, mla_nope_dim + mla_v_dim)
                knope, vv = kvp.split([mla_nope_dim, mla_v_dim], dim=-1)
                kk = torch_mod.cat([knope, kr.unsqueeze(2).expand(B, T, H, mla_rope_dim)], dim=-1).transpose(1, 2).contiguous()
                vv = vv.transpose(1, 2).contiguous()
                o = triton_landmark_attention(qq, kk, vv, block_size=block_size, scale=D_qk ** -0.5, backward_impl="split")
                o = o.transpose(1, 2) * torch_mod.sigmoid(gs).unsqueeze(-1)
                return F.linear(o.reshape(B, T, H * mla_v_dim), wo)

            r_eager = bench("landmark.mla_unified_0_local.fwd_bwd", lambda: _eager_mla_fwd().backward(dy_u), setup_each=_clear_u)
            results["benchmarks"].append(r_eager)
            u_comp: dict[str, Any] = {"local_unified_0": r_eager}
            try:
                # Parity check local unified vs eager
                _clear_u()
                y_ref = _eager_mla_fwd()
                y_ref.backward(dy_u)
                dx_ref = x_u.grad.detach().clone()
                _clear_u()
                y_uni = unified_mla(x_u, wa, wq, wkv, wo, nq, nkv, heads=H, remote=None, eps=1e-5, splits=1)
                y_uni.backward(dy_u)
                dx_uni = x_u.grad.detach().clone()
                results["parity"].append(check_parity(torch_mod, y_ref, y_uni, label="landmark.mla_unified.local.fwd"))
                results["parity"].append(check_parity(torch_mod, dx_ref, dx_uni, label="landmark.mla_unified.local.dx"))
                del y_ref, y_uni, dx_ref, dx_uni

                r_uni = bench("landmark.mla_unified_1_local.fwd_bwd", lambda: unified_mla(x_u, wa, wq, wkv, wo, nq, nkv, heads=H, remote=None, eps=1e-5, splits=1).backward(dy_u), setup_each=_clear_u)
                results["benchmarks"].append(r_uni)
                u_comp["local_unified_1"] = r_uni
                u_comp["local_speedup_x"] = round(r_eager["median_ms"] / max(1e-6, r_uni["median_ms"]), 3)
            except Exception as exc:
                u_comp["local_unified_1_error"] = repr(exc)

            if pk is not None and routes_hisa is not None and selected_hisa is not None:
                try:
                    r_uni_rem = bench(
                        "landmark.mla_unified_1_remote.fwd_bwd",
                        lambda: unified_mla(x_u, wa, wq, wkv, wo, nq, nkv, heads=H, remote=(pk, pv, routes_hisa, selected_hisa, route_tile), eps=1e-5, splits=1).backward(dy_u),
                        setup_each=_clear_u,
                    )
                    results["benchmarks"].append(r_uni_rem)
                    u_comp["remote_unified_1"] = r_uni_rem
                except Exception as exc:
                    u_comp["remote_unified_1_error"] = repr(exc)

            results["unified_comparison"] = u_comp
            del x_u, wa, wq, wkv, wo, nq, nkv, dy_u
            _cleanup_cuda(torch_mod)
    except Exception as exc:
        results["errors"].append(f"landmark.mla_unified: {exc!r}")

    del q, k, v, pk, pv, routes_hisa, selected_hisa
    _cleanup_cuda(torch_mod)
    return results


def run_loss_mtp_suite(
    torch_mod,
    bench,
    env_diag: dict[str, Any],
    *,
    B: int,
    T: int,
    D: int,
    vocab_size: int,
    dtype,
) -> dict[str, Any]:
    """Benchmark 65536-vocab CutCE vs Liger vs Chunked CE, and Fused Main+MTP CutCE vs Separate."""
    import torch.nn as nn

    results: dict[str, Any] = {"status": "ok", "benchmarks": [], "parity": [], "speedups": {}, "errors": []}
    elem_sz = torch_mod.empty((), dtype=dtype).element_size()
    use_cutce = bool(env_diag.get("backends", {}).get("cut_cross_entropy", {}).get("available"))
    use_liger = bool(env_diag.get("backends", {}).get("liger_kernel", {}).get("available"))

    try:
        from speed.loss.linear_ce import (
            compute_lm_loss_eager,
            compute_main_mtp_cutce_eager,
            reset_loss_backend_state,
            safe_chunked_linear_cross_entropy,
        )

        # Build lightweight mock model exposing .lm_head & .config
        lm_head = nn.Linear(D, vocab_size, bias=False, device="cuda", dtype=dtype)
        mock_model = SimpleNamespace(
            lm_head=lm_head,
            config=SimpleNamespace(lm_head_chunk_size=512, loss_sanity_max=50.0),
        )
        # Keep token count bounded on small VRAM when benchmarking chunked fallback
        N = B * T
        h_main = torch_mod.randn((B, T, D), device="cuda", dtype=dtype, requires_grad=True)
        y_main = torch_mod.randint(0, vocab_size, (B, T), device="cuda", dtype=torch_mod.long)
        h_mtp = torch_mod.randn((B, max(1, T - 1), D), device="cuda", dtype=dtype, requires_grad=True)
        y_mtp = torch_mod.randint(0, vocab_size, (B, max(1, T - 1)), device="cuda", dtype=torch_mod.long)

        flops_ce_fb = 6.0 * N * D * vocab_size
        bytes_ce_fb = (2 * N * D + 2 * D * vocab_size) * elem_sz

        def _clr():
            h_main.grad = None
            h_mtp.grad = None
            lm_head.zero_grad(set_to_none=True)

        # Reference chunked CE
        _clr()
        ref_loss = safe_chunked_linear_cross_entropy(lm_head, h_main, y_main, chunk_size=512, ignore_index=-1)
        ref_loss.backward()
        ref_dh = h_main.grad.detach().clone()
        ref_dw = lm_head.weight.grad.detach().clone()
        ref_val = ref_loss.detach().clone()

        r_chunk = bench("loss.chunked_ce.V65536_fb", lambda: safe_chunked_linear_cross_entropy(lm_head, h_main, y_main, chunk_size=512, ignore_index=-1).backward(), est_flops=flops_ce_fb, est_bytes=bytes_ce_fb, setup_each=_clr)
        results["benchmarks"].append(r_chunk)

        # Zero-atomic in-place Fused Chunked Linear CE (cuBLAS + Triton)
        reset_loss_backend_state()
        _clr()
        fc_loss = compute_lm_loss_eager(mock_model, h_main, y_main, loss_backend="fused_chunked", ignore_index=-1)
        fc_loss.backward()
        results["parity"].append(check_parity(torch_mod, ref_val, fc_loss.detach(), label="loss.fused_chunked_vs_chunked.loss", max_rel_l2=0.01))
        results["parity"].append(check_parity(torch_mod, ref_dh, h_main.grad, label="loss.fused_chunked_vs_chunked.dh"))
        results["parity"].append(check_parity(torch_mod, ref_dw, lm_head.weight.grad, label="loss.fused_chunked_vs_chunked.dw"))

        r_fc = bench("loss.fused_chunked_ce.V65536_fb", lambda: compute_lm_loss_eager(mock_model, h_main, y_main, loss_backend="fused_chunked", ignore_index=-1).backward(), est_flops=flops_ce_fb, est_bytes=bytes_ce_fb, setup_each=_clr)
        results["benchmarks"].append(r_fc)
        results["speedups"]["fused_chunked_vs_chunked_x"] = round(r_chunk["median_ms"] / max(1e-6, r_fc["median_ms"]), 3)

        def _fc_main_mtp():
            l1, l2 = compute_main_mtp_cutce_eager(mock_model, h_main, y_main, h_mtp, y_mtp, loss_backend="fused_chunked", ignore_index=-1)
            (l1 + 0.1 * l2).backward()

        r_fc_mtp = bench("loss.main_plus_mtp.fused_chunked_fb", _fc_main_mtp, est_flops=2.0 * flops_ce_fb, setup_each=_clr)
        results["benchmarks"].append(r_fc_mtp)

        cc_major = torch_mod.cuda.get_device_capability()[0] if torch_mod.cuda.is_available() else 0
        if use_cutce and cc_major < 8:
            results["notes"] = results.get("notes", []) + [
                f"CutCE skipped on CC {torch_mod.cuda.get_device_capability()} (< 8.0 Ampere): "
                "CutCE requires Ampere+ and its atomic_cas spin-lock deadlocks Turing sm_75."
            ]
        elif use_cutce:
            reset_loss_backend_state()
            _clr()
            cut_loss = compute_lm_loss_eager(mock_model, h_main, y_main, loss_backend="cut", ignore_index=-1)
            cut_loss.backward()
            results["parity"].append(check_parity(torch_mod, ref_val, cut_loss.detach(), label="loss.cutce_vs_chunked.loss", max_rel_l2=0.02))
            results["parity"].append(check_parity(torch_mod, ref_dh, h_main.grad, label="loss.cutce_vs_chunked.dh"))
            results["parity"].append(check_parity(torch_mod, ref_dw, lm_head.weight.grad, label="loss.cutce_vs_chunked.dw"))

            r_cut = bench("loss.cutce.V65536_fb", lambda: compute_lm_loss_eager(mock_model, h_main, y_main, loss_backend="cut", ignore_index=-1).backward(), est_flops=flops_ce_fb, est_bytes=bytes_ce_fb, setup_each=_clr)
            results["benchmarks"].append(r_cut)
            results["speedups"]["cutce_vs_chunked_x"] = round(r_chunk["median_ms"] / max(1e-6, r_cut["median_ms"]), 3)
            results["speedups"]["fused_chunked_vs_cutce_x"] = round(r_cut["median_ms"] / max(1e-6, r_fc["median_ms"]), 3)

            # Main + MTP fused CutCE vs 2x separate CutCE
            def _sep_main_mtp():
                l1 = compute_lm_loss_eager(mock_model, h_main, y_main, loss_backend="cut", ignore_index=-1)
                l2 = compute_lm_loss_eager(mock_model, h_mtp, y_mtp, loss_backend="cut", ignore_index=-1)
                (l1 + 0.1 * l2).backward()

            def _fused_main_mtp():
                l1, l2 = compute_main_mtp_cutce_eager(mock_model, h_main, y_main, h_mtp, y_mtp, loss_backend="cut", ignore_index=-1)
                (l1 + 0.1 * l2).backward()

            _clr()
            _sep_main_mtp()
            dh_sep = (h_main.grad.detach().clone(), h_mtp.grad.detach().clone())
            _clr()
            _fused_main_mtp()
            dh_fus = (h_main.grad.detach().clone(), h_mtp.grad.detach().clone())
            results["parity"].append(check_parity(torch_mod, dh_sep, dh_fus, label="loss.main_mtp_fused_vs_sep.dh"))
            del dh_sep, dh_fus

            r_sep = bench("loss.main_plus_mtp.cutce_separate_fb", _sep_main_mtp, est_flops=2.0 * flops_ce_fb, setup_each=_clr)
            r_fus = bench("loss.main_plus_mtp.cutce_fused_fb", _fused_main_mtp, est_flops=2.0 * flops_ce_fb, setup_each=_clr)
            results["benchmarks"].extend([r_sep, r_fus])
            results["speedups"]["fused_main_mtp_vs_sep_x"] = round(r_sep["median_ms"] / max(1e-6, r_fus["median_ms"]), 3)

        if use_liger:
            try:
                from speed.loss.backends import build_liger_flce_loss

                reset_loss_backend_state()
                liger_fn = build_liger_flce_loss(ignore_index=-1)
                r_lig = bench("loss.liger_flce.V65536_fb", lambda: compute_lm_loss_eager(mock_model, h_main, y_main, loss_backend="liger", liger_flce_loss=liger_fn, ignore_index=-1).backward(), est_flops=flops_ce_fb, est_bytes=bytes_ce_fb, setup_each=_clr)
                results["benchmarks"].append(r_lig)
                results["speedups"]["liger_vs_chunked_x"] = round(r_chunk["median_ms"] / max(1e-6, r_lig["median_ms"]), 3)
            except Exception as exc:
                results["errors"].append(f"loss.liger: {exc!r}")

        del lm_head, mock_model, h_main, y_main, h_mtp, y_mtp, ref_loss, ref_dh, ref_dw, ref_val
        _cleanup_cuda(torch_mod)
    except Exception as exc:
        results["errors"].append(f"loss_mtp: {exc!r}")

    return results


def run_optimizer_suite(
    torch_mod,
    bench,
    gpu: GpuSpec,
    *,
    D: int,
    dtype,
) -> dict[str, Any]:
    """Benchmark Muon single vs batched NS5 (group=1 vs 4) + pinned PCIe overlap pipeline."""
    from speed.optim.muon_offload import R22_MUON_GROUP_MAX_MIN_DIM, muon_group_size_for_shape

    results: dict[str, Any] = {
        "status": "ok",
        "muon_ns_dtype": os.environ.get("MUON_NS_DTYPE", "unset"),
        "muon_compile": os.environ.get("MUON_COMPILE", "0"),
        "group_max_min_dim": int(R22_MUON_GROUP_MAX_MIN_DIM),
        "benchmarks": [],
        "parity": [],
        "speedups": {},
        "policy_groups": {},
        "errors": [],
    }

    try:
        from speed.optim.newton_schulz import (
            batched_zeropower_via_newtonschulz5,
            zeropower_via_newtonschulz5,
        )

        # Real production matrix shapes across MLA, GDN-2, and MLP
        shapes = [
            ("skinny_256x1280_mla_kv_a", (256, D), 4),
            ("skinny_548x1280_mla_qkv_a", (548, D), 4),
            ("square_1280x1280_o_proj", (D, D), 4),
            ("wide_5120x1280_mlp_fc", (4 * D, D), 4),
        ]
        for sname, (M, N), G in shapes:
            mats = [torch_mod.randn((M, N), device="cuda", dtype=dtype) for _ in range(G)]
            batched = torch_mod.stack(mats, dim=0).contiguous()
            # Quintic NS5 FLOPs per matrix (with m = min(M,N), n = max(M,N)):
            # 5 steps * (X@X^T: 2*m^2*n + A@A: 2*m^3 + B@X: 2*m^2*n)
            m_s, n_s = min(M, N), max(M, N)
            flops_group = float(G) * 5.0 * (4.0 * m_s * m_s * n_s + 2.0 * (m_s ** 3))
            bytes_group = G * 2 * M * N * torch_mod.empty((), dtype=dtype).element_size()

            with torch_mod.no_grad():
                ref_list = [zeropower_via_newtonschulz5(t, steps=5, out_dtype=dtype) for t in mats]
                tst_batch = batched_zeropower_via_newtonschulz5(batched, steps=5, out_dtype=dtype)
                results["parity"].append(check_parity(torch_mod, torch_mod.stack(ref_list, dim=0), tst_batch, label=f"muon.ns5.{sname}.g4_vs_g1", max_rel_l2=0.05))
                del ref_list, tst_batch

                r_g1 = bench(f"muon.ns5.{sname}.group1_x{G}", lambda ms=mats: [zeropower_via_newtonschulz5(t, steps=5, out_dtype=dtype) for t in ms], est_flops=flops_group, est_bytes=bytes_group)
                r_g4 = bench(f"muon.ns5.{sname}.group{G}_batched", lambda b=batched: batched_zeropower_via_newtonschulz5(b, steps=5, out_dtype=dtype), est_flops=flops_group, est_bytes=bytes_group)
                results["benchmarks"].extend([r_g1, r_g4])
                results["speedups"][f"ns5_{sname}_g4_vs_g1_x"] = round(r_g1["median_ms"] / max(1e-6, r_g4["median_ms"]), 3)
                results["policy_groups"][sname] = muon_group_size_for_shape((M, N), group_size=G)
            del mats, batched

        # Pinned-Host Muon offload overlap simulation: sequential vs 3-stream (H2D/NS5/D2H)
        # Uses dedicated h2d_stream + d2h_stream + 3 ring slots so H2D(i+1), NS5(i), and
        # D2H(i-1) genuinely overlap without serializing on a shared copy_stream.
        n_groups = 4
        G_off = 4
        M_off, N_off = 4 * D, D  # 5120x1280 MLP matrices (biggest PCIe mover)
        n_slots = 3
        elem_sz = torch_mod.empty((), dtype=dtype).element_size()
        host_bufs = [torch_mod.randn((G_off, M_off, N_off), dtype=dtype, pin_memory=True) for _ in range(n_groups)]
        dev_slots = [torch_mod.empty((G_off, M_off, N_off), device="cuda", dtype=dtype) for _ in range(n_slots)]
        h2d_stream = torch_mod.cuda.Stream()
        d2h_stream = torch_mod.cuda.Stream()
        comp_stream = torch_mod.cuda.current_stream()
        total_pcie_bytes = n_groups * 2 * G_off * M_off * N_off * elem_sz
        total_ns_flops = float(n_groups * G_off) * 5.0 * (4.0 * (D ** 2) * (4 * D) + 2.0 * (D ** 3))
        use_single_ns5 = muon_group_size_for_shape((M_off, N_off), group_size=G_off) == 1

        def _run_ns5_slot(slot_tensor):
            if use_single_ns5:
                for gi in range(G_off):
                    slot_tensor[gi].copy_(zeropower_via_newtonschulz5(slot_tensor[gi], steps=5, out_dtype=dtype))
            else:
                slot_tensor.copy_(batched_zeropower_via_newtonschulz5(slot_tensor, steps=5, out_dtype=dtype))

        def _offload_seq():
            with torch_mod.no_grad():
                for i in range(n_groups):
                    dev_slots[0].copy_(host_bufs[i], non_blocking=True)
                    _run_ns5_slot(dev_slots[0])
                    host_bufs[i].copy_(dev_slots[0], non_blocking=True)

        def _offload_pipelined():
            with torch_mod.no_grad():
                h2d_done = [torch_mod.cuda.Event() for _ in range(n_groups)]
                comp_done = [torch_mod.cuda.Event() for _ in range(n_groups)]
                d2h_done = [torch_mod.cuda.Event() for _ in range(n_groups)]
                with torch_mod.cuda.stream(h2d_stream):
                    dev_slots[0].copy_(host_bufs[0], non_blocking=True)
                    h2d_done[0].record(h2d_stream)
                for i in range(n_groups):
                    if i + 1 < n_groups:
                        nxt = i + 1
                        with torch_mod.cuda.stream(h2d_stream):
                            if nxt >= n_slots:
                                h2d_stream.wait_event(d2h_done[nxt - n_slots])
                            dev_slots[nxt % n_slots].copy_(host_bufs[nxt], non_blocking=True)
                            h2d_done[nxt].record(h2d_stream)
                    slot = dev_slots[i % n_slots]
                    comp_stream.wait_event(h2d_done[i])
                    _run_ns5_slot(slot)
                    comp_done[i].record(comp_stream)
                    with torch_mod.cuda.stream(d2h_stream):
                        d2h_stream.wait_event(comp_done[i])
                        host_bufs[i].copy_(slot, non_blocking=True)
                        d2h_done[i].record(d2h_stream)
                comp_stream.wait_stream(h2d_stream)
                comp_stream.wait_stream(d2h_stream)

        r_seq = bench("muon.pcie_offload.4x(4x5120x1280).sequential", _offload_seq, est_bytes=total_pcie_bytes, est_flops=total_ns_flops)
        r_pipe = bench("muon.pcie_offload.4x(4x5120x1280).dual_stream_overlap", _offload_pipelined, est_bytes=total_pcie_bytes, est_flops=total_ns_flops)
        results["benchmarks"].extend([r_seq, r_pipe])
        results["speedups"]["pcie_dual_stream_overlap_x"] = round(r_seq["median_ms"] / max(1e-6, r_pipe["median_ms"]), 3)
        del host_bufs, dev_slots
        _cleanup_cuda(torch_mod)
    except Exception as exc:
        results["errors"].append(f"optimizer_suite: {exc!r}")

    return results


def run_te_fp8_suite(
    torch_mod,
    bench,
    *,
    gpu: GpuSpec,
    B: int,
    T: int,
    D_model: int,
    dtype,
) -> dict[str, Any]:
    import torch.nn as nn

    results: dict[str, Any] = {"status": "ok", "recipe": None, "benchmarks": [], "parity": [], "speedups": {}, "errors": []}
    try:
        import transformer_engine.pytorch as te  # type: ignore
        from transformer_engine.common import recipe as te_recipe  # type: ignore
    except Exception as exc:
        results["status"] = "skipped"
        results["reason"] = f"transformer_engine unavailable: {exc!r}"
        return results

    cc = (gpu.cc_major, gpu.cc_minor)
    if cc < (8, 9):
        results["status"] = "skipped"
        results["reason"] = f"FP8 Tensor Cores require CC >= 8.9 (Ada/Hopper/Blackwell); active GPU is CC {cc[0]}.{cc[1]}"
        return results

    if hasattr(te_recipe, "Float8CurrentScaling"):
        fp8_recipe = te_recipe.Float8CurrentScaling()
        results["recipe"] = "Float8CurrentScaling"
    elif hasattr(te_recipe, "DelayedScaling"):
        fp8_recipe = te_recipe.DelayedScaling()
        results["recipe"] = "DelayedScaling"
    else:
        results["status"] = "skipped"
        results["reason"] = "No supported TE FP8 recipe found"
        return results

    M = B * T

    def _fp8_autocast():
        if hasattr(te, "autocast"):
            return te.autocast(enabled=True, recipe=fp8_recipe)
        return te.fp8_autocast(enabled=True, fp8_recipe=fp8_recipe)

    # (1) te.LayerNormLinear GDN2 1280 -> 13056
    try:
        out_gdn2 = 13056
        flops_fb = 6.0 * M * D_model * out_gdn2
        x = torch_mod.randn((M, D_model), device="cuda", dtype=dtype, requires_grad=True)
        dy = torch_mod.randn((M, out_gdn2), device="cuda", dtype=dtype)
        mod = te.LayerNormLinear(D_model, out_gdn2, eps=1e-5, bias=False, normalization="RMSNorm", return_bias=False, return_layernorm_output=False, params_dtype=dtype).cuda()

        def _clear():
            x.grad = None
            mod.zero_grad(set_to_none=True)

        y_ref = mod(x)
        y_ref = y_ref[0] if isinstance(y_ref, (tuple, list)) else y_ref
        with _fp8_autocast():
            y0 = mod(x, is_first_microbatch=True)
            y0 = y0[0] if isinstance(y0, (tuple, list)) else y0
            results["parity"].append(check_parity(torch_mod, y_ref, y0, label="te.LayerNormLinear.1280x13056.fp8_vs_bf16", max_rel_l2=0.06, min_cos=0.995))
            y0.backward(dy)
            _clear()
        del y_ref, y0

        def _bf16_fb():
            y = mod(x)
            (y[0] if isinstance(y, (tuple, list)) else y).backward(dy)

        def _fp8_fb():
            with _fp8_autocast():
                y = mod(x, is_first_microbatch=False)
                y = y[0] if isinstance(y, (tuple, list)) else y
            y.backward(dy)

        r_bf16 = bench("te.LayerNormLinear.1280x13056.bf16_fb", _bf16_fb, est_flops=flops_fb, setup_each=_clear)
        r_fp8 = bench("te.LayerNormLinear.1280x13056.fp8_cached_fb", _fp8_fb, est_flops=flops_fb, precision_hint="fp8", setup_each=_clear)
        results["benchmarks"].extend([r_bf16, r_fp8])
        results["speedups"]["gdn2_ln_linear_1280x13056"] = round(r_bf16["median_ms"] / max(1e-6, r_fp8["median_ms"]), 3)
        del x, dy, mod
        _cleanup_cuda(torch_mod)
    except Exception as exc:
        results["errors"].append(f"te.LayerNormLinear(1280->13056): {exc!r}")

    # (2) te.LayerNormMLP 1280 -> 5120 -> 1280
    try:
        ffn_dim = 4 * D_model
        flops_fb = 12.0 * M * D_model * ffn_dim
        x = torch_mod.randn((M, D_model), device="cuda", dtype=dtype, requires_grad=True)
        dy = torch_mod.randn((M, D_model), device="cuda", dtype=dtype)
        mlp = te.LayerNormMLP(D_model, ffn_dim, eps=1e-5, bias=False, normalization="RMSNorm", activation="silu", return_bias=False, return_layernorm_output=False, params_dtype=dtype).cuda()

        def _clear_mlp():
            x.grad = None
            mlp.zero_grad(set_to_none=True)

        y_ref = mlp(x)
        y_ref = y_ref[0] if isinstance(y_ref, (tuple, list)) else y_ref
        with _fp8_autocast():
            y0 = mlp(x, is_first_microbatch=True)
            y0 = y0[0] if isinstance(y0, (tuple, list)) else y0
            results["parity"].append(check_parity(torch_mod, y_ref, y0, label="te.LayerNormMLP.1280x5120x1280.fp8_vs_bf16", max_rel_l2=0.08, min_cos=0.99))
            y0.backward(dy)
            _clear_mlp()
        del y_ref, y0

        def _bf16_mlp_fb():
            y = mlp(x)
            (y[0] if isinstance(y, (tuple, list)) else y).backward(dy)

        def _fp8_mlp_fb():
            with _fp8_autocast():
                y = mlp(x, is_first_microbatch=False)
                y = y[0] if isinstance(y, (tuple, list)) else y
            y.backward(dy)

        r_bf16 = bench("te.LayerNormMLP.1280x5120x1280.bf16_fb", _bf16_mlp_fb, est_flops=flops_fb, setup_each=_clear_mlp)
        r_fp8 = bench("te.LayerNormMLP.1280x5120x1280.fp8_cached_fb", _fp8_mlp_fb, est_flops=flops_fb, precision_hint="fp8", setup_each=_clear_mlp)
        results["benchmarks"].extend([r_bf16, r_fp8])
        results["speedups"]["mlp_1280x5120x1280"] = round(r_bf16["median_ms"] / max(1e-6, r_fp8["median_ms"]), 3)
        del x, dy, mlp
        _cleanup_cuda(torch_mod)
    except Exception as exc:
        results["errors"].append(f"te.LayerNormMLP(1280->5120->1280): {exc!r}")

    # (3) PaddedLinear MLA qkv_a_proj 1280 -> 548 -> 560
    try:
        logical_out = 548
        padded_out = ((logical_out + 15) // 16) * 16
        flops_fb = 6.0 * M * D_model * logical_out
        x = torch_mod.randn((M, D_model), device="cuda", dtype=dtype, requires_grad=True)
        dy = torch_mod.randn((M, logical_out), device="cuda", dtype=dtype)
        bf16_lin = nn.Linear(D_model, logical_out, bias=False, device="cuda", dtype=dtype)
        te_lin = te.Linear(D_model, padded_out, bias=False, params_dtype=dtype).cuda()
        with torch_mod.no_grad():
            te_lin.weight[:logical_out].copy_(bf16_lin.weight)
            te_lin.weight[logical_out:].zero_()

        def _clear_lin():
            x.grad = None
            bf16_lin.zero_grad(set_to_none=True)
            te_lin.zero_grad(set_to_none=True)

        with _fp8_autocast():
            y0 = te_lin(x, is_first_microbatch=True)[:, :logical_out]
            results["parity"].append(check_parity(torch_mod, bf16_lin(x), y0, label="te.PaddedLinear.548to560.fp8_vs_bf16", max_rel_l2=0.06, min_cos=0.995))
            y0.backward(dy)
            _clear_lin()
        del y0

        def _fp8_lin_fb():
            with _fp8_autocast():
                y = te_lin(x, is_first_microbatch=False)[:, :logical_out]
            y.backward(dy)

        r_bf16 = bench("te.PaddedLinear.1280x548.bf16_fb", lambda: bf16_lin(x).backward(dy), est_flops=flops_fb, setup_each=_clear_lin)
        r_fp8 = bench("te.PaddedLinear.1280x548to560.fp8_cached_fb", _fp8_lin_fb, est_flops=flops_fb, precision_hint="fp8", setup_each=_clear_lin)
        results["benchmarks"].extend([r_bf16, r_fp8])
        results["speedups"]["mla_qkv_a_548to560"] = round(r_bf16["median_ms"] / max(1e-6, r_fp8["median_ms"]), 3)
        del x, dy, bf16_lin, te_lin
        _cleanup_cuda(torch_mod)
    except Exception as exc:
        results["errors"].append(f"te.PaddedLinear(548->560): {exc!r}")

    return results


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
    lines.append(
        f"  Datasheet  : Peak BW={gpu['peak_bw_gbs']:.0f} GB/s | BF16={gpu.get('peak_bf16_tflops', 0):.1f} TF | "
        f"FP16={gpu.get('peak_fp16_tflops', 0):.1f} TF | FP8={gpu.get('peak_fp8_tflops', 0):.1f} TF | "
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
        lines.append(
            f"  Context  : B={cfg.get('batch_size')} | chunk={cfg.get('seq_len')} (real={cfg.get('real_seq_len')}) x "
            f"{cfg.get('logical_chunks')} chunks = {cfg.get('logical_context_size')} | loops={cfg.get('loop_steps')} | "
            f"ckpt={cfg.get('checkpoint_mode')} | mtp={cfg.get('mtp_enabled')} | top_k={cfg.get('hisa_top_k')} tile={cfg.get('route_tile')}"
        )
        lines.append(
            f"  Stack    : loss={cfg.get('loss_backend')} | optim={cfg.get('optimizer')} | "
            f"fused_mlp={cfg.get('fused_mlp_enabled')} | gdn2_fuse_in_norm={cfg.get('gdn2_fuse_in_norm')}"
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
                f"  Step     : {st.get('step_ms_median')} ms/step | {st.get('model_tok_per_s')} model tok/s "
                f"({st.get('real_tok_per_s')} real tok/s)"
            )
            lines.append(
                f"  MFU/HFU  : Useful={st.get('eff_useful_tflops')} TFLOPS => MFU={st.get('e2e_mfu_peak_pct')}% datasheet "
                f"/ {st.get('e2e_mfu_calib_pct')}% calibrated GEMM | Executed(w/recomp)={st.get('eff_executed_tflops')} TF "
                f"(HFU={st.get('e2e_hfu_peak_pct')}%, recomp FLOPs=+{fl.get('recompute_overhead_pct', 0)}%)"
            )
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

    # 3) Roofline classifier & kernel categorizer
    assert classify_roofline(eff_tflops=150.0, eff_bw_gbs=500.0, peak_tflops=200.0, peak_bw_gbs=1800.0, ai_flops_per_byte=300.0, med_ms=2.0) == "COMPUTE"
    assert classify_roofline(eff_tflops=5.0, eff_bw_gbs=1200.0, peak_tflops=200.0, peak_bw_gbs=1800.0, ai_flops_per_byte=4.0, med_ms=1.5) == "MEM"
    assert classify_roofline(eff_tflops=1.0, eff_bw_gbs=50.0, peak_tflops=200.0, peak_bw_gbs=1800.0, ai_flops_per_byte=20.0, med_ms=0.02) == "LAUNCH"
    assert categorize_kernel_name("sm90_xmma_gemm_bf16") == "GEMM_TC"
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
    p.add_argument("--batch-size", type=int, default=1, help="Micro-batch size (default: 1)")
    p.add_argument("--grad-accum", type=int, default=1, help="Gradient accumulation micro-steps per optimizer step (default: 1)")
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

    props = torch.cuda.get_device_properties(0)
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
        # Match production speed/runtime/bootstrap.py:503-509 defaults without overriding explicit user env vars.
        os.environ.setdefault("GDN2_INTRACARD_CP", "1")
        os.environ.setdefault("GDN2_INTRACARD_CP_CACHE", "1")
        os.environ.setdefault("GDN2_INTRACARD_CP_PARTITIONS", "auto")
        os.environ.setdefault("GDN2_INTRACARD_CP_REUSE_REPLAY", "1")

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
    logical_chunks = int(args.logical_chunks) if args.logical_chunks > 0 else int(preset["logical_chunks"])
    ckpt_mode = preset["checkpoint_mode"] if args.checkpoint_mode == "auto" else args.checkpoint_mode
    eff_batch_size = int(args.batch_size)
    eff_grad_accum = int(args.grad_accum)
    eff_muon_offload = str(args.muon_offload)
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
            if eff_muon_offload == "auto":
                eff_muon_offload = "1"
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
            "muon_offload": eff_muon_offload,
            "cutce_zero_spill": os.environ.get("CUTCE_ZERO_SPILL", "1"),
            "muon_matrix_schedule": os.environ.get("MUON_MATRIX_SCHEDULE", "ns_cost_desc"),
        },
        "env": env_diag,
    }

    print(f"[profiler] Active GPU: {gpu.name} (CC {gpu.cc_major}.{gpu.cc_minor}, {gpu.vram_gib:.1f} GiB) | dtype={dtype_str} | T={seq_len} NP={prefix_len}")

    # [0] Hardware Calibration (always run unless explicitly excluded and not in suite)
    calib: dict[str, Any] = {}
    if want("calib") or want("e2e"):
        print("[profiler] [0/9] Running empirical hardware micro-calibration (HBM, GEMM, PCIe, Launch)...")
        calib = run_hardware_calibration(torch, gpu, dtype)
        report["calibration"] = calib

    bench = make_bench_runner(torch, gpu, calib, dtype_str, warmup=args.warmup, iters=args.iters)

    # [2] Full End-to-End Training Step Anatomy
    if want("e2e"):
        print(f"[profiler] [2/9] Running E2E training step anatomy ({args.mixer}, {e2e_layers}L x loop={args.loop_steps} = {eff_layers}L eff, T={seq_len}x{logical_chunks}, ckpt={ckpt_mode})...")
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
        )

    # [3] GDN-2 Deep Suite
    if want("gdn2"):
        print("[profiler] [3/9] Running GDN-2 deep operator & parity suite...")
        report["gdn2"] = run_gdn2_suite(
            torch, bench,
            B=args.batch_size, T=seq_len, D=args.d_model, H=args.heads,
            K=args.head_dim, V=args.head_dim,
            gdn2_fuse_in_norm=args.gdn2_fuse_in_norm, dtype=dtype,
        )

    # [4] KDA + RMSNorm + RoPE Suite
    if want("kda"):
        print("[profiler] [4/9] Running KDA + Triton RMSNorm + Triton RoPE suite...")
        report["kda_norm_rope"] = run_kda_rmsnorm_rope_suite(
            torch, bench,
            B=args.batch_size, T=seq_len, D=args.d_model, H=args.heads,
            K=args.head_dim, mla_rope_dim=16, dtype=dtype,
        )

    # [5] Landmark / HISA / Block-Sparse MLA Suite
    if want("landmark"):
        print("[profiler] [5/9] Running Landmark / HISA / Block-Sparse MLA A/B suite...")
        report["landmark"] = run_landmark_suite(
            torch, bench,
            B=args.batch_size, T=seq_len, NP=prefix_len, D_model=args.d_model, H=args.heads,
            mla_kv_rank=256, mla_nope_dim=48, mla_rope_dim=16, mla_v_dim=64,
            block_size=args.block_size, block_top_m=args.block_top_m,
            top_k=args.top_k, route_tile=args.route_tile, dtype=dtype,
        )

    # [6] Loss & MTP Suite
    if want("loss"):
        print("[profiler] [6/9] Running CutCE / Liger / Chunked CE & MTP suite...")
        report["loss_mtp"] = run_loss_mtp_suite(
            torch, bench, env_diag,
            B=args.batch_size, T=seq_len, D=args.d_model, vocab_size=65536, dtype=dtype,
        )

    # [7] Optimizer Suite
    if want("optim"):
        print("[profiler] [7/9] Running Muon batched NS5 (group=1 vs 4) & PCIe overlap suite...")
        report["optimizer"] = run_optimizer_suite(torch, bench, gpu, D=args.d_model, dtype=dtype)

    # [8] TE FP8 vs BF16 Suite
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

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
