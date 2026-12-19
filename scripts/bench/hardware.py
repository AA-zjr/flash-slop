"""Hardware specs, occupancy model, Roofline, NVML monitor, micro-calibration & bench runner."""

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
    checkpoint_fp8_mlp_count: int | None = None,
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
        if checkpoint_fp8_mlp_count is not None:
            total_recompute_fwd += (
                eff_passes * max(0, min(n_layer, int(checkpoint_fp8_mlp_count))) * one_mlp_fwd
            )
        elif checkpoint_mla_mlp:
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
    for d in (overlay_fla, local_fla_dir):
        if d.is_dir():
            ordered_paths.append(str(d))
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
        "speed.rmsnorm",
        "speed.fp8",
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


