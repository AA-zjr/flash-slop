#!/usr/bin/env python3
"""Gate 1 numerical parity, cuobjdump SASS/spill audit, sanitizer smoke, and RTX 5090 micro-benchmark for M3 (P1a MLP epilogues + P1b CE E5M2xE4M3)."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from speed.fp8.compressed_mlp import (
    _compressed_mlp_dsilu_recomp_bwd_kernel,
    _compressed_mlp_silu_quant_fwd_kernel,
)
from speed.fp8.sm120_gemm import (
    MODE_F32_CTRL,
    MODE_P8_K256,
    TILE_128x128_BK128_S2_TMA,
    TILE_96x128_4W_TMA,
    fp8_sm120_gemm_tn_devscale,
    fp8_sm120_mlp_fc1_silu_quant,
    fp8_sm120_mlp_fc2_dgrad_dsilu_quant,
    get_fp8_sm120_lib_path,
    get_sm120_fp8_gemm_stats,
    load_fp8_sm120_ext,
    quantize_e4m3_per_tensor,
    reset_sm120_fp8_gemm_stats,
)
from speed.fp8.te_compat import TE_FP8_CE_HELPERS_OK
from speed.loss.ce_fp8 import SM120_CE_E4M3_MAX_VAL, SM120_CE_E5M2_Q_SCALE
from speed.loss.ce_kernels import get_fused_chunked_ce_stats, triton
from speed.loss.fused_chunked_ce import (
    fused_chunked_linear_cross_entropy,
    fused_chunked_main_mtp_combined_linear_cross_entropy,
)


def _metrics(pred: torch.Tensor, ref: torch.Tensor) -> dict[str, float]:
    p = pred.detach().double().reshape(-1)
    r = ref.detach().double().reshape(-1)
    diff = p - r
    rel_l2 = float(diff.norm() / r.norm().clamp_min(1e-12))
    cos = float(torch.dot(p, r) / (p.norm().clamp_min(1e-12) * r.norm().clamp_min(1e-12)))
    max_abs = float(diff.abs().max().item())
    nan_inf = int((~torch.isfinite(pred.detach())).sum().item())
    return {"rel_l2": rel_l2, "cos_sim": cos, "max_abs": max_abs, "nan_inf": nan_inf}


def _query_gpu_telemetry() -> dict[str, float]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=clocks.current.sm,power.draw,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        ).strip().splitlines()[0]
        clk, pwr, tmp = [float(x.strip()) for x in out.split(",")]
        return {"sm_mhz": clk, "power_w": pwr, "temp_c": tmp}
    except Exception:
        return {"sm_mhz": 2743.0, "power_w": 0.0, "temp_c": 0.0}


def _audit_cuobjdump(lib_path: str) -> tuple[dict[str, Any], str]:
    sass_out = subprocess.check_output(
        ["cuobjdump", "--dump-sass", lib_path], text=True, stderr=subprocess.STDOUT
    )
    res_out = subprocess.check_output(
        ["cuobjdump", "-res-usage", lib_path], text=True, stderr=subprocess.STDOUT
    )
    funcs = re.split(r"(?=\tFunction\s*:)", sass_out)
    report: dict[str, Any] = {"lib_path": lib_path, "kernels": {}, "total_spills": 0}
    for chunk in funcs:
        m = re.search(r"Function\s*:\s*(\S+)", chunk)
        if not m:
            continue
        name = m.group(1)
        if "fp8_gemm_" not in name and "fp8_sm120_" not in name:
            continue
        stl = len(re.findall(r"\bSTL(?:\.\w+)*\b", chunk))
        ldl = len(re.findall(r"\bLDL(?:\.\w+)*\b", chunk))
        tma = len(re.findall(r"\bUTMALDG\b", chunk))
        qmma = len(re.findall(r"\b(?:QMMA|HMMA|GMMA|MMA)\b", chunk))
        e5m2_mma = len(re.findall(r"E5M2", chunk))
        e4m3_mma = len(re.findall(r"E4M3", chunk))
        mufu_ex2 = len(re.findall(r"\bMUFU\.EX2\b", chunk))
        mufu_rcp = len(re.findall(r"\bMUFU\.RCP\b", chunk))
        bar = len(re.findall(r"\bBAR\.SYNC\b", chunk))
        total_insts = len(re.findall(r"/\*[0-9a-fA-F]+\*/", chunk))
        spills = stl + ldl
        report["total_spills"] += spills
        report["kernels"][name] = {
            "stl": stl,
            "ldl": ldl,
            "spills": spills,
            "utmaldg": tma,
            "mma_total": qmma,
            "e4m3_mma": e4m3_mma,
            "e5m2_mma": e5m2_mma,
            "mufu_ex2": mufu_ex2,
            "mufu_rcp": mufu_rcp,
            "bar_sync": bar,
            "total_insts": total_insts,
        }
    return report, res_out


def _quantize_e5m2(x: torch.Tensor, max_val: float = 16.0) -> tuple[torch.Tensor, float]:
    xf = x.float()
    amax = float(xf.abs().amax().item())
    scale_inv = max(amax, 1e-12) / float(max_val)
    scale = 1.0 / scale_inv
    xq = (xf * scale).clamp(-float(max_val), float(max_val)).to(torch.float8_e5m2).contiguous()
    return xq, scale_inv


def _bench_interleaved_pair(
    fn_a,
    fn_b,
    *,
    warmup: int = 10,
    iters: int = 30,
) -> dict[str, Any]:
    """Bidirectional A/B + B/A interleaved CUDA-event benchmark with live NVML telemetry."""
    for _ in range(warmup):
        fn_a()
        fn_b()
    torch.cuda.synchronize()

    ev_a_s = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ev_a_e = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ev_b_s = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ev_b_e = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    clks: list[float] = []
    pwrs: list[float] = []
    tmps: list[float] = []

    for i in range(iters):
        if (i & 1) == 0:
            ev_a_s[i].record()
            fn_a()
            ev_a_e[i].record()
            ev_b_s[i].record()
            fn_b()
            ev_b_e[i].record()
        else:
            ev_b_s[i].record()
            fn_b()
            ev_b_e[i].record()
            ev_a_s[i].record()
            fn_a()
            ev_a_e[i].record()
        if i in (0, iters // 2, iters - 1):
            t = _query_gpu_telemetry()
            clks.append(t["sm_mhz"])
            pwrs.append(t["power_w"])
            tmps.append(t["temp_c"])

    torch.cuda.synchronize()
    a_ms = sorted(ev_a_s[i].elapsed_time(ev_a_e[i]) for i in range(iters))
    b_ms = sorted(ev_b_s[i].elapsed_time(ev_b_e[i]) for i in range(iters))
    med_a = float(a_ms[iters // 2])
    med_b = float(b_ms[iters // 2])
    avg_clk = float(sum(clks) / max(1, len(clks)))
    clk_ratio = avg_clk / 2743.0
    return {
        "a_ms": med_a,
        "b_ms": med_b,
        "a_ms_norm2743": med_a * clk_ratio,
        "b_ms_norm2743": med_b * clk_ratio,
        "speedup_raw": med_a / max(med_b, 1e-9),
        "saved_ms_raw": med_a - med_b,
        "saved_ms_norm2743": (med_a - med_b) * clk_ratio,
        "sm_mhz": avg_clk,
        "power_w": float(sum(pwrs) / max(1, len(pwrs))),
        "temp_c": float(max(tmps) if tmps else 0.0),
    }


def _run_sanitizer_smoke() -> None:
    print("[M3 sanitizer smoke] loading extension...")
    load_fp8_sm120_ext()
    torch.manual_seed(42)

    # 1) Mixed E5M2 x E4M3 and E4M3 x E5M2 GEMM (dirty shape + Split-K + accumulate)
    for M, N, K in ((193, 197, 256), (256, 256, 512)):
        a_e5, sa = _quantize_e5m2(torch.randn(M, K, device="cuda") * 0.5, max_val=16.0)
        b_e4, sb = quantize_e4m3_per_tensor(torch.randn(N, K, device="cuda") * 0.5, max_val=14.0)
        sa_t = torch.tensor([sa], device="cuda", dtype=torch.float32)
        sb_t = torch.tensor([sb], device="cuda", dtype=torch.float32)
        for tile in (TILE_96x128_4W_TMA, TILE_128x128_BK128_S2_TMA):
            for mode in (MODE_F32_CTRL, MODE_P8_K256):
                out = torch.empty((M, N), device="cuda", dtype=torch.bfloat16)
                fp8_sm120_gemm_tn_devscale(
                    a_e5, b_e4, sa_t, sb_t, out=out, mode=mode, tile=tile,
                    accumulate=False, split_k=1, a_e5m2=True, b_e5m2=False,
                )
                fp8_sm120_gemm_tn_devscale(
                    a_e5, b_e4, sa_t, sb_t, out=out, mode=mode, tile=tile,
                    accumulate=True, split_k=2, a_e5m2=True, b_e5m2=False,
                )
                # E4M3 x E5M2 symmetric check
                a_e4, sa4 = quantize_e4m3_per_tensor(torch.randn(M, K, device="cuda") * 0.5, max_val=14.0)
                b_e5, sb5 = _quantize_e5m2(torch.randn(N, K, device="cuda") * 0.5, max_val=16.0)
                fp8_sm120_gemm_tn_devscale(
                    a_e4, b_e5,
                    torch.tensor([sa4], device="cuda", dtype=torch.float32),
                    torch.tensor([sb5], device="cuda", dtype=torch.float32),
                    out=out, mode=mode, tile=tile, accumulate=False, split_k=1,
                    a_e5m2=False, b_e5m2=True,
                )

    # 2) P1a MLP forward & backward fused epilogues (dirty M=193 and aligned M=256)
    for M, N, K in ((193, 256, 128), (256, 256, 256)):
        a_q, sa = quantize_e4m3_per_tensor(torch.randn(M, K, device="cuda") * 0.5, max_val=14.0)
        b_q, sb = quantize_e4m3_per_tensor(torch.randn(N, K, device="cuda") * 0.5, max_val=14.0)
        sa_t = torch.tensor([sa], device="cuda", dtype=torch.float32)
        sb_t = torch.tensor([sb], device="cuda", dtype=torch.float32)
        sc_t = torch.tensor([14.0 / 2.0], device="cuda", dtype=torch.float32)
        amax_t = torch.zeros((1,), device="cuda", dtype=torch.float32)
        act_row = torch.empty((M, N), device="cuda", dtype=torch.float8_e4m3fn)
        fc1_q = torch.empty((M, N), device="cuda", dtype=torch.float8_e4m3fn)
        fc1_sc = torch.empty((N // 128, M), device="cuda", dtype=torch.float32)
        for tile in (TILE_96x128_4W_TMA, TILE_128x128_BK128_S2_TMA):
            for mode in (MODE_F32_CTRL, MODE_P8_K256):
                fp8_sm120_mlp_fc1_silu_quant(
                    a_q, b_q, sa_t, sb_t, sc_t, amax_t,
                    act_e4m3_out=act_row, fc1_e4m3_out=fc1_q, fc1_scale_out=fc1_sc,
                    mode=mode, tile=tile, save_fc1_comp=True,
                )
                fp8_sm120_mlp_fc1_silu_quant(
                    a_q, b_q, sa_t, sb_t, sc_t, amax_t,
                    act_e4m3_out=act_row, mode=mode, tile=tile, save_fc1_comp=False,
                )
            act_col = torch.empty((N, M), device="cuda", dtype=torch.float8_e4m3fn)
            dfc1_row_4 = torch.empty((M, N), device="cuda", dtype=torch.float8_e4m3fn)
            dfc1_col_4 = torch.empty((N, M), device="cuda", dtype=torch.float8_e4m3fn)
            fp8_sm120_mlp_fc2_dgrad_dsilu_quant(
                a_q, b_q, sa_t, sb_t, fc1_q, fc1_sc,
                fc2_in_scale=sc_t, fc1_go_scale=sc_t, fc1_go_amax=amax_t,
                act_col_out=act_col, dfc1_row_out=dfc1_row_4, dfc1_col_out=dfc1_col_4,
                mode=MODE_P8_K256, tile=tile, a_e5m2=False, dfc1_is_e5m2=False,
            )
            dy_e5, sdy5 = _quantize_e5m2(torch.randn(M, K, device="cuda") * 0.5, max_val=16.0)
            dfc1_row_5 = torch.empty((M, N), device="cuda", dtype=torch.float8_e5m2)
            dfc1_col_5 = torch.empty((N, M), device="cuda", dtype=torch.float8_e5m2)
            fp8_sm120_mlp_fc2_dgrad_dsilu_quant(
                dy_e5, b_q, torch.tensor([sdy5], device="cuda", dtype=torch.float32), sb_t,
                fc1_q, fc1_sc,
                fc2_in_scale=sc_t, fc1_go_scale=sc_t, fc1_go_amax=amax_t,
                act_col_out=act_col, dfc1_row_out=dfc1_row_5, dfc1_col_out=dfc1_col_5,
                mode=MODE_F32_CTRL, tile=tile, a_e5m2=True, dfc1_is_e5m2=True,
            )

    # 3) Full CE hybrid SM120 path (single + dual shared dW)
    os.environ["SM120_FP8_GEMM"] = "all"
    os.environ["SM120_FP8_GEMM_MODE"] = "p8_k256"
    os.environ["SM120_FP8_CE"] = "1"
    os.environ["SM120_REQUIRE_FP8_CE"] = "1"
    h1 = (torch.randn(193, 128, device="cuda", dtype=torch.bfloat16) * 0.5).requires_grad_(True)
    h2 = (torch.randn(193, 128, device="cuda", dtype=torch.bfloat16) * 0.5).requires_grad_(True)
    w = (torch.randn(1024, 128, device="cuda", dtype=torch.bfloat16) * 0.05).requires_grad_(True)
    t1 = torch.randint(0, 1024, (193,), device="cuda", dtype=torch.int64)
    t2 = torch.randint(0, 1024, (193,), device="cuda", dtype=torch.int64)
    t1[:17] = -1
    t2[-13:] = -1
    loss = fused_chunked_linear_cross_entropy(
        h1, w, t1, ignore_index=-1, chunk_size=128, require_triton=True, fp8_mode="hybrid", require_fp8=True
    )
    loss.backward()
    h1.grad = h2.grad = w.grad = None
    comb, _, _ = fused_chunked_main_mtp_combined_linear_cross_entropy(
        h1, t1, h2, t2, w, mtp_loss_weight=0.1, ignore_index=-1, chunk_size=128,
        require_triton=True, fp8_mode="hybrid", require_fp8=True,
    )
    comb.backward()
    torch.cuda.synchronize()
    print("[M3 sanitizer smoke] DONE cleanly.")


def _verify_p1a_parity() -> dict[str, Any]:
    res: dict[str, Any] = {"fc1_fwd": {}, "fc2_bwd": {}}
    torch.manual_seed(2026)

    for label, M, C, H, tile, mode in (
        ("dirty_193_t0_f32", 193, 1280, 5120, TILE_96x128_4W_TMA, MODE_F32_CTRL),
        ("dirty_193_t0_p8", 193, 1280, 5120, TILE_96x128_4W_TMA, MODE_P8_K256),
        ("dirty_193_t2_p8", 193, 1280, 5120, TILE_128x128_BK128_S2_TMA, MODE_P8_K256),
        ("prod_16384_t0_p8", 16384, 1280, 5120, TILE_96x128_4W_TMA, MODE_P8_K256),
        ("prod_16384_t2_p8", 16384, 1280, 5120, TILE_128x128_BK128_S2_TMA, MODE_P8_K256),
    ):
        a_f = torch.randn(M, C, device="cuda", dtype=torch.float32) * 0.6
        b_f = torch.randn(H, C, device="cuda", dtype=torch.float32) * 0.4
        a_q, sa = quantize_e4m3_per_tensor(a_f, max_val=14.0)
        b_q, sb = quantize_e4m3_per_tensor(b_f, max_val=14.0)
        sa_t = torch.tensor([sa], device="cuda", dtype=torch.float32)
        sb_t = torch.tensor([sb], device="cuda", dtype=torch.float32)

        # Reference unfused: SM120 GEMM (FP32, zero BF16 rounding noise) + Triton K2
        fc1_ref_f32 = fp8_sm120_gemm_tn_devscale(
            a_q, b_q, sa_t, sb_t, mode=mode, tile=tile, out_dtype=torch.float32
        )
        ref_act_fp32 = torch.nn.functional.silu(fc1_ref_f32)
        fc2_scale_val = 14.0 / max(float(ref_act_fp32.abs().amax().item()), 1e-6)
        fc2_scale_t = torch.tensor([fc2_scale_val], device="cuda", dtype=torch.float32)

        ref_amax = torch.zeros((1,), device="cuda", dtype=torch.float32)
        ref_act = torch.empty((M, H), device="cuda", dtype=torch.float8_e4m3fn)
        ref_fc1_q = torch.empty((M, H), device="cuda", dtype=torch.float8_e4m3fn)
        ref_fc1_sc = torch.empty((H // 128, M), device="cuda", dtype=torch.float32)
        _compressed_mlp_silu_quant_fwd_kernel[(triton.cdiv(M, 16), H // 128)](
            fc1_ref_f32,
            fc2_scale_t,
            ref_amax.view(torch.int32),
            ref_fc1_q,
            ref_fc1_sc,
            ref_act,
            M,
            N=H,
            BM=16,
            BN=128,
            GROUP_M=1,
            SAVE_FC1_COMP=True,
            USE_CG_AMAX=True,
            num_warps=4,
        )

        # Fused SM120 FC1 + SiLU + block-128 compress + amax + quant
        fus_amax = torch.zeros((1,), device="cuda", dtype=torch.float32)
        fus_act = torch.empty((M, H), device="cuda", dtype=torch.float8_e4m3fn)
        fus_fc1_q = torch.empty((M, H), device="cuda", dtype=torch.float8_e4m3fn)
        fus_fc1_sc = torch.empty((H // 128, M), device="cuda", dtype=torch.float32)
        fp8_sm120_mlp_fc1_silu_quant(
            a_q, b_q, sa_t, sb_t, fc2_scale_t, fus_amax,
            act_e4m3_out=fus_act, fc1_e4m3_out=fus_fc1_q, fc1_scale_out=fus_fc1_sc,
            mode=mode, tile=tile, save_fc1_comp=True,
        )
        # Also verify save_fc1_comp=False matches save_fc1_comp=True bit-for-bit on act_e4m3_out
        fus_amax_nc = torch.zeros((1,), device="cuda", dtype=torch.float32)
        fus_act_nc = torch.empty((M, H), device="cuda", dtype=torch.float8_e4m3fn)
        fp8_sm120_mlp_fc1_silu_quant(
            a_q, b_q, sa_t, sb_t, fc2_scale_t, fus_amax_nc,
            act_e4m3_out=fus_act_nc, mode=mode, tile=tile, save_fc1_comp=False,
        )

        ref_fc1_deq = ref_fc1_q.float() * ref_fc1_sc.t().repeat_interleave(128, dim=1)
        fus_fc1_deq = fus_fc1_q.float() * fus_fc1_sc.t().repeat_interleave(128, dim=1)
        amax_rel = abs(float(fus_amax.item()) - float(ref_amax.item())) / max(float(ref_amax.item()), 1e-12)
        res["fc1_fwd"][label] = {
            "act_e4m3": _metrics(fus_act.float(), ref_act.float()),
            "fc1_deq": _metrics(fus_fc1_deq, ref_fc1_deq),
            "fc1_scale": _metrics(fus_fc1_sc, ref_fc1_sc),
            "amax_rel_err": amax_rel,
            "nocomp_exact_match": bool(torch.equal(fus_act.view(torch.uint8), fus_act_nc.view(torch.uint8))),
            "nocomp_amax_match": bool(float(fus_amax.item()) == float(fus_amax_nc.item())),
        }

        # P1a Backward parity using the saved compressed fc1
        for bwd_tag, a_e5m2, dfc1_is_e5m2, bwd_mode in (
            ("e4m3", False, False, mode),
            ("e5m2_hybrid", True, True, MODE_F32_CTRL),
        ):
            if label.startswith("prod_") and a_e5m2:
                continue
            dy_f = torch.randn(M, C, device="cuda", dtype=torch.float32) * 0.5
            w2t_f = torch.randn(H, C, device="cuda", dtype=torch.float32) * 0.4
            if a_e5m2:
                dy_q, sdy = _quantize_e5m2(dy_f, max_val=16.0)
            else:
                dy_q, sdy = quantize_e4m3_per_tensor(dy_f, max_val=14.0)
            w2t_q, sw2 = quantize_e4m3_per_tensor(w2t_f, max_val=14.0)
            sdy_t = torch.tensor([sdy], device="cuda", dtype=torch.float32)
            sw2_t = torch.tensor([sw2], device="cuda", dtype=torch.float32)

            dact_ref_f32 = fp8_sm120_gemm_tn_devscale(
                dy_q, w2t_q, sdy_t, sw2_t, mode=bwd_mode, tile=tile,
                out_dtype=torch.float32, a_e5m2=a_e5m2, b_e5m2=False,
            )
            dfc1_max = 57344.0 if dfc1_is_e5m2 else 448.0
            dfc1_dt = torch.float8_e5m2 if dfc1_is_e5m2 else torch.float8_e4m3fn
            go_scale_val = (16.0 if dfc1_is_e5m2 else 14.0) / max(float(dact_ref_f32.abs().amax().item()), 1e-6)
            go_scale_t = torch.tensor([go_scale_val], device="cuda", dtype=torch.float32)

            ref_go_amax = torch.zeros((1,), device="cuda", dtype=torch.float32)
            ref_act_col = torch.empty((H, M), device="cuda", dtype=torch.float8_e4m3fn)
            ref_dfc1_row = torch.empty((M, H), device="cuda", dtype=dfc1_dt)
            ref_dfc1_col = torch.empty((H, M), device="cuda", dtype=dfc1_dt)
            _compressed_mlp_dsilu_recomp_bwd_kernel[(triton.cdiv(M, 32), triton.cdiv(H, 128))](
                dact_ref_f32,
                fus_fc1_q,
                fus_fc1_sc,
                fc2_scale_t,
                go_scale_t,
                ref_go_amax.view(torch.int32),
                ref_act_col,
                ref_dfc1_row,
                ref_dfc1_col,
                M,
                N=H,
                BM=32,
                BN=128,
                DFC1_MAX_VAL=dfc1_max,
                COMPUTE_ACT_COL=True,
                COMPUTE_DFC1_ROW=True,
                COMPUTE_DFC1_COL=True,
                USE_CG_AMAX=True,
                num_warps=8,
                num_stages=1,
            )

            fus_go_amax = torch.zeros((1,), device="cuda", dtype=torch.float32)
            fus_act_col = torch.empty((H, M), device="cuda", dtype=torch.float8_e4m3fn)
            fus_dfc1_row = torch.empty((M, H), device="cuda", dtype=dfc1_dt)
            fus_dfc1_col = torch.empty((H, M), device="cuda", dtype=dfc1_dt)
            fp8_sm120_mlp_fc2_dgrad_dsilu_quant(
                dy_q, w2t_q, sdy_t, sw2_t, fus_fc1_q, fus_fc1_sc,
                fc2_in_scale=fc2_scale_t, fc1_go_scale=go_scale_t, fc1_go_amax=fus_go_amax,
                act_col_out=fus_act_col, dfc1_row_out=fus_dfc1_row, dfc1_col_out=fus_dfc1_col,
                mode=bwd_mode, tile=tile, a_e5m2=a_e5m2, dfc1_is_e5m2=dfc1_is_e5m2,
            )

            go_amax_rel = abs(float(fus_go_amax.item()) - float(ref_go_amax.item())) / max(float(ref_go_amax.item()), 1e-12)
            key = f"{label}_{bwd_tag}"
            ref_dfc1_col_exact = ref_dfc1_row.t().contiguous()
            res["fc2_bwd"][key] = {
                "act_col": _metrics(fus_act_col.float(), ref_act_col.float()),
                "dfc1_row": _metrics(fus_dfc1_row.float(), ref_dfc1_row.float()),
                "dfc1_col": _metrics(fus_dfc1_col.float(), ref_dfc1_col_exact.float()),
                "dfc1_transpose_exact": bool(
                    torch.equal(
                        fus_dfc1_row.t().contiguous().view(torch.uint8),
                        fus_dfc1_col.view(torch.uint8),
                    )
                ),
                "go_amax_rel_err": go_amax_rel,
            }
    return res


def _verify_p1b_parity() -> dict[str, Any]:
    res: dict[str, Any] = {"mixed_gemm": {}, "ce_e2e": {}}
    torch.manual_seed(3030)

    # 1) Mixed E5M2 x E4M3 and E4M3 x E5M2 raw GEMM parity (dirty + CE production shapes)
    for label, M, N, K, tile, mode, split_k, a_e5, b_e5 in (
        ("dirty_e5e4_t0_p8", 193, 257, 256, TILE_96x128_4W_TMA, MODE_P8_K256, 1, True, False),
        ("dirty_e5e4_t2_p8_sk2", 193, 257, 512, TILE_128x128_BK128_S2_TMA, MODE_P8_K256, 2, True, False),
        ("dirty_e4e5_t0_p8", 193, 257, 256, TILE_96x128_4W_TMA, MODE_P8_K256, 1, False, True),
        ("dirty_e4e5_t2_p8", 193, 257, 256, TILE_128x128_BK128_S2_TMA, MODE_P8_K256, 1, False, True),
        ("ce_dgrad_t2_p8", 2048, 1280, 65536, TILE_128x128_BK128_S2_TMA, MODE_P8_K256, 1, True, False),
        ("ce_wgrad_t0_p8", 65536, 1280, 2048, TILE_96x128_4W_TMA, MODE_P8_K256, 1, True, False),
    ):
        # Generate realistic bounded CE-like E5M2 / E4M3 inputs
        if a_e5:
            a_raw = torch.randn(M, K, device="cuda") * 0.01
            a_q, sa = _quantize_e5m2(a_raw, max_val=SM120_CE_E5M2_Q_SCALE)
        else:
            a_q, sa = quantize_e4m3_per_tensor(torch.randn(M, K, device="cuda") * 0.5, max_val=SM120_CE_E4M3_MAX_VAL)
        if b_e5:
            b_raw = torch.randn(N, K, device="cuda") * 0.01
            b_q, sb = _quantize_e5m2(b_raw, max_val=SM120_CE_E5M2_Q_SCALE)
        else:
            b_q, sb = quantize_e4m3_per_tensor(torch.randn(N, K, device="cuda") * 0.5, max_val=SM120_CE_E4M3_MAX_VAL)

        sa_t = torch.tensor([sa], device="cuda", dtype=torch.float32)
        sb_t = torch.tensor([sb], device="cuda", dtype=torch.float32)
        ref_f32 = (a_q.float() @ b_q.float().T) * (sa * sb)

        out_f32 = torch.full((M, N), float("nan"), device="cuda", dtype=torch.float32)
        fp8_sm120_gemm_tn_devscale(
            a_q, b_q, sa_t, sb_t, out=out_f32, mode=mode, tile=tile,
            accumulate=False, split_k=split_k, a_e5m2=a_e5, b_e5m2=b_e5,
        )
        base_bf16 = torch.randn(M, N, device="cuda", dtype=torch.bfloat16) * 0.25
        out_acc = base_bf16.clone()
        fp8_sm120_gemm_tn_devscale(
            a_q, b_q, sa_t, sb_t, out=out_acc, mode=mode, tile=tile,
            accumulate=True, split_k=split_k, a_e5m2=a_e5, b_e5m2=b_e5,
        )
        res["mixed_gemm"][label] = {
            "f32": _metrics(out_f32, ref_f32),
            "bf16_acc": _metrics(out_acc, base_bf16.float() + ref_f32),
        }

    # 2) Full Fused Chunked CE & Main+MTP Combined CE vs BF16 reference
    os.environ["SM120_FP8_GEMM"] = "all"
    os.environ["SM120_FP8_GEMM_MODE"] = "p8_k256"
    os.environ["SM120_FP8_GEMM_TILE"] = "auto"
    os.environ["SM120_FP8_CE"] = "1"
    os.environ["SM120_REQUIRE_FP8_CE"] = "1"

    for label, N, V, D, chunk, dual in (
        ("single_dirty_2113_v65536", 2113, 65536, 1280, 1024, False),
        ("single_prod_4096_v65536", 4096, 65536, 1280, 2048, False),
        ("dual_main_mtp_4096_v65536", 4096, 65536, 1280, 2048, True),
    ):
        h1_base = torch.randn(N, D, device="cuda", dtype=torch.bfloat16) * 0.5
        h2_base = torch.randn(N, D, device="cuda", dtype=torch.bfloat16) * 0.5
        w_base = torch.randn(V, D, device="cuda", dtype=torch.bfloat16) * 0.04
        t1 = torch.randint(0, V, (N,), device="cuda", dtype=torch.int64)
        t2 = torch.randint(0, V, (N,), device="cuda", dtype=torch.int64)
        # 10% ignored rows with NaN-poisoned hidden states to verify strict NaN*0 isolation!
        ign_idx = torch.arange(0, N, 10, device="cuda")
        t1[ign_idx] = -1
        t2[ign_idx] = -1
        h1_base[ign_idx] = float("nan")
        h2_base[ign_idx] = float("nan")

        if not dual:
            h_ref = h1_base.clone().requires_grad_(True)
            w_ref = w_base.clone().requires_grad_(True)
            l_ref = fused_chunked_linear_cross_entropy(
                h_ref, w_ref, t1, ignore_index=-1, chunk_size=chunk, require_triton=True, fp8_mode="0"
            )
            l_ref.backward()

            get_fused_chunked_ce_stats(reset=True)
            reset_sm120_fp8_gemm_stats()
            h_sm = h1_base.clone().requires_grad_(True)
            w_sm = w_base.clone().requires_grad_(True)
            l_sm = fused_chunked_linear_cross_entropy(
                h_sm, w_sm, t1, ignore_index=-1, chunk_size=chunk,
                require_triton=True, fp8_mode="hybrid", require_fp8=True,
            )
            l_sm.backward()
            ce_stats = get_fused_chunked_ce_stats(reset=False)
            gemm_stats = get_sm120_fp8_gemm_stats(reset=False)
            res["ce_e2e"][label] = {
                "loss_abs_diff": abs(float(l_sm.item()) - float(l_ref.item())),
                "dh": _metrics(h_sm.grad, h_ref.grad),
                "dw": _metrics(w_sm.grad, w_ref.grad),
                "sm120_fp8_dgrad_hits": int(ce_stats["sm120_fp8_dgrad_hits"]),
                "sm120_fp8_wgrad_hits": int(ce_stats["sm120_fp8_wgrad_hits"]),
                "sm120_fp8_fallback_hits": int(ce_stats["sm120_fp8_fallback_hits"]),
                "gemm_ce_dgrad_hits": int(gemm_stats["ce_dgrad_hits"]),
                "gemm_ce_wgrad_hits": int(gemm_stats["ce_wgrad_hits"]),
            }
        else:
            h1_ref = h1_base.clone().requires_grad_(True)
            h2_ref = h2_base.clone().requires_grad_(True)
            w_ref = w_base.clone().requires_grad_(True)
            c_ref, l1_ref, l2_ref = fused_chunked_main_mtp_combined_linear_cross_entropy(
                h1_ref, t1, h2_ref, t2, w_ref, mtp_loss_weight=0.1,
                ignore_index=-1, chunk_size=chunk, require_triton=True, fp8_mode="0",
            )
            c_ref.backward()

            get_fused_chunked_ce_stats(reset=True)
            reset_sm120_fp8_gemm_stats()
            h1_sm = h1_base.clone().requires_grad_(True)
            h2_sm = h2_base.clone().requires_grad_(True)
            w_sm = w_base.clone().requires_grad_(True)
            c_sm, l1_sm, l2_sm = fused_chunked_main_mtp_combined_linear_cross_entropy(
                h1_sm, t1, h2_sm, t2, w_sm, mtp_loss_weight=0.1,
                ignore_index=-1, chunk_size=chunk, require_triton=True, fp8_mode="hybrid", require_fp8=True,
            )
            c_sm.backward()
            ce_stats = get_fused_chunked_ce_stats(reset=False)
            gemm_stats = get_sm120_fp8_gemm_stats(reset=False)
            res["ce_e2e"][label] = {
                "loss_abs_diff": abs(float(c_sm.item()) - float(c_ref.item())),
                "dh1": _metrics(h1_sm.grad, h1_ref.grad),
                "dh2": _metrics(h2_sm.grad, h2_ref.grad),
                "dw": _metrics(w_sm.grad, w_ref.grad),
                "sm120_fp8_dgrad_hits": int(ce_stats["sm120_fp8_dgrad_hits"]),
                "sm120_fp8_wgrad_hits": int(ce_stats["sm120_fp8_wgrad_hits"]),
                "sm120_fp8_fallback_hits": int(ce_stats["sm120_fp8_fallback_hits"]),
                "gemm_ce_dgrad_hits": int(gemm_stats["ce_dgrad_hits"]),
                "gemm_ce_wgrad_hits": int(gemm_stats["ce_wgrad_hits"]),
            }
    return res


def _bench_all() -> dict[str, Any]:
    bench: dict[str, Any] = {"p1a_mlp": {}, "p1b_ce_gemm": {}, "p1b_ce_e2e": {}}
    torch.manual_seed(5090)

    # =========================================================================
    # P1a MLP Forward & Backward micro-bench at exact 5090 shape: M=16384, C=1280, H=5120
    # =========================================================================
    M, C, H = 16384, 1280, 5120
    a_q, sa = quantize_e4m3_per_tensor(torch.randn(M, C, device="cuda") * 0.6, max_val=14.0)
    b_q, sb = quantize_e4m3_per_tensor(torch.randn(H, C, device="cuda") * 0.4, max_val=14.0)
    sa_t = torch.tensor([sa], device="cuda", dtype=torch.float32)
    sb_t = torch.tensor([sb], device="cuda", dtype=torch.float32)
    sc_t = torch.tensor([2.5], device="cuda", dtype=torch.float32)
    amax_t = torch.zeros((1,), device="cuda", dtype=torch.float32)
    act_row = torch.empty((M, H), device="cuda", dtype=torch.float8_e4m3fn)
    fc1_q = torch.empty((M, H), device="cuda", dtype=torch.float8_e4m3fn)
    fc1_sc = torch.empty((H // 128, M), device="cuda", dtype=torch.float32)
    fc1_bf16_buf = torch.empty((M, H), device="cuda", dtype=torch.bfloat16)

    for tile_name, tile_id in (("t0_96x128", TILE_96x128_4W_TMA), ("t2_128x128", TILE_128x128_BK128_S2_TMA)):
        def _unfused_fwd(tid=tile_id):
            fp8_sm120_gemm_tn_devscale(
                a_q, b_q, sa_t, sb_t, out=fc1_bf16_buf, mode=MODE_P8_K256, tile=tid
            )
            _compressed_mlp_silu_quant_fwd_kernel[(triton.cdiv(M, 16), H // 128)](
                fc1_bf16_buf, sc_t, amax_t.view(torch.int32), fc1_q, fc1_sc, act_row,
                M, N=H, BM=16, BN=128, GROUP_M=1, SAVE_FC1_COMP=True, USE_CG_AMAX=True, num_warps=4,
            )

        def _fused_fwd(tid=tile_id):
            fp8_sm120_mlp_fc1_silu_quant(
                a_q, b_q, sa_t, sb_t, sc_t, amax_t,
                act_e4m3_out=act_row, fc1_e4m3_out=fc1_q, fc1_scale_out=fc1_sc,
                mode=MODE_P8_K256, tile=tid, save_fc1_comp=True,
            )

        r_fwd = _bench_interleaved_pair(_unfused_fwd, _fused_fwd, warmup=8, iters=24)
        r_fwd["proj_64k_256calls_saved_ms_norm2743"] = r_fwd["saved_ms_norm2743"] * 256.0
        bench["p1a_mlp"][f"fc1_fwd_{tile_name}"] = r_fwd

    # Populate valid compressed fc1 for bwd benchmark
    fp8_sm120_mlp_fc1_silu_quant(
        a_q, b_q, sa_t, sb_t, sc_t, amax_t,
        act_e4m3_out=act_row, fc1_e4m3_out=fc1_q, fc1_scale_out=fc1_sc,
        mode=MODE_P8_K256, tile=TILE_96x128_4W_TMA, save_fc1_comp=True,
    )
    act_col = torch.empty((H, M), device="cuda", dtype=torch.float8_e4m3fn)
    dfc1_row = torch.empty((M, H), device="cuda", dtype=torch.float8_e4m3fn)
    dfc1_col = torch.empty((H, M), device="cuda", dtype=torch.float8_e4m3fn)

    for tile_name, tile_id in (("t0_96x128", TILE_96x128_4W_TMA), ("t2_128x128", TILE_128x128_BK128_S2_TMA)):
        def _unfused_bwd(tid=tile_id):
            fp8_sm120_gemm_tn_devscale(
                a_q, b_q, sa_t, sb_t, out=fc1_bf16_buf, mode=MODE_P8_K256, tile=tid
            )
            _compressed_mlp_dsilu_recomp_bwd_kernel[(triton.cdiv(M, 32), triton.cdiv(H, 128))](
                fc1_bf16_buf, fc1_q, fc1_sc, sc_t, sc_t, amax_t.view(torch.int32),
                act_col, dfc1_row, dfc1_col,
                M, N=H, BM=32, BN=128, DFC1_MAX_VAL=448.0,
                COMPUTE_ACT_COL=True, COMPUTE_DFC1_ROW=True, COMPUTE_DFC1_COL=True,
                USE_CG_AMAX=True, num_warps=8, num_stages=1,
            )

        def _fused_bwd(tid=tile_id):
            fp8_sm120_mlp_fc2_dgrad_dsilu_quant(
                a_q, b_q, sa_t, sb_t, fc1_q, fc1_sc,
                fc2_in_scale=sc_t, fc1_go_scale=sc_t, fc1_go_amax=amax_t,
                act_col_out=act_col, dfc1_row_out=dfc1_row, dfc1_col_out=dfc1_col,
                mode=MODE_P8_K256, tile=tid, a_e5m2=False, dfc1_is_e5m2=False,
            )

        r_bwd = _bench_interleaved_pair(_unfused_bwd, _fused_bwd, warmup=8, iters=24)
        r_bwd["proj_64k_256calls_saved_ms_norm2743"] = r_bwd["saved_ms_norm2743"] * 256.0
        bench["p1a_mlp"][f"fc2_bwd_{tile_name}"] = r_bwd

    del fc1_bf16_buf, act_row, fc1_q, fc1_sc, act_col, dfc1_row, dfc1_col
    torch.cuda.empty_cache()

    # =========================================================================
    # P1b CE GEMM micro-bench: dgrad [2048, 1280, 65536] & wgrad [65536, 1280, 2048]
    # =========================================================================
    V, D, CH = 65536, 1280, 2048
    drow_e5, sd = _quantize_e5m2(torch.randn(CH, V, device="cuda") * 0.01, max_val=16.0)
    wcol_e4, sw = quantize_e4m3_per_tensor(torch.randn(D, V, device="cuda") * 0.4, max_val=14.0)
    dcol_e5 = torch.randn(V, CH, device="cuda").clamp(-16.0, 16.0).to(torch.float8_e5m2).contiguous()
    hcol_e4, sh = quantize_e4m3_per_tensor(torch.randn(D, CH, device="cuda") * 0.5, max_val=14.0)
    sd_t = torch.tensor([sd], device="cuda", dtype=torch.float32)
    sw_t = torch.tensor([sw], device="cuda", dtype=torch.float32)
    sh_t = torch.tensor([sh], device="cuda", dtype=torch.float32)
    dh_out = torch.empty((CH, D), device="cuda", dtype=torch.bfloat16)
    dw_out = torch.empty((V, D), device="cuda", dtype=torch.bfloat16)
    drow_bf16 = torch.randn(CH, V, device="cuda", dtype=torch.bfloat16)
    w_bf16 = torch.randn(V, D, device="cuda", dtype=torch.bfloat16)
    h_bf16 = torch.randn(CH, D, device="cuda", dtype=torch.bfloat16)

    for tile_name, tile_id in (("t0_96x128", TILE_96x128_4W_TMA), ("t2_128x128", TILE_128x128_BK128_S2_TMA)):
        r_dg = _bench_interleaved_pair(
            lambda: torch.mm(drow_bf16, w_bf16, out=dh_out),
            lambda tid=tile_id: fp8_sm120_gemm_tn_devscale(
                drow_e5, wcol_e4, sd_t, sw_t, out=dh_out, mode=MODE_P8_K256, tile=tid,
                accumulate=False, a_e5m2=True, b_e5m2=False,
            ),
            warmup=6,
            iters=20,
        )
        flops_dg = 2.0 * CH * D * V
        r_dg["sm120_tflops_raw"] = flops_dg / (r_dg["b_ms"] * 1e9)
        r_dg["sm120_tflops_norm2743"] = flops_dg / (r_dg["b_ms_norm2743"] * 1e9)
        bench["p1b_ce_gemm"][f"dgrad_2048x1280x65536_{tile_name}"] = r_dg

        r_wg = _bench_interleaved_pair(
            lambda: torch.mm(drow_bf16.t(), h_bf16, out=dw_out),
            lambda tid=tile_id: fp8_sm120_gemm_tn_devscale(
                dcol_e5, hcol_e4, sd_t, sh_t, out=dw_out, mode=MODE_P8_K256, tile=tid,
                accumulate=True, a_e5m2=True, b_e5m2=False,
            ),
            warmup=6,
            iters=20,
        )
        flops_wg = 2.0 * V * D * CH
        r_wg["sm120_tflops_raw"] = flops_wg / (r_wg["b_ms"] * 1e9)
        r_wg["sm120_tflops_norm2743"] = flops_wg / (r_wg["b_ms_norm2743"] * 1e9)
        bench["p1b_ce_gemm"][f"wgrad_65536x1280x2048_{tile_name}"] = r_wg

    del drow_e5, wcol_e4, dcol_e5, hcol_e4, drow_bf16, w_bf16, h_bf16, dh_out, dw_out
    torch.cuda.empty_cache()

    # =========================================================================
    # P1b Full Dual Main+MTP Combined CE E2E (N=16384, V=65536, D=1280, chunk=2048)
    # =========================================================================
    N_ce = 16384
    h1 = (torch.randn(N_ce, D, device="cuda", dtype=torch.bfloat16) * 0.5).requires_grad_(True)
    h2 = (torch.randn(N_ce, D, device="cuda", dtype=torch.bfloat16) * 0.5).requires_grad_(True)
    w = (torch.randn(V, D, device="cuda", dtype=torch.bfloat16) * 0.04).requires_grad_(True)
    t1 = torch.randint(0, V, (N_ce,), device="cuda", dtype=torch.int64)
    t2 = torch.randint(0, V, (N_ce,), device="cuda", dtype=torch.int64)

    def _run_dual_ce(sm120_on: bool, fp8_mode: str = "hybrid"):
        os.environ["SM120_FP8_CE"] = "1" if sm120_on else "0"
        os.environ["SM120_REQUIRE_FP8_CE"] = "1" if sm120_on else "0"
        os.environ["SM120_FP8_GEMM"] = "all"
        os.environ["SM120_FP8_GEMM_MODE"] = "p8_k256"
        os.environ["SM120_FP8_GEMM_TILE"] = "auto"
        h1.grad = h2.grad = w.grad = None
        c, _, _ = fused_chunked_main_mtp_combined_linear_cross_entropy(
            h1, t1, h2, t2, w, mtp_loss_weight=0.1, ignore_index=-1,
            chunk_size=2048, require_triton=True, fp8_mode=fp8_mode,
            require_fp8=(fp8_mode != "0"),
        )
        c.backward()

    if TE_FP8_CE_HELPERS_OK:
        r_vs_te = _bench_interleaved_pair(
            lambda: _run_dual_ce(False, "hybrid"),
            lambda: _run_dual_ce(True, "hybrid"),
            warmup=3,
            iters=10,
        )
        r_vs_te["proj_64k_4chunks_saved_ms_norm2743"] = r_vs_te["saved_ms_norm2743"] * 4.0
        bench["p1b_ce_e2e"]["dual_ce_te_hybrid_vs_sm120_hybrid_16k"] = r_vs_te
    else:
        print("[M3] TE_FP8_CE_HELPERS_OK=False; skipping TE hybrid CE comparison.")

    r_vs_bf16 = _bench_interleaved_pair(
        lambda: _run_dual_ce(False, "0"),
        lambda: _run_dual_ce(True, "hybrid"),
        warmup=3,
        iters=10,
    )
    r_vs_bf16["proj_64k_4chunks_saved_ms_norm2743"] = r_vs_bf16["saved_ms_norm2743"] * 4.0
    bench["p1b_ce_e2e"]["dual_ce_bf16_vs_sm120_hybrid_16k"] = r_vs_bf16

    # Also test full wired FusedRMSNormSiLUMLP forward+backward when TE is installed!
    if TE_FP8_CE_HELPERS_OK:
        try:
            from transformer_engine.common.recipe import DelayedScaling, Format  # type: ignore[import-not-found]
            from speed.fp8.compressed_mlp import get_compressed_mlp_stats
            from speed.fp8.modules import FusedRMSNormSiLUMLP
            from speed.fp8.runtime import (
                configure_fp8_runtime,
                reset_fp8_runtime_state,
                te_fp8_autocast_context,
            )

            os.environ["FP8_ENABLED"] = "1"
            os.environ["SM120_FP8_GEMM"] = "all"
            os.environ["SM120_FP8_GEMM_MODE"] = "p8_k256"
            os.environ["SM120_FP8_GEMM_TILE"] = "auto"
            os.environ["FP8_MLP_COMPRESS_ACT"] = "1"
            os.environ["FP8_MLP_FUSE_RESIDUAL_ADD"] = "1"
            os.environ["FP8_MLP_FUSE_RESIDUAL_OUT"] = "1"
            os.environ["FP8_REQUIRE_COMPRESSED_MLP"] = "1"
            recipe = DelayedScaling(
                fp8_format=Format.E4M3, margin=5, amax_history_len=16, amax_compute_algo="max"
            )
            configure_fp8_runtime(enabled=True, recipe=recipe, cache_weights=False)
            mod_a = FusedRMSNormSiLUMLP(1280, 5120, bias=False).to(device="cuda", dtype=torch.bfloat16)
            mod_b = FusedRMSNormSiLUMLP(1280, 5120, bias=False).to(device="cuda", dtype=torch.bfloat16)
            mod_b.load_state_dict(mod_a.state_dict())
            x_in = torch.randn(1, 16384, 1280, device="cuda", dtype=torch.bfloat16) * 0.5
            d_in = torch.randn(1, 16384, 1280, device="cuda", dtype=torch.bfloat16) * 0.5
            dy_in = torch.randn(1, 16384, 1280, device="cuda", dtype=torch.bfloat16) * 0.2

            def _run_te_mlp(mod, epilogue_on: bool):
                os.environ["SM120_FP8_MLP_EPILOGUE"] = "1" if epilogue_on else "0"
                os.environ["SM120_REQUIRE_FP8_MLP_EPILOGUE"] = "1" if epilogue_on else "0"
                x_t = x_in.detach().requires_grad_(True)
                d_t = d_in.detach().requires_grad_(True)
                for p in mod.parameters():
                    p.grad = None
                with te_fp8_autocast_context():
                    y = mod.forward_residual(x_t, d_t)
                    y.backward(dy_in)
                return y, x_t.grad, mod.fc1_weight.grad, mod.fc2_weight.grad

            # Warmup 2 steps so DelayedScaling scales settle identically
            for _ in range(2):
                _run_te_mlp(mod_a, False)
                _run_te_mlp(mod_b, True)
            get_compressed_mlp_stats(reset=True)
            ya, dxa, dw1a, dw2a = _run_te_mlp(mod_a, False)
            yb, dxb, dw1b, dw2b = _run_te_mlp(mod_b, True)
            mlp_st = get_compressed_mlp_stats(reset=False)
            bench["p1a_mlp"]["wired_e2e_parity"] = {
                "y": _metrics(yb, ya),
                "dx": _metrics(dxb, dxa),
                "dw1": _metrics(dw1b, dw1a),
                "dw2": _metrics(dw2b, dw2a),
                "sm120_fc1_fused_hits": int(mlp_st["sm120_fc1_fused_hits"]),
                "sm120_fc2_dgrad_fused_hits": int(mlp_st["sm120_fc2_dgrad_fused_hits"]),
                "sm120_epilogue_fallback_hits": int(mlp_st["sm120_epilogue_fallback_hits"]),
            }
            r_mlp_e2e = _bench_interleaved_pair(
                lambda: _run_te_mlp(mod_a, False),
                lambda: _run_te_mlp(mod_b, True),
                warmup=4,
                iters=12,
            )
            r_mlp_e2e["proj_64k_256calls_saved_ms_norm2743"] = r_mlp_e2e["saved_ms_norm2743"] * 256.0
            bench["p1a_mlp"]["wired_compressed_mlp_fwd_bwd_16k"] = r_mlp_e2e
            reset_fp8_runtime_state()
        except Exception as exc:
            bench["p1a_mlp"]["wired_e2e_error"] = repr(exc)

    return bench


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sanitizer-smoke", action="store_true")
    parser.add_argument("--force-rebuild", action="store_true")
    parser.add_argument("--out-json", type=str, default="runs/sm120_m3_gate1/report.json")
    parser.add_argument("--out-res", type=str, default="runs/sm120_m3_gate1/res_usage.txt")
    args = parser.parse_args()

    if args.sanitizer_smoke:
        _run_sanitizer_smoke()
        return

    out_json = Path(args.out_json)
    out_res = Path(args.out_res)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_res.parent.mkdir(parents=True, exist_ok=True)

    print("[M3] Compiling/loading fp8_sm120_gemm extension...")
    load_fp8_sm120_ext(force_rebuild=args.force_rebuild, ptxas_verbose=args.force_rebuild)
    lib_path = get_fp8_sm120_lib_path()
    assert lib_path is not None
    print(f"[M3] Loaded {lib_path}")

    print("[M3] Auditing SASS & resource usage via cuobjdump...")
    sass_audit, res_txt = _audit_cuobjdump(lib_path)
    out_res.write_text(res_txt, encoding="utf-8")
    print(f"[M3] Audited {len(sass_audit['kernels'])} kernels, total_spills={sass_audit['total_spills']}")

    print("[M3] Running P1a Gate-1 numerical parity...")
    p1a_parity = _verify_p1a_parity()

    print("[M3] Running P1b Gate-1 numerical parity...")
    p1b_parity = _verify_p1b_parity()

    print("[M3] Running RTX 5090 bidirectional interleaved micro-benchmarks...")
    bench = _bench_all()

    report = {
        "gpu": torch.cuda.get_device_name(0),
        "capability": list(torch.cuda.get_device_capability(0)),
        "sass_audit": sass_audit,
        "p1a_parity": p1a_parity,
        "p1b_parity": p1b_parity,
        "bench": bench,
    }
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[M3] Saved full report -> {out_json}")

    # Strict Gate-1 & Zero-Spill assertions AFTER saving JSON
    failures: list[str] = []
    if sass_audit["total_spills"] != 0:
        spilled = {k: v["spills"] for k, v in sass_audit["kernels"].items() if v["spills"] > 0}
        failures.append(f"SASS spills detected: {spilled}")

    for label, m in p1a_parity["fc1_fwd"].items():
        if m["act_e4m3"]["nan_inf"] > 0 or m["fc1_deq"]["nan_inf"] > 0:
            failures.append(f"p1a_fwd {label} NaN/Inf")
        if m["act_e4m3"]["cos_sim"] < 0.9995 or m["fc1_deq"]["cos_sim"] < 0.9995:
            failures.append(f"p1a_fwd {label} low cos: {m}")
        if m["amax_rel_err"] > 2e-3:
            failures.append(f"p1a_fwd {label} amax_rel_err={m['amax_rel_err']}")
        if not m["nocomp_exact_match"] or not m["nocomp_amax_match"]:
            failures.append(f"p1a_fwd {label} nocomp mismatch")

    for label, m in p1a_parity["fc2_bwd"].items():
        if m["act_col"]["nan_inf"] > 0 or m["dfc1_row"]["nan_inf"] > 0 or m["dfc1_col"]["nan_inf"] > 0:
            failures.append(f"p1a_bwd {label} NaN/Inf")
        if m["act_col"]["cos_sim"] < 0.9998 or m["dfc1_row"]["cos_sim"] < 0.9995 or m["dfc1_col"]["cos_sim"] < 0.9995:
            failures.append(f"p1a_bwd {label} low cos: {m}")
        if not m["dfc1_transpose_exact"]:
            failures.append(f"p1a_bwd {label} dfc1_row.T != dfc1_col")
        if m["go_amax_rel_err"] > 2e-3:
            failures.append(f"p1a_bwd {label} go_amax_rel_err={m['go_amax_rel_err']}")

    for label, m in p1b_parity["mixed_gemm"].items():
        if m["f32"]["nan_inf"] > 0 or m["bf16_acc"]["nan_inf"] > 0:
            failures.append(f"p1b_gemm {label} NaN/Inf")
        if m["f32"]["cos_sim"] < 0.9999 or m["f32"]["rel_l2"] > 5e-3:
            failures.append(f"p1b_gemm {label} f32 mismatch: {m['f32']}")
        if m["bf16_acc"]["cos_sim"] < 0.9995:
            failures.append(f"p1b_gemm {label} bf16_acc mismatch: {m['bf16_acc']}")

    for label, m in p1b_parity["ce_e2e"].items():
        if m["loss_abs_diff"] > 1e-4:
            failures.append(f"p1b_ce {label} loss_abs_diff={m['loss_abs_diff']}")
        if m["sm120_fp8_dgrad_hits"] <= 0 or m["sm120_fp8_wgrad_hits"] <= 0 or m["sm120_fp8_fallback_hits"] != 0:
            failures.append(f"p1b_ce {label} bad counters: {m}")
        for gkey in ("dh", "dh1", "dh2", "dw"):
            if gkey in m:
                if m[gkey]["nan_inf"] > 0 or m[gkey]["cos_sim"] < 0.9990:
                    failures.append(f"p1b_ce {label} {gkey} bad parity: {m[gkey]}")

    wired_p = bench.get("p1a_mlp", {}).get("wired_e2e_parity")
    if isinstance(wired_p, dict):
        if (
            wired_p.get("sm120_fc1_fused_hits", 0) <= 0
            or wired_p.get("sm120_fc2_dgrad_fused_hits", 0) <= 0
            or wired_p.get("sm120_epilogue_fallback_hits", 1) != 0
        ):
            failures.append(f"wired_mlp_e2e bad counters: {wired_p}")
        for gkey in ("y", "dx", "dw1", "dw2"):
            gm = wired_p.get(gkey, {})
            if gm.get("nan_inf", 1) > 0 or gm.get("cos_sim", 0.0) < 0.9990:
                failures.append(f"wired_mlp_e2e {gkey} bad parity: {gm}")
    elif "wired_e2e_error" in bench.get("p1a_mlp", {}):
        failures.append(f"wired_mlp_e2e raised: {bench['p1a_mlp']['wired_e2e_error']}")

    print("\n=== M3 BENCHMARK SUMMARY ===")
    for grp, entries in bench.items():
        for k, v in entries.items():
            if not isinstance(v, dict) or "a_ms" not in v:
                print(f"  {grp}/{k}: {v}")
                continue
            print(
                f"  {grp}/{k}: A={v['a_ms']:.3f}ms B={v['b_ms']:.3f}ms "
                f"speedup={v['speedup_raw']:.3f}x saved_norm2743={v['saved_ms_norm2743']:+.3f}ms "
                f"({v['sm_mhz']:.0f}MHz {v['power_w']:.0f}W {v['temp_c']:.0f}C)"
            )

    if failures:
        print("\n[M3 FAILURES]")
        for f in failures:
            print("  -", f)
        sys.exit(1)
    print("\n[M3 ALL GATE-1 + ZERO-SPILL CHECKS PASSED]")


if __name__ == "__main__":
    main()
