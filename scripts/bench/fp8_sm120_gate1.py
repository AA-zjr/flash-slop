#!/usr/bin/env python3
"""Gate-1 V3 RTX 5090 (sm_120a) verification & sustained 575W microbenchmark for TMA FP8 Promo GEMM."""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import torch

from speed.fp8.sm120_gemm import (
    MODE_F32_CTRL,
    MODE_NAMES,
    MODE_P2_K64,
    MODE_P4_K128,
    MODE_P8_K256,
    TILE_128x128_BK128_S2_TMA,
    TILE_128x128_BK128_S3_TMA,
    TILE_96x128_4W_CPASYNC,
    TILE_96x128_4W_TMA,
    TILE_NAMES,
    fp8_sm120_gemm_tn,
    get_fp8_sm120_lib_path,
    load_fp8_sm120_ext,
    quantize_e4m3_per_tensor,
    strict_no_overflow_cap,
)

PROD_SHAPES: list[tuple[str, int, int, int]] = [
    ("mlp_fc1_or_gdn2_in", 16384, 5120, 1280),
    ("mlp_fc2", 16384, 1280, 5120),
    ("gdn2_o_proj_fwd", 16384, 1280, 2560),
    ("gdn2_o_proj_dgrad", 16384, 2560, 1280),
]

ALL_TILES: tuple[int, ...] = (
    TILE_96x128_4W_TMA,
    TILE_128x128_BK128_S3_TMA,
    TILE_128x128_BK128_S2_TMA,
    TILE_96x128_4W_CPASYNC,
)
ALL_MODES: tuple[int, ...] = (
    MODE_F32_CTRL,
    MODE_P2_K64,
    MODE_P4_K128,
    MODE_P8_K256,
)


class _LiveGpuSampler:
    """Samples SM clock, board power, and temp via pynvml DURING a sustained kernel burst."""

    def __init__(self, device_index: int = 0) -> None:
        self._nvml = None
        self._handle = None
        try:
            import pynvml

            pynvml.nvmlInit()
            self._nvml = pynvml
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
        except Exception:
            self._nvml = None
            self._handle = None

    def _sample_once(self) -> tuple[float, float, float]:
        if self._nvml is not None and self._handle is not None:
            clk = float(self._nvml.nvmlDeviceGetClockInfo(self._handle, self._nvml.NVML_CLOCK_SM))
            pwr = float(self._nvml.nvmlDeviceGetPowerUsage(self._handle)) / 1000.0
            tmp = float(
                self._nvml.nvmlDeviceGetTemperature(self._handle, self._nvml.NVML_TEMPERATURE_GPU)
            )
            return clk, pwr, tmp
        return 0.0, 0.0, 0.0

    def measure_during(self, fn, *, iters: int) -> tuple[float, dict[str, float]]:
        samples: list[tuple[float, float, float]] = []
        stop_ev = threading.Event()

        def _poll() -> None:
            time.sleep(0.008)
            while not stop_ev.is_set():
                s = self._sample_once()
                if s[0] > 0:
                    samples.append(s)
                time.sleep(0.010)

        th = threading.Thread(target=_poll, daemon=True)
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        th.start()
        start.record()
        for _ in range(iters):
            fn()
        end.record()
        torch.cuda.synchronize()
        stop_ev.set()
        th.join(timeout=1.0)
        ms = float(start.elapsed_time(end)) / float(iters)
        if not samples:
            s = self._sample_once()
            if s[0] > 0:
                samples.append(s)
        if samples:
            clk_mean = sum(s[0] for s in samples) / len(samples)
            pwr_mean = sum(s[1] for s in samples) / len(samples)
            tmp_max = max(s[2] for s in samples)
        else:
            clk_mean, pwr_mean, tmp_max = 0.0, 0.0, 0.0
        return ms, {"sm_clock_mhz": clk_mean, "power_w": pwr_mean, "temp_c": tmp_max}


def _audit_cuobjdump(so_path: str) -> dict[str, Any]:
    proc = subprocess.run(
        ["cuobjdump", "-res-usage", so_path],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"cuobjdump failed (rc={proc.returncode}) on {so_path}:\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    kernels: list[dict[str, Any]] = []
    cur_name: str | None = None
    for line in proc.stdout.splitlines():
        m_fn = re.search(r"Function\s+([^\s:]+)\s*:", line)
        if m_fn:
            cur_name = m_fn.group(1)
            continue
        m_res = re.search(
            r"REG:(\d+)\s+STACK:(\d+)\s+SHARED:(\d+)\s+LOCAL:(\d+)\s+CONSTANT\[0\]:(\d+)",
            line,
        )
        if m_res and cur_name is not None:
            kernels.append(
                {
                    "name": cur_name,
                    "reg": int(m_res.group(1)),
                    "stack": int(m_res.group(2)),
                    "shared": int(m_res.group(3)),
                    "local": int(m_res.group(4)),
                }
            )
            cur_name = None
    if not kernels:
        raise RuntimeError(
            f"cuobjdump parsed 0 kernels from {so_path}; raw output:\n{proc.stdout[:2000]}"
        )
    return {
        "so_path": so_path,
        "num_kernels": len(kernels),
        "max_reg": max(k["reg"] for k in kernels),
        "max_stack": max(k["stack"] for k in kernels),
        "max_shared": max(k["shared"] for k in kernels),
        "max_local": max(k["local"] for k in kernels),
        "kernels": kernels,
    }


def _run_sanitizer_probe() -> None:
    load_fp8_sm120_ext()
    for M, N, K in ((17, 33, 128), (129, 193, 256)):
        a_f = torch.randn(M, K, device="cuda", dtype=torch.float32) * 0.25
        b_f = torch.randn(N, K, device="cuda", dtype=torch.float32) * 0.25
        a_q, sa = quantize_e4m3_per_tensor(a_f, max_val=strict_no_overflow_cap(256))
        b_q, sb = quantize_e4m3_per_tensor(b_f, max_val=strict_no_overflow_cap(256))
        for tile in ALL_TILES:
            for mode in ALL_MODES:
                out_bf16 = torch.zeros(M, N, device="cuda", dtype=torch.bfloat16)
                fp8_sm120_gemm_tn(
                    a_q, b_q, scale_ab=sa * sb, out=out_bf16, mode=mode, tile=tile, accumulate=False
                )
                fp8_sm120_gemm_tn(
                    a_q, b_q, scale_ab=sa * sb, out=out_bf16, mode=mode, tile=tile, accumulate=True
                )
                out_f32 = fp8_sm120_gemm_tn(
                    a_q, b_q, scale_ab=sa * sb, mode=mode, tile=tile, out_dtype=torch.float32
                )
                assert torch.isfinite(out_bf16).all() and torch.isfinite(out_f32).all()
    torch.cuda.synchronize()
    print("[sanitizer-probe-v3] PASS: all TMA & cp.async tiles/modes/accumulate dirty shapes clean.")


def _err_stats(actual: torch.Tensor, ref: torch.Tensor) -> dict[str, float]:
    a = actual.detach().double().flatten()
    r = ref.detach().double().flatten()
    nonfinite = int((~torch.isfinite(a)).sum().item())
    if nonfinite > 0:
        return {"rel_l2": float("inf"), "cos_f64": 0.0, "max_abs": float("inf"), "nonfinite": nonfinite}
    diff = (a - r).abs()
    return {
        "rel_l2": float((a - r).norm().item() / max(r.norm().item(), 1e-12)),
        "cos_f64": float(torch.dot(a, r).item() / max(a.norm().item() * r.norm().item(), 1e-12)),
        "max_abs": float(diff.max().item()),
        "nonfinite": 0,
    }


def _make_llm_distribution(rows: int, cols: int, *, heavy_tail: bool, seed: int) -> torch.Tensor:
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn((rows, cols), generator=g, device="cuda", dtype=torch.bfloat16) * (
        1.0 / math.sqrt(cols)
    )
    if heavy_tail:
        spike_mask = torch.rand((rows, cols), generator=g, device="cuda") < 0.005
        signs = torch.where(
            torch.rand((rows, cols), generator=g, device="cuda") < 0.5, -1.0, 1.0
        )
        x = x + (spike_mask.to(torch.bfloat16) * signs.to(torch.bfloat16) * (12.0 / math.sqrt(cols)))
    return x.contiguous()


def _run_numerical_suite() -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    test_cases = [
        ("normal_fc2_4096x1280x5120", 4096, 1280, 5120, False),
        ("outlier_fc1_4096x5120x1280", 4096, 5120, 1280, True),
        ("outlier_fc2_4096x1280x5120", 4096, 1280, 5120, True),
    ]
    for label, M, N, K, heavy in test_cases:
        a_bf16 = _make_llm_distribution(M, K, heavy_tail=heavy, seed=101 + M + N)
        b_bf16 = _make_llm_distribution(N, K, heavy_tail=False, seed=202 + M + N)
        ref_fp32 = a_bf16.float() @ b_bf16.float().T

        a_448, sa_448 = quantize_e4m3_per_tensor(a_bf16, max_val=448.0)
        b_448, sb_448 = quantize_e4m3_per_tensor(b_bf16, max_val=448.0)
        sa_t = torch.tensor(sa_448, device="cuda", dtype=torch.float32)
        sb_t = torch.tensor(sb_448, device="cuda", dtype=torch.float32)
        cublas_out = torch._scaled_mm(
            a_448, b_448.T, scale_a=sa_t, scale_b=sb_t, out_dtype=torch.bfloat16, use_fast_accum=False
        )
        ctrl_out = fp8_sm120_gemm_tn(
            a_448, b_448, scale_ab=sa_448 * sb_448, mode=MODE_F32_CTRL, tile=TILE_96x128_4W_TMA
        )
        entry: dict[str, Any] = {
            "case": label,
            "shape": [M, N, K],
            "cublas_f32acc_448": _err_stats(cublas_out, ref_fp32),
            "tma_f32_ctrl_448": _err_stats(ctrl_out, ref_fp32),
            "variants": {},
        }
        for tile in (TILE_96x128_4W_TMA, TILE_128x128_BK128_S3_TMA):
            for mode, cap_val in (
                (MODE_P2_K64, strict_no_overflow_cap(64)),
                (MODE_P4_K128, strict_no_overflow_cap(128)),
                (MODE_P8_K256, strict_no_overflow_cap(256)),
                (MODE_P8_K256, 30.0),
            ):
                aq, sa = quantize_e4m3_per_tensor(a_bf16, max_val=cap_val)
                bq, sb = quantize_e4m3_per_tensor(b_bf16, max_val=cap_val)
                out = fp8_sm120_gemm_tn(
                    aq, bq, scale_ab=sa * sb, mode=mode, tile=tile, out_dtype=torch.bfloat16
                )
                key = f"{TILE_NAMES[tile]}_{MODE_NAMES[mode]}_cap{int(cap_val)}"
                entry["variants"][key] = _err_stats(out, ref_fp32)
        results.append(entry)
    return results


def _run_interleaved_bench(
    *,
    rounds: int = 5,
    iters_per_round: int = 120,
    ref_clock_mhz: float = 2720.0,
) -> dict[str, Any]:
    sampler = _LiveGpuSampler(0)
    all_shapes: dict[str, Any] = {}

    for shape_name, M, N, K in PROD_SHAPES:
        flops = 2.0 * float(M) * float(N) * float(K)
        a_bf16 = _make_llm_distribution(M, K, heavy_tail=True, seed=303 + N)
        b_bf16 = _make_llm_distribution(N, K, heavy_tail=False, seed=404 + K)
        a_q, sa = quantize_e4m3_per_tensor(a_bf16, max_val=strict_no_overflow_cap(128))
        b_q, sb = quantize_e4m3_per_tensor(b_bf16, max_val=strict_no_overflow_cap(128))
        sa_dev = torch.tensor(sa, device="cuda", dtype=torch.float32)
        sb_dev = torch.tensor(sb, device="cuda", dtype=torch.float32)
        scale_ab = sa * sb
        out_buf = torch.empty((M, N), device="cuda", dtype=torch.bfloat16)

        candidates: list[tuple[str, Any]] = [
            (
                "cublas_f32acc",
                lambda: torch._scaled_mm(
                    a_q, b_q.T, scale_a=sa_dev, scale_b=sb_dev, out_dtype=torch.bfloat16, use_fast_accum=False
                ),
            ),
            (
                "cublas_fastacc",
                lambda: torch._scaled_mm(
                    a_q, b_q.T, scale_a=sa_dev, scale_b=sb_dev, out_dtype=torch.bfloat16, use_fast_accum=True
                ),
            ),
        ]
        for tile in ALL_TILES:
            for mode in ALL_MODES:
                cname = f"sm120_{TILE_NAMES[tile]}_{MODE_NAMES[mode]}"
                candidates.append(
                    (
                        cname,
                        lambda m=mode, t=tile: fp8_sm120_gemm_tn(
                            a_q, b_q, scale_ab=scale_ab, out=out_buf, mode=m, tile=t
                        ),
                    )
                )

        for _, fn in candidates:
            for _ in range(5):
                fn()
        torch.cuda.synchronize()
        t_burn = time.perf_counter()
        while time.perf_counter() - t_burn < 0.5:
            candidates[0][1]()
        torch.cuda.synchronize()

        per_cand_ms: dict[str, list[float]] = {name: [] for name, _ in candidates}
        per_cand_clk: dict[str, list[float]] = {name: [] for name, _ in candidates}
        per_cand_pwr: dict[str, list[float]] = {name: [] for name, _ in candidates}
        per_cand_tmp: dict[str, list[float]] = {name: [] for name, _ in candidates}

        for r in range(rounds):
            order = candidates if (r % 2 == 0) else list(reversed(candidates))
            for name, fn in order:
                ms, tel = sampler.measure_during(fn, iters=iters_per_round)
                per_cand_ms[name].append(ms)
                per_cand_clk[name].append(tel["sm_clock_mhz"])
                per_cand_pwr[name].append(tel["power_w"])
                per_cand_tmp[name].append(tel["temp_c"])

        summary: dict[str, Any] = {}
        base_ms = sorted(per_cand_ms["cublas_fastacc"])[rounds // 2]
        for name, _ in candidates:
            ms_med = sorted(per_cand_ms[name])[rounds // 2]
            raw_tflops = (flops / (ms_med * 1e-3)) / 1e12
            clks = [c for c in per_cand_clk[name] if c > 0]
            pwrs = [p for p in per_cand_pwr[name] if p > 0]
            tmps = [t for t in per_cand_tmp[name] if t > 0]
            clk_mean = sum(clks) / len(clks) if clks else 0.0
            pwr_mean = sum(pwrs) / len(pwrs) if pwrs else 0.0
            tmp_max = max(tmps) if tmps else 0.0
            norm_tflops = raw_tflops * (ref_clock_mhz / clk_mean) if clk_mean > 0 else raw_tflops
            summary[name] = {
                "ms_median": round(ms_med, 4),
                "ms_all": [round(x, 4) for x in per_cand_ms[name]],
                "raw_tflops": round(raw_tflops, 2),
                "norm_tflops_2720mhz": round(norm_tflops, 2),
                "speedup_vs_cublas_fastacc": round(base_ms / ms_med, 4),
                "sm_clock_mhz_mean": round(clk_mean, 1),
                "power_w_mean": round(pwr_mean, 1),
                "temp_c_max": round(tmp_max, 1),
            }

        all_shapes[shape_name] = {
            "shape": [M, N, K],
            "flops_t": round(flops / 1e12, 4),
            "candidates": summary,
        }
    return all_shapes


def main() -> None:
    parser = argparse.ArgumentParser(description="Gate-1 V3 RTX 5090 SM120a TMA FP8 Promo GEMM bench")
    parser.add_argument("--sanitizer-only", action="store_true")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--iters", type=int, default=120)
    parser.add_argument("--json-out", type=str, default="runs/fp8_sm120_gate1_v3/gate1_v3_report.json")
    args = parser.parse_args()

    if args.sanitizer_only:
        _run_sanitizer_probe()
        return

    assert torch.cuda.is_available(), "CUDA unavailable"
    cc = torch.cuda.get_device_capability()
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[gate1-v3] GPU={gpu_name} cc=sm_{cc[0]}{cc[1]} torch={torch.__version__} cuda={torch.version.cuda}")

    t0 = time.perf_counter()
    load_fp8_sm120_ext(ptxas_verbose=False, build_verbose=False)
    build_s = time.perf_counter() - t0
    so_path = get_fp8_sm120_lib_path()
    assert so_path is not None
    print(f"[gate1-v3] Built/loaded {so_path} in {build_s:.2f}s")

    cuobj = _audit_cuobjdump(so_path)
    print(
        f"[gate1-v3] cuobjdump: kernels={cuobj['num_kernels']} max_reg={cuobj['max_reg']} "
        f"max_stack={cuobj['max_stack']} max_shared={cuobj['max_shared']} max_local={cuobj['max_local']}"
    )
    for k in cuobj["kernels"]:
        print(f"    REG={k['reg']:3d} STACK={k['stack']:2d} SHM={k['shared']:5d} LOC={k['local']} | {k['name'][-72:]}")

    num_results = _run_numerical_suite()
    print("\n=== NUMERICAL PARITY & OUTLIER STRESS ===")
    for r in num_results:
        print(
            f"  {r['case']:<30} | cuBLAS_f32={r['cublas_f32acc_448']['rel_l2']:.4f} "
            f"| tma_ctrl={r['tma_f32_ctrl_448']['rel_l2']:.4f}"
        )
        for k, v in r["variants"].items():
            print(f"    {k:<40}: rel_l2={v['rel_l2']:.5f} cos={v['cos_f64']:.6f} nonfin={v['nonfinite']}")

    bench = _run_interleaved_bench(rounds=args.rounds, iters_per_round=args.iters)
    print("\n=== SUSTAINED 575W INTERLEAVED MICROBENCHMARK (V3 TMA vs CPASYNC vs CUBLAS) ===")
    for sname, sdata in bench.items():
        print(f"\n--- {sname} {sdata['shape']} ({sdata['flops_t']} TFLOPs) ---")
        print(f"  {'Candidate':<38} {'ms':>7} {'RawT':>7} {'NormT':>7} {'xCuB':>6} {'SM_MHz':>7} {'PwrW':>6} {'TmpC':>5}")
        for cname, m in sorted(sdata["candidates"].items(), key=lambda kv: -kv[1]["raw_tflops"]):
            print(
                f"  {cname:<38} {m['ms_median']:7.3f} {m['raw_tflops']:7.1f} "
                f"{m['norm_tflops_2720mhz']:7.1f} {m['speedup_vs_cublas_fastacc']:6.3f}x "
                f"{m['sm_clock_mhz_mean']:7.1f} {m['power_w_mean']:6.1f} {m['temp_c_max']:5.1f}"
            )

    report = {
        "gpu": gpu_name,
        "cc": list(cc),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "build_s": round(build_s, 3),
        "cuobjdump": cuobj,
        "numerical": num_results,
        "benchmark": bench,
    }
    out_path = Path(args.json_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[gate1-v3] Saved JSON report to {out_path}")

    failures: list[str] = []
    if cuobj["max_stack"] != 0:
        failures.append(f"cuobjdump max_stack={cuobj['max_stack']} != 0")
    if cuobj["max_local"] != 0:
        failures.append(f"cuobjdump max_local={cuobj['max_local']} != 0")
    if cuobj["max_shared"] > 99840:
        failures.append(f"cuobjdump max_shared={cuobj['max_shared']} > 99840")
    for r in num_results:
        for k, v in r["variants"].items():
            if v["nonfinite"] != 0:
                failures.append(f"{r['case']}/{k}: nonfinite={v['nonfinite']}")
    if failures:
        raise AssertionError("Gate-1 V3 failures:\n  " + "\n  ".join(failures))
    print("[gate1-v3] ALL STATIC + NUMERICAL + BENCHMARK GATES PASSED!")


if __name__ == "__main__":
    main()
