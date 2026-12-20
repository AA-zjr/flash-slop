#!/usr/bin/env python3
"""Gate 1 numerical parity, cuobjdump SASS/spill audit, and RTX 5090 micro-benchmark for M1 (MLA SM120 FP8 fwd)."""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from speed.mla.kernels_bshd import _run_mla_attention_fwd
from speed.mla.sm120_fp8_attn import (
    get_mla_sm120_fp8_attn_stats,
    get_mla_sm120_lib_path,
    load_mla_sm120_ext,
    run_mla_landmark_fwd_sm120_fp8,
)


def _metrics(pred: torch.Tensor, ref: torch.Tensor) -> dict[str, float]:
    p = pred.float().reshape(-1)
    r = ref.float().reshape(-1)
    diff = p - r
    rel_l2 = float(diff.norm() / r.norm().clamp_min(1e-12))
    cos = float(F.cosine_similarity(p.unsqueeze(0), r.unsqueeze(0)).item())
    max_abs = float(diff.abs().max().item())
    nan_inf = int((~torch.isfinite(p)).sum().item())
    ref_rms = float(r.pow(2).mean().sqrt().item())
    return {
        "rel_l2": rel_l2,
        "cos_sim": cos,
        "max_abs": max_abs,
        "nan_inf": nan_inf,
        "ref_rms": ref_rms,
    }


def _audit_cuobjdump(lib_path: str) -> dict[str, object]:
    out = subprocess.check_output(
        ["cuobjdump", "--dump-sass", lib_path], text=True, stderr=subprocess.STDOUT
    )
    funcs = re.split(r"(?=\tFunction\s*:)", out)
    report: dict[str, object] = {"lib_path": lib_path, "kernels": {}}
    for chunk in funcs:
        m = re.search(r"Function\s*:\s*(\S+)", chunk)
        if not m:
            continue
        name = m.group(1)
        if "mla_landmark_fwd_fp8_sm120" not in name and "mla_pack_" not in name:
            continue
        stl = len(re.findall(r"\bSTL(?:\.\w+)*\b", chunk))
        ldl = len(re.findall(r"\bLDL(?:\.\w+)*\b", chunk))
        tma = len(re.findall(r"\bUTMALDG\b", chunk))
        qmma = len(re.findall(r"\b(?:QMMA|HMMA|GMMA|MMA)\b", chunk))
        e4m3_mma = len(re.findall(r"\bQMMA\.16832\b|\bHMMA\.16832\b|E4M3", chunk))
        bar = len(re.findall(r"\bBAR\.SYNC\b", chunk))
        mufu_ex2 = len(re.findall(r"\bMUFU\.EX2\b", chunk))
        mufu_rcp = len(re.findall(r"\bMUFU\.RCP\b", chunk))
        hmnmx2 = len(re.findall(r"\bHMNMX2\b", chunk))
        total_insts = len(re.findall(r"/\*[0-9a-fA-F]+\*/", chunk))
        report["kernels"][name] = {
            "stl": stl,
            "ldl": ldl,
            "spills": stl + ldl,
            "utmaldg": tma,
            "mma_total": qmma,
            "e4m3_mma": e4m3_mma,
            "mufu_ex2": mufu_ex2,
            "mufu_rcp": mufu_rcp,
            "hmnmx2": hmnmx2,
            "bar_sync": bar,
            "total_insts": total_insts,
        }
    return report


def _make_inputs(
    B: int,
    T: int,
    H: int,
    R: int,
    L_phys: int,
    *,
    has_remote: bool,
    NP: int = 0,
    top_m: int = 32,
    poison_inactive: bool = False,
    correlated: bool = False,
    seed: int = 1234,
):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    if not correlated:
        q = torch.randn((B, T, H, 64), device="cuda", dtype=torch.bfloat16, generator=gen) * 0.9
        kv = torch.randn((B, T, H, 112), device="cuda", dtype=torch.bfloat16, generator=gen) * 0.9
        a = torch.randn((B * T, L_phys), device="cuda", dtype=torch.bfloat16, generator=gen) * 0.9
        q[:, 63::64] *= 1.3
        kv[:, 63::64, :, :48] *= 1.3
    else:
        # Topic-clustered realistic MLA Q/K/V with 5x landmark & channel outliers
        n_topics = 16
        basis_k = torch.randn((B, H, n_topics, 64), device="cuda", dtype=torch.float32, generator=gen) * 0.85
        basis_v = torch.randn((B, H, n_topics, 64), device="cuda", dtype=torch.float32, generator=gen) * 0.85
        tok_topic = torch.randint(0, n_topics, (B, H, T), device="cuda", generator=gen)
        idx_exp = tok_topic.unsqueeze(-1).expand(-1, -1, -1, 64)
        qf = torch.gather(basis_k, 2, idx_exp) + torch.randn((B, H, T, 64), device="cuda", generator=gen) * 0.45
        kf = torch.gather(basis_k, 2, idx_exp) + torch.randn((B, H, T, 64), device="cuda", generator=gen) * 0.45
        vf = torch.gather(basis_v, 2, idx_exp) + torch.randn((B, H, T, 64), device="cuda", generator=gen) * 0.45
        # Inject realistic outlier channels in V and landmark spikes in Q/K
        vf[:, :, :, [3, 17, 41]] *= 4.0
        qf[:, :, 63::64, :] *= 2.0
        kf[:, :, 63::64, :] *= 2.0
        q = qf.permute(0, 2, 1, 3).contiguous().to(torch.bfloat16)
        kv = torch.empty((B, T, H, 112), device="cuda", dtype=torch.bfloat16)
        kv[..., :48] = kf[:, :, :, :48].permute(0, 2, 1, 3).to(torch.bfloat16)
        kv[..., 48:112] = vf.permute(0, 2, 1, 3).to(torch.bfloat16)
        a = torch.randn((B * T, L_phys), device="cuda", dtype=torch.bfloat16, generator=gen) * 0.8
        a[:, 2 * R : 2 * R + 16] = kf[:, 0, :, 48:64].reshape(B * T, 16).to(torch.bfloat16)

    prefix_k = prefix_v = routes = active_mask = None
    if has_remote:
        NR = NP // 64
        NT = T // 64
        if not correlated:
            prefix_k = torch.randn((B, H, NP, 64), device="cuda", dtype=torch.bfloat16, generator=gen) * 0.9
            prefix_v = torch.randn((B, H, NP, 64), device="cuda", dtype=torch.bfloat16, generator=gen) * 0.9
        else:
            p_topic = torch.randint(0, n_topics, (B, H, NP), device="cuda", generator=gen)
            p_exp = p_topic.unsqueeze(-1).expand(-1, -1, -1, 64)
            pkf = torch.gather(basis_k, 2, p_exp) + torch.randn((B, H, NP, 64), device="cuda", generator=gen) * 0.45
            pvf = torch.gather(basis_v, 2, p_exp) + torch.randn((B, H, NP, 64), device="cuda", generator=gen) * 0.45
            pvf[:, :, :, [3, 17, 41]] *= 4.0
            pkf[:, :, 63::64, :] *= 2.0
            prefix_k = pkf.contiguous().to(torch.bfloat16)
            prefix_v = pvf.contiguous().to(torch.bfloat16)

        routes = torch.empty((B, H, NT, top_m), device="cuda", dtype=torch.int32)
        active_mask = torch.zeros((B * H, NR), device="cuda", dtype=torch.uint8)
        for bh in range(B * H):
            b_i, h_i = divmod(bh, H)
            pool_sz = max(top_m, min(NR, top_m * 4))
            perm = torch.randperm(NR, device="cuda", generator=gen)[:pool_sz]
            for qb in range(NT):
                sel = perm[torch.randperm(pool_sz, device="cuda", generator=gen)[:top_m]].sort().values
                routes[b_i, h_i, qb] = sel.to(torch.int32)
                active_mask[bh, sel] = 1
        if poison_inactive:
            for bh in range(B * H):
                b_i, h_i = divmod(bh, H)
                inact = (active_mask[bh] == 0).nonzero(as_tuple=False).reshape(-1)
                if inact.numel() > 0:
                    idx_tok = (inact[:, None] * 64 + torch.arange(64, device="cuda")[None, :]).reshape(-1)
                    prefix_k[b_i, h_i, idx_tok] = float("nan")
                    prefix_v[b_i, h_i, idx_tok] = float("nan")
    return q, kv, a, prefix_k, prefix_v, routes, active_mask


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
        return {"sm_mhz": 0.0, "power_w": 0.0, "temp_c": 0.0}


def _bench_interleaved(
    fns: dict[str, object],
    *,
    warmup: int = 8,
    rounds: int = 5,
    iters_per_round: int = 8,
) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    """Pre-warm all candidates, then run bidirectional interleaved timing with per-round NVML clocks."""
    names = list(fns.keys())
    for name in names:
        fn = fns[name]
        for _ in range(warmup):
            fn()
    torch.cuda.synchronize()

    samples: dict[str, list[float]] = {n: [] for n in names}
    clks: dict[str, list[float]] = {n: [] for n in names}
    pwrs: dict[str, list[float]] = {n: [] for n in names}
    tmps: dict[str, list[float]] = {n: [] for n in names}

    for r in range(rounds):
        order = names if (r % 2 == 0) else list(reversed(names))
        for name in order:
            fn = fns[name]
            for _ in range(iters_per_round):
                e0 = torch.cuda.Event(enable_timing=True)
                e1 = torch.cuda.Event(enable_timing=True)
                e0.record()
                fn()
                e1.record()
                torch.cuda.synchronize()
                samples[name].append(e0.elapsed_time(e1))
            tel = _query_gpu_telemetry()
            if tel["sm_mhz"] > 0:
                clks[name].append(tel["sm_mhz"])
                pwrs[name].append(tel["power_w"])
                tmps[name].append(tel["temp_c"])

    medians: dict[str, float] = {}
    telems: dict[str, dict[str, float]] = {}
    for name in names:
        s = sorted(samples[name])
        medians[name] = s[len(s) // 2]
        telems[name] = {
            "sm_mhz": round(sum(clks[name]) / len(clks[name]), 1) if clks[name] else 0.0,
            "power_w": round(sum(pwrs[name]) / len(pwrs[name]), 1) if pwrs[name] else 0.0,
            "temp_c": round(max(tmps[name]), 1) if tmps[name] else 0.0,
        }
    return medians, telems


def _run_sanitizer_smoke() -> None:
    """Minimal B=1, T=256, NP=512 smoke exercising all 6 CUDA kernels for compute-sanitizer."""
    scale = 1.0 / math.sqrt(64.0)
    load_mla_sm120_ext(force_rebuild=False)
    for has_remote in (False, True):
        q, kv, a, pk, pv, rt, amask = _make_inputs(
            1, 256, 4, 256, 576, has_remote=has_remote, NP=512 if has_remote else 0, top_m=4, poison_inactive=has_remote
        )
        for use_f32 in (False, True):
            out, lse, _ = run_mla_landmark_fwd_sm120_fp8(
                q, kv, a, pk, pv, rt,
                active_mask=amask if has_remote else None,
                R=256, L_phys=576, scale=scale, has_remote=has_remote, use_f32_mma=use_f32,
            )
            assert torch.isfinite(out).all() and torch.isfinite(lse).all()
    torch.cuda.synchronize()
    print("SANITIZER_SMOKE_OK")


def main() -> None:
    if "--sanitizer-smoke" in sys.argv:
        _run_sanitizer_smoke()
        return
    assert torch.cuda.is_available(), "CUDA required"
    props = torch.cuda.get_device_properties(0)
    print(f"GPU: {props.name} | cc={props.major}.{props.minor} | SMs={props.multi_processor_count}")

    print("\n=== [1/4] Building mla_landmark_sm120 (ptxas_verbose=True) ===")
    ext = load_mla_sm120_ext(force_rebuild=True, ptxas_verbose=True, build_verbose=True)
    lib_path = get_mla_sm120_lib_path()
    assert lib_path is not None
    print(f"Loaded .so: {lib_path}")

    print("\n=== [2/4] cuobjdump SASS & Zero-Spill Audit ===")
    sass_report = _audit_cuobjdump(lib_path)
    failures: list[str] = []
    for kname, info in sass_report["kernels"].items():
        print(f"  {kname}: {info}")
        if info["spills"] != 0:
            failures.append(f"spills={info['spills']} in {kname}")
        if "mla_landmark_fwd_fp8_sm120" in kname:
            if info["utmaldg"] == 0:
                failures.append(f"missing UTMALDG in {kname}")
            if info["mufu_ex2"] == 0:
                failures.append(f"missing hardware MUFU.EX2 in {kname}")
    if not any("mla_landmark_fwd_fp8_sm120" in k for k in sass_report["kernels"]):
        failures.append("mla_landmark_fwd_fp8_sm120 symbol missing from SASS")

    print("\n=== [3/4] Gate 1 Numerical Parity vs Triton BF16 ===")
    scale = 1.0 / math.sqrt(64.0)
    parity_cases = [
        # (name, B, T, H, R, L_phys, has_remote, NP, top_m, poison, correlated)
        ("single_block_T64_diag_only", 1, 64, 20, 256, 576, False, 0, 32, False, False),
        ("local_B2_T1024_L548_unaligned", 2, 1024, 20, 256, 548, False, 0, 32, False, False),
        ("remote_B2_T1024_NP2048_poison_trueskip", 2, 1024, 20, 256, 576, True, 2048, 16, True, False),
        ("local_B1_T16384_L576_iid", 1, 16384, 20, 256, 576, False, 0, 32, False, False),
        ("remote_B1_T16384_NP49152_poison_iid", 1, 16384, 20, 256, 576, True, 49152, 32, True, False),
        ("remote_B1_T16384_NP49152_correlated_mla", 1, 16384, 20, 256, 576, True, 49152, 32, True, True),
    ]
    parity_results = {}
    for cname, B, T, H, R, L_phys, has_remote, NP, top_m, poison, corr in parity_cases:
        q, kv, a, pk, pv, rt, amask = _make_inputs(
            B, T, H, R, L_phys, has_remote=has_remote, NP=NP, top_m=top_m, poison_inactive=poison, correlated=corr
        )
        os.environ["MLA_SM120_FP8_ATTN"] = "0"
        out_ref, lse_ref, _ = _run_mla_attention_fwd(
            q, kv, a, pk, pv, rt,
            H=H, R=R, L_phys=L_phys, scale=scale, has_remote=has_remote, top_m=top_m, slim_act=True,
        )
        case_res = {}
        for mode_name, use_f32 in (("f16_safe", False), ("f32", True)):
            out_fp8, lse_fp8, _ = run_mla_landmark_fwd_sm120_fp8(
                q, kv, a, pk, pv, rt,
                active_mask=amask if has_remote else None,
                R=R, L_phys=L_phys, scale=scale, has_remote=has_remote, use_f32_mma=use_f32,
            )
            m_out = _metrics(out_fp8, out_ref)
            m_lse = _metrics(lse_fp8, lse_ref)
            case_res[mode_name] = {"out": m_out, "lse": m_lse}
            print(
                f"  [{cname}][{mode_name:8s}] Out(||ref||={m_out['ref_rms']:.3f}): "
                f"cos={m_out['cos_sim']:.6f} rel_l2={m_out['rel_l2']*100:.3f}% "
                f"max_abs={m_out['max_abs']:.4f} nan={m_out['nan_inf']} | "
                f"LSE: cos={m_lse['cos_sim']:.6f} rel_l2={m_lse['rel_l2']*100:.4f}% max_abs={m_lse['max_abs']:.4f}"
            )
            if m_out["nan_inf"] > 0 or m_lse["nan_inf"] > 0:
                failures.append(f"{cname}/{mode_name}: NaN/Inf detected")
            if cname == "single_block_T64_diag_only":
                if m_out["rel_l2"] > 1e-4 or m_lse["max_abs"] > 1e-4:
                    failures.append(f"{cname}/{mode_name}: diag exactness breach")
            else:
                if m_out["cos_sim"] < 0.9995:
                    failures.append(f"{cname}/{mode_name}: Out cos_sim={m_out['cos_sim']:.6f} < 0.9995")
                if corr and m_out["rel_l2"] > 0.015:
                    failures.append(f"{cname}/{mode_name}: correlated Out rel_l2={m_out['rel_l2']:.4f} > 0.015")
                if m_lse["cos_sim"] < 0.9999 or m_lse["rel_l2"] > 0.005:
                    failures.append(
                        f"{cname}/{mode_name}: LSE breach cos={m_lse['cos_sim']:.6f} rel_l2={m_lse['rel_l2']:.4f}"
                    )
        parity_results[cname] = case_res

    # Verify wired pipeline dispatch + counters (fail-closed)
    get_mla_sm120_fp8_attn_stats(reset=True)
    os.environ["MLA_SM120_FP8_ATTN"] = "fwd"
    os.environ["MLA_SM120_FP8_ACCUM"] = "f16_safe"
    os.environ["MLA_REQUIRE_SM120_FP8_ATTN"] = "1"
    q, kv, a, pk, pv, rt, amask = _make_inputs(1, 256, 20, 256, 576, has_remote=True, NP=512, top_m=4, poison_inactive=True)
    _run_mla_attention_fwd(
        q, kv, a, pk, pv, rt,
        H=20, R=256, L_phys=576, scale=scale, has_remote=True, top_m=4, slim_act=True, active_mask=amask,
    )
    st = get_mla_sm120_fp8_attn_stats(reset=False)
    print(f"  Wired dispatch telemetry: {st}")
    os.environ["MLA_REQUIRE_SM120_FP8_ATTN"] = "0"
    os.environ["MLA_SM120_FP8_ATTN"] = "0"
    if st["fwd_hits"] != 1 or st["fallback_hits"] != 0:
        failures.append(f"Wired dispatch telemetry mismatch: {st}")

    print("\n=== [4/4] Interleaved Production Micro-Benchmark (B=1, T=16384, H=20, D=64) ===")
    bench_results = {}
    ref_clk = 2743.0
    for label, has_remote, NP in (("local_16K", False, 0), ("remote_16K_NP49152_top32", True, 49152)):
        q, kv, a, pk, pv, rt, amask = _make_inputs(
            1, 16384, 20, 256, 576, has_remote=has_remote, NP=NP, top_m=32, correlated=True
        )
        pairs = (16384 * 16384 // 2) + (16384 * 32 * 64 if has_remote else 0)
        flops = 4.0 * 20 * 64 * pairs

        os.environ["MLA_SM120_FP8_ATTN"] = "0"
        qf, kf, vtf, sq, sk, sv = ext.pack_qkv_fp8(q, kv, a, 256, 576, 28.0)
        pkf = pvf = spk = spv = None
        if has_remote:
            pkf, pvf, spk, spv = ext.pack_prefix_fp8(pk, pv, amask, 28.0)

        meds, tels = _bench_interleaved(
            {
                "triton": lambda: _run_mla_attention_fwd(
                    q, kv, a, pk, pv, rt,
                    H=20, R=256, L_phys=576, scale=scale, has_remote=has_remote, top_m=32, slim_act=True,
                ),
                "f16_e2e": lambda: run_mla_landmark_fwd_sm120_fp8(
                    q, kv, a, pk, pv, rt,
                    active_mask=amask if has_remote else None,
                    R=256, L_phys=576, scale=scale, has_remote=has_remote, use_f32_mma=False,
                ),
                "f32_e2e": lambda: run_mla_landmark_fwd_sm120_fp8(
                    q, kv, a, pk, pv, rt,
                    active_mask=amask if has_remote else None,
                    R=256, L_phys=576, scale=scale, has_remote=has_remote, use_f32_mma=True,
                ),
                "pack": lambda: (
                    ext.pack_qkv_fp8(q, kv, a, 256, 576, 28.0),
                    ext.pack_prefix_fp8(pk, pv, amask, 28.0) if has_remote else None,
                ),
                "f16_kern": lambda: ext.landmark_fwd_fp8_sm120(
                    q, kv, a, qf, kf, vtf, sq, sk, sv, pkf, pvf, spk, spv, rt if has_remote else None,
                    256, 576, scale, False,
                ),
                "f32_kern": lambda: ext.landmark_fwd_fp8_sm120(
                    q, kv, a, qf, kf, vtf, sq, sk, sv, pkf, pvf, spk, spv, rt if has_remote else None,
                    256, 576, scale, True,
                ),
            }
        )
        t_triton, tel_triton = meds["triton"], tels["triton"]
        t_f16_e2e, tel_f16 = meds["f16_e2e"], tels["f16_e2e"]
        t_f32_e2e, tel_f32 = meds["f32_e2e"], tels["f32_e2e"]
        t_pack = meds["pack"]
        t_f16_kern, tel_kern = meds["f16_kern"], tels["f16_kern"]
        t_f32_kern = meds["f32_kern"]
        clk_tri = tel_triton["sm_mhz"] or ref_clk
        clk_f16 = tel_f16["sm_mhz"] or ref_clk
        clk_f32 = tel_f32["sm_mhz"] or ref_clk
        clk_k16 = tel_kern["sm_mhz"] or ref_clk
        tf_tri_raw = flops / (t_triton * 1e9)
        tf_f16_raw = flops / (t_f16_e2e * 1e9)
        tf_f16_kern_raw = flops / (t_f16_kern * 1e9)
        tf_f32_raw = flops / (t_f32_e2e * 1e9)
        tf_tri_norm = tf_tri_raw * (ref_clk / clk_tri)
        tf_f16_norm = tf_f16_raw * (ref_clk / clk_f16)
        tf_f16_kern_norm = tf_f16_kern_raw * (ref_clk / clk_k16)
        tf_f32_norm = tf_f32_raw * (ref_clk / clk_f32)
        spd_f16_norm = tf_f16_norm / tf_tri_norm

        bench_results[label] = {
            "triton_bf16_ms": round(t_triton, 3),
            "sm120_f16_e2e_ms": round(t_f16_e2e, 3),
            "sm120_f32_e2e_ms": round(t_f32_e2e, 3),
            "sm120_pack_ms": round(t_pack, 3),
            "sm120_f16_kern_ms": round(t_f16_kern, 3),
            "sm120_f32_kern_ms": round(t_f32_kern, 3),
            "speedup_f16_e2e_raw": round(t_triton / t_f16_e2e, 3),
            "speedup_f16_e2e_norm2743": round(spd_f16_norm, 3),
            "speedup_f32_e2e_raw": round(t_triton / t_f32_e2e, 3),
            "tflops_triton_raw": round(tf_tri_raw, 1),
            "tflops_triton_norm2743": round(tf_tri_norm, 1),
            "tflops_f16_e2e_raw": round(tf_f16_raw, 1),
            "tflops_f16_e2e_norm2743": round(tf_f16_norm, 1),
            "tflops_f16_kern_raw": round(tf_f16_kern_raw, 1),
            "tflops_f16_kern_norm2743": round(tf_f16_kern_norm, 1),
            "tflops_f32_e2e_raw": round(tf_f32_raw, 1),
            "tflops_f32_e2e_norm2743": round(tf_f32_norm, 1),
            "telemetry_triton": tel_triton,
            "telemetry_f16": tel_f16,
            "telemetry_f32": tel_f32,
        }
        print(
            f"  [{label}] Triton BF16: {t_triton:.3f} ms ({tf_tri_raw:.1f} raw / {tf_tri_norm:.1f} @2743 TF, {clk_tri:.0f}MHz) | "
            f"SM120 f16_safe e2e: {t_f16_e2e:.3f} ms ({tf_f16_raw:.1f} raw / {tf_f16_norm:.1f} @2743 TF, "
            f"{t_triton/t_f16_e2e:.2f}x raw / {spd_f16_norm:.2f}x norm | pack={t_pack:.3f}ms kern={t_f16_kern:.3f}ms {tf_f16_kern_raw:.1f} TF) | "
            f"SM120 f32 e2e: {t_f32_e2e:.3f} ms ({tf_f32_raw:.1f} raw / {tf_f32_norm:.1f} @2743 TF, {t_triton/t_f32_e2e:.2f}x)"
        )
        if spd_f16_norm < 1.25:
            failures.append(f"{label}: clock-normalized speedup {spd_f16_norm:.2f}x < 1.25x bar")

    loc = bench_results["local_16K"]
    rem = bench_results["remote_16K_NP49152_top32"]
    old_64k = 16 * loc["triton_bf16_ms"] + 48 * rem["triton_bf16_ms"]
    new_f16_64k = 16 * loc["sm120_f16_e2e_ms"] + 48 * rem["sm120_f16_e2e_ms"]
    new_f32_64k = 16 * loc["sm120_f32_e2e_ms"] + 48 * rem["sm120_f32_e2e_ms"]
    print(
        f"\n  Projected 64K 4-chunk MLA fwd (16 local + 48 remote): "
        f"Triton={old_64k:.1f} ms -> SM120 f16_safe={new_f16_64k:.1f} ms (delta={new_f16_64k - old_64k:+.1f} ms, {old_64k/new_f16_64k:.2f}x) | "
        f"SM120 f32={new_f32_64k:.1f} ms (delta={new_f32_64k - old_64k:+.1f} ms, {old_64k/new_f32_64k:.2f}x)"
    )

    out_path = os.environ.get("M1_REPORT_JSON", "").strip()
    summary = {
        "gpu": props.name,
        "cc": f"{props.major}.{props.minor}",
        "sass": sass_report,
        "parity": parity_results,
        "bench": bench_results,
        "projected_64k_fwd_ms": {
            "triton_bf16": round(old_64k, 2),
            "sm120_f16_safe": round(new_f16_64k, 2),
            "sm120_f32": round(new_f32_64k, 2),
        },
        "failures": failures,
        "passed": len(failures) == 0,
    }
    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(json.dumps(summary, indent=2))
        print(f"Saved report -> {out_path}")

    if failures:
        print("\nGATE 1 FAILURES:")
        for f in failures:
            print("  -", f)
        sys.exit(1)
    print("\n✅ M1 GATE 1 ALL CHECKS PASSED!")


if __name__ == "__main__":
    main()
