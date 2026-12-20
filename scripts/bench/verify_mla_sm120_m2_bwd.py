#!/usr/bin/env python3
"""Gate 1 numerical parity, cuobjdump SASS/spill audit, and RTX 5090 micro-benchmark for M2 (MLA SM120 FP8 bwd)."""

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

from speed.mla.gating import get_fused_gate_stats, launch_strided_gate_bwd
from speed.mla.kernels_bshd import (
    _mla_landmark_bshd_dkdv_kernel,
    _mla_landmark_bshd_dq_kernel,
    _mla_pack_k_bhtd_fwd_kernel,
    _resolve_dkdv_bshd_cfg,
    _resolve_dkdv_hoist_dp,
    _run_mla_attention_bwd,
    _run_mla_attention_fwd,
    triton,
)
from speed.mla.sm120_fp8_attn import (
    get_mla_sm120_fp8_attn_stats,
    get_mla_sm120_lib_path,
    load_mla_sm120_ext,
    run_mla_landmark_bwd_sm120_fp8,
    run_mla_landmark_fwd_sm120_fp8,
)


def _metrics(pred: torch.Tensor, ref: torch.Tensor) -> dict[str, float]:
    p = pred.double().reshape(-1)
    r = ref.double().reshape(-1)
    diff = p - r
    rel_l2 = float(diff.norm() / r.norm().clamp_min(1e-12))
    cos = float(torch.dot(p, r) / (p.norm().clamp_min(1e-12) * r.norm().clamp_min(1e-12)))
    max_abs = float(diff.abs().max().item())
    nan_inf = int((~torch.isfinite(pred)).sum().item())
    return {"rel_l2": rel_l2, "cos_sim": cos, "max_abs": max_abs, "nan_inf": nan_inf}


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
        if "mla_landmark_" not in name and "mla_pack_" not in name:
            continue
        stl = len(re.findall(r"\bSTL(?:\.\w+)*\b", chunk))
        ldl = len(re.findall(r"\bLDL(?:\.\w+)*\b", chunk))
        tma = len(re.findall(r"\bUTMALDG\b", chunk))
        qmma = len(re.findall(r"\b(?:QMMA|HMMA|GMMA|MMA)\b", chunk))
        e4m3_mma = len(re.findall(r"\bQMMA\.16832\b|\bHMMA\.16832\b|E4M3", chunk))
        bar = len(re.findall(r"\bBAR\.SYNC\b", chunk))
        mufu_ex2 = len(re.findall(r"\bMUFU\.EX2\b", chunk))
        mufu_rcp = len(re.findall(r"\bMUFU\.RCP\b", chunk))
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
    realistic_corr: bool = False,
    seed: int = 1234,
):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    if not realistic_corr:
        q = torch.randn((B, T, H, 64), device="cuda", dtype=torch.bfloat16, generator=gen) * 0.9
        kv = torch.randn((B, T, H, 112), device="cuda", dtype=torch.bfloat16, generator=gen) * 0.9
        a = torch.randn((B * T, L_phys), device="cuda", dtype=torch.bfloat16, generator=gen) * 0.9
        q[:, 63::64] *= 1.3
        kv[:, 63::64, :, :48] *= 1.3
    else:
        n_topics = 16
        bk = torch.randn((B, H, n_topics, 64), device="cuda", dtype=torch.float32, generator=gen) * 0.55
        bv = torch.randn((B, H, n_topics, 64), device="cuda", dtype=torch.float32, generator=gen) * 0.65
        tt = torch.randint(0, n_topics, (B, H, T), device="cuda", generator=gen)
        idx = tt.unsqueeze(-1).expand(-1, -1, -1, 64)
        qf = torch.gather(bk, 2, idx) + torch.randn((B, H, T, 64), device="cuda", generator=gen) * 0.65
        kf = torch.gather(bk, 2, idx) + torch.randn((B, H, T, 64), device="cuda", generator=gen) * 0.65
        vf = torch.gather(bv, 2, idx) + torch.randn((B, H, T, 64), device="cuda", generator=gen) * 0.65
        vf[:, :, :, [3, 17, 41]] *= 3.0
        qf[:, :, 63::64, :] *= 1.3
        kf[:, :, 63::64, :] *= 1.3
        q = qf.permute(0, 2, 1, 3).contiguous().to(torch.bfloat16)
        kv = torch.empty((B, T, H, 112), device="cuda", dtype=torch.bfloat16)
        kv[..., :48] = kf[:, :, :, :48].permute(0, 2, 1, 3).to(torch.bfloat16)
        kv[..., 48:112] = vf.permute(0, 2, 1, 3).to(torch.bfloat16)
        a = torch.randn((B * T, L_phys), device="cuda", dtype=torch.bfloat16, generator=gen) * 0.8
        a[:, 2 * R : 2 * R + 16] = kf[:, 0, :, 48:64].reshape(B * T, 16).to(torch.bfloat16)

    do_bhtd = torch.randn((B, H, T, 64), device="cuda", dtype=torch.bfloat16, generator=gen) * 0.9

    prefix_k = prefix_v = routes = active_mask = None
    if has_remote:
        NR = NP // 64
        NT = T // 64
        if not realistic_corr:
            prefix_k = torch.randn((B, H, NP, 64), device="cuda", dtype=torch.bfloat16, generator=gen) * 0.9
            prefix_v = torch.randn((B, H, NP, 64), device="cuda", dtype=torch.bfloat16, generator=gen) * 0.9
        else:
            pt = torch.randint(0, n_topics, (B, H, NP), device="cuda", generator=gen)
            pidx = pt.unsqueeze(-1).expand(-1, -1, -1, 64)
            pkf = torch.gather(bk, 2, pidx) + torch.randn((B, H, NP, 64), device="cuda", generator=gen) * 0.65
            pvf = torch.gather(bv, 2, pidx) + torch.randn((B, H, NP, 64), device="cuda", generator=gen) * 0.65
            pvf[:, :, :, [3, 17, 41]] *= 3.0
            pkf[:, :, 63::64, :] *= 1.3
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
    return q, kv, a, do_bhtd, prefix_k, prefix_v, routes, active_mask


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
    warmup: int = 6,
    rounds: int = 5,
    iters_per_round: int = 6,
) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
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
    """Minimal B=1, T=256, NP=512 smoke exercising all M2 backward CUDA kernels."""
    scale = 1.0 / math.sqrt(64.0)
    load_mla_sm120_ext(force_rebuild=False)
    for has_remote in (False, True):
        q, kv, a, do_bhtd, pk, pv, rt, amask = _make_inputs(
            1, 256, 4, 256, 576, has_remote=has_remote, NP=512 if has_remote else 0, top_m=4, poison_inactive=has_remote
        )
        for use_f32 in (False, True):
            out, lse, _ = run_mla_landmark_fwd_sm120_fp8(
                q, kv, a, pk, pv, rt,
                active_mask=amask if has_remote else None,
                R=256, L_phys=576, scale=scale, has_remote=has_remote, use_f32_mma=use_f32,
            )
            delta = (out.permute(0, 2, 1, 3).float() * do_bhtd.float()).sum(dim=-1).reshape(-1, 256).contiguous()
            dq, dkv, dkr = run_mla_landmark_bwd_sm120_fp8(
                q, kv, a, do_bhtd, lse, delta, pk, pv, rt,
                out_bshd=out,
                active_mask=amask if has_remote else None,
                R=256, L_phys=576, scale=scale, has_remote=has_remote, use_f32_mma=use_f32,
            )
            assert torch.isfinite(dq).all() and torch.isfinite(dkv).all() and torch.isfinite(dkr).all()
    torch.cuda.synchronize()
    print("M2_SANITIZER_SMOKE_OK")


def main() -> None:
    if "--sanitizer-smoke" in sys.argv:
        _run_sanitizer_smoke()
        return
    assert torch.cuda.is_available(), "CUDA required"
    props = torch.cuda.get_device_properties(0)
    print(f"GPU: {props.name} | cc={props.major}.{props.minor} | SMs={props.multi_processor_count}")

    print("\n=== [1/4] Building mla_landmark_sm120 M1+M2 (ptxas_verbose=True) ===")
    ext = load_mla_sm120_ext(force_rebuild=True, ptxas_verbose=True, build_verbose=True)
    lib_path = get_mla_sm120_lib_path()
    assert lib_path is not None
    print(f"Loaded .so: {lib_path}")

    print("\n=== [2/4] cuobjdump SASS & Zero-Spill Audit (All 12 Kernels) ===")
    sass_report = _audit_cuobjdump(lib_path)
    failures: list[str] = []
    for kname, info in sass_report["kernels"].items():
        print(f"  {kname}: {info}")
        if info["spills"] != 0:
            failures.append(f"spills={info['spills']} in {kname}")
        if "mla_landmark_bwd_" in kname:
            if info["utmaldg"] == 0:
                failures.append(f"missing UTMALDG in {kname}")
            if info["mufu_ex2"] == 0:
                failures.append(f"missing MUFU.EX2 in {kname}")
            if info["e4m3_mma"] == 0:
                failures.append(f"missing E4M3 MMA in {kname}")
    for sym in ("mla_landmark_bwd_dq_fp8_sm120", "mla_landmark_bwd_dkdv_fp8_sm120", "mla_pack_bwd_qkv_do_fp8"):
        if not any(sym in k for k in sass_report["kernels"]):
            failures.append(f"{sym} symbol missing from SASS")

    print("\n=== [3/4] Gate 1 Backward Numerical Parity vs Triton BF16 (incl. Landmark Col-63!) ===")
    scale = 1.0 / math.sqrt(64.0)
    parity_cases = [
        ("single_block_T64_diag_only", 1, 64, 20, 256, 576, False, 0, 32, False, False),
        ("local_B2_T1024_L548_unaligned", 2, 1024, 20, 256, 548, False, 0, 32, False, False),
        ("remote_B2_T1024_NP2048_poison_trueskip", 2, 1024, 20, 256, 576, True, 2048, 16, True, False),
        ("local_B1_T16384_L576_iid", 1, 16384, 20, 256, 576, False, 0, 32, False, False),
        ("remote_B1_T16384_NP49152_poison_iid", 1, 16384, 20, 256, 576, True, 49152, 32, True, False),
        ("remote_B1_T16384_NP49152_realistic_mla", 1, 16384, 20, 256, 576, True, 49152, 32, True, True),
    ]
    parity_results = {}
    for cname, B, T, H, R, L_phys, has_remote, NP, top_m, poison, corr in parity_cases:
        q, kv, a, do_bhtd, pk, pv, rt, amask = _make_inputs(
            B, T, H, R, L_phys, has_remote=has_remote, NP=NP, top_m=top_m, poison_inactive=poison, realistic_corr=corr
        )
        # Reference: production Triton BF16 fwd + bwd
        os.environ["MLA_SM120_FP8_ATTN"] = "0"
        out_ref, lse_ref, k_ref = _run_mla_attention_fwd(
            q, kv, a, pk, pv, rt,
            H=H, R=R, L_phys=L_phys, scale=scale, has_remote=has_remote, top_m=top_m, slim_act=False,
        )
        delta_ref = (out_ref.permute(0, 2, 1, 3).float() * do_bhtd.float()).sum(dim=-1).reshape(B * H, T).contiguous()
        dq_ref, dkv_ref, dkr_ref = _run_mla_attention_bwd(
            q, kv, a, k_ref, do_bhtd, lse_ref, delta_ref, pk, pv, rt,
            H=H, R=R, L_phys=L_phys, scale=scale, has_remote=has_remote, top_m=top_m,
        )
        dk_ref_full = torch.cat([dkv_ref[..., :48], dkr_ref.permute(0, 2, 1, 3)], dim=-1)
        dv_ref = dkv_ref[..., 48:112]

        case_res = {}
        for mode_name, use_f32 in (("f16_safe", False), ("f32", True)):
            out_fp8, lse_fp8, _ = run_mla_landmark_fwd_sm120_fp8(
                q, kv, a, pk, pv, rt,
                active_mask=amask if has_remote else None,
                R=R, L_phys=L_phys, scale=scale, has_remote=has_remote, use_f32_mma=use_f32,
            )
            delta_bf16 = (out_fp8.permute(0, 2, 1, 3).float() * do_bhtd.float()).sum(dim=-1).reshape(B * H, T).contiguous()
            dq_fp8, dkv_fp8, dkr_fp8 = run_mla_landmark_bwd_sm120_fp8(
                q, kv, a, do_bhtd, lse_fp8, delta_bf16, pk, pv, rt,
                out_bshd=out_fp8,
                active_mask=amask if has_remote else None,
                R=R, L_phys=L_phys, scale=scale, has_remote=has_remote, use_f32_mma=use_f32,
            )
            dk_fp8_full = torch.cat([dkv_fp8[..., :48], dkr_fp8.permute(0, 2, 1, 3)], dim=-1)
            dv_fp8 = dkv_fp8[..., 48:112]

            m_dq = _metrics(dq_fp8, dq_ref)
            m_dk = _metrics(dk_fp8_full, dk_ref_full)
            m_dv = _metrics(dv_fp8, dv_ref)
            # Landmark col-63 gradient checked separately (exclude final block T-1 which has 0 later blocks!)
            if T > 64:
                m_lm63 = _metrics(dk_fp8_full[:, 63:-64:64], dk_ref_full[:, 63:-64:64])
            else:
                m_lm63 = {"rel_l2": 0.0, "cos_sim": 1.0, "max_abs": float(dk_fp8_full[:, 63].abs().max().item()), "nan_inf": 0}

            case_res[mode_name] = {"dQ": m_dq, "dK": m_dk, "dV": m_dv, "dK_lm63": m_lm63}
            print(
                f"  [{cname}][{mode_name:8s}] "
                f"dQ(cos={m_dq['cos_sim']:.6f} rel={m_dq['rel_l2']*100:.2f}%) | "
                f"dK(cos={m_dk['cos_sim']:.6f} rel={m_dk['rel_l2']*100:.2f}%) | "
                f"dV(cos={m_dv['cos_sim']:.6f} rel={m_dv['rel_l2']*100:.2f}%) | "
                f"dK_lm63(cos={m_lm63['cos_sim']:.6f} rel={m_lm63['rel_l2']*100:.2f}%)"
            )
            for gname, gm in (("dQ", m_dq), ("dK", m_dk), ("dV", m_dv), ("dK_lm63", m_lm63)):
                if gm["nan_inf"] > 0:
                    failures.append(f"{cname}/{mode_name}/{gname}: NaN/Inf detected")
            if cname == "single_block_T64_diag_only":
                if m_dq["rel_l2"] > 1e-3 or m_dk["rel_l2"] > 1e-3 or m_dv["rel_l2"] > 1e-3:
                    failures.append(f"{cname}/{mode_name}: diag exactness breach")
            else:
                if m_dq["cos_sim"] < 0.999 or m_dk["cos_sim"] < 0.999 or m_dv["cos_sim"] < 0.999:
                    failures.append(
                        f"{cname}/{mode_name}: bwd cos_sim < 0.999 "
                        f"(dQ={m_dq['cos_sim']:.6f}, dK={m_dk['cos_sim']:.6f}, dV={m_dv['cos_sim']:.6f})"
                    )
                if T > 64 and m_lm63["cos_sim"] < 0.995:
                    failures.append(f"{cname}/{mode_name}: dK_lm63 cos_sim={m_lm63['cos_sim']:.6f} < 0.995")
        parity_results[cname] = case_res

    # Verify wired gating.py fused DO_e4m3 + _run_mla_attention_bwd dispatch (bit-exact DO_fp8 parity!)
    print("\n--- Verifying Fused gating.py DO_e4m3 + Wired Dispatch ---")
    get_mla_sm120_fp8_attn_stats(reset=True)
    get_fused_gate_stats(reset=True)
    os.environ["MLA_SM120_FP8_ATTN"] = "all"
    os.environ["MLA_SM120_FP8_ACCUM"] = "f16_safe"
    os.environ["MLA_REQUIRE_SM120_FP8_ATTN"] = "1"
    q, kv, a, _do_unused, pk, pv, rt, amask = _make_inputs(
        1, 256, 20, 256, 576, has_remote=True, NP=512, top_m=4, poison_inactive=True
    )
    out_w, lse_w, _ = _run_mla_attention_fwd(
        q, kv, a, pk, pv, rt,
        H=20, R=256, L_phys=576, scale=scale, has_remote=True, top_m=4, slim_act=True, active_mask=amask,
    )
    grad_gated = torch.randn((256, 20 * 64), device="cuda", dtype=torch.bfloat16) * 0.8
    gate_view = torch.randn((1, 256, 20, 1), device="cuda", dtype=torch.bfloat16) * 0.5
    do_bhtd_w = torch.empty((1, 20, 256, 64), device="cuda", dtype=torch.bfloat16)
    do_fp8_g = torch.empty((1, 20, 256, 64), device="cuda", dtype=torch.uint8)
    sdo_g = torch.empty((20, 256), device="cuda", dtype=torch.float32)
    dfp8_g = torch.empty((20, 256), device="cuda", dtype=torch.float32)
    _, _, _, delta_bf16_w = launch_strided_gate_bwd(
        out_w,
        grad_gated,
        gate_view,
        kind=0,
        activation="sigmoid",
        grad_y_out=do_bhtd_w.transpose(1, 2),
        compute_delta=True,
        do_fp8_out=do_fp8_g,
        scale_do_out=sdo_g,
        delta_fp8_out=dfp8_g,
        do_fp8_max_val=28.0,
    )
    # Cross-check gating.py DO_fp8 / scale_do / delta_fp8 vs CUDA pack_bwd_qkv_do_fp8!
    p_res = ext.pack_bwd_qkv_do_fp8(q, kv, a, do_bhtd_w, out_w, None, None, None, 256, 576, 28.0)
    do_fp8_diff = int((do_fp8_g != p_res[5]).sum().item())
    sdo_diff = float((sdo_g - p_res[10]).abs().max().item())
    dfp8_diff = float((dfp8_g - p_res[11]).abs().max().item())
    print(f"  gating.py vs CUDA pack_bwd DO_fp8 byte diffs={do_fp8_diff}, scale_do max_abs={sdo_diff:.2e}, delta_fp8 max_abs={dfp8_diff:.2e}")
    if do_fp8_diff != 0 or sdo_diff > 1e-6 or dfp8_diff > 1e-4:
        failures.append(f"gating.py DO_fp8 mismatch: bytes={do_fp8_diff}, sdo={sdo_diff}, dfp8={dfp8_diff}")

    dq_w, dkv_w, dkr_w = _run_mla_attention_bwd(
        q, kv, a, None, do_bhtd_w, lse_w, delta_bf16_w, pk, pv, rt,
        H=20, R=256, L_phys=576, scale=scale, has_remote=True, top_m=4,
        out_bshd=out_w, active_mask=amask, do_fp8=do_fp8_g, scale_do=sdo_g, delta_fp8=dfp8_g,
    )
    st = get_mla_sm120_fp8_attn_stats(reset=False)
    gst = get_fused_gate_stats(reset=False)
    print(f"  Wired M1+M2 telemetry: {st}")
    print(f"  Wired gating telemetry: {gst}")
    os.environ["MLA_REQUIRE_SM120_FP8_ATTN"] = "0"
    os.environ["MLA_SM120_FP8_ATTN"] = "0"
    if (
        st["fwd_hits"] != 1
        or st["bwd_dq_hits"] != 1
        or st["bwd_dkdv_hits"] != 1
        or st["bwd_fused_do_fp8_hits"] != 1
        or st["fallback_hits"] != 0
        or gst["bwd_fused_do_fp8_hits"] != 1
    ):
        failures.append(f"Wired telemetry mismatch: attn={st}, gate={gst}")
    if not (torch.isfinite(dq_w).all() and torch.isfinite(dkv_w).all() and torch.isfinite(dkr_w).all()):
        failures.append("Wired M1+M2 produced non-finite grads")

    print("\n=== [4/4] Bidirectional Interleaved Backward Micro-Benchmark (B=1, T=16384, H=20, D=64) ===")
    bench_results = {}
    ref_clk = 2743.0
    dkdv_qt, dkdv_warps, dkdv_stages = _resolve_dkdv_bshd_cfg(torch.device("cuda"))
    dkdv_hoist = _resolve_dkdv_hoist_dp(torch.device("cuda"), dkdv_qt)

    for label, has_remote, NP in (("local_16K", False, 0), ("remote_16K_NP49152_top32", True, 49152)):
        q, kv, a, do_bhtd, pk, pv, rt, amask = _make_inputs(
            1, 16384, 20, 256, 576, has_remote=has_remote, NP=NP, top_m=32, realistic_corr=True
        )
        out_fp8, lse_fp8, _ = run_mla_landmark_fwd_sm120_fp8(
            q, kv, a, pk, pv, rt,
            active_mask=amask if has_remote else None,
            R=256, L_phys=576, scale=scale, has_remote=has_remote, use_f32_mma=False,
        )
        delta_bf16 = (out_fp8.permute(0, 2, 1, 3).float() * do_bhtd.float()).sum(dim=-1).reshape(20, 16384).contiguous()

        # Pre-pack for isolated kernel timings
        p_bwd = ext.pack_bwd_qkv_do_fp8(q, kv, a, do_bhtd, out_fp8, None, None, None, 256, 576, 28.0)
        qf, qtf, kf, ktf, vf, dof, dotf, sq, sk, sv, sdo, dfp8 = p_bwd
        pkf = pktf = pvf = spk = spv = None
        if has_remote:
            pkf, pktf, pvf, spk, spv = ext.pack_prefix_bwd_fp8(pk, pv, amask, 28.0)

        # Pre-pack k_bhtd for isolated Triton dq / dkdv timings
        k_bhtd = torch.empty((1, 20, 16384, 64), device="cuda", dtype=torch.bfloat16)
        _mla_pack_k_bhtd_fwd_kernel[(triton.cdiv(16384, 32), 20)](
            kv, a, k_bhtd, 16384, H=20, R=256, L_STRIDE=576, BLOCK_T=32, num_warps=4
        )
        dq_tmp = torch.empty((1, 16384, 20, 64), device="cuda", dtype=torch.bfloat16)
        dkv_tmp = torch.empty((1, 16384, 20, 112), device="cuda", dtype=torch.bfloat16)
        dkr_tmp = torch.empty((1, 20, 16384, 16), device="cuda", dtype=torch.bfloat16)
        dummy_ptr = q

        # Algorithm FLOPs: dQ has 3 matmuls (S, dP, dS@K = 6*H*D*pairs_dq), dKdV has 4 matmuls (S, dP, P^T@dO, dS^T@Q = 8*H*D*pairs_local)
        pairs_local = 16384 * 16384 // 2
        pairs_dq = pairs_local + (16384 * 32 * 64 if has_remote else 0)
        flops_dq = 6.0 * 20 * 64 * pairs_dq
        flops_dkdv = 8.0 * 20 * 64 * pairs_local
        flops_total = flops_dq + flops_dkdv

        os.environ["MLA_SM120_FP8_ATTN"] = "0"
        meds, tels = _bench_interleaved(
            {
                "triton_bwd_e2e": lambda: _run_mla_attention_bwd(
                    q, kv, a, None, do_bhtd, lse_fp8, delta_bf16, pk, pv, rt,
                    H=20, R=256, L_phys=576, scale=scale, has_remote=has_remote, top_m=32,
                ),
                "sm120_f16_e2e": lambda: run_mla_landmark_bwd_sm120_fp8(
                    q, kv, a, do_bhtd, lse_fp8, delta_bf16, pk, pv, rt,
                    out_bshd=out_fp8, active_mask=amask if has_remote else None,
                    R=256, L_phys=576, scale=scale, has_remote=has_remote, use_f32_mma=False,
                ),
                "sm120_f32_e2e": lambda: run_mla_landmark_bwd_sm120_fp8(
                    q, kv, a, do_bhtd, lse_fp8, delta_bf16, pk, pv, rt,
                    out_bshd=out_fp8, active_mask=amask if has_remote else None,
                    R=256, L_phys=576, scale=scale, has_remote=has_remote, use_f32_mma=True,
                ),
                "triton_dq": lambda: _mla_landmark_bshd_dq_kernel[(256, 20)](
                    q, k_bhtd, kv,
                    pk if has_remote else dummy_ptr, pv if has_remote else dummy_ptr, rt if has_remote else dummy_ptr,
                    do_bhtd, lse_fp8, delta_bf16, dq_tmp,
                    16384, NP, H=20, SCALE=scale, HAS_REMOTE=has_remote, TOPM=32 if has_remote else 1,
                    num_warps=4, num_stages=3,
                ),
                "sm120_dq_f16": lambda: ext.landmark_bwd_dq_fp8_sm120(
                    q, kv, a, do_bhtd, qf, kf, ktf, vf, dof, sq, sk, sv, sdo,
                    pkf, pktf, pvf, spk, spv, rt if has_remote else None,
                    lse_fp8, delta_bf16, dfp8, 256, 576, scale, False,
                ),
                "triton_dkdv": lambda: _mla_landmark_bshd_dkdv_kernel[(256, 20)](
                    q, k_bhtd, kv, do_bhtd, lse_fp8, delta_bf16, dkv_tmp, dkr_tmp,
                    16384, H=20, QT=dkdv_qt, SCALE=scale, HOIST_DP=dkdv_hoist,
                    num_warps=dkdv_warps, num_stages=dkdv_stages,
                ),
                "sm120_dkdv_f16": lambda: ext.landmark_bwd_dkdv_fp8_sm120(
                    q, kv, a, do_bhtd, qf, qtf, kf, vf, dof, dotf, sq, sk, sv, sdo,
                    lse_fp8, delta_bf16, dfp8, 256, 576, scale, False,
                ),
                "pack_bwd": lambda: (
                    ext.pack_bwd_qkv_do_fp8(q, kv, a, do_bhtd, out_fp8, None, None, None, 256, 576, 28.0),
                    ext.pack_prefix_bwd_fp8(pk, pv, amask, 28.0) if has_remote else None,
                ),
            }
        )

        clk_tri = tels["triton_bwd_e2e"]["sm_mhz"] or ref_clk
        clk_f16 = tels["sm120_f16_e2e"]["sm_mhz"] or ref_clk
        clk_f32 = tels["sm120_f32_e2e"]["sm_mhz"] or ref_clk
        tf_tri_raw = flops_total / (meds["triton_bwd_e2e"] * 1e9)
        tf_f16_raw = flops_total / (meds["sm120_f16_e2e"] * 1e9)
        tf_f32_raw = flops_total / (meds["sm120_f32_e2e"] * 1e9)
        tf_tri_norm = tf_tri_raw * (ref_clk / clk_tri)
        tf_f16_norm = tf_f16_raw * (ref_clk / clk_f16)
        tf_f32_norm = tf_f32_raw * (ref_clk / clk_f32)
        spd_f16_norm = tf_f16_norm / tf_tri_norm

        bench_results[label] = {
            "triton_bwd_e2e_ms": round(meds["triton_bwd_e2e"], 3),
            "sm120_f16_e2e_ms": round(meds["sm120_f16_e2e"], 3),
            "sm120_f32_e2e_ms": round(meds["sm120_f32_e2e"], 3),
            "pack_bwd_ms": round(meds["pack_bwd"], 3),
            "triton_dq_ms": round(meds["triton_dq"], 3),
            "sm120_dq_f16_ms": round(meds["sm120_dq_f16"], 3),
            "triton_dkdv_ms": round(meds["triton_dkdv"], 3),
            "sm120_dkdv_f16_ms": round(meds["sm120_dkdv_f16"], 3),
            "speedup_e2e_f16_raw": round(meds["triton_bwd_e2e"] / meds["sm120_f16_e2e"], 3),
            "speedup_e2e_f16_norm2743": round(spd_f16_norm, 3),
            "speedup_dq_raw": round(meds["triton_dq"] / meds["sm120_dq_f16"], 3),
            "speedup_dkdv_raw": round(meds["triton_dkdv"] / meds["sm120_dkdv_f16"], 3),
            "tflops_triton_norm2743": round(tf_tri_norm, 1),
            "tflops_f16_e2e_raw": round(tf_f16_raw, 1),
            "tflops_f16_e2e_norm2743": round(tf_f16_norm, 1),
            "tflops_f32_e2e_norm2743": round(tf_f32_norm, 1),
            "tflops_dq_f16_raw": round(flops_dq / (meds["sm120_dq_f16"] * 1e9), 1),
            "tflops_dkdv_f16_raw": round(flops_dkdv / (meds["sm120_dkdv_f16"] * 1e9), 1),
            "telemetry_triton": tels["triton_bwd_e2e"],
            "telemetry_f16": tels["sm120_f16_e2e"],
            "telemetry_f32": tels["sm120_f32_e2e"],
        }
        print(
            f"  [{label}] Bwd E2E: Triton={meds['triton_bwd_e2e']:.3f}ms ({tf_tri_norm:.1f} @2743 TF, {clk_tri:.0f}MHz) -> "
            f"SM120 f16_safe={meds['sm120_f16_e2e']:.3f}ms ({tf_f16_raw:.1f} raw / {tf_f16_norm:.1f} @2743 TF, "
            f"{meds['triton_bwd_e2e']/meds['sm120_f16_e2e']:.2f}x raw / {spd_f16_norm:.2f}x norm) | "
            f"SM120 f32={meds['sm120_f32_e2e']:.3f}ms ({meds['triton_bwd_e2e']/meds['sm120_f32_e2e']:.2f}x)\n"
            f"      breakdown: pack={meds['pack_bwd']:.3f}ms | "
            f"dQ: {meds['triton_dq']:.3f}->{meds['sm120_dq_f16']:.3f}ms ({meds['triton_dq']/meds['sm120_dq_f16']:.2f}x, {flops_dq/(meds['sm120_dq_f16']*1e9):.1f} TF) | "
            f"dKdV: {meds['triton_dkdv']:.3f}->{meds['sm120_dkdv_f16']:.3f}ms ({meds['triton_dkdv']/meds['sm120_dkdv_f16']:.2f}x, {flops_dkdv/(meds['sm120_dkdv_f16']*1e9):.1f} TF)"
        )
        if spd_f16_norm < 1.25:
            failures.append(f"{label}: clock-normalized bwd speedup {spd_f16_norm:.2f}x < 1.25x bar")

    loc = bench_results["local_16K"]
    rem = bench_results["remote_16K_NP49152_top32"]
    old_64k = 16 * loc["triton_bwd_e2e_ms"] + 48 * rem["triton_bwd_e2e_ms"]
    new_f16_64k = 16 * loc["sm120_f16_e2e_ms"] + 48 * rem["sm120_f16_e2e_ms"]
    new_f32_64k = 16 * loc["sm120_f32_e2e_ms"] + 48 * rem["sm120_f32_e2e_ms"]
    print(
        f"\n  Projected 64K 4-chunk MLA bwd (16 local + 48 remote): "
        f"Triton={old_64k:.1f} ms -> SM120 f16_safe={new_f16_64k:.1f} ms (delta={new_f16_64k - old_64k:+.1f} ms, {old_64k/new_f16_64k:.2f}x) | "
        f"SM120 f32={new_f32_64k:.1f} ms (delta={new_f32_64k - old_64k:+.1f} ms, {old_64k/new_f32_64k:.2f}x)"
    )

    out_path = os.environ.get("M2_REPORT_JSON", "").strip()
    summary = {
        "gpu": props.name,
        "cc": f"{props.major}.{props.minor}",
        "sass": sass_report,
        "parity": parity_results,
        "bench": bench_results,
        "projected_64k_bwd_ms": {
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
        print("\nM2 GATE 1 FAILURES:")
        for f in failures:
            print("  -", f)
        sys.exit(1)
    print("\n✅ M2 GATE 1 ALL CHECKS PASSED!")


if __name__ == "__main__":
    main()
