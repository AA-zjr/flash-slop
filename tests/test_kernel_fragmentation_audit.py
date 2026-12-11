#!/usr/bin/env python3
"""CPU-only unit tests for scripts/audit_kernel_fragmentation.py and profiler categorization."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import audit_kernel_fragmentation as akf  # noqa: E402
from colab_profile_gdn2_landmark import categorize_kernel_name  # noqa: E402


def _synthetic_e2e_report() -> dict:
    return {
        "gpu": {
            "name": "NVIDIA L40S",
            "peak_bw_gbs": 864.0,
            "peak_bf16_tflops": 362.0,
            "peak_fp8_tflops": 733.0,
        },
        "calibration": {
            "hbm_bw_gbs": 630.9,
            "gemm_tflops": 265.2,
            "kernel_launch_us": 4.67,
        },
        "e2e": {
            "nvml": {
                "sm_clock_mhz": {"mean": 2122.9},
                "max_sm_clock_mhz": 2520.0,
            },
            "step_timing": {"phases_ms": {"optimizer_step": 148.5}},
            "runtime_counters": {
                "compressed_mlp": {"fwd_hits": 1624},
                "loss": {"fp8_hybrid_hits": 25},
            },
            "cupti": {
                "sum_kernel_ms": 2000.0,
                "total_kernel_launches": 10000,
                "micro_kernel_lt10us_pct": 40.0,
                "categories": [
                    {"category": "GEMM_TC", "total_ms": 900.0, "share_pct": 45.0, "calls": 3000},
                    {"category": "MLA_LANDMARK", "total_ms": 500.0, "share_pct": 25.0, "calls": 500},
                    {"category": "NORM_ACT_ELEM", "total_ms": 400.0, "share_pct": 20.0, "calls": 4500},
                    {"category": "COPY_MEM", "total_ms": 200.0, "share_pct": 10.0, "calls": 2000},
                ],
                "top_kernels": [
                    {
                        "name": "sm89_xmma_gemm_e4m3e5m2bf16_e4m3e5m2f32_f32_tn_n_tilesize256x64x64",
                        "category": "GEMM_TC",
                        "calls": 1000,
                        "total_ms": 600.0,
                        "avg_us": 600.0,
                    },
                    {
                        "name": "_mla_landmark_bshd_dkdv_kernel",
                        "category": "MLA_LANDMARK",
                        "calls": 100,
                        "total_ms": 450.0,
                        "avg_us": 4500.0,
                    },
                    {
                        "name": "_compressed_mlp_dsilu_recomp_bwd_kernel",
                        "category": "NORM_ACT_ELEM",
                        "calls": 200,
                        "total_ms": 200.0,
                        "avg_us": 1000.0,
                    },
                ],
            },
        },
    }


def test_categorize_kernel_name_fixes() -> None:
    cases = [
        (
            "sm89_xmma_gemm_e4m3e5m2bf16_e4m3e5m2f32_f32_tn_n_tilesize256x64x64_stage4_warpsize8x1x1",
            "GEMM_TC",
        ),
        (
            "void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_256x128_32x3_tn_align8>",
            "GEMM_TC",
        ),
        (
            "void transformer_engine::unary_kernel<16, true, float, transformer_engine::Empty, "
            "&(float transformer_engine::silu<float, float>(float, __nv_fp8_e4m3))>",
            "NORM_ACT_ELEM",
        ),
        (
            "void transformer_engine::normalization::rmsnorm_fwd_general_kernel<"
            "transformer_engine::normalization::Kernel_traits<__nv_bfloat16, __nv_fp8_e4m3>>",
            "NORM_ACT_ELEM",
        ),
        (
            "void cublasLt::splitKreduce_kernel<32, 16, int, __nv_bfloat16, __nv_bfloat16, float>",
            "NORM_ACT_ELEM",
        ),
    ]
    for name, expected in cases:
        got_prof = categorize_kernel_name(name)
        got_akf = akf.canonical_categorize_kernel(name)
        assert got_prof == expected, f"profiler categorize({name[:50]}): got {got_prof}, want {expected}"
        assert got_akf == expected, f"akf categorize({name[:50]}): got {got_akf}, want {expected}"


def test_inflection_point_exclusion_and_conservation() -> None:
    wave18_path = REPO_ROOT / "runs/modal_l40s_fp8/l40s_wave18_e2e.json"
    if wave18_path.is_file():
        report = json.loads(wave18_path.read_text(encoding="utf-8"))
        audit = akf.audit_e2e_report(report)
        cs = audit["conservation_summary"]

        # Exact conservation of time & launches
        assert abs((cs["excluded_crossed_ridge_ms"] + cs["below_ridge_ms"]) - cs["sum_kernel_ms"]) < 0.05
        assert cs["excluded_crossed_ridge_calls"] + cs["below_ridge_calls"] == cs["total_kernel_launches"]

        # 7 dense GEMM_TC + 3 MLA TC kernels excluded
        excl_names = [k["name"] for k in audit["excluded_crossed_ridge_kernels"]]
        assert len(excl_names) == 10, f"Expected 10 excluded crossed-ridge kernels, got {len(excl_names)}: {excl_names}"
        assert any("_mla_landmark_bshd_dkdv_kernel" in n for n in excl_names)
        assert any("_mla_landmark_bshd_dq_kernel" in n for n in excl_names)
        assert any("_mla_landmark_bshd_fwd_kernel" in n for n in excl_names)
        assert sum(1 for k in audit["excluded_crossed_ridge_kernels"] if k["canonical_category"] == "GEMM_TC") == 7

        # Dark-matter tails captured
        by_cat = {c["category"]: c for c in audit["category_breakdown"]}
        assert by_cat["GEMM_TC"]["dark_matter_calls"] == 15715
        assert abs(by_cat["GEMM_TC"]["dark_matter_ms"] - 1078.78) < 1.0
        assert by_cat["NORM_ACT_ELEM"]["dark_matter_calls"] == 19816
        assert abs(by_cat["NORM_ACT_ELEM"]["dark_matter_ms"] - 664.79) < 1.0
        assert by_cat["COPY_MEM"]["dark_matter_calls"] == 11555
        assert abs(by_cat["COPY_MEM"]["dark_matter_ms"] - 796.09) < 1.0
        assert by_cat["MLA_LANDMARK"]["dark_matter_calls"] == 1120
        assert abs(by_cat["MLA_LANDMARK"]["dark_matter_ms"] - 98.91) < 1.0
    else:
        report = _synthetic_e2e_report()
        audit = akf.audit_e2e_report(report)
        cs = audit["conservation_summary"]
        assert abs((cs["excluded_crossed_ridge_ms"] + cs["below_ridge_ms"]) - cs["sum_kernel_ms"]) < 0.05
        assert cs["excluded_crossed_ridge_calls"] == 1100
        assert cs["below_ridge_calls"] == 8900


def test_companion_xray_and_ops_reconciliation() -> None:
    wave18_path = REPO_ROOT / "runs/modal_l40s_fp8/l40s_wave18_e2e.json"
    xray_path = REPO_ROOT / "runs/modal_l40s_fp8/l40s_wave17_xray_summary.json"
    ops_path = REPO_ROOT / "runs/modal_l40s_fp8/audit_l40s_fp8_32l_loop2_64k.json"
    if not (wave18_path.is_file() and xray_path.is_file() and ops_path.is_file()):
        return

    audit = akf.audit_e2e_report(
        json.loads(wave18_path.read_text(encoding="utf-8")),
        xray_report=json.loads(xray_path.read_text(encoding="utf-8")),
        ops_report=json.loads(ops_path.read_text(encoding="utf-8")),
    )
    xr = audit["xray_reconciliation"]
    assert xr["wave18_compressed_mlp_active"] is True
    assert xr["copy_mem_reconciliation"]["overlapped_optimizer_dma_ms"] > 400.0
    assert xr["copy_mem_reconciliation"]["superseded_compressed_mlp_ms"] > 500.0
    assert xr["bf16_add_reconciliation"]["superseded_mlp_add_ms"] > 80.0
    # Verify splitKreduce & unary_kernel surfaced in GEMM below-ridge tail
    gb_names = [k["name"] for k in xr["gemm_below_ridge_in_xray_top25"]["kernels"]]
    assert any("splitKreduce_kernel" in n for n in gb_names)
    assert any("unary_kernel" in n for n in gb_names)

    ops = audit["ops_suites_audit"]
    assert ops["excluded_count"] > 0
    assert ops["retained_count"] > 0
    assert all(b["bound"] == "COMPUTE" for b in ops["excluded_crossed_ridge"])
    assert any(b["bound"] in ("MEM", "UNDERUTIL-M", "UNDERUTIL-C") for b in ops["retained_below_ridge"])


def test_cli_json_output() -> None:
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        e2e_in = REPO_ROOT / "runs/modal_l40s_fp8/l40s_wave18_e2e.json"
        cmd = [sys.executable, str(REPO_ROOT / "scripts/audit_kernel_fragmentation.py")]
        if e2e_in.is_file():
            cmd.extend(["--e2e-report", str(e2e_in)])
        else:
            synth = td_path / "synth_e2e.json"
            synth.write_text(json.dumps(_synthetic_e2e_report()), encoding="utf-8")
            cmd.extend(["--e2e-report", str(synth), "--no-companions"])
        out_json = td_path / "out_audit.json"
        cmd.extend(["--json-out", str(out_json)])

        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"CLI failed ({proc.returncode}):\n{proc.stderr}\n{proc.stdout}"
        assert out_json.is_file()
        parsed = json.loads(out_json.read_text(encoding="utf-8"))
        for key in (
            "roofline",
            "conservation_summary",
            "excluded_crossed_ridge_kernels",
            "category_breakdown",
            "actionable_targets",
        ):
            assert key in parsed, f"Missing key {key} in CLI JSON output"


def main() -> int:
    tests = [
        test_categorize_kernel_name_fixes,
        test_inflection_point_exclusion_and_conservation,
        test_companion_xray_and_ops_reconciliation,
        test_cli_json_output,
    ]
    for fn in tests:
        fn()
        print(f"[PASS] {fn.__name__}")
    print("ALL TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
