"""Pure CPU unit tests for planner, profiler config, and kernel fragmentation audit."""

from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Iterator

import pytest

import audit_kernel_fragmentation as akf
import colab_profile_gdn2_landmark as prof
from speed.mla import compute_sdpa_output_gate_dim
from speed.mla.native import NativeMLASelfAttention
from speed.model.config import plan_fine_grained_recompute_schedule

REPO_ROOT = Path(__file__).resolve().parent.parent.parent

_MANAGED_ENV_KEYS = (
    "GATED_ATTENTION",
    "GATED_ATTENTION_GRANULARITY",
    "GATED_ATTENTION_HEAD_SPECIFIC",
    "GATED_ATTENTION_ACTIVATION",
    "FP8_ENABLED",
    "SM120_FP4_ENABLED",
    "FP8_SCOPE",
    "MLA_QKV_A_PRECISION",
    "MLA_FUSE_GATE_O_PROJ",
    "MLA_FUSED_PIPELINE",
    "MLA_SLIM_SAVED_ACT",
    "GDN2_HEAD_DIM",
    "GDN2_EXPAND_V",
    "GDN2_BW_RANK",
    "GDN2_RECOMPUTE_SKIP_CORE",
    "RECOMPUTE_VRAM_BUDGET_FRAC",
)


@contextmanager
def _patched_env(overrides: dict[str, str | None]) -> Iterator[None]:
    prev = {k: os.environ.get(k) for k in set(_MANAGED_ENV_KEYS) | set(overrides.keys())}
    try:
        for k in _MANAGED_ENV_KEYS:
            os.environ.pop(k, None)
        for k, v in overrides.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        yield
    finally:
        for k, v in prev.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _l40s_gpu() -> prof.GpuSpec:
    return prof._lookup_gpu_spec("NVIDIA L40S", 8, 9, 142, 44.442)


def _build_l40s_profile_cfg(*, precision: str = "fp8", use_te: bool = True) -> tuple[object, dict]:
    return prof._build_e2e_config(
        gpu=_l40s_gpu(),
        mixer="gdn2",
        n_layer=32,
        n_embd=1280,
        n_head=20,
        batch_size=1,
        seq_len=16384,
        logical_chunks=4,
        loop_steps=2,
        checkpoint_mode="auto",
        precision=precision,
        mtp_enabled=True,
        block_size=64,
        block_top_m=32,
        hisa_top_k=0,
        route_tile=64,
        gdn2_fuse_in_norm=False,
        use_te=use_te,
        use_flash=True,
        use_cutce=False,
        use_liger=False,
        muon_offload_cpu=True,
    )


def _synthetic_e2e_report() -> dict:
    return {
        "gpu": {"name": "NVIDIA L40S", "peak_bw_gbs": 864.0, "peak_bf16_tflops": 362.0, "peak_fp8_tflops": 733.0},
        "calibration": {"hbm_bw_gbs": 630.9, "gemm_tflops": 265.2, "kernel_launch_us": 4.67},
        "e2e": {
            "nvml": {"sm_clock_mhz": {"mean": 2122.9}, "max_sm_clock_mhz": 2520.0},
            "step_timing": {"phases_ms": {"optimizer_step": 148.5}},
            "runtime_counters": {"compressed_mlp": {"fwd_hits": 1624}, "loss": {"fp8_hybrid_hits": 25}},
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
                        "total_ms": 250.0,
                        "avg_us": 2500.0,
                    },
                    {
                        "name": "_mla_landmark_bshd_dq_kernel",
                        "category": "MLA_LANDMARK",
                        "calls": 100,
                        "total_ms": 150.0,
                        "avg_us": 1500.0,
                    },
                    {
                        "name": "_fused_gate_bwd_kernel",
                        "category": "MLA_LANDMARK",
                        "calls": 200,
                        "total_ms": 100.0,
                        "avg_us": 500.0,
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


@pytest.mark.cpu
def test_profiler_config_headwise_and_fp8_defaults() -> None:
    with _patched_env({}):
        cfg, meta = _build_l40s_profile_cfg(precision="fp8", use_te=True)

    assert cfg.gated_attention_enabled is True
    assert cfg.gated_attention_granularity == "headwise"
    assert cfg.fp8_scope == "mlp_mla_kda_qkv_o"
    assert cfg.mla_qkv_a_precision == "bf16"
    assert cfg.mla_fp8_slim_act is True
    assert meta["mla_fp8_slim_act"] is True

    mla = NativeMLASelfAttention(cfg)
    assert mla.sdpa_output_gate_dim == 20
    assert tuple(mla.qkv_a_proj.weight.shape) == (548, 1280)

    with _patched_env({"GATED_ATTENTION_GRANULARITY": "elementwise", "FP8_SCOPE": "mlp_kda_qkv_o"}):
        cfg_elem, _ = _build_l40s_profile_cfg(precision="fp8", use_te=True)
    assert cfg_elem.mla_fp8_slim_act is False
    mla_elem = NativeMLASelfAttention(cfg_elem)
    assert mla_elem.sdpa_output_gate_dim == 1280
    assert tuple(mla_elem.qkv_a_proj.weight.shape) == (1808, 1280)


@pytest.mark.cpu
def test_flops_breakdown_responds_to_mla_gate_dim() -> None:
    common = dict(
        batch_size=1,
        seq_len=16384,
        real_seq_len=16128,
        logical_chunks=4,
        loop_steps=2,
        n_layer=32,
        n_embd=1280,
        n_head=20,
        vocab_size=65536,
        mixer="gdn2",
        mla_kv_rank=256,
        mla_q_rank=256,
        mla_nope_dim=48,
        mla_rope_dim=16,
        mla_v_dim=64,
    )
    gate_head = compute_sdpa_output_gate_dim(True, "headwise", True, 20, 64)
    gate_elem = compute_sdpa_output_gate_dim(True, "elementwise", True, 20, 64)
    assert gate_head == 20 and gate_elem == 1280

    fl_default = prof.estimate_model_flops_per_step(**common)
    fl_head = prof.estimate_model_flops_per_step(**common, mla_gate_dim=gate_head)
    fl_elem = prof.estimate_model_flops_per_step(**common, mla_gate_dim=gate_elem)
    fl_none = prof.estimate_model_flops_per_step(**common, mla_gate_dim=0)

    assert fl_default == fl_head
    assert fl_none["useful_total_tflops"] < fl_head["useful_total_tflops"] < fl_elem["useful_total_tflops"]

    expected_delta = 3.0 * (2.0 * 16384 * 1280 * (gate_elem - gate_head)) * 8 * 2 * 4 / 1e12
    assert abs((fl_elem["useful_total_tflops"] - fl_head["useful_total_tflops"]) - expected_delta) < 1e-3


@pytest.mark.cpu
def test_kernel_categorization_and_ridge_exclusion() -> None:
    cases = [
        ("sm89_xmma_gemm_e4m3e5m2bf16_e4m3e5m2f32_f32_tn_n_tilesize256x64x64", "GEMM_TC"),
        ("void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16>", "GEMM_TC"),
        ("void cublasLt::splitKreduce_kernel<32, 16, int, __nv_bfloat16>", "NORM_ACT_ELEM"),
        ("_fused_gate_bwd_kernel", "MLA_LANDMARK"),
        ("_mla_landmark_bshd_dq_kernel", "MLA_LANDMARK"),
        ("_mla_landmark_bshd_dkdv_kernel", "MLA_LANDMARK"),
        ("mla_topk_route_kernel", "MLA_LANDMARK"),
    ]
    for name, expected in cases:
        assert prof.categorize_kernel_name(name) == expected
        assert akf.canonical_categorize_kernel(name) == expected

    audit = akf.audit_e2e_report(_synthetic_e2e_report())
    cs = audit["conservation_summary"]
    assert abs((cs["excluded_crossed_ridge_ms"] + cs["below_ridge_ms"]) - cs["sum_kernel_ms"]) < 0.05
    assert cs["excluded_crossed_ridge_calls"] + cs["below_ridge_calls"] == cs["total_kernel_launches"]

    excl = {k["name"] for k in audit["excluded_crossed_ridge_kernels"]}
    assert "_mla_landmark_bshd_dq_kernel" in excl
    assert "_mla_landmark_bshd_dkdv_kernel" in excl
    assert "_fused_gate_bwd_kernel" not in excl


@pytest.mark.cpu
def test_calibrated_mla_slim_act_planner() -> None:
    l40s_vram_b = int(44.442 * (1 << 30))
    base_kwargs = dict(
        kda_mixer="gdn2",
        sm120_fp4_enabled=False,
        n_layer=32,
        n_embd=1280,
        n_head=20,
        head_dim=64,
        expand_v=2.0,
        gdn2_bw_rank=128,
        kda_to_mla_ratio=3,
        batch_size=1,
        seq_len=16384,
        logical_chunks=4,
        loop_steps=2,
        mtp_enabled=True,
        total_vram_bytes=l40s_vram_b,
        budget_frac="auto",
        muon_offload_cpu=True,
        mlp_fc1_supported=False,
    )
    p_default = plan_fine_grained_recompute_schedule(**base_kwargs)
    p_false = plan_fine_grained_recompute_schedule(**base_kwargs, mla_fp8_slim_act=False)
    assert p_default == p_false
    assert p_default["summary"]["outer_ckpt_count"] == 21

    p_slim = plan_fine_grained_recompute_schedule(**base_kwargs, mla_fp8_slim_act=True)
    assert p_slim["summary"]["est_peak_gib"] <= p_slim["summary"]["budget_gib"]
    assert (p_default["summary"]["outer_ckpt_count"] - p_slim["summary"]["outer_ckpt_count"]) >= 2


@pytest.mark.cpu
def test_audit_cli_synthetic_json_roundtrip() -> None:
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        synth = td_path / "synth_e2e.json"
        synth.write_text(json.dumps(_synthetic_e2e_report()), encoding="utf-8")
        out_json = td_path / "out_audit.json"
        proc = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "scripts/audit_kernel_fragmentation.py"),
                "--e2e-report",
                str(synth),
                "--no-companions",
                "--json-out",
                str(out_json),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"CLI failed:\n{proc.stderr}\n{proc.stdout}"
        parsed = json.loads(out_json.read_text(encoding="utf-8"))
        for key in ("roofline", "conservation_summary", "excluded_crossed_ridge_kernels", "category_breakdown"):
            assert key in parsed
