"""Pure CPU unit tests for planner, profiler config, and kernel fragmentation audit."""

from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from typing import Any, Callable, Iterator

import pytest

import audit_gdn2_cuobjdump as agc
import audit_kernel_fragmentation as akf
import bench as prof
from speed.gdn2 import cuda_kernels as gdn2_ck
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
        loop_steps=1,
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
    assert cfg.mla_qkv_a_precision == "fp8"
    assert cfg.gdn2_fgbw_down_precision == "fp8"
    assert cfg.mla_fp8_slim_act is True
    assert meta["mla_fp8_slim_act"] is True

    with _patched_env({"SM120_FP8_GEMM": "0"}):
        cfg_no_sm120, _ = _build_l40s_profile_cfg(precision="fp8", use_te=True)
    assert cfg_no_sm120.mla_qkv_a_precision == "bf16"
    assert cfg_no_sm120.gdn2_fgbw_down_precision == "bf16"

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
        ("ncclDevKernel_AllReduce_Sum_bf16_RING_LL", "COMM_NCCL"),
        ("ncclDevKernel_AllGather_RING_LL", "COMM_NCCL"),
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
def test_rtx5090_fp8_compressed_mlp_recompute_planner() -> None:
    rtx5090_vram_b = int(32110.9 * (1 << 20))
    common = dict(
        kda_mixer="gdn2",
        sm120_fp4_enabled=False,
        n_embd=1280,
        n_head=20,
        head_dim=64,
        expand_v=2.0,
        gdn2_bw_rank=128,
        kda_to_mla_ratio=3,
        batch_size=1,
        seq_len=16384,
        logical_chunks=2,
        loop_steps=2,
        mtp_enabled=True,
        total_vram_bytes=rtx5090_vram_b,
        budget_frac="auto",
        muon_offload_cpu=True,
        mlp_fc1_supported=False,
        fp8_mlp_compress_act=True,
        mla_fp8_slim_act=True,
        extra_ce_scratch_b=(480 << 20),
    )
    # 16Lx2 on RTX 5090: fits under budget with 0 FP8 MLP outer checkpoints (avoiding redundant ~169ms recompute)
    p16 = plan_fine_grained_recompute_schedule(n_layer=16, **common)
    assert p16["summary"]["est_peak_gib"] <= p16["summary"]["budget_gib"]
    assert p16["fp8_mlp_outer_ckpt_blocks"] == ()
    assert p16["gdn2_exclude_o_proj"] == "1"

    # 32Lx2 on RTX 5090 (calibrated against 16K Drv=28.57G & 4Kxmb2 20-layer h_only):
    # with extra_ce=480M (e2e) keeps <=23 outer ckpts + >=1 h_only + save_o promotions and 0 MLP outer ckpt.
    p32 = plan_fine_grained_recompute_schedule(n_layer=32, **common)
    assert p32["summary"]["est_peak_gib"] <= p32["summary"]["budget_gib"]
    assert p32["gdn2_exclude_o_proj"] == "1"
    assert p32["summary"]["outer_ckpt_count"] <= 23
    assert p32["summary"]["trunk_gdn2_tiers"].get("h_only", 0) >= 1
    assert p32["summary"]["outer_save_o_count"] >= 1
    assert p32["fp8_mlp_outer_ckpt_blocks"] == ()
    assert p32["mtp_checkpoint_block"] is False

    # train.py default (fused_chunked_ce extra_ce=0, sm120_fp8_mlp_epilogue=True) gets 2 h_only + >=2 save_o under budget
    p32_train = plan_fine_grained_recompute_schedule(
        n_layer=32, **{**common, "extra_ce_scratch_b": 0, "sm120_fp8_mlp_epilogue": True}
    )
    assert p32_train["summary"]["est_peak_gib"] <= p32_train["summary"]["budget_gib"]
    assert p32_train["summary"]["outer_ckpt_count"] == 22
    assert p32_train["summary"]["trunk_gdn2_tiers"].get("h_only", 0) >= 2
    assert p32_train["summary"]["outer_save_o_count"] >= 2

    # Progressive Stage-1 4Kxmb2 on RTX 5090: calibrated lr_gate_save_b prevents over-promoting h_only
    # (keeps >=5 outer_ckpt layers so measured DrvMax stays <= ~28.5 GiB / FreeMin >= 2.0 GiB).
    p32_4k_mb2 = plan_fine_grained_recompute_schedule(
        n_layer=32,
        **{
            **common,
            "batch_size": 2,
            "seq_len": 4096,
            "logical_chunks": 1,
            "extra_ce_scratch_b": 0,
            "sm120_fp8_mlp_epilogue": True,
        },
    )
    assert p32_4k_mb2["summary"]["est_peak_gib"] <= p32_4k_mb2["summary"]["budget_gib"]
    assert p32_4k_mb2["summary"]["outer_ckpt_count"] >= 5
    assert p32_4k_mb2["fp8_mlp_outer_ckpt_blocks"] == ()
    # Regression guard: config.py MUST resolve muon_offload_cpu jointly with planner (avoids phantom charge)
    cfg_src = (REPO_ROOT / "speed/model/config.py").read_text(encoding="utf-8")
    assert "resolve_muon_offload_cpu(" in cfg_src or "muon_offload_cpu=True" in cfg_src

    # Explicit fp8_mlp_checkpoint="1" checkpoints all trunk MLPs; ultra-tight 24 GiB triggers Step 9 automatically
    p32_force = plan_fine_grained_recompute_schedule(n_layer=32, fp8_mlp_checkpoint="1", **common)
    assert len(p32_force["fp8_mlp_outer_ckpt_blocks"]) == 32
    tight_kwargs = dict(common)
    tight_kwargs["total_vram_bytes"] = int(24.0 * (1 << 30))
    p32_tight = plan_fine_grained_recompute_schedule(n_layer=32, **tight_kwargs)
    assert len(p32_tight["fp8_mlp_outer_ckpt_blocks"]) > 0
    assert p32_tight["summary"]["est_peak_gib"] <= p32_tight["summary"]["budget_gib"]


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


# =============================================================================
# cuobjdump -res-usage per-.so parser, inspector, and fail-closed resource gate
# =============================================================================

_SAMPLE_GDN2_CUDA_SM120_CUOBJDUMP = """\
Fatbin elf code:
================
arch = sm_120a
code version = [1,7]
host = linux
compile_size = 64bit

Resource usage:
 Common:
  GLOBAL:0 CONSTANT[2]:64
 Function _Z27gdn2_fwd_h_o_rmsnorm_kernelILb0ELb0EEvPK13__nv_bfloat16S2_S2_PKfS4_PS0_PfS5_iiiiii:
  REG:96 STACK:0 SHARED:49152 LOCAL:0 CONSTANT[0]:640 TEXTURE:0 SURFACE:0 SAMPLER:0
 Function _Z27gdn2_fwd_h_o_rmsnorm_kernelILb1ELb1EEvPK13__nv_bfloat16S2_S2_PKfS4_PS0_PfS5_iiiiii:
  REG:128 STACK:0
  SHARED:65536 LOCAL:0 CONSTANT[0]:656 TEXTURE:0 SURFACE:0 SAMPLER:0

Fatbin elf code:
================
arch = sm_120a
code version = [1,7]
host = linux
compile_size = 64bit

Resource usage:
 Common:
  GLOBAL:64 CONSTANT[3]:16
 Function _Z32gdn2_rmsnorm_gate_bwd_pers_kernelILi128ELi4EEvPK13__nv_bfloat16S2_PKfS2_PS0_S5_Pfiiiii:
  REG:80 STACK:0 SHARED:32768 LOCAL:0 CONSTANT[0]:528 TEXTURE:0 SURFACE:0 SAMPLER:0
 Function _Z34gdn2_rmsnorm_gate_bwd_reduce_kernelILi128ELi4EEvPK13__nv_bfloat16S2_PKfS2_PS0_S5_Pfiiiii:
  REG:72 STACK:0 SHARED:28672 LOCAL:0 CONSTANT[0]:528 TEXTURE:0 SURFACE:0 SAMPLER:0
 Function _Z34gdn2_rmsnorm_gate_bwd_reduce_kernelILi64ELi2EEvPK13__nv_bfloat16S2_PKfS2_PS0_S5_Pfiiiii:
  REG:64 LOCAL:0 CONSTANT[0]:384

Fatbin elf code:
================
arch = sm_120a
code version = [1,7]
host = linux
compile_size = 64bit

Resource usage:
 Common:
  GLOBAL:128 SHARED:98304 LOCAL:64 STACK:32 CONSTANT[2]:64
 Function _Z24gdn2_bwd_cp_fused_kernelILi128ELi128EEvPK13__nv_bfloat16S2_S2_PKfPS0_PfS5_iiii:
  REG:112 STACK:0 SHARED:45056 LOCAL:0 CONSTANT[0]:608 TEXTURE:0 SURFACE:0 SAMPLER:0
 Function _Z24gdn2_bwd_cp_fused_kernelILi64ELi128EEvPK13__nv_bfloat16S2_S2_PKfPS0_PfS5_iiii:
  REG:104 STACK:0 SHARED:40960 LOCAL:0 CONSTANT[0]:592 TEXTURE:0 SURFACE:0 SAMPLER:0
"""

_SAMPLE_GDN2_INTRACARD_CP_SM120_CUOBJDUMP = """\
Fatbin elf code:
================
arch = sm_120a
code version = [1,7]
host = linux
compile_size = 64bit

Resource usage:
 Common:
  GLOBAL:0 CONSTANT[2]:32
 Function _Z32gdn2_cp_prepare_sm_fwd_v2_kernelILi1EEvPK13__nv_bfloat16S2_PKfPS0_Pfiiii:
  REG:144 STACK:0 SHARED:73728 LOCAL:0 CONSTANT[0]:576 TEXTURE:0 SURFACE:0 SAMPLER:0
 Function _Z32gdn2_cp_prepare_sm_fwd_v2_kernelILi2EEvPK13__nv_bfloat16S2_PKfPS0_Pfiiii:
  REG:136 STACK:0 SHARED:69632 LOCAL:0 CONSTANT[0]:576 TEXTURE:0 SURFACE:0 SAMPLER:0

Fatbin elf code:
================
arch = sm_120a
code version = [1,7]
host = linux
compile_size = 64bit

Resource usage:
 Common:
  GLOBAL:0
 Function _Z27gdn2_cp_merge_chunk_statev:
  REG:48 STACK:0 SHARED:4096 LOCAL:0 CONSTANT[0]:400 TEXTURE:0 SURFACE:0 SAMPLER:0
"""


def _make_fake_so_pair(tmp_path: Path) -> tuple[Path, Path]:
    so_cuda = tmp_path / "gdn2_cuda_sm120_ext.so"
    so_cp = tmp_path / "gdn2_intracard_cp_sm120_ext.so"
    so_cuda.write_bytes(b"\x7fELFfake-gdn2-cuda")
    so_cp.write_bytes(b"\x7fELFfake-gdn2-intracard-cp")
    return so_cuda, so_cp


def _make_strict_cuobjdump_runner(
    outputs_by_path: dict[str, tuple[int, str, str]],
    recorded_calls: list[list[str]],
) -> Callable[..., subprocess.CompletedProcess[str]]:
    """Fake ``subprocess.run`` enforcing real ``cuobjdump`` single-input-file behavior."""

    def _fake_run(
        cmd: list[str] | tuple[str, ...],
        *,
        capture_output: bool = False,
        text: bool = False,
        check: bool = False,
        **_kwargs: Any,
    ) -> subprocess.CompletedProcess[str]:
        cmd_list = [os.fspath(c) for c in cmd]
        recorded_calls.append(cmd_list)
        if not cmd_list or cmd_list[0] != "cuobjdump":
            return subprocess.CompletedProcess(
                cmd_list, 127, stdout="", stderr=f"unexpected command: {cmd_list!r}\n"
            )
        if len(cmd_list) != 3 or cmd_list[1] != "-res-usage":
            return subprocess.CompletedProcess(
                cmd_list,
                1,
                stdout="",
                stderr="cuobjdump fatal   : Only one input file allowed\n",
            )
        target_path = cmd_list[2]
        if target_path not in outputs_by_path:
            return subprocess.CompletedProcess(
                cmd_list,
                1,
                stdout="",
                stderr=f"cuobjdump fatal   : Input file '{target_path}' could not be opened\n",
            )
        rc, stdout, stderr = outputs_by_path[target_path]
        return subprocess.CompletedProcess(cmd_list, rc, stdout=stdout, stderr=stderr)

    return _fake_run


def _extract_summary_json_from_stdout(stdout: str) -> dict[str, Any]:
    marker = "CUOBJDUMP_SUMMARY_JSON:"
    for line in stdout.splitlines():
        if marker in line:
            raw_json = line.split(marker, 1)[1].strip()
            return json.loads(raw_json)
    raise AssertionError(f"Expected {marker!r} in stdout, got:\n{stdout}")


@pytest.mark.cpu
def test_cuobjdump_per_so_invocation_and_two_so_aggregation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    so_cuda, so_cp = _make_fake_so_pair(tmp_path)
    calls: list[list[str]] = []
    fake_run = _make_strict_cuobjdump_runner(
        {
            str(so_cuda): (0, _SAMPLE_GDN2_CUDA_SM120_CUOBJDUMP, ""),
            str(so_cp): (0, _SAMPLE_GDN2_INTRACARD_CP_SM120_CUOBJDUMP, ""),
        },
        calls,
    )

    # Sanity-check that the fake itself rejects multi-file cuobjdump calls like real CUDA.
    multi_probe = fake_run(["cuobjdump", "-res-usage", str(so_cuda), str(so_cp)])
    assert multi_probe.returncode == 1
    assert "cuobjdump fatal   : Only one input file allowed" in multi_probe.stderr
    calls.clear()

    monkeypatch.setattr(gdn2_ck.subprocess, "run", fake_run)

    report = gdn2_ck.run_cuobjdump_res_usage([so_cuda, so_cp])

    assert calls == [
        ["cuobjdump", "-res-usage", str(so_cuda)],
        ["cuobjdump", "-res-usage", str(so_cp)],
    ]
    assert report["errors"] == []
    assert report["libpaths"] == [str(so_cuda), str(so_cp)]
    assert report["total_kernels"] == 10
    assert report["global_max_REG"] == 144
    assert report["global_max_SHARED"] == 73728
    assert report["global_max_LOCAL"] == 0
    assert report["global_max_STACK"] == 0

    assert len(report["per_file"]) == 2
    assert report["per_file"][0]["libpath"] == str(so_cuda)
    assert report["per_file"][0]["returncode"] == 0
    assert report["per_file"][0]["count"] == 7
    assert report["per_file"][0]["error"] is None
    assert report["per_file"][1]["libpath"] == str(so_cp)
    assert report["per_file"][1]["returncode"] == 0
    assert report["per_file"][1]["count"] == 3
    assert report["per_file"][1]["error"] is None

    by_lib = {str(so_cuda): 0, str(so_cp): 0}
    for entry in report["entries"]:
        by_lib[entry["libpath"]] += 1
    assert by_lib == {str(so_cuda): 7, str(so_cp): 3}

    # Single Path/str input must be treated as one path, never iterated character-by-character.
    calls.clear()
    single_report = gdn2_ck.run_cuobjdump_res_usage(so_cuda)
    assert calls == [["cuobjdump", "-res-usage", str(so_cuda)]]
    assert single_report["total_kernels"] == 7

    # Duplicate .so paths passed to audit_cuobjdump_gate are deduplicated (1 call per unique .so).
    calls.clear()
    rc_dup, summary_dup, failures_dup = agc.audit_cuobjdump_gate([so_cuda, so_cuda, so_cp])
    assert rc_dup == 0 and failures_dup == []
    assert calls == [
        ["cuobjdump", "-res-usage", str(so_cuda)],
        ["cuobjdump", "-res-usage", str(so_cp)],
    ]
    assert summary_dup["total_kernels"] == 10

    with pytest.raises(ValueError, match="at least one"):
        gdn2_ck.run_cuobjdump_res_usage([])


@pytest.mark.cpu
def test_cuobjdump_multi_fatbin_sm120a_parsing_and_no_bleed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    so_cuda, so_cp = _make_fake_so_pair(tmp_path)

    parsed_cuda = gdn2_ck.parse_cuobjdump_res_usage(
        _SAMPLE_GDN2_CUDA_SM120_CUOBJDUMP, lib_path=str(so_cuda)
    )
    parsed_cp = gdn2_ck.parse_cuobjdump_res_usage(_SAMPLE_GDN2_INTRACARD_CP_SM120_CUOBJDUMP)

    assert len(parsed_cuda) == 7
    assert len(parsed_cp) == 3
    assert all(e["libpath"] == str(so_cuda) for e in parsed_cuda)
    assert all("libpath" not in e for e in parsed_cp)

    cuda_by_sym = {e["symbol"]: e for e in parsed_cuda}
    # Multi-line resource block parsed intact.
    assert cuda_by_sym[
        "_Z27gdn2_fwd_h_o_rmsnorm_kernelILb1ELb1EEvPK13__nv_bfloat16S2_S2_PKfS4_PS0_PfS5_iiiiii"
    ] == {
        "symbol": "_Z27gdn2_fwd_h_o_rmsnorm_kernelILb1ELb1EEvPK13__nv_bfloat16S2_S2_PKfS4_PS0_PfS5_iiiiii",
        "REG": 128,
        "SHARED": 65536,
        "LOCAL": 0,
        "STACK": 0,
        "libpath": str(so_cuda),
    }
    # Zero backward bleed from Fatbin 3 Common: (SHARED:98304 LOCAL:64 STACK:32) into Fatbin 2's tail kernel.
    assert cuda_by_sym[
        "_Z34gdn2_rmsnorm_gate_bwd_reduce_kernelILi64ELi2EEvPK13__nv_bfloat16S2_PKfS2_PS0_S5_Pfiiiii"
    ] == {
        "symbol": "_Z34gdn2_rmsnorm_gate_bwd_reduce_kernelILi64ELi2EEvPK13__nv_bfloat16S2_PKfS2_PS0_S5_Pfiiiii",
        "REG": 64,
        "SHARED": 0,
        "LOCAL": 0,
        "STACK": 0,
        "libpath": str(so_cuda),
    }
    # Zero forward bleed from Fatbin 3 Common: into Fatbin 3's first kernel.
    assert cuda_by_sym[
        "_Z24gdn2_bwd_cp_fused_kernelILi128ELi128EEvPK13__nv_bfloat16S2_S2_PKfPS0_PfS5_iiii"
    ] == {
        "symbol": "_Z24gdn2_bwd_cp_fused_kernelILi128ELi128EEvPK13__nv_bfloat16S2_S2_PKfPS0_PfS5_iiii",
        "REG": 112,
        "SHARED": 45056,
        "LOCAL": 0,
        "STACK": 0,
        "libpath": str(so_cuda),
    }
    assert all("Common" not in e["symbol"] and "Fatbin" not in e["symbol"] for e in parsed_cuda)

    # Inline Function metrics + incomplete Function header must not bleed across adjacent Functions.
    edge_dump = """\
Fatbin elf code:
Resource usage:
 Function _Zincomplete_stubv:
  REG:32 SHARED:8192
 Function _Zinline_kernelv: REG:40 STACK:0 SHARED:2048 LOCAL:0
"""
    edge_parsed = gdn2_ck.parse_cuobjdump_res_usage(edge_dump)
    assert edge_parsed == [
        {
            "symbol": "_Zinline_kernelv",
            "REG": 40,
            "SHARED": 2048,
            "LOCAL": 0,
            "STACK": 0,
        }
    ]

    calls: list[list[str]] = []
    monkeypatch.setattr(
        gdn2_ck.subprocess,
        "run",
        _make_strict_cuobjdump_runner(
            {
                str(so_cuda): (0, _SAMPLE_GDN2_CUDA_SM120_CUOBJDUMP, ""),
                str(so_cp): (0, _SAMPLE_GDN2_INTRACARD_CP_SM120_CUOBJDUMP, ""),
            },
            calls,
        ),
    )
    monkeypatch.setattr(
        gdn2_ck, "load_gdn2_cuda_ext", lambda **_kw: SimpleNamespace(__file__=str(so_cuda))
    )

    expected_cuda_targets = {
        "gdn2_fwd_h_o_rmsnorm_kernel": (2, 128, 65536, 0, 0),
        "gdn2_rmsnorm_gate_bwd_pers_kernel": (1, 80, 32768, 0, 0),
        "gdn2_rmsnorm_gate_bwd_reduce_kernel": (2, 72, 28672, 0, 0),
        "gdn2_bwd_cp_fused_kernel": (2, 112, 45056, 0, 0),
    }
    for sym, (cnt, reg, smem, loc, stk) in expected_cuda_targets.items():
        res = gdn2_ck.inspect_gdn2_cuda_kernel_resources(sym)
        assert res["libpath"] == str(so_cuda)
        assert res["symbol_substr"] == sym
        assert (res["count"], res["max_REG"], res["max_SHARED"], res["max_LOCAL"], res["max_STACK"]) == (
            cnt,
            reg,
            smem,
            loc,
            stk,
        )

    calls.clear()
    rc, summary, failures = agc.audit_cuobjdump_gate(
        [so_cuda, so_cp],
        require_kernels=(*agc.DEFAULT_PHASE3_TARGET_KERNELS, "gdn2_cp_prepare_sm_fwd_v2_kernel"),
    )
    assert rc == 0
    assert failures == []
    assert calls == [
        ["cuobjdump", "-res-usage", str(so_cuda)],
        ["cuobjdump", "-res-usage", str(so_cp)],
    ]
    assert summary["total_kernels"] == 10
    assert summary["global_max_REG"] == 144
    assert summary["global_max_SHARED"] == 73728
    assert summary["global_max_LOCAL"] == 0
    assert summary["global_max_STACK"] == 0
    assert summary["targets"] == {
        "gdn2_fwd_h_o_rmsnorm_kernel": {
            "count": 2,
            "max_REG": 128,
            "max_SHARED": 65536,
            "max_LOCAL": 0,
            "max_STACK": 0,
        },
        "gdn2_rmsnorm_gate_bwd_pers_kernel": {
            "count": 1,
            "max_REG": 80,
            "max_SHARED": 32768,
            "max_LOCAL": 0,
            "max_STACK": 0,
        },
        "gdn2_bwd_cp_fused_kernel": {
            "count": 2,
            "max_REG": 112,
            "max_SHARED": 45056,
            "max_LOCAL": 0,
            "max_STACK": 0,
        },
        "gdn2_cp_prepare_sm_fwd_v2_kernel": {
            "count": 2,
            "max_REG": 144,
            "max_SHARED": 73728,
            "max_LOCAL": 0,
            "max_STACK": 0,
        },
    }


@pytest.mark.cpu
def test_cuobjdump_fail_closed_diagnostics_and_print_before_assert(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    so_cuda, so_cp = _make_fake_so_pair(tmp_path)
    monkeypatch.setattr(
        gdn2_ck, "load_gdn2_cuda_ext", lambda **_kw: SimpleNamespace(__file__=str(so_cuda))
    )

    # 1) Non-zero cuobjdump exit code -> raw stdout/stderr + CUOBJDUMP_SUMMARY_JSON + json_out before failing.
    calls: list[list[str]] = []
    monkeypatch.setattr(
        gdn2_ck.subprocess,
        "run",
        _make_strict_cuobjdump_runner(
            {
                str(so_cuda): (
                    1,
                    "partial cuobjdump banner\n",
                    "cuobjdump fatal   : Only one input file allowed\n",
                )
            },
            calls,
        ),
    )
    json_nonzero = tmp_path / "nonzero_summary.json"
    rc, summary, failures = agc.audit_cuobjdump_gate(
        [so_cuda],
        require_kernels=agc.DEFAULT_PHASE3_TARGET_KERNELS,
        json_out=json_nonzero,
    )
    out = capsys.readouterr().out
    assert rc == 1
    assert failures
    assert "partial cuobjdump banner" in out
    assert "cuobjdump fatal   : Only one input file allowed" in out
    assert out.index("RAW cuobjdump output") < out.index("CUOBJDUMP_SUMMARY_JSON:") < out.index("FAILURES:")
    printed_summary = _extract_summary_json_from_stdout(out)
    assert printed_summary == summary
    assert summary["per_file"][0]["returncode"] == 1
    assert json_nonzero.is_file()
    assert json.loads(json_nonzero.read_text(encoding="utf-8")) == summary

    with pytest.raises(RuntimeError) as exc_nonzero:
        gdn2_ck.inspect_gdn2_cuda_kernel_resources("gdn2_fwd_h_o_rmsnorm_kernel")
    msg_nonzero = str(exc_nonzero.value)
    assert "rc=1" in msg_nonzero
    assert "partial cuobjdump banner" in msg_nonzero
    assert "cuobjdump fatal   : Only one input file allowed" in msg_nonzero

    # 2) rc=0 with garbage stdout (0 parsed functions) -> fails closed with raw output before failing.
    calls.clear()
    monkeypatch.setattr(
        gdn2_ck.subprocess,
        "run",
        _make_strict_cuobjdump_runner(
            {
                str(so_cuda): (
                    0,
                    "ELF section dump without Resource usage table\n",
                    "warning: fatbin payload empty\n",
                )
            },
            calls,
        ),
    )
    json_zero_parsed = tmp_path / "zero_parsed_summary.json"
    rc, summary, failures = agc.audit_cuobjdump_gate(
        [so_cuda],
        require_kernels=("gdn2_fwd_h_o_rmsnorm_kernel",),
        json_out=json_zero_parsed,
    )
    out = capsys.readouterr().out
    assert rc == 1
    assert summary["total_kernels"] == 0
    assert any("0 CUDA" in f or "No CUDA functions" in f for f in failures)
    assert "ELF section dump without Resource usage table" in out
    assert "warning: fatbin payload empty" in out
    assert out.index("RAW cuobjdump output") < out.index("CUOBJDUMP_SUMMARY_JSON:") < out.index("FAILURES:")
    assert _extract_summary_json_from_stdout(out) == summary
    assert json_zero_parsed.is_file()
    assert json.loads(json_zero_parsed.read_text(encoding="utf-8")) == summary

    with pytest.raises(RuntimeError) as exc_zero:
        gdn2_ck.inspect_gdn2_cuda_kernel_resources("gdn2_fwd_h_o_rmsnorm_kernel")
    msg_zero = str(exc_zero.value)
    assert "0 CUDA kernel functions" in msg_zero
    assert "ELF section dump without Resource usage table" in msg_zero
    assert "warning: fatbin payload empty" in msg_zero

    # 3) Missing binary file -> fails closed with rc=1 (both alone and alongside a valid .so).
    missing_so = tmp_path / "missing_ext.so"
    calls.clear()
    monkeypatch.setattr(
        gdn2_ck.subprocess,
        "run",
        _make_strict_cuobjdump_runner(
            {str(so_cp): (0, _SAMPLE_GDN2_INTRACARD_CP_SM120_CUOBJDUMP, "")},
            calls,
        ),
    )
    json_missing = tmp_path / "missing_summary.json"
    rc, summary, failures = agc.audit_cuobjdump_gate([missing_so], json_out=json_missing)
    out = capsys.readouterr().out
    assert rc == 1
    assert calls == []
    assert summary["per_file"][0]["returncode"] == -1
    assert any("Binary not found" in f for f in failures)
    assert out.index("RAW cuobjdump output") < out.index("CUOBJDUMP_SUMMARY_JSON:") < out.index("FAILURES:")
    assert json_missing.is_file()
    assert json.loads(json_missing.read_text(encoding="utf-8")) == summary

    # Partial failure: one valid .so + one missing .so must still fail closed.
    rc_mixed, summary_mixed, failures_mixed = agc.audit_cuobjdump_gate([so_cp, missing_so])
    _ = capsys.readouterr()
    assert rc_mixed == 1
    assert summary_mixed["total_kernels"] == 3
    assert any("Binary not found" in f for f in failures_mixed)

    # inspect_gdn2_cuda_kernel_resources also fails closed on missing .so or missing symbol.
    monkeypatch.setattr(
        gdn2_ck, "load_gdn2_cuda_ext", lambda **_kw: SimpleNamespace(__file__=str(missing_so))
    )
    with pytest.raises(RuntimeError, match="not found"):
        gdn2_ck.inspect_gdn2_cuda_kernel_resources("gdn2_fwd_h_o_rmsnorm_kernel")

    monkeypatch.setattr(
        gdn2_ck, "load_gdn2_cuda_ext", lambda **_kw: SimpleNamespace(__file__=str(so_cp))
    )
    with pytest.raises(RuntimeError, match="gdn2_absent_symbol"):
        gdn2_ck.inspect_gdn2_cuda_kernel_resources("gdn2_absent_symbol")

    # Empty .so list fails closed and still prints CUOBJDUMP_SUMMARY_JSON before FAILURES.
    rc_empty, _, failures_empty = agc.audit_cuobjdump_gate([])
    out_empty = capsys.readouterr().out
    assert rc_empty == 1
    assert failures_empty
    assert out_empty.index("CUOBJDUMP_SUMMARY_JSON:") < out_empty.index("FAILURES:")

    # Missing cuobjdump binary (FileNotFoundError) fails closed with rc=127 and raw diagnostic.
    def _raise_enoent(*_args: Any, **_kwargs: Any) -> Any:
        raise FileNotFoundError("[Errno 2] No such file or directory: 'cuobjdump'")

    monkeypatch.setattr(gdn2_ck.subprocess, "run", _raise_enoent)
    monkeypatch.setattr(
        gdn2_ck, "load_gdn2_cuda_ext", lambda **_kw: SimpleNamespace(__file__=str(so_cuda))
    )
    json_enoent = tmp_path / "enoent_summary.json"
    rc_enoent, summary_enoent, failures_enoent = agc.audit_cuobjdump_gate(
        [so_cuda], json_out=json_enoent
    )
    out_enoent = capsys.readouterr().out
    assert rc_enoent == 1
    assert failures_enoent
    assert summary_enoent["per_file"][0]["returncode"] == 127
    assert "No such file or directory: 'cuobjdump'" in out_enoent
    assert (
        out_enoent.index("RAW cuobjdump output")
        < out_enoent.index("CUOBJDUMP_SUMMARY_JSON:")
        < out_enoent.index("FAILURES:")
    )
    assert json_enoent.is_file()
    with pytest.raises(RuntimeError) as exc_enoent:
        gdn2_ck.inspect_gdn2_cuda_kernel_resources("gdn2_fwd_h_o_rmsnorm_kernel")
    assert "rc=127" in str(exc_enoent.value)
    assert "cuobjdump" in str(exc_enoent.value)


@pytest.mark.cpu
def test_cuobjdump_resource_gate_violations_and_smem_boundary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    so_cuda, so_cp = _make_fake_so_pair(tmp_path)

    def _run_gate(
        cuda_txt: str,
        cp_txt: str,
        *,
        require_kernels: tuple[str, ...] = agc.DEFAULT_PHASE3_TARGET_KERNELS,
        max_shared_limits: tuple[tuple[str, int], ...] = (),
    ) -> tuple[int, dict[str, Any], list[str]]:
        calls: list[list[str]] = []
        monkeypatch.setattr(
            gdn2_ck.subprocess,
            "run",
            _make_strict_cuobjdump_runner(
                {str(so_cuda): (0, cuda_txt, ""), str(so_cp): (0, cp_txt, "")},
                calls,
            ),
        )
        return agc.audit_cuobjdump_gate(
            [so_cuda, so_cp],
            require_kernels=require_kernels,
            max_shared_limits=max_shared_limits,
        )

    # Clean baseline passes.
    rc, summary, failures = _run_gate(
        _SAMPLE_GDN2_CUDA_SM120_CUOBJDUMP, _SAMPLE_GDN2_INTRACARD_CP_SM120_CUOBJDUMP
    )
    assert rc == 0 and failures == [] and summary["global_max_LOCAL"] == 0 and summary["global_max_STACK"] == 0

    # Mutation 1: LOCAL > 0 on a required target kernel -> rc=1.
    cuda_local_spill = _SAMPLE_GDN2_CUDA_SM120_CUOBJDUMP.replace(
        "REG:112 STACK:0 SHARED:45056 LOCAL:0",
        "REG:112 STACK:0 SHARED:45056 LOCAL:16",
        1,
    )
    assert cuda_local_spill != _SAMPLE_GDN2_CUDA_SM120_CUOBJDUMP
    rc, summary, failures = _run_gate(cuda_local_spill, _SAMPLE_GDN2_INTRACARD_CP_SM120_CUOBJDUMP)
    assert rc == 1
    assert summary["global_max_LOCAL"] == 16
    assert summary["targets"]["gdn2_bwd_cp_fused_kernel"]["max_LOCAL"] == 16
    assert any("LOCAL" in f for f in failures)

    # Mutation 2: LOCAL > 0 on a non-target kernel in the second .so -> still fails with rc=1.
    cp_local_spill = _SAMPLE_GDN2_INTRACARD_CP_SM120_CUOBJDUMP.replace(
        "REG:48 STACK:0 SHARED:4096 LOCAL:0",
        "REG:48 STACK:0 SHARED:4096 LOCAL:8",
        1,
    )
    assert cp_local_spill != _SAMPLE_GDN2_INTRACARD_CP_SM120_CUOBJDUMP
    rc, summary, failures = _run_gate(_SAMPLE_GDN2_CUDA_SM120_CUOBJDUMP, cp_local_spill)
    assert rc == 1
    assert summary["global_max_LOCAL"] == 8
    assert any("Global LOCAL spill" in f for f in failures)

    # Mutation 3: STACK > 0 on a required target kernel -> rc=1.
    cuda_stack_use = _SAMPLE_GDN2_CUDA_SM120_CUOBJDUMP.replace(
        "REG:80 STACK:0 SHARED:32768 LOCAL:0",
        "REG:80 STACK:32 SHARED:32768 LOCAL:0",
        1,
    )
    assert cuda_stack_use != _SAMPLE_GDN2_CUDA_SM120_CUOBJDUMP
    rc, summary, failures = _run_gate(cuda_stack_use, _SAMPLE_GDN2_INTRACARD_CP_SM120_CUOBJDUMP)
    assert rc == 1
    assert summary["global_max_STACK"] == 32
    assert summary["targets"]["gdn2_rmsnorm_gate_bwd_pers_kernel"]["max_STACK"] == 32
    assert any("STACK" in f for f in failures)

    # Mutation 4: STACK > 0 on a non-target kernel in the second .so -> still fails with rc=1.
    cp_stack_use = _SAMPLE_GDN2_INTRACARD_CP_SM120_CUOBJDUMP.replace(
        "REG:48 STACK:0 SHARED:4096 LOCAL:0",
        "REG:48 STACK:16 SHARED:4096 LOCAL:0",
        1,
    )
    assert cp_stack_use != _SAMPLE_GDN2_INTRACARD_CP_SM120_CUOBJDUMP
    rc, summary, failures = _run_gate(_SAMPLE_GDN2_CUDA_SM120_CUOBJDUMP, cp_stack_use)
    assert rc == 1
    assert summary["global_max_STACK"] == 16
    assert any("Global STACK frame" in f for f in failures)

    # Mutation 5: Missing required target kernel -> rc=1.
    rc, summary, failures = _run_gate(
        _SAMPLE_GDN2_CUDA_SM120_CUOBJDUMP,
        _SAMPLE_GDN2_INTRACARD_CP_SM120_CUOBJDUMP,
        require_kernels=(*agc.DEFAULT_PHASE3_TARGET_KERNELS, "gdn2_missing_target_kernel"),
    )
    assert rc == 1
    assert summary["targets"]["gdn2_missing_target_kernel"]["count"] == 0
    assert any("Missing target kernel gdn2_missing_target_kernel" in f for f in failures)

    # Mutation 6: --max-shared exact boundary (== limit passes, > limit fails).
    rc_eq, _, failures_eq = _run_gate(
        _SAMPLE_GDN2_CUDA_SM120_CUOBJDUMP,
        _SAMPLE_GDN2_INTRACARD_CP_SM120_CUOBJDUMP,
        max_shared_limits=(
            ("gdn2_fwd_h_o_rmsnorm_kernel", 65536),
            ("gdn2_cp_prepare_sm_fwd_v2_kernel", 73728),
        ),
    )
    assert rc_eq == 0 and failures_eq == []

    rc_over, _, failures_over = _run_gate(
        _SAMPLE_GDN2_CUDA_SM120_CUOBJDUMP,
        _SAMPLE_GDN2_INTRACARD_CP_SM120_CUOBJDUMP,
        max_shared_limits=(("gdn2_fwd_h_o_rmsnorm_kernel", 65535),),
    )
    assert rc_over == 1
    assert any("exceeded SMEM ceiling" in f and "65536 > 65535" in f for f in failures_over)

    # Missing kernel listed only in max_shared_limits must also fail closed.
    rc_smem_missing, _, failures_smem_missing = _run_gate(
        _SAMPLE_GDN2_CUDA_SM120_CUOBJDUMP,
        _SAMPLE_GDN2_INTRACARD_CP_SM120_CUOBJDUMP,
        max_shared_limits=(("gdn2_nonexistent_smem_kernel", 65536),),
    )
    assert rc_smem_missing == 1
    assert any("Missing target kernel gdn2_nonexistent_smem_kernel" in f for f in failures_smem_missing)


@pytest.mark.cpu
def test_cuobjdump_cli_main_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert agc.DEFAULT_PHASE3_TARGET_KERNELS == (
        "gdn2_fwd_h_o_rmsnorm_kernel",
        "gdn2_rmsnorm_gate_bwd_pers_kernel",
        "gdn2_bwd_cp_fused_kernel",
    )

    so_cuda, so_cp = _make_fake_so_pair(tmp_path)
    calls: list[list[str]] = []
    monkeypatch.setattr(
        gdn2_ck.subprocess,
        "run",
        _make_strict_cuobjdump_runner(
            {
                str(so_cuda): (0, _SAMPLE_GDN2_CUDA_SM120_CUOBJDUMP, ""),
                str(so_cp): (0, _SAMPLE_GDN2_INTRACARD_CP_SM120_CUOBJDUMP, ""),
            },
            calls,
        ),
    )

    out_pass = tmp_path / "phase3_pass.json"
    rc_pass = agc.main(
        [
            "--default-phase3-targets",
            "--so",
            str(so_cuda),
            "--so",
            str(so_cp),
            "--max-shared",
            "gdn2_fwd_h_o_rmsnorm_kernel=65536",
            "--max-shared",
            "gdn2_bwd_cp_fused_kernel=45056",
            "--json-out",
            str(out_pass),
        ]
    )
    stdout_pass = capsys.readouterr().out
    assert rc_pass == 0
    assert calls == [
        ["cuobjdump", "-res-usage", str(so_cuda)],
        ["cuobjdump", "-res-usage", str(so_cp)],
    ]
    assert out_pass.is_file()
    saved_pass = json.loads(out_pass.read_text(encoding="utf-8"))
    assert saved_pass == _extract_summary_json_from_stdout(stdout_pass)
    assert saved_pass["total_kernels"] == 10
    assert saved_pass["global_max_REG"] == 144
    assert saved_pass["global_max_SHARED"] == 73728
    assert saved_pass["global_max_LOCAL"] == 0
    assert saved_pass["global_max_STACK"] == 0
    for sym in agc.DEFAULT_PHASE3_TARGET_KERNELS:
        assert saved_pass["targets"][sym]["count"] >= 1
        assert saved_pass["targets"][sym]["max_LOCAL"] == 0
        assert saved_pass["targets"][sym]["max_STACK"] == 0

    # Exceeding --max-shared via CLI returns rc=1, still prints summary and writes --json-out before failing.
    calls.clear()
    out_fail = tmp_path / "phase3_fail.json"
    rc_fail = agc.main(
        [
            "--default-phase3-targets",
            "--so",
            str(so_cuda),
            "--so",
            str(so_cp),
            "--max-shared",
            "gdn2_fwd_h_o_rmsnorm_kernel=65535",
            "--json-out",
            str(out_fail),
        ]
    )
    stdout_fail = capsys.readouterr().out
    assert rc_fail == 1
    assert out_fail.is_file()
    assert stdout_fail.index("CUOBJDUMP_SUMMARY_JSON:") < stdout_fail.index("FAILURES:")
    assert json.loads(out_fail.read_text(encoding="utf-8")) == _extract_summary_json_from_stdout(stdout_fail)

    with pytest.raises(ValueError, match="KERNEL_SUBSTR=BYTES"):
        agc.main(["--so", str(so_cuda), "--max-shared", "gdn2_fwd_h_o_rmsnorm_kernel"])
    with pytest.raises(ValueError, match=">= 0"):
        agc.main(["--so", str(so_cuda), "--max-shared", "gdn2_fwd_h_o_rmsnorm_kernel=-1"])


@pytest.mark.cpu
def test_mixed_precision_gpu_specs_and_harmonic_mfu_denominators() -> None:
    """Verify FP8 FP32-accum vs FP16-accum GPU ceilings and mixed-precision harmonic MFU math."""
    rtx5090 = prof._lookup_gpu_spec("NVIDIA GeForce RTX 5090", 12, 0, 170, 32.0)
    assert rtx5090.peak_bf16_tflops == pytest.approx(209.5)
    assert rtx5090.peak_fp8_tflops == pytest.approx(419.0)
    assert rtx5090.peak_fp8_f16_tflops == pytest.approx(838.0)
    assert rtx5090.peak_nvfp4_tflops == pytest.approx(1676.0)

    rtx4090 = prof._lookup_gpu_spec("NVIDIA GeForce RTX 4090", 8, 9, 128, 24.0)
    assert rtx4090.peak_bf16_tflops == pytest.approx(165.2)
    assert rtx4090.peak_fp8_tflops == pytest.approx(330.3)
    assert rtx4090.peak_fp8_f16_tflops == pytest.approx(660.6)

    pro6000 = prof._lookup_gpu_spec("NVIDIA RTX PRO 6000 Blackwell Workstation Edition", 12, 0, 188, 96.0)
    assert pro6000.peak_bf16_tflops == pytest.approx(252.0)
    assert pro6000.peak_fp8_tflops == pytest.approx(504.0)
    assert pro6000.peak_fp8_f16_tflops == pytest.approx(1008.0)

    l40s = _l40s_gpu()
    assert l40s.peak_fp8_tflops == pytest.approx(724.0)
    assert l40s.peak_fp8_f16_tflops == pytest.approx(724.0)

    # 1) Pure BF16 ceiling matches exact BF16 peak & BF16 calibration
    fl_bf16 = prof.estimate_model_flops_per_step(
        batch_size=1, seq_len=16384, real_seq_len=16128, logical_chunks=2, loop_steps=2,
        n_layer=16, n_embd=1280, n_head=20, vocab_size=65536, mixer="gdn2",
        linear_head_dim=64, linear_expand_v=2.0, gdn2_bw_rank=128,
        effective_precision="bf16",
    )
    calib_bf16_only = {"dtype": "bfloat16", "gemm_tflops": 180.2}
    r_bf16 = prof.compute_mixed_precision_roofline(rtx5090, fl_bf16["useful_tflops_by_precision"], calib=calib_bf16_only)
    assert r_bf16["mixed_peak_tflops"] == pytest.approx(209.5, rel=1e-3)
    assert r_bf16["mixed_calib_tflops"] == pytest.approx(180.2, rel=1e-3)
    assert r_bf16["mixed_calib_source"] == "measured"

    # 2) Pure TE FP8 on RTX 5090 (SM120_FP8_GEMM=0, MLA_SM120_FP8_ATTN=0):
    #    harmonic ceiling must lie strictly between BF16 (209.5) and FP8-FP32 (419.0), NEVER 838.0!
    fl_te_fp8 = prof.estimate_model_flops_per_step(
        batch_size=1, seq_len=16384, real_seq_len=16128, logical_chunks=2, loop_steps=2,
        n_layer=16, n_embd=1280, n_head=20, vocab_size=65536, mixer="gdn2",
        linear_head_dim=64, linear_expand_v=2.0, gdn2_bw_rank=128,
        effective_precision="fp8", fp8_scope="mlp_mla_kda_qkv_o", fp8_include_mtp=True,
        sm120_fp8_gemm_scope="0", mla_sm120_fp8_scope="0", ce_fp8_mode="hybrid",
    )
    assert fl_te_fp8["useful_total_tflops"] == pytest.approx(fl_bf16["useful_total_tflops"], rel=1e-4)
    assert "fp8_f16" not in fl_te_fp8["useful_tflops_by_precision"]
    assert fl_te_fp8["useful_tflops_by_precision"].get("bf16", 0.0) > 0.0
    assert fl_te_fp8["useful_tflops_by_precision"].get("fp8_f32", 0.0) > 0.0
    r_te = prof.compute_mixed_precision_roofline(rtx5090, fl_te_fp8["useful_tflops_by_precision"], calib=calib_bf16_only)
    assert 209.5 < r_te["mixed_peak_tflops"] < 419.0
    # Calibrated denominator must scale with efficiency ratio (~0.86 * mixed_peak), never stay at BF16 180.2 TF
    assert r_te["mixed_calib_source"] == "efficiency_scaled"
    assert r_te["mixed_calib_tflops"] == pytest.approx(r_te["mixed_peak_tflops"] * (180.2 / 209.5), rel=1e-2)
    assert 100.0 * 185.36 / r_te["mixed_calib_tflops"] < 100.0

    # 3) SM120 FP8-FP16-accum enabled (SM120_FP8_GEMM=all, MLA_SM120_FP8_ATTN=all, SM120_FP8_CE=1):
    #    mixed peak is above FP8-FP32 (419) and strictly below pure FP8-FP16 (838) because
    #    BF16 core/LM-fwd and FP8-F32 attention dQ/dK/dV remain present.
    fl_sm120 = prof.estimate_model_flops_per_step(
        batch_size=1, seq_len=16384, real_seq_len=16128, logical_chunks=2, loop_steps=2,
        n_layer=32, n_embd=1280, n_head=20, vocab_size=65536, mixer="gdn2",
        linear_head_dim=64, linear_expand_v=2.0, gdn2_bw_rank=128,
        effective_precision="fp8", fp8_scope="mlp_mla_kda_qkv_o", fp8_include_mtp=True,
        sm120_fp8_gemm_scope="all", sm120_fp8_gemm_mode="p8_k256",
        mla_sm120_fp8_scope="all", mla_sm120_fp8_accum="f16_safe",
        ce_fp8_mode="hybrid", sm120_fp8_ce_bwd=True,
    )
    calib_full = {
        "dtype": "bfloat16",
        "gemm_tflops": 178.3,
        "gemm_fp8_f32_tflops": 360.0,
        "gemm_fp8_f16_tflops": 700.0,
    }
    r_sm120 = prof.compute_mixed_precision_roofline(rtx5090, fl_sm120["useful_tflops_by_precision"], calib=calib_full)
    assert 419.0 < r_sm120["mixed_peak_tflops"] < 838.0
    assert r_sm120["mixed_calib_source"] == "measured"
    assert 350.0 < r_sm120["mixed_calib_tflops"] < 700.0

    # 4) U-MoLT-CT1 FLOPs accounting:
    #    - Must NOT overcount O(T^2) attention by depth_slots (depth merge is O(T * L_depth * D), not O(T^2))!
    #    - Must respond truthfully to zero-skip weights (0,1) vs (1,2) under detach=True.
    fl_legacy_16k = prof.estimate_model_flops_per_step(
        batch_size=1, seq_len=16384, real_seq_len=16128, logical_chunks=2, loop_steps=2,
        n_layer=32, n_embd=1280, n_head=20, vocab_size=65536, mixer="gdn2",
        linear_head_dim=64, linear_expand_v=2.0, gdn2_bw_rank=128,
        effective_precision="fp8", sm120_fp8_gemm_scope="all", mla_sm120_fp8_scope="all",
        ce_fp8_mode="hybrid", sm120_fp8_ce_bwd=True, grad_accum=2,
    )
    fl_umolt_16k = prof.estimate_model_flops_per_step(
        batch_size=1, seq_len=16384, real_seq_len=16128, logical_chunks=2, loop_steps=1,
        n_layer=32, n_embd=1280, n_head=20, vocab_size=65536, mixer="gdn2",
        linear_head_dim=64, linear_expand_v=2.0, gdn2_bw_rank=128,
        effective_precision="fp8", sm120_fp8_gemm_scope="all", mla_sm120_fp8_scope="all",
        ce_fp8_mode="hybrid", sm120_fp8_ce_bwd=True, grad_accum=2,
        umolt_enabled=True, umolt_encoder_layers=16, umolt_num_loops=2,
        umolt_loop_weights=(1.0, 2.0), umolt_depth_sources="all", umolt_detach_loop_feedback=True,
    )
    # Extra FLOPs over Legacy Loop-2 is ONLY +1 LM-head pass (~32.5 TF) + kv_mem_a/b (~4.2 TF) + O(T*L) depth merge (<0.1 TF),
    # i.e. ~4-5% above Legacy (~802 -> ~839 TF), NEVER +20% (+166 TF fake O(T^2) inflation).
    ratio_umolt_legacy = fl_umolt_16k["useful_total_tflops"] / fl_legacy_16k["useful_total_tflops"]
    assert 1.03 < ratio_umolt_legacy < 1.07

    fl_umolt_12 = prof.estimate_model_flops_per_step(
        batch_size=1, seq_len=4096, real_seq_len=4032, logical_chunks=1, loop_steps=1,
        n_layer=32, n_embd=2048, n_head=32, vocab_size=65536, mixer="gdn2",
        linear_head_dim=64, linear_expand_v=2.0, gdn2_bw_rank=128,
        effective_precision="fp8", umolt_enabled=True, umolt_encoder_layers=16,
        umolt_num_loops=2, umolt_loop_weights=(1.0, 2.0), umolt_depth_sources="all",
    )
    fl_umolt_01 = prof.estimate_model_flops_per_step(
        batch_size=1, seq_len=4096, real_seq_len=4032, logical_chunks=1, loop_steps=1,
        n_layer=32, n_embd=2048, n_head=32, vocab_size=65536, mixer="gdn2",
        linear_head_dim=64, linear_expand_v=2.0, gdn2_bw_rank=128,
        effective_precision="fp8", umolt_enabled=True, umolt_encoder_layers=16,
        umolt_num_loops=2, umolt_loop_weights=(0.0, 1.0), umolt_depth_sources="all",
    )
    assert fl_umolt_01["useful_total_tflops"] < fl_umolt_12["useful_total_tflops"]

    # 5) Regression guard: e2e.py must normalize gradients by exact local (or DDP-synced global) valid tokens
    e2e_src = (REPO_ROOT / "scripts" / "bench" / "e2e.py").read_text(encoding="utf-8")
    assert "step_grad_denom = max(1, total_valid)" in e2e_src
    assert 'step_grad_denom = max(1, int(synced_scalars["valid_tokens"]))' in e2e_src
    assert "grad_denom=step_grad_denom" in e2e_src
    assert "grad_denom=1," not in e2e_src


@pytest.mark.cpu
def test_umolt_e2e_config_builder_with_unset_loop_steps(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify _build_e2e_config succeeds under UMOLT_ENABLED=1 even when LOOP_STEPS is unset."""
    monkeypatch.delenv("LOOP_STEPS", raising=False)
    monkeypatch.setenv("UMOLT_ENABLED", "1")
    monkeypatch.setenv("UMOLT_ENCODER_LAYERS", "16")
    monkeypatch.setenv("UMOLT_NUM_LOOPS", "2")
    monkeypatch.setenv("UMOLT_LOOP_LOSS_WEIGHTS", "1,2")
    monkeypatch.setenv("UMOLT_DETACH_LOOP_FEEDBACK", "1")
    monkeypatch.setenv("UMOLT_DEPTH_SOURCES", "all")

    rtx5090 = prof._lookup_gpu_spec("NVIDIA GeForce RTX 5090", 12, 0, 170, 31.4)
    for d_model, n_head, seq_len, chunks, bsz in (
        (1280, 20, 16384, 2, 1),
        (2048, 32, 4096, 1, 2),
    ):
        cfg, meta = prof._build_e2e_config(
            gpu=rtx5090,
            mixer="gdn2",
            n_layer=32,
            n_embd=d_model,
            n_head=n_head,
            batch_size=bsz,
            seq_len=seq_len,
            logical_chunks=chunks,
            loop_steps=1,
            checkpoint_mode="auto",
            precision="fp8",
            mtp_enabled=True,
            block_size=64,
            block_top_m=32,
            hisa_top_k=0,
            route_tile=64,
            gdn2_fuse_in_norm=False,
            use_te=True,
            use_flash=False,
            use_cutce=False,
            use_liger=False,
            muon_offload_cpu=True,
        )
        assert cfg.umolt_enabled is True
        assert cfg.loop_steps == 1
        assert cfg.umolt_encoder_layers == 16
        assert cfg.umolt_num_loops == 2
        assert cfg.hisa_enabled is (chunks > 1)
        assert meta["effective_precision"] == "fp8"
        assert os.environ.get("LOOP_STEPS") == "1"


@pytest.mark.cpu
def test_resolve_muon_offload_cpu_pareto_policy() -> None:
    """Verify Pareto MUON_OFFLOAD_CPU=auto keeps FP32 Muon on GPU for U-MoLT/4K and offloads on tight Legacy 16Kx2."""
    from speed.model.recompute_planner import resolve_muon_offload_cpu

    vram_5090 = int(31.4 * (1 << 30))
    common = dict(
        kda_mixer="gdn2",
        sm120_fp4_enabled=False,
        n_layer=32,
        n_embd=1280,
        n_head=20,
        head_dim=64,
        kda_to_mla_ratio=3,
        batch_size=1,
        seq_len=16384,
        logical_chunks=2,
        mtp_enabled=True,
        total_vram_bytes=vram_5090,
        budget_frac="auto",
        mlp_fc1_supported=False,
        expand_v=2.0,
        gdn2_bw_rank=128,
        fp8_mlp_compress_act=True,
        mla_fp8_slim_act=True,
        extra_ce_scratch_b=(480 << 20),
        sm120_fp8_mlp_epilogue=True,
    )
    # On 31.4 GiB RTX 5090, R17 pinned-host offload overlaps ~97% of PCIe (~3.3 ms wall delta)
    # and saves 2.81 GiB VRAM to buy back higher-ROI GDN-2 outer checkpoints (~19-55 ms/GiB).
    # So auto MUST keep offload=True on 32 GiB whenever GPU Muon would add GDN-2 recomputation,
    # and switch to GPU-resident FP32 Muon (offload=False) on 80-96 GiB GPUs with zero extra recompute!
    off_leg, plan_leg = resolve_muon_offload_cpu("auto", loop_steps=2, umolt_enabled=False, **common)
    assert off_leg is True
    assert plan_leg["summary"]["fp8_mlp_outer_ckpt_count"] == 0
    assert plan_leg["gdn2_exclude_o_proj"] == "1"

    off_umolt_5090, plan_umolt_5090 = resolve_muon_offload_cpu(
        "auto",
        loop_steps=1,
        umolt_enabled=True,
        umolt_num_loops=2,
        umolt_detach_loop_feedback=True,
        umolt_encoder_layers=16,
        **common,
    )
    assert off_umolt_5090 is True
    assert plan_umolt_5090["summary"]["outer_ckpt_count"] <= 12
    assert plan_umolt_5090["summary"]["fp8_mlp_outer_ckpt_count"] == 0
    assert plan_umolt_5090["summary"]["est_peak_gib"] <= plan_umolt_5090["summary"]["budget_gib"]

    # On 96 GiB RTX PRO 6000 / 80 GiB H100 where zero extra recompute is needed, auto MUST pick GPU FP32 Muon!
    off_umolt_96g, plan_umolt_96g = resolve_muon_offload_cpu(
        "auto",
        loop_steps=1,
        umolt_enabled=True,
        umolt_num_loops=2,
        umolt_detach_loop_feedback=True,
        umolt_encoder_layers=16,
        **{**common, "total_vram_bytes": int(96.0 * (1 << 30))},
    )
    assert off_umolt_96g is False
    assert plan_umolt_96g["summary"]["muon_offload_cpu"] is False
    assert plan_umolt_96g["summary"]["outer_ckpt_count"] == 0

    # 2B wide model at 4Kx1 B=2 on 31.4 GiB: fixed-driver + width^2 workspace tightens tiers safely (>=12 outer ckpt)
    off_2b, plan_2b = resolve_muon_offload_cpu(
        "auto",
        loop_steps=1,
        umolt_enabled=True,
        umolt_num_loops=2,
        umolt_detach_loop_feedback=True,
        umolt_encoder_layers=16,
        **{**common, "n_embd": 2048, "n_head": 32, "batch_size": 2, "seq_len": 4096, "logical_chunks": 1},
    )
    assert off_2b is True
    assert plan_2b["summary"]["outer_ckpt_count"] >= 11

    # Explicit overrides ("1" / "0") and invalid values fail closed
    off_force1, _ = resolve_muon_offload_cpu("1", loop_steps=1, umolt_enabled=True, **common)
    off_force0, _ = resolve_muon_offload_cpu("0", loop_steps=2, umolt_enabled=False, **common)
    assert off_force1 is True and off_force0 is False
    with pytest.raises(RuntimeError, match="MUON_OFFLOAD_CPU"):
        resolve_muon_offload_cpu("invalid_mode", loop_steps=1, **common)


@pytest.mark.cpu
@pytest.mark.contract
def test_rtx_pro_6000_blackwell_dedicated_tier_autocp_and_storage_contract() -> None:
    """Dedicated RTX PRO 6000 Blackwell tiering covers Workstation/Server/Max-Q, AutoCP 188 SMs, and 96G storage."""
    import ast
    from pathlib import Path
    from scripts.bench import SM120_PRO6000_REF, SM120_REF, _auto_e2e_preset, _lookup_gpu_spec
    from speed.gdn2.autocp import load_coefs_csv, normalize_arch
    from speed.runtime.gpu_tier import (
        TIER_ADA_WORKSTATION,
        TIER_HOPPER_DATACENTER,
        TIER_RTX_5090_BLACKWELL,
        TIER_RTX_PRO_6000_BLACKWELL,
        classify_gpu_tier,
        detect_rtx_pro_6000_variant,
        is_rtx_pro_6000_blackwell,
    )
    from speed.runtime.grad_accum import resolve_fp32_grad_accum_storage

    # 1. Variant recognition (Workstation / Server / Max-Q / masked PCI hardware fingerprint)
    ws = _lookup_gpu_spec("NVIDIA RTX PRO 6000 Blackwell Workstation Edition", 12, 0, 188, 96.0)
    srv = _lookup_gpu_spec("NVIDIA RTX PRO 6000 Blackwell Server Edition", 12, 0, 188, 96.0)
    mq = _lookup_gpu_spec("NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition", 12, 0, 188, 96.0)
    masked = _lookup_gpu_spec("NVIDIA Graphics Device", 12, 0, 188, 95.0)
    for spec, exp_var, exp_bw, exp_tdp in (
        (ws, "workstation", 1792.0, 600.0),
        (srv, "server", 1597.0, 600.0),
        (mq, "max_q", 1792.0, 300.0),
        (masked, "workstation", 1792.0, 600.0),
    ):
        assert spec.tier == TIER_RTX_PRO_6000_BLACKWELL
        assert spec.tier_variant == exp_var
        assert spec.peak_bw_gbs == pytest.approx(exp_bw)
        assert spec.tdp_w == pytest.approx(exp_tdp)

    # Negative guards: RTX 6000 Ada (CC 8.9 48G) and RTX 5090 (CC 12.0 32G) must NOT mis-match PRO 6000 Blackwell
    ada6000 = _lookup_gpu_spec("NVIDIA RTX 6000 Ada Generation", 8, 9, 142, 48.0)
    assert ada6000.tier == TIER_ADA_WORKSTATION
    assert not is_rtx_pro_6000_blackwell("NVIDIA RTX 6000 Ada Generation", 8, 9, 142, 48.0)
    rtx5090 = _lookup_gpu_spec("NVIDIA GeForce RTX 5090", 12, 0, 170, 32.0)
    assert rtx5090.tier == TIER_RTX_5090_BLACKWELL
    assert detect_rtx_pro_6000_variant("NVIDIA GeForce RTX 5090", 12, 0, 170, 32.0) is None

    # 2. Dedicated E2E auto-preset unlocks full 32L 128K (16K x 8) on RTX PRO 6000 Blackwell
    p_pro = _auto_e2e_preset(SM120_PRO6000_REF)
    p_5090 = _auto_e2e_preset(SM120_REF)
    p_h100 = _auto_e2e_preset(_lookup_gpu_spec("NVIDIA H100 80GB HBM3", 9, 0, 132, 80.0))
    assert p_pro["tier"] == TIER_RTX_PRO_6000_BLACKWELL
    assert (p_pro["layers"], p_pro["seq_len"], p_pro["logical_chunks"], p_pro["recommended_4k_micro_batch"]) == (32, 16384, 8, 4)
    assert p_5090["tier"] == TIER_RTX_5090_BLACKWELL
    assert (p_5090["layers"], p_5090["logical_chunks"], p_5090["recommended_4k_micro_batch"]) == (16, 2, 2)
    assert p_h100["tier"] == TIER_HOPPER_DATACENTER
    assert (p_h100["layers"], p_h100["logical_chunks"]) == (32, 4)

    # 3. AutoCP SM120 188-SM recognition & live sm_count preservation over sm120.csv's 170 SMs
    assert normalize_arch(sm_count=188) == "sm120"
    coefs_pro = load_coefs_csv(arch="sm120", sm_count=188)
    assert coefs_pro.arch == "sm120"
    assert coefs_pro.sm_count == 188

    # 4. 96 GiB GPU-resident FP32 grad accum resolution + bootstrap env registry contract
    prof_pro = classify_gpu_tier(name=ws.name, cc_major=12, cc_minor=0, sm_count=188, vram_gib=95.0)
    prof_5090 = classify_gpu_tier(name=rtx5090.name, cc_major=12, cc_minor=0, sm_count=170, vram_gib=31.4)
    buf_2b = int(7.45 * (1 << 30))
    # PRO 6000 with ample headroom (est 63G / 95G -> 32G free >= 7.45 + 4G) -> GPU-resident
    assert resolve_fp32_grad_accum_storage(
        "auto", device="cuda", buffer_bytes=buf_2b, total_vram_bytes=int(95.0 * (1 << 30)),
        est_peak_gib=63.0, prefer_gpu=prof_pro.prefer_gpu_fp32_grad_accum,
    ) == "gpu"
    # PRO 6000 with tight B=8 (est 89.3G / 95G -> 5.7G free < 11.45G) -> fail-safe host!
    assert resolve_fp32_grad_accum_storage(
        "auto", device="cuda", buffer_bytes=buf_2b, total_vram_bytes=int(95.0 * (1 << 30)),
        est_peak_gib=89.3, prefer_gpu=prof_pro.prefer_gpu_fp32_grad_accum,
    ) == "host"
    # RTX 5090 -> always host under auto
    assert resolve_fp32_grad_accum_storage(
        "auto", device="cuda", buffer_bytes=buf_2b, total_vram_bytes=int(31.4 * (1 << 30)),
        est_peak_gib=27.5, prefer_gpu=prof_5090.prefer_gpu_fp32_grad_accum,
    ) == "host"
    with pytest.raises(RuntimeError, match="FP32_GRAD_ACCUM_STORAGE"):
        resolve_fp32_grad_accum_storage("bogus", device="cuda")

    # Single-registry check for FP32_GRAD_ACCUM_STORAGE in speed/runtime/bootstrap.py
    bs_src = (Path(__file__).resolve().parents[2] / "speed" / "runtime" / "bootstrap.py").read_text(encoding="utf-8")
    tree = ast.parse(bs_src)
    fixed_keys = override_keys = None
    for node in ast.walk(tree):
        tname = val = None
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            tname, val = node.targets[0].id, node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            tname, val = node.target.id, node.value
        if tname == "fixed" and isinstance(val, ast.Dict):
            fixed_keys = {k.value for k in val.keys if isinstance(k, ast.Constant) and isinstance(k.value, str)}
        elif tname == "caller_overrides" and isinstance(val, ast.Set):
            override_keys = {e.value for e in val.elts if isinstance(e, ast.Constant) and isinstance(e.value, str)}
    assert fixed_keys is not None and override_keys is not None
    assert "FP32_GRAD_ACCUM_STORAGE" in fixed_keys
    assert "FP32_GRAD_ACCUM_STORAGE" in override_keys
