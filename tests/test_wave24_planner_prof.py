#!/usr/bin/env python3
"""Gate 0 CPU-only tests for Wave 24 MLA Task D:
- Profiler headwise gated_attention & FP8_SCOPE / MLA_QKV_A_PRECISION alignment
- Analytical FLOPs breakdown sensitivity to mla_gate_dim
- Kernel categorization (_fused_gate_, mla_landmark, mla_topk, mla_remote) & _MLA_COMPUTE_KERNELS
- Wave 24 runtime_counters wiring in colab_profile_gdn2_landmark.py
- Calibrated mla_fp8_slim_act recompute planner credit & legacy bit-for-bit preservation
- --mutate Mutation Self-Check hook proving every test can catch a deliberate regression
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Iterator

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import audit_kernel_fragmentation as akf  # noqa: E402
import colab_profile_gdn2_landmark as prof  # noqa: E402
from speed.mla import compute_sdpa_output_gate_dim  # noqa: E402
from speed.mla.native import NativeMLASelfAttention  # noqa: E402
from speed.model.config import plan_fine_grained_recompute_schedule  # noqa: E402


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


def _build_l40s_profile_cfg(
    *,
    precision: str = "fp8",
    use_te: bool = True,
) -> tuple[object, dict]:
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


def _mla_8layer_linear_param_count(mla: NativeMLASelfAttention) -> int:
    per_layer = sum(
        m.weight.numel() for m in (mla.qkv_a_proj, mla.q_b_proj, mla.kv_b_proj, mla.o_proj)
    )
    return per_layer * 8


def test_profiler_config_headwise_and_fp8_defaults() -> None:
    """Verify _build_e2e_config defaults to headwise gating (548 rows, 25.93M MLA params) and FP8 MLA scope."""
    with _patched_env({}):
        cfg, meta = _build_l40s_profile_cfg(precision="fp8", use_te=True)

    assert cfg.gated_attention_enabled is True
    assert cfg.gated_attention_position == "sdpa"
    assert cfg.gated_attention_granularity == "headwise", cfg.gated_attention_granularity
    assert cfg.gated_attention_head_specific is True
    assert cfg.gated_attention_activation == "sigmoid"
    assert cfg.fp8_scope == "mlp_mla_kda_qkv_o", cfg.fp8_scope
    assert cfg.mla_qkv_a_precision == "bf16", cfg.mla_qkv_a_precision
    assert cfg.mla_fuse_gate_o_proj is False
    assert cfg.mla_fp8_slim_act is True
    assert cfg.recompute_plan_summary["mla_fp8_slim_act"] is True
    assert meta["gated_attention_granularity"] == "headwise"
    assert meta["fp8_scope"] == "mlp_mla_kda_qkv_o"
    assert meta["mla_qkv_a_precision"] == "bf16"
    assert meta["mla_fp8_slim_act"] is True

    mla_headwise = NativeMLASelfAttention(cfg)
    assert mla_headwise.sdpa_output_gate_dim == 20
    assert tuple(mla_headwise.qkv_a_proj.weight.shape) == (548, 1280), mla_headwise.qkv_a_proj.weight.shape
    assert _mla_8layer_linear_param_count(mla_headwise) == 25_927_680

    # Explicit elementwise + legacy mlp_kda_qkv_o scope overrides must be respected cleanly
    with _patched_env(
        {
            "GATED_ATTENTION_GRANULARITY": "elementwise",
            "FP8_SCOPE": "mlp_kda_qkv_o",
        }
    ):
        cfg_elem, _ = _build_l40s_profile_cfg(precision="fp8", use_te=True)

    assert cfg_elem.gated_attention_granularity == "elementwise"
    assert cfg_elem.fp8_scope == "mlp_kda_qkv_o"
    assert cfg_elem.mla_qkv_a_precision == "bf16"
    assert cfg_elem.mla_fp8_slim_act is False
    assert cfg_elem.recompute_plan_summary["mla_fp8_slim_act"] is False

    mla_elem = NativeMLASelfAttention(cfg_elem)
    assert mla_elem.sdpa_output_gate_dim == 1280
    assert tuple(mla_elem.qkv_a_proj.weight.shape) == (1808, 1280), mla_elem.qkv_a_proj.weight.shape
    assert _mla_8layer_linear_param_count(mla_elem) == 38_830_080

    # Explicit MLA_QKV_A_PRECISION=fp8 opt-in & MLA_SLIM_SAVED_ACT / MLA_FUSED_PIPELINE gating
    with _patched_env({"MLA_QKV_A_PRECISION": "fp8", "MLA_SLIM_SAVED_ACT": "0"}):
        cfg_slim_off, _ = _build_l40s_profile_cfg(precision="fp8", use_te=True)
    assert cfg_slim_off.mla_qkv_a_precision == "fp8"
    assert cfg_slim_off.mla_fp8_slim_act is False
    assert cfg_slim_off.recompute_plan_summary["mla_fp8_slim_act"] is False

    with _patched_env({"MLA_FUSED_PIPELINE": "0", "MLA_SLIM_SAVED_ACT": "1"}):
        cfg_pipe_off, _ = _build_l40s_profile_cfg(precision="fp8", use_te=True)
    assert cfg_pipe_off.mla_fp8_slim_act is False

    with _patched_env({"FP8_SCOPE": "mlp_kda_qkv_o", "MLA_SLIM_SAVED_ACT": "1"}):
        cfg_slim_force, _ = _build_l40s_profile_cfg(precision="fp8", use_te=True)
    assert cfg_slim_force.mla_fp8_slim_act is True
    assert cfg_slim_force.recompute_plan_summary["mla_fp8_slim_act"] is True


def test_gptconfig_env_defaults_and_wiring() -> None:
    """Verify GPTConfig upgrades FP8_SCOPE, MLA_QKV_A_PRECISION, and wires mla_fp8_slim_act from env."""

    def _probe_gptconfig(env_overrides: dict[str, str | None]) -> dict:
        env = os.environ.copy()
        for k in _MANAGED_ENV_KEYS:
            env.pop(k, None)
        for k, v in env_overrides.items():
            if v is None:
                env.pop(k, None)
            else:
                env[k] = v
        code = (
            "import json; from speed.model.config import GPTConfig; "
            "print(json.dumps({"
            "'fp8_scope': GPTConfig.fp8_scope, "
            "'mla_qkv_a_precision': GPTConfig.mla_qkv_a_precision, "
            "'mla_fp8_slim_act': GPTConfig.mla_fp8_slim_act, "
            "'summary_slim': (GPTConfig.recompute_plan_summary or {}).get('mla_fp8_slim_act')"
            "}))"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"Subprocess failed:\n{proc.stderr}\n{proc.stdout}"
        last_line = [ln for ln in proc.stdout.splitlines() if ln.strip()][-1]
        return json.loads(last_line)

    default_cfg = _probe_gptconfig({"FP8_ENABLED": "1", "SM120_FP4_ENABLED": "0"})
    assert default_cfg["fp8_scope"] == "mlp_mla_kda_qkv_o", default_cfg
    assert default_cfg["mla_qkv_a_precision"] == "bf16", default_cfg
    assert default_cfg["mla_fp8_slim_act"] is True, default_cfg
    assert default_cfg["summary_slim"] is True, default_cfg

    fp8_qkva_cfg = _probe_gptconfig(
        {"FP8_ENABLED": "1", "SM120_FP4_ENABLED": "0", "MLA_QKV_A_PRECISION": "fp8"}
    )
    assert fp8_qkva_cfg["fp8_scope"] == "mlp_mla_kda_qkv_o", fp8_qkva_cfg
    assert fp8_qkva_cfg["mla_qkv_a_precision"] == "fp8", fp8_qkva_cfg
    assert fp8_qkva_cfg["mla_fp8_slim_act"] is True, fp8_qkva_cfg

    legacy_scope_cfg = _probe_gptconfig(
        {"FP8_ENABLED": "1", "SM120_FP4_ENABLED": "0", "FP8_SCOPE": "mlp_kda_qkv_o"}
    )
    assert legacy_scope_cfg["fp8_scope"] == "mlp_kda_qkv_o", legacy_scope_cfg
    assert legacy_scope_cfg["mla_qkv_a_precision"] == "bf16", legacy_scope_cfg
    assert legacy_scope_cfg["mla_fp8_slim_act"] is False, legacy_scope_cfg
    assert legacy_scope_cfg["summary_slim"] is False, legacy_scope_cfg

    pipe_off_cfg = _probe_gptconfig(
        {"FP8_ENABLED": "1", "SM120_FP4_ENABLED": "0", "MLA_FUSED_PIPELINE": "0"}
    )
    assert pipe_off_cfg["mla_fp8_slim_act"] is False, pipe_off_cfg
    assert pipe_off_cfg["summary_slim"] is False, pipe_off_cfg


def test_flops_breakdown_responds_to_mla_gate_dim() -> None:
    """Verify estimate_model_flops_per_step defaults mla_gate_dim->H and tracks actual gate dim."""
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
    fl_default = prof.estimate_model_flops_per_step(**common)
    gate_head = compute_sdpa_output_gate_dim(True, "headwise", True, 20, 64)
    gate_elem = compute_sdpa_output_gate_dim(True, "elementwise", True, 20, 64)
    assert gate_head == 20 and gate_elem == 1280

    fl_head = prof.estimate_model_flops_per_step(**common, mla_gate_dim=gate_head)
    fl_elem = prof.estimate_model_flops_per_step(**common, mla_gate_dim=gate_elem)
    fl_none = prof.estimate_model_flops_per_step(**common, mla_gate_dim=0)

    assert fl_default == fl_head, f"Default mla_gate_dim=None must match H=20: {fl_default} vs {fl_head}"
    assert fl_none["useful_total_tflops"] < fl_head["useful_total_tflops"] < fl_elem["useful_total_tflops"]

    # Analytical delta check: 3x (fwd+bwd) * 2 * (B*T) * D*(1280-20) * n_mla(8) * loops(2) * chunks(4)
    delta_params_per_mla = 1280 * (gate_elem - gate_head)
    expected_delta_total_tflops = (
        3.0 * (2.0 * 16384 * delta_params_per_mla) * 8 * 2 * 4 / 1e12
    )
    got_delta_total_tflops = fl_elem["useful_total_tflops"] - fl_head["useful_total_tflops"]
    assert abs(got_delta_total_tflops - expected_delta_total_tflops) < 1e-3, (
        f"FLOPs delta mismatch: got {got_delta_total_tflops:.4f} vs expected {expected_delta_total_tflops:.4f}"
    )

    # Confirm E2E profiler call site wires compute_sdpa_output_gate_dim into estimate_model_flops_per_step
    prof_src = (REPO_ROOT / "colab_profile_gdn2_landmark.py").read_text(encoding="utf-8")
    assert "compute_sdpa_output_gate_dim" in prof_src
    assert "mla_gate_dim=_mla_gate_dim" in prof_src


def test_kernel_categorization_and_runtime_counters() -> None:
    """Verify Wave 24 MLA kernels categorize into MLA_LANDMARK and TC bwd kernels are in _MLA_COMPUTE_KERNELS."""
    mla_names = [
        "_fused_gate_bwd_kernel",
        "_fused_gate_fwd_kernel",
        "mla_landmark_bwd_dq_kernel",
        "_mla_landmark_local_seqk_bwd_kernel",
        "mla_topk_route_kernel",
        "mla_remote_score_kernel",
    ]
    for kname in mla_names:
        got_prof = prof.categorize_kernel_name(kname)
        got_akf = akf.canonical_categorize_kernel(kname)
        assert got_prof == "MLA_LANDMARK", f"profiler categorize({kname}) -> {got_prof}"
        assert got_akf == "MLA_LANDMARK", f"akf categorize({kname}) -> {got_akf}"

    assert "_mla_landmark_local_seqk_bwd" in akf._MLA_COMPUTE_KERNELS
    assert "mla_landmark_bwd" in akf._MLA_COMPUTE_KERNELS

    # Synthetic E2E audit: TC MLA bwd kernels are excluded at ridge; _fused_gate_bwd stays below ridge
    syn_report = {
        "gpu": {"name": "NVIDIA L40S", "peak_bw_gbs": 864.0, "peak_bf16_tflops": 362.0, "peak_fp8_tflops": 733.0},
        "calibration": {"hbm_bw_gbs": 630.9, "gemm_tflops": 265.2, "kernel_launch_us": 4.67},
        "e2e": {
            "nvml": {"sm_clock_mhz": {"mean": 2122.9}, "max_sm_clock_mhz": 2520.0},
            "step_timing": {"phases_ms": {"optimizer_step": 100.0}},
            "runtime_counters": {},
            "cupti": {
                "sum_kernel_ms": 500.0,
                "total_kernel_launches": 400,
                "micro_kernel_lt10us_pct": 10.0,
                "categories": [
                    {"category": "MLA_LANDMARK", "total_ms": 500.0, "share_pct": 100.0, "calls": 400},
                ],
                "top_kernels": [
                    {
                        "name": "_mla_landmark_local_seqk_bwd_kernel",
                        "category": "MLA_LANDMARK",
                        "calls": 100,
                        "total_ms": 200.0,
                        "avg_us": 2000.0,
                    },
                    {
                        "name": "mla_landmark_bwd_tilelang_kernel",
                        "category": "MLA_LANDMARK",
                        "calls": 100,
                        "total_ms": 200.0,
                        "avg_us": 2000.0,
                    },
                    {
                        "name": "_fused_gate_bwd_kernel",
                        "category": "MLA_LANDMARK",
                        "calls": 200,
                        "total_ms": 100.0,
                        "avg_us": 500.0,
                    },
                ],
            },
        },
    }
    audit = akf.audit_e2e_report(syn_report)
    excl_names = {k["name"] for k in audit["excluded_crossed_ridge_kernels"]}
    assert "_mla_landmark_local_seqk_bwd_kernel" in excl_names, excl_names
    assert "mla_landmark_bwd_tilelang_kernel" in excl_names, excl_names
    assert "_fused_gate_bwd_kernel" not in excl_names, excl_names

    # Verify Wave 24 runtime_counters hooks are wired in profiler
    prof_src = (REPO_ROOT / "colab_profile_gdn2_landmark.py").read_text(encoding="utf-8")
    for expected_snippet in (
        'from speed.mla.fused_pipeline import get_wave24_mla_stats',
        'res["runtime_counters"]["wave24_mla"] = get_wave24_mla_stats(reset=False)',
        'from speed.mla.landmark_bwd_tilelang import get_mla_tilelang_bwd_stats',
        'res["runtime_counters"]["mla_tilelang_bwd"] = get_mla_tilelang_bwd_stats(reset=False)',
        'from speed.mla.remote_router_triton import get_mla_remote_router_stats',
        'res["runtime_counters"]["mla_remote_router"] = get_mla_remote_router_stats(reset=False)',
    ):
        assert expected_snippet in prof_src, f"Missing runtime_counters wiring: {expected_snippet}"


def test_calibrated_mla_slim_act_planner() -> None:
    """Verify mla_fp8_slim_act=False preserves legacy counts bit-for-bit and True rescues >=2 GDN-2 layers."""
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

    # 1) Legacy bit-for-bit preservation when omitted or False
    p_default = plan_fine_grained_recompute_schedule(**base_kwargs)
    p_false = plan_fine_grained_recompute_schedule(**base_kwargs, mla_fp8_slim_act=False)
    assert p_default == p_false
    assert p_default["summary"]["mla_fp8_slim_act"] is False
    assert p_default["summary"]["outer_ckpt_count"] == 21, p_default["summary"]
    assert p_default["summary"]["trunk_gdn2_tiers"] == {
        "outer_no_o": 19,
        "outer_no_o_save_o": 2,
        "core": 3,
    }, p_default["summary"]
    assert p_default["mla_recompute_prefix"] == "1"

    # 2) Wave 24 slim MLA credit rescues >=2 GDN-2 layers without FP8 MLP compression
    p_slim = plan_fine_grained_recompute_schedule(**base_kwargs, mla_fp8_slim_act=True)
    assert p_slim["summary"]["mla_fp8_slim_act"] is True
    assert p_slim["summary"]["est_peak_gib"] <= p_slim["summary"]["budget_gib"], p_slim["summary"]
    assert p_slim["mla_recompute_prefix"] == "1"
    rescued_base = p_default["summary"]["outer_ckpt_count"] - p_slim["summary"]["outer_ckpt_count"]
    assert rescued_base >= 2, (
        f"Expected >=2 rescued GDN-2 layers (base): {p_default['summary']['outer_ckpt_count']} -> "
        f"{p_slim['summary']['outer_ckpt_count']}"
    )

    # 3) Wave 19+ production FP8 stack (fp8_mlp_compress_act=True, extra_ce_scratch_b=480MiB, skip_core=auto)
    w19_kwargs = dict(
        **base_kwargs,
        fp8_mlp_compress_act=True,
        extra_ce_scratch_b=(480 << 20),
        gdn2_skip_core_tier="auto",
    )
    p_w19_off = plan_fine_grained_recompute_schedule(**w19_kwargs, mla_fp8_slim_act=False)
    p_w19_on = plan_fine_grained_recompute_schedule(**w19_kwargs, mla_fp8_slim_act=True)
    assert p_w19_off["summary"]["mla_fp8_slim_act"] is False
    assert p_w19_on["summary"]["mla_fp8_slim_act"] is True
    assert p_w19_on["summary"]["est_peak_gib"] <= p_w19_on["summary"]["budget_gib"], p_w19_on["summary"]
    assert p_w19_on["mla_recompute_prefix"] == "1"
    rescued_w19 = p_w19_off["summary"]["outer_ckpt_count"] - p_w19_on["summary"]["outer_ckpt_count"]
    assert rescued_w19 >= 2, (
        f"Expected >=2 rescued GDN-2 layers (Wave 19+ FP8): {p_w19_off['summary']['outer_ckpt_count']} -> "
        f"{p_w19_on['summary']['outer_ckpt_count']}"
    )


def run_mutation_self_check() -> None:
    """Anti-cheating Mutation Self-Check: inject 4 single-point bugs and verify each test FAILS."""
    global plan_fine_grained_recompute_schedule

    # Mutation 1: Break headwise default in _build_e2e_config -> must fail test_profiler_config_headwise_and_fp8_defaults
    orig_build = prof._build_e2e_config
    try:
        def _mut_build(*args, **kwargs):
            cfg, meta = orig_build(*args, **kwargs)
            cfg.gated_attention_granularity = "elementwise"
            return cfg, meta

        prof._build_e2e_config = _mut_build
        caught = False
        try:
            test_profiler_config_headwise_and_fp8_defaults()
        except AssertionError:
            caught = True
        assert caught, "Mutation 1 (elementwise drift) was NOT caught!"
    finally:
        prof._build_e2e_config = orig_build

    # Mutation 2: Ignore mla_gate_dim in estimate_model_flops_per_step -> must fail FLOPs test
    orig_flops = prof.estimate_model_flops_per_step
    try:
        def _mut_flops(*args, **kwargs):
            kwargs["mla_gate_dim"] = None
            return orig_flops(*args, **kwargs)

        prof.estimate_model_flops_per_step = _mut_flops
        caught = False
        try:
            test_flops_breakdown_responds_to_mla_gate_dim()
        except AssertionError:
            caught = True
        assert caught, "Mutation 2 (ignored mla_gate_dim) was NOT caught!"
    finally:
        prof.estimate_model_flops_per_step = orig_flops

    # Mutation 3: Drop _fused_gate_ from categorize_kernel_name -> must fail categorization test
    orig_cat = prof.categorize_kernel_name
    try:
        def _mut_cat(name: str) -> str:
            if "_fused_gate_" in name.lower():
                return "OTHER"
            return orig_cat(name)

        prof.categorize_kernel_name = _mut_cat
        caught = False
        try:
            test_kernel_categorization_and_runtime_counters()
        except AssertionError:
            caught = True
        assert caught, "Mutation 3 (broken _fused_gate_ categorization) was NOT caught!"
    finally:
        prof.categorize_kernel_name = orig_cat

    # Mutation 4: Ignore mla_fp8_slim_act credit in planner -> must fail planner test
    orig_plan = plan_fine_grained_recompute_schedule
    try:
        def _mut_plan(*args, **kwargs):
            kwargs["mla_fp8_slim_act"] = False
            return orig_plan(*args, **kwargs)

        plan_fine_grained_recompute_schedule = _mut_plan
        caught = False
        try:
            test_calibrated_mla_slim_act_planner()
        except AssertionError:
            caught = True
        assert caught, "Mutation 4 (ignored mla_fp8_slim_act credit) was NOT caught!"
    finally:
        plan_fine_grained_recompute_schedule = orig_plan

    print("[MUTATE] PASS: all 4 deliberate regressions caught and cleanly reverted.")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Wave 24 MLA Task D Gate 0 tests")
    ap.add_argument(
        "--mutate",
        action="store_true",
        default=False,
        help="Run Mutation Self-Check to prove tests catch deliberate regressions.",
    )
    args = ap.parse_args(argv)

    tests = [
        test_profiler_config_headwise_and_fp8_defaults,
        test_gptconfig_env_defaults_and_wiring,
        test_flops_breakdown_responds_to_mla_gate_dim,
        test_kernel_categorization_and_runtime_counters,
        test_calibrated_mla_slim_act_planner,
    ]
    for fn in tests:
        fn()
        print(f"[PASS] {fn.__name__}")

    if args.mutate:
        run_mutation_self_check()
        # Re-verify clean pass after mutation revert
        for fn in tests:
            fn()
        print("[PASS] Post-mutation clean re-verification succeeded.")

    print("ALL WAVE 24 PLANNER & PROFILER TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
