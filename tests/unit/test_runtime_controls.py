"""CPU and contract tests for SM120 FP8 defaults, reduce_amax, step-boundary GC, activation offload, and GDN-2 static invariants."""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from speed.runtime.bootstrap import apply_production_defaults


@pytest.mark.cpu
def test_sm120_fp8_e4m3_and_mlp_epilogue_e2e_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify _build_e2e_config aligns RTX 5090 (SM120) FP8 defaults with train.py
    (e4m3, margin=5, SM120_FP8_MLP_EPILOGUE=1) while leaving SM89 (L40S) untouched."""
    from scripts.bench import SM120_REF, _lookup_gpu_spec
    from scripts.bench.e2e import _build_e2e_config

    l40s_ref = _lookup_gpu_spec("NVIDIA L40S", 8, 9, 142, 46.0)

    for k in (
        "TE_FP8_FORMAT",
        "TE_FP8_MARGIN",
        "SM120_FP8_GEMM",
        "SM120_FP8_MLP_EPILOGUE",
        "UMOLT_ENABLED",
        "UMOLT_ENCODER_LAYERS",
        "UMOLT_NUM_LOOPS",
        "UMOLT_DETACH_LOOP_FEEDBACK",
        "FP8_MLP_CHECKPOINT",
    ):
        monkeypatch.delenv(k, raising=False)

    common = dict(
        mixer="gdn2",
        n_layer=32,
        n_embd=2048,
        n_head=32,
        batch_size=1,
        seq_len=16384,
        logical_chunks=8,
        loop_steps=1,
        checkpoint_mode="auto",
        precision="fp8",
        mtp_enabled=True,
        block_size=64,
        block_top_m=32,
        hisa_top_k=0,
        route_tile=64,
        gdn2_fuse_in_norm=True,
        use_te=True,
        use_flash=True,
        use_cutce=False,
        use_liger=False,
        muon_offload_cpu="auto",
        grad_accum_steps=4,
    )

    # 1. RTX 5090 (SM120): defaults to e4m3, margin=5, fused MLP epilogue ON
    monkeypatch.setenv("UMOLT_ENABLED", "1")
    monkeypatch.setenv("ACT_OFFLOAD_MLP", "0")
    cfg_sm120, _ = _build_e2e_config(gpu=SM120_REF, **common)
    assert cfg_sm120.fp8_format == "e4m3"
    assert cfg_sm120.fp8_margin == 5

    # Compare against explicit SM120_FP8_MLP_EPILOGUE=0 to prove planner reacts to default=ON
    monkeypatch.setenv("SM120_FP8_MLP_EPILOGUE", "0")
    cfg_sm120_no_epi, _ = _build_e2e_config(gpu=SM120_REF, **common)
    assert len(cfg_sm120.fp8_mlp_outer_ckpt_blocks or ()) < len(
        cfg_sm120_no_epi.fp8_mlp_outer_ckpt_blocks or ()
    )
    monkeypatch.delenv("ACT_OFFLOAD_MLP", raising=False)

    # Explicit TE_FP8_FORMAT / TE_FP8_MARGIN overrides are preserved
    monkeypatch.setenv("TE_FP8_FORMAT", "hybrid")
    monkeypatch.setenv("TE_FP8_MARGIN", "0")
    cfg_override, _ = _build_e2e_config(gpu=SM120_REF, **common)
    assert cfg_override.fp8_format == "hybrid"
    assert cfg_override.fp8_margin == 0

    # 2. L40S (SM89): untouched (hybrid, margin=0)
    monkeypatch.delenv("TE_FP8_FORMAT", raising=False)
    monkeypatch.delenv("TE_FP8_MARGIN", raising=False)
    monkeypatch.delenv("SM120_FP8_MLP_EPILOGUE", raising=False)
    cfg_l40s, _ = _build_e2e_config(gpu=l40s_ref, **common)
    assert cfg_l40s.fp8_format == "hybrid"
    assert cfg_l40s.fp8_margin == 0

    # 3. Verify both entrypoints delegate to the single shared SM120/GDN-2 default helper
    import inspect
    import bench as prof_cli
    from scripts.bench.e2e import run_e2e_anatomy
    from speed.runtime.bootstrap import apply_gdn2_runtime_defaults

    for fn in (prof_cli.main, run_e2e_anatomy):
        assert "apply_gdn2_runtime_defaults(" in inspect.getsource(fn)

    expected_sm120_defaults = {
        "SM120_FP8_GEMM": "all",
        "TE_FP8_FORMAT": "e4m3",
        "TE_FP8_MARGIN": "5",
        "SM120_FP8_MLP_EPILOGUE": "1",
        "MLA_SM120_FP8_ATTN": "all",
        "TE_FP8_REDUCE_AMAX": "auto",
        "STEP_BOUNDARY_GC": "1",
        "ACT_OFFLOAD_MLP": "auto",
    }
    for key in expected_sm120_defaults:
        monkeypatch.delenv(key, raising=False)
    apply_gdn2_runtime_defaults(is_sm120=True, use_fp8=True)
    for key, val in expected_sm120_defaults.items():
        assert os.environ.get(key) == val, f"apply_gdn2_runtime_defaults missing {key}={val!r}"
    monkeypatch.setenv("TE_FP8_MARGIN", "0")
    apply_gdn2_runtime_defaults(is_sm120=True, use_fp8=True)
    assert os.environ["TE_FP8_MARGIN"] == "0"


@pytest.mark.cpu
def test_te_fp8_reduce_amax_fail_closed_and_bootstrap(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify TE_FP8_REDUCE_AMAX fail-closed parsing, TEDelayedScaling forwarding,
    truthful active telemetry, and bootstrap dual registration (fixed + caller_overrides)."""
    import speed.fp8.runtime as fp8_rt

    # 1. Fail-closed parsing
    monkeypatch.delenv("TE_FP8_REDUCE_AMAX", raising=False)
    assert fp8_rt.parse_te_fp8_reduce_amax_env() is False
    for raw_false in ("auto", "0", "off", "false", "AUTO"):
        assert fp8_rt.parse_te_fp8_reduce_amax_env(raw_false) is False
    for raw_true in ("1", "on", "true", "TRUE"):
        assert fp8_rt.parse_te_fp8_reduce_amax_env(raw_true) is True
    with pytest.raises(RuntimeError, match="Invalid TE_FP8_REDUCE_AMAX"):
        fp8_rt.parse_te_fp8_reduce_amax_env("invalid_mode")

    # 2. Forwarding into TEDelayedScaling + truthful get_fp8_reduce_amax_active()
    recorded_kwargs: list[dict] = []

    class _FakeDelayedScaling:
        def __init__(self, **kwargs):
            recorded_kwargs.append(dict(kwargs))
            for k, v in kwargs.items():
                setattr(self, k, v)

        def delayed(self) -> bool:
            return True

    fake_fmt = SimpleNamespace(HYBRID="HYBRID", E4M3="E4M3")
    monkeypatch.setattr(fp8_rt, "USE_TE", True)
    monkeypatch.setattr(fp8_rt, "TEFormat", fake_fmt)
    monkeypatch.setattr(fp8_rt, "TEDelayedScaling", _FakeDelayedScaling)
    monkeypatch.setenv("SM120_FP8_GEMM", "0")
    try:
        monkeypatch.setenv("TE_FP8_REDUCE_AMAX", "auto")
        r_auto, kind = fp8_rt.build_te_fp8_recipe(SimpleNamespace(fp8_recipe="delayed", fp8_format="e4m3", fp8_margin=5))
        assert kind == "delayed"
        assert recorded_kwargs[-1]["reduce_amax"] is False
        fp8_rt.configure_fp8_runtime(enabled=True, recipe=r_auto, cache_weights=True)
        assert fp8_rt.get_fp8_reduce_amax_active() is False

        monkeypatch.setenv("TE_FP8_REDUCE_AMAX", "1")
        r_on, _ = fp8_rt.build_te_fp8_recipe(SimpleNamespace(fp8_recipe="delayed", fp8_format="e4m3", fp8_margin=5))
        assert recorded_kwargs[-1]["reduce_amax"] is True
        fp8_rt.configure_fp8_runtime(enabled=True, recipe=r_on, cache_weights=True)
        assert fp8_rt.get_fp8_reduce_amax_active() is True
    finally:
        fp8_rt.reset_fp8_runtime_state()

    # 3. Bootstrap dual-registry contract (default 'auto', caller override '1' preserved)
    saved_env = dict(os.environ)
    try:
        os.environ.pop("TE_FP8_REDUCE_AMAX", None)
        apply_production_defaults()
        assert os.environ["TE_FP8_REDUCE_AMAX"] == "auto"

        os.environ["TE_FP8_REDUCE_AMAX"] = "1"
        apply_production_defaults()
        assert os.environ["TE_FP8_REDUCE_AMAX"] == "1"
    finally:
        os.environ.clear()
        os.environ.update(saved_env)


@pytest.mark.cpu
def test_step_boundary_gc_exception_safe_and_bootstrap(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify StepBoundaryGC suppresses mid-step GC, collects at step boundaries,
    restores GC unconditionally on exceptions, fails closed on bad env, and registers in bootstrap."""
    import gc

    from speed.runtime.step_ops import StepBoundaryGC, parse_step_boundary_gc_env

    # 1. Fail-closed parsing
    monkeypatch.delenv("STEP_BOUNDARY_GC", raising=False)
    monkeypatch.delenv("STEP_BOUNDARY_GC_INTERVAL", raising=False)
    assert parse_step_boundary_gc_env() == (True, 50)
    assert parse_step_boundary_gc_env("0", "0") == (False, 0)
    with pytest.raises(RuntimeError, match="Invalid STEP_BOUNDARY_GC="):
        parse_step_boundary_gc_env("maybe", "50")
    with pytest.raises(RuntimeError, match="Invalid STEP_BOUNDARY_GC_INTERVAL"):
        parse_step_boundary_gc_env("1", "-5")
    with pytest.raises(RuntimeError, match="Invalid STEP_BOUNDARY_GC_INTERVAL"):
        parse_step_boundary_gc_env("1", "not_an_int")

    # 2. Normal lifecycle + boundary interval collection
    gc.enable()
    assert gc.isenabled() is True
    sgc = StepBoundaryGC(enabled=True, interval=3)
    with sgc:
        assert gc.isenabled() is False
        assert sgc.on_step_end(1) is False
        assert sgc.on_step_end(2) is False
        assert sgc.on_step_end(3) is True
        assert sgc.on_step_end(4) is False
        assert gc.isenabled() is False
    assert gc.isenabled() is True
    st = sgc.get_stats()
    assert st["enabled"] is True and st["active"] is False
    assert st["steps_seen"] == 4
    assert st["gc_suppressed_steps"] == 3
    assert st["boundary_collections"] == 1

    # 3. Exception safety: GC MUST be restored even when body raises
    with pytest.raises(ValueError, match="simulated_step_crash"):
        with StepBoundaryGC(enabled=True, interval=50):
            assert gc.isenabled() is False
            raise ValueError("simulated_step_crash")
    assert gc.isenabled() is True

    # 4. Disabled mode leaves GC untouched
    sgc_off = StepBoundaryGC(enabled=False, interval=50)
    with sgc_off:
        assert gc.isenabled() is True
        assert sgc_off.on_step_end(50) is False
    assert sgc_off.get_stats()["disabled_noop_steps"] == 1

    # 5. Bootstrap dual-registry contract
    saved_env = dict(os.environ)
    try:
        os.environ.pop("STEP_BOUNDARY_GC", None)
        os.environ.pop("STEP_BOUNDARY_GC_INTERVAL", None)
        apply_production_defaults()
        assert os.environ["STEP_BOUNDARY_GC"] == "1"
        assert os.environ["STEP_BOUNDARY_GC_INTERVAL"] == "50"

        os.environ["STEP_BOUNDARY_GC"] = "0"
        os.environ["STEP_BOUNDARY_GC_INTERVAL"] = "25"
        apply_production_defaults()
        assert os.environ["STEP_BOUNDARY_GC"] == "0"
        assert os.environ["STEP_BOUNDARY_GC_INTERVAL"] == "25"
    finally:
        os.environ.clear()
        os.environ.update(saved_env)


@pytest.mark.cpu
def test_act_offload_mlp_contract_planner_and_block(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify fine-grained async MLP activation offloading: fail-closed env parsing,
    PCIe/RAM host budget capping, bootstrap dual registration, Pareto planner upgrades
    on 1B/2B 128K (zero overhead at 4K), and Block tail-prefetch trigger placement."""
    from speed.model.block import Block
    from speed.model.recompute_planner import plan_fine_grained_recompute_schedule, resolve_muon_offload_cpu
    from speed.runtime.act_offload import (
        parse_act_offload_env,
        resolve_act_offload_max_host_bytes,
    )

    # 1. Fail-closed env parsing
    for k in (
        "ACT_OFFLOAD_MLP",
        "ACT_OFFLOAD_PREFETCH_HORIZON",
        "ACT_OFFLOAD_MIN_MIB",
        "ACT_OFFLOAD_MAX_GIB",
        "ACT_OFFLOAD_REQUIRE",
    ):
        monkeypatch.delenv(k, raising=False)

    cfg_def = parse_act_offload_env()
    assert cfg_def.mode == "auto"
    assert cfg_def.prefetch_horizon == 2
    assert cfg_def.min_bytes == (8 << 20)
    assert cfg_def.max_host_gib_raw == "auto"
    assert cfg_def.require is False

    with pytest.raises(RuntimeError, match="Invalid ACT_OFFLOAD_MLP"):
        parse_act_offload_env(mode_raw="invalid_mode")
    with pytest.raises(RuntimeError, match="ACT_OFFLOAD_PREFETCH_HORIZON"):
        parse_act_offload_env(horizon_raw="0")
    with pytest.raises(RuntimeError, match="ACT_OFFLOAD_MIN_MIB"):
        parse_act_offload_env(min_mib_raw="-1")
    with pytest.raises(RuntimeError, match="ACT_OFFLOAD_MAX_GIB"):
        parse_act_offload_env(max_gib_raw="-2.5")
    with pytest.raises(RuntimeError, match="ACT_OFFLOAD_REQUIRE=1 conflicts"):
        parse_act_offload_env(mode_raw="0", require_raw="1")

    # 2. PCIe Gen5 & multi-GPU host RAM cap
    assert resolve_act_offload_max_host_bytes("auto", local_world_size=4, avail_host_gib=200.0) == int(round(7.0 * (1 << 30)))
    assert resolve_act_offload_max_host_bytes("auto", local_world_size=4, avail_host_gib=58.0) == int(round(5.0 * (1 << 30)))
    assert resolve_act_offload_max_host_bytes("4.5", local_world_size=4, avail_host_gib=200.0) == int(round(4.5 * (1 << 30)))

    # 3. Bootstrap dual registration (fixed + caller_overrides)
    saved_env = dict(os.environ)
    try:
        for k in (
            "ACT_OFFLOAD_MLP",
            "ACT_OFFLOAD_PREFETCH_HORIZON",
            "ACT_OFFLOAD_MIN_MIB",
            "ACT_OFFLOAD_MAX_GIB",
            "ACT_OFFLOAD_REQUIRE",
        ):
            os.environ.pop(k, None)
        apply_production_defaults()
        assert os.environ["ACT_OFFLOAD_MLP"] == "auto"
        assert os.environ["ACT_OFFLOAD_PREFETCH_HORIZON"] == "2"
        assert os.environ["ACT_OFFLOAD_MIN_MIB"] == "8"
        assert os.environ["ACT_OFFLOAD_MAX_GIB"] == "auto"
        assert os.environ["ACT_OFFLOAD_REQUIRE"] == "0"

        os.environ["ACT_OFFLOAD_MLP"] = "0"
        os.environ["ACT_OFFLOAD_PREFETCH_HORIZON"] = "3"
        apply_production_defaults()
        assert os.environ["ACT_OFFLOAD_MLP"] == "0"
        assert os.environ["ACT_OFFLOAD_PREFETCH_HORIZON"] == "3"
    finally:
        os.environ.clear()
        os.environ.update(saved_env)

    # 4. Planner: 2B U-MoLT 128K on RTX 5090 (31.36 GiB usable) eliminates ALL 11 MLP outer ckpts
    #    and upgrades ALL 24 GDN-2 layers from outer_full -> outer_no_o / h_only!
    vram_5090 = int(31.36 * (1 << 30))
    plan_2b_common = dict(
        kda_mixer="gdn2",
        sm120_fp4_enabled=False,
        n_layer=32,
        n_embd=2048,
        n_head=32,
        head_dim=64,
        kda_to_mla_ratio=3,
        batch_size=1,
        seq_len=16384,
        logical_chunks=8,
        loop_steps=1,
        mtp_enabled=True,
        total_vram_bytes=vram_5090,
        budget_frac="auto",
        muon_offload_cpu=True,
        mlp_fc1_supported=False,
        expand_v=2.0,
        gdn2_bw_rank=128,
        fp8_mlp_compress_act=True,
        extra_ce_scratch_b=(480 << 20),
        mla_fp8_slim_act=True,
        sm120_fp8_mlp_epilogue=True,
        umolt_enabled=True,
        umolt_num_loops=2,
        umolt_detach_loop_feedback=True,
        umolt_encoder_layers=16,
        act_offload_max_host_bytes=int(7.0 * (1 << 30)),
    )
    p2b_off = plan_fine_grained_recompute_schedule(act_offload_mlp="0", **plan_2b_common)
    p2b_on = plan_fine_grained_recompute_schedule(act_offload_mlp="auto", **plan_2b_common)
    assert p2b_off["summary"]["fp8_mlp_outer_ckpt_count"] > 0
    assert p2b_off["summary"]["exclude_o_proj"] is False
    assert p2b_off["summary"]["act_offload_mlp_count"] == 0

    assert p2b_on["summary"]["act_offload_mlp_count"] == 30
    assert p2b_on["summary"]["fp8_mlp_outer_ckpt_count"] == 0
    assert p2b_on["summary"]["exclude_o_proj"] is True
    assert p2b_on["summary"]["outer_ckpt_count"] < p2b_off["summary"]["outer_ckpt_count"] or (
        p2b_on["summary"]["outer_save_o_count"] > p2b_off["summary"]["outer_save_o_count"]
    )
    assert p2b_on["summary"]["est_peak_gib"] <= p2b_on["summary"]["budget_gib"]
    assert not (set(p2b_on["act_offload_mlp_blocks"]) & set(p2b_on["fp8_mlp_outer_ckpt_blocks"]))

    # 5. Planner: 1B U-MoLT 128K on RTX 5090 strictly reduces GDN-2 outer checkpoints
    plan_1b_common = dict(plan_2b_common, n_embd=1280, n_head=20)
    p1b_off = plan_fine_grained_recompute_schedule(act_offload_mlp="0", **plan_1b_common)
    p1b_on = plan_fine_grained_recompute_schedule(act_offload_mlp="auto", **plan_1b_common)
    assert p1b_on["summary"]["act_offload_mlp_count"] > 0
    assert p1b_on["summary"]["outer_ckpt_count"] < p1b_off["summary"]["outer_ckpt_count"]

    # 6. Planner: 4K context fits easily in 32 GiB -> zero layers offloaded!
    p1b_4k = plan_fine_grained_recompute_schedule(
        act_offload_mlp="auto",
        **dict(plan_1b_common, seq_len=4096, logical_chunks=1),
    )
    assert p1b_4k["summary"]["act_offload_mlp_count"] == 0

    # 7. resolve_muon_offload_cpu never drops R17 Muon offload if doing so forces extra act_offload
    use_cpu_offload, _ = resolve_muon_offload_cpu("auto", act_offload_mlp="auto", **plan_1b_common)
    assert use_cpu_offload is True

    # 8. Block wiring: offloaded block disables MLP checkpointing; tail trigger sits at max(offload)+horizon
    tiny_cfg = SimpleNamespace(
        n_layer=8,
        n_embd=64,
        n_head=2,
        block_size=64,
        bias=False,
        dropout=0.0,
        kda_to_mla_ratio=3,
        kimi_linear_enabled=True,
        kda_mixer="gdn2",
        gdn2_head_dim=32,
        gdn2_expand_v=1.0,
        gdn2_num_v_heads=2,
        gdn2_bw_rank=0,
        gdn2_short_conv_kernel_size=4,
        gdn2_use_short_conv=False,
        gdn2_allow_neg_eigval=False,
        gdn2_safe_gate=True,
        gdn2_gate_lower_bound=-5.0,
        gdn2_fused=False,
        gdn2_fuse_in_norm=False,
        gdn2_decay_precision="bf16",
        gdn2_bw_precision="bf16",
        gdn2_out_gate_precision="bf16",
        mla_use_nope=True,
        mla_attention_backend="sdpa",
        mla_kv_rank=32,
        mla_q_rank=32,
        mla_qk_nope_head_dim=16,
        mla_qk_rope_head_dim=16,
        mla_v_head_dim=32,
        mla_fuse_qkv_rope_pack=False,
        mla_fuse_gate_o_proj=False,
        gated_attention_enabled=False,
        fuse_rmsnorm=False,
        fp8_enabled=True,
        sm120_fp4_enabled=False,
        fp8_mlp_checkpoint="1",
        act_offload_mlp_blocks=(0, 1, 2, 3),
        act_offload_prefetch_horizon=2,
    )
    b3 = Block(tiny_cfg, layer_idx=3)
    b5 = Block(tiny_cfg, layer_idx=5)
    b7 = Block(tiny_cfg, layer_idx=7)
    assert b3._act_offload_mlp is True and b3._act_offload_tail_trigger is False
    assert b3._should_checkpoint_fp8_mlp(torch.zeros(1)) is False
    assert b5._act_offload_mlp is False and b5._act_offload_tail_trigger is True
    assert b7._act_offload_mlp is False and b7._act_offload_tail_trigger is False

    # 9. Tensor subclass (simulating TE Float8Tensor/QuantizedTensor with invalid storage)
    #    is safely bypassed without touching untyped_storage().data_ptr().
    from speed.runtime.act_offload import FineGrainedActivationOffloader, _OffloadGroup

    class _FakeTETensorSubclass(torch.Tensor):
        @staticmethod
        def __new__(cls, shape):
            return torch.Tensor._make_wrapper_subclass(cls, shape, dtype=torch.float32)

        @classmethod
        def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
            return NotImplemented

    off_cpu = FineGrainedActivationOffloader(device="cpu")
    sub = _FakeTETensorSubclass((16, 16))
    grp = _OffloadGroup(0)
    assert off_cpu._pack_tensor(sub, grp, strict_allowlist=True) is sub
    assert off_cpu.stats["skip_param_or_unallowed_hits"] == 1

    # 10. Event-gated D2H drain avoids CUDACachingAllocator record_stream limbo fragmentation
    class _FakeEv:
        def __init__(self, done: bool):
            self._done = done
        def query(self) -> bool:
            return self._done

    class _FakeStream:
        def __init__(self):
            self.waited: list[object] = []
        def wait_event(self, ev) -> None:
            self.waited.append(ev)

    ev0, ev1, ev2, ev3 = _FakeEv(True), _FakeEv(False), _FakeEv(False), _FakeEv(False)
    fs = _FakeStream()
    off_cpu._inflight_d2h.append(([torch.zeros(4)], ev0))
    off_cpu._inflight_d2h.append(([torch.zeros(4)], ev1))
    off_cpu._inflight_d2h.append(([torch.zeros(4)], ev2))
    off_cpu._inflight_d2h.append(([torch.zeros(4)], ev3))
    off_cpu._drain_inflight_d2h(fs, max_keep=2)
    assert len(off_cpu._inflight_d2h) == 2
    assert fs.waited == [ev1]  # ev0 was already done (no wait); ev1 exceeded max_keep=2 -> waited!
    off_cpu._drain_inflight_d2h(fs, max_keep=0)
    assert len(off_cpu._inflight_d2h) == 0
    assert fs.waited == [ev1, ev2, ev3]


@pytest.mark.cpu
def test_gdn2_bwd_cp_fused_static_contract() -> None:
    """Verify gdn2_bwd_cp_fused.cu uses triangular-skip MMAs on Akk & diagonal blk0/blk2,
    statically proves s_dh_f32_stash disjointness from s_do, and reuses s_do for Phase-2 k/q."""
    cu_path = Path(__file__).resolve().parents[2] / "speed" / "src" / "gdn2_cuda" / "gdn2_bwd_cp_fused.cu"
    src = cu_path.read_text(encoding="utf-8")

    # 1. Triangular-skip MMA helpers exist and are wired to Akk + all 16 diagonal blk0/blk2 calls
    assert "void warp_mma_nn_tril(" in src
    assert "void warp_mma_tn_tril(" in src
    assert "warp_mma_tn_tril<kCpBwdBT, kCpBwdBV, kCpBwdBT, 1>(r_work[0], s_wy_A" in src
    assert "warp_mma_nn_tril<kCpBwdBT, kCpBwdBV, kCpBwdBT, 1>(r_work[0], s_wy_A" in src
    assert "warp_mma_tn_tril<kCpBwdBT, K_DIM, kCpBwdBT, WN_K>(tmp, s_wy_A" in src
    assert src.count("warp_mma_nn_tril<32, K_DIM, 32, WN_K>") == 8
    assert src.count("warp_mma_tn_tril<32, K_DIM, 32, WN_K>") == 8
    # Zero dense 32x32 MMA calls remaining on diagonal blk0/blk2
    assert "warp_mma_nn<32, K_DIM, 32, WN_K>(f_dkt, s_p2_blk2_" not in src
    assert "warp_mma_nn<32, K_DIM, 32, WN_K>(f_dq2, s_p2_blk0_" not in src
    assert "warp_mma_tn<32, K_DIM, 32, WN_K>(f_dkt, s_p2_blk2_" not in src
    assert "warp_mma_tn<32, K_DIM, 32, WN_K>(f_dkt, s_p2_blk0_" not in src

    # 2. s_do SMEM reuse is statically verified disjoint from s_dh_f32_stash with +0 B SMEM
    assert "s_dh_f32_stash must remain disjoint from s_do" in src
    assert "constexpr bool kCacheKInDo = (kDoBytes >= kTile64KBytes);" in src
    assert "constexpr bool kCacheQInDo = (kDoBytes >= 2 * kTile64KBytes);" in src
    assert "load_bf16_64xC_swz<K_DIM>(s_p2_k_all" in src
    assert "load_bf16_64xC_swz<K_DIM>(s_p2_q_all" in src


@pytest.mark.cpu
def test_rank0_logging_compact_console_and_ddp_device_id(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify rank-0/LOG_VERBOSE logging contract, 4-GPU GlobalBatch summary fix,
    compact vs verbose step lines with identical metrics, and DDP device_id fallback."""
    import speed.runtime as runtime_pkg
    from speed.logical_context import LogicalContextGeometry
    from speed.runtime.distributed import init_distributed
    from speed.runtime.logging import is_rank0, is_verbose_logging, log_rank0, log_verbose
    from speed.runtime.profiling import StepTimingTracker
    from speed.runtime.step_ops import log_step_interval
    from speed.runtime.validation import (
        TrainOptions,
        print_startup_summary,
        verify_post_load_embedding_stats,
    )

    # 1. Rank-0 and LOG_VERBOSE gating before torch.distributed init
    monkeypatch.delenv("RANK", raising=False)
    monkeypatch.setenv("LOG_VERBOSE", "0")
    assert is_rank0() is True
    assert is_verbose_logging() is False
    log_rank0("rank0-visible")
    log_verbose("verbose-hidden")
    out = capsys.readouterr().out
    assert "rank0-visible" in out
    assert "verbose-hidden" not in out

    monkeypatch.setenv("RANK", "2")
    monkeypatch.setenv("LOG_VERBOSE", "1")
    assert is_rank0() is False
    assert is_verbose_logging() is True
    log_rank0("rank2-suppressed")
    log_verbose("rank2-verbose-suppressed")
    assert capsys.readouterr().out == ""

    monkeypatch.setenv("RANK", "0")
    log_verbose("rank0-verbose-visible")
    assert "rank0-verbose-visible" in capsys.readouterr().out

    # 2. Single-registry LOG_VERBOSE in bootstrap.py (fixed + caller_overrides) and RUNTIME_SOURCE_FILES
    assert "speed/runtime/logging.py" in runtime_pkg.RUNTIME_SOURCE_FILES
    saved_env = dict(os.environ)
    try:
        os.environ.pop("LOG_VERBOSE", None)
        apply_production_defaults()
        assert os.environ["LOG_VERBOSE"] == "0"
        os.environ["LOG_VERBOSE"] = "1"
        apply_production_defaults()
        assert os.environ["LOG_VERBOSE"] == "1"
    finally:
        os.environ.clear()
        os.environ.update(saved_env)

    # 3. Compact startup summary fixes 4-GPU GlobalBatch (2 * 256 = 512, not 2 * 64 = 128)
    #    and hides verbose dumps when LOG_VERBOSE=0; fail-closed embedding guard stays active.
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("LOG_VERBOSE", "0")
    fake_cfg = SimpleNamespace(
        n_layer=32,
        n_embd=2048,
        n_head=32,
        loop_steps=1,
        umolt_enabled=True,
        umolt_encoder_layers=16,
        umolt_num_loops=2,
        umolt_loop_loss_weights=(1.0, 2.0),
        umolt_detach_loop_feedback=True,
        umolt_qk_norm=True,
        umolt_depth_sources="all",
        umolt_decoder_gdn2_mode="ct1",
        kimi_linear_enabled=True,
        kda_mixer="gdn2",
        gdn2_head_dim=64,
        kda_short_conv_kernel_size=4,
        activation_checkpoint_mode="selective",
        kda_checkpoint_scope="attention",
        mla_attention_backend="flash",
        landmark_enabled=True,
        landmark_backend="triton",
        landmark_block_size=64,
        landmark_remote_top_m=0,
        landmark_remote_route_tile=64,
        gated_attention_enabled=True,
        gated_attention_position="after_sdpa",
        gated_attention_granularity="headwise",
        gated_attention_head_specific=True,
        gated_attention_activation="sigmoid",
        mla_use_nope=True,
        mla_kv_rank=256,
        mla_q_rank=256,
        mla_qk_nope_head_dim=48,
        mla_qk_rope_head_dim=16,
        mla_v_head_dim=64,
        tie_embeddings=True,
        init_std=0.02,
        vocab_size_requested=65536,
        vocab_size=65536,
        vocab_size_multiple=128,
        loss_backend="fused_chunked",
        lm_head_chunk_size=1024,
        curriculum_source_sampling="weighted",
        curriculum_boundary_fracs="0.33,0.66,0.85",
        curriculum_phase0_weights="15,75,10",
        curriculum_phase1_weights="75,15,10",
        curriculum_phase2_weights="20,10,70",
        curriculum_phase3_weights="35,33,32",
        curriculum_phase0_fim="0.25,0.00,0.15",
        curriculum_phase1_fim="0.75,0.00,0.50",
        curriculum_phase2_fim="0.85,0.00,0.90",
        curriculum_phase3_fim="0.80,0.00,0.80",
        fim_loss_mode="full",
        fim_score_eos=True,
        fim_prefix_token="<|fim_prefix|>",
        fim_suffix_token="<|fim_suffix|>",
        fim_middle_token="<|fim_middle|>",
        mtp_enabled=True,
        mtp_depth=1,
        mtp_loss_weight=0.1,
        mtp_chain_mask=True,
        mtp_boundary_mask=True,
        mtp_compile=False,
        mtp_checkpoint_block=False,
        mtp_pad_to_multiple=4096,
        mtp_debug_validate_idx=False,
        mla_block_checkpoint=False,
        fp8_enabled=True,
        fp8_recipe="delayed",
        fp8_format="e4m3",
        fp8_scope="mlp_mla_kda_qkv_o",
        fp8_cache_weights=True,
        fp8_include_mtp=True,
        fused_mlp_enabled=True,
        fused_mlp_backend="te",
        mla_fuse_qkv_rope_pack=True,
        mla_fuse_gate_o_proj=False,
    )
    geom = LogicalContextGeometry(
        total_model_positions=4096,
        total_real_tokens=4096,
        chunk_model_positions=4096,
        chunk_real_tokens=4096,
        chunks=1,
    )
    opts = TrainOptions(
        device="cpu",
        model_dtype=torch.bfloat16,
        model_dtype_label="bf16",
        micro_batch_size=2,
        gradient_accumulation_steps=64,
        max_steps=420,
        warmup_steps=800,
        checkpoint_interval=30,
        save_final_checkpoint=True,
        log_interval=10,
        learning_rate=1.2e-4,
        min_lr=1.2e-5,
        lr_schedule="wsd",
        lr_decay_frac=0.0,
        lr_decay_steps=0,
        lr_decay_shape="cosine",
        grad_clip_norm=1.0,
        tokens_per_step=2 * 256 * 4096,
        use_torch_compile=False,
        use_cuda_graph_model=False,
        kda_slot_graph=False,
        use_cuda_graph_mtp_cutce=False,
        cuda_graph_cache_quantized_params=False,
        cuda_graph_warmup_iters=0,
        torch_compile_granularity="block",
        use_compile_cudagraphs=False,
        use_compile_max_autotune=False,
        use_compile_coordinate_descent=False,
        use_compile_dynamic=False,
        compile_dense_mlp=False,
        compile_dense_mlp_include_mtp=False,
        compile_dense_mlp_fullgraph=False,
        compile_dense_mlp_fp8_policy="static_split",
        compile_dense_mlp_static_tokens=0,
        compile_fp8_attention_linears=False,
        compile_fp8_attention_scope="all",
        disable_compile_lru_cache=True,
        pin_memory=False,
        non_blocking_transfer=False,
        dataloader_num_workers=4,
        dataloader_prefetch_factor=4,
        dataloader_persistent_workers=True,
        checkpoint_path="ckpt.pt",
        final_checkpoint_path="final.pt",
        external_val_dir="",
        eval_interval=0,
        eval_max_groups=0,
        save_best_checkpoint=True,
        best_checkpoint_path="best.pt",
        fp32_grad_flush_interval=16,
        logical_geometry=geom,
        logical_context_enabled=False,
        use_gdn2=True,
        hisa_prune_active=False,
        kda_layers=24,
        mla_layers=8,
        kda_block_ckpt_layers=0,
        kda_block_stride=1,
        kda_block_offset=0,
        effective_kda_gate_beta_fusion=False,
        effective_kda_norm_gate_fusion=False,
        effective_kda_causal_conv1d=False,
        effective_kda_fused_conv_l2norm=False,
        effective_kda_conv_backend="gdn2_cuda_triton",
        effective_mla_attention_backend="landmark_triton",
        effective_rmsnorm_backend="te",
        world_size=4,
        global_gradient_accumulation_steps=256,
        curriculum_total_steps=420,
    )
    print_startup_summary(fake_cfg, opts)
    compact_startup = capsys.readouterr().out
    compact_lines = [ln for ln in compact_startup.splitlines() if ln.strip()]
    assert len(compact_lines) <= 6
    assert "GlobalBatch=512" in compact_startup
    assert "GlobalBatch=128" not in compact_startup
    assert "DenseMLP compile:" not in compact_startup

    monkeypatch.setenv("LOG_VERBOSE", "1")
    print_startup_summary(fake_cfg, opts)
    verbose_startup = capsys.readouterr().out
    assert "Global Batch Size = 512" in verbose_startup
    assert "DenseMLP compile:" in verbose_startup

    # Fail-closed embedding std guard stays active under LOG_VERBOSE=0
    monkeypatch.setenv("LOG_VERBOSE", "0")
    bad_emb_model = SimpleNamespace(
        transformer=SimpleNamespace(wte=SimpleNamespace(weight=torch.randn(32, 16) * 0.5))
    )
    with pytest.raises(RuntimeError, match="Embedding std is too large"):
        verify_post_load_embedding_stats(bad_emb_model)

    # 4. Compact vs verbose per-step console output with identical interval_metrics
    class _FakeDataset:
        fim_docs = 30
        normal_docs = 70

        def _curriculum_phase(self) -> int:
            return 3

        def curriculum_status_string(self) -> str:
            return "Curr[weighted] P3(ANNEAL) W(c/n/m)=0.35/0.33/0.32 FIM=0.80/0.00/0.80"

        def source_token_mix_string(self) -> str:
            return "TokMix(c/n/m)=0.35/0.33/0.32"

    step_kw = dict(
        step=390,
        max_steps=420,
        train_loss=3.0089,
        train_main_loss=2.7174,
        train_mtp_loss=2.9153,
        ema_loss=3.0211,
        lr=1.2e-4,
        step_grad_norm=0.49,
        step_attn_grad=1.23e-2,
        step_valid_loss_tokens=2090000,
        loss_token_ratio=0.9966,
        step_mtp_valid_tokens=2080000,
        step_fim_valid_tokens=500000,
        step_normal_valid_tokens=1590000,
        opt_steps_since_log=10,
        loss_tokens_since_log=20900000,
        last_log_time=1000.0,
        tokens_per_step=2097152,
        device="cpu",
        dataset=_FakeDataset(),
        use_stateless_data_pipeline=True,
        dataloader_num_workers=4,
        timing_tracker=StepTimingTracker(enabled=False, device="cpu"),
        umolt_loop_losses=(2.6758, 2.7067),
    )
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("LOG_VERBOSE", "0")
    m_compact, _ = log_step_interval(**step_kw)
    compact_step = capsys.readouterr().out.strip()
    assert len(compact_step) < 160
    assert "Step 390/420" in compact_step
    assert "Loss 3.0089 (Main 2.7174, Loop 2.6758/2.7067, MTP 2.9153)" in compact_step
    assert "LR 1.20e-04 | GN 0.49" in compact_step
    assert compact_step.endswith("| P3")
    assert "ValidTok" not in compact_step and "Curr[" not in compact_step

    monkeypatch.setenv("LOG_VERBOSE", "1")
    m_verbose, _ = log_step_interval(**step_kw)
    verbose_step = capsys.readouterr().out.strip()
    assert "TrainLoss 3.0089" in verbose_step
    assert "LoopL 2.6758/2.7067" in verbose_step
    assert "ValidTok 2,090,000" in verbose_step
    assert "Curr[weighted] P3(ANNEAL)" in verbose_step
    assert set(m_compact.keys()) == set(m_verbose.keys())

    monkeypatch.setenv("RANK", "1")
    monkeypatch.setenv("LOG_VERBOSE", "0")
    m_rank1, _ = log_step_interval(**step_kw)
    assert capsys.readouterr().out == ""
    assert set(m_rank1.keys()) == set(m_compact.keys())

    # 5. init_distributed passes device_id=cuda:<local_rank> and falls back cleanly on TypeError
    import torch.distributed as dist

    recorded_calls: list[dict[str, object]] = []
    monkeypatch.setenv("WORLD_SIZE", "4")
    monkeypatch.setenv("RANK", "2")
    monkeypatch.setenv("LOCAL_RANK", "2")
    monkeypatch.setenv("DDP_CPU_THREADS_PER_RANK", "0")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)
    monkeypatch.setattr(torch.cuda, "set_device", lambda idx: None)
    monkeypatch.setattr(dist, "is_initialized", lambda: False)

    def _fake_init_pg(**kwargs):
        recorded_calls.append(dict(kwargs))

    monkeypatch.setattr(dist, "init_process_group", _fake_init_pg)
    ctx = init_distributed(device="cuda")
    assert ctx.enabled and ctx.rank == 2 and ctx.local_rank == 2 and ctx.backend == "nccl"
    assert len(recorded_calls) == 1
    assert recorded_calls[0].get("device_id") == torch.device("cuda", 2)

    recorded_calls.clear()

    def _fake_init_pg_legacy(**kwargs):
        recorded_calls.append(dict(kwargs))
        if "device_id" in kwargs:
            raise TypeError("init_process_group() got an unexpected keyword argument 'device_id'")

    monkeypatch.setattr(dist, "init_process_group", _fake_init_pg_legacy)
    ctx2 = init_distributed(device="cuda")
    assert ctx2.enabled and ctx2.backend == "nccl"
    assert len(recorded_calls) == 2
    assert "device_id" in recorded_calls[0]
    assert "device_id" not in recorded_calls[1]
