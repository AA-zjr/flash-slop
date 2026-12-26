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
