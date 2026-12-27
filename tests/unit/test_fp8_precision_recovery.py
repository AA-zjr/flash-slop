"""Unit, contract, state-machine, and RTX 5090 GPU tests for Dynamic FP8/FP16acc Precision Recovery."""

from __future__ import annotations

import ast
from pathlib import Path
import types

import pytest
import torch
import torch.nn as nn

from speed.fp8 import FP8_SOURCE_FILES
from speed.fp8.compressed_mlp import (
    _try_sm120_fc1_silu_quant,
    _try_sm120_fc2_dgrad_dsilu_quant,
    get_compressed_mlp_stats,
)
from speed.fp8.precision_recovery import (
    DynamicFP8PrecisionController,
    Fp8PrecisionRecoveryConfig,
    PrecisionLevel,
    get_fp8_precision_recovery_stats,
    parse_fp8_precision_recovery_env,
    reset_fp8_precision_recovery_stats,
)
from speed.fp8.runtime import (
    USE_TE,
    _resolve_effective_fp8_margin,
    build_te_fp8_recipe,
    configure_fp8_runtime,
    get_fp8_recipe,
    get_fp8_recipe_margin,
    get_te_first_microbatch,
    reset_fp8_runtime_state,
    set_fp8_recipe_margin,
    set_te_first_microbatch,
    te_fp8_autocast_context,
)
from speed.fp8.sm120_gemm import (
    MODE_F32_CTRL,
    MODE_P2_K64,
    MODE_P4_K128,
    MODE_P8_K256,
    get_sm120_fp8_gemm_stats,
    get_sm120_fp8_runtime_precision,
    is_sm120_fp8_margin_settling,
    parse_sm120_fp8_gemm_env,
    reset_sm120_fp8_gemm_stats,
    reset_sm120_fp8_runtime_precision,
    resolve_sm120_fp8_effective_mode,
    set_sm120_fp8_runtime_precision,
)
from speed.fp8.te_compat import _dispatch_sm120_te_general_gemm

REPO_ROOT = Path(__file__).resolve().parents[2]


def _extract_bootstrap_env_registries() -> tuple[set[str], set[str]]:
    src = (REPO_ROOT / "speed" / "runtime" / "bootstrap.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    fixed_keys: set[str] | None = None
    override_keys: set[str] | None = None
    for node in ast.walk(tree):
        target_name: str | None = None
        val: ast.AST | None = None
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            target_name = node.targets[0].id
            val = node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            target_name = node.target.id
            val = node.value
        if target_name == "fixed" and isinstance(val, ast.Dict):
            fixed_keys = {
                k.value for k in val.keys if isinstance(k, ast.Constant) and isinstance(k.value, str)
            }
        elif target_name == "caller_overrides" and isinstance(val, ast.Set):
            override_keys = {
                e.value for e in val.elts if isinstance(e, ast.Constant) and isinstance(e.value, str)
            }
    assert fixed_keys is not None and override_keys is not None
    return fixed_keys, override_keys


class _DummyDType:
    kFloat8E4M3 = "E4M3"
    kFloat8E5M2 = "E5M2"


class _DummyTex:
    DType = _DummyDType


class _DummyCurrentScalingQuantizer:
    pass


class _DummyQuantizer:
    def __init__(self, name: str):
        self.name = name
        self.scale = torch.ones((1,), dtype=torch.float32)
        self.amax = torch.zeros((1,), dtype=torch.float32)
        self.dtype = _DummyDType.kFloat8E4M3


class _DummyStorage:
    def __init__(self, row, col, scale_inv, fp8_dtype, quantizer=None, transpose_invalid=False):
        self._data = row
        self._transpose = col
        self._scale_inv = scale_inv
        self._fp8_dtype = fp8_dtype
        self._quantizer = quantizer
        self._transpose_invalid = transpose_invalid


class _DummyDelayedRecipe:
    def __init__(self, margin: int = 5, delayed_flag: bool = True, amax_history_len: int = 16):
        self.margin = int(margin)
        self._delayed = bool(delayed_flag)
        self.amax_history_len = int(amax_history_len)
        self.fp8_format = "E4M3"
        self.fp8_gemm_dgrad = types.SimpleNamespace(use_split_accumulator=False)
        self.fp8_gemm_wgrad = types.SimpleNamespace(use_split_accumulator=True)

    def delayed(self) -> bool:
        return self._delayed


class _DummyTrackedLinear(nn.Module):
    _is_fp8_precision_tracked = True

    def __init__(self, name: str, out_f: int = 32, in_f: int = 32):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_f, in_f) * 0.02)
        self._q_bwd = _DummyQuantizer(f"{name}.go_q")
        self._fp8_bwd_quantizers = (self._q_bwd,)
        self._fp8_bwd_amax_history = torch.ones((16, 1), dtype=torch.float32)


class _DummyModel(nn.Module):
    def __init__(self, n_layers: int = 8):
        super().__init__()
        self.layers = nn.ModuleList([_DummyTrackedLinear(f"l{i}") for i in range(n_layers)])


@pytest.fixture(autouse=True)
def _clean_precision_globals():
    reset_sm120_fp8_runtime_precision()
    reset_sm120_fp8_gemm_stats()
    reset_fp8_precision_recovery_stats()
    get_compressed_mlp_stats(reset=True)
    yield
    reset_sm120_fp8_runtime_precision()
    reset_sm120_fp8_gemm_stats()
    reset_fp8_precision_recovery_stats()
    get_compressed_mlp_stats(reset=True)


@pytest.mark.cpu
@pytest.mark.contract
def test_fp8_precision_recovery_env_registry_and_fail_closed_cpu(monkeypatch):
    fixed_keys, override_keys = _extract_bootstrap_env_registries()
    expected_flags = (
        "SM120_FP8_FPROP_MODE",
        "SM120_FP8_DGRAD_MODE",
        "SM120_FP8_WGRAD_MODE",
        "SM120_FP8_PRECISION_RECOVERY",
        "SM120_FP8_RECOVERY_REQUIRE",
        "SM120_FP8_RECOVERY_COOLDOWN_STEPS",
        "SM120_FP8_RECOVERY_MARGIN_SETTLE_STEPS",
        "SM120_FP8_RECOVERY_ANNEAL_FRAC",
        "SM120_FP8_RECOVERY_GRAD_SPIKE_RATIO",
        "SM120_FP8_RECOVERY_UNDERFLOW_THRESH",
        "SM120_FP8_RECOVERY_CHECK_INTERVAL",
        "SM120_FP8_RECOVERY_SKIP_NONFINITE",
        "SM120_FP8_RECOVERY_PROBE_INTERVAL",
    )
    for flag in expected_flags:
        assert flag in fixed_keys, f"{flag} missing from bootstrap.py fixed dict"
        assert flag in override_keys, f"{flag} missing from bootstrap.py caller_overrides set"

    assert "speed/fp8/precision_recovery.py" in FP8_SOURCE_FILES

    # Auto mode follows SM120_FP8_GEMM FP16-acc status
    monkeypatch.setenv("SM120_FP8_GEMM", "all")
    monkeypatch.setenv("SM120_FP8_GEMM_MODE", "p8_k256")
    monkeypatch.setenv("SM120_FP8_FPROP_MODE", "auto")
    monkeypatch.setenv("SM120_FP8_DGRAD_MODE", "auto")
    monkeypatch.setenv("SM120_FP8_WGRAD_MODE", "auto")
    monkeypatch.setenv("SM120_FP8_PRECISION_RECOVERY", "auto")
    monkeypatch.setenv("SM120_FP8_RECOVERY_REQUIRE", "0")
    cfg = parse_fp8_precision_recovery_env()
    assert cfg.enabled is True
    assert cfg.base_margin == 5

    # When all layouts are already f32_ctrl, auto disables recovery cleanly
    monkeypatch.setenv("SM120_FP8_GEMM_MODE", "f32_ctrl")
    assert parse_fp8_precision_recovery_env().enabled is False

    # Fail-closed validation checks
    monkeypatch.setenv("SM120_FP8_GEMM_MODE", "p8_k256")
    monkeypatch.setenv("SM120_FP8_PRECISION_RECOVERY", "bogus")
    with pytest.raises(ValueError, match="Invalid SM120_FP8_PRECISION_RECOVERY"):
        parse_fp8_precision_recovery_env()

    monkeypatch.setenv("SM120_FP8_PRECISION_RECOVERY", "0")
    monkeypatch.setenv("SM120_FP8_RECOVERY_REQUIRE", "1")
    with pytest.raises(RuntimeError, match="conflicts with SM120_FP8_PRECISION_RECOVERY=0"):
        parse_fp8_precision_recovery_env()

    monkeypatch.setenv("SM120_FP8_PRECISION_RECOVERY", "1")
    monkeypatch.setenv("SM120_FP8_GEMM", "0")
    with pytest.raises(RuntimeError, match="requires SM120_FP8_GEMM != '0'"):
        parse_fp8_precision_recovery_env()

    monkeypatch.setenv("SM120_FP8_GEMM", "all")
    monkeypatch.setenv("SM120_FP8_RECOVERY_REQUIRE", "0")
    monkeypatch.setenv("SM120_FP8_RECOVERY_MARGIN_SETTLE_STEPS", "0")
    with pytest.raises(ValueError, match="SM120_FP8_RECOVERY_MARGIN_SETTLE_STEPS"):
        parse_fp8_precision_recovery_env()

    monkeypatch.setenv("SM120_FP8_RECOVERY_MARGIN_SETTLE_STEPS", "2")
    monkeypatch.setenv("SM120_FP8_RECOVERY_ANNEAL_FRAC", "1.5")
    with pytest.raises(ValueError, match="SM120_FP8_RECOVERY_ANNEAL_FRAC"):
        parse_fp8_precision_recovery_env()

    monkeypatch.setenv("SM120_FP8_RECOVERY_ANNEAL_FRAC", "0.15")
    monkeypatch.setenv("SM120_FP8_WGRAD_MODE", "not_a_mode")
    with pytest.raises(ValueError, match="Unknown mode"):
        parse_sm120_fp8_gemm_env()


@pytest.mark.cpu
@pytest.mark.contract
def test_per_layout_mode_isolation_and_margin_settling_dispatch_cpu(monkeypatch):
    monkeypatch.setenv("SM120_FP8_GEMM", "all")
    monkeypatch.setenv("SM120_FP8_GEMM_MODE", "p8_k256")
    monkeypatch.setenv("SM120_FP8_FPROP_MODE", "p8_k256")
    monkeypatch.setenv("SM120_FP8_DGRAD_MODE", "p4_k128")
    monkeypatch.setenv("SM120_FP8_WGRAD_MODE", "f32_ctrl")
    monkeypatch.setenv("SM120_FP8_GEMM_TILE", "auto")
    monkeypatch.setenv("SM120_REQUIRE_FP8_GEMM", "1")
    monkeypatch.delenv("TE_FP8_MARGIN", raising=False)

    cfg = parse_sm120_fp8_gemm_env()
    assert cfg.mode_for_layout("TN") == MODE_P8_K256
    assert cfg.mode_for_layout("NN") == MODE_P4_K128
    assert cfg.mode_for_layout("NT") == MODE_F32_CTRL
    # Effective margin still auto-raises to 5 because TN uses p8_k256
    assert _resolve_effective_fp8_margin(types.SimpleNamespace(fp8_margin=0)) == 5

    # All f32_ctrl needs margin 0
    monkeypatch.setenv("SM120_FP8_FPROP_MODE", "f32_ctrl")
    monkeypatch.setenv("SM120_FP8_DGRAD_MODE", "f32_ctrl")
    monkeypatch.setenv("SM120_FP8_WGRAD_MODE", "f32_ctrl")
    assert _resolve_effective_fp8_margin(types.SimpleNamespace(fp8_margin=0)) == 0

    # Restore split modes for dispatch test
    monkeypatch.setenv("SM120_FP8_FPROP_MODE", "p8_k256")
    monkeypatch.setenv("SM120_FP8_DGRAD_MODE", "p4_k128")
    monkeypatch.setenv("SM120_FP8_WGRAD_MODE", "f32_ctrl")

    dispatched: list[tuple[str, int]] = []

    def _raw_gemm(*args, **kwargs):
        raise AssertionError("raw_gemm should not be called under REQUIRE=1 valid SM120 dispatch")

    def _fake_sm120(a_mat, b_mat, sa, sb, *, out=None, mode=3, tile=0, out_dtype=torch.bfloat16, accumulate=False, split_k=1):
        dispatched.append((f"{tuple(a_mat.shape)}x{tuple(b_mat.shape)}", int(mode)))
        return torch.zeros((a_mat.shape[0], b_mat.shape[0]), dtype=out_dtype)

    s_one = torch.ones((1,), dtype=torch.float32)
    q_ok = _DummyQuantizer("healthy")
    q_bad = _DummyQuantizer("outlier")
    W = _DummyStorage(torch.zeros((512, 256), dtype=torch.uint8), torch.zeros((256, 512), dtype=torch.uint8), s_one, _DummyDType.kFloat8E4M3)
    X = _DummyStorage(torch.zeros((1024, 256), dtype=torch.uint8), torch.zeros((256, 1024), dtype=torch.uint8), s_one, _DummyDType.kFloat8E4M3)
    dY_ok = _DummyStorage(torch.zeros((1024, 512), dtype=torch.uint8), torch.zeros((512, 1024), dtype=torch.uint8), s_one, _DummyDType.kFloat8E4M3, quantizer=q_ok)
    dY_bad = _DummyStorage(torch.zeros((1024, 512), dtype=torch.uint8), torch.zeros((512, 1024), dtype=torch.uint8), s_one, _DummyDType.kFloat8E4M3, quantizer=q_bad)

    def _run(A, B, layout, margin=5):
        return _dispatch_sm120_te_general_gemm(
            _raw_gemm,
            A,
            B,
            layout=layout,
            out_dtype=torch.bfloat16,
            _gemm_fn=_fake_sm120,
            _tex_mod=_DummyTex,
            _current_scaling_cls=_DummyCurrentScalingQuantizer,
            _recipe_fn=lambda: _DummyDelayedRecipe(margin=margin),
            _device_props_fn=lambda _d: ((12, 0), 170),
        )

    # 1. Per-layout static modes
    _run(W, X, "TN", margin=5)
    _run(W, dY_ok, "NN", margin=5)
    _run(X, dY_ok, "NT", margin=5)
    assert [m for _, m in dispatched[-3:]] == [MODE_P8_K256, MODE_P4_K128, MODE_F32_CTRL]

    # 2. Per-layer quantizer isolation: only q_bad NN is promoted to f32_ctrl; q_ok NN stays p4_k128
    set_sm120_fp8_runtime_precision(
        active=True,
        level=0,
        isolated_quantizer_ids=(id(q_bad),),
    )
    _run(W, dY_ok, "NN", margin=5)
    _run(W, dY_bad, "NN", margin=5)
    assert [m for _, m in dispatched[-2:]] == [MODE_P4_K128, MODE_F32_CTRL]
    stats = get_sm120_fp8_gemm_stats()
    assert stats["layer_isolated_f32_hits"] == 1
    assert stats["fallback_hits"] == 0

    # 3. L3 (all f32_ctrl) with margin=0 MUST succeed with ZERO fallback even under REQUIRE=1
    set_sm120_fp8_runtime_precision(
        active=True,
        level=3,
        fprop_mode=MODE_F32_CTRL,
        dgrad_mode=MODE_F32_CTRL,
        wgrad_mode=MODE_F32_CTRL,
        margin_settling=False,
    )
    _run(W, X, "TN", margin=0)
    _run(W, dY_ok, "NN", margin=0)
    assert [m for _, m in dispatched[-2:]] == [MODE_F32_CTRL, MODE_F32_CTRL]
    assert get_sm120_fp8_gemm_stats()["fallback_hits"] == 0

    # 4. margin_settling=True MUST unconditionally force f32_ctrl even if layout_modes say p8_k256!
    set_sm120_fp8_runtime_precision(
        active=True,
        level=0,
        fprop_mode=MODE_P8_K256,
        dgrad_mode=MODE_P8_K256,
        wgrad_mode=MODE_P8_K256,
        margin_settling=True,
    )
    assert is_sm120_fp8_margin_settling() is True
    _run(W, X, "TN", margin=5)
    _run(W, dY_ok, "NN", margin=5)
    assert [m for _, m in dispatched[-2:]] == [MODE_F32_CTRL, MODE_F32_CTRL]

    # 5. Fused MLP epilogue FC1/FC2 also honors runtime precision override & layer isolation
    monkeypatch.setenv("SM120_FP8_MLP_EPILOGUE", "1")
    monkeypatch.setenv("SM120_REQUIRE_FP8_MLP_EPILOGUE", "1")
    mlp_modes: list[tuple[str, int]] = []

    def _fake_fc1(*args, mode=3, **kwargs):
        mlp_modes.append(("fc1", int(mode)))

    def _fake_fc2(*args, mode=3, **kwargs):
        mlp_modes.append(("fc2", int(mode)))

    set_sm120_fp8_runtime_precision(
        active=True,
        level=2,
        fprop_mode=MODE_P8_K256,
        dgrad_mode=MODE_F32_CTRL,
        wgrad_mode=MODE_F32_CTRL,
        margin_settling=False,
    )
    ok1 = _try_sm120_fc1_silu_quant(
        torch.zeros((128, 128), dtype=torch.uint8),
        s_one,
        _DummyStorage(torch.zeros((256, 128), dtype=torch.uint8), None, s_one, _DummyDType.kFloat8E4M3),
        _DummyDType.kFloat8E4M3,
        _DummyQuantizer("fc2_in"),
        _DummyDelayedRecipe(margin=5),
        act_fp8_row=torch.zeros((128, 256), dtype=torch.uint8),
        fc1_out_fp8=torch.zeros((128, 256), dtype=torch.uint8),
        fc1_scale=torch.ones((128, 2), dtype=torch.float32),
        need_fc1_comp=True,
        _tex_mod=_DummyTex,
        _device_cc_fn=lambda _d: (12, 0),
        _kernel_fn=_fake_fc1,
    )
    ok2 = _try_sm120_fc2_dgrad_dsilu_quant(
        _DummyStorage(torch.zeros((128, 128), dtype=torch.uint8), None, s_one, _DummyDType.kFloat8E4M3, quantizer=q_bad),
        _DummyStorage(None, torch.zeros((256, 128), dtype=torch.uint8), s_one, _DummyDType.kFloat8E4M3),
        torch.zeros((128, 256), dtype=torch.uint8),
        torch.ones((128, 2), dtype=torch.float32),
        s_one,
        s_one,
        torch.zeros((1,), dtype=torch.float32),
        _DummyDelayedRecipe(margin=5),
        act_col=None,
        dfc1_row=None,
        dfc1_col=None,
        dfc1_is_e5m2=False,
        _tex_mod=_DummyTex,
        _device_cc_fn=lambda _d: (12, 0),
        _kernel_fn=_fake_fc2,
    )
    assert ok1 and ok2
    assert mlp_modes == [("fc1", MODE_P8_K256), ("fc2", MODE_F32_CTRL)]
    assert get_compressed_mlp_stats()["sm120_epilogue_fallback_hits"] == 0


@pytest.mark.cpu
@pytest.mark.contract
def test_set_fp8_recipe_margin_hot_swap_cpu():
    import speed.fp8.runtime as fp8_rt

    reset_fp8_runtime_state()
    old_use_te = fp8_rt.USE_TE
    try:
        fp8_rt.USE_TE = True
        recipe = _DummyDelayedRecipe(margin=5, delayed_flag=True, amax_history_len=32)
        configure_fp8_runtime(enabled=True, recipe=recipe, cache_weights=True)
        set_te_first_microbatch(False)
        assert get_fp8_recipe_margin() == 5
        assert get_te_first_microbatch() is False

        prev = set_fp8_recipe_margin(0)
        assert prev == 5
        new_recipe = get_fp8_recipe()
        # In-place mutation preserves TE 2.10 global_amax_buffer / autocast_arguments binding
        assert new_recipe is recipe
        assert new_recipe.margin == 0
        assert new_recipe.amax_history_len == 32
        assert new_recipe.fp8_gemm_wgrad.use_split_accumulator is True
        # Changing margin must invalidate cached FP8 weights
        assert get_te_first_microbatch() is True

        # Fail-closed on invalid margin
        with pytest.raises(ValueError, match="non-negative int"):
            set_fp8_recipe_margin(-1)
        with pytest.raises(ValueError, match="non-negative int"):
            set_fp8_recipe_margin(True)  # type: ignore[arg-type]

        # Non-delayed recipe safely returns -1
        configure_fp8_runtime(enabled=True, recipe=_DummyDelayedRecipe(margin=0, delayed_flag=False))
        assert set_fp8_recipe_margin(5) == -1
    finally:
        reset_fp8_runtime_state()
        fp8_rt.USE_TE = old_use_te


@pytest.mark.cpu
@pytest.mark.contract
def test_dynamic_controller_safe_transition_ordering_and_hysteresis_cpu(monkeypatch):
    """Prove exact L0->L3->settle(2)->L2->L1->L0 ordering and strict margin safety invariant."""
    import speed.fp8.precision_recovery as pr_mod

    event_log: list[tuple[str, dict]] = []
    cur_margin = [5]

    orig_set_prec = pr_mod.set_sm120_fp8_runtime_precision

    def _logged_set_prec(**kwargs):
        event_log.append(("set_precision", dict(kwargs)))
        orig_set_prec(**kwargs)

    def _logged_set_margin(m: int) -> int:
        prev = cur_margin[0]
        event_log.append(("set_margin", {"prev": prev, "new": int(m)}))
        cur_margin[0] = int(m)
        return prev

    monkeypatch.setattr(pr_mod, "set_sm120_fp8_runtime_precision", _logged_set_prec)

    model = _DummyModel(n_layers=8)
    cfg = Fp8PrecisionRecoveryConfig(
        mode="1",
        enabled=True,
        require=False,
        cooldown_steps=3,
        margin_settle_steps=2,
        anneal_frac=0.15,
        grad_spike_ratio=3.0,
        underflow_thresh=0.35,
        check_interval=1,
        skip_nonfinite=True,
        probe_interval=0,
        base_fprop_mode=MODE_P8_K256,
        base_dgrad_mode=MODE_P8_K256,
        base_wgrad_mode=MODE_P8_K256,
        base_margin=5,
        ema_warmup_steps=3,
    )
    ctrl = DynamicFP8PrecisionController(
        model,
        cfg,
        set_margin_fn=_logged_set_margin,
        get_margin_fn=lambda: cur_margin[0],
        invalidate_weight_cache_fn=lambda flag: event_log.append(("invalidate_cache", {"first": flag})),
    )

    # Warm up EMA with 4 healthy steps at L0
    for s in range(1, 5):
        ev = ctrl.on_step_end(step=s, max_steps=100, train_loss=3.0, grad_norm=1.0)
        assert ev["level"] == PrecisionLevel.L0_FAST_P8
        assert cur_margin[0] == 5

    # Severe spike -> immediate promotion to L3 (f32_ctrl + margin=0)
    event_log.clear()
    ev = ctrl.on_step_end(step=5, max_steps=100, train_loss=3.0, grad_norm=8.0)
    assert ev["transitioned"] is True
    assert ev["level"] == PrecisionLevel.L3_FULL_F32_M0
    assert cur_margin[0] == 0

    # STRICT INVARIANT 1: set_precision(all f32_ctrl) MUST precede set_margin(0)
    p_idx = next(i for i, (op, _) in enumerate(event_log) if op == "set_precision")
    m_idx = next(i for i, (op, _) in enumerate(event_log) if op == "set_margin")
    assert p_idx < m_idx, f"Unsafe promote order! log={event_log}"
    assert event_log[p_idx][1]["fprop_mode"] == MODE_F32_CTRL
    assert event_log[p_idx][1]["dgrad_mode"] == MODE_F32_CTRL
    assert event_log[p_idx][1]["wgrad_mode"] == MODE_F32_CTRL
    assert event_log[m_idx][1]["new"] == 0

    # 3 healthy cooldown steps -> enter settling phase (margin 0->5 while LOCKED in f32_ctrl!)
    event_log.clear()
    ctrl.on_step_end(step=6, max_steps=100, train_loss=3.0, grad_norm=1.0)
    ctrl.on_step_end(step=7, max_steps=100, train_loss=3.0, grad_norm=1.0)
    assert cur_margin[0] == 0 and ctrl.is_margin_settling is False

    ev = ctrl.on_step_end(step=8, max_steps=100, train_loss=3.0, grad_norm=1.0)
    assert ev["transitioned"] is True
    assert ev["margin_settling"] is True
    assert ev["settling_remaining"] == 2
    assert cur_margin[0] == 5
    # STRICT INVARIANT 2: during settling, ALL layouts resolve to MODE_F32_CTRL (never FP16-acc!)
    for lay in ("TN", "NN", "NT"):
        eff_m, src = resolve_sm120_fp8_effective_mode(lay, base_mode=MODE_P8_K256)
        assert eff_m == MODE_F32_CTRL and src == "margin_settling"

    # Settling step 1 of 2 -> STILL settling & f32_ctrl!
    ev = ctrl.on_step_end(step=9, max_steps=100, train_loss=3.0, grad_norm=1.0)
    assert ev["margin_settling"] is True and ev["settling_remaining"] == 1
    assert resolve_sm120_fp8_effective_mode("TN", base_mode=MODE_P8_K256)[0] == MODE_F32_CTRL

    # Settling step 2 of 2 -> margin settled! Now cleanly demotes to L2 (TN=p8_k256, NN/NT=f32_ctrl)
    ev = ctrl.on_step_end(step=10, max_steps=100, train_loss=3.0, grad_norm=1.0)
    assert ev["transitioned"] is True
    assert ev["margin_settling"] is False
    assert ev["level"] == PrecisionLevel.L2_BWD_F32
    assert resolve_sm120_fp8_effective_mode("TN", base_mode=MODE_P8_K256)[0] == MODE_P8_K256
    assert resolve_sm120_fp8_effective_mode("NN", base_mode=MODE_P8_K256)[0] == MODE_F32_CTRL
    assert resolve_sm120_fp8_effective_mode("NT", base_mode=MODE_P8_K256)[0] == MODE_F32_CTRL

    # 3 more healthy steps -> L2 -> L1 (TN=p8_k256, NN=p4_k128, NT=f32_ctrl)
    for s in (11, 12, 13):
        ev = ctrl.on_step_end(step=s, max_steps=100, train_loss=3.0, grad_norm=1.0)
    assert ev["level"] == PrecisionLevel.L1_WGRAD_F32
    assert resolve_sm120_fp8_effective_mode("NN", base_mode=MODE_P8_K256)[0] == MODE_P4_K128
    assert resolve_sm120_fp8_effective_mode("NT", base_mode=MODE_P8_K256)[0] == MODE_F32_CTRL

    # 3 more healthy steps -> L1 -> L0 (all p8_k256)
    for s in (14, 15, 16):
        ev = ctrl.on_step_end(step=s, max_steps=100, train_loss=3.0, grad_norm=1.0)
    assert ev["level"] == PrecisionLevel.L0_FAST_P8
    assert resolve_sm120_fp8_effective_mode("NT", base_mode=MODE_P8_K256)[0] == MODE_P8_K256

    # Spike mid-settling MUST abort settling and restore L3 (margin=0)
    ctrl.on_step_end(step=17, max_steps=100, train_loss=3.0, grad_norm=9.0)  # -> L3
    for s in (18, 19, 20):
        ctrl.on_step_end(step=s, max_steps=100, train_loss=3.0, grad_norm=1.0)
    assert ctrl.is_margin_settling is True and cur_margin[0] == 5
    ev = ctrl.on_step_end(step=21, max_steps=100, train_loss=3.0, grad_norm=4.5)  # moderate spike mid-settle
    assert ev["level"] == PrecisionLevel.L3_FULL_F32_M0
    assert ev["margin_settling"] is False
    assert cur_margin[0] == 0

    # WSD annealing lock: step >= 85 of 100 locks L3 permanently (refuses cooldown demotion)
    ev = ctrl.on_step_end(step=85, max_steps=100, train_loss=2.0, grad_norm=0.8)
    assert ev["anneal_locked"] is True and ev["level"] == PrecisionLevel.L3_FULL_F32_M0 and cur_margin[0] == 0
    for s in range(86, 95):
        ev = ctrl.on_step_end(step=s, max_steps=100, train_loss=2.0, grad_norm=0.8)
        assert ev["level"] == PrecisionLevel.L3_FULL_F32_M0
        assert ev["margin_settling"] is False
        assert cur_margin[0] == 0

    stats = get_fp8_precision_recovery_stats()
    assert stats["promotions"] >= 2
    assert stats["margin_settle_cycles"] >= 2
    assert stats["anneal_locked"] is True


@pytest.mark.cpu
@pytest.mark.contract
def test_nonfinite_rescue_underflow_isolation_probe_and_ckpt_roundtrip_cpu():
    cur_margin = [5]
    model = _DummyModel(n_layers=8)
    cfg = Fp8PrecisionRecoveryConfig(
        mode="1",
        enabled=True,
        require=False,
        cooldown_steps=5,
        margin_settle_steps=2,
        anneal_frac=0.15,
        grad_spike_ratio=3.0,
        underflow_thresh=0.35,
        check_interval=1,
        skip_nonfinite=True,
        probe_interval=0,
        base_fprop_mode=MODE_P8_K256,
        base_dgrad_mode=MODE_P8_K256,
        base_wgrad_mode=MODE_P8_K256,
        base_margin=5,
        max_nonfinite_skips=2,
        layer_flag_streak=2,
    )
    ctrl = DynamicFP8PrecisionController(
        model,
        cfg,
        set_margin_fn=lambda m: (cur_margin.__setitem__(0, int(m)) or 5),
        get_margin_fn=lambda: cur_margin[0],
        invalidate_weight_cache_fn=lambda _f: None,
    )

    # 1. Underflow isolation on 1 chronic outlier layer -> global stays L0, layer 0 isolated!
    for s in range(2):
        for i, layer in enumerate(model.layers):
            if i == 0:
                layer.weight.grad = torch.zeros_like(layer.weight)  # 100% underflowed
            else:
                layer.weight.grad = torch.ones_like(layer.weight) * 1e-2
        rep = ctrl.sample_grad_underflow_metrics(step=s, force=True)
        assert rep is not None and rep["modules_scanned"] == 8
        ctrl.on_step_end(step=s + 1, max_steps=100, train_loss=3.0, grad_norm=1.0, underflow_report=rep)

    assert ctrl.level == PrecisionLevel.L0_FAST_P8
    assert ctrl.isolated_module_names == ("layers.0",)
    q0 = id(model.layers[0]._q_bwd)
    q1 = id(model.layers[1]._q_bwd)
    assert resolve_sm120_fp8_effective_mode("NN", base_mode=MODE_P8_K256, quantizer_ids=(q0,)) == (
        MODE_F32_CTRL,
        "layer_isolated",
    )
    assert resolve_sm120_fp8_effective_mode("NN", base_mode=MODE_P8_K256, quantizer_ids=(q1,)) == (
        MODE_P8_K256,
        "base",
    )

    # 2. Systemic underflow across 5/8 layers (> max_isolated_layers=2) -> promotes global L0 -> L1!
    for s in range(2, 4):
        for i, layer in enumerate(model.layers):
            if i < 5:
                layer.weight.grad = torch.zeros_like(layer.weight)
            else:
                layer.weight.grad = torch.ones_like(layer.weight) * 1e-2
        rep = ctrl.sample_grad_underflow_metrics(step=s, force=True)
        ctrl.on_step_end(step=s + 1, max_steps=100, train_loss=3.0, grad_norm=1.0, underflow_report=rep)
    assert ctrl.level == PrecisionLevel.L1_WGRAD_F32

    # 3. Shadow F32 probe: preserves existing .grad bit-for-bit and promotes on low cosine similarity
    saved_ref = torch.randn_like(model.layers[0].weight)
    model.layers[0].weight.grad = saved_ref.clone()

    def _synthetic_fwd_bwd():
        # Divergent grads when active level < L3, clean reference grads when L3 override active
        rt = get_sm120_fp8_runtime_precision()
        for i, layer in enumerate(model.layers):
            if rt["level"] == int(PrecisionLevel.L3_FULL_F32_M0):
                layer.weight.grad = torch.ones_like(layer.weight)
            else:
                # Orthogonally corrupted gradient under FP16acc
                g = torch.ones_like(layer.weight)
                g[:16] = -1.0
                layer.weight.grad = g

    probe = ctrl.run_shadow_f32_probe(_synthetic_fwd_bwd, step=5, min_cos=0.995, auto_promote=True)
    assert probe.global_cos_sim < 0.1
    assert probe.triggered_action is not None
    assert ctrl.level == PrecisionLevel.L2_BWD_F32
    assert torch.equal(model.layers[0].weight.grad, saved_ref)

    # 4. Non-finite rescue up to max_nonfinite_skips=2, then fail-closed False
    assert ctrl.handle_nonfinite_step(step=6, train_loss=float("nan"), grad_norm=float("inf")) is True
    assert ctrl.level == PrecisionLevel.L3_FULL_F32_M0 and cur_margin[0] == 0
    # Second consecutive non-finite when already at L3/margin=0 still refuses (fail-closed!)
    assert ctrl.handle_nonfinite_step(step=6, train_loss=float("nan"), grad_norm=float("nan")) is False

    # 5. Checkpoint state_dict / load_state_dict round-trip
    sd = ctrl.state_dict()
    cur_margin2 = [5]
    ctrl2 = DynamicFP8PrecisionController(
        model,
        cfg,
        set_margin_fn=lambda m: (cur_margin2.__setitem__(0, int(m)) or 5),
        get_margin_fn=lambda: cur_margin2[0],
        invalidate_weight_cache_fn=lambda _f: None,
    )
    ctrl2.load_state_dict(sd)
    assert ctrl2.level == PrecisionLevel.L3_FULL_F32_M0
    assert cur_margin2[0] == 0
    assert ctrl2.isolated_module_names == ("layers.0",)

    # 6. Short benchmark (max_steps=10 < anneal_min_steps=20) must NOT auto-lock anneal
    ctrl3 = DynamicFP8PrecisionController(
        model,
        cfg,
        set_margin_fn=lambda m: 5,
        get_margin_fn=lambda: 5,
        invalidate_weight_cache_fn=lambda _f: None,
    )
    ev_short = ctrl3.on_step_end(step=9, max_steps=10, train_loss=3.0, grad_norm=1.0)
    assert ev_short["anneal_locked"] is False and ev_short["level"] == PrecisionLevel.L0_FAST_P8


@pytest.mark.gpu
def test_rtx5090_te_hot_margin_and_l0_l3_l0_lifecycle_gpu(monkeypatch):
    """Verify real RTX 5090 TE 2.10 DelayedScaling hot margin 5->0->settle->5 and SM120 GEMM modes."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (12, 0):
        pytest.skip("Requires SM120 (RTX 5090) CUDA GPU")
    if not USE_TE:
        pytest.skip("Requires NVIDIA Transformer Engine")

    from speed.fp8.modules import FusedRMSNormSiLUMLP, TEManagedLinear

    monkeypatch.setenv("SM120_FP8_GEMM", "all")
    monkeypatch.setenv("SM120_FP8_GEMM_MODE", "p8_k256")
    monkeypatch.setenv("SM120_FP8_FPROP_MODE", "auto")
    monkeypatch.setenv("SM120_FP8_DGRAD_MODE", "auto")
    monkeypatch.setenv("SM120_FP8_WGRAD_MODE", "auto")
    monkeypatch.setenv("SM120_FP8_GEMM_TILE", "auto")
    monkeypatch.setenv("SM120_REQUIRE_FP8_GEMM", "1")
    monkeypatch.setenv("SM120_FP8_MLP_EPILOGUE", "1")
    monkeypatch.setenv("SM120_REQUIRE_FP8_MLP_EPILOGUE", "1")
    monkeypatch.setenv("FP8_MLP_COMPRESS_ACT", "1")
    monkeypatch.setenv("FP8_TE_LINEAR_INPLACE_WGRAD", "1")
    monkeypatch.setenv("TE_FP8_FORMAT", "e4m3")
    monkeypatch.setenv("TE_FP8_MARGIN", "5")

    torch.manual_seed(42)
    recipe, _ = build_te_fp8_recipe(
        types.SimpleNamespace(
            fp8_recipe="delayed",
            fp8_format="e4m3",
            fp8_margin=5,
            fp8_amax_history_len=8,
            fp8_amax_compute_algo="most_recent",
        )
    )
    configure_fp8_runtime(enabled=True, recipe=recipe, cache_weights=True)
    try:
        lin = TEManagedLinear(512, 512, bias=False, params_dtype=torch.bfloat16).cuda()
        mlp = FusedRMSNormSiLUMLP(512, 1024, bias=False).to(device="cuda", dtype=torch.bfloat16)
        net = nn.Sequential(lin, mlp)
        opt = torch.optim.SGD(net.parameters(), lr=1e-3)

        cfg = Fp8PrecisionRecoveryConfig(
            mode="1",
            enabled=True,
            require=True,
            cooldown_steps=2,
            margin_settle_steps=2,
            anneal_frac=0.0,
            grad_spike_ratio=3.0,
            underflow_thresh=0.35,
            check_interval=1,
            skip_nonfinite=True,
            probe_interval=0,
            base_fprop_mode=MODE_P8_K256,
            base_dgrad_mode=MODE_P8_K256,
            base_wgrad_mode=MODE_P8_K256,
            base_margin=5,
            ema_warmup_steps=2,
        )
        ctrl = DynamicFP8PrecisionController(net, cfg)
        x = torch.randn(256, 512, device="cuda", dtype=torch.bfloat16)

        def _run_step() -> float:
            opt.zero_grad(set_to_none=True)
            set_te_first_microbatch(True)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                with te_fp8_autocast_context():
                    y = net(x)
                    loss = (y.float() ** 2).mean()
            loss.backward()
            torch.cuda.synchronize()
            opt.step()
            return float(loss.item())

        # Phase 1: L0 (p8_k256, margin=5)
        reset_sm120_fp8_gemm_stats()
        for s in (1, 2, 3):
            lv = _run_step()
            assert torch.isfinite(torch.tensor(lv))
            ctrl.on_step_end(step=s, max_steps=50, train_loss=lv, grad_norm=1.0)
        st_l0 = get_sm120_fp8_gemm_stats(reset=True)
        assert st_l0["fallback_hits"] == 0
        assert st_l0["mode_hits"].get("p8_k256", 0) > 0
        inp_q_l0 = lin._get_quantizers(False, False, True)[0]
        scale_m5 = float(inp_q_l0.scale.item())
        assert scale_m5 > 0.0

        # Phase 2: Spike -> L3 (f32_ctrl, margin=0); verify TE 2.10 scales actually expand ~32x!
        ctrl.on_step_end(step=4, max_steps=50, train_loss=1.0, grad_norm=10.0)
        assert ctrl.level == PrecisionLevel.L3_FULL_F32_M0
        assert get_fp8_recipe_margin() == 0
        for s in (5, 6):
            lv = _run_step()
            assert torch.isfinite(torch.tensor(lv))
            ctrl.on_step_end(step=s, max_steps=50, train_loss=lv, grad_norm=1.0)
        st_l3 = get_sm120_fp8_gemm_stats(reset=True)
        assert st_l3["fallback_hits"] == 0, f"Unexpected fallback in L3/margin=0: {st_l3}"
        assert st_l3["mode_hits"].get("f32_ctrl", 0) > 0
        assert st_l3["mode_hits"].get("p8_k256", 0) == 0
        scale_m0 = float(lin._get_quantizers(False, False, True)[0].scale.item())
        ratio_up = scale_m0 / scale_m5
        print(f"[GPU_HOT_MARGIN_UP] scale_m5={scale_m5:.6f} scale_m0={scale_m0:.6f} ratio_up={ratio_up:.3f}x st_l3={st_l3['mode_hits']}")
        assert 16.0 <= ratio_up <= 64.0, (
            f"TE 2.10 DelayedScaling did not apply hot margin 5->0! "
            f"scale_m5={scale_m5:.4f}, scale_m0={scale_m0:.4f}, ratio={ratio_up:.2f}x"
        )

        # Phase 3: Margin settling (margin 0->5 while locked to f32_ctrl for 2 full steps!)
        assert ctrl.is_margin_settling is True
        assert get_fp8_recipe_margin() == 5
        for s in (7, 8):
            lv = _run_step()
            assert torch.isfinite(torch.tensor(lv))
            ctrl.on_step_end(step=s, max_steps=50, train_loss=lv, grad_norm=1.0)
        st_settle = get_sm120_fp8_gemm_stats(reset=True)
        assert st_settle["fallback_hits"] == 0
        assert st_settle["mode_hits"].get("p8_k256", 0) == 0
        assert st_settle["mode_hits"].get("f32_ctrl", 0) > 0
        scale_m5_after = float(lin._get_quantizers(False, False, True)[0].scale.item())
        ratio_down = scale_m0 / scale_m5_after
        print(f"[GPU_HOT_MARGIN_DOWN] scale_m0={scale_m0:.6f} scale_m5_after={scale_m5_after:.6f} ratio_down={ratio_down:.3f}x st_settle={st_settle['mode_hits']}")
        assert 16.0 <= ratio_down <= 64.0, (
            f"TE 2.10 DelayedScaling did not shrink scale back on margin 0->5! "
            f"scale_m0={scale_m0:.4f}, scale_m5_after={scale_m5_after:.4f}, ratio={ratio_down:.2f}x"
        )

        # Phase 4: Settling complete -> L2 (TN=p8_k256, NN/NT=f32_ctrl), finite and zero fallback
        assert ctrl.level == PrecisionLevel.L2_BWD_F32
        assert ctrl.is_margin_settling is False
        lv = _run_step()
        assert torch.isfinite(torch.tensor(lv))
        st_l2 = get_sm120_fp8_gemm_stats(reset=True)
        assert st_l2["fallback_hits"] == 0
        assert st_l2["mode_hits"].get("p8_k256", 0) > 0
        assert st_l2["mode_hits"].get("f32_ctrl", 0) > 0
    finally:
        reset_sm120_fp8_runtime_precision()
        reset_fp8_runtime_state()


@pytest.mark.gpu
def test_rtx5090_gradient_underflow_recovery_vs_fp32_golden_gpu(monkeypatch):
    """Prove L3 (f32_ctrl + margin=0) recovers heavy-tailed small gradients that underflow at L0 (p8_k256 + margin=5)."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (12, 0):
        pytest.skip("Requires SM120 (RTX 5090) CUDA GPU")
    if not USE_TE:
        pytest.skip("Requires NVIDIA Transformer Engine")

    from speed.fp8.modules import TEManagedLinear

    monkeypatch.setenv("SM120_FP8_GEMM", "all")
    monkeypatch.setenv("SM120_FP8_GEMM_MODE", "p8_k256")
    monkeypatch.setenv("SM120_FP8_FPROP_MODE", "auto")
    monkeypatch.setenv("SM120_FP8_DGRAD_MODE", "auto")
    monkeypatch.setenv("SM120_FP8_WGRAD_MODE", "auto")
    monkeypatch.setenv("SM120_REQUIRE_FP8_GEMM", "1")
    monkeypatch.setenv("FP8_TE_LINEAR_INPLACE_WGRAD", "1")
    monkeypatch.setenv("TE_FP8_FORMAT", "e4m3")
    monkeypatch.setenv("TE_FP8_MARGIN", "5")

    torch.manual_seed(123)
    M, K, N = 2048, 512, 512
    x_f32 = torch.randn(M, K, device="cuda", dtype=torch.float32)
    w_f32 = torch.randn(N, K, device="cuda", dtype=torch.float32) * 0.05
    # Heavy-tailed backward gradient: 1 outlier token at 12000.0 while 2047 tokens carry signal ~1.0!
    # Under margin=5 (cap=14.0), 1.0 maps to 14/12000 = 0.00117 < E4M3 subnormal floor (0.00195) -> flushes to 0!
    # Under margin=0 (cap=448.0), 1.0 maps to 448/12000 = 0.0373 (clean E4M3 normal, 2.4x above normal floor 0.0156)!
    dy_f32 = torch.randn(M, N, device="cuda", dtype=torch.float32) * 1.0
    dy_f32[0, 0] = 12000.0

    # FP32 golden wgrad = dy.T @ x
    dw_golden = (dy_f32.double().T @ x_f32.double())

    # Test real hot-transition L0 (p8_k256, margin=5) -> L3 (f32_ctrl, margin=0) on the SAME layer!
    recipe, _ = build_te_fp8_recipe(
        types.SimpleNamespace(
            fp8_recipe="delayed",
            fp8_format="e4m3",
            fp8_margin=5,
            fp8_amax_history_len=4,
            fp8_amax_compute_algo="most_recent",
        )
    )
    configure_fp8_runtime(enabled=True, recipe=recipe, cache_weights=False)
    lin = TEManagedLinear(K, N, bias=False, params_dtype=torch.bfloat16).cuda()
    with torch.no_grad():
        lin.weight.copy_(w_f32.to(torch.bfloat16))
    x_bf16 = x_f32.to(torch.bfloat16)
    dy_bf16 = dy_f32.to(torch.bfloat16)

    def _run_two_passes() -> torch.Tensor:
        # 2 passes so DelayedScaling updates scale on pass 1 and quantizes with updated scale on pass 2
        for _ in range(2):
            lin.weight.grad = None
            set_te_first_microbatch(True)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                with te_fp8_autocast_context():
                    y = lin(x_bf16)
            y.backward(dy_bf16)
        torch.cuda.synchronize()
        assert lin.weight.grad is not None
        return lin.weight.grad.detach().double()

    try:
        # 1. Measure L0 (p8_k256 + margin=5)
        set_sm120_fp8_runtime_precision(
            active=True,
            level=0,
            fprop_mode=MODE_P8_K256,
            dgrad_mode=MODE_P8_K256,
            wgrad_mode=MODE_P8_K256,
            margin_settling=False,
        )
        dw_l0 = _run_two_passes()

        # 2. Hot-promote the exact same layer to L3 (f32_ctrl FIRST, then margin=0)
        set_sm120_fp8_runtime_precision(
            active=True,
            level=3,
            fprop_mode=MODE_F32_CTRL,
            dgrad_mode=MODE_F32_CTRL,
            wgrad_mode=MODE_F32_CTRL,
            margin_settling=False,
        )
        set_fp8_recipe_margin(0)
        dw_l3 = _run_two_passes()

        # Measure signal preservation across rows 1..N-1 (where dy has magnitude ~1.0, 1500x below peak!)
        ref_sig = dw_golden[1:].reshape(-1)
        l0_sig = dw_l0[1:].reshape(-1)
        l3_sig = dw_l3[1:].reshape(-1)

        cos_l0 = float(torch.dot(l0_sig, ref_sig) / (l0_sig.norm() * ref_sig.norm() + 1e-12))
        cos_l3 = float(torch.dot(l3_sig, ref_sig) / (l3_sig.norm() * ref_sig.norm() + 1e-12))
        rel_l0 = float((l0_sig - ref_sig).norm() / (ref_sig.norm() + 1e-12))
        rel_l3 = float((l3_sig - ref_sig).norm() / (ref_sig.norm() + 1e-12))
        print(
            f"[GPU_UNDERFLOW_RECOVERY] cos_l0={cos_l0:.6f} cos_l3={cos_l3:.6f} "
            f"rel_l0={rel_l0:.6f} rel_l3={rel_l3:.6f}"
        )

        assert cos_l3 > 0.995, f"L3 failed to recover small-gradient signal: cos_l3={cos_l3:.5f}"
        assert cos_l3 > cos_l0 + 0.01, (
            f"Expected L3 to significantly beat L0 under heavy-tailed underflow: "
            f"cos_l0={cos_l0:.5f}, cos_l3={cos_l3:.5f}, rel_l0={rel_l0:.4f}, rel_l3={rel_l3:.4f}"
        )
        assert rel_l3 < rel_l0 * 0.5, (
            f"Expected L3 relative L2 error < 0.5x L0: rel_l0={rel_l0:.4f}, rel_l3={rel_l3:.4f}"
        )
    finally:
        reset_sm120_fp8_runtime_precision()
        reset_fp8_runtime_state()


@pytest.mark.cpu
def test_ddp_underflow_allreduce_and_stage_resume_anneal_unlock(monkeypatch) -> None:
    """Verify DDP MAX-allreduce lockstep on underflow metrics and safe anneal unlock on stage extension."""
    monkeypatch.setenv("SM120_FP8_GEMM", "all")
    monkeypatch.setenv("SM120_FP8_GEMM_MODE", "p8_k256")
    monkeypatch.setenv("SM120_FP8_PRECISION_RECOVERY", "1")
    monkeypatch.setenv("SM120_FP8_RECOVERY_CHECK_INTERVAL", "1")
    monkeypatch.setenv("SM120_FP8_RECOVERY_ANNEAL_FRAC", "0.15")
    monkeypatch.setenv("SM120_FP8_RECOVERY_MARGIN_SETTLE_STEPS", "2")

    margin_box = [5]

    def _set_m(m: int) -> int:
        prev = margin_box[0]
        margin_box[0] = int(m)
        return prev

    def _get_m() -> int:
        return margin_box[0]

    mod = nn.Linear(8, 8, bias=False)
    mod._is_fp8_precision_tracked = True
    mod.weight.grad = torch.ones_like(mod.weight)
    mod._fp8_bwd_amax_history = torch.tensor([[1.0], [10.0]], dtype=torch.float32)

    ctrl = DynamicFP8PrecisionController(
        mod,
        set_margin_fn=_set_m,
        get_margin_fn=_get_m,
        invalidate_weight_cache_fn=lambda _: None,
    )
    try:
        # 1. Mock distributed initialized -> sample_grad_underflow_metrics must MAX-allreduce packed tensor
        calls = []

        def _fake_all_reduce(t: torch.Tensor, op=None):
            calls.append((tuple(t.shape), op))
            t.mul_(2.0)

        monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
        monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
        monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 4)
        monkeypatch.setattr(torch.distributed, "all_reduce", _fake_all_reduce)

        rep = ctrl.sample_grad_underflow_metrics(step=0, force=True)
        assert rep is not None
        assert len(calls) == 1 and calls[0][1] == torch.distributed.ReduceOp.MAX
        assert abs(rep["max_amax_spike_ratio"] - 20.0) < 1e-4

        # 2. Enter anneal lock at end of stage 1 (step=260/300 -> L3 + margin=0)
        ev_lock = ctrl.sync_for_step(step=260, max_steps=300)
        assert ev_lock["transitioned"] is True
        assert ctrl.anneal_locked is True
        assert ctrl.level == PrecisionLevel.L3_FULL_F32_M0
        assert margin_box[0] == 0

        # 3. Resume into extended next stage (step=300/420 -> unlocks safely with margin settling!)
        saved = ctrl.state_dict()
        ctrl2 = DynamicFP8PrecisionController(
            mod,
            set_margin_fn=_set_m,
            get_margin_fn=_get_m,
            invalidate_weight_cache_fn=lambda _: None,
        )
        ctrl2.load_state_dict(saved)
        ev_unlock = ctrl2.sync_for_step(step=300, max_steps=420)
        assert ev_unlock["transitioned"] is True
        assert ctrl2.anneal_locked is False
        assert ctrl2.level == PrecisionLevel.L0_FAST_P8
        assert margin_box[0] == 5
        assert ctrl2.is_margin_settling is True
    finally:
        reset_sm120_fp8_runtime_precision()
        reset_fp8_precision_recovery_stats()


@pytest.mark.cpu
@pytest.mark.contract
def test_te_rolled_zero_row0_amax_history_no_false_spike_and_real_spike_caught_cpu(monkeypatch):
    """TE DelayedScaling rolls amax_history[0] to 0.0 on fp8_autocast exit; must not report 1e12 spike."""
    monkeypatch.setenv("SM120_FP8_GEMM", "all")
    monkeypatch.setenv("SM120_FP8_GEMM_MODE", "p8_k256")
    monkeypatch.setenv("SM120_FP8_PRECISION_RECOVERY", "1")
    monkeypatch.setenv("SM120_FP8_RECOVERY_UNDERFLOW_THRESH", "0.35")
    monkeypatch.setenv("SM120_FP8_RECOVERY_CHECK_INTERVAL", "1")
    monkeypatch.setenv("SM120_FP8_RECOVERY_ANNEAL_FRAC", "0.0")

    margin_box = [5]

    def _set_m(m: int) -> int:
        prev = margin_box[0]
        margin_box[0] = int(m)
        return prev

    model = _DummyModel(n_layers=8)
    for mod in model.layers:
        # Healthy grads with 25% near-zero (< 0.35 thresh, but > 0.45*0.35 = 0.1575!).
        # Under the old row-0 bug (ar=1e12), EVERY layer tripped the 0.1575 threshold -> false L3!
        g = torch.ones_like(mod.weight)
        g[:8, :] = 0.0  # exactly 8/32 = 25% zeros
        mod.weight.grad = g
        # Real TE 2.10 post-exit layout: row 0 rolled to 0.0, rows 1..15 hold healthy history (~1.0..1.2)
        ah = torch.zeros((16, 1), dtype=torch.float32)
        ah[1:, 0] = 1.0
        ah[3, 0] = 1.2
        mod._fp8_bwd_amax_history = ah

    ctrl = DynamicFP8PrecisionController(
        model,
        set_margin_fn=_set_m,
        get_margin_fn=lambda: margin_box[0],
        invalidate_weight_cache_fn=lambda _: None,
    )
    # 1. Healthy TE rolled history -> true ratio 1.2 (NOT 1e12), no false promotion!
    rep = ctrl.sample_grad_underflow_metrics(step=0, force=True)
    assert rep is not None
    assert rep["max_amax_spike_ratio"] == pytest.approx(1.2, rel=1e-4)
    for s in range(1, 5):
        r = ctrl.sample_grad_underflow_metrics(step=s, force=True)
        ev = ctrl.on_step_end(step=s, max_steps=100, train_loss=3.0, grad_norm=1.0, underflow_report=r)
        assert ev["level"] == PrecisionLevel.L0_FAST_P8

    # 2. Single populated row (step 1 warmup) -> ratio == 1.0 (no false spike)
    for mod in model.layers:
        ah1 = torch.zeros((16, 1), dtype=torch.float32)
        ah1[1, 0] = 0.5
        mod._fp8_bwd_amax_history = ah1
    rep_single = ctrl.sample_grad_underflow_metrics(step=5, force=True)
    assert rep_single is not None
    assert rep_single["max_amax_spike_ratio"] == pytest.approx(1.0, rel=1e-4)

    # 3. Genuine 100x spike in populated history (row 0 still 0.0!) -> MUST still trigger!
    for mod in model.layers:
        ah_spike = torch.zeros((16, 1), dtype=torch.float32)
        ah_spike[1:, 0] = 0.1
        ah_spike[4, 0] = 10.0
        mod._fp8_bwd_amax_history = ah_spike
    rep_spike = ctrl.sample_grad_underflow_metrics(step=6, force=True)
    assert rep_spike is not None
    assert rep_spike["max_amax_spike_ratio"] == pytest.approx(100.0, rel=1e-4)
    ctrl.on_step_end(step=6, max_steps=100, train_loss=3.0, grad_norm=1.0, underflow_report=rep_spike)
    ev2 = ctrl.on_step_end(step=7, max_steps=100, train_loss=3.0, grad_norm=1.0, underflow_report=rep_spike)
    assert ev2["level"] > PrecisionLevel.L0_FAST_P8


@pytest.mark.cpu
@pytest.mark.contract
def test_repeated_underflow_bounce_exponential_backoff_and_state_dict_cpu(monkeypatch):
    """Rapid L3 -> L2 -> systemic_underflow -> L3 bounce must back off cooldown exponentially."""
    monkeypatch.setenv("SM120_FP8_GEMM", "all")
    monkeypatch.setenv("SM120_FP8_GEMM_MODE", "p8_k256")
    monkeypatch.setenv("SM120_FP8_PRECISION_RECOVERY", "1")
    monkeypatch.setenv("SM120_FP8_RECOVERY_COOLDOWN_STEPS", "4")
    monkeypatch.setenv("SM120_FP8_RECOVERY_MARGIN_SETTLE_STEPS", "1")
    monkeypatch.setenv("SM120_FP8_RECOVERY_CHECK_INTERVAL", "2")
    monkeypatch.setenv("SM120_FP8_RECOVERY_ANNEAL_FRAC", "0.0")

    margin_box = [5]

    def _set_m(m: int) -> int:
        prev = margin_box[0]
        margin_box[0] = int(m)
        return prev

    model = _DummyModel(n_layers=8)
    ctrl = DynamicFP8PrecisionController(
        model,
        set_margin_fn=_set_m,
        get_margin_fn=lambda: margin_box[0],
        invalidate_weight_cache_fn=lambda _: None,
    )
    # Force into L3
    ctrl._promote(PrecisionLevel.L3_FULL_F32_M0, step=1, reason="init_l3")
    assert ctrl._effective_cooldown_steps() == 4

    # Run 4 healthy steps -> begin settling; 1 more step -> demoted to L2
    step = 2
    for _ in range(5):
        ctrl.on_step_end(step=step, max_steps=500, train_loss=3.0, grad_norm=1.0)
        step += 1
    assert ctrl.level == PrecisionLevel.L2_BWD_F32

    # Immediate systemic_underflow bounce back to L3 -> cooldown doubles 4 -> 8!
    bad_uf = {
        "step": step,
        "modules_scanned": 8,
        "max_near_zero_frac": 0.6,
        "max_amax_spike_ratio": 1.0,
        "per_module": {f"layers.{i}": {"near_zero_frac": 0.6, "amax_spike_ratio": 1.0} for i in range(8)},
    }
    ctrl.on_step_end(step=step, max_steps=500, train_loss=3.0, grad_norm=1.0, underflow_report=bad_uf)
    step += 1
    ev = ctrl.on_step_end(step=step, max_steps=500, train_loss=3.0, grad_norm=1.0, underflow_report=bad_uf)
    step += 1
    assert ev["level"] == PrecisionLevel.L3_FULL_F32_M0
    assert ctrl._effective_cooldown_steps() == 8

    # Checkpoint round-trip preserves backoff multiplier
    sd = ctrl.state_dict()
    assert sd["demote_backoff_mult"] == 2
    ctrl2 = DynamicFP8PrecisionController(
        model,
        set_margin_fn=_set_m,
        get_margin_fn=lambda: margin_box[0],
        invalidate_weight_cache_fn=lambda _: None,
    )
    ctrl2.load_state_dict(sd)
    assert ctrl2._effective_cooldown_steps() == 8

    # After 4 healthy steps (< 8), must NOT start settling yet; after 8 healthy steps, settles & demotes!
    for _ in range(4):
        ctrl2.on_step_end(step=step, max_steps=500, train_loss=3.0, grad_norm=1.0)
        step += 1
    assert ctrl2.is_margin_settling is False
    for _ in range(5):  # 4 more to hit 8 + 1 settle step
        ctrl2.on_step_end(step=step, max_steps=500, train_loss=3.0, grad_norm=1.0)
        step += 1
    assert ctrl2.level == PrecisionLevel.L2_BWD_F32

    # Survive full 8 healthy steps at L2 -> backoff resets back to 1x (cooldown=4)!
    for _ in range(8):
        ctrl2.on_step_end(step=step, max_steps=500, train_loss=3.0, grad_norm=1.0)
        step += 1
    assert ctrl2._effective_cooldown_steps() == 4
