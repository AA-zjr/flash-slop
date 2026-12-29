"""Unit tests for GPTConfig defaults, Block state_dict invariance, and NativeRMSNorm isolation."""
from __future__ import annotations

import os
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from speed.gdn2.native import GDN2Attention
from speed.gdn2.triton.frontend_fusion import export_unfused_frontend, fuse_gdn2_frontend
from speed.mla import NativeMLASelfAttention, install_mla_optimizations
from speed.model.block import Block
from speed.model.config import GPTConfig
from speed.rmsnorm import NativeRMSNorm, RMSNorm, install_rmsnorm_optimizations
from tests.helpers import assert_grad_parity


def _small_block_cfg() -> SimpleNamespace:
    return SimpleNamespace(
        n_embd=64,
        n_head=4,
        n_layer=2,
        kimi_linear_enabled=True,
        kda_to_mla_ratio=3,
        kda_mixer="gdn2",
        gdn2_head_dim=16,
        gdn2_expand_v=1.0,
        gdn2_num_v_heads=4,
        gdn2_bw_rank=0,
        gdn2_short_conv_kernel_size=4,
        gdn2_use_short_conv=True,
        gdn2_allow_neg_eigval=False,
        gdn2_safe_gate=True,
        gdn2_gate_lower_bound=-5.0,
        fuse_rmsnorm=True,
        fp8_enabled=False,
        sm120_fp4_enabled=False,
        loop_steps=1,
        activation_checkpoint_mode="off",
        kda_block_checkpoint=False,
    )


@pytest.mark.cpu
def test_gpt_config_default_values() -> None:
    cfg = GPTConfig()
    assert cfg.gdn2_head_dim == 64
    assert cfg.gdn2_expand_v == 2.0
    assert cfg.gdn2_bw_rank == 128


@pytest.mark.cpu
def test_block_rmsnorm_upgrade_preserves_state_dict_and_native_isolation() -> None:
    cfg = _small_block_cfg()
    blk = Block(cfg, layer_idx=0)
    assert type(blk.ln_2) is NativeRMSNorm
    assert not hasattr(blk.ln_2, "forward_add")

    sd_before = {k: v.detach().clone() for k, v in blk.state_dict().items()}
    upgraded = install_rmsnorm_optimizations(blk, fuse_rmsnorm=True)
    assert upgraded == 2
    assert isinstance(blk.ln_2, RMSNorm)
    assert hasattr(blk.ln_2, "forward_add")

    sd_after = {k: v for k, v in blk.state_dict().items() if not k.endswith("._extra_state")}
    assert list(sd_before.keys()) == list(sd_after.keys())
    for key, ref_val in sd_before.items():
        assert torch.equal(ref_val, sd_after[key]), f"Weight drift on {key}"


@pytest.mark.cpu
@pytest.mark.parametrize(
    ("k_dim", "expand_v", "bw_rank", "split_te"),
    [
        (32, 2.0, 0, False),
        (32, 2.0, 16, False),
        (32, 2.0, 16, True),
    ],
)
def test_gdn2_frontend_export_roundtrip_and_cpu_parity(
    k_dim: int, expand_v: float, bw_rank: int, split_te: bool
) -> None:
    cfg = GPTConfig()
    for attr, val in (
        ("n_layer", 4),
        ("n_embd", 64),
        ("n_head", 2),
        ("block_size", 32),
        ("kimi_linear_enabled", True),
        ("kda_to_mla_ratio", 3),
        ("kda_mixer", "gdn2"),
        ("gdn2_head_dim", k_dim),
        ("gdn2_expand_v", expand_v),
        ("gdn2_num_v_heads", 2),
        ("gdn2_bw_rank", bw_rank),
        ("gdn2_short_conv_kernel_size", 4),
        ("gdn2_use_short_conv", True),
        ("gdn2_fused", True),
        ("gdn2_fuse_in_norm", False),
        ("fp8_enabled", False),
        ("sm120_fp4_enabled", False),
    ):
        setattr(cfg, attr, val)

    torch.manual_seed(2027 + k_dim + bw_rank + int(split_te))
    ref = GDN2Attention(cfg, layer_idx=0)
    tst = GDN2Attention(cfg, layer_idx=0)
    tst.load_state_dict(ref.state_dict())
    fuse_gdn2_frontend(tst, split_decay=True, split_bw=(not split_te), split_te_outputs=split_te)

    exported = export_unfused_frontend(tst)
    ref_sd = ref.state_dict()
    for name, tensor in exported.items():
        assert torch.equal(tensor, ref_sd[name]), f"Export mismatch on {name}"

    x_r = torch.randn((2, 16, 64), dtype=torch.float32, requires_grad=True)
    x_t = x_r.detach().clone().requires_grad_(True)
    y_r = ref(x_r)
    y_t = tst(x_t)
    torch.testing.assert_close(y_t, y_r, rtol=1e-4, atol=1e-4)

    dy = torch.randn_like(y_r)
    y_r.backward(dy)
    y_t.backward(dy)
    torch.testing.assert_close(x_t.grad, x_r.grad, rtol=1e-4, atol=1e-4)


@pytest.mark.cpu
def test_mla_optimization_preserves_state_dict_keys() -> None:
    cfg = GPTConfig()
    for attr, val in (
        ("n_layer", 4),
        ("n_embd", 128),
        ("n_head", 2),
        ("block_size", 128),
        ("mla_kv_rank", 64),
        ("mla_q_rank", 64),
        ("mla_qk_nope_head_dim", 48),
        ("mla_qk_rope_head_dim", 16),
        ("mla_v_head_dim", 64),
        ("mla_use_nope", True),
        ("landmark_enabled", True),
        ("landmark_backend", "triton"),
        ("landmark_block_size", 64),
        ("gated_attention_enabled", True),
        ("gated_attention_granularity", "elementwise"),
        ("gated_attention_head_specific", True),
        ("gated_attention_activation", "sigmoid"),
        ("fuse_rmsnorm", False),
        ("bias", False),
        ("hisa_enabled", False),
    ):
        setattr(cfg, attr, val)

    mla = NativeMLASelfAttention(cfg, layer_idx=0)
    keys_before = list(mla.state_dict().keys())
    info = install_mla_optimizations(mla, cfg)
    assert info["fused_pipeline"] is True
    keys_after = [k for k in mla.state_dict().keys() if not k.endswith("._extra_state")]
    assert keys_after == keys_before


@pytest.mark.cpu
@pytest.mark.unit
@pytest.mark.parametrize("fp8_env", ["0", "1"])
def test_gpt_config_loss_backend_default_bf16_and_fp8(fp8_env: str) -> None:
    """P0-1 L0 contract: GPTConfig defaults loss_backend == 'fused_chunked' for both BF16 & FP8."""
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("LOSS_BACKEND", "FP8_ENABLED", "SM120_FP4_ENABLED")
    }
    env["FP8_ENABLED"] = fp8_env
    env["SM120_FP4_ENABLED"] = "0"
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "from speed.model.config import GPTConfig; "
                "c = GPTConfig(); "
                "print(f'RESULT:{int(c.fp8_enabled)}:{c.loss_backend}')"
            ),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    result_lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT:")]
    assert result_lines, f"Missing RESULT line; stdout={proc.stdout!r}, stderr={proc.stderr!r}"
    _, got_fp8, got_backend = result_lines[-1].split(":", 2)
    assert got_fp8 == fp8_env
    assert got_backend == "fused_chunked", (
        f"Expected GPTConfig.loss_backend == 'fused_chunked' for FP8_ENABLED={fp8_env}, got {got_backend!r}"
    )


@pytest.mark.cpu
@pytest.mark.unit
def test_assert_grad_parity_ulp_calibration_and_mutation_kill() -> None:
    """Verify assert_grad_parity handles 1-2 BF16 ULP summed-grad noise while killing real bugs."""
    torch.manual_seed(77)
    # Large unnormalized summed gradient (ref_max ~ 20.0 -> 1 BF16 ULP = 0.125)
    ref = (torch.randn(256, 256, dtype=torch.float32) * 5.0).to(torch.bfloat16)
    ref[0, 0] = 20.0

    # 1. Legitimate 1-2 BF16 ULP perturbation on a few entries with cos_sim >= 0.99997 MUST PASS
    ok_actual = ref.clone()
    ok_actual[0, 0] = ref[0, 0] + 0.25  # 2 BF16 ULPs at scale 20.0
    ok_actual[1, 1] = ref[1, 1] + 0.125  # 1 BF16 ULP
    metrics = assert_grad_parity(
        ok_actual, ref, atol=6e-2, rtol=6e-2, min_cos=0.998, max_rel_l2=3e-2, ulp_mult=4.0, dtype="bf16", name="ok"
    )
    assert metrics["cos_sim"] >= 0.99997 and metrics["rel_l2"] < 0.01

    # 2. Mutation A: 1.05x uniform scaling bug (cos_sim == 1.0, caught by rel_l2!)
    with pytest.raises(AssertionError, match="rel_l2"):
        assert_grad_parity(
            (ref.float() * 1.05).to(torch.bfloat16),
            ref,
            atol=6e-2,
            rtol=6e-2,
            min_cos=0.998,
            max_rel_l2=3e-2,
            ulp_mult=4.0,
            dtype="bf16",
            name="mut_scale",
        )

    # 3. Mutation B: zeroing 10% of rows (caught by cos_sim & rel_l2!)
    bad_rows = ref.clone()
    bad_rows[:26] = 0.0
    with pytest.raises(AssertionError):
        assert_grad_parity(
            bad_rows, ref, atol=6e-2, rtol=6e-2, min_cos=0.998, max_rel_l2=3e-2, ulp_mult=4.0, dtype="bf16", name="mut_rows"
        )

    # 4. Mutation C: single large outlier spike (> 4 BF16 ULPs, caught by ref-anchored elementwise check!)
    bad_spike = ref.clone()
    bad_spike[5, 5] = ref[5, 5] + 4.0
    with pytest.raises(AssertionError, match="elementwise"):
        assert_grad_parity(
            bad_spike, ref, atol=6e-2, rtol=6e-2, min_cos=0.998, max_rel_l2=3e-2, ulp_mult=4.0, dtype="bf16", name="mut_spike"
        )

    # 5. Mutation D: NaN injection
    bad_nan = ref.float().clone()
    bad_nan[0, 1] = float("nan")
    with pytest.raises(AssertionError, match="NaN"):
        assert_grad_parity(bad_nan, ref, dtype="bf16", name="mut_nan")


@pytest.mark.cpu
@pytest.mark.contract
def test_pinned_triton_version_contract_and_fail_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify single-source Triton 3.6.0 pin, env registry, and fail-closed version validation."""
    from pathlib import Path

    from speed.runtime.bootstrap import PINNED_TRITON_VERSION, validate_triton_version

    assert PINNED_TRITON_VERSION == "3.6.0"

    # Both fixed and caller_overrides in bootstrap.py must register all new flags
    src = Path("speed/runtime/bootstrap.py").read_text(encoding="utf-8")
    for flag in (
        "TRITON_REQUIRE_VERSION",
        "MLA_DKDV_HOIST_DP",
        "MLA_REQUIRE_DKDV_QT64",
        "TRAIN_NCU_MLA_DEBUG",
        "TRAIN_NCU_MLA_TORCH_PROFILE",
    ):
        assert src.count(f'"{flag}"') >= 2, f"{flag} must appear in both fixed and caller_overrides"

    assert validate_triton_version("3.6.0", actual_version="3.6.0") == "3.6.0"
    assert validate_triton_version("3.6.0", actual_version="3.6.0+git123") == "3.6.0+git123"
    assert validate_triton_version("", actual_version="3.9.0") is None

    for bad_ver in ("3.5.1", "3.6.1", "3.8.0", "3.9.0", ""):
        with pytest.raises(RuntimeError, match="TRITON_REQUIRE_VERSION"):
            validate_triton_version("3.6.0", actual_version=bad_ver)

    monkeypatch.setenv("TRITON_REQUIRE_VERSION", "3.6.0")
    assert validate_triton_version(actual_version="3.6.0") == "3.6.0"
    with pytest.raises(RuntimeError, match="TRITON_REQUIRE_VERSION"):
        validate_triton_version(actual_version="3.5.1")


@pytest.mark.cpu
@pytest.mark.contract
def test_pinned_te_version_contract_and_fail_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify single-source TE 2.10.0 pin, env registry, and fail-closed version validation."""
    from pathlib import Path

    from speed.runtime.bootstrap import (
        PINNED_TE_COMMIT,
        PINNED_TE_TAG,
        PINNED_TE_VERSION,
        validate_te_version,
    )

    assert PINNED_TE_VERSION == "2.10.0"
    assert PINNED_TE_TAG == "v2.10"
    assert PINNED_TE_COMMIT == "769ed778341a32c8c593fda391700c0a80f65f1f"

    src = Path("speed/runtime/bootstrap.py").read_text(encoding="utf-8")
    assert src.count('"TE_REQUIRE_VERSION"') >= 2, "TE_REQUIRE_VERSION must appear in fixed and caller_overrides"

    assert validate_te_version("2.10.0", actual_version="2.10.0+769ed778") == "2.10.0+769ed778"
    assert validate_te_version("2.10.0", actual_version="2.10.0") == "2.10.0"
    assert validate_te_version("", actual_version="2.17.1") is None

    for bad_ver in ("2.9.0", "2.17.1", "2.22.0", "unknown", ""):
        with pytest.raises(RuntimeError, match="TE_REQUIRE_VERSION"):
            validate_te_version("2.10.0", actual_version=bad_ver)

    monkeypatch.setenv("TE_REQUIRE_VERSION", "2.10.0")
    assert validate_te_version(actual_version="2.10.0+769ed778") == "2.10.0+769ed778"
    with pytest.raises(RuntimeError, match="TE_REQUIRE_VERSION"):
        validate_te_version(actual_version="2.17.1")


@pytest.mark.cpu
@pytest.mark.contract
def test_mla_dkdv_qt64_default_on_pinned_triton_360_and_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify dKdV selects QT=64 on SM120 + pinned Triton 3.6.0 and fails closed under REQUIRE."""
    from speed.mla.config import _resolve_dkdv_default_cfg, _resolve_dkdv_hoist_dp

    monkeypatch.delenv("MLA_DKDV_CONFIG", raising=False)
    monkeypatch.delenv("MLA_DKDV_HOIST_DP", raising=False)
    monkeypatch.delenv("MLA_REQUIRE_DKDV_QT64", raising=False)

    # Pinned Triton 3.6.0 on SM120 / SM80+ MUST pick QT=64 (eliminates 2x phantom HMMA bug on QT=32)
    assert _resolve_dkdv_default_cfg(None, cc_major=12, triton_version=(3, 6)) == (64, 4, 2)
    assert _resolve_dkdv_default_cfg(None, cc_major=8, triton_version=(3, 5)) == (64, 4, 2)
    # Explicit nightly >= 3.7 fallback still selects QT=32
    assert _resolve_dkdv_default_cfg(None, cc_major=12, triton_version=(3, 9)) == (32, 4, 2)

    # Fail-closed guard: MLA_REQUIRE_DKDV_QT64=1 passes on 3.6.0, raises on 3.9 or forced 32_4_2
    monkeypatch.setenv("MLA_REQUIRE_DKDV_QT64", "1")
    assert _resolve_dkdv_default_cfg(None, cc_major=12, triton_version=(3, 6)) == (64, 4, 2)
    with pytest.raises(RuntimeError, match="MLA_REQUIRE_DKDV_QT64"):
        _resolve_dkdv_default_cfg(None, cc_major=12, triton_version=(3, 9))
    monkeypatch.setenv("MLA_DKDV_CONFIG", "32_4_2")
    with pytest.raises(RuntimeError, match="MLA_REQUIRE_DKDV_QT64"):
        _resolve_dkdv_default_cfg(None, cc_major=12, triton_version=(3, 6))

    # HOIST_DP auto / 0 / 1 / invalid
    # On pinned Triton 3.6.0 (and <=3.6) + SM80+, QT=64 MUST enable HOIST_DP=True (REG=220, 0 spills)
    monkeypatch.delenv("MLA_DKDV_CONFIG", raising=False)
    monkeypatch.delenv("MLA_REQUIRE_DKDV_QT64", raising=False)
    assert _resolve_dkdv_hoist_dp(None, 64, cc_major=12, triton_version=(3, 6)) is True
    assert _resolve_dkdv_hoist_dp(None, 64, cc_major=8, triton_version=(3, 5)) is True
    assert _resolve_dkdv_hoist_dp(None, 64, cc_major=12, triton_version=(3, 7)) is False
    assert _resolve_dkdv_hoist_dp(None, 64, cc_major=12, triton_version=(3, 9)) is False
    assert _resolve_dkdv_hoist_dp(None, 32, cc_major=12, triton_version=(3, 6)) is False
    monkeypatch.setenv("MLA_DKDV_HOIST_DP", "1")
    assert _resolve_dkdv_hoist_dp(None, 64, cc_major=12, triton_version=(3, 9)) is True
    assert _resolve_dkdv_hoist_dp(None, 32, cc_major=12, triton_version=(3, 6)) is False
    monkeypatch.setenv("MLA_DKDV_HOIST_DP", "0")
    assert _resolve_dkdv_hoist_dp(None, 64, cc_major=12, triton_version=(3, 6)) is False
    assert _resolve_dkdv_hoist_dp(None, 64, cc_major=12, triton_version=(3, 5)) is False
    monkeypatch.setenv("MLA_DKDV_HOIST_DP", "bogus")
    with pytest.raises(ValueError, match="MLA_DKDV_HOIST_DP"):
        _resolve_dkdv_hoist_dp(None, 64, cc_major=12, triton_version=(3, 6))


@pytest.mark.cpu
def test_lr_schedules_cosine_wsd_constant_and_fail_closed() -> None:
    """Verify cosine, WSD (cosine/linear/rsqrt + explicit decay_steps), constant, and fail-closed errors."""
    import math
    from speed.optim import get_lr

    # Cosine backward-compat
    assert math.isclose(get_lr(0, 100, 1e-4, 1e-5, 10), 1e-5, rel_tol=1e-6)
    assert math.isclose(get_lr(9, 100, 1e-4, 1e-5, 10), 1e-4, rel_tol=1e-6)
    assert math.isclose(get_lr(100, 100, 1e-4, 1e-5, 10), 1e-5, rel_tol=1e-6)

    # Constant schedule
    assert math.isclose(get_lr(4, 100, 2e-4, 0.0, 10, schedule="constant"), 1e-4, rel_tol=1e-6)
    assert math.isclose(get_lr(50, 100, 2e-4, 0.0, 10, schedule="constant"), 2e-4, rel_tol=1e-6)
    assert math.isclose(get_lr(99, 100, 2e-4, 0.0, 10, schedule="constant"), 2e-4, rel_tol=1e-6)

    # WSD: warmup [0..9], stable [10..79], decay [80..100] (20 steps)
    assert math.isclose(get_lr(0, 100, 1e-3, 1e-4, 10, schedule="wsd", decay_steps=20), 1e-4, rel_tol=1e-6)
    assert math.isclose(get_lr(10, 100, 1e-3, 1e-4, 10, schedule="wsd", decay_steps=20), 1e-3, rel_tol=1e-6)
    assert math.isclose(get_lr(79, 100, 1e-3, 1e-4, 10, schedule="wsd", decay_steps=20), 1e-3, rel_tol=1e-6)
    assert math.isclose(get_lr(80, 100, 1e-3, 1e-4, 10, schedule="wsd", decay_steps=20), 1e-3, rel_tol=1e-6)
    # Midpoint of 20-step decay (step 90 -> progress=0.5)
    assert math.isclose(
        get_lr(90, 100, 1e-3, 1e-4, 10, schedule="wsd", decay_steps=20, decay_shape="linear"),
        5.5e-4,
        rel_tol=1e-6,
    )
    assert math.isclose(
        get_lr(90, 100, 1e-3, 1e-4, 10, schedule="wsd", decay_steps=20, decay_shape="cosine"),
        5.5e-4,
        rel_tol=1e-6,
    )
    rsqrt_mid = get_lr(90, 100, 1e-3, 1e-4, 10, schedule="wsd", decay_steps=20, decay_shape="rsqrt")
    assert math.isclose(rsqrt_mid, 1e-4 + (1.0 - math.sqrt(0.5)) * 9e-4, rel_tol=1e-6)
    # decay_frac=0.0 stays stable through end
    assert math.isclose(get_lr(99, 100, 1e-3, 1e-4, 10, schedule="wsd", decay_frac=0.0), 1e-3, rel_tol=1e-6)

    with pytest.raises(ValueError, match="Unsupported LR schedule"):
        get_lr(0, 100, schedule="bogus")
    with pytest.raises(ValueError, match="Unsupported LR decay_shape"):
        get_lr(0, 100, schedule="wsd", decay_shape="bogus")


@pytest.mark.cpu
def test_muon_custom_recipe_and_aux_1d_no_decay_split(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify R17 Muon accepts custom LR/WD/momentum, fails closed on invalid values, and splits aux 2D vs 1D/conv."""
    from types import SimpleNamespace
    import torch.nn as nn
    from speed.optim import (
        CompositeOptimizer,
        R17PinnedHostMuon,
        split_aux_decay_params,
        split_muon_aux_params,
        verify_r17_optimizer_topology,
        zeropower_via_newtonschulz5,
    )

    class _MiniModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.transformer = nn.ModuleDict(
                {
                    "wte": nn.Embedding(32, 16),
                    "ln_f": nn.LayerNorm(16),
                }
            )
            self.proj = nn.Linear(16, 16, bias=False)
            self.conv = nn.Conv1d(16, 16, kernel_size=4, groups=16, bias=False)
            self.A_log = nn.Parameter(torch.zeros(4))
            self.dt_bias = nn.Parameter(torch.zeros(4))

    m = _MiniModel()
    muon_p, aux_p, muon_n, aux_n = split_muon_aux_params(m)
    assert muon_n == ["proj.weight"]
    aux_decay_p, aux_no_decay_p, aux_decay_n, aux_no_decay_n = split_aux_decay_params(aux_p, aux_n)
    assert aux_decay_n == ["transformer.wte.weight"]
    assert set(aux_no_decay_n) == {
        "transformer.ln_f.weight",
        "transformer.ln_f.bias",
        "conv.weight",
        "A_log",
        "dt_bias",
    }

    # Invalid construction parameters fail closed before inventory validation
    with pytest.raises(RuntimeError, match="lr > 0"):
        R17PinnedHostMuon(muon_p, param_names=muon_n, ns_callable=zeropower_via_newtonschulz5, lr=0.0)
    with pytest.raises(RuntimeError, match="weight_decay >= 0"):
        R17PinnedHostMuon(muon_p, param_names=muon_n, ns_callable=zeropower_via_newtonschulz5, weight_decay=-0.01)
    with pytest.raises(RuntimeError, match="momentum"):
        R17PinnedHostMuon(muon_p, param_names=muon_n, ns_callable=zeropower_via_newtonschulz5, momentum=1.0)
    # Real inventory guard still fails closed on non-CUDA / non-BF16 parameters
    with pytest.raises(RuntimeError, match="requires CUDA BF16 parameter"):
        R17PinnedHostMuon(muon_p, param_names=muon_n, ns_callable=zeropower_via_newtonschulz5, lr=0.02)

    # Stub CUDA-only inventory & storage diagnostics to exercise unlocked recipe + topology logic on CPU
    monkeypatch.setattr(R17PinnedHostMuon, "_validate_parameter_inventory", lambda self: None)
    monkeypatch.setattr(
        R17PinnedHostMuon,
        "diagnostics",
        lambda self: (
            self._require_runtime_recipe(),
            {
                "host_pinned_gib": 0.0,
                "slab_count": 3,
                "slab_mib_each": 0.0,
                "group_size": 1,
                "group_max_min_dim": 640,
                "group_count": 1,
            },
        )[1],
    )

    # Custom Muon recipe (lr=0.02, wd=0.03, momentum=0.92) MUST construct and pass runtime recipe check
    muon_opt = R17PinnedHostMuon(
        muon_p,
        param_names=muon_n,
        ns_callable=zeropower_via_newtonschulz5,
        lr=0.02,
        momentum=0.92,
        weight_decay=0.03,
        ns_steps=5,
        nesterov=True,
    )
    muon_opt.param_groups[0]["base_lr"] = 0.02
    muon_opt.param_groups[0]["role"] = "muon"
    assert muon_opt._require_runtime_recipe()["weight_decay"] == 0.03
    # Scheduled decay down to 0.0 is valid; drifting above base_lr fails closed
    muon_opt.param_groups[0]["lr"] = 0.0
    assert muon_opt._require_runtime_recipe()["lr"] == 0.0
    muon_opt.param_groups[0]["lr"] = 0.03
    with pytest.raises(RuntimeError, match="runtime recipe drifted"):
        muon_opt._require_runtime_recipe()
    muon_opt.param_groups[0]["lr"] = 0.015

    # Verify topology check accepts 2-group aux (decay + no_decay) and rejects WD on no_decay
    fake_aux = SimpleNamespace(
        args=SimpleNamespace(min_8bit_size=4096),
        param_groups=[
            {"params": aux_decay_p, "lr": 2e-4, "base_lr": 2e-4, "betas": (0.9, 0.99), "weight_decay": 0.02, "role": "aux_lion8bit_decay"},
            {"params": aux_no_decay_p, "lr": 2e-4, "base_lr": 2e-4, "betas": (0.9, 0.99), "weight_decay": 0.0, "role": "aux_lion8bit_no_decay"},
        ],
    )
    comp = CompositeOptimizer([("muon", muon_opt), ("aux_lion8bit", fake_aux)])
    verify_r17_optimizer_topology(comp)
    fake_aux.param_groups[1]["weight_decay"] = 0.01
    with pytest.raises(RuntimeError, match="aux_lion8bit_no_decay must have weight_decay=0.0"):
        verify_r17_optimizer_topology(comp)


@pytest.mark.cpu
def test_clip_and_scale_gradients_configurable_max_norm() -> None:
    """Verify configurable max_grad_norm (custom, 0=disabled, negative=fail-closed)."""
    import torch.nn as nn
    from speed.runtime.step_ops import clip_and_scale_gradients

    def _run(max_norm: float) -> float:
        lin = nn.Linear(4, 4, bias=False)
        lin.weight.grad = torch.full_like(lin.weight, 3.0)  # L2 norm = 12.0, after /2 = 6.0
        clip_and_scale_gradients(lin, grad_denom=2, device="cpu", will_log_this_step=False, max_grad_norm=max_norm)
        return float(lin.weight.grad.norm().item())

    assert abs(_run(1.0) - 1.0) < 1e-4
    assert abs(_run(0.5) - 0.5) < 1e-4
    assert abs(_run(2.5) - 2.5) < 1e-4
    assert abs(_run(0.0) - 6.0) < 1e-4
    with pytest.raises(ValueError, match="max_grad_norm"):
        _run(-1.0)


@pytest.mark.cpu
def test_bootstrap_allows_hp_tuning_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify apply_production_defaults honors caller overrides for LR/WD/WSD/clip/GA env vars."""
    from speed.runtime.bootstrap import apply_production_defaults

    snapshot = dict(os.environ)
    overrides = {
        "MUON_LR": "0.02",
        "LEARNING_RATE": "2e-4",
        "MIN_LR": "0.0",
        "WARMUP_STEPS": "100",
        "MUON_WEIGHT_DECAY": "0.02",
        "MUON_AUX_WEIGHT_DECAY": "0.01",
        "LR_SCHEDULE": "wsd",
        "LR_DECAY_FRAC": "0.15",
        "LR_DECAY_SHAPE": "rsqrt",
        "GRAD_CLIP_NORM": "0.5",
        "GRAD_ACCUM_STEPS": "32",
        "N_LAYER": "8",
        "LOG_INTERVAL": "5",
        "INIT_STD": "0.015",
        "BNB_MIN_8BIT_SIZE": "2048",
    }
    try:
        for k, v in overrides.items():
            monkeypatch.setenv(k, v)
        apply_production_defaults()
        for k, v in overrides.items():
            assert os.environ.get(k) == v, f"Expected bootstrap to preserve {k}={v!r}, got {os.environ.get(k)!r}"
    finally:
        for k in list(os.environ.keys()):
            if k not in snapshot:
                os.environ.pop(k, None)
        for k, v in snapshot.items():
            os.environ[k] = v


@pytest.mark.cpu
@pytest.mark.contract
def test_swanlab_tracker_disabled_enabled_metrics_and_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify SwanLab env registry, fail-closed checks, zero-overhead off mode, and structured logging."""
    import importlib.util
    from pathlib import Path
    from types import SimpleNamespace
    from speed.runtime.tracking import (
        create_experiment_tracker,
        resolve_swanlab_settings,
        validate_swanlab_prerequisites,
    )

    bootstrap_src = Path("speed/runtime/bootstrap.py").read_text(encoding="utf-8")
    for flag in (
        "SWANLAB_ENABLED",
        "SWANLAB_PROJECT",
        "SWANLAB_EXPERIMENT_NAME",
        "SWANLAB_MODE",
        "SWANLAB_LOGDIR",
        "SWANLAB_GROUP",
        "SWANLAB_TAGS",
        "SWANLAB_WORKSPACE",
        "SWANLAB_LOG_INTERVAL",
        "LONG_TRAIN_SAVE_FINAL_CHECKPOINT",
        "LONG_TRAIN_SAVE_ON_STOP",
    ):
        assert bootstrap_src.count(f'"{flag}"') >= 2, f"{flag} must appear in both fixed and caller_overrides"

    cfg = SimpleNamespace(
        n_layer=32,
        loop_steps=2,
        n_embd=1280,
        n_head=20,
        vocab_size=65536,
        kda_mixer="gdn2",
        fp8_enabled=True,
        fp8_scope="mlp_mla_kda_qkv_o",
        init_std=0.02,
        mtp_loss_weight=0.1,
        muon_lr=0.015,
        muon_momentum=0.95,
        muon_weight_decay=0.02,
        muon_ns_steps=5,
        muon_nesterov=True,
        muon_aux_weight_decay=0.02,
        lion_beta1=0.9,
        lion_beta2=0.99,
        bnb_min_8bit_size=4096,
        block_size=16384,
        logical_context_size=32768,
    )
    opts = SimpleNamespace(
        learning_rate=1.5e-4,
        min_lr=0.0,
        lr_schedule="wsd",
        warmup_steps=100,
        max_steps=5000,
        lr_decay_frac=0.15,
        lr_decay_steps=0,
        lr_decay_shape="rsqrt",
        grad_clip_norm=1.0,
        micro_batch_size=1,
        gradient_accumulation_steps=128,
        tokens_per_step=128 * 16128,
    )

    # Default disabled mode never imports swanlab
    monkeypatch.setenv("SWANLAB_ENABLED", "0")
    monkeypatch.setenv("SWANLAB_MODE", "cloud")
    monkeypatch.setenv("SWANLAB_LOG_INTERVAL", "1")
    noop = create_experiment_tracker(cfg, opts)
    assert noop.enabled is False
    noop.log_step(step=1, train_loss=5.0, train_main_loss=4.9, train_mtp_loss=1.0, ema_loss=5.0, lr=1e-4)
    noop.finish()

    # Fail-closed on invalid mode or log interval
    monkeypatch.setenv("SWANLAB_MODE", "bogus_mode")
    with pytest.raises(RuntimeError, match="SWANLAB_MODE"):
        resolve_swanlab_settings(cfg, opts)
    monkeypatch.setenv("SWANLAB_MODE", "cloud")
    monkeypatch.setenv("SWANLAB_LOG_INTERVAL", "0")
    with pytest.raises(RuntimeError, match="SWANLAB_LOG_INTERVAL"):
        resolve_swanlab_settings(cfg, opts)

    # Fail-closed when enabled but package missing
    monkeypatch.setenv("SWANLAB_ENABLED", "1")
    monkeypatch.setenv("SWANLAB_LOG_INTERVAL", "2")
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None if name == "swanlab" else object())
    with pytest.raises(RuntimeError, match="SWANLAB_ENABLED=1"):
        validate_swanlab_prerequisites(cfg, opts)

    # Full enabled flow with injected fake SDK
    recorded_init: dict[str, object] = {}
    recorded_logs: list[tuple[int, dict[str, float]]] = []
    finish_calls = [0]

    class _FakeSwanLab:
        @staticmethod
        def init(project=None, name=None, config=None, mode=None, log_dir=None, group=None, tags=None):
            # Assert wrapper SWANLAB_PROJECT is scrubbed during SDK init (prevents SwanLab>=0.10 SettingsError)
            assert "SWANLAB_PROJECT" not in os.environ
            recorded_init.update(
                project=project,
                experiment_name=name,
                config=config,
                mode=mode,
                logdir=log_dir,
                group=group,
                tags=tags,
            )
            return SimpleNamespace(id="fake-run")

        @staticmethod
        def log(data, step=None):
            recorded_logs.append((int(step), dict(data)))

        @staticmethod
        def finish():
            finish_calls[0] += 1

    monkeypatch.setenv("SWANLAB_PROJECT", "gdn2-sweep")
    monkeypatch.setenv("SWANLAB_EXPERIMENT_NAME", "")
    monkeypatch.setenv("SWANLAB_GROUP", "stage1_study")
    monkeypatch.setenv("SWANLAB_TAGS", "optuna, 32Lx2, ")
    monkeypatch.setenv("SWANLAB_LOGDIR", "/tmp/swanlog_test")
    monkeypatch.setenv("SWANLAB_WORKSPACE", "ignored_when_unsupported_by_sig")

    tracker = create_experiment_tracker(
        cfg,
        opts,
        extra_config={"SWANLAB_API_KEY": "secret_should_not_leak", "long_train": True},
        swanlab_module=_FakeSwanLab,
    )
    assert tracker.enabled is True
    assert recorded_init["project"] == "gdn2-sweep"
    assert recorded_init["group"] == "stage1_study"
    assert recorded_init["tags"] == ["optuna", "32Lx2"]
    assert "L32x2_muon0.015_" in str(recorded_init["experiment_name"])
    assert "meta/SWANLAB_API_KEY" not in recorded_init["config"]
    assert recorded_init["config"]["optim/muon_lr"] == 0.015

    fake_opt = SimpleNamespace(
        named_optimizers=[
            ("muon", SimpleNamespace(param_groups=[{"lr": 0.012}])),
            ("aux_lion8bit", SimpleNamespace(param_groups=[{"lr": 1.2e-4}])),
        ]
    )
    # Step 1 skipped by log_interval=2; step 2 logged; step 3 forced
    tracker.log_step(step=1, train_loss=6.0, train_main_loss=5.9, train_mtp_loss=1.0, ema_loss=6.0, lr=1.2e-4)
    assert len(recorded_logs) == 0
    tracker.log_step(
        step=2,
        train_loss=5.5,
        train_main_loss=5.4,
        train_mtp_loss=1.0,
        ema_loss=5.7,
        lr=1.2e-4,
        optimizer=fake_opt,
        step_grad_norm=0.85,
        step_attn_grad=float("nan"),
        step_chunks=[{"index": 0, "main_loss": 5.5, "mtp_loss": 1.0}, {"index": 1, "main_loss": 5.3, "mtp_loss": 0.9}],
        interval_metrics={"tokens_per_sec": 120000.0},
        memory_report={"peak_allocated_gib": 21.5, "peak_reserved_gib": 24.0},
    )
    assert len(recorded_logs) == 1
    logged_step, logged_data = recorded_logs[0]
    assert logged_step == 2
    assert logged_data["train/main_loss"] == 5.4
    assert logged_data["optim/muon_lr"] == 0.012
    assert logged_data["chunk/chunk1_main_loss"] == 5.3
    assert logged_data["perf/tokens_per_sec"] == 120000.0
    assert logged_data["mem/peak_allocated_gib"] == 21.5
    assert "train/attn_grad" not in logged_data  # NaN filtered

    tracker.log_validation(step=2, result={"val_main_loss": 5.12, "valid_loss_tokens": 64512})
    assert recorded_logs[-1] == (2, {"val/val_main_loss": 5.12, "val/valid_loss_tokens": 64512.0})
    tracker.finish()
    tracker.finish()
    assert finish_calls[0] == 1


@pytest.mark.cpu
def test_optuna_sweep_presets_env_divergence_pruning_and_supervision(tmp_path: os.PathLike[str]) -> None:
    """Verify sweep_optuna presets, env plumbing, JSONL tailing, divergence/pruner termination, and summary."""
    import json
    import subprocess
    import sys
    from pathlib import Path
    from types import SimpleNamespace
    from scripts import sweep_optuna as sw

    root_tmp = Path(tmp_path)

    # 1. Presets + baseline anchor consistency
    class _FakeTrial:
        def __init__(self, number: int = 0, prune_at: int | None = None) -> None:
            self.number = number
            self.prune_at = prune_at
            self.params: dict[str, object] = {}
            self.user_attrs: dict[str, object] = {}
            self.reports: list[tuple[int, float]] = []

        def suggest_float(self, name: str, low: float, high: float, *, log: bool = False) -> float:
            val = (low * high) ** 0.5 if log else 0.5 * (low + high)
            self.params[name] = val
            return float(val)

        def suggest_categorical(self, name: str, choices: list[object]) -> object:
            val = choices[0]
            self.params[name] = val
            return val

        def report(self, value: float, step: int) -> None:
            self.reports.append((int(step), float(value)))

        def should_prune(self) -> bool:
            return self.prune_at is not None and bool(self.reports) and self.reports[-1][0] >= self.prune_at

        def set_user_attr(self, key: str, value: object) -> None:
            self.user_attrs[key] = value

    for preset in sw.VALID_PRESETS:
        anchor = sw.baseline_trial_params(
            preset=preset, base_muon_lr=0.015, base_aux_lr=1.5e-4, base_muon_wd=0.02, base_aux_wd=0.02
        )
        assert anchor
        sampled = sw.suggest_trial_params(
            _FakeTrial(),
            preset=preset,
            base_muon_lr=0.015,
            base_aux_lr=1.5e-4,
            base_muon_wd=0.02,
            base_aux_wd=0.02,
        )
        assert sampled["muon_lr"] > 0 and sampled["learning_rate"] > 0
        assert sampled["lr_schedule"] == "wsd"

    # 2. Env builder & partial-line JSONL tailer
    args = sw.build_arg_parser().parse_args([
        "--study-name", "unit_study",
        "--work-dir", str(root_tmp / "sweeps"),
        "--max-steps", "10",
        "--warmup-steps", "3",
        "--grad-accum-steps", "16",
        "--swanlab",
        "--swanlab-mode", "local",
        "--extra-env", "FP8_ENABLED=1",
    ])
    args.extra_env_dict = sw.parse_extra_env(args.extra_env)
    env = sw.build_trial_env(
        trial_number=2,
        params=sw.suggest_trial_params(
            _FakeTrial(), preset="stage1_lr", base_muon_lr=0.015, base_aux_lr=1.5e-4, base_muon_wd=0.02, base_aux_wd=0.02
        ),
        args=args,
        trial_dir=root_tmp / "t2",
        base_env={},
    )
    assert env["LONG_TRAIN"] == "1"
    assert env["LONG_TRAIN_SAVE_FINAL_CHECKPOINT"] == "0"
    assert env["LONG_TRAIN_SAVE_ON_STOP"] == "0"
    assert env["SWANLAB_ENABLED"] == "1"
    assert env["SWANLAB_GROUP"] == "unit_study"
    assert env["SWANLAB_MODE"] == "local"
    assert env["FP8_ENABLED"] == "1"

    partial_file = root_tmp / "partial.jsonl"
    partial_file.write_text('{"event":"optimizer_step","step":1,"main_loss":5.0}\n{"event":"optim', encoding="utf-8")
    recs, off = sw.tail_jsonl_records(partial_file, 0)
    assert len(recs) == 1 and recs[0]["step"] == 1
    with partial_file.open("a", encoding="utf-8") as fh:
        fh.write('izer_step","step":2,"main_loss":4.5}\n')
    recs2, _ = sw.tail_jsonl_records(partial_file, off)
    assert len(recs2) == 1 and recs2[0]["step"] == 2

    # 3. End-to-end subprocess supervision: COMPLETE, PRUNED by Optuna, PRUNED by Divergence
    class _FakePruned(Exception):
        pass

    worker_script = root_tmp / "fake_train.py"
    worker_script.write_text(
        "import json, os, sys, time\n"
        "mode = sys.argv[1]\n"
        "path = os.environ['LONG_TRAIN_METRICS_PATH']\n"
        "os.makedirs(os.path.dirname(path), exist_ok=True)\n"
        "def emit(obj):\n"
        "    with open(path, 'a', encoding='utf-8') as f:\n"
        "        f.write(json.dumps(obj) + '\\n')\n"
        "        f.flush()\n"
        "if mode == 'complete':\n"
        "    for s in range(1, 6):\n"
        "        emit({'event': 'optimizer_step', 'step': s, 'main_loss': 6.0 - 0.2 * s, 'ema_loss': 6.0 - 0.15 * s, 'grad_norm': 0.9})\n"
        "    emit({'event': 'validation', 'step': 5, 'val_main_loss': 4.75})\n"
        "    emit({'event': 'run_end', 'step': 5})\n"
        "elif mode == 'slow_prune':\n"
        "    for s in range(1, 50):\n"
        "        emit({'event': 'optimizer_step', 'step': s, 'main_loss': 5.5, 'ema_loss': 5.5, 'grad_norm': 0.8})\n"
        "        time.sleep(0.15)\n"
        "elif mode == 'diverge':\n"
        "    emit({'event': 'optimizer_step', 'step': 1, 'main_loss': 5.5, 'ema_loss': 5.5, 'grad_norm': 1.0})\n"
        "    emit({'event': 'optimizer_step', 'step': 2, 'main_loss': 25.0, 'ema_loss': 10.0, 'grad_norm': 50.0})\n"
        "    time.sleep(5.0)\n",
        encoding="utf-8",
    )

    # Case A: Complete with validation
    t_ok = _FakeTrial(number=0)
    t_ok_dir = root_tmp / "trial_ok"
    env_ok = dict(os.environ, LONG_TRAIN_METRICS_PATH=str(t_ok_dir / "metrics.jsonl"))
    val, metric_name, stats = sw.supervise_trial_process(
        cmd=[sys.executable, str(worker_script), "complete"],
        env=env_ok,
        trial=t_ok,
        trial_dir=t_ok_dir,
        monitor=sw.DivergenceMonitor(warmup_steps=2),
        objective_metric="auto",
        tail_window=3,
        prune_warmup_steps=2,
        poll_interval=0.05,
        timeout_seconds=10.0,
        prune_exc_cls=_FakePruned,
    )
    assert metric_name == "val_main_loss" and abs(val - 4.75) < 1e-6
    assert stats["last_step"] == 5 and len(t_ok.reports) == 5

    # Case B: Pruned by Optuna pruner
    t_pr = _FakeTrial(number=1, prune_at=3)
    t_pr_dir = root_tmp / "trial_prune"
    env_pr = dict(os.environ, LONG_TRAIN_METRICS_PATH=str(t_pr_dir / "metrics.jsonl"))
    with pytest.raises(_FakePruned, match="optuna_pruner at step=3"):
        sw.supervise_trial_process(
            cmd=[sys.executable, str(worker_script), "slow_prune"],
            env=env_pr,
            trial=t_pr,
            trial_dir=t_pr_dir,
            monitor=sw.DivergenceMonitor(warmup_steps=2),
            objective_metric="main_loss",
            tail_window=3,
            prune_warmup_steps=2,
            poll_interval=0.05,
            timeout_seconds=10.0,
            prune_exc_cls=_FakePruned,
        )

    # Case C: Pruned immediately by divergence guard
    t_div = _FakeTrial(number=2)
    t_div_dir = root_tmp / "trial_div"
    env_div = dict(os.environ, LONG_TRAIN_METRICS_PATH=str(t_div_dir / "metrics.jsonl"))
    with pytest.raises(_FakePruned, match="divergence:"):
        sw.supervise_trial_process(
            cmd=[sys.executable, str(worker_script), "diverge"],
            env=env_div,
            trial=t_div,
            trial_dir=t_div_dir,
            monitor=sw.DivergenceMonitor(warmup_steps=2, diverge_loss=15.0),
            objective_metric="main_loss",
            tail_window=3,
            prune_warmup_steps=10,
            poll_interval=0.05,
            timeout_seconds=10.0,
            prune_exc_cls=_FakePruned,
        )

    # 4. Summary export + CLI --print-plan smoke
    fake_study = SimpleNamespace(
        trials=[
            SimpleNamespace(
                number=0,
                state=SimpleNamespace(name="COMPLETE"),
                value=4.75,
                params={"muon_lr": 0.015},
                user_attrs={"resolved_params": {"muon_lr": 0.015, "learning_rate": 1.5e-4, "muon_weight_decay": 0.02, "muon_aux_weight_decay": 0.02}, "last_step": 5, "peak_grad_norm": 0.9, "wall_seconds": 1.2, "objective_metric": "val_main_loss"},
            ),
            SimpleNamespace(
                number=1,
                state=SimpleNamespace(name="PRUNED"),
                value=None,
                params={"muon_lr": 0.03},
                user_attrs={"resolved_params": {"muon_lr": 0.03, "learning_rate": 3e-4, "muon_weight_decay": 0.02, "muon_aux_weight_decay": 0.02}, "last_step": 2, "peak_grad_norm": 50.0, "wall_seconds": 0.4, "prune_reason": "divergence"},
            ),
        ]
    )
    md_path, json_path = sw.write_study_summary(fake_study, root_tmp / "summary", "demo")
    assert "4.75000" in md_path.read_text(encoding="utf-8")
    assert len(json.loads(json_path.read_text(encoding="utf-8"))) == 2

    plan_out = subprocess.check_output(
        [sys.executable, "scripts/sweep_optuna.py", "--print-plan", "--work-dir", str(root_tmp / "plan_wd")],
        text=True,
    )
    plan_json = json.loads(plan_out)
    assert plan_json["preset"] == "stage1_lr" and plan_json["swanlab_enabled"] is True


@pytest.mark.cpu
@pytest.mark.contract
def test_four_phase_curriculum_conservation_token_quota_resume_and_fail_closed(
    tmp_path: os.PathLike[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify 4-phase NL->Code->Math->Anneal curriculum registry, token conservation, weighted token-quota sampling, exact resume, and fail-closed guards."""
    import json
    import re
    import struct
    import sys
    from pathlib import Path
    from types import SimpleNamespace

    # 1. Fail-closed env registry contract in bootstrap.py
    bootstrap_src = Path("speed/runtime/bootstrap.py").read_text(encoding="utf-8")
    for flag in (
        "CURRICULUM_SOURCE_SAMPLING",
        "CURRICULUM_BOUNDARY_FRACS",
        "CURRICULUM_TRANSITION_FRAC",
        "CURRICULUM_STRUCTURAL_MARGIN_FRAC",
        "CURRICULUM_PHASE0_WEIGHTS",
        "CURRICULUM_PHASE1_WEIGHTS",
        "CURRICULUM_PHASE2_WEIGHTS",
        "CURRICULUM_PHASE3_WEIGHTS",
        "CURRICULUM_PHASE0_FIM",
        "CURRICULUM_PHASE1_FIM",
        "CURRICULUM_PHASE2_FIM",
        "CURRICULUM_PHASE3_FIM",
    ):
        assert bootstrap_src.count(f'"{flag}"') >= 2, f"{flag} must appear in both fixed and caller_overrides"

    # Provide a JSON-backed msgpack shim only when msgpack is absent in minimal local CPU Python
    try:
        import msgpack as _mp
    except ImportError:
        _mp = SimpleNamespace(
            packb=lambda obj: json.dumps(obj, ensure_ascii=False).encode("utf-8"),
            unpackb=lambda buf, **kw: json.loads(buf.decode("utf-8")),
        )
        monkeypatch.setitem(sys.modules, "msgpack", _mp)

    from speed.sbstruct_worker import SBSTRUCT_MAGIC, SBSTRUCT_SCHEMA, SBSTRUCT_SPECIAL_IDS
    from speed.data.sbstruct import (
        DEFAULT_4PHASE_BOUNDARIES,
        DEFAULT_4PHASE_FIM,
        DEFAULT_4PHASE_WEIGHTS,
        StructuredOnlinePacker,
    )

    # 2. Verify default 4-phase recipe conserves zzzibbr/250b-clean-pretrain (code 38.7%, NL 36.6%, math 24.7%)
    edges = (0.0, *DEFAULT_4PHASE_BOUNDARIES, 1.0)
    cum = [0.0, 0.0, 0.0]
    for p in range(4):
        dur = edges[p + 1] - edges[p]
        w = DEFAULT_4PHASE_WEIGHTS[p]
        s = sum(w)
        for g in range(3):
            cum[g] += dur * (w[g] / s)
    assert abs(cum[0] - 0.387) < 0.002, f"code conservation drifted: {cum[0]}"
    assert abs(cum[1] - 0.366) < 0.002, f"NL conservation drifted: {cum[1]}"
    assert abs(cum[2] - 0.247) < 0.002, f"math conservation drifted: {cum[2]}"

    # 3. Build synthetic SBSTRUCT1 dataset with 5x doc-length skew (code=200 tok, general=40 tok, math=40 tok)
    class _FastMockTokenizer:
        is_fast = True
        bos_token_id = SBSTRUCT_SPECIAL_IDS["<|bos|>"]
        eos_token_id = SBSTRUCT_SPECIAL_IDS["<|eos|>"]
        pad_token_id = SBSTRUCT_SPECIAL_IDS["<|pad|>"]

        def __init__(self) -> None:
            self._special = dict(SBSTRUCT_SPECIAL_IDS)
            self._pat = re.compile("|".join(re.escape(k) for k in sorted(self._special, key=len, reverse=True)))

        def token_to_id(self, token: str) -> int | None:
            return self._special.get(token)

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            _ = add_special_tokens
            out: list[int] = []
            pos = 0
            for m in self._pat.finditer(text):
                if m.start() > pos:
                    for ch in text[pos:m.start()].split():
                        out.append(100 + (sum(ord(c) for c in ch) % 5000))
                out.append(self._special[m.group(0)])
                pos = m.end()
            if pos < len(text):
                for ch in text[pos:].split():
                    out.append(100 + (sum(ord(c) for c in ch) % 5000))
            return out

    def _write_trainpack(root: Path, rel: str, rows: list[dict[str, object]]) -> dict[str, object]:
        out_path = root / rel
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tok_total = 0
        with out_path.open("wb") as fh:
            fh.write(SBSTRUCT_MAGIC)
            for row in rows:
                payload = _mp.packb(row)
                fh.write(struct.pack("<I", len(payload)))
                fh.write(payload)
                tok_total += int(row["tokens"])
        return {
            "rel_path": rel,
            "records": len(rows),
            "base_tokens": tok_total,
            "written_bytes": out_path.stat().st_size,
        }

    def _build_dataset(root: Path, include_sources: tuple[str, ...] = ("code", "general", "math_nemotron")) -> None:
        shards = []
        total_rec = 0
        total_tok = 0
        sid = 1
        if "code" in include_sources:
            code_text = " ".join(f"codeword{i}" for i in range(190))
            code_rows = []
            for i in range(30):
                code_rows.append({
                    "schema": SBSTRUCT_SCHEMA,
                    "sample_id": sid,
                    "source": "code",
                    "tokens": 200,
                    "base_tokens": 200,
                    "capabilities": ["causal", "ordinary_fim"],
                    "structured": {
                        "kind": "code",
                        "repo": {"repo_path": f"repo_{i}", "tree": []},
                        "target": {"path": f"f{i}.py", "symbol": f"fn_{i}", "text": code_text, "fim_candidates": []},
                        "context": [],
                    },
                })
                sid += 1
            shards.append(_write_trainpack(root, "code/Python/code_Python-00000.trainpack", code_rows))
            total_rec += len(code_rows)
            total_tok += 30 * 200
        if "general" in include_sources:
            nl_text = " ".join(f"nlword{i}" for i in range(38))
            nl_rows = []
            for i in range(120):
                nl_rows.append({
                    "schema": SBSTRUCT_SCHEMA,
                    "sample_id": sid,
                    "source": "general",
                    "tokens": 40,
                    "base_tokens": 40,
                    "capabilities": ["causal"],
                    "structured": {"kind": "document", "parts": [{"kind": "paragraph", "text": nl_text}], "fim_candidate_indices": []},
                })
                sid += 1
            shards.append(_write_trainpack(root, "general/general-00000.trainpack", nl_rows))
            total_rec += len(nl_rows)
            total_tok += 120 * 40
        if "math_nemotron" in include_sources:
            math_text = " ".join(f"mathword{i}" for i in range(38))
            math_rows = []
            for i in range(120):
                math_rows.append({
                    "schema": SBSTRUCT_SCHEMA,
                    "sample_id": sid,
                    "source": "math_nemotron",
                    "tokens": 40,
                    "base_tokens": 40,
                    "capabilities": ["causal"],
                    "structured": {"kind": "document", "parts": [{"kind": "paragraph", "text": math_text}], "fim_candidate_indices": []},
                })
                sid += 1
            shards.append(_write_trainpack(root, "math_nemotron/math_nemotron-00000.trainpack", math_rows))
            total_rec += len(math_rows)
            total_tok += 120 * 40

        (root / "processing_report.json").write_text(
            json.dumps({
                "complete": True,
                "schema": SBSTRUCT_SCHEMA,
                "fim_policy": "online_training",
                "selected_samples": total_rec,
                "selected_base_tokens": total_tok,
                "shards": shards,
            }),
            encoding="utf-8",
        )
        (root / "structured_validation_report.json").write_text(
            json.dumps({
                "complete": True,
                "full_token_check": True,
                "schema": SBSTRUCT_SCHEMA,
                "records": total_rec,
                "stored_base_tokens": total_tok,
                "tokenizer_contract": {"vocab_size": 65536, "special_token_ids": SBSTRUCT_SPECIAL_IDS},
            }),
            encoding="utf-8",
        )

    ds_root = Path(tmp_path) / "sbstruct_3dom"
    _build_dataset(ds_root)
    tok = _FastMockTokenizer()
    monkeypatch.setenv("SBSTRUCT_MP_WORKERS", "0")

    # 4. Verify explicit legacy 4-phase hard-step mode (transition_frac=0.0) hits target TOKEN mix
    packer = StructuredOnlinePacker(
        tok,
        block_size=256,
        data_root=ds_root,
        num_workers=2,
        prefetch_factor=2,
        pin_memory=False,
        start_step=0,
        data_seed=1234,
        curriculum_max_steps=100,
        curriculum_boundary_fracs=DEFAULT_4PHASE_BOUNDARIES,
        curriculum_phase_weights=DEFAULT_4PHASE_WEIGHTS,
        curriculum_fim_ratios=DEFAULT_4PHASE_FIM,
        curriculum_transition_frac=0.0,
        curriculum_source_sampling="weighted",
    )
    try:
        expected_targets = [
            (0, 0, (0.15, 0.75, 0.10)),   # P0: NL dominant
            (33, 1, (0.75, 0.15, 0.10)),  # P1: Code dominant
            (66, 2, (0.20, 0.10, 0.70)),  # P2: Math dominant
            (85, 3, (0.35, 0.33, 0.32)),  # P3: Anneal balanced
        ]
        for step_num, expected_phase, target_mix in expected_targets:
            packer.set_train_step(step_num)
            w, _, phase = packer.current_weights_and_fim_ratios()
            assert phase == expected_phase
            assert all(abs(w[g] - target_mix[g]) < 1e-6 for g in range(3))
            before = list(packer.source_tokens_total)
            for _ in range(30):
                next(packer)
            delta = [packer.source_tokens_total[g] - before[g] for g in range(3)]
            total_delta = sum(delta)
            obs_mix = [d / total_delta for d in delta]
            for g in range(3):
                assert abs(obs_mix[g] - target_mix[g]) < 0.08, (
                    f"Phase {expected_phase} group {g} token mix {obs_mix[g]:.3f} drifted from target {target_mix[g]:.3f}"
                )
    finally:
        packer.close()

    # 5. Verify exact bit-for-bit checkpoint resume across phase boundary + worker-count invariance
    p1 = StructuredOnlinePacker(
        tok, block_size=128, data_root=ds_root, num_workers=1, prefetch_factor=1,
        pin_memory=False, start_step=0, data_seed=777, curriculum_max_steps=100,
        curriculum_boundary_fracs=DEFAULT_4PHASE_BOUNDARIES,
        curriculum_phase_weights=DEFAULT_4PHASE_WEIGHTS,
        curriculum_fim_ratios=DEFAULT_4PHASE_FIM,
        curriculum_transition_frac=0.0,
        curriculum_source_sampling="weighted",
    )
    p2 = StructuredOnlinePacker(
        tok, block_size=128, data_root=ds_root, num_workers=3, prefetch_factor=2,
        pin_memory=False, start_step=0, data_seed=777, curriculum_max_steps=100,
        curriculum_boundary_fracs=DEFAULT_4PHASE_BOUNDARIES,
        curriculum_phase_weights=DEFAULT_4PHASE_WEIGHTS,
        curriculum_fim_ratios=DEFAULT_4PHASE_FIM,
        curriculum_transition_frac=0.0,
        curriculum_source_sampling="weighted",
    )
    try:
        for _ in range(3):
            b1 = next(p1)
            b2 = next(p2)
            assert torch.equal(b1[0], b2[0]) and torch.equal(b1[1], b2[1])
        p1.set_train_step(33)  # Cross P0 -> P1 boundary
        saved = p1.state_dict()
        expected_after = [next(p1) for _ in range(4)]

        p_resumed = StructuredOnlinePacker(
            tok, block_size=128, data_root=ds_root, num_workers=2, prefetch_factor=2,
            pin_memory=False, start_step=0, data_seed=777, curriculum_max_steps=100,
            curriculum_boundary_fracs=DEFAULT_4PHASE_BOUNDARIES,
            curriculum_phase_weights=DEFAULT_4PHASE_WEIGHTS,
            curriculum_fim_ratios=DEFAULT_4PHASE_FIM,
            curriculum_transition_frac=0.0,
            curriculum_source_sampling="weighted",
        )
        try:
            p_resumed.load_state_dict(saved)
            got_after = [next(p_resumed) for _ in range(4)]
            for exp_b, got_b in zip(expected_after, got_after):
                assert torch.equal(exp_b[0], got_b[0]) and torch.equal(exp_b[1], got_b[1])
        finally:
            p_resumed.close()
    finally:
        p1.close()
        p2.close()

    # 6. Single-source holdout dataset works cleanly even when other domains have weight > 0
    nl_only_root = Path(tmp_path) / "sbstruct_nl_only"
    _build_dataset(nl_only_root, include_sources=("general",))
    p_single = StructuredOnlinePacker(
        tok, block_size=128, data_root=nl_only_root, num_workers=1, prefetch_factor=1,
        pin_memory=False, start_step=0, data_seed=42, curriculum_max_steps=100,
        curriculum_source_sampling="weighted",
    )
    try:
        x, y, valid, _, _ = next(p_single)
        assert x.shape == (1, 128) and int(valid.sum().item()) > 0
    finally:
        p_single.close()

    # 7. Fail-closed errors on invalid boundaries, transition windows, weights, or sampling mode
    with pytest.raises(ValueError, match="strictly increasing"):
        StructuredOnlinePacker(tok, 128, ds_root, pin_memory=False, curriculum_boundary_fracs=(0.5, 0.3, 0.8))
    with pytest.raises(ValueError, match="overlapping curriculum transition windows"):
        StructuredOnlinePacker(
            tok, 128, ds_root, pin_memory=False,
            curriculum_boundary_fracs=(0.48, 0.52),
            curriculum_phase_weights=((38, 40, 22), (40, 35, 25), (41, 26, 33)),
            curriculum_fim_ratios=((0.55, 0.0, 0.45), (0.65, 0.0, 0.55), (0.75, 0.0, 0.70)),
            curriculum_transition_frac=0.10,
        )
    with pytest.raises(ValueError, match="curriculum_source_sampling"):
        StructuredOnlinePacker(tok, 128, ds_root, pin_memory=False, curriculum_source_sampling="bogus")
    with pytest.raises(ValueError, match="weights must sum to > 0"):
        StructuredOnlinePacker(
            tok, 128, ds_root, pin_memory=False,
            curriculum_boundary_fracs=DEFAULT_4PHASE_BOUNDARIES,
            curriculum_fim_ratios=DEFAULT_4PHASE_FIM,
            curriculum_phase_weights=((0.0, 0.0, 0.0), (75, 15, 10), (20, 10, 70), (35, 33, 32)),
        )

    # 8. Default mainstream WSD curriculum: steady main -> cosine-ramped gentle anneal,
    #    exact 250B conservation, continuous both-halves ramp, bit-exact mid-ramp resume,
    #    and fail-closed separation from structural/context switches.
    from speed.data.sbstruct import (
        DEFAULT_WSD_BOUNDARIES,
        DEFAULT_WSD_FIM,
        DEFAULT_WSD_STRUCTURAL_MARGIN_FRAC,
        DEFAULT_WSD_TRANSITION_FRAC,
        DEFAULT_WSD_WEIGHTS,
        interpolate_curriculum_schedule,
        validate_structural_data_switch_separation,
    )
    from speed.runtime.bootstrap import TRAIN_PRESETS

    # (a) Exact 250B natural token mix conservation (symmetric cosine ramp preserves 0.75*P0 + 0.25*P1)
    n_grid = 10000
    avg_w = [0.0, 0.0, 0.0]
    for i in range(n_grid):
        u = (i + 0.5) / n_grid
        w_u, _, _, _, _ = interpolate_curriculum_schedule(
            u, DEFAULT_WSD_BOUNDARIES, DEFAULT_WSD_WEIGHTS, DEFAULT_WSD_FIM, DEFAULT_WSD_TRANSITION_FRAC
        )
        for g in range(3):
            avg_w[g] += w_u[g] / n_grid
    assert abs(avg_w[0] - 0.387) < 0.002, f"WSD code conservation drifted: {avg_w[0]}"
    assert abs(avg_w[1] - 0.366) < 0.002, f"WSD NL conservation drifted: {avg_w[1]}"
    assert abs(avg_w[2] - 0.247) < 0.002, f"WSD math conservation drifted: {avg_w[2]}"

    # (b) Smooth monotonic interpolation across BOTH halves of [0.725, 0.775] (no midpoint teleport!)
    p_wsd = StructuredOnlinePacker(
        tok, block_size=128, data_root=ds_root, num_workers=1, prefetch_factor=1,
        pin_memory=False, start_step=0, data_seed=999, curriculum_max_steps=1000,
        curriculum_source_sampling="weighted",
    )
    try:
        # Before ramp: pure P0 steady main mix (38/40/22)
        p_wsd.set_train_step(700)
        w0, f0, ph0 = p_wsd.current_weights_and_fim_ratios()
        assert ph0 == 0 and abs(w0[2] - 0.22) < 1e-6 and abs(f0[0] - 0.55) < 1e-6

        # First half of ramp (73.75% -> t=0.25 -> alpha=(1-cos(pi/4))/2 ~ 0.1464)
        p_wsd.set_train_step(738)
        w_q1, f_q1, _ = p_wsd.current_weights_and_fim_ratios()
        assert 0.22 < w_q1[2] < 0.275 and 0.55 < f_q1[0] < 0.65

        # Exact midpoint (75.0% -> alpha=0.50 -> exact 50/50 blend!)
        p_wsd.set_train_step(750)
        w_mid, f_mid, _ = p_wsd.current_weights_and_fim_ratios()
        assert abs(w_mid[2] - 0.275) < 1e-5 and abs(f_mid[0] - 0.65) < 1e-5
        assert "RAMP" in p_wsd.curriculum_status_string()

        # Second half of ramp (76.25% -> MUST NOT teleport to 0.33 plateau!)
        p_wsd.set_train_step(762)
        w_q3, f_q3, _ = p_wsd.current_weights_and_fim_ratios()
        assert w_mid[2] < w_q3[2] < 0.33 - 0.005, f"Ramp second half teleported: {w_q3}"
        assert f_mid[0] < f_q3[0] < 0.75 - 0.005, f"FIM ramp second half teleported: {f_q3}"

        # Exact bit-for-bit checkpoint resume MID-RAMP across different worker counts!
        _ = next(p_wsd)
        saved_mid = p_wsd.state_dict()
        assert abs(saved_mid["curriculum_progress_high_water"] - 0.762) < 1e-6
        expected_mid_batches = [next(p_wsd) for _ in range(4)]

        p_wsd_res = StructuredOnlinePacker(
            tok, block_size=128, data_root=ds_root, num_workers=3, prefetch_factor=2,
            pin_memory=False, start_step=0, data_seed=999, curriculum_max_steps=1000,
            curriculum_source_sampling="weighted",
        )
        try:
            p_wsd_res.load_state_dict(saved_mid)
            got_mid_batches = [next(p_wsd_res) for _ in range(4)]
            for exp_b, got_b in zip(expected_mid_batches, got_mid_batches):
                assert torch.equal(exp_b[0], got_b[0]) and torch.equal(exp_b[1], got_b[1])
        finally:
            p_wsd_res.close()

        # After ramp (>= 77.5%): settled P1 gentle anneal (41/26/33)
        p_wsd.set_train_step(800)
        w1, f1, ph1 = p_wsd.current_weights_and_fim_ratios()
        assert ph1 == 1 and abs(w1[2] - 0.33) < 1e-6 and abs(f1[0] - 0.75) < 1e-6
        assert "RAMP" not in p_wsd.curriculum_status_string()
    finally:
        p_wsd.close()

    # (c) Structural/context switch MUST NEVER overlap curriculum data-transition window (fail-closed)
    # Inside data ramp [725..775] -> rejected
    with pytest.raises(RuntimeError, match="overlaps curriculum data-mix transition window"):
        validate_structural_data_switch_separation(
            switch_step=750, curriculum_total_steps=1000,
            boundary_fracs=DEFAULT_WSD_BOUNDARIES, transition_frac=DEFAULT_WSD_TRANSITION_FRAC,
            margin_frac=DEFAULT_WSD_STRUCTURAL_MARGIN_FRAC, reason="umolt_architecture_switch",
        )
    # Within safety margin [705..795] -> rejected
    with pytest.raises(RuntimeError, match="overlaps curriculum data-mix transition window"):
        validate_structural_data_switch_separation(
            switch_step=790, curriculum_total_steps=1000,
            boundary_fracs=DEFAULT_WSD_BOUNDARIES, transition_frac=DEFAULT_WSD_TRANSITION_FRAC,
            margin_frac=DEFAULT_WSD_STRUCTURAL_MARGIN_FRAC, reason="context_extension",
        )
    # Re-warmup span reaching into the guarded zone -> rejected
    with pytest.raises(RuntimeError, match="overlaps curriculum data-mix transition window"):
        validate_structural_data_switch_separation(
            switch_step=690, switch_span_steps=30, curriculum_total_steps=1000,
            boundary_fracs=DEFAULT_WSD_BOUNDARIES, transition_frac=DEFAULT_WSD_TRANSITION_FRAC,
            margin_frac=DEFAULT_WSD_STRUCTURAL_MARGIN_FRAC, reason="configured_stage_rewarmup",
        )
    # Cleanly separated production stage presets ALL pass!
    for preset_name, sw_step, sw_span in (
        ("2b_s2_4k_umolt", 33000, 300),
        ("2b_s3_64k_umolt", 37000, 0),
        ("250b_2m_s2_64k", 102935, 0),
        ("250b_4m_s2_64k", 51468, 0),
    ):
        curr_tot = int(TRAIN_PRESETS[preset_name]["CURRICULUM_TOTAL_STEPS"])
        validate_structural_data_switch_separation(
            switch_step=sw_step, switch_span_steps=sw_span,
            curriculum_total_steps=curr_tot,
            boundary_fracs=DEFAULT_WSD_BOUNDARIES, transition_frac=DEFAULT_WSD_TRANSITION_FRAC,
            margin_frac=DEFAULT_WSD_STRUCTURAL_MARGIN_FRAC, reason=preset_name,
        )


@pytest.mark.cpu
@pytest.mark.contract
def test_public_api_facade_and_clean_package_exports() -> None:
    """Verify lazy `speed` top-level facade, zero eager torch import, and clean package `__all__`."""
    import ast
    from pathlib import Path
    import subprocess
    import sys

    repo_root = Path(__file__).resolve().parents[2]
    speed_root = repo_root / "speed"

    # 1. `import speed` must be pure-stdlib lazy (never eagerly imports torch).
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            "\n".join(
                [
                    "import sys, speed",
                    "assert 'torch' not in sys.modules, 'import speed eagerly imported torch'",
                    "assert 'GPTConfig' in speed.__all__ and 'GPT' in speed.__all__",
                    "assert 'create_experiment_tracker' in speed.__all__",
                    "assert callable(speed.create_experiment_tracker)",
                    "assert 'torch' not in sys.modules, 'create_experiment_tracker eagerly imported torch'",
                ]
            ),
        ],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert probe.returncode == 0, f"Lazy `import speed` check failed:\n{probe.stdout}\n{probe.stderr}"

    import speed

    for name in speed.__all__:
        assert not name.startswith("_"), f"Private symbol leaked into speed.__all__: {name!r}"
        assert hasattr(speed, name), f"speed.__all__ symbol {name!r} failed to resolve via __getattr__"
    with pytest.raises(AttributeError):
        getattr(speed, "_nonexistent_facade_symbol_xyz")

    # 2. Every non-overlay subpackage `speed/**/__init__.py` `__all__` must contain ZERO `_`-prefixed symbols.
    checked_inits = 0
    for init_path in sorted(speed_root.rglob("__init__.py")):
        rel = init_path.relative_to(speed_root).as_posix()
        if rel == "__init__.py" or rel.startswith("overlays/"):
            continue
        tree = ast.parse(init_path.read_text(encoding="utf-8"), filename=str(init_path))
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id == "__all__":
                        checked_inits += 1
                        assert isinstance(node.value, (ast.List, ast.Tuple))
                        private_exports = [
                            elt.value
                            for elt in node.value.elts
                            if isinstance(elt, ast.Constant)
                            and isinstance(elt.value, str)
                            and elt.value.startswith("_")
                        ]
                        assert not private_exports, (
                            f"Private symbols leaked in speed/{rel} __all__: {private_exports}"
                        )
    assert checked_inits >= 8, f"Expected >= 8 subpackage __init__.py __all__ lists, checked {checked_inits}"
    assert not (speed_root / "src" / ".DS_Store").exists(), "Unexpected macOS .DS_Store under speed/src/"


@pytest.mark.cpu
@pytest.mark.contract
def test_gdn2_cuda_wrapper_architecture_and_named_kwargs_contract() -> None:
    """Verify shared CUDA loader flags, torch-free helpers, NamedTuple schemas, and 100% named py::arg calls."""
    import ast
    from pathlib import Path
    import subprocess
    import sys

    from speed.gdn2 import GDN2_SOURCE_FILES
    from speed.gdn2 import cuda_build, cuda_intracard_cp, cuda_kernels

    repo_root = Path(__file__).resolve().parents[2]

    # 1. Exact NVCC arch flag compatibility (preserves existing build.ninja / .so cache on SM89/90/120).
    assert cuda_build.arch_nvcc_flags(8, 9) == [
        "-O3",
        "-lineinfo",
        "--expt-relaxed-constexpr",
        "-gencode=arch=compute_89,code=sm_89",
    ]
    assert cuda_build.arch_nvcc_flags(9, 0, extra_sm_flags=("-DGDN2_CUDA_SM={sm}",)) == [
        "-O3",
        "-lineinfo",
        "--expt-relaxed-constexpr",
        "-DGDN2_CUDA_SM=90",
        "-gencode=arch=compute_90a,code=sm_90a",
    ]
    assert cuda_build.arch_nvcc_flags(12, 0, extra_sm_flags=("-DGDN2_CUDA_SM={sm}",)) == [
        "-O3",
        "-lineinfo",
        "--expt-relaxed-constexpr",
        "-DGDN2_CUDA_SM=120",
        "-gencode=arch=compute_120a,code=sm_120a",
    ]
    assert cuda_kernels._arch_nvcc_flags(12, 0) == cuda_build.arch_nvcc_flags(
        12, 0, extra_sm_flags=("-DGDN2_CUDA_SM={sm}",)
    )
    assert cuda_intracard_cp._arch_nvcc_flags(12, 0) == cuda_build.arch_nvcc_flags(12, 0)

    # 2. Pure-stdlib import check for cuda_build and cuobjdump (no eager torch import).
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            "\n".join(
                [
                    "import importlib.util, sys",
                    "from pathlib import Path",
                    "for fname in ('cuda_build.py', 'cuobjdump.py'):",
                    "    p = Path('speed/gdn2') / fname",
                    "    spec = importlib.util.spec_from_file_location(f'_t_{p.stem}', p)",
                    "    mod = importlib.util.module_from_spec(spec)",
                    "    spec.loader.exec_module(mod)",
                    "assert 'torch' not in sys.modules, 'cuda_build/cuobjdump eagerly imported torch'",
                ]
            ),
        ],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert probe.returncode == 0, f"Pure-stdlib check failed:\n{probe.stdout}\n{probe.stderr}"

    # 3. Every `ext.<method>(...)` call across both CUDA wrappers MUST pass 0 positional args (all named kwargs).
    for rel_path, min_calls in (
        ("speed/gdn2/cuda_kernels.py", 7),
        ("speed/gdn2/cuda_intracard_cp.py", 3),
    ):
        wrapper_path = repo_root / rel_path
        tree = ast.parse(wrapper_path.read_text(encoding="utf-8"), filename=str(wrapper_path))
        ext_calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "ext"
        ]
        assert len(ext_calls) >= min_calls, f"Expected >= {min_calls} ext calls in {rel_path}, found {len(ext_calls)}"
        for call in ext_calls:
            assert len(call.args) == 0, (
                f"{rel_path}:{call.lineno} ext.{call.func.attr}() uses {len(call.args)} positional arg(s); "
                "must pass explicit named py::arg kwargs"
            )
            assert len(call.keywords) > 0 and all(kw.arg is not None for kw in call.keywords)

    # 4. Typed NamedTuple result classes remain tuple subclasses with expected field schemas.
    expected_result_types = (
        (cuda_kernels.ConvNormBwdBf16Result, ("dx", "dweight", "dbias")),
        (cuda_kernels.ConvNormBwdE5m2Result, ("dweight", "dbias")),
        (cuda_kernels.RmsnormGateLowrankBwdResult, ("do_core", "dg0", "d_norm_weight", "dg_w", "dg_b")),
        (
            cuda_kernels.ConvLowrankIntraWyFwdResult,
            ("Aqk", "Akk", "w_wy", "u_wy", "qg", "kg", "g_last", "q", "k", "v", "b_guarded"),
        ),
        (cuda_kernels.RecomputeGateWyResult, ("w_wy", "u_wy", "qg", "kg", "g_last")),
        (
            cuda_kernels.FwdHORmsnormResult,
            ("h", "v_new", "ht", "o_pre", "rstd", "bf16_y", "fp8_row", "fp8_col", "fp8_amax"),
        ),
        (
            cuda_kernels.BwdCpFusedResult,
            ("dq", "dk", "dv", "db", "dw_gate", "dg_org", "dA_log", "dt_bias", "dh0"),
        ),
        (cuda_intracard_cp.FwdBoundaryStatesResult, ("h_init", "fwd_win", "weak_fwd")),
        (cuda_intracard_cp.FwdBoundaryStatesWithCacheResult, ("h_init", "fwd_win", "weak_fwd", "cache")),
        (cuda_intracard_cp.BwdBoundaryStatesResult, ("dh_init", "bwd_win", "weak_bwd")),
    )
    for cls, fields in expected_result_types:
        assert issubclass(cls, tuple), f"{cls.__name__} must be a tuple subclass"
        assert cls._fields == fields

    # 5. GDN2_SOURCE_FILES manifest & speed.gdn2 public CUDA exports stay in sync with disk.
    import speed.gdn2 as gdn2_pkg

    for sym in (
        "GDN2CudaConfig",
        "GDN2IntraCPCache",
        "GDN2IntraCPConfig",
        "get_gdn2_cuda_stats",
        "get_intracard_cp_stats",
        "load_gdn2_cuda_ext",
        "load_gdn2_intracard_cp_ext",
        "parse_gdn2_cuda_env",
        "parse_intracard_cp_env",
    ):
        assert sym in gdn2_pkg.__all__ and hasattr(gdn2_pkg, sym)
    assert "speed/gdn2/cuda_build.py" in GDN2_SOURCE_FILES
    assert "speed/gdn2/cuobjdump.py" in GDN2_SOURCE_FILES
    for rel_file in GDN2_SOURCE_FILES:
        assert (repo_root / rel_file).is_file(), f"Missing GDN2_SOURCE_FILES entry on disk: {rel_file}"


@pytest.mark.cpu
@pytest.mark.contract
def test_autocp_decision_cache_env_snapshot_and_expandable_segments_bootstrap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify AutoCP lru_cache eliminates 1.7ms/call CPU tax, env snapshot stays live, and bootstrap enables expandable_segments."""
    import time

    from speed.gdn2 import autocp, cuda_intracard_cp, cuda_kernels
    from speed.runtime.bootstrap import (
        FORBIDDEN_RUNTIME_ENV,
        apply_production_defaults,
        prepare_run_controls,
    )

    # 1. AutoCP decide_intracard_cp caching: exact parity with uncached + >100x faster on 372 hot-path calls
    autocp.clear_autocp_caches()
    uncached = autocp.decide_intracard_cp(
        nt=256,
        batch_size=1,
        num_v_heads=20,
        head_v_dim=128,
        sm_count=170,
        mode="train",
        arch="sm120",
        coefs=autocp.load_coefs_csv(arch="sm120", sm_count=170),
    )
    first = autocp.decide_intracard_cp(
        nt=256, batch_size=1, num_v_heads=20, head_v_dim=128, sm_count=170, mode="train", arch="sm120"
    )
    assert first == uncached

    t0 = time.perf_counter()
    for _ in range(372):
        res = autocp.decide_intracard_cp(
            nt=256, batch_size=1, num_v_heads=20, head_v_dim=128, sm_count=170, mode="train", arch="sm120"
        )
        assert res is first
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 25.0, f"372 cached decide_intracard_cp calls took {elapsed_ms:.2f}ms (expected <25ms)"
    assert autocp._decide_intracard_cp_cached.cache_info().hits >= 372

    # Unhashable sequence inputs (list) are normalized cleanly and invalid args fail closed
    dec_cand = autocp.decide_intracard_cp(
        nt=256, batch_size=1, num_v_heads=20, head_v_dim=128, sm_count=170, mode="train", arch="sm120", candidates=[2, 4]
    )
    assert dec_cand.num_partitions in (1, 2, 4)
    with pytest.raises(ValueError, match="Invalid AutoCP mode"):
        autocp.decide_intracard_cp(nt=256, batch_size=1, num_v_heads=20, head_v_dim=128, sm_count=170, mode="bogus")

    # 2. Live-reactive env snapshot caching on parse_gdn2_cuda_env & parse_intracard_cp_env
    monkeypatch.setenv("GDN2_CUDA_CONV_NORM_BWD", "auto")
    c1 = cuda_kernels.parse_gdn2_cuda_env()
    c2 = cuda_kernels.parse_gdn2_cuda_env()
    assert c1 is c2 and c1.conv_norm_mode == "auto"
    monkeypatch.setenv("GDN2_CUDA_CONV_NORM_BWD", "1")
    c3 = cuda_kernels.parse_gdn2_cuda_env()
    assert c3 is not c1 and c3.conv_norm_mode == "1"
    monkeypatch.setenv("GDN2_CUDA_CONV_NORM_BWD", "bad_value")
    with pytest.raises(RuntimeError, match="GDN2_CUDA_CONV_NORM_BWD"):
        cuda_kernels.parse_gdn2_cuda_env()
    monkeypatch.setenv("GDN2_CUDA_CONV_NORM_BWD", "1")
    assert cuda_kernels.parse_gdn2_cuda_env().conv_norm_mode == "1"

    monkeypatch.setenv("GDN2_INTRACARD_CP", "1")
    monkeypatch.setenv("GDN2_INTRACARD_CP_PARTITIONS", "auto")
    cp1 = cuda_intracard_cp.parse_intracard_cp_env()
    cp2 = cuda_intracard_cp.parse_intracard_cp_env()
    assert cp1 is cp2 and cp1.enabled is True and cp1.partitions_cfg == "auto"
    monkeypatch.setenv("GDN2_INTRACARD_CP_PARTITIONS", "4")
    cp3 = cuda_intracard_cp.parse_intracard_cp_env()
    assert cp3 is not cp1 and cp3.partitions_cfg == 4
    monkeypatch.setenv("GDN2_INTRACARD_CP_PARTITIONS", "invalid")
    with pytest.raises(RuntimeError, match="GDN2_INTRACARD_CP_PARTITIONS"):
        cuda_intracard_cp.parse_intracard_cp_env()

    # 3. Bootstrap defaults PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True (before torch import) & honors overrides
    assert "PYTORCH_CUDA_ALLOC_CONF" not in FORBIDDEN_RUNTIME_ENV
    assert "PYTORCH_ALLOC_CONF" not in FORBIDDEN_RUNTIME_ENV
    snapshot = dict(os.environ)
    try:
        os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)
        os.environ.pop("PYTORCH_ALLOC_CONF", None)
        apply_production_defaults()
        prepare_run_controls()
        assert os.environ.get("PYTORCH_CUDA_ALLOC_CONF") == "expandable_segments:True"

        # Caller override preserved
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:False"
        apply_production_defaults()
        prepare_run_controls()
        assert os.environ.get("PYTORCH_CUDA_ALLOC_CONF") == "expandable_segments:False"

        # When caller uses newer PYTORCH_ALLOC_CONF, do not inject duplicate PYTORCH_CUDA_ALLOC_CONF
        os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)
        os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
        apply_production_defaults()
        assert "PYTORCH_CUDA_ALLOC_CONF" not in os.environ
        assert os.environ.get("PYTORCH_ALLOC_CONF") == "expandable_segments:True"
    finally:
        for k in list(os.environ.keys()):
            if k not in snapshot:
                os.environ.pop(k, None)
        for k, v in snapshot.items():
            os.environ[k] = v


@pytest.mark.cpu
@pytest.mark.contract
def test_separated_model_and_curriculum_json_configs_and_run_plan(tmp_path: Path) -> None:
    """Verify separated model/curriculum JSON configs, pure-stdlib loader, fail-closed guards, and run_plan.py."""
    import copy
    import json
    from pathlib import Path
    import subprocess
    import sys

    from speed.runtime import RUNTIME_SOURCE_FILES
    from speed.runtime.bootstrap import apply_production_defaults
    from speed.runtime.config_loader import (
        load_curriculum_config,
        load_model_plan_config,
        select_stage,
    )

    repo_root = Path(__file__).resolve().parents[2]

    # 1. Registry + pure-stdlib bootstrap contract
    assert "speed/runtime/config_loader.py" in RUNTIME_SOURCE_FILES
    bootstrap_src = (repo_root / "speed" / "runtime" / "bootstrap.py").read_text(encoding="utf-8")
    for flag in ("TRAIN_CONFIG", "TRAIN_STAGE", "CURRICULUM_CONFIG"):
        assert bootstrap_src.count(f'"{flag}"') >= 2, f"{flag} must appear in both fixed and caller_overrides"

    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; sys.modules.update({'torch': None, 'numpy': None, 'msgpack': None}); "
                "import speed.runtime, speed.runtime.config_loader, speed.data.curriculum; "
                "assert sys.modules['torch'] is None and sys.modules['numpy'] is None and sys.modules['msgpack'] is None"
            ),
        ],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert probe.returncode == 0, f"Pure-stdlib config loader check failed:\n{probe.stdout}\n{probe.stderr}"

    # 2. All shipped separated JSON configs validate cleanly (including 128K Stage 3)
    cur = load_curriculum_config("configs/curriculum/wsd_smooth.json", repo_root=repo_root)
    assert cur.boundary_fracs == (0.75,) and cur.transition_frac == 0.05

    plan_1b = load_model_plan_config("configs/models/1b_1bval_128k.json", repo_root=repo_root)
    assert plan_1b.model["n_embd"] == 1280 and plan_1b.curriculum_total_steps == 2000
    assert [s["name"] for s in plan_1b.stages] == ["s1_4k_linear", "s2_4k_umolt", "s3_128k_umolt"]
    assert plan_1b.stages[-1]["logical_context_size"] == 131072
    assert plan_1b.stages[-1]["block_size"] == 16384
    assert select_stage(plan_1b, "auto", checkpoint_step=None)["name"] == "s1_4k_linear"
    assert select_stage(plan_1b, "auto", checkpoint_step=1000)["name"] == "s2_4k_umolt"
    assert select_stage(plan_1b, "auto", checkpoint_step=1650)["name"] == "s3_128k_umolt"

    plan_2b = load_model_plan_config("configs/models/2b_128k.json", repo_root=repo_root)
    assert plan_2b.model["n_embd"] == 2048 and plan_2b.stages[-1]["logical_context_size"] == 131072

    # 3. apply_production_defaults honors TRAIN_CONFIG + TRAIN_STAGE + separate CURRICULUM_CONFIG + caller override
    alt_cur = tmp_path / "alt_curriculum.json"
    alt_cur.write_text(
        json.dumps({
            "schema_version": 1,
            "name": "alt_wsd",
            "source_sampling": "weighted",
            "boundary_fracs": [0.60],
            "transition_frac": 0.04,
            "structural_margin_frac": 0.02,
            "phases": [
                {"name": "p0", "weights": [40, 40, 20], "fim_ratios": [0.5, 0.0, 0.4]},
                {"name": "p1", "weights": [42, 28, 30], "fim_ratios": [0.7, 0.0, 0.65]},
            ],
        }),
        encoding="utf-8",
    )
    saved_env = dict(os.environ)
    try:
        for k in (
            "TRAIN_PRESET", "TRAIN_CONFIG", "TRAIN_STAGE", "CURRICULUM_CONFIG",
            "N_LAYER", "N_EMBD", "N_HEAD", "BLOCK_SIZE", "LOGICAL_CONTEXT_SIZE",
            "HISA_ENABLED", "UMOLT_ENABLED", "MAX_STEPS", "LONG_TRAIN_TOTAL_STEPS",
            "CURRICULUM_TOTAL_STEPS", "CURRICULUM_BOUNDARY_FRACS", "CURRICULUM_TRANSITION_FRAC",
            "CURRICULUM_PHASE0_WEIGHTS", "CURRICULUM_PHASE1_WEIGHTS", "MUON_LR",
            "LONG_TRAIN_ALLOW_CONTEXT_EXTENSION", "LONG_TRAIN_ALLOW_UMOLT_ADAPTATION",
        ):
            os.environ.pop(k, None)
        os.environ["TRAIN_CONFIG"] = "configs/models/1b_1bval_128k.json"
        os.environ["TRAIN_STAGE"] = "s3_128k_umolt"
        os.environ["CURRICULUM_CONFIG"] = str(alt_cur)
        os.environ["MUON_LR"] = "0.019"  # Explicit caller override must win over JSON config!
        apply_production_defaults(repo_root)
        assert os.environ["N_EMBD"] == "1280"
        assert os.environ["BLOCK_SIZE"] == "16384"
        assert os.environ["LOGICAL_CONTEXT_SIZE"] == "131072"
        assert os.environ["HISA_ENABLED"] == "1"
        assert os.environ["UMOLT_ENABLED"] == "1"
        assert os.environ["MAX_STEPS"] == "2000"
        assert os.environ["CURRICULUM_TOTAL_STEPS"] == "2000"
        assert os.environ["CURRICULUM_BOUNDARY_FRACS"] == "0.6"
        assert os.environ["CURRICULUM_TRANSITION_FRAC"] == "0.04"
        assert os.environ["CURRICULUM_PHASE0_WEIGHTS"] == "40,40,20"
        assert os.environ["MUON_LR"] == "0.019"
    finally:
        os.environ.clear()
        os.environ.update(saved_env)

    # 4. Fail-closed checks: typoed key, missing migration flag, and structural/data switch overlap
    base_raw = json.loads((repo_root / "configs/models/1b_1bval_128k.json").read_text(encoding="utf-8"))

    bad_typo = copy.deepcopy(base_raw)
    bad_typo["model"]["n_embd_typo"] = 1280
    p_typo = tmp_path / "bad_typo.json"
    p_typo.write_text(json.dumps(bad_typo), encoding="utf-8")
    with pytest.raises(RuntimeError, match="Unknown key"):
        load_model_plan_config(p_typo, repo_root=repo_root)

    bad_overlap = copy.deepcopy(base_raw)
    # Move Stage 2 switch to step 1500 (75.0%), colliding dead-center with [1450..1550] WSD ramp!
    bad_overlap["stages"][0]["end_step"] = 1500
    bad_overlap["stages"][1]["lr_rewarmup_start_step"] = 1500
    p_ov = tmp_path / "bad_overlap.json"
    p_ov.write_text(json.dumps(bad_overlap), encoding="utf-8")
    with pytest.raises(RuntimeError, match="overlaps curriculum data-mix transition window"):
        load_model_plan_config(p_ov, repo_root=repo_root)

    bad_flag = copy.deepcopy(base_raw)
    bad_flag["stages"][2]["allow_context_extension"] = False
    p_flag = tmp_path / "bad_flag.json"
    p_flag.write_text(json.dumps(bad_flag), encoding="utf-8")
    with pytest.raises(RuntimeError, match="allow_context_extension is false"):
        load_model_plan_config(p_flag, repo_root=repo_root)

    # 5. scripts/run_plan.py dry-run & resume stage-skipping CLI
    dry = subprocess.run(
        [
            sys.executable,
            "scripts/run_plan.py",
            "--config", "configs/models/1b_1bval_128k.json",
            "--nproc", "4",
            "--checkpoint-step", "1200",
            "--dry-run",
        ],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert dry.returncode == 0, f"run_plan dry-run failed:\n{dry.stdout}\n{dry.stderr}"
    assert "s1_4k_linear" not in dry.stdout
    assert "Stage s2_4k_umolt" in dry.stdout and "Stage s3_128k_umolt" in dry.stdout
    assert "ctx=128K" in dry.stdout
