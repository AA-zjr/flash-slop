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
def test_gpt_config_wave15_defaults() -> None:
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
