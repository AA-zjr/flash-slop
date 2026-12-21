"""CPU contract tests for SM120a TMA FP8 MLA Landmark Attention wrapper and env registry."""

from __future__ import annotations

import os
import pytest
import torch

pytestmark = [pytest.mark.cpu, pytest.mark.contract]

from speed.mla.sm120_fp8_attn import (
    QKV_CAP_F16_SAFE,
    QKV_CAP_F32,
    can_use_mla_sm120_fp8_bwd,
    can_use_mla_sm120_fp8_fwd,
    get_mla_sm120_fp8_attn_stats,
    parse_mla_sm120_fp8_attn_env,
    record_mla_sm120_fp8_attn_fallback,
)
from speed.runtime.bootstrap import apply_production_defaults


def test_mla_sm120_fp8_env_registry_and_defaults():
    saved = dict(os.environ)
    try:
        for k in (
            "FP8_ENABLED",
            "SM120_FP8_GEMM",
            "MLA_SM120_FP8_ATTN",
            "MLA_SM120_FP8_ACCUM",
            "MLA_REQUIRE_SM120_FP8_ATTN",
            "MLA_SM120_ATTN_BUILD_DIR",
        ):
            os.environ.pop(k, None)
        apply_production_defaults()
        # Gate-2 verified RTX 5090 defaults: MLA FP8 attn enabled with full FP32 accumulation
        assert os.environ["MLA_SM120_FP8_ATTN"] == "all"
        assert os.environ["MLA_SM120_FP8_ACCUM"] == "f32"
        assert os.environ["MLA_REQUIRE_SM120_FP8_ATTN"] == "0"

        # Caller overrides must survive apply_production_defaults()
        os.environ["MLA_SM120_FP8_ATTN"] = "fwd"
        os.environ["MLA_SM120_FP8_ACCUM"] = "f16_safe"
        os.environ["MLA_REQUIRE_SM120_FP8_ATTN"] = "1"
        apply_production_defaults()
        assert os.environ["MLA_SM120_FP8_ATTN"] == "fwd"
        assert os.environ["MLA_SM120_FP8_ACCUM"] == "f16_safe"
        assert os.environ["MLA_REQUIRE_SM120_FP8_ATTN"] == "1"
    finally:
        os.environ.clear()
        os.environ.update(saved)


def test_mla_sm120_fp8_env_parser_fail_closed():
    saved = dict(os.environ)
    try:
        os.environ["MLA_SM120_FP8_ATTN"] = "0"
        os.environ["MLA_SM120_FP8_ACCUM"] = "f16_safe"
        os.environ["MLA_REQUIRE_SM120_FP8_ATTN"] = "0"
        cfg = parse_mla_sm120_fp8_attn_env()
        assert not cfg.fwd_enabled and not cfg.bwd_enabled and not cfg.use_f32_mma
        assert cfg.qkv_max_val == QKV_CAP_F16_SAFE

        os.environ["MLA_SM120_FP8_ATTN"] = "fwd"
        os.environ["MLA_SM120_FP8_ACCUM"] = "f32"
        cfg2 = parse_mla_sm120_fp8_attn_env()
        assert cfg2.fwd_enabled and not cfg2.bwd_enabled and cfg2.use_f32_mma
        assert cfg2.qkv_max_val == QKV_CAP_F32

        os.environ["MLA_SM120_FP8_ATTN"] = "all"
        cfg3 = parse_mla_sm120_fp8_attn_env()
        assert cfg3.fwd_enabled and cfg3.bwd_enabled

        # Fail-closed on invalid values and REQUIRE=1 conflict with scope=0
        os.environ["MLA_SM120_FP8_ATTN"] = "bogus"
        with pytest.raises(ValueError, match="Invalid MLA_SM120_FP8_ATTN"):
            parse_mla_sm120_fp8_attn_env()

        os.environ["MLA_SM120_FP8_ATTN"] = "fwd"
        os.environ["MLA_SM120_FP8_ACCUM"] = "fp4"
        with pytest.raises(ValueError, match="Invalid MLA_SM120_FP8_ACCUM"):
            parse_mla_sm120_fp8_attn_env()

        os.environ["MLA_SM120_FP8_ATTN"] = "0"
        os.environ["MLA_SM120_FP8_ACCUM"] = "f16_safe"
        os.environ["MLA_REQUIRE_SM120_FP8_ATTN"] = "1"
        with pytest.raises(RuntimeError, match="conflicts"):
            parse_mla_sm120_fp8_attn_env()
    finally:
        os.environ.clear()
        os.environ.update(saved)


def test_mla_sm120_fp8_fallback_counters_and_overflow_bounds():
    # Prove strict FP16 non-overflow mathematical bounds for K=64 blocks
    assert 64.0 * (QKV_CAP_F16_SAFE ** 2) < 65504.0
    assert 63.0 * 32.0 * QKV_CAP_F16_SAFE < 65504.0

    get_mla_sm120_fp8_attn_stats(reset=True)
    record_mla_sm120_fp8_attn_fallback("non_cuda", require=False)
    st = get_mla_sm120_fp8_attn_stats(reset=False)
    assert st["fallback_hits"] == 1
    assert st["last_fallback_reason"] == "non_cuda"

    with pytest.raises(RuntimeError, match="MLA_REQUIRE_SM120_FP8_ATTN=1"):
        record_mla_sm120_fp8_attn_fallback("non_cuda", require=True)

    # CPU tensor must be rejected cleanly by capability check
    saved = dict(os.environ)
    try:
        os.environ["MLA_SM120_FP8_ATTN"] = "fwd"
        os.environ["MLA_REQUIRE_SM120_FP8_ATTN"] = "0"
        q = torch.zeros(1, 64, 4, 64, dtype=torch.bfloat16)
        kv = torch.zeros(1, 64, 4, 112, dtype=torch.bfloat16)
        a = torch.zeros(64, 576, dtype=torch.bfloat16)
        ok, reason = can_use_mla_sm120_fp8_fwd(q, kv, a, has_remote=False)
        assert not ok and reason == "non_cuda"

        # M2 backward capability check: disabled when scope="fwd", rejects CPU when scope="all"
        do_bhtd = torch.zeros(1, 4, 64, 64, dtype=torch.bfloat16)
        lse = torch.zeros(4, 64, dtype=torch.float32)
        delta = torch.zeros(4, 64, dtype=torch.float32)
        ok_bwd_fwd, reason_bwd_fwd = can_use_mla_sm120_fp8_bwd(
            q, kv, a, do_bhtd, lse, delta, has_remote=False
        )
        assert not ok_bwd_fwd and reason_bwd_fwd == "bwd_disabled_by_env"

        os.environ["MLA_SM120_FP8_ATTN"] = "all"
        ok_bwd_all, reason_bwd_all = can_use_mla_sm120_fp8_bwd(
            q, kv, a, do_bhtd, lse, delta, has_remote=False
        )
        assert not ok_bwd_all and reason_bwd_all == "non_cuda"
    finally:
        os.environ.clear()
        os.environ.update(saved)
        get_mla_sm120_fp8_attn_stats(reset=True)
