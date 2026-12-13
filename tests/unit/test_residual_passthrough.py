"""Pure CPU unit tests for speed/model/residual_passthrough.py."""

from __future__ import annotations

import os
from contextlib import contextmanager
from typing import Iterator

import pytest
import torch

from speed.model.residual_passthrough import (
    PASSTHROUGH_ENV,
    REQUIRE_PASSTHROUGH_ENV,
    claim_residual_passthrough,
    get_residual_passthrough_stats,
    record_residual_bwd_fused,
    residual_passthrough_enabled,
    residual_passthrough_required,
    residual_passthrough_scope,
    resolve_residual,
)


@contextmanager
def _env(overrides: dict[str, str | None]) -> Iterator[None]:
    keys = (PASSTHROUGH_ENV, REQUIRE_PASSTHROUGH_ENV)
    prev = {k: os.environ.get(k) for k in keys}
    try:
        for k in keys:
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


@pytest.mark.cpu
def test_env_flag_parsing_and_validation() -> None:
    with _env({}):
        assert residual_passthrough_enabled() is True
        assert residual_passthrough_required() is False
    with _env({PASSTHROUGH_ENV: "0", REQUIRE_PASSTHROUGH_ENV: "1"}):
        assert residual_passthrough_enabled() is False
        assert residual_passthrough_required() is True
    with _env({PASSTHROUGH_ENV: "invalid"}):
        with pytest.raises(RuntimeError, match=PASSTHROUGH_ENV):
            residual_passthrough_enabled()
    with _env({REQUIRE_PASSTHROUGH_ENV: "yes"}):
        with pytest.raises(RuntimeError, match=REQUIRE_PASSTHROUGH_ENV):
            residual_passthrough_required()


@pytest.mark.cpu
def test_fast_path_claim_publish_resolve_and_stats() -> None:
    get_residual_passthrough_stats(reset=True)
    x = torch.randn(4, 8, requires_grad=True)

    with residual_passthrough_scope(x, enabled=True) as req:
        assert req is not None
        # Wrong tensor object must not claim
        other = torch.randn(4, 8, requires_grad=True)
        assert claim_residual_passthrough(other, owner="wrong") is None

        claimed = claim_residual_passthrough(x, owner="gdn2_mixer")
        assert claimed is req
        # Second claim in the same scope must fail closed
        assert claim_residual_passthrough(x, owner="second_mixer") is None

        x_res = x * 1.0  # attached to autograd
        claimed.publish(x_res)
        # Publishing twice must fail closed
        with pytest.raises(RuntimeError, match="published twice"):
            claimed.publish(x * 1.0)

        out = resolve_residual(req, x, where="block0/forward")
        assert out is x_res

    record_residual_bwd_fused()
    stats = get_residual_passthrough_stats(reset=False)
    assert stats["scopes"] == 1
    assert stats["fast_path_hits"] == 1
    assert stats["fallback_hits"] == 0
    assert stats["bwd_fused_hits"] == 1
    assert stats["claims_by_owner"] == {"gdn2_mixer": 1}

    # Scope must be cleanly popped after exiting context
    assert claim_residual_passthrough(x, owner="outside") is None


@pytest.mark.cpu
def test_publish_rejects_detached_or_mismatched_tensor() -> None:
    x = torch.randn(4, 8, requires_grad=True)
    with residual_passthrough_scope(x, enabled=True) as req:
        claimed = claim_residual_passthrough(x, owner="mixer")
        assert claimed is not None
        with pytest.raises(RuntimeError, match="mismatch"):
            claimed.publish(torch.randn(4, 4, requires_grad=True) * 1.0)
        with pytest.raises(RuntimeError, match="not attached to autograd"):
            claimed.publish(x.detach().clone())


@pytest.mark.cpu
def test_fallback_counting_strict_mode_and_exception_cleanup() -> None:
    get_residual_passthrough_stats(reset=True)
    x = torch.randn(4, 8, requires_grad=True)

    # Disabled scope returns None and passes x straight through without incrementing stats
    with residual_passthrough_scope(x, enabled=False) as req_off:
        assert req_off is None
        assert resolve_residual(req_off, x, where="disabled") is x
    assert get_residual_passthrough_stats()["scopes"] == 0

    # Unclaimed scope falls back cleanly when REQUIRE=0
    with _env({REQUIRE_PASSTHROUGH_ENV: "0"}):
        with residual_passthrough_scope(x, enabled=True) as req:
            out = resolve_residual(req, x, where="block1/forward")
            assert out is x
    st = get_residual_passthrough_stats()
    assert st["fallback_hits"] == 1
    assert "block1/forward" in (st["last_fallback_reason"] or "")

    # Unclaimed scope raises when REQUIRE=1
    with _env({REQUIRE_PASSTHROUGH_ENV: "1"}):
        with residual_passthrough_scope(x, enabled=True) as req:
            with pytest.raises(RuntimeError, match=REQUIRE_PASSTHROUGH_ENV):
                resolve_residual(req, x, where="block2/forward")

    # Exception inside scope still restores ContextVar cleanly
    with pytest.raises(ValueError, match="boom"):
        with residual_passthrough_scope(x, enabled=True):
            raise ValueError("boom")
    assert claim_residual_passthrough(x, owner="after_exc") is None

    # No-grad context rejects claim
    with torch.no_grad():
        with residual_passthrough_scope(x, enabled=True):
            assert claim_residual_passthrough(x, owner="nograd") is None
