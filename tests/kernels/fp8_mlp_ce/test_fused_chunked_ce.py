"""Fused chunked linear cross-entropy, CutCE, and MTP loss parity tests."""

from __future__ import annotations

import os
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from tests.helpers import assert_parity, require_cuda, require_triton


@pytest.mark.unit
def test_loss_backend_config_and_fp8_ce_mode() -> None:
    from speed.loss.backends import (
        _parse_cutce_zero_spill_flag,
        resolve_default_fused_chunked_ce_chunk_size,
        validate_loss_backend_config,
    )
    from speed.loss.fused_chunked_ce import resolve_fp8_ce_mode

    assert _parse_cutce_zero_spill_flag("1") is True
    assert _parse_cutce_zero_spill_flag("0") is False
    assert _parse_cutce_zero_spill_flag("true") is True
    assert _parse_cutce_zero_spill_flag("false") is False

    chunk_sz = resolve_default_fused_chunked_ce_chunk_size(vocab_size=32768)
    assert isinstance(chunk_sz, int) and chunk_sz > 0

    with patch.dict(os.environ, {"FP8_CE_MODE": "off"}, clear=False):
        assert resolve_fp8_ce_mode() == "off"

    # Default backend validation should not raise on valid setting
    validate_loss_backend_config()


def _ref_linear_ce(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    ignore_index: int = -100,
    z_loss_weight: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    h = hidden.detach().float().requires_grad_(True)
    w = weight.detach().float().requires_grad_(True)
    logits = F.linear(h, w)
    valid = targets != ignore_index
    ce = F.cross_entropy(logits, targets, ignore_index=ignore_index, reduction="mean")
    if z_loss_weight > 0.0 and valid.any():
        lse = torch.logsumexp(logits[valid], dim=-1)
        loss = ce + z_loss_weight * lse.pow(2).mean()
    else:
        loss = ce
    loss.backward()
    return loss.detach(), h.grad.detach(), w.grad.detach()


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.parametrize("z_loss_weight", [0.0, 1e-4])
def test_fused_chunked_linear_ce_fwd_bwd_parity(z_loss_weight: float) -> None:
    device = require_cuda()
    require_triton()

    from speed.loss.fused_chunked_ce import (
        fused_chunked_linear_cross_entropy,
        get_fused_chunked_ce_stats,
    )

    torch.manual_seed(11)
    N, D, V = 384, 128, 1024
    hidden = torch.randn(N, D, device=device, dtype=torch.bfloat16) * 0.5
    weight = torch.randn(V, D, device=device, dtype=torch.bfloat16) * 0.1
    targets = torch.randint(0, V, (N,), device=device, dtype=torch.long)
    targets[::17] = -100

    loss_ref, dh_ref, dw_ref = _ref_linear_ce(
        hidden, weight, targets, ignore_index=-100, z_loss_weight=z_loss_weight
    )

    h_in = hidden.detach().clone().requires_grad_(True)
    w_in = weight.detach().clone().requires_grad_(True)
    loss_out = fused_chunked_linear_cross_entropy(
        h_in,
        w_in,
        targets,
        chunk_size=128,
        ignore_index=-100,
        z_loss_weight=z_loss_weight,
    )
    loss_out.backward()

    stats = get_fused_chunked_ce_stats()
    assert isinstance(stats, dict)

    assert_parity(loss_out.unsqueeze(0), loss_ref.unsqueeze(0), atol=1e-2, rtol=1e-2, min_cos=0.9999, name="ce_loss")
    assert_parity(h_in.grad, dh_ref, atol=2e-2, rtol=2e-2, min_cos=0.998, name="ce_dh")
    assert_parity(w_in.grad, dw_ref, atol=2e-2, rtol=2e-2, min_cos=0.998, name="ce_dw")


@pytest.mark.gpu
@pytest.mark.triton
def test_fused_chunked_main_mtp_ce_parity() -> None:
    device = require_cuda()
    require_triton()

    from speed.loss.fused_chunked_ce import fused_chunked_main_mtp_linear_cross_entropy

    torch.manual_seed(29)
    N, D, V = 256, 128, 1024
    h_main = torch.randn(N, D, device=device, dtype=torch.bfloat16) * 0.5
    h_mtp = torch.randn(N, D, device=device, dtype=torch.bfloat16) * 0.5
    weight = torch.randn(V, D, device=device, dtype=torch.bfloat16) * 0.1
    t_main = torch.randint(0, V, (N,), device=device, dtype=torch.long)
    t_mtp = torch.randint(0, V, (N,), device=device, dtype=torch.long)
    t_main[:8] = -100
    t_mtp[-8:] = -100
    mtp_weight = 0.3

    # Reference FP32
    hm_ref = h_main.detach().float().requires_grad_(True)
    hp_ref = h_mtp.detach().float().requires_grad_(True)
    w_ref = weight.detach().float().requires_grad_(True)
    l_main_ref = F.cross_entropy(F.linear(hm_ref, w_ref), t_main, ignore_index=-100)
    l_mtp_ref = F.cross_entropy(F.linear(hp_ref, w_ref), t_mtp, ignore_index=-100)
    total_ref = l_main_ref + mtp_weight * l_mtp_ref
    total_ref.backward()

    hm_in = h_main.detach().clone().requires_grad_(True)
    hp_in = h_mtp.detach().clone().requires_grad_(True)
    w_in = weight.detach().clone().requires_grad_(True)
    l_main, l_mtp = fused_chunked_main_mtp_linear_cross_entropy(
        hm_in,
        hp_in,
        w_in,
        t_main,
        t_mtp,
        chunk_size=128,
        ignore_index=-100,
    )
    total = l_main + mtp_weight * l_mtp
    total.backward()

    assert_parity(l_main.unsqueeze(0), l_main_ref.unsqueeze(0), atol=1e-2, rtol=1e-2, min_cos=0.9999, name="mtp_l_main")
    assert_parity(l_mtp.unsqueeze(0), l_mtp_ref.unsqueeze(0), atol=1e-2, rtol=1e-2, min_cos=0.9999, name="mtp_l_mtp")
    assert_parity(hm_in.grad, hm_ref.grad, atol=2e-2, rtol=2e-2, min_cos=0.998, name="mtp_dhm")
    assert_parity(hp_in.grad, hp_ref.grad, atol=2e-2, rtol=2e-2, min_cos=0.998, name="mtp_dhp")
    assert_parity(w_in.grad, w_ref.grad, atol=3e-2, rtol=3e-2, min_cos=0.998, name="mtp_dw")


@pytest.mark.gpu
@pytest.mark.triton
def test_linear_ce_safe_chunked_and_eager_parity() -> None:
    device = require_cuda()
    require_triton()

    from speed.loss.linear_ce import (
        compute_lm_loss_eager,
        safe_chunked_linear_cross_entropy,
    )

    torch.manual_seed(53)
    B, T, D, V = 2, 96, 128, 1024
    hidden = torch.randn(B, T, D, device=device, dtype=torch.bfloat16) * 0.5
    weight = torch.randn(V, D, device=device, dtype=torch.bfloat16) * 0.1
    targets = torch.randint(0, V, (B, T), device=device, dtype=torch.long)

    loss_ref, dh_ref, dw_ref = _ref_linear_ce(
        hidden.view(-1, D), weight, targets.view(-1), ignore_index=-100, z_loss_weight=0.0
    )

    # 1. safe_chunked_linear_cross_entropy
    h1 = hidden.view(-1, D).detach().clone().requires_grad_(True)
    w1 = weight.detach().clone().requires_grad_(True)
    l1 = safe_chunked_linear_cross_entropy(h1, w1, targets.view(-1), chunk_size=64)
    l1.backward()
    assert_parity(l1.unsqueeze(0), loss_ref.unsqueeze(0), atol=1e-2, rtol=1e-2, min_cos=0.9999, name="safe_ce_loss")
    assert_parity(h1.grad, dh_ref, atol=2e-2, rtol=2e-2, min_cos=0.998, name="safe_ce_dh")
    assert_parity(w1.grad, dw_ref, atol=2e-2, rtol=2e-2, min_cos=0.998, name="safe_ce_dw")

    # 2. compute_lm_loss_eager
    h2 = hidden.detach().clone().requires_grad_(True)
    w2 = weight.detach().clone().requires_grad_(True)
    l2 = compute_lm_loss_eager(h2, w2, targets, ignore_index=-100)
    l2.backward()
    assert_parity(l2.unsqueeze(0), loss_ref.unsqueeze(0), atol=1e-2, rtol=1e-2, min_cos=0.9999, name="eager_ce_loss")
    assert_parity(h2.grad.view(-1, D), dh_ref, atol=2e-2, rtol=2e-2, min_cos=0.998, name="eager_ce_dh")
    assert_parity(w2.grad, dw_ref, atol=2e-2, rtol=2e-2, min_cos=0.998, name="eager_ce_dw")
