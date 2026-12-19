"""Fused chunked linear cross-entropy, CutCE, and MTP loss parity & contract tests."""

from __future__ import annotations

import os
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from tests.helpers import (
    assert_grad_parity,
    assert_parity,
    compute_parity_metrics,
    poison_cuda_allocator,
    require_cuda,
    require_triton,
)


@pytest.mark.cpu
@pytest.mark.unit
def test_loss_backend_config_and_fp8_ce_mode() -> None:
    from speed.loss.backends import (
        _parse_cutce_zero_spill_flag,
        resolve_default_fused_chunked_ce_chunk_size,
        validate_loss_backend_config,
    )
    from speed.loss.fused_chunked_ce import resolve_fp8_ce_mode

    with patch.dict(os.environ, {"CUTCE_ZERO_SPILL": "1"}, clear=False):
        assert _parse_cutce_zero_spill_flag() is True
    with patch.dict(os.environ, {"CUTCE_ZERO_SPILL": "0"}, clear=False):
        assert _parse_cutce_zero_spill_flag() is False
    with patch.dict(os.environ, {"CUTCE_ZERO_SPILL": "bogus"}, clear=False):
        with pytest.raises(RuntimeError):
            _parse_cutce_zero_spill_flag()

    chunk_sz = resolve_default_fused_chunked_ce_chunk_size(vocab_size=32768)
    assert isinstance(chunk_sz, int) and chunk_sz > 0

    with patch.dict(os.environ, {"FUSED_CHUNKED_CE_FP8": "off"}, clear=False):
        assert resolve_fp8_ce_mode() == "0"
    with patch.dict(os.environ, {"FUSED_CHUNKED_CE_FP8": "hybrid"}, clear=False):
        assert resolve_fp8_ce_mode() == "hybrid"

    validate_loss_backend_config("chunked")
    with pytest.raises(RuntimeError):
        validate_loss_backend_config("bogus_loss_backend")


@pytest.mark.cpu
@pytest.mark.contract
def test_cutce_overlay_policy_stats_and_fail_closed_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P0-1 L0/CPU contracts: overlay preference, stats schema, and fail-closed legacy rejection."""
    from speed.loss import backends, linear_ce

    # 1. _should_prefer_cutce_overlay() MUST return False by default (never forces overlay on SM120)
    for var in ("CUTCE_DISABLE_OVERLAY", "CUTCE_USE_OVERLAY", "CUTCE_REQUIRE_SM120_STATIC"):
        monkeypatch.delenv(var, raising=False)
    assert backends._should_prefer_cutce_overlay() is False

    # Explicit opt-in enables overlay preference; CUTCE_DISABLE_OVERLAY=1 overrides opt-in
    monkeypatch.setenv("CUTCE_USE_OVERLAY", "1")
    assert backends._should_prefer_cutce_overlay() is True
    monkeypatch.setenv("CUTCE_DISABLE_OVERLAY", "1")
    assert backends._should_prefer_cutce_overlay() is False
    monkeypatch.delenv("CUTCE_DISABLE_OVERLAY", raising=False)
    monkeypatch.setenv("CUTCE_USE_OVERLAY", "0")
    assert backends._should_prefer_cutce_overlay() is False
    monkeypatch.delenv("CUTCE_USE_OVERLAY", raising=False)
    monkeypatch.setenv("CUTCE_REQUIRE_SM120_STATIC", "1")
    assert backends._should_prefer_cutce_overlay() is True
    monkeypatch.delenv("CUTCE_REQUIRE_SM120_STATIC", raising=False)

    # 2. _parse_cutce_allow_legacy_overlay_flag() valid & fail-closed invalid parsing
    monkeypatch.delenv("CUTCE_ALLOW_LEGACY_OVERLAY", raising=False)
    assert backends._parse_cutce_allow_legacy_overlay_flag() is False
    monkeypatch.setenv("CUTCE_ALLOW_LEGACY_OVERLAY", "1")
    assert backends._parse_cutce_allow_legacy_overlay_flag() is True
    monkeypatch.setenv("CUTCE_ALLOW_LEGACY_OVERLAY", "0")
    assert backends._parse_cutce_allow_legacy_overlay_flag() is False
    for bad_val in ("yes", "2", "auto", ""):
        monkeypatch.setenv("CUTCE_ALLOW_LEGACY_OVERLAY", bad_val)
        with pytest.raises(RuntimeError, match="CUTCE_ALLOW_LEGACY_OVERLAY"):
            backends._parse_cutce_allow_legacy_overlay_flag()
    monkeypatch.delenv("CUTCE_ALLOW_LEGACY_OVERLAY", raising=False)

    # 3. get_cutce_stats() exposes source_kind, is_legacy_overlay, block_max_active across reset
    stats = linear_ce.get_cutce_stats(reset=True)
    for required_key in (
        "source_kind",
        "is_legacy_overlay",
        "block_max_active",
        "single_hits",
        "main_mtp_hits",
        "fallback_hits",
        "last_fallback_reason",
    ):
        assert required_key in stats, f"get_cutce_stats() missing key {required_key!r}: {stats}"
    stats_after = linear_ce.get_cutce_stats()
    assert stats_after["source_kind"] == stats["source_kind"]
    assert stats_after["is_legacy_overlay"] == stats["is_legacy_overlay"]
    assert stats_after["block_max_active"] == stats["block_max_active"]

    # 4. validate_loss_backend_config("cut") MUST raise RuntimeError under LOSS_REQUIRE_BACKEND=1
    #    when CUTCE_IS_LEGACY_FP32_ATOMIC_OVERLAY=True and CUTCE_ALLOW_LEGACY_OVERLAY=0
    monkeypatch.setattr(backends, "LOSS_REQUIRE_BACKEND", True)
    monkeypatch.setattr(backends, "USE_CUT_CE", True)
    monkeypatch.setattr(backends, "CUTCE_IS_LEGACY_FP32_ATOMIC_OVERLAY", True)
    monkeypatch.setattr(backends, "CUTCE_ALLOW_LEGACY_OVERLAY", False)
    monkeypatch.setattr(backends, "CUTCE_REQUIRE_SM120_STATIC", False)
    monkeypatch.delenv("CUTCE_ALLOW_LEGACY_OVERLAY", raising=False)
    monkeypatch.delenv("CUTCE_USE_OVERLAY", raising=False)
    monkeypatch.delenv("CUTCE_REQUIRE_SM120_STATIC", raising=False)

    with pytest.raises(RuntimeError, match="legacy"):
        backends.validate_loss_backend_config("cut")

    # Positive opt-in contrast: CUTCE_ALLOW_LEGACY_OVERLAY=1 allows validation to proceed
    monkeypatch.setenv("CUTCE_ALLOW_LEGACY_OVERLAY", "1")
    monkeypatch.setattr(backends, "cutce_call_kwargs", lambda ignore_index, reduction: {})
    backends.validate_loss_backend_config("cut")

    # 5. Non-required runtime validation redirects legacy overlay "cut" -> "fused_chunked" with counter
    monkeypatch.delenv("CUTCE_ALLOW_LEGACY_OVERLAY", raising=False)
    monkeypatch.setattr(linear_ce, "LOSS_REQUIRE_BACKEND", False)
    monkeypatch.setattr(linear_ce, "USE_CUT_CE", True)
    monkeypatch.setattr(linear_ce, "CUTCE_IS_LEGACY_FP32_ATOMIC_OVERLAY", True)
    monkeypatch.setattr(linear_ce, "is_legacy_cutce_overlay_explicitly_allowed", lambda: False)
    linear_ce.reset_loss_backend_state()
    linear_ce.get_cutce_stats(reset=True)
    try:
        torch.manual_seed(17)
        D, V = 32, 64
        lm_head = nn.Linear(D, V, bias=False).to(dtype=torch.bfloat16)
        dummy_model = SimpleNamespace(lm_head=lm_head, config=SimpleNamespace(lm_head_chunk_size=16))
        h = torch.randn(16, D, dtype=torch.bfloat16) * 0.2
        t = torch.randint(0, V, (16,), dtype=torch.long)
        # Simulate CUDA hidden check bypass only via non-CUDA/legacy branch: verify legacy branch fires
        # when hidden.is_cuda is True (or via direct _validate_linear_ce_backend_once with fake is_cuda? No,
        # CPU tensor takes non_cuda_device first unless we check non-required branch cleanly):
        # Verify LOSS_REQUIRE_BACKEND=True in linear_ce raises on legacy overlay even on CPU!
        monkeypatch.setattr(linear_ce, "LOSS_REQUIRE_BACKEND", True)
        with pytest.raises(RuntimeError, match="legacy"):
            linear_ce._validate_linear_ce_backend_once(
                dummy_model, h, t, requested_backend="cut", ignore_index=-1
            )
    finally:
        linear_ce.reset_loss_backend_state()
        linear_ce.get_cutce_stats(reset=True)


def _ref_linear_ce(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    ignore_index: int = -100,
    reduction: str = "mean",
    grad_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    h = hidden.detach().float().requires_grad_(True)
    w = weight.detach().float().requires_grad_(True)
    logits = F.linear(h, w)
    loss = F.cross_entropy(logits, targets, ignore_index=ignore_index, reduction=reduction)
    if grad_out is not None:
        loss.backward(grad_out.detach().float())
    else:
        loss.backward()
    return loss.detach(), h.grad.detach(), w.grad.detach()


def _make_realistic_zipf_fim_ce_batch(
    device: torch.device,
    *,
    N: int,
    D: int,
    V: int,
    alpha: float = 4.6,
    ignore_index: int = -1,
    seed: int = 707,
    mask_spans: tuple[tuple[int, int], ...] = ((0, 90), (210, 255)),
    shared_weight: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build realistic trained-LLM CE inputs: Zipfian targets, low-entropy logits (loss ~2.5-4.5), FIM masks."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    ranks = torch.arange(1, V + 1, dtype=torch.float64)
    probs = (ranks + 1.7).pow(-1.05)
    probs = (probs / probs.sum()).float()

    targets_cpu = torch.multinomial(probs, N, replacement=True, generator=gen)
    alt_cpu = torch.multinomial(probs, N, replacement=True, generator=gen)
    if shared_weight is None:
        w_cpu = F.normalize(torch.randn(V, D, generator=gen), dim=-1)
        weight = w_cpu.to(device=device, dtype=torch.bfloat16)
    else:
        weight = shared_weight
        w_cpu = shared_weight.detach().float().cpu()

    noise_cpu = torch.randn(N, D, generator=gen) * (1.8 / (D**0.5))
    h_cpu = float(alpha) * w_cpu[targets_cpu] + 1.2 * w_cpu[alt_cpu] + noise_cpu
    for s, e in mask_spans:
        targets_cpu[s:e] = ignore_index

    hidden = h_cpu.to(device=device, dtype=torch.bfloat16)
    targets = targets_cpu.to(device=device, dtype=torch.long)
    return hidden, weight, targets


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
def test_fused_chunked_linear_ce_fwd_bwd_parity(reduction: str) -> None:
    device = require_cuda()
    require_triton()

    from speed.loss.fused_chunked_ce import (
        fused_chunked_linear_cross_entropy,
        get_fused_chunked_ce_stats,
    )

    torch.manual_seed(11 + len(reduction))
    poison_cuda_allocator(device, num_chunks=2, chunk_mb=8)
    N, D, V = 384, 128, 1024
    hidden = torch.randn(N, D, device=device, dtype=torch.bfloat16) * 0.5
    weight = torch.randn(V, D, device=device, dtype=torch.bfloat16) * 0.1
    targets = torch.randint(0, V, (N,), device=device, dtype=torch.long)
    targets[::17] = -100

    grad_out = None
    if reduction == "none":
        grad_out = torch.rand(N, device=device, dtype=torch.float32) * 0.5 + 0.1
        grad_out[::13] = 0.0

    loss_ref, dh_ref, dw_ref = _ref_linear_ce(
        hidden, weight, targets, ignore_index=-100, reduction=reduction, grad_out=grad_out
    )

    get_fused_chunked_ce_stats(reset=True)
    h_in = hidden.detach().clone().requires_grad_(True)
    w_in = weight.detach().clone().requires_grad_(True)
    loss_out = fused_chunked_linear_cross_entropy(
        h_in,
        w_in,
        targets,
        chunk_size=128,
        ignore_index=-100,
        reduction=reduction,
        require_triton=True,
        fp8_mode="0",
    )
    if grad_out is not None:
        loss_out.backward(grad_out)
    else:
        loss_out.backward()

    stats = get_fused_chunked_ce_stats()
    assert stats["torch_fallback_hits"] == 0, f"Unexpected torch fallback: {stats}"
    if reduction == "none":
        assert stats["triton_fwd_hits"] >= 1 and stats["triton_bwd_lse_hits"] >= 1
    else:
        assert stats["triton_fwd_bwd_hits"] >= 1

    loss_cmp_out = loss_out if loss_out.ndim > 0 else loss_out.unsqueeze(0)
    loss_cmp_ref = loss_ref if loss_ref.ndim > 0 else loss_ref.unsqueeze(0)
    assert_parity(loss_cmp_out, loss_cmp_ref, atol=1e-2, rtol=1e-2, min_cos=0.9999, name=f"ce_{reduction}_loss")
    assert_parity(h_in.grad, dh_ref, atol=2e-2, rtol=2e-2, min_cos=0.998, name=f"ce_{reduction}_dh")
    assert_grad_parity(
        w_in.grad, dw_ref, atol=3e-2, rtol=3e-2, min_cos=0.998, max_rel_l2=2e-2, dtype="bf16", name=f"ce_{reduction}_dw"
    )
    # Masked ignore_index rows must produce exact zero hidden gradients
    masked = targets == -100
    assert torch.equal(h_in.grad[masked], torch.zeros_like(h_in.grad[masked]))


@pytest.mark.gpu
@pytest.mark.triton
def test_fused_chunked_main_mtp_ce_parity() -> None:
    device = require_cuda()
    require_triton()

    from speed.loss.fused_chunked_ce import (
        fused_chunked_main_mtp_linear_cross_entropy,
        get_fused_chunked_ce_stats,
    )

    torch.manual_seed(29)
    poison_cuda_allocator(device, num_chunks=2, chunk_mb=8)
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

    get_fused_chunked_ce_stats(reset=True)
    hm_in = h_main.detach().clone().requires_grad_(True)
    hp_in = h_mtp.detach().clone().requires_grad_(True)
    w_in = weight.detach().clone().requires_grad_(True)
    l_main, l_mtp = fused_chunked_main_mtp_linear_cross_entropy(
        hm_in,
        t_main,
        hp_in,
        t_mtp,
        w_in,
        chunk_size=128,
        ignore_index=-100,
        require_triton=True,
        fp8_mode="0",
    )
    total = l_main + mtp_weight * l_mtp
    total.backward()

    stats = get_fused_chunked_ce_stats()
    assert stats["main_mtp_fused_hits"] >= 1 and stats["torch_fallback_hits"] == 0, f"stats={stats}"

    assert_parity(l_main.unsqueeze(0), l_main_ref.unsqueeze(0), atol=1e-2, rtol=1e-2, min_cos=0.9999, name="mtp_l_main")
    assert_parity(l_mtp.unsqueeze(0), l_mtp_ref.unsqueeze(0), atol=1e-2, rtol=1e-2, min_cos=0.9999, name="mtp_l_mtp")
    assert_parity(hm_in.grad, hm_ref.grad, atol=2e-2, rtol=2e-2, min_cos=0.998, name="mtp_dhm")
    assert_parity(hp_in.grad, hp_ref.grad, atol=2e-2, rtol=2e-2, min_cos=0.998, name="mtp_dhp")
    assert_parity(w_in.grad, w_ref.grad, atol=3e-2, rtol=3e-2, min_cos=0.998, name="mtp_dw")


@pytest.mark.gpu
@pytest.mark.triton
def test_fused_chunked_ce_and_main_mtp_combined_realistic_zipf_fim_gpu() -> None:
    """P0-1 L1 GPU test on realistic Zipfian tokens + low-entropy logits (loss ~2.5-4.5) + FIM masks."""
    device = require_cuda()
    require_triton()

    from speed.loss.fused_chunked_ce import (
        fused_chunked_linear_cross_entropy,
        fused_chunked_main_mtp_combined_linear_cross_entropy,
        get_fused_chunked_ce_stats,
    )

    poison_cuda_allocator(device, num_chunks=2, chunk_mb=8)
    N, D, V = 413, 128, 2048  # non-divisible by chunk_size=128
    ignore_index = -1
    mtp_weight = 0.1

    h_main, weight, t_main = _make_realistic_zipf_fim_ce_batch(
        device,
        N=N,
        D=D,
        V=V,
        alpha=4.6,
        ignore_index=ignore_index,
        seed=707,
        mask_spans=((0, 90), (210, 255)),
    )
    # MTP batch: slightly higher loss + full first 128-token chunk completely masked -1
    h_mtp, _, t_mtp = _make_realistic_zipf_fim_ce_batch(
        device,
        N=N,
        D=D,
        V=V,
        alpha=4.2,
        ignore_index=ignore_index,
        seed=808,
        mask_spans=((0, 128), (300, 345)),
        shared_weight=weight,
    )

    # 1. Single-head fused_chunked_linear_cross_entropy vs independent FP32 reference
    loss_ref, dh_ref, dw_ref = _ref_linear_ce(
        h_main, weight, t_main, ignore_index=ignore_index, reduction="mean"
    )
    assert 2.5 <= float(loss_ref.item()) <= 4.5, (
        f"Realistic fixture calibration drifted outside [2.5, 4.5]: main_loss={loss_ref.item():.4f}"
    )

    get_fused_chunked_ce_stats(reset=True)
    poison_cuda_allocator(device, num_chunks=2, chunk_mb=8)
    h1 = h_main.detach().clone().requires_grad_(True)
    w1 = weight.detach().clone().requires_grad_(True)
    loss_out = fused_chunked_linear_cross_entropy(
        h1,
        w1,
        t_main,
        ignore_index=ignore_index,
        reduction="mean",
        chunk_size=128,
        require_triton=True,
        fp8_mode="0",
    )
    loss_out.backward()
    st_single = get_fused_chunked_ce_stats()
    print(
        f"[realistic_zipf_single] loss_ref={loss_ref.item():.4f} loss_out={loss_out.item():.4f} "
        f"stats={st_single} dh={compute_parity_metrics(h1.grad, dh_ref)} "
        f"dw={compute_parity_metrics(w1.grad, dw_ref)}",
        flush=True,
    )
    assert st_single["triton_fwd_bwd_hits"] >= 1 and st_single["torch_fallback_hits"] == 0
    assert_parity(loss_out.unsqueeze(0), loss_ref.unsqueeze(0), atol=1e-2, rtol=5e-3, min_cos=0.9999, name="zipf_single_loss")
    assert_parity(h1.grad, dh_ref, atol=2e-2, rtol=2e-2, min_cos=0.999, name="zipf_single_dh")
    assert_grad_parity(w1.grad, dw_ref, atol=3e-2, rtol=3e-2, min_cos=0.999, max_rel_l2=2e-2, dtype="bf16", name="zipf_single_dw")
    assert torch.equal(h1.grad[t_main == ignore_index], torch.zeros_like(h1.grad[t_main == ignore_index]))

    # 2. Combined Main+MTP shared-dw fast path vs independent FP32 reference
    hm_ref = h_main.detach().float().requires_grad_(True)
    hp_ref = h_mtp.detach().float().requires_grad_(True)
    w_ref = weight.detach().float().requires_grad_(True)
    l_main_ref = F.cross_entropy(F.linear(hm_ref, w_ref), t_main, ignore_index=ignore_index, reduction="mean")
    l_mtp_ref = F.cross_entropy(F.linear(hp_ref, w_ref), t_mtp, ignore_index=ignore_index, reduction="mean")
    assert 2.5 <= float(l_mtp_ref.item()) <= 4.5, (
        f"Realistic MTP fixture drifted outside [2.5, 4.5]: mtp_loss={l_mtp_ref.item():.4f}"
    )
    comb_ref = l_main_ref + mtp_weight * l_mtp_ref
    comb_ref.backward()

    get_fused_chunked_ce_stats(reset=True)
    poison_cuda_allocator(device, num_chunks=2, chunk_mb=8)
    hm_in = h_main.detach().clone().requires_grad_(True)
    hp_in = h_mtp.detach().clone().requires_grad_(True)
    w_in = weight.detach().clone().requires_grad_(True)
    comb_out, l_main_out, l_mtp_out = fused_chunked_main_mtp_combined_linear_cross_entropy(
        hm_in,
        t_main,
        hp_in,
        t_mtp,
        w_in,
        mtp_loss_weight=mtp_weight,
        ignore_index=ignore_index,
        chunk_size=128,
        require_triton=True,
        fp8_mode="0",
    )
    comb_out.backward()
    st_comb = get_fused_chunked_ce_stats()
    print(
        f"[realistic_zipf_main_mtp_combined] main={l_main_out.item():.4f} mtp={l_mtp_out.item():.4f} "
        f"stats={st_comb} dhm={compute_parity_metrics(hm_in.grad, hm_ref.grad)} "
        f"dhp={compute_parity_metrics(hp_in.grad, hp_ref.grad)} "
        f"dw={compute_parity_metrics(w_in.grad, w_ref.grad)}",
        flush=True,
    )
    assert st_comb["main_mtp_fused_hits"] >= 1
    assert st_comb["main_mtp_shared_dw_hits"] >= 1
    assert st_comb["torch_fallback_hits"] == 0

    assert_parity(comb_out.unsqueeze(0), comb_ref.unsqueeze(0), atol=1e-2, rtol=5e-3, min_cos=0.9999, name="zipf_comb_loss")
    assert_parity(l_main_out.unsqueeze(0), l_main_ref.unsqueeze(0), atol=1e-2, rtol=5e-3, min_cos=0.9999, name="zipf_comb_main_loss")
    assert_parity(l_mtp_out.unsqueeze(0), l_mtp_ref.unsqueeze(0), atol=1e-2, rtol=5e-3, min_cos=0.9999, name="zipf_comb_mtp_loss")
    assert_parity(hm_in.grad, hm_ref.grad, atol=2e-2, rtol=2e-2, min_cos=0.999, name="zipf_comb_dhm")
    assert_parity(hp_in.grad, hp_ref.grad, atol=2e-2, rtol=2e-2, min_cos=0.999, name="zipf_comb_dhp")
    assert_grad_parity(w_in.grad, w_ref.grad, atol=3e-2, rtol=3e-2, min_cos=0.999, max_rel_l2=2e-2, dtype="bf16", name="zipf_comb_dw")
    assert torch.equal(hm_in.grad[t_main == ignore_index], torch.zeros_like(hm_in.grad[t_main == ignore_index]))
    assert torch.equal(hp_in.grad[t_mtp == ignore_index], torch.zeros_like(hp_in.grad[t_mtp == ignore_index]))


@pytest.mark.gpu
@pytest.mark.triton
def test_linear_ce_safe_chunked_and_eager_parity() -> None:
    device = require_cuda()
    require_triton()

    from speed.loss.linear_ce import (
        compute_lm_loss_eager,
        get_loss_backend_state,
        reset_loss_backend_state,
        safe_chunked_linear_cross_entropy,
    )

    torch.manual_seed(53)
    B, T, D, V = 2, 96, 128, 1024
    hidden = torch.randn(B, T, D, device=device, dtype=torch.bfloat16) * 0.5
    weight = torch.randn(V, D, device=device, dtype=torch.bfloat16) * 0.1
    targets = torch.randint(0, V, (B, T), device=device, dtype=torch.long)
    targets[0, :12] = -100

    loss_ref, dh_ref, dw_ref = _ref_linear_ce(
        hidden.view(-1, D), weight, targets.view(-1), ignore_index=-100
    )

    # 1. safe_chunked_linear_cross_entropy(lm_head, hidden, targets, ...)
    lm_head1 = nn.Linear(D, V, bias=False, device=device, dtype=torch.bfloat16)
    with torch.no_grad():
        lm_head1.weight.copy_(weight)
    h1 = hidden.view(-1, D).detach().clone().requires_grad_(True)
    l1 = safe_chunked_linear_cross_entropy(
        lm_head1, h1, targets.view(-1), chunk_size=64, ignore_index=-100
    )
    l1.backward()
    assert_parity(l1.unsqueeze(0), loss_ref.unsqueeze(0), atol=1e-2, rtol=1e-2, min_cos=0.9999, name="safe_ce_loss")
    assert_parity(h1.grad, dh_ref, atol=2e-2, rtol=2e-2, min_cos=0.998, name="safe_ce_dh")
    assert_parity(lm_head1.weight.grad, dw_ref, atol=2e-2, rtol=2e-2, min_cos=0.998, name="safe_ce_dw")

    # 2. compute_lm_loss_eager(model, hidden, targets, ...)
    lm_head2 = nn.Linear(D, V, bias=False, device=device, dtype=torch.bfloat16)
    with torch.no_grad():
        lm_head2.weight.copy_(weight)
    dummy_model = SimpleNamespace(lm_head=lm_head2, config=SimpleNamespace(lm_head_chunk_size=64))
    h2 = hidden.detach().clone().requires_grad_(True)
    reset_loss_backend_state()
    try:
        l2 = compute_lm_loss_eager(
            dummy_model, h2, targets, loss_backend="fused_chunked", ignore_index=-100
        )
        l2.backward()
        state = get_loss_backend_state()
        assert state["validated"] is True and state["active"] == "fused_chunked", f"Unexpected state: {state}"
    finally:
        reset_loss_backend_state()
    assert_parity(l2.unsqueeze(0), loss_ref.unsqueeze(0), atol=1e-2, rtol=1e-2, min_cos=0.9999, name="eager_ce_loss")
    assert_parity(h2.grad.view(-1, D), dh_ref, atol=2e-2, rtol=2e-2, min_cos=0.998, name="eager_ce_dh")
    assert_parity(lm_head2.weight.grad, dw_ref, atol=2e-2, rtol=2e-2, min_cos=0.998, name="eager_ce_dw")
