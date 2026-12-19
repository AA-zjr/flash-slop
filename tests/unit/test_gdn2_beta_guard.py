"""Unit tests for GDN-2 β-Guard mathematical accuracy, stability, and gradients."""
from __future__ import annotations

import math

import pytest
import torch

from speed.gdn2.native import gdn2_apply_beta_guard, gdn2_recurrent_reference
from tests.helpers import assert_grad_parity


def _erase_spectral_norm_exact(b: torch.Tensor, k_unit: torch.Tensor) -> torch.Tensor:
    """Compute exact ||I - k (b * k)^T||_2 via SVD for every (..., K) vector."""
    eye = torch.eye(k_unit.shape[-1], dtype=k_unit.dtype, device=k_unit.device)
    a = b * k_unit
    A = eye - k_unit.unsqueeze(-1) * a.unsqueeze(-2)
    return torch.linalg.matrix_norm(A, ord=2)


def _transition_spectral_norm_exact(
    b: torch.Tensor, k_unit: torch.Tensor, g: torch.Tensor
) -> torch.Tensor:
    """Compute exact ||(I - k (b * k)^T) Diag(exp(g))||_2 via SVD."""
    eye = torch.eye(k_unit.shape[-1], dtype=k_unit.dtype, device=k_unit.device)
    a = b * k_unit
    A = eye - k_unit.unsqueeze(-1) * a.unsqueeze(-2)
    M = A * g.exp().unsqueeze(-2)
    return torch.linalg.matrix_norm(M, ord=2)


@pytest.mark.cpu
def test_beta_guard_enforces_non_expansive_transition_and_exact_tightness() -> None:
    torch.manual_seed(2026)
    B, T, H, K = 2, 16, 4, 32

    k = torch.randn(B, T, H, K, dtype=torch.float64)
    k = k / k.norm(dim=-1, keepdim=True)
    # High-contrast channel erase gates to trigger heavy asymmetric shear.
    b = torch.sigmoid(torch.randn(B, T, H, K, dtype=torch.float64) * 5.0)
    # Weak decay (d_max close to 1) where vanilla GDN-2 has ||M_t||_2 > 1.
    g = -torch.rand(B, T, H, K, dtype=torch.float64) * 0.05 - 1e-4

    raw_norms = _transition_spectral_norm_exact(b, k, g)
    assert (raw_norms > 1.0).any(), "Test setup should produce expanding vanilla transitions"

    b_guarded = gdn2_apply_beta_guard(b, k, g, qk_l2normed=True, margin=1.0, eps=1e-12)

    # 1. Exact spectral norm of M_t = A_t(b_guarded) D_t must be <= 1 everywhere.
    guarded_norms = _transition_spectral_norm_exact(b_guarded, k, g)
    assert float(guarded_norms.max()) <= 1.0 + 1e-7

    # 2. Exact upper bound tightness: ||A_t(b_guarded)||_2 * d_max == 1.0 on shrunk tokens.
    d_max = g.amax(dim=-1).exp()
    a_norms_raw = _erase_spectral_norm_exact(b, k)
    a_norms_guarded = _erase_spectral_norm_exact(b_guarded, k)
    shrunk_mask = (a_norms_raw * d_max) > (1.0 + 1e-6)
    assert shrunk_mask.any(), "Expected at least some tokens to be shrunk by β-Guard"
    torch.testing.assert_close(
        (a_norms_guarded * d_max)[shrunk_mask],
        torch.ones_like(d_max[shrunk_mask]),
        rtol=1e-6,
        atol=1e-6,
    )

    # 3. Unshrunk tokens must remain untouched (exact identity).
    untouched_mask = (a_norms_raw * d_max) < (1.0 - 1e-6)
    if untouched_mask.any():
        torch.testing.assert_close(
            b_guarded[untouched_mask], b[untouched_mask], rtol=1e-10, atol=1e-10
        )


@pytest.mark.cpu
def test_beta_guard_preserves_key_weighted_mean_and_bounds() -> None:
    torch.manual_seed(42)
    B, T, H, K = 2, 12, 4, 64

    k = torch.randn(B, T, H, K, dtype=torch.float32)
    k_unit = k * torch.rsqrt((k * k).sum(dim=-1, keepdim=True) + 1e-6)
    b = torch.sigmoid(torch.randn(B, T, H, K, dtype=torch.float32) * 4.0)
    g = -torch.rand(B, T, H, K, dtype=torch.float32) * 0.02

    b_g = gdn2_apply_beta_guard(b, k, g, qk_l2normed=False)

    # Key-weighted mean mu = sum_i b_i k_i^2 is strictly preserved.
    mu_before = (b * k_unit * k_unit).sum(dim=-1)
    mu_after = (b_g * k_unit * k_unit).sum(dim=-1)
    torch.testing.assert_close(mu_after, mu_before, rtol=1e-5, atol=1e-5)

    # b_guarded stays strictly within [0, 1] (convex combination of b and mu).
    assert float(b_g.min()) >= 0.0
    assert float(b_g.max()) <= 1.0

    # When g_max == 0 (d_max == 1), shear must collapse to 0 -> b_guarded == mu.
    g_zero = torch.zeros_like(g)
    b_zero = gdn2_apply_beta_guard(b, k_unit, g_zero, qk_l2normed=True)
    torch.testing.assert_close(
        b_zero, mu_before.unsqueeze(-1).expand_as(b_zero), rtol=1e-5, atol=1e-5
    )


@pytest.mark.cpu
def test_beta_guard_prevents_corollary_3_2_exponential_explosion() -> None:
    """Reproduce arXiv:2611.34051 Appendix A.2 adversarial sequence (d=0.99, no writes after t=0)."""
    T = 400
    d_val = 0.99
    g_val = math.log(d_val)
    inv_sqrt5 = 1.0 / math.sqrt(5.0)

    k_a = torch.tensor([2.0 * inv_sqrt5, 1.0 * inv_sqrt5], dtype=torch.float32)
    b_a = torch.tensor([0.2, 0.8], dtype=torch.float32)
    k_b = torch.tensor([1.0 * inv_sqrt5, 2.0 * inv_sqrt5], dtype=torch.float32)
    b_b = torch.tensor([0.8, 0.2], dtype=torch.float32)

    s1 = torch.tensor([7.0, -(1.0 + 5.0 * math.sqrt(2.0))], dtype=torch.float32)
    s1 = s1 / s1.norm()

    k = torch.zeros(1, T, 1, 2, dtype=torch.float32)
    b = torch.zeros(1, T, 1, 2, dtype=torch.float32)
    v = torch.zeros(1, T, 1, 2, dtype=torch.float32)
    w = torch.full((1, T, 1, 2), 0.5, dtype=torch.float32)
    g = torch.full((1, T, 1, 2), g_val, dtype=torch.float32)
    q = torch.ones(1, T, 1, 2, dtype=torch.float32)

    # First token writes unit-norm S1; all subsequent tokens have v_t = 0.
    k[0, 0, 0] = s1
    b[0, 0, 0] = 0.5
    v[0, 0, 0, 0] = 2.0

    for t in range(1, T):
        if (t % 2) == 1:
            k[0, t, 0] = k_a
            b[0, t, 0] = b_a
        else:
            k[0, t, 0] = k_b
            b[0, t, 0] = b_b

    _, state_vanilla = gdn2_recurrent_reference(
        q, k, v, g, b, w, output_final_state=True, qk_l2normed=True
    )
    vanilla_norm = float(state_vanilla.norm())
    assert vanilla_norm > 1e5, f"Expected vanilla GDN-2 explosion, got {vanilla_norm}"

    b_guarded = gdn2_apply_beta_guard(b, k, g, qk_l2normed=True)
    _, state_guarded = gdn2_recurrent_reference(
        q, k, v, g, b_guarded, w, output_final_state=True, qk_l2normed=True
    )
    guarded_norm = float(state_guarded.norm())
    assert math.isfinite(guarded_norm)
    assert guarded_norm <= 1.0 + 1e-4, f"Expected non-expansive state <= 1.0, got {guarded_norm}"


@pytest.mark.cpu
def test_beta_guard_gradcheck_and_edge_case_finite_grads() -> None:
    torch.manual_seed(7)

    # 1. FP64 gradcheck across both shrunk (weak decay) and unshrunk (strong decay) tokens.
    k_raw = torch.randn(1, 4, 2, 8, dtype=torch.float64, requires_grad=True)
    b_logits = (torch.randn(1, 4, 2, 8, dtype=torch.float64) * 3.0).requires_grad_(True)
    # Distinct channel values so amax(dim=-1) is strictly differentiable (no tie kink).
    g_base = torch.tensor(
        [
            [
                [-0.01, -0.02],   # weak decay -> shrunk
                [-1.50, -2.00],   # strong decay -> unshrunk
                [-0.005, -0.50],  # mixed
                [-0.03, -3.00],   # mixed
            ]
        ],
        dtype=torch.float64,
    ).unsqueeze(-1)
    offsets = -torch.linspace(0.0, 0.07, 8, dtype=torch.float64).view(1, 1, 1, 8)
    g_raw = (g_base + offsets).clone().detach().requires_grad_(True)

    def _fn(b_l: torch.Tensor, k_in: torch.Tensor, g_in: torch.Tensor) -> torch.Tensor:
        return gdn2_apply_beta_guard(torch.sigmoid(b_l), k_in, g_in, qk_l2normed=False, eps=1e-6)

    assert torch.autograd.gradcheck(_fn, (b_logits, k_raw, g_raw), eps=1e-6, atol=1e-4, rtol=1e-3)

    # 2. Edge cases: zero shear (uniform b), g == 0, and BF16 dtype preservation.
    for dtype in (torch.float32, torch.bfloat16):
        k_e = torch.randn(1, 3, 2, 16, dtype=dtype, requires_grad=True)
        b_e = torch.full((1, 3, 2, 16), 0.5, dtype=dtype, requires_grad=True)
        g_e = torch.zeros(1, 3, 2, 16, dtype=dtype, requires_grad=True)
        out = gdn2_apply_beta_guard(b_e, k_e, g_e, qk_l2normed=False)
        assert out.dtype == dtype
        out.sum().backward()
        for name, grad in (("b", b_e.grad), ("k", k_e.grad), ("g", g_e.grad)):
            assert grad is not None
            assert torch.isfinite(grad).all(), f"Non-finite gradient for {name} in {dtype}"


@pytest.mark.cpu
def test_beta_guard_margin_and_validation() -> None:
    torch.manual_seed(99)
    k = torch.randn(1, 8, 2, 16, dtype=torch.float64)
    k = k / k.norm(dim=-1, keepdim=True)
    b = torch.sigmoid(torch.randn(1, 8, 2, 16, dtype=torch.float64) * 5.0)
    g = -torch.rand(1, 8, 2, 16, dtype=torch.float64) * 0.05 - 1e-3

    b_strict = gdn2_apply_beta_guard(b, k, g, qk_l2normed=True, margin=0.95)
    norms_strict = _transition_spectral_norm_exact(b_strict, k, g)
    assert float(norms_strict.max()) < 1.0

    with pytest.raises(ValueError, match="margin"):
        gdn2_apply_beta_guard(b, k, g, margin=1.5)
    with pytest.raises(ValueError, match="margin"):
        gdn2_apply_beta_guard(b, k, g, margin=0.0)
    with pytest.raises(ValueError, match="eps"):
        gdn2_apply_beta_guard(b, k, g, eps=0.0)


def _make_gdn2_test_cfg(
    *,
    bw_rank: int = 0,
    beta_guard: bool = True,
    beta_guard_margin: float = 0.98,
    allow_neg_eigval: bool = False,
):
    from speed.model.config import GPTConfig

    cfg = GPTConfig()
    for attr, val in (
        ("n_layer", 4),
        ("n_embd", 64),
        ("n_head", 2),
        ("block_size", 32),
        ("kimi_linear_enabled", True),
        ("kda_to_mla_ratio", 3),
        ("kda_mixer", "gdn2"),
        ("gdn2_head_dim", 16),
        ("gdn2_expand_v", 2.0),
        ("gdn2_num_v_heads", 2),
        ("gdn2_bw_rank", bw_rank),
        ("gdn2_short_conv_kernel_size", 4),
        ("gdn2_use_short_conv", True),
        ("gdn2_allow_neg_eigval", allow_neg_eigval),
        ("gdn2_safe_gate", True),
        ("gdn2_gate_lower_bound", -5.0),
        ("gdn2_beta_guard", beta_guard),
        ("gdn2_beta_guard_margin", beta_guard_margin),
        ("gdn2_fused", True),
        ("gdn2_fuse_in_norm", False),
        ("fuse_rmsnorm", False),
        ("fp8_enabled", False),
        ("sm120_fp4_enabled", False),
        ("loop_steps", 1),
        ("activation_checkpoint_mode", "off"),
        ("kda_block_checkpoint", False),
        ("mla_kv_rank", 32),
        ("mla_q_rank", 32),
        ("mla_qk_nope_head_dim", 16),
        ("mla_qk_rope_head_dim", 16),
        ("mla_v_head_dim", 32),
        ("mla_use_nope", True),
        ("landmark_enabled", False),
        ("gated_attention_enabled", False),
        ("hisa_enabled", False),
        ("bias", False),
    ):
        setattr(cfg, attr, val)
    return cfg


@pytest.mark.cpu
@pytest.mark.parametrize("bw_rank", [0, 16])
def test_gdn2_attention_beta_guard_e2e_train_chunk_prefill_decode_parity(bw_rank: int) -> None:
    from speed.gdn2.native import GDN2Attention
    from speed.gdn2.triton.frontend_fusion import fuse_gdn2_frontend

    torch.manual_seed(3030 + bw_rank)
    cfg = _make_gdn2_test_cfg(bw_rank=bw_rank, beta_guard=True, beta_guard_margin=0.98)

    ref = GDN2Attention(cfg, layer_idx=0)
    # Bias dt_bias toward weak decay so β-Guard actively engages on real tokens.
    with torch.no_grad():
        ref.dt_bias.fill_(-4.0)

    tst = GDN2Attention(cfg, layer_idx=0)
    tst.load_state_dict(ref.state_dict())
    fuse_gdn2_frontend(tst, split_decay=True, split_bw=True, split_te_outputs=False)
    assert getattr(tst, "_defer_bw_to_kernel", False) is False
    assert tst._can_recompute_lowrank_gates(torch.zeros(1, 2, 64)) is False

    x_ref = torch.randn(2, 12, 64, dtype=torch.float32, requires_grad=True)
    x_tst = x_ref.detach().clone().requires_grad_(True)

    # 1. Unfused vs fused frontend forward + backward parity.
    y_ref = ref(x_ref)
    y_tst = tst(x_tst)
    assert torch.isfinite(y_ref).all() and torch.isfinite(y_tst).all()
    torch.testing.assert_close(y_tst, y_ref, rtol=1e-4, atol=1e-4)

    dy = torch.randn_like(y_ref)
    y_ref.backward(dy)
    y_tst.backward(dy)
    assert torch.isfinite(x_ref.grad).all() and torch.isfinite(x_tst.grad).all()
    torch.testing.assert_close(x_tst.grad, x_ref.grad, rtol=1e-4, atol=1e-4)

    # 2. Full forward == 2-chunk logical_chunk == prefill + step-by-step decode.
    with torch.no_grad():
        x_eval = x_ref.detach()
        y_full = tst(x_eval)

        y_c0, mem = tst.forward_logical_chunk(x_eval[:, :6], memory=None, output_final_state=True)
        y_c1, _ = tst.forward_logical_chunk(x_eval[:, 6:], memory=mem, output_final_state=True)
        y_chunked = torch.cat([y_c0, y_c1], dim=1)
        torch.testing.assert_close(y_chunked, y_full, rtol=1e-4, atol=1e-4)

        y_pre, cache = tst.forward_prefill(x_eval[:, :8], max_cache_len=12)
        dec_outs = [y_pre]
        for t in range(8, 12):
            y_step, cache = tst.decode_step(x_eval[:, t : t + 1], cache=cache)
            dec_outs.append(y_step)
        y_stream = torch.cat(dec_outs, dim=1)
        torch.testing.assert_close(y_stream, y_full, rtol=1e-4, atol=1e-4)


@pytest.mark.cpu
def test_hybrid_block_stack_e2e_with_beta_guard() -> None:
    from speed.model.block import Block

    torch.manual_seed(4040)
    cfg = _make_gdn2_test_cfg(bw_rank=16, beta_guard=True, beta_guard_margin=0.95)
    blocks = torch.nn.ModuleList([Block(cfg, layer_idx=i) for i in range(4)])

    # Confirm 3:1 hybrid layout (3 GDN-2 with beta_guard=True + 1 MLA).
    gdn2_layers = [b for b in blocks if getattr(b.attn, "attention_kind", None) == "gdn2"]
    assert len(gdn2_layers) == 3
    assert all(b.attn.beta_guard is True for b in gdn2_layers)

    x = torch.randn(2, 10, 64, dtype=torch.float32, requires_grad=True)
    h = x
    for blk in blocks:
        h = blk(h)

    assert h.shape == x.shape
    assert torch.isfinite(h).all()
    loss = h.pow(2).mean()
    loss.backward()

    assert x.grad is not None and torch.isfinite(x.grad).all()
    nonzero_grads = 0
    for name, p in blocks.named_parameters():
        if p.requires_grad:
            assert p.grad is not None, f"Missing grad on {name}"
            assert torch.isfinite(p.grad).all(), f"Non-finite grad on {name}"
            if float(p.grad.abs().max()) > 0.0:
                nonzero_grads += 1
    assert nonzero_grads > 0


@pytest.mark.cpu
def test_beta_guard_config_compat_and_fail_closed() -> None:
    from speed.checkpoint.compat import build_checkpoint_config
    from speed.gdn2.native import GDN2Attention
    from speed.model.config import GPTConfig

    # 1. Defaults are strictly off for backward compatibility.
    default_cfg = GPTConfig()
    assert default_cfg.gdn2_beta_guard is False
    assert default_cfg.gdn2_beta_guard_margin == 1.0

    ckpt_off = build_checkpoint_config(default_cfg, "gpt2", [])
    assert "gdn2_beta_guard" not in ckpt_off
    assert "gdn2_beta_guard_margin" not in ckpt_off

    on_cfg = _make_gdn2_test_cfg(beta_guard=True, beta_guard_margin=0.92)
    ckpt_on = build_checkpoint_config(on_cfg, "gpt2", [])
    assert ckpt_on["gdn2_beta_guard"] is True
    assert math.isclose(ckpt_on["gdn2_beta_guard_margin"], 0.92, rel_tol=1e-6)

    # 2. Fail-closed on incompatible flags or invalid margin.
    bad_neg = _make_gdn2_test_cfg(beta_guard=True, allow_neg_eigval=True)
    with pytest.raises(RuntimeError, match="GDN2_ALLOW_NEG_EIGVAL"):
        GDN2Attention(bad_neg, layer_idx=0)

    bad_margin = _make_gdn2_test_cfg(beta_guard=True, beta_guard_margin=1.2)
    with pytest.raises(RuntimeError, match="GDN2_BETA_GUARD_MARGIN"):
        GDN2Attention(bad_margin, layer_idx=0)

    # 3. beta_guard=True actively alters weak-decay outputs compared to beta_guard=False.
    torch.manual_seed(5050)
    off_cfg = _make_gdn2_test_cfg(bw_rank=0, beta_guard=False)
    m_off = GDN2Attention(off_cfg, layer_idx=0)
    m_on = GDN2Attention(_make_gdn2_test_cfg(bw_rank=0, beta_guard=True, beta_guard_margin=0.9), layer_idx=0)
    m_on.load_state_dict(m_off.state_dict())
    with torch.no_grad():
        m_off.dt_bias.fill_(-5.0)
        m_on.dt_bias.fill_(-5.0)
        x = torch.randn(1, 8, 64)
        y_off = m_off(x)
        y_on = m_on(x)
    assert torch.isfinite(y_off).all() and torch.isfinite(y_on).all()
    assert not torch.allclose(y_off, y_on, atol=1e-6), "Expected β-Guard to actively modify weak-decay erase gates"


@pytest.mark.gpu
@pytest.mark.parametrize("b_is_logits", [False, True])
@pytest.mark.parametrize("safe_gate", [False, True])
@pytest.mark.parametrize("qk_l2normed", [False, True])
def test_triton_beta_guard_cuda_fwd_bwd_parity(
    b_is_logits: bool, safe_gate: bool, qk_l2normed: bool
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for Triton β-Guard parity test")
    from speed.gdn2.native import gdn2_log_gate
    from speed.gdn2.triton.beta_guard import fused_beta_guard

    torch.manual_seed(6060 + int(b_is_logits) * 4 + int(safe_gate) * 2 + int(qk_l2normed))
    B, T, H, K = 2, 64, 4, 64
    device = torch.device("cuda")
    dtype = torch.float32

    k0 = torch.randn(B, T, H, K, device=device, dtype=dtype)
    if qk_l2normed:
        k0 = k0 / k0.norm(dim=-1, keepdim=True)
    b0 = torch.randn(B, T, H, K, device=device, dtype=dtype) * 3.0
    if not b_is_logits:
        b0 = torch.sigmoid(b0)
    g0 = torch.randn(B, T, H, K, device=device, dtype=dtype) * 1.5 - 2.0
    A0 = torch.log(torch.empty(H, device=device, dtype=torch.float32).uniform_(1.0, 4.0))
    dt0 = torch.randn(H * K, device=device, dtype=torch.float32) * 0.5 - 2.0
    lb = -5.0 if safe_gate else None

    b_ref = b0.clone().requires_grad_(True)
    k_ref = k0.clone().requires_grad_(True)
    g_ref = g0.clone().requires_grad_(True)
    A_ref = A0.clone().requires_grad_(True)
    dt_ref = dt0.clone().requires_grad_(True)

    b_act = torch.sigmoid(b_ref) if b_is_logits else b_ref
    g_act = gdn2_log_gate(g_ref, A_ref, dt_ref, lower_bound=lb)
    y_ref = gdn2_apply_beta_guard(b_act, k_ref, g_act, qk_l2normed=qk_l2normed, margin=0.95, eps=1e-6)

    b_tri = b0.clone().requires_grad_(True)
    k_tri = k0.clone().requires_grad_(True)
    g_tri = g0.clone().requires_grad_(True)
    A_tri = A0.clone().requires_grad_(True)
    dt_tri = dt0.clone().requires_grad_(True)

    y_tri = fused_beta_guard(
        b_tri,
        k_tri,
        g_tri,
        A_log=A_tri,
        dt_bias=dt_tri,
        safe_gate=safe_gate,
        lower_bound=lb,
        b_is_logits=b_is_logits,
        g_is_raw=True,
        qk_l2normed=qk_l2normed,
        margin=0.95,
        eps=1e-6,
    )

    torch.testing.assert_close(y_tri, y_ref, rtol=1e-4, atol=1e-4)

    dy = torch.randn_like(y_ref)
    y_ref.backward(dy)
    y_tri.backward(dy)
    torch.testing.assert_close(b_tri.grad, b_ref.grad, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(k_tri.grad, k_ref.grad, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(g_tri.grad, g_ref.grad, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(A_tri.grad, A_ref.grad, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(dt_tri.grad, dt_ref.grad, rtol=1e-3, atol=1e-3)


@pytest.mark.gpu
def test_triton_beta_guard_p25_inplace_accum_and_w_sigmoid_parity() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for Triton P2.5 parity test")
    from speed.gdn2.triton.beta_guard import (
        fused_w_sigmoid,
        triton_beta_guard_bwd,
        triton_w_sigmoid_bwd,
        triton_w_sigmoid_fwd,
    )

    torch.manual_seed(7070)
    device = torch.device("cuda")
    B, T, H, K = 2, 64, 4, 64

    # 1. In-place w_sigmoid fwd/bwd + autograd fused_w_sigmoid parity in BF16.
    x = torch.randn(B, T, H, K, device=device, dtype=torch.bfloat16)
    dy = torch.randn_like(x)
    x_ref = x.clone().requires_grad_(True)
    y_ref = torch.sigmoid(x_ref.float()).to(torch.bfloat16)
    y_ref.backward(dy)

    x_tri = x.clone().requires_grad_(True)
    y_tri = fused_w_sigmoid(x_tri)
    y_tri.backward(dy)
    torch.testing.assert_close(y_tri, y_ref, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(x_tri.grad, x_ref.grad, rtol=1e-2, atol=1e-2)

    y_ip = triton_w_sigmoid_fwd(x.clone(), inplace=True)
    dx_ip = triton_w_sigmoid_bwd(dy.clone(), y_ip, inplace=True)
    torch.testing.assert_close(y_ip, y_ref, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(dx_ip, x_ref.grad, rtol=1e-2, atol=1e-2)

    # 2. In-place dk_accum / dg_accum / dA_accum / dbias_accum in triton_beta_guard_bwd.
    k = torch.randn(B, T, H, K, device=device, dtype=torch.bfloat16)
    k = (k.float() / k.float().norm(dim=-1, keepdim=True)).to(torch.bfloat16)
    b = (torch.randn(B, T, H, K, device=device, dtype=torch.float32) * 3.0).to(torch.bfloat16)
    g = (torch.randn(B, T, H, K, device=device, dtype=torch.float32) * 1.5 - 2.0).to(torch.bfloat16)
    A = torch.log(torch.empty(H, device=device, dtype=torch.float32).uniform_(1.0, 4.0))
    dt = torch.randn(H * K, device=device, dtype=torch.float32) * 0.5 - 2.0
    db_out = torch.randn(B, T, H, K, device=device, dtype=torch.bfloat16)

    db0, dk0, dg0, dA0, ddt0 = triton_beta_guard_bwd(
        db_out, b, k, g, A_log=A, dt_bias=dt,
        safe_gate=True, lower_bound=-5.0,
        b_is_logits=True, g_is_raw=True, qk_l2normed=True, margin=0.95,
    )
    dk_seed = torch.randn_like(dk0)
    dg_seed = torch.randn_like(dg0)
    dA_seed = torch.randn_like(dA0)
    ddt_seed = torch.randn_like(ddt0)
    dk_acc = dk_seed.clone()
    dg_acc = dg_seed.clone()
    dA_acc = dA_seed.clone()
    ddt_acc = ddt_seed.clone()

    db1, dk1, dg1, dA1, ddt1 = triton_beta_guard_bwd(
        db_out, b, k, g, A_log=A, dt_bias=dt,
        safe_gate=True, lower_bound=-5.0,
        b_is_logits=True, g_is_raw=True, qk_l2normed=True, margin=0.95,
        dk_accum=dk_acc, dg_accum=dg_acc, dA_accum=dA_acc, dbias_accum=ddt_acc,
    )
    assert dk1 is dk_acc and dg1 is dg_acc and dA1 is dA_acc and ddt1 is ddt_acc
    torch.testing.assert_close(db1, db0, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(dk1, dk_seed + dk0, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(dg1, dg_seed + dg0, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(dA1, dA_seed + dA0, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(ddt1, ddt_seed + ddt0, rtol=1e-3, atol=1e-3)


@pytest.mark.gpu
@pytest.mark.parametrize("bw_rank", [0, 32])
def test_gdn2_beta_guard_p3_fused_in_kernel_fwd_bwd_parity(bw_rank: int, monkeypatch) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for Phase 3 fused in-kernel beta-guard parity test")
    from speed.gdn2.native import GDN2Attention
    from speed.gdn2.triton.frontend_fusion import fuse_gdn2_frontend
    from speed.gdn2.triton.gdn2_core import install_chunk_gdn2_core

    torch.manual_seed(8080 + bw_rank)
    device = torch.device("cuda")
    cfg = _make_gdn2_test_cfg(bw_rank=bw_rank, beta_guard=True, beta_guard_margin=0.95)
    cfg.n_embd = 256
    cfg.n_head = 4
    cfg.gdn2_head_dim = 64
    cfg.gdn2_num_v_heads = 4
    cfg.gdn2_expand_v = 2.0
    cfg.block_size = 256

    def _build_mod(eager: bool) -> GDN2Attention:
        m = GDN2Attention(cfg, layer_idx=0).to(device=device, dtype=torch.bfloat16)
        with torch.no_grad():
            m.A_log.data = m.A_log.data.float()
            m.dt_bias.data = torch.full_like(m.dt_bias.data.float(), -4.0)
        if eager:
            m._force_eager_core = True
        else:
            fuse_gdn2_frontend(m, split_decay=True, split_bw=True, split_te_outputs=False)
            install_chunk_gdn2_core(m, inference_only=False)
        return m

    ref = _build_mod(eager=True)
    sd = {k: v.clone() for k, v in ref.state_dict().items()}

    tst_p25 = GDN2Attention(cfg, layer_idx=0).to(device=device, dtype=torch.bfloat16)
    with torch.no_grad():
        tst_p25.A_log.data = tst_p25.A_log.data.float()
        tst_p25.dt_bias.data = tst_p25.dt_bias.data.float()
    tst_p25.load_state_dict(sd)
    fuse_gdn2_frontend(tst_p25, split_decay=True, split_bw=True, split_te_outputs=False)
    install_chunk_gdn2_core(tst_p25, inference_only=False)

    tst_p3 = GDN2Attention(cfg, layer_idx=0).to(device=device, dtype=torch.bfloat16)
    with torch.no_grad():
        tst_p3.A_log.data = tst_p3.A_log.data.float()
        tst_p3.dt_bias.data = tst_p3.dt_bias.data.float()
    tst_p3.load_state_dict(sd)
    fuse_gdn2_frontend(tst_p3, split_decay=True, split_bw=True, split_te_outputs=False)
    install_chunk_gdn2_core(tst_p3, inference_only=False)

    x0 = torch.randn(1, 256, 256, device=device, dtype=torch.bfloat16)
    dy = torch.randn_like(x0)

    x_ref = x0.detach().clone().requires_grad_(True)
    y_ref = ref(x_ref)
    y_ref.backward(dy)

    monkeypatch.setenv("GDN2_FUSED_BW_IN_KERNEL", "0")
    x_p25 = x0.detach().clone().requires_grad_(True)
    y_p25 = tst_p25(x_p25)
    y_p25.backward(dy)

    monkeypatch.setenv("GDN2_FUSED_BW_IN_KERNEL", "1")
    x_p3 = x0.detach().clone().requires_grad_(True)
    y_p3 = tst_p3(x_p3)
    y_p3.backward(dy)

    assert torch.isfinite(y_p3).all()
    assert torch.isfinite(x_p3.grad).all()
    # 1. Parity between Phase 3 in-kernel FP32 sigmoid fusion and Phase 2.5 standalone BF16-roundtrip Triton path.
    torch.testing.assert_close(y_p3.float(), y_p25.float(), rtol=2e-2, atol=2e-2)
    assert_grad_parity(
        x_p3.grad,
        x_p25.grad,
        atol=3e-2,
        rtol=3e-2,
        min_cos=0.9995,
        max_rel_l2=1.5e-2,
        ulp_mult=4.0,
        dtype="bf16",
        name=f"beta_guard_p3_vs_p25.bw{bw_rank}.dx",
    )
    torch.testing.assert_close(tst_p3.A_log.grad.float(), tst_p25.A_log.grad.float(), rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(tst_p3.dt_bias.grad.float(), tst_p25.dt_bias.grad.float(), rtol=1e-1, atol=2e-1)
    # 2. Parity against eager mathematical reference (accounting for BF16 chunk intermediates).
    torch.testing.assert_close(y_p3.float(), y_ref.float(), rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(x_p3.grad.float(), x_ref.grad.float(), rtol=5e-2, atol=5e-2)
    torch.testing.assert_close(tst_p3.A_log.grad.float(), ref.A_log.grad.float(), rtol=1.5e-1, atol=1e-1)
    torch.testing.assert_close(tst_p3.dt_bias.grad.float(), ref.dt_bias.grad.float(), rtol=5e-2, atol=5e-2)
