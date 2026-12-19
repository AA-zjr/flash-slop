"""Fused Add+RMSNorm, Muon Newton-Schulz / Turbo-AOL / Polar Express, and gradient clipping tests."""
from __future__ import annotations

import os

import pytest
import torch
import torch.nn as nn

from speed.optim import (
    MuonTensorSpec,
    R22_MUON_GROUP_MAX_MIN_DIM,
    muon_group_size_for_shape,
)
from speed.optim.muon_offload import R17PinnedHostMuon
from speed.optim.newton_schulz import (
    _resolve_muon_ns_dtype,
    batched_zeropower_via_newtonschulz5,
    fused_muon_step_2d,
    get_muon_triton_stats,
    resolve_muon_ns_plan,
    zeropower_via_newtonschulz5,
)
from speed.rmsnorm.native import rmsnorm_ref
from speed.rmsnorm.triton_kernel import fused_add_rmsnorm, get_rmsnorm_fusion_stats
from speed.runtime.step_ops import clip_and_scale_gradients
from tests.helpers import assert_grad_parity, assert_parity, require_cuda, require_triton


@pytest.mark.cpu
def test_muon_group_threshold_and_cpu_ns5_parity() -> None:
    assert R22_MUON_GROUP_MAX_MIN_DIM == 640
    for skinny in ((256, 1280), (548, 1280), (2560, 128), (1280, 256)):
        assert muon_group_size_for_shape(skinny, group_size=4) == 4
    for large in ((1280, 1280), (5120, 1280), (1280, 5120), (7680, 1280)):
        assert muon_group_size_for_shape(large, group_size=4) == 1

    sample_shapes = [
        (548, 1280), (548, 1280), (548, 1280), (548, 1280),
        (1280, 256), (1280, 256), (2240, 256), (2240, 256),
        (2560, 128), (2560, 128), (2560, 128), (2560, 128),
        (1280, 1280), (1280, 1280), (5120, 1280), (1280, 5120),
        (1280, 2560), (7680, 1280),
    ]
    specs = tuple(
        MuonTensorSpec(ordinal=i, name=f"layer.{i}.weight", shape=shp)
        for i, shp in enumerate(sample_shapes)
    )
    dummy = object.__new__(R17PinnedHostMuon)
    dummy._specs = specs
    dummy._schedule = tuple(range(len(specs)))
    dummy._group_size = 4
    groups = dummy._build_group_schedule()
    batched_dims = [min(specs[g[0]].shape) for g in groups if len(g) > 1]
    assert batched_dims and max(batched_dims) <= 640
    for grp in groups:
        shp = specs[grp[0]].shape
        if min(shp) > 640:
            assert len(grp) == 1

    assert _resolve_muon_ns_dtype() in ("tf32", "bf16", "bfloat16", "fp16", "float16", "fp32", "float32")
    torch.manual_seed(0)
    mats = [torch.randn(16, 32, dtype=torch.float32) for _ in range(3)]
    ref = torch.stack([zeropower_via_newtonschulz5(m, steps=5) for m in mats], dim=0)
    tst = batched_zeropower_via_newtonschulz5(torch.stack(mats, dim=0), steps=5)
    assert_parity(tst, ref, rtol=1e-5, atol=1e-5, min_cos=0.999999, dtype="fp32", name="muon.cpu_batch")


@pytest.mark.cpu
def test_muon_and_clip_fail_closed_and_cpu_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MUON_REQUIRE_TRITON_FUSED", "1")
    p_cpu = torch.randn(32, 16, dtype=torch.bfloat16)
    g_cpu = torch.randn_like(p_cpu)
    b_cpu = torch.zeros_like(p_cpu, dtype=torch.float32)
    with pytest.raises(RuntimeError):
        fused_muon_step_2d(p_cpu, g_cpu, b_cpu, lr=0.01, momentum=0.95)

    for key, bad in (("MUON_NS_ALGO", "bogus_algo"), ("MUON_TURBO_STEPS", "2"), ("MUON_TURBO_STEPS", "bad")):
        monkeypatch.setenv("MUON_NS_ALGO", "turbo_aol")
        monkeypatch.setenv("MUON_TURBO_STEPS", "auto")
        monkeypatch.setenv(key, bad)
        with pytest.raises(RuntimeError):
            resolve_muon_ns_plan(5)

    torch.manual_seed(7)
    mock_m = nn.Module()
    mock_m.attn = nn.Module()
    mock_m.attn.qkv_a_proj = nn.Linear(32, 32, bias=False).to(torch.bfloat16)
    mock_m.mlp_w = nn.Parameter(torch.randn(64, 32, dtype=torch.bfloat16))
    mock_m.gate_f32 = nn.Parameter(torch.randn(16, dtype=torch.float32))
    params = (mock_m.attn.qkv_a_proj.weight, mock_m.mlp_w, mock_m.gate_f32)
    raw = [torch.randn_like(p) * 3.0 for p in params]
    for p, gr in zip(params, raw):
        p.grad = gr.clone()
    ref_norm = torch.linalg.vector_norm(torch.cat([gr.float().reshape(-1) for gr in raw])) / 4.0
    ref_scale = min(1.0, 1.0 / (float(ref_norm) + 1e-6)) / 4.0
    gn, an = clip_and_scale_gradients(mock_m, grad_denom=4, device="cpu", will_log_this_step=True)
    assert abs(float(gn) - float(ref_norm)) / max(1e-6, float(ref_norm)) < 5e-3
    assert an is not None
    for p, gr in zip(params, raw):
        assert_parity(p.grad.float(), gr.float() * ref_scale, rtol=2e-2, atol=2e-2, min_cos=0.9995, dtype="bf16", name="clip_cpu")


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.parametrize("shape", [(2, 137, 1280), (1, 512, 256)])
def test_gpu_fused_add_rmsnorm_fwd_bwd_parity(shape: tuple[int, int, int]) -> None:
    dev = require_cuda()
    require_triton()
    dtype = torch.bfloat16
    torch.manual_seed(11)
    get_rmsnorm_fusion_stats(reset=True)
    res_base = torch.randn(shape, device=dev, dtype=dtype)
    del_base = torch.randn(shape, device=dev, dtype=dtype)
    w_base = torch.randn((shape[-1],), device=dev, dtype=dtype)
    d_xsum = torch.randn(shape, device=dev, dtype=dtype)
    d_ynorm = torch.randn(shape, device=dev, dtype=dtype)

    for case_name, use_dx, use_dy in (("both", True, True), ("dy_only", False, True), ("dx_only", True, False)):
        r1 = res_base.clone().requires_grad_(True)
        d1 = del_base.clone().requires_grad_(True)
        w1 = w_base.clone().requires_grad_(True)
        xs_ref = r1 + d1
        yn_ref = rmsnorm_ref(xs_ref, w1, 1e-5)
        loss_ref = (xs_ref * d_xsum if use_dx else 0.0) + (yn_ref * d_ynorm if use_dy else 0.0)
        loss_ref.sum().backward()

        r2 = res_base.clone().requires_grad_(True)
        d2 = del_base.clone().requires_grad_(True)
        w2 = w_base.clone().requires_grad_(True)
        xs_tst, yn_tst = fused_add_rmsnorm(r2, d2, w2, 1e-5)
        loss_tst = (xs_tst * d_xsum if use_dx else 0.0) + (yn_tst * d_ynorm if use_dy else 0.0)
        loss_tst.sum().backward()

        assert_parity(xs_tst, xs_ref, name=f"add_rmsnorm.{case_name}.x_sum")
        assert_parity(yn_tst, yn_ref, name=f"add_rmsnorm.{case_name}.y_norm")
        assert_parity(r2.grad, r1.grad, name=f"add_rmsnorm.{case_name}.dres")
        assert_parity(d2.grad, d1.grad, name=f"add_rmsnorm.{case_name}.ddelta")
        if use_dy:
            # dw sums over M=274..512 rows (ref_max_abs ~ 55-60 where 1 BF16 ULP = 0.25)
            assert_grad_parity(
                w2.grad,
                w1.grad,
                atol=2e-2,
                rtol=2e-2,
                min_cos=0.9998,
                max_rel_l2=1e-2,
                ulp_mult=4.0,
                dtype="bf16",
                name=f"add_rmsnorm.{case_name}.dw",
            )
        else:
            assert w2.grad is None

    st = get_rmsnorm_fusion_stats()
    assert st["add_rmsnorm_fwd_hits"] == 3 and st["add_rmsnorm_bwd_hits"] == 3


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.parametrize("algo", ["ns5", "polar_express", "turbo_aol"])
def test_gpu_muon_fused_step_and_batched_parity(algo: str, monkeypatch: pytest.MonkeyPatch) -> None:
    dev = require_cuda()
    require_triton()
    monkeypatch.setenv("MUON_NS_ALGO", algo)
    monkeypatch.setenv("MUON_TURBO_STEPS", "auto")
    get_muon_triton_stats(reset=True)

    torch.manual_seed(1234)
    shape = (256, 128)
    p_ref = (torch.randn(shape, device=dev) * 0.1).to(torch.bfloat16)
    b_ref = torch.zeros(shape, device=dev, dtype=torch.float32)
    p_fus, b_fus = p_ref.clone(), b_ref.clone()
    g_step = (torch.randn(shape, device=dev) * 0.25).to(torch.bfloat16)
    lr, mom, wd = 0.01, 0.95, 0.01
    aspect = (shape[0] / shape[1]) ** 0.5

    monkeypatch.setenv("MUON_TRITON_FUSED", "0")
    monkeypatch.setenv("MUON_REQUIRE_TRITON_FUSED", "0")
    b_ref_f = b_ref * mom + g_step.float()
    b_ref.copy_(b_ref_f)
    upd_ref = zeropower_via_newtonschulz5(g_step.float() + mom * b_ref_f, steps=5, out_dtype=torch.bfloat16)
    p_ref.copy_((p_ref.float() * (1.0 - lr * wd) - (lr * aspect) * upd_ref.float()).to(torch.bfloat16))

    monkeypatch.setenv("MUON_TRITON_FUSED", "1")
    monkeypatch.setenv("MUON_REQUIRE_TRITON_FUSED", "1")
    assert fused_muon_step_2d(p_fus, g_step, b_fus, lr=lr, momentum=mom, weight_decay=wd, nesterov=True, steps=5) is True
    assert_parity(b_fus, b_ref, rtol=5e-3, atol=5e-3, min_cos=0.9998, dtype="fp32", name=f"muon.{algo}.buf")
    assert_parity(p_fus, p_ref, rtol=5e-3, atol=5e-3, min_cos=0.9998, dtype="bf16", name=f"muon.{algo}.param")

    gb = (torch.randn((4, 128, 256), device=dev) * 0.25).to(torch.bfloat16)
    monkeypatch.setenv("MUON_TRITON_FUSED", "0")
    monkeypatch.setenv("MUON_REQUIRE_TRITON_FUSED", "0")
    ob_ref = batched_zeropower_via_newtonschulz5(gb, steps=5, out_dtype=torch.bfloat16)
    monkeypatch.setenv("MUON_TRITON_FUSED", "1")
    monkeypatch.setenv("MUON_REQUIRE_TRITON_FUSED", "1")
    ob_fus = batched_zeropower_via_newtonschulz5(gb, steps=5, out_dtype=torch.bfloat16)
    assert_parity(ob_fus, ob_ref, rtol=5e-3, atol=5e-3, min_cos=0.9998, dtype="bf16", name=f"muon.{algo}.batch")


@pytest.mark.gpu
@pytest.mark.triton
def test_gpu_turbo_muon_orthogonality_and_edge_safety(monkeypatch: pytest.MonkeyPatch) -> None:
    dev = require_cuda()
    require_triton()
    monkeypatch.setenv("MUON_TRITON_FUSED", "1")
    monkeypatch.setenv("MUON_REQUIRE_TRITON_FUSED", "1")
    monkeypatch.setenv("MUON_TURBO_STEPS", "auto")

    def _ortho_err(u: torch.Tensor) -> float:
        uf = u.float()
        gram = (uf @ uf.T) if uf.shape[0] <= uf.shape[1] else (uf.T @ uf)
        eye = torch.eye(gram.shape[0], device=gram.device, dtype=torch.float32)
        return float((gram - eye).norm().item() / (gram.shape[0] ** 0.5))

    torch.manual_seed(2026)
    mat = torch.randn((256, 512), device=dev, dtype=torch.bfloat16)
    errs: dict[str, float] = {}
    for algo in ("ns5", "polar_express", "turbo_aol"):
        monkeypatch.setenv("MUON_NS_ALGO", algo)
        out = zeropower_via_newtonschulz5(mat, steps=5, out_dtype=torch.bfloat16)
        assert torch.isfinite(out).all()
        errs[algo] = _ortho_err(out)
    assert errs["polar_express"] < errs["ns5"]
    assert errs["turbo_aol"] < errs["ns5"]

    monkeypatch.setenv("MUON_NS_ALGO", "turbo_aol")
    for edge in (
        torch.zeros((64, 128), device=dev, dtype=torch.bfloat16),
        torch.randn((193, 71), device=dev, dtype=torch.bfloat16),
    ):
        out_e = zeropower_via_newtonschulz5(edge, steps=5, out_dtype=torch.bfloat16)
        assert torch.isfinite(out_e).all()


@pytest.mark.gpu
def test_gpu_clip_and_scale_gradients_parity() -> None:
    dev = require_cuda()
    torch.manual_seed(42)
    mod = nn.Module()
    mod.bf16_params = nn.ParameterList([nn.Parameter(torch.randn((64, 64), device=dev, dtype=torch.bfloat16)) for _ in range(16)])
    mod.fp32_params = nn.ParameterList([nn.Parameter(torch.randn((64,), device=dev, dtype=torch.float32)) for _ in range(4)])
    raw = [torch.randn_like(p) * 2.0 for p in mod.parameters()]
    ref_norm = torch.linalg.vector_norm(torch.cat([g.float().reshape(-1) for g in raw])) / 2.0
    ref_scale = torch.clamp(1.0 / (ref_norm + 1e-6), max=1.0) / 2.0
    for p, g0 in zip(mod.parameters(), raw):
        p.grad = g0.clone()
    gn, _ = clip_and_scale_gradients(mod, grad_denom=2, device="cuda", will_log_this_step=False)
    assert abs(float(gn.item()) - float(ref_norm.item())) / max(1e-6, float(ref_norm.item())) < 1e-2
    for p, g0 in zip(mod.parameters(), raw):
        assert_parity(p.grad.float(), g0.float() * ref_scale, rtol=2e-2, atol=2e-2, min_cos=0.9995, dtype="bf16", name="clip_gpu")
