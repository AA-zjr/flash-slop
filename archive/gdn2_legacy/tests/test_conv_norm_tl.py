"""Wave 23/27 TileLang W=4 causal conv+SiLU+QK-L2Norm BF16 & FP8 E5M2 epilogue tests."""

from __future__ import annotations

from contextlib import contextmanager
import os

import pytest
import torch
import torch.nn.functional as F

from tests.helpers import assert_parity, require_cuda, require_te, require_tilelang, require_triton


@contextmanager
def _temp_env(overrides: dict[str, str | None]):
    prev = {k: os.environ.get(k) for k in overrides}
    try:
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


def _poison_cuda_allocator(mb: int = 16) -> None:
    elems = (mb * 1024 * 1024) // 4
    buf = torch.full((elems,), float("nan"), device="cuda", dtype=torch.float32)
    del buf
    torch.cuda.synchronize()


def _golden_conv_silu_l2norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    prefix: torch.Tensor | None,
    *,
    H: int,
    HV: int,
    K: int,
    V: int,
    eps: float = 1e-6,
):
    B, T, C = x.shape
    W = weight.shape[1]
    xf = x.float()
    x_cat = torch.cat([prefix.float(), xf], dim=1) if prefix is not None else F.pad(xf, (0, 0, W - 1, 0))
    z = F.conv1d(
        x_cat.transpose(1, 2),
        weight.float().unsqueeze(1),
        bias.float() if bias is not None else None,
        groups=C,
    ).transpose(1, 2)
    u = F.silu(z)
    q, k, v = u.split([H * K, H * K, HV * V], dim=-1)
    q = q.view(B, T, H, K)
    k = k.view(B, T, H, K)
    v = v.view(B, T, HV, V)
    q = q * torch.rsqrt((q * q).sum(dim=-1, keepdim=True) + eps)
    k = k * torch.rsqrt((k * k).sum(dim=-1, keepdim=True) + eps)
    return q.to(x.dtype), k.to(x.dtype), v.to(x.dtype)


@pytest.mark.cpu
def test_conv_norm_tl_env_and_stats_cpu() -> None:
    """Validate env parsing, 7-key stats reset (incl. Wave 27 bwd_fp8), and CPU fail-closed."""
    from speed.gdn2.triton import conv_norm_tilelang as mod

    mod.get_tilelang_conv_norm_stats(reset=True)
    st0 = mod.get_tilelang_conv_norm_stats()
    assert set(st0.keys()) == {
        "fwd_hits",
        "fwd_fallbacks",
        "bwd_hits",
        "bwd_fallbacks",
        "bwd_fp8_hits",
        "bwd_fp8_fallbacks",
        "last_fallback_reason",
    }
    mod.record_tilelang_conv_norm_hit("fwd")
    mod.record_tilelang_conv_norm_hit("bwd")
    mod.record_tilelang_conv_norm_hit("bwd_fp8")
    mod.record_tilelang_conv_norm_fallback("bwd_fp8", "test_fp8_fb")
    st1 = mod.get_tilelang_conv_norm_stats(reset=True)
    assert st1["fwd_hits"] == 1 and st1["bwd_hits"] == 1 and st1["bwd_fp8_hits"] == 1
    assert st1["bwd_fp8_fallbacks"] == 1 and st1["last_fallback_reason"] == "test_fp8_fb"
    st2 = mod.get_tilelang_conv_norm_stats()
    assert all(v == 0 for k, v in st2.items() if k != "last_fallback_reason")

    with _temp_env({"GDN2_TILELANG_CONV_NORM": None, "GDN2_REQUIRE_TILELANG_CONV_NORM": None}):
        assert mod.validate_tilelang_conv_norm_env() == ("auto", False)

    for bad_mode in ("yes", "2", ""):
        with _temp_env({"GDN2_TILELANG_CONV_NORM": bad_mode, "GDN2_REQUIRE_TILELANG_CONV_NORM": "0"}):
            with pytest.raises(RuntimeError):
                mod.validate_tilelang_conv_norm_env()

    with _temp_env({"GDN2_TILELANG_CONV_NORM": "0", "GDN2_REQUIRE_TILELANG_CONV_NORM": "1"}):
        with pytest.raises(RuntimeError):
            mod.validate_tilelang_conv_norm_env()

    B, T, H, HV, K, V = 1, 128, 8, 8, 64, 128
    C = 2 * H * K + HV * V
    x_cpu = torch.randn((B, T, C), dtype=torch.bfloat16)
    w_cpu = torch.randn((C, 4), dtype=torch.bfloat16)
    b_cpu = torch.randn((C,), dtype=torch.bfloat16)
    pre_cpu = torch.randn((B, 3, C), dtype=torch.bfloat16)

    with _temp_env({"GDN2_TILELANG_CONV_NORM": "0", "GDN2_REQUIRE_TILELANG_CONV_NORM": "0"}):
        ok, reason = mod.can_use_tilelang_conv_norm(
            x=x_cpu, weight=w_cpu, bias=b_cpu, prefix=pre_cpu,
            num_heads=H, num_v_heads=HV, head_k_dim=K, head_v_dim=V,
        )
        assert not ok and reason == "disabled"

    with _temp_env({"GDN2_TILELANG_CONV_NORM": "1", "GDN2_REQUIRE_TILELANG_CONV_NORM": "1"}):
        with pytest.raises(RuntimeError, match="GDN2_REQUIRE_TILELANG_CONV_NORM=1"):
            mod.can_use_tilelang_conv_norm(
                x=x_cpu, weight=w_cpu, bias=b_cpu, prefix=pre_cpu,
                num_heads=H, num_v_heads=HV, head_k_dim=K, head_v_dim=V,
            )


@pytest.mark.gpu
@pytest.mark.tilelang
@pytest.mark.parametrize(
    "tag,B,T,H,K,has_pre,has_bias,wb_dtype",
    [
        ("optC_pre1_bias1", 1, 256, 20, 64, True, True, torch.bfloat16),
        ("optC_pre0_bias0", 1, 256, 20, 64, False, False, torch.bfloat16),
        ("ragged_T197", 2, 197, 8, 64, True, True, torch.bfloat16),
        ("K128_fp32_wb", 1, 256, 8, 128, True, True, torch.float32),
    ],
)
def test_conv_norm_tl_bf16_fwd_bwd_parity(
    tag: str,
    B: int,
    T: int,
    H: int,
    K: int,
    has_pre: bool,
    has_bias: bool,
    wb_dtype: torch.dtype,
) -> None:
    """Verify BF16 TileLang conv-norm fwd+bwd parity vs FP32 golden and Triton fallback."""
    device = require_cuda()
    require_triton()
    require_tilelang()

    from speed.gdn2.triton.conv_norm_tilelang import get_tilelang_conv_norm_stats
    from speed.gdn2.triton.fused_conv_norm import fused_qkv_conv_silu_l2norm

    V = 128
    HV = H
    C = 2 * H * K + HV * V
    dtype = torch.bfloat16
    torch.manual_seed(2303 + T + K)
    _poison_cuda_allocator()

    x0 = torch.randn((B, T, C), device=device, dtype=dtype) * 0.4
    w0 = torch.randn((C, 4), device=device, dtype=wb_dtype) * 0.3
    b0 = (torch.randn((C,), device=device, dtype=wb_dtype) * 0.1) if has_bias else None
    pre0 = (torch.randn((B, 3, C), device=device, dtype=dtype) * 0.4) if has_pre else None
    dq0 = torch.randn((B, T, H, K), device=device, dtype=dtype) * 0.5
    dk0 = torch.randn((B, T, H, K), device=device, dtype=dtype) * 0.5
    dv0 = torch.randn((B, T, HV, V), device=device, dtype=dtype) * 0.5

    xr = x0.detach().clone().requires_grad_(True)
    wr = w0.detach().clone().requires_grad_(True)
    br = b0.detach().clone().requires_grad_(True) if has_bias else None
    qr, kr, vr = _golden_conv_silu_l2norm(xr, wr, br, pre0, H=H, HV=HV, K=K, V=V)
    torch.autograd.backward((qr, kr, vr), (dq0, dk0, dv0))

    with _temp_env(
        {
            "GDN2_FUSED_CONV_BWD": "1",
            "GDN2_CONV_PACK_QK2": "1",
            "GDN2_TILELANG_CONV_NORM": "1",
            "GDN2_REQUIRE_TILELANG_CONV_NORM": "1",
        }
    ):
        get_tilelang_conv_norm_stats(reset=True)
        x_tl = x0.detach().clone().requires_grad_(True)
        w_tl = w0.detach().clone().requires_grad_(True)
        b_tl = b0.detach().clone().requires_grad_(True) if has_bias else None
        q_tl, k_tl, v_tl = fused_qkv_conv_silu_l2norm(
            x_tl, w_tl, b_tl, num_heads=H, num_v_heads=HV, head_k_dim=K, head_v_dim=V, prefix=pre0
        )
        torch.autograd.backward((q_tl, k_tl, v_tl), (dq0, dk0, dv0))
        st = get_tilelang_conv_norm_stats()
        assert st["fwd_hits"] == 1 and st["bwd_hits"] == 1 and st["fwd_fallbacks"] == 0 and st["bwd_fallbacks"] == 0

    for nm, ref_t, tl_t in (("q", qr, q_tl), ("k", kr, k_tl), ("v", vr, v_tl), ("dx", xr.grad, x_tl.grad), ("dw", wr.grad, w_tl.grad)):
        assert_parity(tl_t, ref_t, atol=3e-2, rtol=3e-2, min_cos=0.999, name=f"{tag}.{nm}")
    if has_bias:
        assert_parity(b_tl.grad, br.grad, atol=3e-2, rtol=3e-2, min_cos=0.999, name=f"{tag}.db")


@pytest.mark.gpu
@pytest.mark.tilelang
@pytest.mark.fp8
@pytest.mark.parametrize("has_prefix,has_bias", [(True, True), (False, False)])
def test_conv_norm_tl_wave27_fp8_e5m2_epilogue(has_prefix: bool, has_bias: bool) -> None:
    """Wave 27: verify fused E5M2 dx_row + dx_col + amax + dw/db parity vs BF16 bwd + E5M2 cast."""
    device = require_cuda()
    require_tilelang()
    require_te()
    if torch.cuda.get_device_capability(0) < (8, 9):
        pytest.skip("SM8.9+ required for FP8 E5M2 epilogue")

    import transformer_engine_torch as _tex
    from speed.gdn2.triton.conv_norm_tilelang import (
        _BWD_G_TOKENS,
        can_use_tilelang_conv_norm_bwd_fp8,
        get_compiled_tilelang_conv_norm_bwd_kernel,
        inspect_tilelang_conv_norm_resources,
        run_tilelang_conv_norm_bwd_fp8_into,
        run_tilelang_conv_norm_bwd_into,
    )

    B, T, H, K, V = 1, 512, 20, 64, 128
    C = 2 * H * K + H * V
    M = B * T
    n_groups = (T + _BWD_G_TOKENS - 1) // _BWD_G_TOKENS
    dtype = torch.bfloat16

    torch.manual_seed(2701 + int(has_prefix) * 10 + int(has_bias))
    _poison_cuda_allocator()

    x = torch.randn((B, T, C), device=device, dtype=dtype) * 0.4
    weight = torch.randn((C, 4), device=device, dtype=dtype) * 0.3
    bias = (torch.randn((C,), device=device, dtype=dtype) * 0.1) if has_bias else None
    prefix = (torch.randn((B, 3, C), device=device, dtype=dtype) * 0.4) if has_prefix else None
    dq = torch.randn((B, T, H, K), device=device, dtype=dtype) * 0.5
    dk = torch.randn((B, T, H, K), device=device, dtype=dtype) * 0.5
    dv = torch.randn((B, T, H, V), device=device, dtype=dtype) * 0.5

    # BF16 reference from run_tilelang_conv_norm_bwd_into
    dx_bf16 = torch.empty((B, T, C), device=device, dtype=dtype)
    dw_p_ref = torch.empty((B, n_groups, C, 4), device=device, dtype=torch.float32)
    db_p_ref = torch.empty((B, n_groups, C), device=device, dtype=torch.float32) if has_bias else None
    run_tilelang_conv_norm_bwd_into(
        x=x, weight=weight, bias=bias, prefix=prefix,
        dq=dq, dk=dk, dv=dv, dx=dx_bf16, dw_partial=dw_p_ref, db_partial=db_p_ref,
        num_heads=H, head_k_dim=K, head_v_dim=V, eps=1e-6,
    )

    # Capability check with a real-shaped quantizer stub
    scale = torch.tensor([16.0], device=device, dtype=torch.float32)
    amax = torch.zeros((1,), device=device, dtype=torch.float32)

    class _QuantizerView:
        pass

    q_view = _QuantizerView()
    q_view.scale = scale
    q_view.amax = amax
    q_view.dtype = _tex.DType.kFloat8E5M2
    ok, reason = can_use_tilelang_conv_norm_bwd_fp8(
        x=x, bias=bias, need_dw=True, need_db=has_bias, need_wgrad=True, quantizer=q_view
    )
    assert ok and reason == "ok", (ok, reason)

    dx_row = torch.empty((M, C), device=device, dtype=torch.float8_e5m2)
    dx_col = torch.empty((C, M), device=device, dtype=torch.float8_e5m2)
    dw_p_fp8 = torch.empty((B, n_groups, C, 4), device=device, dtype=torch.float32)
    db_p_fp8 = torch.empty((B, n_groups, C), device=device, dtype=torch.float32) if has_bias else None

    run_tilelang_conv_norm_bwd_fp8_into(
        x=x, weight=weight, bias=bias, prefix=prefix,
        dq=dq, dk=dk, dv=dv, dx_row=dx_row, dx_col=dx_col,
        scale=scale, amax=amax, dw_partial=dw_p_fp8, db_partial=db_p_fp8,
        num_heads=H, head_k_dim=K, head_v_dim=V, eps=1e-6,
    )

    # 1. Exact transpose parity: dx_col must equal dx_row.t().contiguous() bit-for-bit
    assert torch.equal(dx_col.view(torch.uint8), dx_row.view(torch.uint8).t().contiguous()), (
        "Wave 27 FP8 dx_col != dx_row.t().contiguous()"
    )
    # 2. Exact amax parity vs BF16 dx.abs().max()
    ref_amax = dx_bf16.float().abs().max().view(1)
    assert_parity(amax, ref_amax, atol=1e-5, rtol=1e-5, dtype="fp32", name="wave27_fp8.amax")
    # 3. Dequantized dx_row matches BF16 dx within E5M2 quantization precision
    ref_e5m2 = (dx_bf16.reshape(M, C).float() * scale.item()).clamp(-57344.0, 57344.0).to(torch.float8_e5m2)
    assert_parity(
        dx_row.float(), ref_e5m2.float(), atol=1e-2, rtol=2e-2, min_cos=0.9999, dtype="fp8", name="wave27_fp8.dx_row"
    )
    # 4. dw & db exact parity
    assert_parity(dw_p_fp8.sum(dim=(0, 1)), dw_p_ref.sum(dim=(0, 1)), atol=1e-3, rtol=1e-3, dtype="fp32", name="wave27_fp8.dw")
    if has_bias:
        assert db_p_fp8 is not None and db_p_ref is not None
        assert_parity(db_p_fp8.sum(dim=(0, 1)), db_p_ref.sum(dim=(0, 1)), atol=1e-3, rtol=1e-3, dtype="fp32", name="wave27_fp8.db")

    # 5. Cubin resource ceiling check (REG <= 128, LOCAL == 0, SHARED <= 48 KiB)
    k_fp8 = get_compiled_tilelang_conv_norm_bwd_kernel(
        H=H, K=K, V=V, w_dtype=dtype, b_dtype=dtype,
        has_prefix=has_prefix, has_bias=has_bias, has_dx=True, has_dw=True, has_db=has_bias, fp8_out=True,
    )
    res = inspect_tilelang_conv_norm_resources(k_fp8)
    assert int(res["LOCAL"]) == 0, f"Wave 27 FP8 bwd kernel spilled: {res}"
    assert int(res["REG"]) <= 128, f"Wave 27 FP8 bwd kernel REG > 128: {res}"
    assert int(res["SHARED_TOTAL"]) <= 49152, f"Wave 27 FP8 bwd kernel SHARED > 48 KiB: {res}"


@pytest.mark.gpu
@pytest.mark.tilelang
def test_conv_norm_tl_cubin_resources() -> None:
    """Audit BF16 fwd & bwd TileLang conv-norm cubin resources."""
    require_cuda()
    require_tilelang()

    from speed.gdn2.triton.conv_norm_tilelang import (
        get_compiled_tilelang_conv_norm_bwd_kernel,
        get_compiled_tilelang_conv_norm_fwd_kernel,
        inspect_tilelang_conv_norm_resources,
    )

    k_fwd = get_compiled_tilelang_conv_norm_fwd_kernel(H=20, K=64, V=128)
    k_bwd = get_compiled_tilelang_conv_norm_bwd_kernel(H=20, K=64, V=128)
    for label, k_obj in (("fwd", k_fwd), ("bwd", k_bwd)):
        res = inspect_tilelang_conv_norm_resources(k_obj)
        assert int(res["LOCAL"]) == 0, f"{label} spilled to LOCAL: {res}"
        assert int(res["REG"]) <= 128, f"{label} REG > 128: {res}"
        assert int(res["SHARED_TOTAL"]) <= 49152, f"{label} SHARED > 48 KiB: {res}"
