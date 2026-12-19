"""Phase 1 M3b & Phase 2 M3a Pure CUDA W=4 causal conv1d + SiLU + QK-L2Norm tests.

Covers:
  - L0 CPU: `parse_gdn2_cuda_env()` fail-closed validation (Phase 1+2), `get_gdn2_cuda_stats`
    reset/increment contract, and `auto` yielding to `GDN2_REQUIRE_TILELANG_CONV_NORM=1`.
  - L1 GPU (M3a Fwd): `run_cuda_conv_norm_fwd` & `fused_qkv_conv_silu_l2norm` parity against
    independent PyTorch FP32 `F.conv1d + silu + l2norm` across `K in (64, 128)`, `V=128`,
    `(H, HV) in {(4,4), (4,8)}`, `T in (1, 3, 64, 65, 197, 256)`, `B in (1, 2)`,
    `has_prefix`, `has_bias`, `weight/bias in (bf16, fp32)`, zero-copy strided 16B/8B/2B tiers
    with NaN-poisoned surrounding columns, and fail-closed `stride(2)!=1` / `K=32` / `W!=4`.
  - L1 GPU (M3b BF16 Bwd): `run_cuda_conv_norm_bwd_bf16` parity against an independent PyTorch
    FP32 autograd reference across `K in (64, 128)`, `V=128`, `(H, HV) in {(4,4), (4,8)}`,
    `T in (1, 3, 64, 197, 256, 512)`, `B in (1, 2)`, `has_prefix`, `has_bias`,
    `weight/bias in (bf16, fp32)`, and all `need_dx/need_dw/need_db` subsets.
  - L1 GPU (Wave 27 E5M2): `run_cuda_conv_norm_bwd_e5m2` parity for `dx_row_e5m2`,
    bit-exact `dx_col_e5m2` transpose (`need_wgrad=True` and `need_wgrad=False`),
    unaligned `T=197` byte-store fallback (`B=1` and `B=2`), `fp8_amax`, `dweight`, `dbias`.
  - L2 GPU: end-to-end `fused_qkv_conv_silu_l2norm` forward + backward hit/fallback counters,
    checkpoint replay strided slicing (`conv_fwd_hits == 2`, `conv_bwd_bf16_hits == 1`,
    0 fallbacks), fail-closed `REQUIRE=1` on unsupported shapes, optional TE FP8 E5M2
    `dx_fp8_box` wiring, and `cuobjdump` resource ceilings (`LOCAL=0`, `STACK=0`,
    `SHARED<=32768`).
"""

from __future__ import annotations

from contextlib import contextmanager
import os

import pytest
import torch
import torch.nn.functional as F

from tests.helpers import (
    assert_grad_parity,
    assert_parity,
    poison_cuda_allocator,
    require_cuda,
    require_te,
    require_triton,
)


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


def _golden_conv_silu_l2norm_fp32(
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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Independent FP32 PyTorch reference for causal depthwise conv1d + SiLU + QK L2Norm."""
    B, T, C = x.shape
    W = weight.shape[1]
    xf = x.float()
    if prefix is not None:
        x_cat = torch.cat([prefix.detach().float(), xf], dim=1)
    else:
        x_cat = F.pad(xf, (0, 0, W - 1, 0))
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
    return q, k, v


def _golden_conv_silu_l2norm_bwd_fp32(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    prefix: torch.Tensor | None,
    dq: torch.Tensor,
    dk: torch.Tensor,
    dv: torch.Tensor,
    *,
    H: int,
    HV: int,
    K: int,
    V: int,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Independent FP32 PyTorch autograd backward oracle returning (dx, dw, db)."""
    xr = x.detach().float().requires_grad_(True)
    wr = weight.detach().float().requires_grad_(True)
    br = bias.detach().float().requires_grad_(True) if bias is not None else None
    qr, kr, vr = _golden_conv_silu_l2norm_fp32(
        xr, wr, br, prefix, H=H, HV=HV, K=K, V=V, eps=eps
    )
    torch.autograd.backward((qr, kr, vr), (dq.float(), dk.float(), dv.float()))
    assert xr.grad is not None and wr.grad is not None
    return xr.grad.detach(), wr.grad.detach(), (None if br is None else br.grad.detach())


def _make_realistic_conv_inputs(
    B: int,
    T: int,
    H: int,
    HV: int,
    K: int,
    V: int,
    *,
    device: torch.device,
    has_prefix: bool,
    has_bias: bool,
    wb_dtype: torch.dtype,
    seed: int,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Construct realistic post-in_proj QKV conv inputs with heterogeneous per-channel scales."""
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    C = 2 * H * K + HV * V
    # Heterogeneous channel stds [0.25, 1.15] mirror trained RMSNorm + in_proj outputs
    ch_scale = torch.linspace(0.25, 1.15, C, device=device, dtype=torch.float32)
    x = (torch.randn((B, T, C), device=device, generator=gen, dtype=torch.float32) * ch_scale).to(
        torch.bfloat16
    )
    weight = (
        torch.randn((C, 4), device=device, generator=gen, dtype=torch.float32) * 0.35
    ).to(wb_dtype)
    bias = (
        (torch.randn((C,), device=device, generator=gen, dtype=torch.float32) * 0.15).to(wb_dtype)
        if has_bias
        else None
    )
    prefix = (
        (torch.randn((B, 3, C), device=device, generator=gen, dtype=torch.float32) * ch_scale).to(
            torch.bfloat16
        )
        if has_prefix
        else None
    )
    dq = (torch.randn((B, T, H, K), device=device, generator=gen, dtype=torch.float32) * 0.45).to(
        torch.bfloat16
    )
    dk = (torch.randn((B, T, H, K), device=device, generator=gen, dtype=torch.float32) * 0.45).to(
        torch.bfloat16
    )
    dv = (torch.randn((B, T, HV, V), device=device, generator=gen, dtype=torch.float32) * 0.45).to(
        torch.bfloat16
    )
    return x, weight, bias, prefix, dq, dk, dv


@pytest.mark.cpu
def test_gdn2_cuda_env_stats_and_conv_yielding_cpu() -> None:
    """Validate parse_gdn2_cuda_env() fail-closed rules, stats schema/reset, and auto yielding."""
    from speed.gdn2 import cuda_kernels as mod

    clean_env = {
        "GDN2_CUDA_WY_INTRA_BWD": None,
        "GDN2_REQUIRE_CUDA_WY_INTRA_BWD": None,
        "GDN2_CUDA_CONV_NORM_FWD": None,
        "GDN2_REQUIRE_CUDA_CONV_NORM_FWD": None,
        "GDN2_CUDA_CONV_NORM_BWD": None,
        "GDN2_REQUIRE_CUDA_CONV_NORM_BWD": None,
        "GDN2_CUDA_BWD_DHU": None,
        "GDN2_REQUIRE_CUDA_BWD_DHU": None,
        "GDN2_CUDA_RMSNORM_GATE_BWD": None,
        "GDN2_REQUIRE_CUDA_RMSNORM_GATE_BWD": None,
        "GDN2_CUDA_CONV_LOWRANK_INTRA_WY": None,
        "GDN2_REQUIRE_CUDA_CONV_LOWRANK_INTRA_WY": None,
        "GDN2_CUDA_RECOMPUTE_GATE_WY": None,
        "GDN2_REQUIRE_CUDA_RECOMPUTE_GATE_WY": None,
        "GDN2_CUDA_FWD_H_O_RMSNORM": None,
        "GDN2_REQUIRE_CUDA_FWD_H_O_RMSNORM": None,
        "GDN2_CUDA_BWD_CP_FUSED": None,
        "GDN2_REQUIRE_CUDA_BWD_CP_FUSED": None,
        "GDN2_CUDA_PTXAS_VERBOSE": None,
        "GDN2_CUDA_BUILD_VERBOSE": None,
        "GDN2_REQUIRE_TILELANG_WY_INTRA_FUSED": None,
        "GDN2_REQUIRE_TILELANG_CONV_NORM": None,
        "GDN2_REQUIRE_INTRACARD_CP": None,
    }

    # 1. Defaults & valid overrides
    with _temp_env(clean_env):
        cfg = mod.parse_gdn2_cuda_env()
        assert cfg.wy_intra_mode == "auto"
        assert cfg.wy_intra_require is False
        assert cfg.conv_norm_fwd_mode == "auto"
        assert cfg.conv_norm_fwd_require is False
        assert cfg.conv_norm_mode == "auto"
        assert cfg.conv_norm_require is False
        assert cfg.bwd_dhu_mode == "auto"
        assert cfg.bwd_dhu_require is False
        assert cfg.rmsnorm_gate_bwd_mode == "auto"
        assert cfg.rmsnorm_gate_bwd_require is False
        assert cfg.conv_lowrank_intra_wy_mode == "auto"
        assert cfg.conv_lowrank_intra_wy_require is False
        assert cfg.recompute_gate_wy_mode == "auto"
        assert cfg.recompute_gate_wy_require is False
        assert cfg.fwd_h_o_rmsnorm_mode == "auto"
        assert cfg.fwd_h_o_rmsnorm_require is False
        assert cfg.bwd_cp_fused_mode == "auto"
        assert cfg.bwd_cp_fused_require is False
        assert cfg.ptxas_verbose is False
        assert cfg.build_verbose is False

    with _temp_env(
        {
            **clean_env,
            "GDN2_CUDA_WY_INTRA_BWD": "1",
            "GDN2_REQUIRE_CUDA_WY_INTRA_BWD": "1",
            "GDN2_CUDA_CONV_NORM_FWD": "1",
            "GDN2_REQUIRE_CUDA_CONV_NORM_FWD": "1",
            "GDN2_CUDA_CONV_NORM_BWD": "AUTO",
            "GDN2_REQUIRE_CUDA_CONV_NORM_BWD": "1",
            "GDN2_CUDA_BWD_DHU": "1",
            "GDN2_REQUIRE_CUDA_BWD_DHU": "1",
            "GDN2_CUDA_PTXAS_VERBOSE": "1",
            "GDN2_CUDA_BUILD_VERBOSE": "1",
        }
    ):
        cfg = mod.parse_gdn2_cuda_env()
        assert cfg.wy_intra_mode == "1" and cfg.wy_intra_require is True
        assert cfg.conv_norm_fwd_mode == "1" and cfg.conv_norm_fwd_require is True
        assert cfg.conv_norm_mode == "auto" and cfg.conv_norm_require is True
        assert cfg.bwd_dhu_mode == "1" and cfg.bwd_dhu_require is True
        assert cfg.ptxas_verbose is True and cfg.build_verbose is True

    # 2. Invalid modes & invalid bools raise RuntimeError
    for flag in (
        "GDN2_CUDA_WY_INTRA_BWD",
        "GDN2_CUDA_CONV_NORM_FWD",
        "GDN2_CUDA_CONV_NORM_BWD",
        "GDN2_CUDA_BWD_DHU",
        "GDN2_CUDA_RMSNORM_GATE_BWD",
        "GDN2_CUDA_CONV_LOWRANK_INTRA_WY",
        "GDN2_CUDA_RECOMPUTE_GATE_WY",
        "GDN2_CUDA_FWD_H_O_RMSNORM",
        "GDN2_CUDA_BWD_CP_FUSED",
    ):
        for bad in ("yes", "2", "", "true"):
            with _temp_env({**clean_env, flag: bad}):
                with pytest.raises(RuntimeError, match=flag):
                    mod.parse_gdn2_cuda_env()

    for flag in (
        "GDN2_REQUIRE_CUDA_WY_INTRA_BWD",
        "GDN2_REQUIRE_CUDA_CONV_NORM_FWD",
        "GDN2_REQUIRE_CUDA_CONV_NORM_BWD",
        "GDN2_REQUIRE_CUDA_BWD_DHU",
        "GDN2_REQUIRE_CUDA_RMSNORM_GATE_BWD",
        "GDN2_REQUIRE_CUDA_CONV_LOWRANK_INTRA_WY",
        "GDN2_REQUIRE_CUDA_RECOMPUTE_GATE_WY",
        "GDN2_REQUIRE_CUDA_FWD_H_O_RMSNORM",
        "GDN2_REQUIRE_CUDA_BWD_CP_FUSED",
        "GDN2_CUDA_PTXAS_VERBOSE",
        "GDN2_CUDA_BUILD_VERBOSE",
    ):
        for bad in ("true", "2", "", "auto"):
            with _temp_env({**clean_env, flag: bad}):
                with pytest.raises(RuntimeError, match=flag):
                    mod.parse_gdn2_cuda_env()

    # 3. Conflict detection: REQUIRE=1 + mode=0, and REQUIRE_CUDA=1 + REQUIRE_{TILELANG,INTRACARD_CP}=1
    with _temp_env({**clean_env, "GDN2_CUDA_WY_INTRA_BWD": "0", "GDN2_REQUIRE_CUDA_WY_INTRA_BWD": "1"}):
        with pytest.raises(RuntimeError, match="conflicts"):
            mod.parse_gdn2_cuda_env()

    with _temp_env({**clean_env, "GDN2_CUDA_CONV_NORM_FWD": "0", "GDN2_REQUIRE_CUDA_CONV_NORM_FWD": "1"}):
        with pytest.raises(RuntimeError, match="conflicts"):
            mod.parse_gdn2_cuda_env()

    with _temp_env({**clean_env, "GDN2_CUDA_CONV_NORM_BWD": "0", "GDN2_REQUIRE_CUDA_CONV_NORM_BWD": "1"}):
        with pytest.raises(RuntimeError, match="conflicts"):
            mod.parse_gdn2_cuda_env()

    with _temp_env({**clean_env, "GDN2_CUDA_BWD_DHU": "0", "GDN2_REQUIRE_CUDA_BWD_DHU": "1"}):
        with pytest.raises(RuntimeError, match="conflicts"):
            mod.parse_gdn2_cuda_env()

    with _temp_env(
        {
            **clean_env,
            "GDN2_REQUIRE_CUDA_WY_INTRA_BWD": "1",
            "GDN2_REQUIRE_TILELANG_WY_INTRA_FUSED": "1",
        }
    ):
        with pytest.raises(RuntimeError, match="GDN2_REQUIRE_TILELANG_WY_INTRA_FUSED=1"):
            mod.parse_gdn2_cuda_env()

    with _temp_env(
        {
            **clean_env,
            "GDN2_REQUIRE_CUDA_CONV_NORM_FWD": "1",
            "GDN2_REQUIRE_TILELANG_CONV_NORM": "1",
        }
    ):
        with pytest.raises(RuntimeError, match="GDN2_REQUIRE_TILELANG_CONV_NORM=1"):
            mod.parse_gdn2_cuda_env()

    with _temp_env(
        {
            **clean_env,
            "GDN2_REQUIRE_CUDA_CONV_NORM_BWD": "1",
            "GDN2_REQUIRE_TILELANG_CONV_NORM": "1",
        }
    ):
        with pytest.raises(RuntimeError, match="GDN2_REQUIRE_TILELANG_CONV_NORM=1"):
            mod.parse_gdn2_cuda_env()

    with _temp_env(
        {
            **clean_env,
            "GDN2_REQUIRE_CUDA_BWD_DHU": "1",
            "GDN2_REQUIRE_INTRACARD_CP": "1",
        }
    ):
        with pytest.raises(RuntimeError, match="GDN2_REQUIRE_INTRACARD_CP=1"):
            mod.parse_gdn2_cuda_env()

    # 4. Stats schema (all 23 keys), hit/fallback recording, and reset
    mod.get_gdn2_cuda_stats(reset=True)
    st0 = mod.get_gdn2_cuda_stats()
    assert set(st0.keys()) == {
        "conv_fwd_hits",
        "conv_fwd_fallback_hits",
        "conv_bwd_bf16_hits",
        "conv_bwd_e5m2_hits",
        "conv_bwd_fallback_hits",
        "wy_intra_bwd_hits",
        "wy_intra_bwd_fallback_hits",
        "bwd_dhu_hits",
        "bwd_dhu_fallback_hits",
        "rmsnorm_gate_bwd_hits",
        "rmsnorm_gate_bwd_fallback_hits",
        "conv_lowrank_intra_wy_orig_hits",
        "conv_lowrank_intra_wy_retain_hits",
        "conv_lowrank_intra_wy_fallback_hits",
        "recompute_gate_wy_hits",
        "recompute_gate_wy_fallback_hits",
        "fwd_h_o_rmsnorm_bf16_hits",
        "fwd_h_o_rmsnorm_fp8_hits",
        "fwd_h_o_rmsnorm_cp_hits",
        "fwd_h_o_rmsnorm_fallback_hits",
        "bwd_cp_fused_hits",
        "bwd_cp_fused_fallback_hits",
        "last_fallback_reason",
    }
    assert len(st0) == 23
    assert all(v == 0 for k, v in st0.items() if k != "last_fallback_reason")
    assert st0["last_fallback_reason"] is None

    for hit_kind in (
        "conv_fwd",
        "conv_bwd_bf16",
        "conv_bwd_e5m2",
        "wy_intra_bwd",
        "bwd_dhu",
        "rmsnorm_gate_bwd",
        "conv_lowrank_intra_wy_orig",
        "conv_lowrank_intra_wy_retain",
        "recompute_gate_wy",
        "fwd_h_o_rmsnorm_bf16",
        "fwd_h_o_rmsnorm_fp8",
        "fwd_h_o_rmsnorm_cp",
        "bwd_cp_fused",
    ):
        mod.record_gdn2_cuda_hit(hit_kind)
    mod.record_gdn2_cuda_fallback("conv_fwd", "conv_fwd_test_reason")
    mod.record_gdn2_cuda_fallback("conv_bwd", "conv_test_reason")
    mod.record_gdn2_cuda_fallback("wy_intra_bwd", "wy_test_reason")
    mod.record_gdn2_cuda_fallback("rmsnorm_gate_bwd", "rms_test_reason")
    mod.record_gdn2_cuda_fallback("conv_lowrank_intra_wy", "conv_lr_test_reason")
    mod.record_gdn2_cuda_fallback("recompute_gate_wy", "rec_test_reason")
    mod.record_gdn2_cuda_fallback("fwd_h_o_rmsnorm", "fwd_ho_test_reason")
    mod.record_gdn2_cuda_fallback("bwd_cp_fused", "bwd_cp_test_reason")
    mod.record_gdn2_cuda_fallback("bwd_dhu", "bwd_dhu_test_reason")
    st1 = mod.get_gdn2_cuda_stats(reset=True)
    for k, v in st1.items():
        if k == "last_fallback_reason":
            assert v == "bwd_dhu_test_reason"
        else:
            assert v == 1, f"Expected {k} == 1, got {v}"
    st2 = mod.get_gdn2_cuda_stats()
    assert all(v == 0 for k, v in st2.items() if k != "last_fallback_reason")
    assert st2["last_fallback_reason"] is None

    with pytest.raises(ValueError):
        mod.record_gdn2_cuda_hit("unknown_kind")
    with pytest.raises(ValueError):
        mod.record_gdn2_cuda_fallback("unknown_kind", "r")

    # 5. Yielding contract & CPU fail-closed on can_use_cuda_conv_norm_{fwd,bwd}
    B, T, H, HV, K, V = 1, 64, 4, 4, 64, 128
    C = 2 * H * K + HV * V
    x_cpu = torch.randn((B, T, C), dtype=torch.bfloat16)
    w_cpu = torch.randn((C, 4), dtype=torch.bfloat16)
    b_cpu = torch.randn((C,), dtype=torch.bfloat16)
    pre_cpu = torch.randn((B, 3, C), dtype=torch.bfloat16)
    dq_cpu = torch.randn((B, T, H, K), dtype=torch.bfloat16)
    dk_cpu = torch.randn((B, T, H, K), dtype=torch.bfloat16)
    dv_cpu = torch.randn((B, T, HV, V), dtype=torch.bfloat16)
    conv_fwd_kwargs = dict(
        x=x_cpu,
        weight=w_cpu,
        bias=b_cpu,
        prefix=pre_cpu,
        num_heads=H,
        num_v_heads=HV,
        head_k_dim=K,
        head_v_dim=V,
    )
    conv_kwargs = dict(
        **conv_fwd_kwargs,
        dq=dq_cpu,
        dk=dk_cpu,
        dv=dv_cpu,
    )

    with _temp_env({**clean_env, "GDN2_CUDA_CONV_NORM_FWD": "0"}):
        ok, reason = mod.can_use_cuda_conv_norm_fwd(**conv_fwd_kwargs)
        assert not ok and reason == "disabled"

    with _temp_env(
        {
            **clean_env,
            "GDN2_CUDA_CONV_NORM_FWD": "auto",
            "GDN2_REQUIRE_TILELANG_CONV_NORM": "1",
        }
    ):
        ok, reason = mod.can_use_cuda_conv_norm_fwd(**conv_fwd_kwargs)
        assert not ok and reason == "yielded_to_require_tilelang"

    with _temp_env(
        {
            **clean_env,
            "GDN2_CUDA_CONV_NORM_FWD": "1",
            "GDN2_REQUIRE_CUDA_CONV_NORM_FWD": "1",
        }
    ):
        with pytest.raises(RuntimeError, match="GDN2_REQUIRE_CUDA_CONV_NORM_FWD=1"):
            mod.can_use_cuda_conv_norm_fwd(**conv_fwd_kwargs)

    with _temp_env({**clean_env, "GDN2_CUDA_CONV_NORM_BWD": "0"}):
        ok, reason = mod.can_use_cuda_conv_norm_bwd(**conv_kwargs)
        assert not ok and reason == "disabled"

    with _temp_env(
        {
            **clean_env,
            "GDN2_CUDA_CONV_NORM_BWD": "auto",
            "GDN2_REQUIRE_TILELANG_CONV_NORM": "1",
        }
    ):
        ok, reason = mod.can_use_cuda_conv_norm_bwd(**conv_kwargs)
        assert not ok and reason == "yielded_to_require_tilelang"

    with _temp_env(
        {
            **clean_env,
            "GDN2_CUDA_CONV_NORM_BWD": "1",
            "GDN2_REQUIRE_CUDA_CONV_NORM_BWD": "1",
        }
    ):
        with pytest.raises(RuntimeError, match="GDN2_REQUIRE_CUDA_CONV_NORM_BWD=1"):
            mod.can_use_cuda_conv_norm_bwd(**conv_kwargs)


@pytest.mark.gpu
@pytest.mark.parametrize(
    "tag,B,T,H,HV,K,V,has_prefix,has_bias,wb_dtype",
    [
        ("K64_H4_HV4_T1", 1, 1, 4, 4, 64, 128, False, False, torch.bfloat16),
        ("K64_H4_HV4_T3_pre", 2, 3, 4, 4, 64, 128, True, True, torch.bfloat16),
        ("K64_H4_HV4_T64_fp32wb", 1, 64, 4, 4, 64, 128, True, False, torch.float32),
        ("K64_H4_HV8_T197_gva", 2, 197, 4, 8, 64, 128, True, True, torch.bfloat16),
        ("K64_H4_HV8_T256_nopre", 1, 256, 4, 8, 64, 128, False, True, torch.float32),
        ("K64_H4_HV4_T512_multi_cta", 2, 512, 4, 4, 64, 128, True, True, torch.bfloat16),
        ("K128_H4_HV4_T197_fp32wb", 1, 197, 4, 4, 128, 128, True, True, torch.float32),
        ("K128_H4_HV8_T256_bf16wb", 2, 256, 4, 8, 128, 128, False, False, torch.bfloat16),
    ],
)
def test_cuda_conv_norm_bwd_bf16_parity_gpu(
    tag: str,
    B: int,
    T: int,
    H: int,
    HV: int,
    K: int,
    V: int,
    has_prefix: bool,
    has_bias: bool,
    wb_dtype: torch.dtype,
) -> None:
    """L1 parity of pure CUDA M3b BF16 conv+SiLU+L2Norm backward vs independent FP32 autograd."""
    device = require_cuda()
    from speed.gdn2.cuda_kernels import can_use_cuda_conv_norm_bwd, run_cuda_conv_norm_bwd_bf16

    poison_cuda_allocator(device)
    x, weight, bias, prefix, dq, dk, dv = _make_realistic_conv_inputs(
        B,
        T,
        H,
        HV,
        K,
        V,
        device=device,
        has_prefix=has_prefix,
        has_bias=has_bias,
        wb_dtype=wb_dtype,
        seed=3100 + B * 17 + T * 3 + K + HV * 11,
    )

    with _temp_env({"GDN2_CUDA_CONV_NORM_BWD": "1", "GDN2_REQUIRE_CUDA_CONV_NORM_BWD": "1"}):
        ok, reason = can_use_cuda_conv_norm_bwd(
            x=x,
            weight=weight,
            bias=bias,
            prefix=prefix,
            dq=dq,
            dk=dk,
            dv=dv,
            num_heads=H,
            num_v_heads=HV,
            head_k_dim=K,
            head_v_dim=V,
        )
        assert ok and reason == "ok", (ok, reason)

    dx_ref, dw_ref, db_ref = _golden_conv_silu_l2norm_bwd_fp32(
        x, weight, bias, prefix, dq, dk, dv, H=H, HV=HV, K=K, V=V, eps=1e-6
    )

    dx_cu, dw_cu, db_cu = run_cuda_conv_norm_bwd_bf16(
        x=x,
        weight=weight,
        bias=bias,
        prefix=prefix,
        dq=dq,
        dk=dk,
        dv=dv,
        num_heads=H,
        num_v_heads=HV,
        head_k_dim=K,
        head_v_dim=V,
        eps=1e-6,
        need_dx=True,
        need_dw=True,
        need_db=has_bias,
    )
    assert dx_cu is not None and dx_cu.dtype == torch.bfloat16
    assert dw_cu is not None and dw_cu.dtype == wb_dtype
    if has_bias:
        assert db_cu is not None and db_cu.dtype == wb_dtype
    else:
        assert db_cu is None

    wb_prec = "bf16" if wb_dtype == torch.bfloat16 else "fp32"
    assert_parity(dx_cu, dx_ref, atol=3e-2, rtol=3e-2, min_cos=0.999, dtype="bf16", name=f"{tag}.dx")
    assert_grad_parity(
        dw_cu,
        dw_ref,
        atol=4e-2,
        rtol=4e-2,
        min_cos=0.999,
        max_rel_l2=1.5e-2,
        dtype=wb_prec,
        name=f"{tag}.dw",
    )
    if has_bias:
        assert db_cu is not None and db_ref is not None
        assert_grad_parity(
            db_cu,
            db_ref,
            atol=4e-2,
            rtol=4e-2,
            min_cos=0.999,
            max_rel_l2=1.5e-2,
            dtype=wb_prec,
            name=f"{tag}.db",
        )


@pytest.mark.gpu
@pytest.mark.parametrize(
    "need_dx,need_dw,need_db",
    [
        (True, False, False),
        (False, True, False),
        (False, False, True),
        (True, True, False),
        (True, False, True),
        (False, True, True),
        (False, False, False),
    ],
)
def test_cuda_conv_norm_bwd_need_flags_subsets_gpu(
    need_dx: bool,
    need_dw: bool,
    need_db: bool,
) -> None:
    """Verify all partial (need_dx, need_dw, need_db) subsets compute exact requested outputs only."""
    device = require_cuda()
    from speed.gdn2.cuda_kernels import run_cuda_conv_norm_bwd_bf16

    B, T, H, HV, K, V = 2, 197, 4, 8, 64, 128
    poison_cuda_allocator(device)
    x, weight, bias, prefix, dq, dk, dv = _make_realistic_conv_inputs(
        B,
        T,
        H,
        HV,
        K,
        V,
        device=device,
        has_prefix=True,
        has_bias=True,
        wb_dtype=torch.bfloat16,
        seed=3200 + int(need_dx) * 4 + int(need_dw) * 2 + int(need_db),
    )

    dx_ref, dw_ref, db_ref = _golden_conv_silu_l2norm_bwd_fp32(
        x, weight, bias, prefix, dq, dk, dv, H=H, HV=HV, K=K, V=V, eps=1e-6
    )

    dx_cu, dw_cu, db_cu = run_cuda_conv_norm_bwd_bf16(
        x=x,
        weight=weight,
        bias=bias,
        prefix=prefix,
        dq=dq,
        dk=dk,
        dv=dv,
        num_heads=H,
        num_v_heads=HV,
        head_k_dim=K,
        head_v_dim=V,
        eps=1e-6,
        need_dx=need_dx,
        need_dw=need_dw,
        need_db=need_db,
    )

    if need_dx:
        assert dx_cu is not None
        assert_parity(dx_cu, dx_ref, atol=3e-2, rtol=3e-2, min_cos=0.999, name="subset.dx")
    else:
        assert dx_cu is None

    if need_dw:
        assert dw_cu is not None
        assert_grad_parity(dw_cu, dw_ref, atol=4e-2, rtol=4e-2, min_cos=0.999, name="subset.dw")
    else:
        assert dw_cu is None

    if need_db:
        assert db_cu is not None and db_ref is not None
        assert_grad_parity(db_cu, db_ref, atol=4e-2, rtol=4e-2, min_cos=0.999, name="subset.db")
    else:
        assert db_cu is None


@pytest.mark.gpu
@pytest.mark.parametrize(
    "tag,B,T,H,HV,K,has_prefix,has_bias,need_wgrad",
    [
        ("aligned_K64_col1", 1, 256, 4, 4, 64, True, True, True),
        ("aligned_K64_col0_gva", 2, 512, 4, 8, 64, False, True, False),
        ("unaligned_B1_T197_col1", 1, 197, 4, 4, 64, True, True, True),
        ("unaligned_B2_T197_col1", 2, 197, 4, 4, 64, True, False, True),
        ("K128_T256_col1", 1, 256, 4, 4, 128, True, True, True),
    ],
)
def test_cuda_conv_norm_bwd_e5m2_parity_gpu(
    tag: str,
    B: int,
    T: int,
    H: int,
    HV: int,
    K: int,
    has_prefix: bool,
    has_bias: bool,
    need_wgrad: bool,
) -> None:
    """L1 Wave 27 E5M2 epilogue parity: dx_row, bit-exact dx_col transpose (incl. T=197), amax, dw/db."""
    device = require_cuda()
    if torch.cuda.get_device_capability(device) < (8, 9):
        pytest.skip("SM8.9+ required for hardware FP8 E5M2 conversion")

    from speed.gdn2.cuda_kernels import run_cuda_conv_norm_bwd_bf16, run_cuda_conv_norm_bwd_e5m2

    V = 128
    C = 2 * H * K + HV * V
    M = B * T
    poison_cuda_allocator(device)
    x, weight, bias, prefix, dq, dk, dv = _make_realistic_conv_inputs(
        B,
        T,
        H,
        HV,
        K,
        V,
        device=device,
        has_prefix=has_prefix,
        has_bias=has_bias,
        wb_dtype=torch.bfloat16,
        seed=3300 + B * 13 + T * 5 + K + int(need_wgrad),
    )

    dx_ref_fp32, dw_ref_fp32, db_ref_fp32 = _golden_conv_silu_l2norm_bwd_fp32(
        x, weight, bias, prefix, dq, dk, dv, H=H, HV=HV, K=K, V=V, eps=1e-6
    )
    dx_bf16_cu, _, _ = run_cuda_conv_norm_bwd_bf16(
        x=x,
        weight=weight,
        bias=bias,
        prefix=prefix,
        dq=dq,
        dk=dk,
        dv=dv,
        num_heads=H,
        num_v_heads=HV,
        head_k_dim=K,
        head_v_dim=V,
        eps=1e-6,
        need_dx=True,
        need_dw=False,
        need_db=False,
    )
    assert dx_bf16_cu is not None

    # Choose realistic delayed-scaling factor putting amax in E5M2 sweet spot
    ref_amax_bf16 = dx_ref_fp32.to(torch.bfloat16).float().abs().max().clamp(min=1e-4)
    scale_val = float(1024.0 / ref_amax_bf16.item())
    fp8_scale = torch.tensor([scale_val], device=device, dtype=torch.float32)
    fp8_amax = torch.zeros((1,), device=device, dtype=torch.float32)

    # Pre-fill E5M2 buffers with 0xFF (NaN byte pattern) to expose any unwritten tail/strided bytes
    dx_row = torch.full((M, C), 0xFF, device=device, dtype=torch.uint8).view(torch.float8_e5m2)
    dx_col = (
        torch.full((C, M), 0xFF, device=device, dtype=torch.uint8).view(torch.float8_e5m2)
        if need_wgrad
        else None
    )

    dw_cu, db_cu = run_cuda_conv_norm_bwd_e5m2(
        x=x,
        weight=weight,
        bias=bias,
        prefix=prefix,
        dq=dq,
        dk=dk,
        dv=dv,
        dx_row_e5m2=dx_row,
        dx_col_e5m2=dx_col,
        fp8_scale=fp8_scale,
        fp8_amax=fp8_amax,
        num_heads=H,
        num_v_heads=HV,
        head_k_dim=K,
        head_v_dim=V,
        eps=1e-6,
        need_dw=True,
        need_db=has_bias,
    )

    # 1. Exact bit-for-bit transpose when need_wgrad=True (including unaligned T=197 byte fallback!)
    if need_wgrad:
        assert dx_col is not None
        assert torch.equal(
            dx_col.view(torch.uint8), dx_row.view(torch.uint8).t().contiguous()
        ), f"{tag}: dx_col_e5m2 != dx_row_e5m2.t().contiguous()"

    # 2. fp8_amax matches BF16-rounded dx amax (both vs independent FP32->BF16 ref and CUDA BF16 exact)
    assert_parity(
        fp8_amax,
        dx_bf16_cu.float().abs().max().view(1),
        atol=1e-6,
        rtol=1e-6,
        dtype="fp32",
        name=f"{tag}.amax_vs_bf16_cu",
    )
    assert_parity(
        fp8_amax,
        ref_amax_bf16.view(1),
        atol=3e-2,
        rtol=2e-2,
        dtype="fp32",
        name=f"{tag}.amax_vs_fp32_ref",
    )

    # 3. Verify atomicMax preserves a pre-existing larger amax (non-destructive accumulation)
    hi_amax_val = float(fp8_amax.item()) * 2.5 + 1.0
    fp8_amax_hi = torch.tensor([hi_amax_val], device=device, dtype=torch.float32)
    dx_row_hi = torch.empty((M, C), device=device, dtype=torch.float8_e5m2)
    run_cuda_conv_norm_bwd_e5m2(
        x=x,
        weight=weight,
        bias=bias,
        prefix=prefix,
        dq=dq,
        dk=dk,
        dv=dv,
        dx_row_e5m2=dx_row_hi,
        dx_col_e5m2=None,
        fp8_scale=fp8_scale,
        fp8_amax=fp8_amax_hi,
        num_heads=H,
        num_v_heads=HV,
        head_k_dim=K,
        head_v_dim=V,
        eps=1e-6,
        need_dw=False,
        need_db=False,
    )
    assert float(fp8_amax_hi.item()) == pytest.approx(hi_amax_val, rel=1e-6, abs=1e-6)
    assert torch.equal(dx_row_hi.view(torch.uint8), dx_row.view(torch.uint8)), (
        f"{tag}: dx_row_e5m2 diverged between need_wgrad={need_wgrad} and need_wgrad=False"
    )

    # 4. Dequantized dx_row_e5m2 parity vs independent FP32 autograd & CUDA BF16->E5M2
    deq_dx = dx_row.float() / scale_val
    assert_parity(
        deq_dx,
        dx_ref_fp32.reshape(M, C),
        atol=max(0.15, 0.25 * float(ref_amax_bf16.item())),
        rtol=0.25,
        min_cos=0.995,
        dtype="fp8",
        name=f"{tag}.deq_dx_vs_fp32_ref",
    )
    ref_e5m2_from_bf16 = (
        (dx_bf16_cu.reshape(M, C).float() * scale_val).clamp(-57344.0, 57344.0).to(torch.float8_e5m2)
    )
    assert_parity(
        dx_row.float(),
        ref_e5m2_from_bf16.float(),
        atol=1e-2,
        rtol=2e-2,
        min_cos=0.9999,
        dtype="fp8",
        name=f"{tag}.e5m2_vs_bf16_quant",
    )

    # 5. dweight & dbias parity vs independent FP32 autograd reference
    assert dw_cu is not None
    assert_grad_parity(
        dw_cu, dw_ref_fp32, atol=4e-2, rtol=4e-2, min_cos=0.999, max_rel_l2=1.5e-2, name=f"{tag}.dw"
    )
    if has_bias:
        assert db_cu is not None and db_ref_fp32 is not None
        assert_grad_parity(
            db_cu,
            db_ref_fp32,
            atol=4e-2,
            rtol=4e-2,
            min_cos=0.999,
            max_rel_l2=1.5e-2,
            name=f"{tag}.db",
        )
    else:
        assert db_cu is None


@pytest.mark.gpu
def test_fused_qkv_conv_silu_l2norm_cuda_e2e_and_fail_closed_gpu() -> None:
    """L2: end-to-end fused_qkv_conv_silu_l2norm CUDA counters, parity, yielding, and K=32 fail-closed."""
    device = require_cuda()
    require_triton()

    from speed.gdn2.cuda_kernels import can_use_cuda_conv_norm_bwd, get_gdn2_cuda_stats
    from speed.gdn2.triton.fused_conv_norm import fused_qkv_conv_silu_l2norm, get_fused_conv_norm_stats

    B, T, H, HV, K, V = 2, 197, 4, 8, 64, 128
    poison_cuda_allocator(device)
    x0, w0, b0, pre0, dq0, dk0, dv0 = _make_realistic_conv_inputs(
        B, T, H, HV, K, V, device=device, has_prefix=True, has_bias=True, wb_dtype=torch.bfloat16, seed=3401
    )
    assert b0 is not None

    xr = x0.detach().float().requires_grad_(True)
    wr = w0.detach().float().requires_grad_(True)
    br = b0.detach().float().requires_grad_(True)
    qr, kr, vr = _golden_conv_silu_l2norm_fp32(xr, wr, br, pre0, H=H, HV=HV, K=K, V=V, eps=1e-6)
    torch.autograd.backward((qr, kr, vr), (dq0.float(), dk0.float(), dv0.float()))

    with _temp_env(
        {
            "GDN2_FUSED_CONV_BWD": "1",
            "GDN2_CUDA_CONV_NORM_BWD": "1",
            "GDN2_REQUIRE_CUDA_CONV_NORM_BWD": "1",
            "GDN2_TILELANG_CONV_NORM": "0",
            "GDN2_REQUIRE_TILELANG_CONV_NORM": "0",
        }
    ):
        get_gdn2_cuda_stats(reset=True)
        get_fused_conv_norm_stats(reset=True)
        x_cu = x0.detach().clone().requires_grad_(True)
        w_cu = w0.detach().clone().requires_grad_(True)
        b_cu = b0.detach().clone().requires_grad_(True)
        q_cu, k_cu, v_cu = fused_qkv_conv_silu_l2norm(
            x_cu,
            w_cu,
            b_cu,
            num_heads=H,
            num_v_heads=HV,
            head_k_dim=K,
            head_v_dim=V,
            prefix=pre0,
            eps=1e-6,
        )
        torch.autograd.backward((q_cu, k_cu, v_cu), (dq0, dk0, dv0))
        cu_st = get_gdn2_cuda_stats()
        fn_st = get_fused_conv_norm_stats()

    assert cu_st["conv_bwd_bf16_hits"] == 1, f"Expected conv_bwd_bf16_hits==1, got {cu_st}"
    assert cu_st["conv_bwd_e5m2_hits"] == 0, f"Unexpected E5M2 hit on BF16 call: {cu_st}"
    assert cu_st["conv_bwd_fallback_hits"] == 0, f"Unexpected CUDA fallback: {cu_st}"
    assert fn_st["bwd_single_pass_hits"] == 1 and fn_st["bwd_hits"] == 1, fn_st

    assert_parity(q_cu, qr, atol=3e-2, rtol=3e-2, min_cos=0.999, name="e2e.q")
    assert_parity(k_cu, kr, atol=3e-2, rtol=3e-2, min_cos=0.999, name="e2e.k")
    assert_parity(v_cu, vr, atol=3e-2, rtol=3e-2, min_cos=0.999, name="e2e.v")
    assert x_cu.grad is not None and w_cu.grad is not None and b_cu.grad is not None
    assert xr.grad is not None and wr.grad is not None and br.grad is not None
    assert_parity(x_cu.grad, xr.grad, atol=3e-2, rtol=3e-2, min_cos=0.999, name="e2e.dx")
    assert_grad_parity(w_cu.grad, wr.grad, atol=4e-2, rtol=4e-2, min_cos=0.999, name="e2e.dw")
    assert_grad_parity(b_cu.grad, br.grad, atol=4e-2, rtol=4e-2, min_cos=0.999, name="e2e.db")

    # GPU yielding check: auto mode yields cleanly when TileLang is explicitly required
    with _temp_env(
        {
            "GDN2_CUDA_CONV_NORM_BWD": "auto",
            "GDN2_REQUIRE_CUDA_CONV_NORM_BWD": "0",
            "GDN2_REQUIRE_TILELANG_CONV_NORM": "1",
        }
    ):
        ok, reason = can_use_cuda_conv_norm_bwd(
            x=x0,
            weight=w0,
            bias=b0,
            prefix=pre0,
            dq=dq0,
            dk=dk0,
            dv=dv0,
            num_heads=H,
            num_v_heads=HV,
            head_k_dim=K,
            head_v_dim=V,
        )
        assert not ok and reason == "yielded_to_require_tilelang", (ok, reason)

    # Fail-closed test: unsupported K=32 must raise RuntimeError under GDN2_REQUIRE_CUDA_CONV_NORM_BWD=1
    K_bad = 32
    H_bad, HV_bad, V_bad = 4, 4, 128
    x_b, w_b, b_b, pre_b, dq_b, dk_b, dv_b = _make_realistic_conv_inputs(
        1, 64, H_bad, HV_bad, K_bad, V_bad, device=device, has_prefix=False, has_bias=True, wb_dtype=torch.bfloat16, seed=3409
    )
    with _temp_env(
        {
            "GDN2_FUSED_CONV_BWD": "1",
            "GDN2_CUDA_CONV_NORM_BWD": "1",
            "GDN2_REQUIRE_CUDA_CONV_NORM_BWD": "1",
            "GDN2_TILELANG_CONV_NORM": "0",
            "GDN2_REQUIRE_TILELANG_CONV_NORM": "0",
        }
    ):
        x_req = x_b.detach().clone().requires_grad_(True)
        w_req = w_b.detach().clone().requires_grad_(True)
        b_req = b_b.detach().clone().requires_grad_(True) if b_b is not None else None
        q_b, k_b, v_b = fused_qkv_conv_silu_l2norm(
            x_req,
            w_req,
            b_req,
            num_heads=H_bad,
            num_v_heads=HV_bad,
            head_k_dim=K_bad,
            head_v_dim=V_bad,
            prefix=pre_b,
            eps=1e-6,
        )
        with pytest.raises(RuntimeError, match="unsupported_K=32"):
            torch.autograd.backward((q_b, k_b, v_b), (dq_b, dk_b, dv_b))


@pytest.mark.gpu
@pytest.mark.fp8
def test_fused_qkv_conv_silu_l2norm_cuda_te_fp8_e5m2_box_gpu() -> None:
    """L2 TE FP8 E5M2 dx_fp8_box test verifying conv_bwd_e5m2_hits > 0 and zero fallbacks."""
    device = require_cuda()
    require_triton()
    require_te()
    if torch.cuda.get_device_capability(device) < (8, 9):
        pytest.skip("SM8.9+ required for TE FP8 E5M2 epilogue")

    import transformer_engine_torch as _tex
    from transformer_engine.pytorch.tensor.float8_tensor import Float8Quantizer

    from speed.gdn2.cuda_kernels import get_gdn2_cuda_stats
    from speed.gdn2.triton.fused_conv_norm import fused_qkv_conv_silu_l2norm

    B, T, H, HV, K, V = 1, 256, 4, 4, 64, 128
    poison_cuda_allocator(device)
    x0, w0, b0, pre0, dq0, dk0, dv0 = _make_realistic_conv_inputs(
        B, T, H, HV, K, V, device=device, has_prefix=True, has_bias=True, wb_dtype=torch.bfloat16, seed=3501
    )
    assert b0 is not None
    dx_ref, dw_ref, db_ref = _golden_conv_silu_l2norm_bwd_fp32(
        x0, w0, b0, pre0, dq0, dk0, dv0, H=H, HV=HV, K=K, V=V, eps=1e-6
    )

    ref_amax = dx_ref.to(torch.bfloat16).float().abs().max().clamp(min=1e-4)
    scale = torch.tensor([float(1024.0 / ref_amax.item())], device=device, dtype=torch.float32)
    amax = torch.zeros((1,), device=device, dtype=torch.float32)
    quantizer = Float8Quantizer(
        scale=scale,
        amax=amax,
        fp8_dtype=_tex.DType.kFloat8E5M2,
        rowwise=True,
        columnwise=True,
    )
    dx_fp8_box: dict[str, object] = {
        "quantizer": quantizer,
        "need_wgrad": True,
        "quantized_grad": None,
    }

    with _temp_env(
        {
            "GDN2_FUSED_CONV_BWD": "1",
            "GDN2_CUDA_CONV_NORM_BWD": "1",
            "GDN2_REQUIRE_CUDA_CONV_NORM_BWD": "1",
            "GDN2_TILELANG_CONV_NORM": "0",
            "GDN2_REQUIRE_TILELANG_CONV_NORM": "0",
        }
    ):
        get_gdn2_cuda_stats(reset=True)
        x_cu = x0.detach().clone().requires_grad_(True)
        w_cu = w0.detach().clone().requires_grad_(True)
        b_cu = b0.detach().clone().requires_grad_(True)
        q_cu, k_cu, v_cu = fused_qkv_conv_silu_l2norm(
            x_cu,
            w_cu,
            b_cu,
            num_heads=H,
            num_v_heads=HV,
            head_k_dim=K,
            head_v_dim=V,
            prefix=pre0,
            eps=1e-6,
            dx_fp8_box=dx_fp8_box,
        )
        torch.autograd.backward((q_cu, k_cu, v_cu), (dq0, dk0, dv0))
        st = get_gdn2_cuda_stats()

    assert st["conv_bwd_e5m2_hits"] == 1, f"Expected conv_bwd_e5m2_hits==1, got {st}"
    assert st["conv_bwd_bf16_hits"] == 0, f"Unexpected BF16 hit on TE E5M2 path: {st}"
    assert st["conv_bwd_fallback_hits"] == 0, f"Unexpected CUDA fallback: {st}"
    q_grad = dx_fp8_box["quantized_grad"]
    assert q_grad is not None, "dx_fp8_box['quantized_grad'] was not populated"
    assert_parity(amax, ref_amax.view(1), atol=3e-2, rtol=2e-2, dtype="fp32", name="te_fp8.amax")
    assert w_cu.grad is not None and b_cu.grad is not None and db_ref is not None
    assert_grad_parity(w_cu.grad, dw_ref, atol=4e-2, rtol=4e-2, min_cos=0.999, name="te_fp8.dw")
    assert_grad_parity(b_cu.grad, db_ref, atol=4e-2, rtol=4e-2, min_cos=0.999, name="te_fp8.db")


@pytest.mark.gpu
@pytest.mark.parametrize(
    "tag,col_offset,extra_cols",
    [
        ("align16_extra160", 0, 160),
        ("align8_extra20", 0, 20),
        ("align2_offset1_extra5", 1, 5),
    ],
)
def test_cuda_conv_norm_bwd_strided_alignment_tiers_gpu(
    tag: str,
    col_offset: int,
    extra_cols: int,
) -> None:
    """L1 zero-copy strided x & prefix parity across 16B, 8B, and 2B alignment tiers (BF16 + E5M2)."""
    device = require_cuda()
    from speed.gdn2.cuda_kernels import (
        can_use_cuda_conv_norm_bwd,
        run_cuda_conv_norm_bwd_bf16,
        run_cuda_conv_norm_bwd_e5m2,
    )

    B, T, H, HV, K, V = 2, 197, 4, 4, 64, 128
    C = 2 * H * K + HV * V
    assert extra_cols >= col_offset
    C_total = C + extra_cols
    M = B * T
    poison_cuda_allocator(device)

    x_contig, weight, bias, pre_contig, dq, dk, dv = _make_realistic_conv_inputs(
        B,
        T,
        H,
        HV,
        K,
        V,
        device=device,
        has_prefix=True,
        has_bias=True,
        wb_dtype=torch.bfloat16,
        seed=3600 + col_offset * 31 + extra_cols,
    )
    assert bias is not None and pre_contig is not None

    # Poison unused leading/trailing columns with alternating +/-1e3 so any OOB/wrong-stride read
    # catastrophically corrupts parity.
    poison_pattern = torch.where(
        (torch.arange(C_total, device=device) % 2) == 0,
        torch.tensor(1e3, device=device, dtype=torch.bfloat16),
        torch.tensor(-1e3, device=device, dtype=torch.bfloat16),
    )
    x_big = poison_pattern.view(1, 1, C_total).expand(B, T, C_total).clone()
    x_big[:, :, col_offset : col_offset + C] = x_contig
    x_strided = x_big[:, :, col_offset : col_offset + C]

    pre_big = poison_pattern.view(1, 1, C_total).expand(B, 3, C_total).clone()
    pre_big[:, :, col_offset : col_offset + C] = pre_contig
    pre_strided = pre_big[:, :, col_offset : col_offset + C]

    # Verify each tier actually hits its intended memory-alignment regime
    assert not x_strided.is_contiguous() and x_strided.stride(2) == 1
    assert not pre_strided.is_contiguous() and pre_strided.stride(2) == 1
    if tag == "align16_extra160":
        assert (x_strided.data_ptr() % 16) == 0 and (x_strided.stride(1) % 8) == 0 and (x_strided.stride(0) % 8) == 0
    elif tag == "align8_extra20":
        assert (x_strided.data_ptr() % 8) == 0 and (x_strided.stride(1) % 4) == 0 and (x_strided.stride(1) % 8) != 0
    else:
        assert (x_strided.data_ptr() % 8) != 0 and (x_strided.stride(1) % 2) == 1

    with _temp_env({"GDN2_CUDA_CONV_NORM_BWD": "1", "GDN2_REQUIRE_CUDA_CONV_NORM_BWD": "1"}):
        ok, reason = can_use_cuda_conv_norm_bwd(
            x=x_strided,
            weight=weight,
            bias=bias,
            prefix=pre_strided,
            dq=dq,
            dk=dk,
            dv=dv,
            num_heads=H,
            num_v_heads=HV,
            head_k_dim=K,
            head_v_dim=V,
        )
        assert ok and reason == "ok", f"{tag}: expected eligible, got {(ok, reason)}"

    dx_ref, dw_ref, db_ref = _golden_conv_silu_l2norm_bwd_fp32(
        x_contig, weight, bias, pre_contig, dq, dk, dv, H=H, HV=HV, K=K, V=V, eps=1e-6
    )

    # 1. Direct BF16 strided vs contiguous CUDA & independent FP32 autograd oracle
    dx_c, dw_c, db_c = run_cuda_conv_norm_bwd_bf16(
        x=x_contig,
        weight=weight,
        bias=bias,
        prefix=pre_contig,
        dq=dq,
        dk=dk,
        dv=dv,
        num_heads=H,
        num_v_heads=HV,
        head_k_dim=K,
        head_v_dim=V,
        eps=1e-6,
    )
    dx_s, dw_s, db_s = run_cuda_conv_norm_bwd_bf16(
        x=x_strided,
        weight=weight,
        bias=bias,
        prefix=pre_strided,
        dq=dq,
        dk=dk,
        dv=dv,
        num_heads=H,
        num_v_heads=HV,
        head_k_dim=K,
        head_v_dim=V,
        eps=1e-6,
    )
    assert dx_s is not None and dx_c is not None and dw_s is not None and db_s is not None
    assert db_ref is not None
    assert torch.equal(dx_s, dx_c), f"{tag}: strided BF16 dx != contiguous BF16 dx"
    assert_parity(dx_s, dx_ref, atol=3e-2, rtol=3e-2, min_cos=0.999, name=f"{tag}.bf16.dx")
    assert_grad_parity(dw_s, dw_ref, atol=4e-2, rtol=4e-2, min_cos=0.999, name=f"{tag}.bf16.dw")
    assert_grad_parity(db_s, db_ref, atol=4e-2, rtol=4e-2, min_cos=0.999, name=f"{tag}.bf16.db")
    assert_grad_parity(dw_s, dw_c, atol=2e-2, rtol=2e-2, min_cos=0.9999, name=f"{tag}.bf16.dw_vs_contig")
    assert_grad_parity(db_s, db_c, atol=2e-2, rtol=2e-2, min_cos=0.9999, name=f"{tag}.bf16.db_vs_contig")

    # 2. Direct Wave 27 E5M2 (need_wgrad=True row+col+amax) on strided x & prefix
    if torch.cuda.get_device_capability(device) >= (8, 9):
        ref_amax_bf16 = dx_ref.to(torch.bfloat16).float().abs().max().clamp(min=1e-4)
        scale_val = float(1024.0 / ref_amax_bf16.item())
        fp8_scale = torch.tensor([scale_val], device=device, dtype=torch.float32)

        fp8_amax_c = torch.zeros((1,), device=device, dtype=torch.float32)
        dx_row_c = torch.full((M, C), 0xFF, device=device, dtype=torch.uint8).view(torch.float8_e5m2)
        dx_col_c = torch.full((C, M), 0xFF, device=device, dtype=torch.uint8).view(torch.float8_e5m2)
        run_cuda_conv_norm_bwd_e5m2(
            x=x_contig,
            weight=weight,
            bias=bias,
            prefix=pre_contig,
            dq=dq,
            dk=dk,
            dv=dv,
            dx_row_e5m2=dx_row_c,
            dx_col_e5m2=dx_col_c,
            fp8_scale=fp8_scale,
            fp8_amax=fp8_amax_c,
            num_heads=H,
            num_v_heads=HV,
            head_k_dim=K,
            head_v_dim=V,
            eps=1e-6,
            need_dw=True,
            need_db=True,
        )

        fp8_amax_s = torch.zeros((1,), device=device, dtype=torch.float32)
        dx_row_s = torch.full((M, C), 0xFF, device=device, dtype=torch.uint8).view(torch.float8_e5m2)
        dx_col_s = torch.full((C, M), 0xFF, device=device, dtype=torch.uint8).view(torch.float8_e5m2)
        dw_e5, db_e5 = run_cuda_conv_norm_bwd_e5m2(
            x=x_strided,
            weight=weight,
            bias=bias,
            prefix=pre_strided,
            dq=dq,
            dk=dk,
            dv=dv,
            dx_row_e5m2=dx_row_s,
            dx_col_e5m2=dx_col_s,
            fp8_scale=fp8_scale,
            fp8_amax=fp8_amax_s,
            num_heads=H,
            num_v_heads=HV,
            head_k_dim=K,
            head_v_dim=V,
            eps=1e-6,
            need_dw=True,
            need_db=True,
        )

        assert torch.equal(
            dx_col_s.view(torch.uint8), dx_row_s.view(torch.uint8).t().contiguous()
        ), f"{tag}: strided E5M2 dx_col != dx_row.t().contiguous()"
        assert torch.equal(dx_row_s.view(torch.uint8), dx_row_c.view(torch.uint8)), (
            f"{tag}: strided E5M2 dx_row != contiguous E5M2 dx_row"
        )
        assert_parity(
            fp8_amax_s,
            dx_c.float().abs().max().view(1),
            atol=1e-6,
            rtol=1e-6,
            dtype="fp32",
            name=f"{tag}.e5m2.amax",
        )
        assert dw_e5 is not None and db_e5 is not None
        assert_grad_parity(dw_e5, dw_ref, atol=4e-2, rtol=4e-2, min_cos=0.999, name=f"{tag}.e5m2.dw")
        assert_grad_parity(db_e5, db_ref, atol=4e-2, rtol=4e-2, min_cos=0.999, name=f"{tag}.e5m2.db")


@pytest.mark.gpu
@pytest.mark.parametrize("extra_cols", [20, 160])
def test_fused_qkv_conv_silu_l2norm_checkpoint_replay_strided_gpu(extra_cols: int, monkeypatch) -> None:
    """L2: checkpoint replay preserves strided qkv_raw = in_proj_out[:, :, :C] into CUDA M3a+M3b with 0 fallbacks."""
    device = require_cuda()
    require_triton()

    from fla.ops.kda.replay_cache import checkpoint_replay_contexts
    from speed.gdn2 import cuda_kernels as cuda_kernels_mod
    from speed.gdn2.cuda_kernels import get_gdn2_cuda_stats
    from speed.gdn2.triton.fused_conv_norm import fused_qkv_conv_silu_l2norm

    B, T, H, HV, K, V = 2, 197, 4, 4, 64, 128
    C = 2 * H * K + HV * V
    C_total = C + extra_cols
    poison_cuda_allocator(device)

    x0, w0, b0, pre0, dq0, dk0, dv0 = _make_realistic_conv_inputs(
        B, T, H, HV, K, V, device=device, has_prefix=True, has_bias=True, wb_dtype=torch.bfloat16, seed=3700 + extra_cols
    )
    assert b0 is not None and pre0 is not None
    xr = x0.detach().float().requires_grad_(True)
    wr = w0.detach().float().requires_grad_(True)
    br = b0.detach().float().requires_grad_(True)
    q_ref, k_ref, v_ref = _golden_conv_silu_l2norm_fp32(
        xr, wr, br, pre0, H=H, HV=HV, K=K, V=V, eps=1e-6
    )
    torch.autograd.backward((q_ref, k_ref, v_ref), (dq0.float(), dk0.float(), dv0.float()))
    dx_ref, dw_ref, db_ref = xr.grad, wr.grad, br.grad
    assert dx_ref is not None and dw_ref is not None and db_ref is not None

    # Pack qkv_raw inside wider in_proj_out with poisoned trailing columns
    in_proj_data = torch.full((B, T, C_total), 1e3, device=device, dtype=torch.bfloat16)
    in_proj_data[:, :, :C] = x0
    in_proj_out = in_proj_data.detach().clone().requires_grad_(True)

    pre_big = torch.full((B, 3, C_total), -1e3, device=device, dtype=torch.bfloat16)
    pre_big[:, :, :C] = pre0
    pre_strided = pre_big[:, :, :C]

    w_cu = w0.detach().clone().requires_grad_(True)
    b_cu = b0.detach().clone().requires_grad_(True)

    # Spy on can_use_cuda_conv_norm_{fwd,bwd} to prove orig_fwd, replay_fwd, and bwd all receive strided x
    orig_can_use_fwd = cuda_kernels_mod.can_use_cuda_conv_norm_fwd
    orig_can_use_bwd = cuda_kernels_mod.can_use_cuda_conv_norm_bwd
    observed_fwd: list[dict[str, object]] = []
    observed_bwd: list[dict[str, object]] = []

    def _spy_can_use_fwd(*args, **kwargs):
        x_arg = kwargs.get("x")
        pre_arg = kwargs.get("prefix")
        observed_fwd.append(
            {
                "x_contig": x_arg.is_contiguous() if x_arg is not None else None,
                "x_stride": tuple(x_arg.stride()) if x_arg is not None else None,
                "pre_contig": pre_arg.is_contiguous() if pre_arg is not None else None,
            }
        )
        return orig_can_use_fwd(*args, **kwargs)

    def _spy_can_use_bwd(*args, **kwargs):
        x_arg = kwargs.get("x")
        pre_arg = kwargs.get("prefix")
        observed_bwd.append(
            {
                "x_contig": x_arg.is_contiguous() if x_arg is not None else None,
                "x_stride": tuple(x_arg.stride()) if x_arg is not None else None,
                "pre_contig": pre_arg.is_contiguous() if pre_arg is not None else None,
            }
        )
        return orig_can_use_bwd(*args, **kwargs)

    monkeypatch.setattr(cuda_kernels_mod, "can_use_cuda_conv_norm_fwd", _spy_can_use_fwd)
    monkeypatch.setattr(cuda_kernels_mod, "can_use_cuda_conv_norm_bwd", _spy_can_use_bwd)

    def _ckpt_block(inp: torch.Tensor, w: torch.Tensor, b: torch.Tensor):
        qkv_raw = inp[:, :, :C]
        assert not qkv_raw.is_contiguous()
        return fused_qkv_conv_silu_l2norm(
            qkv_raw,
            w,
            b,
            num_heads=H,
            num_v_heads=HV,
            head_k_dim=K,
            head_v_dim=V,
            prefix=pre_strided,
            eps=1e-6,
        )

    with _temp_env(
        {
            "KDA_REPLAY_REUSE": "1",
            "GDN2_FUSED_CONV_BWD": "1",
            "GDN2_CUDA_CONV_NORM_FWD": "1",
            "GDN2_REQUIRE_CUDA_CONV_NORM_FWD": "1",
            "GDN2_CUDA_CONV_NORM_BWD": "1",
            "GDN2_REQUIRE_CUDA_CONV_NORM_BWD": "1",
            "GDN2_TILELANG_CONV_NORM": "0",
            "GDN2_REQUIRE_TILELANG_CONV_NORM": "0",
        }
    ):
        get_gdn2_cuda_stats(reset=True)
        q_out, k_out, v_out = torch.utils.checkpoint.checkpoint(
            _ckpt_block,
            in_proj_out,
            w_cu,
            b_cu,
            use_reentrant=False,
            context_fn=checkpoint_replay_contexts,
        )
        torch.autograd.backward((q_out, k_out, v_out), (dq0, dk0, dv0))
        cu_st = get_gdn2_cuda_stats()

    assert cu_st["conv_fwd_hits"] == 2, f"extra={extra_cols}: expected conv_fwd_hits==2 (orig+replay), got {cu_st}"
    assert cu_st["conv_fwd_fallback_hits"] == 0, f"extra={extra_cols}: unexpected fwd fallback: {cu_st}"
    assert cu_st["conv_bwd_bf16_hits"] == 1, f"extra={extra_cols}: expected conv_bwd_bf16_hits==1, got {cu_st}"
    assert cu_st["conv_bwd_fallback_hits"] == 0, f"extra={extra_cols}: unexpected bwd fallback: {cu_st}"
    assert len(observed_fwd) == 2, f"Expected 2 forward eligibility calls (orig+replay), got {observed_fwd}"
    for idx, obs in enumerate(observed_fwd):
        assert obs["x_contig"] is False, f"Expected strided x in fwd[{idx}], got {obs}"
        assert obs["x_stride"] == (T * C_total, C_total, 1), obs
        assert obs["pre_contig"] is False, f"Expected strided prefix in fwd[{idx}], got {obs}"
    assert len(observed_bwd) == 1, f"Expected 1 backward eligibility call, got {observed_bwd}"
    assert observed_bwd[0]["x_contig"] is False, f"Expected strided x in replay bwd, got {observed_bwd}"
    assert observed_bwd[0]["x_stride"] == (T * C_total, C_total, 1), observed_bwd
    assert observed_bwd[0]["pre_contig"] is False, f"Expected strided prefix in replay bwd, got {observed_bwd}"

    assert_parity(q_out, q_ref, atol=2e-2, rtol=2e-2, min_cos=0.999, name=f"ckpt_strided_{extra_cols}.q")
    assert_parity(k_out, k_ref, atol=2e-2, rtol=2e-2, min_cos=0.999, name=f"ckpt_strided_{extra_cols}.k")
    assert_parity(v_out, v_ref, atol=2e-2, rtol=2e-2, min_cos=0.999, name=f"ckpt_strided_{extra_cols}.v")

    assert in_proj_out.grad is not None and w_cu.grad is not None and b_cu.grad is not None
    assert_parity(
        in_proj_out.grad[:, :, :C], dx_ref, atol=3e-2, rtol=3e-2, min_cos=0.999, name=f"ckpt_strided_{extra_cols}.dx"
    )
    assert torch.equal(
        in_proj_out.grad[:, :, C:], torch.zeros_like(in_proj_out.grad[:, :, C:])
    ), f"extra={extra_cols}: non-zero gradient bled into trailing in_proj_out[:, :, C:] columns"
    assert_grad_parity(w_cu.grad, dw_ref, atol=4e-2, rtol=4e-2, min_cos=0.999, name=f"ckpt_strided_{extra_cols}.dw")
    assert_grad_parity(b_cu.grad, db_ref, atol=4e-2, rtol=4e-2, min_cos=0.999, name=f"ckpt_strided_{extra_cols}.db")


@pytest.mark.gpu
def test_cuda_conv_norm_bwd_non_unit_last_stride_fail_closed_gpu() -> None:
    """L1 fail-closed: stride(2) != 1 on x or prefix is rejected and raises under REQUIRE=1."""
    device = require_cuda()
    from speed.gdn2.cuda_kernels import can_use_cuda_conv_norm_bwd

    B, T, H, HV, K, V = 2, 64, 4, 4, 64, 128
    x0, w0, b0, pre0, dq0, dk0, dv0 = _make_realistic_conv_inputs(
        B, T, H, HV, K, V, device=device, has_prefix=True, has_bias=True, wb_dtype=torch.bfloat16, seed=3801
    )
    assert pre0 is not None

    x_bad = x0.transpose(1, 2).contiguous().transpose(1, 2)
    pre_bad = pre0.transpose(1, 2).contiguous().transpose(1, 2)
    assert x_bad.shape == x0.shape and x_bad.stride(2) == T and x_bad.stride(2) != 1
    assert pre_bad.shape == pre0.shape and pre_bad.stride(2) == 3 and pre_bad.stride(2) != 1

    with _temp_env(
        {
            "GDN2_CUDA_CONV_NORM_BWD": "1",
            "GDN2_REQUIRE_CUDA_CONV_NORM_BWD": "0",
            "GDN2_REQUIRE_TILELANG_CONV_NORM": "0",
        }
    ):
        ok_x, reason_x = can_use_cuda_conv_norm_bwd(
            x=x_bad,
            weight=w0,
            bias=b0,
            prefix=pre0,
            dq=dq0,
            dk=dk0,
            dv=dv0,
            num_heads=H,
            num_v_heads=HV,
            head_k_dim=K,
            head_v_dim=V,
        )
        assert not ok_x and "x_unsupported_stride" in reason_x, (ok_x, reason_x)

        ok_p, reason_p = can_use_cuda_conv_norm_bwd(
            x=x0,
            weight=w0,
            bias=b0,
            prefix=pre_bad,
            dq=dq0,
            dk=dk0,
            dv=dv0,
            num_heads=H,
            num_v_heads=HV,
            head_k_dim=K,
            head_v_dim=V,
        )
        assert not ok_p and "unsupported_prefix" in reason_p, (ok_p, reason_p)

    with _temp_env(
        {
            "GDN2_CUDA_CONV_NORM_BWD": "1",
            "GDN2_REQUIRE_CUDA_CONV_NORM_BWD": "1",
            "GDN2_REQUIRE_TILELANG_CONV_NORM": "0",
        }
    ):
        with pytest.raises(RuntimeError, match="x_unsupported_stride"):
            can_use_cuda_conv_norm_bwd(
                x=x_bad,
                weight=w0,
                bias=b0,
                prefix=pre0,
                dq=dq0,
                dk=dk0,
                dv=dv0,
                num_heads=H,
                num_v_heads=HV,
                head_k_dim=K,
                head_v_dim=V,
            )

        with pytest.raises(RuntimeError, match="unsupported_prefix"):
            can_use_cuda_conv_norm_bwd(
                x=x0,
                weight=w0,
                bias=b0,
                prefix=pre_bad,
                dq=dq0,
                dk=dk0,
                dv=dv0,
                num_heads=H,
                num_v_heads=HV,
                head_k_dim=K,
                head_v_dim=V,
            )


@pytest.mark.gpu
def test_cuda_conv_norm_bwd_cubin_resources_gpu() -> None:
    """Audit M3b compiled CUDA kernel resources via cuobjdump: LOCAL==0, STACK==0, SHARED<=32 KiB."""
    require_cuda()
    from speed.gdn2.cuda_kernels import inspect_gdn2_cuda_kernel_resources

    res = inspect_gdn2_cuda_kernel_resources("gdn2_conv_silu_l2norm_w4_bwd_kernel")
    assert int(res["count"]) >= 6, f"Expected >= 6 M3b template instantiations, got {res}"
    assert int(res["max_LOCAL"]) == 0, f"M3b CUDA kernel spilled to LOCAL: {res}"
    assert int(res["max_STACK"]) == 0, f"M3b CUDA kernel used STACK: {res}"
    assert int(res["max_SHARED"]) <= 32768, f"M3b CUDA kernel exceeded 32 KiB SMEM: {res}"


@pytest.mark.gpu
@pytest.mark.parametrize(
    "tag,B,T,H,HV,K,V,has_prefix,has_bias,wb_dtype",
    [
        ("K64_H4_HV4_T1", 1, 1, 4, 4, 64, 128, False, False, torch.bfloat16),
        ("K64_H4_HV4_T3_pre_bias", 2, 3, 4, 4, 64, 128, True, True, torch.bfloat16),
        ("K64_H4_HV4_T64_fp32wb", 1, 64, 4, 4, 64, 128, True, False, torch.float32),
        ("K64_H4_HV8_T65_gva_pre", 2, 65, 4, 8, 64, 128, True, True, torch.bfloat16),
        ("K64_H4_HV8_T197_gva_nopre", 2, 197, 4, 8, 64, 128, False, True, torch.float32),
        ("K64_H4_HV4_T256_pre_fp32wb", 1, 256, 4, 4, 64, 128, True, True, torch.float32),
        ("K128_H4_HV4_T65_pre_bf16wb", 1, 65, 4, 4, 128, 128, True, False, torch.bfloat16),
        ("K128_H4_HV8_T197_fp32wb", 2, 197, 4, 8, 128, 128, True, True, torch.float32),
        ("K128_H4_HV8_T256_nopre_nobias", 2, 256, 4, 8, 128, 128, False, False, torch.bfloat16),
    ],
)
def test_cuda_conv_norm_fwd_parity_gpu(
    tag: str,
    B: int,
    T: int,
    H: int,
    HV: int,
    K: int,
    V: int,
    has_prefix: bool,
    has_bias: bool,
    wb_dtype: torch.dtype,
) -> None:
    """L1 parity of pure CUDA M3a conv+SiLU+L2Norm forward & fused_qkv_conv_silu_l2norm vs FP32 oracle."""
    device = require_cuda()
    require_triton()

    from speed.gdn2.cuda_kernels import (
        can_use_cuda_conv_norm_fwd,
        get_gdn2_cuda_stats,
        run_cuda_conv_norm_fwd,
    )
    from speed.gdn2.triton.fused_conv_norm import fused_qkv_conv_silu_l2norm, get_fused_conv_norm_stats

    poison_cuda_allocator(device)
    x, weight, bias, prefix, _, _, _ = _make_realistic_conv_inputs(
        B,
        T,
        H,
        HV,
        K,
        V,
        device=device,
        has_prefix=has_prefix,
        has_bias=has_bias,
        wb_dtype=wb_dtype,
        seed=5100 + B * 19 + T * 5 + K + HV * 13,
    )

    with _temp_env({"GDN2_CUDA_CONV_NORM_FWD": "1", "GDN2_REQUIRE_CUDA_CONV_NORM_FWD": "1"}):
        ok, reason = can_use_cuda_conv_norm_fwd(
            x=x,
            weight=weight,
            bias=bias,
            prefix=prefix,
            num_heads=H,
            num_v_heads=HV,
            head_k_dim=K,
            head_v_dim=V,
        )
        assert ok and reason == "ok", (ok, reason)

    q_ref, k_ref, v_ref = _golden_conv_silu_l2norm_fp32(
        x, weight, bias, prefix, H=H, HV=HV, K=K, V=V, eps=1e-6
    )

    # 1. Direct CUDA M3a kernel call
    q_dir, k_dir, v_dir = run_cuda_conv_norm_fwd(
        x=x,
        weight=weight,
        bias=bias,
        prefix=prefix,
        num_heads=H,
        num_v_heads=HV,
        head_k_dim=K,
        head_v_dim=V,
        eps=1e-6,
    )
    assert q_dir.dtype == torch.bfloat16 and q_dir.shape == (B, T, H, K) and q_dir.is_contiguous()
    assert k_dir.dtype == torch.bfloat16 and k_dir.shape == (B, T, H, K) and k_dir.is_contiguous()
    assert v_dir.dtype == torch.bfloat16 and v_dir.shape == (B, T, HV, V) and v_dir.is_contiguous()

    # 2. End-to-end fused_qkv_conv_silu_l2norm dispatch with fail-closed counters
    with _temp_env(
        {
            "GDN2_CUDA_CONV_NORM_FWD": "1",
            "GDN2_REQUIRE_CUDA_CONV_NORM_FWD": "1",
            "GDN2_TILELANG_CONV_NORM": "0",
            "GDN2_REQUIRE_TILELANG_CONV_NORM": "0",
        }
    ):
        get_gdn2_cuda_stats(reset=True)
        get_fused_conv_norm_stats(reset=True)
        q_e2e, k_e2e, v_e2e = fused_qkv_conv_silu_l2norm(
            x,
            weight,
            bias,
            num_heads=H,
            num_v_heads=HV,
            head_k_dim=K,
            head_v_dim=V,
            prefix=prefix,
            eps=1e-6,
        )
        cu_st = get_gdn2_cuda_stats()
        fn_st = get_fused_conv_norm_stats()

    assert cu_st["conv_fwd_hits"] == 1, f"{tag}: expected conv_fwd_hits==1, got {cu_st}"
    assert cu_st["conv_fwd_fallback_hits"] == 0, f"{tag}: unexpected fwd fallback: {cu_st}"
    assert fn_st["fwd_hits"] == 1, fn_st

    assert torch.equal(q_dir, q_e2e), f"{tag}: direct q != e2e q"
    assert torch.equal(k_dir, k_e2e), f"{tag}: direct k != e2e k"
    assert torch.equal(v_dir, v_e2e), f"{tag}: direct v != e2e v"

    assert_parity(q_e2e, q_ref, atol=2e-2, rtol=2e-2, min_cos=0.999, name=f"{tag}.fwd.q")
    assert_parity(k_e2e, k_ref, atol=2e-2, rtol=2e-2, min_cos=0.999, name=f"{tag}.fwd.k")
    assert_parity(v_e2e, v_ref, atol=2e-2, rtol=2e-2, min_cos=0.999, name=f"{tag}.fwd.v")


@pytest.mark.gpu
@pytest.mark.parametrize(
    "tag,col_offset,extra_cols,T",
    [
        ("align16_extra160_T65", 0, 160, 65),
        ("align16_extra160_T197", 0, 160, 197),
        ("align8_extra20_T65", 0, 20, 65),
        ("align8_extra20_T197", 0, 20, 197),
        ("align2_offset1_extra5_T65", 1, 5, 65),
        ("align2_offset1_extra5_T197", 1, 5, 197),
    ],
)
def test_cuda_conv_norm_fwd_strided_alignment_tiers_gpu(
    tag: str,
    col_offset: int,
    extra_cols: int,
    T: int,
) -> None:
    """L1 zero-copy strided x & prefix forward parity across 16B, 8B, and 2B tiers with NaN-poisoned neighbors."""
    device = require_cuda()
    from speed.gdn2.cuda_kernels import can_use_cuda_conv_norm_fwd, run_cuda_conv_norm_fwd

    B, H, HV, K, V = 2, 4, 4, 64, 128
    C = 2 * H * K + HV * V
    assert extra_cols >= col_offset
    C_total = C + extra_cols
    poison_cuda_allocator(device)

    x_contig, weight, bias, pre_contig, _, _, _ = _make_realistic_conv_inputs(
        B,
        T,
        H,
        HV,
        K,
        V,
        device=device,
        has_prefix=True,
        has_bias=True,
        wb_dtype=torch.bfloat16,
        seed=5200 + col_offset * 31 + extra_cols + T,
    )
    assert bias is not None and pre_contig is not None

    # Fill surrounding columns with NaN so any out-of-bounds or wrong-stride read immediately triggers NaN.
    x_big = torch.full((B, T, C_total), float("nan"), device=device, dtype=torch.bfloat16)
    x_big[:, :, col_offset : col_offset + C] = x_contig
    x_strided = x_big[:, :, col_offset : col_offset + C]

    pre_big = torch.full((B, 3, C_total), float("nan"), device=device, dtype=torch.bfloat16)
    pre_big[:, :, col_offset : col_offset + C] = pre_contig
    pre_strided = pre_big[:, :, col_offset : col_offset + C]

    assert not x_strided.is_contiguous() and x_strided.stride(2) == 1
    assert not pre_strided.is_contiguous() and pre_strided.stride(2) == 1
    if tag.startswith("align16"):
        assert (x_strided.data_ptr() % 16) == 0 and (x_strided.stride(1) % 8) == 0 and (x_strided.stride(0) % 8) == 0
    elif tag.startswith("align8"):
        assert (x_strided.data_ptr() % 8) == 0 and (x_strided.stride(1) % 4) == 0 and (x_strided.stride(1) % 8) != 0
    else:
        assert (x_strided.data_ptr() % 8) != 0 and (x_strided.stride(1) % 2) == 1

    with _temp_env({"GDN2_CUDA_CONV_NORM_FWD": "1", "GDN2_REQUIRE_CUDA_CONV_NORM_FWD": "1"}):
        ok, reason = can_use_cuda_conv_norm_fwd(
            x=x_strided,
            weight=weight,
            bias=bias,
            prefix=pre_strided,
            num_heads=H,
            num_v_heads=HV,
            head_k_dim=K,
            head_v_dim=V,
        )
        assert ok and reason == "ok", f"{tag}: expected eligible, got {(ok, reason)}"

    q_ref, k_ref, v_ref = _golden_conv_silu_l2norm_fp32(
        x_contig, weight, bias, pre_contig, H=H, HV=HV, K=K, V=V, eps=1e-6
    )

    q_c, k_c, v_c = run_cuda_conv_norm_fwd(
        x=x_contig,
        weight=weight,
        bias=bias,
        prefix=pre_contig,
        num_heads=H,
        num_v_heads=HV,
        head_k_dim=K,
        head_v_dim=V,
        eps=1e-6,
    )
    q_s, k_s, v_s = run_cuda_conv_norm_fwd(
        x=x_strided,
        weight=weight,
        bias=bias,
        prefix=pre_strided,
        num_heads=H,
        num_v_heads=HV,
        head_k_dim=K,
        head_v_dim=V,
        eps=1e-6,
    )

    assert torch.equal(q_s, q_c), f"{tag}: strided q != contiguous q"
    assert torch.equal(k_s, k_c), f"{tag}: strided k != contiguous k"
    assert torch.equal(v_s, v_c), f"{tag}: strided v != contiguous v"
    assert_parity(q_s, q_ref, atol=2e-2, rtol=2e-2, min_cos=0.999, name=f"{tag}.q")
    assert_parity(k_s, k_ref, atol=2e-2, rtol=2e-2, min_cos=0.999, name=f"{tag}.k")
    assert_parity(v_s, v_ref, atol=2e-2, rtol=2e-2, min_cos=0.999, name=f"{tag}.v")


@pytest.mark.gpu
def test_cuda_conv_norm_fwd_fail_closed_gpu() -> None:
    """L1 fail-closed: stride(2)!=1 on x/prefix, K=32, and W!=4 raise under REQUIRE=1; auto yields to TileLang."""
    device = require_cuda()
    require_triton()
    from speed.gdn2.cuda_kernels import can_use_cuda_conv_norm_fwd
    from speed.gdn2.triton.fused_conv_norm import fused_qkv_conv_silu_l2norm

    B, T, H, HV, K, V = 2, 64, 4, 4, 64, 128
    x0, w0, b0, pre0, _, _, _ = _make_realistic_conv_inputs(
        B, T, H, HV, K, V, device=device, has_prefix=True, has_bias=True, wb_dtype=torch.bfloat16, seed=5301
    )
    assert pre0 is not None

    x_bad = x0.transpose(1, 2).contiguous().transpose(1, 2)
    pre_bad = pre0.transpose(1, 2).contiguous().transpose(1, 2)
    assert x_bad.shape == x0.shape and x_bad.stride(2) != 1
    assert pre_bad.shape == pre0.shape and pre_bad.stride(2) != 1

    with _temp_env(
        {
            "GDN2_CUDA_CONV_NORM_FWD": "auto",
            "GDN2_REQUIRE_CUDA_CONV_NORM_FWD": "0",
            "GDN2_REQUIRE_TILELANG_CONV_NORM": "1",
        }
    ):
        ok_y, reason_y = can_use_cuda_conv_norm_fwd(
            x=x0, weight=w0, bias=b0, prefix=pre0, num_heads=H, num_v_heads=HV, head_k_dim=K, head_v_dim=V
        )
        assert not ok_y and reason_y == "yielded_to_require_tilelang", (ok_y, reason_y)

    with _temp_env(
        {
            "GDN2_CUDA_CONV_NORM_FWD": "1",
            "GDN2_REQUIRE_CUDA_CONV_NORM_FWD": "0",
            "GDN2_REQUIRE_TILELANG_CONV_NORM": "0",
        }
    ):
        ok_x, reason_x = can_use_cuda_conv_norm_fwd(
            x=x_bad, weight=w0, bias=b0, prefix=pre0, num_heads=H, num_v_heads=HV, head_k_dim=K, head_v_dim=V
        )
        assert not ok_x and reason_x, (ok_x, reason_x)

        ok_p, reason_p = can_use_cuda_conv_norm_fwd(
            x=x0, weight=w0, bias=b0, prefix=pre_bad, num_heads=H, num_v_heads=HV, head_k_dim=K, head_v_dim=V
        )
        assert not ok_p and reason_p, (ok_p, reason_p)

    with _temp_env(
        {
            "GDN2_CUDA_CONV_NORM_FWD": "1",
            "GDN2_REQUIRE_CUDA_CONV_NORM_FWD": "1",
            "GDN2_TILELANG_CONV_NORM": "0",
            "GDN2_REQUIRE_TILELANG_CONV_NORM": "0",
        }
    ):
        with pytest.raises(RuntimeError):
            can_use_cuda_conv_norm_fwd(
                x=x_bad, weight=w0, bias=b0, prefix=pre0, num_heads=H, num_v_heads=HV, head_k_dim=K, head_v_dim=V
            )
        with pytest.raises(RuntimeError):
            can_use_cuda_conv_norm_fwd(
                x=x0, weight=w0, bias=b0, prefix=pre_bad, num_heads=H, num_v_heads=HV, head_k_dim=K, head_v_dim=V
            )

        # Unsupported K=32 fails closed through fused_qkv_conv_silu_l2norm
        x32, w32, b32, pre32, _, _, _ = _make_realistic_conv_inputs(
            1, 64, 4, 4, 32, 128, device=device, has_prefix=False, has_bias=True, wb_dtype=torch.bfloat16, seed=5302
        )
        with pytest.raises(RuntimeError):
            fused_qkv_conv_silu_l2norm(
                x32, w32, b32, num_heads=4, num_v_heads=4, head_k_dim=32, head_v_dim=128, prefix=pre32, eps=1e-6
            )

        # Unsupported W=3 != 4 fails closed through fused_qkv_conv_silu_l2norm
        C = 2 * H * K + HV * V
        w3 = torch.randn((C, 3), device=device, dtype=torch.bfloat16)
        with pytest.raises(RuntimeError):
            fused_qkv_conv_silu_l2norm(
                x0, w3, b0, num_heads=H, num_v_heads=HV, head_k_dim=K, head_v_dim=V, prefix=None, eps=1e-6
            )


@pytest.mark.gpu
def test_cuda_conv_norm_fwd_cubin_resources_gpu() -> None:
    """Audit M3a compiled CUDA kernel resources via cuobjdump: LOCAL==0, STACK==0, SHARED<=32 KiB."""
    require_cuda()
    from speed.gdn2.cuda_kernels import inspect_gdn2_cuda_kernel_resources

    res = inspect_gdn2_cuda_kernel_resources("gdn2_conv_silu_l2norm_w4_fwd_kernel")
    assert int(res["count"]) >= 2, f"Expected >= 2 M3a template instantiations (K=64/128), got {res}"
    assert int(res["max_LOCAL"]) == 0, f"M3a CUDA kernel spilled to LOCAL: {res}"
    assert int(res["max_STACK"]) == 0, f"M3a CUDA kernel used STACK: {res}"
    assert int(res["max_SHARED"]) <= 32768, f"M3a CUDA kernel exceeded 32 KiB SMEM: {res}"
