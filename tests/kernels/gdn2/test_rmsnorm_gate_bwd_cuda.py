"""Independent L0/L1/L2 Tests for M2 Pure CUDA 5-in-1 `rmsnorm_gate_lowrank_bwd`.

Covers:
  - L0 CPU: `can_use_cuda_rmsnorm_gate_lowrank_bwd` disabled / fail-closed `REQUIRE=1`.
  - L1 GPU: `run_cuda_rmsnorm_gate_lowrank_bwd` parity against an independent PyTorch
    FP32 autograd reference (using `torch.sigmoid` gating per `native.py`) across:
      * Opt-2 zero-atomic persistent Split-M path (`R <= 128`: `R in (64, 128)`, `V in (64, 96, 128)`);
        `R > 128` fails closed / declines to Triton fallback
      * Non-multiple-of-16 `M in (1, 15, 17, 33, 257, 1025)` (`BM=16` boundaries)
      * Non-contiguous strided `g0` (`fgbw_down`-style slice with NaN-poisoned neighbors)
      * Unaligned strided `dg0_out` (`sdg0_m` misaligned 2B/4B/8B with canary guards)
      * Allocator AND explicit output buffer NaN-poisoning (`dg0_out`, `dg_w`, `dg_b`, `do_core`,
        `d_norm_weight`) proving zero uninitialized reads with no `partial_dgw`/`partial_dgb` memset
      * Exhaustive all 16 `(need_dg0, need_nw, need_dgw, need_dgb)` combinations (`R=64, 128`)
      * `accum_wgrad_inplace=True/False`, `accum_bgrad_inplace=True/False`, FP32/BF16 weights/outputs
      * Production `HV=20, V=128, R=128, M=2048` multi-head cross-head `dg0` L2 accumulation parity
      * `cuobjdump` audit of persistent and reduce kernels (`LOCAL==0, STACK==0, SHARED<=48128`)
  - L2 GPU: `GDN2Attention` (`gdn2_recompute_lowrank_gates=True`) forward+backward with
    `GDN2_REQUIRE_CUDA_RMSNORM_GATE_BWD=1`, verifying `rmsnorm_gate_bwd_hits > 0`,
    `rmsnorm_gate_bwd_fallback_hits == 0`, and CUDA ON vs OFF + FP32 parity.
"""

from __future__ import annotations

from contextlib import contextmanager
import itertools
import os

import pytest
import torch

from tests.helpers import (
    assert_grad_parity,
    assert_parity,
    compute_parity_metrics,
    poison_cuda_allocator,
    require_cuda,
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


def _golden_rmsnorm_gate_lowrank_bwd_fp32(
    *,
    do: torch.Tensor,
    o_pre: torch.Tensor,
    g0: torch.Tensor,
    gw: torch.Tensor,
    gb: torch.Tensor | None,
    norm_weight: torch.Tensor,
    eps: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Independent FP32 PyTorch autograd golden reference matching HeadwiseRMSNormGated + Linear."""
    B, T, HV, V = o_pre.shape
    M = B * T
    o_f = o_pre.detach().float().requires_grad_(True)
    g0_f = g0.detach().reshape(M, -1).float().requires_grad_(True)
    gw_f = gw.detach().reshape(HV * V, -1).float().requires_grad_(True)
    gb_f = gb.detach().reshape(HV * V).float().requires_grad_(True) if gb is not None else None
    nw_f = norm_weight.detach().float().requires_grad_(True)

    # Compute rstd independently in FP32
    var = o_f.pow(2).mean(dim=-1, keepdim=True)
    rstd = torch.rsqrt(var + eps)
    xn = o_f * rstd
    y_norm = xn * nw_f.view(1, 1, 1, V)

    gate_2d = g0_f @ gw_f.t()
    if gb_f is not None:
        gate_2d = gate_2d + gb_f.unsqueeze(0)
    gate_4d = gate_2d.view(B, T, HV, V)
    # GDN-2 HeadwiseRMSNormGated uses sigmoid gating (never SiLU)
    y = y_norm * torch.sigmoid(gate_4d)

    loss = (y * do.detach().float()).sum()
    targets = [o_f, g0_f, nw_f, gw_f] + ([gb_f] if gb_f is not None else [])
    grads = torch.autograd.grad(loss, targets)
    return (
        grads[0].detach(),
        grads[1].detach(),
        grads[2].detach(),
        grads[3].detach(),
        grads[4].detach() if gb_f is not None else None,
        rstd.detach().squeeze(-1).reshape(M, HV),
    )


@pytest.mark.cpu
def test_cuda_rmsnorm_gate_bwd_eligibility_cpu() -> None:
    """L0 CPU: verify disabled mode and fail-closed REQUIRE=1 on CPU."""
    from speed.gdn2 import cuda_kernels as mod

    B, T, HV, V, R = 1, 64, 4, 128, 64
    M = B * T
    do = torch.randn((B, T, HV, V), dtype=torch.bfloat16)
    o_pre = torch.randn((B, T, HV, V), dtype=torch.bfloat16)
    g0 = torch.randn((M, R), dtype=torch.bfloat16)
    gw = torch.randn((HV * V, R), dtype=torch.bfloat16)
    gb = torch.randn((HV * V,), dtype=torch.bfloat16)
    nw = torch.ones((V,), dtype=torch.bfloat16)
    rstd = torch.ones((M, HV), dtype=torch.float32)

    kw = dict(
        do_tensor=do,
        o_pre=o_pre,
        g0=g0,
        gw=gw,
        gb=gb,
        norm_weight=nw,
        rstd=rstd,
        need_dg0=True,
        need_nw=True,
        need_dgw=True,
        need_dgb=True,
    )
    with _temp_env({"GDN2_CUDA_RMSNORM_GATE_BWD": "0", "GDN2_REQUIRE_CUDA_RMSNORM_GATE_BWD": "0"}):
        ok, reason = mod.can_use_cuda_rmsnorm_gate_lowrank_bwd(**kw)
        assert not ok and reason.startswith("disabled_by_env")

    with _temp_env({"GDN2_CUDA_RMSNORM_GATE_BWD": "1", "GDN2_REQUIRE_CUDA_RMSNORM_GATE_BWD": "1"}):
        with pytest.raises(RuntimeError, match="GDN2_REQUIRE_CUDA_RMSNORM_GATE_BWD=1"):
            mod.can_use_cuda_rmsnorm_gate_lowrank_bwd(**kw)


@pytest.mark.gpu
@pytest.mark.parametrize(
    "tag,B,T,HV,V,R,has_bias,nw_dtype,strided_g0,strided_dg0,accum_w,accum_b",
    [
        ("T65_V128_R128_strided_inplace", 1, 65, 4, 128, 128, True, torch.bfloat16, True, True, True, True),
        ("T131_B2_V128_R64_nobias", 2, 131, 4, 128, 64, False, torch.float32, True, False, False, False),
        ("T64_V64_R128_accum_w_only", 2, 64, 8, 64, 128, True, torch.bfloat16, False, True, True, False),
        ("T197_V128_R128_fresh_fp32nw", 1, 197, 8, 128, 128, True, torch.float32, True, True, False, False),
    ],
)
def test_cuda_rmsnorm_gate_lowrank_bwd_parity_gpu(
    tag: str,
    B: int,
    T: int,
    HV: int,
    V: int,
    R: int,
    has_bias: bool,
    nw_dtype: torch.dtype,
    strided_g0: bool,
    strided_dg0: bool,
    accum_w: bool,
    accum_b: bool,
) -> None:
    """L1 GPU: 5-in-1 CUDA rmsnorm_gate_lowrank_bwd vs FP32 autograd (strided slices + inplace)."""
    device = require_cuda()
    from speed.gdn2.cuda_kernels import (
        can_use_cuda_rmsnorm_gate_lowrank_bwd,
        run_cuda_rmsnorm_gate_lowrank_bwd,
    )

    poison_cuda_allocator(device)
    gen = torch.Generator(device=device)
    gen.manual_seed(8100 + B * 19 + T * 7 + V + R + int(has_bias))

    M = B * T
    do = (torch.randn((B, T, HV, V), device=device, generator=gen, dtype=torch.float32) * 0.4).to(torch.bfloat16)
    o_pre = (torch.randn((B, T, HV, V), device=device, generator=gen, dtype=torch.float32) * 0.6).to(torch.bfloat16)
    gw = (torch.randn((HV * V, R), device=device, generator=gen, dtype=torch.float32) * 0.2).to(torch.bfloat16)
    gb = (
        (torch.randn((HV * V,), device=device, generator=gen, dtype=torch.float32) * 0.25).to(torch.bfloat16)
        if has_bias
        else None
    )
    norm_weight = (
        torch.randn((V,), device=device, generator=gen, dtype=torch.float32) * 0.25 + 1.0
    ).to(nw_dtype).contiguous()

    g0_vals = (torch.randn((M, R), device=device, generator=gen, dtype=torch.float32) * 0.5).to(torch.bfloat16)
    if strided_g0:
        # Simulate fgbw_down packed buffer with NaN-poisoned neighbor columns
        fgbw_packed = torch.full((M, R + 64), float("nan"), device=device, dtype=torch.bfloat16)
        fgbw_packed[:, 16 : 16 + R].copy_(g0_vals)
        g0 = fgbw_packed[:, 16 : 16 + R]
        assert not g0.is_contiguous() and g0.stride(0) == R + 64 and g0.stride(1) == 1
    else:
        g0 = g0_vals

    do_core_ref, dg0_ref, dnw_ref, dgw_ref, dgb_ref, rstd = _golden_rmsnorm_gate_lowrank_bwd_fp32(
        do=do, o_pre=o_pre, g0=g0, gw=gw, gb=gb, norm_weight=norm_weight, eps=1e-5
    )

    dfgbw_buf = None
    dg0_out = None
    canary_val = 3.25
    if strided_dg0:
        dfgbw_buf = torch.full((M, R + 64), canary_val, device=device, dtype=torch.bfloat16)
        dg0_out = dfgbw_buf[:, 32 : 32 + R]
        assert not dg0_out.is_contiguous()

    init_dgw = (
        (torch.randn((HV * V, R), device=device, generator=gen, dtype=torch.float32) * 0.3).to(torch.bfloat16)
        if accum_w
        else None
    )
    dg_w_out = init_dgw.clone() if init_dgw is not None else None

    init_dgb = (
        (torch.randn((HV * V,), device=device, generator=gen, dtype=torch.float32) * 0.3).to(torch.bfloat16)
        if (accum_b and has_bias)
        else None
    )
    dg_b_out = init_dgb.clone() if init_dgb is not None else None

    with _temp_env({"GDN2_CUDA_RMSNORM_GATE_BWD": "1", "GDN2_REQUIRE_CUDA_RMSNORM_GATE_BWD": "1"}):
        ok, reason = can_use_cuda_rmsnorm_gate_lowrank_bwd(
            do_tensor=do,
            o_pre=o_pre,
            g0=g0,
            gw=gw,
            gb=gb,
            norm_weight=norm_weight,
            rstd=rstd,
            dg0_out=dg0_out,
            dg_w_out=dg_w_out,
            dg_b_out=dg_b_out,
            need_dg0=True,
            need_nw=True,
            need_dgw=True,
            need_dgb=has_bias,
            accum_wgrad_inplace=accum_w,
            accum_bgrad_inplace=bool(accum_b and has_bias),
        )
        assert ok and reason == "ok", (ok, reason)

    do_core_cu, dg0_cu, dnw_cu, dgw_cu, dgb_cu = run_cuda_rmsnorm_gate_lowrank_bwd(
        do_tensor=do,
        o_pre=o_pre,
        g0=g0,
        gw=gw,
        gb=gb,
        norm_weight=norm_weight,
        rstd=rstd,
        dg0_out=dg0_out,
        dg_w_out=dg_w_out,
        dg_b_out=dg_b_out,
        need_dg0=True,
        need_nw=True,
        need_dgw=True,
        need_dgb=has_bias,
        accum_wgrad_inplace=accum_w,
        accum_bgrad_inplace=bool(accum_b and has_bias),
    )

    if strided_dg0:
        assert dfgbw_buf is not None and dg0_out is not None
        assert dg0_cu.data_ptr() == dg0_out.data_ptr()
        # Neighbor columns outside slice must remain untouched
        assert torch.all(dfgbw_buf[:, :32] == canary_val)
        assert torch.all(dfgbw_buf[:, 32 + R :] == canary_val)

    exp_dgw = dgw_ref if not accum_w else (init_dgw.float() + dgw_ref)
    assert_parity(do_core_cu, do_core_ref, atol=3e-2, rtol=3e-2, min_cos=0.999, name=f"{tag}.do_core")
    assert_grad_parity(dg0_cu, dg0_ref, atol=4e-2, rtol=4e-2, min_cos=0.999, max_rel_l2=2e-2, dtype="bf16", name=f"{tag}.dg0")
    nw_prec = "fp32" if nw_dtype == torch.float32 else "bf16"
    assert_grad_parity(dnw_cu, dnw_ref, atol=5e-2, rtol=5e-2, min_cos=0.999, max_rel_l2=2e-2, dtype=nw_prec, name=f"{tag}.dnw")
    assert_grad_parity(dgw_cu, exp_dgw, atol=5e-2, rtol=5e-2, min_cos=0.998, max_rel_l2=2.5e-2, dtype="bf16", name=f"{tag}.dgw")
    if has_bias:
        assert dgb_cu is not None and dgb_ref is not None
        exp_dgb = dgb_ref if not accum_b else (init_dgb.float() + dgb_ref)
        assert_grad_parity(dgb_cu, exp_dgb, atol=5e-2, rtol=5e-2, min_cos=0.998, max_rel_l2=2.5e-2, dtype="bf16", name=f"{tag}.dgb")
    else:
        assert dgb_cu is None


@pytest.mark.gpu
@pytest.mark.parametrize(
    "need_dg0,need_nw,need_dgw,need_dgb",
    [
        (True, False, False, False),
        (False, True, False, False),
        (False, False, True, False),
        (False, False, False, True),
        (True, True, False, True),
        (False, False, False, False),
    ],
)
def test_cuda_rmsnorm_gate_lowrank_bwd_need_flags_gpu(
    need_dg0: bool, need_nw: bool, need_dgw: bool, need_dgb: bool
) -> None:
    """Verify selective (need_dg0, need_nw, need_dgw, need_dgb) combinations."""
    device = require_cuda()
    from speed.gdn2.cuda_kernels import run_cuda_rmsnorm_gate_lowrank_bwd

    poison_cuda_allocator(device)
    B, T, HV, V, R = 1, 65, 4, 128, 64
    M = B * T
    torch.manual_seed(8200 + int(need_dg0) * 8 + int(need_nw) * 4 + int(need_dgw) * 2 + int(need_dgb))
    do = (torch.randn((B, T, HV, V), device=device) * 0.4).to(torch.bfloat16)
    o_pre = (torch.randn((B, T, HV, V), device=device) * 0.5).to(torch.bfloat16)
    g0 = (torch.randn((M, R), device=device) * 0.4).to(torch.bfloat16)
    gw = (torch.randn((HV * V, R), device=device) * 0.2).to(torch.bfloat16)
    gb = (torch.randn((HV * V,), device=device) * 0.2).to(torch.bfloat16)
    nw = torch.ones((V,), device=device, dtype=torch.bfloat16)

    do_core_ref, dg0_ref, dnw_ref, dgw_ref, dgb_ref, rstd = _golden_rmsnorm_gate_lowrank_bwd_fp32(
        do=do, o_pre=o_pre, g0=g0, gw=gw, gb=gb, norm_weight=nw, eps=1e-5
    )

    do_core_cu, dg0_cu, dnw_cu, dgw_cu, dgb_cu = run_cuda_rmsnorm_gate_lowrank_bwd(
        do_tensor=do,
        o_pre=o_pre,
        g0=g0,
        gw=gw,
        gb=gb,
        norm_weight=nw,
        rstd=rstd,
        need_dg0=need_dg0,
        need_nw=need_nw,
        need_dgw=need_dgw,
        need_dgb=need_dgb,
    )
    assert_parity(do_core_cu, do_core_ref, atol=3e-2, rtol=3e-2, min_cos=0.999, name="need_flags.do_core")
    if need_dg0:
        assert dg0_cu is not None
        assert_grad_parity(dg0_cu, dg0_ref, atol=4e-2, rtol=4e-2, min_cos=0.999, name="need_flags.dg0")
    else:
        assert dg0_cu is None
    if need_nw:
        assert dnw_cu is not None
        assert_grad_parity(dnw_cu, dnw_ref, atol=5e-2, rtol=5e-2, min_cos=0.999, name="need_flags.dnw")
    else:
        assert dnw_cu is None
    if need_dgw:
        assert dgw_cu is not None
        assert_grad_parity(dgw_cu, dgw_ref, atol=5e-2, rtol=5e-2, min_cos=0.998, name="need_flags.dgw")
    else:
        assert dgw_cu is None
    if need_dgb:
        assert dgb_cu is not None and dgb_ref is not None
        assert_grad_parity(dgb_cu, dgb_ref, atol=5e-2, rtol=5e-2, min_cos=0.998, name="need_flags.dgb")
    else:
        assert dgb_cu is None


@pytest.mark.gpu
def test_cuda_rmsnorm_gate_bwd_cubin_resources_gpu() -> None:
    """Audit M2 CUDA kernels (persistent + reduce): LOCAL==0, STACK==0, SHARED<=48128 B."""
    require_cuda()
    from speed.gdn2.cuda_kernels import inspect_gdn2_cuda_kernel_resources

    for sym in (
        "gdn2_rmsnorm_gate_bwd_pers_kernel",
        "gdn2_rmsnorm_gate_bwd_reduce_kernel",
    ):
        res = inspect_gdn2_cuda_kernel_resources(sym)
        assert int(res["count"]) >= 1, res
        assert int(res["max_LOCAL"]) == 0, f"{sym} spilled to LOCAL: {res}"
        assert int(res["max_STACK"]) == 0, f"{sym} used STACK: {res}"
        assert int(res["max_SHARED"]) <= 48128, f"{sym} exceeded 48,128 B SMEM: {res}"


@pytest.mark.gpu
@pytest.mark.parametrize("bad_R", [192, 256])
def test_cuda_rmsnorm_gate_bwd_r_gt_128_declines_and_fails_closed_gpu(bad_R: int) -> None:
    """L1 GPU: R > 128 declines cleanly in auto/1 mode and fails closed under REQUIRE=1."""
    device = require_cuda()
    from speed.gdn2.cuda_kernels import can_use_cuda_rmsnorm_gate_lowrank_bwd

    B, T, HV, V = 1, 33, 4, 96
    M = B * T
    kw = dict(
        do_tensor=torch.randn((B, T, HV, V), device=device, dtype=torch.bfloat16),
        o_pre=torch.randn((B, T, HV, V), device=device, dtype=torch.bfloat16),
        g0=torch.randn((M, bad_R), device=device, dtype=torch.bfloat16),
        gw=torch.randn((HV * V, bad_R), device=device, dtype=torch.bfloat16),
        gb=torch.randn((HV * V,), device=device, dtype=torch.bfloat16),
        norm_weight=torch.ones((V,), device=device, dtype=torch.bfloat16),
        rstd=torch.ones((M, HV), device=device, dtype=torch.float32),
    )
    with _temp_env({"GDN2_CUDA_RMSNORM_GATE_BWD": "1", "GDN2_REQUIRE_CUDA_RMSNORM_GATE_BWD": "0"}):
        ok, reason = can_use_cuda_rmsnorm_gate_lowrank_bwd(**kw)
        assert not ok and reason == f"unsupported_R({bad_R})", (ok, reason)

    with _temp_env({"GDN2_CUDA_RMSNORM_GATE_BWD": "1", "GDN2_REQUIRE_CUDA_RMSNORM_GATE_BWD": "1"}):
        with pytest.raises(RuntimeError, match=f"unsupported_R\\({bad_R}\\)"):
            can_use_cuda_rmsnorm_gate_lowrank_bwd(**kw)


@pytest.mark.gpu
@pytest.mark.parametrize(
    "tag,M,HV,V,R,has_bias,nw_dtype,wb_out_dtype,accum_w,accum_b,dg0_align",
    [
        # Persistent Split-M zero-atomic path (R <= 128): BM=16 boundaries, V in (64, 96, 128),
        # G_M < eff_g_split (M=1,15,17,33) AND multi-tile loops (M=257,1025), unaligned sdg0_m.
        ("pers_M1_V64_R64_nan_out", 1, 4, 64, 64, True, torch.bfloat16, torch.bfloat16, False, False, "unaligned_1"),
        ("pers_M15_V96_R64_fp32_accum", 15, 4, 96, 64, True, torch.float32, torch.float32, True, True, "unaligned_2"),
        ("pers_M17_V96_R128_nan_out", 17, 4, 96, 128, True, torch.bfloat16, torch.float32, False, False, "unaligned_4"),
        ("pers_M33_V128_R128_accum_w", 33, 6, 128, 128, True, torch.float32, torch.bfloat16, True, False, "unaligned_1"),
        ("pers_M257_V128_R64_accum_b", 257, 4, 128, 64, True, torch.bfloat16, torch.bfloat16, False, True, "unaligned_2"),
        ("pers_M1025_V64_R128_fp32_fresh", 1025, 4, 64, 128, True, torch.float32, torch.float32, False, False, "contig"),
    ],
)
def test_cuda_rmsnorm_gate_bwd_persistent_and_fallback_boundaries_gpu(
    tag: str,
    M: int,
    HV: int,
    V: int,
    R: int,
    has_bias: bool,
    nw_dtype: torch.dtype,
    wb_out_dtype: torch.dtype,
    accum_w: bool,
    accum_b: bool,
    dg0_align: str,
) -> None:
    """L1 GPU (Opt-2): persistent (R<=128) across BM=16 boundaries & NaN poisoning."""
    device = require_cuda()
    from speed.gdn2.cuda_kernels import (
        can_use_cuda_rmsnorm_gate_lowrank_bwd,
        run_cuda_rmsnorm_gate_lowrank_bwd,
    )

    gen = torch.Generator(device=device)
    gen.manual_seed(8400 + M * 13 + HV * 7 + V * 3 + R + int(accum_w) * 2 + int(accum_b))

    do = (torch.randn((1, M, HV, V), device=device, generator=gen, dtype=torch.float32) * 0.35).to(torch.bfloat16)
    o_pre = (torch.randn((1, M, HV, V), device=device, generator=gen, dtype=torch.float32) * 0.55).to(torch.bfloat16)
    gw = (torch.randn((HV * V, R), device=device, generator=gen, dtype=torch.float32) * 0.2).to(torch.bfloat16)
    gb = (
        (torch.randn((HV * V,), device=device, generator=gen, dtype=torch.float32) * 0.2).to(torch.bfloat16)
        if has_bias
        else None
    )
    norm_weight = (
        torch.randn((V,), device=device, generator=gen, dtype=torch.float32) * 0.25 + 1.0
    ).to(nw_dtype).contiguous()

    g0_vals = (torch.randn((M, R), device=device, generator=gen, dtype=torch.float32) * 0.45).to(torch.bfloat16)
    if dg0_align != "contig":
        # Non-contiguous g0 with odd stride and NaN-poisoned neighbor columns
        g0_pad = torch.full((M, R + 19), float("nan"), device=device, dtype=torch.bfloat16)
        g0_pad[:, 3 : 3 + R].copy_(g0_vals)
        g0 = g0_pad[:, 3 : 3 + R]
        assert g0.stride(0) == R + 19 and g0.stride(1) == 1
    else:
        g0 = g0_vals

    do_core_ref, dg0_ref, dnw_ref, dgw_ref, dgb_ref, rstd = _golden_rmsnorm_gate_lowrank_bwd_fp32(
        do=do, o_pre=o_pre, g0=g0, gw=gw, gb=gb, norm_weight=norm_weight, eps=1e-5
    )

    # Pre-poison output buffers with NaN when not accumulating inplace to prove zero uninitialized reads!
    canary_val = 3.25
    dg0_pad = None
    dg0_col_off = 0
    if dg0_align == "unaligned_1":
        dg0_col_off = 1
        dg0_pad = torch.full((M, R + 7), canary_val, device=device, dtype=torch.bfloat16)
        dg0_out = dg0_pad[:, dg0_col_off : dg0_col_off + R]
        dg0_out.fill_(float("nan"))
        assert (dg0_out.stride(0) & 1) == 1
    elif dg0_align == "unaligned_2":
        dg0_col_off = 2
        dg0_pad = torch.full((M, R + 6), canary_val, device=device, dtype=torch.bfloat16)
        dg0_out = dg0_pad[:, dg0_col_off : dg0_col_off + R]
        dg0_out.fill_(float("nan"))
        assert (dg0_out.stride(0) & 3) == 2
    elif dg0_align == "unaligned_4":
        dg0_col_off = 4
        dg0_pad = torch.full((M, R + 12), canary_val, device=device, dtype=torch.bfloat16)
        dg0_out = dg0_pad[:, dg0_col_off : dg0_col_off + R]
        dg0_out.fill_(float("nan"))
        assert (dg0_out.stride(0) & 7) == 4
    else:
        dg0_out = torch.full((M, R), float("nan"), device=device, dtype=torch.bfloat16)

    d_nw_out = torch.full((V,), float("nan"), device=device, dtype=nw_dtype)

    if accum_w:
        init_dgw = (torch.randn((HV * V, R), device=device, generator=gen, dtype=torch.float32) * 0.25).to(wb_out_dtype)
        dg_w_out = init_dgw.clone()
    else:
        init_dgw = None
        dg_w_out = torch.full((HV * V, R), float("nan"), device=device, dtype=wb_out_dtype)

    eff_accum_b = bool(accum_b and has_bias)
    if has_bias:
        if eff_accum_b:
            init_dgb = (torch.randn((HV * V,), device=device, generator=gen, dtype=torch.float32) * 0.25).to(wb_out_dtype)
            dg_b_out = init_dgb.clone()
        else:
            init_dgb = None
            dg_b_out = torch.full((HV * V,), float("nan"), device=device, dtype=wb_out_dtype)
    else:
        init_dgb = None
        dg_b_out = None

    with _temp_env({"GDN2_CUDA_RMSNORM_GATE_BWD": "1", "GDN2_REQUIRE_CUDA_RMSNORM_GATE_BWD": "1"}):
        ok, reason = can_use_cuda_rmsnorm_gate_lowrank_bwd(
            do_tensor=do,
            o_pre=o_pre,
            g0=g0,
            gw=gw,
            gb=gb,
            norm_weight=norm_weight,
            rstd=rstd,
            dg0_out=dg0_out,
            d_norm_weight_out=d_nw_out,
            dg_w_out=dg_w_out,
            dg_b_out=dg_b_out,
            need_dg0=True,
            need_nw=True,
            need_dgw=True,
            need_dgb=has_bias,
            accum_wgrad_inplace=accum_w,
            accum_bgrad_inplace=eff_accum_b,
        )
        assert ok and reason == "ok", (tag, ok, reason)

    # Poison CUDA allocator immediately before kernel launch so scratch tensors
    # (partial_dgw, partial_dgb, partial_nw, do_core, dg0_f32) originate from NaN memory.
    poison_cuda_allocator(device)
    do_core_cu, dg0_cu, dnw_cu, dgw_cu, dgb_cu = run_cuda_rmsnorm_gate_lowrank_bwd(
        do_tensor=do,
        o_pre=o_pre,
        g0=g0,
        gw=gw,
        gb=gb,
        norm_weight=norm_weight,
        rstd=rstd,
        dg0_out=dg0_out,
        d_norm_weight_out=d_nw_out,
        dg_w_out=dg_w_out,
        dg_b_out=dg_b_out,
        need_dg0=True,
        need_nw=True,
        need_dgw=True,
        need_dgb=has_bias,
        accum_wgrad_inplace=accum_w,
        accum_bgrad_inplace=eff_accum_b,
    )

    assert dg0_cu is not None and dg0_cu.data_ptr() == dg0_out.data_ptr()
    assert dnw_cu is not None and dnw_cu.data_ptr() == d_nw_out.data_ptr()
    assert dgw_cu is not None and dgw_cu.data_ptr() == dg_w_out.data_ptr()
    if dg0_pad is not None:
        assert torch.all(dg0_pad[:, :dg0_col_off] == canary_val), f"{tag}: left canary overwritten"
        assert torch.all(dg0_pad[:, dg0_col_off + R :] == canary_val), f"{tag}: right canary overwritten"

    assert_parity(do_core_cu, do_core_ref, atol=3e-2, rtol=3e-2, min_cos=0.999, name=f"{tag}.do_core")
    assert_grad_parity(dg0_cu, dg0_ref, atol=4e-2, rtol=4e-2, min_cos=0.999, max_rel_l2=2e-2, dtype="bf16", name=f"{tag}.dg0")
    assert_grad_parity(dnw_cu, dnw_ref, atol=5e-2, rtol=5e-2, min_cos=0.999, max_rel_l2=2e-2, dtype="bf16", name=f"{tag}.dnw")
    exp_dgw = dgw_ref if init_dgw is None else (init_dgw.float() + dgw_ref)
    assert_grad_parity(dgw_cu, exp_dgw, atol=5e-2, rtol=5e-2, min_cos=0.998, max_rel_l2=2.5e-2, dtype="bf16", name=f"{tag}.dgw")
    if has_bias:
        assert dgb_cu is not None and dgb_ref is not None and dg_b_out is not None
        assert dgb_cu.data_ptr() == dg_b_out.data_ptr()
        exp_dgb = dgb_ref if init_dgb is None else (init_dgb.float() + dgb_ref)
        assert_grad_parity(dgb_cu, exp_dgb, atol=5e-2, rtol=5e-2, min_cos=0.998, max_rel_l2=2.5e-2, dtype="bf16", name=f"{tag}.dgb")
    else:
        assert dgb_cu is None


@pytest.mark.gpu
@pytest.mark.parametrize("R", [64, 128])
def test_cuda_rmsnorm_gate_bwd_all_need_flag_combinations_both_paths_gpu(R: int) -> None:
    """L1 GPU (Opt-2): exhaustive all 16 (need_dg0, need_nw, need_dgw, need_dgb) combos across R=64, 128."""
    device = require_cuda()
    from speed.gdn2.cuda_kernels import run_cuda_rmsnorm_gate_lowrank_bwd

    B, T, HV, V = 1, 33, 4, 96
    M = B * T
    torch.manual_seed(8500 + R)
    do = (torch.randn((B, T, HV, V), device=device) * 0.4).to(torch.bfloat16)
    o_pre = (torch.randn((B, T, HV, V), device=device) * 0.5).to(torch.bfloat16)
    g0 = (torch.randn((M, R), device=device) * 0.4).to(torch.bfloat16)
    gw = (torch.randn((HV * V, R), device=device) * 0.2).to(torch.bfloat16)
    gb = (torch.randn((HV * V,), device=device) * 0.2).to(torch.bfloat16)
    nw = (torch.randn((V,), device=device) * 0.2 + 1.0).to(torch.bfloat16)

    do_core_ref, dg0_ref, dnw_ref, dgw_ref, dgb_ref, rstd = _golden_rmsnorm_gate_lowrank_bwd_fp32(
        do=do, o_pre=o_pre, g0=g0, gw=gw, gb=gb, norm_weight=nw, eps=1e-5
    )

    for need_dg0, need_nw, need_dgw, need_dgb in itertools.product((False, True), repeat=4):
        tag = f"R{R}.flags_{int(need_dg0)}{int(need_nw)}{int(need_dgw)}{int(need_dgb)}"
        poison_cuda_allocator(device, num_chunks=2, chunk_mb=4)
        do_core_cu, dg0_cu, dnw_cu, dgw_cu, dgb_cu = run_cuda_rmsnorm_gate_lowrank_bwd(
            do_tensor=do,
            o_pre=o_pre,
            g0=g0,
            gw=gw,
            gb=gb,
            norm_weight=nw,
            rstd=rstd,
            need_dg0=need_dg0,
            need_nw=need_nw,
            need_dgw=need_dgw,
            need_dgb=need_dgb,
        )
        assert_parity(do_core_cu, do_core_ref, atol=3e-2, rtol=3e-2, min_cos=0.999, name=f"{tag}.do_core")
        if need_dg0:
            assert dg0_cu is not None
            assert_grad_parity(dg0_cu, dg0_ref, atol=4e-2, rtol=4e-2, min_cos=0.999, max_rel_l2=2e-2, dtype="bf16", name=f"{tag}.dg0")
        else:
            assert dg0_cu is None
        if need_nw:
            assert dnw_cu is not None
            assert_grad_parity(dnw_cu, dnw_ref, atol=5e-2, rtol=5e-2, min_cos=0.999, max_rel_l2=2e-2, dtype="bf16", name=f"{tag}.dnw")
        else:
            assert dnw_cu is None
        if need_dgw:
            assert dgw_cu is not None
            assert_grad_parity(dgw_cu, dgw_ref, atol=5e-2, rtol=5e-2, min_cos=0.998, max_rel_l2=2.5e-2, dtype="bf16", name=f"{tag}.dgw")
        else:
            assert dgw_cu is None
        if need_dgb:
            assert dgb_cu is not None and dgb_ref is not None
            assert_grad_parity(dgb_cu, dgb_ref, atol=5e-2, rtol=5e-2, min_cos=0.998, max_rel_l2=2.5e-2, dtype="bf16", name=f"{tag}.dgb")
        else:
            assert dgb_cu is None


@pytest.mark.gpu
def test_cuda_rmsnorm_gate_bwd_multihead_dg0_l2_accum_gpu() -> None:
    """L1 GPU (Opt-2): HV=20, V=128, R=128, M=2048 cross-head dg0 L2 accumulation & NaN poisoning."""
    device = require_cuda()
    from speed.gdn2.cuda_kernels import run_cuda_rmsnorm_gate_lowrank_bwd

    B, T, HV, V, R = 1, 2048, 20, 128, 128
    M = B * T
    gen = torch.Generator(device=device)
    gen.manual_seed(8601)

    do = (torch.randn((B, T, HV, V), device=device, generator=gen, dtype=torch.float32) * 0.3).to(torch.bfloat16)
    o_pre = (torch.randn((B, T, HV, V), device=device, generator=gen, dtype=torch.float32) * 0.5).to(torch.bfloat16)
    g0 = (torch.randn((M, R), device=device, generator=gen, dtype=torch.float32) * 0.4).to(torch.bfloat16)
    gw = (torch.randn((HV * V, R), device=device, generator=gen, dtype=torch.float32) * 0.15).to(torch.bfloat16)
    gb = (torch.randn((HV * V,), device=device, generator=gen, dtype=torch.float32) * 0.2).to(torch.bfloat16)
    nw = (torch.randn((V,), device=device, generator=gen, dtype=torch.float32) * 0.25 + 1.0).to(torch.bfloat16)

    do_core_ref, dg0_ref, dnw_ref, dgw_ref, dgb_ref, rstd = _golden_rmsnorm_gate_lowrank_bwd_fp32(
        do=do, o_pre=o_pre, g0=g0, gw=gw, gb=gb, norm_weight=nw, eps=1e-5
    )

    for accum_inplace in (False, True):
        tag = f"hv20_M2048_accum{int(accum_inplace)}"
        canary_val = -2.75
        dg0_pad = torch.full((M, R + 9), canary_val, device=device, dtype=torch.bfloat16)
        dg0_out = dg0_pad[:, 3 : 3 + R]
        dg0_out.fill_(float("nan"))
        d_nw_out = torch.full((V,), float("nan"), device=device, dtype=torch.bfloat16)

        if accum_inplace:
            init_dgw = (torch.randn((HV * V, R), device=device, generator=gen, dtype=torch.float32) * 0.2).to(torch.bfloat16)
            init_dgb = (torch.randn((HV * V,), device=device, generator=gen, dtype=torch.float32) * 0.2).to(torch.bfloat16)
            dg_w_out = init_dgw.clone()
            dg_b_out = init_dgb.clone()
        else:
            init_dgw = init_dgb = None
            dg_w_out = torch.full((HV * V, R), float("nan"), device=device, dtype=torch.bfloat16)
            dg_b_out = torch.full((HV * V,), float("nan"), device=device, dtype=torch.bfloat16)

        poison_cuda_allocator(device)
        do_core_cu, dg0_cu, dnw_cu, dgw_cu, dgb_cu = run_cuda_rmsnorm_gate_lowrank_bwd(
            do_tensor=do,
            o_pre=o_pre,
            g0=g0,
            gw=gw,
            gb=gb,
            norm_weight=nw,
            rstd=rstd,
            dg0_out=dg0_out,
            d_norm_weight_out=d_nw_out,
            dg_w_out=dg_w_out,
            dg_b_out=dg_b_out,
            need_dg0=True,
            need_nw=True,
            need_dgw=True,
            need_dgb=True,
            accum_wgrad_inplace=accum_inplace,
            accum_bgrad_inplace=accum_inplace,
        )

        assert torch.all(dg0_pad[:, :3] == canary_val)
        assert torch.all(dg0_pad[:, 3 + R :] == canary_val)
        assert_parity(do_core_cu, do_core_ref, atol=3e-2, rtol=3e-2, min_cos=0.999, name=f"{tag}.do_core")
        assert_grad_parity(dg0_cu, dg0_ref, atol=5e-2, rtol=5e-2, min_cos=0.999, max_rel_l2=2e-2, dtype="bf16", name=f"{tag}.dg0")
        assert_grad_parity(dnw_cu, dnw_ref, atol=5e-2, rtol=5e-2, min_cos=0.999, max_rel_l2=2e-2, dtype="bf16", name=f"{tag}.dnw")
        exp_dgw = dgw_ref if init_dgw is None else (init_dgw.float() + dgw_ref)
        exp_dgb = dgb_ref if init_dgb is None else (init_dgb.float() + dgb_ref)
        assert_grad_parity(dgw_cu, exp_dgw, atol=5e-2, rtol=5e-2, min_cos=0.998, max_rel_l2=2.5e-2, dtype="bf16", name=f"{tag}.dgw")
        assert_grad_parity(dgb_cu, exp_dgb, atol=5e-2, rtol=5e-2, min_cos=0.998, max_rel_l2=2.5e-2, dtype="bf16", name=f"{tag}.dgb")


@pytest.mark.gpu
@pytest.mark.triton
def test_cuda_rmsnorm_gate_bwd_gdn2_attention_l2_gpu() -> None:
    """L2 GPU: GDN2Attention forward+backward with GDN2_REQUIRE_CUDA_RMSNORM_GATE_BWD=1 (hits>0, fallback=0)."""
    device = require_cuda()
    require_triton()

    from speed.gdn2 import GDN2Attention, install_gdn2_optimizations
    from speed.gdn2.cuda_kernels import get_gdn2_cuda_stats
    from speed.gdn2.triton.chunk_gdn2 import USE_FLA_GDN2
    from speed.model.config import GPTConfig

    if not USE_FLA_GDN2:
        pytest.skip("FLA GDN-2 overlay unavailable")

    B, T, H, K, V = 1, 131, 4, 64, 128
    C = H * K
    cfg = GPTConfig()
    for attr, val in (
        ("n_layer", 2),
        ("n_embd", C),
        ("n_head", H),
        ("block_size", T),
        ("kimi_linear_enabled", True),
        ("kda_to_mla_ratio", 3),
        ("kda_mixer", "gdn2"),
        ("gdn2_head_dim", K),
        ("gdn2_expand_v", 2.0),
        ("gdn2_num_v_heads", H),
        ("gdn2_bw_rank", 64),
        ("gdn2_short_conv_kernel_size", 4),
        ("gdn2_use_short_conv", True),
        ("gdn2_allow_neg_eigval", False),
        ("gdn2_safe_gate", True),
        ("gdn2_gate_lower_bound", -5.0),
        ("gdn2_beta_guard", False),
        ("gdn2_fused", True),
        ("gdn2_fuse_in_norm", False),
        ("gdn2_internal_recompute_mode", "none"),
        ("gdn2_disable_internal_recompute", "1"),
        ("gdn2_recompute_lowrank_gates", "1"),
        ("activation_checkpoint_mode", "off"),
        ("kda_block_checkpoint", False),
        ("fp8_enabled", False),
        ("sm120_fp4_enabled", False),
    ):
        setattr(cfg, attr, val)

    torch.manual_seed(8301)
    base = GDN2Attention(cfg, layer_idx=0).to(device=device, dtype=torch.bfloat16)
    base.A_log.data = base.A_log.data.float()
    base.dt_bias.data = base.dt_bias.data.float()
    base_sd = {k: v.detach().clone() for k, v in base.state_dict().items()}
    del base

    x0 = (torch.randn((B, T, C), device=device, dtype=torch.float32) * 0.25).to(torch.bfloat16)
    dy0 = (torch.randn((B, T, C), device=device, dtype=torch.float32) * 0.25).to(torch.bfloat16)

    def _run(cuda_on: bool):
        poison_cuda_allocator(device, num_chunks=2, chunk_mb=8)
        get_gdn2_cuda_stats(reset=True)
        env = {
            "GDN2_CUDA_RMSNORM_GATE_BWD": "1" if cuda_on else "0",
            "GDN2_REQUIRE_CUDA_RMSNORM_GATE_BWD": "1" if cuda_on else "0",
            "GDN2_CUDA_CONV_LOWRANK_INTRA_WY": "0",
            "GDN2_CUDA_CONV_NORM_BWD": "0",
            "GDN2_CUDA_FWD_H_O_RMSNORM": "0",
            "GDN2_CUDA_BWD_CP_FUSED": "0",
            "GDN2_INTRACARD_CP": "0",
            "GDN2_REQUIRE_INTRACARD_CP": "0",
            "KDA_REPLAY_REUSE": "1",
        }
        with _temp_env(env):
            mod = GDN2Attention(cfg, layer_idx=0).to(device=device, dtype=torch.bfloat16)
            mod.A_log.data = mod.A_log.data.float()
            mod.dt_bias.data = mod.dt_bias.data.float()
            mod.load_state_dict(base_sd)
            install_gdn2_optimizations(mod, cfg)
            mod.train()
            mod.zero_grad(set_to_none=True)
            xi = x0.detach().clone().requires_grad_(True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                yi = mod(xi)
                yi.backward(dy0)
            grads = {n: p.grad.detach().clone() for n, p in mod.named_parameters() if p.grad is not None}
            return yi.detach().clone(), xi.grad.detach().clone(), grads, get_gdn2_cuda_stats()

    y_off, dx_off, grads_off, st_off = _run(False)
    y_on, dx_on, grads_on, st_on = _run(True)

    # Pure FP32 unfused PyTorch oracle for dx accuracy-monotonic triangle check
    cfg_fp32 = GPTConfig()
    for attr_k, attr_v in cfg.__dict__.items():
        setattr(cfg_fp32, attr_k, attr_v)
    cfg_fp32.gdn2_fused = False
    mod_fp32 = GDN2Attention(cfg_fp32, layer_idx=0).to(device=device, dtype=torch.float32)
    mod_fp32.load_state_dict({k: v.float() for k, v in base_sd.items()})
    mod_fp32.train()
    mod_fp32.zero_grad(set_to_none=True)
    x_fp32 = x0.detach().float().requires_grad_(True)
    y_fp32 = mod_fp32(x_fp32)
    y_fp32.backward(dy0.float())
    dx_fp32 = x_fp32.grad.detach().clone()

    assert st_off["rmsnorm_gate_bwd_hits"] == 0
    assert st_on["rmsnorm_gate_bwd_hits"] > 0, st_on
    assert st_on["rmsnorm_gate_bwd_fallback_hits"] == 0, st_on

    assert_parity(y_on, y_off, atol=2e-2, rtol=2e-2, min_cos=0.999, name="m2_l2.y")
    assert_parity(dx_on, dx_fp32, atol=6e-2, rtol=6e-2, min_cos=0.997, name="m2_l2.dx_vs_fp32")
    m_cu_dx = compute_parity_metrics(dx_on, dx_fp32)
    m_tr_dx = compute_parity_metrics(dx_off, dx_fp32)
    m_ct_dx = compute_parity_metrics(dx_on, dx_off)
    assert m_cu_dx["rel_l2"] <= m_tr_dx["rel_l2"] + 1e-2, (
        f"m2_l2.dx: CUDA regressed vs Triton against FP32 ({m_cu_dx['rel_l2']:.6g} > {m_tr_dx['rel_l2']:.6g})"
    )
    assert m_ct_dx["cos_sim"] >= 0.98, f"m2_l2.dx: CUDA vs Triton cos_sim={m_ct_dx['cos_sim']:.6f}"
    assert set(grads_on.keys()) == set(grads_off.keys())
    for name in sorted(grads_off.keys()):
        assert_grad_parity(
            grads_on[name],
            grads_off[name],
            atol=6e-2,
            rtol=6e-2,
            min_cos=0.998,
            max_rel_l2=3e-2,
            dtype="bf16",
            name=f"m2_l2.{name}",
        )
