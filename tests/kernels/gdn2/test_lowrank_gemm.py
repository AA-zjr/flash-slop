"""Wave 23 GDN-2 fused low-rank GEMM tests (CPU env/fallback + GPU parity/PTX audit)."""

from __future__ import annotations

from contextlib import contextmanager
import os
import re
from typing import Any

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


def _iter_triton_compiled(obj: Any, _depth: int = 0):
    if obj is None or _depth > 6:
        return
    if isinstance(obj, dict):
        for v in obj.values():
            yield from _iter_triton_compiled(v, _depth + 1)
    elif isinstance(obj, (tuple, list)):
        for v in obj:
            yield from _iter_triton_compiled(v, _depth + 1)
    elif hasattr(obj, "n_regs") or hasattr(obj, "metadata"):
        yield obj


def _audit_triton_ptx_zero_spill(kernel_obj: Any, name: str, max_regs: int = 128) -> None:
    entries = list(_iter_triton_compiled(getattr(kernel_obj, "device_caches", None)))
    if not entries:
        entries = list(_iter_triton_compiled(getattr(kernel_obj, "cache", None)))
    assert len(entries) > 0, f"No compiled Triton cache entries found for {name}"
    for compiled in entries:
        asm = getattr(compiled, "asm", None) or {}
        if isinstance(asm, dict) and "ptx" in asm:
            ptx = asm["ptx"].decode("utf-8", errors="ignore") if isinstance(asm["ptx"], bytes) else asm["ptx"]
            local_ops = len(re.findall(r"\b(?:ld|st)\.local\b", ptx))
            assert local_ops == 0, f"{name}: found {local_ops} PTX local spill ops"
        meta = getattr(compiled, "metadata", None)
        n_regs = int(getattr(compiled, "n_regs", None) or getattr(meta, "n_regs", 0) or 0)
        assert n_regs <= max_regs, f"{name}: n_regs={n_regs} > {max_regs}"


@pytest.mark.cpu
def test_lowrank_env_validator_and_cpu_fallback_parity() -> None:
    """Validate low-rank env parsing, fail-closed REQUIRE=1 on CPU, and CPU fallback parity."""
    from speed.gdn2.triton.frontend_fusion import (
        _FusedGDN2LowRankUpFunc,
        get_wave23_lowrank_stats,
        lowrank_dgrad_dual,
        lowrank_up_dual,
        lowrank_wgrad_dual,
        parse_lowrank_gemm_env,
    )

    with _temp_env(
        {
            "GDN2_FUSED_LOWRANK_GEMM": None,
            "GDN2_REQUIRE_FUSED_LOWRANK_GEMM": None,
        }
    ):
        assert parse_lowrank_gemm_env() == ("auto", False)

    for bad_key, bad_val in (
        ("GDN2_FUSED_LOWRANK_GEMM", "yes"),
        ("GDN2_REQUIRE_FUSED_LOWRANK_GEMM", "auto"),
    ):
        with _temp_env({bad_key: bad_val}):
            with pytest.raises(ValueError):
                parse_lowrank_gemm_env()

    with _temp_env({"GDN2_FUSED_LOWRANK_GEMM": "0", "GDN2_REQUIRE_FUSED_LOWRANK_GEMM": "1"}):
        with pytest.raises(RuntimeError):
            parse_lowrank_gemm_env()

    x0 = torch.randn(32, 32, dtype=torch.bfloat16)
    w0 = torch.randn(64, 32, dtype=torch.bfloat16)
    dy0 = torch.randn(32, 64, dtype=torch.bfloat16)
    with _temp_env(
        {
            "GDN2_FUSED_LOWRANK_GEMM": "1",
            "GDN2_REQUIRE_FUSED_LOWRANK_GEMM": "1",
        }
    ):
        for fn in (
            lambda: lowrank_up_dual(x0, w0, x0, w0),
            lambda: lowrank_dgrad_dual(dy0, w0, dy0, w0),
        ):
            get_wave23_lowrank_stats(reset=True)
            with pytest.raises(RuntimeError):
                fn()

    # CPU fallback functional parity on strided fgbw slices
    torch.manual_seed(2301)
    B, T, H, K, HV, V, R = 2, 16, 4, 8, 4, 16, 16
    N_FB, N_WG = H * K, HV * V
    fw = nn.Parameter(torch.randn(N_FB, R) * 0.1)
    bw = nn.Parameter(torch.randn(N_FB, R) * 0.1)
    ww = nn.Parameter(torch.randn(N_WG, R) * 0.1)
    gw = nn.Parameter(torch.randn(N_WG, R) * 0.1)
    gb = nn.Parameter(torch.randn(N_WG) * 0.1)
    fgbw_src = torch.randn(B, T, 4 * R) * 0.25

    with _temp_env({"GDN2_FUSED_LOWRANK_GEMM": "auto", "GDN2_REQUIRE_FUSED_LOWRANK_GEMM": "0"}):
        fgbw_f = fgbw_src.clone().requires_grad_(True)
        f0, b0, w0_s, g0 = fgbw_f.split([R, R, R, R], dim=-1)
        out_f = _FusedGDN2LowRankUpFunc.apply(
            f0, b0, w0_s, g0, fw, bw, ww, gw, gb, (B, T, H, K, HV, V), (fw, bw, ww, gw, gb)
        )
        sum(t.sum() for t in out_f).backward()
        grads_f = {k: p.grad.clone() for k, p in (("fw", fw), ("bw", bw), ("ww", ww), ("gw", gw), ("gb", gb))}
        dfgbw_f = fgbw_f.grad.clone()

    for p in (fw, bw, ww, gw, gb):
        p.grad = None
    fgbw_r = fgbw_src.clone().requires_grad_(True)
    f1, b1, w1, g1 = fgbw_r.split([R, R, R, R], dim=-1)
    out_r = (
        F.linear(f1, fw).view(B, T, H, K),
        F.linear(b1, bw),
        F.linear(w1, ww),
        F.linear(g1, gw, gb).view(B, T, HV, V),
    )
    sum(t.sum() for t in out_r).backward()

    for i in range(4):
        assert_parity(out_f[i], out_r[i], dtype="fp32", name=f"cpu_lowrank.out{i}")
    assert_parity(dfgbw_f, fgbw_r.grad, dtype="fp32", name="cpu_lowrank.dfgbw")
    for k, p in (("fw", fw), ("bw", bw), ("ww", ww), ("gw", gw), ("gb", gb)):
        assert_parity(grads_f[k], p.grad, dtype="fp32", name=f"cpu_lowrank.{k}")


@pytest.mark.gpu
@pytest.mark.parametrize("seq_len", [256, 300])
def test_lowrank_up_func_gpu_parity_and_ptx_audit(seq_len: int) -> None:
    """Verify _FusedGDN2LowRankUpFunc GPU parity (ON vs OFF), zero-copy packed dfgbw, and 0-spill PTX."""
    device = require_cuda()
    require_triton()

    from speed.gdn2.triton.frontend_fusion import (
        _FusedGDN2LowRankUpFunc,
        _lowrank_dual_dgrad_bwd_kernel,
        _lowrank_dual_up_fwd_kernel,
        get_wave23_lowrank_stats,
    )

    dtype = torch.bfloat16
    B, H, K, HV, V, R = 1, 20, 64, 20, 128, 128
    N_FB, N_WG = H * K, HV * V
    torch.manual_seed(2310 + seq_len)

    fw_base = (torch.randn(N_FB, R, device=device) * 0.08).to(dtype)
    bw_base = (torch.randn(N_FB, R, device=device) * 0.08).to(dtype)
    ww_base = (torch.randn(N_WG, R, device=device) * 0.08).to(dtype)
    gw_base = (torch.randn(N_WG, R, device=device) * 0.08).to(dtype)
    gb_base = (torch.randn(N_WG, device=device) * 0.08).to(dtype)
    fgbw_in = [(torch.randn(B, seq_len, 4 * R, device=device) * 0.25).to(dtype) for _ in range(2)]
    dys = [
        (
            (torch.randn(B, seq_len, H, K, device=device) * 0.2).to(dtype),
            (torch.randn(B, seq_len, N_FB, device=device) * 0.2).to(dtype),
            (torch.randn(B, seq_len, N_WG, device=device) * 0.2).to(dtype),
            (torch.randn(B, seq_len, HV, V, device=device) * 0.2).to(dtype),
        )
        for _ in range(2)
    ]

    def _run_2mb(gemm_mode: str):
        fw = nn.Parameter(fw_base.clone())
        bw = nn.Parameter(bw_base.clone())
        ww = nn.Parameter(ww_base.clone())
        gw = nn.Parameter(gw_base.clone())
        gb = nn.Parameter(gb_base.clone())
        env = {
            "GDN2_FUSED_LOWRANK_GEMM": gemm_mode,
            "GDN2_REQUIRE_FUSED_LOWRANK_GEMM": "1" if gemm_mode == "1" else "0",
            "FP8_WGRAD_ACCUM_INPLACE": "1",
        }
        outs, dfgbws = [], []
        with _temp_env(env):
            get_wave23_lowrank_stats(reset=True)
            for s in range(2):
                fgbw = fgbw_in[s].clone().requires_grad_(True)
                f0, b0, w0, g0 = fgbw.split([R, R, R, R], dim=-1)
                res = _FusedGDN2LowRankUpFunc.apply(
                    f0, b0, w0, g0, fw, bw, ww, gw, gb, (B, seq_len, H, K, HV, V), (fw, bw, ww, gw, gb)
                )
                torch.autograd.backward(res, dys[s])
                outs.append(tuple(t.detach().clone() for t in res))
                dfgbws.append(fgbw.grad.detach().clone())
            st = get_wave23_lowrank_stats()
        grads = {k: p.grad.detach().clone() for k, p in (("fw", fw), ("bw", bw), ("ww", ww), ("gw", gw), ("gb", gb))}
        return outs, dfgbws, grads, st

    outs_ref, dfgbw_ref, grads_ref, _ = _run_2mb("0")
    outs_tst, dfgbw_tst, grads_tst, st_on = _run_2mb("1")
    assert st_on["fallback_hits"] == 0 and st_on["dual_up_fwd_hits"] == 4 and st_on["dual_dgrad_bwd_hits"] == 4

    for s in range(2):
        for o_i in range(4):
            assert_parity(outs_tst[s][o_i], outs_ref[s][o_i], atol=2e-2, rtol=2e-2, min_cos=0.999, name=f"T{seq_len}.s{s}.o{o_i}")
        assert_parity(dfgbw_tst[s], dfgbw_ref[s], atol=2e-2, rtol=2e-2, min_cos=0.999, name=f"T{seq_len}.s{s}.dfgbw")
    for k in grads_ref:
        assert_parity(grads_tst[k], grads_ref[k], atol=3e-2, rtol=3e-2, min_cos=0.999, name=f"T{seq_len}.{k}")

    for kern, nm in (
        (_lowrank_dual_up_fwd_kernel, "_lowrank_dual_up_fwd_kernel"),
        (_lowrank_dual_dgrad_bwd_kernel, "_lowrank_dual_dgrad_bwd_kernel"),
    ):
        _audit_triton_ptx_zero_spill(kern, nm, max_regs=128)


@pytest.mark.gpu
def test_gdn2_core_lr_gate_recompute_parity() -> None:
    """Verify GDN2Attention 2-microbatch parity with lr_gate_recompute=True and fused low-rank GEMM."""
    device = require_cuda()
    require_triton()

    from speed.gdn2 import GDN2Attention, install_gdn2_optimizations
    from speed.gdn2.cuda_kernels import get_gdn2_cuda_stats
    from speed.gdn2.triton.chunk_gdn2 import USE_FLA_GDN2
    from speed.gdn2.triton.frontend_fusion import get_wave23_lowrank_stats
    from speed.gdn2.triton.gdn2_core import get_gdn2_core_stats
    from speed.model.config import GPTConfig

    if not USE_FLA_GDN2:
        pytest.skip("FLA GDN-2 overlay unavailable")

    dtype = torch.bfloat16
    B, T, C = 1, 256, 512
    cfg = GPTConfig()
    for attr, val in (
        ("n_layer", 2),
        ("n_embd", C),
        ("n_head", 8),
        ("block_size", T),
        ("kimi_linear_enabled", True),
        ("kda_to_mla_ratio", 3),
        ("kda_mixer", "gdn2"),
        ("gdn2_head_dim", 64),
        ("gdn2_expand_v", 2.0),
        ("gdn2_num_v_heads", 8),
        ("gdn2_bw_rank", 128),
        ("gdn2_short_conv_kernel_size", 4),
        ("gdn2_use_short_conv", True),
        ("gdn2_allow_neg_eigval", False),
        ("gdn2_safe_gate", True),
        ("gdn2_gate_lower_bound", -5.0),
        ("gdn2_fused", True),
        ("gdn2_fuse_in_norm", False),
        ("gdn2_disable_internal_recompute", "1"),
        ("fp8_enabled", False),
        ("sm120_fp4_enabled", False),
    ):
        setattr(cfg, attr, val)

    torch.manual_seed(2320)
    base = GDN2Attention(cfg, layer_idx=0).to(device=device, dtype=dtype)
    base.A_log.data = base.A_log.data.float()
    base.dt_bias.data = base.dt_bias.data.float()
    base_sd = {k: v.detach().clone() for k, v in base.state_dict().items()}
    del base

    xs = [(torch.randn(B, T, C, device=device) * 0.25).to(dtype) for _ in range(2)]
    dys = [(torch.randn(B, T, C, device=device) * 0.25).to(dtype) for _ in range(2)]

    def _run_core(gemm_mode: str):
        env = {
            "GDN2_FUSED_LOWRANK_GEMM": gemm_mode,
            "GDN2_REQUIRE_FUSED_LOWRANK_GEMM": "1" if gemm_mode == "1" else "0",
            "GDN2_TILELANG_WY_INTRA_FUSED": "0",
            "GDN2_REQUIRE_TILELANG_WY_INTRA_FUSED": "0",
            "GDN2_CUDA_CONV_LOWRANK_INTRA_WY": "0",
            "GDN2_REQUIRE_CUDA_CONV_LOWRANK_INTRA_WY": "0",
            "GDN2_CUDA_RECOMPUTE_GATE_WY": "0",
            "GDN2_REQUIRE_CUDA_RECOMPUTE_GATE_WY": "0",
            "GDN2_CUDA_RMSNORM_GATE_BWD": "0",
            "GDN2_REQUIRE_CUDA_RMSNORM_GATE_BWD": "0",
            "GDN2_CUDA_FWD_H_O_RMSNORM": "0",
            "GDN2_REQUIRE_CUDA_FWD_H_O_RMSNORM": "0",
            "GDN2_CUDA_BWD_CP_FUSED": "0",
            "GDN2_REQUIRE_CUDA_BWD_CP_FUSED": "0",
            "FP8_WGRAD_ACCUM_INPLACE": "1",
        }
        with _temp_env(env):
            m = GDN2Attention(cfg, layer_idx=0).to(device=device, dtype=dtype)
            m.A_log.data = m.A_log.data.float()
            m.dt_bias.data = m.dt_bias.data.float()
            m.load_state_dict(base_sd)
            install_gdn2_optimizations(m, cfg)
            m.recompute_lowrank_gates = True
            m.train()
            m.zero_grad(set_to_none=True)
            get_gdn2_core_stats(reset=True)
            get_wave23_lowrank_stats(reset=True)
            get_gdn2_cuda_stats(reset=True)
            ys, dxs = [], []
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                for s in range(2):
                    xi = xs[s].clone().requires_grad_(True)
                    yi = m(xi)
                    yi.backward(dys[s])
                    ys.append(yi.detach().clone())
                    dxs.append(xi.grad.detach().clone())
            grads = {n: p.grad.detach().clone() for n, p in m.named_parameters() if p.grad is not None}
            return ys, dxs, grads, get_gdn2_core_stats(), get_wave23_lowrank_stats(), get_gdn2_cuda_stats()

    ys_ref, dxs_ref, grads_ref, cs_ref, _, cuda_ref = _run_core("0")
    ys_tst, dxs_tst, grads_tst, cs_tst, w23, cuda_tst = _run_core("1")
    print(f"[lr_gate_recompute] cs_tst={cs_tst} w23_stats={w23}", flush=True)
    phase3_cuda_hit_keys = (
        "conv_lowrank_intra_wy_orig_hits",
        "conv_lowrank_intra_wy_retain_hits",
        "recompute_gate_wy_hits",
        "rmsnorm_gate_bwd_hits",
        "fwd_h_o_rmsnorm_bf16_hits",
        "fwd_h_o_rmsnorm_fp8_hits",
        "fwd_h_o_rmsnorm_cp_hits",
        "bwd_cp_fused_hits",
    )
    for label, st in (("ref", cuda_ref), ("tst", cuda_tst)):
        active_p3 = {k: st[k] for k in phase3_cuda_hit_keys if st.get(k, 0) != 0}
        assert not active_p3, f"Phase 3 CUDA overlays must be isolated off in {label}: {active_p3}"
    assert cs_ref["lowrank_gate_recompute_hits"] == 2 and cs_tst["lowrank_gate_recompute_hits"] == 2
    # Across 2 microbatches with fused low-rank out_gate (no separate gate_4d up-proj):
    #   dual_up_fwd: 2x fwd (f, b) + 2x bwd recompute (f, b) = 4
    #   single_up_fwd: 2x fwd (w) + 2x bwd recompute (w) = 4
    #   dual_dgrad_bwd: 2x bwd (df, db) = 2; single_dgrad_bwd: 2x bwd (dg, dw) = 4
    assert w23["fallback_hits"] == 0, f"Unexpected low-rank GEMM fallback: {w23}"
    assert w23["dual_up_fwd_hits"] == 4, f"Expected 4 dual_up_fwd_hits, got {w23}"
    assert w23["single_up_fwd_hits"] == 4, f"Expected 4 single_up_fwd_hits, got {w23}"
    assert w23["dual_dgrad_bwd_hits"] == 2, f"Expected 2 dual_dgrad_bwd_hits, got {w23}"
    assert w23["single_dgrad_bwd_hits"] == 4, f"Expected 4 single_dgrad_bwd_hits, got {w23}"

    for s in range(2):
        assert_parity(ys_tst[s], ys_ref[s], atol=3e-2, rtol=3e-2, min_cos=0.999, name=f"lr_recomp.s{s}.y")
        assert_parity(dxs_tst[s], dxs_ref[s], atol=3e-2, rtol=3e-2, min_cos=0.999, name=f"lr_recomp.s{s}.dx")
    for k in grads_ref:
        assert_parity(grads_tst[k], grads_ref[k], atol=5e-2, rtol=5e-2, min_cos=0.998, name=f"lr_recomp.{k}")


def _audit_triton_zero_spill_and_smem(
    kernel_obj: Any,
    name: str,
    *,
    max_shared_bytes: int = 32768,
    compiled_override: Any | None = None,
) -> list[dict[str, int]]:
    """Audit Triton compiled metadata: n_spills == 0, 0 <= shared <= max_shared_bytes, zero PTX local ops."""
    if compiled_override is not None:
        entries = [compiled_override]
    else:
        entries = list(_iter_triton_compiled(getattr(kernel_obj, "device_caches", None)))
        if not entries:
            entries = list(_iter_triton_compiled(getattr(kernel_obj, "cache", None)))
    assert len(entries) > 0, f"No compiled Triton entries found for {name} (possible silent fallback!)"
    reports: list[dict[str, int]] = []
    for compiled in entries:
        meta = getattr(compiled, "metadata", None)
        n_spills_raw = getattr(compiled, "n_spills", None)
        if n_spills_raw is None and meta is not None:
            n_spills_raw = getattr(meta, "n_spills", None)
        shared_raw = getattr(meta, "shared", None) if meta is not None else getattr(compiled, "shared", None)
        n_regs_raw = getattr(compiled, "n_regs", None)
        if n_regs_raw is None and meta is not None:
            n_regs_raw = getattr(meta, "n_regs", None)
        n_spills = -1 if n_spills_raw is None else int(n_spills_raw)
        shared = -1 if shared_raw is None else int(shared_raw)
        n_regs = -1 if n_regs_raw is None else int(n_regs_raw)

        local_ops = 0
        asm = getattr(compiled, "asm", None) or {}
        if isinstance(asm, dict) and "ptx" in asm:
            ptx = asm["ptx"].decode("utf-8", errors="ignore") if isinstance(asm["ptx"], bytes) else asm["ptx"]
            local_ops = len(re.findall(r"\b(?:ld|st)\.local\b", ptx))

        rep = {"n_regs": n_regs, "n_spills": n_spills, "shared": shared, "ptx_local_ops": local_ops}
        reports.append(rep)
        assert n_spills == 0, f"{name}: Triton register spill detected: {rep}"
        assert 0 <= shared <= max_shared_bytes, (
            f"{name}: shared memory {shared} bytes exceeds {max_shared_bytes} bytes: {rep}"
        )
        assert local_ops == 0, f"{name}: PTX contains {local_ops} ld/st.local spill ops: {rep}"
    return reports


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.parametrize(
    "tag,B,T,HV,V,R,has_bias",
    [
        ("aligned_M1024_optC", 1, 1024, 20, 128, 128, True),
        ("nondiv_M113", 1, 113, 8, 128, 128, True),
        ("nondiv_M226_R48", 2, 113, 4, 128, 48, True),
        ("aligned_M1024_nobias", 1, 1024, 8, 128, 128, False),
    ],
)
def test_headwise_rmsnorm_gated_lowrank_fwd_bwd_parity_and_zero_spill_gpu(
    tag: str,
    B: int,
    T: int,
    HV: int,
    V: int,
    R: int,
    has_bias: bool,
) -> None:
    """P1-1 L1 GPU: fused low-rank rmsnorm_gate fwd & direct bwd parity vs FP32 + 0-spill / <=32KiB SMEM."""
    device = require_cuda()
    require_triton()

    import triton

    from fla.ops.common.chunk_delta_h import chunk_gdn2_fwd_kernel_rmsnorm_gate_lowrank_tiled
    from speed.gdn2.triton.headwise_rmsnorm_gated import (
        _headwise_rmsnorm_gate_lowrank_bwd_hierarchical_kernel,
        headwise_rmsnorm_gated_lowrank_bwd_direct,
    )

    M = B * T
    eps = 1e-5
    torch.manual_seed(2810 + M + HV * 13 + R + int(has_bias))

    # Realistic activation scales: per-head variance skew + mild outlier channels + spanning gate pre-activations
    head_scales = torch.linspace(0.4, 1.8, HV, device=device, dtype=torch.float32).view(1, 1, HV, 1)
    x_f32 = torch.randn(B, T, HV, V, device=device, dtype=torch.float32) * head_scales
    x_f32[..., ::31] *= 2.5  # realistic RMSNorm channel outliers
    x = x_f32.to(torch.bfloat16).contiguous()

    g0_2d = (torch.randn(M, R, device=device, dtype=torch.float32) * 0.5).to(torch.bfloat16).contiguous()
    gw = (torch.randn(HV * V, R, device=device, dtype=torch.float32) * (1.2 / (R**0.5))).to(torch.bfloat16).contiguous()
    gb = (
        (torch.randn(HV * V, device=device, dtype=torch.float32) * 0.8 + 0.25).to(torch.bfloat16).contiguous()
        if has_bias
        else None
    )
    weight = (torch.randn(V, device=device, dtype=torch.float32) * 0.25 + 1.0).to(torch.bfloat16).contiguous()
    grad_out = (torch.randn(B, T, HV, V, device=device, dtype=torch.float32) * 0.5).to(torch.bfloat16).contiguous()

    # Independent pure-FP32 PyTorch autograd reference (strict Role Isolation)
    x_ref = x.detach().float().requires_grad_(True)
    gate_ref = (
        F.linear(
            g0_2d.detach().float(),
            gw.detach().float(),
            None if gb is None else gb.detach().float(),
        )
        .view(B, T, HV, V)
        .detach()
        .requires_grad_(True)
    )
    w_ref = weight.detach().float().requires_grad_(True)
    rstd_ref = torch.rsqrt(x_ref.pow(2).mean(dim=-1, keepdim=True) + eps)
    out_ref = x_ref * rstd_ref * w_ref.view(1, 1, 1, V) * torch.sigmoid(gate_ref)
    out_ref.backward(grad_out.detach().float())

    # 1. Fused forward: chunk_gdn2_fwd_kernel_rmsnorm_gate_lowrank_tiled
    poison_cuda_allocator(device, num_chunks=2, chunk_mb=8)
    out_triton = torch.empty_like(x)
    rstd_triton = torch.empty(M * HV, device=device, dtype=torch.float32)
    bm = 32 if M >= 32 else 16
    bk = 32 if R >= 32 else 16
    block_cols = triton.next_power_of_2(V)
    comp_fwd = chunk_gdn2_fwd_kernel_rmsnorm_gate_lowrank_tiled[(triton.cdiv(M, bm), HV)](
        x_ptr=x,
        g0_ptr=g0_2d,
        gw_ptr=gw,
        gb_ptr=(weight if gb is None else gb),
        weight_ptr=weight,
        out_ptr=out_triton,
        rstd_ptr=rstd_triton,
        M=M,
        R=R,
        stride_g0m=int(g0_2d.stride(0)),
        stride_gwn=int(gw.stride(0)),
        HV=HV,
        n_cols=V,
        eps=eps,
        BLOCK_M=bm,
        BLOCK_COLS=block_cols,
        BK=bk,
        HAS_BIAS=(gb is not None),
        STORE_RSTD=True,
        EVEN_R=(R % bk == 0),
        num_warps=4,
        num_stages=2,
    )

    # 2. Fused backward: headwise_rmsnorm_gated_lowrank_bwd_direct
    poison_cuda_allocator(device, num_chunks=2, chunk_mb=8)
    grad_x, grad_gate, grad_weight = headwise_rmsnorm_gated_lowrank_bwd_direct(
        grad_out, x, g0_2d, gw, gb, weight, rstd_triton
    )

    fwd_audit = _audit_triton_zero_spill_and_smem(
        chunk_gdn2_fwd_kernel_rmsnorm_gate_lowrank_tiled,
        f"lowrank_fwd.{tag}",
        max_shared_bytes=32768,
        compiled_override=comp_fwd if hasattr(comp_fwd, "metadata") else None,
    )
    bwd_audit = _audit_triton_zero_spill_and_smem(
        _headwise_rmsnorm_gate_lowrank_bwd_hierarchical_kernel,
        f"lowrank_bwd.{tag}",
        max_shared_bytes=32768,
    )
    print(
        f"[lowrank_rmsnorm_gate.{tag}] fwd_meta={fwd_audit[0]} bwd_meta={bwd_audit[-1]} "
        f"out={compute_parity_metrics(out_triton, out_ref)} "
        f"dx={compute_parity_metrics(grad_x, x_ref.grad)} "
        f"dg={compute_parity_metrics(grad_gate, gate_ref.grad)} "
        f"dw={compute_parity_metrics(grad_weight, w_ref.grad)}",
        flush=True,
    )

    assert_parity(out_triton, out_ref, atol=3e-2, rtol=3e-2, min_cos=0.9999, name=f"{tag}.out")
    assert_parity(
        rstd_triton, rstd_ref.reshape(-1), atol=1e-3, rtol=1e-3, min_cos=0.99999, dtype="fp32", name=f"{tag}.rstd"
    )
    assert_parity(grad_x, x_ref.grad, atol=3e-2, rtol=3e-2, min_cos=0.9999, name=f"{tag}.grad_x")
    assert_parity(grad_gate, gate_ref.grad, atol=3e-2, rtol=3e-2, min_cos=0.9999, name=f"{tag}.grad_gate")
    assert_grad_parity(
        grad_weight,
        w_ref.grad,
        atol=5e-2,
        rtol=5e-2,
        min_cos=0.9999,
        max_rel_l2=2e-2,
        ulp_mult=4.0,
        dtype="bf16",
        name=f"{tag}.grad_weight",
    )
