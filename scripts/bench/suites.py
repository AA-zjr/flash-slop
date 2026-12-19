"""Standalone operator & ablation benchmark suites (GDN-2, RMSNorm, Landmark/MLA, Loss/MTP, Optim, TE FP8)."""

from __future__ import annotations

import contextlib
import gc
import importlib.util
import json
import math
import os
import platform
import re
import statistics
import subprocess
import sys
import threading
import time
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable


from .hardware import (
    GpuSpec,
    _cleanup_cuda,
    check_parity,
)


# ===========================================================================
# 7. Deep Operator & Ablation Suites ([3] - [8])
# ===========================================================================

def run_gdn2_suite(
    torch_mod,
    bench,
    *,
    B: int,
    T: int,
    D: int,
    H: int,
    K: int,
    V: int,
    gdn2_fuse_in_norm: bool,
    dtype,
) -> dict[str, Any]:
    results: dict[str, Any] = {"status": "ok", "benchmarks": [], "parity": [], "saved_tensors": {}, "errors": []}
    elem_sz = torch_mod.empty((), dtype=dtype).element_size()
    kd = H * K
    vd = H * V
    hv = V

    # (a) .contiguous() slice-copy overhead
    try:
        in_out = 3 * kd + 2 * vd + 2 * hv
        proj = torch_mod.randn((B, T, in_out), device="cuda", dtype=dtype)
        qkv_raw, f0, b_flat, w_flat, g0 = proj.split([2 * kd + vd, hv, kd, vd, hv], dim=-1)
        q_s, k_s, v_s = qkv_raw.split([kd, kd, vd], dim=-1)
        bytes_fg = 2 * (f0.numel() + g0.numel()) * elem_sz
        bytes_all6 = 2 * (q_s.numel() + k_s.numel() + v_s.numel() + b_flat.numel() + w_flat.numel() + f0.numel() + g0.numel()) * elem_sz
        results["benchmarks"].append(bench("gdn2.contiguous_f0_g0_only", lambda: (f0.contiguous(), g0.contiguous()), est_bytes=bytes_fg))
        results["benchmarks"].append(bench("gdn2.contiguous_qkv_bw_fg_slices", lambda: (q_s.contiguous(), k_s.contiguous(), v_s.contiguous(), b_flat.contiguous(), w_flat.contiguous(), f0.contiguous(), g0.contiguous()), est_bytes=bytes_all6))
        del proj, qkv_raw, f0, b_flat, w_flat, g0, q_s, k_s, v_s
        _cleanup_cuda(torch_mod)
    except Exception as exc:
        results["errors"].append(f"gdn2.contiguous: {exc!r}")

    # (b) fused_qkv_conv_silu_l2norm vs unfused + fwd/bwd parity
    try:
        from speed.gdn2.short_conv import CausalDepthwiseShortConv1d
        from speed.gdn2.triton.fused_conv_norm import fused_qkv_conv_silu_l2norm

        C_qkv = 2 * kd + vd
        W_conv = 4
        x_qkv = torch_mod.randn((B, T, C_qkv), device="cuda", dtype=dtype, requires_grad=True)
        conv_mod = CausalDepthwiseShortConv1d(C_qkv, W_conv).to(device="cuda", dtype=dtype)
        w_conv = conv_mod.conv.weight.squeeze(1).detach().clone().requires_grad_(True)
        b_conv = conv_mod.conv.bias.detach().clone().requires_grad_(True)
        dq_g = torch_mod.randn((B, T, H, K), device="cuda", dtype=dtype)
        dk_g = torch_mod.randn((B, T, H, K), device="cuda", dtype=dtype)
        dv_g = torch_mod.randn((B, T, H, V), device="cuda", dtype=dtype)

        def _l2n(t):
            tf = t.float()
            return (tf * torch_mod.rsqrt((tf * tf).sum(dim=-1, keepdim=True) + 1e-6)).to(t.dtype)

        def _unfused_conv_fwd():
            y = conv_mod(x_qkv, activation="silu")
            q, k, v = y.split([kd, kd, vd], dim=-1)
            return _l2n(q.view(B, T, H, K)), _l2n(k.view(B, T, H, K)), v.view(B, T, H, V)

        def _fused_conv_fwd():
            return fused_qkv_conv_silu_l2norm(
                x_qkv, w_conv, b_conv, num_heads=H, num_v_heads=H, head_k_dim=K, head_v_dim=V,
            )

        def _clear_conv():
            x_qkv.grad = None
            w_conv.grad = None
            b_conv.grad = None
            conv_mod.zero_grad(set_to_none=True)

        # Numerical parity gate (fwd + bwd)
        _clear_conv()
        ref_out = _unfused_conv_fwd()
        torch_mod.autograd.backward(ref_out, (dq_g, dk_g, dv_g))
        ref_dx = x_qkv.grad.detach().clone()
        _clear_conv()
        tst_out = _fused_conv_fwd()
        torch_mod.autograd.backward(tst_out, (dq_g, dk_g, dv_g))
        tst_dx = x_qkv.grad.detach().clone()
        results["parity"].append(check_parity(torch_mod, ref_out, tst_out, label="gdn2.conv_silu_l2norm.fwd"))
        results["parity"].append(check_parity(torch_mod, ref_dx, tst_dx, label="gdn2.conv_silu_l2norm.dx"))
        del ref_out, tst_out, ref_dx, tst_dx

        bytes_conv_fwd = 2 * B * T * C_qkv * elem_sz
        bytes_conv_fb = 5 * B * T * C_qkv * elem_sz
        with torch_mod.no_grad():
            results["benchmarks"].append(bench("gdn2.conv_silu_l2norm.fused_fwd", _fused_conv_fwd, est_bytes=bytes_conv_fwd))
            results["benchmarks"].append(bench("gdn2.conv_silu_l2norm.unfused_fwd", _unfused_conv_fwd, est_bytes=bytes_conv_fwd))
        results["benchmarks"].append(bench("gdn2.conv_silu_l2norm.fused_fwd_bwd", lambda: torch_mod.autograd.backward(_fused_conv_fwd(), (dq_g, dk_g, dv_g)), est_bytes=bytes_conv_fb, setup_each=_clear_conv))
        results["benchmarks"].append(bench("gdn2.conv_silu_l2norm.unfused_fwd_bwd", lambda: torch_mod.autograd.backward(_unfused_conv_fwd(), (dq_g, dk_g, dv_g)), est_bytes=bytes_conv_fb, setup_each=_clear_conv))
        del x_qkv, conv_mod, w_conv, b_conv, dq_g, dk_g, dv_g
        _cleanup_cuda(torch_mod)
    except Exception as exc:
        results["errors"].append(f"gdn2.conv_silu_l2norm: {exc!r}")

    # (c) fused_bw_sigmoid vs eager + parity
    try:
        from speed.gdn2.triton.fused_gates import fused_bw_sigmoid

        b_in = torch_mod.randn((B, T, kd), device="cuda", dtype=dtype, requires_grad=True)
        w_in = torch_mod.randn((B, T, vd), device="cuda", dtype=dtype, requires_grad=True)
        db_g = torch_mod.randn_like(b_in)
        dw_g = torch_mod.randn_like(w_in)

        def _clear_bw():
            b_in.grad = None
            w_in.grad = None

        def _fused_bw_fwd():
            return fused_bw_sigmoid(b_in, w_in, b_scale=1.0, out_dtype=dtype)

        def _eager_bw_fwd():
            return torch_mod.sigmoid(b_in.float()).to(dtype), torch_mod.sigmoid(w_in.float()).to(dtype)

        _clear_bw()
        ro = _eager_bw_fwd()
        torch_mod.autograd.backward(ro, (db_g, dw_g))
        rg = (b_in.grad.detach().clone(), w_in.grad.detach().clone())
        _clear_bw()
        to = _fused_bw_fwd()
        torch_mod.autograd.backward(to, (db_g, dw_g))
        tg = (b_in.grad.detach().clone(), w_in.grad.detach().clone())
        results["parity"].append(check_parity(torch_mod, ro, to, label="gdn2.bw_sigmoid.fwd"))
        results["parity"].append(check_parity(torch_mod, rg, tg, label="gdn2.bw_sigmoid.bwd"))
        del ro, to, rg, tg

        bytes_bw_fwd = 2 * B * T * (kd + vd) * elem_sz
        bytes_bw_fb = 5 * B * T * (kd + vd) * elem_sz
        with torch_mod.no_grad():
            results["benchmarks"].append(bench("gdn2.bw_sigmoid.fused_fwd", _fused_bw_fwd, est_bytes=bytes_bw_fwd))
            results["benchmarks"].append(bench("gdn2.bw_sigmoid.eager_fwd", _eager_bw_fwd, est_bytes=bytes_bw_fwd))
        results["benchmarks"].append(bench("gdn2.bw_sigmoid.fused_fwd_bwd", lambda: torch_mod.autograd.backward(_fused_bw_fwd(), (db_g, dw_g)), est_bytes=bytes_bw_fb, setup_each=_clear_bw))
        results["benchmarks"].append(bench("gdn2.bw_sigmoid.eager_fwd_bwd", lambda: torch_mod.autograd.backward(_eager_bw_fwd(), (db_g, dw_g)), est_bytes=bytes_bw_fb, setup_each=_clear_bw))
        del b_in, w_in, db_g, dw_g
        _cleanup_cuda(torch_mod)
    except Exception as exc:
        results["errors"].append(f"gdn2.bw_sigmoid: {exc!r}")

    # (d) chunk_gdn2 2x2 fusion matrix + parity + FLOPs
    try:
        from fla.ops.gdn2 import chunk_gdn2
        from speed.gdn2.native import gdn2_log_gate

        q = torch_mod.randn((B, T, H, K), device="cuda", dtype=dtype, requires_grad=True)
        k = torch_mod.randn((B, T, H, K), device="cuda", dtype=dtype, requires_grad=True)
        # GDN-2's Householder erase step (I - k (b*k)^T) mathematically requires ||k||_2 = 1;
        # when use_qk_l2norm_in_kernel=False, callers must supply pre-normalized q, k (matching
        # GDN2Attention's fused_conv_silu_l2norm frontend and FLA's official test_gdn2.py).
        q_norm = torch_mod.nn.functional.normalize(q.detach().float(), p=2, dim=-1).to(dtype).requires_grad_(True)
        k_norm = torch_mod.nn.functional.normalize(k.detach().float(), p=2, dim=-1).to(dtype).requires_grad_(True)
        v = torch_mod.randn((B, T, H, V), device="cuda", dtype=dtype, requires_grad=True)
        g_raw = torch_mod.randn((B, T, H, K), device="cuda", dtype=dtype, requires_grad=True)
        b_gate = torch_mod.rand((B, T, H, K), device="cuda", dtype=dtype, requires_grad=True)
        w_gate = torch_mod.rand((B, T, H, V), device="cuda", dtype=dtype, requires_grad=True)
        A_log = torch_mod.log(torch_mod.empty((H,), device="cuda", dtype=torch_mod.float32).uniform_(1.0, 16.0)).requires_grad_(True)
        dt_bias = torch_mod.zeros((H * K,), device="cuda", dtype=torch_mod.float32, requires_grad=True)
        do_g = torch_mod.randn((B, T, H, V), device="cuda", dtype=dtype)

        def _clear_chunk():
            for t in (q, k, q_norm, k_norm, v, g_raw, b_gate, w_gate, A_log, dt_bias):
                t.grad = None

        bytes_chunk_fb = 21 * B * T * H * K * elem_sz
        # Approximate FLOPs for fwd+bwd chunk recurrence (~3 * 8 * B * T * H * K^2)
        flops_chunk_fb = 24.0 * B * T * H * K * K

        # Parity check gate1 vs gate0 (with L2-normalized q_norm, k_norm and l2=0 so inputs are valid & identical)
        _clear_chunk()
        o_g1, _ = chunk_gdn2(q_norm, k_norm, v, g_raw, b_gate, w_gate, scale=K ** -0.5, output_final_state=False, use_qk_l2norm_in_kernel=False, use_gate_in_kernel=True, A_log=A_log, dt_bias=dt_bias)
        o_g1.backward(do_g)
        dq_g1 = q_norm.grad.detach().clone()
        dg_g1 = g_raw.grad.detach().clone()
        _clear_chunk()
        g_act = gdn2_log_gate(g_raw, A_log, dt_bias, lower_bound=None)
        o_g0, _ = chunk_gdn2(q_norm, k_norm, v, g_act, b_gate, w_gate, scale=K ** -0.5, output_final_state=False, use_qk_l2norm_in_kernel=False, use_gate_in_kernel=False)
        o_g0.backward(do_g)
        dq_g0 = q_norm.grad.detach().clone()
        dg_g0 = g_raw.grad.detach().clone()
        results["parity"].append(check_parity(torch_mod, o_g0, o_g1, label="gdn2.chunk_gdn2.gate1_vs_gate0.fwd"))
        results["parity"].append(check_parity(torch_mod, dq_g0, dq_g1, label="gdn2.chunk_gdn2.gate1_vs_gate0.dq"))
        results["parity"].append(check_parity(torch_mod, dg_g0, dg_g1, label="gdn2.chunk_gdn2.gate1_vs_gate0.dg"))
        del o_g1, o_g0, dq_g1, dq_g0, dg_g1, dg_g0, g_act

        for use_gate in (True, False):
            for use_l2 in (True, False):
                label = f"gdn2.chunk_gdn2.gate{int(use_gate)}_l2{int(use_l2)}_fwd_bwd"

                def _run_chunk(ug=use_gate, ul2=use_l2):
                    qi, ki = (q, k) if ul2 else (q_norm, k_norm)
                    if ug:
                        o, _ = chunk_gdn2(
                            qi, ki, v, g_raw, b_gate, w_gate,
                            scale=K ** -0.5, output_final_state=False,
                            use_qk_l2norm_in_kernel=ul2, use_gate_in_kernel=True,
                            A_log=A_log, dt_bias=dt_bias,
                        )
                    else:
                        ga = gdn2_log_gate(g_raw, A_log, dt_bias, lower_bound=None)
                        o, _ = chunk_gdn2(
                            qi, ki, v, ga, b_gate, w_gate,
                            scale=K ** -0.5, output_final_state=False,
                            use_qk_l2norm_in_kernel=ul2, use_gate_in_kernel=False,
                        )
                    o.backward(do_g)

                results["benchmarks"].append(bench(label, _run_chunk, est_bytes=bytes_chunk_fb, est_flops=flops_chunk_fb, setup_each=_clear_chunk))

        del q, k, q_norm, k_norm, v, g_raw, b_gate, w_gate, A_log, dt_bias, do_g
        _cleanup_cuda(torch_mod)
    except Exception as exc:
        results["errors"].append(f"gdn2.chunk_gdn2: {exc!r}")

    # (e) headwise_rmsnorm_gated fused vs unfused + parity
    try:
        from speed.gdn2.native import HeadwiseRMSNormGated
        from speed.gdn2.triton.headwise_rmsnorm_gated import fused_headwise_rmsnorm_gated

        x_n = torch_mod.randn((B, T, H, V), device="cuda", dtype=dtype, requires_grad=True)
        g_n = torch_mod.randn((B, T, H, V), device="cuda", dtype=dtype, requires_grad=True)
        do_n = torch_mod.randn((B, T, H, V), device="cuda", dtype=dtype)
        norm_mod = HeadwiseRMSNormGated(V, eps=1e-5).to(device="cuda", dtype=dtype)

        def _clear_norm():
            x_n.grad = None
            g_n.grad = None
            norm_mod.zero_grad(set_to_none=True)

        _clear_norm()
        yr = norm_mod(x_n, g_n)
        yr.backward(do_n)
        gr = (x_n.grad.detach().clone(), g_n.grad.detach().clone())
        _clear_norm()
        yt = fused_headwise_rmsnorm_gated(x_n, g_n, norm_mod.weight, norm_mod.eps)
        yt.backward(do_n)
        gt = (x_n.grad.detach().clone(), g_n.grad.detach().clone())
        results["parity"].append(check_parity(torch_mod, yr, yt, label="gdn2.headwise_rmsnorm_gated.fwd"))
        results["parity"].append(check_parity(torch_mod, gr, gt, label="gdn2.headwise_rmsnorm_gated.bwd"))
        del yr, yt, gr, gt

        bytes_n_fwd = 3 * B * T * H * V * elem_sz
        bytes_n_fb = 7 * B * T * H * V * elem_sz
        with torch_mod.no_grad():
            results["benchmarks"].append(bench("gdn2.headwise_rmsnorm_gated.fused_fwd", lambda: fused_headwise_rmsnorm_gated(x_n, g_n, norm_mod.weight, norm_mod.eps), est_bytes=bytes_n_fwd))
            results["benchmarks"].append(bench("gdn2.headwise_rmsnorm_gated.unfused_fwd", lambda: norm_mod(x_n, g_n), est_bytes=bytes_n_fwd))
        results["benchmarks"].append(bench("gdn2.headwise_rmsnorm_gated.fused_fwd_bwd", lambda: fused_headwise_rmsnorm_gated(x_n, g_n, norm_mod.weight, norm_mod.eps).backward(do_n), est_bytes=bytes_n_fb, setup_each=_clear_norm))
        results["benchmarks"].append(bench("gdn2.headwise_rmsnorm_gated.unfused_fwd_bwd", lambda: norm_mod(x_n, g_n).backward(do_n), est_bytes=bytes_n_fb, setup_each=_clear_norm))
        del x_n, g_n, do_n, norm_mod
        _cleanup_cuda(torch_mod)
    except Exception as exc:
        results["errors"].append(f"gdn2.headwise_rmsnorm_gated: {exc!r}")

    # (f) Full GDN2Attention: forward, forward_logical_chunk (with state), decode_step + saved_tensors
    try:
        from speed.gdn2 import GDN2Attention, install_gdn2_optimizations

        cfg = SimpleNamespace(
            n_embd=D,
            n_head=H,
            n_layer=32,
            gdn2_head_dim=K,
            gdn2_expand_v=float(V) / float(K),
            gdn2_num_v_heads=H,
            gdn2_short_conv_kernel_size=4,
            gdn2_use_short_conv=True,
            gdn2_allow_neg_eigval=False,
            gdn2_safe_gate=True,
            gdn2_gate_lower_bound=-5.0,
            gdn2_fused=True,
            gdn2_fuse_in_norm=bool(gdn2_fuse_in_norm),
            fp8_enabled=False,
            gdn2_decay_precision="bf16",
            gdn2_bw_precision="bf16",
            gdn2_out_gate_precision="bf16",
        )
        attn = GDN2Attention(cfg, layer_idx=0).to(device="cuda", dtype=dtype)
        install_gdn2_optimizations(attn, cfg)
        attn.A_log.data = attn.A_log.data.float()
        attn.dt_bias.data = attn.dt_bias.data.float()

        x_full = torch_mod.randn((B, T, D), device="cuda", dtype=dtype, requires_grad=True)
        dy_full = torch_mod.randn((B, T, D), device="cuda", dtype=dtype)

        saved_records: list[tuple[int, int, tuple[int, ...], str]] = []
        seen_ptrs: set[int] = set()

        def _pack_hook(t):
            if isinstance(t, torch_mod.Tensor) and t.is_cuda:
                try:
                    raw = getattr(t, "_data", None)
                    stor_t = raw if isinstance(raw, torch_mod.Tensor) else t
                    ptr = stor_t.untyped_storage().data_ptr()
                    if ptr not in seen_ptrs:
                        seen_ptrs.add(ptr)
                        dt_label = (
                            f"{type(t).__name__}({str(stor_t.dtype).replace('torch.', '')})"
                            if raw is not None
                            else str(t.dtype).replace("torch.", "")
                        )
                        saved_records.append(
                            (ptr, stor_t.numel() * stor_t.element_size(), tuple(t.shape), dt_label)
                        )
                except Exception:
                    pass
            return t

        attn.zero_grad(set_to_none=True)
        x_full.grad = None
        with torch_mod.autograd.graph.saved_tensors_hooks(_pack_hook, lambda t: t):
            y_probe = attn(x_full)
        y_probe.backward(dy_full)
        del y_probe
        total_saved_bytes = sum(r[1] for r in saved_records)
        results["saved_tensors"] = {
            "unique_cuda_tensors": len(saved_records),
            "total_saved_mib": round(total_saved_bytes / (1024.0 ** 2), 2),
            "projected_24_layers_gib": round(24.0 * total_saved_bytes / (1024.0 ** 3), 2),
            "top_tensors": [
                {"shape": list(r[2]), "dtype": r[3], "mib": round(r[1] / (1024.0 ** 2), 2)}
                for r in sorted(saved_records, key=lambda r: -r[1])[:8]
            ],
        }

        def _clear_full():
            x_full.grad = None
            attn.zero_grad(set_to_none=True)

        # Analytic layer FLOPs: projections + chunk core
        proj_params = D * (3 * kd + 2 * vd + 2 * hv) + hv * (kd + vd) + vd * D
        layer_fwd_flops = 2.0 * B * T * proj_params + 8.0 * B * T * H * K * K

        with torch_mod.no_grad():
            results["benchmarks"].append(bench("gdn2.GDN2Attention.fwd", lambda: attn(x_full), est_flops=layer_fwd_flops))
            _, mem0 = attn.forward_logical_chunk(x_full, memory=None)
        results["benchmarks"].append(bench("gdn2.GDN2Attention.fwd_bwd", lambda: attn(x_full).backward(dy_full), est_flops=3.0 * layer_fwd_flops, setup_each=_clear_full))
        results["benchmarks"].append(bench("gdn2.GDN2Attention.logical_chunk_with_state_fb", lambda: attn.forward_logical_chunk(x_full, memory=mem0)[0].backward(dy_full), est_flops=3.0 * layer_fwd_flops, setup_each=_clear_full))

        # Single-token decode_step latency
        x_dec = torch_mod.randn((B, 1, D), device="cuda", dtype=dtype)
        with torch_mod.no_grad():
            _, dec_cache = attn.decode_step(x_dec, cache=None)
            results["benchmarks"].append(bench("gdn2.GDN2Attention.decode_step_t1", lambda: attn.decode_step(x_dec, cache=dec_cache)))
        del attn, x_full, dy_full, mem0, x_dec, dec_cache
        _cleanup_cuda(torch_mod)
    except Exception as exc:
        results["errors"].append(f"gdn2.GDN2Attention: {exc!r}")

    return results


def run_kda_rmsnorm_rope_suite(
    torch_mod,
    bench,
    *,
    B: int,
    T: int,
    D: int,
    H: int,
    K: int,
    mla_rope_dim: int,
    dtype,
) -> dict[str, Any]:
    """Benchmark Triton grouped-bwd RMSNorm, Triton RoPE, and KDA (if FLA KDA available)."""
    results: dict[str, Any] = {"status": "ok", "benchmarks": [], "parity": [], "errors": []}
    elem_sz = torch_mod.empty((), dtype=dtype).element_size()

    # (a) Triton grouped-bwd RMSNorm vs PyTorch reference (+ parity)
    try:
        from speed.rmsnorm.native import rmsnorm_ref
        from speed.rmsnorm.triton_kernel import fused_rmsnorm

        for dim_name, dim_val in (("D1280", D), ("D256_mla_latent", 256)):
            x = torch_mod.randn((B * T, dim_val), device="cuda", dtype=dtype, requires_grad=True)
            w = torch_mod.ones((dim_val,), device="cuda", dtype=dtype, requires_grad=True)
            dy = torch_mod.randn_like(x)

            def _clr(xx=x, ww=w):
                xx.grad = None
                ww.grad = None

            _clr()
            yr = rmsnorm_ref(x, w, 1e-5)
            yr.backward(dy)
            gr = (x.grad.detach().clone(), w.grad.detach().clone())
            _clr()
            yt = fused_rmsnorm(x, w, 1e-5)
            yt.backward(dy)
            gt = (x.grad.detach().clone(), w.grad.detach().clone())
            results["parity"].append(check_parity(torch_mod, yr, yt, label=f"rmsnorm.{dim_name}.fwd"))
            results["parity"].append(check_parity(torch_mod, gr[0], gt[0], label=f"rmsnorm.{dim_name}.dx"))
            results["parity"].append(check_parity(torch_mod, gr[1], gt[1], label=f"rmsnorm.{dim_name}.dw"))
            del yr, yt, gr, gt

            bytes_fwd = 2 * B * T * dim_val * elem_sz
            bytes_fb = 5 * B * T * dim_val * elem_sz
            with torch_mod.no_grad():
                results["benchmarks"].append(bench(f"rmsnorm.{dim_name}.triton_fwd", lambda xx=x, ww=w: fused_rmsnorm(xx, ww, 1e-5), est_bytes=bytes_fwd))
                results["benchmarks"].append(bench(f"rmsnorm.{dim_name}.ref_fwd", lambda xx=x, ww=w: rmsnorm_ref(xx, ww, 1e-5), est_bytes=bytes_fwd))
            results["benchmarks"].append(bench(f"rmsnorm.{dim_name}.triton_fwd_bwd", lambda xx=x, ww=w, d=dy: fused_rmsnorm(xx, ww, 1e-5).backward(d), est_bytes=bytes_fb, setup_each=_clr))
            results["benchmarks"].append(bench(f"rmsnorm.{dim_name}.ref_fwd_bwd", lambda xx=x, ww=w, d=dy: rmsnorm_ref(xx, ww, 1e-5).backward(d), est_bytes=bytes_fb, setup_each=_clr))
            del x, w, dy
        _cleanup_cuda(torch_mod)
    except Exception as exc:
        results["errors"].append(f"rmsnorm: {exc!r}")

    # (b) Triton RoPE vs PyTorch reference (+ parity)
    try:
        from speed.mla.native import apply_rope_ref
        from speed.mla.rope import apply_rope_triton

        for rname, rdim in ((f"D{mla_rope_dim}_mla", mla_rope_dim), ("D64_full", 64)):
            x = torch_mod.randn((B, T, H, rdim), device="cuda", dtype=dtype, requires_grad=True)
            dy = torch_mod.randn_like(x)
            pos = torch_mod.arange(T, device="cuda", dtype=torch_mod.float32)
            inv_freq = 1.0 / (10000.0 ** (torch_mod.arange(0, rdim, 2, device="cuda", dtype=torch_mod.float32) / rdim))
            freqs = torch_mod.outer(pos, inv_freq)
            cos = freqs.cos().to(dtype)
            sin = freqs.sin().to(dtype)

            def _clr_r(xx=x):
                xx.grad = None

            _clr_r()
            yr = apply_rope_ref(x, cos, sin)
            yr.backward(dy)
            dx_r = x.grad.detach().clone()
            _clr_r()
            yt = apply_rope_triton(x, cos, sin)
            yt.backward(dy)
            dx_t = x.grad.detach().clone()
            results["parity"].append(check_parity(torch_mod, yr, yt, label=f"rope.{rname}.fwd"))
            results["parity"].append(check_parity(torch_mod, dx_r, dx_t, label=f"rope.{rname}.dx"))
            del yr, yt, dx_r, dx_t

            bytes_fwd = 2 * B * T * H * rdim * elem_sz
            bytes_fb = 4 * B * T * H * rdim * elem_sz
            with torch_mod.no_grad():
                results["benchmarks"].append(bench(f"rope.{rname}.triton_fwd", lambda xx=x, c=cos, s=sin: apply_rope_triton(xx, c, s), est_bytes=bytes_fwd))
                results["benchmarks"].append(bench(f"rope.{rname}.ref_fwd", lambda xx=x, c=cos, s=sin: apply_rope_ref(xx, c, s), est_bytes=bytes_fwd))
            results["benchmarks"].append(bench(f"rope.{rname}.triton_fwd_bwd", lambda xx=x, c=cos, s=sin, d=dy: apply_rope_triton(xx, c, s).backward(d), est_bytes=bytes_fb, setup_each=_clr_r))
            results["benchmarks"].append(bench(f"rope.{rname}.ref_fwd_bwd", lambda xx=x, c=cos, s=sin, d=dy: apply_rope_ref(xx, c, s).backward(d), est_bytes=bytes_fb, setup_each=_clr_r))
            del x, dy, pos, inv_freq, freqs, cos, sin
        _cleanup_cuda(torch_mod)
    except Exception as exc:
        results["errors"].append(f"rope: {exc!r}")

    # (c) KDA kernel & module benchmark (if fla.ops.kda is available)
    try:
        from speed.kda import (
            USE_FLA_KDA,
            KimiDeltaAttention,
            install_kda_optimizations,
        )

        if USE_FLA_KDA:
            cfg_k = SimpleNamespace(
                n_embd=D,
                n_head=H,
                n_layer=32,
                kimi_linear_enabled=True,
                kda_to_mla_ratio=3,
                kda_mixer="kda",
                kda_head_dim=K,
                kda_short_conv_kernel_size=4,
                kda_chunk_size=64,
                kda_use_fla=True,
                kda_conv_backend="fla",
                kda_use_causal_conv1d=False,
                kda_fused_conv_l2norm_d128=False,
                kda_require_fused_conv_l2norm_d128=False,
                kda_fuse_gate_beta=True,
                kda_safe_gate=False,
                kda_gate_lower_bound=-5.0,
                kda_fuse_norm_gate=True,
                kda_require_fla=False,
                kda_require_gate_beta_fusion=False,
                kda_require_disable_recompute=False,
                kda_disable_internal_recompute=False,
                kda_precision="fp32" if dtype == torch_mod.float16 else "bf16",
                kda_qkv_precision="fp32" if dtype == torch_mod.float16 else "bf16",
                kda_o_precision="fp32" if dtype == torch_mod.float16 else "bf16",
                kda_gate_proj_precision="fp32" if dtype == torch_mod.float16 else "bf16",
                kda_compute_dtype="fp32" if dtype == torch_mod.float16 else "bf16",
                kda_gate_dtype="fp32",
                kda_state_dtype="fp32",
                kda_norm_dtype="fp32",
                fp8_enabled=False,
                sm120_fp4_enabled=False,
            )
            kda_mod = KimiDeltaAttention(cfg_k, layer_idx=0).to(device="cuda", dtype=dtype)
            install_kda_optimizations(kda_mod, cfg_k, apply_precision=False)
            if hasattr(kda_mod, "A_log"):
                kda_mod.A_log.data = kda_mod.A_log.data.float()
            if hasattr(kda_mod, "dt_bias"):
                kda_mod.dt_bias.data = kda_mod.dt_bias.data.float()
            xk = torch_mod.randn((B, T, D), device="cuda", dtype=dtype, requires_grad=True)
            dyk = torch_mod.randn_like(xk)
            kd = H * K
            kda_fwd_flops = 2.0 * B * T * (D * (3 * kd + 2 * K + H) + 2 * K * kd + kd * D) + 8.0 * B * T * H * K * K

            def _clr_k():
                xk.grad = None
                kda_mod.zero_grad(set_to_none=True)

            with torch_mod.no_grad():
                results["benchmarks"].append(bench("kda.KimiDeltaAttention.fwd", lambda: kda_mod(xk), est_flops=kda_fwd_flops))
            results["benchmarks"].append(bench("kda.KimiDeltaAttention.fwd_bwd", lambda: kda_mod(xk).backward(dyk), est_flops=3.0 * kda_fwd_flops, setup_each=_clr_k))
            del kda_mod, xk, dyk
            _cleanup_cuda(torch_mod)
        else:
            results["kda_note"] = "USE_FLA_KDA=False (fla.ops.kda unavailable); skipped KDA module bench."
    except Exception as exc:
        results["errors"].append(f"kda.module: {exc!r}")

    return results


def run_landmark_suite(
    torch_mod,
    bench,
    *,
    B: int,
    T: int,
    NP: int,
    D_model: int,
    H: int,
    mla_kv_rank: int,
    mla_nope_dim: int,
    mla_rope_dim: int,
    mla_v_dim: int,
    block_size: int,
    block_top_m: int,
    top_k: int,
    route_tile: int,
    dtype,
) -> dict[str, Any]:
    import torch.nn.functional as F

    elem_sz = torch_mod.empty((), dtype=dtype).element_size()
    D_qk = mla_nope_dim + mla_rope_dim
    eff_top_m = min(block_top_m, max(1, NP // block_size))
    eff_top_m = 1 << max(0, eff_top_m.bit_length() - 1)
    hisa_k_ab = min(max(top_k, 1024) if top_k == 0 else top_k, eff_top_m * (block_size - 1))
    attended_tokens = min(eff_top_m * block_size, NP) if top_k == 0 else min(top_k, NP)

    results: dict[str, Any] = {
        "status": "ok",
        "geometry": {
            "B": B, "T": T, "NP": NP, "H": H,
            "mla_kv_rank": mla_kv_rank,
            "mla_qk_dim": mla_nope_dim + mla_rope_dim,
            "mla_v_dim": mla_v_dim,
            "block_size": block_size, "block_top_m": block_top_m,
            "top_k": top_k, "route_tile": route_tile,
        },
        "benchmarks": [],
        "parity": [],
        "ab_comparisons": {},
        "prefix_waste_ratio_pct": round(100.0 * (1.0 - attended_tokens / max(1, NP)), 2),
        "unified_comparison": {},
        "errors": [],
    }

    # (a) Prefix expansion GEMMs (full NP vs K-only vs selected topK theoretical floor)
    pk = pv = prefix_c = prefix_r = kv_b_w = None
    try:
        from speed.landmark.mla_prefix import expand_mla_k_only, expand_mla_prefix

        prefix_c = torch_mod.randn((B, NP, mla_kv_rank), device="cuda", dtype=dtype)
        prefix_r = torch_mod.randn((B, NP, 1, mla_rope_dim), device="cuda", dtype=dtype)
        kv_b_w = torch_mod.randn((H * (mla_nope_dim + mla_v_dim), mla_kv_rank), device="cuda", dtype=dtype)
        sel_idx = torch_mod.randint(0, NP, (min(hisa_k_ab, NP),), device="cuda", dtype=torch_mod.int64)

        flops_full = 2.0 * B * NP * mla_kv_rank * H * (mla_nope_dim + mla_v_dim)
        flops_konly = 2.0 * B * NP * mla_kv_rank * H * mla_nope_dim
        k_sel_len = int(sel_idx.numel())
        flops_sel = 2.0 * B * k_sel_len * mla_kv_rank * H * (mla_nope_dim + mla_v_dim)

        bytes_full = (prefix_c.numel() + prefix_r.numel() + kv_b_w.numel() + 2 * B * H * NP * D_qk) * elem_sz
        bytes_k_only = (prefix_c.numel() + prefix_r.numel() + H * mla_nope_dim * mla_kv_rank + B * H * NP * D_qk) * elem_sz
        bytes_sel = (B * k_sel_len * (mla_kv_rank + mla_rope_dim) + kv_b_w.numel() + 2 * B * H * k_sel_len * D_qk) * elem_sz

        with torch_mod.no_grad():
            results["benchmarks"].append(bench("landmark.expand_mla_prefix.fused_TC_full_NP", lambda: expand_mla_prefix(prefix_c, prefix_r, kv_b_w, n_head=H, qk_nope_head_dim=mla_nope_dim, v_head_dim=mla_v_dim), est_bytes=bytes_full, est_flops=flops_full))
            results["benchmarks"].append(bench("landmark.expand_mla_k_only.fused_TC_full_NP", lambda: expand_mla_k_only(prefix_c, prefix_r, kv_b_w, n_head=H, qk_nope_head_dim=mla_nope_dim, v_head_dim=mla_v_dim), est_bytes=bytes_k_only, est_flops=flops_konly))
            results["benchmarks"].append(bench("landmark.expand_mla_prefix.selected_topK_floor", lambda: expand_mla_prefix(prefix_c.index_select(1, sel_idx), prefix_r.index_select(1, sel_idx), kv_b_w, n_head=H, qk_nope_head_dim=mla_nope_dim, v_head_dim=mla_v_dim), est_bytes=bytes_sel, est_flops=flops_sel))
            pk, pv = expand_mla_prefix(prefix_c, prefix_r, kv_b_w, n_head=H, qk_nope_head_dim=mla_nope_dim, v_head_dim=mla_v_dim)
        del sel_idx
        _cleanup_cuda(torch_mod)
    except Exception as exc:
        results["errors"].append(f"landmark.expand_mla_prefix: {exc!r}")

    # Shared Q/K/V for remote & local attention suites
    q = torch_mod.randn((B, H, T, D_qk), device="cuda", dtype=dtype, requires_grad=True)
    k = torch_mod.randn((B, H, T, D_qk), device="cuda", dtype=dtype, requires_grad=True)
    v = torch_mod.randn((B, H, T, mla_v_dim), device="cuda", dtype=dtype, requires_grad=True)
    if pk is None:
        pk = torch_mod.randn((B, H, NP, D_qk), device="cuda", dtype=dtype)
        pv = torch_mod.randn((B, H, NP, mla_v_dim), device="cuda", dtype=dtype)
    scale = D_qk ** -0.5

    # (b) PRODUCTION A/B: Block-Only _SparseRemoteLogicalLandmarkAttention (top_k=0)
    #     route_tile=16 vs route_tile=64 (verifies 4x gather amplification fix!)
    #     AND Block-Only vs Two-Stage HISA (top_k=1024)
    routes_hisa = selected_hisa = None
    try:
        from speed.landmark.hisa_training import build_hisa_routes, hisa_remote_attention
        from speed.mla.sparse_landmark import (
            _SparseRemoteLogicalLandmarkAttention,
            _build_causal_tile_remote_routes_cuda,
        )

        do_ab = torch_mod.randn((B, H, T, mla_v_dim), device="cuda", dtype=dtype)

        def _clr_qkv():
            q.grad = None
            k.grad = None
            v.grad = None

        # Analytic FLOPs for local + remote sparse attention (fwd+bwd ~ 3x fwd)
        flops_loc_rem_fb = 3.0 * (2.0 * B * H * T * T * D_qk + 4.0 * B * H * T * (eff_top_m * block_size) * D_qk)

        if prefix_c is not None and prefix_r is not None and kv_b_w is not None:
            rt_timings: dict[int, dict[str, Any]] = {}
            for rt in (16, 64):
                if T % rt != 0:
                    continue
                route_ids = _build_causal_tile_remote_routes_cuda(
                    q.detach(), prefix_c, prefix_r, kv_b_w,
                    n_head=H, qk_nope_head_dim=mla_nope_dim, v_head_dim=mla_v_dim,
                    block_size=block_size, top_m=eff_top_m, route_tile=rt, query_chunk=2048,
                )

                def _run_block_only_route(r=rt):
                    return _build_causal_tile_remote_routes_cuda(
                        q.detach(), prefix_c, prefix_r, kv_b_w,
                        n_head=H, qk_nope_head_dim=mla_nope_dim, v_head_dim=mla_v_dim,
                        block_size=block_size, top_m=eff_top_m, route_tile=r, query_chunk=2048,
                    )

                def _run_block_only_fb(r_ids=route_ids, r=rt):
                    out = _SparseRemoteLogicalLandmarkAttention.apply(
                        q, k, v, prefix_c, prefix_r, kv_b_w, r_ids,
                        H, mla_nope_dim, mla_v_dim, block_size, r, scale, False,
                    )
                    out.backward(do_ab)

                b_route = bench(f"landmark.block_only.route_cuda.tile{rt}", _run_block_only_route)
                b_fb = bench(f"landmark.block_only.sparse_remote_attn.tile{rt}_fb", _run_block_only_fb, est_flops=flops_loc_rem_fb, setup_each=_clr_qkv)
                results["benchmarks"].extend([b_route, b_fb])
                rt_timings[rt] = {"route": b_route, "attn_fb": b_fb}
                del route_ids

            if 16 in rt_timings and 64 in rt_timings:
                results["ab_comparisons"]["route_tile_64_vs_16_attn_speedup_x"] = round(
                    rt_timings[16]["attn_fb"]["median_ms"] / max(1e-6, rt_timings[64]["attn_fb"]["median_ms"]), 3
                )
                results["ab_comparisons"]["route_tile_64_vs_16_router_speedup_x"] = round(
                    rt_timings[16]["route"]["median_ms"] / max(1e-6, rt_timings[64]["route"]["median_ms"]), 3
                )

        # HISA two-stage route + remote attention (for A/B against block-only!)
        routes_hisa, selected_hisa = build_hisa_routes(
            q, pk,
            block_size=block_size, block_top_m=eff_top_m, token_top_k=hisa_k_ab,
            route_tile=route_tile, query_chunk=2048,
        )
        b_hisa_route = bench(
            f"landmark.hisa.build_routes_expanded_K.tile{route_tile}_k{hisa_k_ab}",
            lambda: build_hisa_routes(q, pk, block_size=block_size, block_top_m=eff_top_m, token_top_k=hisa_k_ab, route_tile=route_tile, query_chunk=2048),
            est_bytes=(pk.numel() + q[:, :, ::route_tile, :].numel()) * elem_sz,
        )
        results["benchmarks"].append(b_hisa_route)

        if prefix_c is not None and prefix_r is not None and kv_b_w is not None:
            b_hisa_lat = bench(
                f"landmark.hisa.build_routes_latent_pool.tile{route_tile}_k{hisa_k_ab}",
                lambda: build_hisa_routes(
                    q, pk, block_size=block_size, block_top_m=eff_top_m, token_top_k=hisa_k_ab,
                    route_tile=route_tile, query_chunk=2048,
                    prefix_compressed_kv=prefix_c, prefix_k_rope=prefix_r, kv_b_weight=kv_b_w,
                    qk_nope_head_dim=mla_nope_dim, v_head_dim=mla_v_dim,
                ),
                est_bytes=(prefix_c.numel() + prefix_r.numel() + q[:, :, ::route_tile, :].numel()) * elem_sz,
            )
            results["benchmarks"].append(b_hisa_lat)

        b_hisa_fwd = bench(
            f"landmark.hisa_remote_attention.tile{route_tile}_k{hisa_k_ab}_fwd",
            lambda: hisa_remote_attention(q, k, v, pk, pv, routes_hisa, selected_hisa, route_tile=route_tile, block_size=block_size, scale=scale),
            est_flops=flops_loc_rem_fb / 3.0,
        )
        b_hisa_fb = bench(
            f"landmark.hisa_remote_attention.tile{route_tile}_k{hisa_k_ab}_fb",
            lambda: hisa_remote_attention(q, k, v, pk, pv, routes_hisa, selected_hisa, route_tile=route_tile, block_size=block_size, scale=scale).backward(do_ab),
            est_flops=flops_loc_rem_fb,
            setup_each=_clr_qkv,
        )
        results["benchmarks"].extend([b_hisa_fwd, b_hisa_fb])

        # Record Block-Only vs HISA A/B ratio if both ran at matching route_tile
        if prefix_c is not None and route_tile in (16, 64) and "route_tile_64_vs_16_attn_speedup_x" in results["ab_comparisons"]:
            bo_ms = next((b["median_ms"] for b in results["benchmarks"] if b["name"] == f"landmark.block_only.sparse_remote_attn.tile{route_tile}_fb"), None)
            if bo_ms:
                results["ab_comparisons"]["block_only_vs_hisa_fb_speedup_x"] = round(b_hisa_fb["median_ms"] / max(1e-6, bo_ms), 3)

        del do_ab
        _cleanup_cuda(torch_mod)
    except Exception as exc:
        results["errors"].append(f"landmark.remote_ab: {exc!r}")

    # (c) De-fused vs legacy HISA candidate scoring + isolated remote kernels
    try:
        import triton
        from speed.landmark.hisa_training import _hisa_dq_kernel, _hisa_merge_fwd_kernel
        from speed.landmark.triton_hisa import (
            _candidate_block_score_tiled_kernel,
            _candidate_scores_topk_pack_kernel,
            _fused_candidate_topk_packed,
        )

        if routes_hisa is not None and selected_hisa is not None:
            bh = B * H
            nq_ab = min(T // route_tile, 256)
            qv_ab = q[:, :, ::route_tile, :].detach()[:, :, :nq_ab, :].contiguous().view(bh, nq_ab, D_qk)
            kv_ab = pk.detach().contiguous().view(bh, NP, D_qk)
            ids_ab = routes_hisa[:, :, :nq_ab, :].contiguous().view(bh, nq_ab, eff_top_m).to(torch_mod.int64)
            mask_ab = torch_mod.empty((bh, nq_ab, eff_top_m * block_size // 8), device="cuda", dtype=torch_mod.uint8)
            cs_ab = torch_mod.empty((bh, nq_ab, eff_top_m * block_size), device="cuda", dtype=torch_mod.float32)
            bpc = min(4, eff_top_m)

            def _cand_defused():
                _candidate_block_score_tiled_kernel[(bh * nq_ab, triton.cdiv(eff_top_m, bpc))](
                    qv_ab, kv_ab, ids_ab, cs_ab,
                    qv_ab.stride(0), qv_ab.stride(1), kv_ab.stride(0), kv_ab.stride(1),
                    ids_ab.stride(0), ids_ab.stride(1), cs_ab.stride(0), cs_ab.stride(1),
                    NQ=nq_ab, M=eff_top_m, BLK=block_size, D=D_qk,
                    BLOCKS_PER_CTA=bpc, SCALE=scale, num_warps=2,
                )
                _candidate_scores_topk_pack_kernel[(bh * nq_ab,)](
                    cs_ab, mask_ab,
                    cs_ab.stride(0), cs_ab.stride(1), mask_ab.stride(0), mask_ab.stride(1),
                    NQ=nq_ab, TOPK=hisa_k_ab, M=eff_top_m, BLK=block_size,
                    BISECT=25, num_warps=4,
                )

            def _cand_legacy():
                _fused_candidate_topk_packed[(bh * nq_ab,)](
                    qv_ab, kv_ab, ids_ab, mask_ab,
                    qv_ab.stride(0), qv_ab.stride(1), kv_ab.stride(0), kv_ab.stride(1),
                    ids_ab.stride(0), ids_ab.stride(1), mask_ab.stride(0), mask_ab.stride(1),
                    NQ=nq_ab, TOPK=hisa_k_ab, M=eff_top_m, BLK=block_size, D=D_qk,
                    SCALE=scale, BISECT=28, num_warps=4,
                )

            results["benchmarks"].append(bench("landmark.hisa.cand_score_topk.defused_2stage", _cand_defused))
            results["benchmarks"].append(bench("landmark.hisa.cand_score_topk.legacy_fused", _cand_legacy))

            # Isolated remote merge & dQ kernels
            out_tmp = torch_mod.zeros_like(q)
            l_tmp = torch_mod.ones((B * H, T), device="cuda", dtype=torch_mod.float32)
            m_tmp = torch_mod.zeros((B * H, T), device="cuda", dtype=torch_mod.float32)
            delta_tmp = torch_mod.zeros((B * H, T), device="cuda", dtype=torch_mod.float32)
            dq_tmp = torch_mod.zeros_like(q)
            do_tmp = torch_mod.randn_like(q)
            topm = int(routes_hisa.size(-1))
            grid_rem = (T // route_tile, B * H)
            nw = 4
            rem_flops = 4.0 * B * H * T * (topm * block_size) * D_qk

            results["benchmarks"].append(bench(
                "landmark.hisa._hisa_merge_fwd_kernel_only",
                lambda: _hisa_merge_fwd_kernel[grid_rem](
                    q, pk, pv, routes_hisa, selected_hisa, out_tmp, l_tmp, m_tmp,
                    NQ=T, NP=NP, D=D_qk, BLK=block_size, ROUTE_TILE=route_tile, TOPM=topm, SCALE=scale,
                    num_warps=nw, num_stages=3 if route_tile == 16 else 1,
                ),
                est_flops=rem_flops,
            ))
            results["benchmarks"].append(bench(
                "landmark.hisa._hisa_dq_kernel_only",
                lambda: _hisa_dq_kernel[grid_rem](
                    q, pk, pv, routes_hisa, selected_hisa, delta_tmp, do_tmp, l_tmp, m_tmp, dq_tmp,
                    NQ=T, NP=NP, D=D_qk, BLK=block_size, ROUTE_TILE=route_tile, TOPM=topm, SCALE=scale,
                    num_warps=nw, num_stages=2 if route_tile == 16 else 1,
                ),
                est_flops=2.0 * rem_flops,
            ))
            del qv_ab, kv_ab, ids_ab, mask_ab, cs_ab, out_tmp, l_tmp, m_tmp, delta_tmp, dq_tmp, do_tmp
        _cleanup_cuda(torch_mod)
    except Exception as exc:
        results["errors"].append(f"landmark.hisa_kernels: {exc!r}")

    # Free compressed prefix tensors now that block-only & router are done
    del prefix_c, prefix_r, kv_b_w
    prefix_c = prefix_r = kv_b_w = None

    # (d) Exact local forward + split_backward (delta / dQ / dKdV)
    try:
        from speed.landmark import triton_exact as exact
        from speed.landmark.triton_exact import triton_landmark_attention
        from speed.landmark.triton_split import (
            _delta_kernel,
            _dkdv_kernel,
            _dq_kernel,
            _split_launch_configs,
            split_backward,
            split_launch_plan,
        )

        do = torch_mod.randn_like(q)
        out_loc = torch_mod.empty_like(q)
        l_loc = torch_mod.empty((B * H, T), device="cuda", dtype=torch_mod.float32)
        m_loc = torch_mod.empty_like(l_loc)
        loc_fwd_flops = 2.0 * B * H * T * T * D_qk

        def _clr2():
            q.grad = None
            k.grad = None
            v.grad = None

        def _exact_fwd():
            exact._fwd_kernel[(T // block_size, B * H, 1)](
                q, k, v, float(scale), out_loc,
                *q.stride(), *k.stride(), *v.stride(), *out_loc.stride(),
                l_loc, m_loc, B, H, T, T,
                BLOCK=block_size, BLOCK_DMODEL=D_qk, N_PREFIX_Q=0,
                num_warps=4, num_stages=2,
            )

        results["benchmarks"].append(bench("landmark.split_local.fwd_only", _exact_fwd, est_flops=loc_fwd_flops))
        _exact_fwd()
        results["benchmarks"].append(bench("landmark.split_local.split_backward_total", lambda: split_backward(q, k, v, out_loc, do, l_loc, m_loc, block_size=block_size, scale=scale, return_delta=True), est_flops=2.5 * loc_fwd_flops))

        plan = split_launch_plan(B, H, T, T, block_size, D_qk)
        dq_cfg, dkdv_cfg = _split_launch_configs(q, k, v, out_loc, do, block_size)
        dq_b = torch_mod.empty_like(q)
        dk_b = torch_mod.empty_like(k)
        dv_b = torch_mod.empty_like(v)
        delta_b = torch_mod.empty_like(l_loc)
        meta = dict(NQ=T, NK=T, D=D_qk, PREFIX=0, BLK=block_size, SCALE=scale)

        results["benchmarks"].append(bench("landmark.split_local.bwd_delta_only", lambda: _delta_kernel[plan["dq_grid"]](out_loc, do, delta_b, T, D_qk, 32, num_warps=4, num_stages=1), est_bytes=2 * B * H * T * D_qk * elem_sz))
        results["benchmarks"].append(bench("landmark.split_local.bwd_dq_only", lambda: _dq_kernel[(T // dq_cfg[0], B * H)](q, k, v, do, l_loc, m_loc, delta_b, dq_b, QT=dq_cfg[0], num_warps=dq_cfg[1], num_stages=dq_cfg[2], **meta), est_flops=1.0 * loc_fwd_flops))
        results["benchmarks"].append(bench("landmark.split_local.bwd_dkdv_only", lambda: _dkdv_kernel[plan["dkdv_grid"]](q, k, v, do, l_loc, m_loc, delta_b, dk_b, dv_b, QT=dkdv_cfg[0], HAS_PREFIX=False, num_warps=dkdv_cfg[1], num_stages=dkdv_cfg[2], **meta), est_flops=1.5 * loc_fwd_flops))
        results["benchmarks"].append(bench("landmark.triton_landmark_attention.fwd_bwd", lambda: triton_landmark_attention(q, k, v, block_size=block_size, scale=scale, backward_impl="split").backward(do), est_flops=3.5 * loc_fwd_flops, setup_each=_clr2))
        del do, out_loc, l_loc, m_loc, dq_b, dk_b, dv_b, delta_b
        _cleanup_cuda(torch_mod)
    except Exception as exc:
        results["errors"].append(f"landmark.split_local: {exc!r}")

    # (e) LANDMARK_MLA_UNIFIED=0 vs 1 (+ parity)
    try:
        from speed.landmark.mla_unified.operator import mla as unified_mla
        from speed.landmark.triton_exact import triton_landmark_attention

        if dtype != torch_mod.bfloat16:
            results["unified_comparison"] = {"status": "skipped", "reason": f"mla_unified requires BF16 (active dtype={dtype})."}
        else:
            r = mla_kv_rank
            x_u = torch_mod.randn((B, T, D_model), device="cuda", dtype=dtype, requires_grad=True)
            wa = torch_mod.randn((2 * r + mla_rope_dim + H, D_model), device="cuda", dtype=dtype, requires_grad=True)
            wq = torch_mod.randn((H * D_qk, r), device="cuda", dtype=dtype, requires_grad=True)
            wkv = torch_mod.randn((H * (mla_nope_dim + mla_v_dim), r), device="cuda", dtype=dtype, requires_grad=True)
            wo = torch_mod.randn((D_model, H * mla_v_dim), device="cuda", dtype=dtype, requires_grad=True)
            nq = torch_mod.ones((r,), device="cuda", dtype=dtype, requires_grad=True)
            nkv = torch_mod.ones((r,), device="cuda", dtype=dtype, requires_grad=True)
            dy_u = torch_mod.randn((B, T, D_model), device="cuda", dtype=dtype)

            def _clear_u():
                for t in (x_u, wa, wq, wkv, wo, nq, nkv):
                    t.grad = None

            def _rms(t, w, eps=1e-5):
                tf = t.float()
                return (tf * torch_mod.rsqrt(tf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(t.dtype) * w

            def _eager_mla_fwd():
                a = F.linear(x_u, wa)
                qc, kvc, kr, gs = a.split([r, r, mla_rope_dim, H], dim=-1)
                qn = _rms(qc, nq)
                kn = _rms(kvc, nkv)
                qq = F.linear(qn, wq).view(B, T, H, D_qk).transpose(1, 2).contiguous()
                kvp = F.linear(kn, wkv).view(B, T, H, mla_nope_dim + mla_v_dim)
                knope, vv = kvp.split([mla_nope_dim, mla_v_dim], dim=-1)
                kk = torch_mod.cat([knope, kr.unsqueeze(2).expand(B, T, H, mla_rope_dim)], dim=-1).transpose(1, 2).contiguous()
                vv = vv.transpose(1, 2).contiguous()
                o = triton_landmark_attention(qq, kk, vv, block_size=block_size, scale=D_qk ** -0.5, backward_impl="split")
                o = o.transpose(1, 2) * torch_mod.sigmoid(gs).unsqueeze(-1)
                return F.linear(o.reshape(B, T, H * mla_v_dim), wo)

            r_eager = bench("landmark.mla_unified_0_local.fwd_bwd", lambda: _eager_mla_fwd().backward(dy_u), setup_each=_clear_u)
            results["benchmarks"].append(r_eager)
            u_comp: dict[str, Any] = {"local_unified_0": r_eager}
            try:
                # Parity check local unified vs eager
                _clear_u()
                y_ref = _eager_mla_fwd()
                y_ref.backward(dy_u)
                dx_ref = x_u.grad.detach().clone()
                _clear_u()
                y_uni = unified_mla(x_u, wa, wq, wkv, wo, nq, nkv, heads=H, remote=None, eps=1e-5, splits=1)
                y_uni.backward(dy_u)
                dx_uni = x_u.grad.detach().clone()
                results["parity"].append(check_parity(torch_mod, y_ref, y_uni, label="landmark.mla_unified.local.fwd"))
                results["parity"].append(check_parity(torch_mod, dx_ref, dx_uni, label="landmark.mla_unified.local.dx"))
                del y_ref, y_uni, dx_ref, dx_uni

                r_uni = bench("landmark.mla_unified_1_local.fwd_bwd", lambda: unified_mla(x_u, wa, wq, wkv, wo, nq, nkv, heads=H, remote=None, eps=1e-5, splits=1).backward(dy_u), setup_each=_clear_u)
                results["benchmarks"].append(r_uni)
                u_comp["local_unified_1"] = r_uni
                u_comp["local_speedup_x"] = round(r_eager["median_ms"] / max(1e-6, r_uni["median_ms"]), 3)
            except Exception as exc:
                u_comp["local_unified_1_error"] = repr(exc)

            if pk is not None and routes_hisa is not None and selected_hisa is not None:
                try:
                    r_uni_rem = bench(
                        "landmark.mla_unified_1_remote.fwd_bwd",
                        lambda: unified_mla(x_u, wa, wq, wkv, wo, nq, nkv, heads=H, remote=(pk, pv, routes_hisa, selected_hisa, route_tile), eps=1e-5, splits=1).backward(dy_u),
                        setup_each=_clear_u,
                    )
                    results["benchmarks"].append(r_uni_rem)
                    u_comp["remote_unified_1"] = r_uni_rem
                except Exception as exc:
                    u_comp["remote_unified_1_error"] = repr(exc)

            results["unified_comparison"] = u_comp
            del x_u, wa, wq, wkv, wo, nq, nkv, dy_u
            _cleanup_cuda(torch_mod)
    except Exception as exc:
        results["errors"].append(f"landmark.mla_unified: {exc!r}")

    del q, k, v, pk, pv, routes_hisa, selected_hisa
    _cleanup_cuda(torch_mod)
    return results


def run_loss_mtp_suite(
    torch_mod,
    bench,
    env_diag: dict[str, Any],
    *,
    B: int,
    T: int,
    D: int,
    vocab_size: int,
    dtype,
) -> dict[str, Any]:
    """Benchmark 65536-vocab CutCE vs Liger vs Chunked CE, and Fused Main+MTP CutCE vs Separate."""
    import torch.nn as nn

    results: dict[str, Any] = {"status": "ok", "benchmarks": [], "parity": [], "speedups": {}, "errors": []}
    elem_sz = torch_mod.empty((), dtype=dtype).element_size()
    use_cutce = bool(env_diag.get("backends", {}).get("cut_cross_entropy", {}).get("available"))
    use_liger = bool(env_diag.get("backends", {}).get("liger_kernel", {}).get("available"))

    try:
        from speed.loss.linear_ce import (
            compute_lm_loss_eager,
            compute_main_mtp_cutce_eager,
            reset_loss_backend_state,
            safe_chunked_linear_cross_entropy,
        )

        # Build lightweight mock model exposing .lm_head & .config
        lm_head = nn.Linear(D, vocab_size, bias=False, device="cuda", dtype=dtype)
        mock_model = SimpleNamespace(
            lm_head=lm_head,
            config=SimpleNamespace(lm_head_chunk_size=512, loss_sanity_max=50.0),
        )
        # Keep token count bounded on small VRAM when benchmarking chunked fallback
        N = B * T
        h_main = torch_mod.randn((B, T, D), device="cuda", dtype=dtype, requires_grad=True)
        y_main = torch_mod.randint(0, vocab_size, (B, T), device="cuda", dtype=torch_mod.long)
        h_mtp = torch_mod.randn((B, max(1, T - 1), D), device="cuda", dtype=dtype, requires_grad=True)
        y_mtp = torch_mod.randint(0, vocab_size, (B, max(1, T - 1)), device="cuda", dtype=torch_mod.long)

        flops_ce_fb = 6.0 * N * D * vocab_size
        bytes_ce_fb = (2 * N * D + 2 * D * vocab_size) * elem_sz

        def _clr():
            h_main.grad = None
            h_mtp.grad = None
            lm_head.zero_grad(set_to_none=True)

        # Reference chunked CE
        _clr()
        ref_loss = safe_chunked_linear_cross_entropy(lm_head, h_main, y_main, chunk_size=512, ignore_index=-1)
        ref_loss.backward()
        ref_dh = h_main.grad.detach().clone()
        ref_dw = lm_head.weight.grad.detach().clone()
        ref_val = ref_loss.detach().clone()

        r_chunk = bench("loss.chunked_ce.V65536_fb", lambda: safe_chunked_linear_cross_entropy(lm_head, h_main, y_main, chunk_size=512, ignore_index=-1).backward(), est_flops=flops_ce_fb, est_bytes=bytes_ce_fb, setup_each=_clr)
        results["benchmarks"].append(r_chunk)

        # Zero-atomic in-place Fused Chunked Linear CE (cuBLAS + Triton)
        reset_loss_backend_state()
        _clr()
        fc_loss = compute_lm_loss_eager(mock_model, h_main, y_main, loss_backend="fused_chunked", ignore_index=-1)
        fc_loss.backward()
        results["parity"].append(check_parity(torch_mod, ref_val, fc_loss.detach(), label="loss.fused_chunked_vs_chunked.loss", max_rel_l2=0.01))
        results["parity"].append(check_parity(torch_mod, ref_dh, h_main.grad, label="loss.fused_chunked_vs_chunked.dh"))
        results["parity"].append(check_parity(torch_mod, ref_dw, lm_head.weight.grad, label="loss.fused_chunked_vs_chunked.dw"))

        r_fc = bench("loss.fused_chunked_ce.V65536_fb", lambda: compute_lm_loss_eager(mock_model, h_main, y_main, loss_backend="fused_chunked", ignore_index=-1).backward(), est_flops=flops_ce_fb, est_bytes=bytes_ce_fb, setup_each=_clr)
        results["benchmarks"].append(r_fc)
        results["speedups"]["fused_chunked_vs_chunked_x"] = round(r_chunk["median_ms"] / max(1e-6, r_fc["median_ms"]), 3)

        def _fc_main_mtp():
            l1, l2 = compute_main_mtp_cutce_eager(mock_model, h_main, y_main, h_mtp, y_mtp, loss_backend="fused_chunked", ignore_index=-1)
            (l1 + 0.1 * l2).backward()

        r_fc_mtp = bench("loss.main_plus_mtp.fused_chunked_fb", _fc_main_mtp, est_flops=2.0 * flops_ce_fb, setup_each=_clr)
        results["benchmarks"].append(r_fc_mtp)

        cc_major = torch_mod.cuda.get_device_capability()[0] if torch_mod.cuda.is_available() else 0
        if use_cutce and cc_major < 8:
            results["notes"] = results.get("notes", []) + [
                f"CutCE skipped on CC {torch_mod.cuda.get_device_capability()} (< 8.0 Ampere): "
                "CutCE requires Ampere+ and its atomic_cas spin-lock deadlocks Turing sm_75."
            ]
        elif use_cutce:
            reset_loss_backend_state()
            _clr()
            cut_loss = compute_lm_loss_eager(mock_model, h_main, y_main, loss_backend="cut", ignore_index=-1)
            cut_loss.backward()
            results["parity"].append(check_parity(torch_mod, ref_val, cut_loss.detach(), label="loss.cutce_vs_chunked.loss", max_rel_l2=0.02))
            results["parity"].append(check_parity(torch_mod, ref_dh, h_main.grad, label="loss.cutce_vs_chunked.dh"))
            results["parity"].append(check_parity(torch_mod, ref_dw, lm_head.weight.grad, label="loss.cutce_vs_chunked.dw"))

            r_cut = bench("loss.cutce.V65536_fb", lambda: compute_lm_loss_eager(mock_model, h_main, y_main, loss_backend="cut", ignore_index=-1).backward(), est_flops=flops_ce_fb, est_bytes=bytes_ce_fb, setup_each=_clr)
            results["benchmarks"].append(r_cut)
            results["speedups"]["cutce_vs_chunked_x"] = round(r_chunk["median_ms"] / max(1e-6, r_cut["median_ms"]), 3)
            results["speedups"]["fused_chunked_vs_cutce_x"] = round(r_cut["median_ms"] / max(1e-6, r_fc["median_ms"]), 3)

            # Main + MTP fused CutCE vs 2x separate CutCE
            def _sep_main_mtp():
                l1 = compute_lm_loss_eager(mock_model, h_main, y_main, loss_backend="cut", ignore_index=-1)
                l2 = compute_lm_loss_eager(mock_model, h_mtp, y_mtp, loss_backend="cut", ignore_index=-1)
                (l1 + 0.1 * l2).backward()

            def _fused_main_mtp():
                l1, l2 = compute_main_mtp_cutce_eager(mock_model, h_main, y_main, h_mtp, y_mtp, loss_backend="cut", ignore_index=-1)
                (l1 + 0.1 * l2).backward()

            _clr()
            _sep_main_mtp()
            dh_sep = (h_main.grad.detach().clone(), h_mtp.grad.detach().clone())
            _clr()
            _fused_main_mtp()
            dh_fus = (h_main.grad.detach().clone(), h_mtp.grad.detach().clone())
            results["parity"].append(check_parity(torch_mod, dh_sep, dh_fus, label="loss.main_mtp_fused_vs_sep.dh"))
            del dh_sep, dh_fus

            r_sep = bench("loss.main_plus_mtp.cutce_separate_fb", _sep_main_mtp, est_flops=2.0 * flops_ce_fb, setup_each=_clr)
            r_fus = bench("loss.main_plus_mtp.cutce_fused_fb", _fused_main_mtp, est_flops=2.0 * flops_ce_fb, setup_each=_clr)
            results["benchmarks"].extend([r_sep, r_fus])
            results["speedups"]["fused_main_mtp_vs_sep_x"] = round(r_sep["median_ms"] / max(1e-6, r_fus["median_ms"]), 3)

        if use_liger:
            try:
                from speed.loss.backends import build_liger_flce_loss

                reset_loss_backend_state()
                liger_fn = build_liger_flce_loss(ignore_index=-1)
                r_lig = bench("loss.liger_flce.V65536_fb", lambda: compute_lm_loss_eager(mock_model, h_main, y_main, loss_backend="liger", liger_flce_loss=liger_fn, ignore_index=-1).backward(), est_flops=flops_ce_fb, est_bytes=bytes_ce_fb, setup_each=_clr)
                results["benchmarks"].append(r_lig)
                results["speedups"]["liger_vs_chunked_x"] = round(r_chunk["median_ms"] / max(1e-6, r_lig["median_ms"]), 3)
            except Exception as exc:
                results["errors"].append(f"loss.liger: {exc!r}")

        del lm_head, mock_model, h_main, y_main, h_mtp, y_mtp, ref_loss, ref_dh, ref_dw, ref_val
        _cleanup_cuda(torch_mod)
    except Exception as exc:
        results["errors"].append(f"loss_mtp: {exc!r}")

    return results


def run_optimizer_suite(
    torch_mod,
    bench,
    gpu: GpuSpec,
    *,
    D: int,
    dtype,
) -> dict[str, Any]:
    """Benchmark Muon single vs batched NS5 (group=1 vs 4) + pinned PCIe overlap pipeline."""
    from speed.optim.muon_offload import R22_MUON_GROUP_MAX_MIN_DIM, muon_group_size_for_shape

    results: dict[str, Any] = {
        "status": "ok",
        "muon_ns_dtype": os.environ.get("MUON_NS_DTYPE", "unset"),
        "muon_compile": os.environ.get("MUON_COMPILE", "0"),
        "group_max_min_dim": int(R22_MUON_GROUP_MAX_MIN_DIM),
        "benchmarks": [],
        "parity": [],
        "speedups": {},
        "policy_groups": {},
        "errors": [],
    }

    try:
        from speed.optim.newton_schulz import (
            batched_zeropower_via_newtonschulz5,
            zeropower_via_newtonschulz5,
        )

        # Real production matrix shapes across MLA, GDN-2, and MLP
        shapes = [
            ("skinny_256x1280_mla_kv_a", (256, D), 4),
            ("skinny_548x1280_mla_qkv_a", (548, D), 4),
            ("square_1280x1280_o_proj", (D, D), 4),
            ("wide_5120x1280_mlp_fc", (4 * D, D), 4),
        ]
        for sname, (M, N), G in shapes:
            mats = [torch_mod.randn((M, N), device="cuda", dtype=dtype) for _ in range(G)]
            batched = torch_mod.stack(mats, dim=0).contiguous()
            # Quintic NS5 FLOPs per matrix (with m = min(M,N), n = max(M,N)):
            # 5 steps * (X@X^T: 2*m^2*n + A@A: 2*m^3 + B@X: 2*m^2*n)
            m_s, n_s = min(M, N), max(M, N)
            flops_group = float(G) * 5.0 * (4.0 * m_s * m_s * n_s + 2.0 * (m_s ** 3))
            bytes_group = G * 2 * M * N * torch_mod.empty((), dtype=dtype).element_size()

            with torch_mod.no_grad():
                ref_list = [zeropower_via_newtonschulz5(t, steps=5, out_dtype=dtype) for t in mats]
                tst_batch = batched_zeropower_via_newtonschulz5(batched, steps=5, out_dtype=dtype)
                results["parity"].append(check_parity(torch_mod, torch_mod.stack(ref_list, dim=0), tst_batch, label=f"muon.ns5.{sname}.g4_vs_g1", max_rel_l2=0.05))
                del ref_list, tst_batch

                r_g1 = bench(f"muon.ns5.{sname}.group1_x{G}", lambda ms=mats: [zeropower_via_newtonschulz5(t, steps=5, out_dtype=dtype) for t in ms], est_flops=flops_group, est_bytes=bytes_group)
                r_g4 = bench(f"muon.ns5.{sname}.group{G}_batched", lambda b=batched: batched_zeropower_via_newtonschulz5(b, steps=5, out_dtype=dtype), est_flops=flops_group, est_bytes=bytes_group)
                results["benchmarks"].extend([r_g1, r_g4])
                results["speedups"][f"ns5_{sname}_g4_vs_g1_x"] = round(r_g1["median_ms"] / max(1e-6, r_g4["median_ms"]), 3)
                results["policy_groups"][sname] = muon_group_size_for_shape((M, N), group_size=G)
            del mats, batched

        # Pinned-Host Muon offload overlap simulation: sequential vs 3-stream (H2D/NS5/D2H)
        # Uses dedicated h2d_stream + d2h_stream + 3 ring slots so H2D(i+1), NS5(i), and
        # D2H(i-1) genuinely overlap without serializing on a shared copy_stream.
        n_groups = 4
        G_off = 4
        M_off, N_off = 4 * D, D  # 5120x1280 MLP matrices (biggest PCIe mover)
        n_slots = 3
        elem_sz = torch_mod.empty((), dtype=dtype).element_size()
        host_bufs = [torch_mod.randn((G_off, M_off, N_off), dtype=dtype, pin_memory=True) for _ in range(n_groups)]
        dev_slots = [torch_mod.empty((G_off, M_off, N_off), device="cuda", dtype=dtype) for _ in range(n_slots)]
        h2d_stream = torch_mod.cuda.Stream()
        d2h_stream = torch_mod.cuda.Stream()
        comp_stream = torch_mod.cuda.current_stream()
        total_pcie_bytes = n_groups * 2 * G_off * M_off * N_off * elem_sz
        total_ns_flops = float(n_groups * G_off) * 5.0 * (4.0 * (D ** 2) * (4 * D) + 2.0 * (D ** 3))
        use_single_ns5 = muon_group_size_for_shape((M_off, N_off), group_size=G_off) == 1

        def _run_ns5_slot(slot_tensor):
            if use_single_ns5:
                for gi in range(G_off):
                    slot_tensor[gi].copy_(zeropower_via_newtonschulz5(slot_tensor[gi], steps=5, out_dtype=dtype))
            else:
                slot_tensor.copy_(batched_zeropower_via_newtonschulz5(slot_tensor, steps=5, out_dtype=dtype))

        def _offload_seq():
            with torch_mod.no_grad():
                for i in range(n_groups):
                    dev_slots[0].copy_(host_bufs[i], non_blocking=True)
                    _run_ns5_slot(dev_slots[0])
                    host_bufs[i].copy_(dev_slots[0], non_blocking=True)

        def _offload_pipelined():
            with torch_mod.no_grad():
                h2d_done = [torch_mod.cuda.Event() for _ in range(n_groups)]
                comp_done = [torch_mod.cuda.Event() for _ in range(n_groups)]
                d2h_done = [torch_mod.cuda.Event() for _ in range(n_groups)]
                with torch_mod.cuda.stream(h2d_stream):
                    dev_slots[0].copy_(host_bufs[0], non_blocking=True)
                    h2d_done[0].record(h2d_stream)
                for i in range(n_groups):
                    if i + 1 < n_groups:
                        nxt = i + 1
                        with torch_mod.cuda.stream(h2d_stream):
                            if nxt >= n_slots:
                                h2d_stream.wait_event(d2h_done[nxt - n_slots])
                            dev_slots[nxt % n_slots].copy_(host_bufs[nxt], non_blocking=True)
                            h2d_done[nxt].record(h2d_stream)
                    slot = dev_slots[i % n_slots]
                    comp_stream.wait_event(h2d_done[i])
                    _run_ns5_slot(slot)
                    comp_done[i].record(comp_stream)
                    with torch_mod.cuda.stream(d2h_stream):
                        d2h_stream.wait_event(comp_done[i])
                        host_bufs[i].copy_(slot, non_blocking=True)
                        d2h_done[i].record(d2h_stream)
                comp_stream.wait_stream(h2d_stream)
                comp_stream.wait_stream(d2h_stream)

        r_seq = bench("muon.pcie_offload.4x(4x5120x1280).sequential", _offload_seq, est_bytes=total_pcie_bytes, est_flops=total_ns_flops)
        r_pipe = bench("muon.pcie_offload.4x(4x5120x1280).dual_stream_overlap", _offload_pipelined, est_bytes=total_pcie_bytes, est_flops=total_ns_flops)
        results["benchmarks"].extend([r_seq, r_pipe])
        results["speedups"]["pcie_dual_stream_overlap_x"] = round(r_seq["median_ms"] / max(1e-6, r_pipe["median_ms"]), 3)
        del host_bufs, dev_slots
        _cleanup_cuda(torch_mod)
    except Exception as exc:
        results["errors"].append(f"optimizer_suite: {exc!r}")

    return results


def run_te_fp8_suite(
    torch_mod,
    bench,
    *,
    gpu: GpuSpec,
    B: int,
    T: int,
    D_model: int,
    dtype,
) -> dict[str, Any]:
    import torch.nn as nn

    results: dict[str, Any] = {"status": "ok", "recipe": None, "benchmarks": [], "parity": [], "speedups": {}, "errors": []}
    try:
        import transformer_engine.pytorch as te  # type: ignore
        from transformer_engine.common import recipe as te_recipe  # type: ignore
    except Exception as exc:
        results["status"] = "skipped"
        results["reason"] = f"transformer_engine unavailable: {exc!r}"
        return results

    cc = (gpu.cc_major, gpu.cc_minor)
    if cc < (8, 9):
        results["status"] = "skipped"
        results["reason"] = f"FP8 Tensor Cores require CC >= 8.9 (Ada/Hopper/Blackwell); active GPU is CC {cc[0]}.{cc[1]}"
        return results

    if hasattr(te_recipe, "Float8CurrentScaling"):
        fp8_recipe = te_recipe.Float8CurrentScaling()
        results["recipe"] = "Float8CurrentScaling"
    elif hasattr(te_recipe, "DelayedScaling"):
        fp8_recipe = te_recipe.DelayedScaling()
        results["recipe"] = "DelayedScaling"
    else:
        results["status"] = "skipped"
        results["reason"] = "No supported TE FP8 recipe found"
        return results

    M = B * T

    def _fp8_autocast():
        if hasattr(te, "autocast"):
            return te.autocast(enabled=True, recipe=fp8_recipe)
        return te.fp8_autocast(enabled=True, fp8_recipe=fp8_recipe)

    # (1) te.LayerNormLinear GDN2 1280 -> 13056
    try:
        out_gdn2 = 13056
        flops_fb = 6.0 * M * D_model * out_gdn2
        x = torch_mod.randn((M, D_model), device="cuda", dtype=dtype, requires_grad=True)
        dy = torch_mod.randn((M, out_gdn2), device="cuda", dtype=dtype)
        mod = te.LayerNormLinear(D_model, out_gdn2, eps=1e-5, bias=False, normalization="RMSNorm", return_bias=False, return_layernorm_output=False, params_dtype=dtype).cuda()

        def _clear():
            x.grad = None
            mod.zero_grad(set_to_none=True)

        y_ref = mod(x)
        y_ref = y_ref[0] if isinstance(y_ref, (tuple, list)) else y_ref
        with _fp8_autocast():
            y0 = mod(x, is_first_microbatch=True)
            y0 = y0[0] if isinstance(y0, (tuple, list)) else y0
            results["parity"].append(check_parity(torch_mod, y_ref, y0, label="te.LayerNormLinear.1280x13056.fp8_vs_bf16", max_rel_l2=0.06, min_cos=0.995))
            y0.backward(dy)
            _clear()
        del y_ref, y0

        def _bf16_fb():
            y = mod(x)
            (y[0] if isinstance(y, (tuple, list)) else y).backward(dy)

        def _fp8_fb():
            with _fp8_autocast():
                y = mod(x, is_first_microbatch=False)
                y = y[0] if isinstance(y, (tuple, list)) else y
            y.backward(dy)

        r_bf16 = bench("te.LayerNormLinear.1280x13056.bf16_fb", _bf16_fb, est_flops=flops_fb, setup_each=_clear)
        r_fp8 = bench("te.LayerNormLinear.1280x13056.fp8_cached_fb", _fp8_fb, est_flops=flops_fb, precision_hint="fp8", setup_each=_clear)
        results["benchmarks"].extend([r_bf16, r_fp8])
        results["speedups"]["gdn2_ln_linear_1280x13056"] = round(r_bf16["median_ms"] / max(1e-6, r_fp8["median_ms"]), 3)
        del x, dy, mod
        _cleanup_cuda(torch_mod)
    except Exception as exc:
        results["errors"].append(f"te.LayerNormLinear(1280->13056): {exc!r}")

    # (2) te.LayerNormMLP 1280 -> 5120 -> 1280
    try:
        ffn_dim = 4 * D_model
        flops_fb = 12.0 * M * D_model * ffn_dim
        x = torch_mod.randn((M, D_model), device="cuda", dtype=dtype, requires_grad=True)
        dy = torch_mod.randn((M, D_model), device="cuda", dtype=dtype)
        mlp = te.LayerNormMLP(D_model, ffn_dim, eps=1e-5, bias=False, normalization="RMSNorm", activation="silu", return_bias=False, return_layernorm_output=False, params_dtype=dtype).cuda()

        def _clear_mlp():
            x.grad = None
            mlp.zero_grad(set_to_none=True)

        y_ref = mlp(x)
        y_ref = y_ref[0] if isinstance(y_ref, (tuple, list)) else y_ref
        with _fp8_autocast():
            y0 = mlp(x, is_first_microbatch=True)
            y0 = y0[0] if isinstance(y0, (tuple, list)) else y0
            results["parity"].append(check_parity(torch_mod, y_ref, y0, label="te.LayerNormMLP.1280x5120x1280.fp8_vs_bf16", max_rel_l2=0.08, min_cos=0.99))
            y0.backward(dy)
            _clear_mlp()
        del y_ref, y0

        def _bf16_mlp_fb():
            y = mlp(x)
            (y[0] if isinstance(y, (tuple, list)) else y).backward(dy)

        def _fp8_mlp_fb():
            with _fp8_autocast():
                y = mlp(x, is_first_microbatch=False)
                y = y[0] if isinstance(y, (tuple, list)) else y
            y.backward(dy)

        r_bf16 = bench("te.LayerNormMLP.1280x5120x1280.bf16_fb", _bf16_mlp_fb, est_flops=flops_fb, setup_each=_clear_mlp)
        r_fp8 = bench("te.LayerNormMLP.1280x5120x1280.fp8_cached_fb", _fp8_mlp_fb, est_flops=flops_fb, precision_hint="fp8", setup_each=_clear_mlp)
        results["benchmarks"].extend([r_bf16, r_fp8])
        results["speedups"]["mlp_1280x5120x1280"] = round(r_bf16["median_ms"] / max(1e-6, r_fp8["median_ms"]), 3)
        del x, dy, mlp
        _cleanup_cuda(torch_mod)
    except Exception as exc:
        results["errors"].append(f"te.LayerNormMLP(1280->5120->1280): {exc!r}")

    # (3) PaddedLinear MLA qkv_a_proj 1280 -> 548 -> 560
    try:
        logical_out = 548
        padded_out = ((logical_out + 15) // 16) * 16
        flops_fb = 6.0 * M * D_model * logical_out
        x = torch_mod.randn((M, D_model), device="cuda", dtype=dtype, requires_grad=True)
        dy = torch_mod.randn((M, logical_out), device="cuda", dtype=dtype)
        bf16_lin = nn.Linear(D_model, logical_out, bias=False, device="cuda", dtype=dtype)
        te_lin = te.Linear(D_model, padded_out, bias=False, params_dtype=dtype).cuda()
        with torch_mod.no_grad():
            te_lin.weight[:logical_out].copy_(bf16_lin.weight)
            te_lin.weight[logical_out:].zero_()

        def _clear_lin():
            x.grad = None
            bf16_lin.zero_grad(set_to_none=True)
            te_lin.zero_grad(set_to_none=True)

        with _fp8_autocast():
            y0 = te_lin(x, is_first_microbatch=True)[:, :logical_out]
            results["parity"].append(check_parity(torch_mod, bf16_lin(x), y0, label="te.PaddedLinear.548to560.fp8_vs_bf16", max_rel_l2=0.06, min_cos=0.995))
            y0.backward(dy)
            _clear_lin()
        del y0

        def _fp8_lin_fb():
            with _fp8_autocast():
                y = te_lin(x, is_first_microbatch=False)[:, :logical_out]
            y.backward(dy)

        r_bf16 = bench("te.PaddedLinear.1280x548.bf16_fb", lambda: bf16_lin(x).backward(dy), est_flops=flops_fb, setup_each=_clear_lin)
        r_fp8 = bench("te.PaddedLinear.1280x548to560.fp8_cached_fb", _fp8_lin_fb, est_flops=flops_fb, precision_hint="fp8", setup_each=_clear_lin)
        results["benchmarks"].extend([r_bf16, r_fp8])
        results["speedups"]["mla_qkv_a_548to560"] = round(r_bf16["median_ms"] / max(1e-6, r_fp8["median_ms"]), 3)
        del x, dy, bf16_lin, te_lin
        _cleanup_cuda(torch_mod)
    except Exception as exc:
        results["errors"].append(f"te.PaddedLinear(548->560): {exc!r}")

    return results


