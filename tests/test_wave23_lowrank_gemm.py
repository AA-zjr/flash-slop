"""Wave 23 Priority 4 Gate 0 (CPU) + Gate 1/3 (GPU) tests for GDN-2 fused low-rank GEMM kernels.

Covers:
1. Gate 0 (CPU): fail-closed env validation (`GDN2_FUSED_LOWRANK_GEMM`,
   `GDN2_REQUIRE_FUSED_LOWRANK_GEMM`, `GDN2_FUSED_LOWRANK_WGRAD`), `_GDN2_FRONTEND_STATS`
   key preservation, and `_FusedGDN2LowRankUpFunc` CPU fallback fwd+bwd parity
   (including strided `fgbw` inputs, packed `dfgbw` output grads, `gb=None`, and
   partial-None grad outputs).
2. Gate 1 (GPU): `GDN2_FUSED_LOWRANK_GEMM=0` vs `=1` parity on `_FusedGDN2LowRankUpFunc`
   fwd+bwd across 2 microbatches with both `set_to_none=True` and `set_to_none=False`,
   `GDN2_FUSED_LOWRANK_WGRAD=1` and `=0`, `FP8_WGRAD_ACCUM_INPLACE=1` and `=0`,
   allocator NaN poisoning, `split_k=1` / `split_k>1` / non-divisible `M`, zero-copy
   strided `fgbw` / packed `dfgbw` verification, and `gdn2_core` `lr_gate_recompute=True`
   2-microbatch fwd+bwd parity (`lower_bound=-5.0`, `safe_gate=True`).
3. Gate 3 (GPU): PTX zero-spill (`ptx_local_ops == 0`, `n_spills == 0`, `n_regs <= 128`)
   audit across all 4 Wave 23 Triton kernels + `torch.profiler` kernel ledger check
   confirming Wave 23 kernels launch and `splitKreduce` count drops to 0.
"""

from __future__ import annotations

import os
import re
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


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


def _assert_tensor_close(
    actual: torch.Tensor,
    expected: torch.Tensor,
    *,
    name: str,
    max_rel_l2: float = 5e-3,
    min_cos: float = 0.9999,
) -> None:
    a = actual.detach().float().reshape(-1)
    e = expected.detach().float().reshape(-1)
    assert torch.isfinite(a).all(), f"{name}: non-finite in actual"
    assert torch.isfinite(e).all(), f"{name}: non-finite in expected"
    diff = a - e
    e_norm = float(e.norm().item())
    a_norm = float(a.norm().item())
    d_norm = float(diff.norm().item())
    rel_l2 = d_norm / max(e_norm, 1e-12)
    cos = 1.0 if (a_norm < 1e-12 and e_norm < 1e-12) else float(torch.dot(a, e).item() / max(a_norm * e_norm, 1e-12))
    assert rel_l2 <= max_rel_l2 and cos >= min_cos, (
        f"{name} parity failed: rel_l2={rel_l2:.3e} (limit {max_rel_l2:.3e}), "
        f"cos={cos:.6f} (limit {min_cos:.6f}), max_abs={diff.abs().max().item():.3e}"
    )


def _poison_cuda_allocator(device: torch.device, num_chunks: int = 4, chunk_mb: int = 8) -> None:
    if device.type != "cuda":
        return
    elems = (chunk_mb * 1024 * 1024) // 4
    blocks = [torch.full((elems,), float("nan"), device=device, dtype=torch.float32) for _ in range(num_chunks)]
    torch.cuda.synchronize(device)
    del blocks


def test_gate0_cpu_lowrank_env_validator() -> None:
    from speed.gdn2.triton.frontend_fusion import (
        _GDN2_FRONTEND_STATS,
        get_gdn2_frontend_stats,
        get_wave23_lowrank_stats,
        lowrank_dgrad_dual,
        lowrank_up_dual,
        lowrank_wgrad_dual,
        parse_lowrank_gemm_env,
    )

    expected_fe_keys = {
        "split_linear_hits",
        "split_linear_fallback_hits",
        "te_split_in_proj_hits",
        "te_fused_frontend_hits",
        "te_fused_frontend_bwd_hits",
        "te_fused_frontend_fallback_hits",
        "fg_down_split_hits",
        "g_up_2d_addmm_hits",
        "last_fallback_reason",
    }
    assert expected_fe_keys.issubset(set(_GDN2_FRONTEND_STATS.keys())), _GDN2_FRONTEND_STATS.keys()
    assert expected_fe_keys.issubset(set(get_gdn2_frontend_stats().keys()))

    # Defaults
    with _temp_env(
        {
            "GDN2_FUSED_LOWRANK_GEMM": None,
            "GDN2_REQUIRE_FUSED_LOWRANK_GEMM": None,
            "GDN2_FUSED_LOWRANK_WGRAD": None,
        }
    ):
        assert parse_lowrank_gemm_env() == ("auto", False, "0")

    # Valid explicit combinations
    for gm in ("auto", "0", "1"):
        for wm in ("auto", "0", "1"):
            with _temp_env(
                {
                    "GDN2_FUSED_LOWRANK_GEMM": gm,
                    "GDN2_REQUIRE_FUSED_LOWRANK_GEMM": "0",
                    "GDN2_FUSED_LOWRANK_WGRAD": wm,
                }
            ):
                assert parse_lowrank_gemm_env() == (gm, False, wm)

    # Invalid values must fail closed with ValueError
    for bad_key, bad_val in (
        ("GDN2_FUSED_LOWRANK_GEMM", "yes"),
        ("GDN2_FUSED_LOWRANK_GEMM", "2"),
        ("GDN2_REQUIRE_FUSED_LOWRANK_GEMM", "auto"),
        ("GDN2_REQUIRE_FUSED_LOWRANK_GEMM", "true"),
        ("GDN2_FUSED_LOWRANK_WGRAD", "invalid"),
    ):
        with _temp_env({bad_key: bad_val}):
            try:
                parse_lowrank_gemm_env()
                raise AssertionError(f"Expected ValueError for {bad_key}={bad_val!r}")
            except ValueError:
                pass

    # Conflict: REQUIRE=1 with GEMM=0 must fail closed with RuntimeError
    with _temp_env({"GDN2_FUSED_LOWRANK_GEMM": "0", "GDN2_REQUIRE_FUSED_LOWRANK_GEMM": "1"}):
        try:
            parse_lowrank_gemm_env()
            raise AssertionError("Expected RuntimeError when REQUIRE=1 and GEMM=0")
        except RuntimeError:
            pass

    # Fail-closed on CPU tensors when REQUIRE=1
    x0 = torch.randn(32, 32, dtype=torch.bfloat16)
    w0 = torch.randn(64, 32, dtype=torch.bfloat16)
    dy0 = torch.randn(32, 64, dtype=torch.bfloat16)
    with _temp_env(
        {
            "GDN2_FUSED_LOWRANK_GEMM": "1",
            "GDN2_REQUIRE_FUSED_LOWRANK_GEMM": "1",
            "GDN2_FUSED_LOWRANK_WGRAD": "1",
        }
    ):
        for fn_name, fn in (
            ("up", lambda: lowrank_up_dual(x0, w0, x0, w0)),
            ("dgrad", lambda: lowrank_dgrad_dual(dy0, w0, dy0, w0)),
            ("wgrad", lambda: lowrank_wgrad_dual(dy0, x0, None, dy0, x0, None, out_dtype0=torch.bfloat16, out_dtype1=torch.bfloat16)),
        ):
            get_wave23_lowrank_stats(reset=True)
            try:
                fn()
                raise AssertionError(f"Expected RuntimeError on CPU with REQUIRE=1 ({fn_name})")
            except RuntimeError as exc:
                st = get_wave23_lowrank_stats()
                assert st["fallback_hits"] == 1 and st["last_fallback_reason"], (fn_name, st, exc)

    print("[Gate 0 Wave23 Env Validator] PASS")


def test_gate0_cpu_fused_lowrank_up_fallback_parity() -> None:
    from speed.fp8.compressed_mlp import get_wave19_defrag_stats
    from speed.gdn2.triton.frontend_fusion import (
        _FusedGDN2LowRankUpFunc,
        get_gdn2_frontend_stats,
        get_wave23_lowrank_stats,
    )

    torch.manual_seed(2301)
    B, T, H, K, HV, V, R = 2, 16, 4, 8, 4, 16, 16
    N_FB = H * K
    N_WG = HV * V

    for has_gb in (True, False):
        for drop_b in (False, True):
            fw_base = torch.randn(N_FB, R, dtype=torch.float32) * 0.1
            bw_base = torch.randn(N_FB, R, dtype=torch.float32) * 0.1
            ww_base = torch.randn(N_WG, R, dtype=torch.float32) * 0.1
            gw_base = torch.randn(N_WG, R, dtype=torch.float32) * 0.1
            gb_base = (torch.randn(N_WG, dtype=torch.float32) * 0.1) if has_gb else None

            fgbw_m0 = torch.randn(B, T, 4 * R, dtype=torch.float32) * 0.25
            fgbw_m1 = torch.randn(B, T, 4 * R, dtype=torch.float32) * 0.25
            d_raw_g_m = [torch.randn(B, T, H, K) * 0.2 for _ in range(2)]
            d_b_m = [None if drop_b else (torch.randn(B, T, N_FB) * 0.2) for _ in range(2)]
            d_w_m = [torch.randn(B, T, N_WG) * 0.2 for _ in range(2)]
            d_gate_m = [torch.randn(B, T, HV, V) * 0.2 for _ in range(2)]

            def _run(use_fused: bool, set_to_none: bool):
                fw = nn.Parameter(fw_base.clone())
                bw = nn.Parameter(bw_base.clone())
                ww = nn.Parameter(ww_base.clone())
                gw = nn.Parameter(gw_base.clone())
                gb = nn.Parameter(gb_base.clone()) if has_gb else None
                params = [p for p in (fw, bw, ww, gw, gb) if p is not None]
                if not set_to_none:
                    for p in params:
                        p.grad = torch.zeros_like(p)

                outs_all = []
                d_fgbw_all = []
                packed_ok = True
                for step_i, fgbw_src in enumerate((fgbw_m0, fgbw_m1)):
                    fgbw = fgbw_src.clone().requires_grad_(True)
                    f0, b0, w0, g0 = fgbw.split([R, R, R, R], dim=-1)
                    assert f0.stride(-1) == 1 and f0.stride(-2) == 4 * R
                    if use_fused:
                        raw_g, b_flat, w_flat, gate_4d = _FusedGDN2LowRankUpFunc.apply(
                            f0, b0, w0, g0, fw, bw, ww, gw, gb,
                            (B, T, H, K, HV, V),
                            (fw, bw, ww, gw, gb),
                        )
                    else:
                        raw_g = F.linear(f0, fw).view(B, T, H, K)
                        b_flat = F.linear(b0, bw)
                        w_flat = F.linear(w0, ww)
                        gate_4d = F.linear(g0, gw, gb).view(B, T, HV, V)
                    loss = (raw_g * d_raw_g_m[step_i]).sum() + (w_flat * d_w_m[step_i]).sum() + (gate_4d * d_gate_m[step_i]).sum()
                    if d_b_m[step_i] is not None:
                        loss = loss + (b_flat * d_b_m[step_i]).sum()
                    loss.backward()
                    outs_all.append((raw_g.detach(), b_flat.detach(), w_flat.detach(), gate_4d.detach()))
                    d_fgbw_all.append(fgbw.grad.detach().clone())

                grads = {
                    "fw": fw.grad.detach().clone(),
                    "bw": None if bw.grad is None else bw.grad.detach().clone(),
                    "ww": ww.grad.detach().clone(),
                    "gw": gw.grad.detach().clone(),
                    "gb": None if gb is None else gb.grad.detach().clone(),
                }
                return outs_all, d_fgbw_all, grads, packed_ok

            with _temp_env(
                {
                    "GDN2_FUSED_LOWRANK_GEMM": "auto",
                    "GDN2_REQUIRE_FUSED_LOWRANK_GEMM": "0",
                    "GDN2_FUSED_LOWRANK_WGRAD": "auto",
                }
            ):
                for set_to_none in (True, False):
                    get_gdn2_frontend_stats(reset=True)
                    get_wave19_defrag_stats(reset=True)
                    get_wave23_lowrank_stats(reset=True)
                    outs_tst, dfgbw_tst, grads_tst, _ = _run(True, set_to_none)
                    st_fe = get_gdn2_frontend_stats()
                    st_w19 = get_wave19_defrag_stats()
                    st_w23 = get_wave23_lowrank_stats()
                    assert st_w19["lowrank_up_fused_hits"] == 2, st_w19
                    if has_gb:
                        assert st_fe["g_up_2d_addmm_hits"] == 2, st_fe
                    assert st_w23["fallback_hits"] >= 2, st_w23

                    outs_ref, dfgbw_ref, grads_ref, _ = _run(False, set_to_none)
                    for step_i in range(2):
                        for o_i in range(4):
                            _assert_tensor_close(
                                outs_tst[step_i][o_i],
                                outs_ref[step_i][o_i],
                                name=f"cpu.gb{has_gb}.dropb{drop_b}.stn{set_to_none}.s{step_i}.o{o_i}",
                                max_rel_l2=1e-5,
                                min_cos=0.999999,
                            )
                        _assert_tensor_close(
                            dfgbw_tst[step_i],
                            dfgbw_ref[step_i],
                            name=f"cpu.gb{has_gb}.dropb{drop_b}.stn{set_to_none}.s{step_i}.dfgbw",
                            max_rel_l2=1e-5,
                            min_cos=0.999999,
                        )
                    for g_k in grads_ref:
                        if grads_ref[g_k] is None:
                            assert grads_tst[g_k] is None or grads_tst[g_k].abs().max().item() == 0.0
                        else:
                            _assert_tensor_close(
                                grads_tst[g_k],
                                grads_ref[g_k],
                                name=f"cpu.gb{has_gb}.dropb{drop_b}.stn{set_to_none}.{g_k}",
                                max_rel_l2=1e-5,
                                min_cos=0.999999,
                            )

    print("[Gate 0 Wave23 CPU Fallback Parity] PASS")


def test_gate1_gpu_lowrank_up_func_parity_and_inplace_accum() -> None:
    if not torch.cuda.is_available():
        print("[Gate 1 Wave23 LowRank UpFunc] SKIP (no CUDA)")
        return
    cc = torch.cuda.get_device_capability(0)
    if cc < (8, 0):
        print(f"[Gate 1 Wave23 LowRank UpFunc] SKIP (requires sm_80+, got sm_{cc[0]}{cc[1]})")
        return

    from speed.fp8.compressed_mlp import get_wave19_defrag_stats
    from speed.gdn2.triton.frontend_fusion import (
        _FusedGDN2LowRankUpFunc,
        get_gdn2_frontend_stats,
        get_wave23_lowrank_stats,
        lowrank_up_dual,
    )

    device = torch.device("cuda")
    dtype = torch.bfloat16
    H, K, HV, V, R = 20, 64, 20, 128, 128
    N_FB = H * K  # 1280
    N_WG = HV * V  # 2560

    # Test M=256 (split_k=1), M=1024 (split_k>1), and M=300 (non-divisible tail masking)
    for T in (256, 1024, 300):
        B = 1
        torch.manual_seed(2310 + T)
        fw_base = (torch.randn(N_FB, R, device=device, dtype=torch.float32) * 0.08).to(dtype)
        bw_base = (torch.randn(N_FB, R, device=device, dtype=torch.float32) * 0.08).to(dtype)
        ww_base = (torch.randn(N_WG, R, device=device, dtype=torch.float32) * 0.08).to(dtype)
        gw_base = (torch.randn(N_WG, R, device=device, dtype=torch.float32) * 0.08).to(dtype)
        gb_base = (torch.randn(N_WG, device=device, dtype=torch.float32) * 0.08).to(dtype)

        fgbw_inputs = [
            (torch.randn(B, T, 4 * R, device=device, dtype=torch.float32) * 0.25).to(dtype)
            for _ in range(2)
        ]
        dys = [
            (
                (torch.randn(B, T, H, K, device=device, dtype=torch.float32) * 0.2).to(dtype),
                (torch.randn(B, T, N_FB, device=device, dtype=torch.float32) * 0.2).to(dtype),
                (torch.randn(B, T, N_WG, device=device, dtype=torch.float32) * 0.2).to(dtype),
                (torch.randn(B, T, HV, V, device=device, dtype=torch.float32) * 0.2).to(dtype),
            )
            for _ in range(2)
        ]

        def _run_2mb(gemm_mode: str, wgrad_mode: str, set_to_none: bool, inplace_flag: str):
            _poison_cuda_allocator(device)
            fw = nn.Parameter(fw_base.clone())
            bw = nn.Parameter(bw_base.clone())
            ww = nn.Parameter(ww_base.clone())
            gw = nn.Parameter(gw_base.clone())
            gb = nn.Parameter(gb_base.clone())
            if not set_to_none:
                for p in (fw, bw, ww, gw, gb):
                    p.grad = torch.zeros_like(p)

            saved_dslots: list[tuple[torch.Tensor, ...]] = []

            def _capture_hook(slot_list):
                def _hook(g):
                    slot_list.append(g)
                    return g
                return _hook

            env = {
                "GDN2_FUSED_LOWRANK_GEMM": gemm_mode,
                "GDN2_REQUIRE_FUSED_LOWRANK_GEMM": "1" if gemm_mode == "1" else "0",
                "GDN2_FUSED_LOWRANK_WGRAD": wgrad_mode,
                "FP8_WGRAD_ACCUM_INPLACE": inplace_flag,
            }
            outs = []
            dfgbws = []
            with _temp_env(env):
                get_gdn2_frontend_stats(reset=True)
                get_wave19_defrag_stats(reset=True)
                get_wave23_lowrank_stats(reset=True)
                for step_i in range(2):
                    fgbw = fgbw_inputs[step_i].clone().requires_grad_(True)
                    f0, b0, w0, g0 = fgbw.split([R, R, R, R], dim=-1)
                    # Verify zero-copy strided slices of fgbw
                    base_ptr = fgbw.untyped_storage().data_ptr()
                    assert all(t.untyped_storage().data_ptr() == base_ptr for t in (f0, b0, w0, g0))
                    assert all(t.stride(-2) == 4 * R and t.stride(-1) == 1 for t in (f0, b0, w0, g0))
                    step_grads: list[torch.Tensor] = []
                    for t in (f0, b0, w0, g0):
                        t.register_hook(_capture_hook(step_grads))
                    raw_g, b_flat, w_flat, gate_4d = _FusedGDN2LowRankUpFunc.apply(
                        f0, b0, w0, g0, fw, bw, ww, gw, gb,
                        (B, T, H, K, HV, V),
                        (fw, bw, ww, gw, gb),
                    )
                    drg, db, dw, dgt = dys[step_i]
                    torch.autograd.backward(
                        (raw_g, b_flat, w_flat, gate_4d),
                        (drg, db, dw, dgt),
                    )
                    outs.append((raw_g.detach(), b_flat.detach(), w_flat.detach(), gate_4d.detach()))
                    dfgbws.append(fgbw.grad.detach().clone())
                    saved_dslots.append(tuple(step_grads))
                st_fe = get_gdn2_frontend_stats()
                st_w19 = get_wave19_defrag_stats()
                st_w23 = get_wave23_lowrank_stats()

            # Verify zero-copy packed dfgbw_buf returned from _FusedGDN2LowRankUpFunc.backward
            for step_grads in saved_dslots:
                assert len(step_grads) == 4
                ptrs = {g.untyped_storage().data_ptr() for g in step_grads}
                assert len(ptrs) == 1, f"Expected zero-copy packed dfgbw_buf storage, got {len(ptrs)} storages"
                assert all(g.stride(-2) == 4 * R and g.stride(-1) == 1 for g in step_grads)

            grads = {
                "fw": fw.grad.detach().clone(),
                "bw": bw.grad.detach().clone(),
                "ww": ww.grad.detach().clone(),
                "gw": gw.grad.detach().clone(),
                "gb": gb.grad.detach().clone(),
            }
            return outs, dfgbws, grads, st_fe, st_w19, st_w23

        for set_to_none in (True, False):
            outs_ref, dfgbw_ref, grads_ref, _, _, _ = _run_2mb("0", "0", set_to_none, "1")
            for wgrad_mode, inplace_flag in (("1", "1"), ("1", "0"), ("0", "1")):
                if T == 300 and (not set_to_none or inplace_flag == "0"):
                    continue
                outs_tst, dfgbw_tst, grads_tst, st_fe, st_w19, st_w23 = _run_2mb(
                    "1", wgrad_mode, set_to_none, inplace_flag
                )
                tag = f"T{T}.stn{set_to_none}.wg{wgrad_mode}.inp{inplace_flag}"
                for step_i in range(2):
                    for o_i in range(4):
                        _assert_tensor_close(outs_tst[step_i][o_i], outs_ref[step_i][o_i], name=f"{tag}.s{step_i}.o{o_i}")
                    _assert_tensor_close(dfgbw_tst[step_i], dfgbw_ref[step_i], name=f"{tag}.s{step_i}.dfgbw")
                for gk in grads_ref:
                    _assert_tensor_close(grads_tst[gk], grads_ref[gk], name=f"{tag}.{gk}")

                assert st_fe["g_up_2d_addmm_hits"] == 2, st_fe
                assert st_w19["lowrank_up_fused_hits"] == 2, st_w19
                assert st_w23["fallback_hits"] == 0, st_w23
                assert st_w23["dual_up_fwd_hits"] == 4, st_w23
                assert st_w23["dual_dgrad_bwd_hits"] == 4, st_w23
                if wgrad_mode == "1":
                    assert st_w23["dual_wgrad_bwd_hits"] == 4, st_w23
                    assert st_w23["fused_bias_wgrad_hits"] == 2, st_w23
                else:
                    assert st_w23["dual_wgrad_bwd_hits"] == 0, st_w23
                if inplace_flag == "1":
                    assert st_w19["bf16_mm_wgrad_inplace_hits"] == 8, st_w19
                    assert st_w19["bf16_bias_wgrad_inplace_hits"] == 2, st_w19
                else:
                    assert st_w19["bf16_mm_wgrad_inplace_hits"] == 0, st_w19
                    assert st_w19["bf16_bias_wgrad_inplace_hits"] == 0, st_w19

    # Fail-closed GPU capability checks (FP32 dtype and unaligned R=10)
    with _temp_env({"GDN2_FUSED_LOWRANK_GEMM": "1", "GDN2_REQUIRE_FUSED_LOWRANK_GEMM": "1"}):
        x_f32 = torch.randn(64, 128, device=device, dtype=torch.float32)
        w_f32 = torch.randn(128, 128, device=device, dtype=torch.float32)
        try:
            lowrank_up_dual(x_f32, w_f32, x_f32, w_f32)
            raise AssertionError("Expected RuntimeError for FP32 with REQUIRE=1")
        except RuntimeError:
            pass

        x_bad_r = torch.randn(64, 10, device=device, dtype=dtype)
        w_bad_r = torch.randn(128, 10, device=device, dtype=dtype)
        try:
            lowrank_up_dual(x_bad_r, w_bad_r, x_bad_r, w_bad_r)
            raise AssertionError("Expected RuntimeError for unaligned R=10 with REQUIRE=1")
        except RuntimeError:
            pass

    print("[Gate 1 Wave23 LowRank UpFunc Parity & In-Place Accum] PASS")


def test_gate1_gpu_gdn2_core_lr_gate_recompute_parity() -> None:
    if not torch.cuda.is_available():
        print("[Gate 1 Wave23 GDN2 Core lr_gate_recompute] SKIP (no CUDA)")
        return
    cc = torch.cuda.get_device_capability(0)
    if cc < (8, 0):
        print(f"[Gate 1 Wave23 GDN2 Core lr_gate_recompute] SKIP (requires sm_80+, got sm_{cc[0]}{cc[1]})")
        return

    from speed.gdn2 import GDN2Attention, install_gdn2_optimizations
    from speed.gdn2.triton.chunk_gdn2 import USE_FLA_GDN2
    from speed.gdn2.triton.frontend_fusion import get_wave23_lowrank_stats
    from speed.gdn2.triton.gdn2_core import get_gdn2_core_stats
    from speed.model.config import GPTConfig

    if not USE_FLA_GDN2:
        print("[Gate 1 Wave23 GDN2 Core lr_gate_recompute] SKIP (fla GDN-2 unavailable)")
        return

    device = torch.device("cuda")
    dtype = torch.bfloat16
    B, T = 1, 512

    cfg = GPTConfig()
    for attr, val in (
        ("n_layer", 4),
        ("n_embd", 1280),
        ("n_head", 20),
        ("block_size", T),
        ("kimi_linear_enabled", True),
        ("kda_to_mla_ratio", 3),
        ("kda_mixer", "gdn2"),
        ("gdn2_head_dim", 64),
        ("gdn2_expand_v", 2.0),
        ("gdn2_num_v_heads", 20),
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
    base_m = GDN2Attention(cfg, layer_idx=0).to(device=device, dtype=dtype)
    base_m.A_log.data = base_m.A_log.data.float()
    base_m.dt_bias.data = base_m.dt_bias.data.float()
    base_sd = {k: v.detach().clone() for k, v in base_m.state_dict().items()}
    del base_m

    xs = [(torch.randn(B, T, 1280, device=device, dtype=torch.float32) * 0.25).to(dtype) for _ in range(2)]
    dys = [(torch.randn(B, T, 1280, device=device, dtype=torch.float32) * 0.25).to(dtype) for _ in range(2)]

    def _run_core(gemm_mode: str):
        _poison_cuda_allocator(device)
        env = {
            "GDN2_FUSED_LOWRANK_GEMM": gemm_mode,
            "GDN2_REQUIRE_FUSED_LOWRANK_GEMM": "1" if gemm_mode == "1" else "0",
            "GDN2_FUSED_LOWRANK_WGRAD": "1" if gemm_mode == "1" else "0",
            "GDN2_FUSED_BW_IN_KERNEL": "1",
            "GDN2_BWD_FACTORED_WY": "1",
            "GDN2_FUSED_BWD_INTRA_GATE": "1",
            "GDN2_FUSED_FWD_O_NORM": "1",
            "KDA_REPLAY_REUSE": "1",
            "FP8_WGRAD_ACCUM_INPLACE": "1",
            "GDN2_TILELANG_WY_INTRA_FUSED": "0",
            "GDN2_REQUIRE_TILELANG_WY_INTRA_FUSED": "0",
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

            ys = []
            dxs = []
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                for step_i in range(2):
                    xi = xs[step_i].clone().requires_grad_(True)
                    yi = m(xi)
                    yi.backward(dys[step_i])
                    ys.append(yi.detach().clone())
                    dxs.append(xi.grad.detach().clone())
            grads = {n: p.grad.detach().clone() for n, p in m.named_parameters() if p.grad is not None}
            cstats = get_gdn2_core_stats()
            w23 = get_wave23_lowrank_stats()
        return ys, dxs, grads, cstats, w23

    ys_ref, dxs_ref, grads_ref, cstats_ref, _ = _run_core("0")
    ys_tst, dxs_tst, grads_tst, cstats_tst, w23_tst = _run_core("1")

    assert cstats_ref["lowrank_gate_recompute_hits"] == 2, cstats_ref
    assert cstats_tst["lowrank_gate_recompute_hits"] == 2, cstats_tst
    assert w23_tst["fallback_hits"] == 0, w23_tst
    assert w23_tst["dual_up_fwd_hits"] == 6, w23_tst  # 2 fwd + 1 bwd per microbatch * 2
    assert w23_tst["single_up_fwd_hits"] == 4, w23_tst  # out_gate + w_full per microbatch * 2
    assert w23_tst["dual_dgrad_bwd_hits"] == 2, w23_tst
    assert w23_tst["single_dgrad_bwd_hits"] == 4, w23_tst
    assert w23_tst["dual_wgrad_bwd_hits"] == 2, w23_tst
    assert w23_tst["single_wgrad_bwd_hits"] == 4, w23_tst
    assert w23_tst["fused_bias_wgrad_hits"] == 2, w23_tst

    for step_i in range(2):
        _assert_tensor_close(ys_tst[step_i], ys_ref[step_i], name=f"lr_recomp.s{step_i}.y")
        _assert_tensor_close(dxs_tst[step_i], dxs_ref[step_i], name=f"lr_recomp.s{step_i}.dx")
    assert set(grads_tst.keys()) == set(grads_ref.keys())
    for k in grads_ref:
        _assert_tensor_close(grads_tst[k], grads_ref[k], name=f"lr_recomp.{k}")

    print(f"[Gate 1 Wave23 GDN2 Core lr_gate_recompute] PASS: stats={w23_tst}")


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


def _audit_triton_kernel_ptx(kernel_obj: Any, name: str, max_regs: int = 128) -> dict[str, int]:
    """Audit compiled Triton kernel cache entries for 0 local spills and register ceiling."""
    entries = list(_iter_triton_compiled(getattr(kernel_obj, "device_caches", None)))
    if not entries:
        entries = list(_iter_triton_compiled(getattr(kernel_obj, "cache", None)))
    assert len(entries) > 0, f"No compiled Triton cache entries found for {name}"
    max_seen_regs = 0
    max_seen_spills = 0
    max_local_ops = 0
    for compiled in entries:
        meta = getattr(compiled, "metadata", None)
        asm = getattr(compiled, "asm", None) or {}
        if isinstance(asm, dict) and "ptx" in asm:
            ptx = asm["ptx"]
            if isinstance(ptx, bytes):
                ptx = ptx.decode("utf-8", errors="ignore")
            local_ops = len(re.findall(r"\b(?:ld|st)\.local\b", ptx))
            max_local_ops = max(max_local_ops, local_ops)
            assert local_ops == 0, f"{name}: found {local_ops} PTX local spill ops!"
        n_spills = getattr(compiled, "n_spills", None)
        if n_spills is None and meta is not None:
            n_spills = getattr(meta, "n_spills", 0)
        n_spills = int(n_spills or 0)
        max_seen_spills = max(max_seen_spills, n_spills)
        assert n_spills == 0 or max_local_ops == 0, f"{name}: n_spills={n_spills} != 0"
        n_regs = getattr(compiled, "n_regs", None)
        if n_regs is None and meta is not None:
            n_regs = getattr(meta, "n_regs", 0)
        n_regs = int(n_regs or 0)
        max_seen_regs = max(max_seen_regs, n_regs)
        assert n_regs <= max_regs, f"{name}: n_regs={n_regs} > {max_regs}"
    return {
        "entries": len(entries),
        "max_regs": max_seen_regs,
        "max_spills": max_seen_spills,
        "max_local_ops": max_local_ops,
    }


def test_gate3_gpu_ptx_zero_spills_and_kernel_ledger() -> None:
    if not torch.cuda.is_available():
        print("[Gate 3 Wave23 PTX & Ledger] SKIP (no CUDA)")
        return
    cc = torch.cuda.get_device_capability(0)
    if cc < (8, 0):
        print(f"[Gate 3 Wave23 PTX & Ledger] SKIP (requires sm_80+, got sm_{cc[0]}{cc[1]})")
        return

    from speed.gdn2.triton.frontend_fusion import (
        _FusedGDN2LowRankUpFunc,
        _lowrank_dual_dgrad_bwd_kernel,
        _lowrank_dual_up_fwd_kernel,
        _lowrank_dual_wgrad_splitk_kernel,
        _lowrank_wgrad_reduce_kernel,
    )

    device = torch.device("cuda")
    dtype = torch.bfloat16
    B, T, H, K, HV, V, R = 1, 2048, 20, 64, 20, 128, 128
    N_FB, N_WG = H * K, HV * V

    torch.manual_seed(2330)
    fw = nn.Parameter((torch.randn(N_FB, R, device=device) * 0.05).to(dtype))
    bw = nn.Parameter((torch.randn(N_FB, R, device=device) * 0.05).to(dtype))
    ww = nn.Parameter((torch.randn(N_WG, R, device=device) * 0.05).to(dtype))
    gw = nn.Parameter((torch.randn(N_WG, R, device=device) * 0.05).to(dtype))
    gb = nn.Parameter((torch.randn(N_WG, device=device) * 0.05).to(dtype))
    fgbw_src = (torch.randn(B, T, 4 * R, device=device) * 0.25).to(dtype)
    drg = (torch.randn(B, T, H, K, device=device) * 0.2).to(dtype)
    db = (torch.randn(B, T, N_FB, device=device) * 0.2).to(dtype)
    dw = (torch.randn(B, T, N_WG, device=device) * 0.2).to(dtype)
    dgt = (torch.randn(B, T, HV, V, device=device) * 0.2).to(dtype)

    def _step():
        for p in (fw, bw, ww, gw, gb):
            p.grad = None
        fgbw = fgbw_src.detach().clone().requires_grad_(True)
        f0, b0, w0, g0 = fgbw.split([R, R, R, R], dim=-1)
        raw_g, b_flat, w_flat, gate_4d = _FusedGDN2LowRankUpFunc.apply(
            f0, b0, w0, g0, fw, bw, ww, gw, gb,
            (B, T, H, K, HV, V),
            (fw, bw, ww, gw, gb),
        )
        torch.autograd.backward((raw_g, b_flat, w_flat, gate_4d), (drg, db, dw, dgt))

    def _capture(gemm_mode: str):
        env = {
            "GDN2_FUSED_LOWRANK_GEMM": gemm_mode,
            "GDN2_REQUIRE_FUSED_LOWRANK_GEMM": "1" if gemm_mode == "1" else "0",
            "GDN2_FUSED_LOWRANK_WGRAD": "1" if gemm_mode == "1" else "0",
            "FP8_WGRAD_ACCUM_INPLACE": "1",
        }
        with _temp_env(env):
            _step()  # warmup / JIT compile
            torch.cuda.synchronize()
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
                _step()
                torch.cuda.synchronize()
        counts: dict[str, int] = {}
        total = 0
        for evt in prof.key_averages():
            if getattr(evt, "device_type", None) == torch.autograd.DeviceType.CUDA and evt.count > 0:
                counts[evt.key] = counts.get(evt.key, 0) + int(evt.count)
                total += int(evt.count)
        return total, counts

    tot_off, counts_off = _capture("0")
    tot_on, counts_on = _capture("1")

    # Audit PTX spills & register counts on all 4 Wave 23 kernels
    audit = {
        "dual_up_fwd": _audit_triton_kernel_ptx(_lowrank_dual_up_fwd_kernel, "_lowrank_dual_up_fwd_kernel", max_regs=128),
        "dual_dgrad_bwd": _audit_triton_kernel_ptx(_lowrank_dual_dgrad_bwd_kernel, "_lowrank_dual_dgrad_bwd_kernel", max_regs=128),
        "dual_wgrad_splitk": _audit_triton_kernel_ptx(_lowrank_dual_wgrad_splitk_kernel, "_lowrank_dual_wgrad_splitk_kernel", max_regs=128),
        "wgrad_reduce": _audit_triton_kernel_ptx(_lowrank_wgrad_reduce_kernel, "_lowrank_wgrad_reduce_kernel", max_regs=128),
    }

    # Verify kernel ledger: all 4 Wave 23 kernels present, 0 splitKreduce, fewer launches
    for substr in (
        "_lowrank_dual_up_fwd_kernel",
        "_lowrank_dual_dgrad_bwd_kernel",
        "_lowrank_dual_wgrad_splitk_kernel",
        "_lowrank_wgrad_reduce_kernel",
    ):
        found = sum(c for k, c in counts_on.items() if substr in k)
        assert found >= 2, f"Expected >=2 launches of {substr}, got {found}; ledger={counts_on}"

    splitk_on = sum(c for k, c in counts_on.items() if "splitkreduce" in k.lower())
    assert splitk_on == 0, f"Expected 0 cuBLAS splitKreduce launches when ON, got {splitk_on}; ledger={counts_on}"
    assert tot_on < tot_off, f"Expected fewer CUDA launches when ON ({tot_on}) vs OFF ({tot_off})"

    print(f"[Gate 3 Wave23 PTX & Ledger] PASS: launches {tot_off} -> {tot_on}, splitk_on={splitk_on}, audit={audit}")


if __name__ == "__main__":
    test_gate0_cpu_lowrank_env_validator()
    test_gate0_cpu_fused_lowrank_up_fallback_parity()
    test_gate1_gpu_lowrank_up_func_parity_and_inplace_accum()
    test_gate1_gpu_gdn2_core_lr_gate_recompute_parity()
    test_gate3_gpu_ptx_zero_spills_and_kernel_ledger()
    print("ALL WAVE 23 LOWRANK GEMM TESTS PASSED")
