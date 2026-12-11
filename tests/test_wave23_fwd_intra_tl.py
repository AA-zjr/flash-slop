# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Standalone Gate 0 (CPU) + Gate 1/3 (GPU) tests for Wave 23 Priority 1:
TileLang 0.1.16 fused GDN-2 forward intra+WY kernel (``chunk_gdn2_fwd_kernel_intra_wy_tl``).
"""

import filecmp
import importlib.util
import os
from pathlib import Path

import torch


def poison_cuda_allocator(size_mb: int = 32) -> None:
    """Fill and free a NaN CUDA buffer to expose uninitialized output reads/writes."""
    if not torch.cuda.is_available():
        return
    buf = torch.full((size_mb * 256 * 1024,), float("nan"), device="cuda", dtype=torch.float32)
    del buf


def assert_tensor_close(
    ref: torch.Tensor,
    got: torch.Tensor,
    *,
    name: str,
    max_rel_l2: float = 5e-3,
    min_cos: float = 0.9999,
) -> None:
    ref_f = ref.detach().float()
    got_f = got.detach().float()
    assert ref_f.shape == got_f.shape, f"{name}: shape mismatch {ref_f.shape} vs {got_f.shape}"
    assert torch.isfinite(ref_f).all(), f"{name}: ref has NaN/Inf"
    assert torch.isfinite(got_f).all(), f"{name}: got has NaN/Inf"
    diff_norm = (got_f - ref_f).norm().item()
    ref_norm = ref_f.norm().item()
    rel_l2 = diff_norm / max(ref_norm, 1e-12)
    if ref_norm > 1e-8:
        cos = torch.nn.functional.cosine_similarity(
            ref_f.reshape(1, -1), got_f.reshape(1, -1), dim=-1
        ).item()
    else:
        cos = 1.0
    assert rel_l2 <= max_rel_l2 and cos >= min_cos, (
        f"{name}: mismatch rel_l2={rel_l2:.6f} (limit {max_rel_l2}), "
        f"cos={cos:.6f} (limit {min_cos}), max_abs={(got_f - ref_f).abs().max().item():.6e}"
    )


def _load_fwd_intra_tl_module_directly():
    repo_root = Path(__file__).resolve().parents[1]
    tl_mod_path = (
        repo_root / "speed" / "overlays" / "fla" / "fla" / "ops" / "gdn2" / "fwd_intra_wy_tilelang.py"
    )
    spec = importlib.util.spec_from_file_location("_test_fwd_intra_wy_tilelang", str(tl_mod_path))
    assert spec is not None and spec.loader is not None
    tl_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tl_mod)
    return repo_root, tl_mod_path, tl_mod


def test_gate0_wave23_fwd_intra_wy_tilelang_contract() -> None:
    """Gate 0 CPU contract for Wave 23 TileLang forward intra+WY kernel:
    1. Direct lazy import via importlib works without triton or tilelang installed.
    2. No ``from __future__ import annotations`` in fwd_intra_wy_tilelang.py.
    3. Env validator defaults to ('0', False) and fails closed on invalid/conflicting values.
    4. BV/warps resolver maps Option C (64, 16) and smaller K/V shapes (bv, 8) deterministically.
    5. can_use_tilelang_fwd_intra_wy fails closed under REQUIRE=1 on CPU / ineligible tensors.
    6. speed/overlays/fla and fla/ mirrors are byte-identical for fwd_intra_wy_tilelang.py & chunk_intra.py.
    7. chunk_intra.py defines fwd_intra_wy_tilelang_hits & fwd_intra_wy_tilelang_fallbacks in _GDN2_INTRA_STATS.
    """
    repo_root, tl_mod_path, tl_mod = _load_fwd_intra_tl_module_directly()
    src_text = tl_mod_path.read_text(encoding="utf-8")
    assert "from __future__ import annotations" not in src_text, (
        "fwd_intra_wy_tilelang.py must NOT use 'from __future__ import annotations'"
    )

    chunk_intra_path = (
        repo_root / "speed" / "overlays" / "fla" / "fla" / "ops" / "gdn2" / "chunk_intra.py"
    )
    ci_text = chunk_intra_path.read_text(encoding="utf-8")
    assert '"fwd_intra_wy_tilelang_hits": 0' in ci_text
    assert '"fwd_intra_wy_tilelang_fallbacks": 0' in ci_text

    validate_env = tl_mod.validate_tilelang_fwd_intra_wy_env
    resolve_bv_warps = tl_mod.resolve_tilelang_fwd_intra_wy_bv_warps
    can_use = tl_mod.can_use_tilelang_fwd_intra_wy

    env_keys = ("GDN2_TILELANG_FWD_INTRA_WY", "GDN2_REQUIRE_TILELANG_FWD_INTRA_WY")
    env_snapshot = {k: os.environ.get(k) for k in env_keys}
    try:
        for k in env_keys:
            os.environ.pop(k, None)

        assert validate_env() == ("0", False)

        for valid_mode in ("auto", "0", "1"):
            os.environ["GDN2_TILELANG_FWD_INTRA_WY"] = valid_mode
            os.environ["GDN2_REQUIRE_TILELANG_FWD_INTRA_WY"] = "0"
            assert validate_env() == (valid_mode, False)

        os.environ["GDN2_TILELANG_FWD_INTRA_WY"] = "1"
        os.environ["GDN2_REQUIRE_TILELANG_FWD_INTRA_WY"] = "1"
        assert validate_env() == ("1", True)

        for bad_env in (
            {"GDN2_TILELANG_FWD_INTRA_WY": "maybe"},
            {"GDN2_REQUIRE_TILELANG_FWD_INTRA_WY": "2"},
            {"GDN2_TILELANG_FWD_INTRA_WY": "0", "GDN2_REQUIRE_TILELANG_FWD_INTRA_WY": "1"},
        ):
            os.environ["GDN2_TILELANG_FWD_INTRA_WY"] = "auto"
            os.environ["GDN2_REQUIRE_TILELANG_FWD_INTRA_WY"] = "0"
            os.environ.update(bad_env)
            raised = False
            try:
                validate_env()
            except RuntimeError:
                raised = True
            assert raised, f"Expected fail-closed RuntimeError for {bad_env}"

        assert resolve_bv_warps(64, 128) == (64, 16)
        assert resolve_bv_warps(64, 64) == (64, 16)
        assert resolve_bv_warps(32, 64) == (64, 8)
        assert resolve_bv_warps(64, 32) == (32, 8)
        assert resolve_bv_warps(32, 32) == (32, 8)

        # CPU eligibility & fail-closed REQUIRE=1 check
        q_cpu = torch.zeros((1, 64, 2, 64), dtype=torch.bfloat16)
        v_cpu = torch.zeros((1, 64, 2, 64), dtype=torch.bfloat16)
        alog_cpu = torch.zeros((2,), dtype=torch.float32)

        os.environ["GDN2_TILELANG_FWD_INTRA_WY"] = "0"
        os.environ["GDN2_REQUIRE_TILELANG_FWD_INTRA_WY"] = "0"
        ok, reason = can_use(
            q=q_cpu, k=q_cpu, v=v_cpu, g_org=q_cpu, b=q_cpu, w_gate=v_cpu,
            A_log=alog_cpu, dt_bias=None, cu_seqlens=None, chunk_indices=None,
            BT=64, BC=16, K=64, V=64, safe_gate=True,
        )
        assert not ok and reason == "disabled", (ok, reason)

        os.environ["GDN2_TILELANG_FWD_INTRA_WY"] = "auto"
        os.environ["GDN2_REQUIRE_TILELANG_FWD_INTRA_WY"] = "0"
        ok, reason = can_use(
            q=q_cpu, k=q_cpu, v=v_cpu, g_org=q_cpu, b=q_cpu, w_gate=v_cpu,
            A_log=alog_cpu, dt_bias=None, cu_seqlens=None, chunk_indices=None,
            BT=64, BC=16, K=64, V=64, safe_gate=True,
        )
        assert not ok, (ok, reason)

        os.environ["GDN2_TILELANG_FWD_INTRA_WY"] = "1"
        os.environ["GDN2_REQUIRE_TILELANG_FWD_INTRA_WY"] = "1"
        raised = False
        try:
            can_use(
                q=q_cpu, k=q_cpu, v=v_cpu, g_org=q_cpu, b=q_cpu, w_gate=v_cpu,
                A_log=alog_cpu, dt_bias=None, cu_seqlens=None, chunk_indices=None,
                BT=64, BC=16, K=64, V=64, safe_gate=True,
            )
        except RuntimeError:
            raised = True
        assert raised, "Expected fail-closed RuntimeError under REQUIRE=1 on CPU"

        # Mirror byte-identity check
        for rel in ("fwd_intra_wy_tilelang.py", "chunk_intra.py"):
            p_ov = repo_root / "speed" / "overlays" / "fla" / "fla" / "ops" / "gdn2" / rel
            p_fl = repo_root / "fla" / "fla" / "ops" / "gdn2" / rel
            assert p_ov.is_file() and p_fl.is_file(), (p_ov, p_fl)
            assert filecmp.cmp(str(p_ov), str(p_fl), shallow=False), (
                f"Mirror drift between {p_ov} and {p_fl}"
            )

        print("[Gate 0 Wave23 TileLang Fwd Intra+WY] PASS: lazy import, fail-closed env, resolver & mirror sync")
    finally:
        for ek, ev in env_snapshot.items():
            if ev is None:
                os.environ.pop(ek, None)
            else:
                os.environ[ek] = ev


def test_gate1_gpu_wave23_fwd_intra_wy_tilelang_parity_and_resources() -> None:
    """Gate 1 + Gate 3 GPU verification for Wave 23 TileLang forward intra+WY kernel:
    1. Parity vs Triton persistent/Cand4B (GDN2_TILELANG_FWD_INTRA_WY=0 vs =1) across:
       - Option C (1, 512, 20, 64, 128) store_akk=True, bw_sigmoid=True, b_scale=2.0, 4D A_log, dt_bias
       - Option C (1, 512, 20, 64, 128) store_akk=False (skip_akk), bw_sigmoid=True, b_scale=2.0, 4D A_log
       - Option C (1, 512, 20, 64, 128) store_akk=True, bw_sigmoid=False, b_scale=1.0, 1D A_log
       - Ragged tail (2, 197, 4, 64, 128) lower_bound=None (softplus), dt_bias=None, store_akk=True & False
       - K=32, V=64 (1, 128, 4, 32, 64) lower_bound=-5.0, dt_bias, bw_sigmoid=True, store_akk=True
    2. Poisoned CUDA allocator check on every run.
    3. Gate 3A CUDA profiler launch proof (chunk_gdn2_fwd_kernel_intra_wy_tl runs;
       chunk_gdn2_fwd_kernel_intra_wy_persistent does NOT run).
    4. Gate 3B cuobjdump -res-usage check asserting LOCAL == 0, REG <= 128, 0 < SHARED_TOTAL <= 101376.
    5. Gate 3C fail-closed GDN2_REQUIRE_TILELANG_FWD_INTRA_WY=1 on safe_gate=False & non-contiguous b.
    """
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        print("[Gate 1/3 Wave23 TileLang Fwd Intra+WY] SKIP (no CUDA BF16)")
        return

    from fla.ops.gdn2.chunk_intra import chunk_gdn2_fwd_intra, get_gdn2_intra_stats
    from fla.ops.gdn2.fwd_intra_wy_tilelang import (
        get_compiled_tilelang_fwd_intra_wy_kernel,
        inspect_tilelang_fwd_intra_wy_resources,
        is_tilelang_available,
    )

    if not is_tilelang_available():
        if os.environ.get("GDN2_REQUIRE_TILELANG_FWD_INTRA_WY", "0") == "1":
            raise RuntimeError("GDN2_REQUIRE_TILELANG_FWD_INTRA_WY=1 but tilelang is not installed")
        print("[Gate 1/3 Wave23 TileLang Fwd Intra+WY] SKIP (tilelang not installed)")
        return

    dev = torch.device("cuda")
    dtype = torch.bfloat16
    env_keys = (
        "GDN2_TILELANG_FWD_INTRA_WY",
        "GDN2_REQUIRE_TILELANG_FWD_INTRA_WY",
        "GDN2_FWD_INTRA_PERSISTENT_G",
        "GDN2_FUSED_FWD_INTRA",
        "GDN2_FUSED_FWD_INTRA_WY",
        "GDN2_INTRA_BF16_DOT",
    )
    prev_env = {k: os.environ.get(k) for k in env_keys}
    try:
        os.environ["GDN2_FWD_INTRA_PERSISTENT_G"] = "1"
        os.environ["GDN2_FUSED_FWD_INTRA"] = "1"
        os.environ["GDN2_FUSED_FWD_INTRA_WY"] = "1"
        os.environ["GDN2_INTRA_BF16_DOT"] = "1"

        def _l2n(x: torch.Tensor) -> torch.Tensor:
            xf = x.float()
            return (xf * torch.rsqrt((xf * xf).sum(dim=-1, keepdim=True) + 1e-6)).to(dtype).contiguous()

        def _mask_aqk_tril(aqk: torch.Tensor, BT: int = 64) -> torch.Tensor:
            B_a, T_a, H_a, _ = aqk.shape
            row_idx = torch.arange(T_a, device=aqk.device) % BT
            col_idx = torch.arange(BT, device=aqk.device)
            tril = row_idx[:, None] >= col_idx[None, :]
            return torch.where(tril[None, :, None, :], aqk, torch.zeros_like(aqk))

        cases = [
            dict(name="optc_store_akk_bwsig_4dAlog", B=1, T=512, H=20, K=64, V=128, lb=-5.0, has_bias=True, bw_sig=True, b_scale=2.0, alog_4d=True, store_akk=True, seed=2301),
            dict(name="optc_skip_akk_bwsig_4dAlog", B=1, T=512, H=20, K=64, V=128, lb=-5.0, has_bias=True, bw_sig=True, b_scale=2.0, alog_4d=True, store_akk=False, seed=2302),
            dict(name="optc_store_akk_nobwsig", B=1, T=512, H=20, K=64, V=128, lb=-5.0, has_bias=True, bw_sig=False, b_scale=1.0, alog_4d=False, store_akk=True, seed=2303),
            dict(name="tail_b2_t197_softplus_nobias_store", B=2, T=197, H=4, K=64, V=128, lb=None, has_bias=False, bw_sig=True, b_scale=1.0, alog_4d=False, store_akk=True, seed=2304),
            dict(name="tail_b2_t197_softplus_nobias_skip", B=2, T=197, H=4, K=64, V=128, lb=None, has_bias=False, bw_sig=True, b_scale=1.0, alog_4d=False, store_akk=False, seed=2305),
            dict(name="k32_v64_lb_bias_store", B=1, T=128, H=4, K=32, V=64, lb=-5.0, has_bias=True, bw_sig=True, b_scale=1.0, alog_4d=False, store_akk=True, seed=2306),
        ]

        optc_saved = None
        for c in cases:
            torch.manual_seed(c["seed"])
            B_c, T_c, H_c, K_c, V_c = c["B"], c["T"], c["H"], c["K"], c["V"]
            q = _l2n(torch.randn((B_c, T_c, H_c, K_c), device=dev, dtype=torch.float32))
            k = _l2n(torch.randn((B_c, T_c, H_c, K_c), device=dev, dtype=torch.float32))
            v = (0.3 * torch.randn((B_c, T_c, H_c, V_c), device=dev, dtype=dtype)).contiguous()
            b = (0.4 * torch.randn((B_c, T_c, H_c, K_c), device=dev, dtype=dtype)).contiguous()
            w_g = (0.4 * torch.randn((B_c, T_c, H_c, V_c), device=dev, dtype=dtype)).contiguous()
            if not c["bw_sig"]:
                b = (c["b_scale"] * torch.sigmoid(b.float())).to(dtype).contiguous()
                w_g = torch.sigmoid(w_g.float()).to(dtype).contiguous()
            g_org = (0.5 * torch.randn((B_c, T_c, H_c, K_c), device=dev, dtype=dtype)).contiguous()
            A_log = (
                torch.randn((1, 1, H_c, 1) if c["alog_4d"] else (H_c,), device=dev, dtype=torch.float32)
                * 0.3
            )
            dt_bias = (
                torch.randn((H_c * K_c,), device=dev, dtype=torch.float32) * 0.5
                if c["has_bias"]
                else None
            )
            scale = K_c ** -0.5

            def _run(use_tl: bool):
                os.environ["GDN2_TILELANG_FWD_INTRA_WY"] = "1" if use_tl else "0"
                os.environ["GDN2_REQUIRE_TILELANG_FWD_INTRA_WY"] = "1" if use_tl else "0"
                poison_cuda_allocator()
                get_gdn2_intra_stats(reset=True)
                outs = chunk_gdn2_fwd_intra(
                    q=q, k=k, v=v, gk=None, b=b, w_gate=w_g, scale=scale,
                    cu_seqlens=None, chunk_size=64, chunk_indices=None,
                    safe_gate=True, lower_bound=c["lb"],
                    g_org=g_org, A_log=A_log, dt_bias=dt_bias,
                    use_gate_in_kernel=True,
                    use_bw_sigmoid_in_kernel=c["bw_sig"],
                    b_scale=c["b_scale"],
                    return_g_cumsum=True,
                    store_akk=c["store_akk"],
                    return_g_last_only=True,
                )
                torch.cuda.synchronize()
                return outs, get_gdn2_intra_stats()

            ref_outs, st_ref = _run(False)
            tl_outs, st_tl = _run(True)

            assert st_ref["fwd_intra_wy_tilelang_hits"] == 0, (c["name"], st_ref)
            assert st_ref["fwd_intra_wy_tilelang_fallbacks"] == 1, (c["name"], st_ref)
            assert st_tl["fwd_intra_wy_tilelang_hits"] == 1, (c["name"], st_tl)
            assert st_tl["fwd_intra_wy_tilelang_fallbacks"] == 0, (c["name"], st_tl)
            assert st_tl["fwd_intra_persistent_g_hits"] == 1, (c["name"], st_tl)
            assert st_tl["fwd_intra_fused_hits"] == 1, (c["name"], st_tl)
            assert st_tl["fwd_intra_wy_fused_hits"] == 1, (c["name"], st_tl)
            assert st_tl["fwd_bf16_dot_hits"] == 1, (c["name"], st_tl)
            assert st_tl["fwd_intra_pers_bk64_hits"] == (1 if K_c == 64 else 0), (c["name"], st_tl)
            assert st_tl["fwd_intra_persistent_g_skip_akk_hits"] == (0 if c["store_akk"] else 1), (c["name"], st_tl)
            assert st_tl["fwd_bw_sigmoid_fused_hits"] == (1 if c["bw_sig"] else 0), (c["name"], st_tl)

            w_r, u_r, qg_r, kg_r, aqk_r, akk_r, gl_r = ref_outs
            w_t, u_t, qg_t, kg_t, aqk_t, akk_t, gl_t = tl_outs

            assert_tensor_close(w_r, w_t, name=f"w23.{c['name']}.w_wy", max_rel_l2=5e-3)
            assert_tensor_close(u_r, u_t, name=f"w23.{c['name']}.u_wy", max_rel_l2=5e-3)
            assert_tensor_close(qg_r, qg_t, name=f"w23.{c['name']}.qg", max_rel_l2=5e-3)
            assert_tensor_close(kg_r, kg_t, name=f"w23.{c['name']}.kg", max_rel_l2=5e-3)
            assert_tensor_close(
                _mask_aqk_tril(aqk_r),
                _mask_aqk_tril(aqk_t),
                name=f"w23.{c['name']}.Aqk_tril",
                max_rel_l2=5e-3,
            )
            assert_tensor_close(gl_r, gl_t, name=f"w23.{c['name']}.g_last", max_rel_l2=1e-4)

            if c["store_akk"]:
                assert akk_r is not None and akk_t is not None
                assert_tensor_close(akk_r, akk_t, name=f"w23.{c['name']}.Akk", max_rel_l2=5e-3)
            else:
                assert akk_r is None and akk_t is None, f"{c['name']}: expected Akk is None"

            if c["name"] == "optc_store_akk_bwsig_4dAlog":
                optc_saved = (q, k, v, b, w_g, g_org, A_log, dt_bias, scale, c["lb"], c["bw_sig"], c["b_scale"])

        # Gate 3A: CUDA profiler launch check for both store_akk=True and store_akk=False
        assert optc_saved is not None
        q, k, v, b, w_g, g_org, A_log, dt_bias, scale, lb, bw_sig, b_sc = optc_saved
        os.environ["GDN2_TILELANG_FWD_INTRA_WY"] = "1"
        os.environ["GDN2_REQUIRE_TILELANG_FWD_INTRA_WY"] = "1"
        for s_akk in (True, False):
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
                chunk_gdn2_fwd_intra(
                    q=q, k=k, v=v, gk=None, b=b, w_gate=w_g, scale=scale,
                    cu_seqlens=None, chunk_size=64, chunk_indices=None,
                    safe_gate=True, lower_bound=lb,
                    g_org=g_org, A_log=A_log, dt_bias=dt_bias,
                    use_gate_in_kernel=True,
                    use_bw_sigmoid_in_kernel=bw_sig,
                    b_scale=b_sc,
                    return_g_cumsum=True,
                    store_akk=s_akk,
                    return_g_last_only=True,
                )
                torch.cuda.synchronize()
            ev_names = [e.key for e in prof.key_averages() if e.count > 0]
            assert any("chunk_gdn2_fwd_kernel_intra_wy_tl" in n for n in ev_names), (
                f"Missing TileLang fwd kernel in profiler (store_akk={s_akk}): {ev_names}"
            )
            assert not any("chunk_gdn2_fwd_kernel_intra_wy_persistent" in n for n in ev_names), (
                f"Legacy persistent Triton kernel still launched (store_akk={s_akk}): {ev_names}"
            )

        # Gate 3B: cuobjdump -res-usage audit on compiled Option C kernels
        res_summaries = []
        for s_akk in (True, False):
            k_obj = get_compiled_tilelang_fwd_intra_wy_kernel(
                H=20, K=64, V=128, BT=64,
                a_log_dtype=torch.float32, dt_bias_dtype=torch.float32,
                has_bias=True, use_lower_bound=True, fuse_bw_sigmoid=True,
                store_akk=s_akk, is_even_t=True,
            )
            res = inspect_tilelang_fwd_intra_wy_resources(k_obj)
            summary = (
                f"store_akk={s_akk}: REG={res['REG']}, SHARED={res['SHARED']}B, "
                f"DYN_SHARED={res['DYN_SHARED']}B, SHARED_TOTAL={res['SHARED_TOTAL']}B, "
                f"LOCAL={res['LOCAL']}B"
            )
            assert res["LOCAL"] == 0, f"Wave23 fwd kernel spilled local memory: {summary}"
            assert res["REG"] <= 128, f"Wave23 fwd kernel exceeded 128-reg ceiling: {summary}"
            assert 0 < res["SHARED_TOTAL"] <= 101376, f"Wave23 fwd kernel SMEM out of (0, 99 KiB]: {summary}"
            res_summaries.append(summary)

        # Gate 3C: Fail-closed REQUIRE=1 checks (safe_gate=False & non-contiguous b)
        os.environ["GDN2_TILELANG_FWD_INTRA_WY"] = "1"
        os.environ["GDN2_REQUIRE_TILELANG_FWD_INTRA_WY"] = "1"
        for label, call_kw in (
            ("safe_gate=False", dict(safe_gate=False, b=b)),
            (
                "non_contiguous_b",
                dict(
                    safe_gate=True,
                    b=torch.cat([b, b], dim=2)[:, :, : b.shape[2], :],
                ),
            ),
        ):
            raised = False
            try:
                chunk_gdn2_fwd_intra(
                    q=q, k=k, v=v, gk=None, w_gate=w_g, scale=scale,
                    cu_seqlens=None, chunk_size=64, chunk_indices=None,
                    lower_bound=lb, g_org=g_org, A_log=A_log, dt_bias=dt_bias,
                    use_gate_in_kernel=True, use_bw_sigmoid_in_kernel=bw_sig,
                    b_scale=b_sc, return_g_cumsum=True, store_akk=True,
                    return_g_last_only=True,
                    **call_kw,
                )
            except RuntimeError:
                raised = True
            assert raised, f"Expected fail-closed RuntimeError for {label}"

        print(
            "[Gate 1/3 Wave23 TileLang Fwd Intra+WY] PASS: 6/6 parity cases + profiler + fail-closed | "
            + " ; ".join(res_summaries)
        )
    finally:
        for ek, ev in prev_env.items():
            if ev is None:
                os.environ.pop(ek, None)
            else:
                os.environ[ek] = ev


if __name__ == "__main__":
    test_gate0_wave23_fwd_intra_wy_tilelang_contract()
    test_gate1_gpu_wave23_fwd_intra_wy_tilelang_parity_and_resources()
