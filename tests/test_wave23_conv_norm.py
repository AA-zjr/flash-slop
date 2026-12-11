"""Wave 23 Priority 3 standalone CPU Gate 0 + GPU Gate 1/3 test suite for TileLang conv-norm."""

from __future__ import annotations

import ast
import importlib.util
import os
import sys
from pathlib import Path
from typing import Dict

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _load_conv_norm_tilelang_direct():
    """Import conv_norm_tilelang.py directly without triggering triton package imports."""
    mod_path = REPO_ROOT / "speed" / "gdn2" / "triton" / "conv_norm_tilelang.py"
    spec = importlib.util.spec_from_file_location("_wave23_conv_norm_tl_direct", str(mod_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _poison_cuda_allocator(mb: int = 32) -> None:
    if not torch.cuda.is_available():
        return
    elems = (mb * 1024 * 1024) // 4
    buf = torch.full((elems,), float("nan"), device="cuda", dtype=torch.float32)
    del buf
    torch.cuda.synchronize()


def _assert_tensor_close(
    ref: torch.Tensor,
    got: torch.Tensor,
    *,
    name: str,
    max_rel_l2: float = 1.5e-2,
    min_cos: float = 0.9998,
    max_abs: float | None = None,
) -> None:
    assert ref.shape == got.shape, f"{name}: shape mismatch {ref.shape} vs {got.shape}"
    r = ref.detach().float()
    g = got.detach().float()
    assert torch.isfinite(g).all(), f"{name}: non-finite values detected in output"
    diff = g - r
    ref_norm = r.norm().item()
    diff_norm = diff.norm().item()
    rel_l2 = diff_norm / max(ref_norm, 1e-12)
    if ref_norm > 1e-8 and g.norm().item() > 1e-8:
        cos = F.cosine_similarity(r.reshape(1, -1), g.reshape(1, -1)).item()
    else:
        cos = 1.0
    abs_err = diff.abs().max().item()
    assert rel_l2 <= max_rel_l2, f"{name}: rel_l2={rel_l2:.6e} > {max_rel_l2} (max_abs={abs_err:.6e})"
    assert cos >= min_cos, f"{name}: cos={cos:.6f} < {min_cos} (rel_l2={rel_l2:.6e})"
    if max_abs is not None:
        assert abs_err <= max_abs, f"{name}: max_abs={abs_err:.6e} > {max_abs}"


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
    if prefix is not None:
        x_cat = torch.cat([prefix.float(), xf], dim=1)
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
    return q.to(x.dtype), k.to(x.dtype), v.to(x.dtype)


def _check_no_serial_inside_parallel(py_path: Path) -> None:
    """AST static check: T.serial must never be nested inside T.Parallel."""
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))

    def _call_name(node: ast.AST) -> str:
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if isinstance(node.func.value, ast.Name):
                return f"{node.func.value.id}.{node.func.attr}"
        return ""

    violations: list[int] = []

    def _walk(node: ast.AST, in_parallel: bool) -> None:
        if isinstance(node, ast.For):
            cname = _call_name(node.iter)
            if cname == "T.serial" and in_parallel:
                violations.append(node.lineno)
            next_in_par = in_parallel or (cname == "T.Parallel")
            for child in ast.iter_child_nodes(node):
                _walk(child, next_in_par)
            return
        for child in ast.iter_child_nodes(node):
            _walk(child, in_parallel)

    _walk(tree, False)
    assert not violations, f"Found T.serial nested inside T.Parallel at lines {violations} in {py_path}"


def test_gate0_cpu_contract_and_static_audit() -> None:
    """Gate 0 (CPU-only): lazy import, TileLang 0.1.16 rules, env validation, stats & legacy invariants."""
    tl_path = REPO_ROOT / "speed" / "gdn2" / "triton" / "conv_norm_tilelang.py"
    fused_path = REPO_ROOT / "speed" / "gdn2" / "triton" / "fused_conv_norm.py"

    tl_src = tl_path.read_text(encoding="utf-8")
    fused_src = fused_path.read_text(encoding="utf-8")

    # 1. TileLang 0.1.16 mandatory static checks
    tl_tree = ast.parse(tl_src, filename=str(tl_path))
    has_future_annotations = any(
        isinstance(n, ast.ImportFrom)
        and n.module == "__future__"
        and any(a.name == "annotations" for a in n.names)
        for n in ast.walk(tl_tree)
    )
    assert not has_future_annotations and "from __future__ import annotations" not in tl_src, (
        "conv_norm_tilelang.py MUST NOT use 'from __future__ import annotations'"
    )
    assert "def qkv_conv_silu_l2norm_w4_fwd_tl(" in tl_src
    assert "def qkv_conv_silu_l2norm_w4_bwd_tl(" in tl_src
    assert "--maxrregcount=128" in tl_src
    assert "e_machine == 190" in tl_src
    assert "def inspect_tilelang_conv_norm_resources(" in tl_src
    _check_no_serial_inside_parallel(tl_path)

    # 2. Hard contract invariants on existing Triton path in fused_conv_norm.py
    assert "bt = 1 if T == 1 else 16" in fused_src
    assert "bt_dx = 1 if T == 1 else 16" in fused_src
    assert "bt = 1 if T == 1 else 32" not in fused_src
    assert "bt_dx = 1 if T == 1 else 32" not in fused_src

    # Verify _FUSED_CONV_NORM_STATS keeps exact legacy 5-key set (parsed from AST, no triton needed)
    fused_tree = ast.parse(fused_src, filename=str(fused_path))
    legacy_keys = None
    for node in fused_tree.body:
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            if node.target.id == "_FUSED_CONV_NORM_STATS" and isinstance(node.value, ast.Dict):
                legacy_keys = [k.value for k in node.value.keys if isinstance(k, ast.Constant)]
    expected_legacy_keys = [
        "fwd_hits",
        "bwd_hits",
        "bwd_single_pass_hits",
        "bwd_legacy_2pass_hits",
        "last_fallback_reason",
    ]
    assert legacy_keys == expected_legacy_keys, (
        f"_FUSED_CONV_NORM_STATS keys changed! Got {legacy_keys}, expected {expected_legacy_keys}"
    )

    # 3. Direct CPU lazy import without requiring triton or tilelang
    mod = _load_conv_norm_tilelang_direct()

    # 4. Stats isolation & reset behavior
    mod.get_tilelang_conv_norm_stats(reset=True)
    st0 = mod.get_tilelang_conv_norm_stats()
    assert list(st0.keys()) == [
        "fwd_hits",
        "fwd_fallbacks",
        "bwd_hits",
        "bwd_fallbacks",
        "last_fallback_reason",
    ], f"Unexpected TileLang conv-norm stats keys: {st0}"
    assert st0["fwd_hits"] == 0 and st0["bwd_hits"] == 0 and st0["last_fallback_reason"] is None
    mod.record_tilelang_conv_norm_hit("fwd")
    mod.record_tilelang_conv_norm_hit("bwd")
    mod.record_tilelang_conv_norm_fallback("fwd", "test_reason")
    st1 = mod.get_tilelang_conv_norm_stats(reset=True)
    assert st1["fwd_hits"] == 1 and st1["bwd_hits"] == 1 and st1["fwd_fallbacks"] == 1
    assert st1["last_fallback_reason"] == "test_reason"
    st2 = mod.get_tilelang_conv_norm_stats()
    assert st2["fwd_hits"] == 0 and st2["bwd_hits"] == 0 and st2["fwd_fallbacks"] == 0

    # 5. Fail-closed env validator (full os.environ snapshot/restore)
    env_snap = os.environ.copy()
    try:
        os.environ.pop("GDN2_TILELANG_CONV_NORM", None)
        os.environ.pop("GDN2_REQUIRE_TILELANG_CONV_NORM", None)
        assert mod.validate_tilelang_conv_norm_env() == ("auto", False)

        for m in ("auto", "0", "1"):
            os.environ["GDN2_TILELANG_CONV_NORM"] = m
            os.environ["GDN2_REQUIRE_TILELANG_CONV_NORM"] = "0"
            assert mod.validate_tilelang_conv_norm_env() == (m, False)

        os.environ["GDN2_TILELANG_CONV_NORM"] = "1"
        os.environ["GDN2_REQUIRE_TILELANG_CONV_NORM"] = "1"
        assert mod.validate_tilelang_conv_norm_env() == ("1", True)

        for bad_mode in ("yes", "true", "2", ""):
            os.environ["GDN2_TILELANG_CONV_NORM"] = bad_mode
            os.environ["GDN2_REQUIRE_TILELANG_CONV_NORM"] = "0"
            raised = False
            try:
                mod.validate_tilelang_conv_norm_env()
            except RuntimeError:
                raised = True
            assert raised, f"Expected RuntimeError for GDN2_TILELANG_CONV_NORM={bad_mode!r}"

        os.environ["GDN2_TILELANG_CONV_NORM"] = "auto"
        for bad_req in ("2", "true", ""):
            os.environ["GDN2_REQUIRE_TILELANG_CONV_NORM"] = bad_req
            raised = False
            try:
                mod.validate_tilelang_conv_norm_env()
            except RuntimeError:
                raised = True
            assert raised, f"Expected RuntimeError for GDN2_REQUIRE_TILELANG_CONV_NORM={bad_req!r}"

        # Conflict: REQUIRE=1 + MODE=0 must fail closed
        os.environ["GDN2_TILELANG_CONV_NORM"] = "0"
        os.environ["GDN2_REQUIRE_TILELANG_CONV_NORM"] = "1"
        raised = False
        try:
            mod.validate_tilelang_conv_norm_env()
        except RuntimeError:
            raised = True
        assert raised, "Expected RuntimeError for REQUIRE=1 with MODE=0"

        # 6. Eligibility & fail-closed checks on CPU tensors
        B, T, H, HV, K, V = 1, 128, 20, 20, 64, 128
        C = 2 * H * K + HV * V
        x_cpu = torch.randn((B, T, C), dtype=torch.bfloat16)
        w_cpu = torch.randn((C, 4), dtype=torch.bfloat16)
        b_cpu = torch.randn((C,), dtype=torch.bfloat16)
        pre_cpu = torch.randn((B, 3, C), dtype=torch.bfloat16)

        os.environ["GDN2_TILELANG_CONV_NORM"] = "0"
        os.environ["GDN2_REQUIRE_TILELANG_CONV_NORM"] = "0"
        ok, reason = mod.can_use_tilelang_conv_norm(
            x=x_cpu, weight=w_cpu, bias=b_cpu, prefix=pre_cpu,
            num_heads=H, num_v_heads=HV, head_k_dim=K, head_v_dim=V,
        )
        assert not ok and reason == "disabled", (ok, reason)

        # Ineligible on CPU (or tilelang unavailable) must return False when REQUIRE=0 and raise when REQUIRE=1
        os.environ["GDN2_TILELANG_CONV_NORM"] = "1"
        os.environ["GDN2_REQUIRE_TILELANG_CONV_NORM"] = "0"
        ok, reason = mod.can_use_tilelang_conv_norm(
            x=x_cpu, weight=w_cpu, bias=b_cpu, prefix=pre_cpu,
            num_heads=H, num_v_heads=HV, head_k_dim=K, head_v_dim=V,
        )
        assert not ok and reason != "ok", (ok, reason)

        os.environ["GDN2_REQUIRE_TILELANG_CONV_NORM"] = "1"
        raised = False
        try:
            mod.can_use_tilelang_conv_norm(
                x=x_cpu, weight=w_cpu, bias=b_cpu, prefix=pre_cpu,
                num_heads=H, num_v_heads=HV, head_k_dim=K, head_v_dim=V,
            )
        except RuntimeError as exc:
            assert "GDN2_REQUIRE_TILELANG_CONV_NORM=1" in str(exc)
            raised = True
        assert raised, "Expected fail-closed RuntimeError when REQUIRE=1 on ineligible CPU call"
    finally:
        os.environ.clear()
        os.environ.update(env_snap)

    print("[Gate 0 Wave23 ConvNorm] PASS: static audit, TileLang 0.1.16 rules, env fail-closed, stats isolation")


def test_gate1_and_gate3_gpu_conv_norm_tilelang() -> None:
    """Gate 1/3 (GPU): exact parity vs Triton & FP32 ref, poison_cuda_allocator, cuobjdump resource & profiler audit."""
    if not torch.cuda.is_available():
        print("[Gate 1/3 Wave23 ConvNorm] SKIP (no CUDA)")
        return

    from speed.gdn2.triton.conv_norm_tilelang import (
        get_compiled_tilelang_conv_norm_bwd_kernel,
        get_compiled_tilelang_conv_norm_fwd_kernel,
        get_tilelang_conv_norm_stats,
        inspect_tilelang_conv_norm_resources,
        is_tilelang_available,
    )
    from speed.gdn2.triton.fused_conv_norm import (
        fused_qkv_conv_silu_l2norm,
        get_fused_conv_norm_stats,
    )

    if not is_tilelang_available():
        print("[Gate 1/3 Wave23 ConvNorm] SKIP (tilelang unavailable)")
        return

    device = torch.device("cuda")
    dtype = torch.bfloat16
    env_snap = os.environ.copy()

    try:
        os.environ["GDN2_FUSED_CONV_BWD"] = "1"
        os.environ["GDN2_CONV_PACK_QK2"] = "1"

        cases = [
            # (tag, B, T, H, HV, K, V, has_prefix, has_bias, w_dtype)
            ("optC_pre1_bias1", 1, 512, 20, 20, 64, 128, True, True, torch.bfloat16),
            ("optC_pre0_bias1", 1, 512, 20, 20, 64, 128, False, True, torch.bfloat16),
            ("optC_pre1_bias0", 1, 512, 20, 20, 64, 128, True, False, torch.bfloat16),
            ("optC_pre0_bias0", 1, 512, 20, 20, 64, 128, False, False, torch.bfloat16),
            ("ragged_T197", 2, 197, 20, 20, 64, 128, True, True, torch.bfloat16),
            ("ragged_T257_cross_group", 1, 257, 8, 8, 64, 128, True, True, torch.bfloat16),
            ("K128_bf16", 2, 320, 8, 8, 128, 128, True, True, torch.bfloat16),
            ("K128_fp32_wb", 1, 256, 8, 8, 128, 128, True, True, torch.float32),
        ]

        torch.manual_seed(2303)
        for tag, B, T, H, HV, K, V, has_pre, has_bias, wb_dtype in cases:
            _poison_cuda_allocator()
            C = 2 * H * K + HV * V
            x0 = torch.randn((B, T, C), device=device, dtype=dtype) * 0.4
            w0 = torch.randn((C, 4), device=device, dtype=wb_dtype) * 0.3
            b0 = (torch.randn((C,), device=device, dtype=wb_dtype) * 0.1) if has_bias else None
            pre0 = (torch.randn((B, 3, C), device=device, dtype=dtype) * 0.4) if has_pre else None
            dq0 = torch.randn((B, T, H, K), device=device, dtype=dtype) * 0.5
            dk0 = torch.randn((B, T, H, K), device=device, dtype=dtype) * 0.5
            dv0 = torch.randn((B, T, HV, V), device=device, dtype=dtype) * 0.5

            # Golden FP32 PyTorch reference
            xr = x0.detach().clone().requires_grad_(True)
            wr = w0.detach().clone().requires_grad_(True)
            br = b0.detach().clone().requires_grad_(True) if has_bias else None
            qr, kr, vr = _golden_conv_silu_l2norm(xr, wr, br, pre0, H=H, HV=HV, K=K, V=V)
            torch.autograd.backward((qr, kr, vr), (dq0, dk0, dv0))

            # Triton reference (GDN2_TILELANG_CONV_NORM=0)
            os.environ["GDN2_TILELANG_CONV_NORM"] = "0"
            os.environ["GDN2_REQUIRE_TILELANG_CONV_NORM"] = "0"
            get_tilelang_conv_norm_stats(reset=True)
            x_tr = x0.detach().clone().requires_grad_(True)
            w_tr = w0.detach().clone().requires_grad_(True)
            b_tr = b0.detach().clone().requires_grad_(True) if has_bias else None
            q_tr, k_tr, v_tr = fused_qkv_conv_silu_l2norm(
                x_tr, w_tr, b_tr, num_heads=H, num_v_heads=HV, head_k_dim=K, head_v_dim=V, prefix=pre0
            )
            torch.autograd.backward((q_tr, k_tr, v_tr), (dq0, dk0, dv0))
            st_off = get_tilelang_conv_norm_stats()
            assert st_off["fwd_hits"] == 0 and st_off["bwd_hits"] == 0, st_off

            # TileLang path (GDN2_TILELANG_CONV_NORM=1 + GDN2_REQUIRE_TILELANG_CONV_NORM=1)
            _poison_cuda_allocator()
            os.environ["GDN2_TILELANG_CONV_NORM"] = "1"
            os.environ["GDN2_REQUIRE_TILELANG_CONV_NORM"] = "1"
            get_tilelang_conv_norm_stats(reset=True)
            get_fused_conv_norm_stats(reset=True)
            x_tl = x0.detach().clone().requires_grad_(True)
            w_tl = w0.detach().clone().requires_grad_(True)
            b_tl = b0.detach().clone().requires_grad_(True) if has_bias else None
            q_tl, k_tl, v_tl = fused_qkv_conv_silu_l2norm(
                x_tl, w_tl, b_tl, num_heads=H, num_v_heads=HV, head_k_dim=K, head_v_dim=V, prefix=pre0
            )
            torch.autograd.backward((q_tl, k_tl, v_tl), (dq0, dk0, dv0))

            st_tl = get_tilelang_conv_norm_stats()
            st_base = get_fused_conv_norm_stats()
            assert st_tl["fwd_hits"] == 1 and st_tl["bwd_hits"] == 1, f"{tag}: {st_tl}"
            assert st_tl["fwd_fallbacks"] == 0 and st_tl["bwd_fallbacks"] == 0, f"{tag}: {st_tl}"
            assert st_base["fwd_hits"] == 1 and st_base["bwd_hits"] == 1 and st_base["bwd_single_pass_hits"] == 1

            # Compare TileLang vs Golden FP32 ref AND vs Triton reference
            for nm, ref_t, tr_t, tl_t in (
                ("q", qr, q_tr, q_tl),
                ("k", kr, k_tr, k_tl),
                ("v", vr, v_tr, v_tl),
                ("dx", xr.grad, x_tr.grad, x_tl.grad),
                ("dw", wr.grad, w_tr.grad, w_tl.grad),
            ):
                _assert_tensor_close(ref_t, tl_t, name=f"{tag}.{nm}_vs_ref", max_rel_l2=1.5e-2, min_cos=0.9998)
                _assert_tensor_close(tr_t, tl_t, name=f"{tag}.{nm}_vs_triton", max_rel_l2=3e-3, min_cos=0.99999)
            if has_bias:
                _assert_tensor_close(br.grad, b_tl.grad, name=f"{tag}.db_vs_ref", max_rel_l2=1.5e-2, min_cos=0.9998)
                _assert_tensor_close(b_tr.grad, b_tl.grad, name=f"{tag}.db_vs_triton", max_rel_l2=3e-3, min_cos=0.99999)

        # Partial requires_grad checks (dx-only and dw+db-only) under REQUIRE=1
        os.environ["GDN2_TILELANG_CONV_NORM"] = "1"
        os.environ["GDN2_REQUIRE_TILELANG_CONV_NORM"] = "1"
        B, T, H, HV, K, V = 1, 128, 8, 8, 64, 128
        C = 2 * H * K + HV * V
        x0 = torch.randn((B, T, C), device=device, dtype=dtype) * 0.4
        w0 = torch.randn((C, 4), device=device, dtype=dtype) * 0.3
        b0 = torch.randn((C,), device=device, dtype=dtype) * 0.1
        pre0 = torch.randn((B, 3, C), device=device, dtype=dtype) * 0.4
        dq0 = torch.randn((B, T, H, K), device=device, dtype=dtype) * 0.5
        dk0 = torch.randn((B, T, H, K), device=device, dtype=dtype) * 0.5
        dv0 = torch.randn((B, T, HV, V), device=device, dtype=dtype) * 0.5

        # dx-only
        get_tilelang_conv_norm_stats(reset=True)
        xr = x0.clone().requires_grad_(True)
        qr, kr, vr = _golden_conv_silu_l2norm(xr, w0, b0, pre0, H=H, HV=HV, K=K, V=V)
        torch.autograd.backward((qr, kr, vr), (dq0, dk0, dv0))
        xt = x0.clone().requires_grad_(True)
        qt, kt, vt = fused_qkv_conv_silu_l2norm(
            xt, w0, b0, num_heads=H, num_v_heads=HV, head_k_dim=K, head_v_dim=V, prefix=pre0
        )
        torch.autograd.backward((qt, kt, vt), (dq0, dk0, dv0))
        _assert_tensor_close(xr.grad, xt.grad, name="dx_only.dx", max_rel_l2=1.5e-2, min_cos=0.9998)
        st_dx = get_tilelang_conv_norm_stats()
        assert st_dx["fwd_hits"] == 1 and st_dx["bwd_hits"] == 1 and st_dx["bwd_fallbacks"] == 0

        # dw+db only (x frozen)
        get_tilelang_conv_norm_stats(reset=True)
        wr, br = w0.clone().requires_grad_(True), b0.clone().requires_grad_(True)
        qr, kr, vr = _golden_conv_silu_l2norm(x0, wr, br, pre0, H=H, HV=HV, K=K, V=V)
        torch.autograd.backward((qr, kr, vr), (dq0, dk0, dv0))
        wt, bt = w0.clone().requires_grad_(True), b0.clone().requires_grad_(True)
        qt, kt, vt = fused_qkv_conv_silu_l2norm(
            x0, wt, bt, num_heads=H, num_v_heads=HV, head_k_dim=K, head_v_dim=V, prefix=pre0
        )
        torch.autograd.backward((qt, kt, vt), (dq0, dk0, dv0))
        _assert_tensor_close(wr.grad, wt.grad, name="dw_db_only.dw", max_rel_l2=1.5e-2, min_cos=0.9998)
        _assert_tensor_close(br.grad, bt.grad, name="dw_db_only.db", max_rel_l2=1.5e-2, min_cos=0.9998)
        st_dw = get_tilelang_conv_norm_stats()
        assert st_dw["fwd_hits"] == 1 and st_dw["bwd_hits"] == 1 and st_dw["bwd_fallbacks"] == 0

        # Clean fallback tests when REQUIRE=0 (T < 64, W != 4, non-contiguous x)
        os.environ["GDN2_TILELANG_CONV_NORM"] = "auto"
        os.environ["GDN2_REQUIRE_TILELANG_CONV_NORM"] = "0"
        get_tilelang_conv_norm_stats(reset=True)
        x_small = torch.randn((1, 32, C), device=device, dtype=dtype, requires_grad=True)
        q_s, k_s, v_s = fused_qkv_conv_silu_l2norm(
            x_small, w0, b0, num_heads=H, num_v_heads=HV, head_k_dim=K, head_v_dim=V, prefix=pre0
        )
        (q_s.sum() + k_s.sum() + v_s.sum()).backward()
        st_fb = get_tilelang_conv_norm_stats()
        assert st_fb["fwd_hits"] == 0 and st_fb["fwd_fallbacks"] == 1 and st_fb["bwd_fallbacks"] == 1, st_fb

        # Non-contiguous x fallback (stride_xt != C) under no_grad
        get_tilelang_conv_norm_stats(reset=True)
        backing = torch.randn((1, 128, C + 256), device=device, dtype=dtype)
        x_strided = backing[:, :, :C]
        with torch.no_grad():
            q_st, k_st, v_st = fused_qkv_conv_silu_l2norm(
                x_strided, w0, b0, num_heads=H, num_v_heads=HV, head_k_dim=K, head_v_dim=V, prefix=pre0
            )
        st_str = get_tilelang_conv_norm_stats()
        assert st_str["fwd_hits"] == 0 and st_str["fwd_fallbacks"] == 1, st_str

        # Fail-closed check: REQUIRE=1 on T=32 MUST raise RuntimeError
        os.environ["GDN2_TILELANG_CONV_NORM"] = "1"
        os.environ["GDN2_REQUIRE_TILELANG_CONV_NORM"] = "1"
        raised = False
        try:
            fused_qkv_conv_silu_l2norm(
                x_small.detach(), w0, b0, num_heads=H, num_v_heads=HV, head_k_dim=K, head_v_dim=V, prefix=pre0
            )
        except RuntimeError as exc:
            assert "GDN2_REQUIRE_TILELANG_CONV_NORM=1" in str(exc)
            raised = True
        assert raised, "GDN2_REQUIRE_TILELANG_CONV_NORM=1 did not fail closed on T=32"

        # Gate 3: cuobjdump resource inspection (LOCAL == 0, REG <= 128, SHARED_TOTAL <= 49152)
        k_fwd = get_compiled_tilelang_conv_norm_fwd_kernel(
            H=20, K=64, V=128, w_dtype=torch.bfloat16, b_dtype=torch.bfloat16,
            has_prefix=True, has_bias=True, is_even_t=True,
        )
        k_bwd = get_compiled_tilelang_conv_norm_bwd_kernel(
            H=20, K=64, V=128, w_dtype=torch.bfloat16, b_dtype=torch.bfloat16,
            has_prefix=True, has_bias=True, has_dx=True, has_dw=True, has_db=True,
        )
        res_fwd: Dict[str, object] = inspect_tilelang_conv_norm_resources(k_fwd)
        res_bwd: Dict[str, object] = inspect_tilelang_conv_norm_resources(k_bwd)
        for label, res in (("fwd", res_fwd), ("bwd", res_bwd)):
            assert int(res["LOCAL"]) == 0, f"{label} TileLang kernel spilled to LOCAL: {res}"
            assert int(res["REG"]) <= 128, f"{label} TileLang kernel REG > 128: {res}"
            assert int(res["SHARED_TOTAL"]) <= 49152, f"{label} TileLang kernel SHARED_TOTAL > 48 KiB: {res}"

        # Gate 3: CUDA profiler launch verification
        B, T, H, HV, K, V = 1, 512, 20, 20, 64, 128
        C = 2 * H * K + HV * V
        xp = torch.randn((B, T, C), device=device, dtype=dtype, requires_grad=True)
        wp = torch.randn((C, 4), device=device, dtype=dtype, requires_grad=True)
        bp = torch.randn((C,), device=device, dtype=dtype, requires_grad=True)
        pp = torch.randn((B, 3, C), device=device, dtype=dtype)
        dqp = torch.randn((B, T, H, K), device=device, dtype=dtype)
        dkp = torch.randn((B, T, H, K), device=device, dtype=dtype)
        dvp = torch.randn((B, T, HV, V), device=device, dtype=dtype)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
            qp, kp, vp = fused_qkv_conv_silu_l2norm(
                xp, wp, bp, num_heads=H, num_v_heads=HV, head_k_dim=K, head_v_dim=V, prefix=pp
            )
            torch.autograd.backward((qp, kp, vp), (dqp, dkp, dvp))
        torch.cuda.synchronize()
        kernel_names = [e.key for e in prof.key_averages()]
        assert any("qkv_conv_silu_l2norm_w4_fwd_tl" in n for n in kernel_names), (
            f"Forward TileLang kernel missing from profiler trace: {kernel_names[:20]}"
        )
        assert any("qkv_conv_silu_l2norm_w4_bwd_tl" in n for n in kernel_names), (
            f"Backward TileLang kernel missing from profiler trace: {kernel_names[:20]}"
        )

        print(
            f"[Gate 1/3 Wave23 ConvNorm] PASS: 8 shapes + partial grads + fallbacks + "
            f"fwd(REG={res_fwd['REG']},SHM={res_fwd['SHARED_TOTAL']},LOC={res_fwd['LOCAL']}) "
            f"bwd(REG={res_bwd['REG']},SHM={res_bwd['SHARED_TOTAL']},LOC={res_bwd['LOCAL']})"
        )
    finally:
        os.environ.clear()
        os.environ.update(env_snap)


def main() -> None:
    test_gate0_cpu_contract_and_static_audit()
    test_gate1_and_gate3_gpu_conv_norm_tilelang()


if __name__ == "__main__":
    main()
