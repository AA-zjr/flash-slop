"""Anti-cheating Gate 0 / Gate 1 / Gate 3 verification suite for:
  1. Muon batched NS5 threshold (R22_MUON_GROUP_MAX_MIN_DIM=640) & dtype symmetry
  2. NORM_ACT_ELEM fusion & register-pressure fixes:
     - fused_add_rmsnorm (fwd/bwd + Block integration)
     - FusedGateLinearFunc Triton backward (_fused_gate_bwd_kernel, all 4 gate kinds)
     - GDN-2 fused_bw_sigmoid (low-reg 8x128 tile)
     - GDN-2 fused_qkv_conv_silu_l2norm (BT=16 low-reg backward)
  3. Triton register-spill elimination across FLA / GDN-2 / GLA / L2Norm / Landmark.

Role isolation: all expected outputs and gradients are derived from pure-PyTorch
golden references (`native.py`, `rmsnorm_ref`, `apply_sdpa_output_gate`, eager
conv1d+silu+l2norm), never by re-implementing optimized kernel math.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


# ---------------------------------------------------------------------------
# Helpers (mirroring gpu-test-authoring/resources/gate_templates.py)
# ---------------------------------------------------------------------------

def poison_cuda_allocator(device: str = "cuda", n_bytes: int = 32 * 1024 * 1024) -> None:
    buf = torch.empty(n_bytes // 4, dtype=torch.float32, device=device)
    buf.fill_(float("nan"))
    del buf
    torch.cuda.synchronize()


def assert_tensor_close(ref: torch.Tensor, tst: torch.Tensor, *, name: str, max_rel_l2: float, min_cos: float = 0.999) -> None:
    assert ref.shape == tst.shape, f"{name}: shape mismatch {ref.shape} vs {tst.shape}"
    assert torch.isfinite(tst).all(), f"{name}: non-finite values detected!"
    rf = ref.detach().float().reshape(-1)
    tf = tst.detach().float().reshape(-1)
    diff = tf - rf
    ref_norm = float(rf.norm().item())
    diff_norm = float(diff.norm().item())
    rel_l2 = diff_norm / max(ref_norm, 1e-12)
    cos = float(F.cosine_similarity(rf.unsqueeze(0), tf.unsqueeze(0)).item()) if ref_norm > 1e-12 else 1.0
    max_abs = float(diff.abs().max().item()) if diff.numel() else 0.0
    assert rel_l2 <= max_rel_l2 and cos >= min_cos, (
        f"{name} PARITY FAIL: rel_l2={rel_l2:.6e} (limit {max_rel_l2}), "
        f"cos={cos:.6f} (min {min_cos}), max_abs={max_abs:.6e}"
    )


# ---------------------------------------------------------------------------
# Gate 0: Zero-GPU Static Contracts & CPU Reference Parity
# ---------------------------------------------------------------------------

def test_gate0_muon_threshold_and_single_source_of_truth() -> None:
    from speed.optim import (
        PRODUCTION_MUON_TENSORS,
        R22_MUON_GROUP_MAX_MIN_DIM,
        muon_group_size_for_shape,
    )
    from speed.optim.muon_offload import R17PinnedHostMuon
    from speed.optim.newton_schulz import (
        _resolve_muon_ns_dtype,
        batched_zeropower_via_newtonschulz5,
        zeropower_via_newtonschulz5,
    )

    assert R22_MUON_GROUP_MAX_MIN_DIM == 640, (
        f"Expected default R22_MUON_GROUP_MAX_MIN_DIM=640, got {R22_MUON_GROUP_MAX_MIN_DIM}"
    )
    # Skinny matrices MUST batch (group=4); large 1280-wide matrices MUST stay single (group=1)
    for skinny in ((256, 1280), (548, 1280), (276, 1280), (2560, 128), (1280, 256), (2240, 256)):
        assert muon_group_size_for_shape(skinny, group_size=4) == 4, f"Skinny shape {skinny} should batch"
    for large in ((1280, 1280), (5120, 1280), (1280, 5120), (7680, 1280), (13056, 1280), (1280, 2560)):
        assert muon_group_size_for_shape(large, group_size=4) == 1, f"Large shape {large} MUST NOT batch"

    # Verify R17PinnedHostMuon._build_group_schedule on full 225-tensor production inventory
    dummy = object.__new__(R17PinnedHostMuon)
    dummy._specs = tuple(PRODUCTION_MUON_TENSORS)
    dummy._schedule = tuple(range(len(PRODUCTION_MUON_TENSORS)))
    dummy._group_size = 4
    groups = dummy._build_group_schedule()
    batched_dims = [min(PRODUCTION_MUON_TENSORS[g[0]].shape) for g in groups if len(g) > 1]
    assert batched_dims, "Expected at least one batched skinny group in production inventory"
    assert max(batched_dims) <= 640, f"Batched group exceeded threshold: max_min_dim={max(batched_dims)}"
    for g in groups:
        shp = PRODUCTION_MUON_TENSORS[g[0]].shape
        if min(shp) > 640:
            assert len(g) == 1, f"Large tensor shape {shp} was incorrectly batched into size {len(g)}"

    # Verify profiler _SimpleGPUMuonAdamW honors the exact same threshold
    import colab_profile_gdn2_landmark as prof_mod

    p_skinny = [nn.Parameter(torch.randn(256, 1280)) for _ in range(4)]
    p_large = [nn.Parameter(torch.randn(1280, 1280)) for _ in range(4)]
    p_wide = [nn.Parameter(torch.randn(5120, 1280)) for _ in range(4)]
    opt = prof_mod._SimpleGPUMuonAdamW(torch, p_skinny + p_large + p_wide, [], group_size=4)
    st = opt.get_stats()
    assert st["group_max_min_dim"] == 640, f"Profiler Muon threshold drifted: {st}"
    assert st["batched_groups"] == 1, f"Only the 4x(256,1280) skinny tensors should batch, got {st}"
    assert st["single_groups"] == 8, f"All 8 large 1280-wide tensors must be single groups, got {st}"
    assert st["max_batched_min_dim"] == 256, f"Unexpected max_batched_min_dim: {st}"

    # Verify single vs batched NS5 CPU parity + unified dtype resolver
    assert _resolve_muon_ns_dtype() in ("tf32", "bf16", "bfloat16", "fp16", "float16", "fp32", "float32")
    torch.manual_seed(0)
    mats = [torch.randn(16, 32, dtype=torch.float32) for _ in range(3)]
    ref = torch.stack([zeropower_via_newtonschulz5(m, steps=5) for m in mats], dim=0)
    tst = batched_zeropower_via_newtonschulz5(torch.stack(mats, dim=0), steps=5)
    assert_tensor_close(ref, tst, name="muon.ns5.cpu_batch_vs_single", max_rel_l2=1e-5, min_cos=0.999999)
    print("[Gate 0] PASS: Muon threshold=640 (R17 + profiler) & NS5 dtype symmetry")


def test_gate0_triton_spill_free_config_contracts() -> None:
    """Static source/config contract verifying spill-inducing Triton configs are pruned."""
    # Check both overlay and bundled fla/ (Single Source of Truth)
    import ast

    def _check_file_has_no_legacy_patterns(rel_path: str, forbidden: list[str], required: list[str]) -> None:
        text = (REPO_ROOT / rel_path).read_text(encoding="utf-8")
        ast.parse(text)  # syntax-clean
        for pat in forbidden:
            assert pat not in text, f"{rel_path}: forbidden spill-prone pattern still present: {pat!r}"
        for pat in required:
            assert pat in text, f"{rel_path}: missing expected spill-fix pattern: {pat!r}"

    _check_file_has_no_legacy_patterns(
        "fla/fla/modules/norm/l2norm.py",
        forbidden=["BT_LIST = [8, 16, 32, 64, 128]", "for num_warps in [1, 2, 4, 8, 16] for BT in BT_LIST"],
        required=["_L2NORM_FWD_CONFIGS", "_L2NORM_BWD_CONFIGS"],
    )
    _check_file_has_no_legacy_patterns(
        "speed/overlays/fla/fla/ops/gdn2/chunk_bwd.py",
        forbidden=["for BK, BV in [(16, 32), (32, 32), (32, 64)]\n        for num_warps in [4, 8]", "check_shared_mem('ampere')"],
        required=["num_warps=8", "check_shared_mem('ada')", "for BK, BV in [(16, 16), (16, 32), (32, 32)]"],
    )
    _check_file_has_no_legacy_patterns(
        "fla/fla/ops/gdn2/chunk_intra.py",
        forbidden=["for num_warps in [1, 2, 4, 8]", "for num_warps in [2, 4]\n        if not (BK == 64 and num_warps == 2)"],
        required=["num_stages=2", "if not (BK >= 32 and num_warps < 4)"],
    )
    _check_file_has_no_legacy_patterns(
        "fla/fla/ops/gdn2/wy_fast.py",
        forbidden=["BK = 64\n    BV = 64", "check_shared_mem('ampere')"],
        required=["BK = 64 if check_shared_mem('ada') else 32", "check_shared_mem('ada')"],
    )
    for delta_rel in (
        "speed/overlays/fla/fla/ops/common/chunk_delta_h.py",
        "fla/fla/ops/common/chunk_delta_h.py",
    ):
        _check_file_has_no_legacy_patterns(
            delta_rel,
            forbidden=["[32, 64] if check_shared_mem('ada')", "check_shared_mem('ampere')"],
            required=["def _delta_h_configs", "if bv >= 32 and nw < 4:", "check_shared_mem('ada')"],
        )
    # Verify Landmark _fwd_kernel keeps num_warps=4 for D<=64 (avoiding 2.13x L4 regression)
    for lmk_rel, req in (
        ("speed/landmark/triton_exact.py", ["num_warps = 4 if dim <= 64 else 8"]),
        ("speed/landmark/hisa_training.py", ["num_warps=4 if D<=64 else 8"]),
        ("speed/landmark/mla_unified/core.py", ["num_warps=4 if QK_DIM<=64 else 8"]),
        ("speed/mla/sparse_landmark.py", ["num_warps=4 if D <= 64 else 8"]),
    ):
        _check_file_has_no_legacy_patterns(lmk_rel, forbidden=[], required=req)
    # Verify profiler 32L projection & 3-stream PCIe offload fixes
    _check_file_has_no_legacy_patterns(
        "colab_profile_gdn2_landmark.py",
        forbidden=[],
        required=[
            "if active_loss == \"fused_chunked\":",
            "h2d_stream = torch_mod.cuda.Stream()",
            "d2h_stream = torch_mod.cuda.Stream()",
        ],
    )
    for gla_rel in (
        "speed/overlays/fla/fla/ops/gla/chunk.py",
        "fla/fla/ops/gla/chunk.py",
    ):
        _check_file_has_no_legacy_patterns(
            gla_rel,
            forbidden=["for BV in [64, 128]\n        for num_warps in [2, 4, 8]"],
            required=["if not (BV == 128 and num_warps < 8)"],
        )
    _check_file_has_no_legacy_patterns(
        "speed/gdn2/triton/fused_gates.py",
        forbidden=["block_t = 32\n            block_d = 256"],
        required=["block_t = 8\n            block_d = 128", "get_fused_bw_sigmoid_stats"],
    )
    _check_file_has_no_legacy_patterns(
        "speed/gdn2/triton/fused_conv_norm.py",
        forbidden=["bt = 1 if T == 1 else 32", "bt_dx = 1 if T == 1 else 32"],
        required=["bt = 1 if T == 1 else 16", "bt_dx = 1 if T == 1 else 16"],
    )
    _check_file_has_no_legacy_patterns(
        "speed/mla/gating.py",
        forbidden=[],
        required=["def _fused_gate_bwd_kernel", "get_fused_gate_stats"],
    )
    _check_file_has_no_legacy_patterns(
        "speed/rmsnorm/triton_kernel.py",
        forbidden=[],
        required=["def _add_rmsnorm_fwd_kernel", "def _add_rmsnorm_bwd_kernel", "def fused_add_rmsnorm"],
    )
    print("[Gate 0] PASS: All spill-free config & fusion contracts verified across overlay + bundled fla/")


def test_gate0_block_state_dict_and_native_isolation() -> None:
    from speed.model.block import Block
    from speed.rmsnorm import NativeRMSNorm, RMSNorm, install_rmsnorm_optimizations

    cfg = SimpleNamespace(
        n_embd=64,
        n_head=4,
        n_layer=2,
        kimi_linear_enabled=True,
        kda_to_mla_ratio=3,
        kda_mixer="gdn2",
        gdn2_head_dim=16,
        gdn2_expand_v=1.0,
        gdn2_num_v_heads=4,
        gdn2_short_conv_kernel_size=4,
        gdn2_use_short_conv=True,
        gdn2_allow_neg_eigval=False,
        gdn2_safe_gate=True,
        gdn2_gate_lower_bound=-5.0,
        fuse_rmsnorm=True,
        fp8_enabled=False,
        sm120_fp4_enabled=False,
        loop_steps=1,
        activation_checkpoint_mode="off",
        kda_block_checkpoint=False,
    )
    blk_native = Block(cfg, layer_idx=0)
    assert type(blk_native.ln_2) is NativeRMSNorm
    assert not hasattr(blk_native.ln_2, "forward_add"), "NativeRMSNorm must remain pure reference"

    sd_before = {k: v.detach().clone() for k, v in blk_native.state_dict().items()}
    upgraded = install_rmsnorm_optimizations(blk_native, fuse_rmsnorm=True)
    assert upgraded == 2
    assert isinstance(blk_native.ln_2, RMSNorm)
    assert hasattr(blk_native.ln_2, "forward_add")
    sd_after = blk_native.state_dict()
    assert list(sd_before.keys()) == list(sd_after.keys()), "RMSNorm upgrade changed state_dict keys!"
    for k in sd_before:
        assert torch.equal(sd_before[k], sd_after[k]), f"Weight drift on {k}"
    print("[Gate 0] PASS: Block native isolation & state_dict invariance")


def test_gate0_gdn2_split_linear_and_g_up_cpu_parity() -> None:
    """CPU Gate 0 parity for _FusedSplitLinearFunc & GDN2 fused frontend (incl. g_up 2D addmm)."""
    from speed.gdn2.native import GDN2Attention
    from speed.gdn2.triton.frontend_fusion import (
        _FusedSplitLinearFunc,
        export_unfused_frontend,
        fuse_gdn2_frontend,
        get_gdn2_frontend_stats,
    )

    torch.manual_seed(42)
    split_sizes = (96, 16, 32, 32, 16)
    out_dim = sum(split_sizes)
    x0 = torch.randn(2, 17, 64, dtype=torch.float32)
    w0 = torch.randn(out_dim, 64, dtype=torch.float32) * 0.1
    dys = [torch.randn(2, 17, s, dtype=torch.float32) for s in split_sizes]
    # Include non-contiguous dy and partial None grad cases
    dys_nc = [d.transpose(0, 1).contiguous().transpose(0, 1) for d in dys]

    for case_name, mask_none, use_nc in (
        ("all_active", (False,) * 5, False),
        ("non_contig_dy", (False,) * 5, True),
        ("partial_none", (False, True, False, True, False), False),
    ):
        get_gdn2_frontend_stats(reset=True)
        xr = x0.clone().requires_grad_(True)
        wr = w0.clone().requires_grad_(True)
        ref_parts = F.linear(xr, wr).split(split_sizes, dim=-1)
        cur_dys = dys_nc if use_nc else dys
        loss_r = sum((p * g).sum() for p, g, drop in zip(ref_parts, cur_dys, mask_none) if not drop)
        loss_r.backward()

        xt = x0.clone().requires_grad_(True)
        wt = w0.clone().requires_grad_(True)
        tst_parts = _FusedSplitLinearFunc.apply(xt, wt, split_sizes)
        loss_t = sum((p * g).sum() for p, g, drop in zip(tst_parts, cur_dys, mask_none) if not drop)
        loss_t.backward()

        for idx, (rp, tp) in enumerate(zip(ref_parts, tst_parts)):
            assert_tensor_close(rp, tp, name=f"split_lin.{case_name}.out{idx}", max_rel_l2=1e-5, min_cos=0.999999)
        assert_tensor_close(xr.grad, xt.grad, name=f"split_lin.{case_name}.dx", max_rel_l2=1e-5, min_cos=0.999999)
        assert_tensor_close(wr.grad, wt.grad, name=f"split_lin.{case_name}.dw", max_rel_l2=1e-5, min_cos=0.999999)
        st = get_gdn2_frontend_stats()
        assert st["split_linear_hits"] == 1 and st["split_linear_fallback_hits"] == 0, f"Bad split stats: {st}"

    # Full GDN2Attention fused vs native unfused CPU fwd+bwd parity + export round-trip
    torch.manual_seed(99)
    gdn_cfg = SimpleNamespace(
        n_embd=64,
        n_head=4,
        gdn2_head_dim=16,
        gdn2_expand_v=1.0,
        gdn2_num_v_heads=4,
        gdn2_short_conv_kernel_size=4,
        gdn2_use_short_conv=True,
        gdn2_allow_neg_eigval=False,
        gdn2_safe_gate=True,
        gdn2_gate_lower_bound=-5.0,
    )
    attn_ref = GDN2Attention(gdn_cfg, layer_idx=0).train()
    attn_fused = GDN2Attention(gdn_cfg, layer_idx=0).train()
    attn_fused.load_state_dict(attn_ref.state_dict())
    fuse_gdn2_frontend(attn_fused)

    # Export round-trip must be bit-exact
    exported = export_unfused_frontend(attn_fused)
    ref_sd = attn_ref.state_dict()
    for k, v in exported.items():
        assert torch.equal(v, ref_sd[k]), f"Export mismatch on {k}"

    get_gdn2_frontend_stats(reset=True)
    x_in = torch.randn(1, 16, 64, dtype=torch.float32)
    go = torch.randn_like(x_in)
    xr = x_in.clone().requires_grad_(True)
    yr = attn_ref(xr)
    yr.backward(go)

    xt = x_in.clone().requires_grad_(True)
    yt = attn_fused(xt)
    yt.backward(go)

    assert_tensor_close(yr, yt, name="gdn2_frontend.cpu.fwd", max_rel_l2=1e-5, min_cos=0.999999)
    assert_tensor_close(xr.grad, xt.grad, name="gdn2_frontend.cpu.dx", max_rel_l2=1e-4, min_cos=0.99999)
    assert_tensor_close(
        attn_ref.g_proj[1].bias.grad, attn_fused.g_up.bias.grad,
        name="gdn2_frontend.cpu.g_up_dbias", max_rel_l2=1e-4, min_cos=0.99999,
    )
    st = get_gdn2_frontend_stats()
    assert st["split_linear_hits"] == 1 and st["g_up_2d_addmm_hits"] == 1 and st["split_linear_fallback_hits"] == 0, f"Bad frontend stats: {st}"
    print("[Gate 0] PASS: _FusedSplitLinearFunc + GDN2 fused frontend (g_up 2D addmm) CPU parity")


# ---------------------------------------------------------------------------
# Gate 1: GPU Denoised Fwd + Bwd Parity (with NaN Allocator Poisoning)
# ---------------------------------------------------------------------------

def test_gate1_gpu_fused_add_rmsnorm_parity() -> None:
    if not torch.cuda.is_available():
        print("[Gate 1] SKIP (no CUDA): fused_add_rmsnorm")
        return
    from speed.rmsnorm.native import rmsnorm_ref
    from speed.rmsnorm.triton_kernel import fused_add_rmsnorm, get_rmsnorm_fusion_stats

    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    tol = 2e-2 if dtype == torch.bfloat16 else 5e-3
    torch.manual_seed(11)
    for shape in ((2, 137, 1280), (1, 512, 256)):
        poison_cuda_allocator()
        get_rmsnorm_fusion_stats(reset=True)
        res_base = torch.randn(shape, device="cuda", dtype=dtype)
        del_base = torch.randn(shape, device="cuda", dtype=dtype)
        w_base = torch.randn((shape[-1],), device="cuda", dtype=dtype)
        d_xsum = torch.randn(shape, device="cuda", dtype=dtype)
        d_ynorm = torch.randn(shape, device="cuda", dtype=dtype)

        # Case 1: both outputs receive grad; Case 2: only y_norm; Case 3: only x_sum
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

            assert_tensor_close(xs_ref, xs_tst, name=f"add_rmsnorm.{shape}.{case_name}.x_sum", max_rel_l2=tol)
            assert_tensor_close(yn_ref, yn_tst, name=f"add_rmsnorm.{shape}.{case_name}.y_norm", max_rel_l2=tol)
            assert_tensor_close(r1.grad, r2.grad, name=f"add_rmsnorm.{shape}.{case_name}.dres", max_rel_l2=tol)
            assert_tensor_close(d1.grad, d2.grad, name=f"add_rmsnorm.{shape}.{case_name}.ddelta", max_rel_l2=tol)
            if use_dy:
                assert_tensor_close(w1.grad, w2.grad, name=f"add_rmsnorm.{shape}.{case_name}.dw", max_rel_l2=tol)
            else:
                assert w2.grad is None

        st = get_rmsnorm_fusion_stats()
        assert st["add_rmsnorm_fwd_hits"] == 3 and st["add_rmsnorm_bwd_hits"] == 3, f"Bad stats: {st}"
    print("[Gate 1] PASS: fused_add_rmsnorm fwd+bwd parity (all 3 grad masks, NaN-poisoned)")


def test_gate1_gpu_fused_gate_linear_bwd_parity() -> None:
    if not torch.cuda.is_available():
        print("[Gate 1] SKIP (no CUDA): fused_gate_linear")
        return
    from speed.mla.gating import FusedGateLinearFunc, get_fused_gate_stats
    from speed.mla.native import apply_sdpa_output_gate

    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    tol = 3e-2 if dtype == torch.bfloat16 else 1e-2
    B, T, H, D, N = 2, 65, 8, 64, 128
    torch.manual_seed(23)

    for kind, (gran, head_spec, g_shape) in (
        (0, ("headwise", True, (B, T, H, 1))),
        (1, ("headwise", False, (B, T, 1, 1))),
        (2, ("elementwise", True, (B, T, H, D))),
        (3, ("elementwise", False, (B, T, 1, D))),
    ):
        for act in ("sigmoid", "ns_sigmoid"):
            poison_cuda_allocator()
            get_fused_gate_stats(reset=True)
            y0 = torch.randn((B, T, H, D), device="cuda", dtype=dtype)
            g0 = torch.randn(g_shape, device="cuda", dtype=dtype)
            w0 = torch.randn((N, H * D), device="cuda", dtype=dtype) * 0.05
            b0 = torch.randn((N,), device="cuda", dtype=dtype) * 0.05
            go = torch.randn((B, T, N), device="cuda", dtype=dtype)

            # Golden native reference
            yr, gr, wr, br = [t.clone().requires_grad_(True) for t in (y0, g0, w0, b0)]
            gated_r = apply_sdpa_output_gate(yr, gr, n_head=H, v_head_dim=D, activation=act)
            out_r = F.linear(gated_r.reshape(B, T, H * D), wr, br)
            out_r.backward(go)

            # Optimized Triton fwd + fused Triton bwd
            yt, gt, wt, bt = [t.clone().requires_grad_(True) for t in (y0, g0, w0, b0)]
            out_t = FusedGateLinearFunc.apply(yt, gt, wt, bt, H, D, kind, act)
            out_t.backward(go)

            tag = f"mla_gate.kind{kind}.{act}"
            assert_tensor_close(out_r, out_t, name=f"{tag}.fwd", max_rel_l2=tol)
            assert_tensor_close(yr.grad, yt.grad, name=f"{tag}.dy", max_rel_l2=tol)
            assert_tensor_close(gr.grad, gt.grad, name=f"{tag}.dgate", max_rel_l2=tol)
            assert_tensor_close(wr.grad, wt.grad, name=f"{tag}.dw", max_rel_l2=tol)
            assert_tensor_close(br.grad, bt.grad, name=f"{tag}.db", max_rel_l2=tol)
            st = get_fused_gate_stats()
            assert st["fwd_hits"] == 1 and st["bwd_triton_hits"] == 1 and st["bwd_fallback_hits"] == 0, f"Bad gate stats: {st}"
    print("[Gate 1] PASS: FusedGateLinearFunc fwd+bwd parity (all 4 kinds x 2 activations, 0 fallbacks)")


def test_gate1_gpu_gdn2_fused_gates_and_conv_bwd_parity() -> None:
    if not torch.cuda.is_available():
        print("[Gate 1] SKIP (no CUDA): gdn2 fused_gates & fused_conv_norm")
        return
    from speed.gdn2.triton.fused_conv_norm import fused_qkv_conv_silu_l2norm, get_fused_conv_norm_stats
    from speed.gdn2.triton.fused_gates import fused_bw_sigmoid, get_fused_bw_sigmoid_stats

    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    tol = 2e-2 if dtype == torch.bfloat16 else 5e-3
    torch.manual_seed(37)

    # 1. fused_bw_sigmoid (non-aligned KD=300 to test boundary split + production KD=2560)
    for kd, vd, b_scale in ((300, 300, 2.0), (2560, 2560, 1.0)):
        poison_cuda_allocator()
        get_fused_bw_sigmoid_stats(reset=True)
        b0 = torch.randn((2, 97, kd), device="cuda", dtype=dtype)
        w0 = torch.randn((2, 97, vd), device="cuda", dtype=dtype)
        db = torch.randn_like(b0)
        dw = torch.randn_like(w0)

        br, wr = b0.clone().requires_grad_(True), w0.clone().requires_grad_(True)
        bo_r = (b_scale * torch.sigmoid(br.float())).to(dtype)
        wo_r = torch.sigmoid(wr.float()).to(dtype)
        (bo_r * db).sum().add((wo_r * dw).sum()).backward()

        bt, wt = b0.clone().requires_grad_(True), w0.clone().requires_grad_(True)
        bo_t, wo_t = fused_bw_sigmoid(bt, wt, b_scale=b_scale, out_dtype=dtype)
        (bo_t * db).sum().add((wo_t * dw).sum()).backward()

        assert_tensor_close(bo_r, bo_t, name=f"bw_sigmoid.{kd}.b_out", max_rel_l2=tol)
        assert_tensor_close(wo_r, wo_t, name=f"bw_sigmoid.{kd}.w_out", max_rel_l2=tol)
        assert_tensor_close(br.grad, bt.grad, name=f"bw_sigmoid.{kd}.db", max_rel_l2=tol)
        assert_tensor_close(wr.grad, wt.grad, name=f"bw_sigmoid.{kd}.dw", max_rel_l2=tol)
        st = get_fused_bw_sigmoid_stats()
        assert st["fwd_hits"] == 1 and st["bwd_hits"] == 1

    # 2. fused_qkv_conv_silu_l2norm (BT=16 backward with HAS_PREFIX=True & HAS_BIAS=True)
    poison_cuda_allocator()
    get_fused_conv_norm_stats(reset=True)
    B, T, H, K, V, W = 1, 131, 4, 128, 128, 4
    C = 2 * H * K + H * V
    x0 = torch.randn((B, T, C), device="cuda", dtype=dtype)
    cw0 = torch.randn((C, W), device="cuda", dtype=dtype) * 0.2
    cb0 = torch.randn((C,), device="cuda", dtype=dtype) * 0.1
    pre0 = torch.randn((B, W - 1, C), device="cuda", dtype=dtype)
    dq = torch.randn((B, T, H, K), device="cuda", dtype=dtype)
    dk = torch.randn((B, T, H, K), device="cuda", dtype=dtype)
    dv = torch.randn((B, T, H, V), device="cuda", dtype=dtype)

    # Golden pure-PyTorch reference
    xr, cwr, cbr = [t.clone().requires_grad_(True) for t in (x0, cw0, cb0)]
    x_cat = torch.cat([pre0.float(), xr.float()], dim=1).transpose(1, 2)
    z_r = F.conv1d(x_cat, cwr.float().unsqueeze(1), cbr.float(), groups=C).transpose(1, 2)
    u_r = F.silu(z_r)
    q_r, k_r, v_r = u_r.split([H * K, H * K, H * V], dim=-1)
    q_r = q_r.view(B, T, H, K)
    k_r = k_r.view(B, T, H, K)
    v_r = v_r.view(B, T, H, V)
    q_r = (q_r * torch.rsqrt((q_r * q_r).sum(dim=-1, keepdim=True) + 1e-6)).to(dtype)
    k_r = (k_r * torch.rsqrt((k_r * k_r).sum(dim=-1, keepdim=True) + 1e-6)).to(dtype)
    v_r = v_r.to(dtype)
    ((q_r * dq).sum() + (k_r * dk).sum() + (v_r * dv).sum()).backward()

    xt, cwt, cbt = [t.clone().requires_grad_(True) for t in (x0, cw0, cb0)]
    q_t, k_t, v_t = fused_qkv_conv_silu_l2norm(
        xt, cwt, cbt, num_heads=H, num_v_heads=H, head_k_dim=K, head_v_dim=V, prefix=pre0
    )
    ((q_t * dq).sum() + (k_t * dk).sum() + (v_t * dv).sum()).backward()

    assert_tensor_close(q_r, q_t, name="conv_norm.q", max_rel_l2=tol)
    assert_tensor_close(k_r, k_t, name="conv_norm.k", max_rel_l2=tol)
    assert_tensor_close(v_r, v_t, name="conv_norm.v", max_rel_l2=tol)
    assert_tensor_close(xr.grad, xt.grad, name="conv_norm.dx", max_rel_l2=tol)
    assert_tensor_close(cwr.grad, cwt.grad, name="conv_norm.dw", max_rel_l2=tol)
    assert_tensor_close(cbr.grad, cbt.grad, name="conv_norm.db", max_rel_l2=tol)
    st = get_fused_conv_norm_stats()
    assert st["fwd_hits"] == 1 and st["bwd_hits"] == 1
    print("[Gate 1] PASS: GDN-2 fused_bw_sigmoid & fused_qkv_conv_silu_l2norm (BT=16, prefix+bias)")


def test_gate1_gpu_rope_packed_and_hisa_router_parity() -> None:
    if not torch.cuda.is_available():
        print("[Gate 1] SKIP (no CUDA): RoPE packed & HISA fused router")
        return
    from speed.landmark.mla_unified.router import build_routes, get_hisa_router_stats
    from speed.landmark.triton_hisa import (
        _candidate_block_score_tiled_kernel,
        _candidate_scores_topk_pack_kernel,
        _fused_candidate_topk_packed,
    )
    from speed.mla.native import apply_rope_ref
    from speed.mla.rope import apply_rope_triton, get_rope_stats

    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    tol = 2e-2 if dtype == torch.bfloat16 else 5e-3
    torch.manual_seed(71)

    # 1. Packed RoPE for D=16 (H=20 q_rope & H=1 k_rope, plus non-pow2 S=131), D=32, and D=64
    for B, S, H, D, expect_packed in (
        (1, 131, 20, 16, True),
        (2, 64, 1, 16, True),
        (1, 128, 20, 32, True),
        (1, 128, 20, 64, False),
    ):
        poison_cuda_allocator()
        get_rope_stats(reset=True)
        x0 = torch.randn((B, S, H, D), device="cuda", dtype=dtype)
        # Non-contiguous slice mimics q.split([48, 16], dim=-1)
        x_pad = torch.randn((B, S, H, D + 16), device="cuda", dtype=dtype)
        x_pad[..., :D].copy_(x0)
        x_slice_base = x_pad[..., :D]
        theta = torch.randn((S, D // 2), device="cuda", dtype=torch.float32)
        cos = torch.cos(theta).to(dtype)
        sin = torch.sin(theta).to(dtype)
        go = torch.randn((B, S, H, D), device="cuda", dtype=dtype)

        xr = x_slice_base.clone().requires_grad_(True)
        yr = apply_rope_ref(xr, cos, sin)
        yr.backward(go)

        xt = x_slice_base.clone().requires_grad_(True)
        yt = apply_rope_triton(xt, cos, sin)
        yt.backward(go)

        tag = f"rope.B{B}_S{S}_H{H}_D{D}"
        assert_tensor_close(yr, yt, name=f"{tag}.fwd", max_rel_l2=tol)
        assert_tensor_close(xr.grad, xt.grad, name=f"{tag}.dx", max_rel_l2=tol)
        st = get_rope_stats()
        if expect_packed:
            assert st["packed_hits"] == 2 and st["per_head_hits"] == 0, f"Expected packed path for {tag}: {st}"
        else:
            assert st["per_head_hits"] == 2 and st["packed_hits"] == 0, f"Expected per-head path for {tag}: {st}"

    # 2. HISA router fused candidate path bit-exact equivalence vs 2-stage tiled path
    poison_cuda_allocator()
    get_hisa_router_stats(reset=True)
    B, H, T, NP, D, BLK, M, TOPK, RT = 1, 4, 256, 4096, 64, 64, 32, 1024, 64
    q = torch.randn((B, H, T, D), device="cuda", dtype=dtype)
    pk = torch.randn((B, H, NP, D), device="cuda", dtype=dtype)
    routes, mask_fused = build_routes(
        q, pk, block_size=BLK, block_top_m=M, token_top_k=TOPK, route_tile=RT,
    )
    hst = get_hisa_router_stats()
    assert hst["fused_cand_hits"] == 1 and hst["tiled_2stage_cand_hits"] == 0, f"Expected fused cand path: {hst}"

    # Run 2-stage candidate kernels on the exact same (qv, kv, routes) and verify bit-exact mask!
    bh = B * H
    nq = T // RT
    qv = q[:, :, ::RT, :].contiguous().view(bh, nq, D)
    kv = pk.contiguous().view(bh, NP, D)
    ids = routes.view(bh, nq, M).to(torch.int64)
    cand_scores = torch.empty((bh, nq, M * BLK), device="cuda", dtype=torch.float32)
    mask_2stage = torch.empty((bh, nq, M * BLK // 8), device="cuda", dtype=torch.uint8)
    _candidate_block_score_tiled_kernel[(bh * nq, M // 4)](
        qv, kv, ids, cand_scores,
        qv.stride(0), qv.stride(1), kv.stride(0), kv.stride(1),
        ids.stride(0), ids.stride(1), cand_scores.stride(0), cand_scores.stride(1),
        NQ=nq, M=M, BLK=BLK, D=D, BLOCKS_PER_CTA=4, SCALE=D ** -0.5, num_warps=2,
    )
    _candidate_scores_topk_pack_kernel[(bh * nq,)](
        cand_scores, mask_2stage,
        cand_scores.stride(0), cand_scores.stride(1), mask_2stage.stride(0), mask_2stage.stride(1),
        NQ=nq, TOPK=TOPK, M=M, BLK=BLK, BISECT=25, num_warps=4,
    )
    assert torch.equal(mask_fused.view(bh, nq, -1), mask_2stage), "HISA fused mask diverged from 2-stage!"
    print("[Gate 1] PASS: RoPE packed (D=16/32) parity & HISA router fused-vs-2stage bit-exact mask")


# ---------------------------------------------------------------------------
# Gate 3: Structural Kernel Launch Reduction & Zero-Spill Cache Verification
# ---------------------------------------------------------------------------

def test_gate3_gpu_kernel_ledger_and_zero_spills() -> None:
    if not torch.cuda.is_available():
        print("[Gate 3] SKIP (no CUDA): kernel ledger & spill audit")
        return
    import colab_profile_gdn2_landmark as prof_mod
    from speed.mla.gating import FusedGateLinearFunc
    from speed.mla.native import apply_sdpa_output_gate
    from speed.rmsnorm.native import rmsnorm_ref
    from speed.rmsnorm.triton_kernel import fused_add_rmsnorm

    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    def _count_kernels(fn) -> tuple[int, list[str]]:
        fn()
        torch.cuda.synchronize()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
            fn()
            torch.cuda.synchronize()
        names = [e.key for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA]
        return len(names), names

    # 1. fused_add_rmsnorm launch reduction vs eager add + rmsnorm
    res = torch.randn((1, 2048, 1280), device="cuda", dtype=dtype, requires_grad=True)
    delta = torch.randn_like(res, requires_grad=True)
    w = torch.ones((1280,), device="cuda", dtype=dtype, requires_grad=True)
    dx = torch.randn_like(res)
    dy = torch.randn_like(res)

    def _eager_add_norm():
        res.grad = delta.grad = w.grad = None
        xs = res + delta
        yn = rmsnorm_ref(xs, w, 1e-5)
        torch.autograd.backward((xs, yn), (dx, dy))

    def _fused_add_norm():
        res.grad = delta.grad = w.grad = None
        xs, yn = fused_add_rmsnorm(res, delta, w, 1e-5)
        torch.autograd.backward((xs, yn), (dx, dy))

    n_eager, _ = _count_kernels(_eager_add_norm)
    n_fused, fused_names = _count_kernels(_fused_add_norm)
    assert n_fused <= n_eager - 4, f"fused_add_rmsnorm did not reduce launches: fused={n_fused} vs eager={n_eager}"
    assert any("_add_rmsnorm_fwd_kernel" in n for n in fused_names), f"Missing fwd kernel in {fused_names}"
    assert any("_add_rmsnorm_bwd_kernel" in n for n in fused_names), f"Missing bwd kernel in {fused_names}"

    # 2. FusedGateLinearFunc backward launch reduction vs eager gate + linear
    B, T, H, D, N = 1, 1024, 20, 64, 1280
    y = torch.randn((B, T, H, D), device="cuda", dtype=dtype, requires_grad=True)
    g = torch.randn((B, T, H, 1), device="cuda", dtype=dtype, requires_grad=True)
    wl = torch.randn((N, H * D), device="cuda", dtype=dtype, requires_grad=True)
    go = torch.randn((B, T, N), device="cuda", dtype=dtype)

    def _eager_gate_lin():
        y.grad = g.grad = wl.grad = None
        gt = apply_sdpa_output_gate(y, g, n_head=H, v_head_dim=D, activation="sigmoid")
        F.linear(gt.reshape(B, T, H * D), wl).backward(go)

    def _fused_gate_lin():
        y.grad = g.grad = wl.grad = None
        FusedGateLinearFunc.apply(y, g, wl, None, H, D, 0, "sigmoid").backward(go)

    n_eg_g, _ = _count_kernels(_eager_gate_lin)
    n_fu_g, fu_g_names = _count_kernels(_fused_gate_lin)
    assert n_fu_g < n_eg_g, f"FusedGateLinearFunc did not reduce launches: fused={n_fu_g} vs eager={n_eg_g}"
    assert any("_fused_gate_bwd_kernel" in n for n in fu_g_names), f"Missing _fused_gate_bwd_kernel in {fu_g_names}"

    # 2b. _FusedSplitLinearFunc eliminates CatArrayBatchedCopy in backward
    from speed.gdn2.triton.frontend_fusion import _FusedSplitLinearFunc

    s_sizes = (1536, 64, 512, 512, 64)
    xs = torch.randn((1, 512, 256), device="cuda", dtype=dtype, requires_grad=True)
    ws = torch.randn((sum(s_sizes), 256), device="cuda", dtype=dtype, requires_grad=True)
    dys_g = [torch.randn((1, 512, s), device="cuda", dtype=dtype) for s in s_sizes]

    def _eager_split_lin():
        xs.grad = ws.grad = None
        ps = F.linear(xs, ws).split(s_sizes, dim=-1)
        torch.autograd.backward(ps, dys_g)

    def _fused_split_lin():
        xs.grad = ws.grad = None
        ps = _FusedSplitLinearFunc.apply(xs, ws, s_sizes)
        torch.autograd.backward(ps, dys_g)

    _, eg_sp_names = _count_kernels(_eager_split_lin)
    _, fu_sp_names = _count_kernels(_fused_split_lin)
    assert any("CatArray" in n for n in eg_sp_names), f"Expected CatArray in eager split bwd: {eg_sp_names}"
    assert not any("CatArray" in n for n in fu_sp_names), f"CatArray leaked into fused split bwd: {fu_sp_names}"

    # 2c. 2D F.linear for g_up eliminates separate broadcast aten::add_ on non-contiguous
    #     split views (production g0 from proj.split has stride=13056 under ckpt=block).
    xg_backing = torch.randn((1, 1024, 13056), device="cuda", dtype=dtype)
    xg = xg_backing[..., -128:].detach().requires_grad_(True)
    wg = torch.randn((2560, 128), device="cuda", dtype=dtype, requires_grad=True)
    bg = torch.randn((2560,), device="cuda", dtype=dtype, requires_grad=True)

    def _gup_3d():
        return F.linear(xg, wg, bg)

    def _gup_2d():
        return F.linear(xg.reshape(-1, 128), wg, bg).view(1, 1024, 2560)

    n_g3d, g3d_names = _count_kernels(_gup_3d)
    n_g2d, g2d_names = _count_kernels(_gup_2d)
    assert n_g2d < n_g3d, f"2D g_up did not fuse bias add: 2d={n_g2d} ({g2d_names}) vs 3d={n_g3d} ({g3d_names})"

    # 3. Inspect compiled Triton kernels for ZERO register spills on our modified kernels
    props = torch.cuda.get_device_properties(0)
    gpu_spec = prof_mod._lookup_gpu_spec(
        props.name, props.major, props.minor, props.multi_processor_count, props.total_memory / (1024 ** 3)
    )
    cache_rows = prof_mod.inspect_triton_kernels(gpu_spec)
    checked = {}
    target_syms = {
        "_add_rmsnorm_fwd_kernel",
        "_add_rmsnorm_bwd_kernel",
        "_fused_gate_bwd_kernel",
        "_bw_sigmoid_fwd_kernel",
        "_bw_sigmoid_bwd_kernel",
        "_qkv_silu_l2norm_dpre_bwd_kernel",
        "_qkv_conv_dx_bwd_kernel",
        "_rope_packed_kernel",
        "_fused_candidate_topk_packed",
    }
    for row in cache_rows:
        sym = row.get("symbol", "")
        if sym in target_syms:
            checked[sym] = max(checked.get(sym, 0), int(row.get("n_spills", 0)))
            if sym in ("_bw_sigmoid_fwd_kernel", "_bw_sigmoid_bwd_kernel", "_rope_packed_kernel"):
                assert int(row.get("n_regs", 999)) <= 64, f"{sym} regs too high: {row}"
            assert int(row.get("n_spills", 0)) == 0, f"Register spill detected in {sym}: {row}"
    print(
        f"[Gate 3] PASS: add_rmsnorm launches {n_eager}->{n_fused} | "
        f"mla_gate launches {n_eg_g}->{n_fu_g} | g_up bias launches {n_g3d}->{n_g2d} | "
        f"split_lin CatArray eliminated | zero-spill kernels={checked}"
    )


if __name__ == "__main__":
    test_gate0_muon_threshold_and_single_source_of_truth()
    test_gate0_triton_spill_free_config_contracts()
    test_gate0_block_state_dict_and_native_isolation()
    test_gate0_gdn2_split_linear_and_g_up_cpu_parity()
    test_gate1_gpu_fused_add_rmsnorm_parity()
    test_gate1_gpu_fused_gate_linear_bwd_parity()
    test_gate1_gpu_gdn2_fused_gates_and_conv_bwd_parity()
    test_gate1_gpu_rope_packed_and_hisa_router_parity()
    test_gate3_gpu_kernel_ledger_and_zero_spills()
    print("ALL TESTS PASSED")
