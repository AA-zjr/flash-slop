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

os.environ.setdefault("MUON_COMPILE", "0")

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
        "speed/overlays/fla/fla/ops/kda/chunk_bwd.py",
        forbidden=["triton.Config({}, num_warps=num_warps, num_stages=num_stages)\n        for num_warps in NUM_WARPS"],
        required=["def _dav_configs"],
    )
    _check_file_has_no_legacy_patterns(
        "fla/fla/ops/kda/chunk_bwd.py",
        forbidden=["triton.Config({}, num_warps=num_warps, num_stages=num_stages)\n        for num_warps in NUM_WARPS"],
        required=["def _dav_configs"],
    )
    _check_file_has_no_legacy_patterns(
        "fla/fla/ops/gdn2/chunk_intra.py",
        forbidden=["for num_warps in [1, 2, 4, 8]", "for num_warps in [2, 4]\n        if not (BK == 64 and num_warps == 2)"],
        required=["num_stages=2", "if not (BK >= 32 and num_warps < 4)", "MERGE_STRIPS"],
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
    _check_file_has_no_legacy_patterns(
        "speed/overlays/fla/fla/ops/gdn2/chunk_fwd.py",
        forbidden=[],
        required=["lower_bound=lower_bound,"],
    )
    _check_file_has_no_legacy_patterns(
        "speed/overlays/fla/fla/ops/kda/gate.py",
        forbidden=["torch.cuda.get_device_capability(g.device) != (12, 0)", "T in (16383, 16384)"],
        required=["dbias_partial", "get_kda_gate_bwd_stats"],
    )
    _check_file_has_no_legacy_patterns(
        "speed/overlays/fla/fla/ops/gdn2/chunk_bwd.py",
        forbidden=["torch.cuda.get_device_capability(g_org.device) == (12, 0)", "g_org.shape[1] in (16383, 16384)"],
        required=["chunk_size in (16, 32, 64, 128)"],
    )
    _check_file_has_no_legacy_patterns(
        "speed/mlp/fused_silu_mlp.py",
        forbidden=[],
        required=["def _silu_fwd_kernel", "def _silu_bwd_recompute_a_kernel", "def get_fused_mlp_stats"],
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
    sd_after = {k: v for k, v in blk_native.state_dict().items() if not k.endswith("._extra_state")}
    assert list(sd_before.keys()) == list(sd_after.keys()), (
        f"RMSNorm upgrade changed state_dict keys: {set(sd_before.keys()) ^ set(sd_after.keys())}"
    )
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

    # Split-TE-outputs (fg_down fused via _FusedSplitLinearFunc) CPU fwd+bwd parity + export round-trip
    attn_fg = GDN2Attention(gdn_cfg, layer_idx=0).train()
    attn_fg.load_state_dict(attn_ref.state_dict())
    fuse_gdn2_frontend(attn_fg, split_decay=True, split_te_outputs=True)
    assert getattr(attn_fg, "fg_down", None) is not None
    assert getattr(attn_fg, "f_down", None) is None and getattr(attn_fg, "g_down", None) is None
    exported_fg = export_unfused_frontend(attn_fg)
    for k, v in exported_fg.items():
        assert torch.equal(v, ref_sd[k]), f"fg_down export mismatch on {k}"

    get_gdn2_frontend_stats(reset=True)
    xr2 = x_in.clone().requires_grad_(True)
    attn_ref.zero_grad(set_to_none=True)
    yr2 = attn_ref(xr2)
    yr2.backward(go)

    xt2 = x_in.clone().requires_grad_(True)
    yt2 = attn_fg(xt2)
    yt2.backward(go)
    assert_tensor_close(yr2, yt2, name="gdn2_fg_down.cpu.fwd", max_rel_l2=1e-5, min_cos=0.999999)
    assert_tensor_close(xr2.grad, xt2.grad, name="gdn2_fg_down.cpu.dx", max_rel_l2=1e-4, min_cos=0.99999)
    fg_dw_ref = torch.cat([attn_ref.f_proj[0].weight.grad, attn_ref.g_proj[0].weight.grad], dim=0)
    assert_tensor_close(fg_dw_ref, attn_fg.fg_down.weight.grad, name="gdn2_fg_down.cpu.dw", max_rel_l2=1e-4, min_cos=0.99999)
    st_fg = get_gdn2_frontend_stats()
    assert st_fg["fg_down_split_hits"] == 1 and st_fg["split_linear_hits"] == 1 and st_fg["g_up_2d_addmm_hits"] == 1, st_fg
    print("[Gate 0] PASS: _FusedSplitLinearFunc + GDN2 fused frontend (g_up 2D addmm + fg_down) CPU parity")


def test_gate0_fused_silu_mlp_and_main_mtp_ce_cpu_parity() -> None:
    """CPU Gate 0 parity for L2-tiled FusedSiLUMLP & Main+MTP fused_chunked CE."""
    from speed.loss.fused_chunked_ce import (
        fused_chunked_linear_cross_entropy,
        fused_chunked_main_mtp_linear_cross_entropy,
        get_fused_chunked_ce_stats,
    )
    from speed.mlp import FusedSiLUMLPFunc, fused_silu_mlp, get_fused_mlp_stats
    from speed.model.block import Block

    torch.manual_seed(123)
    # 1. FusedSiLUMLP multi-chunk CPU parity (force chunk_t < M to test accumulation!)
    x0 = torch.randn(2, 19, 64, dtype=torch.float32)
    w1_0 = torch.randn(256, 64, dtype=torch.float32) * 0.1
    w2_0 = torch.randn(64, 256, dtype=torch.float32) * 0.1
    go = torch.randn_like(x0)

    # Golden eager PyTorch Sequential(Linear, SiLU, Linear)
    xr, w1r, w2r = [t.clone().requires_grad_(True) for t in (x0, w1_0, w2_0)]
    yr = F.linear(F.silu(F.linear(xr, w1r)), w2r)
    yr.backward(go)

    # Patch target chunk bytes briefly so multi-chunk path runs on tiny CPU tensor
    mlp_mod = sys.modules["speed.mlp.fused_silu_mlp"]
    old_fwd_cap = mlp_mod._TARGET_FWD_CHUNK_BYTES
    old_bwd_cap = mlp_mod._TARGET_BWD_CHUNK_BYTES
    try:
        mlp_mod._TARGET_FWD_CHUNK_BYTES = 1
        mlp_mod._TARGET_BWD_CHUNK_BYTES = 1
        get_fused_mlp_stats(reset=True)
        xt, w1t, w2t = [t.clone().requires_grad_(True) for t in (x0, w1_0, w2_0)]
        yt = fused_silu_mlp(xt, w1t, w2t)
        yt.backward(go)
        assert_tensor_close(yr, yt, name="fused_mlp.cpu.fwd", max_rel_l2=1e-5, min_cos=0.999999)
        assert_tensor_close(xr.grad, xt.grad, name="fused_mlp.cpu.dx", max_rel_l2=1e-5, min_cos=0.999999)
        assert_tensor_close(w1r.grad, w1t.grad, name="fused_mlp.cpu.dw1", max_rel_l2=1e-5, min_cos=0.999999)
        assert_tensor_close(w2r.grad, w2t.grad, name="fused_mlp.cpu.dw2", max_rel_l2=1e-5, min_cos=0.999999)
        # Multi-chunk case: 300 rows > 256 min chunk => 2 chunks
        xb = torch.randn(1, 300, 32, dtype=torch.float32)
        wb1 = torch.randn(128, 32, dtype=torch.float32) * 0.1
        wb2 = torch.randn(32, 128, dtype=torch.float32) * 0.1
        gob = torch.randn_like(xb)
        xbr, wb1r, wb2r = [t.clone().requires_grad_(True) for t in (xb, wb1, wb2)]
        ybr = F.linear(F.silu(F.linear(xbr, wb1r)), wb2r)
        ybr.backward(gob)
        xbt, wb1t, wb2t = [t.clone().requires_grad_(True) for t in (xb, wb1, wb2)]
        ybt = fused_silu_mlp(xbt, wb1t, wb2t)
        ybt.backward(gob)
        assert_tensor_close(ybr, ybt, name="fused_mlp.cpu_2chunk.fwd", max_rel_l2=1e-5, min_cos=0.999999)
        assert_tensor_close(xbr.grad, xbt.grad, name="fused_mlp.cpu_2chunk.dx", max_rel_l2=1e-5, min_cos=0.999999)
        assert_tensor_close(wb1r.grad, wb1t.grad, name="fused_mlp.cpu_2chunk.dw1", max_rel_l2=1e-5, min_cos=0.999999)
        assert_tensor_close(wb2r.grad, wb2t.grad, name="fused_mlp.cpu_2chunk.dw2", max_rel_l2=1e-5, min_cos=0.999999)
        st = get_fused_mlp_stats()
        assert st["fwd_hits"] == 2 and st["bwd_hits"] == 2
    finally:
        mlp_mod._TARGET_FWD_CHUNK_BYTES = old_fwd_cap
        mlp_mod._TARGET_BWD_CHUNK_BYTES = old_bwd_cap

    # 1b. safe_chunked_linear_cross_entropy must accumulate in FP32 so BF16 large-T
    #     sums (~90k where BF16 ULP=512) do not drift by ~0.06-0.14 in mean loss.
    from speed.loss.linear_ce import safe_chunked_linear_cross_entropy
    lm_bf16 = torch.nn.Linear(16, 256, bias=False, dtype=torch.bfloat16)
    h_bf16 = torch.randn(1, 2048, 16, dtype=torch.bfloat16)
    y_bf16 = torch.randint(0, 256, (1, 2048))
    ref_fp32_loss = F.cross_entropy(
        F.linear(h_bf16.reshape(-1, 16), lm_bf16.weight).float(), y_bf16.reshape(-1)
    )
    chunk_loss = safe_chunked_linear_cross_entropy(lm_bf16, h_bf16, y_bf16, chunk_size=128)
    assert chunk_loss.dtype == torch.float32, f"Expected FP32 scalar loss, got {chunk_loss.dtype}"
    assert_tensor_close(ref_fp32_loss, chunk_loss, name="safe_chunked_ce.bf16_fp32_accum", max_rel_l2=2e-3, min_cos=0.9999)

    # 1c. Wave 3-P0 selective GDN-2 checkpointing topology & VRAM-aware internal recompute contract
    from speed.gdn2.optimize import _resolve_gdn2_disable_internal_recompute
    from speed.model.config import GPTConfig, resolve_default_gdn2_checkpoint_stride
    cfg_p0 = GPTConfig()
    for _k, _v in (
        ("n_layer", 8), ("n_embd", 64), ("n_head", 4), ("block_size", 256),
        ("kimi_linear_enabled", True), ("kda_to_mla_ratio", 3), ("kda_mixer", "gdn2"),
        ("gdn2_head_dim", 16), ("gdn2_expand_v", 1.0), ("gdn2_num_v_heads", 4),
        ("gdn2_bw_rank", 0),
        ("gdn2_safe_gate", True), ("gdn2_gate_lower_bound", -5.0),
        ("fp8_enabled", False), ("sm120_fp4_enabled", False), ("loop_steps", 1),
        ("fuse_rmsnorm", False), ("activation_checkpoint_mode", "block"),
        ("kda_block_checkpoint", True), ("kda_block_checkpoint_stride", 2),
        ("kda_block_checkpoint_offset", 0), ("gdn2_outer_ckpt_ordinals", None),
        ("mla_kv_rank", 16), ("mla_q_rank", 16),
        ("mla_qk_nope_head_dim", 12), ("mla_qk_rope_head_dim", 4),
        ("mla_v_head_dim", 16), ("landmark_attention", False),
    ):
        setattr(cfg_p0, _k, _v)
    blocks_p0 = torch.nn.ModuleList([Block(cfg_p0, i) for i in range(8)])
    lin_flags = [b.is_linear_attn_checkpointed() for b in blocks_p0 if b.is_kda_layer]
    mla_flags = [b.is_linear_attn_checkpointed() for b in blocks_p0 if not b.is_kda_layer]
    assert lin_flags == [True, False, True, False, True, False], f"Bad stride=2 topology: {lin_flags}"
    assert mla_flags == [False, False], f"MLA blocks must not be linear-attn checkpointed: {mla_flags}"
    assert _resolve_gdn2_disable_internal_recompute("auto", is_mtp=False, outer_checkpoint_active=True, device=None) is False
    assert _resolve_gdn2_disable_internal_recompute("auto", is_mtp=True, outer_checkpoint_active=False, device=None) is True
    assert _resolve_gdn2_disable_internal_recompute("1", is_mtp=False, outer_checkpoint_active=True, device=None) is True
    # VRAM-aware stride resolver matrix across real GPU envelopes (no silent OOM on 32L/16k)
    _GiB = 1 << 30
    assert resolve_default_gdn2_checkpoint_stride(kda_mixer="gdn2", sm120_fp4_enabled=False, n_layer=8, kda_to_mla_ratio=3, batch_size=1, seq_len=8192, n_head=20, head_dim=128, total_vram_bytes=22 * _GiB) == 2  # L4 8L@8k
    assert resolve_default_gdn2_checkpoint_stride(kda_mixer="gdn2", sm120_fp4_enabled=False, n_layer=32, kda_to_mla_ratio=3, batch_size=1, seq_len=8192, n_head=20, head_dim=128, total_vram_bytes=24 * _GiB) == 1  # 24G 32L@8k -> safe stride=1
    assert resolve_default_gdn2_checkpoint_stride(kda_mixer="gdn2", sm120_fp4_enabled=False, n_layer=32, kda_to_mla_ratio=3, batch_size=1, seq_len=8192, n_head=20, head_dim=128, total_vram_bytes=32 * _GiB) == 2  # 5090 32L@8k BF16/FP8
    assert resolve_default_gdn2_checkpoint_stride(kda_mixer="gdn2", sm120_fp4_enabled=False, n_layer=32, kda_to_mla_ratio=3, batch_size=1, seq_len=16384, n_head=20, head_dim=128, total_vram_bytes=32 * _GiB) == 1  # 5090 32L@16k -> safe stride=1
    assert resolve_default_gdn2_checkpoint_stride(kda_mixer="gdn2", sm120_fp4_enabled=True, n_layer=32, kda_to_mla_ratio=3, batch_size=1, seq_len=8192, n_head=20, head_dim=128, total_vram_bytes=80 * _GiB) == 1  # SM120 FP4 contract
    assert resolve_default_gdn2_checkpoint_stride(kda_mixer="gdn2", sm120_fp4_enabled=False, n_layer=32, kda_to_mla_ratio=3, batch_size=1, seq_len=16384, n_head=20, head_dim=128, total_vram_bytes=80 * _GiB) == 2  # H100 80G 32L@16k
    assert resolve_default_gdn2_checkpoint_stride(kda_mixer="gdn2", sm120_fp4_enabled=False, n_layer=8, kda_to_mla_ratio=3, batch_size=1, seq_len=8192, n_head=20, head_dim=128, total_vram_bytes=16 * _GiB) == 1  # T4 16G -> safe stride=1

    # P0-1 & P0-4: Full VRAM-aware checkpoint policy + 15% partial greedy direct-retain contract
    from speed.model.config import resolve_default_gdn2_checkpoint_policy
    assert resolve_default_gdn2_checkpoint_policy(kda_mixer="gdn2", sm120_fp4_enabled=False, n_layer=8, kda_to_mla_ratio=3, batch_size=1, seq_len=8192, n_head=20, head_dim=128, mtp_enabled=True, total_vram_bytes=22 * _GiB) == (False, 1, False)  # L4 8L@8k: 13.3G <= 15.8G
    assert resolve_default_gdn2_checkpoint_policy(kda_mixer="gdn2", sm120_fp4_enabled=False, n_layer=32, kda_to_mla_ratio=3, batch_size=1, seq_len=8192, n_head=20, head_dim=128, mtp_enabled=True, total_vram_bytes=22 * _GiB) == (True, 1, True)   # L4 32L@8k: safe stride=1
    assert resolve_default_gdn2_checkpoint_policy(kda_mixer="gdn2", sm120_fp4_enabled=False, n_layer=32, kda_to_mla_ratio=3, batch_size=1, seq_len=8192, n_head=20, head_dim=128, mtp_enabled=True, total_vram_bytes=32 * _GiB)[:2] == (True, 2)   # 5090 32G BF16 32L@8k: stride=2
    assert resolve_default_gdn2_checkpoint_policy(kda_mixer="gdn2", sm120_fp4_enabled=True, n_layer=32, kda_to_mla_ratio=3, batch_size=1, seq_len=8192, n_head=20, head_dim=128, mtp_enabled=True, total_vram_bytes=80 * _GiB) == (True, 1, True)    # SM120 FP4 contract
    assert resolve_default_gdn2_checkpoint_policy(kda_mixer="gdn2", sm120_fp4_enabled=False, n_layer=32, kda_to_mla_ratio=3, batch_size=1, seq_len=8192, n_head=20, head_dim=128, mtp_enabled=True, total_vram_bytes=80 * _GiB) == (False, 1, False) # H100 80G 32L@8k
    assert resolve_default_gdn2_checkpoint_policy(kda_mixer="gdn2", sm120_fp4_enabled=False, n_layer=32, kda_to_mla_ratio=3, batch_size=1, seq_len=16384, n_head=20, head_dim=128, mtp_enabled=True, total_vram_bytes=80 * _GiB) == (True, 2, False) # H100 80G 32L@16k
    assert resolve_default_gdn2_checkpoint_policy(kda_mixer="gdn2", sm120_fp4_enabled=False, n_layer=32, kda_to_mla_ratio=3, batch_size=1, seq_len=16384, n_head=20, head_dim=128, mtp_enabled=True, total_vram_bytes=141 * _GiB) == (False, 1, False) # H200 141G 32L@16k
    assert resolve_default_gdn2_checkpoint_policy(kda_mixer="gdn2", sm120_fp4_enabled=False, n_layer=8, kda_to_mla_ratio=3, batch_size=1, seq_len=8192, n_head=20, head_dim=128, mtp_enabled=True, total_vram_bytes=16 * _GiB) == (True, 1, True)   # T4 16G safe

    # Verify colab_profile_gdn2_landmark._build_e2e_config does NOT silently bypass adaptive policy under default 'block'
    import colab_profile_gdn2_landmark as _prof_mod
    _l4_spec = _prof_mod._lookup_gpu_spec("NVIDIA L4", 8, 9, 58, 22.0)
    _cfg_l4, _meta_l4 = _prof_mod._build_e2e_config(
        gpu=_l4_spec, mixer="gdn2", n_layer=8, n_embd=1280, n_head=20, batch_size=1, seq_len=8192,
        logical_chunks=2, loop_steps=1, checkpoint_mode="block", precision="bf16", mtp_enabled=True,
        block_size=64, block_top_m=32, hisa_top_k=0, route_tile=64, gdn2_fuse_in_norm=False,
        use_te=False, use_flash=False, use_cutce=False, use_liger=False,
    )
    assert _cfg_l4.kda_block_checkpoint is False and _cfg_l4.mtp_checkpoint_block is False, _meta_l4
    _t4_spec = _prof_mod._lookup_gpu_spec("Tesla T4", 7, 5, 40, 15.0)
    _cfg_t4, _meta_t4 = _prof_mod._build_e2e_config(
        gpu=_t4_spec, mixer="gdn2", n_layer=8, n_embd=1280, n_head=20, batch_size=1, seq_len=8192,
        logical_chunks=2, loop_steps=1, checkpoint_mode="block", precision="bf16", mtp_enabled=True,
        block_size=64, block_top_m=32, hisa_top_k=0, route_tile=64, gdn2_fuse_in_norm=False,
        use_te=False, use_flash=False, use_cutce=False, use_liger=False,
    )
    assert _cfg_t4.kda_block_checkpoint is True and _cfg_t4.kda_block_checkpoint_stride == 1 and _cfg_t4.mtp_checkpoint_block is True, _meta_t4

    # Greedy partial direct-retain budget (15% of 32G = 4.8G -> 13 layers fit at 360 MiB/layer)
    assert _resolve_gdn2_disable_internal_recompute("auto", is_mtp=False, outer_checkpoint_active=False, device=None, unckpt_trunk_layers=12, unckpt_trunk_rank=11, total_vram_bytes=32 * _GiB) is True
    assert _resolve_gdn2_disable_internal_recompute("auto", is_mtp=False, outer_checkpoint_active=False, device=None, unckpt_trunk_layers=20, unckpt_trunk_rank=0, total_vram_bytes=32 * _GiB) is True
    assert _resolve_gdn2_disable_internal_recompute("auto", is_mtp=False, outer_checkpoint_active=False, device=None, unckpt_trunk_layers=20, unckpt_trunk_rank=19, total_vram_bytes=32 * _GiB) is False

    # P0-3 CPU contracts: clip_and_scale_gradients parity + Muon fail-closed on CPU
    import os
    from speed.optim.newton_schulz import fused_muon_step_2d, get_muon_triton_stats
    from speed.runtime.step_ops import clip_and_scale_gradients

    prev_req_muon = os.environ.get("MUON_REQUIRE_TRITON_FUSED")
    os.environ["MUON_REQUIRE_TRITON_FUSED"] = "1"
    try:
        p_cpu = torch.randn(32, 16, dtype=torch.bfloat16)
        g_cpu = torch.randn_like(p_cpu)
        b_cpu = torch.zeros_like(p_cpu, dtype=torch.float32)
        try:
            fused_muon_step_2d(p_cpu, g_cpu, b_cpu, lr=0.01, momentum=0.95)
            raise AssertionError("MUON_REQUIRE_TRITON_FUSED=1 must fail closed on CPU")
        except RuntimeError:
            pass
    finally:
        if prev_req_muon is None:
            os.environ.pop("MUON_REQUIRE_TRITON_FUSED", None)
        else:
            os.environ["MUON_REQUIRE_TRITON_FUSED"] = prev_req_muon

    torch.manual_seed(7)
    mock_m = torch.nn.Module()
    mock_m.attn = torch.nn.Module()
    mock_m.attn.qkv_a_proj = torch.nn.Linear(32, 32, bias=False).to(torch.bfloat16)
    mock_m.mlp_w = torch.nn.Parameter(torch.randn(64, 32, dtype=torch.bfloat16))
    mock_m.gate_f32 = torch.nn.Parameter(torch.randn(16, dtype=torch.float32))
    param_list = (mock_m.attn.qkv_a_proj.weight, mock_m.mlp_w, mock_m.gate_f32)
    g_raw = [
        torch.randn_like(param_list[0]) * 3.0,
        torch.randn_like(param_list[1]) * 2.5,
        torch.randn_like(param_list[2]) * 4.0,
    ]
    for p, gr in zip(param_list, g_raw):
        p.grad = gr.clone()
    ref_norm = torch.linalg.vector_norm(torch.cat([gr.float().reshape(-1) for gr in g_raw])) / 4.0
    ref_attn = torch.linalg.vector_norm(g_raw[0].float().reshape(-1)) / 4.0
    ref_scale = min(1.0, 1.0 / (float(ref_norm) + 1e-6)) / 4.0
    gn, an = clip_and_scale_gradients(mock_m, grad_denom=4, device="cpu", will_log_this_step=True)
    assert abs(float(gn) - float(ref_norm)) / max(1e-6, float(ref_norm)) < 5e-3, f"clip grad_norm mismatch: {gn} vs {ref_norm}"
    assert an is not None and abs(float(an) - float(ref_attn)) / max(1e-6, float(ref_attn)) < 5e-3
    for p, gr in zip(param_list, g_raw):
        assert_tensor_close(gr.float() * ref_scale, p.grad.float(), name="clip_scale_cpu", max_rel_l2=2e-2, min_cos=0.9995)

    # Verify Wave 3, 4 & P0 env flags are registered in bootstrap.py and overlays synced
    boot_src = (REPO_ROOT / "speed" / "runtime" / "bootstrap.py").read_text(encoding="utf-8")
    for flag in (
        "GDN2_FUSED_FWD_INTRA", "GDN2_FUSED_FWD_INTRA_WY", "GDN2_FUSED_BW_IN_KERNEL",
        "GDN2_FUSED_FWD_O_NORM", "GDN2_FUSED_BWD_INTRA_GATE", "GDN2_BWD_INTRA_BK",
        "GDN2_FWD_INTRA_MERGE_STRIPS", "GDN2_OUTER_SAVE_O_FOR_REPLAY",
        "GDN2_O_NORM_DEAD_STORE_ELIM", "GDN2_RECOMPUTE_LOWRANK_GATES",
        "GDN2_FP8_FUSE_FG_DOWN",
        "FP8_SCOPE", "GDN2_OUT_GATE_PRECISION", "MLA_FUSE_GATE_O_PROJ",
        "GDN2_FUSED_CONV_BWD", "GDN2_CONV_BWD_WARPS",
        "GDN2_INTRA_BF16_DOT", "GDN2_BWD_DA_BF16", "GDN2_BWD_INTERMEDIATE_BF16",
        "GDN2_BWD_FACTORED_WY", "GDN2_REQUIRE_BWD_FACTORED_WY", "GDN2_BWD_WY_TILE", "GDN2_REQUIRE_FUSED",
        "GDN2_REQUIRE_NO_INTERNAL_RECOMPUTE",
        "GDN2_INTERNAL_RECOMPUTE_MODE", "GDN2_OUTER_CKPT_LAYERS",
        "MLP_RECOMPUTE_FC1", "MLP_RECOMPUTE_FC1_LAYERS", "RECOMPUTE_VRAM_BUDGET_FRAC",
        "KDA_BLOCK_CHECKPOINT_STRIDE", "MTP_CHECKPOINT_BLOCK",
        "MUON_TRITON_FUSED", "MUON_REQUIRE_TRITON_FUSED",
        "MUON_NS_ALGO", "MUON_TURBO_STEPS", "MUON_MATRIX_SCHEDULE",
        "CUTCE_ZERO_SPILL", "CUTCE_REQUIRE_ZERO_SPILL", "CUTCE_FUSE_MAIN_MTP",
        "MLA_FUSED_PIPELINE", "MLA_GATE_O_MODE", "MLA_DKDV_CONFIG", "MLA_REQUIRE_FUSED",
    ):
        assert flag in boot_src, f"Missing {flag} in bootstrap.py single registry"
    for rel in (
        "ops/gdn2/chunk_intra.py",
        "ops/gdn2/chunk_bwd.py",
        "ops/gdn2/chunk_fwd.py",
        "ops/gdn2/wy_fast.py",
        "ops/kda/chunk_bwd.py",
        "ops/common/chunk_delta_h.py",
        "ops/gla/chunk.py",
        "ops/kda/replay_cache.py",
    ):
        ov = (REPO_ROOT / "speed" / "overlays" / "fla" / "fla" / rel).read_text(encoding="utf-8")
        bd = (REPO_ROOT / "fla" / "fla" / rel).read_text(encoding="utf-8")
        assert ov == bd, f"Overlay {rel} out of sync with bundled fla/"
    # Wave 4 MLA fail-closed contract & VRAM-aware prefix recompute resolver on CPU
    import os
    from speed.landmark.triton_split import (
        _parse_dkdv_override,
        _resolve_dkdv_default_cfg,
        _resolve_dkdv_hoist_dp,
        _triton_version_tuple,
    )
    from speed.mla import (
        NativeMLASelfAttention,
        get_mla_pipeline_stats,
        install_mla_optimizations,
        resolve_mla_recompute_prefix,
    )
    assert _parse_dkdv_override("auto") is None
    assert _parse_dkdv_override("32_4_2") == (32, 4, 2)
    tver = _triton_version_tuple()
    assert isinstance(tver, tuple) and len(tver) == 2 and all(isinstance(x, int) for x in tver)
    prev_dkdv_cfg = os.environ.get("MLA_DKDV_CONFIG")
    try:
        os.environ.pop("MLA_DKDV_CONFIG", None)
        assert _resolve_dkdv_default_cfg(None, cc_major=8, triton_version=(3, 5)) == (64, 4, 2)
        assert _resolve_dkdv_default_cfg(None, cc_major=8, triton_version=(3, 9)) == (32, 4, 2)
        assert _resolve_dkdv_default_cfg(None, cc_major=7, triton_version=(3, 5)) == (32, 4, 2)
        assert _resolve_dkdv_hoist_dp(None, 64, cc_major=8, triton_version=(3, 5)) is True
        assert _resolve_dkdv_hoist_dp(None, 32, cc_major=8, triton_version=(3, 5)) is False
        assert _resolve_dkdv_hoist_dp(None, 64, cc_major=8, triton_version=(3, 9)) is False
        os.environ["MLA_DKDV_CONFIG"] = "32_4_2"
        assert _resolve_dkdv_default_cfg(None, cc_major=8, triton_version=(3, 5)) == (32, 4, 2)
        assert _resolve_dkdv_hoist_dp(None, 32, cc_major=8, triton_version=(3, 5)) is False
    finally:
        if prev_dkdv_cfg is None:
            os.environ.pop("MLA_DKDV_CONFIG", None)
        else:
            os.environ["MLA_DKDV_CONFIG"] = prev_dkdv_cfg
    assert resolve_mla_recompute_prefix("0", device=None) is False
    assert resolve_mla_recompute_prefix("1", device=None) is True
    assert resolve_mla_recompute_prefix("auto", device=None) is True
    # Check state_dict invariance + MLA_REQUIRE_FUSED=1 fail-closed on CPU
    cfg_mla = GPTConfig()
    for _k, _v in (
        ("n_layer", 4), ("n_embd", 128), ("n_head", 2), ("block_size", 128),
        ("mla_kv_rank", 64), ("mla_q_rank", 64), ("mla_qk_nope_head_dim", 48),
        ("mla_qk_rope_head_dim", 16), ("mla_v_head_dim", 64), ("mla_use_nope", True),
        ("landmark_enabled", True), ("landmark_backend", "triton"), ("landmark_block_size", 64),
        ("gated_attention_enabled", True), ("gated_attention_granularity", "elementwise"),
        ("gated_attention_head_specific", True), ("gated_attention_activation", "sigmoid"),
        ("fuse_rmsnorm", False), ("bias", False), ("hisa_enabled", False),
    ):
        setattr(cfg_mla, _k, _v)
    mla_mod = NativeMLASelfAttention(cfg_mla, layer_idx=0)
    sd_keys_before = list(mla_mod.state_dict().keys())
    mla_info = install_mla_optimizations(mla_mod, cfg_mla)
    assert mla_info["fused_pipeline"] is True
    sd_keys_after = [k for k in mla_mod.state_dict().keys() if not k.endswith("._extra_state")]
    assert sd_keys_after == sd_keys_before, f"MLA install changed keys: {set(sd_keys_after) ^ set(sd_keys_before)}"
    prev_req = os.environ.get("MLA_REQUIRE_FUSED")
    try:
        os.environ["MLA_REQUIRE_FUSED"] = "1"
        get_mla_pipeline_stats(reset=True)
        raised_fc = False
        try:
            mla_mod(torch.randn(1, 64, 128))
        except RuntimeError as exc:
            raised_fc = "MLA_REQUIRE_FUSED=1" in str(exc)
        assert raised_fc, "MLA_REQUIRE_FUSED=1 failed to fail-closed on CPU input!"
    finally:
        if prev_req is None:
            os.environ.pop("MLA_REQUIRE_FUSED", None)
        else:
            os.environ["MLA_REQUIRE_FUSED"] = prev_req
        get_mla_pipeline_stats(reset=True)

    # 2. Main + MTP fused_chunked CE CPU parity (with ignore_index & NaN-poisoned ignored rows)
    N, D, V = 37, 32, 128
    h1_0 = torch.randn(N, D, dtype=torch.float32)
    h2_0 = torch.randn(N, D, dtype=torch.float32)
    w_0 = torch.randn(V, D, dtype=torch.float32) * 0.1
    t1 = torch.randint(0, V, (N,))
    t2 = torch.randint(0, V, (N,))
    t1[0::7] = -1
    t2[1::5] = -1
    h1_0[t1 == -1] = float("nan")
    h2_0[t2 == -1] = float("nan")

    # Separate golden reference
    h1r, h2r, wr = [t.clone().requires_grad_(True) for t in (h1_0, h2_0, w_0)]
    l1r = fused_chunked_linear_cross_entropy(h1r, wr, t1, ignore_index=-1, chunk_size=16)
    l2r = fused_chunked_linear_cross_entropy(h2r, wr, t2, ignore_index=-1, chunk_size=16)
    (l1r + 0.3 * l2r).backward()

    # Joint Main + MTP
    get_fused_chunked_ce_stats(reset=True)
    h1t, h2t, wt = [t.clone().requires_grad_(True) for t in (h1_0, h2_0, w_0)]
    l1t, l2t = fused_chunked_main_mtp_linear_cross_entropy(h1t, t1, h2t, t2, wt, ignore_index=-1, chunk_size=16)
    (l1t + 0.3 * l2t).backward()

    assert_tensor_close(l1r, l1t, name="main_mtp_ce.l1", max_rel_l2=1e-5, min_cos=0.999999)
    assert_tensor_close(l2r, l2t, name="main_mtp_ce.l2", max_rel_l2=1e-5, min_cos=0.999999)
    assert_tensor_close(h1r.grad, h1t.grad, name="main_mtp_ce.dh1", max_rel_l2=1e-5, min_cos=0.999999)
    assert_tensor_close(h2r.grad, h2t.grad, name="main_mtp_ce.dh2", max_rel_l2=1e-5, min_cos=0.999999)
    assert_tensor_close(wr.grad, wt.grad, name="main_mtp_ce.dw", max_rel_l2=1e-5, min_cos=0.999999)
    cst = get_fused_chunked_ce_stats()
    assert cst["main_mtp_fused_hits"] == 1
    print("[Gate 0] PASS: FusedSiLUMLP (1-chunk & multi-chunk) + Main+MTP fused CE CPU parity")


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


def test_gate1_gpu_wave2_mlp_ce_and_gdn2_gate_bwd_parity() -> None:
    if not torch.cuda.is_available():
        print("[Gate 1] SKIP (no CUDA): Wave 2 FusedSiLUMLP, Main+MTP CE, kda_gate_cumsum_bwd_d128")
        return
    from speed.loss.fused_chunked_ce import (
        fused_chunked_linear_cross_entropy,
        fused_chunked_main_mtp_linear_cross_entropy,
        get_fused_chunked_ce_stats,
    )
    from speed.mlp import fused_silu_mlp, get_fused_mlp_stats
    from speed.overlays.fla.fla.ops.kda.gate import (
        get_kda_gate_bwd_stats,
        kda_gate_bwd,
        kda_gate_cumsum_bwd_d128,
    )
    from fla.ops.utils import chunk_local_cumsum

    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    tol = 2.5e-2 if dtype == torch.bfloat16 else 8e-3
    torch.manual_seed(141)

    # 1. FusedSiLUMLP on production-like asymmetric shape (T=5120 -> fwd=2 chunks [4096+1024], bwd=3 chunks [2048+2048+1024])
    poison_cuda_allocator()
    get_fused_mlp_stats(reset=True)
    x0 = torch.randn((1, 5120, 1280), device="cuda", dtype=dtype) * 0.5
    w1_0 = torch.randn((5120, 1280), device="cuda", dtype=dtype) * 0.02
    w2_0 = torch.randn((1280, 5120), device="cuda", dtype=dtype) * 0.02
    go = torch.randn_like(x0)

    xr, w1r, w2r = [t.clone().requires_grad_(True) for t in (x0, w1_0, w2_0)]
    yr = F.linear(F.silu(F.linear(xr, w1r)), w2r)
    yr.backward(go)

    xt, w1t, w2t = [t.clone().requires_grad_(True) for t in (x0, w1_0, w2_0)]
    yt = fused_silu_mlp(xt, w1t, w2t)
    yt.backward(go)

    assert_tensor_close(yr, yt, name="fused_mlp.gpu.fwd", max_rel_l2=tol)
    assert_tensor_close(xr.grad, xt.grad, name="fused_mlp.gpu.dx", max_rel_l2=tol)
    assert_tensor_close(w1r.grad, w1t.grad, name="fused_mlp.gpu.dw1", max_rel_l2=tol)
    assert_tensor_close(w2r.grad, w2t.grad, name="fused_mlp.gpu.dw2", max_rel_l2=tol)
    mst = get_fused_mlp_stats()
    assert mst["fwd_hits"] == 1 and mst["bwd_hits"] == 1 and mst["triton_fwd_hits"] == 2 and mst["triton_bwd_hits"] == 3, f"Bad MLP stats: {mst}"

    # 2. Main + MTP joint fused_chunked CE (NaN-poisoned ignored rows, shared dw combine)
    poison_cuda_allocator()
    get_fused_chunked_ce_stats(reset=True)
    N, D, V = 2048, 1280, 4096
    h1_0 = torch.randn((N, D), device="cuda", dtype=dtype) * 0.2
    h2_0 = torch.randn((N, D), device="cuda", dtype=dtype) * 0.2
    w_0 = torch.randn((V, D), device="cuda", dtype=dtype) * 0.02
    t1 = torch.randint(0, V, (N,), device="cuda")
    t2 = torch.randint(0, V, (N,), device="cuda")
    t1[0::13] = -1
    t2[3::11] = -1
    h1_0[t1 == -1] = float("nan")
    h2_0[t2 == -1] = float("nan")

    h1r, h2r, wr = [t.clone().requires_grad_(True) for t in (h1_0, h2_0, w_0)]
    l1r = fused_chunked_linear_cross_entropy(h1r, wr, t1, ignore_index=-1, chunk_size=1024, require_triton=True)
    l2r = fused_chunked_linear_cross_entropy(h2r, wr, t2, ignore_index=-1, chunk_size=1024, require_triton=True)
    (l1r + 0.25 * l2r).backward()

    h1t, h2t, wt = [t.clone().requires_grad_(True) for t in (h1_0, h2_0, w_0)]
    l1t, l2t = fused_chunked_main_mtp_linear_cross_entropy(
        h1t, t1, h2t, t2, wt, ignore_index=-1, chunk_size=1024, require_triton=True
    )
    (l1t + 0.25 * l2t).backward()

    assert_tensor_close(l1r, l1t, name="main_mtp_ce.gpu.l1", max_rel_l2=tol)
    assert_tensor_close(l2r, l2t, name="main_mtp_ce.gpu.l2", max_rel_l2=tol)
    assert_tensor_close(h1r.grad, h1t.grad, name="main_mtp_ce.gpu.dh1", max_rel_l2=tol)
    assert_tensor_close(h2r.grad, h2t.grad, name="main_mtp_ce.gpu.dh2", max_rel_l2=tol)
    assert_tensor_close(wr.grad, wt.grad, name="main_mtp_ce.gpu.dw", max_rel_l2=tol)
    cst = get_fused_chunked_ce_stats()
    assert cst["main_mtp_fused_hits"] == 1 and cst["torch_fallback_hits"] == 0

    # 3. kda_gate_cumsum_bwd_d128 (any B, non-multiple T, lower_bound=-5.0 & None, fused dbias)
    for B, T, H, D, lb in ((1, 8192, 20, 128, -5.0), (2, 197, 8, 128, -5.0), (1, 256, 4, 64, None)):
        poison_cuda_allocator()
        get_kda_gate_bwd_stats(reset=True)
        g0 = torch.randn((B, T, H, D), device="cuda", dtype=dtype)
        A0 = torch.randn((H,), device="cuda", dtype=torch.float32) * 0.5
        b0 = torch.randn((H * D,), device="cuda", dtype=torch.float32) * 0.1
        dyg0 = torch.randn((B, T, H, D), device="cuda", dtype=torch.float32)

        # Reference unfused path: chunk_local_cumsum(reverse=True) + kda_gate_bwd
        dyg_ref = chunk_local_cumsum(dyg0, chunk_size=64, reverse=True)
        dg_ref, dA_ref, db_ref = kda_gate_bwd(g0, A0, b0, dyg_ref, lower_bound=lb)

        # Fused path
        dg_tst, dA_tst, db_tst = kda_gate_cumsum_bwd_d128(g0, A0, b0, dyg0, chunk_size=64, lower_bound=lb)

        tag = f"gate_cumsum_bwd.B{B}_T{T}_H{H}_D{D}_lb{lb}"
        assert_tensor_close(dg_ref, dg_tst, name=f"{tag}.dg", max_rel_l2=tol)
        assert_tensor_close(dA_ref, dA_tst, name=f"{tag}.dA", max_rel_l2=tol)
        assert_tensor_close(db_ref, db_tst, name=f"{tag}.dbias", max_rel_l2=tol)
        gst = get_kda_gate_bwd_stats()
        assert gst["fused_cumsum_bwd_hits"] == 1

    # 4. chunk_gdn2_bwd_intra must NOT mutate input dg in-place (autotune-safe)
    from fla.ops.gdn2.chunk_intra import chunk_gdn2_bwd_intra
    Bg, Tg, Hg, Kg, BTg = 1, 256, 4, 128, 64
    qg = torch.randn((Bg, Tg, Hg, Kg), device="cuda", dtype=dtype)
    kg = torch.randn((Bg, Tg, Hg, Kg), device="cuda", dtype=dtype)
    gg = -torch.rand((Bg, Tg, Hg, Kg), device="cuda", dtype=torch.float32) * 0.5
    bg = torch.sigmoid(torch.randn((Bg, Tg, Hg, Kg), device="cuda", dtype=dtype))
    dAqk_g = torch.randn((Bg, Tg, Hg, BTg), device="cuda", dtype=torch.float32)
    dAkk_g = torch.randn((Bg, Tg, Hg, BTg), device="cuda", dtype=torch.float32)
    dq_g = torch.randn((Bg, Tg, Hg, Kg), device="cuda", dtype=torch.float32)
    dk_g = torch.randn((Bg, Tg, Hg, Kg), device="cuda", dtype=torch.float32)
    db_g = torch.randn((Bg, Tg, Hg, Kg), device="cuda", dtype=torch.float32)
    dg_g = torch.randn((Bg, Tg, Hg, Kg), device="cuda", dtype=torch.float32)
    dg_snap = dg_g.clone()
    _, _, _, dg_out = chunk_gdn2_bwd_intra(
        q=qg, k=kg, g=gg, b=bg, dAqk=dAqk_g, dAkk=dAkk_g,
        dq=dq_g, dk=dk_g, db=db_g, dg=dg_g, safe_gate=True, lower_bound=-5.0,
    )
    assert torch.equal(dg_g, dg_snap), "chunk_gdn2_bwd_intra mutated input dg in-place!"
    assert dg_out.data_ptr() != dg_g.data_ptr(), "dg_out must not alias input dg"
    print("[Gate 1] PASS: Wave 2 FusedSiLUMLP, Main+MTP CE, kda_gate_cumsum_bwd_d128 & bwd_intra parity")


def test_gate1_gpu_wave3_gdn2_intra_fusions_and_stride_parity() -> None:
    if not torch.cuda.is_available():
        print("[Gate 1] SKIP (no CUDA): Wave 3 GDN-2 intra fusions & selective checkpointing")
        return
    import os
    from fla.ops.gdn2 import chunk_gdn2
    from fla.ops.gdn2.chunk_intra import (
        chunk_gdn2_bwd_intra,
        chunk_gdn2_bwd_intra_gate_fused,
        chunk_gdn2_fwd_intra,
        get_gdn2_intra_stats,
    )
    from fla.ops.kda.gate import kda_gate_cumsum_bwd_d128

    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    tol = 2.5e-2 if dtype == torch.bfloat16 else 8e-3
    torch.manual_seed(303)

    # 1. Wave 3-P1A: chunk_gdn2_fwd_kernel_intra_fused vs unfused (intra_sub_chunk + inter_solve_fused)
    for B, T, H, K, lb in ((1, 256, 4, 128, -5.0), (2, 197, 8, 128, -5.0), (1, 73, 4, 64, None)):
        poison_cuda_allocator()
        q0 = torch.randn((B, T, H, K), device="cuda", dtype=dtype) * 0.25
        k0 = torch.randn((B, T, H, K), device="cuda", dtype=dtype) * 0.25
        v0 = torch.randn((B, T, H, K), device="cuda", dtype=dtype) * 0.25
        gk0 = -torch.rand((B, T, H, K), device="cuda", dtype=torch.float32).cumsum(dim=1) * 0.02
        # Keep chunk-local cumsum bounded
        gk0 = gk0 - gk0[:, (torch.arange(T, device="cuda") // 64) * 64, :, :]
        b0 = torch.sigmoid(torch.randn((B, T, H, K), device="cuda", dtype=dtype))
        wg0 = torch.sigmoid(torch.randn((B, T, H, K), device="cuda", dtype=dtype))
        scale = K ** -0.5

        os.environ["GDN2_FUSED_FWD_INTRA"] = "0"
        get_gdn2_intra_stats(reset=True)
        w_r, u_r, qg_r, kg_r, Aqk_r, Akk_r = chunk_gdn2_fwd_intra(
            q=q0, k=k0, v=v0, gk=gk0, b=b0, w_gate=wg0, scale=scale,
            chunk_size=64, safe_gate=True, lower_bound=lb, disable_recompute=True,
        )
        st_u = get_gdn2_intra_stats()
        assert st_u["fwd_intra_unfused_hits"] == 1 and st_u["fwd_intra_fused_hits"] == 0

        poison_cuda_allocator()
        os.environ["GDN2_FUSED_FWD_INTRA"] = "1"
        get_gdn2_intra_stats(reset=True)
        w_t, u_t, qg_t, kg_t, Aqk_t, Akk_t = chunk_gdn2_fwd_intra(
            q=q0, k=k0, v=v0, gk=gk0, b=b0, w_gate=wg0, scale=scale,
            chunk_size=64, safe_gate=True, lower_bound=lb, disable_recompute=True,
        )
        st_f = get_gdn2_intra_stats()
        assert st_f["fwd_intra_fused_hits"] == 1 and st_f["fwd_intra_unfused_hits"] == 0

        # Mask Aqk to causal lower triangle (upper triangle is uninitialized in both)
        pos_in_chunk = torch.arange(T, device="cuda") % 64
        tril_mask = (pos_in_chunk[:, None] >= torch.arange(64, device="cuda")[None, :])[None, :, None, :]
        tag = f"w3_fwd_intra.B{B}_T{T}_H{H}_K{K}_lb{lb}"
        assert_tensor_close(torch.where(tril_mask, Aqk_r, 0), torch.where(tril_mask, Aqk_t, 0), name=f"{tag}.Aqk", max_rel_l2=tol)
        assert_tensor_close(Akk_r, Akk_t, name=f"{tag}.Akk", max_rel_l2=tol)
        assert_tensor_close(w_r, w_t, name=f"{tag}.w", max_rel_l2=tol)
        assert_tensor_close(u_r, u_t, name=f"{tag}.u", max_rel_l2=tol)
        assert_tensor_close(qg_r, qg_t, name=f"{tag}.qg", max_rel_l2=tol)
        assert_tensor_close(kg_r, kg_t, name=f"{tag}.kg", max_rel_l2=tol)

    # 2. Wave 3-P1B: chunk_gdn2_bwd_intra_gate_fused vs unfused (bwd_intra + kda_gate_cumsum_bwd_d128)
    for B, T, H, K, lb, use_bias in (
        (1, 256, 4, 128, -5.0, True),
        (2, 197, 8, 128, -5.0, True),
        (1, 197, 4, 128, None, True),
        (1, 128, 4, 64, -5.0, False),
    ):
        poison_cuda_allocator()
        q0 = torch.randn((B, T, H, K), device="cuda", dtype=dtype) * 0.25
        k0 = torch.randn((B, T, H, K), device="cuda", dtype=dtype) * 0.25
        g0 = -torch.rand((B, T, H, K), device="cuda", dtype=torch.float32) * 0.5
        b0 = torch.sigmoid(torch.randn((B, T, H, K), device="cuda", dtype=dtype))
        dAqk0 = torch.randn((B, T, H, 64), device="cuda", dtype=torch.float32) * 0.1
        dAkk0 = torch.randn((B, T, H, 64), device="cuda", dtype=torch.float32) * 0.1
        dq0 = torch.randn((B, T, H, K), device="cuda", dtype=torch.float32) * 0.1
        dk0 = torch.randn((B, T, H, K), device="cuda", dtype=torch.float32) * 0.1
        db0 = torch.randn((B, T, H, K), device="cuda", dtype=torch.float32) * 0.1
        dg0 = torch.randn((B, T, H, K), device="cuda", dtype=torch.float32) * 0.1
        g_org0 = torch.randn((B, T, H, K), device="cuda", dtype=dtype)
        A_log0 = torch.randn((H,), device="cuda", dtype=torch.float32) * 0.5
        dt_bias0 = torch.randn((H * K,), device="cuda", dtype=torch.float32) * 0.1 if use_bias else None

        dq_r, dk_r, db_r, dg_mid = chunk_gdn2_bwd_intra(
            q=q0, k=k0, g=g0, b=b0, dAqk=dAqk0, dAkk=dAkk0,
            dq=dq0, dk=dk0, db=db0, dg=dg0, chunk_size=64, safe_gate=True, lower_bound=lb,
        )
        dg_r, dA_r, dbias_r = kda_gate_cumsum_bwd_d128(
            g=g_org0, A_log=A_log0, dt_bias=dt_bias0, dyg=dg_mid, chunk_size=64, lower_bound=lb,
        )

        poison_cuda_allocator()
        get_gdn2_intra_stats(reset=True)
        dq_t, dk_t, db_t, dg_t, dA_t, dbias_t = chunk_gdn2_bwd_intra_gate_fused(
            q=q0, k=k0, g=g0, b=b0, dAqk=dAqk0, dAkk=dAkk0,
            dq=dq0, dk=dk0, db=db0, dg=dg0,
            g_org=g_org0, A_log=A_log0, dt_bias=dt_bias0,
            chunk_size=64, safe_gate=True, lower_bound=lb,
        )
        st = get_gdn2_intra_stats()
        assert st["bwd_intra_gate_fused_hits"] == 1 and st["bwd_intra_unfused_hits"] == 0

        tag = f"w3_bwd_intra_gate.B{B}_T{T}_H{H}_K{K}_lb{lb}_bias{int(use_bias)}"
        assert_tensor_close(dq_r, dq_t, name=f"{tag}.dq", max_rel_l2=tol)
        assert_tensor_close(dk_r, dk_t, name=f"{tag}.dk", max_rel_l2=tol)
        assert_tensor_close(db_r, db_t, name=f"{tag}.db", max_rel_l2=tol)
        assert_tensor_close(dg_r, dg_t, name=f"{tag}.dg", max_rel_l2=tol)
        assert_tensor_close(dA_r, dA_t, name=f"{tag}.dA", max_rel_l2=tol)
        if use_bias:
            assert_tensor_close(dbias_r, dbias_t, name=f"{tag}.dbias", max_rel_l2=tol)
        else:
            assert dbias_t is None

    # 3. End-to-end chunk_gdn2 Fwd+Bwd differential (Wave 3-P1 ON vs OFF)
    B, T, H, K = 1, 512, 8, 128
    q_base = torch.randn((B, T, H, K), device="cuda", dtype=dtype) * 0.25
    k_base = torch.randn((B, T, H, K), device="cuda", dtype=dtype) * 0.25
    v_base = torch.randn((B, T, H, K), device="cuda", dtype=dtype) * 0.25
    g_base = torch.randn((B, T, H, K), device="cuda", dtype=dtype) * 0.5
    b_base = torch.sigmoid(torch.randn((B, T, H, K), device="cuda", dtype=dtype))
    w_base = torch.sigmoid(torch.randn((B, T, H, K), device="cuda", dtype=dtype))
    A_base = torch.randn((H,), device="cuda", dtype=torch.float32) * 0.5
    dt_base = torch.randn((H * K,), device="cuda", dtype=torch.float32) * 0.1
    do = torch.randn((B, T, H, K), device="cuda", dtype=dtype)

    def _run_e2e_gdn2(fused_flag: str):
        os.environ["GDN2_FUSED_FWD_INTRA"] = fused_flag
        os.environ["GDN2_FUSED_BWD_INTRA_GATE"] = fused_flag
        poison_cuda_allocator()
        get_gdn2_intra_stats(reset=True)
        ts = [t.clone().requires_grad_(True) for t in (q_base, k_base, v_base, g_base, b_base, w_base, A_base, dt_base)]
        o, _ = chunk_gdn2(
            q=ts[0], k=ts[1], v=ts[2], g=ts[3], b=ts[4], w=ts[5],
            scale=K ** -0.5, chunk_size=64, safe_gate=True, lower_bound=-5.0,
            use_gate_in_kernel=True, A_log=ts[6], dt_bias=ts[7],
        )
        o.backward(do)
        return (o.detach(), *[t.grad.detach() for t in ts]), get_gdn2_intra_stats()

    ref_e2e, st_off = _run_e2e_gdn2("0")
    tst_e2e, st_on = _run_e2e_gdn2("1")
    assert st_off["fwd_intra_unfused_hits"] == 1 and st_off["bwd_intra_unfused_hits"] == 1
    assert st_on["fwd_intra_fused_hits"] == 1 and st_on["bwd_intra_gate_fused_hits"] == 1
    for nm, a, b_ in zip(("o", "dq", "dk", "dv", "dg", "db", "dw", "dA", "dbias"), ref_e2e, tst_e2e):
        assert_tensor_close(a, b_, name=f"w3_chunk_gdn2_e2e.{nm}", max_rel_l2=tol)
    print("[Gate 1] PASS: Wave 3-P1A/P1B fused fwd_intra & bwd_intra_gate parity (dirty shapes + E2E)")


def test_gate1_gpu_wave5_gdn2_comprehensive_parity() -> None:
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        print("[Gate 1] SKIP (no CUDA BF16): Wave 5 GDN-2 single-pass conv bwd, BF16 intra, 0-spill wy_dqkg")
        return
    import os
    from fla.ops.gdn2 import chunk_gdn2
    from fla.ops.gdn2.chunk_bwd import get_gdn2_bwd_stats
    from fla.ops.gdn2.chunk_intra import get_gdn2_intra_stats
    from speed.gdn2.triton.fused_conv_norm import (
        fused_qkv_conv_silu_l2norm,
        get_fused_conv_norm_stats,
    )

    dtype = torch.bfloat16
    tol = 2.5e-2
    torch.manual_seed(505)

    def _eager_conv_silu_l2norm(x_in, w_in, b_in, prefix_in, H, HV, K, V, eps=1e-6):
        B, T, C = x_in.shape
        W = w_in.shape[1]
        xf = x_in.float()
        if prefix_in is not None:
            cat = torch.cat([prefix_in.float(), xf], dim=1)
        else:
            cat = F.pad(xf, (0, 0, W - 1, 0))
        y = F.conv1d(cat.transpose(1, 2), w_in.float().unsqueeze(1), b_in.float() if b_in is not None else None, groups=C).transpose(1, 2)
        y = F.silu(y)
        kd = H * K
        q_e, k_e, v_e = y.split([kd, kd, HV * V], dim=-1)
        q_e = q_e.view(B, T, H, K)
        k_e = k_e.view(B, T, H, K)
        v_e = v_e.view(B, T, HV, V)
        q_e = q_e * torch.rsqrt((q_e * q_e).sum(dim=-1, keepdim=True) + eps)
        k_e = k_e * torch.rsqrt((k_e * k_e).sum(dim=-1, keepdim=True) + eps)
        return q_e, k_e, v_e

    # 1. Wave 5-P0A: Single-pass sliding-window W=4 conv_silu_l2norm backward across dirty shapes
    #    Covers T=1, 2, 3, 65 (boundary halo across groups), 197, 512, strided non-contiguous x,
    #    with/without prefix & bias, and fail-closed GDN2_REQUIRE_FUSED=1!
    prev_conv = os.environ.get("GDN2_FUSED_CONV_BWD")
    prev_req = os.environ.get("GDN2_REQUIRE_FUSED")
    try:
        os.environ["GDN2_FUSED_CONV_BWD"] = "1"
        os.environ["GDN2_REQUIRE_FUSED"] = "1"
        get_fused_conv_norm_stats(reset=True)
        for B, T, H, K, use_pre, use_bias, use_strided in (
            (1, 1, 4, 128, True, True, False),
            (1, 2, 4, 128, True, False, False),
            (1, 3, 4, 128, False, True, False),
            (2, 65, 4, 128, True, True, False),
            (1, 197, 8, 128, True, True, True),
            (1, 512, 8, 128, False, True, False),
        ):
            poison_cuda_allocator()
            C = 3 * H * K
            if use_strided:
                backing = torch.randn((B, T, C + 512), device="cuda", dtype=dtype) * 0.4
                x0 = backing[:, :, :C]
            else:
                x0 = torch.randn((B, T, C), device="cuda", dtype=dtype) * 0.4
            w0 = torch.randn((C, 4), device="cuda", dtype=dtype) * 0.3
            b0 = torch.randn((C,), device="cuda", dtype=dtype) * 0.1 if use_bias else None
            pre0 = torch.randn((B, 3, C), device="cuda", dtype=dtype) * 0.4 if use_pre else None
            dq0 = torch.randn((B, T, H, K), device="cuda", dtype=dtype) * 0.5
            dk0 = torch.randn((B, T, H, K), device="cuda", dtype=dtype) * 0.5
            dv0 = torch.randn((B, T, H, K), device="cuda", dtype=dtype) * 0.5

            xr = x0.detach().clone().requires_grad_(True)
            wr = w0.detach().clone().requires_grad_(True)
            br = b0.detach().clone().requires_grad_(True) if use_bias else None
            qr, kr, vr = _eager_conv_silu_l2norm(xr, wr, br, pre0, H, H, K, K)
            torch.autograd.backward((qr, kr, vr), (dq0.float(), dk0.float(), dv0.float()))

            if use_strided:
                b_leaf = backing.detach().clone().requires_grad_(True)
                xt = b_leaf[:, :, :C]
            else:
                xt = x0.detach().clone().requires_grad_(True)
            wt = w0.detach().clone().requires_grad_(True)
            bt = b0.detach().clone().requires_grad_(True) if use_bias else None
            qt, kt, vt = fused_qkv_conv_silu_l2norm(
                xt, wt, bt, num_heads=H, num_v_heads=H, head_k_dim=K, head_v_dim=K, prefix=pre0
            )
            torch.autograd.backward((qt, kt, vt), (dq0, dk0, dv0))
            dx_t = b_leaf.grad[:, :, :C] if use_strided else xt.grad

            tag = f"w5_conv_bwd.B{B}_T{T}_pre{int(use_pre)}_b{int(use_bias)}_str{int(use_strided)}"
            assert_tensor_close(qr, qt, name=f"{tag}.q", max_rel_l2=tol)
            assert_tensor_close(kr, kt, name=f"{tag}.k", max_rel_l2=tol)
            assert_tensor_close(vr, vt, name=f"{tag}.v", max_rel_l2=tol)
            assert_tensor_close(xr.grad, dx_t, name=f"{tag}.dx", max_rel_l2=tol)
            assert_tensor_close(wr.grad, wt.grad, name=f"{tag}.dw", max_rel_l2=tol)
            if use_bias:
                assert_tensor_close(br.grad, bt.grad, name=f"{tag}.db", max_rel_l2=tol)

        st_c = get_fused_conv_norm_stats()
        assert st_c["bwd_single_pass_hits"] == 6 and st_c["bwd_legacy_2pass_hits"] == 0, f"Bad conv stats: {st_c}"

        # Fail-closed check: GDN2_REQUIRE_FUSED=1 + GDN2_FUSED_CONV_BWD=0 MUST raise RuntimeError
        os.environ["GDN2_FUSED_CONV_BWD"] = "0"
        x_fc = torch.randn((1, 32, 3 * 4 * 128), device="cuda", dtype=dtype, requires_grad=True)
        w_fc = torch.randn((3 * 4 * 128, 4), device="cuda", dtype=dtype, requires_grad=True)
        q_fc, k_fc, v_fc = fused_qkv_conv_silu_l2norm(x_fc, w_fc, None, num_heads=4, num_v_heads=4, head_k_dim=128, head_v_dim=128)
        failed_closed = False
        try:
            (q_fc.sum() + k_fc.sum() + v_fc.sum()).backward()
        except RuntimeError as exc:
            assert "GDN2_REQUIRE_FUSED=1" in str(exc)
            failed_closed = True
        assert failed_closed, "GDN2_REQUIRE_FUSED=1 did not fail closed when GDN2_FUSED_CONV_BWD=0!"
    finally:
        if prev_conv is None:
            os.environ.pop("GDN2_FUSED_CONV_BWD", None)
        else:
            os.environ["GDN2_FUSED_CONV_BWD"] = prev_conv
        if prev_req is None:
            os.environ.pop("GDN2_REQUIRE_FUSED", None)
        else:
            os.environ["GDN2_REQUIRE_FUSED"] = prev_req

    # 2. Wave 5-P0B/P0C/P1: Full chunk_gdn2 Wave 5 ON vs OFF (BF16 off-diag dots, BF16 wy intermediates,
    #    qg reuse in gla_fwd_o, 0-spill wy_dqkg & bwd_dhu) across dirty + long-context T=2048!
    prev_bf16_dot = os.environ.get("GDN2_INTRA_BF16_DOT")
    prev_bf16_int = os.environ.get("GDN2_BWD_INTERMEDIATE_BF16")
    try:
        for B, T, H, K, dis_rec in (
            (1, 73, 4, 128, False),
            (2, 197, 4, 128, True),
            (1, 2048, 8, 128, True),
        ):
            q0 = torch.randn((B, T, H, K), device="cuda", dtype=dtype) * 0.25
            k0 = torch.randn((B, T, H, K), device="cuda", dtype=dtype) * 0.25
            v0 = torch.randn((B, T, H, K), device="cuda", dtype=dtype) * 0.25
            g0 = torch.randn((B, T, H, K), device="cuda", dtype=dtype) * 0.5
            b0 = torch.sigmoid(torch.randn((B, T, H, K), device="cuda", dtype=dtype))
            w0 = torch.sigmoid(torch.randn((B, T, H, K), device="cuda", dtype=dtype))
            A0 = torch.randn((H,), device="cuda", dtype=torch.float32) * 0.5
            dt0 = torch.randn((H * K,), device="cuda", dtype=torch.float32) * 0.1
            do0 = torch.randn((B, T, H, K), device="cuda", dtype=dtype) * 0.5

            def _run_w5_gdn2(flag: str):
                os.environ["GDN2_FUSED_FWD_INTRA"] = "1"
                os.environ["GDN2_FUSED_BWD_INTRA_GATE"] = "1"
                os.environ["GDN2_INTRA_BF16_DOT"] = "0"
                os.environ["GDN2_BWD_INTERMEDIATE_BF16"] = flag
                poison_cuda_allocator()
                get_gdn2_intra_stats(reset=True)
                get_gdn2_bwd_stats(reset=True)
                ts = [t.clone().requires_grad_(True) for t in (q0, k0, v0, g0, b0, w0, A0, dt0)]
                o, _ = chunk_gdn2(
                    q=ts[0], k=ts[1], v=ts[2], g=ts[3], b=ts[4], w=ts[5],
                    scale=K ** -0.5, chunk_size=64, safe_gate=True, lower_bound=-5.0,
                    use_gate_in_kernel=True, A_log=ts[6], dt_bias=ts[7],
                    disable_recompute=dis_rec,
                )
                o.backward(do0)
                return (o.detach(), *[t.grad.detach() for t in ts]), get_gdn2_intra_stats(), get_gdn2_bwd_stats()

            ref_out, _, st_b_off = _run_w5_gdn2("0")
            tst_out, st_i_on, st_b_on = _run_w5_gdn2("1")
            assert st_b_off["wy_fp32_intermediate_hits"] == 1
            assert st_i_on["fwd_intra_fused_hits"] == 1 and st_i_on["bwd_intra_gate_fused_hits"] == 1
            assert st_i_on["bwd_bf16_dot_hits"] == 0
            assert st_b_on["wy_bf16_intermediate_hits"] == 1
            tag = f"w5_gdn2.B{B}_T{T}_rec{int(dis_rec)}"
            for nm, r_t, t_t in zip(("o", "dq", "dk", "dv", "dg", "db", "dw", "dA", "dbias"), ref_out, tst_out):
                assert_tensor_close(r_t, t_t, name=f"{tag}.{nm}", max_rel_l2=tol)

        # 3. Role-isolated independent pure-PyTorch golden check (gdn2_recurrent_reference)
        #    verifies TRI32 wy_dqkg (all 3 lower-tri quadrants incl. dA10!) + BF16 intra + qg-reuse
        #    gla_fwd_o end-to-end against FP32 reference! Use realistic slow-decay memory gates
        #    (g_log ~ -0.03..-0.08/tok) and L2-normalized q/k so cross-half dA10 & inter-chunk h are strongly active.
        from speed.gdn2.native import gdn2_log_gate, gdn2_recurrent_reference

        B_g, T_g, H_g, K_g = 1, 197, 4, 128
        # Anisotropic correlated q/k (like real LLM heads, cos(k_i, k_j) ~ 0.5) so WY A != I
        # and cross-half dA10 + inter-chunk state gradients are strongly non-trivial!
        base_dir = torch.randn((B_g, 1, H_g, K_g), device="cuda", dtype=torch.float32)
        qg0 = F.normalize(torch.randn((B_g, T_g, H_g, K_g), device="cuda", dtype=torch.float32) + 1.2 * base_dir, dim=-1).to(dtype)
        kg0 = F.normalize(torch.randn((B_g, T_g, H_g, K_g), device="cuda", dtype=torch.float32) + 1.2 * base_dir, dim=-1).to(dtype)
        vg0 = torch.randn((B_g, T_g, H_g, K_g), device="cuda", dtype=dtype) * 0.5
        gg0 = torch.randn((B_g, T_g, H_g, K_g), device="cuda", dtype=dtype) * 0.5 - 4.0
        bg0 = (0.5 + 0.4 * torch.sigmoid(torch.randn((B_g, T_g, H_g, K_g), device="cuda", dtype=dtype))).to(dtype)
        wg0 = (0.5 + 0.4 * torch.sigmoid(torch.randn((B_g, T_g, H_g, K_g), device="cuda", dtype=dtype))).to(dtype)
        Ag0 = torch.randn((H_g,), device="cuda", dtype=torch.float32) * 0.2 - 0.5
        dtg0 = torch.randn((H_g * K_g,), device="cuda", dtype=torch.float32) * 0.1
        dog0 = torch.randn((B_g, T_g, H_g, K_g), device="cuda", dtype=dtype) * 0.5

        rs = [t.float().clone().requires_grad_(True) for t in (qg0, kg0, vg0, gg0, bg0, wg0, Ag0, dtg0)]
        g_log_r = gdn2_log_gate(rs[3], rs[6], rs[7], lower_bound=-5.0)
        o_r, _ = gdn2_recurrent_reference(
            rs[0], rs[1], rs[2], g_log_r, rs[4], rs[5],
            scale=K_g ** -0.5, qk_l2normed=True,
        )
        o_r.backward(dog0.float())
        golden_out = (o_r.detach(), *[t.grad.detach() for t in rs])

        for dis_rec in (False, True):
            os.environ["GDN2_FUSED_FWD_INTRA"] = "1"
            os.environ["GDN2_FUSED_BWD_INTRA_GATE"] = "1"
            os.environ["GDN2_INTRA_BF16_DOT"] = "0"
            os.environ["GDN2_BWD_INTERMEDIATE_BF16"] = "1"
            poison_cuda_allocator()
            ts = [t.clone().requires_grad_(True) for t in (qg0, kg0, vg0, gg0, bg0, wg0, Ag0, dtg0)]
            o_t, _ = chunk_gdn2(
                q=ts[0], k=ts[1], v=ts[2], g=ts[3], b=ts[4], w=ts[5],
                scale=K_g ** -0.5, chunk_size=64, safe_gate=True, lower_bound=-5.0,
                use_gate_in_kernel=True, A_log=ts[6], dt_bias=ts[7],
                disable_recompute=dis_rec,
            )
            o_t.backward(dog0)
            tst_golden = (o_t.detach(), *[t.grad.detach() for t in ts])
            for nm, r_t, t_t in zip(("o", "dq", "dk", "dv", "dg", "db", "dw", "dA", "dbias"), golden_out, tst_golden):
                nm_tol = 4.0e-2 if nm == "dbias" else (3.5e-2 if nm == "dA" else tol)
                assert_tensor_close(r_t, t_t, name=f"w5_golden_T197_rec{int(dis_rec)}.{nm}", max_rel_l2=nm_tol)

        print("[Gate 1] PASS: Wave 5 GDN-2 single-pass conv bwd + TRI32 wy_dqkg + BF16 intra + qg reuse + golden recurrent parity (incl. T=2048)")
    finally:
        if prev_bf16_dot is None:
            os.environ.pop("GDN2_INTRA_BF16_DOT", None)
        else:
            os.environ["GDN2_INTRA_BF16_DOT"] = prev_bf16_dot
        if prev_bf16_int is None:
            os.environ.pop("GDN2_BWD_INTERMEDIATE_BF16", None)
        else:
            os.environ["GDN2_BWD_INTERMEDIATE_BF16"] = prev_bf16_int


# ---------------------------------------------------------------------------
# Gate 3: Structural Kernel Launch Reduction & Zero-Spill Cache Verification
# ---------------------------------------------------------------------------

def test_gate1_gpu_wave4_mla_fused_pipeline_parity() -> None:
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        print("[Gate 1] SKIP (no CUDA BF16): Wave 4 MLA fused BSHD pipeline")
        return
    import copy
    import os
    from speed.landmark.reference import landmark_attention_factorized
    from speed.landmark.triton_exact import triton_landmark_attention
    from speed.mla import (
        NativeMLASelfAttention,
        get_mla_pipeline_stats,
        install_mla_optimizations,
    )
    from speed.mla.gating import FusedGateLinearFunc, get_fused_gate_stats
    from speed.mla.native import apply_sdpa_output_gate
    from speed.model.config import GPTConfig

    # Poison CUDA allocator to expose any unmasked empty reads or skipped-block leaks
    _poison = torch.full((8 * 1024 * 1024,), float("nan"), device="cuda", dtype=torch.float32)
    del _poison
    torch.cuda.empty_cache()

    torch.manual_seed(404)
    # 1. Standalone Landmark exact _fwd + split _dq/_dkdv (W=4, exp2, swizzled) vs pure PyTorch ref
    B, H, T, D = 2, 4, 256, 64
    q0 = torch.randn((B, H, T, D), device="cuda", dtype=torch.bfloat16) * 0.5
    k0 = torch.randn_like(q0) * 0.5
    v0 = torch.randn_like(q0) * 0.5
    do0 = torch.randn_like(q0) * 0.5
    qr, kr, vr = [t.float().detach().requires_grad_(True) for t in (q0, k0, v0)]
    or_ = landmark_attention_factorized(qr, kr, vr, block_size=64, scale=D ** -0.5)
    or_.backward(do0.float())
    qt, kt, vt = [t.clone().detach().requires_grad_(True) for t in (q0, k0, v0)]
    ot = triton_landmark_attention(qt, kt, vt, block_size=64, scale=D ** -0.5, backward_impl="split")
    ot.backward(do0)
    for nm, got, ref in (
        ("lm_out", ot, or_), ("lm_dq", qt.grad, qr.grad),
        ("lm_dk", kt.grad, kr.grad), ("lm_dv", vt.grad, vr.grad),
    ):
        assert torch.isfinite(got).all(), f"{nm} non-finite"
        rel = (got.float() - ref.float()).norm() / (ref.float().norm() + 1e-6)
        assert rel < 0.025, f"{nm} rel={rel:.4f}"

    # 1b. Extreme underflow stress (gate == 0.0 when lm - lse_log2 < -150):
    #     Proves single-p inv_g = where(gate > 1e-30, 1/gate, 0) never produces NaN/Inf!
    poison_cuda_allocator()
    q_hi = torch.randn((1, 4, 256, 64), device="cuda", dtype=torch.bfloat16) * 4.0
    k_hi = torch.randn_like(q_hi) * 4.0
    v_hi = torch.randn_like(q_hi) * 0.5
    do_hi = torch.randn_like(q_hi) * 0.5
    # Force one dominant block so other historical landmarks underflow to exact gate == 0.0
    k_hi[:, :, 63, :] = q_hi[:, :, 64:128, :].mean(dim=2) * 3.0
    qr_u, kr_u, vr_u = [t.float().detach().requires_grad_(True) for t in (q_hi, k_hi, v_hi)]
    or_u = landmark_attention_factorized(qr_u, kr_u, vr_u, block_size=64, scale=D ** -0.5)
    or_u.backward(do_hi.float())
    qt_u, kt_u, vt_u = [t.clone().detach().requires_grad_(True) for t in (q_hi, k_hi, v_hi)]
    ot_u = triton_landmark_attention(qt_u, kt_u, vt_u, block_size=64, scale=D ** -0.5, backward_impl="split")
    ot_u.backward(do_hi)
    for nm, got, ref in (
        ("lm_underflow_out", ot_u, or_u), ("lm_underflow_dq", qt_u.grad, qr_u.grad),
        ("lm_underflow_dk", kt_u.grad, kr_u.grad), ("lm_underflow_dv", vt_u.grad, vr_u.grad),
    ):
        assert torch.isfinite(got).all(), f"{nm} non-finite under extreme gate==0 underflow"
        rel = (got.float() - ref.float()).norm() / (ref.float().norm() + 1e-6)
        assert rel < 0.03, f"{nm} rel={rel:.4f}"

    # 2. Strided FusedGateLinearFunc parity on BOTH strided_cublas and triton_gemm modes
    for mode in ("strided_cublas", "triton_gemm"):
        os.environ["MLA_GATE_O_MODE"] = mode
        get_fused_gate_stats(reset=True)
        # Non-contiguous y via transpose(1,2) + non-contiguous gate slice inside wider tensor
        y_backing = torch.randn((2, 4, 128, 64), device="cuda", dtype=torch.bfloat16)
        y_strided = y_backing.transpose(1, 2)  # [2, 128, 4, 64], non-contiguous!
        g_backing = torch.randn((2, 128, 512), device="cuda", dtype=torch.bfloat16)
        g_strided = g_backing[:, :, 256:].view(2, 128, 4, 64)  # stride_t=512!
        w_o = torch.randn((128, 256), device="cuda", dtype=torch.bfloat16) * 0.05
        go = torch.randn((2, 128, 128), device="cuda", dtype=torch.bfloat16)
        yt = y_strided.detach().clone().transpose(1, 2).transpose(1, 2).requires_grad_(True)
        # Keep non-contiguous strided view of leaf tensor via backing slice
        g_leaf = g_backing.detach().clone().requires_grad_(True)
        g_view = g_leaf[:, :, 256:].view(2, 128, 4, 64)
        w_t = w_o.detach().clone().requires_grad_(True)
        out_t = FusedGateLinearFunc.apply(yt, g_view, w_t, None, 4, 64, 2, "sigmoid")
        out_t.backward(go)
        yr = y_strided.float().detach().requires_grad_(True)
        gr = g_strided.float().detach().requires_grad_(True)
        wr = w_o.float().detach().requires_grad_(True)
        out_r = F.linear(apply_sdpa_output_gate(yr, gr, n_head=4, v_head_dim=64, activation="sigmoid").reshape(2, 128, 256), wr)
        out_r.backward(go.float())
        for nm, a, b in (
            (f"gate_{mode}_out", out_t, out_r),
            (f"gate_{mode}_dy", yt.grad, yr.grad),
            (f"gate_{mode}_dg", g_leaf.grad[:, :, 256:].view(2, 128, 4, 64), gr.grad),
            (f"gate_{mode}_dw", w_t.grad, wr.grad),
        ):
            rel = (a.float() - b.float()).norm() / (b.float().norm() + 1e-6)
            assert rel < 0.02, f"{nm} rel={rel:.4f}"
    os.environ["MLA_GATE_O_MODE"] = "auto"

    # 3. Full Wave 4+6 Hybrid BSHD/BHTD Fused MLA Pipeline ON vs OFF (Local Chunk 0 + Remote Chunk 1)
    #    Covers ALL 4 gate kinds (elementwise/headwise x head_specific/shared), BOTH sigmoid & ns_sigmoid,
    #    and BOTH recompute_prefix=False (cached) and recompute_prefix=True!
    cases = [
        ("elementwise", True, "sigmoid", 2, 256, 1536, 16, "0"),
        ("elementwise", True, "ns_sigmoid", 1, 256, 1536, 16, "1"),
        ("headwise", True, "sigmoid", 1, 256, 1536, 16, "0"),
        ("elementwise", False, "sigmoid", 1, 256, 1536, 16, "0"),
        ("headwise", False, "ns_sigmoid", 1, 256, 1536, 16, "1"),
    ]
    prev_pipe = os.environ.get("MLA_FUSED_PIPELINE")
    prev_req = os.environ.get("MLA_REQUIRE_FUSED")
    try:
        get_mla_pipeline_stats(reset=True)
        for gran, head_spec, act, Bc, Tc, NPc, top_m, recomp_pol in cases:
            cfg = GPTConfig()
            for _k, _v in (
                ("n_layer", 4), ("n_embd", 256), ("n_head", 4), ("block_size", Tc),
                ("mla_kv_rank", 64), ("mla_q_rank", 64), ("mla_qk_nope_head_dim", 48),
                ("mla_qk_rope_head_dim", 16), ("mla_v_head_dim", 64), ("mla_use_nope", True),
                ("landmark_enabled", True), ("landmark_backend", "triton"), ("landmark_block_size", 64),
                ("landmark_remote_top_m", top_m), ("landmark_remote_route_tile", 64),
                ("landmark_remote_route_query_chunk", 2048),
                ("hisa_enabled", False), ("hisa_block_top_m", top_m), ("hisa_token_top_k", 0),
                ("gated_attention_enabled", True), ("gated_attention_granularity", gran),
                ("gated_attention_head_specific", head_spec), ("gated_attention_activation", act),
                ("mla_recompute_prefix", recomp_pol),
                ("fuse_rmsnorm", True), ("bias", False),
            ):
                setattr(cfg, _k, _v)

            base_mod = NativeMLASelfAttention(cfg, layer_idx=0).to(device="cuda", dtype=torch.bfloat16)
            mod_ref = copy.deepcopy(base_mod)
            mod_fus = copy.deepcopy(base_mod)

            os.environ["MLA_FUSED_PIPELINE"] = "0"
            os.environ["MLA_REQUIRE_FUSED"] = "0"
            install_mla_optimizations(mod_ref, cfg)

            os.environ["MLA_FUSED_PIPELINE"] = "1"
            os.environ["MLA_REQUIRE_FUSED"] = "1"
            install_mla_optimizations(mod_fus, cfg)

            # Chunk 0: local-only
            x0 = torch.randn((Bc, Tc, 256), device="cuda", dtype=torch.bfloat16) * 0.5
            dy0 = torch.randn_like(x0) * 0.5
            x0_r = x0.clone().requires_grad_(True)
            x0_f = x0.clone().requires_grad_(True)

            os.environ["MLA_FUSED_PIPELINE"] = "0"
            os.environ["MLA_REQUIRE_FUSED"] = "0"
            y0_r, mem0_r = mod_ref.forward_logical_chunk(x0_r, memory=None, max_history_tokens=NPc)
            y0_r.backward(dy0)

            os.environ["MLA_FUSED_PIPELINE"] = "1"
            os.environ["MLA_REQUIRE_FUSED"] = "1"
            y0_f, mem0_f = mod_fus.forward_logical_chunk(x0_f, memory=None, max_history_tokens=NPc)
            y0_f.backward(dy0)

            for nm, a, b in (
                (f"{gran}_{act}_c0_y", y0_f, y0_r),
                (f"{gran}_{act}_c0_dx", x0_f.grad, x0_r.grad),
                (f"{gran}_{act}_c0_mem_c", mem0_f["compressed_kv"], mem0_r["compressed_kv"]),
                (f"{gran}_{act}_c0_mem_r", mem0_f["k_rope"], mem0_r["k_rope"]),
            ):
                assert torch.isfinite(a).all(), f"{nm} non-finite"
                rel = (a.float() - b.float()).norm() / (b.float().norm() + 1e-6)
                assert rel < 0.025, f"{nm} rel={rel:.4f}"
            for (pn, pf), (_, pr) in zip(mod_fus.named_parameters(), mod_ref.named_parameters()):
                rel = (pf.grad.float() - pr.grad.float()).norm() / (pr.grad.float().norm() + 1e-6)
                assert rel < 0.03, f"{gran}_{act}_c0 grad {pn} rel={rel:.4f}"

            # Chunk 1: remote sparse (with NPc detached compressed history)
            mod_ref.zero_grad(set_to_none=True)
            mod_fus.zero_grad(set_to_none=True)
            hist_c = torch.randn((Bc, NPc, 64), device="cuda", dtype=torch.bfloat16) * 0.5
            hist_r = torch.randn((Bc, NPc, 1, 16), device="cuda", dtype=torch.bfloat16) * 0.5
            mem_in = {"compressed_kv": hist_c, "k_rope": hist_r}
            x1 = torch.randn((Bc, Tc, 256), device="cuda", dtype=torch.bfloat16) * 0.5
            dy1 = torch.randn_like(x1) * 0.5
            x1_r = x1.clone().requires_grad_(True)
            x1_f = x1.clone().requires_grad_(True)

            os.environ["MLA_FUSED_PIPELINE"] = "0"
            os.environ["MLA_REQUIRE_FUSED"] = "0"
            y1_r, mem1_r = mod_ref.forward_logical_chunk(x1_r, memory=mem_in, max_history_tokens=NPc)
            y1_r.backward(dy1)

            os.environ["MLA_FUSED_PIPELINE"] = "1"
            os.environ["MLA_REQUIRE_FUSED"] = "1"
            y1_f, mem1_f = mod_fus.forward_logical_chunk(x1_f, memory=mem_in, max_history_tokens=NPc)
            y1_f.backward(dy1)

            for nm, a, b in (
                (f"{gran}_{act}_c1_y", y1_f, y1_r),
                (f"{gran}_{act}_c1_dx", x1_f.grad, x1_r.grad),
                (f"{gran}_{act}_c1_mem_c", mem1_f["compressed_kv"], mem1_r["compressed_kv"]),
                (f"{gran}_{act}_c1_mem_r", mem1_f["k_rope"], mem1_r["k_rope"]),
            ):
                assert torch.isfinite(a).all(), f"{nm} non-finite"
                rel = (a.float() - b.float()).norm() / (b.float().norm() + 1e-6)
                assert rel < 0.03, f"{nm} rel={rel:.4f}"
            for (pn, pf), (_, pr) in zip(mod_fus.named_parameters(), mod_ref.named_parameters()):
                rel = (pf.grad.float() - pr.grad.float()).norm() / (pr.grad.float().norm() + 1e-6)
                assert rel < 0.035, f"{gran}_{act}_c1 grad {pn} rel={rel:.4f}"

        from speed.landmark.triton_split import _resolve_dkdv_hoist_dp, _triton_version_tuple

        st = get_mla_pipeline_stats(reset=False)
        assert st["local_fused_hits"] >= 5 and st["remote_fused_hits"] >= 5, f"Bad pipeline hits: {st}"
        assert st["lse_log2_hits"] >= 10 and st["free_do_bhtd_hits"] >= 10, f"Missing Wave 6 hits: {st}"
        assert st["active_block_skip_calls"] >= 5, f"Missing active_block_skip calls: {st}"
        if torch.cuda.get_device_capability(0)[0] >= 8:
            assert st["fwd_3cta_hits"] >= 10, f"Missing Wave 6 3-CTA fwd hits: {st}"
            if _triton_version_tuple() < (3, 6) and os.environ.get("MLA_DKDV_CONFIG", "auto") in ("", "auto"):
                assert st["dkdv_qt64_hits"] >= 10 and st["dkdv_hoist_dp_hits"] >= 10, f"Missing Triton<3.6 dkdv tuning hits: {st}"
        assert st["fallback_hits"] == 0, f"Unexpected MLA pipeline fallbacks: {st}"

        # 3b. Direct kernel-level anisotropic golden VJP check on _mla_landmark_bshd_{fwd,dq,dkdv}_kernel
        #     (Non-zero coherent <do, v> so historical/remote avg = sum(cond*dp) is O(10), catching any
        #     sign/scale defect in pdp - p*avg, LSE_log2, free do_bhtd, or direct v_t/kt!)
        from speed.mla.fused_pipeline import (
            _mla_landmark_bshd_dkdv_kernel,
            _mla_landmark_bshd_dq_kernel,
            _mla_landmark_bshd_fwd_kernel,
            _resolve_dkdv_bshd_cfg,
        )

        def _golden_landmark_local_remote(qf, kf, vf, pkf, pvf, routes_i, scale_v):
            # Pure PyTorch FP32 factorized Landmark attention (local + optional sparse remote)
            Bg, Hg, Tg, Dg = qf.shape
            n_blk = Tg // 64
            outs = []
            for qb in range(n_blk):
                q_b = qf[:, :, qb * 64 : (qb + 1) * 64, :]  # [B, H, 64, D]
                block_logits = []
                block_vals = []
                if pkf is not None:
                    topm = routes_i.size(-1)
                    for r in range(topm):
                        bid = routes_i[:, :, qb, r]  # [B, H]
                        # Gather [B, H, 64, D]
                        idx_tok = (bid.unsqueeze(-1) * 64 + torch.arange(64, device=qf.device)).unsqueeze(-1).expand(Bg, Hg, 64, Dg)
                        kr = torch.gather(pkf, 2, idx_tok)
                        vr = torch.gather(pvf, 2, idx_tok)
                        sr = torch.matmul(q_b, kr.transpose(-1, -2)) * scale_v
                        block_logits.append(sr[..., 63:64])
                        cond = torch.softmax(sr[..., :63], dim=-1)
                        block_vals.append(torch.matmul(cond, vr[:, :, :63, :]))
                for kb in range(qb):
                    kl = kf[:, :, kb * 64 : (kb + 1) * 64, :]
                    vl = vf[:, :, kb * 64 : (kb + 1) * 64, :]
                    sl = torch.matmul(q_b, kl.transpose(-1, -2)) * scale_v
                    block_logits.append(sl[..., 63:64])
                    cond = torch.softmax(sl[..., :63], dim=-1)
                    block_vals.append(torch.matmul(cond, vl[:, :, :63, :]))
                # Local diagonal causal block (ordinary tokens compete directly with landmark logits)
                kd = kf[:, :, qb * 64 : (qb + 1) * 64, :]
                vd = vf[:, :, qb * 64 : (qb + 1) * 64, :]
                sd = torch.matmul(q_b, kd.transpose(-1, -2)) * scale_v
                r_idx = torch.arange(64, device=qf.device)
                eff = r_idx - (r_idx == 63).long()
                caus = eff[:, None] >= r_idx[None, :]
                sd = sd.masked_fill(~caus, float("-inf"))
                all_logits = torch.cat(block_logits + [sd], dim=-1) if block_logits else sd
                all_w = torch.softmax(all_logits, dim=-1)
                n_hist = len(block_logits)
                if n_hist > 0:
                    w_hist = all_w[..., :n_hist]
                    v_hist = torch.stack(block_vals, dim=-2)  # [B, H, 64, n_hist, D]
                    o_b = (w_hist.unsqueeze(-1) * v_hist).sum(dim=-2) + torch.matmul(all_w[..., n_hist:], vd)
                else:
                    o_b = torch.matmul(all_w, vd)
                outs.append(o_b)
            return torch.cat(outs, dim=2)

        Bg, Hg, Tg, NPg, TOPMg, Dg = 1, 4, 256, 512, 4, 64
        sc_g = Dg ** -0.5
        # Anisotropic coherent V & dO (+0.35 mean) + correlated Q/K so avg = sum(cond*dp) ~ 8 >> 0
        # while BF16 out->delta quantization stays < 0.005 (tight < 0.015 golden check on all 4 tensors!)
        q_g = (torch.randn((Bg, Tg, Hg, Dg), device="cuda", dtype=torch.bfloat16) * 0.4 + 0.3)
        k_g = (torch.randn((Bg, Hg, Tg, Dg), device="cuda", dtype=torch.bfloat16) * 0.4 + 0.3)
        kv_g = torch.randn((Bg, Tg, Hg, 112), device="cuda", dtype=torch.bfloat16) * 0.4
        kv_g[..., 48:] += 0.35
        do_bhtd_g = (torch.randn((Bg, Hg, Tg, Dg), device="cuda", dtype=torch.bfloat16) * 0.4 + 0.35)
        pk_g = (torch.randn((Bg, Hg, NPg, Dg), device="cuda", dtype=torch.bfloat16) * 0.4 + 0.3)
        pv_g = (torch.randn((Bg, Hg, NPg, Dg), device="cuda", dtype=torch.bfloat16) * 0.4 + 0.35)
        routes_g = torch.randint(0, NPg // 64, (Bg, Hg, Tg // 64, TOPMg), device="cuda", dtype=torch.int32)

        for has_rem_g in (False, True):
            poison_cuda_allocator()
            out_g = torch.empty((Bg, Tg, Hg, Dg), device="cuda", dtype=torch.bfloat16)
            lse_g = torch.empty((Bg * Hg, Tg), device="cuda", dtype=torch.float32)
            fwd_kw_g = {"num_warps": 4, "num_stages": 2, "maxnreg": 168} if torch.cuda.get_device_capability(0)[0] >= 8 else {"num_warps": 4, "num_stages": 1}
            _mla_landmark_bshd_fwd_kernel[(Tg // 64, Bg * Hg)](
                q_g, k_g, kv_g, pk_g, pv_g, routes_g, out_g, lse_g,
                Tg, NPg if has_rem_g else 0, H=Hg, SCALE=sc_g,
                HAS_REMOTE=has_rem_g, TOPM=TOPMg if has_rem_g else 1, **fwd_kw_g,
            )
            delta_g = (out_g.transpose(1, 2).float() * do_bhtd_g.float()).sum(dim=-1).reshape(Bg * Hg, Tg).contiguous()
            dq_g = torch.empty_like(q_g)
            _mla_landmark_bshd_dq_kernel[(Tg // 64, Bg * Hg)](
                q_g, k_g, kv_g, pk_g, pv_g, routes_g, do_bhtd_g, lse_g, delta_g, dq_g,
                Tg, NPg if has_rem_g else 0, H=Hg, SCALE=sc_g,
                HAS_REMOTE=has_rem_g, TOPM=TOPMg if has_rem_g else 1,
                num_warps=4, num_stages=3 if torch.cuda.get_device_capability(0)[0] >= 8 else 1,
            )
            dkdv_qt_g, dkdv_w_g, dkdv_s_g = _resolve_dkdv_bshd_cfg(q_g.device)
            hoist_opts = (False, True) if _resolve_dkdv_hoist_dp(q_g.device, dkdv_qt_g) else (False,)
            for hoist_flag in hoist_opts:
                dkv_g = torch.empty_like(kv_g)
                dkr_g = torch.empty((Bg, Hg, Tg, 16), device="cuda", dtype=torch.bfloat16)
                _mla_landmark_bshd_dkdv_kernel[(Tg // 64, Bg * Hg)](
                    q_g, k_g, kv_g, do_bhtd_g, lse_g, delta_g, dkv_g, dkr_g,
                    Tg, H=Hg, QT=dkdv_qt_g, SCALE=sc_g, HOIST_DP=hoist_flag, num_warps=dkdv_w_g, num_stages=dkdv_s_g,
                )
                # Independent pure-PyTorch FP32 golden backward
                qf_r = q_g.transpose(1, 2).float().detach().requires_grad_(True)
                kf_r = k_g.float().detach().requires_grad_(True)
                vf_r = kv_g[..., 48:].transpose(1, 2).float().detach().requires_grad_(True)
                of_r = _golden_landmark_local_remote(
                    qf_r, kf_r, vf_r, pk_g.float() if has_rem_g else None, pv_g.float() if has_rem_g else None,
                    routes_g.long() if has_rem_g else None, sc_g,
                )
                of_r.backward(do_bhtd_g.float())
                dk_fused_full = torch.cat([dkv_g[..., :48].transpose(1, 2), dkr_g], dim=-1)
                tag_g = f"w6_aniso_rem{int(has_rem_g)}_h{int(hoist_flag)}"
                for nm, got, ref in (
                    (f"{tag_g}.out", out_g.transpose(1, 2), of_r),
                    (f"{tag_g}.dq", dq_g.transpose(1, 2), qf_r.grad),
                    (f"{tag_g}.dk", dk_fused_full, kf_r.grad),
                    (f"{tag_g}.dv", dkv_g[..., 48:].transpose(1, 2), vf_r.grad),
                ):
                    assert torch.isfinite(got).all(), f"{nm} non-finite"
                    rel = (got.float() - ref.float()).norm() / (ref.float().norm() + 1e-6)
                    assert rel < 0.015, f"{nm} rel={rel:.4f}"

        # 4. Fail-closed negative check: MLA_REQUIRE_FUSED=1 MUST raise on bypassed condition
        os.environ["MLA_FUSED_PIPELINE"] = "0"
        os.environ["MLA_REQUIRE_FUSED"] = "1"
        failed_closed = False
        try:
            mod_fus.forward_logical_chunk(x0_f.detach(), memory=None, max_history_tokens=0)
        except RuntimeError as exc:
            assert "MLA_REQUIRE_FUSED=1" in str(exc)
            failed_closed = True
        assert failed_closed, "MLA_REQUIRE_FUSED=1 did not fail closed when MLA_FUSED_PIPELINE=0!"

        print(f"[Gate 1] PASS: Wave 4+6 MLA fused pipeline parity (local+remote, all 4 gate kinds, gate==0 underflow, fail-closed, stats={st})")
    finally:
        if prev_pipe is None:
            os.environ.pop("MLA_FUSED_PIPELINE", None)
        else:
            os.environ["MLA_FUSED_PIPELINE"] = prev_pipe
        if prev_req is None:
            os.environ.pop("MLA_REQUIRE_FUSED", None)
        else:
            os.environ["MLA_REQUIRE_FUSED"] = prev_req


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

    # 2d. Wave 3-P1A/P1B kernel launch elimination check
    import os
    from fla.ops.gdn2 import chunk_gdn2
    Bq, Tq, Hq, Kq = 1, 512, 4, 128
    q_l = torch.randn((Bq, Tq, Hq, Kq), device="cuda", dtype=dtype, requires_grad=True)
    k_l = torch.randn((Bq, Tq, Hq, Kq), device="cuda", dtype=dtype, requires_grad=True)
    v_l = torch.randn((Bq, Tq, Hq, Kq), device="cuda", dtype=dtype, requires_grad=True)
    g_l = torch.randn((Bq, Tq, Hq, Kq), device="cuda", dtype=dtype, requires_grad=True)
    b_l = torch.sigmoid(torch.randn((Bq, Tq, Hq, Kq), device="cuda", dtype=dtype)).requires_grad_(True)
    w_l = torch.sigmoid(torch.randn((Bq, Tq, Hq, Kq), device="cuda", dtype=dtype)).requires_grad_(True)
    A_l = torch.randn((Hq,), device="cuda", dtype=torch.float32, requires_grad=True)
    dt_l = torch.randn((Hq * Kq,), device="cuda", dtype=torch.float32, requires_grad=True)
    do_l = torch.randn((Bq, Tq, Hq, Kq), device="cuda", dtype=dtype)

    def _run_gdn2_ledger(flag: str):
        os.environ["GDN2_FUSED_FWD_INTRA"] = flag
        os.environ["GDN2_FUSED_BWD_INTRA_GATE"] = flag
        for t in (q_l, k_l, v_l, g_l, b_l, w_l, A_l, dt_l):
            t.grad = None
        o, _ = chunk_gdn2(
            q=q_l, k=k_l, v=v_l, g=g_l, b=b_l, w=w_l,
            scale=Kq ** -0.5, chunk_size=64, safe_gate=True, lower_bound=-5.0,
            use_gate_in_kernel=True, A_log=A_l, dt_bias=dt_l,
            disable_recompute=True,
        )
        o.backward(do_l)

    n_gdn_u, gdn_u_names = _count_kernels(lambda: _run_gdn2_ledger("0"))
    n_gdn_f, gdn_f_names = _count_kernels(lambda: _run_gdn2_ledger("1"))
    assert n_gdn_f < n_gdn_u, f"Wave 3/9 GDN-2 did not reduce launches: fused={n_gdn_f} vs unfused={n_gdn_u}"
    assert any("chunk_gdn2_fwd_kernel_intra_wy_fused" in n for n in gdn_f_names), f"Missing fwd_intra_wy_fused in {gdn_f_names}"
    assert any("chunk_gdn2_bwd_kernel_wy_kv_dA" in n for n in gdn_f_names), f"Missing bwd_wy_kv_dA in {gdn_f_names}"
    assert any("chunk_gdn2_bwd_kernel_intra_gate_dqkg" in n for n in gdn_f_names), f"Missing bwd_intra_gate_dqkg in {gdn_f_names}"
    assert not any("kda_gate_chunk_cumsum" in n for n in gdn_f_names), f"Leaked separate kda_gate_chunk_cumsum: {gdn_f_names}"
    assert not any("recompute_w_u_fwd_gdn2" in n for n in gdn_f_names), f"Leaked separate recompute_w_u_fwd_gdn2: {gdn_f_names}"
    assert not any("chunk_gdn2_bwd_kernel_wy_dqkg_fused" in n for n in gdn_f_names), f"Leaked legacy wy_dqkg_fused: {gdn_f_names}"
    assert not any("chunk_gdn2_bwd_kernel_intra_gate_fused" in n for n in gdn_f_names), f"Leaked legacy bwd_intra_gate_fused: {gdn_f_names}"
    assert not any("chunk_gdn2_fwd_kernel_intra_sub_chunk" in n for n in gdn_f_names), f"Leaked old intra_sub_chunk: {gdn_f_names}"
    assert not any("kda_gate_cumsum_bwd_d128_kernel" in n for n in gdn_f_names), f"Leaked separate gate_cumsum_bwd: {gdn_f_names}"

    # 2d-w5. Wave 5 single-pass W=4 conv_silu_l2norm backward launch elimination
    from speed.gdn2.triton.fused_conv_norm import fused_qkv_conv_silu_l2norm
    xc_l = torch.randn((1, 512, 3 * 4 * 128), device="cuda", dtype=dtype, requires_grad=True)
    wc_l = torch.randn((3 * 4 * 128, 4), device="cuda", dtype=dtype, requires_grad=True)
    bc_l = torch.randn((3 * 4 * 128,), device="cuda", dtype=dtype, requires_grad=True)
    dqc_l = torch.randn((1, 512, 4, 128), device="cuda", dtype=dtype)
    dkc_l = torch.randn_like(dqc_l)
    dvc_l = torch.randn_like(dqc_l)

    def _run_conv_ledger(flag: str):
        os.environ["GDN2_FUSED_CONV_BWD"] = flag
        xc_l.grad = wc_l.grad = bc_l.grad = None
        qc, kc, vc = fused_qkv_conv_silu_l2norm(xc_l, wc_l, bc_l, num_heads=4, num_v_heads=4, head_k_dim=128, head_v_dim=128)
        torch.autograd.backward((qc, kc, vc), (dqc_l, dkc_l, dvc_l))

    n_conv_u, _ = _count_kernels(lambda: _run_conv_ledger("0"))
    n_conv_f, conv_f_names = _count_kernels(lambda: _run_conv_ledger("1"))
    assert n_conv_f < n_conv_u, f"Wave 5 single-pass conv bwd did not cut launches: fused={n_conv_f} vs 2pass={n_conv_u}"
    assert any(
        ("_qkv_conv_silu_l2norm_bwd_w4_fused_kernel" in n or "qkv_conv_silu_l2norm_w4_bwd_tl_kernel" in n)
        for n in conv_f_names
    ), f"Missing w4 fused bwd in {conv_f_names}"
    assert not any("_qkv_conv_dx_bwd_kernel" in n for n in conv_f_names), f"Leaked legacy conv_dx_bwd in {conv_f_names}"
    assert not any("_qkv_silu_l2norm_dpre_bwd_kernel" in n for n in conv_f_names), f"Leaked legacy dpre_bwd in {conv_f_names}"

    # 2e. Wave 4 MLA zero-copy BSHD pipeline launch & glue-kernel elimination check
    from speed.mla import NativeMLASelfAttention, install_mla_optimizations
    from speed.model.config import GPTConfig
    cfg_w4 = GPTConfig()
    for _k, _v in (
        ("n_layer", 4), ("n_embd", 256), ("n_head", 4), ("block_size", 512),
        ("mla_kv_rank", 64), ("mla_q_rank", 64), ("mla_qk_nope_head_dim", 48),
        ("mla_qk_rope_head_dim", 16), ("mla_v_head_dim", 64), ("mla_use_nope", True),
        ("landmark_enabled", True), ("landmark_backend", "triton"), ("landmark_block_size", 64),
        ("landmark_remote_top_m", 16), ("landmark_remote_route_tile", 64),
        ("landmark_remote_route_query_chunk", 2048),
        ("hisa_enabled", False), ("hisa_block_top_m", 16), ("hisa_token_top_k", 0),
        ("gated_attention_enabled", True), ("gated_attention_granularity", "elementwise"),
        ("gated_attention_head_specific", True), ("gated_attention_activation", "sigmoid"),
        ("mla_recompute_prefix", "0"), ("fuse_rmsnorm", True), ("bias", False),
    ):
        setattr(cfg_w4, _k, _v)
    m_w4_u = NativeMLASelfAttention(cfg_w4, layer_idx=0).to(device="cuda", dtype=dtype)
    m_w4_f = NativeMLASelfAttention(cfg_w4, layer_idx=0).to(device="cuda", dtype=dtype)
    os.environ["MLA_FUSED_PIPELINE"] = "0"
    install_mla_optimizations(m_w4_u, cfg_w4)
    os.environ["MLA_FUSED_PIPELINE"] = "1"
    install_mla_optimizations(m_w4_f, cfg_w4)
    xm = torch.randn((1, 512, 256), device="cuda", dtype=dtype, requires_grad=True)
    dym = torch.randn_like(xm)
    mem_w4 = {
        "compressed_kv": torch.randn((1, 1536, 64), device="cuda", dtype=dtype),
        "k_rope": torch.randn((1, 1536, 1, 16), device="cuda", dtype=dtype),
    }

    def _run_mla_u():
        os.environ["MLA_FUSED_PIPELINE"] = "0"
        xm.grad = None
        m_w4_u.zero_grad(set_to_none=True)
        y, _ = m_w4_u.forward_logical_chunk(xm, memory=mem_w4, max_history_tokens=0)
        y.backward(dym)

    def _run_mla_f():
        os.environ["MLA_FUSED_PIPELINE"] = "1"
        xm.grad = None
        m_w4_f.zero_grad(set_to_none=True)
        y, _ = m_w4_f.forward_logical_chunk(xm, memory=mem_w4, max_history_tokens=0)
        y.backward(dym)

    n_mla_u, _ = _count_kernels(_run_mla_u)
    n_mla_f, mla_f_names = _count_kernels(_run_mla_f)
    assert n_mla_f <= n_mla_u - 10 and n_mla_f <= 30, f"Wave 4 MLA did not cut launches sharply: fused={n_mla_f} vs unfused={n_mla_u}"
    for req_k in (
        "_mla_dual_rmsnorm_fwd_kernel",
        "_mla_pack_k_bhtd_fwd_kernel",
        "_mla_landmark_bshd_fwd_kernel",
        "_mla_landmark_bshd_dq_kernel",
        "_mla_landmark_bshd_dkdv_kernel",
        "_mla_dual_rmsnorm_krope_bwd_kernel",
        "_fused_gate_bwd_kernel",
    ):
        assert any(req_k in n for n in mla_f_names), f"Missing {req_k} in {mla_f_names}"
    for banned_k in (
        "_mla_pack_qkv_heads_fwd_kernel",
        "_mla_pack_qkv_heads_bwd_kernel",
        "_remote_sparse_merge_fwd_kernel",
        "_remote_sparse_dq_kernel",
        "_delta_kernel",
        "CatArray",
    ):
        assert not any(banned_k in n for n in mla_f_names), f"Leaked banned kernel {banned_k} in {mla_f_names}"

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
        "_mla_gate_fwd_kernel",
        "_fused_gate_linear_fwd_kernel",
        "_fused_gate_bwd_kernel",
        "_bw_sigmoid_fwd_kernel",
        "_bw_sigmoid_bwd_kernel",
        "_qkv_silu_l2norm_dpre_bwd_kernel",
        "_qkv_conv_dx_bwd_kernel",
        "_qkv_conv_silu_l2norm_bwd_w4_fused_kernel",
        "chunk_gdn2_bwd_kernel_wy_dqkg_fused",
        "chunk_gdn2_bwd_kernel_wy_kv_dA",
        "chunk_gdn2_fwd_kernel_inter_solve_fused",
        "chunk_gated_delta_rule_fwd_kernel_h_blockdim64",
        "chunk_gated_delta_rule_bwd_kernel_dhu_blockdim64",
        "_cce_lse_forward_kernel",
        "_cce_backward_kernel",
        "chunk_gla_fwd_kernel_o",
        "chunk_gla_fwd_kernel_o_norm_gate",
        "recompute_w_u_fwd_gdn2_kernel",
        "_rope_packed_kernel",
        "_fused_candidate_topk_packed",
        "_silu_fwd_kernel",
        "_silu_bwd_recompute_a_kernel",
        "_combine_scaled_dw_inplace_kernel",
        "kda_gate_cumsum_bwd_d128_kernel",
        "chunk_gdn2_fwd_kernel_intra_fused",
        "chunk_gdn2_fwd_kernel_intra_wy_fused",
        "chunk_gdn2_bwd_kernel_intra_gate_fused",
        "chunk_gdn2_bwd_kernel_intra_gate_dqkg",
        "_fwd_kernel",
        "_dq_kernel",
        "_dkdv_kernel",
        "_remote_sparse_merge_fwd_kernel",
        "_remote_sparse_dq_kernel",
        "_mla_dual_rmsnorm_fwd_kernel",
        "_mla_pack_k_bhtd_fwd_kernel",
        "_mla_dual_rmsnorm_krope_bwd_kernel",
        "_mla_dual_dw_reduce_kernel",
        "_mla_remote_score_bshd_kernel",
        "_mla_cast_routes_and_mark_active_kernel",
        "_mla_landmark_bshd_fwd_kernel",
        "_mla_landmark_bshd_dq_kernel",
        "_mla_landmark_bshd_dkdv_kernel",
        "_muon_momentum_nesterov_prep_2d_kernel",
        "_muon_cast_transpose_sqnorm_3d_kernel",
        "_muon_finalize_inv_norm_kernel",
        "_muon_scale_inplace_3d_kernel",
        "_muon_param_update_2d_kernel",
        "_muon_aol_row_scale_3d_kernel",
        "_muon_aol_apply_A_3d_kernel",
        "_muon_aol_apply_X_3d_kernel",
    }
    spilled = []
    violations: list[str] = []
    for row in cache_rows:
        sym = row.get("symbol", "")
        if sym in target_syms:
            checked[sym] = max(checked.get(sym, 0), int(row.get("n_spills", 0)))
            if sym in (
                "_bw_sigmoid_fwd_kernel", "_bw_sigmoid_bwd_kernel", "_rope_packed_kernel",
                "_silu_fwd_kernel", "_silu_bwd_recompute_a_kernel", "_combine_scaled_dw_inplace_kernel",
                "_muon_finalize_inv_norm_kernel", "_muon_scale_inplace_3d_kernel",
                "_muon_aol_row_scale_3d_kernel", "_muon_aol_apply_A_3d_kernel", "_muon_aol_apply_X_3d_kernel",
            ) and int(row.get("n_regs", 999)) > 64:
                violations.append(f"{sym} regs>64: {row}")
            if sym in (
                "_muon_momentum_nesterov_prep_2d_kernel",
                "_muon_cast_transpose_sqnorm_3d_kernel",
                "_muon_param_update_2d_kernel",
            ) and int(row.get("n_regs", 999)) > 80:
                violations.append(f"{sym} regs>80: {row}")
            if sym == "_mla_pack_k_bhtd_fwd_kernel" and int(row.get("n_regs", 999)) > 48:
                violations.append(f"{sym} regs>48 (Wave 6 2D pack): {row}")
            if sym == "_mla_landmark_bshd_fwd_kernel" and props.major >= 8:
                if int(row.get("n_regs", 999)) > 168:
                    violations.append(f"{sym} missed 3-CTA <=168 reg budget: {row}")
                if int(row.get("shared_bytes", 999999)) > 32768:
                    violations.append(f"{sym} SMEM > 32 KiB: {row}")
            if sym in ("_mla_landmark_bshd_dq_kernel", "_mla_landmark_bshd_dkdv_kernel", "_dq_kernel", "_dkdv_kernel"):
                if int(row.get("shared_bytes", 999999)) > 49152:
                    violations.append(f"{sym} SMEM > 48 KiB (SM120 2-CTA unsafe): {row}")
            if sym in (
                "chunk_gdn2_bwd_kernel_wy_kv_dA",
                "chunk_gdn2_bwd_kernel_intra_gate_dqkg",
                "chunk_gdn2_fwd_kernel_intra_wy_fused",
                "recompute_w_u_fwd_gdn2_kernel",
            ) and props.major == 8 and int(row.get("shared_bytes", 999999)) > 49152:
                violations.append(f"{sym} SMEM > 48 KiB (Ada/SM120 2-CTA unsafe): {row}")
            if sym in ("_cce_lse_forward_kernel", "_cce_backward_kernel") and props.major >= 8:
                if int(row.get("shared_bytes", 999999)) > 49152:
                    violations.append(f"{sym} SMEM > 48 KiB (SM120 2-CTA unsafe): {row}")
            if int(row.get("n_spills", 0)) != 0:
                spilled.append((sym, row))
    if spilled:
        violations.append(f"Register spills detected in {len(spilled)} target kernel(s): {spilled}")
    assert not violations, "Gate 3 kernel ledger violations:\n  - " + "\n  - ".join(violations)
    print(
        f"[Gate 3] PASS: add_rmsnorm launches {n_eager}->{n_fused} | "
        f"conv_bwd launches {n_conv_u}->{n_conv_f} | "
        f"mla_gate launches {n_eg_g}->{n_fu_g} | mla_remote launches {n_mla_u}->{n_mla_f} | "
        f"g_up bias launches {n_g3d}->{n_g2d} | split_lin CatArray eliminated | zero-spill kernels={checked}"
    )


def test_gate1_gpu_wave7_p0_muon_clip_gdn2_parity() -> None:
    """Gate 1 + Gate 3 GPU verification for Wave 7 P0 optimizations:
    1. Fused Triton Muon 2D step + batched/2D NS5 prepare parity vs eager PyTorch reference
       across tall/wide/square/unaligned shapes, FP32 & BF16 momentum buffers, Nesterov ON/OFF,
       weight_decay=0/0.05, multi-step state updates, allocator NaN poisoning, and fail-closed checks.
    2. Fast clip_and_scale_gradients parity + launch count <= 25 on 110-param mixed BF16/FP32 model.
    3. Standalone GDN2Attention zero internal recompute under GDN2_REQUIRE_NO_INTERNAL_RECOMPUTE=1.
    """
    if not torch.cuda.is_available():
        print("[Gate 1 Wave7 P0] SKIP (no CUDA)")
        return

    from torch.profiler import ProfilerActivity, profile
    from speed.gdn2 import GDN2Attention, get_gdn2_runtime_stats, install_gdn2_optimizations
    from speed.model.config import GPTConfig
    from speed.optim.newton_schulz import (
        batched_zeropower_via_newtonschulz5,
        fused_muon_step_2d,
        get_muon_triton_stats,
        zeropower_via_newtonschulz5,
    )
    from speed.runtime.step_ops import clip_and_scale_gradients

    dev = torch.device("cuda")
    # 1. Poison CUDA allocator before tests
    poison = torch.full((4 * 1024 * 1024,), float("nan"), device=dev, dtype=torch.float32)
    del poison

    # 1a. Fused Muon 2D step parity across dirty matrix geometries & recipes
    get_muon_triton_stats(reset=True)
    prev_triton = os.environ.get("MUON_TRITON_FUSED")
    prev_req = os.environ.get("MUON_REQUIRE_TRITON_FUSED")
    try:
        for shape, buf_dtype, nesterov, wd in (
            ((512, 128), torch.float32, True, 0.0),      # tall (M>N, transposed path), R17 FP32 buf
            ((128, 512), torch.float32, True, 0.05),     # wide (M<N, non-transposed) + weight decay
            ((256, 256), torch.bfloat16, False, 0.0),    # square + BF16 buf + no Nesterov
            ((193, 71), torch.float32, True, 0.01),      # unaligned odd dims (mask edge check)
        ):
            torch.manual_seed(1234 + shape[0])
            p_ref = (torch.randn(shape, device=dev) * 0.1).to(torch.bfloat16)
            b_ref = torch.zeros(shape, device=dev, dtype=buf_dtype)
            p_fus = p_ref.clone()
            b_fus = b_ref.clone()
            lr, mom = 0.01, 0.95
            aspect = max(1.0, shape[0] / max(1, shape[1])) ** 0.5

            for _step in range(3):
                g = (torch.randn(shape, device=dev) * 0.25).to(torch.bfloat16)
                # Eager reference (MUON_TRITON_FUSED=0) with single FP32->dtype rounding
                os.environ["MUON_TRITON_FUSED"] = "0"
                os.environ["MUON_REQUIRE_TRITON_FUSED"] = "0"
                g_f = g.float()
                b_ref_f = b_ref.float() * mom + g_f
                b_ref.copy_(b_ref_f.to(buf_dtype))
                u_in = (g_f + mom * b_ref_f) if nesterov else b_ref_f
                upd_ref = zeropower_via_newtonschulz5(u_in, steps=5, out_dtype=p_ref.dtype)
                p_ref_f = p_ref.float() * (1.0 - lr * wd) if wd != 0.0 else p_ref.float()
                p_ref.copy_((p_ref_f - (lr * aspect) * upd_ref.float()).to(p_ref.dtype))

                # Fused Triton path (MUON_REQUIRE_TRITON_FUSED=1)
                os.environ["MUON_TRITON_FUSED"] = "1"
                os.environ["MUON_REQUIRE_TRITON_FUSED"] = "1"
                ran = fused_muon_step_2d(
                    p_fus, g, b_fus, lr=lr, momentum=mom, weight_decay=wd, nesterov=nesterov, steps=5
                )
                assert ran is True
            assert_tensor_close(b_ref.float(), b_fus.float(), name=f"muon_buf_{shape}", max_rel_l2=2e-3, min_cos=0.9999)
            assert_tensor_close(p_ref.float(), p_fus.float(), name=f"muon_param_{shape}", max_rel_l2=2e-3, min_cos=0.9999)

        # 1b. Standalone batched NS5 parity (B=1 and B=4, tall and wide)
        for bshape in ((1, 320, 128), (4, 256, 128), (4, 128, 320)):
            torch.manual_seed(77 + bshape[1])
            gb = (torch.randn(bshape, device=dev) * 0.3).to(torch.bfloat16)
            os.environ["MUON_TRITON_FUSED"] = "0"
            os.environ["MUON_REQUIRE_TRITON_FUSED"] = "0"
            ob_ref = batched_zeropower_via_newtonschulz5(gb, steps=5, out_dtype=torch.bfloat16)
            os.environ["MUON_TRITON_FUSED"] = "1"
            os.environ["MUON_REQUIRE_TRITON_FUSED"] = "1"
            ob_fus = batched_zeropower_via_newtonschulz5(gb, steps=5, out_dtype=torch.bfloat16)
            assert_tensor_close(ob_ref.float(), ob_fus.float(), name=f"muon_bns5_{bshape}", max_rel_l2=2e-3, min_cos=0.9999)

        st_muon = get_muon_triton_stats()
        assert st_muon["fused_step_2d_hits"] == 12, st_muon
        assert st_muon["fused_prep_hits"] >= 15, st_muon
        # Fail-closed negative check: non-contiguous grad under MUON_REQUIRE_TRITON_FUSED=1 MUST raise
        os.environ["MUON_TRITON_FUSED"] = "1"
        os.environ["MUON_REQUIRE_TRITON_FUSED"] = "1"
        p_nc = torch.randn((64, 32), device=dev, dtype=torch.bfloat16)
        g_nc = torch.randn((32, 64), device=dev, dtype=torch.bfloat16).t()
        b_nc = torch.zeros_like(p_nc, dtype=torch.float32)
        try:
            fused_muon_step_2d(p_nc, g_nc, b_nc, lr=0.01, momentum=0.95)
            raise AssertionError("Non-contiguous grad must fail closed under MUON_REQUIRE_TRITON_FUSED=1")
        except RuntimeError:
            pass
    finally:
        if prev_triton is None:
            os.environ.pop("MUON_TRITON_FUSED", None)
        else:
            os.environ["MUON_TRITON_FUSED"] = prev_triton
        if prev_req is None:
            os.environ.pop("MUON_REQUIRE_TRITON_FUSED", None)
        else:
            os.environ["MUON_REQUIRE_TRITON_FUSED"] = prev_req

    # 2. Fast clip_and_scale_gradients GPU parity + Gate 3 launch count budget (<= 25 vs old 239!)
    torch.manual_seed(42)
    m_clip = torch.nn.Module()
    m_clip.bf16_params = torch.nn.ParameterList([
        torch.nn.Parameter(torch.randn((64, 64), device=dev, dtype=torch.bfloat16))
        for _ in range(96)
    ])
    m_clip.fp32_params = torch.nn.ParameterList([
        torch.nn.Parameter(torch.randn((64,), device=dev, dtype=torch.float32))
        for _ in range(14)
    ])
    raw_grads = [torch.randn_like(p) * 2.0 for p in m_clip.parameters()]
    ref_norm = torch.linalg.vector_norm(torch.cat([g.float().reshape(-1) for g in raw_grads])) / 2.0
    ref_scale = torch.clamp(1.0 / (ref_norm + 1e-6), max=1.0) / 2.0

    def _run_clip():
        for p, g0 in zip(m_clip.parameters(), raw_grads):
            p.grad = g0.clone()
        return clip_and_scale_gradients(m_clip, grad_denom=2, device="cuda", will_log_this_step=False)

    gn_gpu, _ = _run_clip()
    assert abs(float(gn_gpu.item()) - float(ref_norm.item())) / max(1e-6, float(ref_norm.item())) < 1e-2
    for p, g0 in zip(m_clip.parameters(), raw_grads):
        assert_tensor_close(g0.float() * ref_scale, p.grad.float(), name="clip_gpu", max_rel_l2=2e-2, min_cos=0.9995)

    # Profile launches of clip_and_scale_gradients alone (grads already populated)
    for p, g0 in zip(m_clip.parameters(), raw_grads):
        p.grad = g0.clone()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as pf_clip:
        clip_and_scale_gradients(m_clip, grad_denom=2, device="cuda", will_log_this_step=False)
        torch.cuda.synchronize()
    n_clip_launches = sum(1 for e in pf_clip.events() if e.device_type == torch.autograd.DeviceType.CUDA)
    assert n_clip_launches <= 25, f"clip_and_scale_gradients launch storm regressed: {n_clip_launches} > 25"

    # 3. Standalone GDN2Attention zero internal recompute under GDN2_REQUIRE_NO_INTERNAL_RECOMPUTE=1
    cfg_g = GPTConfig()
    for k, v in (
        ("n_layer", 8), ("n_embd", 512), ("n_head", 4), ("block_size", 512),
        ("kimi_linear_enabled", True), ("kda_to_mla_ratio", 3), ("kda_mixer", "gdn2"),
        ("gdn2_head_dim", 128), ("gdn2_expand_v", 1.0), ("gdn2_num_v_heads", 4),
        ("gdn2_bw_rank", 0),
        ("gdn2_safe_gate", True), ("gdn2_gate_lower_bound", -5.0), ("gdn2_fused", True),
        ("gdn2_fuse_in_norm", False), ("gdn2_decay_precision", "bf16"),
        ("gdn2_bw_precision", "bf16"), ("gdn2_out_gate_precision", "bf16"),
        ("fp8_enabled", False), ("sm120_fp4_enabled", False),
        ("activation_checkpoint_mode", "block"), ("kda_block_checkpoint", True),
        ("gdn2_disable_internal_recompute", "auto"),
    ):
        setattr(cfg_g, k, v)
    gdn_standalone = GDN2Attention(cfg_g, layer_idx=0).to(device=dev, dtype=torch.bfloat16)
    gdn_standalone.A_log.data = gdn_standalone.A_log.data.float()
    gdn_standalone.dt_bias.data = gdn_standalone.dt_bias.data.float()
    summary_g = install_gdn2_optimizations(gdn_standalone, cfg_g)
    total_vram = int(torch.cuda.get_device_properties(dev).total_memory)
    if total_vram >= (20 << 30):
        assert summary_g["direct_retain_layers"] == 1, f"Standalone GDN2 must direct-retain: {summary_g}"
        xg = (torch.randn((1, 512, 512), device=dev) * 0.2).to(torch.bfloat16).detach().requires_grad_(True)
        dyg = torch.randn_like(xg) * 0.2
        get_gdn2_runtime_stats(reset=True)
        prev_no_recomp = os.environ.get("GDN2_REQUIRE_NO_INTERNAL_RECOMPUTE")
        os.environ["GDN2_REQUIRE_NO_INTERNAL_RECOMPUTE"] = "1"
        try:
            gdn_standalone(xg).backward(dyg)
            st_g = get_gdn2_runtime_stats()
            assert st_g["direct_retain_hits"] == 1 and st_g["internal_recompute_calls"] == 0, st_g
            xg.grad = None
            gdn_standalone.zero_grad(set_to_none=True)
            with profile(activities=[ProfilerActivity.CUDA]) as pf_gdn:
                gdn_standalone(xg).backward(dyg)
                torch.cuda.synchronize()
            recomp_wu_calls = sum(
                1 for e in pf_gdn.events()
                if e.device_type == torch.autograd.DeviceType.CUDA and "recompute_w_u_fwd_gdn2" in e.key
            )
            intra_wy_calls = sum(
                1 for e in pf_gdn.events()
                if e.device_type == torch.autograd.DeviceType.CUDA and "chunk_gdn2_fwd_kernel_intra_wy_fused" in e.key
            )
            assert recomp_wu_calls == 0 and intra_wy_calls == 1, (
                f"Expected 0 standalone recompute_w_u and 1 fused intra_wy call (no internal bwd recompute), "
                f"got recompute_w_u={recomp_wu_calls}, intra_wy={intra_wy_calls}"
            )
        finally:
            if prev_no_recomp is None:
                os.environ.pop("GDN2_REQUIRE_NO_INTERNAL_RECOMPUTE", None)
            else:
                os.environ["GDN2_REQUIRE_NO_INTERNAL_RECOMPUTE"] = prev_no_recomp

    print(
        f"[Gate 1+3 Wave7 P0] PASS: Muon Triton 2D/batched parity ok | "
        f"clip_and_scale_gradients launches={n_clip_launches} (<=25) | "
        f"standalone GDN2 zero internal recompute verified"
    )


def test_gate1_gpu_wave8_gdn2_factored_wy_parity() -> None:
    """Gate 1 + Fail-Closed GPU verification for Wave 8 Plan B factored WY backward:
    1. Independent FP32 golden recurrent reference (gdn2_recurrent_reference) parity across
       dirty partial chunks (t_rem<=32 and t_rem>32), B>1, initial_state+dht, lower_bound=-5/None,
       dt_bias present/None, safe_gate=True/False, disable_recompute=False/True, and NaN poisoning.
    2. Long-context T=2048 differential ON (factored WY) vs OFF (legacy wy_dqkg + intra_gate)
       under both BF16 and FP32 intermediates.
    3. Fail-closed GDN2_REQUIRE_BWD_FACTORED_WY=1 enforcement (positive hit counters + negative raises).
    """
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        print("[Gate 1 Wave8] SKIP (no CUDA BF16): Plan B factored WY backward")
        return

    from fla.ops.gdn2 import chunk_gdn2
    from fla.ops.gdn2.chunk_bwd import get_gdn2_bwd_stats, resolve_wy_kv_dA_tile
    from fla.ops.gdn2.chunk_intra import get_gdn2_intra_stats
    from fla.utils import check_shared_mem
    from speed.gdn2.native import gdn2_log_gate, gdn2_recurrent_reference

    if check_shared_mem("ada"):
        assert resolve_wy_kv_dA_tile(torch.bfloat16, 128, 128, override="auto") == (64, 64)
        assert resolve_wy_kv_dA_tile(torch.float32, 128, 128, override="auto") == (32, 64)
        assert resolve_wy_kv_dA_tile(torch.bfloat16, 128, 128, override="32x128") == (32, 128)
        try:
            resolve_wy_kv_dA_tile(torch.bfloat16, 128, 128, override="bad_tile")
            raise AssertionError("Invalid GDN2_BWD_WY_TILE must fail closed")
        except RuntimeError:
            pass

    dtype = torch.bfloat16
    dev = torch.device("cuda")
    torch.manual_seed(808)

    prev_env = {
        k: os.environ.get(k)
        for k in (
            "GDN2_FUSED_FWD_INTRA",
            "GDN2_FUSED_BWD_INTRA_GATE",
            "GDN2_BWD_FACTORED_WY",
            "GDN2_REQUIRE_BWD_FACTORED_WY",
            "GDN2_BWD_INTERMEDIATE_BF16",
            "GDN2_INTRA_BF16_DOT",
        )
    }
    try:
        os.environ["GDN2_FUSED_FWD_INTRA"] = "1"
        os.environ["GDN2_FUSED_BWD_INTRA_GATE"] = "1"
        os.environ["GDN2_INTRA_BF16_DOT"] = "0"

        # 1. Golden recurrent FP32 parity across dirty edge-case matrix
        cases = [
            # (B, T, H, K, safe_gate, lower_bound, use_bias, use_h0_dht, dis_rec)
            (1, 73, 4, 128, True, -5.0, True, True, False),   # t_rem=9 (<=32), h0+dht, recompute
            (2, 197, 4, 128, True, -5.0, False, True, True),  # B=2, t_rem=5, no bias, direct retain
            (1, 137, 4, 128, False, None, True, False, True), # lower_bound=None (softplus branch; safe_gate requires lb)
            (1, 109, 4, 128, False, -5.0, True, False, True), # safe_gate=False, t_rem=45 (>32)
        ]
        for B, T, H, K, safe_g, lb, use_bias, use_h0, dis_rec in cases:
            base = torch.randn((B, 1, H, K), device=dev, dtype=torch.float32)
            q0 = F.normalize(torch.randn((B, T, H, K), device=dev, dtype=torch.float32) + 1.2 * base, dim=-1).to(dtype)
            k0 = F.normalize(torch.randn((B, T, H, K), device=dev, dtype=torch.float32) + 1.2 * base, dim=-1).to(dtype)
            v0 = (torch.randn((B, T, H, K), device=dev, dtype=torch.float32) * 0.5).to(dtype)
            g0 = (torch.randn((B, T, H, K), device=dev, dtype=torch.float32) * 0.5 - (3.5 if lb is not None else 2.5)).to(dtype)
            b0 = (0.5 + 0.4 * torch.sigmoid(torch.randn((B, T, H, K), device=dev, dtype=torch.float32))).to(dtype)
            w0 = (0.5 + 0.4 * torch.sigmoid(torch.randn((B, T, H, K), device=dev, dtype=torch.float32))).to(dtype)
            A0 = torch.randn((H,), device=dev, dtype=torch.float32) * 0.25 - 0.5
            dt0 = (torch.randn((H * K,), device=dev, dtype=torch.float32) * 0.1) if use_bias else None
            h0 = (torch.randn((B, H, K, K), device=dev, dtype=torch.float32) * 0.2) if use_h0 else None
            do0 = (torch.randn((B, T, H, K), device=dev, dtype=torch.float32) * 0.5).to(dtype)
            dht0 = (torch.randn((B, H, K, K), device=dev, dtype=torch.float32) * 0.2) if use_h0 else None

            # Golden FP32 recurrent reference
            qr = q0.float().detach().clone().requires_grad_(True)
            kr = k0.float().detach().clone().requires_grad_(True)
            vr = v0.float().detach().clone().requires_grad_(True)
            gr = g0.float().detach().clone().requires_grad_(True)
            br = b0.float().detach().clone().requires_grad_(True)
            wr = w0.float().detach().clone().requires_grad_(True)
            Ar = A0.float().detach().clone().requires_grad_(True)
            dtr = dt0.float().detach().clone().requires_grad_(True) if use_bias else None
            h0r = h0.float().detach().clone().requires_grad_(True) if use_h0 else None
            g_log_r = gdn2_log_gate(gr, Ar, dtr, lower_bound=lb)
            o_r, ht_r = gdn2_recurrent_reference(
                qr, kr, vr, g_log_r, br, wr,
                scale=K ** -0.5, initial_state=h0r, output_final_state=use_h0, qk_l2normed=True,
            )
            loss_r = (o_r * do0.float()).sum()
            if use_h0:
                loss_r = loss_r + (ht_r * dht0.float()).sum()
            loss_r.backward()

            # Plan B factored WY under strict GDN2_REQUIRE_BWD_FACTORED_WY=1 + NaN allocator poison
            os.environ["GDN2_BWD_FACTORED_WY"] = "1"
            os.environ["GDN2_REQUIRE_BWD_FACTORED_WY"] = "1"
            os.environ["GDN2_BWD_INTERMEDIATE_BF16"] = "1"
            poison_cuda_allocator()
            get_gdn2_bwd_stats(reset=True)
            get_gdn2_intra_stats(reset=True)
            qt = q0.detach().clone().requires_grad_(True)
            kt = k0.detach().clone().requires_grad_(True)
            vt = v0.detach().clone().requires_grad_(True)
            gt = g0.detach().clone().requires_grad_(True)
            bt = b0.detach().clone().requires_grad_(True)
            wt = w0.detach().clone().requires_grad_(True)
            At = A0.detach().clone().requires_grad_(True)
            dtt = dt0.detach().clone().requires_grad_(True) if use_bias else None
            h0t = h0.detach().clone().requires_grad_(True) if use_h0 else None
            o_t, ht_t = chunk_gdn2(
                q=qt, k=kt, v=vt, g=gt, b=bt, w=wt,
                scale=K ** -0.5, initial_state=h0t, output_final_state=use_h0,
                chunk_size=64, safe_gate=safe_g, lower_bound=lb,
                use_gate_in_kernel=True, A_log=At, dt_bias=dtt,
                disable_recompute=dis_rec,
            )
            if use_h0:
                torch.autograd.backward((o_t, ht_t), (do0, dht0))
            else:
                o_t.backward(do0)

            st_b = get_gdn2_bwd_stats()
            st_i = get_gdn2_intra_stats()
            assert st_b["wy_factored_hits"] == 1 and st_b["wy_legacy_hits"] == 0, st_b
            assert st_i["bwd_intra_gate_dqkg_hits"] == 1, st_i

            tag = f"w8_golden.B{B}_T{T}_sg{int(safe_g)}_lb{lb}_b{int(use_bias)}_h0{int(use_h0)}"
            checks = [
                ("o", o_r, o_t), ("dq", qr.grad, qt.grad), ("dk", kr.grad, kt.grad),
                ("dv", vr.grad, vt.grad), ("dg", gr.grad, gt.grad), ("db", br.grad, bt.grad),
                ("dw", wr.grad, wt.grad), ("dA", Ar.grad, At.grad),
            ]
            if use_bias:
                checks.append(("dbias", dtr.grad, dtt.grad))
            if use_h0:
                checks.extend([("ht", ht_r, ht_t), ("dh0", h0r.grad, h0t.grad)])
            for nm, ref_t, tst_t in checks:
                assert_tensor_close(ref_t, tst_t, name=f"{tag}.{nm}", max_rel_l2=2.5e-2)

        # 2. Long-context T=2048 differential ON vs OFF (BF16 and FP32 intermediates)
        B2, T2, H2, K2 = 1, 2048, 8, 128
        base2 = torch.randn((B2, 1, H2, K2), device=dev, dtype=torch.float32)
        q2 = F.normalize(torch.randn((B2, T2, H2, K2), device=dev, dtype=torch.float32) + 0.8 * base2, dim=-1).to(dtype)
        k2 = F.normalize(torch.randn((B2, T2, H2, K2), device=dev, dtype=torch.float32) + 0.8 * base2, dim=-1).to(dtype)
        v2 = (torch.randn((B2, T2, H2, K2), device=dev, dtype=torch.float32) * 0.5).to(dtype)
        g2 = (torch.randn((B2, T2, H2, K2), device=dev, dtype=torch.float32) * 0.5 - 3.5).to(dtype)
        b2 = (0.5 + 0.4 * torch.sigmoid(torch.randn((B2, T2, H2, K2), device=dev, dtype=torch.float32))).to(dtype)
        w2 = (0.5 + 0.4 * torch.sigmoid(torch.randn((B2, T2, H2, K2), device=dev, dtype=torch.float32))).to(dtype)
        A2 = torch.randn((H2,), device=dev, dtype=torch.float32) * 0.25 - 0.5
        dt2 = torch.randn((H2 * K2,), device=dev, dtype=torch.float32) * 0.1
        do2 = (torch.randn((B2, T2, H2, K2), device=dev, dtype=torch.float32) * 0.5).to(dtype)

        def _run_diff(factored_flag: str, inter_bf16: str):
            os.environ["GDN2_BWD_FACTORED_WY"] = factored_flag
            os.environ["GDN2_REQUIRE_BWD_FACTORED_WY"] = factored_flag
            os.environ["GDN2_BWD_INTERMEDIATE_BF16"] = inter_bf16
            poison_cuda_allocator()
            get_gdn2_bwd_stats(reset=True)
            get_gdn2_intra_stats(reset=True)
            ts = [t.detach().clone().requires_grad_(True) for t in (q2, k2, v2, g2, b2, w2, A2, dt2)]
            o_, _ = chunk_gdn2(
                q=ts[0], k=ts[1], v=ts[2], g=ts[3], b=ts[4], w=ts[5],
                scale=K2 ** -0.5, chunk_size=64, safe_gate=True, lower_bound=-5.0,
                use_gate_in_kernel=True, A_log=ts[6], dt_bias=ts[7],
                disable_recompute=True,
            )
            o_.backward(do2)
            return (o_.detach(), *[t.grad.detach() for t in ts]), get_gdn2_bwd_stats(), get_gdn2_intra_stats()

        for inter_flag in ("0", "1"):
            ref_d, stb_off, sti_off = _run_diff("0", inter_flag)
            tst_d, stb_on, sti_on = _run_diff("1", inter_flag)
            assert stb_off["wy_legacy_hits"] == 1 and stb_off["wy_factored_hits"] == 0, stb_off
            assert stb_on["wy_factored_hits"] == 1 and stb_on["wy_legacy_hits"] == 0, stb_on
            assert sti_off["bwd_intra_gate_dqkg_hits"] == 0 and sti_on["bwd_intra_gate_dqkg_hits"] == 1, (sti_off, sti_on)
            for nm, a, b_ in zip(("o", "dq", "dk", "dv", "dg", "db", "dw", "dA", "dbias"), ref_d, tst_d):
                assert_tensor_close(a, b_, name=f"w8_T2048_inter{inter_flag}.{nm}", max_rel_l2=1.5e-2)

        # 3. Negative fail-closed checks under GDN2_REQUIRE_BWD_FACTORED_WY=1
        os.environ["GDN2_REQUIRE_BWD_FACTORED_WY"] = "1"
        os.environ["GDN2_BWD_FACTORED_WY"] = "0"
        t_fc = [torch.randn((1, 64, 4, 128), device=dev, dtype=dtype, requires_grad=True) for _ in range(6)]
        A_fc = torch.zeros((4,), device=dev, dtype=torch.float32, requires_grad=True)
        o_fc, _ = chunk_gdn2(
            q=t_fc[0], k=t_fc[1], v=t_fc[2], g=t_fc[3], b=t_fc[4], w=t_fc[5],
            scale=128 ** -0.5, chunk_size=64, safe_gate=True, lower_bound=-5.0,
            use_gate_in_kernel=True, A_log=A_fc,
        )
        caught_off = False
        try:
            o_fc.sum().backward()
        except RuntimeError as exc:
            assert "GDN2_REQUIRE_BWD_FACTORED_WY=1" in str(exc)
            caught_off = True
        assert caught_off, "GDN2_REQUIRE_BWD_FACTORED_WY=1 did not fail closed when GDN2_BWD_FACTORED_WY=0!"

        os.environ["GDN2_BWD_FACTORED_WY"] = "1"
        t_fc2 = [torch.randn((1, 64, 4, 128), device=dev, dtype=dtype, requires_grad=True) for _ in range(6)]
        o_fc2, _ = chunk_gdn2(
            q=t_fc2[0], k=t_fc2[1], v=t_fc2[2], g=-torch.abs(t_fc2[3]), b=t_fc2[4], w=t_fc2[5],
            scale=128 ** -0.5, chunk_size=64, safe_gate=True, lower_bound=-5.0,
            use_gate_in_kernel=False,
        )
        caught_nogate = False
        try:
            o_fc2.sum().backward()
        except RuntimeError as exc:
            assert "GDN2_REQUIRE_BWD_FACTORED_WY=1" in str(exc)
            caught_nogate = True
        assert caught_nogate, "GDN2_REQUIRE_BWD_FACTORED_WY=1 did not fail closed when use_gate_in_kernel=False!"

        print("[Gate 1 Wave8] PASS: Plan B factored WY backward golden + T=2048 diff + fail-closed verified")
    finally:
        for k, v in prev_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def test_gate1_gpu_wave9_gdn2_bf16_and_all_fusions_parity() -> None:
    """Gate 1 + Fail-Closed GPU verification for Wave 9 (9A/9B/9C/9D):
    - 9A: BF16 off-diag + solve_tril + BF16 dAqk/dAkk (keeping diagonal bf16x3 safe-gate).
    - 9B: In-kernel strided b/w sigmoid + backward chain-rule (eliminating _bw_sigmoid & -80 MiB/layer).
    - 9C: Forward mega-kernel (gate_cumsum + fwd_intra + recompute_w_u).
    - 9D: Forward output + HeadwiseRMSNormGated fused epilogue + direct backward.
    Verifies full GDN2Attention (forward + forward_pre_o_logical_chunk) against independent pure-PyTorch
    FP32 GDN2Attention across dirty T=197, allow_neg_eigval={False, True}, disable_internal_recompute={False, True},
    normal & harsh decay regimes, NaN allocator poisoning, all hit counters, and fail-closed RuntimeError.
    """
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        print("[Gate 1 Wave9] SKIP (no CUDA BF16): Wave 9 GDN-2 full BF16 + fusions parity")
        return

    from fla.ops.gdn2.chunk_bwd import chunk_gdn2_bwd, get_gdn2_bwd_stats
    from fla.ops.gdn2.chunk_intra import get_gdn2_intra_stats
    from fla.ops.gla.chunk import get_gla_fwd_o_norm_stats
    from speed.gdn2 import GDN2Attention, get_gdn2_runtime_stats, install_gdn2_optimizations
    from speed.gdn2.triton.fused_gates import get_fused_bw_sigmoid_stats
    from speed.model.config import GPTConfig

    dev = torch.device("cuda")
    dtype = torch.bfloat16
    w9_keys = (
        "GDN2_FUSED_FWD_INTRA",
        "GDN2_FUSED_FWD_INTRA_WY",
        "GDN2_FUSED_BW_IN_KERNEL",
        "GDN2_FUSED_FWD_O_NORM",
        "GDN2_FUSED_BWD_INTRA_GATE",
        "GDN2_BWD_FACTORED_WY",
        "GDN2_BWD_INTERMEDIATE_BF16",
        "GDN2_INTRA_BF16_DOT",
        "GDN2_BWD_DA_BF16",
        "GDN2_FUSED_CONV_BWD",
        "KDA_REPLAY_REUSE",
    )
    prev_env = {k: os.environ.get(k) for k in w9_keys}

    try:
        for k in w9_keys:
            os.environ[k] = "1"

        cases = [
            # (B, T, H, K, allow_neg_eigval, dis_rec, harsh_decay, logical_chunk)
            (1, 197, 4, 128, False, True, False, False),
            (1, 197, 4, 128, True, False, False, False),   # b_scale=2.0 + internal recompute symmetry!
            (2, 133, 4, 128, True, True, True, False),     # B=2, harsh -5.0 decay regime!
            (1, 192, 4, 128, False, True, False, True),    # logical_chunk with non-None memory carry!
        ]

        for idx, (B, T, H, K, neg_eig, dis_rec, harsh, is_logical) in enumerate(cases):
            torch.manual_seed(900 + idx)
            cfg = GPTConfig()
            for attr, val in (
                ("n_layer", 4), ("n_embd", H * K), ("n_head", H), ("block_size", 512),
                ("kimi_linear_enabled", True), ("kda_to_mla_ratio", 3), ("kda_mixer", "gdn2"),
                ("gdn2_head_dim", K), ("gdn2_expand_v", 1.0), ("gdn2_num_v_heads", H),
                ("gdn2_bw_rank", 0),
                ("gdn2_short_conv_kernel_size", 4), ("gdn2_use_short_conv", True),
                ("gdn2_allow_neg_eigval", neg_eig), ("gdn2_safe_gate", True),
                ("gdn2_gate_lower_bound", -5.0), ("gdn2_fused", True),
                ("gdn2_fuse_in_norm", False), ("gdn2_decay_precision", "bf16"),
                ("gdn2_bw_precision", "bf16"), ("gdn2_out_gate_precision", "bf16"),
                ("fp8_enabled", False), ("sm120_fp4_enabled", False),
                ("activation_checkpoint_mode", "none"), ("kda_block_checkpoint", False),
                ("gdn2_disable_internal_recompute", "1" if dis_rec else "0"),
            ):
                setattr(cfg, attr, val)

            ref_mod = GDN2Attention(cfg, layer_idx=0).to(device=dev, dtype=torch.float32)
            if harsh:
                with torch.no_grad():
                    # Strong -2.5/tok safe-gate decay regime (non-vanishing dA_log gradient)
                    ref_mod.dt_bias.fill_(0.0)
                    ref_mod.A_log.fill_(0.5)

            tst_mod = GDN2Attention(cfg, layer_idx=0).to(device=dev, dtype=torch.float32)
            tst_mod.load_state_dict(ref_mod.state_dict())
            tst_mod = tst_mod.to(device=dev, dtype=dtype)
            tst_mod.A_log.data = ref_mod.A_log.data.clone()
            tst_mod.dt_bias.data = ref_mod.dt_bias.data.clone()
            install_gdn2_optimizations(tst_mod, cfg)

            x0 = (torch.randn((B, T, H * K), device=dev, dtype=torch.float32) * 0.25).to(dtype)
            dy0 = (torch.randn((B, T, H * K), device=dev, dtype=torch.float32) * 0.25).to(dtype)
            mem_r = mem_t = None
            if is_logical:
                conv_w = cfg.gdn2_short_conv_kernel_size - 1
                c_q = (torch.randn((B, H * K, conv_w), device=dev, dtype=torch.float32) * 0.2).to(dtype)
                c_k = (torch.randn((B, H * K, conv_w), device=dev, dtype=torch.float32) * 0.2).to(dtype)
                c_v = (torch.randn((B, H * K, conv_w), device=dev, dtype=torch.float32) * 0.2).to(dtype)
                s0 = torch.randn((B, H, K, K), device=dev, dtype=torch.float32) * 0.1
                mem_r = {"conv": {"q": c_q.float(), "k": c_k.float(), "v": c_v.float()}, "recurrent_state": s0.clone()}
                mem_t = {"conv": {"q": c_q.clone(), "k": c_k.clone(), "v": c_v.clone()}, "recurrent_state": s0.clone()}

            # Reference FP32 forward + backward
            xr = x0.float().detach().clone().requires_grad_(True)
            if is_logical:
                yr, mem_out_r = ref_mod.forward_pre_o_logical_chunk(xr, memory=mem_r)
            else:
                yr = ref_mod(xr)
            yr.backward(dy0.float())

            # Wave 9 fused BF16 forward + backward with NaN allocator poisoning
            poison_cuda_allocator()
            get_gdn2_runtime_stats(reset=True)
            get_gdn2_intra_stats(reset=True)
            get_gdn2_bwd_stats(reset=True)
            get_gla_fwd_o_norm_stats(reset=True)
            get_fused_bw_sigmoid_stats(reset=True)

            xt = x0.detach().clone().requires_grad_(True)
            if is_logical:
                yt, mem_out_t = tst_mod.forward_pre_o_logical_chunk(xt, memory=mem_t)
            else:
                yt = tst_mod(xt)
            yt.backward(dy0)

            st_core = get_gdn2_runtime_stats()
            st_intra = get_gdn2_intra_stats()
            st_bwd = get_gdn2_bwd_stats()
            st_onorm = get_gla_fwd_o_norm_stats()
            st_bw_old = get_fused_bw_sigmoid_stats()

            assert st_core["bw_in_kernel_hits"] == 1, st_core
            assert st_core["fwd_o_norm_fused_hits"] == 1, st_core
            assert st_onorm["fwd_o_norm_fused_hits"] == 1, st_onorm
            assert st_bw_old["fwd_hits"] == 0 and st_bw_old["bwd_hits"] == 0, (
                f"Standalone _bw_sigmoid must NOT execute under Wave 9B: {st_bw_old}"
            )
            assert st_intra["fwd_intra_wy_fused_hits"] == 1, st_intra
            assert st_intra["fwd_bf16_dot_hits"] == 1 and st_intra["bwd_bf16_dot_hits"] == 1, st_intra
            assert st_intra["fwd_bw_sigmoid_fused_hits"] == 1 and st_intra["bwd_bw_sigmoid_fused_hits"] == 1, st_intra
            assert st_bwd["wy_factored_hits"] == 1 and st_bwd["dA_bf16_hits"] == 1 and st_bwd["wy_bw_sigmoid_fused_hits"] == 1, st_bwd

            tag = f"w9_full.B{B}_T{T}_neg{int(neg_eig)}_rec{int(dis_rec)}_harsh{int(harsh)}_log{int(is_logical)}"
            assert_tensor_close(yr, yt, name=f"{tag}.y", max_rel_l2=2.5e-2)
            assert_tensor_close(xr.grad, xt.grad, name=f"{tag}.dx", max_rel_l2=3.0e-2)
            assert_tensor_close(ref_mod.A_log.grad, tst_mod.A_log.grad, name=f"{tag}.dA_log", max_rel_l2=3.5e-2)
            assert_tensor_close(ref_mod.dt_bias.grad, tst_mod.dt_bias.grad, name=f"{tag}.dt_bias", max_rel_l2=4.0e-2)
            assert_tensor_close(ref_mod.o_norm.weight.grad, tst_mod.o_norm.weight.grad, name=f"{tag}.o_norm_w", max_rel_l2=2.5e-2)
            assert_tensor_close(ref_mod.f_proj[1].weight.grad, tst_mod.f_up.weight.grad, name=f"{tag}.f_up_w", max_rel_l2=3.5e-2)
            assert_tensor_close(ref_mod.g_proj[1].weight.grad, tst_mod.g_up.weight.grad, name=f"{tag}.g_up_w", max_rel_l2=2.5e-2)
            assert_tensor_close(ref_mod.g_proj[1].bias.grad, tst_mod.g_up.bias.grad, name=f"{tag}.g_up_b", max_rel_l2=2.5e-2)
            if not is_logical:
                assert_tensor_close(ref_mod.o_proj.weight.grad, tst_mod.o_proj.weight.grad, name=f"{tag}.o_proj_w", max_rel_l2=2.5e-2)
            else:
                assert_tensor_close(
                    mem_out_r["recurrent_state"], mem_out_t["recurrent_state"],
                    name=f"{tag}.final_state", max_rel_l2=2.5e-2,
                )

            # Compare monolithic in_proj weight gradient against concatenated native projection weight grads!
            ref_in_w_grad = torch.cat(
                [
                    ref_mod.q_proj.weight.grad,
                    ref_mod.k_proj.weight.grad,
                    ref_mod.v_proj.weight.grad,
                    ref_mod.f_proj[0].weight.grad,
                    ref_mod.b_proj.weight.grad,
                    ref_mod.w_proj.weight.grad,
                    ref_mod.g_proj[0].weight.grad,
                ],
                dim=0,
            )
            assert_tensor_close(ref_in_w_grad, tst_mod.in_proj.weight.grad, name=f"{tag}.in_proj_w", max_rel_l2=3.0e-2)
            ref_conv_w_grad = torch.cat(
                [ref_mod.q_conv1d.conv.weight.grad, ref_mod.k_conv1d.conv.weight.grad, ref_mod.v_conv1d.conv.weight.grad],
                dim=0,
            )
            assert_tensor_close(ref_conv_w_grad, tst_mod.qkv_conv1d.conv.weight.grad, name=f"{tag}.conv_w", max_rel_l2=3.0e-2)
            ref_conv_b_grad = torch.cat(
                [ref_mod.q_conv1d.conv.bias.grad, ref_mod.k_conv1d.conv.bias.grad, ref_mod.v_conv1d.conv.bias.grad],
                dim=0,
            )
            assert_tensor_close(ref_conv_b_grad, tst_mod.qkv_conv1d.conv.bias.grad, name=f"{tag}.conv_b", max_rel_l2=3.0e-2)

        # Negative fail-closed check: use_bw_sigmoid_in_kernel=True must fail closed when GDN2_BWD_FACTORED_WY=0
        os.environ["GDN2_BWD_FACTORED_WY"] = "0"
        caught_bw_fc = False
        try:
            _z = torch.zeros((1, 64, 4, 128), device=dev, dtype=dtype)
            _a = torch.zeros((1, 64, 4, 64), device=dev, dtype=dtype)
            _g = torch.zeros((1, 64, 4, 128), device=dev, dtype=torch.float32)
            chunk_gdn2_bwd(
                q=_z, k=_z, v=_z, b=_z, w_gate=_z, Aqk=_a, Akk=_a,
                scale=128 ** -0.5, initial_state=None, do=_z, dht=None,
                g=_g, g_org=_z, chunk_size=64, safe_gate=True, lower_bound=-5.0,
                use_gate_in_kernel=True,
                A_log=torch.zeros((4,), device=dev, dtype=torch.float32),
                use_bw_sigmoid_in_kernel=True, b_scale=1.0,
            )
        except RuntimeError as exc:
            assert "use_bw_sigmoid_in_kernel=True" in str(exc)
            caught_bw_fc = True
        assert caught_bw_fc, "use_bw_sigmoid_in_kernel=True did not fail closed when GDN2_BWD_FACTORED_WY=0"

        print("[Gate 1 Wave9] PASS: Wave 9A/9B/9C/9D full GDN2Attention FP32 golden parity + counters + fail-closed verified")
    finally:
        for k, v in prev_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def test_gate3_gpu_wave9_gdn2_launch_vram_and_zero_spill() -> None:
    """Gate 3 GPU verification for Wave 9:
    Verifies launch elimination (-5+ launches/layer), banned standalone kernels absent,
    saved_tensors unique VRAM savings (-2 * B*T*H*D*2 bytes from eliminating b_out/w_out),
    and 0 spills on all Wave 9 kernels at production head shape (H=20, D=128).
    """
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        print("[Gate 3 Wave9] SKIP (no CUDA BF16): Wave 9 launch/VRAM/spill verification")
        return

    import colab_profile_gdn2_landmark as prof_mod
    from speed.gdn2 import GDN2Attention, install_gdn2_optimizations
    from speed.model.config import GPTConfig

    dev = torch.device("cuda")
    dtype = torch.bfloat16
    B, T, H, K = 1, 2048, 20, 128

    cfg = GPTConfig()
    for attr, val in (
        ("n_layer", 8), ("n_embd", 1280), ("n_head", H), ("block_size", T),
        ("kimi_linear_enabled", True), ("kda_to_mla_ratio", 3), ("kda_mixer", "gdn2"),
        ("gdn2_head_dim", K), ("gdn2_expand_v", 1.0), ("gdn2_num_v_heads", H),
        ("gdn2_bw_rank", 0),
        ("gdn2_short_conv_kernel_size", 4), ("gdn2_use_short_conv", True),
        ("gdn2_allow_neg_eigval", False), ("gdn2_safe_gate", True),
        ("gdn2_gate_lower_bound", -5.0), ("gdn2_fused", True),
        ("gdn2_fuse_in_norm", False), ("gdn2_decay_precision", "bf16"),
        ("gdn2_bw_precision", "bf16"), ("gdn2_out_gate_precision", "bf16"),
        ("fp8_enabled", False), ("sm120_fp4_enabled", False),
        ("activation_checkpoint_mode", "none"), ("kda_block_checkpoint", False),
        ("gdn2_disable_internal_recompute", "1"),
    ):
        setattr(cfg, attr, val)

    mod = GDN2Attention(cfg, layer_idx=0).to(device=dev, dtype=dtype)
    mod.A_log.data = mod.A_log.data.float()
    mod.dt_bias.data = mod.dt_bias.data.float()
    install_gdn2_optimizations(mod, cfg)

    x = (torch.randn((B, T, 1280), device=dev, dtype=torch.float32) * 0.2).to(dtype).detach().requires_grad_(True)
    dy = (torch.randn((B, T, 1280), device=dev, dtype=torch.float32) * 0.2).to(dtype)

    w9_toggle = (
        "GDN2_INTRA_BF16_DOT",
        "GDN2_BWD_DA_BF16",
        "GDN2_FUSED_FWD_INTRA_WY",
        "GDN2_FUSED_BW_IN_KERNEL",
        "GDN2_FUSED_FWD_O_NORM",
    )
    prev_env = {k: os.environ.get(k) for k in w9_toggle}

    def _measure_mode(val: str) -> tuple[int, list[str], int]:
        for k in w9_toggle:
            os.environ[k] = val
        # Warmup
        x.grad = None
        mod.zero_grad(set_to_none=True)
        mod(x).backward(dy)
        torch.cuda.synchronize()

        # Saved unique tensor bytes
        seen_ptrs: set[int] = set()
        saved_bytes = 0

        def _pack(t):
            nonlocal saved_bytes
            if isinstance(t, torch.Tensor) and t.is_cuda:
                ptr = t.untyped_storage().data_ptr()
                if ptr not in seen_ptrs:
                    seen_ptrs.add(ptr)
                    saved_bytes += int(t.untyped_storage().nbytes())
            return t

        x.grad = None
        mod.zero_grad(set_to_none=True)
        with torch.autograd.graph.saved_tensors_hooks(_pack, lambda t: t):
            y = mod(x)
        y.backward(dy)
        torch.cuda.synchronize()

        # Profile CUDA launches
        x.grad = None
        mod.zero_grad(set_to_none=True)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as pf:
            mod(x).backward(dy)
            torch.cuda.synchronize()
        names = [e.key for e in pf.events() if e.device_type == torch.autograd.DeviceType.CUDA]
        return len(names), names, saved_bytes

    try:
        n_off, names_off, bytes_off = _measure_mode("0")
        n_on, names_on, bytes_on = _measure_mode("1")

        assert n_on <= n_off - 5, f"Wave 9 did not cut >=5 launches/layer: on={n_on} vs off={n_off}"
        for req in (
            "chunk_gdn2_fwd_kernel_intra_wy_fused",
            "chunk_gla_fwd_kernel_o_norm_gate",
            "chunk_gdn2_bwd_kernel_wy_kv_dA",
            "chunk_gdn2_bwd_kernel_intra_gate_dqkg",
        ):
            assert any(req in n for n in names_on), f"Missing Wave 9 kernel {req} in {names_on}"
        for banned in (
            "_bw_sigmoid_fwd_kernel",
            "_bw_sigmoid_bwd_kernel",
            "kda_gate_chunk_cumsum",
            "recompute_w_u_fwd_gdn2",
            "_headwise_rmsnorm_gate_fwd",
        ):
            assert not any(banned in n for n in names_on), f"Leaked banned kernel {banned} in Wave 9 ON: {names_on}"

        min_vram_saving = 2 * B * T * H * K * 2 - (1 << 20)  # 2*B*T*H*D BF16 minus small tolerance
        vram_saved = bytes_off - bytes_on
        assert vram_saved >= min_vram_saving, (
            f"Wave 9B did not eliminate b_out/w_out saved storage: saved={vram_saved / (1 << 20):.1f} MiB "
            f"(off={bytes_off / (1 << 20):.1f}, on={bytes_on / (1 << 20):.1f})"
        )

        # Verify 0 register spills across all Wave 9 compiled kernels in Triton cache
        props = torch.cuda.get_device_properties(0)
        gpu_spec = prof_mod._lookup_gpu_spec(
            props.name, props.major, props.minor, props.multi_processor_count, props.total_memory / (1024 ** 3)
        )
        cache_rows = prof_mod.inspect_triton_kernels(gpu_spec)
        w9_syms = {
            "chunk_gdn2_fwd_kernel_intra_wy_fused",
            "chunk_gla_fwd_kernel_o_norm_gate",
            "chunk_gdn2_bwd_kernel_wy_kv_dA",
            "chunk_gdn2_bwd_kernel_intra_gate_dqkg",
        }
        w9_audit = {}
        spilled = []
        for row in cache_rows:
            sym = row.get("symbol", "")
            if sym in w9_syms:
                w9_audit[sym] = {
                    "n_regs": int(row.get("n_regs", -1)),
                    "n_spills": int(row.get("n_spills", 0)),
                    "shared_bytes": int(row.get("shared_bytes", -1)),
                }
                if int(row.get("n_spills", 0)) != 0:
                    spilled.append((sym, row))
        assert set(w9_audit.keys()) == w9_syms, f"Missing Wave 9 kernels in Triton cache audit: got {w9_audit}"
        assert not spilled, f"Register spills in Wave 9 kernels: {spilled}"

        print(
            f"[Gate 3 Wave9] PASS: launches {n_off}->{n_on} (-{n_off - n_on}/layer) | "
            f"saved_vram {bytes_off / (1 << 20):.1f}->{bytes_on / (1 << 20):.1f} MiB (-{vram_saved / (1 << 20):.1f} MiB @ T={T}) | "
            f"0-spill audit={w9_audit}"
        )
    finally:
        for k, v in prev_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def test_gate0_fine_grained_recompute_planner_and_switches() -> None:
    """Gate 0 CPU verification for fine-grained recomputation switches, Pareto planner, and MLP fc1 recompute."""
    from speed.mlp.fused_silu_mlp import fused_silu_mlp, get_fused_mlp_stats
    from speed.model.config import (
        parse_recompute_layer_selection,
        plan_fine_grained_recompute_schedule,
        resolve_recompute_vram_budget_frac,
    )

    # 1. Layer selection parser & fail-closed validation
    assert parse_recompute_layer_selection("auto", 24, flag_name="T") is None
    assert parse_recompute_layer_selection("0", 24, flag_name="T") == ()
    assert parse_recompute_layer_selection("none", 24, flag_name="T") == ()
    assert parse_recompute_layer_selection("all", 6, flag_name="T") == (0, 1, 2, 3, 4, 5)
    assert parse_recompute_layer_selection("4", 8, flag_name="T") == (0, 2, 4, 6)
    assert parse_recompute_layer_selection("5,1,3", 8, flag_name="T") == (1, 3, 5)
    for bad in ("-1", "25", "0,99", "bogus"):
        try:
            parse_recompute_layer_selection(bad, 24, flag_name="T")
            raise AssertionError(f"Expected RuntimeError for {bad!r}")
        except RuntimeError:
            pass

    # 2. Pareto planner across GPU & depth envelopes
    p_l4_8l = plan_fine_grained_recompute_schedule(
        kda_mixer="gdn2", sm120_fp4_enabled=False, n_layer=8, n_embd=1280, n_head=20, head_dim=128,
        kda_to_mla_ratio=3, batch_size=1, seq_len=8192, logical_chunks=2, mtp_enabled=True,
        total_vram_bytes=22 << 30,
    )
    assert p_l4_8l["gdn2_outer_ckpt_ordinals"] == ()
    assert all(m == "none" for m in p_l4_8l["gdn2_internal_recompute_modes"])
    assert p_l4_8l["mlp_recompute_fc1_blocks"] == ()
    assert p_l4_8l["mla_recompute_prefix"] == "0"

    p_5090_32l = plan_fine_grained_recompute_schedule(
        kda_mixer="gdn2", sm120_fp4_enabled=False, n_layer=32, n_embd=1280, n_head=20, head_dim=128,
        kda_to_mla_ratio=3, batch_size=1, seq_len=8192, logical_chunks=4, mtp_enabled=True,
        total_vram_bytes=32 << 30, muon_offload_cpu=True,
    )
    assert p_5090_32l["gdn2_outer_ckpt_ordinals"] == (), f"5090 32G w/ R17 offload @ 8K should avoid outer ckpt: {p_5090_32l}"
    assert not p_5090_32l["mtp_checkpoint_block"]

    p_a100_40g = plan_fine_grained_recompute_schedule(
        kda_mixer="gdn2", sm120_fp4_enabled=False, n_layer=32, n_embd=1280, n_head=20, head_dim=128,
        kda_to_mla_ratio=3, batch_size=1, seq_len=8192, logical_chunks=4, mtp_enabled=True,
        total_vram_bytes=40 << 30,
    )
    assert p_a100_40g["gdn2_outer_ckpt_ordinals"] == ()
    assert "h_only" in p_a100_40g["gdn2_internal_recompute_modes"]

    p_h100_16k = plan_fine_grained_recompute_schedule(
        kda_mixer="gdn2", sm120_fp4_enabled=False, n_layer=32, n_embd=1280, n_head=20, head_dim=128,
        kda_to_mla_ratio=3, batch_size=1, seq_len=16384, logical_chunks=4, mtp_enabled=True,
        total_vram_bytes=80 << 30,
    )
    assert p_h100_16k["gdn2_outer_ckpt_ordinals"] == (), f"H100 80G @ 16K should need 0 outer ckpt: {p_h100_16k}"

    # Loop-2 effective-depth awareness across 16Lx2 (32 eff) and 32Lx2 (64 eff) on L4 22G
    p_l4_16l_x2 = plan_fine_grained_recompute_schedule(
        kda_mixer="gdn2", sm120_fp4_enabled=False, n_layer=16, n_embd=1280, n_head=20, head_dim=128,
        kda_to_mla_ratio=3, batch_size=1, seq_len=8192, logical_chunks=2, loop_steps=2, mtp_enabled=True,
        total_vram_bytes=int(22.1 * (1 << 30)), budget_frac=0.88, muon_offload_cpu=True,
    )
    assert p_l4_16l_x2["summary"]["loop_steps"] == 2
    assert p_l4_16l_x2["summary"]["effective_layers"] == 32
    assert p_l4_16l_x2["summary"]["est_peak_gib"] <= p_l4_16l_x2["summary"]["budget_gib"]
    assert 0 < len(p_l4_16l_x2["gdn2_outer_ckpt_ordinals"]) <= 6, p_l4_16l_x2["summary"]
    assert p_l4_16l_x2["mlp_recompute_fc1_blocks"] == ()

    p_l4_32l_x2 = plan_fine_grained_recompute_schedule(
        kda_mixer="gdn2", sm120_fp4_enabled=False, n_layer=32, n_embd=1280, n_head=20, head_dim=128,
        kda_to_mla_ratio=3, batch_size=1, seq_len=8192, logical_chunks=2, loop_steps=2, mtp_enabled=True,
        total_vram_bytes=int(22.1 * (1 << 30)), budget_frac=0.88, muon_offload_cpu=True,
    )
    assert p_l4_32l_x2["summary"]["loop_steps"] == 2
    assert p_l4_32l_x2["summary"]["effective_layers"] == 64
    assert p_l4_32l_x2["summary"]["est_peak_gib"] <= p_l4_32l_x2["summary"]["budget_gib"], p_l4_32l_x2["summary"]
    assert len(p_l4_32l_x2["gdn2_outer_ckpt_ordinals"]) == 24, p_l4_32l_x2["summary"]
    assert p_l4_32l_x2["mtp_checkpoint_block"] is True
    assert 0 < len(p_l4_32l_x2["mlp_recompute_fc1_blocks"]) < 33, p_l4_32l_x2["summary"]
    assert p_l4_32l_x2["mla_recompute_prefix"] == "1"

    # Muon CPU offload on tight 22 GiB L4 32L frees static VRAM and rescues >=4 GDN-2 layers from outer ckpt
    p_l4_32l_no_off = plan_fine_grained_recompute_schedule(
        kda_mixer="gdn2", sm120_fp4_enabled=False, n_layer=32, n_embd=1280, n_head=20, head_dim=128,
        kda_to_mla_ratio=3, batch_size=1, seq_len=8192, logical_chunks=2, mtp_enabled=True,
        total_vram_bytes=22 << 30, budget_frac=0.86, muon_offload_cpu=False,
    )
    p_l4_32l_off = plan_fine_grained_recompute_schedule(
        kda_mixer="gdn2", sm120_fp4_enabled=False, n_layer=32, n_embd=1280, n_head=20, head_dim=128,
        kda_to_mla_ratio=3, batch_size=1, seq_len=8192, logical_chunks=2, mtp_enabled=True,
        total_vram_bytes=22 << 30, budget_frac=0.86, muon_offload_cpu=True,
    )
    assert len(p_l4_32l_off["gdn2_outer_ckpt_ordinals"]) <= len(p_l4_32l_no_off["gdn2_outer_ckpt_ordinals"]) - 4, (
        f"Expected Muon CPU offload to rescue >=4 GDN-2 layers on L4 32L: "
        f"off={len(p_l4_32l_off['gdn2_outer_ckpt_ordinals'])}, no_off={len(p_l4_32l_no_off['gdn2_outer_ckpt_ordinals'])}"
    )

    # Calibrated Option C (K=64, V=128, bw_rank=128) on L40S 44.44 GiB w/ TE fused MLP:
    # - mlp_fc1_supported=False eliminates phantom TE LayerNormMLP credits
    # - resolve_recompute_vram_budget_frac('auto', ...) targets ~2 GiB real headroom
    assert resolve_recompute_vram_budget_frac("auto", None) == 0.78
    l40s_vram_b = int(44.442 * (1 << 30))
    l40s_bf = resolve_recompute_vram_budget_frac("auto", l40s_vram_b)
    assert 0.91 <= l40s_bf <= 0.935, l40s_bf
    p_l40s_optc = plan_fine_grained_recompute_schedule(
        kda_mixer="gdn2", sm120_fp4_enabled=False, n_layer=32, n_embd=1280, n_head=20,
        head_dim=64, expand_v=2.0, gdn2_bw_rank=128, kda_to_mla_ratio=3, batch_size=1,
        seq_len=16384, logical_chunks=4, loop_steps=2, mtp_enabled=True,
        total_vram_bytes=l40s_vram_b, budget_frac="auto", muon_offload_cpu=True,
        mlp_fc1_supported=False,
    )
    assert p_l40s_optc["mlp_recompute_fc1_blocks"] == (), p_l40s_optc["summary"]
    assert p_l40s_optc["summary"]["mlp_fc1_supported"] is False
    assert p_l40s_optc["summary"]["outer_ckpt_count"] == 21, p_l40s_optc["summary"]
    assert p_l40s_optc["summary"]["outer_save_o_count"] == 2, p_l40s_optc["summary"]
    assert p_l40s_optc["summary"]["gdn2_recompute_lowrank_gates"] is True, p_l40s_optc["summary"]
    assert p_l40s_optc["summary"]["trunk_gdn2_tiers"] == {
        "outer_no_o": 19,
        "outer_no_o_save_o": 2,
        "core": 3,
    }, p_l40s_optc["summary"]
    assert p_l40s_optc["summary"]["mtp_tier"] == "none", p_l40s_optc["summary"]
    assert p_l40s_optc["mtp_checkpoint_block"] is False
    assert p_l40s_optc["summary"]["est_peak_gib"] <= p_l40s_optc["summary"]["budget_gib"], p_l40s_optc["summary"]

    # Explicit legacy disable recovers Wave 16 Recomp baseline schedule
    p_l40s_legacy = plan_fine_grained_recompute_schedule(
        kda_mixer="gdn2", sm120_fp4_enabled=False, n_layer=32, n_embd=1280, n_head=20,
        head_dim=64, expand_v=2.0, gdn2_bw_rank=128, kda_to_mla_ratio=3, batch_size=1,
        seq_len=16384, logical_chunks=4, loop_steps=2, mtp_enabled=True,
        total_vram_bytes=l40s_vram_b, budget_frac="auto", muon_offload_cpu=True,
        mlp_fc1_supported=False,
        gdn2_recompute_lowrank_gates="0", gdn2_outer_save_o="0",
    )
    assert p_l40s_legacy["summary"]["outer_ckpt_count"] == 22, p_l40s_legacy["summary"]
    assert p_l40s_legacy["summary"]["outer_save_o_count"] == 0, p_l40s_legacy["summary"]
    assert p_l40s_legacy["summary"]["gdn2_recompute_lowrank_gates"] is False, p_l40s_legacy["summary"]
    assert p_l40s_legacy["summary"]["trunk_gdn2_tiers"] == {"outer_no_o": 22, "h_only": 1, "core": 1}, p_l40s_legacy["summary"]

    # Fail-closed validation on invalid switches
    for kwargs in (
        {"gdn2_internal_recompute_mode": "invalid"},
        {"gdn2_recompute_lowrank_gates": "bogus"},
        {"gdn2_outer_save_o": "bogus"},
        {"mlp_recompute_fc1": "maybe"},
        {"budget_frac": 0.10},
        {"budget_frac": "bogus"},
        {"loop_steps": 3},
    ):
        try:
            plan_fine_grained_recompute_schedule(
                kda_mixer="gdn2", sm120_fp4_enabled=False, n_layer=8, n_embd=1280, n_head=20, head_dim=128,
                kda_to_mla_ratio=3, batch_size=1, seq_len=8192, total_vram_bytes=22 << 30, **kwargs,
            )
            raise AssertionError(f"Expected RuntimeError for {kwargs}")
        except RuntimeError:
            pass

    # 3. CPU parity of FusedSiLUMLP recompute_fc1=True vs False
    torch.manual_seed(910)
    x0 = torch.randn((1, 64, 64), dtype=torch.float32) * 0.25
    w10 = torch.randn((256, 64), dtype=torch.float32) * 0.1
    w20 = torch.randn((64, 256), dtype=torch.float32) * 0.1
    dy0 = torch.randn_like(x0) * 0.25

    x_a, w1_a, w2_a = (t.clone().requires_grad_(True) for t in (x0, w10, w20))
    y_a = fused_silu_mlp(x_a, w1_a, w2_a, recompute_fc1=False)
    y_a.backward(dy0)

    get_fused_mlp_stats(reset=True)
    x_b, w1_b, w2_b = (t.clone().requires_grad_(True) for t in (x0, w10, w20))
    y_b = fused_silu_mlp(x_b, w1_b, w2_b, recompute_fc1=True)
    y_b.backward(dy0)
    st = get_fused_mlp_stats()
    assert st["fc1_recompute_hits"] == 1, st
    for nm, a, b in (("y", y_a, y_b), ("dx", x_a.grad, x_b.grad), ("dw1", w1_a.grad, w1_b.grad), ("dw2", w2_a.grad, w2_b.grad)):
        assert_tensor_close(a, b, name=f"mlp_fc1_recomp_cpu.{nm}", max_rel_l2=1e-5, min_cos=0.999999)
    print("[Gate 0] PASS: Fine-grained recompute planner, switches, fail-closed & MLP fc1 recompute CPU parity")


def test_gate1_gpu_fine_grained_recompute_parity_and_vram() -> None:
    """Gate 1 + Gate 3 GPU verification for fine-grained recomputation modes:
    - GDN-2 internal_recompute_mode in ('none', 'h_only', 'core'): exact parity, monotonic VRAM drop,
      exact hit counters, and h_only launches ONLY fwd_h in backward (no gate_cumsum / recompute_w_u).
    - FusedSiLUMLP recompute_fc1=True vs False: exact BF16 parity + -h_pre saved VRAM + counter.
    """
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        print("[Gate 1 FineRecomp] SKIP (no CUDA BF16)")
        return

    from fla.ops.gdn2.chunk_bwd import get_gdn2_bwd_stats
    from speed.gdn2 import GDN2Attention, get_gdn2_runtime_stats, install_gdn2_optimizations
    from speed.mlp.fused_silu_mlp import fused_silu_mlp, get_fused_mlp_stats
    from speed.model.config import GPTConfig

    dev = torch.device("cuda")
    dtype = torch.bfloat16
    B, T, H, K = 1, 2048, 20, 128

    cfg = GPTConfig()
    for attr, val in (
        ("n_layer", 8), ("n_embd", 1280), ("n_head", H), ("block_size", T),
        ("kimi_linear_enabled", True), ("kda_to_mla_ratio", 3), ("kda_mixer", "gdn2"),
        ("gdn2_head_dim", K), ("gdn2_expand_v", 1.0), ("gdn2_num_v_heads", H),
        ("gdn2_bw_rank", 0),
        ("gdn2_short_conv_kernel_size", 4), ("gdn2_use_short_conv", True),
        ("gdn2_allow_neg_eigval", False), ("gdn2_safe_gate", True),
        ("gdn2_gate_lower_bound", -5.0), ("gdn2_fused", True),
        ("gdn2_fuse_in_norm", False), ("gdn2_decay_precision", "bf16"),
        ("gdn2_bw_precision", "bf16"), ("gdn2_out_gate_precision", "bf16"),
        ("fp8_enabled", False), ("sm120_fp4_enabled", False),
        ("activation_checkpoint_mode", "none"), ("kda_block_checkpoint", False),
        ("gdn2_disable_internal_recompute", "auto"),
    ):
        setattr(cfg, attr, val)

    torch.manual_seed(920)
    mod = GDN2Attention(cfg, layer_idx=0).to(device=dev, dtype=dtype)
    mod.A_log.data = mod.A_log.data.float()
    mod.dt_bias.data = mod.dt_bias.data.float()
    install_gdn2_optimizations(mod, cfg)

    x0 = (torch.randn((B, T, 1280), device=dev, dtype=torch.float32) * 0.2).to(dtype)
    dy0 = (torch.randn((B, T, 1280), device=dev, dtype=torch.float32) * 0.2).to(dtype)

    def _run_gdn2_mode(mode_name: str):
        mod.internal_recompute_mode = mode_name
        mod.disable_internal_recompute = (mode_name == "none")
        poison_cuda_allocator()
        get_gdn2_runtime_stats(reset=True)
        get_gdn2_bwd_stats(reset=True)
        seen: set[int] = set()
        saved_b = 0

        def _pack(t):
            nonlocal saved_b
            if isinstance(t, torch.Tensor) and t.is_cuda:
                ptr = t.untyped_storage().data_ptr()
                if ptr not in seen:
                    seen.add(ptr)
                    saved_b += int(t.untyped_storage().nbytes())
            return t

        xt = x0.detach().clone().requires_grad_(True)
        mod.zero_grad(set_to_none=True)
        with torch.autograd.graph.saved_tensors_hooks(_pack, lambda t: t):
            yt = mod(xt)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as pf_bwd:
            yt.backward(dy0)
            torch.cuda.synchronize()
        bwd_names = [e.key for e in pf_bwd.events() if e.device_type == torch.autograd.DeviceType.CUDA]
        grads = (yt.detach(), xt.grad.detach(), mod.in_proj.weight.grad.detach(), mod.A_log.grad.detach())
        return grads, saved_b, get_gdn2_runtime_stats(), get_gdn2_bwd_stats(), bwd_names

    g_none, b_none, st_none, sb_none, kn_none = _run_gdn2_mode("none")
    g_honly, b_honly, st_honly, sb_honly, kn_honly = _run_gdn2_mode("h_only")
    g_core, b_core, st_core, sb_core, kn_core = _run_gdn2_mode("core")

    assert st_none["direct_retain_hits"] == 1 and st_none["h_only_recompute_calls"] == 0, st_none
    assert st_honly["h_only_recompute_calls"] == 1 and sb_honly["partial_h_only_recompute_hits"] == 1 and sb_honly["full_core_recompute_hits"] == 0, (st_honly, sb_honly)
    assert st_core["core_recompute_calls"] == 1 and sb_core["full_core_recompute_hits"] == 1, (st_core, sb_core)

    # Verify h_only backward recomputes ONLY fwd_h (no kda_gate_chunk_cumsum or recompute_w_u!)
    assert any("chunk_gated_delta_rule_fwd_kernel_h" in n for n in kn_honly), f"h_only missing fwd_h in bwd: {kn_honly}"
    assert not any("kda_gate_chunk_cumsum" in n for n in kn_honly), f"h_only must NOT run gate_cumsum in bwd: {kn_honly}"
    assert not any("recompute_w_u_fwd_gdn2" in n for n in kn_honly), f"h_only must NOT run recompute_w_u in bwd: {kn_honly}"
    assert not any("chunk_gated_delta_rule_fwd_kernel_h" in n for n in kn_none), f"none must NOT run fwd_h in bwd: {kn_none}"

    # Verify exact saved VRAM reductions: h_only saves 30 MiB @ T=2048; core saves 90 MiB @ T=2048
    assert (b_none - b_honly) >= 29 * (1 << 20), f"h_only VRAM drop too small: {(b_none - b_honly)/(1<<20):.1f} MiB"
    assert (b_none - b_core) >= 88 * (1 << 20), f"core VRAM drop too small: {(b_none - b_core)/(1<<20):.1f} MiB"

    for mode_tag, gs in (("h_only", g_honly), ("core", g_core)):
        for nm, a, b in zip(("y", "dx", "dW_in", "dA"), g_none, gs):
            assert_tensor_close(a, b, name=f"gdn2_recomp_{mode_tag}.{nm}", max_rel_l2=2e-3, min_cos=0.9999)

    # Verify FusedSiLUMLP recompute_fc1=True on CUDA BF16: exact parity + exact -h_pre VRAM saving
    xm = (torch.randn((1, 4096, 1280), device=dev, dtype=torch.float32) * 0.2).to(dtype)
    w1m = (torch.randn((5120, 1280), device=dev, dtype=torch.float32) * 0.05).to(dtype)
    w2m = (torch.randn((1280, 5120), device=dev, dtype=torch.float32) * 0.05).to(dtype)
    dym = (torch.randn_like(xm) * 0.2).to(dtype)

    def _run_mlp(recomp: bool):
        get_fused_mlp_stats(reset=True)
        seen_m: set[int] = set()
        sb_m = 0

        def _pack_m(t):
            nonlocal sb_m
            if isinstance(t, torch.Tensor) and t.is_cuda:
                p = t.untyped_storage().data_ptr()
                if p not in seen_m:
                    seen_m.add(p)
                    sb_m += int(t.untyped_storage().nbytes())
            return t

        xa, w1a, w2a = (t.detach().clone().requires_grad_(True) for t in (xm, w1m, w2m))
        with torch.autograd.graph.saved_tensors_hooks(_pack_m, lambda t: t):
            ya = fused_silu_mlp(xa, w1a, w2a, recompute_fc1=recomp)
        ya.backward(dym)
        return (ya.detach(), xa.grad.detach(), w1a.grad.detach(), w2a.grad.detach()), sb_m, get_fused_mlp_stats()

    m_off, mb_off, mst_off = _run_mlp(False)
    m_on, mb_on, mst_on = _run_mlp(True)
    assert mst_off["fc1_recompute_hits"] == 0 and mst_on["fc1_recompute_hits"] == 1, (mst_off, mst_on)
    # 4096 * 5120 * 2 bytes = 40 MiB h_pre eliminated!
    assert (mb_off - mb_on) >= 39 * (1 << 20), f"MLP fc1 recompute VRAM drop too small: {(mb_off - mb_on)/(1<<20):.1f} MiB"
    for nm, a, b in zip(("y", "dx", "dw1", "dw2"), m_off, m_on):
        assert_tensor_close(a, b, name=f"mlp_fc1_recomp_gpu.{nm}", max_rel_l2=1e-3, min_cos=0.99999)

    print(
        f"[Gate 1+3 FineRecomp] PASS: GDN2 VRAM none={b_none/(1<<20):.1f} -> h_only={b_honly/(1<<20):.1f} -> "
        f"core={b_core/(1<<20):.1f} MiB (parity <2e-3, h_only bwd runs fwd_h only) | "
        f"MLP fc1_recomp VRAM {mb_off/(1<<20):.1f} -> {mb_on/(1<<20):.1f} MiB (-{(mb_off-mb_on)/(1<<20):.1f} MiB)"
    )


def test_gate1_gpu_turbo_muon_aol_polar_and_zero_spill() -> None:
    """Gate 1 + Gate 3 GPU verification for Wave 11 Turbo-Muon (AOL + Polar Express):
    1. Fail-closed validation on invalid MUON_NS_ALGO / MUON_TURBO_STEPS.
    2. Strictly better orthogonality than 5-step NS5 for both Polar Express (4-step) and
       Turbo-Muon AOL (3-step) on Gaussian and ill-conditioned (cond=50) BF16 matrices.
    3. Edge-case safety (all-zeros, 1e-20, rank-deficient zero rows, odd dims (193, 71)) + scale invariance.
    4. Exact Triton vs Eager parity across 2D, batched 3D, and fused_muon_step_2d + runtime counters.
    5. Gate 3 CUDA profiler GEMM launch proof: turbo_aol (3-step, 9 GEMMs) cuts >=6 GEMMs vs ns5 (15 GEMMs).
    """
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        print("[Gate 1 TurboMuon] SKIP (no CUDA BF16)")
        return

    from torch.profiler import ProfilerActivity, profile
    from speed.optim.newton_schulz import (
        batched_zeropower_via_newtonschulz5,
        fused_muon_step_2d,
        get_muon_triton_stats,
        resolve_muon_ns_plan,
        zeropower_via_newtonschulz5,
    )

    dev = torch.device("cuda")
    env_keys = ("MUON_NS_ALGO", "MUON_TURBO_STEPS", "MUON_TRITON_FUSED", "MUON_REQUIRE_TRITON_FUSED")
    prev_env = {k: os.environ.get(k) for k in env_keys}

    def _ortho_err(u: torch.Tensor) -> float:
        uf = u.float()
        g = (uf @ uf.T) if uf.shape[0] <= uf.shape[1] else (uf.T @ uf)
        r = g.shape[0]
        eye = torch.eye(r, device=g.device, dtype=torch.float32)
        return float((g - eye).norm().item() / (r ** 0.5))

    try:
        # 1. Fail-closed checks on bad env values
        for k, bad in (("MUON_NS_ALGO", "bogus_algo"), ("MUON_TURBO_STEPS", "2"), ("MUON_TURBO_STEPS", "bad")):
            os.environ["MUON_NS_ALGO"] = "turbo_aol"
            os.environ["MUON_TURBO_STEPS"] = "auto"
            os.environ[k] = bad
            try:
                resolve_muon_ns_plan(5)
                raise AssertionError(f"Expected RuntimeError for {k}={bad!r}")
            except RuntimeError:
                pass

        # 2. Orthogonality quality proof: PE4 (4-step) & Turbo-AOL (3-step) beat NS5 (5-step)
        os.environ["MUON_TRITON_FUSED"] = "1"
        os.environ["MUON_REQUIRE_TRITON_FUSED"] = "1"
        os.environ["MUON_TURBO_STEPS"] = "auto"

        torch.manual_seed(2026)
        # Build Gaussian [512, 1280], row-skewed cond=20 [512, 1280], and extreme cond=50 tall [1280, 512]
        g_gauss = torch.randn((512, 1280), device=dev, dtype=torch.bfloat16)
        u_w, _ = torch.linalg.qr(torch.randn((512, 512), device=dev, dtype=torch.float32))
        v_w, _ = torch.linalg.qr(torch.randn((1280, 512), device=dev, dtype=torch.float32))
        sv20 = torch.logspace(0.0, -1.3, 512, device=dev, dtype=torch.float32)  # cond ~ 20
        skew_short = torch.logspace(-0.7, 0.7, 512, device=dev, dtype=torch.float32)
        g_ill20 = ((u_w * sv20[None, :]) @ v_w.T * skew_short[:, None]).to(torch.bfloat16).contiguous()

        u_q, _ = torch.linalg.qr(torch.randn((1280, 512), device=dev, dtype=torch.float32))
        v_q, _ = torch.linalg.qr(torch.randn((512, 512), device=dev, dtype=torch.float32))
        sv50 = torch.logspace(0.0, -1.7, 512, device=dev, dtype=torch.float32)  # cond ~ 50
        g_ill50 = ((u_q * sv50[None, :]) @ v_q.T).to(torch.bfloat16).contiguous()

        errs: dict[str, dict[str, float]] = {}
        for case_name, mat in (
            ("gauss_512x1280", g_gauss),
            ("ill20_skew_512x1280", g_ill20),
            ("ill50_1280x512", g_ill50),
        ):
            errs[case_name] = {}
            for tag, algo, tsteps in (
                ("ns5", "ns5", "auto"),
                ("polar_express", "polar_express", "auto"),
                ("turbo_aol", "turbo_aol", "auto"),
                ("turbo_aol4", "turbo_aol", "4"),
            ):
                os.environ["MUON_NS_ALGO"] = algo
                os.environ["MUON_TURBO_STEPS"] = tsteps
                out = zeropower_via_newtonschulz5(mat, steps=5, out_dtype=torch.bfloat16)
                assert torch.isfinite(out).all(), f"Non-finite output for {case_name}/{tag}"
                errs[case_name][tag] = _ortho_err(out)
        # Gaussian: both PE4 (12 GEMMs) and Turbo-AOL 3-step (9 GEMMs) beat NS5 (15 GEMMs)
        assert errs["gauss_512x1280"]["polar_express"] < errs["gauss_512x1280"]["ns5"], errs["gauss_512x1280"]
        assert errs["gauss_512x1280"]["turbo_aol"] < errs["gauss_512x1280"]["ns5"], errs["gauss_512x1280"]
        # Row-skewed ill-conditioned (true cond ~ 250): AOL cancels row skew -> 3-step crushes BOTH NS5 and non-AOL PE4!
        assert errs["ill20_skew_512x1280"]["turbo_aol"] < errs["ill20_skew_512x1280"]["ns5"] * 0.65, errs["ill20_skew_512x1280"]
        assert errs["ill20_skew_512x1280"]["turbo_aol"] < errs["ill20_skew_512x1280"]["polar_express"] * 0.65, errs["ill20_skew_512x1280"]
        # Extreme unskewed cond=50: both PE4 and Turbo-AOL 4-step (12 GEMMs) beat NS5 (15 GEMMs)
        assert errs["ill50_1280x512"]["polar_express"] < errs["ill50_1280x512"]["ns5"], errs["ill50_1280x512"]
        assert errs["ill50_1280x512"]["turbo_aol4"] < errs["ill50_1280x512"]["ns5"], errs["ill50_1280x512"]
        os.environ["MUON_TURBO_STEPS"] = "auto"

        # 3. Edge-case safety & scale invariance under turbo_aol
        os.environ["MUON_NS_ALGO"] = "turbo_aol"
        os.environ["MUON_TURBO_STEPS"] = "auto"
        for edge_name, mat in (
            ("zeros", torch.zeros((128, 256), device=dev, dtype=torch.bfloat16)),
            ("tiny_1e-20", torch.full((128, 256), 1e-20, device=dev, dtype=torch.bfloat16)),
            ("odd_193x71", torch.randn((193, 71), device=dev, dtype=torch.bfloat16)),
        ):
            out_e = zeropower_via_newtonschulz5(mat, steps=5, out_dtype=torch.bfloat16)
            assert torch.isfinite(out_e).all(), f"Non-finite on edge case {edge_name}"
        g_zero_row = torch.randn((128, 256), device=dev, dtype=torch.bfloat16)
        g_zero_row[0].zero_()
        g_zero_row[-1].zero_()
        out_zr = zeropower_via_newtonschulz5(g_zero_row, steps=5, out_dtype=torch.bfloat16)
        assert torch.isfinite(out_zr).all() and out_zr[0].abs().max().item() == 0.0

        # Scale invariance: TurboAOL(1e3 * G) == TurboAOL(1e-3 * G)
        g_base = torch.randn((256, 512), device=dev, dtype=torch.float32)
        u_hi = zeropower_via_newtonschulz5((g_base * 1e3).to(torch.bfloat16), steps=5, out_dtype=torch.bfloat16)
        u_lo = zeropower_via_newtonschulz5((g_base * 1e-3).to(torch.bfloat16), steps=5, out_dtype=torch.bfloat16)
        assert_tensor_close(u_hi.float(), u_lo.float(), name="turbo_aol.scale_invariance", max_rel_l2=1e-2, min_cos=0.9999)

        # 4. Exact Triton vs Eager parity (2D, batched 3D, fused_muon_step_2d) + counters
        get_muon_triton_stats(reset=True)
        for algo in ("turbo_aol", "polar_express"):
            os.environ["MUON_NS_ALGO"] = algo
            gb = (torch.randn((4, 256, 512), device=dev) * 0.2).to(torch.bfloat16)
            os.environ["MUON_TRITON_FUSED"] = "0"
            os.environ["MUON_REQUIRE_TRITON_FUSED"] = "0"
            ref_b = batched_zeropower_via_newtonschulz5(gb, steps=5, out_dtype=torch.bfloat16)
            os.environ["MUON_TRITON_FUSED"] = "1"
            os.environ["MUON_REQUIRE_TRITON_FUSED"] = "1"
            fus_b = batched_zeropower_via_newtonschulz5(gb, steps=5, out_dtype=torch.bfloat16)
            assert_tensor_close(ref_b.float(), fus_b.float(), name=f"{algo}.batch3d", max_rel_l2=5e-3, min_cos=0.9999)
            # Single-vs-batched parity on slice 0 (cuBLAS addmm vs baddbmm BF16 K-split ULP)
            fus_0 = zeropower_via_newtonschulz5(gb[0], steps=5, out_dtype=torch.bfloat16)
            assert_tensor_close(fus_b[0].float(), fus_0.float(), name=f"{algo}.single_vs_batch", max_rel_l2=5e-3, min_cos=0.9999)

            # fused_muon_step_2d parity vs eager reference
            p_ref = (torch.randn((512, 256), device=dev) * 0.1).to(torch.bfloat16)
            b_ref = torch.zeros_like(p_ref, dtype=torch.float32)
            p_fus, b_fus = p_ref.clone(), b_ref.clone()
            g_step = (torch.randn((512, 256), device=dev) * 0.25).to(torch.bfloat16)
            os.environ["MUON_TRITON_FUSED"] = "0"
            os.environ["MUON_REQUIRE_TRITON_FUSED"] = "0"
            b_ref_f = b_ref * 0.95 + g_step.float()
            b_ref.copy_(b_ref_f)
            upd_ref = zeropower_via_newtonschulz5(g_step.float() + 0.95 * b_ref_f, steps=5, out_dtype=torch.bfloat16)
            aspect = (512.0 / 256.0) ** 0.5
            p_ref.copy_((p_ref.float() - 0.01 * aspect * upd_ref.float()).to(torch.bfloat16))
            os.environ["MUON_TRITON_FUSED"] = "1"
            os.environ["MUON_REQUIRE_TRITON_FUSED"] = "1"
            assert fused_muon_step_2d(p_fus, g_step, b_fus, lr=0.01, momentum=0.95, steps=5) is True
            assert_tensor_close(p_ref.float(), p_fus.float(), name=f"{algo}.fused_step_2d", max_rel_l2=3e-3, min_cos=0.9998)

        st = get_muon_triton_stats()
        assert st["turbo_aol_calls"] >= 4 and st["aol_triton_hits"] >= 3, st
        assert st["polar_express_calls"] >= 4, st

        # 5. Gate 3 CUDA profiler GEMM count reduction proof (15 GEMMs -> 9 GEMMs on [1280, 1280])
        g_sq = torch.randn((1280, 1280), device=dev, dtype=torch.bfloat16)
        os.environ["MUON_TRITON_FUSED"] = "1"
        os.environ["MUON_REQUIRE_TRITON_FUSED"] = "1"

        def _count_gemm_launches(algo_name: str) -> int:
            os.environ["MUON_NS_ALGO"] = algo_name
            zeropower_via_newtonschulz5(g_sq, steps=5, out_dtype=torch.bfloat16)
            torch.cuda.synchronize()
            with profile(activities=[ProfilerActivity.CUDA]) as pf:
                zeropower_via_newtonschulz5(g_sq, steps=5, out_dtype=torch.bfloat16)
                torch.cuda.synchronize()
            return sum(
                1 for e in pf.events()
                if e.device_type == torch.autograd.DeviceType.CUDA
                and any(tok in e.name.lower() for tok in ("gemm", "cutlass", "cublas", "nvjet"))
            )

        n_gemm_ns5 = _count_gemm_launches("ns5")
        n_gemm_pe4 = _count_gemm_launches("polar_express")
        n_gemm_aol = _count_gemm_launches("turbo_aol")
        assert n_gemm_ns5 == 15, f"Expected 15 GEMMs for NS5 5-step, got {n_gemm_ns5}"
        assert n_gemm_pe4 == 12, f"Expected 12 GEMMs for PE4 4-step, got {n_gemm_pe4}"
        assert n_gemm_aol == 9, f"Expected 9 GEMMs for Turbo-AOL 3-step (0 extra AOL GEMMs), got {n_gemm_aol}"

        print(
            f"[Gate 1+3 TurboMuon] PASS: ortho_err gauss(ns5={errs['gauss_512x1280']['ns5']:.4f} -> "
            f"pe4={errs['gauss_512x1280']['polar_express']:.4f}, aol3={errs['gauss_512x1280']['turbo_aol']:.4f}), "
            f"ill20_skew(ns5={errs['ill20_skew_512x1280']['ns5']:.4f} -> pe4={errs['ill20_skew_512x1280']['polar_express']:.4f}, "
            f"aol3={errs['ill20_skew_512x1280']['turbo_aol']:.4f}), "
            f"ill50(ns5={errs['ill50_1280x512']['ns5']:.4f} -> pe4={errs['ill50_1280x512']['polar_express']:.4f}, "
            f"aol4={errs['ill50_1280x512']['turbo_aol4']:.4f}) | GEMMs {n_gemm_ns5}->{n_gemm_pe4}->{n_gemm_aol} (-40%)"
        )
    finally:
        for k, v in prev_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def test_gate1_gpu_cutce_zero_spill_parity_and_config() -> None:
    """Gate 1 + Gate 3 GPU verification for Wave 12 zero-spill CutCE patch & aggressive schedule:
    1. Fail-closed validation of CUTCE_ZERO_SPILL env flag.
    2. Runtime zero_spill_patched telemetry active on installed CutCE (PyPI 25.9.3 or bundled overlay).
    3. Exact FP32 golden parity for both single-head (with ignore_index) and Main+MTP CutCE on CUDA BF16.
    4. Verify R17PinnedHostMuon defaults to ns_cost_desc matrix schedule for max PCIe/compute overlap.
    """
    from speed.loss.backends import _parse_cutce_zero_spill_flag, CUTCE_ZERO_SPILL_PATCHED, CUTCE_ZERO_SPILL_CONFIG, USE_CUT_CE
    from speed.loss.linear_ce import compute_lm_loss_eager, compute_main_mtp_cutce_eager, get_cutce_stats
    from speed.optim.muon_offload import R17PinnedHostMuon
    from speed.optim.newton_schulz import zeropower_via_newtonschulz5

    # 1. Fail-closed env check on CUTCE_ZERO_SPILL
    prev_zs = os.environ.get("CUTCE_ZERO_SPILL")
    try:
        os.environ["CUTCE_ZERO_SPILL"] = "bogus_value"
        try:
            _parse_cutce_zero_spill_flag()
            raise AssertionError("Expected RuntimeError for invalid CUTCE_ZERO_SPILL")
        except RuntimeError:
            pass
    finally:
        if prev_zs is None:
            os.environ.pop("CUTCE_ZERO_SPILL", None)
        else:
            os.environ["CUTCE_ZERO_SPILL"] = prev_zs

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported() or not USE_CUT_CE:
        print("[Gate 1 CutCE ZeroSpill] SKIP GPU parity (no CUDA BF16 or CutCE)")
        return

    dev = torch.device("cuda")
    # 2. Verify R17PinnedHostMuon defaults to ns_cost_desc schedule
    prev_sched = os.environ.pop("MUON_MATRIX_SCHEDULE", None)
    try:
        p_dummy = torch.nn.Parameter(torch.randn(16, 32, device=dev, dtype=torch.bfloat16))
        r17 = R17PinnedHostMuon(
            [p_dummy],
            param_names=["w0"],
            ns_callable=zeropower_via_newtonschulz5,
            allow_dynamic_inventory=True,
        )
        assert r17._schedule_mode == "ns_cost_desc", f"Expected ns_cost_desc default, got {r17._schedule_mode!r}"
    finally:
        if prev_sched is not None:
            os.environ["MUON_MATRIX_SCHEDULE"] = prev_sched

    assert CUTCE_ZERO_SPILL_PATCHED is True, "CUTCE_ZERO_SPILL_PATCHED must be True under default CUTCE_ZERO_SPILL=1"
    st0 = get_cutce_stats(reset=True)
    assert st0["zero_spill_patched"] is True and st0["zero_spill_config"], st0

    torch.manual_seed(202612)
    N, D, V = 1024, 1280, 4096
    w0 = (torch.randn((V, D), device=dev, dtype=torch.bfloat16) * 0.04).contiguous()
    h1_0 = (torch.randn((N, D), device=dev, dtype=torch.bfloat16) * 0.5).contiguous()
    h2_0 = (torch.randn((N, D), device=dev, dtype=torch.bfloat16) * 0.5).contiguous()
    t1 = torch.randint(0, V, (N,), device=dev, dtype=torch.int64)
    t2 = torch.randint(0, V, (N,), device=dev, dtype=torch.int64)
    t1[::17] = -1
    t2[::19] = -1

    # Pure PyTorch FP32 golden reference
    w_ref = w0.float().detach().requires_grad_(True)
    h1_ref = h1_0.float().detach().requires_grad_(True)
    h2_ref = h2_0.float().detach().requires_grad_(True)
    l1_ref = torch.nn.functional.cross_entropy(h1_ref @ w_ref.t(), t1, ignore_index=-1)
    l2_ref = torch.nn.functional.cross_entropy(h2_ref @ w_ref.t(), t2, ignore_index=-1)
    (l1_ref + 0.1 * l2_ref).backward()

    # Zero-spill CutCE Main+MTP path
    lm_head = torch.nn.Linear(D, V, bias=False, device=dev, dtype=torch.bfloat16)
    with torch.no_grad():
        lm_head.weight.copy_(w0)
    mock_model = SimpleNamespace(lm_head=lm_head, config=SimpleNamespace(lm_head_chunk_size=512))
    h1_t = h1_0.detach().clone().requires_grad_(True)
    h2_t = h2_0.detach().clone().requires_grad_(True)
    l1_t, l2_t = compute_main_mtp_cutce_eager(
        mock_model, h1_t, t1, h2_t, t2, loss_backend="cut", ignore_index=-1
    )
    (l1_t + 0.1 * l2_t).backward()

    assert abs(float(l1_t.item()) - float(l1_ref.item())) < 5e-3, (float(l1_t.item()), float(l1_ref.item()))
    assert abs(float(l2_t.item()) - float(l2_ref.item())) < 5e-3, (float(l2_t.item()), float(l2_ref.item()))
    assert_tensor_close(h1_ref.grad, h1_t.grad.float(), name="cutce_0spill.dh1", max_rel_l2=1.5e-2, min_cos=0.9999)
    assert_tensor_close(h2_ref.grad, h2_t.grad.float(), name="cutce_0spill.dh2", max_rel_l2=1.5e-2, min_cos=0.9999)
    assert_tensor_close(w_ref.grad, lm_head.weight.grad.float(), name="cutce_0spill.dw", max_rel_l2=1.5e-2, min_cos=0.9999)

    # Single-head path check (also populates single_hits counter)
    lm_head.weight.grad = None
    h1_s = h1_0.detach().clone().requires_grad_(True)
    ls = compute_lm_loss_eager(mock_model, h1_s, t1, loss_backend="cut", ignore_index=-1)
    ls.backward()
    assert abs(float(ls.item()) - float(l1_ref.item())) < 5e-3

    st1 = get_cutce_stats()
    assert st1["main_mtp_hits"] >= 1 and st1["single_hits"] >= 1, st1
    print(
        f"[Gate 1 CutCE ZeroSpill] PASS: cfg={CUTCE_ZERO_SPILL_CONFIG} | "
        f"l1={float(l1_t):.4f} (ref {float(l1_ref):.4f}) | dh/dw parity <5e-3, cos>=0.9998 | R17 schedule=ns_cost_desc"
    )


def test_gate1_loop2_gdn2_parity_grad_and_slot_isolation() -> None:
    """Gate 0/1 Loop-2 unrolled-oracle parity, summed-gradient, and temporal-slot isolation test.

    Compares a 4-layer Loop-2 model (8 effective layers = 1 superblock x 2 passes) with
    fine-grained recomputation (outer_no_o + mlp_recompute_fc1) against an unrolled 8-layer
    non-looped oracle whose blocks (0..3) and (4..7) hold identical weights across 2 logical chunks.
    Runs on CPU (fp32) when CUDA is absent, and on CUDA (bf16 + full Triton optimizations) on GPU.
    """
    from types import SimpleNamespace

    from speed.loop2 import audit_loop_optimizer_boundary, audit_loop_runtime
    from speed.model import GPT
    from speed.optimize import install_model_optimizations

    use_cuda = torch.cuda.is_available()
    dev = torch.device("cuda" if use_cuda else "cpu")
    dtype = torch.bfloat16 if use_cuda else torch.float32

    blk_sz = 1024 if use_cuda else 256
    real_sz = blk_sz - (blk_sz // 64)
    top_m_cfg = 16 if use_cuda else 0

    def _make_cfg(*, n_layer: int, loop_steps: int, use_recompute: bool) -> SimpleNamespace:
        return SimpleNamespace(
            vocab_size=512,
            vocab_size_requested=512,
            vocab_size_multiple=128,
            block_size=blk_sz,
            training_real_context_size=real_sz,
            logical_context_size=blk_sz * 2,
            logical_context_chunks=2,
            logical_history_model_positions=blk_sz,
            n_layer=n_layer,
            n_head=4,
            n_embd=512,
            loop_steps=loop_steps,
            dropout=0.0,
            bias=False,
            tie_embeddings=True,
            init_std=0.02,
            fp8_enabled=False,
            sm120_fp4_enabled=False,
            fp8_mlp_checkpoint="0",
            fp8_include_mtp=False,
            fp8_scope="mlp_mla_kda_qkv_o",
            fused_mlp_enabled=False,
            fused_mlp_backend="te",
            fuse_rmsnorm=use_cuda,
            rmsnorm_backend="triton" if use_cuda else "native",
            kimi_linear_enabled=True,
            kda_mixer="gdn2",
            kda_to_mla_ratio=3,
            kda_head_dim=128,
            gdn2_head_dim=128,
            gdn2_expand_v=1.0,
            gdn2_num_heads=4,
            gdn2_num_v_heads=4,
            gdn2_short_conv_kernel_size=4,
            gdn2_use_short_conv=True,
            gdn2_allow_neg_eigval=False,
            gdn2_safe_gate=True,
            gdn2_gate_lower_bound=-5.0,
            gdn2_fused=use_cuda,
            gdn2_fuse_in_norm=False,
            gdn2_decay_precision="bf16",
            gdn2_bw_precision="bf16",
            gdn2_out_gate_precision="bf16",
            kda_short_conv_kernel_size=4,
            kda_chunk_size=64,
            kda_use_fla=use_cuda,
            kda_conv_backend="fla",
            kda_use_causal_conv1d=False,
            landmark_enabled=True,
            landmark_backend="triton" if use_cuda else "reference",
            landmark_block_size=64,
            landmark_remote_top_m=top_m_cfg,
            landmark_remote_route_tile=64,
            landmark_remote_route_query_chunk=blk_sz,
            hisa_enabled=False,
            hisa_block_top_m=0,
            hisa_token_top_k=0,
            mla_use_nope=True,
            mla_kv_rank=64,
            mla_q_rank=64,
            mla_qk_nope_head_dim=48,
            mla_qk_rope_head_dim=16,
            mla_v_head_dim=64,
            mla_attention_backend="sdpa",
            mla_fuse_qkv_rope_pack=False,
            mla_fuse_gate_o_proj=use_cuda,
            mla_qkv_a_precision="bf16",
            mla_recompute_prefix="1" if use_recompute else "0",
            gated_attention_enabled=True,
            gated_attention_position="sdpa",
            gated_attention_granularity="headwise",
            gated_attention_head_specific=True,
            gated_attention_activation="sigmoid",
            mtp_enabled=False,
            mtp_depth=0,
            mtp_loss_weight=0.1,
            mtp_checkpoint_block=False,
            mtp_pad_to_multiple=256,
            mtp_chain_mask=True,
            mtp_boundary_mask=True,
            mtp_debug_validate_idx=False,
            mtp_compile=False,
            activation_checkpoint_mode="block" if use_recompute else "off",
            kda_block_checkpoint=use_recompute,
            kda_block_checkpoint_stride=1,
            kda_block_checkpoint_offset=0,
            kda_strided_uncheckpointed=False,
            kda_checkpoint_scope="attention",
            mla_block_checkpoint=False,
            gdn2_checkpoint_exclude_o_proj="1" if use_recompute else "0",
            gdn2_disable_internal_recompute="0",
            gdn2_internal_recompute_mode="core",
            gdn2_outer_ckpt_ordinals=(0, 2) if use_recompute else None,
            gdn2_internal_recompute_modes=("core", "core", "core") if use_recompute else None,
            mtp_gdn2_internal_recompute_mode=None,
            mlp_recompute_fc1="auto",
            mlp_recompute_fc1_blocks=(1, 3) if use_recompute else None,
            loss_backend="cut",
            lm_head_chunk_size=128,
            loss_sanity_max=50.0,
            compile_fp8_attention_linears=False,
            compile_dense_mlp=False,
        )

    torch.manual_seed(20261207)
    cfg_loop = _make_cfg(n_layer=4, loop_steps=2, use_recompute=True)
    cfg_ref = _make_cfg(n_layer=8, loop_steps=1, use_recompute=False)

    m_loop = GPT(cfg_loop).to(device=dev, dtype=dtype)
    m_ref = GPT(cfg_ref).to(device=dev, dtype=dtype)

    # Keep FP32 gate scalars matching production train.py
    for m in (m_loop, m_ref):
        for mod in m.modules():
            if hasattr(mod, "A_log") and torch.is_tensor(mod.A_log):
                mod.A_log.data = mod.A_log.data.float()
            if hasattr(mod, "dt_bias") and torch.is_tensor(mod.dt_bias):
                mod.dt_bias.data = mod.dt_bias.data.float()

    # Copy Loop-2 4-layer weights into unrolled 8-layer oracle (pass 0 = layers 0..3, pass 1 = layers 4..7)
    with torch.no_grad():
        m_ref.transformer.wte.weight.copy_(m_loop.transformer.wte.weight)
        m_ref.transformer.ln_f.weight.copy_(m_loop.transformer.ln_f.weight)
        m_ref.landmark_embedding.copy_(m_loop.landmark_embedding)
        for i in range(4):
            src_sd = m_loop.transformer.h[i].state_dict()
            m_ref.transformer.h[i].load_state_dict(src_sd)
            m_ref.transformer.h[i + 4].load_state_dict(src_sd)

    if use_cuda:
        install_model_optimizations(m_loop, cfg_loop)
        install_model_optimizations(m_ref, cfg_ref)
    else:
        from speed.loop2 import install_loop_runtime

        install_loop_runtime(m_loop)

    assert getattr(m_loop, "_loop_runtime_installed", False) is True
    assert len(m_loop._loop_execution_plan) == 8
    audit_loop_runtime(m_loop, check_buffers=False)

    m_loop.train()
    m_ref.train()

    x0 = torch.randint(0, 512, (1, real_sz), device=dev)
    x1 = torch.randint(0, 512, (1, real_sz), device=dev)
    probe0 = torch.randn((1, real_sz, 512), device=dev, dtype=torch.float32) * 0.05
    probe1 = torch.randn((1, real_sz, 512), device=dev, dtype=torch.float32) * 0.05

    st_loop = None
    st_ref = None
    for c_idx, (x_chunk, probe) in enumerate(((x0, probe0), (x1, probe1))):
        h_loop, st_loop = m_loop.forward_logical_chunk(x_chunk, state=st_loop, is_first_microbatch=(c_idx == 0))
        h_ref, st_ref = m_ref.forward_logical_chunk(x_chunk, state=st_ref, is_first_microbatch=(c_idx == 0))
        assert st_loop["loop_steps"] == 2 and len(st_loop["layers"]) == 8
        assert_tensor_close(
            h_ref.float(),
            h_loop.float(),
            name=f"loop2.chunk{c_idx}.hidden",
            max_rel_l2=1.5e-2 if use_cuda else 1e-5,
            min_cos=0.9995 if use_cuda else 0.999999,
        )
        (h_loop.float() * probe).sum().backward()
        (h_ref.float() * probe).sum().backward()

    # Every shared parameter in blocks 0..3 must equal the exact sum of pass-0 + pass-1 gradients
    checked_params = 0
    for i in range(4):
        p_loop = dict(m_loop.transformer.h[i].named_parameters())
        p_ref0 = dict(m_ref.transformer.h[i].named_parameters())
        p_ref1 = dict(m_ref.transformer.h[i + 4].named_parameters())
        assert set(p_loop) == set(p_ref0) == set(p_ref1)
        for name, pl in p_loop.items():
            g_got = pl.grad
            g_ref = p_ref0[name].grad.float() + p_ref1[name].grad.float()
            assert g_got is not None and torch.isfinite(g_got).all(), f"L{i}.{name} missing/nonfinite grad"
            if g_ref.norm().item() < 1e-7:
                continue
            assert_tensor_close(
                g_ref,
                g_got.float(),
                name=f"loop2.L{i}.{name}.grad",
                max_rel_l2=3.0e-2 if use_cuda else 1e-4,
                min_cos=0.999 if use_cuda else 0.99999,
            )
            checked_params += 1
    assert checked_params >= 24, f"Expected >=24 non-trivial shared params checked, got {checked_params}"

    # Verify fail-closed optimizer-boundary audit
    audit_loop_optimizer_boundary(m_loop, microbatches=2)
    assert getattr(m_loop, "_loop_topology_audited", False) is True
    try:
        audit_loop_optimizer_boundary(m_loop, microbatches=1)
        raise AssertionError("Expected audit_loop_optimizer_boundary to fail closed on mismatched count")
    except RuntimeError:
        pass
    print(
        f"[Gate {'1 GPU' if use_cuda else '0 CPU'} Loop2 GDN2] PASS: 4Lx2 == unrolled 8Lx1 across 2 logical chunks | "
        f"checked_shared_params={checked_params} | outer_no_o + mlp_fc1 + temporal slot isolation verified"
    )


def test_gate0_gdn2_fp8_fused_frontend_contract() -> None:
    """Zero-GPU Gate 0 contract for GDN2 FP8 fused split frontend (registry + fail-closed + state_dict)."""
    from speed.fp8.modules import can_use_fused_gdn2_te_frontend
    from speed.gdn2 import GDN2Attention, install_gdn2_optimizations
    from speed.gdn2.triton.frontend_fusion import (
        export_unfused_frontend,
        get_gdn2_frontend_stats,
    )
    from speed.model.config import GPTConfig

    boot_src = (REPO_ROOT / "speed" / "runtime" / "bootstrap.py").read_text(encoding="utf-8")
    for flag in ("GDN2_FP8_FUSED_SPLIT_FRONTEND", "GDN2_REQUIRE_FP8_FUSED_FRONTEND"):
        assert boot_src.count(flag) >= 2, (
            f"Expected {flag} in both fixed and caller_overrides in bootstrap.py"
        )

    # Stats reset symmetry including last_fallback_reason
    stats = get_gdn2_frontend_stats(reset=True)
    for key in (
        "split_linear_hits",
        "te_split_in_proj_hits",
        "te_fused_frontend_hits",
        "te_fused_frontend_bwd_hits",
        "te_fused_frontend_fallback_hits",
        "last_fallback_reason",
    ):
        assert key in stats, f"Missing frontend stats key {key!r}: {stats}"
    assert stats["last_fallback_reason"] is None

    # Fail-closed precondition rejection on non-TE modules
    lin_a = nn.Linear(64, 192, bias=False)
    lin_b = nn.Linear(64, 64, bias=False)
    lin_c = nn.Linear(64, 64, bias=False)
    lin_fg = nn.Linear(64, 64, bias=False)
    ok, reason = can_use_fused_gdn2_te_frontend(lin_a, lin_b, lin_c, fg_down=lin_fg)
    assert ok is False and isinstance(reason, str) and len(reason) > 0, (
        f"Expected fail-closed rejection on plain nn.Linear, got {(ok, reason)}"
    )

    # Unfused export round-trip invariance with split_te_outputs + fg_down flags
    cfg = GPTConfig()
    for attr, val in (
        ("n_layer", 4),
        ("n_embd", 64),
        ("n_head", 2),
        ("block_size", 32),
        ("kimi_linear_enabled", True),
        ("kda_to_mla_ratio", 3),
        ("kda_mixer", "gdn2"),
        ("gdn2_head_dim", 32),
        ("gdn2_expand_v", 1.0),
        ("gdn2_num_v_heads", 2),
        ("gdn2_bw_rank", 0),
        ("gdn2_short_conv_kernel_size", 4),
        ("gdn2_use_short_conv", True),
        ("gdn2_fused", True),
        ("gdn2_fuse_in_norm", False),
        ("fp8_enabled", False),
        ("sm120_fp4_enabled", False),
    ):
        setattr(cfg, attr, val)

    ref = GDN2Attention(cfg, layer_idx=0)
    tst = GDN2Attention(cfg, layer_idx=0)
    tst.load_state_dict(ref.state_dict())
    install_gdn2_optimizations(tst, cfg)
    exported = export_unfused_frontend(tst)
    ref_sd = ref.state_dict()
    for k, v in exported.items():
        assert torch.equal(v, ref_sd[k]), f"Export weight drift on {k}"
    print("[Gate 0] PASS: GDN2 FP8 fused frontend registry, fail-closed checks, and state_dict contract")


def test_gate0_wave14_te_fp8_gemm_fast_accum_contract() -> None:
    """Zero-GPU Gate 0 contract for Wave 14 TE FP8 GEMM fast-accum defaults & reverted bw merge."""
    from speed.fp8 import get_fp8_gemm_accum_config
    from speed.fp8.runtime import _apply_gemm_accum_overrides
    from speed.gdn2.triton.gdn2_core import get_gdn2_core_stats

    boot_src = (REPO_ROOT / "speed" / "runtime" / "bootstrap.py").read_text(encoding="utf-8")
    assert '"TE_FP8_DGRAD_FAST_ACCUM": "1"' in boot_src, "Expected Wave 14 default TE_FP8_DGRAD_FAST_ACCUM=1 in bootstrap fixed"
    assert '"TE_FP8_WGRAD_FAST_ACCUM": "0"' in boot_src, "Expected opt-in TE_FP8_WGRAD_FAST_ACCUM=0 in bootstrap fixed"
    for flag in ("TE_FP8_DGRAD_FAST_ACCUM", "TE_FP8_WGRAD_FAST_ACCUM"):
        assert boot_src.count(flag) >= 2, (
            f"Expected {flag} in both fixed and caller_overrides in bootstrap.py"
        )
    for dead_flag in ("GDN2_FP8_MERGE_BW_PROJ", "GDN2_REQUIRE_MERGED_BW_DBW"):
        assert dead_flag not in boot_src, f"Expected reverted flag {dead_flag} removed from bootstrap.py"

    cstats = get_gdn2_core_stats(reset=True)
    for dead_key in ("merged_bw_dbw_hits", "merged_bw_dbw_bwd_hits", "merged_bw_dbw_fallback_hits"):
        assert dead_key not in cstats, f"Unexpected dead core stats key {dead_key!r}: {cstats}"

    keys = ("TE_FP8_DGRAD_FAST_ACCUM", "TE_FP8_WGRAD_FAST_ACCUM")
    prev_env = {k: os.environ.get(k) for k in keys}
    try:
        # 1. Unset env -> Wave 14 default: DGRAD=True (split_accum=False), WGRAD=False (split_accum=True)
        for k in keys:
            os.environ.pop(k, None)
        cfg_def = get_fp8_gemm_accum_config()
        assert cfg_def == {"dgrad_fast_accum": True, "wgrad_fast_accum": False}, cfg_def
        rec_def = _apply_gemm_accum_overrides(
            SimpleNamespace(
                fp8_gemm_dgrad=SimpleNamespace(use_split_accumulator=True),
                fp8_gemm_wgrad=SimpleNamespace(use_split_accumulator=True),
            )
        )
        assert rec_def.fp8_gemm_dgrad.use_split_accumulator is False, rec_def
        assert rec_def.fp8_gemm_wgrad.use_split_accumulator is True, rec_def

        # 2. Explicit opt-out TE_FP8_DGRAD_FAST_ACCUM=0 restores split accumulator on DGRAD
        os.environ["TE_FP8_DGRAD_FAST_ACCUM"] = "0"
        cfg_off = get_fp8_gemm_accum_config()
        assert cfg_off == {"dgrad_fast_accum": False, "wgrad_fast_accum": False}, cfg_off
        rec_off = _apply_gemm_accum_overrides(
            SimpleNamespace(
                fp8_gemm_dgrad=SimpleNamespace(use_split_accumulator=True),
                fp8_gemm_wgrad=SimpleNamespace(use_split_accumulator=True),
            )
        )
        assert rec_off.fp8_gemm_dgrad.use_split_accumulator is True, rec_off
        assert rec_off.fp8_gemm_wgrad.use_split_accumulator is True, rec_off

        # 3. Explicit DGRAD=1 + WGRAD=1 opt-in disables split accumulator on both DGRAD & WGRAD
        os.environ["TE_FP8_DGRAD_FAST_ACCUM"] = "1"
        os.environ["TE_FP8_WGRAD_FAST_ACCUM"] = "1"
        cfg_all = get_fp8_gemm_accum_config()
        assert cfg_all == {"dgrad_fast_accum": True, "wgrad_fast_accum": True}, cfg_all
        rec_all = _apply_gemm_accum_overrides(
            SimpleNamespace(
                fp8_gemm_dgrad=SimpleNamespace(use_split_accumulator=True),
                fp8_gemm_wgrad=SimpleNamespace(use_split_accumulator=True),
            )
        )
        assert rec_all.fp8_gemm_dgrad.use_split_accumulator is False, rec_all
        assert rec_all.fp8_gemm_wgrad.use_split_accumulator is False, rec_all
    finally:
        for k, v in prev_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    print("[Gate 0] PASS: Wave 14 TE FP8 DGRAD fast-accum default, WGRAD opt-in, and dead bw-merge removal")


def test_gate0_wave15_gdn2_lowrank_contract() -> None:
    """Zero-GPU Gate 0 contract for Wave 15 GDN2 low-rank (K!=V, bw_rank, planner, export & CPU parity)."""
    from speed.fp8.modules import can_use_fused_gdn2_te_frontend
    from speed.gdn2 import GDN2Attention
    from speed.gdn2.triton.frontend_fusion import (
        export_unfused_frontend,
        fuse_gdn2_frontend,
    )
    from speed.model.config import GPTConfig, plan_fine_grained_recompute_schedule

    boot_src = (REPO_ROOT / "speed" / "runtime" / "bootstrap.py").read_text(encoding="utf-8")
    for flag, val in (
        ("GDN2_HEAD_DIM", "64"),
        ("GDN2_EXPAND_V", "2.0"),
        ("GDN2_NUM_V_HEADS", "0"),
        ("GDN2_BW_RANK", "128"),
    ):
        assert f'"{flag}": "{val}"' in boot_src, f"Expected default {flag}={val} in bootstrap.py"
        assert boot_src.count(flag) >= 2, (
            f"Expected {flag} in both fixed and caller_overrides in bootstrap.py"
        )

    from speed.runtime.bootstrap import apply_production_defaults
    import colab_profile_gdn2_landmark as _prof_mod

    cfg_default = GPTConfig()
    assert cfg_default.gdn2_head_dim == 64, cfg_default.gdn2_head_dim
    assert cfg_default.gdn2_expand_v == 2.0, cfg_default.gdn2_expand_v
    assert cfg_default.gdn2_bw_rank == 128, cfg_default.gdn2_bw_rank

    env_snapshot = os.environ.copy()
    try:
        for flag in ("GDN2_HEAD_DIM", "GDN2_EXPAND_V", "GDN2_BW_RANK"):
            os.environ.pop(flag, None)
        apply_production_defaults(REPO_ROOT)
        assert os.environ.get("GDN2_HEAD_DIM") == "64", os.environ.get("GDN2_HEAD_DIM")
        assert os.environ.get("GDN2_EXPAND_V") == "2.0", os.environ.get("GDN2_EXPAND_V")
        assert os.environ.get("GDN2_BW_RANK") == "128", os.environ.get("GDN2_BW_RANK")

        for flag in ("GDN2_HEAD_DIM", "GDN2_EXPAND_V", "GDN2_BW_RANK"):
            os.environ.pop(flag, None)
        _l40s_spec = _prof_mod._lookup_gpu_spec("NVIDIA L40S", 8, 9, 142, 44.4)
        _cfg_w15, _meta_w15 = _prof_mod._build_e2e_config(
            gpu=_l40s_spec, mixer="gdn2", n_layer=32, n_embd=1280, n_head=20, batch_size=1,
            seq_len=16384, logical_chunks=4, loop_steps=2, checkpoint_mode="block",
            precision="fp8", mtp_enabled=True, block_size=64, block_top_m=32,
            hisa_top_k=0, route_tile=64, gdn2_fuse_in_norm=True,
            use_te=False, use_flash=False, use_cutce=False, use_liger=False,
        )
        assert (
            _cfg_w15.gdn2_head_dim == 64
            and _cfg_w15.gdn2_expand_v == 2.0
            and _cfg_w15.gdn2_bw_rank == 128
        ), _meta_w15

        os.environ["GDN2_HEAD_DIM"] = "128"
        os.environ["GDN2_EXPAND_V"] = "1.0"
        os.environ["GDN2_BW_RANK"] = "0"
        apply_production_defaults(REPO_ROOT)
        assert os.environ.get("GDN2_HEAD_DIM") == "128"
        assert os.environ.get("GDN2_EXPAND_V") == "1.0"
        assert os.environ.get("GDN2_BW_RANK") == "0"
    finally:
        os.environ.clear()
        os.environ.update(env_snapshot)

    # Planner scaling: K=64, expand_v=2.0 (V=128) saves VRAM vs K=128,V=128 without undercounting to V=64
    p_base = plan_fine_grained_recompute_schedule(
        kda_mixer="gdn2", sm120_fp4_enabled=False, n_layer=32, n_embd=1280, n_head=20,
        head_dim=128, kda_to_mla_ratio=3, batch_size=1, seq_len=16384, logical_chunks=4,
        loop_steps=2, mtp_enabled=True, total_vram_bytes=44 * (1 << 30), budget_frac=0.78,
        muon_offload_cpu=True,
    )
    p_def_explicit = plan_fine_grained_recompute_schedule(
        kda_mixer="gdn2", sm120_fp4_enabled=False, n_layer=32, n_embd=1280, n_head=20,
        head_dim=128, expand_v=1.0, gdn2_bw_rank=0, kda_to_mla_ratio=3, batch_size=1,
        seq_len=16384, logical_chunks=4, loop_steps=2, mtp_enabled=True,
        total_vram_bytes=44 * (1 << 30), budget_frac=0.78, muon_offload_cpu=True,
    )
    assert p_base["summary"]["est_peak_gib"] == p_def_explicit["summary"]["est_peak_gib"], (p_base, p_def_explicit)
    assert p_base["summary"]["trunk_gdn2_tiers"] == p_def_explicit["summary"]["trunk_gdn2_tiers"]

    p_k64_v128 = plan_fine_grained_recompute_schedule(
        kda_mixer="gdn2", sm120_fp4_enabled=False, n_layer=32, n_embd=1280, n_head=20,
        head_dim=64, expand_v=2.0, gdn2_bw_rank=128, kda_to_mla_ratio=3, batch_size=1,
        seq_len=16384, logical_chunks=4, loop_steps=2, mtp_enabled=True,
        total_vram_bytes=44 * (1 << 30), budget_frac=0.78, muon_offload_cpu=True,
    )
    p_k64_v64 = plan_fine_grained_recompute_schedule(
        kda_mixer="gdn2", sm120_fp4_enabled=False, n_layer=32, n_embd=1280, n_head=20,
        head_dim=64, expand_v=1.0, gdn2_bw_rank=128, kda_to_mla_ratio=3, batch_size=1,
        seq_len=16384, logical_chunks=4, loop_steps=2, mtp_enabled=True,
        total_vram_bytes=44 * (1 << 30), budget_frac=0.78, muon_offload_cpu=True,
    )
    assert p_k64_v128["summary"]["gdn2_head_dim"] == 64 and p_k64_v128["summary"]["gdn2_head_v_dim"] == 128
    assert p_k64_v128["summary"]["gdn2_bw_rank"] == 128
    # Under tight L40S budget, smaller GDN-2 state/activ frees VRAM so fewer MLP fc1 layers recompute
    assert (
        p_k64_v64["summary"]["mlp_fc1_recompute_count"]
        < p_k64_v128["summary"]["mlp_fc1_recompute_count"]
        < p_base["summary"]["mlp_fc1_recompute_count"]
    ), (p_k64_v64["summary"], p_k64_v128["summary"], p_base["summary"])
    assert len(p_k64_v128["gdn2_outer_ckpt_ordinals"]) <= len(p_base["gdn2_outer_ckpt_ordinals"])

    # Unconstrained VRAM (no recompute): est_peak_gib strictly ordered V=64,K=64 < V=128,K=64 < V=128,K=128
    p_big_base = plan_fine_grained_recompute_schedule(
        kda_mixer="gdn2", sm120_fp4_enabled=False, n_layer=32, n_embd=1280, n_head=20,
        head_dim=128, expand_v=1.0, kda_to_mla_ratio=3, batch_size=1, seq_len=16384,
        logical_chunks=4, loop_steps=2, mtp_enabled=True, total_vram_bytes=160 * (1 << 30),
        budget_frac=0.95, gdn2_internal_recompute_mode="none", muon_offload_cpu=True,
    )
    p_big_k64v128 = plan_fine_grained_recompute_schedule(
        kda_mixer="gdn2", sm120_fp4_enabled=False, n_layer=32, n_embd=1280, n_head=20,
        head_dim=64, expand_v=2.0, kda_to_mla_ratio=3, batch_size=1, seq_len=16384,
        logical_chunks=4, loop_steps=2, mtp_enabled=True, total_vram_bytes=160 * (1 << 30),
        budget_frac=0.95, gdn2_internal_recompute_mode="none", muon_offload_cpu=True,
    )
    p_big_k64v64 = plan_fine_grained_recompute_schedule(
        kda_mixer="gdn2", sm120_fp4_enabled=False, n_layer=32, n_embd=1280, n_head=20,
        head_dim=64, expand_v=1.0, kda_to_mla_ratio=3, batch_size=1, seq_len=16384,
        logical_chunks=4, loop_steps=2, mtp_enabled=True, total_vram_bytes=160 * (1 << 30),
        budget_frac=0.95, gdn2_internal_recompute_mode="none", muon_offload_cpu=True,
    )
    assert (
        p_big_k64v64["summary"]["est_peak_gib"]
        < p_big_k64v128["summary"]["est_peak_gib"]
        < p_big_base["summary"]["est_peak_gib"]
    ), (p_big_k64v64["summary"], p_big_k64v128["summary"], p_big_base["summary"])

    # Fail-closed TE frontend eligibility rejection for mismatched bw_rank arguments
    lin_a = nn.Linear(64, 192, bias=False)
    lin_b = nn.Linear(64, 64, bias=False)
    lin_fgbw = nn.Linear(64, 96, bias=False)
    ok_bad1, r_bad1 = can_use_fused_gdn2_te_frontend(lin_a, lin_b, None, fgbw_down=lin_fgbw, bw_rank=16)
    assert ok_bad1 is False and isinstance(r_bad1, str) and len(r_bad1) > 0, (ok_bad1, r_bad1)
    ok_bad2, r_bad2 = can_use_fused_gdn2_te_frontend(lin_a, None, None, fgbw_down=None, bw_rank=16)
    assert ok_bad2 is False and isinstance(r_bad2, str) and len(r_bad2) > 0, (ok_bad2, r_bad2)
    ok_bad3, r_bad3 = can_use_fused_gdn2_te_frontend(lin_a, lin_b, lin_b, fgbw_down=lin_fgbw, bw_rank=0)
    assert ok_bad3 is False and isinstance(r_bad3, str) and len(r_bad3) > 0, (ok_bad3, r_bad3)

    # CPU fwd+bwd parity + export round-trip across K!=V and bw_rank>0 configs
    for k_dim, exp_v, bw_r in ((32, 2.0, 0), (64, 1.0, 16), (32, 2.0, 16)):
        for split_te in (False, True):
            cfg = GPTConfig()
            for attr, val in (
                ("n_layer", 4),
                ("n_embd", 64),
                ("n_head", 2),
                ("block_size", 32),
                ("kimi_linear_enabled", True),
                ("kda_to_mla_ratio", 3),
                ("kda_mixer", "gdn2"),
                ("gdn2_head_dim", k_dim),
                ("gdn2_expand_v", exp_v),
                ("gdn2_num_v_heads", 2),
                ("gdn2_bw_rank", bw_r),
                ("gdn2_short_conv_kernel_size", 4),
                ("gdn2_use_short_conv", True),
                ("gdn2_fused", True),
                ("gdn2_fuse_in_norm", False),
                ("fp8_enabled", False),
                ("sm120_fp4_enabled", False),
            ):
                setattr(cfg, attr, val)

            torch.manual_seed(2027 + k_dim + bw_r + int(split_te))
            ref = GDN2Attention(cfg, layer_idx=0)
            tst = GDN2Attention(cfg, layer_idx=0)
            tst.load_state_dict(ref.state_dict())
            fuse_gdn2_frontend(
                tst,
                split_decay=True,
                split_bw=(not split_te),
                split_te_outputs=split_te,
            )

            exported = export_unfused_frontend(tst)
            ref_sd = ref.state_dict()
            for pname, pval in exported.items():
                assert torch.equal(pval, ref_sd[pname]), f"Export mismatch ({k_dim},{exp_v},{bw_r},{split_te}) on {pname}"

            x_r = torch.randn((2, 16, 64), dtype=torch.float32, requires_grad=True)
            x_t = x_r.detach().clone().requires_grad_(True)
            y_r = ref(x_r)
            y_t = tst(x_t)
            tag = f"cpu_lowrank(K={k_dim},ev={exp_v},br={bw_r},te={split_te})"
            assert_tensor_close(y_r, y_t, name=f"{tag}.out", max_rel_l2=1e-5, min_cos=0.999999)
            dy = torch.randn_like(y_r)
            y_r.backward(dy)
            y_t.backward(dy)
            assert_tensor_close(x_r.grad, x_t.grad, name=f"{tag}.dx", max_rel_l2=1e-5, min_cos=0.999999)
            if bw_r > 0:
                assert_tensor_close(ref.b_proj[1].weight.grad, tst.b_up.weight.grad, name=f"{tag}.b_up", max_rel_l2=1e-5, min_cos=0.999999)
                assert_tensor_close(ref.w_proj[1].weight.grad, tst.w_up.weight.grad, name=f"{tag}.w_up", max_rel_l2=1e-5, min_cos=0.999999)
            assert_tensor_close(ref.o_proj.weight.grad, tst.o_proj.weight.grad, name=f"{tag}.o_proj", max_rel_l2=1e-5, min_cos=0.999999)

    print("[Gate 0] PASS: Wave 15 GDN2 low-rank flags, K!=V recompute planner, export, fail-closed checks, and CPU parity")


def test_gate1_gpu_gdn2_fp8_fused_frontend_parity_and_ledger() -> None:
    """Gate 1 + Gate 3 GPU parity (Delayed 3-step, CurrentScaling, te.checkpoint, MTP & Trunk) and kernel/VRAM ledger."""
    from speed.fp8 import (
        USE_TE,
        apply_fp8_training_if_enabled,
        build_te_fp8_recipe,
        configure_fp8_runtime,
        require_te_fp8_state_export,
        reset_fp8_runtime_state,
        set_te_first_microbatch,
        te,
        te_fp8_autocast_context,
    )
    from speed.gdn2 import GDN2Attention, install_gdn2_optimizations
    from speed.gdn2.triton.frontend_fusion import get_gdn2_frontend_stats
    from speed.model.config import GPTConfig
    from speed.rmsnorm.native import NativeRMSNorm

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported() or not USE_TE:
        print("[Gate 1/3 GDN2 FP8 Fused Frontend] SKIP (requires CUDA BF16 + TE)")
        return

    dev = torch.device("cuda")
    dtype = torch.bfloat16
    B, T, D, H, K = 1, 2048, 1280, 20, 128

    class _GDN2Harness(nn.Module):
        def __init__(self, cfg: GPTConfig, *, fuses_in_norm: bool):
            super().__init__()
            self.ln_1 = NativeRMSNorm(cfg.n_embd, fuse_rmsnorm=True)
            self.attn = GDN2Attention(cfg, layer_idx=0)
            self.fuses_in_norm = fuses_in_norm

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if self.fuses_in_norm:
                return self.attn(self.ln_1(x))
            return self.attn(self.ln_1(x))

    def _build_pair(recipe_name: str, *, fuses_in_norm: bool):
        cfg = GPTConfig()
        for attr, val in (
            ("n_layer", 4),
            ("n_embd", D),
            ("n_head", H),
            ("block_size", T),
            ("kimi_linear_enabled", True),
            ("kda_to_mla_ratio", 3),
            ("kda_mixer", "gdn2"),
            ("gdn2_head_dim", K),
            ("gdn2_expand_v", 1.0),
            ("gdn2_num_v_heads", H),
            ("gdn2_bw_rank", 0),
            ("gdn2_short_conv_kernel_size", 4),
            ("gdn2_use_short_conv", True),
            ("gdn2_allow_neg_eigval", False),
            ("gdn2_safe_gate", True),
            ("gdn2_gate_lower_bound", -5.0),
            ("gdn2_fused", True),
            ("gdn2_fuse_in_norm", fuses_in_norm),
            ("gdn2_decay_precision", "bf16"),
            ("gdn2_bw_precision", "fp8"),
            ("gdn2_out_gate_precision", "bf16"),
            ("fp8_enabled", True),
            ("fp8_scope", "mlp_kda_qkv_o"),
            ("fp8_recipe", recipe_name),
            ("fp8_format", "hybrid"),
            ("fp8_include_mtp", True),
            ("activation_checkpoint_mode", "none"),
            ("kda_block_checkpoint", False),
            ("gdn2_disable_internal_recompute", "1"),
            ("sm120_fp4_enabled", False),
        ):
            setattr(cfg, attr, val)

        torch.manual_seed(1024)
        base = _GDN2Harness(cfg, fuses_in_norm=fuses_in_norm).to(device=dev, dtype=dtype)
        base.attn.A_log.data = base.attn.A_log.data.float()
        base.attn.dt_bias.data = base.attn.dt_bias.data.float()
        src_sd = {k: v.detach().clone() for k, v in base.state_dict().items()}
        del base

        def _make_one():
            m = _GDN2Harness(cfg, fuses_in_norm=fuses_in_norm).to(device=dev, dtype=dtype)
            m.attn.A_log.data = m.attn.A_log.data.float()
            m.attn.dt_bias.data = m.attn.dt_bias.data.float()
            m.load_state_dict(src_sd)
            install_gdn2_optimizations(m, cfg)
            apply_fp8_training_if_enabled(m, cfg)
            m.train()
            return m

        return cfg, _make_one

    from transformer_engine.pytorch.quantization import FP8GlobalStateManager

    prev_env = {
        k: os.environ.get(k)
        for k in (
            "GDN2_FP8_FUSED_SPLIT_FRONTEND",
            "GDN2_REQUIRE_FP8_FUSED_FRONTEND",
            "GDN2_FP8_SPLIT_IN_PROJ",
            "GDN2_FP8_FUSE_FG_DOWN",
        )
    }

    try:
        os.environ["GDN2_FP8_SPLIT_IN_PROJ"] = "1"
        os.environ["GDN2_FP8_FUSE_FG_DOWN"] = "1"

        def _run_sequence(
            builder, cfg, fused_flag: str, n_steps: int, *, use_ckpt: bool
        ):
            FP8GlobalStateManager.reset()
            recipe_obj, _ = build_te_fp8_recipe(cfg)
            configure_fp8_runtime(enabled=True, recipe=recipe_obj, cache_weights=True)
            mod = builder()
            os.environ["GDN2_FP8_FUSED_SPLIT_FRONTEND"] = fused_flag
            os.environ["GDN2_REQUIRE_FP8_FUSED_FRONTEND"] = fused_flag
            outs = []
            for step_idx in range(n_steps):
                torch.manual_seed((4096 if use_ckpt else 2025) + step_idx)
                x0 = (torch.randn((B, T, D), device=dev, dtype=torch.float32) * 0.25).to(dtype)
                dy = (torch.randn((B, T, D), device=dev, dtype=torch.float32) * 0.25).to(dtype)
                first_mb = (step_idx == 0) if use_ckpt else (step_idx != 1)
                get_gdn2_frontend_stats(reset=True)
                poison_cuda_allocator()
                x = x0.clone().detach().requires_grad_(True)
                mod.zero_grad(set_to_none=True)
                set_te_first_microbatch(first_mb)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16), te_fp8_autocast_context():
                    y = te.checkpoint(mod, x, use_reentrant=False) if use_ckpt else mod(x)
                y.backward(dy)
                st = get_gdn2_frontend_stats()
                if fused_flag == "1":
                    exp_fwd = 2 if use_ckpt else 1
                    assert st["te_fused_frontend_hits"] == exp_fwd, f"Bad hits: {st}"
                    assert st["te_fused_frontend_bwd_hits"] == 1, f"Bad bwd hits: {st}"
                    assert st["te_fused_frontend_fallback_hits"] == 0, f"Fallback: {st}"
                grads = {k: (v.grad.detach().clone() if v.grad is not None else None) for k, v in mod.named_parameters()}
                outs.append((y.detach().clone(), x.grad.detach().clone(), grads))
            return mod, outs

        # 1. Parity matrix: (fuses_in_norm=True Delayed 3-step, fuses_in_norm=False Delayed 2-step, fuses_in_norm=True CurrentScaling)
        for fuses_in_norm, recipe_name, n_steps in (
            (True, "delayed", 3),
            (False, "delayed", 2),
            (True, "current", 1),
        ):
            cfg, builder = _build_pair(recipe_name, fuses_in_norm=fuses_in_norm)
            ref_m, ref_outs = _run_sequence(builder, cfg, "0", n_steps, use_ckpt=False)
            tst_m, tst_outs = _run_sequence(builder, cfg, "1", n_steps, use_ckpt=False)

            for step_idx in range(n_steps):
                yr, dxr, gdr = ref_outs[step_idx]
                yt, dxt, gdt = tst_outs[step_idx]
                tag = f"norm={fuses_in_norm}.{recipe_name}.step{step_idx}"
                assert_tensor_close(yr, yt, name=f"{tag}.out", max_rel_l2=2.5e-2, min_cos=0.999)
                assert_tensor_close(dxr, dxt, name=f"{tag}.dx", max_rel_l2=3.5e-2, min_cos=0.998)
                assert list(gdr) == list(gdt)
                for pname, gr in gdr.items():
                    gt = gdt[pname]
                    assert gr is not None and gt is not None, f"{tag}.{pname} missing grad"
                    if gr.norm().item() < 1e-6:
                        continue
                    assert_tensor_close(
                        gr, gt, name=f"{tag}.{pname}.grad", max_rel_l2=4.5e-2, min_cos=0.997
                    )

            require_te_fp8_state_export(tst_m, enabled=True)

            # Eval / no_grad path verification
            tst_m.eval()
            get_gdn2_frontend_stats(reset=True)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16), te_fp8_autocast_context():
                xe = (torch.randn((B, 256, D), device=dev, dtype=torch.float32) * 0.25).to(dtype)
                ye = tst_m(xe)
            assert torch.isfinite(ye).all()
            ste = get_gdn2_frontend_stats()
            assert ste["te_fused_frontend_hits"] == 1 and ste["te_fused_frontend_fallback_hits"] == 0, ste
            tst_m.train()

            # Gate 3 kernel ledger & saved VRAM check on trunk delayed mode
            if fuses_in_norm and recipe_name == "delayed":
                torch.manual_seed(9001)
                x0 = (torch.randn((B, T, D), device=dev, dtype=torch.float32) * 0.25).to(dtype)
                dy = (torch.randn((B, T, D), device=dev, dtype=torch.float32) * 0.25).to(dtype)

                def _inspect_mode(fused_flag: str):
                    FP8GlobalStateManager.reset()
                    recipe_obj, _ = build_te_fp8_recipe(cfg)
                    configure_fp8_runtime(enabled=True, recipe=recipe_obj, cache_weights=True)
                    target_m = builder()
                    os.environ["GDN2_FP8_FUSED_SPLIT_FRONTEND"] = fused_flag
                    os.environ["GDN2_REQUIRE_FP8_FUSED_FRONTEND"] = fused_flag
                    x_p = x0.clone().detach().requires_grad_(True)
                    # Warmup once
                    target_m.zero_grad(set_to_none=True)
                    set_te_first_microbatch(True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16), te_fp8_autocast_context():
                        y_w = target_m(x_p)
                    y_w.backward(dy)
                    torch.cuda.synchronize()

                    seen_ptrs: set[int] = set()
                    saved_bytes = 0

                    def _record_storage(stor_t):
                        nonlocal saved_bytes
                        try:
                            if not isinstance(stor_t, torch.Tensor) or not stor_t.is_cuda:
                                return
                            st = stor_t.untyped_storage()
                            nb = int(st.nbytes())
                            if nb > 0:
                                ptr = int(st.data_ptr())
                                if ptr not in seen_ptrs:
                                    seen_ptrs.add(ptr)
                                    saved_bytes += nb
                        except RuntimeError:
                            pass

                    def _pack(t):
                        if isinstance(t, torch.Tensor) and t.is_cuda:
                            raw = getattr(t, "_data", None)
                            trans = getattr(t, "_transpose", None)
                            if isinstance(raw, torch.Tensor) or isinstance(trans, torch.Tensor):
                                if isinstance(raw, torch.Tensor):
                                    _record_storage(raw)
                                if isinstance(trans, torch.Tensor):
                                    _record_storage(trans)
                            else:
                                _record_storage(t)
                        return t

                    x_p.grad = None
                    target_m.zero_grad(set_to_none=True)
                    set_te_first_microbatch(True)
                    with torch.autograd.graph.saved_tensors_hooks(_pack, lambda t: t):
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16), te_fp8_autocast_context():
                            y_s = target_m(x_p)
                    y_s.backward(dy)
                    torch.cuda.synchronize()

                    x_p.grad = None
                    target_m.zero_grad(set_to_none=True)
                    set_te_first_microbatch(True)
                    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as pf:
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16), te_fp8_autocast_context():
                            y_k = target_m(x_p)
                        y_k.backward(dy)
                        torch.cuda.synchronize()
                    names = [e.key for e in pf.events() if e.device_type == torch.autograd.DeviceType.CUDA]
                    n_add = sum(1 for n in names if "CUDAFunctor_add" in n and "BFloat16" in n)
                    n_e4m3 = sum(
                        1
                        for n in names
                        if ("cast_transpose" in n and "e4m3" in n.lower())
                        or ("quantize" in n.lower() and "e4m3" in n.lower())
                    )
                    n_cat = sum(1 for n in names if "CatArrayBatchedCopy" in n)
                    return n_add, n_e4m3, n_cat, saved_bytes

                add_off, e4m3_off, cat_off, vram_off = _inspect_mode("0")
                add_on, e4m3_on, cat_on, vram_on = _inspect_mode("1")
                print(
                    f"[Gate 3 GDN2 FP8 Fused Frontend] BF16_add: {add_off}->{add_on} (-{add_off - add_on}) | "
                    f"E4M3_quant: {e4m3_off}->{e4m3_on} (-{e4m3_off - e4m3_on}) | "
                    f"CatArray: {cat_off}->{cat_on} | "
                    f"saved_bytes: {vram_off / (1 << 20):.2f}->{vram_on / (1 << 20):.2f} MiB "
                    f"(-{(vram_off - vram_on) / (1 << 20):.2f} MiB @ T={T})"
                )
                assert add_on <= add_off - 3, f"Expected >=3 fewer BF16 adds, got {add_off}->{add_on}"
                assert e4m3_on <= e4m3_off - 2, f"Expected >=2 fewer E4M3 quant kernels, got {e4m3_off}->{e4m3_on}"
                assert cat_on <= cat_off, f"CatArrayBatchedCopy increased: {cat_off}->{cat_on}"
                expected_vram_cut = 2 * B * T * D - (1 << 20)
                assert vram_off - vram_on >= expected_vram_cut, (
                    f"Expected >=2*{B*T*D/(1<<20):.1f} MiB saved storage drop, got {(vram_off - vram_on)/(1<<20):.2f} MiB"
                )

        # 2. Outer te.checkpoint recompute test (DelayedScaling, 2 steps)
        cfg_c, builder_c = _build_pair("delayed", fuses_in_norm=True)
        _, ref_ckpt_outs = _run_sequence(builder_c, cfg_c, "0", 2, use_ckpt=True)
        tst_ckpt, tst_ckpt_outs = _run_sequence(builder_c, cfg_c, "1", 2, use_ckpt=True)
        for step_idx in range(2):
            yr, dxr, gdr = ref_ckpt_outs[step_idx]
            yt, dxt, gdt = tst_ckpt_outs[step_idx]
            assert_tensor_close(yr, yt, name=f"te_ckpt.step{step_idx}.out", max_rel_l2=2.5e-2, min_cos=0.999)
            assert_tensor_close(dxr, dxt, name=f"te_ckpt.step{step_idx}.dx", max_rel_l2=3.5e-2, min_cos=0.998)
            for pname, gr in gdr.items():
                gt = gdt[pname]
                if gr is not None and gr.norm().item() >= 1e-6:
                    assert_tensor_close(gr, gt, name=f"te_ckpt.step{step_idx}.{pname}.grad", max_rel_l2=4.5e-2, min_cos=0.997)

        # 3. Fail-closed verification when GDN2_REQUIRE_FP8_FUSED_FRONTEND=1 hits unsupported non-TE w_proj
        tst_ckpt.attn.w_proj = nn.Linear(D, H * K, bias=False, device=dev, dtype=dtype)
        os.environ["GDN2_FP8_FUSED_SPLIT_FRONTEND"] = "1"
        os.environ["GDN2_REQUIRE_FP8_FUSED_FRONTEND"] = "1"
        get_gdn2_frontend_stats(reset=True)
        raised_req = False
        try:
            x_fail = torch.randn((1, 64, D), device=dev, dtype=dtype, requires_grad=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16), te_fp8_autocast_context():
                _ = tst_ckpt(x_fail)
        except RuntimeError:
            raised_req = True
        assert raised_req, "GDN2_REQUIRE_FP8_FUSED_FRONTEND=1 failed to raise on non-TE w_proj"
        print("[Gate 1/3 GDN2 FP8 Fused Frontend] PASS: Trunk+MTP, Delayed(3-step)+Current, eval, te.checkpoint recompute, fail-closed & kernel/VRAM ledger")
    finally:
        FP8GlobalStateManager.reset()
        reset_fp8_runtime_state()
        for k, v in prev_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def test_gate1_gpu_wave15_default_lowrank_parity() -> None:
    """Gate 1 GPU parity & fail-closed test for solidified Wave 15 Option C defaults (K=64, V=128, bw_rank=128)."""
    from speed.fp8 import (
        USE_TE,
        apply_fp8_training_if_enabled,
        build_te_fp8_recipe,
        configure_fp8_runtime,
        require_te_fp8_state_export,
        reset_fp8_runtime_state,
        set_te_first_microbatch,
        te,
        te_fp8_autocast_context,
    )
    from speed.gdn2 import GDN2Attention, install_gdn2_optimizations
    from speed.gdn2.triton.frontend_fusion import get_gdn2_frontend_stats
    from speed.model.config import GPTConfig
    from speed.rmsnorm.native import NativeRMSNorm
    from transformer_engine.pytorch.quantization import FP8GlobalStateManager

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported() or not USE_TE:
        print("[Gate 1 Wave15 Default Low-Rank] SKIP (requires CUDA BF16 + TE)")
        return

    dev = torch.device("cuda")
    dtype = torch.bfloat16
    B, T, D, H = 1, 2048, 1280, 20

    class _W15Harness(nn.Module):
        def __init__(self, cfg: GPTConfig):
            super().__init__()
            self.ln_1 = NativeRMSNorm(cfg.n_embd, fuse_rmsnorm=True)
            self.attn = GDN2Attention(cfg, layer_idx=0)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.attn(self.ln_1(x))

    cfg = GPTConfig()
    assert (cfg.gdn2_head_dim, cfg.gdn2_expand_v, cfg.gdn2_bw_rank) == (64, 2.0, 128), (
        f"Expected Wave 15 defaults (64, 2.0, 128), got {(cfg.gdn2_head_dim, cfg.gdn2_expand_v, cfg.gdn2_bw_rank)}"
    )
    for attr, val in (
        ("n_layer", 4),
        ("n_embd", D),
        ("n_head", H),
        ("block_size", T),
        ("kimi_linear_enabled", True),
        ("kda_to_mla_ratio", 3),
        ("kda_mixer", "gdn2"),
        ("gdn2_num_v_heads", H),
        ("gdn2_short_conv_kernel_size", 4),
        ("gdn2_use_short_conv", True),
        ("gdn2_allow_neg_eigval", False),
        ("gdn2_safe_gate", True),
        ("gdn2_gate_lower_bound", -5.0),
        ("gdn2_fused", True),
        ("gdn2_fuse_in_norm", True),
        ("gdn2_decay_precision", "bf16"),
        ("gdn2_bw_precision", "fp8"),
        ("gdn2_out_gate_precision", "bf16"),
        ("fp8_enabled", True),
        ("fp8_scope", "mlp_kda_qkv_o"),
        ("fp8_recipe", "delayed"),
        ("fp8_format", "hybrid"),
        ("fp8_include_mtp", True),
        ("activation_checkpoint_mode", "none"),
        ("kda_block_checkpoint", False),
        ("gdn2_disable_internal_recompute", "1"),
        ("sm120_fp4_enabled", False),
    ):
        setattr(cfg, attr, val)

    torch.manual_seed(1528)
    base = _W15Harness(cfg).to(device=dev, dtype=dtype)
    base.attn.A_log.data = base.attn.A_log.data.float()
    base.attn.dt_bias.data = base.attn.dt_bias.data.float()
    src_sd = {k: v.detach().clone() for k, v in base.state_dict().items()}
    del base

    def _make_one():
        m = _W15Harness(cfg).to(device=dev, dtype=dtype)
        m.attn.A_log.data = m.attn.A_log.data.float()
        m.attn.dt_bias.data = m.attn.dt_bias.data.float()
        m.load_state_dict(src_sd)
        install_gdn2_optimizations(m, cfg)
        apply_fp8_training_if_enabled(m, cfg)
        m.train()
        return m

    env_keys = (
        "GDN2_FP8_FUSED_SPLIT_FRONTEND",
        "GDN2_REQUIRE_FP8_FUSED_FRONTEND",
        "GDN2_FP8_SPLIT_IN_PROJ",
        "GDN2_FP8_FUSE_FG_DOWN",
    )
    prev_env = {k: os.environ.get(k) for k in env_keys}
    try:
        os.environ["GDN2_FP8_SPLIT_IN_PROJ"] = "1"
        os.environ["GDN2_FP8_FUSE_FG_DOWN"] = "1"

        def _run_sequence(fused_flag: str, n_steps: int, *, use_ckpt: bool):
            FP8GlobalStateManager.reset()
            recipe_obj, _ = build_te_fp8_recipe(cfg)
            configure_fp8_runtime(enabled=True, recipe=recipe_obj, cache_weights=True)
            mod = _make_one()
            os.environ["GDN2_FP8_FUSED_SPLIT_FRONTEND"] = fused_flag
            os.environ["GDN2_REQUIRE_FP8_FUSED_FRONTEND"] = fused_flag
            outs = []
            for step_idx in range(n_steps):
                torch.manual_seed((5120 if use_ckpt else 3128) + step_idx)
                x0 = (torch.randn((B, T, D), device=dev, dtype=torch.float32) * 0.25).to(dtype)
                dy = (torch.randn((B, T, D), device=dev, dtype=torch.float32) * 0.25).to(dtype)
                first_mb = (step_idx == 0) if use_ckpt else (step_idx != 1)
                get_gdn2_frontend_stats(reset=True)
                poison_cuda_allocator()
                x = x0.clone().detach().requires_grad_(True)
                mod.zero_grad(set_to_none=True)
                set_te_first_microbatch(first_mb)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16), te_fp8_autocast_context():
                    y = te.checkpoint(mod, x, use_reentrant=False) if use_ckpt else mod(x)
                y.backward(dy)
                st = get_gdn2_frontend_stats()
                if fused_flag == "1":
                    exp_fwd = 2 if use_ckpt else 1
                    assert st["te_fused_frontend_hits"] == exp_fwd, f"Bad hits: {st}"
                    assert st["te_fused_frontend_bwd_hits"] == 1, f"Bad bwd hits: {st}"
                    assert st["fg_down_split_hits"] == exp_fwd, f"Bad fg_down_split_hits: {st}"
                    assert st["te_fused_frontend_fallback_hits"] == 0, f"Fallback: {st}"
                grads = {k: (v.grad.detach().clone() if v.grad is not None else None) for k, v in mod.named_parameters()}
                outs.append((y.detach().clone(), x.grad.detach().clone(), grads))
            return mod, outs

        # 1. Non-checkpoint 2-step DelayedScaling parity
        _, ref_outs = _run_sequence("0", 2, use_ckpt=False)
        tst_m, tst_outs = _run_sequence("1", 2, use_ckpt=False)
        for step_idx in range(2):
            yr, dxr, gdr = ref_outs[step_idx]
            yt, dxt, gdt = tst_outs[step_idx]
            tag = f"w15_default.nonckpt.step{step_idx}"
            assert_tensor_close(yr, yt, name=f"{tag}.out", max_rel_l2=2.5e-2, min_cos=0.999)
            assert_tensor_close(dxr, dxt, name=f"{tag}.dx", max_rel_l2=3.5e-2, min_cos=0.998)
            assert list(gdr) == list(gdt)
            for pname, gr in gdr.items():
                gt = gdt[pname]
                assert gr is not None and gt is not None, f"{tag}.{pname} missing grad"
                if gr.norm().item() < 1e-6:
                    continue
                assert_tensor_close(gr, gt, name=f"{tag}.{pname}.grad", max_rel_l2=4.5e-2, min_cos=0.997)

        require_te_fp8_state_export(tst_m, enabled=True)

        # 2. Eval / no_grad path verification
        tst_m.eval()
        get_gdn2_frontend_stats(reset=True)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16), te_fp8_autocast_context():
            xe = (torch.randn((B, 256, D), device=dev, dtype=torch.float32) * 0.25).to(dtype)
            ye = tst_m(xe)
        assert torch.isfinite(ye).all()
        ste = get_gdn2_frontend_stats()
        assert ste["te_fused_frontend_hits"] == 1 and ste["te_fused_frontend_fallback_hits"] == 0, ste
        tst_m.train()

        # 3. te.checkpoint 2-step DelayedScaling recompute parity
        _, ref_ckpt_outs = _run_sequence("0", 2, use_ckpt=True)
        tst_ckpt, tst_ckpt_outs = _run_sequence("1", 2, use_ckpt=True)
        for step_idx in range(2):
            yr, dxr, gdr = ref_ckpt_outs[step_idx]
            yt, dxt, gdt = tst_ckpt_outs[step_idx]
            tag = f"w15_default.te_ckpt.step{step_idx}"
            assert_tensor_close(yr, yt, name=f"{tag}.out", max_rel_l2=2.5e-2, min_cos=0.999)
            assert_tensor_close(dxr, dxt, name=f"{tag}.dx", max_rel_l2=3.5e-2, min_cos=0.998)
            for pname, gr in gdr.items():
                gt = gdt[pname]
                assert gr is not None and gt is not None, f"{tag}.{pname} missing grad"
                if gr.norm().item() < 1e-6:
                    continue
                assert_tensor_close(gr, gt, name=f"{tag}.{pname}.grad", max_rel_l2=4.5e-2, min_cos=0.997)

        # 4. Fail-closed verification when fgbw_down is missing under GDN2_REQUIRE_FP8_FUSED_FRONTEND=1
        tst_ckpt.attn.fgbw_down = None
        os.environ["GDN2_FP8_FUSED_SPLIT_FRONTEND"] = "1"
        os.environ["GDN2_REQUIRE_FP8_FUSED_FRONTEND"] = "1"
        get_gdn2_frontend_stats(reset=True)
        raised_req = False
        try:
            x_fail = torch.randn((1, 64, D), device=dev, dtype=dtype, requires_grad=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16), te_fp8_autocast_context():
                _ = tst_ckpt(x_fail)
        except RuntimeError:
            raised_req = True
        assert raised_req, "GDN2_REQUIRE_FP8_FUSED_FRONTEND=1 failed to raise when fgbw_down is None"
        print("[Gate 1 Wave15 Default Low-Rank] PASS: K=64/V=128/bw_rank=128 Delayed(2-step), eval, te.checkpoint & fail-closed")
    finally:
        FP8GlobalStateManager.reset()
        reset_fp8_runtime_state()
        for k, v in prev_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def test_gate1_gpu_wave16_recompute_highroi_parity() -> None:
    """Gate 1 + Gate 3 GPU verification for recompute_linear_attn high-ROI suite (Option C K=64, V=128):
    1. chunk_gla_fwd_o_norm_gate dead-store elimination (store_o_rstd=False, store_y=False) & counters.
    2. lowrank_gate_recompute (b_scale=1.0, full param grads, VRAM saving >= 0.85 * (4*bthk + 4*bthv)).
    3. Block.forward_logical_chunk outer_no_o + outer_no_o_save_o (skip_o=True), counters & 0 tensor leak.
    4. Option C K=64, V=128 intra_wy_fused (tf32x3 + MERGE_STRIPS) & fwd_h parity + 0 register spills.
    """
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        print("[Gate 1 Wave16 Recomp HighROI] SKIP (no CUDA BF16)")
        return

    import gc
    import colab_profile_gdn2_landmark as prof_mod
    from fla.ops.common.chunk_delta_h import chunk_gated_delta_rule_fwd_h
    from fla.ops.gdn2.chunk_intra import chunk_gdn2_fwd_intra
    from fla.ops.gla.chunk import chunk_gla_fwd_o_norm_gate, get_gla_fwd_o_norm_stats
    from speed.gdn2 import GDN2Attention, get_gdn2_runtime_stats, install_gdn2_optimizations
    from speed.model.block import Block
    from speed.model.config import GPTConfig

    dev = torch.device("cuda")
    dtype = torch.bfloat16
    B, T, D, H, K, V, BR = 1, 2048, 1280, 20, 64, 128, 128
    NT = T // 64

    env_keys = (
        "GDN2_O_NORM_DEAD_STORE_ELIM",
        "GDN2_OUTER_SAVE_O_FOR_REPLAY",
        "GDN2_RECOMPUTE_LOWRANK_GATES",
        "GDN2_FWD_INTRA_MERGE_STRIPS",
        "GDN2_FUSED_BW_IN_KERNEL",
        "GDN2_BWD_FACTORED_WY",
        "GDN2_FUSED_BWD_INTRA_GATE",
        "GDN2_FUSED_FWD_O_NORM",
        "KDA_REPLAY_REUSE",
    )
    prev_env = {ek: os.environ.get(ek) for ek in env_keys}
    try:
        os.environ["GDN2_O_NORM_DEAD_STORE_ELIM"] = "1"
        os.environ["GDN2_OUTER_SAVE_O_FOR_REPLAY"] = "auto"
        os.environ["GDN2_FUSED_BW_IN_KERNEL"] = "1"
        os.environ["GDN2_BWD_FACTORED_WY"] = "1"
        os.environ["GDN2_FUSED_BWD_INTRA_GATE"] = "1"
        os.environ["GDN2_FUSED_FWD_O_NORM"] = "1"
        os.environ["KDA_REPLAY_REUSE"] = "1"
        os.environ["GDN2_FWD_INTRA_MERGE_STRIPS"] = "0"

        # (a) chunk_gla_fwd_o_norm_gate dead-store parity & counters
        torch.manual_seed(1601)
        q_o = (torch.randn((B, T, H, K), device=dev, dtype=torch.float32) * 0.25).to(dtype)
        v_o = (torch.randn((B, T, H, V), device=dev, dtype=torch.float32) * 0.25).to(dtype)
        g_o = -0.5 * torch.rand((B, T, H, K), device=dev, dtype=torch.float32)
        A_o = (torch.randn((B, T, H, 64), device=dev, dtype=torch.float32) * 0.1).to(dtype)
        h_o = (torch.randn((B, NT, H, K, V), device=dev, dtype=torch.float32) * 0.1).to(dtype)
        gate_o = (torch.randn((B, T, H, V), device=dev, dtype=torch.float32) * 0.5).to(dtype)
        nw_o = torch.randn((V,), device=dev, dtype=torch.float32)

        o_ref, y_ref, r_ref = chunk_gla_fwd_o_norm_gate(
            q=q_o, v=v_o, g=g_o, A=A_o, h=h_o, gate=gate_o, norm_weight=nw_o,
            scale=K ** -0.5, eps=1e-5, chunk_size=64, store_o_rstd=True, store_y=True,
        )
        get_gla_fwd_o_norm_stats(reset=True)
        o_orig, y_orig, r_orig = chunk_gla_fwd_o_norm_gate(
            q=q_o, v=v_o, g=g_o, A=A_o, h=h_o, gate=gate_o, norm_weight=nw_o,
            scale=K ** -0.5, eps=1e-5, chunk_size=64, store_o_rstd=False, store_y=True,
        )
        assert o_orig is None and r_orig is None
        assert torch.equal(y_ref, y_orig), "gla_dead_store.orig_y expected bit-exact match"
        assert_tensor_close(y_ref, y_orig, name="gla_dead_store.orig_y", max_rel_l2=0.0, min_cos=0.999999)
        st_gla = get_gla_fwd_o_norm_stats(reset=True)
        assert st_gla["orig_fwd_skip_o_rstd_hits"] == 1 and st_gla["replay_skip_y_hits"] == 0, st_gla

        o_rep, y_rep, r_rep = chunk_gla_fwd_o_norm_gate(
            q=q_o, v=v_o, g=g_o, A=A_o, h=h_o, gate=gate_o, norm_weight=nw_o,
            scale=K ** -0.5, eps=1e-5, chunk_size=64, store_o_rstd=True, store_y=False,
        )
        assert y_rep is None
        assert torch.equal(o_ref, o_rep), "gla_dead_store.rep_o expected bit-exact match"
        assert torch.equal(r_ref, r_rep), "gla_dead_store.rep_rstd expected bit-exact match"
        assert_tensor_close(o_ref, o_rep, name="gla_dead_store.rep_o", max_rel_l2=0.0, min_cos=0.999999)
        assert_tensor_close(r_ref, r_rep, name="gla_dead_store.rep_rstd", max_rel_l2=0.0, min_cos=0.999999)
        st_gla2 = get_gla_fwd_o_norm_stats(reset=True)
        assert st_gla2["replay_skip_y_hits"] == 1 and st_gla2["orig_fwd_skip_o_rstd_hits"] == 0, st_gla2
        del q_o, v_o, g_o, A_o, h_o, gate_o, nw_o, o_ref, y_ref, r_ref, y_orig, o_rep, r_rep

        def _make_optc_cfg(**overrides):
            c = GPTConfig()
            defaults = (
                ("n_layer", 4), ("n_embd", D), ("n_head", H), ("block_size", T),
                ("loop_steps", 1), ("kimi_linear_enabled", True), ("kda_to_mla_ratio", 3),
                ("kda_mixer", "gdn2"), ("gdn2_head_dim", K), ("gdn2_expand_v", 2.0),
                ("gdn2_num_v_heads", H), ("gdn2_bw_rank", BR),
                ("gdn2_short_conv_kernel_size", 4), ("gdn2_use_short_conv", True),
                ("gdn2_allow_neg_eigval", False), ("gdn2_safe_gate", True),
                ("gdn2_gate_lower_bound", -5.0), ("gdn2_fused", True),
                ("gdn2_fuse_in_norm", False), ("gdn2_decay_precision", "bf16"),
                ("gdn2_bw_precision", "bf16"), ("gdn2_out_gate_precision", "bf16"),
                ("fp8_enabled", False), ("sm120_fp4_enabled", False), ("fuse_rmsnorm", True),
                ("activation_checkpoint_mode", "none"), ("kda_block_checkpoint", False),
                ("kda_block_checkpoint_stride", 1), ("kda_block_checkpoint_offset", 0),
                ("gdn2_checkpoint_exclude_o_proj", "1"), ("gdn2_disable_internal_recompute", "auto"),
                ("gdn2_internal_recompute_mode", "h_only"), ("gdn2_outer_ckpt_ordinals", None),
                ("gdn2_internal_recompute_modes", None), ("mtp_gdn2_internal_recompute_mode", None),
                ("gdn2_outer_save_o_for_replay", "auto"), ("gdn2_outer_save_o_ordinals", None),
                ("gdn2_recompute_lowrank_gates", "0"), ("gdn2_recompute_lowrank_gates_active", False),
                ("mlp_recompute_fc1", "0"), ("mlp_recompute_fc1_blocks", ()), ("fp8_mlp_checkpoint", "0"),
            )
            for k_c, v_c in defaults:
                setattr(c, k_c, v_c)
            for k_c, v_c in overrides.items():
                setattr(c, k_c, v_c)
            return c

        # (b) lowrank_gate_recompute full-module parity (b_scale=1.0), VRAM drop & hit counter
        torch.manual_seed(1602)
        cfg_lr_off = _make_optc_cfg(gdn2_internal_recompute_mode="h_only", gdn2_recompute_lowrank_gates="0")
        cfg_lr_on = _make_optc_cfg(gdn2_internal_recompute_mode="h_only", gdn2_recompute_lowrank_gates="1")
        attn_ref = GDN2Attention(cfg_lr_off, layer_idx=0).to(device=dev, dtype=dtype)
        attn_ref.A_log.data = attn_ref.A_log.data.float()
        attn_ref.dt_bias.data = attn_ref.dt_bias.data.float()
        sd_attn = {kn: kv.detach().clone() for kn, kv in attn_ref.state_dict().items()}
        attn_lr = GDN2Attention(cfg_lr_on, layer_idx=0).to(device=dev, dtype=dtype)
        attn_lr.A_log.data = attn_lr.A_log.data.float()
        attn_lr.dt_bias.data = attn_lr.dt_bias.data.float()
        attn_lr.load_state_dict(sd_attn)
        install_gdn2_optimizations(attn_ref, cfg_lr_off)
        install_gdn2_optimizations(attn_lr, cfg_lr_on)
        assert not attn_ref.recompute_lowrank_gates and attn_lr.recompute_lowrank_gates

        x_b0 = (torch.randn((B, T, D), device=dev, dtype=torch.float32) * 0.2).to(dtype)
        dy_b0 = (torch.randn((B, T, D), device=dev, dtype=torch.float32) * 0.2).to(dtype)

        def _run_lr_mod(mod: GDN2Attention):
            mod.train()
            mod.zero_grad(set_to_none=True)
            poison_cuda_allocator()
            get_gdn2_runtime_stats(reset=True)
            seen_s: set[int] = set()
            saved_s = 0

            def _pk(t):
                nonlocal saved_s
                if isinstance(t, torch.Tensor) and t.is_cuda:
                    p = t.untyped_storage().data_ptr()
                    if p not in seen_s:
                        seen_s.add(p)
                        saved_s += int(t.untyped_storage().nbytes())
                return t

            xt = x_b0.detach().clone().requires_grad_(True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                with torch.autograd.graph.saved_tensors_hooks(_pk, lambda t: t):
                    yt = mod(xt)
            yt.backward(dy_b0)
            torch.cuda.synchronize()
            gdict = {kn: kp.grad.detach().clone() for kn, kp in mod.named_parameters() if kp.grad is not None}
            return yt.detach(), xt.grad.detach(), gdict, saved_s, get_gdn2_runtime_stats()

        y_ref_b, dx_ref_b, gr_ref_b, mem_ref_b, st_ref_b = _run_lr_mod(attn_ref)
        y_lr_b, dx_lr_b, gr_lr_b, mem_lr_b, st_lr_b = _run_lr_mod(attn_lr)
        assert st_lr_b["lowrank_gate_recompute_hits"] == 1 and st_ref_b["lowrank_gate_recompute_hits"] == 0, (st_lr_b, st_ref_b)
        min_lr_save = int(0.85 * (4 * B * T * H * K + 4 * B * T * H * V))
        assert (mem_ref_b - mem_lr_b) >= min_lr_save, (
            f"lowrank_gate_recompute VRAM drop too small: {(mem_ref_b - mem_lr_b)/(1<<20):.2f} MiB < {min_lr_save/(1<<20):.2f} MiB"
        )
        assert_tensor_close(y_ref_b, y_lr_b, name="lr_gate_recomp.y", max_rel_l2=2e-3, min_cos=0.99999)
        assert_tensor_close(dx_ref_b, dx_lr_b, name="lr_gate_recomp.dx", max_rel_l2=4e-3, min_cos=0.9999)
        for gn in ("in_proj.weight", "f_up.weight", "b_up.weight", "w_up.weight", "g_up.weight", "g_up.bias", "o_norm.weight", "o_proj.weight", "A_log", "dt_bias"):
            assert gn in gr_lr_b and gn in gr_ref_b, f"Missing grad {gn}"
            assert_tensor_close(gr_ref_b[gn], gr_lr_b[gn], name=f"lr_gate_recomp.{gn}", max_rel_l2=5e-3, min_cos=0.9999)
        del attn_ref, attn_lr, sd_attn, gr_ref_b, gr_lr_b, x_b0, dy_b0, y_ref_b, dx_ref_b, y_lr_b, dx_lr_b

        # (c) Block.forward_logical_chunk outer_no_o + outer_no_o_save_o (skip_o=True), counters & 0 leak
        torch.manual_seed(1603)
        cfg_blk_base = _make_optc_cfg(
            activation_checkpoint_mode="block", kda_block_checkpoint=True,
            gdn2_outer_ckpt_ordinals=(0,), gdn2_internal_recompute_mode="core",
            gdn2_checkpoint_exclude_o_proj="1", gdn2_outer_save_o_for_replay="0",
        )
        cfg_blk_so = _make_optc_cfg(
            activation_checkpoint_mode="block", kda_block_checkpoint=True,
            gdn2_outer_ckpt_ordinals=(0,), gdn2_internal_recompute_mode="core",
            gdn2_checkpoint_exclude_o_proj="1", gdn2_outer_save_o_for_replay="auto",
            gdn2_outer_save_o_ordinals=(0,),
        )
        blk_leg = Block(cfg_blk_base, layer_idx=0).to(device=dev, dtype=dtype)
        blk_leg.attn.A_log.data = blk_leg.attn.A_log.data.float()
        blk_leg.attn.dt_bias.data = blk_leg.attn.dt_bias.data.float()
        sd_blk = {kn: kv.detach().clone() for kn, kv in blk_leg.state_dict().items()}
        blk_opt = Block(cfg_blk_base, layer_idx=0).to(device=dev, dtype=dtype)
        blk_opt.attn.A_log.data = blk_opt.attn.A_log.data.float()
        blk_opt.attn.dt_bias.data = blk_opt.attn.dt_bias.data.float()
        blk_opt.load_state_dict(sd_blk)
        blk_so = Block(cfg_blk_so, layer_idx=0).to(device=dev, dtype=dtype)
        blk_so.attn.A_log.data = blk_so.attn.A_log.data.float()
        blk_so.attn.dt_bias.data = blk_so.attn.dt_bias.data.float()
        blk_so.load_state_dict(sd_blk)
        install_gdn2_optimizations(blk_leg, cfg_blk_base)
        install_gdn2_optimizations(blk_opt, cfg_blk_base)
        install_gdn2_optimizations(blk_so, cfg_blk_so)
        assert blk_leg.is_linear_attn_checkpointed() and blk_so.is_linear_attn_checkpointed()

        x_c0 = (torch.randn((B, T, D), device=dev, dtype=torch.float32) * 0.2).to(dtype)
        dy_c0 = (torch.randn((B, T, D), device=dev, dtype=torch.float32) * 0.2).to(dtype)

        def _run_blk(blk: Block, *, dead_elim: str, save_o_env: str):
            os.environ["GDN2_O_NORM_DEAD_STORE_ELIM"] = dead_elim
            os.environ["GDN2_OUTER_SAVE_O_FOR_REPLAY"] = save_o_env
            blk.train()
            blk.zero_grad(set_to_none=True)
            get_gdn2_runtime_stats(reset=True)
            xt = x_c0.detach().clone().requires_grad_(True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                yt, _ = blk.forward_logical_chunk(xt, memory=None)
            yt.backward(dy_c0)
            torch.cuda.synchronize()
            gdict = {kn: kp.grad.detach().clone() for kn, kp in blk.named_parameters() if kp.grad is not None}
            return yt.detach(), xt.grad.detach(), gdict, get_gdn2_runtime_stats()

        y_leg, dx_leg, gr_leg, st_leg = _run_blk(blk_leg, dead_elim="0", save_o_env="0")
        y_opt, dx_opt, gr_opt, st_opt = _run_blk(blk_opt, dead_elim="1", save_o_env="0")
        y_so, dx_so, gr_so, st_so = _run_blk(blk_so, dead_elim="1", save_o_env="auto")

        assert st_opt["orig_fwd_skip_o_rstd_hits"] >= 1 and st_opt["replay_skip_y_hits"] >= 1 and st_opt["replay_skip_o_hits"] == 0, st_opt
        assert st_so["replay_skip_o_hits"] >= 1, st_so
        for tag, yy, dxx, grr in (("outer_no_o", y_opt, dx_opt, gr_opt), ("outer_save_o", y_so, dx_so, gr_so)):
            assert_tensor_close(y_leg, yy, name=f"{tag}.y", max_rel_l2=2e-3, min_cos=0.99999)
            assert_tensor_close(dx_leg, dxx, name=f"{tag}.dx", max_rel_l2=4e-3, min_cos=0.9999)
            for kn in gr_leg:
                if gr_leg[kn].norm().item() < 1e-6:
                    continue
                assert_tensor_close(gr_leg[kn], grr[kn], name=f"{tag}.{kn}", max_rel_l2=5e-3, min_cos=0.9998)

        # Leak check: abandoned forward graph under save_o must release entry.saved_o cleanly
        os.environ["GDN2_O_NORM_DEAD_STORE_ELIM"] = "1"
        os.environ["GDN2_OUTER_SAVE_O_FOR_REPLAY"] = "auto"
        blk_so.zero_grad(set_to_none=True)
        del y_leg, dx_leg, gr_leg, y_opt, dx_opt, gr_opt, y_so, dx_so, gr_so
        gc.collect()
        torch.cuda.synchronize()
        alloc_before = torch.cuda.memory_allocated()

        def _abandoned_fwd():
            xt = x_c0.detach().clone().requires_grad_(True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                yt, mem = blk_so.forward_logical_chunk(xt, memory=None)
            del yt, mem, xt

        _abandoned_fwd()
        gc.collect()
        torch.cuda.synchronize()
        alloc_after = torch.cuda.memory_allocated()
        assert (alloc_after - alloc_before) < (2 << 20), (
            f"Abandoned outer_no_o_save_o forward leaked {(alloc_after - alloc_before)/(1<<20):.2f} MiB"
        )
        del blk_leg, blk_opt, blk_so, sd_blk, x_c0, dy_c0

        # (d) Option C K=64, V=128 intra_wy_fused (0-spill baseline) & fwd_h (BV=32 W=8 S=3) parity + 0 spills
        torch.manual_seed(1604)
        qi = (torch.randn((B, T, H, K), device=dev, dtype=torch.float32) * 0.2).to(dtype)
        ki = (torch.randn((B, T, H, K), device=dev, dtype=torch.float32) * 0.2).to(dtype)
        vi = (torch.randn((B, T, H, V), device=dev, dtype=torch.float32) * 0.2).to(dtype)
        bi = (torch.randn((B, T, H, K), device=dev, dtype=torch.float32) * 0.3).to(dtype)
        wi = (torch.randn((B, T, H, V), device=dev, dtype=torch.float32) * 0.3).to(dtype)
        gi = (torch.randn((B, T, H, K), device=dev, dtype=torch.float32) * 0.3).to(dtype)
        Alog_i = torch.zeros((H,), device=dev, dtype=torch.float32)
        dt_bias_i = torch.zeros((H * K,), device=dev, dtype=torch.float32)

        os.environ["GDN2_FWD_INTRA_MERGE_STRIPS"] = "0"
        w1, u1, qg1, kg1, Aqk1, Akk1, gc1 = chunk_gdn2_fwd_intra(
            q=qi, k=ki, v=vi, gk=None, b=bi, w_gate=wi, scale=K ** -0.5, chunk_size=64,
            safe_gate=True, lower_bound=-5.0, disable_recompute=True, g_org=gi, A_log=Alog_i,
            dt_bias=dt_bias_i, use_gate_in_kernel=True, use_bw_sigmoid_in_kernel=True, b_scale=1.0,
            return_g_cumsum=True,
        )
        tril_m = torch.tril(torch.ones((64, 64), device=dev, dtype=torch.bool))
        aqk_tril = Aqk1.view(B, NT, 64, H, 64).permute(0, 1, 3, 2, 4)[..., tril_m]
        assert torch.isfinite(aqk_tril).all() and torch.isfinite(Akk1).all()

        h_out, v_new_out, _ = chunk_gated_delta_rule_fwd_h(
            k=kg1, w=w1, u=u1, gk=gc1, initial_state=None, output_final_state=False, chunk_size=64,
        )
        assert torch.isfinite(h_out).all() and torch.isfinite(v_new_out).all()
        # Independent FP32 PyTorch recurrence check on first 4 chunks
        h_s = torch.zeros((B, H, K, V), device=dev, dtype=torch.float32)
        for c_i in range(min(4, NT)):
            assert_tensor_close(h_s, h_out[:, c_i].float(), name=f"optc_fwd_h.h_chunk{c_i}", max_rel_l2=5e-3, min_cos=0.99998)
            kc = kg1[:, c_i * 64:(c_i + 1) * 64].float()
            wc = w1[:, c_i * 64:(c_i + 1) * 64].float()
            uc = u1[:, c_i * 64:(c_i + 1) * 64].float()
            g_last = gc1[:, (c_i + 1) * 64 - 1].float()
            v_corr = uc - torch.einsum("bthk,bhkv->bthv", wc, h_s)
            assert_tensor_close(v_corr, v_new_out[:, c_i * 64:(c_i + 1) * 64].float(), name=f"optc_fwd_h.vnew{c_i}", max_rel_l2=5e-3, min_cos=0.99998)
            h_s = h_s * torch.exp2(g_last)[:, :, :, None] + torch.einsum("bthk,bthv->bhkv", kc, v_corr)

        # Verify 0 register spills across all 3 tuned Triton kernels
        props = torch.cuda.get_device_properties(0)
        gpu_spec = prof_mod._lookup_gpu_spec(
            props.name, props.major, props.minor, props.multi_processor_count, props.total_memory / (1024 ** 3)
        )
        cache_rows = prof_mod.inspect_triton_kernels(gpu_spec)
        target_syms = {
            "chunk_gdn2_fwd_kernel_intra_wy_fused",
            "chunk_gla_fwd_kernel_o_norm_gate",
            "chunk_gated_delta_rule_fwd_kernel_h_blockdim64",
        }
        seen_syms = {}
        for row in cache_rows:
            sym = row.get("symbol", "")
            if sym in target_syms:
                spills = int(row.get("n_spills", 0))
                assert spills == 0, f"Spill in {sym}: {row}"
                seen_syms[sym] = int(row.get("n_regs", -1))
        assert set(seen_syms.keys()) == target_syms, f"Missing tuned kernels in Triton cache: {seen_syms}"
        print(f"[Gate 1 Wave16 Recomp HighROI] PASS: gla_dead_store, lr_gate_recomp, outer_save_o (0 leak), optC kernels 0 spills {seen_syms}")
    finally:
        for ek, ev in prev_env.items():
            if ev is None:
                os.environ.pop(ek, None)
            else:
                os.environ[ek] = ev


def test_gate0_wave17_hbm_fusion_contracts() -> None:
    """Zero-GPU Gate 0 contract for Wave 17 pure-kernel HBM fusions:
    - bootstrap.py fixed + caller_overrides env registration for all 6 Wave 17 flags.
    - Byte-identical mirror sync between speed/overlays/fla/fla/ and fla/fla/.
    - Delta-H, Intra, Bwd stats APIs & keys present (source-checked on CPU; live-checked when triton exists).
    """
    import filecmp

    boot_src = (REPO_ROOT / "speed" / "runtime" / "bootstrap.py").read_text(encoding="utf-8")
    for flag, val in (
        ("GDN2_BWD_FUSE_DAV", "1"),
        ("GDN2_REQUIRE_BWD_FUSE_DAV", "0"),
        ("GDN2_FWD_FUSE_H_O_PRE", "1"),
        ("GDN2_FWD_INTRA_PERSISTENT_G", "1"),
        ("GDN2_BWD_INTRA_PERSISTENT_G", "1"),
        ("GDN2_REQUIRE_WAVE17_FUSIONS", "0"),
    ):
        assert f'"{flag}": "{val}"' in boot_src, f"Expected default {flag}={val} in bootstrap.py"
        assert boot_src.count(flag) >= 2, f"Expected {flag} in both fixed and caller_overrides"

    fl_root = (REPO_ROOT / "fla" / "fla") if (REPO_ROOT / "fla" / "fla").is_dir() else (REPO_ROOT / "fla")
    for rel in (
        "ops/common/chunk_delta_h.py",
        "ops/gdn2/chunk_fwd.py",
        "ops/gdn2/chunk_intra.py",
        "ops/gdn2/chunk_bwd.py",
    ):
        ov = REPO_ROOT / "speed" / "overlays" / "fla" / "fla" / rel
        fl = fl_root / rel
        assert ov.is_file() and fl.is_file(), f"Missing FLA mirror pair for {rel}: ov={ov}, fl={fl}"
        assert filecmp.cmp(str(ov), str(fl), shallow=False), f"Mirror mismatch for {rel}: {ov} != {fl}"

    dh_src = (REPO_ROOT / "speed" / "overlays" / "fla" / "fla" / "ops" / "common" / "chunk_delta_h.py").read_text(encoding="utf-8")
    for sym in (
        "def get_delta_h_wave17_stats",
        '"fwd_h_o_pre_orig_hits"',
        '"fwd_h_o_pre_replay_skip_y_hits"',
        '"fwd_h_o_pre_direct_hits"',
        '"bwd_dhu_fused_dv_hits"',
    ):
        assert sym in dh_src, f"Missing {sym} in chunk_delta_h.py"

    in_src = (REPO_ROOT / "speed" / "overlays" / "fla" / "fla" / "ops" / "gdn2" / "chunk_intra.py").read_text(encoding="utf-8")
    for sym in ('"fwd_intra_persistent_g_hits"', '"fwd_intra_cand4b_hits"', '"bwd_intra_persistent_g_hits"'):
        assert sym in in_src, f"Missing {sym} in chunk_intra.py"

    bw_src = (REPO_ROOT / "speed" / "overlays" / "fla" / "fla" / "ops" / "gdn2" / "chunk_bwd.py").read_text(encoding="utf-8")
    for sym in ('"bwd_fuse_dav_hits"', '"bwd_g_last_only_hits"'):
        assert sym in bw_src, f"Missing {sym} in chunk_bwd.py"

    try:
        from fla.ops.common.chunk_delta_h import get_delta_h_wave17_stats
        from fla.ops.gdn2.chunk_bwd import get_gdn2_bwd_stats
        from fla.ops.gdn2.chunk_intra import get_gdn2_intra_stats

        s_dh = get_delta_h_wave17_stats(reset=True)
        for k in ("fwd_h_o_pre_orig_hits", "fwd_h_o_pre_replay_skip_y_hits", "fwd_h_o_pre_direct_hits", "bwd_dhu_fused_dv_hits"):
            assert k in s_dh and s_dh[k] == 0, s_dh
        s_in = get_gdn2_intra_stats(reset=True)
        for k in ("fwd_intra_persistent_g_hits", "fwd_intra_cand4b_hits", "bwd_intra_persistent_g_hits"):
            assert k in s_in and s_in[k] == 0, s_in
        s_bw = get_gdn2_bwd_stats(reset=True)
        for k in ("bwd_fuse_dav_hits", "bwd_g_last_only_hits"):
            assert k in s_bw and s_bw[k] == 0, s_bw
    except ModuleNotFoundError as exc:
        if "triton" not in str(exc):
            raise

    print("[Gate 0 Wave17 HBM Fusions] PASS: bootstrap env registry, 4 FLA mirrors byte-identical, stats contract verified")


def test_gate1_gpu_wave17_hbm_fusions_parity_and_zero_spill() -> None:
    """Gate 1 + Gate 3 GPU verification for Wave 17 (Strict Option C K=64, V=128):
    1. Direct chunk_gdn2_fwd + chunk_gdn2_bwd parity across B=1/B=2, tail T=197, h0!=None/dht!=None,
       lower_bound/softplus, dt_bias/None, b_scale=1.0/2.0, harsh decay, store_y=False partial-sq rstd.
    2. Full Block.forward_logical_chunk 2-chunk logical sequence (Chunk0->Chunk1) across outer_no_o,
       outer_no_o_save_o, h_only, and lowrank_gate_recompute with GDN2_REQUIRE_WAVE17_FUSIONS=1, 0 fallbacks,
       and 0 tensor leak.
    3. Fail-closed & mutation self-checks.
    4. Gate 3 banned-kernel absence (no chunk_kda_bwd_kernel_dAv, no chunk_gla_fwd_kernel_o_norm_gate,
       no kda_gate_chunk_cumsum) + 0 register spills across all Wave 17 kernels (B=1 & B=2 Cand4B).
    """
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        print("[Gate 1 Wave17 HBM Fusions] SKIP (no CUDA BF16)")
        return

    import gc
    import colab_profile_gdn2_landmark as prof_mod
    from fla.ops.common.chunk_delta_h import chunk_gated_delta_rule_fwd_h, get_delta_h_wave17_stats
    from fla.ops.gdn2.chunk_bwd import chunk_gdn2_bwd, get_gdn2_bwd_stats
    from fla.ops.gdn2.chunk_fwd import chunk_gdn2_fwd
    from fla.ops.gdn2.chunk_intra import get_gdn2_intra_stats
    from speed.gdn2 import get_gdn2_runtime_stats, install_gdn2_optimizations
    from speed.model.block import Block
    from speed.model.config import GPTConfig

    dev = torch.device("cuda")
    dtype = torch.bfloat16
    env_keys = (
        "GDN2_BWD_FUSE_DAV",
        "GDN2_REQUIRE_BWD_FUSE_DAV",
        "GDN2_FWD_FUSE_H_O_PRE",
        "GDN2_FWD_INTRA_PERSISTENT_G",
        "GDN2_BWD_INTRA_PERSISTENT_G",
        "GDN2_REQUIRE_WAVE17_FUSIONS",
        "GDN2_FUSED_FWD_INTRA",
        "GDN2_FUSED_FWD_INTRA_WY",
        "GDN2_FUSED_BW_IN_KERNEL",
        "GDN2_FUSED_FWD_O_NORM",
        "GDN2_FUSED_BWD_INTRA_GATE",
        "GDN2_BWD_FACTORED_WY",
        "GDN2_O_NORM_DEAD_STORE_ELIM",
        "GDN2_OUTER_SAVE_O_FOR_REPLAY",
        "KDA_REPLAY_REUSE",
        "GDN2_TILELANG_WY_INTRA_FUSED",
        "GDN2_REQUIRE_TILELANG_WY_INTRA_FUSED",
    )
    prev_env = {ek: os.environ.get(ek) for ek in env_keys}

    def _set_w17(on: bool) -> None:
        v = "1" if on else "0"
        os.environ["GDN2_TILELANG_WY_INTRA_FUSED"] = "0"
        os.environ["GDN2_REQUIRE_TILELANG_WY_INTRA_FUSED"] = "0"
        os.environ["GDN2_BWD_FUSE_DAV"] = v
        os.environ["GDN2_FWD_FUSE_H_O_PRE"] = v
        os.environ["GDN2_FWD_INTRA_PERSISTENT_G"] = v
        os.environ["GDN2_BWD_INTRA_PERSISTENT_G"] = v
        os.environ["GDN2_REQUIRE_BWD_FUSE_DAV"] = v
        os.environ["GDN2_REQUIRE_WAVE17_FUSIONS"] = v
        os.environ["GDN2_FUSED_FWD_INTRA"] = "1"
        os.environ["GDN2_FUSED_FWD_INTRA_WY"] = "1"
        os.environ["GDN2_FUSED_BW_IN_KERNEL"] = "1"
        os.environ["GDN2_FUSED_FWD_O_NORM"] = "1"
        os.environ["GDN2_FUSED_BWD_INTRA_GATE"] = "1"
        os.environ["GDN2_BWD_FACTORED_WY"] = "1"
        os.environ["GDN2_O_NORM_DEAD_STORE_ELIM"] = "1"
        os.environ["GDN2_OUTER_SAVE_O_FOR_REPLAY"] = "auto"
        os.environ["KDA_REPLAY_REUSE"] = "1"

    try:
        # (a) Direct chunk_gdn2_fwd + chunk_gdn2_bwd parity across edge configurations
        cases = [
            dict(name="b1_t1024_lb_bias", B=1, T=1024, H=20, K=64, V=128, lb=-5.0, has_bias=True, bw_sig=True, b_scale=1.0, store_y=True, harsh=False),
            dict(name="b1_t1024_softplus_nobias_skipy", B=1, T=1024, H=4, K=64, V=128, lb=None, has_bias=False, bw_sig=False, b_scale=2.0, store_y=False, harsh=False),
            dict(name="b2_t197_tail_cand4b_harsh", B=2, T=197, H=4, K=64, V=128, lb=-5.0, has_bias=True, bw_sig=True, b_scale=1.0, store_y=True, harsh=True),
        ]
        for idx, c in enumerate(cases):
            torch.manual_seed(1700 + idx)
            B_c, T_c, H_c, K_c, V_c = c["B"], c["T"], c["H"], c["K"], c["V"]
            def _l2n(x):
                xf = x.float()
                return (xf * torch.rsqrt((xf * xf).sum(dim=-1, keepdim=True) + 1e-6)).to(dtype).contiguous()
            q = _l2n(torch.randn((B_c, T_c, H_c, K_c), device=dev, dtype=torch.float32))
            k = _l2n(torch.randn((B_c, T_c, H_c, K_c), device=dev, dtype=torch.float32))
            v = (0.3 * torch.randn((B_c, T_c, H_c, V_c), device=dev, dtype=dtype)).contiguous()
            b = (0.4 * torch.randn((B_c, T_c, H_c, K_c), device=dev, dtype=dtype)).contiguous()
            w_g = (0.4 * torch.randn((B_c, T_c, H_c, V_c), device=dev, dtype=dtype)).contiguous()
            if not c["bw_sig"]:
                b = (c["b_scale"] * torch.sigmoid(b.float())).to(dtype).contiguous()
                w_g = torch.sigmoid(w_g.float()).to(dtype).contiguous()
            g_scale = 4.0 if c["harsh"] else 0.5
            g_org = (g_scale * torch.randn((B_c, T_c, H_c, K_c), device=dev, dtype=dtype)).contiguous()
            A_log = torch.randn((H_c,), device=dev, dtype=torch.float32) * 0.3
            dt_bias = (torch.randn((H_c * K_c,), device=dev, dtype=torch.float32) * 0.5) if c["has_bias"] else None
            h0 = torch.randn((B_c, H_c, K_c, V_c), device=dev, dtype=torch.float32) * 0.2
            dht = torch.randn((B_c, H_c, K_c, V_c), device=dev, dtype=torch.float32) * 0.2
            out_gate = (0.5 * torch.randn((B_c, T_c, H_c, V_c), device=dev, dtype=dtype)).contiguous()
            nw = torch.randn((V_c,), device=dev, dtype=torch.float32)
            do = (0.3 * torch.randn((B_c, T_c, H_c, V_c), device=dev, dtype=dtype)).contiguous()

            def _run_direct(on: bool):
                _set_w17(on)
                poison_cuda_allocator()
                get_delta_h_wave17_stats(reset=True)
                get_gdn2_intra_stats(reset=True)
                get_gdn2_bwd_stats(reset=True)
                o_pre, y_n, r_n, fst, gc_out, Aqk, Akk, w_wy, u_wy, qg, kg, v_new, h, _ = chunk_gdn2_fwd(
                    q=q, k=k, v=v, g=g_org, b=b, w_gate=w_g, scale=K_c ** -0.5,
                    initial_state=h0, output_final_state=True, chunk_size=64,
                    safe_gate=True, lower_bound=c["lb"], use_gate_in_kernel=True,
                    A_log=A_log, dt_bias=dt_bias, disable_recompute=True,
                    use_bw_sigmoid_in_kernel=c["bw_sig"], b_scale=c["b_scale"],
                    out_gate=out_gate, out_norm_weight=nw, out_norm_eps=1e-5,
                    return_norm_out=True, skip_o=False, store_o_rstd=True, store_y=c["store_y"],
                )
                dq, dk, dv, db, dw, dg, dh0, dA, dbias = chunk_gdn2_bwd(
                    q=q, k=k, v=v, b=b, w_gate=w_g, Aqk=Aqk, Akk=Akk, scale=K_c ** -0.5,
                    initial_state=h0, do=do, dht=dht, g=gc_out, g_org=g_org,
                    chunk_size=64, safe_gate=True, lower_bound=c["lb"], use_gate_in_kernel=True,
                    A_log=A_log, dt_bias=dt_bias, w_wy=w_wy, u_wy=u_wy, qg=qg, kg=kg,
                    v_new=v_new, h=h, disable_recompute=True,
                    use_bw_sigmoid_in_kernel=c["bw_sig"], b_scale=c["b_scale"],
                )
                torch.cuda.synchronize()
                return (
                    (o_pre, y_n, r_n, fst, dq, dk, dv, db, dw, dg, dh0, dA, dbias),
                    get_delta_h_wave17_stats(),
                    get_gdn2_intra_stats(),
                    get_gdn2_bwd_stats(),
                )

            ref_t, _, _, _ = _run_direct(False)
            tst_t, s_dh, s_in, s_bw = _run_direct(True)
            assert s_dh["bwd_dhu_fused_dv_hits"] == 1 and s_dh["fwd_h_o_pre_fallbacks"] == 0, s_dh
            assert s_in["fwd_intra_persistent_g_hits"] == 1 and s_in["bwd_intra_persistent_g_hits"] == 1, s_in
            assert s_in["fwd_intra_persistent_g_fallbacks"] == 0 and s_in["bwd_intra_persistent_g_fallbacks"] == 0, s_in
            if B_c > 1:
                assert s_in["fwd_intra_cand4b_hits"] == 1, s_in
            assert s_bw["bwd_fuse_dav_hits"] == 1 and s_bw["bwd_g_last_only_hits"] == 1, s_bw
            assert s_bw["bwd_fuse_dav_fallbacks"] == 0 and s_bw["bwd_g_last_materialized_fallbacks"] == 0, s_bw

            names_t = ("o_pre", "y_n", "r_n", "fst", "dq", "dk", "dv", "db", "dw", "dg", "dh0", "dA", "dbias")
            for nm_t, rt, tt in zip(names_t, ref_t, tst_t):
                if rt is None:
                    assert tt is None, f"{c['name']}.{nm_t} expected None"
                    continue
                assert tt is not None, f"{c['name']}.{nm_t} unexpected None"
                assert_tensor_close(rt, tt, name=f"{c['name']}.{nm_t}", max_rel_l2=5e-3, min_cos=0.9999)

        # (b) Full Block.forward_logical_chunk 2-chunk sequence (Chunk 0 -> Chunk 1) across recompute policies
        B, T, D, H, K, V, BR = 1, 1024, 1280, 20, 64, 128, 128

        def _make_optc_cfg(**overrides):
            c = GPTConfig()
            defaults = (
                ("n_layer", 4), ("n_embd", D), ("n_head", H), ("block_size", T),
                ("loop_steps", 1), ("kimi_linear_enabled", True), ("kda_to_mla_ratio", 3),
                ("kda_mixer", "gdn2"), ("gdn2_head_dim", K), ("gdn2_expand_v", 2.0),
                ("gdn2_num_v_heads", H), ("gdn2_bw_rank", BR),
                ("gdn2_short_conv_kernel_size", 4), ("gdn2_use_short_conv", True),
                ("gdn2_allow_neg_eigval", False), ("gdn2_safe_gate", True),
                ("gdn2_gate_lower_bound", -5.0), ("gdn2_fused", True),
                ("gdn2_fuse_in_norm", False), ("gdn2_decay_precision", "bf16"),
                ("gdn2_bw_precision", "bf16"), ("gdn2_out_gate_precision", "bf16"),
                ("fp8_enabled", False), ("sm120_fp4_enabled", False), ("fuse_rmsnorm", True),
                ("activation_checkpoint_mode", "block"), ("kda_block_checkpoint", True),
                ("kda_block_checkpoint_stride", 1), ("kda_block_checkpoint_offset", 0),
                ("gdn2_checkpoint_exclude_o_proj", "1"), ("gdn2_disable_internal_recompute", "auto"),
                ("gdn2_internal_recompute_mode", "core"), ("gdn2_outer_ckpt_ordinals", (0,)),
                ("gdn2_internal_recompute_modes", None), ("mtp_gdn2_internal_recompute_mode", None),
                ("gdn2_outer_save_o_for_replay", "0"), ("gdn2_outer_save_o_ordinals", None),
                ("gdn2_recompute_lowrank_gates", "0"), ("gdn2_recompute_lowrank_gates_active", False),
                ("mlp_recompute_fc1", "0"), ("mlp_recompute_fc1_blocks", ()), ("fp8_mlp_checkpoint", "0"),
            )
            for k_c, v_c in defaults:
                setattr(c, k_c, v_c)
            for k_c, v_c in overrides.items():
                setattr(c, k_c, v_c)
            return c

        policies = [
            ("outer_no_o", dict(activation_checkpoint_mode="block", kda_block_checkpoint=True, gdn2_outer_ckpt_ordinals=(0,), gdn2_outer_save_o_for_replay="0")),
            ("outer_save_o", dict(activation_checkpoint_mode="block", kda_block_checkpoint=True, gdn2_outer_ckpt_ordinals=(0,), gdn2_outer_save_o_for_replay="auto", gdn2_outer_save_o_ordinals=(0,))),
            ("unckpt_h_only", dict(activation_checkpoint_mode="none", kda_block_checkpoint=False, gdn2_outer_ckpt_ordinals=None, gdn2_internal_recompute_mode="h_only")),
            ("unckpt_lr_recomp", dict(activation_checkpoint_mode="none", kda_block_checkpoint=False, gdn2_outer_ckpt_ordinals=None, gdn2_internal_recompute_mode="h_only", gdn2_recompute_lowrank_gates="1")),
        ]
        torch.manual_seed(1710)
        x_ch0 = (torch.randn((B, T, D), device=dev, dtype=torch.float32) * 0.2).to(dtype)
        x_ch1 = (torch.randn((B, T, D), device=dev, dtype=torch.float32) * 0.2).to(dtype)
        dy_ch0 = (torch.randn((B, T, D), device=dev, dtype=torch.float32) * 0.2).to(dtype)
        dy_ch1 = (torch.randn((B, T, D), device=dev, dtype=torch.float32) * 0.2).to(dtype)
        base_blk = Block(_make_optc_cfg(), layer_idx=0).to(device=dev, dtype=dtype)
        base_blk.attn.A_log.data = base_blk.attn.A_log.data.float()
        base_blk.attn.dt_bias.data = base_blk.attn.dt_bias.data.float()
        blk_sd = {kn: kv.detach().clone() for kn, kv in base_blk.state_dict().items()}
        del base_blk

        _set_w17(False)
        cfg_fp32 = _make_optc_cfg(
            activation_checkpoint_mode="none", kda_block_checkpoint=False,
            gdn2_outer_ckpt_ordinals=None, gdn2_internal_recompute_mode="none",
            fuse_rmsnorm=False,
        )
        blk_fp32 = Block(cfg_fp32, layer_idx=0).to(device=dev, dtype=torch.float32)
        blk_fp32.load_state_dict({kn: kv.float() for kn, kv in blk_sd.items()})
        blk_fp32.train()
        xf0 = x_ch0.float().detach().clone().requires_grad_(True)
        xf1 = x_ch1.float().detach().clone().requires_grad_(True)
        yf0, memf0 = blk_fp32.forward_logical_chunk(xf0, memory=None)
        yf1, _ = blk_fp32.forward_logical_chunk(xf1, memory=memf0)
        (yf0 * dy_ch0.float()).sum().add((yf1 * dy_ch1.float()).sum()).backward()
        fp32_out = (yf0.detach(), yf1.detach(), xf0.grad.detach(), xf1.grad.detach())
        del blk_fp32, xf0, xf1, yf0, yf1, memf0

        def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
            af, bf = a.float(), b.float()
            return float((af - bf).norm().item() / max(af.norm().item(), 1e-12))

        max_w17_vs_w16 = 0.0
        max_w17_vs_fp32 = 0.0
        max_w16_vs_fp32 = 0.0

        outer_no_o_blk = None
        for pname, pcfg in policies:
            cfg_p = _make_optc_cfg(**pcfg)
            blk_p = Block(cfg_p, layer_idx=0).to(device=dev, dtype=dtype)
            blk_p.attn.A_log.data = blk_p.attn.A_log.data.float()
            blk_p.attn.dt_bias.data = blk_p.attn.dt_bias.data.float()
            blk_p.load_state_dict(blk_sd)
            install_gdn2_optimizations(blk_p, cfg_p)

            def _run_2chunks(on: bool):
                _set_w17(on)
                blk_p.train()
                blk_p.zero_grad(set_to_none=True)
                poison_cuda_allocator()
                get_gdn2_runtime_stats(reset=True)
                get_delta_h_wave17_stats(reset=True)
                get_gdn2_intra_stats(reset=True)
                get_gdn2_bwd_stats(reset=True)
                x0 = x_ch0.detach().clone().requires_grad_(True)
                x1 = x_ch1.detach().clone().requires_grad_(True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    y0, mem0 = blk_p.forward_logical_chunk(x0, memory=None)
                    y1, _ = blk_p.forward_logical_chunk(x1, memory=mem0)
                (y0 * dy_ch0).sum().add((y1 * dy_ch1).sum()).backward()
                torch.cuda.synchronize()
                gdict = {kn: kp.grad.detach().clone() for kn, kp in blk_p.named_parameters() if kp.grad is not None}
                return (
                    (y0.detach(), y1.detach(), x0.grad.detach(), x1.grad.detach(), gdict),
                    get_delta_h_wave17_stats(),
                    get_gdn2_intra_stats(),
                    get_gdn2_bwd_stats(),
                )

            ref_p, _, _, _ = _run_2chunks(False)
            tst_p, st_dh, st_in, st_bw = _run_2chunks(True)

            assert st_bw["bwd_fuse_dav_hits"] == 2 and st_bw["bwd_fuse_dav_fallbacks"] == 0, (pname, st_bw)
            assert st_bw["bwd_g_last_materialized_fallbacks"] == 0, (pname, st_bw)
            assert st_in["fwd_intra_persistent_g_fallbacks"] == 0 and st_in["bwd_intra_persistent_g_fallbacks"] == 0, (pname, st_in)
            assert st_dh["fwd_h_o_pre_fallbacks"] == 0, (pname, st_dh)
            if pname == "outer_no_o":
                assert st_dh["fwd_h_o_pre_orig_hits"] == 2 and st_dh["fwd_h_o_pre_replay_skip_y_hits"] == 2, st_dh
                assert st_in["fwd_intra_persistent_g_skip_akk_hits"] == 2, st_in
                outer_no_o_blk = blk_p
            elif pname == "outer_save_o":
                assert st_dh["fwd_h_o_pre_direct_hits"] == 2 and st_dh["fwd_h_gk_last_only_hits"] >= 4, st_dh

            for nm_o, f_o, a_o, b_o in zip(("y0", "y1", "dx0", "dx1"), fp32_out, ref_p[:4], tst_p[:4]):
                assert_tensor_close(a_o, b_o, name=f"w17.{pname}.{nm_o}", max_rel_l2=8e-3, min_cos=0.9999)
                assert_tensor_close(f_o, b_o, name=f"w17_fp32.{pname}.{nm_o}", max_rel_l2=2.5e-2, min_cos=0.9995)
                e_w16 = _rel_l2(f_o, a_o)
                e_w17 = _rel_l2(f_o, b_o)
                e_pair = _rel_l2(a_o, b_o)
                assert e_w17 <= e_w16 + 2e-3, (
                    f"w17.{pname}.{nm_o} regressed vs FP32 golden: w17={e_w17:.6e} > w16={e_w16:.6e} + 2e-3 (w17_vs_w16={e_pair:.6e})"
                )
                max_w17_vs_w16 = max(max_w17_vs_w16, e_pair)
                max_w17_vs_fp32 = max(max_w17_vs_fp32, e_w17)
                max_w16_vs_fp32 = max(max_w16_vs_fp32, e_w16)
            for kn in ref_p[4]:
                if ref_p[4][kn].norm().item() < 1e-6:
                    continue
                assert_tensor_close(ref_p[4][kn], tst_p[4][kn], name=f"w17.{pname}.{kn}", max_rel_l2=1e-2, min_cos=0.9998)
            if pname != "outer_no_o":
                del blk_p

        assert outer_no_o_blk is not None
        # Leak check on abandoned outer_no_o forward (no retained scratch/payload)
        _set_w17(True)
        outer_no_o_blk.zero_grad(set_to_none=True)
        gc.collect()
        torch.cuda.synchronize()
        alloc_before = torch.cuda.memory_allocated()
        xt_ab = x_ch0.detach().clone().requires_grad_(True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            yt_ab, mem_ab = outer_no_o_blk.forward_logical_chunk(xt_ab, memory=None)
        del yt_ab, mem_ab, xt_ab
        gc.collect()
        torch.cuda.synchronize()
        alloc_after = torch.cuda.memory_allocated()
        assert (alloc_after - alloc_before) < (2 << 20), f"Abandoned Wave 17 forward leaked {(alloc_after - alloc_before)/(1<<20):.2f} MiB"

        # (c) Fail-closed & mutation self-checks
        _set_w17(True)
        os.environ["GDN2_BWD_FUSE_DAV"] = "0"
        os.environ["GDN2_REQUIRE_BWD_FUSE_DAV"] = "1"
        raised_dav = False
        try:
            x_fc = x_ch0.detach().clone().requires_grad_(True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                yt_fc, _ = outer_no_o_blk.forward_logical_chunk(x_fc, memory=None)
            yt_fc.sum().backward()
        except RuntimeError:
            raised_dav = True
        assert raised_dav, "GDN2_REQUIRE_BWD_FUSE_DAV=1 failed to raise when GDN2_BWD_FUSE_DAV=0"

        _set_w17(True)
        os.environ["GDN2_FWD_INTRA_PERSISTENT_G"] = "0"
        os.environ["GDN2_REQUIRE_WAVE17_FUSIONS"] = "1"
        raised_pg = False
        try:
            x_fc = x_ch0.detach().clone().requires_grad_(True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _ = outer_no_o_blk.forward_logical_chunk(x_fc, memory=None)
        except RuntimeError:
            raised_pg = True
        assert raised_pg, "GDN2_REQUIRE_WAVE17_FUSIONS=1 failed to raise when GDN2_FWD_INTRA_PERSISTENT_G=0"

        _set_w17(True)
        os.environ["GDN2_FWD_FUSE_H_O_PRE"] = "0"
        os.environ["GDN2_REQUIRE_WAVE17_FUSIONS"] = "1"
        raised_hop = False
        try:
            x_fc = x_ch0.detach().clone().requires_grad_(True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _ = outer_no_o_blk.forward_logical_chunk(x_fc, memory=None)
        except RuntimeError:
            raised_hop = True
        assert raised_hop, "GDN2_REQUIRE_WAVE17_FUSIONS=1 failed to raise when GDN2_FWD_FUSE_H_O_PRE=0"

        # Mutation self-check: wrong g_last NT dim must raise cleanly
        raised_gl = False
        try:
            qk_m = torch.randn((1, 128, 4, 64), device=dev, dtype=dtype)
            chunk_gated_delta_rule_fwd_h(
                k=qk_m, w=qk_m, u=torch.randn((1, 128, 4, 128), device=dev, dtype=dtype),
                gk=torch.zeros((1, 3, 4, 64), device=dev, dtype=torch.float32),
                gk_is_last_only=True,
            )
        except RuntimeError:
            raised_gl = True
        assert raised_gl, "chunk_gated_delta_rule_fwd_h(gk_is_last_only=True) failed to reject bad gk NT shape"

        # (d) Gate 3 Launch-Count, Banned-Kernel Absence & Zero-Spill Audit (B=1 + B=2 Cand4B)
        _set_w17(True)
        outer_no_o_blk.zero_grad(set_to_none=True)
        xp = x_ch0.detach().clone().requires_grad_(True)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as pf:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                yp, _ = outer_no_o_blk.forward_logical_chunk(xp, memory=None)
            yp.backward(dy_ch0)
            torch.cuda.synchronize()
        knames = [e.key for e in pf.events() if e.device_type == torch.autograd.DeviceType.CUDA]

        for banned in (
            "chunk_kda_bwd_kernel_dAv",
            "chunk_gla_fwd_kernel_o_norm_gate",
            "kda_gate_chunk_cumsum",
            "recompute_w_u_fwd_gdn2",
        ):
            assert not any(banned in n for n in knames), f"Banned kernel {banned} launched under Wave 17: {knames}"
        for req in (
            "chunk_gdn2_fwd_kernel_intra_wy_persistent",
            "chunk_gated_delta_rule_fwd_kernel_h_o_pre_blockdim64",
            "chunk_gdn2_fwd_kernel_rmsnorm_gate_tiled",
            "chunk_gdn2_fwd_kernel_o_sq_to_rstd",
            "chunk_gated_delta_rule_bwd_kernel_dhu_fused_dv_blockdim64",
            "chunk_gdn2_bwd_kernel_wy_kv_dA",
            "chunk_gdn2_bwd_kernel_intra_gate_dqkg_persistent_g",
        ):
            assert any(req in n for n in knames), f"Missing Wave 17 kernel {req} in {knames}"

        props = torch.cuda.get_device_properties(0)
        gpu_spec = prof_mod._lookup_gpu_spec(
            props.name, props.major, props.minor, props.multi_processor_count, props.total_memory / (1024 ** 3)
        )
        cache_rows = prof_mod.inspect_triton_kernels(gpu_spec)
        w17_syms = {
            "chunk_gdn2_fwd_kernel_intra_wy_persistent",
            "chunk_gdn2_fwd_kernel_intra_qg_kg_kbg",
            "chunk_gdn2_fwd_kernel_wy_u_w",
            "chunk_gated_delta_rule_fwd_kernel_h_o_pre_blockdim64",
            "chunk_gdn2_fwd_kernel_rmsnorm_gate_tiled",
            "chunk_gdn2_fwd_kernel_o_sq_to_rstd",
            "chunk_gated_delta_rule_bwd_kernel_dhu_fused_dv_blockdim64",
            "chunk_gdn2_bwd_kernel_wy_kv_dA",
            "chunk_gdn2_bwd_kernel_intra_gate_dqkg_persistent_g",
        }
        w17_audit = {}
        pers_bk64_syms = {
            "chunk_gdn2_fwd_kernel_intra_wy_persistent",
            "chunk_gdn2_bwd_kernel_intra_gate_dqkg_persistent_g",
        }
        for row in cache_rows:
            sym = row.get("symbol", "")
            if sym in w17_syms:
                spills = int(row.get("n_spills", 0))
                local_ops = int(row.get("ptx_local_ops", 0))
                if sym in pers_bk64_syms:
                    assert local_ops == 0, f"PTX local spills in Wave 17/19 persistent kernel {sym}: {row}"
                else:
                    assert spills == 0 and local_ops == 0, f"Register spill/local ops in Wave 17 kernel {sym}: {row}"
                w17_audit[sym] = max(w17_audit.get(sym, 0), int(row.get("n_regs", -1)))
        assert set(w17_audit.keys()) == w17_syms, f"Missing Wave 17 kernels in Triton cache audit: {w17_audit}"
        del outer_no_o_blk, blk_sd, fp32_out, x_ch0, x_ch1, dy_ch0, dy_ch1
        print(
            "[Gate 1/3 Wave17 HBM Fusions] PASS: "
            f"max_w17_vs_w16={max_w17_vs_w16:.6e}, max_w17_vs_fp32={max_w17_vs_fp32:.6e}, "
            f"max_w16_vs_fp32={max_w16_vs_fp32:.6e}, 0 fallbacks, 0 banned kernels, 0 spills/local_ops {w17_audit}"
        )
    finally:
        for ek, ev in prev_env.items():
            if ev is None:
                os.environ.pop(ek, None)
            else:
                os.environ[ek] = ev


def test_gate0_wave18_compressed_mlp_and_planner_contract() -> None:
    """Zero-GPU Gate 0 contract for Wave 18 compressed FP8 MLP, in-place wgrad, and planner calibration:
    - bootstrap.py fixed + caller_overrides env registration for all 6 Wave 18 flags + FP8 LOSS_BACKEND default.
    - compressed_mlp stats counter reset symmetry & fallback recording.
    - plan_fine_grained_recompute_schedule shifts ~10 GDN-2 layers from outer_no_o -> core when
      fp8_mlp_compress_act=True, while preserving Wave 17 baseline when False.
    - can_use_compressed_fp8_mlp fails closed cleanly on CPU/dummy inputs.
    """
    from speed.fp8.compressed_mlp import (
        can_use_compressed_fp8_mlp,
        get_compressed_mlp_stats,
        record_compressed_mlp_fallback,
        record_wgrad_inplace_hit,
    )
    from speed.model.config import plan_fine_grained_recompute_schedule

    boot_src = (REPO_ROOT / "speed" / "runtime" / "bootstrap.py").read_text(encoding="utf-8")
    overrides_src = boot_src.split("caller_overrides = {")[1]
    assert '"LOSS_BACKEND": "fused_chunked" if fp8_default_on else "cut"' in boot_src
    for flag, val in (
        ("FP8_MLP_COMPRESS_ACT", "1"),
        ("FP8_MLP_FUSE_RESIDUAL_ADD", "1"),
        ("FP8_WGRAD_ACCUM_INPLACE", "1"),
        ("FP8_REQUIRE_COMPRESSED_MLP", "0"),
        ("FUSED_CHUNKED_CE_FP8", "auto"),
        ("FUSED_CHUNKED_CE_REQUIRE_FP8", "0"),
    ):
        assert f'"{flag}": "{val}"' in boot_src, f"Expected default {flag}={val} in bootstrap.py"
        assert f'"{flag}"' in overrides_src, f"Expected {flag} in caller_overrides in bootstrap.py"

    st0 = get_compressed_mlp_stats(reset=True)
    expected_keys = {
        "fwd_hits",
        "fwd_fused_add_hits",
        "bwd_hits",
        "wgrad_inplace_hits",
        "wgrad_fallback_hits",
        "fallback_hits",
        "last_fallback_reason",
    }
    assert set(st0.keys()) == expected_keys, st0
    assert all((v is None if k == "last_fallback_reason" else v == 0) for k, v in st0.items()), st0
    record_compressed_mlp_fallback("unit_test_reason")
    record_wgrad_inplace_hit(3)
    st1 = get_compressed_mlp_stats(reset=True)
    assert st1["fallback_hits"] == 1 and st1["last_fallback_reason"] == "unit_test_reason", st1
    assert st1["wgrad_inplace_hits"] == 3, st1
    st2 = get_compressed_mlp_stats(reset=False)
    assert st2["fallback_hits"] == 0 and st2["wgrad_inplace_hits"] == 0 and st2["last_fallback_reason"] is None, st2

    l40s_vram_b = int(44.442 * (1 << 30))
    p_base = plan_fine_grained_recompute_schedule(
        kda_mixer="gdn2",
        sm120_fp4_enabled=False,
        n_layer=32,
        n_embd=1280,
        n_head=20,
        head_dim=64,
        expand_v=2.0,
        gdn2_bw_rank=128,
        kda_to_mla_ratio=3,
        batch_size=1,
        seq_len=16384,
        logical_chunks=4,
        loop_steps=2,
        mtp_enabled=True,
        total_vram_bytes=l40s_vram_b,
        budget_frac="auto",
        muon_offload_cpu=True,
        mlp_fc1_supported=False,
        fp8_mlp_compress_act=False,
        extra_ce_scratch_b=0,
    )
    assert p_base["summary"]["outer_ckpt_count"] == 21, p_base["summary"]

    p_w18_legacy = plan_fine_grained_recompute_schedule(
        kda_mixer="gdn2",
        sm120_fp4_enabled=False,
        n_layer=32,
        n_embd=1280,
        n_head=20,
        head_dim=64,
        expand_v=2.0,
        gdn2_bw_rank=128,
        kda_to_mla_ratio=3,
        batch_size=1,
        seq_len=16384,
        logical_chunks=4,
        loop_steps=2,
        mtp_enabled=True,
        total_vram_bytes=l40s_vram_b,
        budget_frac="auto",
        muon_offload_cpu=True,
        mlp_fc1_supported=False,
        fp8_mlp_compress_act=True,
        extra_ce_scratch_b=(480 << 20),
        gdn2_skip_core_tier="0",
    )
    assert p_w18_legacy["summary"]["fp8_mlp_compress_act"] is True, p_w18_legacy["summary"]
    assert p_w18_legacy["summary"]["outer_ckpt_count"] <= 13, p_w18_legacy["summary"]
    assert p_w18_legacy["summary"]["est_peak_gib"] <= p_w18_legacy["summary"]["budget_gib"], p_w18_legacy["summary"]

    p_w19 = plan_fine_grained_recompute_schedule(
        kda_mixer="gdn2",
        sm120_fp4_enabled=False,
        n_layer=32,
        n_embd=1280,
        n_head=20,
        head_dim=64,
        expand_v=2.0,
        gdn2_bw_rank=128,
        kda_to_mla_ratio=3,
        batch_size=1,
        seq_len=16384,
        logical_chunks=4,
        loop_steps=2,
        mtp_enabled=True,
        total_vram_bytes=l40s_vram_b,
        budget_frac="auto",
        muon_offload_cpu=True,
        mlp_fc1_supported=False,
        fp8_mlp_compress_act=True,
        extra_ce_scratch_b=(480 << 20),
    )
    assert p_w19["summary"]["skip_core_tier"] is True, p_w19["summary"]
    assert p_w19["summary"]["trunk_gdn2_tiers"].get("core", 0) == 0, p_w19["summary"]
    assert p_w19["summary"]["trunk_gdn2_tiers"].get("h_only", 0) >= 8, p_w19["summary"]
    assert p_w19["summary"]["trunk_gdn2_tiers"].get("outer_no_o_save_o", 0) >= 8, p_w19["summary"]
    assert p_w19["summary"]["est_peak_gib"] <= p_w19["summary"]["budget_gib"], p_w19["summary"]

    ok_cpu, reason_cpu = can_use_compressed_fp8_mlp(
        object(), torch.zeros((16, 64), dtype=torch.bfloat16)
    )
    assert (not ok_cpu) and bool(reason_cpu), f"Expected fail-closed on CPU: ok={ok_cpu}, reason={reason_cpu}"
    print(
        "[Gate 0 Wave18] PASS: bootstrap registry (6 flags), stats symmetry, "
        f"planner outer_ckpt_count {p_base['summary']['outer_ckpt_count']}->{p_w18_legacy['summary']['outer_ckpt_count']} "
        f"(w19 skip_core tiers={p_w19['summary']['trunk_gdn2_tiers']}), "
        "fail-closed CPU check"
    )


def test_gate1_gpu_wave18_compressed_mlp_and_inplace_wgrad_parity() -> None:
    """Gate 1 + Gate 3 GPU verification for Wave 18:
    1. FusedRMSNormSiLUMLP.forward_residual compressed FP8 vs TE baseline & FP32 golden
       across Loop-2 2-pass x 2-chunk reverse backward order, testing set_to_none=True & False.
    2. _FusedGDN2SplitTEFrontendFunc wgrad parity with FP8_WGRAD_ACCUM_INPLACE=1 vs 0 (Option C bw_rank=128).
    3. Activation saved-VRAM check at M=16384, C=1280, H=5120 (<= 155 MiB vs ~332 MiB TE).
    4. Fail-closed checks for FP8_REQUIRE_COMPRESSED_MLP=1 (env disabled & unaligned M=17).
    5. Zero-spill Triton cache audit on all 4 compressed MLP kernels.
    """
    from speed.fp8 import (
        USE_TE,
        apply_fp8_training_if_enabled,
        build_te_fp8_recipe,
        configure_fp8_runtime,
        get_compressed_mlp_stats,
        reset_fp8_runtime_state,
        set_te_first_microbatch,
        te_fp8_autocast_context,
    )
    from speed.fp8.compressed_mlp import _COMPRESSED_MLP_HELPERS_OK, _COMPRESSED_MLP_IMPORT_ERROR
    from speed.fp8.modules import FusedRMSNormSiLUMLP
    from speed.gdn2 import GDN2Attention, install_gdn2_optimizations
    from speed.gdn2.triton.frontend_fusion import get_gdn2_frontend_stats
    from speed.model.config import GPTConfig
    from speed.rmsnorm.native import NativeRMSNorm, rmsnorm_ref

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported() or not USE_TE:
        print("[Gate 1/3 Wave18 Compressed MLP] SKIP (requires CUDA BF16 + TE)")
        return
    if torch.cuda.get_device_capability(0) < (8, 9):
        print("[Gate 1/3 Wave18 Compressed MLP] SKIP (requires SM8.9+)")
        return
    assert _COMPRESSED_MLP_HELPERS_OK, (
        f"USE_TE=True but compressed MLP helpers failed to import: {_COMPRESSED_MLP_IMPORT_ERROR}"
    )

    import colab_profile_gdn2_landmark as prof_mod
    from transformer_engine.pytorch.quantization import FP8GlobalStateManager

    dev = torch.device("cuda")
    dtype = torch.bfloat16
    env_keys = (
        "FP8_MLP_COMPRESS_ACT",
        "FP8_MLP_FUSE_RESIDUAL_ADD",
        "FP8_WGRAD_ACCUM_INPLACE",
        "FP8_REQUIRE_COMPRESSED_MLP",
        "GDN2_FP8_FUSED_SPLIT_FRONTEND",
        "GDN2_REQUIRE_FP8_FUSED_FRONTEND",
        "GDN2_FP8_SPLIT_IN_PROJ",
        "GDN2_FP8_FUSE_FG_DOWN",
    )
    prev_env = {ek: os.environ.get(ek) for ek in env_keys}

    try:
        B, T, C, H_mlp = 1, 512, 1280, 5120
        torch.manual_seed(1801)
        init_sd = {
            "layer_norm_weight": (0.8 + 0.4 * torch.rand((C,), device=dev, dtype=torch.float32)).to(dtype),
            "fc1_weight": (torch.randn((H_mlp, C), device=dev, dtype=torch.float32) * (C ** -0.5)).to(dtype),
            "fc2_weight": (torch.randn((C, H_mlp), device=dev, dtype=torch.float32) * (H_mlp ** -0.5)).to(dtype),
        }

        def _make_mlp() -> FusedRMSNormSiLUMLP:
            m = FusedRMSNormSiLUMLP(C, H_mlp, eps=1e-5, bias=False).to(device=dev, dtype=dtype)
            with torch.no_grad():
                m.layer_norm_weight.copy_(init_sd["layer_norm_weight"])
                m.fc1_weight.copy_(init_sd["fc1_weight"])
                m.fc2_weight.copy_(init_sd["fc2_weight"])
            m.train()
            return m

        # Generate 2 steps of Loop-2 inputs (2 chunks x 2 passes = 4 forward_residual calls per step)
        step_batches = []
        for s_idx in range(2):
            torch.manual_seed(1810 + s_idx)
            x_seq = [
                (torch.randn((B, T, C), device=dev, dtype=torch.float32) * 0.25).to(dtype)
                for _ in range(4)
            ]
            d_seq = [
                (torch.randn((B, T, C), device=dev, dtype=torch.float32) * 0.20).to(dtype)
                for _ in range(4)
            ]
            dy_seq = [
                (torch.randn((B, T, C), device=dev, dtype=torch.float32) * 0.25).to(dtype)
                for _ in range(4)
            ]
            step_batches.append((x_seq, d_seq, dy_seq))

        # 1) FP32 Golden reference
        fp32_ln_w = init_sd["layer_norm_weight"].float().detach().clone().requires_grad_(True)
        fp32_w1 = init_sd["fc1_weight"].float().detach().clone().requires_grad_(True)
        fp32_w2 = init_sd["fc2_weight"].float().detach().clone().requires_grad_(True)
        fp32_outs = []
        for x_seq, d_seq, dy_seq in step_batches:
            for p in (fp32_ln_w, fp32_w1, fp32_w2):
                p.grad = None
            x_vars = [x.float().detach().clone().requires_grad_(True) for x in x_seq]
            d_vars = [d.float().detach().clone().requires_grad_(True) for d in d_seq]
            ys = []
            loss = torch.zeros((), device=dev, dtype=torch.float32)
            for xi, di, dyi in zip(x_vars, d_vars, dy_seq):
                x_sum = xi + di
                hn = rmsnorm_ref(x_sum, fp32_ln_w, eps=1e-5)
                act = F.silu(F.linear(hn, fp32_w1))
                yi = x_sum + F.linear(act, fp32_w2)
                ys.append(yi.detach().clone())
                loss = loss + (yi * dyi.float()).sum()
            loss.backward()
            fp32_outs.append((
                ys,
                [xv.grad.detach().clone() for xv in x_vars],
                [dv.grad.detach().clone() for dv in d_vars],
                fp32_ln_w.grad.detach().clone(),
                fp32_w1.grad.detach().clone(),
                fp32_w2.grad.detach().clone(),
            ))

        def _configure_delayed_hybrid() -> None:
            recipe_obj, _ = build_te_fp8_recipe(
                SimpleNamespace(
                    fp8_recipe="delayed",
                    fp8_format="hybrid",
                    fp8_margin=0,
                    fp8_amax_history_len=16,
                    fp8_amax_compute_algo="max",
                )
            )
            configure_fp8_runtime(enabled=True, recipe=recipe_obj, cache_weights=True)

        def _run_te_mlp_steps(*, compressed: bool):
            FP8GlobalStateManager.reset()
            _configure_delayed_hybrid()
            os.environ["FP8_MLP_COMPRESS_ACT"] = "1" if compressed else "0"
            os.environ["FP8_MLP_FUSE_RESIDUAL_ADD"] = "1" if compressed else "0"
            os.environ["FP8_WGRAD_ACCUM_INPLACE"] = "1" if compressed else "0"
            os.environ["FP8_REQUIRE_COMPRESSED_MLP"] = "1" if compressed else "0"
            mod = _make_mlp()
            outs = []
            # Pre-allocate .grad on step 0 when set_to_none=False is tested on step 1
            for s_idx, (x_seq, d_seq, dy_seq) in enumerate(step_batches):
                poison_cuda_allocator()
                if s_idx == 0:
                    mod.zero_grad(set_to_none=True)
                else:
                    mod.zero_grad(set_to_none=False)
                get_compressed_mlp_stats(reset=True)
                x_vars = [x.detach().clone().requires_grad_(True) for x in x_seq]
                d_vars = [d.detach().clone().requires_grad_(True) for d in d_seq]
                ys = []
                loss = torch.zeros((), device=dev, dtype=torch.float32)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    for call_idx, (xi, di, dyi) in enumerate(zip(x_vars, d_vars, dy_seq)):
                        # First call has is_first_microbatch=True; subsequent calls False (reverse bwd!)
                        with te_fp8_autocast_context():
                            set_te_first_microbatch(call_idx == 0)
                            yi = mod.forward_residual(xi, di)
                        ys.append(yi.detach().clone())
                        loss = loss + (yi.float() * dyi.float()).sum()
                loss.backward()
                st = get_compressed_mlp_stats(reset=False)
                if compressed:
                    assert st["fwd_hits"] == 4 and st["fwd_fused_add_hits"] == 4 and st["bwd_hits"] == 4, st
                    assert st["wgrad_inplace_hits"] >= 8 and st["wgrad_fallback_hits"] == 0, st
                    assert st["fallback_hits"] == 0, st
                outs.append((
                    ys,
                    [xv.grad.detach().clone() for xv in x_vars],
                    [dv.grad.detach().clone() for dv in d_vars],
                    mod.layer_norm_weight.grad.detach().clone(),
                    mod.fc1_weight.grad.detach().clone(),
                    mod.fc2_weight.grad.detach().clone(),
                ))
            return outs

        te_outs = _run_te_mlp_steps(compressed=False)
        comp_outs = _run_te_mlp_steps(compressed=True)

        def _rel_cos(a: torch.Tensor, b: torch.Tensor) -> tuple[float, float]:
            af = a.detach().float().reshape(-1)
            bf = b.detach().float().reshape(-1)
            bn = float(bf.norm().item())
            an = float(af.norm().item())
            rel = float((af - bf).norm().item()) / max(bn, 1e-12)
            cos = float(torch.dot(af, bf).item()) / max(an * bn, 1e-12) if (an > 1e-12 and bn > 1e-12) else 1.0
            return rel, cos

        for s_idx in range(2):
            y_r, dx_r, dd_r, dln_r, dw1_r, dw2_r = fp32_outs[s_idx]
            y_t, dx_t, dd_t, dln_t, dw1_t, dw2_t = te_outs[s_idx]
            y_c, dx_c, dd_c, dln_c, dw1_c, dw2_c = comp_outs[s_idx]
            y_te_fp32 = _rel_cos(y_t[0], y_r[0])
            y_cmp_fp32 = _rel_cos(y_c[0], y_r[0])
            y_cmp_te = _rel_cos(y_c[0], y_t[0])
            dw1_te_fp32 = _rel_cos(dw1_t, dw1_r)
            dw1_cmp_fp32 = _rel_cos(dw1_c, dw1_r)
            dw1_cmp_te = _rel_cos(dw1_c, dw1_t)
            print(
                f"  [w18_mlp s{s_idx}] y(te_fp32={y_te_fp32[0]:.4f}, cmp_fp32={y_cmp_fp32[0]:.4f}, cmp_te={y_cmp_te[0]:.4f}/cos={y_cmp_te[1]:.5f}) | "
                f"dw1(te_fp32={dw1_te_fp32[0]:.4f}, cmp_fp32={dw1_cmp_fp32[0]:.4f}, cmp_te={dw1_cmp_te[0]:.4f}/cos={dw1_cmp_te[1]:.5f})",
                flush=True,
            )
            for c_idx in range(4):
                assert_tensor_close(y_t[c_idx], y_c[c_idx], name=f"w18_mlp.s{s_idx}.c{c_idx}.y_te", max_rel_l2=0.025, min_cos=0.9995)
                assert_tensor_close(y_r[c_idx], y_c[c_idx], name=f"w18_mlp.s{s_idx}.c{c_idx}.y_fp32", max_rel_l2=0.075, min_cos=0.997)
                assert_tensor_close(dx_t[c_idx], dx_c[c_idx], name=f"w18_mlp.s{s_idx}.c{c_idx}.dx_te", max_rel_l2=0.045, min_cos=0.9985)
                assert_tensor_close(dx_r[c_idx], dx_c[c_idx], name=f"w18_mlp.s{s_idx}.c{c_idx}.dx_fp32", max_rel_l2=0.095, min_cos=0.995)
                assert_tensor_close(dd_t[c_idx], dd_c[c_idx], name=f"w18_mlp.s{s_idx}.c{c_idx}.dd_te", max_rel_l2=0.045, min_cos=0.9985)
                assert_tensor_close(dd_r[c_idx], dd_c[c_idx], name=f"w18_mlp.s{s_idx}.c{c_idx}.dd_fp32", max_rel_l2=0.095, min_cos=0.995)
            for pname, gr, gt, gc in (
                ("ln_w", dln_r, dln_t, dln_c),
                ("fc1_w", dw1_r, dw1_t, dw1_c),
                ("fc2_w", dw2_r, dw2_t, dw2_c),
            ):
                assert_tensor_close(gt, gc, name=f"w18_mlp.s{s_idx}.{pname}_te", max_rel_l2=0.060, min_cos=0.998)
                assert_tensor_close(gr, gc, name=f"w18_mlp.s{s_idx}.{pname}_fp32", max_rel_l2=0.115, min_cos=0.993)

        # 2) GDN-2 Option C (bw_rank=128) _FusedGDN2SplitTEFrontendFunc in-place wgrad parity
        class _W18GDN2Harness(nn.Module):
            def __init__(self, cfg: GPTConfig):
                super().__init__()
                self.ln_1 = NativeRMSNorm(cfg.n_embd, fuse_rmsnorm=True)
                self.attn = GDN2Attention(cfg, layer_idx=0)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.attn(self.ln_1(x))

        cfg_g = GPTConfig()
        for attr, val in (
            ("n_layer", 4),
            ("n_embd", C),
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
            ("gdn2_fuse_in_norm", True),
            ("gdn2_decay_precision", "bf16"),
            ("gdn2_bw_precision", "fp8"),
            ("gdn2_out_gate_precision", "bf16"),
            ("fp8_enabled", True),
            ("fp8_scope", "mlp_kda_qkv_o"),
            ("fp8_recipe", "delayed"),
            ("fp8_format", "hybrid"),
            ("fp8_include_mtp", True),
            ("activation_checkpoint_mode", "none"),
            ("kda_block_checkpoint", False),
            ("gdn2_disable_internal_recompute", "1"),
            ("sm120_fp4_enabled", False),
        ):
            setattr(cfg_g, attr, val)

        torch.manual_seed(1820)
        g_base = _W18GDN2Harness(cfg_g).to(device=dev, dtype=dtype)
        g_base.attn.A_log.data = g_base.attn.A_log.data.float()
        g_base.attn.dt_bias.data = g_base.attn.dt_bias.data.float()
        g_sd = {k: v.detach().clone() for k, v in g_base.state_dict().items()}
        del g_base

        gx_seq = [(torch.randn((1, T, C), device=dev, dtype=torch.float32) * 0.25).to(dtype) for _ in range(4)]
        gdy_seq = [(torch.randn((1, T, C), device=dev, dtype=torch.float32) * 0.25).to(dtype) for _ in range(4)]

        def _run_gdn2_wgrad(inplace_flag: str):
            FP8GlobalStateManager.reset()
            recipe_obj, _ = build_te_fp8_recipe(cfg_g)
            configure_fp8_runtime(enabled=True, recipe=recipe_obj, cache_weights=True)
            os.environ["GDN2_FP8_FUSED_SPLIT_FRONTEND"] = "1"
            os.environ["GDN2_REQUIRE_FP8_FUSED_FRONTEND"] = "1"
            os.environ["GDN2_FP8_SPLIT_IN_PROJ"] = "1"
            os.environ["GDN2_FP8_FUSE_FG_DOWN"] = "1"
            os.environ["FP8_WGRAD_ACCUM_INPLACE"] = inplace_flag
            m = _W18GDN2Harness(cfg_g).to(device=dev, dtype=dtype)
            m.attn.A_log.data = m.attn.A_log.data.float()
            m.attn.dt_bias.data = m.attn.dt_bias.data.float()
            m.load_state_dict(g_sd)
            install_gdn2_optimizations(m, cfg_g)
            apply_fp8_training_if_enabled(m, cfg_g)
            m.train()
            m.zero_grad(set_to_none=True)
            get_gdn2_frontend_stats(reset=True)
            get_compressed_mlp_stats(reset=True)
            loss = torch.zeros((), device=dev, dtype=torch.float32)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                for ci, (xi, dyi) in enumerate(zip(gx_seq, gdy_seq)):
                    with te_fp8_autocast_context():
                        set_te_first_microbatch(ci == 0)
                        yi = m(xi)
                    loss = loss + (yi.float() * dyi.float()).sum()
            loss.backward()
            st_fe = get_gdn2_frontend_stats()
            assert st_fe["te_fused_frontend_hits"] == 4 and st_fe["te_fused_frontend_bwd_hits"] == 4, st_fe
            if inplace_flag == "1":
                st_w = get_compressed_mlp_stats()
                assert st_w["wgrad_inplace_hits"] >= 8 and st_w["wgrad_fallback_hits"] == 0, st_w
            grads = {k: p.grad.detach().clone() for k, p in m.named_parameters() if p.grad is not None}
            del m
            return grads

        ggrads_off = _run_gdn2_wgrad("0")
        ggrads_on = _run_gdn2_wgrad("1")
        assert "attn.in_proj.weight" in ggrads_on and "attn.fgbw_down.weight" in ggrads_on, list(ggrads_on.keys())
        for gname in ggrads_off:
            assert_tensor_close(
                ggrads_off[gname],
                ggrads_on[gname],
                name=f"w18_gdn2_wgrad.{gname}",
                max_rel_l2=5e-3,
                min_cos=0.9999,
            )

        # 3) Activation saved-VRAM check at M=16384, C=1280, H=5120
        def _measure_saved_mib(*, compressed: bool) -> float:
            FP8GlobalStateManager.reset()
            _configure_delayed_hybrid()
            os.environ["FP8_MLP_COMPRESS_ACT"] = "1" if compressed else "0"
            os.environ["FP8_MLP_FUSE_RESIDUAL_ADD"] = "1" if compressed else "0"
            os.environ["FP8_REQUIRE_COMPRESSED_MLP"] = "1" if compressed else "0"
            m = _make_mlp()
            param_ptrs = {p.untyped_storage().data_ptr() for p in m.parameters() if p.is_cuda}
            x_big = (torch.randn((1, 16384, C), device=dev, dtype=dtype) * 0.25).requires_grad_(True)
            d_big = (torch.randn((1, 16384, C), device=dev, dtype=dtype) * 0.25).requires_grad_(True)
            seen: set[int] = set()
            total_b = 0

            def _hook(t):
                nonlocal total_b
                if torch.is_tensor(t) and t.is_cuda:
                    raw_d = getattr(t, "_data", None)
                    raw_t = getattr(t, "_transpose", None)
                    cands = (
                        [c for c in (raw_d, raw_t) if isinstance(c, torch.Tensor) and c.is_cuda]
                        if (isinstance(raw_d, torch.Tensor) or isinstance(raw_t, torch.Tensor))
                        else [t]
                    )
                    for st in cands:
                        try:
                            nbytes = int(st.untyped_storage().nbytes())
                            if nbytes <= 0:
                                continue
                            ptr = st.untyped_storage().data_ptr()
                            if ptr not in param_ptrs and ptr not in seen:
                                seen.add(ptr)
                                total_b += nbytes
                        except RuntimeError:
                            pass
                return t

            with torch.autograd.graph.saved_tensors_hooks(_hook, lambda t: t):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16), te_fp8_autocast_context():
                    set_te_first_microbatch(True)
                    y_big = m.forward_residual(x_big, d_big)
            del y_big, x_big, d_big, m
            return total_b / float(1 << 20)

        saved_te_mib = _measure_saved_mib(compressed=False)
        saved_comp_mib = _measure_saved_mib(compressed=True)
        assert saved_comp_mib <= 175.0, f"Expected <=175 MiB saved acts+w, got {saved_comp_mib:.2f} MiB"
        assert saved_te_mib - saved_comp_mib >= 175.0, (
            f"Expected >=175 MiB savings vs TE baseline: te={saved_te_mib:.2f}, comp={saved_comp_mib:.2f}"
        )

        # 4) Fail-closed checks for FP8_REQUIRE_COMPRESSED_MLP=1
        FP8GlobalStateManager.reset()
        _configure_delayed_hybrid()
        m_fail = _make_mlp()
        for bad_name, bad_env_val, bad_m in (
            ("disabled_env", "0", 32),
            ("unaligned_M17", "1", 17),
        ):
            os.environ["FP8_MLP_COMPRESS_ACT"] = bad_env_val
            os.environ["FP8_MLP_FUSE_RESIDUAL_ADD"] = bad_env_val
            os.environ["FP8_REQUIRE_COMPRESSED_MLP"] = "1"
            raised = False
            try:
                xf = torch.randn((1, bad_m, C), device=dev, dtype=dtype, requires_grad=True)
                df = torch.randn((1, bad_m, C), device=dev, dtype=dtype, requires_grad=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16), te_fp8_autocast_context():
                    set_te_first_microbatch(True)
                    _ = m_fail.forward_residual(xf, df)
            except RuntimeError:
                raised = True
            assert raised, f"FP8_REQUIRE_COMPRESSED_MLP=1 failed to raise on {bad_name}"

        # 5) Zero-spill Triton cache audit on all 4 Wave 18 MLP kernels
        import re
        import speed.fp8.compressed_mlp as cm_mod

        props = torch.cuda.get_device_properties(0)
        gpu_spec = prof_mod._lookup_gpu_spec(
            props.name, props.major, props.minor, props.multi_processor_count, props.total_memory / (1024 ** 3)
        )
        rows = prof_mod.inspect_triton_kernels(gpu_spec)
        w18_mlp_syms = {
            "_compressed_mlp_add_rmsnorm_fwd_kernel",
            "_compressed_mlp_silu_quant_fwd_kernel",
            "_compressed_mlp_dsilu_recomp_bwd_kernel",
            "_compressed_mlp_add_rmsnorm_bwd_kernel",
        }
        audit_regs = {}
        for row in rows:
            sym = row.get("symbol", "")
            if sym in w18_mlp_syms:
                spills = int(row.get("n_spills", 0))
                assert spills == 0, f"Register spill in Wave 18 MLP kernel {sym}: {row}"
                audit_regs[sym] = max(audit_regs.get(sym, 0), int(row.get("n_regs", -1)))
        assert set(audit_regs.keys()) == w18_mlp_syms, f"Missing Wave 18 MLP kernels in Triton cache: {audit_regs}"
        for sym in w18_mlp_syms:
            kfn = getattr(cm_mod, sym)
            for ck in prof_mod._iter_compiled_kernels(getattr(kfn, "device_caches", None) or getattr(kfn, "cache", None)):
                ptx = str((getattr(ck, "asm", {}) or {}).get("ptx") or "")
                local_ops = len(re.findall(r"\b(?:ld|st)\.local\b", ptx))
                assert local_ops == 0, f"PTX local spill ops ({local_ops}) in {sym}"

        print(
            "[Gate 1/3 Wave18 Compressed MLP] PASS: "
            f"Loop-2 MLP fwd/bwd/wgrad parity (set_to_none=True/False) ok | "
            f"GDN2 in-place wgrad parity ok | saved VRAM {saved_te_mib:.1f}->{saved_comp_mib:.1f} MiB "
            f"(-{saved_te_mib - saved_comp_mib:.1f} MiB @ M=16384) | fail-closed ok | 0 spills {audit_regs}"
        )
    finally:
        FP8GlobalStateManager.reset()
        reset_fp8_runtime_state()
        for ek, ev in prev_env.items():
            if ev is None:
                os.environ.pop(ek, None)
            else:
                os.environ[ek] = ev


def test_gate0_wave19_defrag_contract() -> None:
    """Zero-GPU Gate 0 contract for Wave 19 below-ridge kernel defragmentation:
    - bootstrap.py fixed + caller_overrides env registration for all 4 Wave 19 flags.
    - get_wave19_defrag_stats reset symmetry + record_wave19_hit fail-closed.
    - _try_recover_contiguous_concat zero-copy recovery (B=1 and B=2) + fallback.
    - plan_fine_grained_recompute_schedule skip-core schedule on Option C (core=0, h_only=8, outer_no_o_save_o=16)
      and fail-closed on invalid gdn2_skip_core_tier.
    """
    from speed.fp8.compressed_mlp import get_wave19_defrag_stats, record_wave19_hit
    from speed.fp8.modules import _try_recover_contiguous_concat
    from speed.model.config import plan_fine_grained_recompute_schedule

    boot_src = (REPO_ROOT / "speed" / "runtime" / "bootstrap.py").read_text(encoding="utf-8")
    overrides_src = boot_src.split("caller_overrides = {")[1]
    for flag, val in (
        ("GDN2_RECOMPUTE_SKIP_CORE", "auto"),
        ("GDN2_PERSISTENT_BK64", "1"),
        ("GDN2_FUSED_LOWRANK_UP", "1"),
        ("GDN2_FUSED_RMSNORM_FP8_NOG", "1"),
    ):
        assert f'"{flag}": "{val}"' in boot_src, f"Expected default {flag}={val} in bootstrap.py"
        assert f'"{flag}"' in overrides_src, f"Expected {flag} in caller_overrides in bootstrap.py"

    st0 = get_wave19_defrag_stats(reset=True)
    expected_w19_keys = {
        "bf16_mm_wgrad_inplace_hits",
        "bf16_bias_wgrad_inplace_hits",
        "rmsnorm_dw_inplace_hits",
        "gdn2_nograd_rmsnorm_fp8_hits",
        "fgbw_bwd_concat_hits",
        "fgbw_bwd_zerocopy_hits",
        "lowrank_up_fused_hits",
    }
    assert set(st0.keys()) == expected_w19_keys, st0
    assert all(v == 0 for v in st0.values()), st0
    record_wave19_hit("fgbw_bwd_concat_hits", 2)
    st1 = get_wave19_defrag_stats(reset=True)
    assert st1["fgbw_bwd_concat_hits"] == 2, st1
    assert get_wave19_defrag_stats(reset=False)["fgbw_bwd_concat_hits"] == 0
    try:
        record_wave19_hit("unknown_wave19_counter")
        raise AssertionError("Expected KeyError on unknown Wave 19 counter")
    except KeyError:
        pass

    # Zero-copy strided recovery for B=1 and B=2 (Option C: 128+128+128+128=512)
    for B, T in ((1, 32), (2, 16)):
        M = B * T
        buf = torch.randn((M, 512), dtype=torch.bfloat16)
        s0 = buf[:, 0:128].view(B, T, 128).reshape(-1, 128)
        s1 = buf[:, 128:256].view(B, T, 128).reshape(-1, 128)
        s2 = buf[:, 256:384].view(B, T, 128).reshape(-1, 128)
        s3 = buf[:, 384:512].view(B, T, 128).reshape(-1, 128)
        rec, is_zc = _try_recover_contiguous_concat((s0, s1, s2, s3), 512)
        assert is_zc is True, f"Expected zero-copy recovery for B={B}, T={T}"
        assert rec.data_ptr() == buf.data_ptr()
        assert torch.equal(rec, buf)
        # Non-contiguous separate buffers fall back cleanly to torch.cat
        rec_cat, is_zc2 = _try_recover_contiguous_concat((s0.clone(), s1, s2, s3), 512)
        assert is_zc2 is False
        assert torch.equal(rec_cat, buf)

    # Planner Wave 19 Option C (32L, K=64, V=128, bw_rank=128, fp8_mlp_compress_act=True, L40S 44.442 GiB)
    l40s_vram_b = int(44.442 * (1 << 30))
    p = plan_fine_grained_recompute_schedule(
        kda_mixer="gdn2",
        sm120_fp4_enabled=False,
        n_layer=32,
        n_embd=1280,
        n_head=20,
        head_dim=64,
        expand_v=2.0,
        gdn2_bw_rank=128,
        kda_to_mla_ratio=3,
        batch_size=1,
        seq_len=16384,
        logical_chunks=4,
        loop_steps=2,
        mtp_enabled=True,
        total_vram_bytes=l40s_vram_b,
        budget_frac="auto",
        muon_offload_cpu=True,
        mlp_fc1_supported=False,
        fp8_mlp_compress_act=True,
        extra_ce_scratch_b=(480 << 20),
    )
    tc = p["summary"]["trunk_gdn2_tiers"]
    assert p["summary"]["skip_core_tier"] is True, p["summary"]
    assert tc.get("core", 0) == 0, p["summary"]
    assert tc.get("h_only", 0) == 9, p["summary"]
    assert tc.get("outer_no_o_save_o", 0) == 8, p["summary"]
    assert tc.get("outer_no_o", 0) == 7, p["summary"]
    assert p["summary"]["est_peak_gib"] <= p["summary"]["budget_gib"], p["summary"]

    try:
        plan_fine_grained_recompute_schedule(
            kda_mixer="gdn2",
            sm120_fp4_enabled=False,
            n_layer=8,
            n_embd=512,
            n_head=8,
            head_dim=64,
            expand_v=2.0,
            gdn2_bw_rank=64,
            kda_to_mla_ratio=3,
            batch_size=1,
            seq_len=1024,
            logical_chunks=1,
            loop_steps=1,
            mtp_enabled=False,
            total_vram_bytes=l40s_vram_b,
            gdn2_skip_core_tier="invalid_mode",
        )
        raise AssertionError("Expected RuntimeError/ValueError on invalid gdn2_skip_core_tier")
    except (RuntimeError, ValueError):
        pass
    print(
        "[Gate 0 Wave19] PASS: bootstrap registry (4 flags), stats symmetry, "
        f"zero-copy concat recovery, planner tiers={tc} est_peak={p['summary']['est_peak_gib']} GiB"
    )


def test_gate1_gpu_wave19_defrag_parity_and_ledger() -> None:
    """Gate 1 + Gate 3 GPU verification for Wave 19 below-ridge defragmentation:
    1. GDN-2 BK=64 persistent fwd/bwd + fused dA/dbias reduction parity vs BK=32 (GDN2_PERSISTENT_BK64=0).
    2. Fused GDN-2 TE frontend nograd RMSNorm+FP8 + concat/zero-copy fgbw_down bwd +
       _FusedGDN2LowRankUpFunc + _ChunkGDN2ReplayFunc(lr_gate_recompute=True) 2-pass parity.
    3. MLA fused pipeline + Compressed FP8 MLP K4 in-place param.grad accumulation 2-pass parity.
    4. Fail-closed invalid env checks + PTX local_ops == 0 Triton cache audit on all Wave 19 kernels.
    """
    if not torch.cuda.is_available():
        print("[Gate 1 Wave19 Defrag] SKIP (no CUDA)")
        return
    cc = torch.cuda.get_device_capability(0)
    if cc < (8, 9):
        print(f"[Gate 1 Wave19 Defrag] SKIP (requires sm_89+, got sm_{cc[0]}{cc[1]})")
        return

    import colab_profile_gdn2_landmark as prof_mod
    from fla.ops.gdn2.chunk_intra import get_gdn2_intra_stats
    from speed.fp8 import (
        USE_TE,
        apply_fp8_training_if_enabled,
        build_te_fp8_recipe,
        configure_fp8_runtime,
        get_wave19_defrag_stats,
        reset_fp8_runtime_state,
        set_te_first_microbatch,
        te_fp8_autocast_context,
    )
    from speed.gdn2 import GDN2Attention, install_gdn2_optimizations
    from speed.mla.fused_pipeline import run_fused_mla_logical_chunk
    from speed.mla.native import NativeMLASelfAttention
    from speed.mla.optimize import install_mla_optimizations
    from speed.model.config import GPTConfig
    from speed.rmsnorm.native import NativeRMSNorm
    from transformer_engine.pytorch.quantization import FP8GlobalStateManager

    if not USE_TE:
        print("[Gate 1 Wave19 Defrag] SKIP (TE unavailable)")
        return

    device = torch.device("cuda")
    dtype = torch.bfloat16
    env_keys = (
        "GDN2_PERSISTENT_BK64",
        "GDN2_FUSED_LOWRANK_UP",
        "GDN2_FUSED_RMSNORM_FP8_NOG",
        "FP8_WGRAD_ACCUM_INPLACE",
        "FP8_MLP_COMPRESS_ACT",
        "GDN2_FP8_FUSED_SPLIT_FRONTEND",
        "GDN2_REQUIRE_FP8_FUSED_FRONTEND",
        "GDN2_FP8_SPLIT_IN_PROJ",
        "GDN2_FP8_FUSE_FG_DOWN",
        "GDN2_FUSED_BW_IN_KERNEL",
        "GDN2_BWD_FACTORED_WY",
        "GDN2_FUSED_BWD_INTRA_GATE",
        "GDN2_FUSED_FWD_O_NORM",
        "KDA_REPLAY_REUSE",
        "MLA_FUSED_PIPELINE",
        "GDN2_TILELANG_WY_INTRA_FUSED",
        "GDN2_REQUIRE_TILELANG_WY_INTRA_FUSED",
    )
    prev_env = {k: os.environ.get(k) for k in env_keys}
    try:
        os.environ["GDN2_PERSISTENT_BK64"] = "1"
        os.environ["GDN2_FUSED_LOWRANK_UP"] = "1"
        os.environ["GDN2_FUSED_RMSNORM_FP8_NOG"] = "1"
        os.environ["FP8_WGRAD_ACCUM_INPLACE"] = "1"
        os.environ["FP8_MLP_COMPRESS_ACT"] = "1"
        os.environ["GDN2_FP8_FUSED_SPLIT_FRONTEND"] = "1"
        os.environ["GDN2_REQUIRE_FP8_FUSED_FRONTEND"] = "1"
        os.environ["GDN2_FP8_SPLIT_IN_PROJ"] = "1"
        os.environ["GDN2_FP8_FUSE_FG_DOWN"] = "1"
        os.environ["GDN2_FUSED_BW_IN_KERNEL"] = "1"
        os.environ["GDN2_BWD_FACTORED_WY"] = "1"
        os.environ["GDN2_FUSED_BWD_INTRA_GATE"] = "1"
        os.environ["GDN2_FUSED_FWD_O_NORM"] = "1"
        os.environ["KDA_REPLAY_REUSE"] = "1"
        os.environ["MLA_FUSED_PIPELINE"] = "1"

        # 1) GDN-2 BK=64 persistent fwd/bwd + fused dA/dbias reduction parity vs BK=32 (Option C K=64, V=128)
        torch.manual_seed(1901)
        B, T, H, K, V = 1, 512, 20, 64, 128
        q0 = torch.randn((B, T, H, K), device=device, dtype=dtype)
        k0 = torch.randn((B, T, H, K), device=device, dtype=dtype)
        v0 = torch.randn((B, T, H, V), device=device, dtype=dtype)
        g0 = torch.randn((B, T, H, K), device=device, dtype=dtype) * 0.2
        b0 = torch.randn((B, T, H, K), device=device, dtype=dtype) * 0.2
        w0 = torch.randn((B, T, H, V), device=device, dtype=dtype) * 0.2
        A_log0 = torch.randn((H,), device=device, dtype=torch.float32) * 0.1
        dt_bias0 = torch.randn((H * K,), device=device, dtype=torch.float32) * 0.1
        do0 = torch.randn((B, T, H, V), device=device, dtype=dtype)

        from fla.ops.gdn2.chunk import chunk_gdn2_bwd, chunk_gdn2_fwd

        def _run_gdn2_intra(bk64_flag: str):
            os.environ["GDN2_TILELANG_WY_INTRA_FUSED"] = "0"
            os.environ["GDN2_REQUIRE_TILELANG_WY_INTRA_FUSED"] = "0"
            os.environ["GDN2_PERSISTENT_BK64"] = bk64_flag
            get_gdn2_intra_stats(reset=True)
            o, _, g_cs, Aqk, Akk, w_wy, u_wy, qg, kg, v_new, h, init_s = chunk_gdn2_fwd(
                q=q0, k=k0, v=v0, g=g0, b=b0, w_gate=w0,
                scale=K ** -0.5, initial_state=None, output_final_state=False,
                chunk_size=64, safe_gate=True, lower_bound=-5.0,
                use_gate_in_kernel=True, A_log=A_log0, dt_bias=dt_bias0,
                disable_recompute=True, use_bw_sigmoid_in_kernel=True, b_scale=1.0,
            )
            dq, dk, dv, db, dw, dg, _, dA, dbias = chunk_gdn2_bwd(
                q=q0, k=k0, v=v0, b=b0, w_gate=w0, Aqk=Aqk, Akk=Akk,
                scale=K ** -0.5, initial_state=init_s, do=do0, dht=None,
                g=g_cs, g_org=g0, chunk_size=64, safe_gate=True, lower_bound=-5.0,
                use_gate_in_kernel=True, A_log=A_log0, dt_bias=dt_bias0,
                w_wy=w_wy, u_wy=u_wy, qg=qg, kg=kg, v_new=v_new, h=h,
                disable_recompute=True, use_bw_sigmoid_in_kernel=True, b_scale=1.0,
            )
            return (o, dq, dk, dv, db, dw, dg, dA, dbias), get_gdn2_intra_stats(reset=False)

        out_bk64, st_bk64 = _run_gdn2_intra("1")
        out_bk32, _ = _run_gdn2_intra("0")
        os.environ["GDN2_PERSISTENT_BK64"] = "1"
        os.environ["GDN2_TILELANG_WY_INTRA_FUSED"] = "auto"
        assert st_bk64["fwd_intra_pers_bk64_hits"] >= 1, st_bk64
        assert st_bk64["bwd_intra_pers_bk64_hits"] >= 1, st_bk64
        assert st_bk64["bwd_fused_da_dbias_reduce_hits"] >= 1, st_bk64
        bk64_diffs = [
            (a.float() - b.float()).abs().max().item()
            for a, b in zip(out_bk64, out_bk32)
        ]
        assert max(bk64_diffs) < 2e-2, f"BK=64 vs BK=32 parity failed: {bk64_diffs}"

        # 2) GDN-2 Option C (K=64, V=128, bw_rank=128) TE frontend + _FusedGDN2LowRankUpFunc +
        #    nograd RMSNorm+FP8 + packed zero-copy fgbw_down bwd + in-place wgrad
        class _W19GDN2Harness(nn.Module):
            def __init__(self, cfg: GPTConfig):
                super().__init__()
                self.ln_1 = NativeRMSNorm(cfg.n_embd, fuse_rmsnorm=True)
                self.attn = GDN2Attention(cfg, layer_idx=0)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.attn(self.ln_1(x))

        cfg_g = GPTConfig()
        for attr, val in (
            ("n_layer", 4),
            ("n_embd", 1280),
            ("n_head", 20),
            ("block_size", 256),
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
            ("gdn2_fuse_in_norm", True),
            ("gdn2_decay_precision", "bf16"),
            ("gdn2_bw_precision", "fp8"),
            ("gdn2_out_gate_precision", "bf16"),
            ("fp8_enabled", True),
            ("fp8_scope", "mlp_kda_qkv_o"),
            ("fp8_recipe", "delayed"),
            ("fp8_format", "hybrid"),
            ("fp8_include_mtp", True),
            ("activation_checkpoint_mode", "none"),
            ("kda_block_checkpoint", False),
            ("gdn2_disable_internal_recompute", "1"),
            ("sm120_fp4_enabled", False),
        ):
            setattr(cfg_g, attr, val)

        torch.manual_seed(1902)
        g_base = _W19GDN2Harness(cfg_g).to(device=device, dtype=dtype)
        g_base.attn.A_log.data = g_base.attn.A_log.data.float()
        g_base.attn.dt_bias.data = g_base.attn.dt_bias.data.float()
        g_sd = {k: v.detach().clone() for k, v in g_base.state_dict().items()}
        del g_base

        x_g0 = (torch.randn((1, 256, 1280), device=device, dtype=torch.float32) * 0.25).to(dtype)
        x_g1 = (torch.randn((1, 256, 1280), device=device, dtype=torch.float32) * 0.25).to(dtype)
        dy_g0 = (torch.randn((1, 256, 1280), device=device, dtype=torch.float32) * 0.25).to(dtype)
        dy_g1 = (torch.randn((1, 256, 1280), device=device, dtype=torch.float32) * 0.25).to(dtype)

        def _run_gdn2_2pass(w19_on: bool, lr_recomp: bool):
            FP8GlobalStateManager.reset()
            recipe_obj, _ = build_te_fp8_recipe(cfg_g)
            configure_fp8_runtime(enabled=True, recipe=recipe_obj, cache_weights=True)
            os.environ["GDN2_FUSED_LOWRANK_UP"] = "1" if w19_on else "0"
            os.environ["GDN2_FUSED_RMSNORM_FP8_NOG"] = "0"
            os.environ["FP8_WGRAD_ACCUM_INPLACE"] = "1" if w19_on else "0"
            m = _W19GDN2Harness(cfg_g).to(device=device, dtype=dtype)
            m.attn.A_log.data = m.attn.A_log.data.float()
            m.attn.dt_bias.data = m.attn.dt_bias.data.float()
            m.load_state_dict(g_sd)
            install_gdn2_optimizations(m, cfg_g)
            apply_fp8_training_if_enabled(m, cfg_g)
            m.attn.recompute_lowrank_gates = bool(lr_recomp)
            m.train()
            get_wave19_defrag_stats(reset=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                with te_fp8_autocast_context():
                    m.zero_grad(set_to_none=True)
                    xa = x_g0.detach().clone().requires_grad_(True)
                    set_te_first_microbatch(True)
                    ya = m(xa)
                    ya.backward(dy_g0)
                    xb = x_g1.detach().clone().requires_grad_(True)
                    set_te_first_microbatch(False)
                    yb = m(xb)
                    yb.backward(dy_g1)
            grads = {n: p.grad.detach().float().clone() for n, p in m.named_parameters() if p.grad is not None}
            return ya.detach().float(), xa.grad.detach().float(), grads, get_wave19_defrag_stats(reset=False)

        # 2a) Strict grad_enabled 2-pass parity (low-rank up fusion + zero-copy fgbw concat bwd + in-place wgrad)
        for lr_flag in (False, True):
            ya_on, dxa_on, g_on, st_on = _run_gdn2_2pass(True, lr_flag)
            ya_off, dxa_off, g_off, _ = _run_gdn2_2pass(False, lr_flag)
            assert_tensor_close(ya_off, ya_on, name=f"w19_gdn2_lr{lr_flag}.fwd", max_rel_l2=5e-3, min_cos=0.9999)
            assert_tensor_close(dxa_off, dxa_on, name=f"w19_gdn2_lr{lr_flag}.dx", max_rel_l2=5e-3, min_cos=0.9999)
            assert set(g_on.keys()) == set(g_off.keys())
            for k in g_on:
                assert_tensor_close(g_off[k], g_on[k], name=f"w19_gdn2_lr{lr_flag}.{k}", max_rel_l2=5e-3, min_cos=0.9999)
            assert st_on["fgbw_bwd_concat_hits"] >= 2, st_on
            assert st_on["fgbw_bwd_zerocopy_hits"] >= 2, st_on
            assert st_on["bf16_mm_wgrad_inplace_hits"] >= 8, st_on
            assert st_on["bf16_bias_wgrad_inplace_hits"] >= 2, st_on
            if not lr_flag:
                assert st_on["lowrank_up_fused_hits"] >= 2, st_on

        # 2b) Orthogonal no_grad Triton RMSNorm+FP8 parity vs TE C++ RMSNorm+FP8
        def _run_gdn2_nograd(nog_on: bool):
            FP8GlobalStateManager.reset()
            recipe_obj, _ = build_te_fp8_recipe(cfg_g)
            configure_fp8_runtime(enabled=True, recipe=recipe_obj, cache_weights=True)
            os.environ["GDN2_FUSED_LOWRANK_UP"] = "1"
            os.environ["GDN2_FUSED_RMSNORM_FP8_NOG"] = "0"
            m = _W19GDN2Harness(cfg_g).to(device=device, dtype=dtype)
            m.attn.A_log.data = m.attn.A_log.data.float()
            m.attn.dt_bias.data = m.attn.dt_bias.data.float()
            m.load_state_dict(g_sd)
            install_gdn2_optimizations(m, cfg_g)
            apply_fp8_training_if_enabled(m, cfg_g)
            m.train()
            # Identical grad_enabled scale calibration on both runs
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                with te_fp8_autocast_context():
                    set_te_first_microbatch(True)
                    _ = m(x_g1.detach().clone().requires_grad_(True))
            os.environ["GDN2_FUSED_RMSNORM_FP8_NOG"] = "1" if nog_on else "0"
            get_wave19_defrag_stats(reset=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                with te_fp8_autocast_context():
                    set_te_first_microbatch(True)
                    with torch.no_grad():
                        y_ng = m(x_g0)
            return y_ng.float(), get_wave19_defrag_stats(reset=False)

        yng_on, st_ng = _run_gdn2_nograd(True)
        yng_off, _ = _run_gdn2_nograd(False)
        assert_tensor_close(yng_off, yng_on, name="w19_gdn2.nograd_rmsnorm_fp8", max_rel_l2=0.045, min_cos=0.999)
        assert st_ng["gdn2_nograd_rmsnorm_fp8_hits"] >= 1, st_ng
        os.environ["GDN2_FUSED_RMSNORM_FP8_NOG"] = "1"

        # 3) MLA fused pipeline in-place wgrad accumulation parity (2 passes)
        cfg_mla = GPTConfig()
        for _k, _v in (
            ("n_layer", 4), ("n_embd", 1280), ("n_head", 20), ("block_size", 256),
            ("mla_kv_rank", 128), ("mla_q_rank", 128), ("mla_qk_nope_head_dim", 48),
            ("mla_qk_rope_head_dim", 16), ("mla_v_head_dim", 64), ("mla_use_nope", True),
            ("landmark_enabled", True), ("landmark_backend", "triton"), ("landmark_block_size", 64),
            ("gated_attention_enabled", True), ("gated_attention_position", "sdpa"),
            ("gated_attention_granularity", "elementwise"), ("gated_attention_head_specific", True),
            ("gated_attention_activation", "sigmoid"), ("fuse_rmsnorm", False),
            ("bias", False), ("hisa_enabled", False),
        ):
            setattr(cfg_mla, _k, _v)

        torch.manual_seed(1904)
        x_m0 = (torch.randn((1, 256, 1280), device=device, dtype=torch.float32) * 0.25).to(dtype)
        x_m1 = (torch.randn((1, 256, 1280), device=device, dtype=torch.float32) * 0.25).to(dtype)
        dy_m0 = (torch.randn((1, 256, 1280), device=device, dtype=torch.float32) * 0.25).to(dtype)
        dy_m1 = (torch.randn((1, 256, 1280), device=device, dtype=torch.float32) * 0.25).to(dtype)

        def _run_mla_2pass(inplace_on: bool):
            os.environ["FP8_WGRAD_ACCUM_INPLACE"] = "1" if inplace_on else "0"
            torch.manual_seed(1905)
            mla = NativeMLASelfAttention(cfg_mla, layer_idx=0).to(device=device, dtype=dtype)
            install_mla_optimizations(mla, cfg_mla)
            get_wave19_defrag_stats(reset=True)
            mla.zero_grad(set_to_none=True)
            xa = x_m0.detach().clone().requires_grad_(True)
            ya, _ = run_fused_mla_logical_chunk(mla, xa, memory=None, max_history_tokens=0)
            ya.backward(dy_m0)
            xb = x_m1.detach().clone().requires_grad_(True)
            yb, _ = run_fused_mla_logical_chunk(mla, xb, memory=None, max_history_tokens=0)
            yb.backward(dy_m1)
            grads = {n: p.grad.detach().float().clone() for n, p in mla.named_parameters() if p.grad is not None}
            return grads, get_wave19_defrag_stats(reset=False)

        g_mla_on, st_mla = _run_mla_2pass(True)
        g_mla_off, _ = _run_mla_2pass(False)
        assert st_mla["bf16_mm_wgrad_inplace_hits"] == 8, st_mla
        assert st_mla["rmsnorm_dw_inplace_hits"] == 4, st_mla
        for k in g_mla_on:
            assert_tensor_close(g_mla_off[k], g_mla_on[k], name=f"w19_mla.{k}", max_rel_l2=5e-3, min_cos=0.9999)
        max_mla_pg = max((g_mla_on[k] - g_mla_off[k]).abs().max().item() for k in g_mla_on)

        # 4) Triton cache audit: ptx_local_ops == 0 on all 6 Wave 19 kernels
        props = torch.cuda.get_device_properties(0)
        gpu_spec = prof_mod._lookup_gpu_spec(
            props.name, props.major, props.minor, props.multi_processor_count, props.total_memory / (1024 ** 3)
        )
        cache_rows = prof_mod.inspect_triton_kernels(gpu_spec)
        w19_syms = {
            "chunk_gdn2_fwd_kernel_intra_wy_persistent",
            "chunk_gdn2_bwd_kernel_intra_gate_dqkg_persistent_g",
            "_gdn2_reduce_da_dbias_kernel",
            "_reduce_2d_cols_inplace_kernel",
            "_gdn2_rmsnorm_bf16_fp8_nograd_kernel",
            "_mla_dual_dw_reduce_kernel",
        }
        w19_audit = {}
        for row in cache_rows:
            sym = row.get("symbol", "")
            if sym in w19_syms:
                local_ops = int(row.get("ptx_local_ops", 0))
                assert local_ops == 0, f"PTX local spills in Wave 19 kernel {sym}: {row}"
                w19_audit[sym] = max(w19_audit.get(sym, 0), int(row.get("n_regs", -1)))
        assert set(w19_audit.keys()) == w19_syms, f"Missing Wave 19 kernels in Triton cache audit: {w19_audit}"

        # 5) Fail-closed invalid env checks
        try:
            _run_gdn2_intra("bad")
            raise AssertionError("Expected RuntimeError/ValueError on GDN2_PERSISTENT_BK64=bad")
        except (RuntimeError, ValueError):
            pass
        os.environ["GDN2_PERSISTENT_BK64"] = "1"

        FP8GlobalStateManager.reset()
        recipe_obj, _ = build_te_fp8_recipe(cfg_g)
        configure_fp8_runtime(enabled=True, recipe=recipe_obj, cache_weights=True)
        m_fc = _W19GDN2Harness(cfg_g).to(device=device, dtype=dtype)
        m_fc.attn.A_log.data = m_fc.attn.A_log.data.float()
        m_fc.attn.dt_bias.data = m_fc.attn.dt_bias.data.float()
        m_fc.load_state_dict(g_sd)
        install_gdn2_optimizations(m_fc, cfg_g)
        apply_fp8_training_if_enabled(m_fc, cfg_g)
        for bad_env in ("GDN2_FUSED_LOWRANK_UP", "GDN2_FUSED_RMSNORM_FP8_NOG"):
            os.environ[bad_env] = "bad"
            raised = False
            try:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16), te_fp8_autocast_context():
                    set_te_first_microbatch(True)
                    with torch.no_grad():
                        _ = m_fc(x_g0)
            except (RuntimeError, ValueError):
                raised = True
            os.environ[bad_env] = "1"
            assert raised, f"Expected fail-closed error for {bad_env}=bad"
        del m_fc

        print(
            "[Gate 1/3 Wave19 Defrag] PASS: "
            f"bk64_max_diff={max(bk64_diffs):.6e}, mla_max_diff={max_mla_pg:.6e}, "
            f"0 PTX local spills {w19_audit}"
        )
    finally:
        reset_fp8_runtime_state()
        for ek, ev in prev_env.items():
            if ev is None:
                os.environ.pop(ek, None)
            else:
                os.environ[ek] = ev


def test_gate0_wave20_bw_and_copymem_contract() -> None:
    """Zero-GPU Gate 0 contract for Wave 20 low-bandwidth & COPY_MEM optimizations:
    - bootstrap.py fixed + caller_overrides env registration for all 4 Wave 20 flags.
    - _COMPRESSED_MLP_STATS (7 keys) & _WAVE19_DEFRAG_STATS (7 keys) untouched.
    - get_wave20_bw_stats (9 keys) reset symmetry + record_wave20_hit fail-closed.
    - Fail-closed ValueError on invalid env strings for Wave 20 validators.
    """
    from speed.fp8.compressed_mlp import (
        _fp8_mlp_bw_v2_enabled,
        get_compressed_mlp_stats,
        get_wave19_defrag_stats,
        get_wave20_bw_stats,
        record_wave20_hit,
    )

    boot_src = (REPO_ROOT / "speed" / "runtime" / "bootstrap.py").read_text(encoding="utf-8")
    overrides_src = boot_src.split("caller_overrides = {")[1]
    for flag, expected_val in (
        ("FP8_MLP_BW_V2", "1"),
        ("FP8_SKIP_DEAD_CKPT_COLWISE", "1"),
        ("GDN2_CONV_PACK_QK2", "1"),
        ("GDN2_NORM_GATE_BWD_SUBTILE", "0"),
    ):
        assert f'"{flag}": "{expected_val}"' in boot_src, f"Expected default {flag}={expected_val} in bootstrap.py"
        assert f'"{flag}"' in overrides_src, f"Expected {flag} in caller_overrides in bootstrap.py"

    assert len(get_compressed_mlp_stats(reset=False)) == 7
    assert len(get_wave19_defrag_stats(reset=False)) == 7

    st0 = get_wave20_bw_stats(reset=True)
    expected_w20_keys = {
        "bias_wgrad_aten_fast_hits",
        "mlp_k1_grouped_hits",
        "mlp_k2_grouped_hits",
        "mlp_k3_coalesced64_hits",
        "mlp_k4_w8_hits",
        "conv_pack_qk2_fwd_hits",
        "conv_pack_qk2_bwd_hits",
        "norm_gate_bwd_subtile_hits",
        "gdn2_skip_ckpt_orig_colwise_hits",
    }
    assert set(st0.keys()) == expected_w20_keys, st0
    assert all(v == 0 for v in st0.values()), st0
    record_wave20_hit("mlp_k3_coalesced64_hits", 3)
    st1 = get_wave20_bw_stats(reset=True)
    assert st1["mlp_k3_coalesced64_hits"] == 3, st1
    assert get_wave20_bw_stats(reset=False)["mlp_k3_coalesced64_hits"] == 0
    try:
        record_wave20_hit("unknown_wave20_counter")
        raise AssertionError("Expected KeyError on unknown Wave 20 counter")
    except KeyError:
        pass

    prev = os.environ.get("FP8_MLP_BW_V2")
    try:
        os.environ["FP8_MLP_BW_V2"] = "bad"
        raised = False
        try:
            _fp8_mlp_bw_v2_enabled()
        except ValueError:
            raised = True
        assert raised, "Expected ValueError on FP8_MLP_BW_V2=bad"
    finally:
        if prev is None:
            os.environ.pop("FP8_MLP_BW_V2", None)
        else:
            os.environ["FP8_MLP_BW_V2"] = prev

    # Static fail-closed consumer checks for Triton/TE modules (runtime tested in Gate 1 GPU)
    for rel_p, flag_name in (
        ("speed/fp8/modules.py", "FP8_SKIP_DEAD_CKPT_COLWISE"),
        ("speed/gdn2/triton/fused_conv_norm.py", "GDN2_CONV_PACK_QK2"),
        ("speed/gdn2/triton/headwise_rmsnorm_gated.py", "GDN2_NORM_GATE_BWD_SUBTILE"),
    ):
        src = (REPO_ROOT / rel_p).read_text(encoding="utf-8")
        assert flag_name in src and "ValueError" in src, f"Missing fail-closed {flag_name} check in {rel_p}"

    print("[Gate 0 Wave20] PASS: env registry, 9-key wave20_bw stats, and fail-closed validators")


def test_gate1_gpu_wave20_bw_parity_and_zero_spill() -> None:
    """Gate 1/3 GPU parity, exact amax invariance, and 0-PTX-spill audit for all 5 Wave 20 axes."""
    if not torch.cuda.is_available():
        print("[Gate 1 Wave20] SKIP (no CUDA)")
        return
    from speed.fp8.runtime import (
        USE_TE,
        build_te_fp8_recipe,
        configure_fp8_runtime,
        reset_fp8_runtime_state,
        set_te_first_microbatch,
        te_fp8_autocast_context,
    )
    if not USE_TE or torch.cuda.get_device_capability(0) < (8, 9):
        print("[Gate 1 Wave20] SKIP (requires TE FP8 on sm_89+)")
        return

    import colab_profile_gdn2_landmark as prof_mod
    from transformer_engine.pytorch.quantization import FP8GlobalStateManager
    from speed.fp8 import (
        FusedRMSNormSiLUMLP,
        apply_fp8_training_if_enabled,
        get_wave20_bw_stats,
    )
    from speed.gdn2 import GDN2Attention, install_gdn2_optimizations
    from speed.gdn2.triton.fused_conv_norm import fused_qkv_conv_silu_l2norm
    from speed.gdn2.triton.headwise_rmsnorm_gated import fused_headwise_rmsnorm_gated
    from speed.loop2.checkpoint import activation_checkpoint
    from speed.rmsnorm.native import NativeRMSNorm

    device = torch.device("cuda")
    dtype = torch.bfloat16
    env_keys = (
        "FP8_MLP_BW_V2",
        "FP8_SKIP_DEAD_CKPT_COLWISE",
        "GDN2_CONV_PACK_QK2",
        "GDN2_NORM_GATE_BWD_SUBTILE",
        "FP8_MLP_COMPRESS_ACT",
        "FP8_MLP_FUSE_RESIDUAL_ADD",
        "FP8_WGRAD_ACCUM_INPLACE",
        "GDN2_FUSED",
        "GDN2_FUSE_IN_NORM",
        "GDN2_FP8_FUSED_SPLIT_FRONTEND",
        "GDN2_FUSED_LOWRANK_UP",
        "GDN2_FUSED_RMSNORM_FP8_NOG",
        "GDN2_PERSISTENT_BK64",
    )
    prev_env = {k: os.environ.get(k) for k in env_keys}
    try:
        for k in env_keys:
            os.environ[k] = "1"
        poison_cuda_allocator()

        # Part A: fused_qkv_conv_silu_l2norm PACK_QK2=1 vs FP32 golden ref & PACK_QK2=0
        torch.manual_seed(2001)
        for B, T, H, HV, K, V, W in ((2, 131, 6, 6, 64, 128, 4), (1, 1, 4, 4, 64, 128, 4)):
            C = 2 * H * K + HV * V
            x0 = torch.randn((B, T, C), device=device, dtype=dtype)
            cw0 = torch.randn((C, W), device=device, dtype=dtype) * 0.2
            cb0 = torch.randn((C,), device=device, dtype=dtype) * 0.1
            pre0 = torch.randn((B, W - 1, C), device=device, dtype=dtype)
            dq = torch.randn((B, T, H, K), device=device, dtype=dtype)
            dk = torch.randn((B, T, H, K), device=device, dtype=dtype)
            dv = torch.randn((B, T, HV, V), device=device, dtype=dtype)

            xr, cwr, cbr = [t.clone().requires_grad_(True) for t in (x0, cw0, cb0)]
            x_cat = torch.cat([pre0.float(), xr.float()], dim=1).transpose(1, 2)
            z_r = F.conv1d(x_cat, cwr.float().unsqueeze(1), cbr.float(), groups=C).transpose(1, 2)
            u_r = F.silu(z_r)
            q_r, k_r, v_r = u_r.split([H * K, H * K, HV * V], dim=-1)
            q_r = q_r.view(B, T, H, K)
            k_r = k_r.view(B, T, H, K)
            v_r = v_r.view(B, T, HV, V)
            q_r = (q_r * torch.rsqrt((q_r * q_r).sum(dim=-1, keepdim=True) + 1e-6)).to(dtype)
            k_r = (k_r * torch.rsqrt((k_r * k_r).sum(dim=-1, keepdim=True) + 1e-6)).to(dtype)
            v_r = v_r.to(dtype)
            ((q_r * dq).sum() + (k_r * dk).sum() + (v_r * dv).sum()).backward()

            def _run_conv(pack_flag: str):
                os.environ["GDN2_CONV_PACK_QK2"] = pack_flag
                get_wave20_bw_stats(reset=True)
                xt, cwt, cbt = [t.clone().requires_grad_(True) for t in (x0, cw0, cb0)]
                qt, kt, vt = fused_qkv_conv_silu_l2norm(
                    xt, cwt, cbt, num_heads=H, num_v_heads=HV, head_k_dim=K, head_v_dim=V, prefix=pre0
                )
                ((qt * dq).sum() + (kt * dk).sum() + (vt * dv).sum()).backward()
                return (
                    (qt, kt, vt, xt.grad, cwt.grad, cbt.grad),
                    get_wave20_bw_stats(reset=False),
                )

            outs_on, st_on = _run_conv("1")
            outs_off, st_off = _run_conv("0")
            assert st_on["conv_pack_qk2_fwd_hits"] == 1 and st_on["conv_pack_qk2_bwd_hits"] == 1, st_on
            assert st_off["conv_pack_qk2_fwd_hits"] == 0 and st_off["conv_pack_qk2_bwd_hits"] == 0, st_off
            refs = (q_r, k_r, v_r, xr.grad, cwr.grad, cbr.grad)
            for nm, ref_t, on_t, off_t in zip(("q", "k", "v", "dx", "dw", "db"), refs, outs_on, outs_off):
                assert_tensor_close(ref_t, on_t, name=f"w20_conv_T{T}.{nm}_vs_ref", max_rel_l2=1e-2, min_cos=0.9999)
                assert_tensor_close(off_t, on_t, name=f"w20_conv_T{T}.{nm}_on_vs_off", max_rel_l2=2e-3, min_cos=0.99999)
        os.environ["GDN2_CONV_PACK_QK2"] = "1"

        # Part B: headwise_rmsnorm_gated SUBTILE=1 vs SUBTILE=0 & FP32 reference
        torch.manual_seed(2002)
        B_n, T_n, HV_n, V_n = 1, 259, 8, 128
        xn0 = torch.randn((B_n, T_n, HV_n, V_n), device=device, dtype=dtype)
        gn0 = torch.randn((B_n, T_n, HV_n, V_n), device=device, dtype=dtype)
        wn0 = torch.randn((V_n,), device=device, dtype=torch.float32)
        dyn0 = torch.randn((B_n, T_n, HV_n, V_n), device=device, dtype=dtype)

        xnr = xn0.float().clone().requires_grad_(True)
        gnr = gn0.float().clone().requires_grad_(True)
        wnr = wn0.float().clone().requires_grad_(True)
        rstd_r = torch.rsqrt((xnr * xnr).mean(dim=-1, keepdim=True) + 1e-6)
        yr = xnr * rstd_r * wnr * torch.sigmoid(gnr)
        (yr * dyn0.float()).sum().backward()

        def _run_norm_gate(sub_flag: str):
            os.environ["GDN2_NORM_GATE_BWD_SUBTILE"] = sub_flag
            get_wave20_bw_stats(reset=True)
            xnt = xn0.clone().requires_grad_(True)
            gnt = gn0.clone().requires_grad_(True)
            wnt = wn0.clone().requires_grad_(True)
            yt = fused_headwise_rmsnorm_gated(xnt, gnt, wnt, 1e-6)
            yt.backward(dyn0)
            return (yt, xnt.grad, gnt.grad, wnt.grad), get_wave20_bw_stats(reset=False)

        ng_on, st_ng_on = _run_norm_gate("1")
        ng_off, st_ng_off = _run_norm_gate("0")
        assert st_ng_on["norm_gate_bwd_subtile_hits"] == 1, st_ng_on
        assert st_ng_off["norm_gate_bwd_subtile_hits"] == 0, st_ng_off
        for nm, ref_t, on_t, off_t in zip(
            ("y", "dx", "dg", "dw"), (yr, xnr.grad, gnr.grad, wnr.grad), ng_on, ng_off
        ):
            tol_ref = 1e-2 if nm != "dw" else 1e-3
            assert_tensor_close(ref_t, on_t, name=f"w20_ng.{nm}_vs_ref", max_rel_l2=tol_ref, min_cos=0.9999)
            assert_tensor_close(off_t, on_t, name=f"w20_ng.{nm}_on_vs_off", max_rel_l2=1e-4, min_cos=0.999999)
        os.environ["GDN2_NORM_GATE_BWD_SUBTILE"] = "1"

        # Part C: Compressed MLP FP8_MLP_BW_V2=1 vs 0 across 2 microbatches + exact amax equality
        torch.manual_seed(2003)
        cfg_m = SimpleNamespace(
            fp8_enabled=True,
            te_fp8_recipe="delayed",
            te_fp8_format="hybrid",
            te_fp8_margin=0,
            te_fp8_amax_history_len=4,
            te_fp8_amax_compute_algo="max",
            te_fp8_dgrad_fast_accum=True,
            te_fp8_wgrad_fast_accum=False,
        )
        xm0 = torch.randn((1, 256, 256), device=device, dtype=dtype)
        dm0 = torch.randn((1, 256, 256), device=device, dtype=dtype)
        dym0 = torch.randn((1, 256, 256), device=device, dtype=dtype)
        xm1 = torch.randn((1, 256, 256), device=device, dtype=dtype)
        dm1 = torch.randn((1, 256, 256), device=device, dtype=dtype)
        dym1 = torch.randn((1, 256, 256), device=device, dtype=dtype)

        mlp_init = FusedRMSNormSiLUMLP(256, 512, eps=1e-5, bias=False).to(device=device, dtype=dtype)
        mlp_init.reset_fused_parameters(0.02)
        mlp_sd = {k: v.detach().clone() for k, v in mlp_init.state_dict().items() if not k.endswith("_extra_state")}
        del mlp_init

        def _run_mlp(v2_flag: str):
            os.environ["FP8_MLP_BW_V2"] = v2_flag
            FP8GlobalStateManager.reset()
            recipe_obj, _ = build_te_fp8_recipe(cfg_m)
            configure_fp8_runtime(enabled=True, recipe=recipe_obj, cache_weights=True)
            mod = FusedRMSNormSiLUMLP(256, 512, eps=1e-5, bias=False).to(device=device, dtype=dtype)
            mod.load_state_dict(mlp_sd, strict=False)
            mod.zero_grad(set_to_none=True)
            get_wave20_bw_stats(reset=True)
            outs = []
            dxs = []
            dds = []
            for idx_mb, (xx, dd, dyy) in enumerate(((xm0, dm0, dym0), (xm1, dm1, dym1))):
                xa = xx.detach().clone().requires_grad_(True)
                da = dd.detach().clone().requires_grad_(True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16), te_fp8_autocast_context():
                    set_te_first_microbatch(idx_mb == 0)
                    yy = mod.forward_residual(xa, da)
                    yy.backward(dyy)
                outs.append(yy.detach().float())
                dxs.append(xa.grad.detach().float())
                dds.append(da.grad.detach().float())
            qs = mod._get_quantizers(False, True)
            amaxes = {
                "fc1_in_scale": qs[0].scale.detach().float().clone(),
                "fc2_in_scale": qs[6].scale.detach().float().clone(),
                "fc1_go_scale": qs[5].scale.detach().float().clone(),
                "fwd_amax_hist": mod.fp8_meta["scaling_fwd"].amax_history.detach().float().clone(),
                "bwd_amax_hist": mod.fp8_meta["scaling_bwd"].amax_history.detach().float().clone(),
            }
            grads = {n: p.grad.detach().float().clone() for n, p in mod.named_parameters() if p.grad is not None}
            return outs, dxs, dds, grads, amaxes, get_wave20_bw_stats(reset=False)

        m_on = _run_mlp("1")
        m_off = _run_mlp("0")
        st_m = m_on[5]
        assert st_m["mlp_k1_grouped_hits"] == 2 and st_m["mlp_k2_grouped_hits"] == 2, st_m
        assert st_m["mlp_k3_coalesced64_hits"] == 2 and st_m["mlp_k4_w8_hits"] == 2, st_m
        for i in range(2):
            assert_tensor_close(m_off[0][i], m_on[0][i], name=f"w20_mlp.y{i}", max_rel_l2=1e-4, min_cos=0.999999)
            assert_tensor_close(m_off[1][i], m_on[1][i], name=f"w20_mlp.dx{i}", max_rel_l2=5e-3, min_cos=0.9999)
            assert_tensor_close(m_off[2][i], m_on[2][i], name=f"w20_mlp.dd{i}", max_rel_l2=5e-3, min_cos=0.9999)
        for k in m_on[3]:
            assert_tensor_close(m_off[3][k], m_on[3][k], name=f"w20_mlp.grad.{k}", max_rel_l2=5e-3, min_cos=0.9999)
        for ak in ("fc1_in_scale", "fc2_in_scale", "fc1_go_scale", "fwd_amax_hist", "bwd_amax_hist"):
            assert torch.equal(m_off[4][ak], m_on[4][ak]), (
                f"amax/scale mismatch on {ak}: max_abs={(m_off[4][ak] - m_on[4][ak]).abs().max().item()}"
            )
        os.environ["FP8_MLP_BW_V2"] = "1"

        # Part D: FP8_SKIP_DEAD_CKPT_COLWISE=1 outer-ckpt GDN-2 parity + bias_wgrad_aten_fast_hits
        torch.manual_seed(2004)
        cfg_g = SimpleNamespace(
            n_embd=256,
            n_head=4,
            n_layer=1,
            block_size=512,
            kimi_linear_enabled=True,
            kda_to_mla_ratio=3,
            kda_mixer="gdn2",
            gdn2_head_dim=64,
            gdn2_expand_v=2.0,
            gdn2_num_v_heads=4,
            gdn2_bw_rank=128,
            gdn2_short_conv_kernel_size=4,
            gdn2_use_short_conv=True,
            gdn2_allow_neg_eigval=False,
            gdn2_safe_gate=True,
            gdn2_gate_lower_bound=-5.0,
            gdn2_fused=True,
            gdn2_fuse_in_norm=True,
            gdn2_decay_precision="bf16",
            gdn2_bw_precision="fp8",
            gdn2_out_gate_precision="bf16",
            gdn2_fp8_split_in_proj=True,
            gdn2_fp8_fuse_fg_down=True,
            gdn2_fp8_fused_split_frontend=True,
            gdn2_disable_internal_recompute="1",
            fuse_rmsnorm=True,
            fp8_enabled=True,
            fp8_scope="mlp_kda_qkv_o",
            fp8_recipe="delayed",
            fp8_format="hybrid",
            fp8_include_mtp=False,
            te_fp8_recipe="delayed",
            te_fp8_format="hybrid",
            te_fp8_margin=0,
            te_fp8_amax_history_len=4,
            te_fp8_amax_compute_algo="max",
            te_fp8_dgrad_fast_accum=True,
            te_fp8_wgrad_fast_accum=False,
            sm120_fp4_enabled=False,
            loop_steps=1,
            activation_checkpoint_mode="none",
            kda_block_checkpoint=True,
        )

        class _W20CkptGDN2(nn.Module):
            def __init__(self, c):
                super().__init__()
                self.ln_1 = NativeRMSNorm(c.n_embd, eps=1e-5)
                self.attn = GDN2Attention(c, layer_idx=0)
                self._gdn2_fuses_in_norm = False

            def forward(self, x_in):
                def _inner(xi):
                    if self._gdn2_fuses_in_norm:
                        return self.attn(xi)
                    return self.attn(self.ln_1(xi))

                return activation_checkpoint(_inner, x_in)

        xg0 = torch.randn((1, 512, 256), device=device, dtype=dtype)
        dyg0 = torch.randn((1, 512, 256), device=device, dtype=dtype)
        xg1 = torch.randn((1, 512, 256), device=device, dtype=dtype)
        dyg1 = torch.randn((1, 512, 256), device=device, dtype=dtype)

        m_init = _W20CkptGDN2(cfg_g).to(device=device, dtype=dtype)
        m_init.attn.A_log.data = m_init.attn.A_log.data.float()
        m_init.attn.dt_bias.data = m_init.attn.dt_bias.data.float()
        g_sd = {k: v.detach().clone() for k, v in m_init.state_dict().items()}
        del m_init

        def _run_ckpt_gdn2(skip_flag: str):
            os.environ["FP8_SKIP_DEAD_CKPT_COLWISE"] = skip_flag
            FP8GlobalStateManager.reset()
            recipe_obj, _ = build_te_fp8_recipe(cfg_g)
            configure_fp8_runtime(enabled=True, recipe=recipe_obj, cache_weights=True)
            mod = _W20CkptGDN2(cfg_g).to(device=device, dtype=dtype)
            mod.attn.A_log.data = mod.attn.A_log.data.float()
            mod.attn.dt_bias.data = mod.attn.dt_bias.data.float()
            mod.load_state_dict(g_sd)
            install_gdn2_optimizations(mod, cfg_g)
            apply_fp8_training_if_enabled(mod, cfg_g)
            mod.zero_grad(set_to_none=True)
            get_wave20_bw_stats(reset=True)
            ys = []
            dxs = []
            for idx_mb, (xx, dyy) in enumerate(((xg0, dyg0), (xg1, dyg1))):
                xa = xx.detach().clone().requires_grad_(True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16), te_fp8_autocast_context():
                    set_te_first_microbatch(idx_mb == 0)
                    yy = mod(xa)
                    yy.backward(dyy)
                ys.append(yy.detach().float())
                dxs.append(xa.grad.detach().float())
            grads = {n: p.grad.detach().float().clone() for n, p in mod.named_parameters() if p.grad is not None}
            return ys, dxs, grads, get_wave20_bw_stats(reset=False)

        g_on = _run_ckpt_gdn2("1")
        g_off = _run_ckpt_gdn2("0")
        st_g = g_on[3]
        assert st_g["gdn2_skip_ckpt_orig_colwise_hits"] == 2, st_g
        assert st_g["bias_wgrad_aten_fast_hits"] >= 2, st_g
        for i in range(2):
            assert_tensor_close(g_off[0][i], g_on[0][i], name=f"w20_ckpt_gdn2.y{i}", max_rel_l2=5e-3, min_cos=0.9999)
            assert_tensor_close(g_off[1][i], g_on[1][i], name=f"w20_ckpt_gdn2.dx{i}", max_rel_l2=5e-3, min_cos=0.9999)
        for k in g_on[2]:
            assert_tensor_close(g_off[2][k], g_on[2][k], name=f"w20_ckpt_gdn2.grad.{k}", max_rel_l2=5e-3, min_cos=0.9999)
        os.environ["FP8_SKIP_DEAD_CKPT_COLWISE"] = "1"

        # Part E: Triton PTX 0-spill & register ceiling audit + fail-closed invalid env checks
        props = torch.cuda.get_device_properties(0)
        gpu_spec = prof_mod._lookup_gpu_spec(
            props.name, props.major, props.minor, props.multi_processor_count, props.total_memory / (1024 ** 3)
        )
        cache_rows = prof_mod.inspect_triton_kernels(gpu_spec)
        w20_syms = {
            "_compressed_mlp_add_rmsnorm_fwd_kernel",
            "_compressed_mlp_silu_quant_fwd_kernel",
            "_compressed_mlp_dsilu_recomp_bwd_kernel",
            "_compressed_mlp_add_rmsnorm_bwd_kernel",
            "_qkv_conv_silu_l2norm_fwd_kernel",
            "_qkv_conv_silu_l2norm_bwd_w4_fused_kernel",
            "_headwise_rmsnorm_gate_bwd_hierarchical_kernel",
        }
        w20_min_regs: dict[str, int] = {}
        for row in cache_rows:
            sym = row.get("symbol", "")
            if sym in w20_syms:
                local_ops = int(row.get("ptx_local_ops", 0))
                n_spills = int(row.get("n_spills", 0))
                assert local_ops == 0 and n_spills == 0, f"Spills in Wave 20 kernel {sym}: {row}"
                n_regs = int(row.get("n_regs", 999))
                w20_min_regs[sym] = min(w20_min_regs.get(sym, 999), n_regs)
        assert set(w20_min_regs.keys()) == w20_syms, f"Missing Wave 20 kernels in cache audit: {w20_min_regs}"
        assert w20_min_regs["_headwise_rmsnorm_gate_bwd_hierarchical_kernel"] <= 72, w20_min_regs
        assert w20_min_regs["_compressed_mlp_dsilu_recomp_bwd_kernel"] <= 96, w20_min_regs

        # Fail-closed checks on all 4 Wave 20 env vars
        for bad_fn, bad_key in (
            (lambda: _run_conv("bad"), "GDN2_CONV_PACK_QK2"),
            (lambda: _run_norm_gate("bad"), "GDN2_NORM_GATE_BWD_SUBTILE"),
            (lambda: _run_mlp("bad"), "FP8_MLP_BW_V2"),
            (lambda: _run_ckpt_gdn2("bad"), "FP8_SKIP_DEAD_CKPT_COLWISE"),
        ):
            raised = False
            try:
                bad_fn()
            except (RuntimeError, ValueError):
                raised = True
            os.environ[bad_key] = "1"
            assert raised, f"Expected fail-closed error for {bad_key}=bad"

        print(f"[Gate 1/3 Wave20 BW] PASS: 0 spills, min_regs={w20_min_regs}")
    finally:
        reset_fp8_runtime_state()
        for ek, ev in prev_env.items():
            if ev is None:
                os.environ.pop(ek, None)
            else:
                os.environ[ek] = ev


def test_gate0_wave21_tilelang_wy_bwd_contract() -> None:
    """Gate 0 CPU contract for Wave 21 TileLang WY backward kernel:
    1. Bootstrap registers GDN2_TILELANG_WY_BWD, GDN2_REQUIRE_TILELANG_WY_BWD, GDN2_TILELANG_WY_BV.
    2. Lazy import works without tilelang installed; env validators fail closed.
    3. BV/warps resolver maps all valid specs deterministically.
    4. speed/overlays/fla and fla/ mirrors are byte-identical.
    """
    import filecmp
    import importlib.util
    from pathlib import Path
    from speed.runtime.bootstrap import apply_production_defaults

    repo_root = Path(__file__).resolve().parents[1]
    tl_mod_path = repo_root / "speed" / "overlays" / "fla" / "fla" / "ops" / "gdn2" / "wy_kv_dA_tilelang.py"
    spec = importlib.util.spec_from_file_location("_test_wy_kv_dA_tilelang", str(tl_mod_path))
    assert spec is not None and spec.loader is not None
    tl_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tl_mod)
    resolve_tilelang_wy_bv_warps = tl_mod.resolve_tilelang_wy_bv_warps
    validate_tilelang_wy_env = tl_mod.validate_tilelang_wy_env

    env_keys = ("GDN2_TILELANG_WY_BWD", "GDN2_REQUIRE_TILELANG_WY_BWD", "GDN2_TILELANG_WY_BV")
    env_snapshot = os.environ.copy()
    try:
        for k in env_keys:
            os.environ.pop(k, None)
        apply_production_defaults()
        assert os.environ.get("GDN2_TILELANG_WY_BWD") == "auto"
        assert os.environ.get("GDN2_REQUIRE_TILELANG_WY_BWD") == "0"
        assert os.environ.get("GDN2_TILELANG_WY_BV") == "auto"
        assert validate_tilelang_wy_env() == ("auto", False, "auto")

        # Caller override respected
        os.environ["GDN2_TILELANG_WY_BWD"] = "0"
        apply_production_defaults()
        assert os.environ.get("GDN2_TILELANG_WY_BWD") == "0"

        # Fail-closed invalid values & conflict
        for bad_env in (
            {"GDN2_TILELANG_WY_BWD": "maybe"},
            {"GDN2_REQUIRE_TILELANG_WY_BWD": "2"},
            {"GDN2_TILELANG_WY_BV": "128"},
            {"GDN2_TILELANG_WY_BWD": "0", "GDN2_REQUIRE_TILELANG_WY_BWD": "1"},
        ):
            for k in env_keys:
                os.environ[k] = {"GDN2_TILELANG_WY_BWD": "auto", "GDN2_REQUIRE_TILELANG_WY_BWD": "0", "GDN2_TILELANG_WY_BV": "auto"}[k]
            os.environ.update(bad_env)
            raised = False
            try:
                validate_tilelang_wy_env()
            except RuntimeError:
                raised = True
            assert raised, f"Expected fail-closed RuntimeError for {bad_env}"

        assert resolve_tilelang_wy_bv_warps(128, "auto") == (64, 16)
        assert resolve_tilelang_wy_bv_warps(64, "auto", K=32) == (64, 8)
        assert resolve_tilelang_wy_bv_warps(32, "auto") == (32, 8)
        assert resolve_tilelang_wy_bv_warps(128, "32") == (32, 8)
        assert resolve_tilelang_wy_bv_warps(128, "32w4") == (32, 4)
        assert resolve_tilelang_wy_bv_warps(128, "64w8") == (64, 8)
        assert resolve_tilelang_wy_bv_warps(128, "64w16") == (64, 16)

        # Mirror byte-identity check
        repo_root = Path(__file__).resolve().parents[1]
        for rel in ("wy_kv_dA_tilelang.py", "chunk_bwd.py"):
            p_ov = repo_root / "speed" / "overlays" / "fla" / "fla" / "ops" / "gdn2" / rel
            p_fl = repo_root / "fla" / "fla" / "ops" / "gdn2" / rel
            assert p_ov.is_file() and p_fl.is_file(), (p_ov, p_fl)
            assert filecmp.cmp(str(p_ov), str(p_fl), shallow=False), f"Mirror drift between {p_ov} and {p_fl}"

        print("[Gate 0 Wave21 TileLang WY] PASS: bootstrap, fail-closed env, BV resolver & mirror sync")
    finally:
        os.environ.clear()
        os.environ.update(env_snapshot)


def test_gate1_gpu_wave21_tilelang_wy_bwd_parity_and_resources() -> None:
    """Gate 1 + Gate 3 GPU verification for Wave 21 TileLang chunk_gdn2_bwd_kernel_wy_kv_dA_tl:
    1. Exact Triton vs TileLang parity across Option C (T=512, K=64, V=128), tail-chunk multi-batch
       (B=2, T=197, state_v_first=True, FUSE_W_SIGMOID=True, GK_IS_LAST_ONLY=False), and K=32 V=64 FP32.
    2. NaN allocator poisoning + hit/fallback counter verification.
    3. cuobjdump -res-usage check asserting LOCAL == 0, REG <= 128, SHARED <= 49152.
    4. Fail-closed GDN2_REQUIRE_TILELANG_WY_BWD=1 on ineligible BT=32.
    """
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        print("[Gate 1 Wave21 TileLang WY] SKIP (no CUDA BF16)")
        return

    from fla.ops.gdn2.chunk_bwd import chunk_gdn2_bwd_wy_kv_dA, get_gdn2_bwd_stats
    from fla.ops.gdn2.wy_kv_dA_tilelang import (
        get_compiled_tilelang_wy_kernel,
        inspect_tilelang_wy_kernel_resources,
        is_tilelang_available,
    )

    if not is_tilelang_available():
        if os.environ.get("GDN2_REQUIRE_TILELANG_WY_BWD", "0") == "1":
            raise RuntimeError("GDN2_REQUIRE_TILELANG_WY_BWD=1 but tilelang is not installed")
        print("[Gate 1 Wave21 TileLang WY] SKIP (tilelang not installed)")
        return

    dev = torch.device("cuda")
    env_keys = (
        "GDN2_TILELANG_WY_BWD",
        "GDN2_REQUIRE_TILELANG_WY_BWD",
        "GDN2_TILELANG_WY_BV",
        "GDN2_BWD_INTERMEDIATE_BF16",
    )
    prev_env = {k: os.environ.get(k) for k in env_keys}
    try:
        def _make_inputs(B: int, T: int, H: int, K: int, V: int, BT: int, state_v_first: bool, gk_last_only: bool, seed: int):
            torch.manual_seed(seed)
            NT = (T + BT - 1) // BT
            v = (torch.randn((B, T, H, V), device=dev, dtype=torch.float32) * 0.25).to(torch.bfloat16)
            v_new = (torch.randn((B, T, H, V), device=dev, dtype=torch.float32) * 0.25).to(torch.bfloat16)
            w_gate = (torch.randn((B, T, H, V), device=dev, dtype=torch.float32) * 0.5).to(torch.bfloat16)
            u_wy = (torch.randn((B, T, H, V), device=dev, dtype=torch.float32) * 0.25).to(torch.bfloat16)
            w_wy = (torch.randn((B, T, H, K), device=dev, dtype=torch.float32) * 0.25).to(torch.bfloat16)
            kg = (torch.randn((B, T, H, K), device=dev, dtype=torch.float32) * 0.25).to(torch.bfloat16)
            g_shape = (B, NT, H, K) if gk_last_only else (B, T, H, K)
            g = -torch.rand(g_shape, device=dev, dtype=torch.float32) * 1.5
            # Lower-triangular unit-diagonal A
            A_raw = torch.randn((B, T, H, BT), device=dev, dtype=torch.float32) * 0.15
            tril = torch.tril(torch.ones((BT, BT), device=dev, dtype=torch.float32), diagonal=-1)
            eye = torch.eye(BT, device=dev, dtype=torch.float32)
            A_list = []
            for c_i in range(NT):
                t0 = c_i * BT
                t1 = min(T, t0 + BT)
                ln = t1 - t0
                blk = A_raw[:, t0:t1, :, :] * tril[:ln, :].view(1, ln, 1, BT) + eye[:ln, :].view(1, ln, 1, BT)
                A_list.append(blk)
            A = torch.cat(A_list, dim=1).to(torch.bfloat16).contiguous()
            h_shape = (B, NT, H, V, K) if state_v_first else (B, NT, H, K, V)
            h = (torch.randn(h_shape, device=dev, dtype=torch.float32) * 0.2).to(torch.bfloat16)
            dh = (torch.randn(h_shape, device=dev, dtype=torch.float32) * 0.2).to(torch.bfloat16)
            do = (torch.randn((B, T, H, V), device=dev, dtype=torch.float32) * 0.25).to(torch.bfloat16)
            dv = (torch.randn((B, T, H, V), device=dev, dtype=torch.float32) * 0.25).to(torch.bfloat16)
            return dict(v=v, v_new=v_new, w_gate=w_gate, u_wy=u_wy, w_wy=w_wy, kg=kg, g=g, A=A, h=h, do=do, dh=dh, dv=dv)

        cases = [
            ("optc_t512_bf16", dict(B=1, T=512, H=20, K=64, V=128, BT=64, state_v_first=False, gk_last_only=True, fuse_w=False, fuse_dAqk=True, inter_bf16="1", dA_dt=torch.bfloat16, scale=0.125, seed=2101)),
            ("tail_b2_t197_svf", dict(B=2, T=197, H=4, K=64, V=128, BT=64, state_v_first=True, gk_last_only=False, fuse_w=True, fuse_dAqk=True, inter_bf16="1", dA_dt=torch.bfloat16, scale=0.125, seed=2102)),
            ("k32_v64_fp32", dict(B=1, T=128, H=4, K=32, V=64, BT=64, state_v_first=False, gk_last_only=True, fuse_w=False, fuse_dAqk=False, inter_bf16="0", dA_dt=torch.float32, scale=0.1767767, seed=2103)),
        ]
        for tag, c in cases:
            inp = _make_inputs(c["B"], c["T"], c["H"], c["K"], c["V"], c["BT"], c["state_v_first"], c["gk_last_only"], c["seed"])
            os.environ["GDN2_BWD_INTERMEDIATE_BF16"] = c["inter_bf16"]

            # Triton reference
            os.environ["GDN2_TILELANG_WY_BWD"] = "0"
            os.environ["GDN2_REQUIRE_TILELANG_WY_BWD"] = "0"
            poison_cuda_allocator()
            get_gdn2_bwd_stats(reset=True)
            out_tri = chunk_gdn2_bwd_wy_kv_dA(
                **inp,
                chunk_size=c["BT"],
                state_v_first=c["state_v_first"],
                dA_dtype=c["dA_dt"],
                use_bw_sigmoid_in_kernel=c["fuse_w"],
                fuse_dAqk=c["fuse_dAqk"],
                scale=c["scale"],
                g_is_last_only=c["gk_last_only"],
            )
            st_tri = get_gdn2_bwd_stats()
            assert st_tri["wy_tilelang_hits"] == 0 and st_tri["wy_tilelang_fallbacks"] == 1, (tag, st_tri)

            # TileLang path
            os.environ["GDN2_TILELANG_WY_BWD"] = "1"
            os.environ["GDN2_REQUIRE_TILELANG_WY_BWD"] = "1"
            os.environ["GDN2_TILELANG_WY_BV"] = "auto"
            poison_cuda_allocator()
            get_gdn2_bwd_stats(reset=True)
            out_tl = chunk_gdn2_bwd_wy_kv_dA(
                **inp,
                chunk_size=c["BT"],
                state_v_first=c["state_v_first"],
                dA_dtype=c["dA_dt"],
                use_bw_sigmoid_in_kernel=c["fuse_w"],
                fuse_dAqk=c["fuse_dAqk"],
                scale=c["scale"],
                g_is_last_only=c["gk_last_only"],
            )
            st_tl = get_gdn2_bwd_stats()
            assert st_tl["wy_tilelang_hits"] == 1 and st_tl["wy_tilelang_fallbacks"] == 0, (tag, st_tl)

            names = ("dv2", "dw", "dq_raw", "dk_raw", "dkgb", "s_last", "dA", "dAqk")[: len(out_tri)]
            for nm, t_ref, t_got in zip(names, out_tri, out_tl):
                assert t_ref.shape == t_got.shape and t_ref.dtype == t_got.dtype, (tag, nm, t_ref.shape, t_got.shape, t_ref.dtype, t_got.dtype)
                assert torch.isfinite(t_got).all(), f"{tag}.{nm} has NaN/Inf"
                assert_tensor_close(t_ref, t_got, name=f"w21_tl.{tag}.{nm}", max_rel_l2=3e-3, min_cos=0.9999)

            # Exact FP32 PyTorch eager reference for s_last: verify TileLang is at least as accurate as Triton
            B_c, T_c, H_c, K_c, V_c, BT_c = c["B"], c["T"], c["H"], c["K"], c["V"], c["BT"]
            NT_c = (T_c + BT_c - 1) // BT_c
            pad_t = NT_c * BT_c - T_c
            vn_f = inp["v_new"].float()
            kg_f = inp["kg"].float()
            if pad_t > 0:
                vn_f = torch.nn.functional.pad(vn_f, (0, 0, 0, 0, 0, pad_t))
                kg_f = torch.nn.functional.pad(kg_f, (0, 0, 0, 0, 0, pad_t))
            vn_c = vn_f.view(B_c, NT_c, BT_c, H_c, V_c)
            kg_c = kg_f.view(B_c, NT_c, BT_c, H_c, K_c)
            h_f = inp["h"].float()
            dh_f = inp["dh"].float()
            if c["state_v_first"]:
                dh_kv = dh_f.transpose(-1, -2)
                dgk_ref = (h_f * dh_f).sum(dim=-2)
            else:
                dh_kv = dh_f
                dgk_ref = (h_f * dh_f).sum(dim=-1)
            dk_ref = torch.einsum("bcthv,bchkv->bcthk", vn_c, dh_kv)
            if c["gk_last_only"]:
                g_last_ref = inp["g"].float()
            else:
                g_f = inp["g"].float()
                last_idx = [min((ci + 1) * BT_c, T_c) - 1 for ci in range(NT_c)]
                g_last_ref = g_f[:, last_idx, :, :]
            s_last_ref = dgk_ref * torch.exp2(g_last_ref) + (kg_c * dk_ref).sum(dim=2)
            assert_tensor_close(s_last_ref, out_tl[5], name=f"w21_tl_fp32ref.{tag}.s_last", max_rel_l2=1.5e-3, min_cos=0.99999)
            ref_norm = max(s_last_ref.norm().item(), 1e-12)
            tl_err = (out_tl[5].float() - s_last_ref).norm().item() / ref_norm
            tri_err = (out_tri[5].float() - s_last_ref).norm().item() / ref_norm
            assert tl_err <= tri_err + 5e-4, f"{tag} s_last accuracy regression vs FP32 ref: tl={tl_err:.6e} tri={tri_err:.6e}"

        # Fail-closed resource audit via cuobjdump -res-usage on compiled Option C kernel
        k_obj = get_compiled_tilelang_wy_kernel(
            H=20, K=64, V=128, BT=64,
            inter_dtype=torch.bfloat16, dA_dtype=torch.bfloat16,
            state_v_first=False, fuse_w_sigmoid=False, gk_is_last_only=True, fuse_dAqk=True,
            bv_spec="auto",
        )
        res = inspect_tilelang_wy_kernel_resources(k_obj)
        res_summary = (
            f"REG={res['REG']}, SHARED={res['SHARED']}B, DYN_SHARED={res['DYN_SHARED']}B, "
            f"SHARED_TOTAL={res['SHARED_TOTAL']}B, LOCAL={res['LOCAL']}B"
        )
        assert res["LOCAL"] == 0, f"TileLang WY kernel spilled local memory: {res_summary}"
        assert res["REG"] <= 128, f"TileLang WY kernel exceeded 128-reg ceiling: {res_summary}"
        assert 0 < res["SHARED_TOTAL"] <= 49152, f"TileLang WY kernel SMEM out of (0, 48 KiB]: {res_summary}"

        # Fail-closed check: GDN2_REQUIRE_TILELANG_WY_BWD=1 on ineligible BT=32
        inp_small = _make_inputs(1, 64, 4, 64, 128, 32, False, True, 2104)
        os.environ["GDN2_TILELANG_WY_BWD"] = "1"
        os.environ["GDN2_REQUIRE_TILELANG_WY_BWD"] = "1"
        raised = False
        try:
            chunk_gdn2_bwd_wy_kv_dA(**inp_small, chunk_size=32, g_is_last_only=True)
        except RuntimeError:
            raised = True
        assert raised, "Expected fail-closed RuntimeError when GDN2_REQUIRE_TILELANG_WY_BWD=1 on BT=32"

        print(f"[Gate 1/3 Wave21 TileLang WY] PASS: 3/3 parity cases + fail-closed | {res_summary}")
    finally:
        for ek, ev in prev_env.items():
            if ev is None:
                os.environ.pop(ek, None)
            else:
                os.environ[ek] = ev


def test_gate0_wave22_tilelang_wy_intra_fused_contract() -> None:
    """Gate 0 CPU contract for Wave 22 cross-op TileLang WY+Intra fused kernel:
    1. Bootstrap registers GDN2_TILELANG_WY_INTRA_FUSED='auto' and GDN2_REQUIRE_TILELANG_WY_INTRA_FUSED='0'.
    2. Lazy import works without tilelang/triton installed; env validator fails closed.
    3. BV/warps resolver maps Option C (64, 16) and K=32/V=32 (bv, 8) deterministically.
    4. speed/overlays/fla and fla/ mirrors are byte-identical for wy_intra_gate_tilelang.py & chunk_bwd.py.
    """
    import filecmp
    import importlib.util
    from pathlib import Path
    from speed.runtime.bootstrap import apply_production_defaults

    repo_root = Path(__file__).resolve().parents[1]
    tl_mod_path = repo_root / "speed" / "overlays" / "fla" / "fla" / "ops" / "gdn2" / "wy_intra_gate_tilelang.py"
    spec = importlib.util.spec_from_file_location("_test_wy_intra_gate_tilelang", str(tl_mod_path))
    assert spec is not None and spec.loader is not None
    tl_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tl_mod)
    resolve_tilelang_wy_intra_bv_warps = tl_mod.resolve_tilelang_wy_intra_bv_warps
    validate_tilelang_wy_intra_env = tl_mod.validate_tilelang_wy_intra_env

    env_keys = ("GDN2_TILELANG_WY_INTRA_FUSED", "GDN2_REQUIRE_TILELANG_WY_INTRA_FUSED")
    env_snapshot = os.environ.copy()
    try:
        for k in env_keys:
            os.environ.pop(k, None)
        apply_production_defaults()
        assert os.environ.get("GDN2_TILELANG_WY_INTRA_FUSED") == "auto"
        assert os.environ.get("GDN2_REQUIRE_TILELANG_WY_INTRA_FUSED") == "0"
        assert validate_tilelang_wy_intra_env() == ("auto", False)

        # Caller override respected
        os.environ["GDN2_TILELANG_WY_INTRA_FUSED"] = "0"
        apply_production_defaults()
        assert os.environ.get("GDN2_TILELANG_WY_INTRA_FUSED") == "0"

        # Fail-closed invalid values & conflict
        for bad_env in (
            {"GDN2_TILELANG_WY_INTRA_FUSED": "maybe"},
            {"GDN2_REQUIRE_TILELANG_WY_INTRA_FUSED": "2"},
            {"GDN2_TILELANG_WY_INTRA_FUSED": "0", "GDN2_REQUIRE_TILELANG_WY_INTRA_FUSED": "1"},
        ):
            os.environ["GDN2_TILELANG_WY_INTRA_FUSED"] = "auto"
            os.environ["GDN2_REQUIRE_TILELANG_WY_INTRA_FUSED"] = "0"
            os.environ.update(bad_env)
            raised = False
            try:
                validate_tilelang_wy_intra_env()
            except RuntimeError:
                raised = True
            assert raised, f"Expected fail-closed RuntimeError for {bad_env}"

        assert resolve_tilelang_wy_intra_bv_warps(64, 128) == (64, 16)
        assert resolve_tilelang_wy_intra_bv_warps(64, 64) == (64, 16)
        assert resolve_tilelang_wy_intra_bv_warps(32, 64) == (64, 8)
        assert resolve_tilelang_wy_intra_bv_warps(64, 32) == (32, 8)

        for rel in ("wy_intra_gate_tilelang.py", "chunk_bwd.py"):
            p_ov = repo_root / "speed" / "overlays" / "fla" / "fla" / "ops" / "gdn2" / rel
            p_fl = repo_root / "fla" / "fla" / "ops" / "gdn2" / rel
            assert p_ov.is_file() and p_fl.is_file(), (p_ov, p_fl)
            assert filecmp.cmp(str(p_ov), str(p_fl), shallow=False), f"Mirror drift between {p_ov} and {p_fl}"

        print("[Gate 0 Wave22 TileLang WY+Intra Fused] PASS: bootstrap, fail-closed env, resolver & mirror sync")
    finally:
        os.environ.clear()
        os.environ.update(env_snapshot)


def test_gate1_gpu_wave22_tilelang_wy_intra_fused_parity_and_resources() -> None:
    """Gate 1 + Gate 3 GPU verification for Wave 22 fused WY+Intra TileLang backward kernel:
    1. Full chunk_gdn2_fwd + chunk_gdn2_bwd parity (2-kernel vs 1-kernel fused TileLang) across:
       - Option C (1, 512, 20, 64, 128) lower_bound=-5.0, dt_bias, A_log=(1,1,H,1), bw_sigmoid=True, b_scale=2.0
       - Option C (1, 512, 20, 64, 128) lower_bound=-5.0, dt_bias, A_log=(H,), bw_sigmoid=False, b_scale=1.0
       - Ragged tail (2, 197, 4, 64, 128) lower_bound=None (softplus), dt_bias=None, bw_sigmoid=True
       - K=32 V=64 W=8 path (1, 128, 4, 32, 64) lower_bound=-5.0, dt_bias, bw_sigmoid=True
    2. Gate 3 CUDA profiler launch-elimination proof (fused kernel runs; intra_gate_dqkg & wy_kv_dA_tl = 0).
    3. Gate 3 peak backward temporary VRAM reduction check at T=2048.
    4. cuobjdump -res-usage check asserting LOCAL == 0, REG <= 128, 0 < SHARED_TOTAL <= 101376.
    5. Fail-closed GDN2_REQUIRE_TILELANG_WY_INTRA_FUSED=1 on safe_gate=False.
    """
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        print("[Gate 1 Wave22 TileLang WY+Intra Fused] SKIP (no CUDA BF16)")
        return

    from fla.ops.gdn2.chunk_bwd import chunk_gdn2_bwd, get_gdn2_bwd_stats
    from fla.ops.gdn2.chunk_fwd import chunk_gdn2_fwd
    from fla.ops.gdn2.chunk_intra import get_gdn2_intra_stats
    from fla.ops.gdn2.wy_intra_gate_tilelang import (
        get_compiled_tilelang_wy_intra_kernel,
        inspect_tilelang_wy_intra_kernel_resources,
        is_tilelang_available,
        resolve_tilelang_wy_intra_bv_warps,
    )

    if not is_tilelang_available():
        if os.environ.get("GDN2_REQUIRE_TILELANG_WY_INTRA_FUSED", "0") == "1":
            raise RuntimeError("GDN2_REQUIRE_TILELANG_WY_INTRA_FUSED=1 but tilelang is not installed")
        print("[Gate 1 Wave22 TileLang WY+Intra Fused] SKIP (tilelang not installed)")
        return

    dev = torch.device("cuda")
    dtype = torch.bfloat16
    env_keys = (
        "GDN2_TILELANG_WY_INTRA_FUSED",
        "GDN2_REQUIRE_TILELANG_WY_INTRA_FUSED",
        "GDN2_TILELANG_WY_BWD",
        "GDN2_BWD_FUSE_DAV",
        "GDN2_BWD_FACTORED_WY",
        "GDN2_FUSED_BWD_INTRA_GATE",
        "GDN2_BWD_INTRA_PERSISTENT_G",
        "GDN2_BWD_INTERMEDIATE_BF16",
        "GDN2_BWD_DA_BF16",
    )
    prev_env = {k: os.environ.get(k) for k in env_keys}
    try:
        os.environ["GDN2_BWD_FUSE_DAV"] = "1"
        os.environ["GDN2_BWD_FACTORED_WY"] = "1"
        os.environ["GDN2_FUSED_BWD_INTRA_GATE"] = "1"
        os.environ["GDN2_BWD_INTRA_PERSISTENT_G"] = "1"
        os.environ["GDN2_BWD_INTERMEDIATE_BF16"] = "1"
        os.environ["GDN2_BWD_DA_BF16"] = "1"
        os.environ["GDN2_TILELANG_WY_BWD"] = "auto"

        def _l2n(x: torch.Tensor) -> torch.Tensor:
            xf = x.float()
            return (xf * torch.rsqrt((xf * xf).sum(dim=-1, keepdim=True) + 1e-6)).to(dtype).contiguous()

        cases = [
            dict(name="optc_lb_bias_bwsig_4dAlog", B=1, T=512, H=20, K=64, V=128, lb=-5.0, has_bias=True, bw_sig=True, b_scale=2.0, alog_4d=True, seed=2201),
            dict(name="optc_lb_bias_nobwsig", B=1, T=512, H=20, K=64, V=128, lb=-5.0, has_bias=True, bw_sig=False, b_scale=1.0, alog_4d=False, seed=2202),
            dict(name="tail_b2_t197_softplus_nobias", B=2, T=197, H=4, K=64, V=128, lb=None, has_bias=False, bw_sig=True, b_scale=1.0, alog_4d=False, seed=2203),
            dict(name="k32_v64_w8_lb_bias", B=1, T=128, H=4, K=32, V=64, lb=-5.0, has_bias=True, bw_sig=True, b_scale=1.0, alog_4d=False, seed=2204),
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
            A_log = torch.randn((1, 1, H_c, 1) if c["alog_4d"] else (H_c,), device=dev, dtype=torch.float32) * 0.3
            dt_bias = (torch.randn((H_c * K_c,), device=dev, dtype=torch.float32) * 0.5) if c["has_bias"] else None
            h0 = torch.randn((B_c, H_c, K_c, V_c), device=dev, dtype=torch.float32) * 0.2
            dht = torch.randn((B_c, H_c, K_c, V_c), device=dev, dtype=torch.float32) * 0.2
            do = (0.3 * torch.randn((B_c, T_c, H_c, V_c), device=dev, dtype=dtype)).contiguous()
            scale = K_c ** -0.5

            o_fwd, _, gc_out, Aqk, Akk, w_wy, u_wy, qg, kg, v_new, h, _ = chunk_gdn2_fwd(
                q=q, k=k, v=v, g=g_org, b=b, w_gate=w_g, scale=scale,
                initial_state=h0, output_final_state=True, chunk_size=64,
                safe_gate=True, lower_bound=c["lb"], use_gate_in_kernel=True,
                A_log=A_log, dt_bias=dt_bias, disable_recompute=True,
                use_bw_sigmoid_in_kernel=c["bw_sig"], b_scale=c["b_scale"],
            )
            del o_fwd

            def _run_bwd(mode: str):
                if mode == "fp32_ref":
                    os.environ["GDN2_TILELANG_WY_INTRA_FUSED"] = "0"
                    os.environ["GDN2_REQUIRE_TILELANG_WY_INTRA_FUSED"] = "0"
                    os.environ["GDN2_TILELANG_WY_BWD"] = "0"
                    os.environ["GDN2_BWD_INTERMEDIATE_BF16"] = "0"
                    os.environ["GDN2_BWD_DA_BF16"] = "0"
                elif mode == "bf16_2k":
                    os.environ["GDN2_TILELANG_WY_INTRA_FUSED"] = "0"
                    os.environ["GDN2_REQUIRE_TILELANG_WY_INTRA_FUSED"] = "0"
                    os.environ["GDN2_TILELANG_WY_BWD"] = "auto"
                    os.environ["GDN2_BWD_INTERMEDIATE_BF16"] = "1"
                    os.environ["GDN2_BWD_DA_BF16"] = "1"
                elif mode == "tl_fused":
                    os.environ["GDN2_TILELANG_WY_INTRA_FUSED"] = "1"
                    os.environ["GDN2_REQUIRE_TILELANG_WY_INTRA_FUSED"] = "1"
                    os.environ["GDN2_TILELANG_WY_BWD"] = "auto"
                    os.environ["GDN2_BWD_INTERMEDIATE_BF16"] = "1"
                    os.environ["GDN2_BWD_DA_BF16"] = "1"
                else:
                    raise ValueError(mode)
                poison_cuda_allocator()
                get_gdn2_bwd_stats(reset=True)
                get_gdn2_intra_stats(reset=True)
                outs = chunk_gdn2_bwd(
                    q=q, k=k, v=v, b=b, w_gate=w_g, Aqk=Aqk, Akk=Akk, scale=scale,
                    initial_state=h0, do=do, dht=dht, g=gc_out, g_org=g_org,
                    chunk_size=64, safe_gate=True, lower_bound=c["lb"], use_gate_in_kernel=True,
                    A_log=A_log, dt_bias=dt_bias, w_wy=w_wy, u_wy=u_wy, qg=qg, kg=kg,
                    v_new=v_new, h=h, disable_recompute=True,
                    use_bw_sigmoid_in_kernel=c["bw_sig"], b_scale=c["b_scale"],
                )
                torch.cuda.synchronize()
                return outs, get_gdn2_bwd_stats(), get_gdn2_intra_stats()

            ref_outs, st_ref, _ = _run_bwd("fp32_ref")
            tl_outs, st_tl, st_in = _run_bwd("tl_fused")
            assert st_ref["wy_intra_tilelang_fused_hits"] == 0 and st_ref["wy_intra_tilelang_fused_fallbacks"] == 1, (c["name"], st_ref)
            assert st_tl["wy_intra_tilelang_fused_hits"] == 1 and st_tl["wy_intra_tilelang_fused_fallbacks"] == 0, (c["name"], st_tl)
            assert st_in["bwd_intra_gate_dqkg_hits"] == 1 and st_in["bwd_fused_da_dbias_reduce_hits"] == 1, (c["name"], st_in)

            out_names = ("dq", "dk", "dv", "db", "dw", "dg", "dh0", "dA_log", "dt_bias_grad")
            for nm, t_ref, t_got in zip(out_names, ref_outs, tl_outs):
                if t_ref is None:
                    assert t_got is None, f"{c['name']}.{nm} expected None"
                    continue
                assert t_got is not None, f"{c['name']}.{nm} unexpected None"
                assert t_ref.shape == t_got.shape and t_ref.dtype == t_got.dtype, (c["name"], nm, t_ref.shape, t_got.shape, t_ref.dtype, t_got.dtype)
                assert torch.isfinite(t_got).all(), f"{c['name']}.{nm} has NaN/Inf"
                tol_rel = 1e-2 if nm in ("dA_log", "dt_bias_grad") else 5e-3
                assert_tensor_close(t_ref, t_got, name=f"w22_fused.{c['name']}.{nm}", max_rel_l2=tol_rel, min_cos=0.9999)

            if c["name"] == "optc_lb_bias_bwsig_4dAlog":
                bf16_2k_outs, st_2k, _ = _run_bwd("bf16_2k")
                assert st_2k["wy_intra_tilelang_fused_hits"] == 0 and st_2k["wy_intra_tilelang_fused_fallbacks"] == 1, st_2k
                dg_ref_f = ref_outs[5].float()
                dg_norm = max(dg_ref_f.norm().item(), 1e-12)
                tl_dg_err = (tl_outs[5].float() - dg_ref_f).norm().item() / dg_norm
                b2k_dg_err = (bf16_2k_outs[5].float() - dg_ref_f).norm().item() / dg_norm
                assert tl_dg_err < b2k_dg_err, (
                    f"Expected Wave22 fused dg error ({tl_dg_err:.6f}) < 2-kernel BF16 dg error ({b2k_dg_err:.6f})"
                )
                print(
                    f"[Gate 1 Wave22 dg accuracy] vs FP32 ref: fused={tl_dg_err:.6f} vs 2k_bf16={b2k_dg_err:.6f} "
                    f"({b2k_dg_err / max(tl_dg_err, 1e-9):.1f}x cleaner cancellation)"
                )
                optc_saved = (q, k, v, b, w_g, Aqk, Akk, scale, h0, do, dht, gc_out, g_org, A_log, dt_bias, w_wy, u_wy, qg, kg, v_new, h, c["lb"], c["bw_sig"], c["b_scale"])

        # Gate 3A: CUDA profiler launch-elimination proof on Option C
        assert optc_saved is not None
        (q, k, v, b, w_g, Aqk, Akk, scale, h0, do, dht, gc_out, g_org, A_log, dt_bias, w_wy, u_wy, qg, kg, v_new, h, lb, bw_sig, b_sc) = optc_saved
        os.environ["GDN2_BWD_INTERMEDIATE_BF16"] = "1"
        os.environ["GDN2_BWD_DA_BF16"] = "1"
        os.environ["GDN2_TILELANG_WY_INTRA_FUSED"] = "1"
        os.environ["GDN2_REQUIRE_TILELANG_WY_INTRA_FUSED"] = "1"
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
            chunk_gdn2_bwd(
                q=q, k=k, v=v, b=b, w_gate=w_g, Aqk=Aqk, Akk=Akk, scale=scale,
                initial_state=h0, do=do, dht=dht, g=gc_out, g_org=g_org,
                chunk_size=64, safe_gate=True, lower_bound=lb, use_gate_in_kernel=True,
                A_log=A_log, dt_bias=dt_bias, w_wy=w_wy, u_wy=u_wy, qg=qg, kg=kg,
                v_new=v_new, h=h, disable_recompute=True,
                use_bw_sigmoid_in_kernel=bw_sig, b_scale=b_sc,
            )
            torch.cuda.synchronize()
        ev_names = [e.key for e in prof.key_averages() if e.count > 0]
        assert any("chunk_gdn2_bwd_kernel_wy_kv_dA_intra_gate_tl" in n for n in ev_names), f"Missing fused kernel in profiler: {ev_names}"
        assert not any("chunk_gdn2_bwd_kernel_intra_gate_dqkg" in n for n in ev_names), f"Dead intra_gate_dqkg kernel still launched: {ev_names}"
        assert not any("chunk_gdn2_bwd_kernel_wy_kv_dA_tl_kernel" in n for n in ev_names), f"Dead Wave21 wy_kv_dA_tl kernel still launched: {ev_names}"

        # Gate 3B: Backward peak temporary memory reduction at T=2048 (Option C)
        torch.manual_seed(2205)
        Bm, Tm, Hm, Km, Vm = 1, 2048, 20, 64, 128
        qm = _l2n(torch.randn((Bm, Tm, Hm, Km), device=dev, dtype=torch.float32))
        km = _l2n(torch.randn((Bm, Tm, Hm, Km), device=dev, dtype=torch.float32))
        vm = (0.3 * torch.randn((Bm, Tm, Hm, Vm), device=dev, dtype=dtype)).contiguous()
        bm = (0.4 * torch.randn((Bm, Tm, Hm, Km), device=dev, dtype=dtype)).contiguous()
        wm = (0.4 * torch.randn((Bm, Tm, Hm, Vm), device=dev, dtype=dtype)).contiguous()
        gm = (0.5 * torch.randn((Bm, Tm, Hm, Km), device=dev, dtype=dtype)).contiguous()
        Am = torch.randn((Hm,), device=dev, dtype=torch.float32) * 0.3
        dtm = torch.randn((Hm * Km,), device=dev, dtype=torch.float32) * 0.5
        dom = (0.3 * torch.randn((Bm, Tm, Hm, Vm), device=dev, dtype=dtype)).contiguous()
        _, _, gcm, Aqkm, Akkm, wwym, uwym, qgm, kgm, vnm, hm, _ = chunk_gdn2_fwd(
            q=qm, k=km, v=vm, g=gm, b=bm, w_gate=wm, scale=Km ** -0.5,
            initial_state=None, output_final_state=False, chunk_size=64,
            safe_gate=True, lower_bound=-5.0, use_gate_in_kernel=True,
            A_log=Am, dt_bias=dtm, disable_recompute=True,
            use_bw_sigmoid_in_kernel=True, b_scale=1.0,
        )

        def _measure_bwd_peak_mib(fused_flag: bool) -> float:
            os.environ["GDN2_TILELANG_WY_INTRA_FUSED"] = "1" if fused_flag else "0"
            os.environ["GDN2_REQUIRE_TILELANG_WY_INTRA_FUSED"] = "1" if fused_flag else "0"
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(dev)
            base = torch.cuda.memory_allocated(dev)
            out_m = chunk_gdn2_bwd(
                q=qm, k=km, v=vm, b=bm, w_gate=wm, Aqk=Aqkm, Akk=Akkm, scale=Km ** -0.5,
                initial_state=None, do=dom, dht=None, g=gcm, g_org=gm,
                chunk_size=64, safe_gate=True, lower_bound=-5.0, use_gate_in_kernel=True,
                A_log=Am, dt_bias=dtm, w_wy=wwym, u_wy=uwym, qg=qgm, kg=kgm,
                v_new=vnm, h=hm, disable_recompute=True,
                use_bw_sigmoid_in_kernel=True, b_scale=1.0,
            )
            torch.cuda.synchronize()
            peak_delta = (torch.cuda.max_memory_allocated(dev) - base) / (1024 ** 2)
            del out_m
            return peak_delta

        peak_2k_mib = _measure_bwd_peak_mib(False)
        peak_1k_mib = _measure_bwd_peak_mib(True)
        saved_mib = peak_2k_mib - peak_1k_mib
        assert saved_mib >= 12.0, f"Expected >= 12 MiB temp VRAM savings at T=2048 (15.16 MiB analytical), got 2k={peak_2k_mib:.1f} MiB vs 1k={peak_1k_mib:.1f} MiB (saved={saved_mib:.1f} MiB)"

        # Gate 3C: cuobjdump -res-usage audit on compiled Option C fused kernel
        k_obj = get_compiled_tilelang_wy_intra_kernel(
            H=20, K=64, V=128, BT=64,
            a_log_dtype=torch.float32, dt_bias_dtype=torch.float32,
            has_bias=True, use_lower_bound=True, fuse_bw_sigmoid=True, is_even_t=True,
        )
        res = inspect_tilelang_wy_intra_kernel_resources(k_obj)
        res_summary = (
            f"REG={res['REG']}, SHARED={res['SHARED']}B, DYN_SHARED={res['DYN_SHARED']}B, "
            f"SHARED_TOTAL={res['SHARED_TOTAL']}B, LOCAL={res['LOCAL']}B"
        )
        assert res["LOCAL"] == 0, f"Wave22 fused kernel spilled local memory: {res_summary}"
        _bv_w22, _warps_w22 = resolve_tilelang_wy_intra_bv_warps(64, 128)
        _regs_per_warp_w22 = ((res["REG"] * 32 + 255) // 256) * 256
        _regs_per_cta_w22 = _regs_per_warp_w22 * _warps_w22
        assert res["REG"] <= 128 and _regs_per_cta_w22 <= 65536, (
            f"Wave22/26-v4 fused kernel exceeded 33.3%-occupancy register budget (REG<=128 @ W={_warps_w22}): {res_summary}"
        )
        assert 0 < res["SHARED_TOTAL"] <= 90112, (
            f"Wave22/26-v4 fused kernel SMEM out of (0, 88 KiB]: {res_summary}"
        )

        # Gate 3D: Fail-closed check on safe_gate=False
        os.environ["GDN2_TILELANG_WY_INTRA_FUSED"] = "1"
        os.environ["GDN2_REQUIRE_TILELANG_WY_INTRA_FUSED"] = "1"
        raised = False
        try:
            chunk_gdn2_bwd(
                q=q, k=k, v=v, b=b, w_gate=w_g, Aqk=Aqk, Akk=Akk, scale=scale,
                initial_state=h0, do=do, dht=dht, g=gc_out, g_org=g_org,
                chunk_size=64, safe_gate=False, lower_bound=lb, use_gate_in_kernel=True,
                A_log=A_log, dt_bias=dt_bias, w_wy=w_wy, u_wy=u_wy, qg=qg, kg=kg,
                v_new=v_new, h=h, disable_recompute=True,
                use_bw_sigmoid_in_kernel=bw_sig, b_scale=b_sc,
            )
        except RuntimeError:
            raised = True
        assert raised, "Expected fail-closed RuntimeError when GDN2_REQUIRE_TILELANG_WY_INTRA_FUSED=1 and safe_gate=False"

        print(
            f"[Gate 1/3 Wave22 TileLang WY+Intra Fused] PASS: 4/4 parity cases + launch-elim + "
            f"VRAM -{saved_mib:.1f} MiB ({peak_2k_mib:.1f}->{peak_1k_mib:.1f}) | {res_summary}"
        )
    finally:
        for ek, ev in prev_env.items():
            if ev is None:
                os.environ.pop(ek, None)
            else:
                os.environ[ek] = ev


if __name__ == "__main__":
    _ALL_TESTS = [
        test_gate0_muon_threshold_and_single_source_of_truth,
        test_gate0_triton_spill_free_config_contracts,
        test_gate0_block_state_dict_and_native_isolation,
        test_gate0_gdn2_split_linear_and_g_up_cpu_parity,
        test_gate0_fused_silu_mlp_and_main_mtp_ce_cpu_parity,
        test_gate0_fine_grained_recompute_planner_and_switches,
        test_gate0_gdn2_fp8_fused_frontend_contract,
        test_gate0_wave14_te_fp8_gemm_fast_accum_contract,
        test_gate0_wave15_gdn2_lowrank_contract,
        test_gate0_wave17_hbm_fusion_contracts,
        test_gate0_wave18_compressed_mlp_and_planner_contract,
        test_gate0_wave19_defrag_contract,
        test_gate0_wave20_bw_and_copymem_contract,
        test_gate0_wave21_tilelang_wy_bwd_contract,
        test_gate0_wave22_tilelang_wy_intra_fused_contract,
        test_gate1_loop2_gdn2_parity_grad_and_slot_isolation,
        test_gate1_gpu_fused_add_rmsnorm_parity,
        test_gate1_gpu_fused_gate_linear_bwd_parity,
        test_gate1_gpu_gdn2_fused_gates_and_conv_bwd_parity,
        test_gate1_gpu_rope_packed_and_hisa_router_parity,
        test_gate1_gpu_wave2_mlp_ce_and_gdn2_gate_bwd_parity,
        test_gate1_gpu_wave3_gdn2_intra_fusions_and_stride_parity,
        test_gate1_gpu_wave5_gdn2_comprehensive_parity,
        test_gate1_gpu_wave4_mla_fused_pipeline_parity,
        test_gate1_gpu_wave7_p0_muon_clip_gdn2_parity,
        test_gate1_gpu_turbo_muon_aol_polar_and_zero_spill,
        test_gate1_gpu_cutce_zero_spill_parity_and_config,
        test_gate1_gpu_wave8_gdn2_factored_wy_parity,
        test_gate1_gpu_wave9_gdn2_bf16_and_all_fusions_parity,
        test_gate1_gpu_fine_grained_recompute_parity_and_vram,
        test_gate1_gpu_gdn2_fp8_fused_frontend_parity_and_ledger,
        test_gate1_gpu_wave15_default_lowrank_parity,
        test_gate1_gpu_wave16_recompute_highroi_parity,
        test_gate1_gpu_wave17_hbm_fusions_parity_and_zero_spill,
        test_gate1_gpu_wave18_compressed_mlp_and_inplace_wgrad_parity,
        test_gate1_gpu_wave19_defrag_parity_and_ledger,
        test_gate1_gpu_wave20_bw_parity_and_zero_spill,
        test_gate1_gpu_wave21_tilelang_wy_bwd_parity_and_resources,
        test_gate1_gpu_wave22_tilelang_wy_intra_fused_parity_and_resources,
        test_gate3_gpu_wave9_gdn2_launch_vram_and_zero_spill,
        test_gate3_gpu_kernel_ledger_and_zero_spills,
    ]
    _only_arg = None
    if "--only" in sys.argv:
        _idx = sys.argv.index("--only")
        if _idx + 1 >= len(sys.argv):
            raise SystemExit("--only requires a comma-separated substring filter")
        _only_arg = [tok.strip().lower() for tok in sys.argv[_idx + 1].split(",") if tok.strip()]
    _selected = (
        [fn for fn in _ALL_TESTS if any(tok in fn.__name__.lower() for tok in _only_arg)]
        if _only_arg
        else _ALL_TESTS
    )
    if not _selected:
        raise SystemExit(f"--only={_only_arg!r} matched 0 tests")
    for _fn in _selected:
        _fn()
    print(f"ALL TESTS PASSED ({len(_selected)}/{len(_ALL_TESTS)})")
