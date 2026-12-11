"""Wave 24 MLA Task C verification suite:
- Gate 0 (CPU):
  1. state_dict() invariance with block.attn_fuses_norm=True (1-tuple _in_norm_holder),
     plus CPU fallback fwd/bwd parity across forward, forward_logical_chunk, forward_prefill, decode_step.
  2. PaddedTEManagedLinear (548->560) logical weight export & padding contract.
  3. Fail-closed MLA_REQUIRE_FP8_FUSED_PIPELINE=1 and strict env-flag validation.
  4. Preservation of all 12 legacy _MLA_PIPELINE_STATS keys & get_wave24_mla_stats reset.
- Gate 1/3 (GPU SM89+ with NVIDIA TE, skipped cleanly on CPU):
  1. 2-step DelayedScaling (step 0 -> step 1 amax/scale update) parity vs unfused TE FP8 MLA reference:
     - headwise (padded 548->560) & elementwise (1808)
     - Local Chunk 0 + Remote Chunk 1 (detached history)
     - MLA_QKV_A_PRECISION in ("fp8", "bf16")
     - Full Block with block.attn_fuses_norm=True
  2. poison_cuda_allocator() NaN check proving padded cols 548:560 never leak NaNs into amax/dx/dw.
  3. Saved-tensor byte reduction assertion via torch.autograd.graph.saved_tensors_hooks.
  4. Gate 3: 0 PTX register spills across all Wave 24 Triton kernels.
  5. --mutate Mutation Self-Check hook proving tests fail on injected bugs.
"""
from __future__ import annotations

import argparse
import copy
import os
import re
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def poison_cuda_allocator(device: str = "cuda", n_bytes: int = 32 * 1024 * 1024) -> None:
    buf = torch.empty(n_bytes // 4, dtype=torch.float32, device=device)
    buf.fill_(float("nan"))
    del buf
    torch.cuda.synchronize()


def _rel_l2_and_cos(ref: torch.Tensor, tst: torch.Tensor) -> tuple[float, float, float]:
    rf = ref.detach().float().reshape(-1)
    tf = tst.detach().float().reshape(-1)
    diff = tf - rf
    ref_norm = float(rf.norm().item())
    diff_norm = float(diff.norm().item())
    rel_l2 = diff_norm / max(ref_norm, 1e-12)
    cos = float(F.cosine_similarity(rf.unsqueeze(0), tf.unsqueeze(0)).item()) if ref_norm > 1e-12 else 1.0
    max_abs = float(diff.abs().max().item()) if diff.numel() else 0.0
    return rel_l2, cos, max_abs


def assert_tensor_close(
    ref: torch.Tensor,
    tst: torch.Tensor,
    *,
    name: str,
    max_rel_l2: float,
    min_cos: float = 0.995,
) -> None:
    assert ref.shape == tst.shape, f"{name}: shape mismatch {ref.shape} vs {tst.shape}"
    assert torch.isfinite(tst).all(), f"{name}: non-finite values detected!"
    rel_l2, cos, max_abs = _rel_l2_and_cos(ref, tst)
    assert rel_l2 <= max_rel_l2 and cos >= min_cos, (
        f"{name} PARITY FAIL: rel_l2={rel_l2:.6e} (limit {max_rel_l2}), "
        f"cos={cos:.6f} (min {min_cos}), max_abs={max_abs:.6e}"
    )


@contextmanager
def _env_override(**kwargs: str | None):
    saved = {k: os.environ.get(k) for k in kwargs}
    try:
        for k, v in kwargs.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        yield
    finally:
        for k, prev in saved.items():
            if prev is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = prev


def _make_mla_block_cfg(
    *,
    n_embd: int = 1280,
    n_head: int = 20,
    q_rank: int = 256,
    kv_rank: int = 256,
    block_size: int = 256,
    granularity: str = "headwise",
    head_specific: bool = True,
    activation: str = "sigmoid",
    mla_qkv_a_precision: str = "fp8",
    fp8_enabled: bool = False,
    landmark_backend: str = "triton",
    remote_top_m: int = 16,
    recompute_prefix: str = "1",
):
    from speed.model.config import GPTConfig

    cfg = GPTConfig()
    # Set layer_idx=3 as MLA when kda_to_mla_ratio=3 (layers 0,1,2=KDA, layer 3=MLA)
    for k, v in (
        ("n_layer", 4),
        ("n_embd", n_embd),
        ("n_head", n_head),
        ("block_size", block_size),
        ("kimi_linear_enabled", True),
        ("kda_to_mla_ratio", 3),
        ("kda_mixer", "gdn2"),
        ("mla_kv_rank", kv_rank),
        ("mla_q_rank", q_rank),
        ("mla_qk_nope_head_dim", 48),
        ("mla_qk_rope_head_dim", 16),
        ("mla_v_head_dim", 64),
        ("mla_use_nope", True),
        ("mla_attention_backend", "sdpa"),
        ("mla_fuse_qkv_rope_pack", True),
        ("mla_fuse_gate_o_proj", False),
        ("mla_qkv_a_precision", mla_qkv_a_precision),
        ("mla_recompute_prefix", recompute_prefix),
        ("landmark_enabled", True),
        ("landmark_backend", landmark_backend),
        ("landmark_block_size", 64),
        ("landmark_remote_top_m", remote_top_m),
        ("landmark_remote_route_tile", 64),
        ("landmark_remote_route_query_chunk", 2048),
        ("hisa_enabled", False),
        ("hisa_block_top_m", remote_top_m),
        ("hisa_token_top_k", 0),
        ("gated_attention_enabled", True),
        ("gated_attention_position", "sdpa"),
        ("gated_attention_granularity", granularity),
        ("gated_attention_head_specific", head_specific),
        ("gated_attention_activation", activation),
        ("fuse_rmsnorm", False),
        ("bias", False),
        ("fp8_enabled", fp8_enabled),
        ("fp8_scope", "mla_proj"),
        ("fp8_recipe", "delayed"),
        ("fp8_format", "hybrid"),
        ("fp8_cache_weights", True),
        ("fp8_mlp_checkpoint", "0"),
        ("sm120_fp4_enabled", False),
        ("loop_steps", 1),
        ("activation_checkpoint_mode", "off"),
        ("kda_block_checkpoint", False),
    ):
        setattr(cfg, k, v)
    return cfg


# ---------------------------------------------------------------------------
# Gate 0: Zero-GPU CPU Contracts
# ---------------------------------------------------------------------------

def test_gate0_state_dict_invariance_and_fallback_parity() -> None:
    """Verify block.attn_fuses_norm=True keeps 100% state_dict invariance and exact CPU parity."""
    from speed.mla.fused_pipeline import (
        get_mla_pipeline_stats,
        get_wave24_mla_stats,
    )
    from speed.mla.optimize import install_mla_optimizations
    from speed.model.block import Block

    torch.manual_seed(2401)
    cfg = _make_mla_block_cfg(
        n_embd=128,
        n_head=2,
        q_rank=64,
        kv_rank=64,
        block_size=128,
        granularity="headwise",
        fp8_enabled=False,
        landmark_backend="reference",
        remote_top_m=0,
    )
    # layer_idx=3 is MLA under kda_to_mla_ratio=3
    blk_ref = Block(cfg, layer_idx=3)
    assert blk_ref.mixer_kind == "MLA"
    blk_opt = copy.deepcopy(blk_ref)

    sd_before = {k: v.detach().clone() for k, v in blk_opt.state_dict().items()}
    with _env_override(MLA_FUSED_PIPELINE="1", MLA_FUSE_IN_NORM="1", MLA_REQUIRE_FUSED="0", MLA_REQUIRE_FP8_FUSED_PIPELINE="0"):
        summary = install_mla_optimizations(blk_opt, cfg)

    assert summary["fused_pipeline"] is True
    assert summary["fused_in_norm"] == 1
    assert blk_opt.attn_fuses_norm is True
    assert isinstance(getattr(blk_opt.attn, "_in_norm_holder", None), tuple)
    assert blk_opt.attn._in_norm_holder == (blk_opt.ln_1,)
    assert "ln_1" not in blk_opt.attn._modules, "ln_1 MUST NOT be registered as a submodule of attn!"

    sd_after = {k: v for k, v in blk_opt.state_dict().items() if not k.endswith("._extra_state")}
    assert list(sd_before.keys()) == list(sd_after.keys()), (
        f"state_dict keys drifted: {set(sd_before.keys()) ^ set(sd_after.keys())}"
    )
    for k in sd_before:
        assert torch.equal(sd_before[k], sd_after[k]), f"Weight drift on {k}"

    # Verify CPU fallback applies ln_1 ONCE (not 0x or 2x!) across forward, forward_logical_chunk,
    # forward_prefill, and decode_step.
    x = torch.randn(1, 64, 128)
    dy = torch.randn_like(x)
    with _env_override(MLA_FUSED_PIPELINE="1", MLA_FUSE_IN_NORM="1", MLA_REQUIRE_FUSED="0", MLA_REQUIRE_FP8_FUSED_PIPELINE="0"):
        get_mla_pipeline_stats(reset=True)
        get_wave24_mla_stats(reset=True)

        # 1. Block.forward (uses attn_fuses_norm=True -> fallback inside run_fused_mla_forward applies ln_1)
        xr = x.clone().requires_grad_(True)
        xo = x.clone().requires_grad_(True)
        yr = blk_ref(xr)
        yo = blk_opt(xo)
        yr.backward(dy)
        yo.backward(dy)
        assert_tensor_close(yr, yo, name="cpu_fallback_forward_y", max_rel_l2=1e-6, min_cos=0.999999)
        assert_tensor_close(xr.grad, xo.grad, name="cpu_fallback_forward_dx", max_rel_l2=1e-6, min_cos=0.999999)
        assert_tensor_close(
            blk_ref.ln_1.weight.grad,
            blk_opt.ln_1.weight.grad,
            name="cpu_fallback_forward_dln1",
            max_rel_l2=1e-6,
            min_cos=0.999999,
        )

        # 2. Block.forward_logical_chunk
        blk_ref.zero_grad(set_to_none=True)
        blk_opt.zero_grad(set_to_none=True)
        xr2 = x.clone().requires_grad_(True)
        xo2 = x.clone().requires_grad_(True)
        yr2, _ = blk_ref.forward_logical_chunk(xr2, memory=None, max_history_tokens=0)
        yo2, _ = blk_opt.forward_logical_chunk(xo2, memory=None, max_history_tokens=0)
        yr2.backward(dy)
        yo2.backward(dy)
        assert_tensor_close(yr2, yo2, name="cpu_fallback_logical_y", max_rel_l2=1e-6, min_cos=0.999999)
        assert_tensor_close(xr2.grad, xo2.grad, name="cpu_fallback_logical_dx", max_rel_l2=1e-6, min_cos=0.999999)
        assert_tensor_close(
            blk_ref.ln_1.weight.grad,
            blk_opt.ln_1.weight.grad,
            name="cpu_fallback_logical_dln1",
            max_rel_l2=1e-6,
            min_cos=0.999999,
        )

        # 3. Block.forward_prefill & Block.decode_step (keep self.ln_1(x) unchanged!)
        blk_ref.eval()
        blk_opt.eval()
        with torch.no_grad():
            xp = torch.randn(1, 64, 128)
            yp_r, cache_r = blk_ref.forward_prefill(xp, max_cache_len=128)
            yp_o, cache_o = blk_opt.forward_prefill(xp, max_cache_len=128)
            assert_tensor_close(yp_r, yp_o, name="cpu_prefill_y", max_rel_l2=1e-6, min_cos=0.999999)
            xd = torch.randn(1, 1, 128)
            yd_r, _ = blk_ref.decode_step(xd, cache=cache_r)
            yd_o, _ = blk_opt.decode_step(xd, cache=cache_o)
            assert_tensor_close(yd_r, yd_o, name="cpu_decode_y", max_rel_l2=1e-6, min_cos=0.999999)

    print("[Gate 0] PASS: state_dict invariance & CPU fallback fwd/bwd/prefill/decode parity")


def test_gate0_padded_linear_logical_export() -> None:
    """Verify PaddedTEManagedLinear (548->560) logical export contract & logical_linear_weight."""
    from speed.fp8.modules import PaddedTEManagedLinear
    from speed.mla.native import logical_linear_weight

    # 1. Verify logical_linear_weight on a padded-like linear (works on CPU without TE)
    class _MockPaddedLinear(nn.Module):
        def __init__(self, in_f: int, logical_out: int):
            super().__init__()
            padded_out = ((logical_out + 15) // 16) * 16
            self.in_features = in_f
            self.logical_out_features = logical_out
            self.padded_out_features = padded_out
            self.out_features = padded_out
            self.weight = nn.Parameter(torch.randn(padded_out, in_f))
            with torch.no_grad():
                self.weight[logical_out:].zero_()

    mock_pad = _MockPaddedLinear(1280, 548)
    assert mock_pad.out_features == 560
    lw = logical_linear_weight(mock_pad)
    assert tuple(lw.shape) == (548, 1280)
    assert torch.equal(lw, mock_pad.weight[:548])

    # 2. If TE is installed, verify real PaddedTEManagedLinear logical state_dict round-trip
    if PaddedTEManagedLinear is not None:
        mod = PaddedTEManagedLinear(1280, 548, bias=False, params_dtype=torch.bfloat16, device="cpu")
        assert mod.logical_out_features == 548
        assert mod.padded_out_features == 560
        assert tuple(mod.weight.shape) == (560, 1280)
        assert (mod.weight[548:] == 0).all()
        sd = mod.state_dict()
        assert tuple(sd["weight"].shape) == (548, 1280), f"Expected logical (548, 1280), got {tuple(sd['weight'].shape)}"
        mod2 = PaddedTEManagedLinear(1280, 548, bias=False, params_dtype=torch.bfloat16, device="cpu")
        mod2.load_state_dict(sd, strict=False)
        assert torch.equal(mod2.weight[:548], sd["weight"])
        assert (mod2.weight[548:] == 0).all()
        print("[Gate 0] PASS: PaddedTEManagedLinear (548->560) real TE logical export & load")
    else:
        print("[Gate 0] PASS: PaddedTEManagedLinear (548->560) logical_linear_weight contract (TE absent on CPU)")


def test_gate0_fail_closed_flags_and_stats_contract() -> None:
    """Verify legacy 12-key _MLA_PIPELINE_STATS preservation, Wave 24 stats reset, and fail-closed env flags."""
    from speed.mla.fused_pipeline import (
        _MLA_PIPELINE_STATS,
        _resolve_mla_fp8_fused_pipeline,
        _resolve_mla_fuse_in_norm_policy,
        _resolve_mla_require_fp8_fused_pipeline,
        _resolve_mla_slim_saved_act,
        get_mla_pipeline_stats,
        get_wave24_mla_stats,
    )
    from speed.mla.native import NativeMLASelfAttention
    from speed.mla.optimize import install_mla_optimizations

    expected_legacy_keys = {
        "local_fused_hits",
        "remote_fused_hits",
        "fallback_hits",
        "last_fallback_reason",
        "prefix_cached_hits",
        "prefix_recompute_hits",
        "active_block_skip_calls",
        "lse_log2_hits",
        "free_do_bhtd_hits",
        "fwd_3cta_hits",
        "dkdv_qt64_hits",
        "dkdv_hoist_dp_hits",
    }
    assert set(_MLA_PIPELINE_STATS.keys()) == expected_legacy_keys, (
        f"Legacy _MLA_PIPELINE_STATS keys drifted: {set(_MLA_PIPELINE_STATS.keys()) ^ expected_legacy_keys}"
    )

    # Stats reset round-trip
    st_w24 = get_wave24_mla_stats(reset=True)
    for k, v in st_w24.items():
        if k == "last_fallback_reason":
            assert v is None or isinstance(v, str)
        else:
            assert isinstance(v, int)
    st_w24_clean = get_wave24_mla_stats(reset=False)
    for k, v in st_w24_clean.items():
        assert (v is None) if k == "last_fallback_reason" else (v == 0), f"Reset failed on {k}={v!r}"

    # Invalid env var values must raise RuntimeError fail-closed
    for env_key, fn in (
        ("MLA_FP8_FUSED_PIPELINE", _resolve_mla_fp8_fused_pipeline),
        ("MLA_REQUIRE_FP8_FUSED_PIPELINE", _resolve_mla_require_fp8_fused_pipeline),
        ("MLA_FUSE_IN_NORM", _resolve_mla_fuse_in_norm_policy),
        ("MLA_SLIM_SAVED_ACT", _resolve_mla_slim_saved_act),
    ):
        with _env_override(**{env_key: "bogus_value"}):
            raised = False
            try:
                fn()
            except RuntimeError:
                raised = True
            assert raised, f"{env_key}=bogus_value failed to raise RuntimeError"

    # Fail-closed MLA_REQUIRE_FP8_FUSED_PIPELINE=1 on CPU input
    cfg = _make_mla_block_cfg(n_embd=128, n_head=2, q_rank=64, kv_rank=64, block_size=128)
    mla = NativeMLASelfAttention(cfg, layer_idx=0)
    with _env_override(MLA_FUSED_PIPELINE="1", MLA_REQUIRE_FP8_FUSED_PIPELINE="1", MLA_REQUIRE_FUSED="0"):
        install_mla_optimizations(mla, cfg)
        get_mla_pipeline_stats(reset=True)
        get_wave24_mla_stats(reset=True)
        raised_req = False
        try:
            mla(torch.randn(1, 64, 128))
        except RuntimeError as exc:
            raised_req = "MLA_REQUIRE_FP8_FUSED_PIPELINE=1" in str(exc)
        assert raised_req, "MLA_REQUIRE_FP8_FUSED_PIPELINE=1 failed to fail-closed on CPU!"
        st_after = get_wave24_mla_stats(reset=True)
        assert st_after["fp8_fallback_hits"] == 1
        assert st_after["last_fallback_reason"] is not None
        get_mla_pipeline_stats(reset=True)

    print("[Gate 0] PASS: Legacy 12-key stats preserved, Wave 24 stats reset, fail-closed env flags verified")


# ---------------------------------------------------------------------------
# Gate 1 & Gate 3: GPU SM89+ TE FP8 Parity, NaN Poisoning, Saved-Act Slimming, 0 Spills
# ---------------------------------------------------------------------------

def _gpu_te_sm89_available() -> tuple[bool, str]:
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        return False, "no CUDA BF16"
    cc = torch.cuda.get_device_capability(0)
    if cc < (8, 9):
        return False, f"CC {cc} < (8, 9)"
    from speed.fp8.runtime import USE_TE, te
    if not USE_TE or te is None:
        return False, "NVIDIA Transformer Engine unavailable"
    return True, f"SM{cc[0]}{cc[1]}"


def _build_te_fp8_mla_block(
    base_sd: dict[str, torch.Tensor],
    cfg: Any,
    *,
    fused: bool,
):
    """Build a fresh TE FP8 MLA Block in an isolated FP8GlobalStateManager session."""
    from transformer_engine.pytorch.quantization import FP8GlobalStateManager
    from speed.fp8.converter import apply_fp8_training_if_enabled, verify_fp8_precision_contract
    from speed.fp8.runtime import build_te_fp8_recipe, configure_fp8_runtime
    from speed.mla.optimize import install_mla_optimizations
    from speed.model.block import Block

    FP8GlobalStateManager.reset()
    recipe, _ = build_te_fp8_recipe(cfg)
    configure_fp8_runtime(enabled=True, recipe=recipe, cache_weights=True)

    blk = Block(cfg, layer_idx=3).to(device="cuda", dtype=torch.bfloat16)
    blk.load_state_dict(base_sd)
    env_kw = (
        {
            "MLA_FUSED_PIPELINE": "1",
            "MLA_FP8_FUSED_PIPELINE": "1",
            "MLA_FUSE_IN_NORM": "1",
            "MLA_SLIM_SAVED_ACT": "1",
        }
        if fused
        else {
            "MLA_FUSED_PIPELINE": "0",
            "MLA_FP8_FUSED_PIPELINE": "0",
            "MLA_FUSE_IN_NORM": "0",
            "MLA_REQUIRE_FUSED": "0",
            "MLA_REQUIRE_FP8_FUSED_PIPELINE": "0",
        }
    )
    with _env_override(**env_kw):
        install_mla_optimizations(blk, cfg)
        apply_fp8_training_if_enabled(blk, cfg)
        verify_fp8_precision_contract(blk, cfg)
    return blk, recipe


def _logical_grad(param_name: str, mod: nn.Module, grad: torch.Tensor) -> torch.Tensor:
    if param_name.endswith("qkv_a_proj.weight"):
        qkv_mod = mod.attn.qkv_a_proj
        l_log = getattr(qkv_mod, "logical_out_features", grad.size(0))
        return grad[:l_log]
    return grad


def test_gate1_gpu_2step_delayed_scaling_parity_and_nan_poison(mutate_scale: float | None = None) -> None:
    """2-step DelayedScaling (step 0 -> step 1 amax update) parity vs unfused TE FP8 MLA reference,
    across headwise (padded) & elementwise, Local Chunk 0 + Remote Chunk 1, qkv_a fp8 & bf16,
    with CUDA allocator NaN poisoning and isolated FP8GlobalStateManager sessions.
    """
    ok, info = _gpu_te_sm89_available()
    if not ok:
        print(f"[Gate 1] SKIP ({info}): Wave 24 TE FP8 MLA 2-step parity")
        return

    from speed.fp8.runtime import set_te_first_microbatch, te
    from speed.mla.fused_pipeline import get_mla_pipeline_stats, get_wave24_mla_stats
    from speed.model.block import Block

    # Matrix: (granularity, mla_qkv_a_precision, n_embd, n_head, q_rank, T, NP)
    # headwise (H=20, R=256) => 256+256+16+20 = 548 -> PaddedTEManagedLinear 560!
    # elementwise (H=20, R=256) => 256+256+16+1280 = 1808 -> TEManagedLinear!
    cases = [
        ("headwise", "fp8", 1280, 20, 256, 256, 1536),
        ("headwise", "bf16", 1280, 20, 256, 256, 1536),
        ("elementwise", "fp8", 1280, 20, 256, 256, 1536),
    ]

    get_mla_pipeline_stats(reset=True)
    get_wave24_mla_stats(reset=True)

    for gran, qkv_a_prec, C, H, R, T, NP in cases:
        torch.manual_seed(2400 + (0 if gran == "headwise" else 10) + (0 if qkv_a_prec == "fp8" else 1))
        cfg = _make_mla_block_cfg(
            n_embd=C,
            n_head=H,
            q_rank=R,
            kv_rank=R,
            block_size=T,
            granularity=gran,
            head_specific=True,
            activation="sigmoid",
            mla_qkv_a_precision=qkv_a_prec,
            fp8_enabled=True,
            landmark_backend="triton",
            remote_top_m=16,
            recompute_prefix="1",
        )
        base = Block(cfg, layer_idx=3).to(device="cuda", dtype=torch.bfloat16)
        base_sd = {k: v.detach().clone() for k, v in base.state_dict().items()}
        del base

        # Pre-generate identical inputs for 2 steps x (Chunk 0 local, Chunk 1 remote)
        step_inputs = []
        for _step in (0, 1):
            x0 = torch.randn((1, T, C), device="cuda", dtype=torch.bfloat16) * 0.5
            dy0 = torch.randn_like(x0) * 0.5
            hist_c = torch.randn((1, NP, R), device="cuda", dtype=torch.bfloat16) * 0.5
            hist_r = torch.randn((1, NP, 1, 16), device="cuda", dtype=torch.bfloat16) * 0.5
            mem_in = {"compressed_kv": hist_c, "k_rope": hist_r}
            x1 = torch.randn((1, T, C), device="cuda", dtype=torch.bfloat16) * 0.5
            dy1 = torch.randn_like(x1) * 0.5
            step_inputs.append(((x0, dy0, None), (x1, dy1, mem_in)))

        def _run_trajectory(fused: bool) -> dict[str, Any]:
            blk, recipe = _build_te_fp8_mla_block(base_sd, cfg, fused=fused)
            if fused:
                assert blk.attn_fuses_norm is True
                if gran == "headwise" and qkv_a_prec == "fp8":
                    assert getattr(blk.attn.qkv_a_proj, "logical_out_features", None) == 548
                    assert blk.attn.qkv_a_proj.out_features == 560
            env_kw = (
                {
                    "MLA_FUSED_PIPELINE": "1",
                    "MLA_FP8_FUSED_PIPELINE": "1",
                    "MLA_FUSE_IN_NORM": "1",
                    "MLA_SLIM_SAVED_ACT": "1",
                    "MLA_REQUIRE_FUSED": "1",
                    "MLA_REQUIRE_FP8_FUSED_PIPELINE": "1",
                }
                if fused
                else {
                    "MLA_FUSED_PIPELINE": "0",
                    "MLA_FP8_FUSED_PIPELINE": "0",
                    "MLA_FUSE_IN_NORM": "0",
                    "MLA_REQUIRE_FUSED": "0",
                    "MLA_REQUIRE_FP8_FUSED_PIPELINE": "0",
                }
            )
            records: dict[tuple[int, int], dict[str, Any]] = {}
            for step_idx, chunks in enumerate(step_inputs):
                for chunk_idx, (xc, dyc, mem_arg) in enumerate(chunks):
                    poison_cuda_allocator()
                    blk.zero_grad(set_to_none=True)
                    xi = xc.clone().requires_grad_(True)
                    set_te_first_microbatch(chunk_idx == 0)
                    with _env_override(**env_kw):
                        with te.fp8_autocast(enabled=True, fp8_recipe=recipe):
                            yi, mem_i = blk.forward_logical_chunk(
                                xi, memory=mem_arg, max_history_tokens=NP
                            )
                        if fused and mutate_scale is not None:
                            yi = yi * mutate_scale
                        yi.backward(dyc)
                    if fused and gran == "headwise" and qkv_a_prec == "fp8":
                        gq = blk.attn.qkv_a_proj.weight.grad
                        assert gq is not None and torch.isfinite(gq).all(), (
                            f"{gran}_{qkv_a_prec}_s{step_idx}_c{chunk_idx}: NaN in padded qkv_a grad!"
                        )
                        assert (gq[548:] == 0).all(), (
                            f"{gran}_{qkv_a_prec}_s{step_idx}_c{chunk_idx}: non-zero grad in padded rows 548:560!"
                        )
                    grads = {}
                    for pn, p in blk.named_parameters():
                        if pn.startswith("ln_1.") or pn.startswith("attn."):
                            assert p.grad is not None, f"missing grad for {pn}"
                            grads[pn] = _logical_grad(pn, blk, p.grad).detach().clone()
                    records[(step_idx, chunk_idx)] = {
                        "y": yi.detach().clone(),
                        "dx": xi.grad.detach().clone(),
                        "mem_c": mem_i["compressed_kv"].detach().clone(),
                        "mem_r": mem_i["k_rope"].detach().clone(),
                        "grads": grads,
                    }
            o_fwd_scale = float(blk.attn.o_proj.fp8_meta["scaling_fwd"].scale[0].item())
            o_bwd_scale = float(blk.attn.o_proj.fp8_meta["scaling_bwd"].scale[0].item())
            set_te_first_microbatch(None)
            return {
                "records": records,
                "o_fwd_scale": o_fwd_scale,
                "o_bwd_scale": o_bwd_scale,
            }

        def _run_unquantized_golden() -> dict[tuple[int, int], dict[str, Any]]:
            """Run unquantized BF16 nn.Linear reference (zero FP8 quantization) to separate
            true accuracy bugs from E5M2 2-bit-mantissa wgrad variance."""
            from speed.mla.optimize import install_mla_optimizations

            cfg_gold = copy.copy(cfg)
            cfg_gold.fp8_enabled = False
            blk_g = Block(cfg_gold, layer_idx=3).to(device="cuda", dtype=torch.bfloat16)
            blk_g.load_state_dict(base_sd)
            with _env_override(
                MLA_FUSED_PIPELINE="0",
                MLA_FP8_FUSED_PIPELINE="0",
                MLA_FUSE_IN_NORM="0",
                MLA_REQUIRE_FUSED="0",
                MLA_REQUIRE_FP8_FUSED_PIPELINE="0",
            ):
                install_mla_optimizations(blk_g, cfg_gold)
                records_g: dict[tuple[int, int], dict[str, Any]] = {}
                for step_idx, chunks in enumerate(step_inputs):
                    for chunk_idx, (xc, dyc, mem_arg) in enumerate(chunks):
                        blk_g.zero_grad(set_to_none=True)
                        xg = xc.clone().requires_grad_(True)
                        yg, _ = blk_g.forward_logical_chunk(
                            xg, memory=mem_arg, max_history_tokens=NP
                        )
                        yg.backward(dyc)
                        grads_g = {
                            pn: p.grad.detach().clone()
                            for pn, p in blk_g.named_parameters()
                            if (pn.startswith("ln_1.") or pn.startswith("attn.")) and p.grad is not None
                        }
                        records_g[(step_idx, chunk_idx)] = {
                            "y": yg.detach().clone(),
                            "dx": xg.grad.detach().clone(),
                            "grads": grads_g,
                        }
            return records_g

        gold_records = _run_unquantized_golden()
        ref_run = _run_trajectory(fused=False)
        fus_run = _run_trajectory(fused=True)

        # Verify DelayedScaling scales transitioned away from 1.0 and track reference closely!
        assert fus_run["o_fwd_scale"] != 1.0, "DelayedScaling o_proj forward scale never updated!"
        assert fus_run["o_bwd_scale"] != 1.0, "DelayedScaling o_proj backward scale never updated!"
        fwd_scale_rel = abs(fus_run["o_fwd_scale"] - ref_run["o_fwd_scale"]) / max(
            abs(ref_run["o_fwd_scale"]), 1e-6
        )
        assert fwd_scale_rel < 0.05, (
            f"{gran}_{qkv_a_prec}: o_proj fwd scale drift {fus_run['o_fwd_scale']} vs {ref_run['o_fwd_scale']}"
        )

        for step in (0, 1):
            for chunk_idx in (0, 1):
                gr_gold = gold_records[(step, chunk_idx)]
                rr = ref_run["records"][(step, chunk_idx)]
                fr = fus_run["records"][(step, chunk_idx)]
                tag = f"{gran}_{qkv_a_prec}_s{step}_c{chunk_idx}"
                assert_tensor_close(rr["y"], fr["y"], name=f"{tag}_y", max_rel_l2=0.035, min_cos=0.999)
                assert_tensor_close(rr["dx"], fr["dx"], name=f"{tag}_dx", max_rel_l2=0.045, min_cos=0.998)
                assert_tensor_close(
                    rr["mem_c"], fr["mem_c"], name=f"{tag}_mem_c", max_rel_l2=0.02, min_cos=0.9995
                )
                assert_tensor_close(
                    rr["mem_r"], fr["mem_r"], name=f"{tag}_mem_r", max_rel_l2=0.03, min_cos=0.999
                )
                for pn in rr["grads"]:
                    # Verify against unquantized golden: fused FP8 must be as accurate as unfused TE FP8!
                    err_fus_g, cos_fus_g, _ = _rel_l2_and_cos(gr_gold["grads"][pn], fr["grads"][pn])
                    err_ref_g, cos_ref_g, _ = _rel_l2_and_cos(gr_gold["grads"][pn], rr["grads"][pn])
                    err_fus_r, cos_fus_r, _ = _rel_l2_and_cos(rr["grads"][pn], fr["grads"][pn])
                    if pn.endswith("qkv_a_proj.weight") and chunk_idx == 1:
                        print(
                            f"  [{tag} {pn}] rel_l2(fus,gold)={err_fus_g:.4e} "
                            f"rel_l2(ref,gold)={err_ref_g:.4e} rel_l2(fus,ref)={err_fus_r:.4e} "
                            f"cos(fus,ref)={cos_fus_r:.6f}"
                        )
                    assert err_fus_g <= err_ref_g + 1.5e-2, (
                        f"{tag}_grad_{pn} GOLDEN ACCURACY FAIL: rel_l2(fus,gold)={err_fus_g:.6e} > "
                        f"rel_l2(ref,gold)+0.015 ({err_ref_g:.6e}+0.015), cos(fus,gold)={cos_fus_g:.6f}, "
                        f"cos(ref,gold)={cos_ref_g:.6f}"
                    )
                    # Allow up to 0.075 between two E5M2xE4M3 trajectories on deep 4-layer qkv_a_proj
                    # wgrad & upstream ln_1.weight only when golden accuracy parity above already proved
                    # equal-or-better fidelity (rel_l2(fus, gold) <= rel_l2(ref, gold) + 0.015).
                    rel_lim = (
                        0.075
                        if (pn in ("attn.qkv_a_proj.weight", "ln_1.weight") and qkv_a_prec == "fp8")
                        else 0.05
                    )
                    assert_tensor_close(
                        rr["grads"][pn],
                        fr["grads"][pn],
                        name=f"{tag}_grad_{pn}",
                        max_rel_l2=rel_lim,
                        min_cos=0.997,
                    )

    st_w24 = get_wave24_mla_stats(reset=False)
    st_leg = get_mla_pipeline_stats(reset=False)
    assert st_w24["fp8_fused_fwd_hits"] >= 12, f"Bad fp8_fused_fwd_hits: {st_w24}"
    assert st_w24["fp8_fused_bwd_hits"] >= 12, f"Bad fp8_fused_bwd_hits: {st_w24}"
    assert st_w24["fp8_in_norm_fwd_hits"] >= 8 and st_w24["fp8_in_norm_bwd_hits"] >= 8, f"Bad fp8_in_norm hits: {st_w24}"
    assert st_w24["bf16_in_norm_fwd_hits"] >= 4 and st_w24["bf16_in_norm_bwd_hits"] >= 4, f"Bad bf16_in_norm hits: {st_w24}"
    assert st_w24["fp8_dual_norm_fwd_hits"] >= 12, f"Bad fp8_dual_norm_fwd_hits: {st_w24}"
    assert st_w24["fp8_gate_fwd_hits"] >= 12 and st_w24["fp8_gate_bwd_col_hits"] >= 12, f"Bad fp8_gate hits: {st_w24}"
    assert st_w24["padded_qkv_a_hits"] >= 4, f"Bad padded_qkv_a_hits: {st_w24}"
    assert st_w24["slim_act_hits"] >= 12, f"Bad slim_act_hits: {st_w24}"
    assert st_w24["fp8_fallback_hits"] == 0, f"Unexpected FP8 fallbacks: {st_w24}"
    assert st_leg["fallback_hits"] == 0, f"Unexpected legacy fallbacks: {st_leg}"
    print(f"[Gate 1] PASS ({info}): 2-step DelayedScaling parity + NaN poison clean | stats={st_w24}")


def test_gate3_gpu_saved_tensor_reduction_and_zero_spills() -> None:
    """Gate 3 structural assertions: saved-tensor byte reduction and 0 PTX spills."""
    ok, info = _gpu_te_sm89_available()
    if not ok:
        print(f"[Gate 3] SKIP ({info}): Wave 24 saved-tensor reduction & 0-spill check")
        return

    from speed.fp8.runtime import set_te_first_microbatch, te
    from speed.mla.fused_pipeline import (
        _mla_dual_rmsnorm_fp8_fwd_kernel,
        _mla_recompute_rmsnorm_bf16_kernel,
        _mla_rmsnorm_bf16_fwd_kernel,
    )
    from speed.mla.gating import _fused_gate_bwd_kernel, _mla_gate_fp8_fwd_kernel
    from speed.model.block import Block

    C, H, R, T = 1280, 20, 256, 4096
    cfg = _make_mla_block_cfg(
        n_embd=C,
        n_head=H,
        q_rank=R,
        kv_rank=R,
        block_size=T,
        granularity="headwise",
        head_specific=True,
        activation="sigmoid",
        mla_qkv_a_precision="fp8",
        fp8_enabled=True,
        landmark_backend="triton",
        remote_top_m=16,
        recompute_prefix="1",
    )
    base = Block(cfg, layer_idx=3).to(device="cuda", dtype=torch.bfloat16)
    base_sd = {k: v.detach().clone() for k, v in base.state_dict().items()}
    del base

    def _measure_saved_act_bytes(fused: bool, env_kw: dict[str, str]) -> int:
        blk, recipe = _build_te_fp8_mla_block(base_sd, cfg, fused=fused)
        param_ptrs = {p.untyped_storage().data_ptr() for p in blk.parameters()}
        seen_ptrs: set[int] = set()
        total_bytes = 0

        def _record_storage(sub: Any) -> None:
            nonlocal total_bytes
            if not isinstance(sub, torch.Tensor) or not sub.is_cuda:
                return
            try:
                ptr = sub.untyped_storage().data_ptr()
            except RuntimeError:
                for attr in ("_data", "_transpose", "_scale_inv"):
                    inner = getattr(sub, attr, None)
                    if isinstance(inner, torch.Tensor):
                        _record_storage(inner)
                return
            if ptr not in param_ptrs and ptr not in seen_ptrs:
                seen_ptrs.add(ptr)
                total_bytes += int(sub.numel() * sub.element_size())

        def _pack(t: torch.Tensor):
            _record_storage(t)
            return t

        def _unpack(t):
            return t

        blk.zero_grad(set_to_none=True)
        x = torch.randn((1, T, C), device="cuda", dtype=torch.bfloat16, requires_grad=True)
        set_te_first_microbatch(True)
        with _env_override(**env_kw):
            with torch.autograd.graph.saved_tensors_hooks(_pack, _unpack):
                with te.fp8_autocast(enabled=True, fp8_recipe=recipe):
                    y, _ = blk.attn.forward_logical_chunk(
                        x if blk.attn_fuses_norm else blk.ln_1(x),
                        memory=None,
                        max_history_tokens=0,
                    )
            y.sum().backward()
        set_te_first_microbatch(None)
        return total_bytes

    bytes_unfused = _measure_saved_act_bytes(
        False,
        {
            "MLA_FUSED_PIPELINE": "0",
            "MLA_FP8_FUSED_PIPELINE": "0",
            "MLA_FUSE_IN_NORM": "0",
            "MLA_REQUIRE_FUSED": "0",
            "MLA_REQUIRE_FP8_FUSED_PIPELINE": "0",
        },
    )
    bytes_slim_off = _measure_saved_act_bytes(
        True,
        {
            "MLA_FUSED_PIPELINE": "1",
            "MLA_FP8_FUSED_PIPELINE": "1",
            "MLA_FUSE_IN_NORM": "1",
            "MLA_SLIM_SAVED_ACT": "0",
            "MLA_REQUIRE_FUSED": "1",
            "MLA_REQUIRE_FP8_FUSED_PIPELINE": "1",
        },
    )
    bytes_slim_on = _measure_saved_act_bytes(
        True,
        {
            "MLA_FUSED_PIPELINE": "1",
            "MLA_FP8_FUSED_PIPELINE": "1",
            "MLA_FUSE_IN_NORM": "1",
            "MLA_SLIM_SAVED_ACT": "1",
            "MLA_REQUIRE_FUSED": "1",
            "MLA_REQUIRE_FP8_FUSED_PIPELINE": "1",
        },
    )
    reduction_pct = 100.0 * (1.0 - float(bytes_slim_on) / max(1.0, float(bytes_unfused)))
    assert bytes_slim_on < bytes_slim_off, (
        f"MLA_SLIM_SAVED_ACT=1 did not drop k_bhtd: slim_on={bytes_slim_on} vs slim_off={bytes_slim_off}"
    )
    assert reduction_pct >= 30.0, (
        f"Expected >=30% saved activation byte reduction vs unfused TE FP8 MLA, "
        f"got {reduction_pct:.1f}% (slim_on={bytes_slim_on}, unfused={bytes_unfused})"
    )

    # Check 0 PTX register spills across all newly compiled Wave 24 Triton kernels
    def _iter_triton_compiled(obj: Any):
        if obj is None:
            return
        if isinstance(obj, dict):
            for v in obj.values():
                yield from _iter_triton_compiled(v)
        elif isinstance(obj, (list, tuple)):
            for v in obj:
                yield from _iter_triton_compiled(v)
        elif hasattr(obj, "asm") or hasattr(obj, "n_regs") or hasattr(obj, "metadata"):
            yield obj

    checked_kernels = 0
    for kern in (
        _mla_dual_rmsnorm_fp8_fwd_kernel,
        _mla_gate_fp8_fwd_kernel,
        _fused_gate_bwd_kernel,
        _mla_rmsnorm_bf16_fwd_kernel,
        _mla_recompute_rmsnorm_bf16_kernel,
    ):
        entries = list(_iter_triton_compiled(getattr(kern, "device_caches", None)))
        if not entries:
            entries = list(_iter_triton_compiled(getattr(kern, "cache", None)))
        kname = getattr(kern, "__name__", str(kern))
        for compiled in entries:
            asm = getattr(compiled, "asm", None) or {}
            if isinstance(asm, dict) and "ptx" in asm:
                ptx = asm["ptx"]
                if isinstance(ptx, bytes):
                    ptx = ptx.decode("utf-8", errors="ignore")
                local_ops = len(re.findall(r"\b(?:ld|st)\.local\b", ptx))
                assert local_ops == 0, f"PTX local spill ops in {kname}: local_ops={local_ops}"
            meta = getattr(compiled, "metadata", None)
            n_spills = getattr(compiled, "n_spills", None)
            if n_spills is None and meta is not None:
                n_spills = getattr(meta, "n_spills", 0)
            assert int(n_spills or 0) == 0, f"PTX spill detected in {kname}: n_spills={n_spills}"
            checked_kernels += 1
    assert checked_kernels > 0, "Expected at least one compiled Wave 24 Triton kernel in cache"
    print(
        f"[Gate 3] PASS ({info}): saved-act {bytes_unfused / 1e6:.2f} MB -> {bytes_slim_on / 1e6:.2f} MB "
        f"(-{reduction_pct:.1f}%, k_bhtd drop={(bytes_slim_off - bytes_slim_on) / 1e6:.2f} MB), "
        f"0 PTX spills across {checked_kernels} compiled kernel variants"
    )


# ---------------------------------------------------------------------------
# Mandatory Mutation Self-Check (--mutate)
# ---------------------------------------------------------------------------

def run_mutation_self_check() -> None:
    """Inject a deliberate bug and confirm our tests FAIL, then revert and confirm PASS."""
    from speed.mla import fused_pipeline as fp_mod

    # 1. CPU Gate 0 mutation: disable _in_norm_holder fallback application -> must FAIL parity!
    orig_get_holder = fp_mod._get_in_norm_from_holder
    caught_cpu = False
    try:
        fp_mod._get_in_norm_from_holder = lambda _attn: None
        test_gate0_state_dict_invariance_and_fallback_parity()
    except AssertionError:
        caught_cpu = True
    finally:
        fp_mod._get_in_norm_from_holder = orig_get_holder
    assert caught_cpu, "MUTATION SELF-CHECK FAILED: CPU fallback test passed even with ln_1 skipped!"

    # 2. GPU Gate 1 mutation (when SM89+ TE GPU available): inject 1.5x output scale bug -> must FAIL!
    ok, _ = _gpu_te_sm89_available()
    if ok:
        caught_gpu = False
        try:
            test_gate1_gpu_2step_delayed_scaling_parity_and_nan_poison(mutate_scale=1.5)
        except AssertionError:
            caught_gpu = True
        assert caught_gpu, "MUTATION SELF-CHECK FAILED: GPU parity test passed with 1.5x scale mutation!"

    print("[Mutation Self-Check] PASS: Injected bugs were caught cleanly!")


def main() -> None:
    parser = argparse.ArgumentParser(description="Wave 24 MLA FP8 pipeline Gate 0/1/3 tests")
    parser.add_argument("--mutate", action="store_true", help="Run mutation self-check")
    args = parser.parse_args()

    test_gate0_state_dict_invariance_and_fallback_parity()
    test_gate0_padded_linear_logical_export()
    test_gate0_fail_closed_flags_and_stats_contract()
    test_gate1_gpu_2step_delayed_scaling_parity_and_nan_poison()
    test_gate3_gpu_saved_tensor_reduction_and_zero_spills()
    if args.mutate:
        run_mutation_self_check()


if __name__ == "__main__":
    main()
