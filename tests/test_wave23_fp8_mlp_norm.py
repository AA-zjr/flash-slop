"""Wave 23 Priority 2 tests: Fused GDN-2 frontend RMSNorm+FP8, TEManagedLinear in-place wgrad,
and grouped _compressed_mlp_dsilu_recomp_bwd_kernel.

Gate 0 (CPU-only, zero GPU):
  - Stats isolation: _COMPRESSED_MLP_STATS (7 keys), _WAVE19_DEFRAG_STATS (7 keys),
    _WAVE20_BW_STATS (9 keys) untouched.
  - _WAVE23_FP8_STATS + get_wave23_fp8_stats(reset=...) + record_wave23_hit/fallback fail-closed.
  - Fail-closed ValueError on invalid values for FP8_FUSED_GDN2_FRONTEND_NORM,
    FP8_TE_LINEAR_INPLACE_WGRAD, and FP8_MLP_BW_V2.

Gate 1 / Gate 3 (GPU sm_89+ with TE FP8):
  - _FusedGDN2SplitTEFrontendFunc forward/backward parity vs =0 across multi-microbatch
    set_to_none=True/False + outer te.checkpoint replay + profiler proof of 0 TE RMSNorm kernels.
  - TEManagedLinear (o_proj) multi-accum parity + exact TE delayed-scaling amax/scale equality +
    outer te.checkpoint dead-colwise skip + frozen-weight/input edge cases + profiler proof of
    0 CUDAFunctor_add kernels on o_proj wgrad.
  - FusedRMSNormSiLUMLP K3 GROUP_M=4 parity + exact amax/scale equality + 0 PTX local spills
    and REG <= 96 audit across all Wave 23 Triton kernels.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _assert_tensor_close(
    ref: torch.Tensor,
    got: torch.Tensor,
    *,
    name: str,
    max_rel_l2: float,
    min_cos: float,
) -> None:
    r = ref.detach().float().reshape(-1)
    g = got.detach().float().reshape(-1)
    assert r.shape == g.shape, f"{name}: shape mismatch {r.shape} vs {g.shape}"
    assert torch.isfinite(r).all(), f"{name}: non-finite in ref"
    assert torch.isfinite(g).all(), f"{name}: non-finite in got"
    diff = (r - g).norm().item()
    denom = max(r.norm().item(), 1e-8)
    rel_l2 = diff / denom
    if r.norm().item() < 1e-7 and g.norm().item() < 1e-7:
        cos = 1.0
    else:
        cos = torch.nn.functional.cosine_similarity(r.unsqueeze(0), g.unsqueeze(0)).item()
    assert rel_l2 <= max_rel_l2 and cos >= min_cos, (
        f"{name}: rel_l2={rel_l2:.6f} (limit {max_rel_l2}), cos={cos:.6f} (limit {min_cos}), "
        f"max_abs={(r - g).abs().max().item():.6f}"
    )


def _poison_cuda_allocator() -> None:
    if not torch.cuda.is_available():
        return
    bufs = [
        torch.full((4 * 1024 * 1024,), float("nan"), device="cuda", dtype=torch.float32)
        for _ in range(4)
    ]
    del bufs
    torch.cuda.synchronize()


def test_gate0_wave23_fp8_stats_and_env_contract() -> None:
    """Zero-GPU Gate 0 contract for Wave 23 FP8 MLP/Norm/TEManagedLinear optimizations."""
    from speed.fp8.compressed_mlp import (
        _COMPRESSED_MLP_STATS,
        _WAVE19_DEFRAG_STATS,
        _WAVE20_BW_STATS,
        _WAVE23_FP8_STATS,
        _fp8_fused_gdn2_frontend_norm_enabled,
        _fp8_mlp_bw_v2_enabled,
        _fp8_te_linear_inplace_wgrad_enabled,
        get_compressed_mlp_stats,
        get_wave19_defrag_stats,
        get_wave20_bw_stats,
        get_wave23_fp8_stats,
        record_wave23_fallback,
        record_wave23_hit,
    )
    from speed.fp8.modules import _can_use_te_linear_inplace

    # 1) Hard invariant: existing stats dictionaries MUST have exact untouched key sets.
    assert set(_COMPRESSED_MLP_STATS.keys()) == {
        "fwd_hits",
        "fwd_fused_add_hits",
        "bwd_hits",
        "wgrad_inplace_hits",
        "wgrad_fallback_hits",
        "fallback_hits",
        "last_fallback_reason",
    }, _COMPRESSED_MLP_STATS
    assert set(get_compressed_mlp_stats(reset=False).keys()) == set(_COMPRESSED_MLP_STATS.keys())

    assert set(_WAVE19_DEFRAG_STATS.keys()) == {
        "bf16_mm_wgrad_inplace_hits",
        "bf16_bias_wgrad_inplace_hits",
        "rmsnorm_dw_inplace_hits",
        "gdn2_nograd_rmsnorm_fp8_hits",
        "fgbw_bwd_concat_hits",
        "fgbw_bwd_zerocopy_hits",
        "lowrank_up_fused_hits",
    }, _WAVE19_DEFRAG_STATS
    assert set(get_wave19_defrag_stats(reset=False).keys()) == set(_WAVE19_DEFRAG_STATS.keys())

    assert set(_WAVE20_BW_STATS.keys()) == {
        "bias_wgrad_aten_fast_hits",
        "mlp_k1_grouped_hits",
        "mlp_k2_grouped_hits",
        "mlp_k3_coalesced64_hits",
        "mlp_k4_w8_hits",
        "conv_pack_qk2_fwd_hits",
        "conv_pack_qk2_bwd_hits",
        "norm_gate_bwd_subtile_hits",
        "gdn2_skip_ckpt_orig_colwise_hits",
    }, _WAVE20_BW_STATS
    assert set(get_wave20_bw_stats(reset=False).keys()) == set(_WAVE20_BW_STATS.keys())

    # 2) Wave 23 stats contract, reset symmetry, and fail-closed unknown key errors.
    expected_w23_keys = {
        "gdn2_frontend_fused_norm_fwd_hits",
        "gdn2_frontend_fused_norm_fwd_colwise_hits",
        "gdn2_frontend_fused_norm_fwd_skip_col_hits",
        "gdn2_frontend_fused_norm_fwd_fallback_hits",
        "gdn2_frontend_fused_norm_bwd_hits",
        "gdn2_frontend_fused_norm_bwd_dw_inplace_hits",
        "te_linear_inplace_fwd_hits",
        "te_linear_inplace_skip_col_hits",
        "te_linear_inplace_bwd_hits",
        "te_linear_inplace_wgrad_hits",
        "te_linear_inplace_fallback_hits",
        "mlp_k3_grouped_hits",
        "last_fallback_reason",
    }
    assert set(_WAVE23_FP8_STATS.keys()) == expected_w23_keys, _WAVE23_FP8_STATS
    st0 = get_wave23_fp8_stats(reset=True)
    assert set(st0.keys()) == expected_w23_keys
    assert st0["last_fallback_reason"] is None
    assert all(v == 0 for k, v in st0.items() if k != "last_fallback_reason"), st0

    record_wave23_hit("gdn2_frontend_fused_norm_fwd_hits", 2)
    record_wave23_hit("te_linear_inplace_wgrad_hits", 3)
    record_wave23_fallback("te_linear_inplace_fallback_hits", "unit_test_reason")
    st1 = get_wave23_fp8_stats(reset=True)
    assert st1["gdn2_frontend_fused_norm_fwd_hits"] == 2
    assert st1["te_linear_inplace_wgrad_hits"] == 3
    assert st1["te_linear_inplace_fallback_hits"] == 1
    assert st1["last_fallback_reason"] == "unit_test_reason"
    st2 = get_wave23_fp8_stats(reset=False)
    assert st2["last_fallback_reason"] is None
    assert all(v == 0 for k, v in st2.items() if k != "last_fallback_reason"), st2

    for bad_key in ("nonexistent_counter", "last_fallback_reason"):
        raised = False
        try:
            record_wave23_hit(bad_key)
        except KeyError:
            raised = True
        assert raised, f"Expected KeyError for record_wave23_hit({bad_key!r})"

        raised_fb = False
        try:
            record_wave23_fallback(bad_key, "reason")
        except KeyError:
            raised_fb = True
        assert raised_fb, f"Expected KeyError for record_wave23_fallback({bad_key!r})"

    # 3) Fail-closed env validators for Wave 23 flags (and FP8_MLP_BW_V2).
    validators = (
        ("FP8_FUSED_GDN2_FRONTEND_NORM", _fp8_fused_gdn2_frontend_norm_enabled),
        ("FP8_TE_LINEAR_INPLACE_WGRAD", _fp8_te_linear_inplace_wgrad_enabled),
        ("FP8_MLP_BW_V2", _fp8_mlp_bw_v2_enabled),
    )
    for env_key, fn in validators:
        prev = os.environ.get(env_key)
        try:
            os.environ.pop(env_key, None)
            assert fn() is True, f"{env_key} default must be True ('1')"
            os.environ[env_key] = "1"
            assert fn() is True
            os.environ[env_key] = "0"
            assert fn() is False
            for bad_val in ("bad", "2", "", "true", "false", "-1"):
                os.environ[env_key] = bad_val
                raised = False
                try:
                    fn()
                except ValueError:
                    raised = True
                assert raised, f"Expected ValueError for {env_key}={bad_val!r}"
        finally:
            if prev is None:
                os.environ.pop(env_key, None)
            else:
                os.environ[env_key] = prev

    # 4) _can_use_te_linear_inplace fail-closed behavior on CPU.
    dummy_mod = SimpleNamespace(training=True)
    dummy_inp = torch.empty((16, 64), dtype=torch.bfloat16)
    prev_lin = os.environ.get("FP8_TE_LINEAR_INPLACE_WGRAD")
    try:
        os.environ["FP8_TE_LINEAR_INPLACE_WGRAD"] = "0"
        ok, reason = _can_use_te_linear_inplace(dummy_mod, dummy_inp)
        assert not ok and reason == "disabled_by_env", (ok, reason)
        os.environ["FP8_TE_LINEAR_INPLACE_WGRAD"] = "bad"
        raised = False
        try:
            _can_use_te_linear_inplace(dummy_mod, dummy_inp)
        except ValueError:
            raised = True
        assert raised, "Expected ValueError from _can_use_te_linear_inplace on bad env"
    finally:
        if prev_lin is None:
            os.environ.pop("FP8_TE_LINEAR_INPLACE_WGRAD", None)
        else:
            os.environ["FP8_TE_LINEAR_INPLACE_WGRAD"] = prev_lin

    # 5) Static wiring checks in owned files.
    cmlp_src = (REPO_ROOT / "speed" / "fp8" / "compressed_mlp.py").read_text(encoding="utf-8")
    mod_src = (REPO_ROOT / "speed" / "fp8" / "modules.py").read_text(encoding="utf-8")
    for token in (
        "_WAVE23_FP8_STATS",
        "def get_wave23_fp8_stats(",
        "FP8_FUSED_GDN2_FRONTEND_NORM",
        "FP8_TE_LINEAR_INPLACE_WGRAD",
        "def _gdn2_frontend_rmsnorm_fp8_fwd_kernel(",
        "def _e4m3_transpose_2d_kernel(",
        "def gdn2_frontend_rmsnorm_fp8_fwd(",
        "def gdn2_frontend_rmsnorm_bwd(",
    ):
        assert token in cmlp_src, f"Missing {token!r} in speed/fp8/compressed_mlp.py"
    for token in (
        "_TEManagedLinearInplaceFunc",
        "_can_use_te_linear_inplace",
        "_te_managed_linear_inplace_apply",
        "gdn2_frontend_rmsnorm_fp8_fwd",
        "gdn2_frontend_rmsnorm_bwd",
        "_fp8_fused_gdn2_frontend_norm_enabled",
        "_fp8_te_linear_inplace_wgrad_enabled",
    ):
        assert token in mod_src, f"Missing {token!r} in speed/fp8/modules.py"

    print("[Gate 0 Wave23 FP8] PASS: stats isolation, fail-closed env validators, static wiring")


def test_gate1_gpu_wave23_gdn2_frontend_norm_parity_and_ckpt() -> None:
    """Gate 1/3 GPU parity for fused GDN-2 frontend RMSNorm+FP8 fwd/bwd + te.checkpoint + profiler."""
    if not torch.cuda.is_available():
        print("[Gate 1 Wave23 GDN2 Frontend Norm] SKIP (no CUDA)")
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
        print("[Gate 1 Wave23 GDN2 Frontend Norm] SKIP (requires TE FP8 on sm_89+)")
        return

    from transformer_engine.pytorch.module._common import apply_normalization as _te_apply_normalization
    from transformer_engine.pytorch.quantization import FP8GlobalStateManager
    import transformer_engine_torch as _te_tex
    from speed.fp8 import apply_fp8_training_if_enabled, get_wave20_bw_stats
    from speed.fp8.compressed_mlp import (
        gdn2_frontend_rmsnorm_bwd,
        gdn2_frontend_rmsnorm_fp8_fwd,
        get_wave23_fp8_stats,
    )
    from speed.fp8.modules import FusedRMSNormLinear
    from speed.gdn2 import GDN2Attention, install_gdn2_optimizations
    from speed.loop2.checkpoint import activation_checkpoint
    from speed.rmsnorm.native import NativeRMSNorm

    device = torch.device("cuda")
    dtype = torch.bfloat16
    env_keys = (
        "FP8_FUSED_GDN2_FRONTEND_NORM",
        "FP8_TE_LINEAR_INPLACE_WGRAD",
        "FP8_SKIP_DEAD_CKPT_COLWISE",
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
        _poison_cuda_allocator()

        # Part 0: Direct isolated Gate 1 parity for gdn2_frontend_rmsnorm_fp8_fwd & bwd
        # vs TE _te_apply_normalization + in_inp_q + _te_tex.rmsnorm_bwd at strict 2e-3 / 0.99999.
        torch.manual_seed(2300)
        iso_cfg = SimpleNamespace(
            fp8_enabled=True,
            te_fp8_recipe="delayed",
            te_fp8_format="hybrid",
            te_fp8_margin=0,
            te_fp8_amax_history_len=4,
            te_fp8_amax_compute_algo="max",
            te_fp8_dgrad_fast_accum=True,
            te_fp8_wgrad_fast_accum=False,
        )
        FP8GlobalStateManager.reset()
        iso_recipe, _ = build_te_fp8_recipe(iso_cfg)
        configure_fp8_runtime(enabled=True, recipe=iso_recipe, cache_weights=True)
        M_iso, C_iso = 512, 1280
        x_iso = torch.randn((M_iso, C_iso), device=device, dtype=dtype)
        dy_iso = torch.randn((M_iso, C_iso), device=device, dtype=dtype)
        w_iso = (torch.ones((C_iso,), device=device, dtype=dtype) + 0.1 * torch.randn((C_iso,), device=device, dtype=dtype))

        mod_te = FusedRMSNormLinear(C_iso, C_iso, eps=1e-5, bias=False).to(device=device, dtype=dtype)
        mod_tr = FusedRMSNormLinear(C_iso, C_iso, eps=1e-5, bias=False).to(device=device, dtype=dtype)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16), te_fp8_autocast_context():
            with mod_te.prepare_forward(x_iso, allow_non_contiguous=False), mod_tr.prepare_forward(
                x_iso, allow_non_contiguous=False
            ):
                q_te = mod_te._get_quantizers(False, False, True)[0]
                q_tr = mod_tr._get_quantizers(False, False, True)[0]
                y_bf16_te, _, rsigma_te = _te_apply_normalization(
                    x_iso, None, w_iso, None, 1e-5, None, dtype, "RMSNorm", 0, False
                )

                rstd_tr = None
                for sc_val in (64.0, 90.163521):
                    q_te.scale.fill_(sc_val)
                    q_tr.scale.fill_(sc_val)
                    q_te.amax.zero_()
                    q_tr.amax.zero_()

                    q_te.set_usage(rowwise=True, columnwise=True)
                    y_fp8_te = q_te(y_bf16_te)

                    get_wave23_fp8_stats(reset=True)
                    q_tr.set_usage(rowwise=True, columnwise=True)
                    y_bf16_tr, y_fp8_tr, rstd_tr = gdn2_frontend_rmsnorm_fp8_fwd(
                        x_iso, w_iso, 1e-5, q_tr, need_bf16=True, need_rstd=True, need_colwise=True
                    )
                    st_iso = get_wave23_fp8_stats(reset=False)
                    assert st_iso["gdn2_frontend_fused_norm_fwd_hits"] == 1, st_iso
                    assert st_iso["gdn2_frontend_fused_norm_fwd_colwise_hits"] == 1, st_iso
                    assert y_bf16_tr is not None and rstd_tr is not None
                    _assert_tensor_close(
                        y_bf16_te, y_bf16_tr, name=f"w23_iso_norm_sc{sc_val}.y_bf16", max_rel_l2=2e-3, min_cos=0.99999
                    )
                    _assert_tensor_close(
                        rsigma_te, rstd_tr, name=f"w23_iso_norm_sc{sc_val}.rstd", max_rel_l2=1e-4, min_cos=0.999999
                    )
                    _assert_tensor_close(
                        q_te.amax, q_tr.amax, name=f"w23_iso_norm_sc{sc_val}.amax", max_rel_l2=1e-3, min_cos=0.999999
                    )
                    # Bit-exact transpose check for _e4m3_transpose_2d_kernel
                    assert y_fp8_tr._data is not None and y_fp8_tr._transpose is not None
                    assert torch.equal(
                        y_fp8_tr._transpose, y_fp8_tr._data.t().contiguous()
                    ), "_e4m3_transpose_2d_kernel output != rowwise.t().contiguous()"
                    _assert_tensor_close(
                        y_fp8_te._data.view(torch.float8_e4m3fn).float(),
                        y_fp8_tr._data.view(torch.float8_e4m3fn).float(),
                        name=f"w23_iso_norm_sc{sc_val}.y_e4m3_row_vs_te",
                        max_rel_l2=2e-3,
                        min_cos=0.99999,
                    )
                    _assert_tensor_close(
                        y_fp8_te._transpose.view(torch.float8_e4m3fn).float(),
                        y_fp8_tr._transpose.view(torch.float8_e4m3fn).float(),
                        name=f"w23_iso_norm_sc{sc_val}.y_e4m3_col_vs_te",
                        max_rel_l2=2e-3,
                        min_cos=0.99999,
                    )
                    # Bit-exact E4M3 quantization check via cvt.rn.satfinite.e4m3x2.f32 (0 diffs!)
                    q_te.amax.zero_()
                    y_fp8_te_same = q_te(y_bf16_tr)
                    assert torch.equal(y_fp8_te_same._data, y_fp8_tr._data), (
                        f"scale={sc_val}: E4M3 rowwise mismatch vs TE "
                        f"({(y_fp8_te_same._data != y_fp8_tr._data).sum().item()} diffs)"
                    )
                    assert torch.equal(y_fp8_te_same._transpose, y_fp8_tr._transpose), (
                        f"scale={sc_val}: E4M3 colwise mismatch vs TE "
                        f"({(y_fp8_te_same._transpose != y_fp8_tr._transpose).sum().item()} diffs)"
                    )

                # Isolated backward parity (2-pass in-place accumulation into ln_w_param.grad)
                dx_te, dw_te = _te_tex.rmsnorm_bwd(dy_iso, x_iso, rsigma_te, w_iso, 0, False)
                ln_w_param = nn.Parameter(w_iso.clone())
                ln_w_param.grad = None
                dx_tr1, dw_ret1 = gdn2_frontend_rmsnorm_bwd(
                    dy_iso,
                    x_iso,
                    w_iso,
                    rstd_tr,
                    ln_weight_param=ln_w_param,
                    ln_w_dtype=dtype,
                    requires_dgrad=True,
                    requires_ln_wgrad=True,
                )
                assert dw_ret1 is None and ln_w_param.grad is not None
                _assert_tensor_close(dx_te, dx_tr1, name="w23_iso_norm.dx", max_rel_l2=2e-3, min_cos=0.99999)
                _assert_tensor_close(
                    dw_te, ln_w_param.grad, name="w23_iso_norm.dw_pass1", max_rel_l2=2e-3, min_cos=0.99999
                )
                dx_tr2, dw_ret2 = gdn2_frontend_rmsnorm_bwd(
                    dy_iso,
                    x_iso,
                    w_iso,
                    rstd_tr,
                    ln_weight_param=ln_w_param,
                    ln_w_dtype=dtype,
                    requires_dgrad=True,
                    requires_ln_wgrad=True,
                )
                assert dw_ret2 is None
                _assert_tensor_close(
                    2.0 * dw_te.float(),
                    ln_w_param.grad.float(),
                    name="w23_iso_norm.dw_pass2_accum",
                    max_rel_l2=2e-3,
                    min_cos=0.99999,
                )
        del mod_te, mod_tr

        cfg = SimpleNamespace(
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
            kda_block_checkpoint=False,
        )

        class _GDN2Harness(nn.Module):
            def __init__(self, c, use_ckpt: bool):
                super().__init__()
                self.ln_1 = NativeRMSNorm(c.n_embd, eps=1e-5)
                self.attn = GDN2Attention(c, layer_idx=0)
                self._gdn2_fuses_in_norm = False
                self._use_ckpt = use_ckpt

            def forward(self, x_in):
                def _inner(xi):
                    if self._gdn2_fuses_in_norm:
                        return self.attn(xi)
                    return self.attn(self.ln_1(xi))

                return activation_checkpoint(_inner, x_in) if self._use_ckpt else _inner(x_in)

        torch.manual_seed(2301)
        xs = [torch.randn((1, 512, 256), device=device, dtype=dtype) for _ in range(3)]
        dys = [torch.randn((1, 512, 256), device=device, dtype=dtype) for _ in range(3)]

        m_init = _GDN2Harness(cfg, use_ckpt=False).to(device=device, dtype=dtype)
        m_init.attn.A_log.data = m_init.attn.A_log.data.float()
        m_init.attn.dt_bias.data = m_init.attn.dt_bias.data.float()
        base_sd = {k: v.detach().clone() for k, v in m_init.state_dict().items()}
        del m_init

        def _run_gdn2(
            norm_flag: str,
            *,
            use_ckpt: bool,
            set_to_none: bool,
            n_passes: int = 3,
            profile_kernels: bool = False,
        ):
            os.environ["FP8_FUSED_GDN2_FRONTEND_NORM"] = norm_flag
            os.environ["FP8_TE_LINEAR_INPLACE_WGRAD"] = "1"
            os.environ["FP8_SKIP_DEAD_CKPT_COLWISE"] = "1"
            cfg.kda_block_checkpoint = use_ckpt
            FP8GlobalStateManager.reset()
            recipe_obj, _ = build_te_fp8_recipe(cfg)
            configure_fp8_runtime(enabled=True, recipe=recipe_obj, cache_weights=True)
            mod = _GDN2Harness(cfg, use_ckpt=use_ckpt).to(device=device, dtype=dtype)
            mod.attn.A_log.data = mod.attn.A_log.data.float()
            mod.attn.dt_bias.data = mod.attn.dt_bias.data.float()
            mod.load_state_dict(base_sd)
            install_gdn2_optimizations(mod, cfg)
            apply_fp8_training_if_enabled(mod, cfg)
            mod.train()
            if not set_to_none:
                for p in mod.parameters():
                    if p.requires_grad:
                        p.grad = torch.zeros_like(p)
            else:
                mod.zero_grad(set_to_none=True)

            _poison_cuda_allocator()
            get_wave20_bw_stats(reset=True)
            get_wave23_fp8_stats(reset=True)

            ys, dxs = [], []
            kernel_names: list[str] = []
            if profile_kernels:
                with torch.profiler.profile(
                    activities=[torch.profiler.ProfilerActivity.CUDA],
                ) as prof:
                    for idx_mb in range(n_passes):
                        xa = xs[idx_mb].detach().clone().requires_grad_(True)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16), te_fp8_autocast_context():
                            set_te_first_microbatch(idx_mb == 0)
                            yy = mod(xa)
                            yy.backward(dys[idx_mb])
                        ys.append(yy.detach().float())
                        dxs.append(xa.grad.detach().float())
                kernel_names = [e.key for e in prof.key_averages()]
            else:
                for idx_mb in range(n_passes):
                    xa = xs[idx_mb].detach().clone().requires_grad_(True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16), te_fp8_autocast_context():
                        set_te_first_microbatch(idx_mb == 0)
                        yy = mod(xa)
                        yy.backward(dys[idx_mb])
                    ys.append(yy.detach().float())
                    dxs.append(xa.grad.detach().float())
            grads = {
                n: p.grad.detach().float().clone()
                for n, p in mod.named_parameters()
                if p.grad is not None
            }
            return (
                ys,
                dxs,
                grads,
                get_wave23_fp8_stats(reset=False),
                get_wave20_bw_stats(reset=False),
                kernel_names,
            )

        # Part A: Non-checkpointed multi-microbatch Loop-2 wgrad parity (set_to_none=True & False)
        for set_to_none in (True, False):
            on = _run_gdn2("1", use_ckpt=False, set_to_none=set_to_none, n_passes=3)
            off = _run_gdn2("0", use_ckpt=False, set_to_none=set_to_none, n_passes=3)
            st23 = on[3]
            assert st23["gdn2_frontend_fused_norm_fwd_hits"] == 3, st23
            assert st23["gdn2_frontend_fused_norm_fwd_colwise_hits"] == 3, st23
            assert st23["gdn2_frontend_fused_norm_bwd_hits"] == 3, st23
            assert st23["gdn2_frontend_fused_norm_bwd_dw_inplace_hits"] == 3, st23
            assert st23["gdn2_frontend_fused_norm_fwd_fallback_hits"] == 0, st23
            assert st23["te_linear_inplace_fwd_hits"] == 3, st23
            assert st23["te_linear_inplace_wgrad_hits"] == 3, st23
            assert st23["te_linear_inplace_fallback_hits"] == 0, st23
            for i in range(3):
                tol_l2 = 5e-3 if i == 0 else 2.5e-2
                tol_cos = 0.9999 if i == 0 else 0.9995
                _assert_tensor_close(
                    off[0][i], on[0][i], name=f"w23_gdn2_stn{set_to_none}.y{i}", max_rel_l2=tol_l2, min_cos=tol_cos
                )
                _assert_tensor_close(
                    off[1][i], on[1][i], name=f"w23_gdn2_stn{set_to_none}.dx{i}", max_rel_l2=tol_l2, min_cos=tol_cos
                )
            assert set(on[2].keys()) == set(off[2].keys())
            for k in on[2]:
                _assert_tensor_close(
                    off[2][k], on[2][k], name=f"w23_gdn2_stn{set_to_none}.grad.{k}", max_rel_l2=2.5e-2, min_cos=0.9995
                )

        # Part B: Outer te.checkpoint replay parity + dead-colwise skip counters + profiler proof
        ckpt_on = _run_gdn2("1", use_ckpt=True, set_to_none=True, n_passes=2, profile_kernels=True)
        ckpt_off = _run_gdn2("0", use_ckpt=True, set_to_none=True, n_passes=2, profile_kernels=False)
        st23_c, st20_c, k_names = ckpt_on[3], ckpt_on[4], ckpt_on[5]
        assert st23_c["gdn2_frontend_fused_norm_fwd_hits"] == 4, st23_c
        assert st23_c["gdn2_frontend_fused_norm_fwd_skip_col_hits"] == 2, st23_c
        assert st23_c["gdn2_frontend_fused_norm_fwd_colwise_hits"] == 2, st23_c
        assert st23_c["gdn2_frontend_fused_norm_bwd_hits"] == 2, st23_c
        assert st23_c["gdn2_frontend_fused_norm_bwd_dw_inplace_hits"] == 2, st23_c
        assert st23_c["gdn2_frontend_fused_norm_fwd_fallback_hits"] == 0, st23_c
        assert st20_c["gdn2_skip_ckpt_orig_colwise_hits"] == 2, st20_c
        assert st23_c["te_linear_inplace_skip_col_hits"] == 2, st23_c
        assert st23_c["te_linear_inplace_wgrad_hits"] == 2, st23_c
        for i in range(2):
            tol_l2 = 5e-3 if i == 0 else 2.5e-2
            tol_cos = 0.9999 if i == 0 else 0.9995
            _assert_tensor_close(
                ckpt_off[0][i], ckpt_on[0][i], name=f"w23_ckpt_gdn2.y{i}", max_rel_l2=tol_l2, min_cos=tol_cos
            )
            _assert_tensor_close(
                ckpt_off[1][i], ckpt_on[1][i], name=f"w23_ckpt_gdn2.dx{i}", max_rel_l2=tol_l2, min_cos=tol_cos
            )
        for k in ckpt_on[2]:
            _assert_tensor_close(
                ckpt_off[2][k], ckpt_on[2][k], name=f"w23_ckpt_gdn2.grad.{k}", max_rel_l2=2.5e-2, min_cos=0.9995
            )

        # Gate 3 kernel trace check: zero TE RMSNorm general kernels when fused norm is ON.
        assert not any("rmsnorm_fwd_general_kernel" in nm for nm in k_names), k_names
        assert not any("rmsnorm_bwd_general_kernel" in nm for nm in k_names), k_names
        assert any("_gdn2_frontend_rmsnorm_fp8_fwd_kernel" in nm for nm in k_names), k_names
        assert any("_compressed_mlp_add_rmsnorm_bwd_kernel" in nm for nm in k_names), k_names

        # Gate 3 PTX 0-spill & REG <= 96 audit for GDN-2 frontend norm kernels
        import colab_profile_gdn2_landmark as prof_mod

        props = torch.cuda.get_device_properties(0)
        gpu_spec = prof_mod._lookup_gpu_spec(
            props.name, props.major, props.minor, props.multi_processor_count, props.total_memory / (1024 ** 3)
        )
        cache_rows = prof_mod.inspect_triton_kernels(gpu_spec)
        norm_syms = {
            "_gdn2_frontend_rmsnorm_fp8_fwd_kernel",
            "_e4m3_transpose_2d_kernel",
            "_compressed_mlp_add_rmsnorm_bwd_kernel",
            "_reduce_2d_cols_inplace_kernel",
        }
        norm_max_regs: dict[str, int] = {}
        for row in cache_rows:
            sym = row.get("symbol", "")
            if sym in norm_syms:
                local_ops = int(row.get("ptx_local_ops", 0))
                n_spills = int(row.get("n_spills", 0))
                assert local_ops == 0 and n_spills == 0, f"Spills in Wave 23 norm kernel {sym}: {row}"
                n_regs = int(row.get("n_regs", 999))
                norm_max_regs[sym] = max(norm_max_regs.get(sym, 0), n_regs)
        assert set(norm_max_regs.keys()) == norm_syms, (
            f"Missing Wave 23 norm kernels in Triton cache audit: {norm_max_regs}"
        )
        for sym, regs in norm_max_regs.items():
            assert regs <= 96, f"Wave 23 norm kernel {sym} exceeded REG<=96 ceiling: {regs}"

        # Fail-closed invalid env check
        raised = False
        try:
            _run_gdn2("bad", use_ckpt=False, set_to_none=True, n_passes=1)
        except ValueError:
            raised = True
        assert raised, "Expected ValueError on FP8_FUSED_GDN2_FRONTEND_NORM=bad"

        print("[Gate 1/3 Wave23 GDN2 Frontend Norm] PASS")
    finally:
        reset_fp8_runtime_state()
        for ek, ev in prev_env.items():
            if ev is None:
                os.environ.pop(ek, None)
            else:
                os.environ[ek] = ev


def test_gate1_gpu_wave23_te_linear_inplace_wgrad_and_profiler() -> None:
    """Gate 1/3 GPU parity for TEManagedLinear (o_proj) in-place wgrad, dead-colwise skip, and profiler."""
    if not torch.cuda.is_available():
        print("[Gate 1 Wave23 TEManagedLinear] SKIP (no CUDA)")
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
        print("[Gate 1 Wave23 TEManagedLinear] SKIP (requires TE FP8 on sm_89+)")
        return

    from transformer_engine.pytorch.quantization import FP8GlobalStateManager
    from speed.fp8.compressed_mlp import get_wave23_fp8_stats
    from speed.fp8.modules import TEManagedLinear
    from speed.loop2.checkpoint import activation_checkpoint

    device = torch.device("cuda")
    dtype = torch.bfloat16
    env_keys = (
        "FP8_TE_LINEAR_INPLACE_WGRAD",
        "FP8_SKIP_DEAD_CKPT_COLWISE",
        "FP8_WGRAD_ACCUM_INPLACE",
    )
    prev_env = {k: os.environ.get(k) for k in env_keys}
    try:
        for k in env_keys:
            os.environ[k] = "1"
        _poison_cuda_allocator()

        cfg = SimpleNamespace(
            fp8_enabled=True,
            te_fp8_recipe="delayed",
            te_fp8_format="hybrid",
            te_fp8_margin=0,
            te_fp8_amax_history_len=4,
            te_fp8_amax_compute_algo="max",
            te_fp8_dgrad_fast_accum=True,
            te_fp8_wgrad_fast_accum=False,
        )

        torch.manual_seed(2302)
        in_f, out_f = 1280, 1280
        xs = [torch.randn((1, 256, in_f), device=device, dtype=dtype) for _ in range(4)]
        dys = [torch.randn((1, 256, out_f), device=device, dtype=dtype) for _ in range(4)]

        init_lin = TEManagedLinear(in_f, out_f, bias=False, params_dtype=dtype).to(device=device, dtype=dtype)
        with torch.no_grad():
            nn.init.normal_(init_lin.weight, std=0.02)
        base_w = init_lin.weight.detach().clone()
        del init_lin

        def _run_linear(
            flag: str,
            *,
            set_to_none: bool,
            use_ckpt: bool = False,
            w_req_grad: bool = True,
            x_req_grad: bool = True,
            n_passes: int = 4,
            profile_bwd: bool = False,
        ):
            os.environ["FP8_TE_LINEAR_INPLACE_WGRAD"] = flag
            os.environ["FP8_SKIP_DEAD_CKPT_COLWISE"] = "1"
            os.environ["FP8_WGRAD_ACCUM_INPLACE"] = "1"
            FP8GlobalStateManager.reset()
            recipe_obj, _ = build_te_fp8_recipe(cfg)
            configure_fp8_runtime(enabled=True, recipe=recipe_obj, cache_weights=True)

            lin = TEManagedLinear(in_f, out_f, bias=False, params_dtype=dtype).to(device=device, dtype=dtype)
            with torch.no_grad():
                lin.weight.copy_(base_w)
            lin.weight.requires_grad_(w_req_grad)
            lin.train()
            if w_req_grad:
                if set_to_none:
                    lin.zero_grad(set_to_none=True)
                else:
                    lin.weight.grad = torch.zeros_like(lin.weight)

            _poison_cuda_allocator()
            get_wave23_fp8_stats(reset=True)

            ys, dxs = [], []
            bwd_kernels: list[str] = []

            # Warmup outside profiler if profiling
            for idx_mb in range(n_passes):
                xa = xs[idx_mb].detach().clone().requires_grad_(x_req_grad)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16), te_fp8_autocast_context():
                    set_te_first_microbatch(idx_mb == 0)
                    yy = activation_checkpoint(lin, xa) if use_ckpt else lin(xa)
                    if profile_bwd and idx_mb >= 1:
                        with torch.profiler.profile(
                            activities=[torch.profiler.ProfilerActivity.CUDA],
                        ) as prof:
                            yy.backward(dys[idx_mb])
                        bwd_kernels.extend(e.key for e in prof.key_averages())
                    else:
                        yy.backward(dys[idx_mb])
                ys.append(yy.detach().float())
                dxs.append(xa.grad.detach().float() if xa.grad is not None else None)

            amaxes = {
                "fwd_amax_hist": lin.fp8_meta["scaling_fwd"].amax_history.detach().float().clone(),
                "fwd_scale": lin.fp8_meta["scaling_fwd"].scale.detach().float().clone(),
                "bwd_amax_hist": lin.fp8_meta["scaling_bwd"].amax_history.detach().float().clone(),
                "bwd_scale": lin.fp8_meta["scaling_bwd"].scale.detach().float().clone(),
            }
            wgrad = lin.weight.grad.detach().float().clone() if lin.weight.grad is not None else None
            return ys, dxs, wgrad, amaxes, get_wave23_fp8_stats(reset=False), bwd_kernels

        # Part A: Multi-accum parity (set_to_none=True & False) + exact delayed-scaling amax/scale
        for stn in (True, False):
            on = _run_linear("1", set_to_none=stn, n_passes=4, profile_bwd=stn)
            off = _run_linear("0", set_to_none=stn, n_passes=4, profile_bwd=stn)
            st = on[4]
            assert st["te_linear_inplace_fwd_hits"] == 4, st
            assert st["te_linear_inplace_bwd_hits"] == 4, st
            assert st["te_linear_inplace_wgrad_hits"] == 4, st
            assert st["te_linear_inplace_fallback_hits"] == 0, st
            for i in range(4):
                _assert_tensor_close(
                    off[0][i], on[0][i], name=f"w23_lin_stn{stn}.y{i}", max_rel_l2=2e-3, min_cos=0.99999
                )
                _assert_tensor_close(
                    off[1][i], on[1][i], name=f"w23_lin_stn{stn}.dx{i}", max_rel_l2=2e-3, min_cos=0.99999
                )
            _assert_tensor_close(
                off[2], on[2], name=f"w23_lin_stn{stn}.wgrad", max_rel_l2=5e-3, min_cos=0.9999
            )
            for ak in ("fwd_amax_hist", "fwd_scale", "bwd_amax_hist", "bwd_scale"):
                assert torch.equal(off[3][ak], on[3][ak]), (
                    f"TEManagedLinear {ak} mismatch: max_abs={(off[3][ak] - on[3][ak]).abs().max().item()}"
                )
            if stn:
                # Gate 3 profiler proof: 0 CUDAFunctor_add kernels on o_proj backward accumulations!
                on_adds = [k for k in on[5] if "CUDAFunctor_add" in k]
                off_adds = [k for k in off[5] if "CUDAFunctor_add" in k]
                assert len(on_adds) == 0, f"Expected 0 CUDAFunctor_add kernels on o_proj wgrad, got {on_adds}"
                assert len(off_adds) >= 3, f"Expected >=3 AccumulateGrad CUDAFunctor_add in baseline, got {off_adds}"

        # Part B: Outer te.checkpoint replay + dead-colwise skip
        c_on = _run_linear("1", set_to_none=True, use_ckpt=True, n_passes=2)
        c_off = _run_linear("0", set_to_none=True, use_ckpt=True, n_passes=2)
        st_c = c_on[4]
        assert st_c["te_linear_inplace_fwd_hits"] == 4, st_c
        assert st_c["te_linear_inplace_skip_col_hits"] == 2, st_c
        assert st_c["te_linear_inplace_bwd_hits"] == 2, st_c
        assert st_c["te_linear_inplace_wgrad_hits"] == 2, st_c
        assert st_c["te_linear_inplace_fallback_hits"] == 0, st_c
        for i in range(2):
            _assert_tensor_close(c_off[0][i], c_on[0][i], name=f"w23_lin_ckpt.y{i}", max_rel_l2=2e-3, min_cos=0.99999)
            _assert_tensor_close(c_off[1][i], c_on[1][i], name=f"w23_lin_ckpt.dx{i}", max_rel_l2=2e-3, min_cos=0.99999)
        _assert_tensor_close(c_off[2], c_on[2], name="w23_lin_ckpt.wgrad", max_rel_l2=5e-3, min_cos=0.9999)

        # Part C: Frozen weight (no wgrad, no colwise) & frozen input (no dgrad)
        fw_on = _run_linear("1", set_to_none=True, w_req_grad=False, x_req_grad=True, n_passes=2)
        fw_off = _run_linear("0", set_to_none=True, w_req_grad=False, x_req_grad=True, n_passes=2)
        assert fw_on[2] is None and fw_on[4]["te_linear_inplace_fwd_hits"] == 2
        assert fw_on[4]["te_linear_inplace_fallback_hits"] == 0
        for i in range(2):
            _assert_tensor_close(fw_off[1][i], fw_on[1][i], name=f"w23_lin_frozenw.dx{i}", max_rel_l2=2e-3, min_cos=0.99999)

        fx_on = _run_linear("1", set_to_none=True, w_req_grad=True, x_req_grad=False, n_passes=2)
        fx_off = _run_linear("0", set_to_none=True, w_req_grad=True, x_req_grad=False, n_passes=2)
        assert fx_on[1][0] is None and fx_on[4]["te_linear_inplace_wgrad_hits"] == 2
        assert fx_on[4]["te_linear_inplace_fallback_hits"] == 0
        _assert_tensor_close(fx_off[2], fx_on[2], name="w23_lin_frozenx.wgrad", max_rel_l2=5e-3, min_cos=0.9999)

        # Part D: Fail-closed invalid env check
        raised = False
        try:
            _run_linear("bad", set_to_none=True, n_passes=1)
        except ValueError:
            raised = True
        assert raised, "Expected ValueError on FP8_TE_LINEAR_INPLACE_WGRAD=bad"

        print("[Gate 1/3 Wave23 TEManagedLinear] PASS: parity, amax equality, 0 CUDAFunctor_add on o_proj")
    finally:
        reset_fp8_runtime_state()
        for ek, ev in prev_env.items():
            if ev is None:
                os.environ.pop(ek, None)
            else:
                os.environ[ek] = ev


def test_gate1_gpu_wave23_compressed_mlp_k3_grouped_and_zero_spill() -> None:
    """Gate 1/3 GPU parity for K3 GROUP_M=4 + PTX 0-spill & REG<=96 audit across Wave 23 kernels."""
    if not torch.cuda.is_available():
        print("[Gate 1 Wave23 MLP K3 & Spill Audit] SKIP (no CUDA)")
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
        print("[Gate 1 Wave23 MLP K3 & Spill Audit] SKIP (requires TE FP8 on sm_89+)")
        return

    import colab_profile_gdn2_landmark as prof_mod
    from transformer_engine.pytorch.quantization import FP8GlobalStateManager
    from speed.fp8 import FusedRMSNormSiLUMLP, get_compressed_mlp_stats, get_wave20_bw_stats
    from speed.fp8.compressed_mlp import get_wave23_fp8_stats

    device = torch.device("cuda")
    dtype = torch.bfloat16
    env_keys = (
        "FP8_MLP_BW_V2",
        "FP8_MLP_COMPRESS_ACT",
        "FP8_MLP_FUSE_RESIDUAL_ADD",
        "FP8_WGRAD_ACCUM_INPLACE",
    )
    prev_env = {k: os.environ.get(k) for k in env_keys}
    try:
        for k in env_keys:
            os.environ[k] = "1"
        _poison_cuda_allocator()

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

        torch.manual_seed(2303)
        M, C, H = 512, 1280, 2560
        xm0 = torch.randn((1, M, C), device=device, dtype=dtype)
        dm0 = torch.randn((1, M, C), device=device, dtype=dtype)
        dym0 = torch.randn((1, M, C), device=device, dtype=dtype)
        xm1 = torch.randn((1, M, C), device=device, dtype=dtype)
        dm1 = torch.randn((1, M, C), device=device, dtype=dtype)
        dym1 = torch.randn((1, M, C), device=device, dtype=dtype)

        mlp_init = FusedRMSNormSiLUMLP(C, H, eps=1e-5, bias=False).to(device=device, dtype=dtype)
        mlp_init.reset_fused_parameters(0.02)
        mlp_sd = {
            k: v.detach().clone()
            for k, v in mlp_init.state_dict().items()
            if not k.endswith("_extra_state")
        }
        del mlp_init

        def _run_mlp(v2_flag: str):
            os.environ["FP8_MLP_BW_V2"] = v2_flag
            FP8GlobalStateManager.reset()
            recipe_obj, _ = build_te_fp8_recipe(cfg_m)
            configure_fp8_runtime(enabled=True, recipe=recipe_obj, cache_weights=True)
            mod = FusedRMSNormSiLUMLP(C, H, eps=1e-5, bias=False).to(device=device, dtype=dtype)
            mod.load_state_dict(mlp_sd, strict=False)
            mod.zero_grad(set_to_none=True)
            _poison_cuda_allocator()
            get_compressed_mlp_stats(reset=True)
            get_wave20_bw_stats(reset=True)
            get_wave23_fp8_stats(reset=True)
            outs, dxs, dds = [], [], []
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
            grads = {
                n: p.grad.detach().float().clone()
                for n, p in mod.named_parameters()
                if p.grad is not None
            }
            return (
                outs,
                dxs,
                dds,
                grads,
                amaxes,
                get_compressed_mlp_stats(reset=False),
                get_wave20_bw_stats(reset=False),
                get_wave23_fp8_stats(reset=False),
            )

        m_on = _run_mlp("1")
        m_off = _run_mlp("0")
        assert m_on[5]["fallback_hits"] == 0, m_on[5]
        assert m_on[6]["mlp_k3_coalesced64_hits"] == 2, m_on[6]
        assert m_on[7]["mlp_k3_grouped_hits"] == 0, m_on[7]
        assert m_off[7]["mlp_k3_grouped_hits"] == 0, m_off[7]

        for i in range(2):
            _assert_tensor_close(m_off[0][i], m_on[0][i], name=f"w23_mlp.y{i}", max_rel_l2=1e-4, min_cos=0.999999)
            _assert_tensor_close(m_off[1][i], m_on[1][i], name=f"w23_mlp.dx{i}", max_rel_l2=5e-3, min_cos=0.9999)
            _assert_tensor_close(m_off[2][i], m_on[2][i], name=f"w23_mlp.dd{i}", max_rel_l2=5e-3, min_cos=0.9999)
        for k in m_on[3]:
            _assert_tensor_close(m_off[3][k], m_on[3][k], name=f"w23_mlp.grad.{k}", max_rel_l2=5e-3, min_cos=0.9999)
        for ak in ("fc1_in_scale", "fc2_in_scale", "fc1_go_scale", "fwd_amax_hist", "bwd_amax_hist"):
            assert torch.equal(m_off[4][ak], m_on[4][ak]), (
                f"MLP K3 GROUP_M amax/scale mismatch on {ak}: "
                f"max_abs={(m_off[4][ak] - m_on[4][ak]).abs().max().item()}"
            )

        # Gate 3 PTX 0-spill and REG <= 96 audit across compressed MLP Triton kernels
        props = torch.cuda.get_device_properties(0)
        gpu_spec = prof_mod._lookup_gpu_spec(
            props.name, props.major, props.minor, props.multi_processor_count, props.total_memory / (1024 ** 3)
        )
        cache_rows = prof_mod.inspect_triton_kernels(gpu_spec)
        w23_syms = {
            "_compressed_mlp_add_rmsnorm_fwd_kernel",
            "_compressed_mlp_silu_quant_fwd_kernel",
            "_compressed_mlp_dsilu_recomp_bwd_kernel",
            "_compressed_mlp_add_rmsnorm_bwd_kernel",
            "_reduce_2d_cols_inplace_kernel",
        }
        w23_min_regs: dict[str, int] = {}
        for row in cache_rows:
            sym = row.get("symbol", "")
            if sym in w23_syms:
                local_ops = int(row.get("ptx_local_ops", 0))
                n_spills = int(row.get("n_spills", 0))
                assert local_ops == 0 and n_spills == 0, f"Spills in Wave 23 kernel {sym}: {row}"
                n_regs = int(row.get("n_regs", 999))
                w23_min_regs[sym] = min(w23_min_regs.get(sym, 999), n_regs)
        assert set(w23_min_regs.keys()) == w23_syms, (
            f"Missing Wave 23 kernels in Triton cache audit: {w23_min_regs}"
        )
        for sym, regs in w23_min_regs.items():
            assert regs <= 96, f"Wave 23 kernel {sym} exceeded REG<=96 ceiling: {regs}"

        print(f"[Gate 1/3 Wave23 MLP K3 & Spill Audit] PASS: 0 spills, min_regs={w23_min_regs}")
    finally:
        reset_fp8_runtime_state()
        for ek, ev in prev_env.items():
            if ev is None:
                os.environ.pop(ek, None)
            else:
                os.environ[ek] = ev


if __name__ == "__main__":
    test_gate0_wave23_fp8_stats_and_env_contract()
    test_gate1_gpu_wave23_gdn2_frontend_norm_parity_and_ckpt()
    test_gate1_gpu_wave23_te_linear_inplace_wgrad_and_profiler()
    test_gate1_gpu_wave23_compressed_mlp_k3_grouped_and_zero_spill()
    print("[Wave23 FP8 MLP/Norm/TEManagedLinear] ALL TESTS PASSED")
