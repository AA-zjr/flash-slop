"""Core GDN-2 chunked Triton/FLA attention & Intra-Card CP lifecycle parity tests."""

from __future__ import annotations

from contextlib import contextmanager
import os

import pytest

try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]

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


def _make_gdn2_cfg(
    seq_len: int,
    *,
    recompute_mode: str = "none",
    beta_guard: bool = False,
    beta_guard_margin: float = 0.95,
    n_embd: int = 256,
    n_head: int = 4,
    head_dim: int = 64,
    bw_rank: int = 64,
):
    from speed.model.config import GPTConfig

    cfg = GPTConfig()
    for attr, val in (
        ("n_layer", 2),
        ("n_embd", n_embd),
        ("n_head", n_head),
        ("block_size", max(512, seq_len)),
        ("kimi_linear_enabled", True),
        ("kda_to_mla_ratio", 3),
        ("kda_mixer", "gdn2"),
        ("gdn2_head_dim", head_dim),
        ("gdn2_expand_v", 2.0),
        ("gdn2_num_v_heads", n_head),
        ("gdn2_bw_rank", bw_rank),
        ("gdn2_short_conv_kernel_size", 4),
        ("gdn2_use_short_conv", True),
        ("gdn2_allow_neg_eigval", False),
        ("gdn2_safe_gate", True),
        ("gdn2_gate_lower_bound", -5.0),
        ("gdn2_beta_guard", bool(beta_guard)),
        ("gdn2_beta_guard_margin", float(beta_guard_margin)),
        ("gdn2_fused", True),
        ("gdn2_fuse_in_norm", False),
        ("gdn2_internal_recompute_mode", recompute_mode),
        ("gdn2_disable_internal_recompute", "1" if recompute_mode == "none" else "0"),
        ("gdn2_recompute_lowrank_gates", "0"),
        ("activation_checkpoint_mode", "off"),
        ("kda_block_checkpoint", False),
        ("fp8_enabled", False),
        ("sm120_fp4_enabled", False),
    ):
        setattr(cfg, attr, val)
    return cfg


def _cp_env(enabled: bool, *, partitions: int = 4, use_cache: bool = True) -> dict[str, str]:
    return {
        "GDN2_FUSED_BW_IN_KERNEL": "1",
        "GDN2_BWD_FACTORED_WY": "1",
        "GDN2_FUSED_BWD_INTRA_GATE": "1",
        "GDN2_FUSED_FWD_O_NORM": "1",
        "GDN2_FWD_FUSE_H_O_PRE": "1",
        "GDN2_FWD_INTRA_PERSISTENT_G": "1",
        "GDN2_BWD_INTRA_PERSISTENT_G": "1",
        "GDN2_BWD_FUSE_DAV": "1",
        "GDN2_TILELANG_WY_INTRA_FUSED": "0",
        "GDN2_TILELANG_CONV_NORM": "0",
        "GDN2_INTRACARD_CP": "1" if enabled else "0",
        "GDN2_REQUIRE_INTRACARD_CP": "1" if enabled else "0",
        "GDN2_INTRACARD_CP_PARTITIONS": str(partitions),
        "GDN2_INTRACARD_CP_CACHE": "1" if (enabled and use_cache) else "0",
        "GDN2_INTRACARD_CP_FORCE": "0",
    }


def _build_gdn2_from_sd(cfg, base_sd: dict[str, torch.Tensor], device: torch.device, dtype: torch.dtype):
    from speed.gdn2 import GDN2Attention, install_gdn2_optimizations

    mod = GDN2Attention(cfg, layer_idx=0).to(device=device, dtype=dtype)
    mod.A_log.data = mod.A_log.data.float()
    mod.dt_bias.data = mod.dt_bias.data.float()
    mod.load_state_dict(base_sd)
    install_gdn2_optimizations(mod, cfg)
    mod.train()
    mod.zero_grad(set_to_none=True)
    return mod


def _print_grad_summary(prefix: str, grads_on: dict[str, torch.Tensor], grads_off: dict[str, torch.Tensor]) -> None:
    worst_cos = 1.0
    worst_name = ""
    worst_rel_l2 = 0.0
    worst_abs = 0.0
    for k in sorted(grads_off.keys()):
        if k not in grads_on:
            print(f"[{prefix}] MISSING grad key: {k}", flush=True)
            continue
        m = compute_parity_metrics(grads_on[k], grads_off[k])
        if m["cos_sim"] < worst_cos:
            worst_cos = m["cos_sim"]
            worst_name = k
        if m["rel_l2"] > worst_rel_l2:
            worst_rel_l2 = m["rel_l2"]
        if m["max_abs"] > worst_abs:
            worst_abs = m["max_abs"]
    print(
        f"[{prefix}] param_grads={len(grads_off)} worst_cos={worst_cos:.6f} ({worst_name}) "
        f"worst_rel_l2={worst_rel_l2:.3e} worst_max_abs={worst_abs:.3e}",
        flush=True,
    )


@pytest.mark.gpu
@pytest.mark.parametrize("seq_len", [128, 197])
def test_gdn2_fused_triton_vs_unfused_flags_parity(seq_len: int) -> None:
    """Verify GDN2Attention fwd+bwd parity with all Triton intra/WY/o_norm fusions ON vs OFF."""
    device = require_cuda()
    require_triton()

    from speed.gdn2 import GDN2Attention
    from speed.gdn2.cuda_kernels import get_gdn2_cuda_stats
    from speed.gdn2.triton.chunk_gdn2 import USE_FLA_GDN2

    if not USE_FLA_GDN2:
        pytest.skip("FLA GDN-2 overlay unavailable")

    dtype = torch.bfloat16
    B, C = 1, 256
    cfg = _make_gdn2_cfg(seq_len, recompute_mode="none")

    torch.manual_seed(2500 + seq_len)
    base = GDN2Attention(cfg, layer_idx=0).to(device=device, dtype=dtype)
    base.A_log.data = base.A_log.data.float()
    base.dt_bias.data = base.dt_bias.data.float()
    base_sd = {k: v.detach().clone() for k, v in base.state_dict().items()}
    del base

    x0 = (torch.randn(B, seq_len, C, device=device) * 0.25).to(dtype)
    dy0 = (torch.randn(B, seq_len, C, device=device) * 0.25).to(dtype)

    def _run(fused_flag: str):
        env = {
            "GDN2_FUSED_BW_IN_KERNEL": fused_flag,
            "GDN2_BWD_FACTORED_WY": fused_flag,
            "GDN2_FUSED_BWD_INTRA_GATE": fused_flag,
            "GDN2_FUSED_FWD_O_NORM": fused_flag,
            "GDN2_TILELANG_WY_INTRA_FUSED": "0",
            "GDN2_REQUIRE_TILELANG_WY_INTRA_FUSED": "0",
            "GDN2_TILELANG_CONV_NORM": "0",
            "GDN2_REQUIRE_TILELANG_CONV_NORM": "0",
            "GDN2_INTRACARD_CP": "0",
            "GDN2_REQUIRE_INTRACARD_CP": "0",
            "GDN2_CUDA_WY_INTRA_BWD": "0",
            "GDN2_REQUIRE_CUDA_WY_INTRA_BWD": "0",
            "GDN2_CUDA_CONV_NORM_FWD": "0",
            "GDN2_REQUIRE_CUDA_CONV_NORM_FWD": "0",
            "GDN2_CUDA_CONV_NORM_BWD": "0",
            "GDN2_REQUIRE_CUDA_CONV_NORM_BWD": "0",
            "GDN2_CUDA_BWD_DHU": "0",
            "GDN2_REQUIRE_CUDA_BWD_DHU": "0",
            "GDN2_CUDA_RMSNORM_GATE_BWD": "0",
            "GDN2_REQUIRE_CUDA_RMSNORM_GATE_BWD": "0",
            "GDN2_CUDA_CONV_LOWRANK_INTRA_WY": "0",
            "GDN2_REQUIRE_CUDA_CONV_LOWRANK_INTRA_WY": "0",
            "GDN2_CUDA_RECOMPUTE_GATE_WY": "0",
            "GDN2_REQUIRE_CUDA_RECOMPUTE_GATE_WY": "0",
            "GDN2_CUDA_FWD_H_O_RMSNORM": "0",
            "GDN2_REQUIRE_CUDA_FWD_H_O_RMSNORM": "0",
            "GDN2_CUDA_BWD_CP_FUSED": "0",
            "GDN2_REQUIRE_CUDA_BWD_CP_FUSED": "0",
        }
        with _temp_env(env):
            get_gdn2_cuda_stats(reset=True)
            mod = _build_gdn2_from_sd(cfg, base_sd, device, dtype)
            xi = x0.clone().requires_grad_(True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                yi = mod(xi)
                yi.backward(dy0)
            grads = {n: p.grad.detach().clone() for n, p in mod.named_parameters() if p.grad is not None}
            return yi.detach().clone(), xi.grad.detach().clone(), grads, get_gdn2_cuda_stats()

    y_off, dx_off, grads_off, cuda_off = _run("0")
    y_on, dx_on, grads_on, cuda_on = _run("1")
    for label, st in (("off", cuda_off), ("on", cuda_on)):
        active_cuda = {
            k: v
            for k, v in st.items()
            if k.endswith("_hits") and not k.endswith("_fallback_hits") and v != 0
        }
        assert not active_cuda, f"CUDA overlays must be isolated off in fused_flag={label}: {active_cuda}"

    print(
        f"[gdn2_core.T{seq_len}] y={compute_parity_metrics(y_on, y_off)} "
        f"dx={compute_parity_metrics(dx_on, dx_off)}",
        flush=True,
    )
    _print_grad_summary(f"gdn2_core.T{seq_len}", grads_on, grads_off)

    assert_parity(y_on, y_off, atol=3e-2, rtol=3e-2, min_cos=0.999, name=f"gdn2_core.T{seq_len}.y")
    assert_parity(dx_on, dx_off, atol=5e-2, rtol=5e-2, min_cos=0.997, name=f"gdn2_core.T{seq_len}.dx")
    assert set(grads_on.keys()) == set(grads_off.keys())
    for k in grads_off:
        assert_parity(grads_on[k], grads_off[k], atol=6e-2, rtol=6e-2, min_cos=0.996, name=f"gdn2_core.T{seq_len}.{k}")


@pytest.mark.gpu
@pytest.mark.parametrize(
    "seq_len,recompute_mode",
    [
        (512, "core"),
        (500, "core"),
        (512, "none"),
        (500, "none"),
    ],
)
def test_gdn2_attention_intracard_cp_recompute_modes_parity_gpu(
    seq_len: int, recompute_mode: str
) -> None:
    """L2 GDN2Attention (_ChunkGDN2ReplayFunc): CP ON (P=4) vs OFF across core/none recompute & non-multiple T."""
    device = require_cuda()
    require_triton()

    from fla.ops.common.chunk_delta_h import get_delta_h_wave17_stats
    from speed.gdn2 import GDN2Attention
    from speed.gdn2.cuda_intracard_cp import get_intracard_cp_stats
    from speed.gdn2.triton.chunk_gdn2 import USE_FLA_GDN2
    from speed.gdn2.triton.gdn2_core import get_gdn2_core_stats

    if not USE_FLA_GDN2:
        pytest.skip("FLA GDN-2 overlay unavailable")

    dtype = torch.bfloat16
    B, C = 1, 256
    cfg = _make_gdn2_cfg(seq_len, recompute_mode=recompute_mode)

    torch.manual_seed(3100 + seq_len + (1 if recompute_mode == "core" else 0))
    base = GDN2Attention(cfg, layer_idx=0).to(device=device, dtype=dtype)
    base.A_log.data = base.A_log.data.float()
    base.dt_bias.data = base.dt_bias.data.float()
    base_sd = {k: v.detach().clone() for k, v in base.state_dict().items()}
    del base

    x0 = (torch.randn(B, seq_len, C, device=device) * 0.25).to(dtype)
    dy0 = (torch.randn(B, seq_len, C, device=device) * 0.25).to(dtype)

    def _run(cp_on: bool):
        poison_cuda_allocator(device, num_chunks=2, chunk_mb=8)
        get_intracard_cp_stats(reset=True)
        get_delta_h_wave17_stats(reset=True)
        get_gdn2_core_stats(reset=True)
        with _temp_env(_cp_env(cp_on, partitions=4, use_cache=True)):
            mod = _build_gdn2_from_sd(cfg, base_sd, device, dtype)
            xi = x0.clone().requires_grad_(True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                yi = mod(xi)
                yi.backward(dy0)
            grads = {n: p.grad.detach().clone() for n, p in mod.named_parameters() if p.grad is not None}
            cp_stats = get_intracard_cp_stats()
            w17_stats = get_delta_h_wave17_stats()
            core_stats = get_gdn2_core_stats()
            return yi.detach().clone(), xi.grad.detach().clone(), grads, cp_stats, w17_stats, core_stats

    y_off, dx_off, grads_off, cp_off, w17_off, core_off = _run(False)
    y_on, dx_on, grads_on, cp_on, w17_on, core_on = _run(True)

    tag = f"gdn2_cp.T{seq_len}.{recompute_mode}"
    print(
        f"[{tag}] cp_stats={cp_on} w17_stats={w17_on} core_stats={core_on} "
        f"| off_cp_fwd={w17_off['intracard_cp_fwd_hits']}",
        flush=True,
    )
    print(
        f"[{tag}] y={compute_parity_metrics(y_on, y_off)} dx={compute_parity_metrics(dx_on, dx_off)}",
        flush=True,
    )
    _print_grad_summary(tag, grads_on, grads_off)

    assert w17_off["intracard_cp_fwd_hits"] == 0 and w17_off["intracard_cp_bwd_hits"] == 0
    assert cp_on["fallback_hits"] == 0, f"Unexpected CP fallback_hits: {cp_on}"
    assert cp_on["cp_cache_misses"] == 0, f"Unexpected cp_cache_misses: {cp_on}"
    assert w17_on["intracard_cp_fallbacks"] == 0, f"Unexpected Wave17 CP fallbacks: {w17_on}"
    assert w17_on["intracard_cp_fwd_hits"] >= 1, f"Expected intracard_cp_fwd_hits >= 1, got {w17_on}"
    assert w17_on["intracard_cp_bwd_hits"] >= 1, f"Expected intracard_cp_bwd_hits >= 1, got {w17_on}"
    assert cp_on["cp_cache_bwd_hits"] >= 1, f"Expected cp_cache_bwd_hits >= 1, got {cp_on}"
    if recompute_mode == "core":
        assert core_on["core_recompute_calls"] >= 1, f"Expected core_recompute_calls >= 1, got {core_on}"
        assert cp_on["cp_cache_fwd_recompute_hits"] >= 1, (
            f"core recompute must reuse CPCache h_init across g_last->full_g switch, got {cp_on}"
        )
    else:
        assert core_on["direct_retain_hits"] >= 1, f"Expected direct_retain_hits >= 1, got {core_on}"
        assert cp_on["cp_cache_fwd_recompute_hits"] == 0, (
            f"none mode saves h and must not call fwd_h recompute, got {cp_on}"
        )

    assert_parity(y_on, y_off, atol=3e-2, rtol=3e-2, min_cos=0.999, name=f"{tag}.y")
    assert_parity(dx_on, dx_off, atol=5e-2, rtol=5e-2, min_cos=0.997, name=f"{tag}.dx")
    assert set(grads_on.keys()) == set(grads_off.keys())
    for k in sorted(grads_off.keys()):
        assert_grad_parity(
            grads_on[k],
            grads_off[k],
            atol=6e-2,
            rtol=6e-2,
            min_cos=0.998,
            max_rel_l2=3e-2,
            ulp_mult=4.0,
            dtype="bf16",
            name=f"{tag}.{k}",
        )


@pytest.mark.gpu
@pytest.mark.parametrize("recompute_mode", ["core", "none"])
def test_gdn2_attention_intracard_cp_beta_guard_parity_gpu(recompute_mode: str) -> None:
    """L2 GDN2Attention: CP ON (P=4) vs OFF with GDN2_BETA_GUARD=1 (margin=0.95) full-grad parity."""
    device = require_cuda()
    require_triton()

    from fla.ops.common.chunk_delta_h import get_delta_h_wave17_stats
    from speed.gdn2 import GDN2Attention
    from speed.gdn2.cuda_intracard_cp import get_intracard_cp_stats
    from speed.gdn2.triton.chunk_gdn2 import USE_FLA_GDN2
    from speed.gdn2.triton.gdn2_core import get_gdn2_core_stats

    if not USE_FLA_GDN2:
        pytest.skip("FLA GDN-2 overlay unavailable")

    dtype = torch.bfloat16
    B, T, C = 1, 512, 256
    cfg = _make_gdn2_cfg(
        T, recompute_mode=recompute_mode, beta_guard=True, beta_guard_margin=0.95
    )

    torch.manual_seed(3200 + (1 if recompute_mode == "core" else 0))
    base = GDN2Attention(cfg, layer_idx=0).to(device=device, dtype=dtype)
    base.A_log.data = base.A_log.data.float()
    base.dt_bias.data = base.dt_bias.data.float()
    base_sd = {k: v.detach().clone() for k, v in base.state_dict().items()}
    del base

    x0 = (torch.randn(B, T, C, device=device) * 0.25).to(dtype)
    dy0 = (torch.randn(B, T, C, device=device) * 0.25).to(dtype)

    def _run(cp_on: bool):
        poison_cuda_allocator(device, num_chunks=2, chunk_mb=8)
        get_intracard_cp_stats(reset=True)
        get_delta_h_wave17_stats(reset=True)
        get_gdn2_core_stats(reset=True)
        env = _cp_env(cp_on, partitions=4, use_cache=True)
        env["GDN2_BETA_GUARD"] = "1"
        env["GDN2_BETA_GUARD_MARGIN"] = "0.95"
        with _temp_env(env):
            mod = _build_gdn2_from_sd(cfg, base_sd, device, dtype)
            xi = x0.clone().requires_grad_(True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                yi = mod(xi)
                yi.backward(dy0)
            grads = {n: p.grad.detach().clone() for n, p in mod.named_parameters() if p.grad is not None}
            return (
                yi.detach().clone(),
                xi.grad.detach().clone(),
                grads,
                get_intracard_cp_stats(),
                get_delta_h_wave17_stats(),
                get_gdn2_core_stats(),
            )

    y_off, dx_off, grads_off, _cp_off, _w17_off, _core_off = _run(False)
    y_on, dx_on, grads_on, cp_on, w17_on, core_on = _run(True)

    tag = f"gdn2_cp_betaguard.{recompute_mode}"
    print(f"[{tag}] cp_stats={cp_on} w17_stats={w17_on} core_stats={core_on}", flush=True)
    print(
        f"[{tag}] y={compute_parity_metrics(y_on, y_off)} dx={compute_parity_metrics(dx_on, dx_off)}",
        flush=True,
    )
    _print_grad_summary(tag, grads_on, grads_off)

    assert cp_on["fallback_hits"] == 0, f"Unexpected CP fallbacks under beta_guard: {cp_on}"
    assert cp_on["cp_cache_misses"] == 0, f"Unexpected CPCache misses under beta_guard: {cp_on}"
    assert w17_on["intracard_cp_fallbacks"] == 0, f"Unexpected Wave17 CP fallbacks: {w17_on}"
    assert w17_on["intracard_cp_fwd_hits"] >= 1
    assert w17_on["intracard_cp_bwd_hits"] >= 1
    assert cp_on["cp_cache_bwd_hits"] >= 1
    if recompute_mode == "core":
        assert cp_on["cp_cache_fwd_recompute_hits"] >= 1
    else:
        assert cp_on["cp_cache_fwd_recompute_hits"] == 0

    assert_parity(y_on, y_off, atol=3e-2, rtol=3e-2, min_cos=0.999, name=f"{tag}.y")
    assert_parity(dx_on, dx_off, atol=5e-2, rtol=5e-2, min_cos=0.997, name=f"{tag}.dx")
    assert set(grads_on.keys()) == set(grads_off.keys())
    for k in sorted(grads_off.keys()):
        assert_grad_parity(
            grads_on[k],
            grads_off[k],
            atol=6e-2,
            rtol=6e-2,
            min_cos=0.998,
            max_rel_l2=3e-2,
            ulp_mult=4.0,
            dtype="bf16",
            name=f"{tag}.{k}",
        )


@pytest.mark.gpu
def test_gdn2_attention_intracard_cp_logical_chunk_handoff_gpu() -> None:
    """L2 GDN2Attention: 2 consecutive logical chunks (final_state -> initial_state) CP ON vs OFF."""
    device = require_cuda()
    require_triton()

    from fla.ops.common.chunk_delta_h import get_delta_h_wave17_stats
    from speed.gdn2 import GDN2Attention
    from speed.gdn2.cuda_intracard_cp import get_intracard_cp_stats
    from speed.gdn2.triton.chunk_gdn2 import USE_FLA_GDN2

    if not USE_FLA_GDN2:
        pytest.skip("FLA GDN-2 overlay unavailable")

    dtype = torch.bfloat16
    B, T, C = 1, 512, 256
    cfg = _make_gdn2_cfg(T, recompute_mode="core")

    torch.manual_seed(3300)
    base = GDN2Attention(cfg, layer_idx=0).to(device=device, dtype=dtype)
    base.A_log.data = base.A_log.data.float()
    base.dt_bias.data = base.dt_bias.data.float()
    base_sd = {k: v.detach().clone() for k, v in base.state_dict().items()}
    del base

    x0 = (torch.randn(B, T, C, device=device) * 0.25).to(dtype)
    x1 = (torch.randn(B, T, C, device=device) * 0.25).to(dtype)
    dy0 = (torch.randn(B, T, C, device=device) * 0.25).to(dtype)
    dy1 = (torch.randn(B, T, C, device=device) * 0.25).to(dtype)

    def _run(cp_on: bool):
        poison_cuda_allocator(device, num_chunks=2, chunk_mb=8)
        get_intracard_cp_stats(reset=True)
        get_delta_h_wave17_stats(reset=True)
        with _temp_env(_cp_env(cp_on, partitions=4, use_cache=True)):
            mod = _build_gdn2_from_sd(cfg, base_sd, device, dtype)
            c0 = x0.clone().requires_grad_(True)
            c1 = x1.clone().requires_grad_(True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                y0, mem0 = mod.forward_logical_chunk(
                    c0, memory=None, output_final_state=True, packed_conv_cache=True
                )
                y1, mem1 = mod.forward_logical_chunk(
                    c1, memory=mem0, output_final_state=True, packed_conv_cache=True
                )
                loss = (y0 * dy0).sum() + (y1 * dy1).sum()
                loss.backward()
            grads = {n: p.grad.detach().clone() for n, p in mod.named_parameters() if p.grad is not None}
            return (
                y0.detach().clone(),
                y1.detach().clone(),
                mem0["recurrent_state"].detach().clone(),
                mem1["recurrent_state"].detach().clone(),
                c0.grad.detach().clone(),
                c1.grad.detach().clone(),
                grads,
                get_intracard_cp_stats(),
                get_delta_h_wave17_stats(),
            )

    y0_off, y1_off, s0_off, s1_off, dx0_off, dx1_off, g_off, _cp_off, _w17_off = _run(False)
    y0_on, y1_on, s0_on, s1_on, dx0_on, dx1_on, g_on, cp_on, w17_on = _run(True)

    tag = "gdn2_cp_logical_2chunk"
    print(f"[{tag}] cp_stats={cp_on} w17_stats={w17_on}", flush=True)
    print(
        f"[{tag}] y0={compute_parity_metrics(y0_on, y0_off)} y1={compute_parity_metrics(y1_on, y1_off)} "
        f"s0={compute_parity_metrics(s0_on, s0_off)} s1={compute_parity_metrics(s1_on, s1_off)}",
        flush=True,
    )
    print(
        f"[{tag}] dx0={compute_parity_metrics(dx0_on, dx0_off)} dx1={compute_parity_metrics(dx1_on, dx1_off)}",
        flush=True,
    )
    _print_grad_summary(tag, g_on, g_off)

    assert cp_on["fallback_hits"] == 0, f"Unexpected CP fallbacks: {cp_on}"
    assert cp_on["cp_cache_misses"] == 0, f"Unexpected CPCache misses: {cp_on}"
    assert w17_on["intracard_cp_fallbacks"] == 0, f"Unexpected Wave17 CP fallbacks: {w17_on}"
    assert cp_on["cp_cache_fwd_recompute_hits"] == 2, (
        f"Expected 2 fwd_h CPCache recompute hits across 2 chunks, got {cp_on}"
    )
    assert cp_on["cp_cache_bwd_hits"] == 2, (
        f"Expected 2 bwd CPCache hits across 2 chunks, got {cp_on}"
    )
    assert w17_on["intracard_cp_bwd_hits"] == 2

    assert_parity(y0_on, y0_off, atol=3e-2, rtol=3e-2, min_cos=0.999, name=f"{tag}.y0")
    assert_parity(y1_on, y1_off, atol=3e-2, rtol=3e-2, min_cos=0.999, name=f"{tag}.y1")
    assert_parity(s0_on, s0_off, atol=3e-2, rtol=3e-2, min_cos=0.999, name=f"{tag}.state0")
    assert_parity(s1_on, s1_off, atol=3e-2, rtol=3e-2, min_cos=0.999, name=f"{tag}.state1")
    assert_parity(dx0_on, dx0_off, atol=5e-2, rtol=5e-2, min_cos=0.997, name=f"{tag}.dx0")
    assert_parity(dx1_on, dx1_off, atol=5e-2, rtol=5e-2, min_cos=0.997, name=f"{tag}.dx1")
    assert set(g_on.keys()) == set(g_off.keys())
    for k in sorted(g_off.keys()):
        assert_grad_parity(
            g_on[k],
            g_off[k],
            atol=6e-2,
            rtol=6e-2,
            min_cos=0.998,
            max_rel_l2=3e-2,
            ulp_mult=4.0,
            dtype="bf16",
            name=f"{tag}.{k}",
        )
