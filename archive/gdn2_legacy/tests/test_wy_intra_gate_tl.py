"""Wave 26-v4 TileLang fused WY + Intra-Gate backward kernel tests."""

from __future__ import annotations

from contextlib import contextmanager
import os

import pytest
import torch

from tests.helpers import assert_parity, require_cuda, require_tilelang, require_triton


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


@pytest.mark.cpu
def test_wy_intra_env_and_eligibility_cpu() -> None:
    """Validate env parsing, BV/warp resolution, and fail-closed CPU eligibility."""
    import importlib.util
    from pathlib import Path
    import sys

    try:
        from speed.overlays.fla.fla.ops.gdn2.wy_intra_gate_tilelang import (
            can_use_tilelang_wy_intra_fused,
            resolve_tilelang_wy_intra_bv_warps,
            validate_tilelang_wy_intra_env,
        )
    except ModuleNotFoundError as exc:
        if exc.name != "triton":
            raise
        mod_path = (
            Path(__file__).resolve().parents[3]
            / "speed/overlays/fla/fla/ops/gdn2/wy_intra_gate_tilelang.py"
        )
        spec = importlib.util.spec_from_file_location("_wy_intra_gate_tl_cpu_probe", mod_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules["_wy_intra_gate_tl_cpu_probe"] = mod
        spec.loader.exec_module(mod)
        can_use_tilelang_wy_intra_fused = mod.can_use_tilelang_wy_intra_fused
        resolve_tilelang_wy_intra_bv_warps = mod.resolve_tilelang_wy_intra_bv_warps
        validate_tilelang_wy_intra_env = mod.validate_tilelang_wy_intra_env

    assert resolve_tilelang_wy_intra_bv_warps(64, 128) == (64, 16)
    assert resolve_tilelang_wy_intra_bv_warps(32, 64) == (64, 8)
    assert resolve_tilelang_wy_intra_bv_warps(64, 32) == (32, 8)

    with _temp_env({"GDN2_TILELANG_WY_INTRA_FUSED": None, "GDN2_REQUIRE_TILELANG_WY_INTRA_FUSED": None}):
        assert validate_tilelang_wy_intra_env() == ("auto", False)

    for bad_mode in ("yes", "2", ""):
        with _temp_env({"GDN2_TILELANG_WY_INTRA_FUSED": bad_mode, "GDN2_REQUIRE_TILELANG_WY_INTRA_FUSED": "0"}):
            with pytest.raises(RuntimeError):
                validate_tilelang_wy_intra_env()

    with _temp_env({"GDN2_TILELANG_WY_INTRA_FUSED": "0", "GDN2_REQUIRE_TILELANG_WY_INTRA_FUSED": "1"}):
        with pytest.raises(RuntimeError):
            validate_tilelang_wy_intra_env()

    B, T, H, K, V, BT = 1, 64, 4, 64, 128, 64
    q = torch.randn(B, T, H, K, dtype=torch.bfloat16)
    k = torch.randn(B, T, H, K, dtype=torch.bfloat16)
    v = torch.randn(B, T, H, V, dtype=torch.bfloat16)
    b = torch.randn(B, T, H, K, dtype=torch.bfloat16)
    w_gate = torch.randn(B, T, H, V, dtype=torch.bfloat16)
    g_org = torch.randn(B, T, H, K, dtype=torch.bfloat16)
    Akk = torch.randn(B, T, H, BT, dtype=torch.bfloat16)
    h = torch.randn(B * (T // BT) * H, K, V, dtype=torch.bfloat16)
    do = torch.randn(B, T, H, V, dtype=torch.bfloat16)
    dh = torch.randn_like(h)
    dv = torch.randn_like(v)
    A_log = torch.randn(H, dtype=torch.float32)
    dt_bias = torch.randn(H * K, dtype=torch.float32)

    kwargs = dict(
        q=q, k=k, v=v, v_new=None, b=b, w_gate=w_gate, u_wy=None, w_wy=None,
        g_org=g_org, Akk=Akk, h=h, do=do, dh=dh, dv=dv, A_log=A_log, dt_bias=dt_bias,
        cu_seqlens=None, BT=BT, K=K, V=V, state_v_first=False, safe_gate=True,
        inter_dtype=torch.bfloat16, dA_dtype=torch.bfloat16,
    )

    with _temp_env({"GDN2_TILELANG_WY_INTRA_FUSED": "0", "GDN2_REQUIRE_TILELANG_WY_INTRA_FUSED": "0"}):
        ok, reason = can_use_tilelang_wy_intra_fused(**kwargs)
        assert not ok and reason == "disabled"

    with _temp_env({"GDN2_TILELANG_WY_INTRA_FUSED": "1", "GDN2_REQUIRE_TILELANG_WY_INTRA_FUSED": "0"}):
        ok, reason = can_use_tilelang_wy_intra_fused(**kwargs)
        assert not ok and reason != "ok"

    with _temp_env({"GDN2_TILELANG_WY_INTRA_FUSED": "1", "GDN2_REQUIRE_TILELANG_WY_INTRA_FUSED": "1"}):
        with pytest.raises(RuntimeError, match="GDN2_REQUIRE_TILELANG_WY_INTRA_FUSED=1"):
            can_use_tilelang_wy_intra_fused(**kwargs)


@pytest.mark.gpu
@pytest.mark.tilelang
@pytest.mark.parametrize("seq_len", [256, 197])
def test_wy_intra_gate_tl_v4_e2e_parity(seq_len: int) -> None:
    """Compare GDN2Attention fwd+bwd with TileLang v4 WY+Intra ON vs Triton reference OFF."""
    device = require_cuda()
    require_triton()
    require_tilelang()

    from speed.gdn2 import GDN2Attention, install_gdn2_optimizations
    from speed.gdn2.triton.chunk_gdn2 import USE_FLA_GDN2
    from speed.model.config import GPTConfig

    if not USE_FLA_GDN2:
        pytest.skip("FLA GDN-2 overlay unavailable")

    dtype = torch.bfloat16
    B, C = 1, 512
    cfg = GPTConfig()
    for attr, val in (
        ("n_layer", 2),
        ("n_embd", C),
        ("n_head", 8),
        ("block_size", max(256, seq_len)),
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

    torch.manual_seed(2600 + seq_len)
    base = GDN2Attention(cfg, layer_idx=0).to(device=device, dtype=dtype)
    base.A_log.data = base.A_log.data.float()
    base.dt_bias.data = base.dt_bias.data.float()
    base_sd = {k: v.detach().clone() for k, v in base.state_dict().items()}
    del base

    x0 = (torch.randn(B, seq_len, C, device=device, dtype=torch.float32) * 0.25).to(dtype)
    dy0 = (torch.randn(B, seq_len, C, device=device, dtype=torch.float32) * 0.25).to(dtype)

    def _run(tl_mode: str):
        env = {
            "GDN2_TILELANG_WY_INTRA_FUSED": tl_mode,
            "GDN2_REQUIRE_TILELANG_WY_INTRA_FUSED": "1" if tl_mode == "1" else "0",
            "GDN2_BWD_FACTORED_WY": "1",
            "GDN2_FUSED_BWD_INTRA_GATE": "1",
            "GDN2_BWD_FUSE_DAV": "1",
            "GDN2_BWD_INTERMEDIATE_BF16": "1",
            "GDN2_BWD_DA_BF16": "1",
            "GDN2_FUSED_BW_IN_KERNEL": "1",
            "GDN2_FUSED_FWD_O_NORM": "1",
        }
        with _temp_env(env):
            mod = GDN2Attention(cfg, layer_idx=0).to(device=device, dtype=dtype)
            mod.A_log.data = mod.A_log.data.float()
            mod.dt_bias.data = mod.dt_bias.data.float()
            mod.load_state_dict(base_sd)
            install_gdn2_optimizations(mod, cfg)
            mod.train()
            mod.zero_grad(set_to_none=True)
            xi = x0.clone().requires_grad_(True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                yi = mod(xi)
                yi.backward(dy0)
            grads = {n: p.grad.detach().clone() for n, p in mod.named_parameters() if p.grad is not None}
            return yi.detach().clone(), xi.grad.detach().clone(), grads

    y_ref, dx_ref, grads_ref = _run("0")
    y_tl, dx_tl, grads_tl = _run("1")

    assert_parity(y_tl, y_ref, atol=3e-2, rtol=3e-2, min_cos=0.999, name=f"wy_tl.T{seq_len}.y")
    assert_parity(dx_tl, dx_ref, atol=5e-2, rtol=5e-2, min_cos=0.995, name=f"wy_tl.T{seq_len}.dx")
    assert set(grads_tl.keys()) == set(grads_ref.keys())
    for name in grads_ref:
        assert_parity(
            grads_tl[name],
            grads_ref[name],
            atol=8e-2,
            rtol=8e-2,
            min_cos=0.995,
            name=f"wy_tl.T{seq_len}.grad.{name}",
        )


@pytest.mark.gpu
@pytest.mark.tilelang
def test_wy_intra_gate_tl_v4_cubin_resources() -> None:
    """Audit compiled TileLang v4 kernel resources: REG <= 128 and LOCAL == 0."""
    require_cuda()
    require_tilelang()

    from speed.overlays.fla.fla.ops.gdn2.wy_intra_gate_tilelang import (
        get_compiled_tilelang_wy_intra_kernel,
        inspect_tilelang_wy_intra_kernel_resources,
    )

    k_obj = get_compiled_tilelang_wy_intra_kernel(
        H=20,
        K=64,
        V=128,
        BT=64,
        a_log_dtype=torch.float32,
        dt_bias_dtype=torch.float32,
        has_bias=True,
        use_lower_bound=True,
        fuse_bw_sigmoid=True,
        is_even_t=True,
    )
    res = inspect_tilelang_wy_intra_kernel_resources(k_obj)
    assert int(res["LOCAL"]) == 0, f"TileLang v4 kernel spilled to LOCAL: {res}"
    assert int(res["REG"]) <= 128, f"TileLang v4 kernel exceeded REG<=128: {res}"
    assert int(res["SHARED_TOTAL"]) <= 99 * 1024, f"TileLang v4 SMEM exceeded 99 KiB: {res}"
