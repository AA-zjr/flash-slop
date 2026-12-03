from __future__ import annotations

from types import SimpleNamespace

import torch

from ..harness import ModulePlan, Stage
from ..spec import (
    Geometry,
    depthwise_conv_model,
    linear_model,
    matrix_state_core_model,
    norm_model,
)


def availability() -> str | None:
    try:
        from ....gdn2 import GDN2Attention  # noqa: F401
    except Exception as exc:
        return repr(exc)
    return None


def build(geometry: Geometry, device: torch.device, dtype: torch.dtype, impl: str = "reference") -> ModulePlan:
    from ....gdn2 import GDN2Attention
    from ....gdn2.native import _get_fused_ops

    g = geometry
    assert impl in ("reference", "optimized"), impl
    is_opt = impl == "optimized"
    if is_opt and not _get_fused_ops()["use_fla"]:
        raise RuntimeError("optimized impl requires fla-core GDN-2 kernels on this host")

    cfg = SimpleNamespace(
        n_embd=g.hidden,
        n_head=g.heads,
        gdn2_head_dim=g.head_dim,
        gdn2_expand_v=g.kv_head_dim / g.head_dim,
        gdn2_short_conv_kernel_size=4,
        gdn2_use_short_conv=True,
        gdn2_fused=is_opt,
        gdn2_fuse_in_norm=False,
    )
    module = GDN2Attention(cfg, layer_idx=0)
    a_log, dt_bias = module.A_log.detach().clone(), module.dt_bias.detach().clone()
    module = module.to(device=device, dtype=dtype).eval()
    module.A_log.data = a_log.to(device=device, dtype=torch.float32)
    module.dt_bias.data = dt_bias.to(device=device, dtype=torch.float32)

    B, T = g.batch, g.seq_len
    kd = g.heads * g.head_dim
    vd = g.heads * g.kv_head_dim
    hv = g.kv_head_dim
    torch.manual_seed(0)
    x = torch.randn(B, T, g.hidden, device=device, dtype=dtype)
    st: dict = {}

    if is_opt:
        ops = _get_fused_ops()

        def s_qkv_proj():
            proj = module.in_proj(x)
            st["qkv_raw"], st["f0"], st["b_flat"], st["w_flat"], st["g0"] = proj.split(
                [2 * kd + vd, hv, kd, vd, hv], dim=-1
            )

        def s_short_conv():
            raw = st["qkv_raw"]
            if ops["conv_norm"] is not None and ops["can_conv_norm"](raw, g.head_dim, hv, 4):
                w, b = module.qkv_conv1d.conv_weight_bias()
                st["q"], st["k"], st["v"] = ops["conv_norm"](
                    raw, w, b, num_heads=g.heads, num_v_heads=g.heads, head_k_dim=g.head_dim, head_v_dim=hv
                )
                st["qk_normed"] = True
            else:
                q, k, v = module.qkv_conv1d(raw, activation="silu").split([kd, kd, vd], dim=-1)
                st["q"] = q.view(B, T, g.heads, g.head_dim)
                st["k"] = k.view(B, T, g.heads, g.head_dim)
                st["v"] = v.view(B, T, g.heads, hv)
                st["qk_normed"] = False

        def s_gate_proj():
            st["raw_g"] = module.f_up(st["f0"]).view(B, T, g.heads, g.head_dim)
            st["gate"] = module.g_up(st["g0"]).view(B, T, g.heads, hv)
            b_flat, w_flat = st["b_flat"], st["w_flat"]
            if ops["bw_sigmoid"] is not None and ops["can_bw_sigmoid"](b_flat, w_flat):
                b_act, w_act = ops["bw_sigmoid"](b_flat, w_flat, b_scale=1.0, out_dtype=st["q"].dtype)
                st["b_in"] = b_act.view(B, T, g.heads, g.head_dim)
                st["w_in"] = w_act.view(B, T, g.heads, hv)
                st["bw_act"] = True
            else:
                st["b_in"] = b_flat.view(B, T, g.heads, g.head_dim)
                st["w_in"] = w_flat.view(B, T, g.heads, hv)
                st["bw_act"] = False

        def s_core():
            st["o"] = module._gdn2_core(
                st["q"], st["k"], st["v"], st["raw_g"], st["b_in"], st["w_in"],
                qk_l2normed=st["qk_normed"], bw_activated=st["bw_act"],
            )[0]

        def s_out_norm_proj():
            st["y"] = module._finish(st["o"], st["gate"], (B, T))
    else:
        def s_qkv_proj():
            st["q_p"] = module.q_proj(x)
            st["k_p"] = module.k_proj(x)
            st["v_p"] = module.v_proj(x)

        def s_short_conv():
            st["q"] = module.q_conv1d(st["q_p"], activation="silu").view(B, T, g.heads, g.head_dim)
            st["k"] = module.k_conv1d(st["k_p"], activation="silu").view(B, T, g.heads, g.head_dim)
            st["v"] = module.v_conv1d(st["v_p"], activation="silu").view(B, T, g.heads, hv)

        def s_gate_proj():
            st["raw_g"] = module.f_proj(x).view(B, T, g.heads, g.head_dim)
            st["b_in"] = module.b_proj(x).view(B, T, g.heads, g.head_dim)
            st["w_in"] = module.w_proj(x).view(B, T, g.heads, hv)
            st["gate"] = module.g_proj(x).view(B, T, g.heads, hv)

        def s_core():
            st["o"] = module._gdn2_core(
                st["q"], st["k"], st["v"], st["raw_g"], st["b_in"], st["w_in"]
            )[0]

        def s_out_norm_proj():
            st["y"] = module._finish(st["o"], st["gate"], (B, T))

    with torch.no_grad():
        s_qkv_proj()
        s_short_conv()
        s_gate_proj()
        s_core()
        s_out_norm_proj()
        ref = module(x)
    err = (st["y"] - ref).abs().max().item()
    if not err < 1e-4:
        raise RuntimeError(f"staged GDN-2 decomposition diverged from forward (max err {err:.3e})")

    def _lin(c_in, c_out):
        return linear_model(g, c_in, c_out)

    if is_opt:
        qkv_flops, qkv_bytes = _lin(g.hidden, 3 * kd + 2 * vd + 2 * hv)
        gate_flops = _lin(hv, kd)[0] + _lin(hv, vd)[0]
        gate_bytes = _lin(hv, kd)[1] + _lin(hv, vd)[1]
    else:
        qkv_flops = sum(_lin(g.hidden, c)[0] for c in (kd, kd, vd))
        qkv_bytes = sum(_lin(g.hidden, c)[1] for c in (kd, kd, vd))
        gate_flops = (
            _lin(g.hidden, hv)[0] + _lin(hv, kd)[0]
            + _lin(g.hidden, kd)[0] + _lin(g.hidden, vd)[0]
            + _lin(g.hidden, hv)[0] + _lin(hv, vd)[0]
        )
        gate_bytes = (
            _lin(g.hidden, hv)[1] + _lin(hv, kd)[1]
            + _lin(g.hidden, kd)[1] + _lin(g.hidden, vd)[1]
            + _lin(g.hidden, hv)[1] + _lin(hv, vd)[1]
        )
    conv_flops = sum(depthwise_conv_model(g, c, 4)[0] for c in (kd, kd, vd))
    conv_bytes = sum(depthwise_conv_model(g, c, 4)[1] for c in (kd, kd, vd))
    core_flops, core_bytes = matrix_state_core_model(g, gates=3)
    out_flops = _lin(vd, g.hidden)[0] + norm_model(g, hv, per_head=True)[0]
    out_bytes = _lin(vd, g.hidden)[1] + norm_model(g, hv, per_head=True)[1]

    stages = [
        Stage("qkv_proj", qkv_flops, qkv_bytes, s_qkv_proj, "bench:gdn2:qkv_proj"),
        Stage("short_conv", conv_flops, conv_bytes, s_short_conv, "bench:gdn2:short_conv"),
        Stage("gate_proj", gate_flops, gate_bytes, s_gate_proj, "bench:gdn2:gate_proj"),
        Stage("core", core_flops, core_bytes, s_core, "bench:gdn2:core"),
        Stage("out_norm_proj", out_flops, out_bytes, s_out_norm_proj, "bench:gdn2:out_norm_proj"),
    ]
    return ModulePlan(case="gdn2", impl=impl, geometry_name=g.name, device=device, stages=stages)
