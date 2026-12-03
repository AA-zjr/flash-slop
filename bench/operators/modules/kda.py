"""KDA module decomposition.

Stages mirror ``KDAAttention.forward``: fused qkv projection, depthwise short
conv, the f/g/beta gate projections, the delta-rule core (``_kda_core`` —
picks up the installed chunk/triton binding), and the gated-norm + output
projection. Requires the ``speed`` overlay to be importable (it is not part of
this partial checkout; the rig has it).
"""

from __future__ import annotations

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
        from ....kda import KDAAttention  # noqa: F401
    except Exception as exc:
        return repr(exc)
    return None


def build(geometry: Geometry, device: torch.device, dtype: torch.dtype, impl: str = "reference") -> ModulePlan:
    from ....kda import KDAAttention

    g = geometry
    assert impl in ("reference", "optimized"), impl
    cfg = dict(n_embd=g.hidden, n_head=g.heads, kda_head_dim=g.head_dim,
               kda_short_conv_kernel_size=4)

    from types import SimpleNamespace

    module = KDAAttention(SimpleNamespace(**cfg), layer_idx=0).to(device=device, dtype=dtype).eval()
    if impl == "optimized":
        from ....kda.triton import USE_FLA_KDA, install_chunk_kda_core
        if not USE_FLA_KDA:
            raise RuntimeError(
                "optimized impl requires fla-core chunk_kda on this host "
                "(train.kda.triton.USE_FLA_KDA is False)"
            )
        install_chunk_kda_core(module, inference_only=False)

    B, T = g.batch, g.seq_len
    proj = g.heads * g.head_dim
    torch.manual_seed(0)
    x = torch.randn(B, T, g.hidden, device=device, dtype=dtype)
    st: dict = {}

    def s_qkv_proj():
        st["qkv"] = module.qkv_proj(x)

    def s_short_conv():
        qkv = module.qkv_conv1d(st["qkv"], activation="silu")
        q, k, v = torch.chunk(qkv, 3, dim=-1)
        st["q"], st["k"], st["v"] = (t.view(B, T, g.heads, g.head_dim) for t in (q, k, v))

    def s_gate_proj():
        f_latent, beta_logits, g_latent = module.fgb_proj(x).split(
            [g.head_dim, g.heads, g.head_dim], dim=-1
        )
        st["raw_g"] = module.f_b_proj(f_latent).view(B, T, g.heads, g.head_dim)
        st["beta_logits"] = beta_logits
        st["gate"] = module.g_b_proj(g_latent).view(B, T, g.heads, g.head_dim)

    def s_core():
        st["o"] = module._kda_core(st["q"], st["k"], st["v"], st["raw_g"], st["beta_logits"])[0]

    def s_out_norm_proj():
        y = module.o_norm(st["o"], st["gate"])
        st["y"] = module.o_proj(y.contiguous().view(B, T, proj))

    if impl == "reference":
        with torch.no_grad():
            s_qkv_proj(); s_short_conv(); s_gate_proj(); s_core(); s_out_norm_proj()
            ref = module(x)
        err = (st["y"] - ref).abs().max().item()
        if not err < 1e-4:
            raise RuntimeError(f"staged KDA decomposition diverged from forward (max err {err:.3e})")

    def _lin(c_in, c_out):
        return linear_model(g, c_in, c_out)

    gate_flops = (
        _lin(g.hidden, 2 * g.head_dim + g.heads)[0]                     # fgb_proj
        + _lin(g.head_dim, proj)[0] + _lin(g.head_dim, proj)[0]         # f_b / g_b
    )
    gate_bytes = (
        _lin(g.hidden, 2 * g.head_dim + g.heads)[1]
        + _lin(g.head_dim, proj)[1] + _lin(g.head_dim, proj)[1]
    )
    core_flops, core_bytes = matrix_state_core_model(g, gates=1)
    out_flops = _lin(proj, g.hidden)[0] + norm_model(g, g.head_dim, per_head=True)[0]
    out_bytes = _lin(proj, g.hidden)[1] + norm_model(g, g.head_dim, per_head=True)[1]

    stages = [
        Stage("qkv_proj", *_lin(g.hidden, 3 * proj), s_qkv_proj, "bench:kda:qkv_proj"),
        Stage("short_conv", *depthwise_conv_model(g, 3 * proj, 4), s_short_conv, "bench:kda:short_conv"),
        Stage("gate_proj", gate_flops, gate_bytes, s_gate_proj, "bench:kda:gate_proj"),
        Stage("core", core_flops, core_bytes, s_core, "bench:kda:core"),
        Stage("out_norm_proj", out_flops, out_bytes, s_out_norm_proj, "bench:kda:out_norm_proj"),
    ]
    return ModulePlan(case="kda", impl=impl, geometry_name=g.name, device=device, stages=stages)
