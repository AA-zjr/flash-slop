"""MLA module decomposition.

Stages mirror ``MLAAttention.forward`` at the granularity of its own private
methods: the latent a-projection (q latent + compressed KV + rope key + gate),
the KV up-projection, RoPE + packing, the SDPA core, and the gated output
projection. Requires the ``speed`` overlay to be importable.
"""

from __future__ import annotations

from types import SimpleNamespace

import torch

from ..harness import ModulePlan, Stage
from ..spec import Geometry, causal_sdpa_model, linear_model, norm_model


def availability() -> str | None:
    try:
        from ....mla import MLAAttention  # noqa: F401
    except Exception as exc:
        return repr(exc)
    return None


def build(geometry: Geometry, device: torch.device, dtype: torch.dtype, impl: str = "reference") -> ModulePlan:
    from ....mla import MLAAttention

    g = geometry
    assert impl in ("reference", "optimized"), impl
    nope, rope, vdim = g.head_dim, max(8, g.head_dim // 2), g.kv_head_dim
    kv_rank = 4 * g.head_dim
    q_rank = 8 * g.head_dim
    cfg = SimpleNamespace(
        n_embd=g.hidden, n_head=g.heads, bias=False,
        mla_q_rank=q_rank, mla_kv_rank=kv_rank,
        mla_qk_nope_head_dim=nope, mla_qk_rope_head_dim=rope,
        mla_v_head_dim=vdim, mla_use_nope=False,
        block_size=g.seq_len + 1,
        gated_attention_enabled=False,
    )
    module = MLAAttention(cfg, layer_idx=0).to(device=device, dtype=dtype).eval()
    if impl == "optimized":
        import types as _types

        from ....mla.triton import fused_gate_o_proj
        module._project_gated_output = _types.MethodType(fused_gate_o_proj, module)

    B, T = g.batch, g.seq_len
    q_dim = g.heads * (nope + rope)
    v_size = g.heads * vdim
    torch.manual_seed(0)
    x = torch.randn(B, T, g.hidden, device=device, dtype=dtype)
    st: dict = {}

    def s_a_proj():
        st["q"], st["c_kv"], st["k_rope"], st["gate"] = module._compute_q_kv_rope(x)

    def s_kv_b_expand():
        kv = module.kv_b_proj(st["c_kv"]).view(B, T, g.heads, nope + vdim)
        st["k_nope"], st["v"] = kv.split([nope, vdim], dim=-1)

    def s_pack_rope():
        st["q_packed"], st["k_packed"], _ = module._pack_qk(st["q"], st["k_nope"], st["k_rope"], 0, T)

    def s_attend():
        st["y"] = module._attend(st["q_packed"], st["k_packed"], st["v"])

    def s_out_norm_proj():
        st["out"] = module._project_gated_output(st["y"], st["gate"])

    if impl == "reference":
        with torch.no_grad():
            s_a_proj(); s_kv_b_expand(); s_pack_rope(); s_attend(); s_out_norm_proj()
            ref = module(x)
        err = (st["out"] - ref).abs().max().item()
        if not err < 1e-4:
            raise RuntimeError(f"staged MLA decomposition diverged from forward (max err {err:.3e})")

    def _lin(c_in, c_out):
        return linear_model(g, c_in, c_out)

    a_out = q_rank + kv_rank + rope  # gate disabled in this case
    a_flops = (
        _lin(g.hidden, a_out)[0] + _lin(q_rank, q_dim)[0]
        + norm_model(g, q_rank)[0] + norm_model(g, kv_rank)[0]
    )
    a_bytes = (
        _lin(g.hidden, a_out)[1] + _lin(q_rank, q_dim)[1]
        + norm_model(g, q_rank)[1] + norm_model(g, kv_rank)[1]
    )
    sdpa_flops, sdpa_bytes = causal_sdpa_model(g, nope + rope, vdim)
    pack_flops = 5 * B * T * g.heads * rope * 2
    pack_bytes = g.dtype_bytes * B * T * g.heads * (2 * (nope + rope) + rope)
    out_flops = _lin(v_size, g.hidden)[0] + norm_model(g, vdim, per_head=True)[0]
    out_bytes = _lin(v_size, g.hidden)[1] + norm_model(g, vdim, per_head=True)[1]

    stages = [
        Stage("a_proj", a_flops, a_bytes, s_a_proj, "bench:mla:a_proj"),
        Stage("kv_b_expand", *_lin(kv_rank, g.heads * (nope + vdim)), s_kv_b_expand, "bench:mla:kv_b_expand"),
        Stage("pack_rope", pack_flops, pack_bytes, s_pack_rope, "bench:mla:pack_rope"),
        Stage("sdpa", sdpa_flops, sdpa_bytes, s_attend, "bench:mla:sdpa"),
        Stage("out_norm_proj", out_flops, out_bytes, s_out_norm_proj, "bench:mla:out_norm_proj"),
    ]
    return ModulePlan(case="mla", impl=impl, geometry_name=g.name, device=device, stages=stages)
