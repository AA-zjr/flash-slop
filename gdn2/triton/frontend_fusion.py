from __future__ import annotations

import torch
import torch.nn as nn

from ..native import GDN2Attention
from ..short_conv import CausalDepthwiseShortConv1d

_BRANCHES = ("q", "k", "v")
_UNFUSED_SUBMODULES = (
    "q_proj", "k_proj", "v_proj", "q_conv1d", "k_conv1d", "v_conv1d",
    "f_proj", "b_proj", "w_proj", "g_proj",
)


def fuse_gdn2_frontend(attn: GDN2Attention) -> GDN2Attention:
    if attn.fused:
        raise RuntimeError("GDN-2 frontend is already fused")

    kd, vd, hv = attn.key_dim, attn.value_dim, attn.head_v_dim
    ref = attn.q_proj.weight
    factory = {"device": ref.device, "dtype": ref.dtype}
    in_sources = (
        attn.q_proj, attn.k_proj, attn.v_proj,
        attn.f_proj[0], attn.b_proj, attn.w_proj, attn.g_proj[0],
    )

    in_proj = nn.Linear(attn.hidden_size, 3 * kd + 2 * vd + 2 * hv, bias=False, **factory)
    f_up = nn.Linear(hv, kd, bias=False, **factory)
    g_up = nn.Linear(hv, vd, bias=True, **factory)
    with torch.no_grad():
        in_proj.weight.copy_(torch.cat([m.weight for m in in_sources], dim=0))
        f_up.weight.copy_(attn.f_proj[1].weight)
        g_up.weight.copy_(attn.g_proj[1].weight)
        g_up.bias.copy_(attn.g_proj[1].bias)

    in_proj.weight.requires_grad_(any(m.weight.requires_grad for m in in_sources))
    f_up.weight.requires_grad_(attn.f_proj[1].weight.requires_grad)
    g_up.weight.requires_grad_(attn.g_proj[1].weight.requires_grad)
    g_up.bias.requires_grad_(attn.g_proj[1].bias.requires_grad)
    in_proj.train(attn.q_proj.training)
    f_up.train(attn.f_proj[1].training)
    g_up.train(attn.g_proj[1].training)

    qkv_conv1d = None
    if attn.use_short_conv:
        sources = (attn.q_conv1d, attn.k_conv1d, attn.v_conv1d)
        qkv_conv1d = CausalDepthwiseShortConv1d(2 * kd + vd, attn.short_conv_kernel_size).to(**factory)
        with torch.no_grad():
            qkv_conv1d.conv.weight.copy_(torch.cat([c.conv.weight for c in sources], dim=0))
            qkv_conv1d.conv.bias.copy_(torch.cat([c.conv.bias for c in sources], dim=0))
        qkv_conv1d.conv.weight.requires_grad_(any(c.conv.weight.requires_grad for c in sources))
        qkv_conv1d.conv.bias.requires_grad_(any(c.conv.bias.requires_grad for c in sources))
        qkv_conv1d.train(sources[0].training)

    for name in _UNFUSED_SUBMODULES:
        if hasattr(attn, name):
            delattr(attn, name)

    attn.in_proj = in_proj
    attn.f_up = f_up
    attn.g_up = g_up
    if qkv_conv1d is not None:
        attn.qkv_conv1d = qkv_conv1d
    attn.fused = True
    return attn


def install_fused_gdn2_frontends(root) -> int:
    modules = [root] if isinstance(root, GDN2Attention) else [
        m for _, m in root.named_modules() if isinstance(m, GDN2Attention)
    ]
    fused = 0
    for attn in modules:
        if not attn.fused:
            fuse_gdn2_frontend(attn)
            fused += 1
    return fused


def export_unfused_frontend(attn: GDN2Attention, prefix: str = "") -> dict:
    if not attn.fused:
        return {}
    if getattr(attn, "fuses_in_norm", False):
        raise RuntimeError("Cannot export unfused frontend when fuses_in_norm=True (would drop layer_norm_weight)")
    kd, vd, hv = attn.key_dim, attn.value_dim, attn.head_v_dim
    q, k, v, f0, b, wp, g0 = torch.split(attn.in_proj.weight.detach(), [kd, kd, vd, hv, kd, vd, hv], dim=0)
    out = {
        f"{prefix}q_proj.weight": q.clone(),
        f"{prefix}k_proj.weight": k.clone(),
        f"{prefix}v_proj.weight": v.clone(),
        f"{prefix}f_proj.0.weight": f0.clone(),
        f"{prefix}b_proj.weight": b.clone(),
        f"{prefix}w_proj.weight": wp.clone(),
        f"{prefix}g_proj.0.weight": g0.clone(),
        f"{prefix}f_proj.1.weight": attn.f_up.weight.detach().clone(),
        f"{prefix}g_proj.1.weight": attn.g_up.weight.detach().clone(),
        f"{prefix}g_proj.1.bias": attn.g_up.bias.detach().clone(),
    }
    if attn.use_short_conv:
        cw = attn.qkv_conv1d.conv.weight.detach()
        cb = attn.qkv_conv1d.conv.bias.detach()
        for name, sw, sb in zip(_BRANCHES, torch.split(cw, [kd, kd, vd], dim=0), torch.split(cb, [kd, kd, vd], dim=0)):
            out[f"{prefix}{name}_conv1d.conv.weight"] = sw.clone()
            out[f"{prefix}{name}_conv1d.conv.bias"] = sb.clone()
    return out
