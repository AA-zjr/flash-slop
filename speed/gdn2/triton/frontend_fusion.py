"""GDN-2 frontend fusion (imports native parameters & function pool, applies Triton/TE)."""

from __future__ import annotations

import os
import types

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..native import (
    GDN2_BRANCHES,
    GDN2Attention,
    gdn2_conv_prefix,
    gdn2_conv_tail_cache,
)
from ..short_conv import CausalDepthwiseShortConv1d

try:
    from .fused_conv_norm import can_fuse_qkv_conv_silu_l2norm, fused_qkv_conv_silu_l2norm
except Exception:
    can_fuse_qkv_conv_silu_l2norm = None
    fused_qkv_conv_silu_l2norm = None

try:
    from .fused_gates import can_fuse_bw_sigmoid, fused_bw_sigmoid
except Exception:
    can_fuse_bw_sigmoid = None
    fused_bw_sigmoid = None

_BRANCHES = GDN2_BRANCHES
_UNFUSED_SUBMODULES = (
    "q_proj", "k_proj", "v_proj", "q_conv1d", "k_conv1d", "v_conv1d",
    "f_proj", "b_proj", "w_proj", "g_proj",
)


_GDN2_FRONTEND_STATS: dict[str, int] = {
    "split_linear_hits": 0,
    "split_linear_fallback_hits": 0,
    "g_up_2d_addmm_hits": 0,
}


def get_gdn2_frontend_stats(reset: bool = False) -> dict[str, int]:
    stats = dict(_GDN2_FRONTEND_STATS)
    if reset:
        for k in _GDN2_FRONTEND_STATS:
            _GDN2_FRONTEND_STATS[k] = 0
    return stats


class _FusedSplitLinearFunc(torch.autograd.Function):
    """Linear projection (no bias) fused with output split along the last dim.

    Forward runs a single concatenated GEMM (identical to ``F.linear(x, W).split(...)``),
    while backward computes ``dx`` via ``mm`` + in-place ``addmm_`` and writes each
    ``dW`` block directly into ``dW[start:end]`` via ``torch.mm(..., out=...)``.
    This eliminates ``SplitWithSizesBackward0``'s ``CatArrayBatchedCopy`` (~25 ms / 8L,
    ~204 MiB peak temp buffer per GDN-2 layer) without changing forward semantics or
    ``state_dict`` layout.
    """

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        split_sizes: tuple[int, ...],
    ):
        ctx.set_materialize_grads(False)
        orig_shape = x.shape
        in_features = orig_shape[-1]
        out_features = weight.shape[0]

        run_dtype = x.dtype
        if x.is_cuda and torch.is_autocast_enabled("cuda"):
            run_dtype = torch.get_autocast_dtype("cuda")
        x_2d = x.reshape(-1, in_features)
        if x_2d.dtype != run_dtype:
            x_2d = x_2d.to(run_dtype)
        w_run = weight if weight.dtype == run_dtype else weight.to(run_dtype)

        proj = torch.mm(x_2d, w_run.t()).view(*orig_shape[:-1], out_features)
        ctx.save_for_backward(x_2d, w_run)
        ctx.orig_shape = orig_shape
        ctx.x_dtype = x.dtype
        ctx.w_dtype = weight.dtype
        ctx.split_sizes = split_sizes
        _GDN2_FRONTEND_STATS["split_linear_hits"] += 1
        return proj.split(split_sizes, dim=-1)

    @staticmethod
    def backward(ctx, *grad_outputs):
        x_2d, w_run = ctx.saved_tensors
        split_sizes = ctx.split_sizes
        need_dx = ctx.needs_input_grad[0]
        need_dw = ctx.needs_input_grad[1]
        if not (need_dx or need_dw):
            return None, None, None

        run_dtype = w_run.dtype
        dx_2d = None
        dW = torch.empty_like(w_run) if need_dw else None

        offset = 0
        for size, dy in zip(split_sizes, grad_outputs):
            end = offset + size
            if dy is None:
                if dW is not None:
                    dW[offset:end].zero_()
                offset = end
                continue

            dy_2d = dy.reshape(-1, size)
            if dy_2d.dtype != run_dtype:
                dy_2d = dy_2d.to(run_dtype)

            if need_dx:
                w_slice = w_run[offset:end]
                if dx_2d is None:
                    dx_2d = torch.mm(dy_2d, w_slice)
                else:
                    dx_2d.addmm_(dy_2d, w_slice, beta=1.0, alpha=1.0)

            if dW is not None:
                torch.mm(dy_2d.t(), x_2d, out=dW[offset:end])

            offset = end

        if need_dx:
            if dx_2d is None:
                dx = torch.zeros(ctx.orig_shape, device=x_2d.device, dtype=ctx.x_dtype)
            else:
                dx = dx_2d.view(ctx.orig_shape)
                if dx.dtype != ctx.x_dtype:
                    dx = dx.to(ctx.x_dtype)
        else:
            dx = None

        if dW is not None and dW.dtype != ctx.w_dtype:
            dW = dW.to(ctx.w_dtype)
        return dx, dW, None


def _in_checkpoint_replay_scope() -> bool:
    try:
        from fla.ops.kda import replay_cache

        active = getattr(replay_cache, "_ACTIVE_REPLAY", None)
        return active is not None and active.get() is not None
    except Exception:
        return False


def fused_gdn2_project(
    self: GDN2Attention,
    x: torch.Tensor,
    conv_cache=None,
    output_final_state: bool = False,
):
    """Optimized fused GDN-2 frontend bound onto a native GDN2Attention instance."""
    B, T, _ = x.shape
    kd, vd, hv = self.key_dim, self.value_dim, self.head_v_dim
    split_decay = bool(getattr(self, "_split_decay_from_in_proj", False))
    split_bw = bool(getattr(self, "_split_bw_from_in_proj", False))
    needs_norm_out = split_decay or split_bw

    split_sizes = [2 * kd + vd]
    if not split_decay:
        split_sizes.append(hv)
    if not split_bw:
        split_sizes.extend([kd, vd])
    split_sizes.append(hv)

    if (
        not getattr(self, "fuses_in_norm", False)
        and type(self.in_proj) is nn.Linear
        and self.in_proj.bias is None
    ):
        x_norm = x
        parts = list(_FusedSplitLinearFunc.apply(x, self.in_proj.weight, tuple(split_sizes)))
    else:
        _GDN2_FRONTEND_STATS["split_linear_fallback_hits"] += 1
        if getattr(self, "fuses_in_norm", False) and needs_norm_out:
            proj, x_norm = self.in_proj(x)
        else:
            proj = self.in_proj(x)
            x_norm = x
        parts = list(proj.split(split_sizes, dim=-1))
    cursor = 0
    qkv_raw = parts[cursor]
    cursor += 1
    if split_decay:
        assert self.f_down is not None
        f0 = self.f_down(x_norm)
    else:
        f0 = parts[cursor]
        cursor += 1
    if split_bw:
        assert self.bw_proj is not None
        b_flat, w_flat = self.bw_proj(x_norm).split([kd, vd], dim=-1)
    else:
        b_flat = parts[cursor]
        w_flat = parts[cursor + 1]
        cursor += 2
    g0 = parts[cursor]
    if torch.is_grad_enabled() and not _in_checkpoint_replay_scope():
        f0, g0 = f0.contiguous(), g0.contiguous()

    raw_g = self.f_up(f0).view(B, T, self.num_heads, self.head_k_dim)

    new_cache = None
    qk_l2normed = False
    if not self.use_short_conv:
        q, k, v = F.silu(qkv_raw).split([kd, kd, vd], dim=-1)
        q = q.view(B, T, self.num_heads, self.head_k_dim)
        k = k.view(B, T, self.num_heads, self.head_k_dim)
        v = v.view(B, T, self.num_v_heads, self.head_v_dim)
    else:
        prefix = gdn2_conv_prefix(conv_cache, qkv_raw, kd, vd, self.short_conv_kernel_size)
        if conv_cache is not None and output_final_state:
            new_cache = gdn2_conv_tail_cache(qkv_raw, prefix, kd, vd, self.short_conv_kernel_size)
        if (
            fused_qkv_conv_silu_l2norm is not None
            and can_fuse_qkv_conv_silu_l2norm is not None
            and can_fuse_qkv_conv_silu_l2norm(
                qkv_raw, self.head_k_dim, self.head_v_dim, self.short_conv_kernel_size
            )
        ):
            weight, bias = self.qkv_conv1d.conv_weight_bias()
            q, k, v = fused_qkv_conv_silu_l2norm(
                qkv_raw,
                weight,
                bias,
                num_heads=self.num_heads,
                num_v_heads=self.num_v_heads,
                head_k_dim=self.head_k_dim,
                head_v_dim=self.head_v_dim,
                prefix=prefix,
            )
            qk_l2normed = True
        else:
            if conv_cache is None:
                qkv = self.qkv_conv1d(qkv_raw, activation="silu")
            else:
                cache_cat = None if prefix is None else prefix.transpose(1, 2)
                qkv, _ = self.qkv_conv1d.forward_with_state(qkv_raw, cache_cat, False, "silu")
            q, k, v = qkv.split([kd, kd, vd], dim=-1)
            q = q.view(B, T, self.num_heads, self.head_k_dim)
            k = k.view(B, T, self.num_heads, self.head_k_dim)
            v = v.view(B, T, self.num_v_heads, self.head_v_dim)

    bw_activated = False
    _defer_bw_to_kernel = (
        os.environ.get("GDN2_FUSED_BW_IN_KERNEL", "1") == "1"
        and b_flat.is_cuda
        and w_flat.is_cuda
        and b_flat.stride(-1) == 1
        and w_flat.stride(-1) == 1
        and self.num_v_heads == self.num_heads
        and getattr(self, "_gdn2_core_supports_bw_fusion", False)
    )
    if _defer_bw_to_kernel:
        # Wave 9B: Pass zero-copy strided slices of monolithic in_proj straight into
        # GDN-2 kernels for in-kernel sigmoid + backward chain-rule (saves 26.4 ms/step
        # and -80 MiB/layer saved VRAM by sharing proj storage with qkv_raw).
        b_in = b_flat.unflatten(-1, (self.num_heads, self.head_k_dim))
        w_in = w_flat.unflatten(-1, (self.num_v_heads, self.head_v_dim))
    elif (
        fused_bw_sigmoid is not None
        and can_fuse_bw_sigmoid is not None
        and can_fuse_bw_sigmoid(b_flat, w_flat)
    ):
        b_scale = 2.0 if self.allow_neg_eigval else 1.0
        b_act, w_act = fused_bw_sigmoid(b_flat, w_flat, b_scale=b_scale, out_dtype=q.dtype)
        b_in = b_act.view(B, T, self.num_heads, self.head_k_dim)
        w_in = w_act.view(B, T, self.num_v_heads, self.head_v_dim)
        bw_activated = True
    else:
        b_in = b_flat.unflatten(-1, (self.num_heads, self.head_k_dim))
        w_in = w_flat.unflatten(-1, (self.num_v_heads, self.head_v_dim))

    return q, k, v, raw_g, b_in, w_in, g0, new_cache, qk_l2normed, bw_activated


def fuse_gdn2_frontend(
    attn: GDN2Attention,
    *,
    split_decay: bool = False,
    split_bw: bool = False,
    fuse_in_norm: bool = False,
    in_norm: nn.Module | None = None,
) -> GDN2Attention:
    if attn.fused:
        raise RuntimeError("GDN-2 frontend is already fused")

    kd, vd, hv = attn.key_dim, attn.value_dim, attn.head_v_dim
    ref = attn.q_proj.weight
    factory = {"device": ref.device, "dtype": ref.dtype}

    in_sources: list[nn.Module] = [attn.q_proj, attn.k_proj, attn.v_proj]
    if not split_decay:
        in_sources.append(attn.f_proj[0])
    if not split_bw:
        in_sources.extend([attn.b_proj, attn.w_proj])
    in_sources.append(attn.g_proj[0])

    in_out = sum(int(m.weight.shape[0]) for m in in_sources)
    needs_norm_out = bool(split_decay or split_bw)

    fused_norm_linear = None
    if fuse_in_norm:
        from speed.fp8.modules import build_fused_norm_linear

        eps = float(getattr(in_norm, "eps", 1e-5)) if in_norm is not None else 1e-5
        fused_norm_linear = build_fused_norm_linear(
            attn.hidden_size,
            in_out,
            eps=eps,
            return_layernorm_output=needs_norm_out,
        )

    if fused_norm_linear is not None:
        in_proj: nn.Module = fused_norm_linear.to(**factory)
        with torch.no_grad():
            if in_norm is not None and hasattr(in_norm, "weight"):
                nw = in_proj._norm_weight_parameter()
                nw.copy_(in_norm.weight.to(device=nw.device, dtype=nw.dtype))
                nw.requires_grad_(in_norm.weight.requires_grad)
            else:
                in_proj._norm_weight_parameter().fill_(1.0)
            in_proj.weight.copy_(torch.cat([m.weight for m in in_sources], dim=0))
        attn.fuses_in_norm = True
    else:
        in_proj = nn.Linear(attn.hidden_size, in_out, bias=False, **factory)
        with torch.no_grad():
            in_proj.weight.copy_(torch.cat([m.weight for m in in_sources], dim=0))
        attn.fuses_in_norm = False

    in_proj.weight.requires_grad_(any(m.weight.requires_grad for m in in_sources))
    in_proj.train(attn.q_proj.training)

    f_down = None
    if split_decay:
        f_down = nn.Linear(attn.hidden_size, hv, bias=False, **factory)
        with torch.no_grad():
            f_down.weight.copy_(attn.f_proj[0].weight)
        f_down.weight.requires_grad_(attn.f_proj[0].weight.requires_grad)
        f_down.train(attn.f_proj[0].training)

    bw_proj = None
    if split_bw:
        bw_proj = nn.Linear(attn.hidden_size, kd + vd, bias=False, **factory)
        with torch.no_grad():
            bw_proj.weight.copy_(torch.cat([attn.b_proj.weight, attn.w_proj.weight], dim=0))
        bw_proj.weight.requires_grad_(
            attn.b_proj.weight.requires_grad or attn.w_proj.weight.requires_grad
        )
        bw_proj.train(attn.b_proj.training)

    f_up = nn.Linear(hv, kd, bias=False, **factory)
    g_up = nn.Linear(hv, vd, bias=True, **factory)
    with torch.no_grad():
        f_up.weight.copy_(attn.f_proj[1].weight)
        g_up.weight.copy_(attn.g_proj[1].weight)
        g_up.bias.copy_(attn.g_proj[1].bias)

    f_up.weight.requires_grad_(attn.f_proj[1].weight.requires_grad)
    g_up.weight.requires_grad_(attn.g_proj[1].weight.requires_grad)
    g_up.bias.requires_grad_(attn.g_proj[1].bias.requires_grad)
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
    attn.f_down = f_down
    attn.bw_proj = bw_proj
    attn.f_up = f_up
    attn.g_up = g_up
    if qkv_conv1d is not None:
        attn.qkv_conv1d = qkv_conv1d
    attn._split_decay_from_in_proj = bool(split_decay)
    attn._split_bw_from_in_proj = bool(split_bw)
    attn.fused = True
    attn._project_qkv_gates = types.MethodType(fused_gdn2_project, attn)
    return attn


def install_fused_gdn2_frontends(root, **kwargs) -> int:
    modules = [root] if isinstance(root, GDN2Attention) else [
        m for _, m in root.named_modules() if isinstance(m, GDN2Attention)
    ]
    fused = 0
    for attn in modules:
        if not attn.fused:
            fuse_gdn2_frontend(attn, **kwargs)
            fused += 1
    return fused


def export_unfused_frontend(attn: GDN2Attention, prefix: str = "") -> dict:
    if not attn.fused:
        return {}
    if getattr(attn, "fuses_in_norm", False):
        raise RuntimeError("Cannot export unfused frontend when fuses_in_norm=True (would drop layer_norm_weight)")
    kd, vd, hv = attn.key_dim, attn.value_dim, attn.head_v_dim
    split_decay = bool(getattr(attn, "_split_decay_from_in_proj", False))
    split_bw = bool(getattr(attn, "_split_bw_from_in_proj", False))

    split_sizes = [kd, kd, vd]
    if not split_decay:
        split_sizes.append(hv)
    if not split_bw:
        split_sizes.extend([kd, vd])
    split_sizes.append(hv)

    parts = list(torch.split(attn.in_proj.weight.detach(), split_sizes, dim=0))
    q, k, v = parts[0], parts[1], parts[2]
    cursor = 3
    if split_decay:
        assert attn.f_down is not None
        f0 = attn.f_down.weight.detach()
    else:
        f0 = parts[cursor]
        cursor += 1
    if split_bw:
        assert attn.bw_proj is not None
        b, wp = torch.split(attn.bw_proj.weight.detach(), [kd, vd], dim=0)
    else:
        b, wp = parts[cursor], parts[cursor + 1]
        cursor += 2
    g0 = parts[cursor]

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
