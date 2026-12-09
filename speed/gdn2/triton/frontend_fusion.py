"""GDN-2 frontend fusion (imports native parameters & function pool, applies Triton/TE)."""

from __future__ import annotations

import os
import types

from typing import Any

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


_GDN2_FRONTEND_STATS: dict[str, Any] = {
    "split_linear_hits": 0,
    "split_linear_fallback_hits": 0,
    "te_split_in_proj_hits": 0,
    "te_fused_frontend_hits": 0,
    "te_fused_frontend_bwd_hits": 0,
    "te_fused_frontend_fallback_hits": 0,
    "fg_down_split_hits": 0,
    "g_up_2d_addmm_hits": 0,
    "last_fallback_reason": None,
}


def _inc_te_fused_frontend_bwd() -> None:
    _GDN2_FRONTEND_STATS["te_fused_frontend_bwd_hits"] += 1


def get_gdn2_frontend_stats(reset: bool = False) -> dict[str, Any]:
    stats = dict(_GDN2_FRONTEND_STATS)
    if reset:
        for k, v in _GDN2_FRONTEND_STATS.items():
            _GDN2_FRONTEND_STATS[k] = None if (k == "last_fallback_reason" or v is None or isinstance(v, str)) else 0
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
    *,
    return_lowrank_gates: bool = False,
):
    """Optimized fused GDN-2 frontend bound onto a native GDN2Attention instance."""
    B, T, _ = x.shape
    kd, vd, hv = self.key_dim, self.value_dim, self.head_v_dim
    br = int(getattr(self, "bw_rank", 0) or 0)
    if return_lowrank_gates and br <= 0:
        raise RuntimeError("return_lowrank_gates=True requires bw_rank > 0")
    split_decay = bool(getattr(self, "_split_decay_from_in_proj", False))
    split_bw = bool(getattr(self, "_split_bw_from_in_proj", False))
    split_te_outputs = bool(getattr(self, "_split_te_outputs", False))
    needs_norm_out = split_decay or split_bw or split_te_outputs

    if split_te_outputs:
        _GDN2_FRONTEND_STATS["te_split_in_proj_hits"] += 1
        fgbw_down_mod = getattr(self, "fgbw_down", None)
        fg_down_mod = getattr(self, "fg_down", None)
        f_down_mod = getattr(self, "f_down", None)
        b_down_mod = getattr(self, "b_down", None)
        w_down_mod = getattr(self, "w_down", None)
        g_down_mod = getattr(self, "g_down", None)
        fuses_in_norm = bool(getattr(self, "fuses_in_norm", False))
        use_fused_te = False
        if os.environ.get("GDN2_FP8_FUSED_SPLIT_FRONTEND", "1") == "1" and x.is_cuda:
            from speed.fp8.modules import (
                can_use_fused_gdn2_te_frontend,
                te_fused_gdn2_frontend_apply,
            )
            from speed.fp8.runtime import is_fp8_runtime_enabled

            if br > 0:
                eligible, reason = can_use_fused_gdn2_te_frontend(
                    self.in_proj,
                    None,
                    None,
                    fgbw_down=fgbw_down_mod,
                    bw_rank=br,
                )
            else:
                eligible, reason = can_use_fused_gdn2_te_frontend(
                    self.in_proj,
                    self.b_proj,
                    self.w_proj,
                    fg_down=fg_down_mod,
                    f_down=f_down_mod,
                    g_down=g_down_mod,
                )
            if eligible:
                use_fused_te = True
            else:
                _GDN2_FRONTEND_STATS["te_fused_frontend_fallback_hits"] += 1
                _GDN2_FRONTEND_STATS["last_fallback_reason"] = reason
                if (
                    os.environ.get("GDN2_REQUIRE_FP8_FUSED_FRONTEND", "0") == "1"
                    and is_fp8_runtime_enabled()
                ):
                    raise RuntimeError(
                        f"GDN2_REQUIRE_FP8_FUSED_FRONTEND=1 failed: {reason}"
                    )

        if br > 0:
            if use_fused_te:
                assert fgbw_down_mod is not None
                _GDN2_FRONTEND_STATS["te_fused_frontend_hits"] += 1
                _GDN2_FRONTEND_STATS["fg_down_split_hits"] += 1
                _GDN2_FRONTEND_STATS["split_linear_hits"] += 1
                qkv_raw, b0, w0, f0, g0 = te_fused_gdn2_frontend_apply(
                    x,
                    self.in_proj,
                    None,
                    None,
                    fgbw_down_weight=fgbw_down_mod.weight,
                    hv=hv,
                    bw_rank=br,
                    fuses_in_norm=fuses_in_norm,
                    on_bwd_cb=_inc_te_fused_frontend_bwd,
                )
            else:
                if fuses_in_norm:
                    qkv_raw, x_norm = self.in_proj(x)
                else:
                    qkv_raw = self.in_proj(x)
                    x_norm = x
                if fgbw_down_mod is not None:
                    _GDN2_FRONTEND_STATS["fg_down_split_hits"] += 1
                    f0, b0, w0, g0 = _FusedSplitLinearFunc.apply(
                        x_norm, fgbw_down_mod.weight, (hv, br, br, hv)
                    )
                else:
                    f0 = f_down_mod(x_norm)
                    b0 = b_down_mod(x_norm)
                    w0 = w_down_mod(x_norm)
                    g0 = g_down_mod(x_norm)
            if torch.is_grad_enabled() and not _in_checkpoint_replay_scope():
                if not f0.is_contiguous():
                    f0 = f0.contiguous()
                if not b0.is_contiguous():
                    b0 = b0.contiguous()
                if not w0.is_contiguous():
                    w0 = w0.contiguous()
                if not g0.is_contiguous():
                    g0 = g0.contiguous()
            if not return_lowrank_gates:
                b_flat = self.b_up(b0)
                w_flat = self.w_up(w0)
        else:
            if use_fused_te:
                _GDN2_FRONTEND_STATS["te_fused_frontend_hits"] += 1
                if fg_down_mod is not None:
                    _GDN2_FRONTEND_STATS["fg_down_split_hits"] += 1
                    _GDN2_FRONTEND_STATS["split_linear_hits"] += 1
                qkv_raw, b_flat, w_flat, f0, g0 = te_fused_gdn2_frontend_apply(
                    x,
                    self.in_proj,
                    self.b_proj,
                    self.w_proj,
                    fg_down_weight=fg_down_mod.weight if fg_down_mod is not None else None,
                    f_down_weight=f_down_mod.weight if f_down_mod is not None else None,
                    g_down_weight=g_down_mod.weight if g_down_mod is not None else None,
                    hv=hv,
                    fuses_in_norm=fuses_in_norm,
                    on_bwd_cb=_inc_te_fused_frontend_bwd,
                )
            else:
                if fuses_in_norm:
                    qkv_raw, x_norm = self.in_proj(x)
                else:
                    qkv_raw = self.in_proj(x)
                    x_norm = x
                b_flat = self.b_proj(x_norm)
                w_flat = self.w_proj(x_norm)
                if fg_down_mod is not None:
                    _GDN2_FRONTEND_STATS["fg_down_split_hits"] += 1
                    f0, g0 = _FusedSplitLinearFunc.apply(x_norm, fg_down_mod.weight, (hv, hv))
                else:
                    f0 = self.f_down(x_norm)
                    g0 = self.g_down(x_norm)
            if torch.is_grad_enabled() and not _in_checkpoint_replay_scope():
                if not f0.is_contiguous():
                    f0 = f0.contiguous()
                if not g0.is_contiguous():
                    g0 = g0.contiguous()
    else:
        split_sizes = [2 * kd + vd]
        if not split_decay:
            split_sizes.append(hv)
        if not split_bw:
            split_sizes.extend([br, br] if br > 0 else [kd, vd])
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
        if br > 0:
            if split_bw:
                assert self.bw_proj is not None
                b0, w0 = self.bw_proj(x_norm).split([br, br], dim=-1)
            else:
                b0 = parts[cursor]
                w0 = parts[cursor + 1]
                cursor += 2
            g0 = parts[cursor]
            if torch.is_grad_enabled() and not _in_checkpoint_replay_scope():
                f0, b0, w0, g0 = f0.contiguous(), b0.contiguous(), w0.contiguous(), g0.contiguous()
            if not return_lowrank_gates:
                b_flat = self.b_up(b0)
                w_flat = self.w_up(w0)
        else:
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

    raw_g = None if return_lowrank_gates else self.f_up(f0).view(B, T, self.num_heads, self.head_k_dim)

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

    if return_lowrank_gates:
        return q, k, v, f0, b0, w0, g0, new_cache, qk_l2normed, False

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
    split_te_outputs: bool = False,
    fuse_in_norm: bool = False,
    in_norm: nn.Module | None = None,
) -> GDN2Attention:
    if attn.fused:
        raise RuntimeError("GDN-2 frontend is already fused")

    kd, vd, hv = attn.key_dim, attn.value_dim, attn.head_v_dim
    br = int(getattr(attn, "bw_rank", 0) or 0)
    ref = attn.q_proj.weight
    factory = {"device": ref.device, "dtype": ref.dtype}

    in_sources: list[nn.Module] = [attn.q_proj, attn.k_proj, attn.v_proj]
    if not split_te_outputs:
        if not split_decay:
            in_sources.append(attn.f_proj[0])
        if not split_bw:
            if br > 0:
                in_sources.extend([attn.b_proj[0], attn.w_proj[0]])
            else:
                in_sources.extend([attn.b_proj, attn.w_proj])
        in_sources.append(attn.g_proj[0])

    in_out = sum(int(m.weight.shape[0]) for m in in_sources)
    needs_norm_out = bool(split_decay or split_bw or split_te_outputs)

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
    g_down = None
    fg_down = None
    fgbw_down = None
    b_down = None
    w_down = None
    b_up = None
    w_up = None
    bw_proj = None
    b_proj_mod = None
    w_proj_mod = None
    if br > 0:
        b0_src, b1_src = attn.b_proj[0], attn.b_proj[1]
        w0_src, w1_src = attn.w_proj[0], attn.w_proj[1]
        b_up = nn.Linear(br, kd, bias=False, **factory)
        w_up = nn.Linear(br, vd, bias=False, **factory)
        with torch.no_grad():
            b_up.weight.copy_(b1_src.weight)
            w_up.weight.copy_(w1_src.weight)
        b_up.weight.requires_grad_(b1_src.weight.requires_grad)
        w_up.weight.requires_grad_(w1_src.weight.requires_grad)
        b_up.train(b1_src.training)
        w_up.train(w1_src.training)

        if split_te_outputs:
            if split_decay and os.environ.get("GDN2_FP8_FUSE_FG_DOWN", "1") == "1":
                fgbw_down = nn.Linear(attn.hidden_size, 2 * hv + 2 * br, bias=False, **factory)
                with torch.no_grad():
                    fgbw_down.weight.copy_(
                        torch.cat(
                            [attn.f_proj[0].weight, b0_src.weight, w0_src.weight, attn.g_proj[0].weight],
                            dim=0,
                        )
                    )
                fgbw_down.weight.requires_grad_(
                    attn.f_proj[0].weight.requires_grad
                    or b0_src.weight.requires_grad
                    or w0_src.weight.requires_grad
                    or attn.g_proj[0].weight.requires_grad
                )
                fgbw_down.train(attn.f_proj[0].training)
            else:
                f_down = nn.Linear(attn.hidden_size, hv, bias=False, **factory)
                b_down = nn.Linear(attn.hidden_size, br, bias=False, **factory)
                w_down = nn.Linear(attn.hidden_size, br, bias=False, **factory)
                g_down = nn.Linear(attn.hidden_size, hv, bias=False, **factory)
                with torch.no_grad():
                    f_down.weight.copy_(attn.f_proj[0].weight)
                    b_down.weight.copy_(b0_src.weight)
                    w_down.weight.copy_(w0_src.weight)
                    g_down.weight.copy_(attn.g_proj[0].weight)
                f_down.weight.requires_grad_(attn.f_proj[0].weight.requires_grad)
                b_down.weight.requires_grad_(b0_src.weight.requires_grad)
                w_down.weight.requires_grad_(w0_src.weight.requires_grad)
                g_down.weight.requires_grad_(attn.g_proj[0].weight.requires_grad)
                f_down.train(attn.f_proj[0].training)
                b_down.train(b0_src.training)
                w_down.train(w0_src.training)
                g_down.train(attn.g_proj[0].training)
        else:
            if split_decay:
                f_down = nn.Linear(attn.hidden_size, hv, bias=False, **factory)
                with torch.no_grad():
                    f_down.weight.copy_(attn.f_proj[0].weight)
                f_down.weight.requires_grad_(attn.f_proj[0].weight.requires_grad)
                f_down.train(attn.f_proj[0].training)

            if split_bw:
                bw_proj = nn.Linear(attn.hidden_size, 2 * br, bias=False, **factory)
                with torch.no_grad():
                    bw_proj.weight.copy_(torch.cat([b0_src.weight, w0_src.weight], dim=0))
                bw_proj.weight.requires_grad_(
                    b0_src.weight.requires_grad or w0_src.weight.requires_grad
                )
                bw_proj.train(b0_src.training)
    elif split_te_outputs:
        b_proj_mod = nn.Linear(attn.hidden_size, kd, bias=False, **factory)
        w_proj_mod = nn.Linear(attn.hidden_size, vd, bias=False, **factory)
        with torch.no_grad():
            b_proj_mod.weight.copy_(attn.b_proj.weight)
            w_proj_mod.weight.copy_(attn.w_proj.weight)
        b_proj_mod.weight.requires_grad_(attn.b_proj.weight.requires_grad)
        w_proj_mod.weight.requires_grad_(attn.w_proj.weight.requires_grad)
        b_proj_mod.train(attn.b_proj.training)
        w_proj_mod.train(attn.w_proj.training)
        if split_decay and os.environ.get("GDN2_FP8_FUSE_FG_DOWN", "1") == "1":
            fg_down = nn.Linear(attn.hidden_size, 2 * hv, bias=False, **factory)
            with torch.no_grad():
                fg_down.weight.copy_(
                    torch.cat([attn.f_proj[0].weight, attn.g_proj[0].weight], dim=0)
                )
            fg_down.weight.requires_grad_(
                attn.f_proj[0].weight.requires_grad or attn.g_proj[0].weight.requires_grad
            )
            fg_down.train(attn.f_proj[0].training)
        else:
            f_down = nn.Linear(attn.hidden_size, hv, bias=False, **factory)
            g_down = nn.Linear(attn.hidden_size, hv, bias=False, **factory)
            with torch.no_grad():
                f_down.weight.copy_(attn.f_proj[0].weight)
                g_down.weight.copy_(attn.g_proj[0].weight)
            f_down.weight.requires_grad_(attn.f_proj[0].weight.requires_grad)
            g_down.weight.requires_grad_(attn.g_proj[0].weight.requires_grad)
            f_down.train(attn.f_proj[0].training)
            g_down.train(attn.g_proj[0].training)
    else:
        if split_decay:
            f_down = nn.Linear(attn.hidden_size, hv, bias=False, **factory)
            with torch.no_grad():
                f_down.weight.copy_(attn.f_proj[0].weight)
            f_down.weight.requires_grad_(attn.f_proj[0].weight.requires_grad)
            f_down.train(attn.f_proj[0].training)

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
    attn.g_down = g_down
    attn.fg_down = fg_down
    attn.fgbw_down = fgbw_down
    attn.b_down = b_down
    attn.w_down = w_down
    attn.b_up = b_up
    attn.w_up = w_up
    attn.bw_proj = bw_proj
    if split_te_outputs:
        attn.b_proj = b_proj_mod
        attn.w_proj = w_proj_mod
    attn.f_up = f_up
    attn.g_up = g_up
    if qkv_conv1d is not None:
        attn.qkv_conv1d = qkv_conv1d
    attn._split_decay_from_in_proj = bool(split_decay)
    attn._split_bw_from_in_proj = bool(split_bw)
    attn._split_te_outputs = bool(split_te_outputs)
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
    br = int(getattr(attn, "bw_rank", 0) or 0)
    split_decay = bool(getattr(attn, "_split_decay_from_in_proj", False))
    split_bw = bool(getattr(attn, "_split_bw_from_in_proj", False))

    if getattr(attn, "_split_te_outputs", False):
        q, k, v = torch.split(attn.in_proj.weight.detach(), [kd, kd, vd], dim=0)
        if br > 0:
            if getattr(attn, "fgbw_down", None) is not None:
                f0, b, wp, g0 = torch.split(attn.fgbw_down.weight.detach(), [hv, br, br, hv], dim=0)
            else:
                f0 = attn.f_down.weight.detach()
                b = attn.b_down.weight.detach()
                wp = attn.w_down.weight.detach()
                g0 = attn.g_down.weight.detach()
        else:
            b = attn.b_proj.weight.detach()
            wp = attn.w_proj.weight.detach()
            if getattr(attn, "fg_down", None) is not None:
                f0, g0 = torch.split(attn.fg_down.weight.detach(), [hv, hv], dim=0)
            else:
                f0 = attn.f_down.weight.detach()
                g0 = attn.g_down.weight.detach()
    else:
        split_sizes = [kd, kd, vd]
        if not split_decay:
            split_sizes.append(hv)
        if not split_bw:
            split_sizes.extend([br, br] if br > 0 else [kd, vd])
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
            b, wp = torch.split(attn.bw_proj.weight.detach(), [br, br] if br > 0 else [kd, vd], dim=0)
        else:
            b, wp = parts[cursor], parts[cursor + 1]
            cursor += 2
        g0 = parts[cursor]

    out = {
        f"{prefix}q_proj.weight": q.clone(),
        f"{prefix}k_proj.weight": k.clone(),
        f"{prefix}v_proj.weight": v.clone(),
        f"{prefix}f_proj.0.weight": f0.clone(),
        f"{prefix}g_proj.0.weight": g0.clone(),
        f"{prefix}f_proj.1.weight": attn.f_up.weight.detach().clone(),
        f"{prefix}g_proj.1.weight": attn.g_up.weight.detach().clone(),
        f"{prefix}g_proj.1.bias": attn.g_up.bias.detach().clone(),
    }
    if br > 0:
        assert attn.b_up is not None and attn.w_up is not None
        out[f"{prefix}b_proj.0.weight"] = b.clone()
        out[f"{prefix}b_proj.1.weight"] = attn.b_up.weight.detach().clone()
        out[f"{prefix}w_proj.0.weight"] = wp.clone()
        out[f"{prefix}w_proj.1.weight"] = attn.w_up.weight.detach().clone()
    else:
        out[f"{prefix}b_proj.weight"] = b.clone()
        out[f"{prefix}w_proj.weight"] = wp.clone()
    if attn.use_short_conv:
        cw = attn.qkv_conv1d.conv.weight.detach()
        cb = attn.qkv_conv1d.conv.bias.detach()
        for name, sw, sb in zip(_BRANCHES, torch.split(cw, [kd, kd, vd], dim=0), torch.split(cb, [kd, kd, vd], dim=0)):
            out[f"{prefix}{name}_conv1d.conv.weight"] = sw.clone()
            out[f"{prefix}{name}_conv1d.conv.bias"] = sb.clone()
    return out
