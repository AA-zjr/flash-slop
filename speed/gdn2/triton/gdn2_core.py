from __future__ import annotations

import functools
import os
import types

import torch
import torch.nn.functional as F

from ..native import GDN2Attention, gdn2_apply_beta_guard, gdn2_log_gate, gdn2_recurrent_reference
from .beta_guard import (
    fused_beta_guard,
    fused_w_sigmoid,
    triton_beta_guard_bwd,
    triton_beta_guard_fwd,
    triton_w_sigmoid_bwd,
    triton_w_sigmoid_fwd,
)
from .frontend_fusion import (
    lowrank_dgrad_dual,
    lowrank_dgrad_single,
    lowrank_up_dual,
    lowrank_up_single,
    lowrank_wgrad_dual,
    lowrank_wgrad_single,
)
from .chunk_gdn2 import (
    FLA_GDN2_IMPORT_ERROR,
    FLA_GDN2_RECURRENT_SUPPORTS_GATE_FUSION,
    FLA_GDN2_RECURRENT_SUPPORTS_QK_L2NORM_FUSION,
    FLA_GDN2_RECURRENT_SUPPORTS_SAFE_GATE,
    FLA_GDN2_SUPPORTS_GATE_FUSION,
    FLA_GDN2_SUPPORTS_QK_L2NORM_FUSION,
    FLA_GDN2_SUPPORTS_REPLAY_CACHE,
    GDN2_CHUNK_SIZE,
    USE_FLA_GDN2,
    checkpoint_replay_entry,
    fla_chunk_gdn2,
    fla_chunk_gdn2_bwd,
    fla_chunk_gdn2_fwd,
    fla_fused_recurrent_gdn2,
    fla_l2norm_bwd,
    fla_l2norm_fwd,
)

try:
    from .headwise_rmsnorm_gated import (
        headwise_rmsnorm_gated_bwd_direct,
        headwise_rmsnorm_gated_lowrank_bwd_direct,
    )
except Exception:
    headwise_rmsnorm_gated_bwd_direct = None
    headwise_rmsnorm_gated_lowrank_bwd_direct = None

try:
    from fla.utils import autocast_custom_bwd as _amp_custom_bwd
    from fla.utils import autocast_custom_fwd as _amp_custom_fwd
except Exception:
    if hasattr(torch.amp, "custom_fwd"):
        _amp_custom_fwd = functools.partial(torch.amp.custom_fwd, device_type="cuda")
        _amp_custom_bwd = functools.partial(torch.amp.custom_bwd, device_type="cuda")
    else:
        _amp_custom_fwd = torch.cuda.amp.custom_fwd
        _amp_custom_bwd = torch.cuda.amp.custom_bwd


from .gdn2_replay_bwd import chunk_gdn2_replay_backward
from .gdn2_replay_fwd import (
    _GDN2_CORE_STATS,
    _ensure_2d_mm_compatible,
    _ensure_contiguous,
    _ensure_inner_contiguous,
    chunk_gdn2_replay_forward,
    get_gdn2_core_stats,
)


def _l2norm(t: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    t_f = t.float()
    return (t_f * torch.rsqrt((t_f * t_f).sum(dim=-1, keepdim=True) + eps)).to(t.dtype)


class _ChunkGDN2ReplayFunc(torch.autograd.Function):
    @staticmethod
    @_amp_custom_fwd
    def forward(
        ctx, q, k, v, g, b, w, A_log, dt_bias,
        scale, initial_state, output_final_state,
        use_qk_l2norm, use_gate, safe_gate, lower_bound,
        disable_internal_recompute=False,
        use_bw_sigmoid_in_kernel=False,
        b_scale=1.0,
        out_gate=None,
        out_norm_weight=None,
        out_norm_eps=1e-5,
        internal_recompute_mode="auto",
        outer_ckpt_exclude_o=False,
        save_o_for_replay=False,
        lr_f_weight=None,
        lr_b_weight=None,
        lr_w_weight=None,
        lr_g_weight=None,
        lr_g_bias=None,
        lr_gate_recompute=False,
        lr_param_refs=None,
        o_proj_fp8_mod=None,
        beta_guard=False,
        beta_guard_margin=1.0,
        use_w_sigmoid_in_kernel=None,
        beta_guard_b_is_logits=False,
        conv_prefix=None,
        conv_weight=None,
        conv_bias=None,
        raw_conv_meta=None,
    ):
        return chunk_gdn2_replay_forward(
            ctx, q, k, v, g, b, w, A_log, dt_bias,
            scale, initial_state, output_final_state,
            use_qk_l2norm, use_gate, safe_gate, lower_bound,
            disable_internal_recompute=disable_internal_recompute,
            use_bw_sigmoid_in_kernel=use_bw_sigmoid_in_kernel,
            b_scale=b_scale,
            out_gate=out_gate,
            out_norm_weight=out_norm_weight,
            out_norm_eps=out_norm_eps,
            internal_recompute_mode=internal_recompute_mode,
            outer_ckpt_exclude_o=outer_ckpt_exclude_o,
            save_o_for_replay=save_o_for_replay,
            lr_f_weight=lr_f_weight,
            lr_b_weight=lr_b_weight,
            lr_w_weight=lr_w_weight,
            lr_g_weight=lr_g_weight,
            lr_g_bias=lr_g_bias,
            lr_gate_recompute=lr_gate_recompute,
            lr_param_refs=lr_param_refs,
            o_proj_fp8_mod=o_proj_fp8_mod,
            beta_guard=beta_guard,
            beta_guard_margin=beta_guard_margin,
            use_w_sigmoid_in_kernel=use_w_sigmoid_in_kernel,
            beta_guard_b_is_logits=beta_guard_b_is_logits,
            conv_prefix=conv_prefix,
            conv_weight=conv_weight,
            conv_bias=conv_bias,
            raw_conv_meta=raw_conv_meta,
        )

    @staticmethod
    @_amp_custom_bwd
    def backward(ctx, do, dht):
        return chunk_gdn2_replay_backward(ctx, do, dht)


def _eager_core(
    self, q, k, v, raw_g, b_in, w_in, initial_state, output_final_state,
    qk_l2normed=False, bw_activated=False,
):
    if bw_activated:
        g = gdn2_log_gate(raw_g, self.A_log, self.dt_bias, lower_bound=self.lower_bound)
        b, w = b_in, w_in
    else:
        g, b, w = self._activate_gates(raw_g, b_in, w_in, q.dtype)
    if bool(getattr(self, "beta_guard", False)):
        b = gdn2_apply_beta_guard(
            b,
            k,
            g,
            qk_l2normed=qk_l2normed,
            margin=float(getattr(self, "beta_guard_margin", 1.0)),
        )
    if self.num_v_heads > self.num_heads:
        groups = self.num_v_heads // self.num_heads
        q, k, g, b = (x.repeat_interleave(groups, dim=2) for x in (q, k, g, b))
    return gdn2_recurrent_reference(
        q=q, k=k, v=v, g=g, b=b, w=w,
        initial_state=initial_state, output_final_state=output_final_state,
        scale=self.head_k_dim ** -0.5, qk_l2normed=qk_l2normed,
    )


def _activate_bw(self, b_logits, w_logits, out_dtype):
    b = torch.sigmoid(b_logits.float()).to(dtype=out_dtype)
    w = torch.sigmoid(w_logits.float()).to(dtype=out_dtype)
    return (b * 2.0 if self.allow_neg_eigval else b), w


def _in_replay_scope() -> bool:
    try:
        from fla.ops.kda import replay_cache

        active = getattr(replay_cache, "_ACTIVE_REPLAY", None)
        return active is not None and active.get() is not None
    except Exception:
        return False


def chunk_gdn2_core(
    self, q, k, v, raw_g, b_in, w_in,
    initial_state=None, output_final_state=False,
    *, qk_l2normed: bool = False, bw_activated: bool = False,
    out_gate: torch.Tensor | None = None,
    outer_ckpt_exclude_o: bool = False,
    save_o_for_replay: bool = False,
    lowrank_gate_recompute: bool = False,
    fuse_o_proj_fp8: bool = False,
):
    raw_conv_bundle = q if isinstance(q, dict) else None
    q_meta = raw_conv_bundle["qkv_raw"] if raw_conv_bundle is not None else q
    inference_only = bool(getattr(self, "_gdn2_core_inference_only", False))
    use_replay_cand = (
        FLA_GDN2_SUPPORTS_REPLAY_CACHE
        and torch.is_grad_enabled()
        and os.environ.get("KDA_REPLAY_REUSE", "1") == "1"
    )
    short_infer_cand = q_meta.size(1) <= GDN2_CHUNK_SIZE and not torch.is_grad_enabled()
    groups = self.num_v_heads // self.num_heads
    want_fuse_gate = bool(getattr(self, "fuse_gate", True)) and groups == 1
    fuse_gate_cand = want_fuse_gate and FLA_GDN2_SUPPORTS_GATE_FUSION
    beta_guard = bool(getattr(self, "beta_guard", False))
    beta_guard_margin = float(getattr(self, "beta_guard_margin", 1.0))
    can_lr_replay = (
        lowrank_gate_recompute
        and USE_FLA_GDN2
        and not (inference_only and self.training)
        and q_meta.is_cuda
        and not short_infer_cand
        and use_replay_cand
        and fuse_gate_cand
        and not bw_activated
        and os.environ.get("GDN2_FUSED_BW_IN_KERNEL", "1") == "1"
        and os.environ.get("GDN2_BWD_FACTORED_WY", "1") == "1"
        and os.environ.get("GDN2_FUSED_BWD_INTRA_GATE", "1") == "1"
        and not _in_replay_scope()
        and out_gate is not None
        and headwise_rmsnorm_gated_bwd_direct is not None
        and hasattr(self, "o_norm")
        and self.head_v_dim <= 256
        and getattr(self, "f_up", None) is not None
        and getattr(self, "b_up", None) is not None
        and getattr(self, "w_up", None) is not None
        and getattr(self, "g_up", None) is not None
    )
    if lowrank_gate_recompute and not can_lr_replay:
        raw_g = self.f_up(raw_g).view(q_meta.shape[0], q_meta.shape[1], self.num_heads, self.head_k_dim)
        b_in = self.b_up(b_in).unflatten(-1, (self.num_heads, self.head_k_dim))
        w_in = self.w_up(w_in).unflatten(-1, (self.num_v_heads, self.head_v_dim))
        out_gate = self._eval_out_gate(out_gate, q_meta.shape) if out_gate is not None else None
        lowrank_gate_recompute = False

    if (inference_only and self.training) or not q_meta.is_cuda:
        assert raw_conv_bundle is None
        o, st = _eager_core(
            self, q, k, v, raw_g, b_in, w_in, initial_state, output_final_state,
            qk_l2normed=qk_l2normed, bw_activated=bw_activated,
        )
        if out_gate is not None:
            if out_gate.ndim == 3:
                out_gate = self._eval_out_gate(out_gate, q_meta.shape)
            o = self.o_norm(o, out_gate)
        return o, st
    if not USE_FLA_GDN2:
        raise RuntimeError(f"chunk_gdn2 requires fla-core GDN-2 kernels: {FLA_GDN2_IMPORT_ERROR}")

    scale = self.head_k_dim ** -0.5
    groups = self.num_v_heads // self.num_heads
    want_fuse_gate = bool(getattr(self, "fuse_gate", True)) and groups == 1
    short_infer = q_meta.size(1) <= GDN2_CHUNK_SIZE and not torch.is_grad_enabled()

    if short_infer:
        if qk_l2normed:
            l2_in_kernel = False
        elif FLA_GDN2_RECURRENT_SUPPORTS_QK_L2NORM_FUSION:
            l2_in_kernel = True
        else:
            q, k = _l2norm(q), _l2norm(k)
            l2_in_kernel = False

        rec_fuse_gate = want_fuse_gate and FLA_GDN2_RECURRENT_SUPPORTS_GATE_FUSION
        if beta_guard:
            b = triton_beta_guard_fwd(
                b_in, k, raw_g,
                A_log=self.A_log, dt_bias=self.dt_bias,
                safe_gate=self.safe_gate, lower_bound=self.lower_bound,
                b_is_logits=(not bw_activated), g_is_raw=True,
                qk_l2normed=not l2_in_kernel, margin=beta_guard_margin,
            )
            w = w_in if bw_activated else triton_w_sigmoid_fwd(w_in)
        else:
            b, w = (b_in, w_in) if bw_activated else _activate_bw(self, b_in, w_in, q.dtype)
        g = raw_g if rec_fuse_gate else gdn2_log_gate(raw_g, self.A_log, self.dt_bias, lower_bound=self.lower_bound)
        if groups > 1:
            g = g.repeat_interleave(groups, dim=2)
            b = b.repeat_interleave(groups, dim=2)
        if initial_state is not None:
            initial_state = _ensure_contiguous(initial_state.float())

        kwargs = {
            "q": q, "k": k, "v": v, "g": g, "b": b, "w": w,
            "scale": scale,
            "initial_state": initial_state,
            "output_final_state": output_final_state,
        }
        if FLA_GDN2_RECURRENT_SUPPORTS_QK_L2NORM_FUSION:
            kwargs["use_qk_l2norm_in_kernel"] = l2_in_kernel
        if rec_fuse_gate:
            kwargs.update(
                use_gate_in_kernel=True,
                A_log=self.A_log,
                dt_bias=self.dt_bias,
                lower_bound=self.lower_bound,
            )
            if FLA_GDN2_RECURRENT_SUPPORTS_SAFE_GATE:
                kwargs["safe_gate"] = self.safe_gate
        _GDN2_CORE_STATS["recurrent_calls"] += 1
        o, st = fla_fused_recurrent_gdn2(**kwargs)
        if out_gate is not None:
            if out_gate.ndim == 3:
                out_gate = self._eval_out_gate(out_gate, q.shape)
            o = self.o_norm(o, out_gate)
        return o, st

    if qk_l2normed:
        l2_in_kernel = False
    elif FLA_GDN2_SUPPORTS_QK_L2NORM_FUSION:
        l2_in_kernel = True
    else:
        q, k = _l2norm(q), _l2norm(k)
        l2_in_kernel = False

    fuse_gate = want_fuse_gate and FLA_GDN2_SUPPORTS_GATE_FUSION
    use_replay_path = (
        FLA_GDN2_SUPPORTS_REPLAY_CACHE
        and torch.is_grad_enabled()
        and os.environ.get("KDA_REPLAY_REUSE", "1") == "1"
    )
    b_scale = 2.0 if self.allow_neg_eigval else 1.0
    use_w_in_kernel = (
        use_replay_path
        and os.environ.get("GDN2_FUSED_BW_IN_KERNEL", "1") == "1"
        and not bw_activated
        and groups == 1
        and fuse_gate
        and os.environ.get("GDN2_BWD_FACTORED_WY", "1") == "1"
        and os.environ.get("GDN2_FUSED_BWD_INTRA_GATE", "1") == "1"
    )
    use_bw_in_kernel = use_w_in_kernel and (not beta_guard)
    use_beta_guard_in_replay = (
        beta_guard
        and use_replay_path
        and groups == 1
        and fuse_gate
    )
    if use_bw_in_kernel or lowrank_gate_recompute or use_beta_guard_in_replay or (raw_conv_bundle is not None):
        b, w = b_in, w_in
        if use_bw_in_kernel:
            _GDN2_CORE_STATS["bw_in_kernel_hits"] += 1
        if use_beta_guard_in_replay and (not lowrank_gate_recompute) and (raw_conv_bundle is None) and (not bw_activated) and (not use_w_in_kernel):
            w = fused_w_sigmoid(w_in)
    elif beta_guard:
        b = fused_beta_guard(
            b_in, k, raw_g,
            A_log=self.A_log, dt_bias=self.dt_bias,
            safe_gate=self.safe_gate, lower_bound=self.lower_bound,
            b_is_logits=(not bw_activated), g_is_raw=True,
            qk_l2normed=not l2_in_kernel, margin=beta_guard_margin,
        )
        w = w_in if bw_activated else fused_w_sigmoid(w_in)
    else:
        b, w = (b_in, w_in) if bw_activated else _activate_bw(self, b_in, w_in, q_meta.dtype)
    g = raw_g if (fuse_gate or lowrank_gate_recompute or (raw_conv_bundle is not None)) else gdn2_log_gate(raw_g, self.A_log, self.dt_bias, lower_bound=self.lower_bound)
    if groups > 1:
        q, k, g, b = (t.repeat_interleave(groups, dim=2) for t in (q, k, g, b))

    disable_internal_recompute = bool(getattr(self, "disable_internal_recompute", False))
    internal_recompute_mode = str(getattr(self, "internal_recompute_mode", "") or "").strip().lower()
    if not internal_recompute_mode:
        internal_recompute_mode = "none" if disable_internal_recompute else "core"
    _GDN2_CORE_STATS["chunk_calls"] += 1
    if use_replay_path:
        fuse_o_norm = (
            out_gate is not None
            and headwise_rmsnorm_gated_bwd_direct is not None
            and hasattr(self, "o_norm")
            and self.head_v_dim <= 256
        )
        lr_out_gate_only = bool(
            fuse_o_norm
            and (not lowrank_gate_recompute)
            and out_gate is not None
            and out_gate.ndim == 3
            and getattr(self, "g_up", None) is not None
        )
        if fuse_o_norm:
            _GDN2_CORE_STATS["fwd_o_norm_fused_hits"] += 1
        _m3a_on = raw_conv_bundle is not None
        _m3a_meta = (
            (
                raw_conv_bundle["num_heads"],
                raw_conv_bundle["num_v_heads"],
                raw_conv_bundle["head_k_dim"],
                raw_conv_bundle["head_v_dim"],
                raw_conv_bundle["eps"],
                raw_conv_bundle["dx_fp8_box"],
            )
            if _m3a_on
            else None
        )
        _has_lr_up = lowrank_gate_recompute or _m3a_on
        _has_lr_g = lowrank_gate_recompute or lr_out_gate_only
        o_ret, st = _ChunkGDN2ReplayFunc.apply(
            raw_conv_bundle["qkv_raw"] if _m3a_on else q,
            None if _m3a_on else k,
            None if _m3a_on else v,
            g, b, w,
            self.A_log if fuse_gate else None,
            self.dt_bias if fuse_gate else None,
            scale, initial_state, output_final_state,
            l2_in_kernel, fuse_gate, self.safe_gate, self.lower_bound,
            disable_internal_recompute,
            use_bw_in_kernel,
            b_scale,
            out_gate if fuse_o_norm else None,
            self.o_norm.weight if fuse_o_norm else None,
            float(self.o_norm.eps) if fuse_o_norm else 1e-5,
            internal_recompute_mode,
            bool(outer_ckpt_exclude_o),
            bool(save_o_for_replay),
            self.f_up.weight if _has_lr_up else None,
            self.b_up.weight if _has_lr_up else None,
            self.w_up.weight if _has_lr_up else None,
            self.g_up.weight if _has_lr_g else None,
            self.g_up.bias if _has_lr_g else None,
            bool(lowrank_gate_recompute),
            (
                (
                    self.f_up.weight if _has_lr_up else None,
                    self.b_up.weight if _has_lr_up else None,
                    self.w_up.weight if _has_lr_up else None,
                    self.g_up.weight if _has_lr_g else None,
                    self.g_up.bias if _has_lr_g else None,
                )
                if (_has_lr_up or _has_lr_g)
                else None
            ),
            self.o_proj if (fuse_o_proj_fp8 and fuse_o_norm) else None,
            bool(use_beta_guard_in_replay or (beta_guard and (lowrank_gate_recompute or _m3a_on))),
            float(beta_guard_margin),
            bool(use_w_in_kernel),
            bool(not bw_activated),
            raw_conv_bundle["prefix"] if _m3a_on else None,
            raw_conv_bundle["conv_weight"] if _m3a_on else None,
            raw_conv_bundle["conv_bias"] if _m3a_on else None,
            _m3a_meta,
        )
        if out_gate is not None and not fuse_o_norm:
            if out_gate.ndim == 3:
                out_gate = self._eval_out_gate(out_gate, q_meta.shape)
            o_ret = self.o_norm(o_ret, out_gate)
        return o_ret, st

    if initial_state is not None:
        initial_state = _ensure_contiguous(initial_state.float())
    kwargs = {
        "q": q, "k": k, "v": v, "g": g, "b": b, "w": w,
        "scale": scale,
        "initial_state": initial_state,
        "output_final_state": output_final_state,
        "chunk_size": GDN2_CHUNK_SIZE,
        "disable_recompute": disable_internal_recompute,
    }
    if FLA_GDN2_SUPPORTS_QK_L2NORM_FUSION:
        kwargs["use_qk_l2norm_in_kernel"] = l2_in_kernel
    if fuse_gate:
        kwargs.update(
            use_gate_in_kernel=True,
            A_log=self.A_log,
            dt_bias=self.dt_bias,
            safe_gate=self.safe_gate,
            lower_bound=self.lower_bound,
        )
    elif self.safe_gate and FLA_GDN2_SUPPORTS_GATE_FUSION:
        kwargs["safe_gate"] = True
    o_ret, st = fla_chunk_gdn2(**kwargs)
    if out_gate is not None:
        if out_gate.ndim == 3:
            out_gate = self._eval_out_gate(out_gate, q.shape)
        o_ret = self.o_norm(o_ret, out_gate)
    return o_ret, st


def iter_gdn2_modules(root, require: bool = True) -> list:
    if isinstance(root, GDN2Attention):
        return [root]
    found = [m for _, m in root.named_modules() if isinstance(m, GDN2Attention)]
    if require and not found:
        raise RuntimeError("No GDN2Attention modules found")
    return found


def install_chunk_gdn2_core(
    root, *, chunk_size: int = GDN2_CHUNK_SIZE, fuse_gate: bool = True, inference_only: bool = True,
) -> int:
    if chunk_size != GDN2_CHUNK_SIZE:
        raise RuntimeError(f"fla-core chunk_gdn2 only supports chunk_size={GDN2_CHUNK_SIZE}")
    if not USE_FLA_GDN2:
        raise RuntimeError(f"install_chunk_gdn2_core requires fla-core chunk_gdn2: {FLA_GDN2_IMPORT_ERROR}")
    modules = iter_gdn2_modules(root)
    for attn in modules:
        attn._force_eager_core = False
        attn.fuse_gate = bool(fuse_gate)
        attn._gdn2_core_inference_only = bool(inference_only)
        attn._gdn2_core_supports_bw_fusion = not bool(inference_only)
        attn._gdn2_core_supports_o_norm_fusion = not bool(inference_only)
        attn._gdn2_core = types.MethodType(chunk_gdn2_core, attn)
    return len(modules)


def restore_reference_core(root) -> int:
    modules = iter_gdn2_modules(root)
    for attn in modules:
        attn.__dict__.pop("_gdn2_core", None)
        attn.__dict__.pop("_gdn2_core_inference_only", None)
        attn.__dict__.pop("_gdn2_core_supports_bw_fusion", None)
        attn.__dict__.pop("_gdn2_core_supports_o_norm_fusion", None)
        attn.__dict__.pop("fuse_gate", None)
        attn._force_eager_core = True
    return len(modules)
