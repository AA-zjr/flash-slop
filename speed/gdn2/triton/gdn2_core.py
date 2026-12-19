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
    from .fused_gates import can_fuse_bw_sigmoid, fused_bw_sigmoid
except Exception:
    can_fuse_bw_sigmoid = None
    fused_bw_sigmoid = None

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


_GDN2_CORE_STATS: dict[str, int] = {
    "replay_hits": 0,
    "direct_retain_hits": 0,
    "h_only_recompute_calls": 0,
    "core_recompute_calls": 0,
    "internal_recompute_calls": 0,
    "chunk_calls": 0,
    "recurrent_calls": 0,
    "bw_in_kernel_hits": 0,
    "fwd_o_norm_fused_hits": 0,
    "replay_skip_o_hits": 0,
    "replay_skip_y_hits": 0,
    "orig_fwd_skip_o_rstd_hits": 0,
    "lowrank_gate_recompute_hits": 0,
}


def get_gdn2_core_stats(reset: bool = False) -> dict[str, int]:
    stats = dict(_GDN2_CORE_STATS)
    if reset:
        for k in _GDN2_CORE_STATS:
            _GDN2_CORE_STATS[k] = 0
    return stats


def _ensure_contiguous(t: torch.Tensor) -> torch.Tensor:
    return t if t.is_contiguous() else t.contiguous()


def _ensure_inner_contiguous(t: torch.Tensor) -> torch.Tensor:
    """Keep zero-copy strided views (e.g. monolithic in_proj slices) when inner [H, D] is contiguous."""
    if t.ndim == 4 and t.stride(-1) == 1 and (t.size(2) <= 1 or t.stride(2) == t.size(3)):
        return t
    return t if t.is_contiguous() else t.contiguous()


def _ensure_2d_mm_compatible(t: torch.Tensor) -> torch.Tensor:
    """Keep zero-copy strided 3D/2D views (e.g. fgbw_down slices) that reshape to 2D for cuBLAS."""
    if t.stride(-1) == 1:
        if t.ndim == 2:
            return t
        if t.ndim == 3 and (t.size(0) <= 1 or t.stride(0) == t.size(1) * t.stride(1)):
            return t
    return t if t.is_contiguous() else t.contiguous()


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
        lr_gate_recompute = bool(lr_gate_recompute)
        m3a_active = raw_conv_meta is not None
        outer_ckpt_exclude_o = bool(outer_ckpt_exclude_o)
        save_o_for_replay = bool(save_o_for_replay)
        use_w_in_kernel = (
            bool(use_bw_sigmoid_in_kernel)
            if use_w_sigmoid_in_kernel is None
            else bool(use_w_sigmoid_in_kernel)
        )
        beta_guard_b_is_logits = bool(beta_guard_b_is_logits)

        dead_store_env = os.environ.get("GDN2_O_NORM_DEAD_STORE_ELIM", "1").strip().lower()
        if dead_store_env not in ("0", "1"):
            raise RuntimeError(
                f"GDN2_O_NORM_DEAD_STORE_ELIM must be 0|1, got {dead_store_env!r}"
            )
        dead_store_on = dead_store_env == "1"

        save_o_env = os.environ.get("GDN2_OUTER_SAVE_O_FOR_REPLAY", "auto").strip().lower()
        if save_o_env not in ("auto", "0", "1"):
            raise RuntimeError(
                f"GDN2_OUTER_SAVE_O_FOR_REPLAY must be auto|0|1, got {save_o_env!r}"
            )

        if m3a_active:
            qkv_raw = _ensure_2d_mm_compatible(q)
            q_m3a = k_m3a = v_m3a = None
            g = _ensure_2d_mm_compatible(g)
            b = _ensure_2d_mm_compatible(b)
            w = _ensure_2d_mm_compatible(w)
        else:
            qkv_raw = None
            q, k, v = (_ensure_contiguous(t) for t in (q, k, v))
            if lr_gate_recompute:
                g = _ensure_2d_mm_compatible(g)
                b = _ensure_2d_mm_compatible(b)
                w = _ensure_2d_mm_compatible(w)
            else:
                g = _ensure_contiguous(g)
                b = _ensure_inner_contiguous(b) if (use_bw_sigmoid_in_kernel or (beta_guard and beta_guard_b_is_logits)) else _ensure_contiguous(b)
                w = _ensure_inner_contiguous(w) if use_w_in_kernel else _ensure_contiguous(w)
        fuse_o_norm = out_gate is not None and out_norm_weight is not None
        lr_out_gate_only = bool(
            fuse_o_norm and (not lr_gate_recompute) and out_gate.ndim == 3 and lr_g_weight is not None
        )
        if fuse_o_norm:
            out_gate = (
                _ensure_2d_mm_compatible(out_gate)
                if (lr_gate_recompute or lr_out_gate_only)
                else _ensure_contiguous(out_gate)
            )
            out_norm_weight = _ensure_contiguous(out_norm_weight)
        if lr_gate_recompute and not (
            fuse_o_norm
            and lr_f_weight is not None
            and lr_b_weight is not None
            and lr_w_weight is not None
            and lr_g_weight is not None
        ):
            raise RuntimeError(
                "lr_gate_recompute=True requires fuse_o_norm and all low-rank gate weights"
            )

        orig_init_dtype = None if initial_state is None else initial_state.dtype
        orig_init_id = None if initial_state is None else int(initial_state.data_ptr())
        if initial_state is not None:
            initial_state = (
                initial_state
                if (initial_state.dtype == torch.float32 and initial_state.is_contiguous())
                else _ensure_contiguous(initial_state.float())
            )
        q_rstd = k_rstd = None
        if use_qk_l2norm and not m3a_active:
            q, q_rstd = fla_l2norm_fwd(q)
            k, k_rstd = fla_l2norm_fwd(k)

        needs_grad = any(ctx.needs_input_grad)
        entry, retain = checkpoint_replay_entry(needs_grad)
        if lr_gate_recompute and entry is not None:
            raise RuntimeError("lr_gate_recompute is only supported on uncheckpointed layers")
        mode_norm = str(internal_recompute_mode or "auto").strip().lower()
        if mode_norm == "auto":
            mode_norm = "none" if bool(disable_internal_recompute) else "core"
        if mode_norm not in ("none", "h_only", "core"):
            raise RuntimeError(f"internal_recompute_mode must be none|h_only|core, got {mode_norm!r}")
        retain_direct = (mode_norm == "none") and entry is None and needs_grad
        retain_h_only = (mode_norm == "h_only") and entry is None and needs_grad
        need_fwd_intermediates = bool(retain or retain_direct or retain_h_only)
        ctx.gdn2_replay_entry = None if retain else entry
        is_orig_ckpt = (entry is not None) and (not retain)
        is_replay_ckpt = bool(retain)
        store_akk_fwd = not is_orig_ckpt
        fwd_save_h = False if retain_h_only else None
        fwd_save_v_new: bool | None = False if retain_h_only else None

        def _can_skip_v_new_for_fused_wy(g_t, b_t, w_t) -> bool:
            try:
                from speed.gdn2.cuda_kernels import can_skip_v_new_for_cuda_wy_intra

                if can_skip_v_new_for_cuda_wy_intra(
                    q=q,
                    k=k,
                    v=v,
                    b=b_t,
                    w_gate=w_t,
                    g_org=g_t,
                    A_log=A_log,
                    dt_bias=dt_bias,
                    cu_seqlens=None,
                    BT=GDN2_CHUNK_SIZE,
                    K=q.shape[-1],
                    V=v.shape[-1],
                    state_v_first=False,
                    safe_gate=bool(safe_gate),
                    use_gate_in_kernel=bool(use_gate),
                    cp_context=None,
                ):
                    return True
            except Exception:
                pass
            try:
                from fla.ops.gdn2.wy_intra_gate_tilelang import can_skip_v_new_for_tilelang_wy_intra

                if can_skip_v_new_for_tilelang_wy_intra(
                    q=q,
                    k=k,
                    v=v,
                    b=b_t,
                    w_gate=w_t,
                    g_org=g_t,
                    A_log=A_log,
                    dt_bias=dt_bias,
                    cu_seqlens=None,
                    BT=GDN2_CHUNK_SIZE,
                    K=q.shape[-1],
                    V=v.shape[-1],
                    state_v_first=False,
                    safe_gate=bool(safe_gate),
                    use_gate_in_kernel=bool(use_gate),
                    cp_context=None,
                ):
                    return True
            except Exception:
                pass
            return False

        if fwd_save_v_new is None and need_fwd_intermediates and (not lr_gate_recompute) and (not m3a_active):
            if _can_skip_v_new_for_fused_wy(g, b, w):
                fwd_save_v_new = False

        _o_fp8_q = None
        _o_fp8_need_col = False
        _o_fp8_slot: list | None = None
        if (
            o_proj_fp8_mod is not None
            and fuse_o_norm
            and (not is_replay_ckpt)
            and q.is_cuda
        ):
            from speed.fp8.modules import resolve_fused_o_proj_fp8_quantizer

            _sample_v_fp8 = v
            if _sample_v_fp8 is None and m3a_active:
                _b_m3a, _t_m3a = int(q.shape[0]), int(q.shape[1])
                _hv_m3a, _v_m3a = int(raw_conv_meta[1]), int(raw_conv_meta[3])
                _sample_v_fp8 = (
                    q[..., :1]
                    .view(_b_m3a, _t_m3a, 1, 1)
                    .expand(_b_m3a, _t_m3a, _hv_m3a, _v_m3a)
                )
            if _sample_v_fp8 is not None:
                _o_fp8_q, _o_fp8_need_col = resolve_fused_o_proj_fp8_quantizer(
                    o_proj_fp8_mod,
                    _sample_v_fp8,
                    is_outer_ckpt_orig_fwd=bool(is_orig_ckpt and not outer_ckpt_exclude_o),
                    is_grad_enabled=needs_grad,
                )
            if _o_fp8_q is not None:
                _o_fp8_slot = []

        _save_bg_h_only = os.environ.get("GDN2_SAVE_B_GUARDED_H_ONLY", "1").strip().lower() == "1"
        _bg_slot: list | None = (
            []
            if (beta_guard and (is_replay_ckpt or retain_direct or (retain_h_only and _save_bg_h_only)))
            else None
        )
        _orig_cp_reuse = False
        if is_orig_ckpt and needs_grad and os.environ.get("GDN2_INTRACARD_CP", "0").strip() == "1":
            from speed.gdn2.cuda_intracard_cp import parse_intracard_cp_env

            _cp_env = parse_intracard_cp_env()
            _orig_cp_reuse = bool(_cp_env.enabled and _cp_env.cache_enabled and _cp_env.reuse_replay)
        _cp_cache_slot: list | None = [] if (needs_grad and ((not is_orig_ckpt) or _orig_cp_reuse)) else None
        _replay_cp_cache = entry.take_saved_cp_cache() if (is_replay_ckpt and entry is not None) else None

        if m3a_active:
            from speed.gdn2.cuda_kernels import (
                record_gdn2_cuda_hit,
                run_cuda_conv_lowrank_intra_wy_fwd,
            )

            H_m3a, HV_m3a, K_m3a, V_m3a, eps_m3a, _dx_fp8_box_m3a = raw_conv_meta
            cw_2d_m3a = (
                conv_weight.squeeze(1)
                if (conv_weight.ndim == 3 and int(conv_weight.shape[1]) == 1)
                else conv_weight
            )
            need_qkv_m3a = not is_orig_ckpt
            need_bg_m3a = bool(
                beta_guard
                and (is_replay_ckpt or retain_direct or (retain_h_only and _save_bg_h_only))
            )
            (
                Aqk_m3a,
                Akk_m3a,
                w_wy_m3a,
                u_wy_m3a,
                qg_m3a,
                kg_m3a,
                g_last_m3a,
                q_m3a,
                k_m3a,
                v_m3a,
                bg_m3a,
            ) = run_cuda_conv_lowrank_intra_wy_fwd(
                qkv_raw=qkv_raw,
                conv_prefix=conv_prefix,
                conv_weight=cw_2d_m3a,
                conv_bias=conv_bias,
                f0=g,
                fw=lr_f_weight,
                b0=b,
                bw=lr_b_weight,
                w0=w,
                ww=lr_w_weight,
                A_log=A_log,
                dt_bias=dt_bias,
                num_heads=H_m3a,
                num_v_heads=HV_m3a,
                head_k_dim=K_m3a,
                head_v_dim=V_m3a,
                eps=float(eps_m3a),
                scale=float(scale),
                use_lower_bound=bool(safe_gate),
                lower_bound=float(-5.0 if lower_bound is None else lower_bound),
                b_scale=float(b_scale),
                use_bw_sigmoid=(False if beta_guard else bool(use_bw_sigmoid_in_kernel)),
                use_w_sigmoid=bool(use_w_in_kernel),
                beta_guard=bool(beta_guard),
                beta_guard_margin=float(beta_guard_margin),
                beta_guard_b_is_logits=bool(beta_guard_b_is_logits),
                save_qkv=need_qkv_m3a,
                store_akk=bool(store_akk_fwd and not is_orig_ckpt),
                save_b_guarded=need_bg_m3a,
            )
            record_gdn2_cuda_hit(
                "conv_lowrank_intra_wy_orig" if is_orig_ckpt else "conv_lowrank_intra_wy_retain"
            )
            if fwd_save_v_new is None and need_fwd_intermediates and q_m3a is not None:
                _ok_skip_vn = False
                try:
                    from speed.gdn2.cuda_kernels import can_skip_v_new_for_cuda_wy_intra

                    _ok_skip_vn = bool(
                        can_skip_v_new_for_cuda_wy_intra(
                            q=q_m3a,
                            k=k_m3a,
                            v=v_m3a,
                            b=q_m3a,
                            w_gate=v_m3a,
                            g_org=q_m3a,
                            A_log=A_log,
                            dt_bias=dt_bias,
                            cu_seqlens=None,
                            BT=GDN2_CHUNK_SIZE,
                            K=K_m3a,
                            V=V_m3a,
                            state_v_first=False,
                            safe_gate=bool(safe_gate),
                            use_gate_in_kernel=bool(use_gate),
                            cp_context=None,
                        )
                    )
                except Exception:
                    _ok_skip_vn = False
                if not _ok_skip_vn:
                    try:
                        from fla.ops.gdn2.wy_intra_gate_tilelang import can_skip_v_new_for_tilelang_wy_intra

                        _ok_skip_vn = bool(
                            can_skip_v_new_for_tilelang_wy_intra(
                                q=q_m3a,
                                k=k_m3a,
                                v=v_m3a,
                                b=q_m3a,
                                w_gate=v_m3a,
                                g_org=q_m3a,
                                A_log=A_log,
                                dt_bias=dt_bias,
                                cu_seqlens=None,
                                BT=GDN2_CHUNK_SIZE,
                                K=K_m3a,
                                V=V_m3a,
                                state_v_first=False,
                                safe_gate=bool(safe_gate),
                                use_gate_in_kernel=bool(use_gate),
                                cp_context=None,
                            )
                        )
                    except Exception:
                        _ok_skip_vn = False
                if _ok_skip_vn:
                    fwd_save_v_new = False

            _run_dt = qkv_raw.dtype
            if lr_out_gate_only or lr_gate_recompute:
                _og_in = (out_gate if out_gate.dtype == _run_dt else out_gate.to(_run_dt)).reshape(
                    -1, out_gate.shape[-1]
                )
                _og_w = lr_g_weight if lr_g_weight.dtype == _run_dt else lr_g_weight.to(_run_dt)
                _og_b = (
                    None
                    if lr_g_bias is None
                    else (lr_g_bias if lr_g_bias.dtype == _run_dt else lr_g_bias.to(_run_dt))
                )
            else:
                _og_in = out_gate
                _og_w = None
                _og_b = None
            _pre_intra = (Aqk_m3a, Akk_m3a, w_wy_m3a, u_wy_m3a, qg_m3a, kg_m3a, g_last_m3a)
            save_o_active = (
                False
                if save_o_env == "0"
                else (
                    outer_ckpt_exclude_o
                    if save_o_env == "1"
                    else (save_o_for_replay and outer_ckpt_exclude_o)
                )
            )
            if is_orig_ckpt:
                orig_store_o_rstd = bool(save_o_active or (not dead_store_on))
                o_pre, y_norm, rstd_norm, final_state, g_cumsum, Aqk, Akk, w_wy, u_wy, qg, kg, v_new, h, init_s = fla_chunk_gdn2_fwd(
                    q=qg_m3a, k=kg_m3a, v=u_wy_m3a, g=g_last_m3a, b=None, w_gate=w_wy_m3a,
                    scale=scale, initial_state=initial_state, output_final_state=output_final_state,
                    chunk_size=GDN2_CHUNK_SIZE, safe_gate=safe_gate, lower_bound=lower_bound,
                    use_gate_in_kernel=False, A_log=A_log, dt_bias=dt_bias,
                    disable_recompute=False,
                    out_gate=_og_in, out_gate_weight=_og_w, out_gate_bias=_og_b,
                    out_norm_weight=out_norm_weight, out_norm_eps=float(out_norm_eps),
                    return_norm_out=True, skip_o=False,
                    store_o_rstd=orig_store_o_rstd, store_y=True, store_akk=False,
                    out_fp8_quantizer=_o_fp8_q, out_fp8_need_colwise=_o_fp8_need_col,
                    out_fp8_slot=_o_fp8_slot, save_h=False, save_v_new=False,
                    cp_cache_slot=_cp_cache_slot,
                    cp_cache_keep_fwd_h_init=(True if _orig_cp_reuse else None),
                    initial_state_id=orig_init_id,
                    precomputed_intra=_pre_intra,
                )
                ret_out = y_norm
                if _orig_cp_reuse and _cp_cache_slot:
                    entry.saved_cp_cache = _cp_cache_slot[0]
                    _cp_cache_slot = None
                if save_o_active:
                    entry.saved_o = (o_pre, rstd_norm)
                    o_pre = None
                    rstd_norm = None
                elif dead_store_on:
                    _GDN2_CORE_STATS["orig_fwd_skip_o_rstd_hits"] += 1
            elif is_replay_ckpt:
                has_saved_o = (entry.saved_o is not None) and outer_ckpt_exclude_o
                _m3a_skip_o = bool(has_saved_o)
                _m3a_store_y = True if has_saved_o else (not outer_ckpt_exclude_o if dead_store_on else True)
                o_pre, y_norm, rstd_norm, final_state, g_cumsum, Aqk, Akk, w_wy, u_wy, qg, kg, v_new, h, init_s = fla_chunk_gdn2_fwd(
                    q=qg_m3a, k=kg_m3a, v=u_wy_m3a, g=g_last_m3a, b=None, w_gate=w_wy_m3a,
                    scale=scale, initial_state=initial_state, output_final_state=output_final_state,
                    chunk_size=GDN2_CHUNK_SIZE, safe_gate=safe_gate, lower_bound=lower_bound,
                    use_gate_in_kernel=False, A_log=A_log, dt_bias=dt_bias,
                    disable_recompute=need_fwd_intermediates,
                    out_gate=_og_in, out_gate_weight=_og_w, out_gate_bias=_og_b,
                    out_norm_weight=out_norm_weight, out_norm_eps=float(out_norm_eps),
                    return_norm_out=True, skip_o=_m3a_skip_o,
                    store_o_rstd=True, store_y=_m3a_store_y, store_akk=store_akk_fwd,
                    save_h=fwd_save_h, save_v_new=fwd_save_v_new,
                    cp_cache_slot=_cp_cache_slot, cp_cache=_replay_cp_cache,
                    initial_state_id=orig_init_id,
                    precomputed_intra=_pre_intra,
                )
                if _m3a_skip_o:
                    _GDN2_CORE_STATS["replay_skip_o_hits"] += 1
                    ret_out = qkv_raw.new_empty((1,), dtype=_run_dt).expand(int(qkv_raw.shape[0]), int(qkv_raw.shape[1]), HV_m3a, V_m3a)
                elif dead_store_on and not _m3a_store_y:
                    _GDN2_CORE_STATS["replay_skip_y_hits"] += 1
                    ret_out = qkv_raw.new_empty((1,), dtype=_run_dt).expand(int(qkv_raw.shape[0]), int(qkv_raw.shape[1]), HV_m3a, V_m3a)
                else:
                    ret_out = y_norm
                _bg_p = bg_m3a if bg_m3a is not None else (_bg_slot[0] if _bg_slot else None)
                _cp_c = _cp_cache_slot[0] if _cp_cache_slot else None
                entry.payload = (
                    g_cumsum, Akk, w_wy, u_wy, qg, kg, v_new, h,
                    None if has_saved_o else o_pre,
                    None if has_saved_o else rstd_norm,
                    _bg_p, _cp_c, q_m3a, k_m3a, v_m3a,
                )
                Akk = w_wy = u_wy = qg = kg = v_new = h = None
                q_m3a = k_m3a = v_m3a = None
                o_pre = None
                rstd_norm = None
            else:
                o_pre, y_norm, rstd_norm, final_state, g_cumsum, Aqk, Akk, w_wy, u_wy, qg, kg, v_new, h, init_s = fla_chunk_gdn2_fwd(
                    q=qg_m3a, k=kg_m3a, v=u_wy_m3a, g=g_last_m3a, b=None, w_gate=w_wy_m3a,
                    scale=scale, initial_state=initial_state, output_final_state=output_final_state,
                    chunk_size=GDN2_CHUNK_SIZE, safe_gate=safe_gate, lower_bound=lower_bound,
                    use_gate_in_kernel=False, A_log=A_log, dt_bias=dt_bias,
                    disable_recompute=need_fwd_intermediates,
                    out_gate=_og_in, out_gate_weight=_og_w, out_gate_bias=_og_b,
                    out_norm_weight=out_norm_weight, out_norm_eps=float(out_norm_eps),
                    return_norm_out=True, skip_o=False,
                    store_o_rstd=True, store_y=True, store_akk=store_akk_fwd,
                    out_fp8_quantizer=_o_fp8_q, out_fp8_need_colwise=_o_fp8_need_col,
                    out_fp8_slot=_o_fp8_slot, save_h=fwd_save_h, save_v_new=fwd_save_v_new,
                    cp_cache_slot=_cp_cache_slot,
                    precomputed_intra=_pre_intra,
                )
                if lr_gate_recompute:
                    _GDN2_CORE_STATS["lowrank_gate_recompute_hits"] += 1
                ret_out = y_norm
            q, k, v = q_m3a, k_m3a, v_m3a
            if bg_m3a is not None:
                _bg_slot = [bg_m3a]
            del Aqk_m3a, Akk_m3a, w_wy_m3a, u_wy_m3a, qg_m3a, kg_m3a, g_last_m3a, _pre_intra
        elif lr_gate_recompute:
            run_dtype = q.dtype
            B_s, T_s, H_s, K_s = q.shape
            HV_s, V_s = v.shape[2], v.shape[3]
            fw = lr_f_weight if lr_f_weight.dtype == run_dtype else lr_f_weight.to(run_dtype)
            bw_mat = lr_b_weight if lr_b_weight.dtype == run_dtype else lr_b_weight.to(run_dtype)
            ww = lr_w_weight if lr_w_weight.dtype == run_dtype else lr_w_weight.to(run_dtype)
            gw = lr_g_weight if lr_g_weight.dtype == run_dtype else lr_g_weight.to(run_dtype)
            gb = None if lr_g_bias is None else (lr_g_bias if lr_g_bias.dtype == run_dtype else lr_g_bias.to(run_dtype))
            f0_2d = (g if g.dtype == run_dtype else g.to(run_dtype)).reshape(-1, g.shape[-1])
            b0_2d = (b if b.dtype == run_dtype else b.to(run_dtype)).reshape(-1, b.shape[-1])
            w0_2d = (w if w.dtype == run_dtype else w.to(run_dtype)).reshape(-1, w.shape[-1])
            g0_2d = (out_gate if out_gate.dtype == run_dtype else out_gate.to(run_dtype)).reshape(-1, out_gate.shape[-1])
            g_fwd_2d, b_fwd_2d = lowrank_up_dual(f0_2d, fw, b0_2d, bw_mat)
            g_fwd = g_fwd_2d.view(B_s, T_s, H_s, K_s)
            b_fwd = b_fwd_2d.view(B_s, T_s, H_s, K_s)
            w_fwd_2d = lowrank_up_single(w0_2d, ww)
            w_fwd = w_fwd_2d.view(B_s, T_s, HV_s, V_s)
            del g_fwd_2d, b_fwd_2d, w_fwd_2d
            # Phase 1 Bug 1 fix: evaluate skip-v_new after low-rank gate expansion
            # so lr_gate_recompute=True layers avoid saving 80 MiB dead v_new.
            if fwd_save_v_new is None and need_fwd_intermediates:
                if _can_skip_v_new_for_fused_wy(g_fwd, b_fwd, w_fwd):
                    fwd_save_v_new = False
            o_pre, y_norm, rstd_norm, final_state, g_cumsum, Aqk, Akk, w_wy, u_wy, qg, kg, v_new, h, init_s = fla_chunk_gdn2_fwd(
                q=q, k=k, v=v, g=g_fwd, b=b_fwd, w_gate=w_fwd,
                scale=scale, initial_state=initial_state, output_final_state=output_final_state,
                chunk_size=GDN2_CHUNK_SIZE, safe_gate=safe_gate, lower_bound=lower_bound,
                use_gate_in_kernel=use_gate, A_log=A_log, dt_bias=dt_bias,
                disable_recompute=need_fwd_intermediates,
                use_bw_sigmoid_in_kernel=(False if beta_guard else use_bw_sigmoid_in_kernel),
                use_w_sigmoid_in_kernel=use_w_in_kernel,
                b_scale=float(b_scale),
                out_gate=g0_2d,
                out_gate_weight=gw,
                out_gate_bias=gb,
                out_norm_weight=out_norm_weight,
                out_norm_eps=float(out_norm_eps),
                return_norm_out=True,
                skip_o=False,
                store_o_rstd=True,
                store_y=True,
                out_fp8_quantizer=_o_fp8_q,
                out_fp8_need_colwise=_o_fp8_need_col,
                out_fp8_slot=_o_fp8_slot,
                save_h=fwd_save_h,
                save_v_new=fwd_save_v_new,
                beta_guard=bool(beta_guard),
                beta_guard_margin=float(beta_guard_margin),
                beta_guard_b_is_logits=True,
                b_guarded_slot=_bg_slot,
                cp_cache_slot=_cp_cache_slot,
            )
            del g_fwd, b_fwd, w_fwd, f0_2d, b0_2d, w0_2d, g0_2d, fw, bw_mat, ww, gw, gb
            _GDN2_CORE_STATS["lowrank_gate_recompute_hits"] += 1
            ret_out = y_norm
        elif fuse_o_norm:
            if lr_out_gate_only:
                _run_dt = q.dtype
                _og_in = (out_gate if out_gate.dtype == _run_dt else out_gate.to(_run_dt)).reshape(-1, out_gate.shape[-1])
                _og_w = lr_g_weight if lr_g_weight.dtype == _run_dt else lr_g_weight.to(_run_dt)
                _og_b = None if lr_g_bias is None else (lr_g_bias if lr_g_bias.dtype == _run_dt else lr_g_bias.to(_run_dt))
            else:
                _og_in = out_gate
                _og_w = None
                _og_b = None
            save_o_active = (
                False
                if save_o_env == "0"
                else (outer_ckpt_exclude_o if save_o_env == "1" else (save_o_for_replay and outer_ckpt_exclude_o))
            )
            if is_orig_ckpt:
                orig_store_o_rstd = bool(save_o_active or (not dead_store_on))
                o_pre, y_norm, rstd_norm, final_state, g_cumsum, Aqk, Akk, w_wy, u_wy, qg, kg, v_new, h, init_s = fla_chunk_gdn2_fwd(
                    q=q, k=k, v=v, g=g, b=b, w_gate=w,
                    scale=scale, initial_state=initial_state, output_final_state=output_final_state,
                    chunk_size=GDN2_CHUNK_SIZE, safe_gate=safe_gate, lower_bound=lower_bound,
                    use_gate_in_kernel=use_gate, A_log=A_log, dt_bias=dt_bias,
                    disable_recompute=need_fwd_intermediates,
                    use_bw_sigmoid_in_kernel=use_bw_sigmoid_in_kernel,
                    use_w_sigmoid_in_kernel=use_w_in_kernel,
                    b_scale=float(b_scale),
                    out_gate=_og_in,
                    out_gate_weight=_og_w,
                    out_gate_bias=_og_b,
                    out_norm_weight=out_norm_weight,
                    out_norm_eps=float(out_norm_eps),
                    return_norm_out=True,
                    skip_o=False,
                    store_o_rstd=orig_store_o_rstd,
                    store_y=True,
                    store_akk=store_akk_fwd,
                    out_fp8_quantizer=_o_fp8_q,
                    out_fp8_need_colwise=_o_fp8_need_col,
                    out_fp8_slot=_o_fp8_slot,
                    save_h=fwd_save_h,
                    save_v_new=fwd_save_v_new,
                    beta_guard=bool(beta_guard),
                    beta_guard_margin=float(beta_guard_margin),
                    beta_guard_b_is_logits=beta_guard_b_is_logits,
                    cp_cache_slot=_cp_cache_slot,
                    cp_cache_keep_fwd_h_init=(True if _orig_cp_reuse else None),
                    initial_state_id=orig_init_id,
                )
                ret_out = y_norm
                if _orig_cp_reuse and _cp_cache_slot:
                    entry.saved_cp_cache = _cp_cache_slot[0]
                    _cp_cache_slot = None
                if save_o_active:
                    entry.saved_o = (o_pre, rstd_norm)
                    o_pre = None
                    rstd_norm = None
                elif dead_store_on:
                    _GDN2_CORE_STATS["orig_fwd_skip_o_rstd_hits"] += 1
            elif is_replay_ckpt:
                has_saved_o = (entry.saved_o is not None) and outer_ckpt_exclude_o
                if has_saved_o:
                    o_pre, y_norm, rstd_norm, final_state, g_cumsum, Aqk, Akk, w_wy, u_wy, qg, kg, v_new, h, init_s = fla_chunk_gdn2_fwd(
                        q=q, k=k, v=v, g=g, b=b, w_gate=w,
                        scale=scale, initial_state=initial_state, output_final_state=output_final_state,
                        chunk_size=GDN2_CHUNK_SIZE, safe_gate=safe_gate, lower_bound=lower_bound,
                        use_gate_in_kernel=use_gate, A_log=A_log, dt_bias=dt_bias,
                        disable_recompute=need_fwd_intermediates,
                        use_bw_sigmoid_in_kernel=use_bw_sigmoid_in_kernel,
                        use_w_sigmoid_in_kernel=use_w_in_kernel,
                        b_scale=float(b_scale),
                        out_gate=_og_in,
                        out_gate_weight=_og_w,
                        out_gate_bias=_og_b,
                        out_norm_weight=out_norm_weight,
                        out_norm_eps=float(out_norm_eps),
                        return_norm_out=True,
                        skip_o=True,
                        store_o_rstd=True,
                        store_y=True,
                        save_v_new=fwd_save_v_new,
                        beta_guard=bool(beta_guard),
                        beta_guard_margin=float(beta_guard_margin),
                        beta_guard_b_is_logits=beta_guard_b_is_logits,
                        b_guarded_slot=_bg_slot,
                        cp_cache_slot=_cp_cache_slot,
                        cp_cache=_replay_cp_cache,
                        initial_state_id=orig_init_id,
                    )
                    _GDN2_CORE_STATS["replay_skip_o_hits"] += 1
                    ret_out = v.new_empty((1,), dtype=q.dtype).expand(v.shape)
                    _bg_p = _bg_slot[0] if _bg_slot else None
                    _cp_c = _cp_cache_slot[0] if _cp_cache_slot else None
                    entry.payload = (g_cumsum, Akk, w_wy, u_wy, qg, kg, v_new, h, None, None, _bg_p, _cp_c)
                    Akk = w_wy = u_wy = qg = kg = v_new = h = None
                    if use_gate:
                        g_cumsum = None
                    o_pre = None
                    rstd_norm = None
                elif dead_store_on:
                    replay_store_y = not outer_ckpt_exclude_o
                    o_pre, y_norm, rstd_norm, final_state, g_cumsum, Aqk, Akk, w_wy, u_wy, qg, kg, v_new, h, init_s = fla_chunk_gdn2_fwd(
                        q=q, k=k, v=v, g=g, b=b, w_gate=w,
                        scale=scale, initial_state=initial_state, output_final_state=output_final_state,
                        chunk_size=GDN2_CHUNK_SIZE, safe_gate=safe_gate, lower_bound=lower_bound,
                        use_gate_in_kernel=use_gate, A_log=A_log, dt_bias=dt_bias,
                        disable_recompute=need_fwd_intermediates,
                        use_bw_sigmoid_in_kernel=use_bw_sigmoid_in_kernel,
                        use_w_sigmoid_in_kernel=use_w_in_kernel,
                        b_scale=float(b_scale),
                        out_gate=_og_in,
                        out_gate_weight=_og_w,
                        out_gate_bias=_og_b,
                        out_norm_weight=out_norm_weight,
                        out_norm_eps=float(out_norm_eps),
                        return_norm_out=True,
                        skip_o=False,
                        store_o_rstd=True,
                        store_y=replay_store_y,
                        save_v_new=fwd_save_v_new,
                        beta_guard=bool(beta_guard),
                        beta_guard_margin=float(beta_guard_margin),
                        beta_guard_b_is_logits=beta_guard_b_is_logits,
                        b_guarded_slot=_bg_slot,
                        cp_cache_slot=_cp_cache_slot,
                        cp_cache=_replay_cp_cache,
                        initial_state_id=orig_init_id,
                    )
                    if not replay_store_y:
                        _GDN2_CORE_STATS["replay_skip_y_hits"] += 1
                        ret_out = v.new_empty((1,), dtype=q.dtype).expand(v.shape)
                    else:
                        ret_out = y_norm
                    _bg_p = _bg_slot[0] if _bg_slot else None
                    _cp_c = _cp_cache_slot[0] if _cp_cache_slot else None
                    entry.payload = (g_cumsum, Akk, w_wy, u_wy, qg, kg, v_new, h, o_pre, rstd_norm, _bg_p, _cp_c)
                    Akk = w_wy = u_wy = qg = kg = v_new = h = None
                    if use_gate:
                        g_cumsum = None
                    o_pre = None
                    rstd_norm = None
                else:
                    o_pre, y_norm, rstd_norm, final_state, g_cumsum, Aqk, Akk, w_wy, u_wy, qg, kg, v_new, h, init_s = fla_chunk_gdn2_fwd(
                        q=q, k=k, v=v, g=g, b=b, w_gate=w,
                        scale=scale, initial_state=initial_state, output_final_state=output_final_state,
                        chunk_size=GDN2_CHUNK_SIZE, safe_gate=safe_gate, lower_bound=lower_bound,
                        use_gate_in_kernel=use_gate, A_log=A_log, dt_bias=dt_bias,
                        disable_recompute=need_fwd_intermediates,
                        use_bw_sigmoid_in_kernel=use_bw_sigmoid_in_kernel,
                        use_w_sigmoid_in_kernel=use_w_in_kernel,
                        b_scale=float(b_scale),
                        out_gate=_og_in,
                        out_gate_weight=_og_w,
                        out_gate_bias=_og_b,
                        out_norm_weight=out_norm_weight,
                        out_norm_eps=float(out_norm_eps),
                        return_norm_out=True,
                        save_v_new=fwd_save_v_new,
                        beta_guard=bool(beta_guard),
                        beta_guard_margin=float(beta_guard_margin),
                        beta_guard_b_is_logits=beta_guard_b_is_logits,
                        b_guarded_slot=_bg_slot,
                        cp_cache_slot=_cp_cache_slot,
                        cp_cache=_replay_cp_cache,
                        initial_state_id=orig_init_id,
                    )
                    ret_out = y_norm
                    _bg_p = _bg_slot[0] if _bg_slot else None
                    _cp_c = _cp_cache_slot[0] if _cp_cache_slot else None
                    entry.payload = (g_cumsum, Akk, w_wy, u_wy, qg, kg, v_new, h, None, None, _bg_p, _cp_c)
                    Akk = w_wy = u_wy = qg = kg = v_new = h = None
                    if use_gate:
                        g_cumsum = None
            else:
                o_pre, y_norm, rstd_norm, final_state, g_cumsum, Aqk, Akk, w_wy, u_wy, qg, kg, v_new, h, init_s = fla_chunk_gdn2_fwd(
                    q=q, k=k, v=v, g=g, b=b, w_gate=w,
                    scale=scale, initial_state=initial_state, output_final_state=output_final_state,
                    chunk_size=GDN2_CHUNK_SIZE, safe_gate=safe_gate, lower_bound=lower_bound,
                    use_gate_in_kernel=use_gate, A_log=A_log, dt_bias=dt_bias,
                    disable_recompute=need_fwd_intermediates,
                    use_bw_sigmoid_in_kernel=use_bw_sigmoid_in_kernel,
                    use_w_sigmoid_in_kernel=use_w_in_kernel,
                    b_scale=float(b_scale),
                    out_gate=_og_in,
                    out_gate_weight=_og_w,
                    out_gate_bias=_og_b,
                    out_norm_weight=out_norm_weight,
                    out_norm_eps=float(out_norm_eps),
                    return_norm_out=True,
                    out_fp8_quantizer=_o_fp8_q,
                    out_fp8_need_colwise=_o_fp8_need_col,
                    out_fp8_slot=_o_fp8_slot,
                    save_h=fwd_save_h,
                    save_v_new=fwd_save_v_new,
                    beta_guard=bool(beta_guard),
                    beta_guard_margin=float(beta_guard_margin),
                    beta_guard_b_is_logits=beta_guard_b_is_logits,
                    b_guarded_slot=_bg_slot,
                    cp_cache_slot=_cp_cache_slot,
                )
                ret_out = y_norm
        else:
            o_pre, final_state, g_cumsum, Aqk, Akk, w_wy, u_wy, qg, kg, v_new, h, init_s = fla_chunk_gdn2_fwd(
                q=q, k=k, v=v, g=g, b=b, w_gate=w,
                scale=scale, initial_state=initial_state, output_final_state=output_final_state,
                chunk_size=GDN2_CHUNK_SIZE, safe_gate=safe_gate, lower_bound=lower_bound,
                use_gate_in_kernel=use_gate, A_log=A_log, dt_bias=dt_bias,
                disable_recompute=need_fwd_intermediates,
                use_bw_sigmoid_in_kernel=use_bw_sigmoid_in_kernel,
                use_w_sigmoid_in_kernel=use_w_in_kernel,
                b_scale=float(b_scale),
                store_akk=store_akk_fwd,
                save_h=fwd_save_h,
                save_v_new=fwd_save_v_new,
                beta_guard=bool(beta_guard),
                beta_guard_margin=float(beta_guard_margin),
                beta_guard_b_is_logits=beta_guard_b_is_logits,
                b_guarded_slot=_bg_slot,
                cp_cache_slot=_cp_cache_slot,
                cp_cache=_replay_cp_cache,
                cp_cache_keep_fwd_h_init=(True if _orig_cp_reuse else None),
                initial_state_id=(orig_init_id if (is_orig_ckpt or is_replay_ckpt) else None),
            )
            if is_orig_ckpt and _orig_cp_reuse and _cp_cache_slot:
                entry.saved_cp_cache = _cp_cache_slot[0]
                _cp_cache_slot = None
            rstd_norm = None
            ret_out = o_pre
            o_pre = None

        if retain and not fuse_o_norm:
            _bg_p = _bg_slot[0] if _bg_slot else None
            _cp_c = _cp_cache_slot[0] if _cp_cache_slot else None
            entry.payload = (g_cumsum, Akk, w_wy, u_wy, qg, kg, v_new, h, None, None, _bg_p, _cp_c)
            Akk = w_wy = u_wy = qg = kg = v_new = h = None
            if use_gate:
                g_cumsum = None
        elif is_orig_ckpt:
            # Match replay _CheckpointFrame slot counts even on non-Wave17 paths (e.g. K=128).
            Akk = None
        elif retain_h_only:
            # Fine-grained Tier 1a: keep (g_cumsum, w_wy, u_wy, qg, kg), drop only (h, v_new)
            # (-120 MiB/layer @ 8K, recomputes only chunk_gated_delta_rule_fwd_h ~1.16 ms).
            v_new = None
            h = None

        b_guarded_saved = _bg_slot[0] if (_bg_slot and (not retain)) else None
        ctx.save_for_backward(
            q, q_rstd, k, k_rstd, v, g_cumsum, g, b, w, A_log, dt_bias,
            Aqk, Akk, w_wy, u_wy, qg, kg, v_new, h, init_s,
            o_pre, out_gate, out_norm_weight, rstd_norm,
            lr_f_weight if (lr_gate_recompute or m3a_active) else None,
            lr_b_weight if (lr_gate_recompute or m3a_active) else None,
            lr_w_weight if (lr_gate_recompute or m3a_active) else None,
            lr_g_weight if (lr_gate_recompute or lr_out_gate_only) else None,
            lr_g_bias if (lr_gate_recompute or lr_out_gate_only) else None,
            b_guarded_saved,
            qkv_raw,
            conv_prefix,
            conv_weight,
            conv_bias,
        )
        ctx.meta = (
            scale, use_qk_l2norm, use_gate, safe_gate, lower_bound,
            orig_init_dtype, retain_direct, retain_h_only, bool(use_bw_sigmoid_in_kernel),
            float(b_scale), fuse_o_norm, lr_gate_recompute,
            bool(beta_guard), float(beta_guard_margin),
            bool(use_w_in_kernel), bool(beta_guard_b_is_logits),
            lr_out_gate_only, m3a_active, raw_conv_meta,
        )
        ctx.lr_param_refs = lr_param_refs
        ctx.gdn2_cp_cache = _cp_cache_slot[0] if (_cp_cache_slot and (not retain)) else None
        if _o_fp8_slot:
            o_proj_fp8_mod._pending_fused_fp8_inp = _o_fp8_slot[0]
        _ret_dtype = qkv_raw.dtype if m3a_active else q.dtype
        return (ret_out if ret_out.dtype == _ret_dtype else ret_out.to(_ret_dtype)), final_state

    @staticmethod
    @_amp_custom_bwd
    def backward(ctx, do, dht):
        entry = ctx.gdn2_replay_entry
        cp_cache = getattr(ctx, "gdn2_cp_cache", None)
        ctx.gdn2_cp_cache = None
        try:
            saved = ctx.saved_tensors
        except BaseException:
            cp_cache = None
            if entry is not None:
                entry.take()
                entry.take_saved_o()
                entry.take_saved_cp_cache()
            raise
        (
            q, q_rstd, k, k_rstd, v, g_cumsum, g_in, b, w, A_log, dt_bias,
            Aqk, Akk, w_wy, u_wy, qg, kg, v_new, h, init_s,
            o_pre, out_gate, out_norm_weight, rstd_norm,
            lr_f_weight, lr_b_weight, lr_w_weight, lr_g_weight, lr_g_bias,
            b_guarded_stashed,
            qkv_raw, conv_prefix, conv_weight, conv_bias,
        ) = saved
        (
            scale, use_qk_l2norm, use_gate, safe_gate, lower_bound,
            orig_init_dtype, retain_direct, retain_h_only, use_bw_sigmoid_in_kernel,
            b_scale, fuse_o_norm, lr_gate_recompute,
            beta_guard, beta_guard_margin,
            use_w_in_kernel, beta_guard_b_is_logits,
            lr_out_gate_only, m3a_active, raw_conv_meta,
        ) = ctx.meta

        payload = entry.take() if entry is not None else None
        saved_o = entry.take_saved_o() if entry is not None else None
        reuse = payload is not None
        if reuse:
            _GDN2_CORE_STATS["replay_hits"] += 1
            if len(payload) == 15:
                g_cumsum, Akk, w_wy, u_wy, qg, kg, v_new, h, o_pre_p, rstd_p, b_guarded_p, cp_cache_p, q_p, k_p, v_p = payload
                if q_p is not None:
                    q, k, v = q_p, k_p, v_p
            else:
                g_cumsum, Akk, w_wy, u_wy, qg, kg, v_new, h, o_pre_p, rstd_p, b_guarded_p, cp_cache_p = payload
            if b_guarded_p is not None:
                b_guarded_stashed = b_guarded_p
            if cp_cache_p is not None:
                cp_cache = cp_cache_p
            if saved_o is not None:
                o_pre, rstd_norm = saved_o
            elif o_pre_p is not None:
                o_pre, rstd_norm = o_pre_p, rstd_p
        elif retain_direct:
            _GDN2_CORE_STATS["direct_retain_hits"] += 1
        elif retain_h_only:
            _GDN2_CORE_STATS["h_only_recompute_calls"] += 1
            _GDN2_CORE_STATS["internal_recompute_calls"] += 1
            if os.environ.get("GDN2_REQUIRE_NO_INTERNAL_RECOMPUTE", "0") == "1":
                raise RuntimeError(
                    "GDN2_REQUIRE_NO_INTERNAL_RECOMPUTE=1 but _ChunkGDN2ReplayFunc.backward "
                    "ran h_only internal recompute"
                )
        else:
            _GDN2_CORE_STATS["core_recompute_calls"] += 1
            _GDN2_CORE_STATS["internal_recompute_calls"] += 1
            if os.environ.get("GDN2_REQUIRE_NO_INTERNAL_RECOMPUTE", "0") == "1":
                raise RuntimeError(
                    "GDN2_REQUIRE_NO_INTERNAL_RECOMPUTE=1 but _ChunkGDN2ReplayFunc.backward "
                    "fell back to internal recompute (neither checkpoint replay nor direct retain active)"
                )

        if do is None and dht is None:
            cp_cache = None
            return (None,) * 40

        dht = None if dht is None else _ensure_contiguous(dht)

        if lr_gate_recompute or m3a_active:
            from speed.gdn2.triton.headwise_rmsnorm_gated import (
                headwise_rmsnorm_gated_lowrank_bwd_5in1,
            )

            f_param, b_param, w_param, g_param, gb_param = (
                ctx.lr_param_refs
                if getattr(ctx, "lr_param_refs", None) is not None
                else (None, None, None, None, None)
            )
            run_dtype = q.dtype
            B_s, T_s, H_s, K_s = q.shape
            HV_s, V_s = v.shape[2], v.shape[3]
            M_s = B_s * T_s
            df_c = int(g_in.shape[-1])
            db_c = int(b.shape[-1])
            dw_c = int(w.shape[-1])
            dg_c = int(out_gate.shape[-1]) if (fuse_o_norm and out_gate is not None) else 0
            use_packed_dfgbw = bool(
                (lr_gate_recompute or lr_out_gate_only)
                and ctx.needs_input_grad[3]
                and ctx.needs_input_grad[4]
                and ctx.needs_input_grad[5]
                and ctx.needs_input_grad[18]
                and g_in.dtype == run_dtype
                and b.dtype == run_dtype
                and w.dtype == run_dtype
                and out_gate is not None
                and out_gate.dtype == run_dtype
            )
            dfgbw_buf = (
                torch.empty((M_s, df_c + db_c + dw_c + dg_c), device=q.device, dtype=run_dtype)
                if use_packed_dfgbw
                else None
            )

            if lr_gate_recompute or lr_out_gate_only:
                gw = lr_g_weight if lr_g_weight.dtype == run_dtype else lr_g_weight.to(run_dtype)
                gb = None if lr_g_bias is None else (lr_g_bias if lr_g_bias.dtype == run_dtype else lr_g_bias.to(run_dtype))
                g0_2d = (out_gate if out_gate.dtype == run_dtype else out_gate.to(run_dtype)).reshape(-1, dg_c)
                need_dg_b = lr_g_bias is not None and ctx.needs_input_grad[28]
                if do is None:
                    do_core = torch.zeros(v.shape, device=v.device, dtype=q.dtype)
                    if dfgbw_buf is not None:
                        dg_slot = dfgbw_buf[:, df_c + db_c + dw_c : df_c + db_c + dw_c + dg_c]
                        dg_slot.zero_()
                        d_out_gate_ret = dg_slot.view(B_s, T_s, dg_c)
                    else:
                        d_out_gate_ret = torch.zeros_like(out_gate) if ctx.needs_input_grad[18] else None
                    d_out_norm_w = torch.zeros_like(out_norm_weight) if ctx.needs_input_grad[19] else None
                    dg_w = torch.zeros_like(lr_g_weight) if ctx.needs_input_grad[27] else None
                    dg_b = torch.zeros_like(lr_g_bias) if need_dg_b else None
                else:
                    dg_slot = (
                        dfgbw_buf[:, df_c + db_c + dw_c : df_c + db_c + dw_c + dg_c]
                        if (dfgbw_buf is not None and ctx.needs_input_grad[18])
                        else None
                    )
                    do_core, dg0_raw_res, d_out_norm_w, dg_w, dg_b = headwise_rmsnorm_gated_lowrank_bwd_5in1(
                        do,
                        o_pre,
                        g0_2d,
                        gw,
                        gb,
                        out_norm_weight,
                        rstd_norm,
                        dg0_out=dg_slot,
                        out_gate_dtype=out_gate.dtype,
                        g_param=g_param,
                        gb_param=gb_param,
                        gw_dtype=lr_g_weight.dtype,
                        gb_dtype=lr_g_bias.dtype if lr_g_bias is not None else None,
                        need_dg0=bool(ctx.needs_input_grad[18]),
                        need_nw=bool(ctx.needs_input_grad[19]),
                        need_dgw=bool(ctx.needs_input_grad[27]),
                        need_dgb=bool(need_dg_b),
                    )
                    if dg0_raw_res is not None:
                        d_out_gate_ret = (
                            dg0_raw_res.view(B_s, T_s, dg_c)
                            if dfgbw_buf is not None
                            else dg0_raw_res.view_as(out_gate)
                        )
                    else:
                        d_out_gate_ret = None
                del g0_2d, gw, gb
            elif fuse_o_norm:
                dg_w = None
                dg_b = None
                if do is None:
                    do_core = torch.zeros(v.shape, device=v.device, dtype=q.dtype)
                    d_out_gate_ret = torch.zeros_like(out_gate) if ctx.needs_input_grad[18] else None
                    d_out_norm_w = torch.zeros_like(out_norm_weight) if ctx.needs_input_grad[19] else None
                else:
                    do_core, d_out_gate_ret, d_out_norm_w = headwise_rmsnorm_gated_bwd_direct(
                        do, o_pre, out_gate, out_norm_weight, rstd_norm,
                    )
            else:
                dg_w = None
                dg_b = None
                d_out_gate_ret = None
                d_out_norm_w = None
                do_core = torch.zeros(v.shape, device=v.device, dtype=q.dtype) if do is None else _ensure_contiguous(do)

            fw = lr_f_weight if lr_f_weight.dtype == run_dtype else lr_f_weight.to(run_dtype)
            bw_mat = lr_b_weight if lr_b_weight.dtype == run_dtype else lr_b_weight.to(run_dtype)
            ww = lr_w_weight if lr_w_weight.dtype == run_dtype else lr_w_weight.to(run_dtype)
            f0_2d = (g_in if g_in.dtype == run_dtype else g_in.to(run_dtype)).reshape(-1, df_c)
            b0_2d = (b if b.dtype == run_dtype else b.to(run_dtype)).reshape(-1, db_c)
            w0_2d = (w if w.dtype == run_dtype else w.to(run_dtype)).reshape(-1, dw_c)
            g_full_2d, b_full_2d = lowrank_up_dual(f0_2d, fw, b0_2d, bw_mat)
            g_full = g_full_2d.view(B_s, T_s, H_s, K_s)
            b_full = b_full_2d.view(B_s, T_s, H_s, K_s)
            w_full = lowrank_up_single(w0_2d, ww).view(B_s, T_s, HV_s, V_s)
            del g_full_2d, b_full_2d
            dq, dk, dv, db_full, dw_full, dg_full, dh0, dA, dbias = fla_chunk_gdn2_bwd(
                q=q, k=k, v=v, b=b_full, w_gate=w_full, Aqk=Aqk, Akk=Akk,
                scale=scale, initial_state=init_s, do=do_core, dht=dht,
                g=g_cumsum, g_org=g_full if use_gate else None,
                g_is_last_only=(True if (m3a_active and g_cumsum is not None) else None),
                chunk_size=GDN2_CHUNK_SIZE, safe_gate=safe_gate, lower_bound=lower_bound,
                use_gate_in_kernel=use_gate, A_log=A_log, dt_bias=dt_bias,
                w_wy=w_wy, u_wy=u_wy, qg=qg, kg=kg, v_new=v_new, h=h,
                disable_recompute=(reuse or retain_direct),
                use_bw_sigmoid_in_kernel=(False if beta_guard else use_bw_sigmoid_in_kernel),
                use_w_sigmoid_in_kernel=use_w_in_kernel,
                b_scale=b_scale,
                beta_guard=bool(beta_guard),
                beta_guard_margin=float(beta_guard_margin),
                beta_guard_b_is_logits=True,
                b_guarded=b_guarded_stashed,
                cp_cache=cp_cache,
            )
            cp_cache = None
            del g_full, b_full, w_full

            dg_2d = (dg_full if dg_full.dtype == run_dtype else dg_full.to(run_dtype)).reshape(-1, H_s * K_s)
            if dg_2d.stride(-1) != 1:
                dg_2d = dg_2d.contiguous()
            del dg_full
            db_2d = (db_full if db_full.dtype == run_dtype else db_full.to(run_dtype)).reshape(-1, H_s * K_s)
            if db_2d.stride(-1) != 1:
                db_2d = db_2d.contiguous()
            del db_full

            need_dg_ret = ctx.needs_input_grad[3]
            need_db_ret = ctx.needs_input_grad[4]
            if need_dg_ret and need_db_ret:
                if dfgbw_buf is not None:
                    df_slot = dfgbw_buf[:, 0:df_c]
                    db_slot = dfgbw_buf[:, df_c : df_c + db_c]
                    lowrank_dgrad_dual(dg_2d, fw, db_2d, bw_mat, out0=df_slot, out1=db_slot)
                    dg_ret = df_slot.view(B_s, T_s, df_c)
                    db_ret = db_slot.view(B_s, T_s, db_c)
                else:
                    dg_ret_2d, db_ret_2d = lowrank_dgrad_dual(dg_2d, fw, db_2d, bw_mat)
                    dg_ret = dg_ret_2d.view_as(g_in)
                    db_ret = db_ret_2d.view_as(b)
                    if dg_ret.dtype != g_in.dtype:
                        dg_ret = dg_ret.to(g_in.dtype)
                    if db_ret.dtype != b.dtype:
                        db_ret = db_ret.to(b.dtype)
            else:
                if need_dg_ret:
                    if dfgbw_buf is not None:
                        df_slot = dfgbw_buf[:, 0:df_c]
                        lowrank_dgrad_single(dg_2d, fw, out=df_slot)
                        dg_ret = df_slot.view(B_s, T_s, df_c)
                    else:
                        dg_ret = lowrank_dgrad_single(dg_2d, fw).view_as(g_in)
                        if dg_ret.dtype != g_in.dtype:
                            dg_ret = dg_ret.to(g_in.dtype)
                else:
                    dg_ret = None
                if need_db_ret:
                    if dfgbw_buf is not None:
                        db_slot = dfgbw_buf[:, df_c : df_c + db_c]
                        lowrank_dgrad_single(db_2d, bw_mat, out=db_slot)
                        db_ret = db_slot.view(B_s, T_s, db_c)
                    else:
                        db_ret = lowrank_dgrad_single(db_2d, bw_mat).view_as(b)
                        if db_ret.dtype != b.dtype:
                            db_ret = db_ret.to(b.dtype)
                else:
                    db_ret = None

            need_df_w = ctx.needs_input_grad[24]
            need_db_w = ctx.needs_input_grad[25]
            if need_df_w and need_db_w:
                df_w, db_w, _ = lowrank_wgrad_dual(
                    dg_2d, f0_2d, f_param,
                    db_2d, b0_2d, b_param,
                    out_dtype0=lr_f_weight.dtype,
                    out_dtype1=lr_b_weight.dtype,
                )
            elif need_df_w:
                df_w, _ = lowrank_wgrad_single(dg_2d, f0_2d, f_param, out_dtype=lr_f_weight.dtype)
                db_w = None
            elif need_db_w:
                df_w = None
                db_w, _ = lowrank_wgrad_single(db_2d, b0_2d, b_param, out_dtype=lr_b_weight.dtype)
            else:
                df_w = None
                db_w = None
            del dg_2d, db_2d, f0_2d, b0_2d, fw, bw_mat

            dw_2d = (dw_full if dw_full.dtype == run_dtype else dw_full.to(run_dtype)).reshape(-1, HV_s * V_s)
            if dw_2d.stride(-1) != 1:
                dw_2d = dw_2d.contiguous()
            del dw_full
            if ctx.needs_input_grad[5]:
                if dfgbw_buf is not None:
                    dw_slot = dfgbw_buf[:, df_c + db_c : df_c + db_c + dw_c]
                    lowrank_dgrad_single(dw_2d, ww, out=dw_slot)
                    dw_ret = dw_slot.view(B_s, T_s, dw_c)
                else:
                    dw_ret = lowrank_dgrad_single(dw_2d, ww).view_as(w)
                    if dw_ret.dtype != w.dtype:
                        dw_ret = dw_ret.to(w.dtype)
            else:
                dw_ret = None
            if ctx.needs_input_grad[26]:
                dw_w, _ = lowrank_wgrad_single(dw_2d, w0_2d, w_param, out_dtype=lr_w_weight.dtype)
            else:
                dw_w = None
            del dw_2d, w0_2d, ww

            if dA is not None and A_log is not None:
                dA = dA.to(A_log.dtype)
            if dbias is not None and dt_bias is not None:
                dbias = dbias.to(dt_bias.dtype)
            if dh0 is not None and orig_init_dtype is not None:
                dh0 = dh0.to(orig_init_dtype)

            if m3a_active:
                from speed.gdn2.triton.fused_conv_norm import _FusedQKVConvSiLUL2NormFunc

                H_m3b, HV_m3b, K_m3b, V_m3b, eps_m3b, dx_fp8_box_m3b = raw_conv_meta
                cw_2d_bwd = (
                    conv_weight.squeeze(1)
                    if (conv_weight.ndim == 3 and int(conv_weight.shape[1]) == 1)
                    else conv_weight
                )
                need_dx_m3b = bool(ctx.needs_input_grad[0])
                need_cw_m3b = conv_weight is not None and bool(ctx.needs_input_grad[37])
                need_cb_m3b = conv_bias is not None and bool(ctx.needs_input_grad[38])
                dummy_ctx = types.SimpleNamespace(
                    saved_tensors=(qkv_raw, cw_2d_bwd, conv_bias, conv_prefix),
                    meta=(H_m3b, HV_m3b, K_m3b, V_m3b, float(eps_m3b), conv_prefix is not None),
                    dx_fp8_box=dx_fp8_box_m3b,
                    needs_input_grad=(need_dx_m3b, need_cw_m3b, need_cb_m3b),
                )
                dqkv_raw, dconv_w, dconv_b, *_ = _FusedQKVConvSiLUL2NormFunc.backward(
                    dummy_ctx, dq.to(q.dtype), dk.to(k.dtype), dv.to(v.dtype)
                )
                if dqkv_raw is not None and dqkv_raw.dtype != qkv_raw.dtype:
                    dqkv_raw = dqkv_raw.to(qkv_raw.dtype)
                if dconv_w is not None:
                    dconv_w = dconv_w.view_as(conv_weight)
                    if dconv_w.dtype != conv_weight.dtype:
                        dconv_w = dconv_w.to(conv_weight.dtype)
                if dconv_b is not None and conv_bias is not None and dconv_b.dtype != conv_bias.dtype:
                    dconv_b = dconv_b.to(conv_bias.dtype)
                return (
                    dqkv_raw, None, None,
                    dg_ret, db_ret, dw_ret, dA, dbias,
                    None, dh0, None, None, None, None, None, None,
                    None, None, d_out_gate_ret, d_out_norm_w, None, None,
                    None, None,
                    df_w, db_w, dw_w, dg_w, dg_b, None, None, None,
                    None, None, None, None,
                    None, dconv_w, dconv_b, None,
                )

            if use_qk_l2norm:
                dq = fla_l2norm_bwd(q, q_rstd, dq)
                dk = fla_l2norm_bwd(k, k_rstd, dk)
            return (
                dq.to(q.dtype), dk.to(k.dtype), dv.to(v.dtype),
                dg_ret, db_ret, dw_ret, dA, dbias,
                None, dh0, None, None, None, None, None, None,
                None, None, d_out_gate_ret, d_out_norm_w, None, None,
                None, None,
                df_w, db_w, dw_w, dg_w, dg_b, None, None, None,
                None, None, None, None,
                None, None, None, None,
            )

        d_out_gate = None
        d_out_norm_w = None
        dg_w = None
        dg_b = None
        if fuse_o_norm:
            if headwise_rmsnorm_gated_bwd_direct is None:
                raise RuntimeError("Wave 9D fused o_norm backward requires headwise_rmsnorm_gated_bwd_direct")
            if lr_out_gate_only:
                from speed.gdn2.triton.headwise_rmsnorm_gated import (
                    headwise_rmsnorm_gated_lowrank_bwd_5in1,
                )

                _, _, _, g_param, gb_param = (
                    ctx.lr_param_refs
                    if getattr(ctx, "lr_param_refs", None) is not None
                    else (None, None, None, None, None)
                )
                need_dg_b = lr_g_bias is not None and ctx.needs_input_grad[28]
                if do is None:
                    do_core = torch.zeros(v.shape, device=v.device, dtype=q.dtype)
                    d_out_gate = torch.zeros_like(out_gate) if ctx.needs_input_grad[18] else None
                    d_out_norm_w = torch.zeros_like(out_norm_weight) if ctx.needs_input_grad[19] else None
                    dg_w = torch.zeros_like(lr_g_weight) if ctx.needs_input_grad[27] else None
                    dg_b = torch.zeros_like(lr_g_bias) if need_dg_b else None
                else:
                    run_dtype = q.dtype
                    dg_c = int(out_gate.shape[-1])
                    gw = lr_g_weight if lr_g_weight.dtype == run_dtype else lr_g_weight.to(run_dtype)
                    gb = None if lr_g_bias is None else (lr_g_bias if lr_g_bias.dtype == run_dtype else lr_g_bias.to(run_dtype))
                    g0_2d = (out_gate if out_gate.dtype == run_dtype else out_gate.to(run_dtype)).reshape(-1, dg_c)
                    do_core, dg0_raw_res, d_out_norm_w, dg_w, dg_b = headwise_rmsnorm_gated_lowrank_bwd_5in1(
                        do,
                        o_pre,
                        g0_2d,
                        gw,
                        gb,
                        out_norm_weight,
                        rstd_norm,
                        out_gate_dtype=out_gate.dtype,
                        g_param=g_param,
                        gb_param=gb_param,
                        gw_dtype=lr_g_weight.dtype,
                        gb_dtype=lr_g_bias.dtype if lr_g_bias is not None else None,
                        need_dg0=bool(ctx.needs_input_grad[18]),
                        need_nw=bool(ctx.needs_input_grad[19]),
                        need_dgw=bool(ctx.needs_input_grad[27]),
                        need_dgb=bool(need_dg_b),
                    )
                    d_out_gate = None if dg0_raw_res is None else dg0_raw_res.view_as(out_gate)
                    del g0_2d, gw, gb
            elif do is None:
                do_core = torch.zeros(v.shape, device=v.device, dtype=q.dtype)
                d_out_gate = torch.zeros_like(out_gate)
                d_out_norm_w = torch.zeros_like(out_norm_weight)
            else:
                do_core, d_out_gate, d_out_norm_w = headwise_rmsnorm_gated_bwd_direct(
                    do, o_pre, out_gate, out_norm_weight, rstd_norm,
                )
        else:
            do_core = torch.zeros(v.shape, device=v.device, dtype=q.dtype) if do is None else _ensure_contiguous(do)

        dq, dk, dv, db, dw, dg, dh0, dA, dbias = fla_chunk_gdn2_bwd(
            q=q, k=k, v=v, b=(_ensure_contiguous(b) if beta_guard else b), w_gate=w, Aqk=Aqk, Akk=Akk,
            scale=scale, initial_state=init_s, do=do_core, dht=dht,
            g=g_cumsum, g_org=g_in if use_gate else None,
            chunk_size=GDN2_CHUNK_SIZE, safe_gate=safe_gate, lower_bound=lower_bound,
            use_gate_in_kernel=use_gate, A_log=A_log, dt_bias=dt_bias,
            w_wy=w_wy, u_wy=u_wy, qg=qg, kg=kg, v_new=v_new, h=h,
            disable_recompute=(reuse or retain_direct),
            use_bw_sigmoid_in_kernel=(False if beta_guard else use_bw_sigmoid_in_kernel),
            use_w_sigmoid_in_kernel=use_w_in_kernel,
            b_scale=b_scale,
            beta_guard=bool(beta_guard),
            beta_guard_margin=float(beta_guard_margin),
            beta_guard_b_is_logits=bool(beta_guard_b_is_logits),
            b_guarded=b_guarded_stashed,
            cp_cache=cp_cache,
        )
        cp_cache = None
        if use_qk_l2norm:
            dq = fla_l2norm_bwd(q, q_rstd, dq)
            dk = fla_l2norm_bwd(k, k_rstd, dk)
        if dA is not None and A_log is not None:
            dA = dA.to(A_log.dtype)
        if dbias is not None and dt_bias is not None:
            dbias = dbias.to(dt_bias.dtype)
        if dh0 is not None and orig_init_dtype is not None:
            dh0 = dh0.to(orig_init_dtype)
        return (
            dq.to(q.dtype), dk.to(k.dtype), dv.to(v.dtype), dg.to(g_in.dtype),
            db.to(b.dtype), dw.to(w.dtype), dA, dbias,
            None, dh0, None, None, None, None, None, None,
            None, None, d_out_gate, d_out_norm_w, None, None,
            None, None,
            None, None, None, dg_w, dg_b, None, None, None,
            None, None, None, None,
            None, None, None, None,
        )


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
    if fused_bw_sigmoid is not None and b_logits.is_cuda and b_logits.ndim >= 3 and w_logits.ndim >= 3:
        B, T = b_logits.shape[:2]
        b_flat = b_logits.flatten(2) if b_logits.ndim == 4 else b_logits
        w_flat = w_logits.flatten(2) if w_logits.ndim == 4 else w_logits
        if can_fuse_bw_sigmoid(b_flat, w_flat):
            b_scale = 2.0 if self.allow_neg_eigval else 1.0
            b, w = fused_bw_sigmoid(b_flat, w_flat, b_scale=b_scale, out_dtype=out_dtype)
            return b.view_as(b_logits), w.view_as(w_logits)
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
