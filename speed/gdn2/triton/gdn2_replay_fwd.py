"""Forward implementation for _ChunkGDN2ReplayFunc (replay/recompute/M3a/M4a-b)."""

from __future__ import annotations

import os

import torch

from .chunk_gdn2 import (
    GDN2_CHUNK_SIZE,
    checkpoint_replay_entry,
    fla_chunk_gdn2_fwd,
    fla_l2norm_fwd,
)
from .frontend_fusion import lowrank_up_dual, lowrank_up_single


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



def chunk_gdn2_replay_forward(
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

