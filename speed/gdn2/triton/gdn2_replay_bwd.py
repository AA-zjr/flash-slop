"""Backward implementation for _ChunkGDN2ReplayFunc (replay, M2, M3b, M4_rec, M5)."""

from __future__ import annotations

import os
import types

import torch
import torch.nn.functional as F

from .beta_guard import (
    triton_beta_guard_bwd,
    triton_beta_guard_fwd,
    triton_w_sigmoid_bwd,
    triton_w_sigmoid_fwd,
)
from .chunk_gdn2 import (
    GDN2_CHUNK_SIZE,
    fla_chunk_gdn2_bwd,
    fla_l2norm_bwd,
)
from .frontend_fusion import (
    lowrank_dgrad_dual,
    lowrank_dgrad_single,
    lowrank_up_dual,
    lowrank_up_single,
    lowrank_wgrad_dual,
    lowrank_wgrad_single,
)
from .gdn2_replay_fwd import _GDN2_CORE_STATS, _ensure_contiguous

try:
    from .headwise_rmsnorm_gated import (
        headwise_rmsnorm_gated_bwd_direct,
        headwise_rmsnorm_gated_lowrank_bwd_direct,
    )
except Exception:
    headwise_rmsnorm_gated_bwd_direct = None
    headwise_rmsnorm_gated_lowrank_bwd_direct = None


def chunk_gdn2_replay_backward(ctx, do, dht):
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


