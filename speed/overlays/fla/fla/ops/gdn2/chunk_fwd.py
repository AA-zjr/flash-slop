# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

# Forward orchestration for GDN-2 chunkwise training.

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import torch
import triton

from fla.ops.common.chunk_delta_h import (
    _DELTA_H_WAVE17_STATS,
    chunk_gated_delta_rule_fwd_h,
    chunk_gated_delta_rule_fwd_h_o_pre_norm,
)
from fla.ops.cp.chunk_delta_h import chunk_gated_delta_rule_fwd_h_pre_process, compress_h0
from fla.ops.gdn2.chunk_intra import chunk_gdn2_fwd_intra
from fla.ops.gla.chunk import chunk_gla_fwd_o_gk, chunk_gla_fwd_o_norm_gate
from fla.ops.kda.gate import kda_gate_chunk_cumsum
from fla.ops.utils import chunk_local_cumsum
from fla.ops.utils.constant import RCP_LN2

if TYPE_CHECKING:
    from fla.ops.cp import FLACPContext


def chunk_gdn2_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    b: torch.Tensor,
    w_gate: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor | None,
    output_final_state: bool,
    cu_seqlens: torch.LongTensor | None = None,
    cu_seqlens_cpu: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
    chunk_size: int = 64,
    safe_gate: bool = False,
    lower_bound: float | None = None,
    use_gate_in_kernel: bool = False,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    disable_recompute: bool = False,
    return_intermediate_states: bool = False,
    state_v_first: bool = False,
    cp_context: FLACPContext | None = None,
    use_bw_sigmoid_in_kernel: bool = False,
    use_w_sigmoid_in_kernel: bool | None = None,
    b_scale: float = 1.0,
    out_gate: torch.Tensor | None = None,
    out_gate_weight: torch.Tensor | None = None,
    out_gate_bias: torch.Tensor | None = None,
    out_norm_weight: torch.Tensor | None = None,
    out_norm_eps: float = 1e-5,
    return_norm_out: bool = False,
    skip_o: bool = False,
    store_o_rstd: bool = True,
    store_y: bool = True,
    store_akk: bool = True,
    out_fp8_quantizer: object | None = None,
    out_fp8_need_colwise: bool = False,
    out_fp8_slot: list | None = None,
    save_h: bool | None = None,
    save_v_new: bool | None = None,
    beta_guard: bool = False,
    beta_guard_margin: float = 1.0,
    beta_guard_b_is_logits: bool = False,
    b_guarded_slot: list | None = None,
    cp_cache_slot: list | None = None,
    cp_cache: object | None = None,
    cp_cache_keep_fwd_h_init: bool | None = None,
    initial_state_id: int | None = None,
    precomputed_intra: tuple | None = None,
):
    """Top-level GDN-2 forward pipeline.

    Wave 9C fuses stages 1+2 (``kda_gate_chunk_cumsum`` + ``fwd_intra`` +
    ``recompute_w_u``) into a single CTA-per-chunk mega-kernel when
    ``GDN2_FUSED_FWD_INTRA_WY=1`` and ``safe_gate=True``, cutting 300 MiB/call
    of redundant HBM traffic and 28 launches/step.
    Wave 9B fuses ``b/w`` sigmoid directly into the intra/WY kernels.
    Wave 9D optionally fuses ``HeadwiseRMSNormGated`` into ``chunk_gla_fwd_o``.
    """
    _gqa_groups = 1
    _gqa_h = int(k.shape[2]) if k.ndim == 4 else 0
    _gqa_b_guarded_slot = b_guarded_slot
    if precomputed_intra is None and v.ndim == 4 and k.ndim == 4 and int(v.shape[2]) > int(k.shape[2]):
        _gqa_hv = int(v.shape[2])
        if _gqa_h <= 0 or (_gqa_hv % _gqa_h) != 0:
            raise ValueError(f"GQA requires HV ({_gqa_hv}) divisible by H ({_gqa_h})")
        _gqa_groups = _gqa_hv // _gqa_h
        q = q.repeat_interleave(_gqa_groups, dim=2)
        k = k.repeat_interleave(_gqa_groups, dim=2)
        b = b.repeat_interleave(_gqa_groups, dim=2)
        g = g.repeat_interleave(_gqa_groups, dim=2)
        if A_log is not None:
            A_log = A_log.reshape(_gqa_h).repeat_interleave(_gqa_groups)
        if dt_bias is not None:
            dt_bias = dt_bias.reshape(_gqa_h, k.shape[-1]).repeat_interleave(_gqa_groups, dim=0).reshape(-1)
        if b_guarded_slot is not None:
            _gqa_b_guarded_slot = []

    _can_fuse_gate_in_intra_wy = (
        use_gate_in_kernel
        and os.environ.get("GDN2_FUSED_FWD_INTRA", "1") == "1"
        and os.environ.get("GDN2_FUSED_FWD_INTRA_WY", "1") == "1"
        and safe_gate
        and chunk_size == 64
        and cu_seqlens is None
        and chunk_indices is None
        and k.is_cuda
        and A_log is not None
        and (dt_bias is None or dt_bias.numel() == k.shape[2] * k.shape[3])
    )
    _use_pers_g = (
        os.environ.get("GDN2_FWD_INTRA_PERSISTENT_G", "1") == "1"
        and _can_fuse_gate_in_intra_wy
        and cp_context is None
        and k.shape[-1] <= 64
        and v.shape[-1] <= 256
        and k.dtype == torch.bfloat16
        and (
            (not torch.is_grad_enabled())
            or (
                os.environ.get("GDN2_BWD_FACTORED_WY", "1") == "1"
                and os.environ.get("GDN2_FUSED_BWD_INTRA_GATE", "1") == "1"
                and os.environ.get("GDN2_BWD_INTRA_PERSISTENT_G", "1") == "1"
            )
        )
    )
    if (
        os.environ.get("GDN2_REQUIRE_WAVE17_FUSIONS", "0") == "1"
        and k.shape[-1] <= 64
        and use_gate_in_kernel
        and safe_gate
        and chunk_size == 64
        and not _use_pers_g
    ):
        raise RuntimeError(
            "GDN2_REQUIRE_WAVE17_FUSIONS=1 but fwd persistent-g cannot activate: "
            f"wy_fused={_can_fuse_gate_in_intra_wy}, cp={cp_context is not None}, "
            f"K={k.shape[-1]}, V={v.shape[-1]}, dtype={k.dtype}"
        )

    _fuse_w_sigmoid = bool(use_bw_sigmoid_in_kernel) if use_w_sigmoid_in_kernel is None else bool(use_w_sigmoid_in_kernel)
    g_is_last_only = False
    if precomputed_intra is not None:
        Aqk, Akk, w_wy, u_wy, qg, kg, g = precomputed_intra
        NT_seq = triton.cdiv(qg.shape[1], chunk_size)
        g_is_last_only = bool(g is not None and g.ndim == 4 and g.shape[1] == NT_seq and NT_seq <= qg.shape[1])
    elif _can_fuse_gate_in_intra_wy:
        w_wy, u_wy, qg, kg, Aqk, Akk, g = chunk_gdn2_fwd_intra(
            q=q,
            k=k,
            v=v,
            gk=None,
            b=b,
            w_gate=w_gate,
            scale=scale,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            chunk_indices=chunk_indices,
            safe_gate=safe_gate,
            lower_bound=lower_bound,
            disable_recompute=disable_recompute,
            g_org=g,
            A_log=A_log,
            dt_bias=dt_bias,
            use_gate_in_kernel=True,
            use_bw_sigmoid_in_kernel=use_bw_sigmoid_in_kernel,
            use_w_sigmoid_in_kernel=_fuse_w_sigmoid,
            b_scale=b_scale,
            return_g_cumsum=True,
            store_akk=store_akk,
            return_g_last_only=_use_pers_g,
            beta_guard=beta_guard,
            beta_guard_margin=beta_guard_margin,
            beta_guard_b_is_logits=beta_guard_b_is_logits,
            b_guarded_slot=_gqa_b_guarded_slot,
        )
        NT_seq = triton.cdiv(q.shape[1], chunk_size)
        g_is_last_only = bool(_use_pers_g and g is not None and g.ndim == 4 and g.shape[1] == NT_seq and NT_seq < q.shape[1])
    else:
        _b_fwd = b
        _fuse_b_else = bool(use_bw_sigmoid_in_kernel)
        if beta_guard:
            from speed.gdn2.triton.beta_guard import triton_beta_guard_fwd
            _b_fwd = triton_beta_guard_fwd(
                b, k, g,
                A_log=A_log, dt_bias=dt_bias,
                safe_gate=safe_gate, lower_bound=lower_bound,
                b_is_logits=bool(beta_guard_b_is_logits), g_is_raw=bool(use_gate_in_kernel),
                qk_l2normed=True, margin=float(beta_guard_margin),
            )
            if _gqa_b_guarded_slot is not None:
                _gqa_b_guarded_slot.append(_b_fwd)
            _fuse_b_else = False
        if use_gate_in_kernel:
            g = kda_gate_chunk_cumsum(
                g=g,
                A_log=A_log,
                dt_bias=dt_bias,
                scale=RCP_LN2,
                chunk_size=chunk_size,
                cu_seqlens=cu_seqlens,
                chunk_indices=chunk_indices,
                lower_bound=lower_bound,
            )
        else:
            g = chunk_local_cumsum(
                g=g,
                scale=RCP_LN2,
                chunk_size=chunk_size,
                cu_seqlens=cu_seqlens,
                chunk_indices=chunk_indices,
            )

        w_wy, u_wy, qg, kg, Aqk, Akk = chunk_gdn2_fwd_intra(
            q=q,
            k=k,
            v=v,
            gk=g,
            b=_b_fwd,
            w_gate=w_gate,
            scale=scale,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            chunk_indices=chunk_indices,
            safe_gate=safe_gate,
            lower_bound=lower_bound,
            disable_recompute=disable_recompute,
            use_bw_sigmoid_in_kernel=_fuse_b_else,
            use_w_sigmoid_in_kernel=_fuse_w_sigmoid,
            b_scale=b_scale,
        )

    if _gqa_groups > 1 and b_guarded_slot is not None and _gqa_b_guarded_slot:
        b_guarded_slot.append(_gqa_b_guarded_slot[0][:, :, ::_gqa_groups, :].contiguous())

    if cp_context is not None:
        initial_state = chunk_gated_delta_rule_fwd_h_pre_process(
            k=kg,
            w=w_wy,
            u=u_wy,
            gk=g,
            cu_seqlens=cu_seqlens,
            initial_state=initial_state,
            context=cp_context,
            chunk_size=chunk_size,
            state_v_first=state_v_first,
        )

    _want_fuse_h_o_pre = os.environ.get("GDN2_FWD_FUSE_H_O_PRE", "1") == "1"
    _can_fuse_h_o_pre = (
        _want_fuse_h_o_pre
        and (not skip_o)
        and out_gate is not None
        and out_norm_weight is not None
        and qg is not None
        and q.shape[-1] <= 64
        and v.shape[-1] <= 256
        and cu_seqlens is None
        and chunk_indices is None
        and (not state_v_first)
        and chunk_size == 64
        and q.is_cuda
    )
    if (
        os.environ.get("GDN2_REQUIRE_WAVE17_FUSIONS", "0") == "1"
        and (not skip_o)
        and out_gate is not None
        and out_norm_weight is not None
        and q.shape[-1] <= 64
        and not _can_fuse_h_o_pre
    ):
        raise RuntimeError(
            "GDN2_REQUIRE_WAVE17_FUSIONS=1 but fwd_h_o_pre preconditions are not met: "
            f"want={_want_fuse_h_o_pre}, qg={qg is not None}, K={q.shape[-1]}, V={v.shape[-1]}, "
            f"varlen={cu_seqlens is not None}, state_v_first={state_v_first}, chunk_size={chunk_size}"
        )

    o, y_norm, rstd_norm = None, None, None
    need_save_h = bool(disable_recompute or return_intermediate_states) if save_h is None else bool(save_h)
    need_save_v_new = bool(disable_recompute) if save_v_new is None else bool(save_v_new)
    if _can_fuse_h_o_pre:
        h, v_new, final_state, o, y_norm, rstd_norm = chunk_gated_delta_rule_fwd_h_o_pre_norm(
            q=qg,
            k=kg,
            w=w_wy,
            u=u_wy,
            gk=g,
            A=Aqk,
            out_gate=out_gate,
            out_gate_weight=out_gate_weight,
            out_gate_bias=out_gate_bias,
            out_norm_weight=out_norm_weight,
            out_norm_eps=out_norm_eps,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            chunk_size=chunk_size,
            save_h=need_save_h,
            save_new_value=need_save_v_new,
            store_o_rstd=store_o_rstd,
            store_y=store_y,
            gk_is_last_only=g_is_last_only,
            out_fp8_quantizer=out_fp8_quantizer,
            out_fp8_need_colwise=out_fp8_need_colwise,
            out_fp8_slot=out_fp8_slot,
            cp_cache_slot=(None if cp_context is not None else cp_cache_slot),
            cp_cache=(None if cp_context is not None else cp_cache),
            cp_cache_keep_fwd_h_init=cp_cache_keep_fwd_h_init,
            initial_state_id=initial_state_id,
        )
        if cp_context is not None:
            initial_state = compress_h0(initial_state, context=cp_context)
    else:
        if _want_fuse_h_o_pre and (not skip_o) and out_gate is not None and q.shape[-1] <= 64:
            _DELTA_H_WAVE17_STATS["fwd_h_o_pre_fallbacks"] += 1
        h, v_new, final_state = chunk_gated_delta_rule_fwd_h(
            k=kg,
            w=w_wy,
            u=u_wy,
            gk=g,
            initial_state=initial_state,
            output_final_state=output_final_state,
            cu_seqlens=cu_seqlens,
            cu_seqlens_cpu=cu_seqlens_cpu,
            chunk_indices=chunk_indices,
            chunk_size=chunk_size,
            save_new_value=(need_save_v_new if skip_o else True),
            state_v_first=state_v_first,
            gk_is_last_only=g_is_last_only,
            cp_cache_slot=(None if cp_context is not None else cp_cache_slot),
            cp_cache=(None if cp_context is not None else cp_cache),
            cp_cache_keep_fwd_h_init=(
                (not need_save_h)
                if cp_cache_keep_fwd_h_init is None
                else bool(cp_cache_keep_fwd_h_init)
            ),
            initial_state_id=initial_state_id,
        )

        if cp_context is not None:
            initial_state = compress_h0(initial_state, context=cp_context)

        if not skip_o:
            if out_gate is not None and out_norm_weight is not None:
                gate_fb = out_gate
                if out_gate_weight is not None:
                    gate_fb = torch.nn.functional.linear(
                        out_gate.reshape(-1, out_gate.shape[-1]).to(q.dtype),
                        out_gate_weight.to(q.dtype),
                        None if out_gate_bias is None else out_gate_bias.to(q.dtype),
                    ).view(v.shape)
                o, y_norm, rstd_norm = chunk_gla_fwd_o_norm_gate(
                    q=qg if qg is not None else q,
                    v=v_new,
                    g=None if qg is not None else g,
                    A=Aqk,
                    h=h,
                    gate=gate_fb,
                    norm_weight=out_norm_weight,
                    scale=scale,
                    eps=out_norm_eps,
                    cu_seqlens=cu_seqlens,
                    chunk_size=chunk_size,
                    chunk_indices=chunk_indices,
                    state_v_first=state_v_first,
                    store_o_rstd=store_o_rstd,
                    store_y=store_y,
                )
            else:
                o = chunk_gla_fwd_o_gk(
                    q=qg if qg is not None else q,
                    v=v_new,
                    g=None if qg is not None else g,
                    A=Aqk,
                    h=h,
                    scale=scale,
                    cu_seqlens=cu_seqlens,
                    chunk_size=chunk_size,
                    chunk_indices=chunk_indices,
                    state_v_first=state_v_first,
                )

    if disable_recompute is False:
        # Free intermediates that the backward will recompute.
        w_wy, u_wy, qg, kg, v_new = None, None, None, None, None
        if not return_intermediate_states:
            h = None
        if use_gate_in_kernel:
            g = None
    if _gqa_groups > 1:
        if g is not None:
            g = g[:, :, ::_gqa_groups, :].contiguous()
        if Aqk is not None:
            Aqk = Aqk[:, :, ::_gqa_groups, :].contiguous()
        if Akk is not None:
            Akk = Akk[:, :, ::_gqa_groups, :].contiguous()
        if qg is not None:
            qg = qg[:, :, ::_gqa_groups, :].contiguous()
        if kg is not None:
            kg = kg[:, :, ::_gqa_groups, :].contiguous()
    if return_norm_out:
        return o, y_norm, rstd_norm, final_state, g, Aqk, Akk, w_wy, u_wy, qg, kg, v_new, h, initial_state
    return o, final_state, g, Aqk, Akk, w_wy, u_wy, qg, kg, v_new, h, initial_state
