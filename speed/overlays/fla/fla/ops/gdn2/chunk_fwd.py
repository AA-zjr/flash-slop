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

from fla.ops.common.chunk_delta_h import chunk_gated_delta_rule_fwd_h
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
    b_scale: float = 1.0,
    out_gate: torch.Tensor | None = None,
    out_norm_weight: torch.Tensor | None = None,
    out_norm_eps: float = 1e-5,
    return_norm_out: bool = False,
    skip_o: bool = False,
    store_o_rstd: bool = True,
    store_y: bool = True,
):
    """Top-level GDN-2 forward pipeline.

    Wave 9C fuses stages 1+2 (``kda_gate_chunk_cumsum`` + ``fwd_intra`` +
    ``recompute_w_u``) into a single CTA-per-chunk mega-kernel when
    ``GDN2_FUSED_FWD_INTRA_WY=1`` and ``safe_gate=True``, cutting 300 MiB/call
    of redundant HBM traffic and 28 launches/step.
    Wave 9B fuses ``b/w`` sigmoid directly into the intra/WY kernels.
    Wave 9D optionally fuses ``HeadwiseRMSNormGated`` into ``chunk_gla_fwd_o``.
    """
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
    if _can_fuse_gate_in_intra_wy:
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
            b_scale=b_scale,
            return_g_cumsum=True,
        )
    else:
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
            b=b,
            w_gate=w_gate,
            scale=scale,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            chunk_indices=chunk_indices,
            safe_gate=safe_gate,
            lower_bound=lower_bound,
            disable_recompute=disable_recompute,
            use_bw_sigmoid_in_kernel=use_bw_sigmoid_in_kernel,
            b_scale=b_scale,
        )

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
        state_v_first=state_v_first,
    )

    if cp_context is not None:
        initial_state = compress_h0(initial_state, context=cp_context)

    o, y_norm, rstd_norm = None, None, None
    if not skip_o:
        if out_gate is not None and out_norm_weight is not None:
            o, y_norm, rstd_norm = chunk_gla_fwd_o_norm_gate(
                q=qg if qg is not None else q,
                v=v_new,
                g=None if qg is not None else g,
                A=Aqk,
                h=h,
                gate=out_gate,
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
    if return_norm_out:
        return o, y_norm, rstd_norm, final_state, g, Aqk, Akk, w_wy, u_wy, qg, kg, v_new, h, initial_state
    return o, final_state, g, Aqk, Akk, w_wy, u_wy, qg, kg, v_new, h, initial_state
