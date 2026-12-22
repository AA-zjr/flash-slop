"""TE DelayedScaling FP8 fused BSHD NoPE-Landmark MLA autograd Function."""

from __future__ import annotations

import contextlib
import math
from typing import Any

import torch

from speed.common_wgrad import (
    bf16_mm_wgrad_inplace_or_return,
    transpose_e4m3_2d as _transpose_e4m3_2d,
)
from speed.fp8.compressed_mlp import te_gemm_wgrad_inplace_or_return
from speed.fp8.modules import is_te_linear, is_te_padded_linear
from speed.fp8.norm_fp8 import gdn2_frontend_rmsnorm_bwd, gdn2_frontend_rmsnorm_fp8_fwd
from speed.fp8.runtime import USE_TE as _USE_TE
from speed.fp8.scale_inv_cache import get_cached_fp8_scale_inv
from speed.fp8.te_compat import (
    TE_HELPERS_OK as _TE_MLA_HELPERS_OK,
    _get_te_quantized_weight,
    _quantize_te_grad,
    _te_FP8GlobalStateManager,
    _te_QuantizedTensor,
    _te_QuantizedTensorStorage,
    _te_acc_dgrad,
    _te_acc_fprop,
    _te_acc_wgrad,
    _te_cast_if_needed,
    _te_clear_tensor_data,
    _te_general_gemm,
    _te_in_recompute_phase,
    _te_is_cpu_offload_enabled,
    _te_is_custom,
    _te_is_graph_capturing,
    _te_is_recompute_enabled,
    _te_prepare_for_saving,
    _te_requires_grad,
    _te_restore_from_saved,
    _te_tex,
    _wrap_fp8_storage,
)
from speed.landmark.mla_prefix import expand_mla_k_only, expand_mla_prefix

from .gating import (
    _fused_gate_linear_fwd_kernel,
    _resolve_gate_o_mode,
    launch_strided_gate_bwd,
    launch_strided_gate_fp8_fwd,
    launch_strided_gate_fwd,
)
from .kernels_bshd import (
    _MLA_PIPELINE_STATS,
    _WAVE24_MLA_STATS,
    _build_remote_routes_and_active_mask_bshd,
    _mla_dual_rmsnorm_fp8_fwd_kernel,
    _mla_dual_rmsnorm_fwd_kernel,
    _mla_pack_k_bhtd_fwd_kernel,
    _recompute_mla_rmsnorm_bf16,
    _run_mla_attention_bwd,
    _run_mla_attention_fwd,
    _run_mla_dual_norm_krope_bwd,
    _run_mla_rmsnorm_bf16_fwd,
    triton,
)


if _USE_TE and _TE_MLA_HELPERS_OK:

    class _FusedNoPEMLAFP8Func(torch.autograd.Function):
        """Wave 24 TE DelayedScaling FP8 Fused NoPE-Landmark MLA autograd Function.

        Supports:
        - Fused Block.ln_1 + SM89 E4M3 quantization (gdn2_frontend_rmsnorm_fp8_fwd / bwd)
        - Mixed precision (e.g. MLA_QKV_A_PRECISION=bf16 or fp8 with PaddedTEManagedLinear 548->560)
        - Fused Dual-RMSNorm + SM89 bit-exact E4M3 quantization (q_b_proj & kv_b_proj)
        - Fused Gate + SM89 bit-exact E4M3 fwd & colwise-transposed bwd (o_proj)
        - Saved-tensor slimming (MLA_SLIM_SAVED_ACT): drops k_bhtd (-40 MiB), BF16 norms, gated
        - Locked external module integration (TileLang packless fwd/fused bwd + fused remote router)
        """

        @staticmethod
        def forward(
            ctx,
            x: torch.Tensor,
            w_in_norm: torch.Tensor | None,
            w_qkv_a: torch.Tensor,
            w_q_norm: torch.Tensor,
            w_kv_norm: torch.Tensor,
            w_q_b: torch.Tensor,
            w_kv_b: torch.Tensor,
            w_o: torch.Tensor,
            prefix_c: torch.Tensor | None,
            prefix_r: torch.Tensor | None,
            non_tensor_args: tuple[Any, ...],
        ):
            (
                mod_qkv_a,
                mod_q_b,
                mod_kv_b,
                mod_o,
                q_qkv_a,
                q_q_b,
                q_kv_b,
                q_o,
                recipe,
                is_first_microbatch,
                skip_fp8_weight_update,
                is_grad_enabled,
                activation_dtype,
                n_head,
                eps,
                in_norm_eps,
                gate_kind,
                gate_act,
                top_m,
                route_tile,
                query_chunk,
                recompute_prefix,
                slim_act,
                need_kv_out,
                param_refs,
                residual_passthrough,
            ) = non_tensor_args

            if ctx is not None:
                ctx.set_materialize_grads(False)

            B, T, C = int(x.size(0)), int(x.size(1)), int(x.size(2))
            M = B * T
            H = int(n_head)
            R = int(w_q_norm.numel())
            L_phys = int(w_qkv_a.size(0))
            L_log = int(getattr(mod_qkv_a, "logical_out_features", L_phys))
            D = 64
            scale = 1.0 / math.sqrt(D)
            if L_phys > L_log:
                _WAVE24_MLA_STATS["padded_qkv_a_hits"] += 1

            fprop_split_acc = (
                recipe.fp8_gemm_fprop.use_split_accumulator
                if hasattr(recipe, "fp8_gemm_fprop")
                else _te_acc_fprop
            )

            use_fp8_qkv_a = q_qkv_a is not None
            use_fp8_q_b = q_q_b is not None
            use_fp8_kv_b = q_kv_b is not None
            use_fp8_o = q_o is not None
            has_in_norm = w_in_norm is not None

            req_x = bool(is_grad_enabled and x.requires_grad)
            req_w_in_norm = bool(is_grad_enabled and w_in_norm is not None and w_in_norm.requires_grad)
            req_w_qkv_a = bool(is_grad_enabled and w_qkv_a.requires_grad)
            req_w_q_norm = bool(is_grad_enabled and w_q_norm.requires_grad)
            req_w_kv_norm = bool(is_grad_enabled and w_kv_norm.requires_grad)
            req_w_q_b = bool(is_grad_enabled and w_q_b.requires_grad)
            req_w_kv_b = bool(is_grad_enabled and w_kv_b.requires_grad)
            req_w_o = bool(is_grad_enabled and w_o.requires_grad)
            needs_dx_qkv_a = bool(req_x or req_w_in_norm)
            is_orig_recomp = bool(
                _te_is_recompute_enabled is not None
                and _te_in_recompute_phase is not None
                and _te_is_recompute_enabled()
                and not _te_in_recompute_phase()
            )

            x2d = _te_cast_if_needed(x.reshape(M, C), activation_dtype).contiguous()
            w_q_norm_c = _te_cast_if_needed(w_q_norm, activation_dtype).contiguous()
            w_kv_norm_c = _te_cast_if_needed(w_kv_norm, activation_dtype).contiguous()

            # -----------------------------------------------------------------
            # 1. Fused ln_1 + qkv_a_proj (TE FP8 or BF16)
            # -----------------------------------------------------------------
            ln1_rstd: torch.Tensor | None = None
            w_in_norm_c: torch.Tensor | None = None
            x_norm_save: torch.Tensor | None = None
            x_norm_scale_inv: torch.Tensor | None = None
            x2d_to_save: torch.Tensor | None = None

            if use_fp8_qkv_a:
                qkv_a_in_q, qkv_a_w_q, _ = q_qkv_a
                w_qkv_a_fp8 = _get_te_quantized_weight(
                    mod_qkv_a,
                    w_qkv_a,
                    qkv_a_w_q,
                    is_first_microbatch=is_first_microbatch,
                    skip_fp8_weight_update=skip_fp8_weight_update,
                    columnwise_usage=bool((is_grad_enabled and needs_dx_qkv_a) or is_orig_recomp),
                    activation_dtype=activation_dtype,
                )
                if has_in_norm:
                    assert w_in_norm is not None
                    w_in_norm_c = _te_cast_if_needed(w_in_norm, activation_dtype).contiguous()
                    qkv_a_in_q.set_usage(rowwise=True, columnwise=False)
                    _, x_norm_fp8, ln1_rstd = gdn2_frontend_rmsnorm_fp8_fwd(
                        x2d,
                        w_in_norm_c,
                        float(in_norm_eps),
                        qkv_a_in_q,
                        need_bf16=False,
                        need_rstd=bool(is_grad_enabled and needs_dx_qkv_a),
                        need_colwise=False,
                    )
                    _WAVE24_MLA_STATS["fp8_in_norm_fwd_hits"] += 1
                    qkv_latent, *_ = _te_general_gemm(
                        w_qkv_a_fp8,
                        x_norm_fp8,
                        out_dtype=activation_dtype,
                        use_split_accumulator=fprop_split_acc,
                    )
                    if is_grad_enabled:
                        if needs_dx_qkv_a:
                            x2d_to_save = x2d
                        if req_w_qkv_a:
                            x_norm_save = getattr(x_norm_fp8, "_data", None)
                            x_norm_scale_inv = getattr(x_norm_fp8, "_scale_inv", None)
                    del x_norm_fp8
                else:
                    qkv_a_in_q.set_usage(rowwise=True, columnwise=False)
                    x_fp8 = qkv_a_in_q(x2d)
                    qkv_latent, *_ = _te_general_gemm(
                        w_qkv_a_fp8,
                        x_fp8,
                        out_dtype=activation_dtype,
                        use_split_accumulator=fprop_split_acc,
                    )
                    if is_grad_enabled and req_w_qkv_a:
                        x_norm_save = getattr(x_fp8, "_data", None)
                        x_norm_scale_inv = getattr(x_fp8, "_scale_inv", None)
                        if x_norm_save is None:
                            x2d_to_save = x2d
                    del x_fp8
                w_qkv_a_save: Any = w_qkv_a_fp8 if (is_grad_enabled and needs_dx_qkv_a) else None
            else:
                if has_in_norm:
                    assert w_in_norm is not None
                    w_in_norm_c = _te_cast_if_needed(w_in_norm, activation_dtype).contiguous()
                    x_norm_bf16, ln1_rstd = _run_mla_rmsnorm_bf16_fwd(
                        x2d, w_in_norm_c, float(in_norm_eps)
                    )
                    qkv_latent = torch.matmul(x_norm_bf16, w_qkv_a.t())
                    if is_grad_enabled:
                        x2d_to_save = x2d
                        x_norm_save = None if slim_act else x_norm_bf16
                    del x_norm_bf16
                else:
                    qkv_latent = torch.matmul(x2d, w_qkv_a.t())
                    if is_grad_enabled and req_w_qkv_a:
                        x2d_to_save = x2d
                w_qkv_a_save = w_qkv_a if (is_grad_enabled and needs_dx_qkv_a) else None

            # -----------------------------------------------------------------
            # 2. Fused Dual-RMSNorm + SM89 Bit-Exact E4M3 Quantization (q_b & kv_b)
            # -----------------------------------------------------------------
            rstd = torch.empty((2, M), device=x2d.device, dtype=torch.float32)
            br = 1 << (R - 1).bit_length()
            kv_out_bf16: torch.Tensor

            if use_fp8_q_b and use_fp8_kv_b:
                q_b_in_q, q_b_w_q, _ = q_q_b
                kv_b_in_q, kv_b_w_q, _ = q_kv_b
                q_b_in_q.set_usage(rowwise=True, columnwise=False)
                kv_b_in_q.set_usage(rowwise=True, columnwise=False)
                q_norm_e4m3 = torch.empty((M, R), device=x2d.device, dtype=torch.float8_e4m3fn)
                kv_norm_e4m3 = torch.empty((M, R), device=x2d.device, dtype=torch.float8_e4m3fn)
                kv_hist_buf = (
                    torch.empty((M, R), device=x2d.device, dtype=activation_dtype)
                    if need_kv_out
                    else torch.empty((1,), device=x2d.device, dtype=activation_dtype)
                )
                q_norm_scale_inv = get_cached_fp8_scale_inv(q_b_in_q.scale, phase="fwd")
                kv_norm_scale_inv = get_cached_fp8_scale_inv(kv_b_in_q.scale, phase="fwd")
                group_m_dual = 8 if M >= 128 else 1
                _mla_dual_rmsnorm_fp8_fwd_kernel[(triton.cdiv(M, group_m_dual), 2)](
                    qkv_latent,
                    w_q_norm_c,
                    w_kv_norm_c,
                    q_b_in_q.scale,
                    q_b_in_q.amax.view(torch.int32),
                    kv_b_in_q.scale,
                    kv_b_in_q.amax.view(torch.int32),
                    q_norm_e4m3.view(torch.uint8),
                    kv_norm_e4m3.view(torch.uint8),
                    kv_hist_buf,
                    rstd,
                    M,
                    R=R,
                    L=L_phys,
                    EPS=float(eps),
                    GROUP_M=group_m_dual,
                    BR=br,
                    SAVE_KV_BF16=bool(need_kv_out),
                    num_warps=4,
                )
                _WAVE24_MLA_STATS["fp8_dual_norm_fwd_hits"] += 1

                q_norm_fp8 = _wrap_fp8_storage(
                    q_norm_e4m3, None, q_b_in_q, q_norm_scale_inv, q_b_in_q.dtype
                )
                kv_norm_fp8 = _wrap_fp8_storage(
                    kv_norm_e4m3, None, kv_b_in_q, kv_norm_scale_inv, kv_b_in_q.dtype
                )
                w_q_b_fp8 = _get_te_quantized_weight(
                    mod_q_b,
                    w_q_b,
                    q_b_w_q,
                    is_first_microbatch=is_first_microbatch,
                    skip_fp8_weight_update=skip_fp8_weight_update,
                    columnwise_usage=bool(is_grad_enabled or is_orig_recomp),
                    activation_dtype=activation_dtype,
                )
                w_kv_b_fp8 = _get_te_quantized_weight(
                    mod_kv_b,
                    w_kv_b,
                    kv_b_w_q,
                    is_first_microbatch=is_first_microbatch,
                    skip_fp8_weight_update=skip_fp8_weight_update,
                    columnwise_usage=bool(is_grad_enabled or is_orig_recomp),
                    activation_dtype=activation_dtype,
                )
                q_proj_2d, *_ = _te_general_gemm(
                    w_q_b_fp8,
                    q_norm_fp8,
                    out_dtype=activation_dtype,
                    use_split_accumulator=fprop_split_acc,
                )
                kv_proj_2d, *_ = _te_general_gemm(
                    w_kv_b_fp8,
                    kv_norm_fp8,
                    out_dtype=activation_dtype,
                    use_split_accumulator=fprop_split_acc,
                )
                q_bshd = q_proj_2d.view(B, T, H, D)
                kv_bshd = kv_proj_2d.view(B, T, H, 112)
                del q_norm_fp8, kv_norm_fp8

                q_norm_save: torch.Tensor | None = (
                    q_norm_e4m3.view(torch.uint8) if (is_grad_enabled and req_w_q_b) else None
                )
                kv_norm_save: torch.Tensor | None = (
                    kv_norm_e4m3.view(torch.uint8) if (is_grad_enabled and req_w_kv_b) else None
                )
                w_q_b_save: Any = w_q_b_fp8 if is_grad_enabled else None
                w_kv_b_save: Any = w_kv_b_fp8 if is_grad_enabled else None
                kv_out_bf16 = (
                    kv_hist_buf.detach().view(B, T, R)
                    if need_kv_out
                    else torch.empty((B, 0, R), device=x2d.device, dtype=activation_dtype)
                )
            else:
                q_norm_bf16 = torch.empty((M, R), device=x2d.device, dtype=activation_dtype)
                kv_norm_bf16 = torch.empty((M, R), device=x2d.device, dtype=activation_dtype)
                _mla_dual_rmsnorm_fwd_kernel[(triton.cdiv(M, 4), 2)](
                    qkv_latent,
                    w_q_norm_c,
                    w_kv_norm_c,
                    q_norm_bf16,
                    kv_norm_bf16,
                    rstd,
                    M,
                    R=R,
                    L=L_phys,
                    EPS=float(eps),
                    BM=4,
                    BR=br,
                    num_warps=4,
                )
                if use_fp8_q_b:
                    q_b_in_q, q_b_w_q, _ = q_q_b
                    q_b_in_q.set_usage(rowwise=True, columnwise=False)
                    q_n_fp8 = q_b_in_q(q_norm_bf16)
                    w_q_b_fp8 = _get_te_quantized_weight(
                        mod_q_b,
                        w_q_b,
                        q_b_w_q,
                        is_first_microbatch=is_first_microbatch,
                        skip_fp8_weight_update=skip_fp8_weight_update,
                        columnwise_usage=bool(is_grad_enabled or is_orig_recomp),
                        activation_dtype=activation_dtype,
                    )
                    q_proj_2d, *_ = _te_general_gemm(
                        w_q_b_fp8,
                        q_n_fp8,
                        out_dtype=activation_dtype,
                        use_split_accumulator=fprop_split_acc,
                    )
                    q_bshd = q_proj_2d.view(B, T, H, D)
                    q_norm_save = getattr(q_n_fp8, "_data", None) if (is_grad_enabled and req_w_q_b) else None
                    q_norm_scale_inv = getattr(q_n_fp8, "_scale_inv", None)
                    w_q_b_save = w_q_b_fp8 if is_grad_enabled else None
                    del q_n_fp8
                else:
                    q_bshd = torch.matmul(q_norm_bf16, w_q_b.t()).view(B, T, H, D)
                    q_norm_save = q_norm_bf16 if (is_grad_enabled and req_w_q_b) else None
                    q_norm_scale_inv = None
                    w_q_b_save = w_q_b if is_grad_enabled else None

                if use_fp8_kv_b:
                    kv_b_in_q, kv_b_w_q, _ = q_kv_b
                    kv_b_in_q.set_usage(rowwise=True, columnwise=False)
                    kv_n_fp8 = kv_b_in_q(kv_norm_bf16)
                    w_kv_b_fp8 = _get_te_quantized_weight(
                        mod_kv_b,
                        w_kv_b,
                        kv_b_w_q,
                        is_first_microbatch=is_first_microbatch,
                        skip_fp8_weight_update=skip_fp8_weight_update,
                        columnwise_usage=bool(is_grad_enabled or is_orig_recomp),
                        activation_dtype=activation_dtype,
                    )
                    kv_proj_2d, *_ = _te_general_gemm(
                        w_kv_b_fp8,
                        kv_n_fp8,
                        out_dtype=activation_dtype,
                        use_split_accumulator=fprop_split_acc,
                    )
                    kv_bshd = kv_proj_2d.view(B, T, H, 112)
                    kv_norm_save = getattr(kv_n_fp8, "_data", None) if (is_grad_enabled and req_w_kv_b) else None
                    kv_norm_scale_inv = getattr(kv_n_fp8, "_scale_inv", None)
                    w_kv_b_save = w_kv_b_fp8 if is_grad_enabled else None
                    del kv_n_fp8
                else:
                    kv_bshd = torch.matmul(kv_norm_bf16, w_kv_b.t()).view(B, T, H, 112)
                    kv_norm_save = kv_norm_bf16 if (is_grad_enabled and req_w_kv_b) else None
                    kv_norm_scale_inv = None
                    w_kv_b_save = w_kv_b if is_grad_enabled else None

                kv_out_bf16 = (
                    kv_norm_bf16.detach().view(B, T, R)
                    if need_kv_out
                    else torch.empty((B, 0, R), device=x2d.device, dtype=activation_dtype)
                )

            # -----------------------------------------------------------------
            # 3. Optional sparse remote routing + true-skip prefix expansion
            # -----------------------------------------------------------------
            has_remote = prefix_c is not None and prefix_r is not None
            routes = None
            active_mask = None
            prefix_k = None
            prefix_v = None
            if has_remote:
                assert prefix_c is not None and prefix_r is not None
                routes, active_mask = _build_remote_routes_and_active_mask_bshd(
                    q_bshd,
                    prefix_c,
                    prefix_r,
                    w_kv_b,
                    n_head=H,
                    qk_nope_head_dim=48,
                    v_head_dim=D,
                    block_size=64,
                    top_m=top_m,
                    route_tile=route_tile,
                    query_chunk=query_chunk,
                )
                num_remote_blocks = prefix_c.size(1) // 64
                use_active_skip = num_remote_blocks > int(top_m)
                prefix_k, prefix_v = expand_mla_prefix(
                    prefix_c,
                    prefix_r,
                    w_kv_b,
                    n_head=H,
                    qk_nope_head_dim=48,
                    v_head_dim=D,
                    active_block_mask=active_mask if use_active_skip else None,
                )
                if use_active_skip:
                    _MLA_PIPELINE_STATS["active_block_skip_calls"] += 1

            # -----------------------------------------------------------------
            # 4. Single-pass BSHD Landmark Attention Fwd (slim_act drops k_bhtd!)
            # -----------------------------------------------------------------
            out_bshd, lse_buf, k_bhtd_save = _run_mla_attention_fwd(
                q_bshd,
                kv_bshd,
                qkv_latent,
                prefix_k,
                prefix_v,
                routes,
                H=H,
                R=R,
                L_phys=L_phys,
                scale=scale,
                has_remote=has_remote,
                top_m=top_m,
                slim_act=bool(slim_act),
                active_mask=active_mask if (has_remote and use_active_skip) else None,
            )

            # -----------------------------------------------------------------
            # 5. Fused Strided Gate + SM89 E4M3 Quant + o_proj GEMM
            # -----------------------------------------------------------------
            gate_off = 2 * R + 16
            gate_slice = qkv_latent[:, gate_off:L_log]
            if gate_kind == 0:
                gate_view = gate_slice.view(B, T, H, 1)
            elif gate_kind == 1:
                gate_view = gate_slice.view(B, T, 1, 1)
            elif gate_kind == 2:
                gate_view = gate_slice.view(B, T, H, D)
            else:
                gate_view = gate_slice.view(B, T, 1, D)

            if use_fp8_o:
                o_in_q, o_w_q, _ = q_o
                o_in_q.set_usage(rowwise=True, columnwise=False)
                o_in_scale_inv = get_cached_fp8_scale_inv(o_in_q.scale, phase="fwd")
                gated_e4m3 = launch_strided_gate_fp8_fwd(
                    out_bshd,
                    gate_view,
                    o_in_q.scale,
                    o_in_q.amax.view(torch.int32),
                    kind=int(gate_kind),
                    activation=str(gate_act),
                )
                _WAVE24_MLA_STATS["fp8_gate_fwd_hits"] += 1
                gated_fp8 = _wrap_fp8_storage(
                    gated_e4m3, None, o_in_q, o_in_scale_inv, o_in_q.dtype
                )
                w_o_fp8 = _get_te_quantized_weight(
                    mod_o,
                    w_o,
                    o_w_q,
                    is_first_microbatch=is_first_microbatch,
                    skip_fp8_weight_update=skip_fp8_weight_update,
                    columnwise_usage=bool(is_grad_enabled or is_orig_recomp),
                    activation_dtype=activation_dtype,
                )
                y_out_2d, *_ = _te_general_gemm(
                    w_o_fp8,
                    gated_fp8,
                    out_dtype=activation_dtype,
                    use_split_accumulator=fprop_split_acc,
                )
                y_out = _te_cast_if_needed(y_out_2d, x.dtype).view(B, T, C)
                del gated_fp8, gated_e4m3
                w_o_save: Any = w_o_fp8 if is_grad_enabled else None
            else:
                gated_2d = launch_strided_gate_fwd(
                    out_bshd, gate_view, kind=int(gate_kind), activation=str(gate_act)
                )
                y_out = torch.matmul(gated_2d, w_o.contiguous().t()).view(B, T, C)
                del gated_2d
                w_o_save = w_o.contiguous() if is_grad_enabled else None

            if has_remote:
                _MLA_PIPELINE_STATS["remote_fused_hits"] += 1
                if recompute_prefix:
                    _MLA_PIPELINE_STATS["prefix_recompute_hits"] += 1
                else:
                    _MLA_PIPELINE_STATS["prefix_cached_hits"] += 1
            else:
                _MLA_PIPELINE_STATS["local_fused_hits"] += 1
            _WAVE24_MLA_STATS["fp8_fused_fwd_hits"] += 1

            k_rope_view = qkv_latent[:, 2 * R : 2 * R + 16].detach().view(B, T, 1, 16)

            if is_grad_enabled and ctx is not None:
                tensors_to_save, tensor_objects = _te_prepare_for_saving(
                    x2d_to_save,
                    ln1_rstd,
                    w_in_norm_c,
                    x_norm_save,
                    x_norm_scale_inv,
                    w_qkv_a_save,
                    w_q_norm_c,
                    w_kv_norm_c,
                    w_q_b_save,
                    w_kv_b_save,
                    w_kv_b if (has_remote and recompute_prefix) else None,
                    w_o_save,
                    qkv_latent,
                    q_norm_save,
                    q_norm_scale_inv,
                    kv_norm_save,
                    kv_norm_scale_inv,
                    rstd,
                    q_bshd,
                    k_bhtd_save,
                    kv_bshd,
                    out_bshd,
                    lse_buf,
                    routes if has_remote else None,
                    active_mask if (has_remote and recompute_prefix) else (prefix_k if has_remote else None),
                    prefix_c.detach() if (has_remote and recompute_prefix) else (prefix_v if has_remote else None),
                    prefix_r.detach() if (has_remote and recompute_prefix) else None,
                )
                ctx.save_for_backward(*tensors_to_save)
                ctx.tensor_objects = tensor_objects
                ctx.meta = (
                    B, T, C, H, R, L_phys, L_log,
                    float(eps), int(gate_kind), str(gate_act),
                    bool(has_remote), int(top_m), bool(recompute_prefix),
                    bool(has_in_norm), bool(slim_act),
                    bool(use_fp8_qkv_a), bool(use_fp8_q_b), bool(use_fp8_kv_b), bool(use_fp8_o),
                    req_x, req_w_in_norm, req_w_qkv_a, req_w_q_norm, req_w_kv_norm,
                    req_w_q_b, req_w_kv_b, req_w_o,
                )
                ctx.x_dtype = x.dtype
                ctx.activation_dtype = activation_dtype
                ctx.w_dtypes = (
                    w_in_norm.dtype if w_in_norm is not None else None,
                    w_qkv_a.dtype,
                    w_q_norm.dtype,
                    w_kv_norm.dtype,
                    w_q_b.dtype,
                    w_kv_b.dtype,
                    w_o.dtype,
                )
                ctx.param_refs = param_refs
                ctx.quantizers = (q_qkv_a, q_q_b, q_kv_b, q_o)
                ctx.recipe = recipe

                ctx.reduce_and_update_bwd_fp8_tensors = False
                if _te_requires_grad(
                    *(
                        t
                        for t in (x, w_in_norm, w_qkv_a, w_q_norm, w_kv_norm, w_q_b, w_kv_b, w_o)
                        if t is not None
                    )
                ):
                    _first_fp8_module = _te_FP8GlobalStateManager.IS_FIRST_FP8_MODULE
                    ctx.reduce_and_update_bwd_fp8_tensors = (
                        _te_FP8GlobalStateManager.is_first_fp8_module()
                    )
                    if _te_in_recompute_phase():
                        _te_FP8GlobalStateManager.IS_FIRST_FP8_MODULE = _first_fp8_module

                ctx.mark_non_differentiable(kv_out_bf16, k_rope_view)
                ctx.residual_passthrough = bool(residual_passthrough)

            if residual_passthrough:
                return y_out, kv_out_bf16, k_rope_view, x.view_as(x)
            return y_out, kv_out_bf16, k_rope_view

        @staticmethod
        def backward(ctx, *grad_outputs):
            if ctx.residual_passthrough:
                grad_y, _grad_kv_norm_unused, _grad_kr_unused, dres = grad_outputs
            else:
                grad_y, _grad_kv_norm_unused, _grad_kr_unused = grad_outputs
                dres = None
            restored = _te_restore_from_saved(ctx.tensor_objects, ctx.saved_tensors)
            ctx.tensor_objects = None
            if grad_y is None:
                return (dres,) + (None,) * 10

            from speed.fp8.compressed_mlp import bf16_mm_wgrad_inplace_or_return

            (
                x2d,
                ln1_rstd,
                w_in_norm_c,
                x_norm_save,
                x_norm_scale_inv,
                w_qkv_a_saved,
                w_q_norm_c,
                w_kv_norm_c,
                w_q_b_saved,
                w_kv_b_saved,
                w_kv_b_bf16_recomp,
                w_o_saved,
                qkv_latent,
                q_norm_save,
                q_norm_scale_inv,
                kv_norm_save,
                kv_norm_scale_inv,
                rstd,
                q_bshd,
                k_bhtd_saved,
                kv_bshd,
                out_bshd,
                lse_buf,
                routes,
                rem_a,
                rem_b,
                rem_c,
            ) = restored

            (
                B, T, C, H, R, L_phys, L_log,
                eps, gate_kind, gate_act,
                has_remote, top_m, recompute_prefix,
                has_in_norm, slim_act,
                use_fp8_qkv_a, use_fp8_q_b, use_fp8_kv_b, use_fp8_o,
                req_x, req_w_in_norm, req_w_qkv_a, req_w_q_norm, req_w_kv_norm,
                req_w_q_b, req_w_kv_b, req_w_o,
            ) = ctx.meta
            p_in_norm, p_qkv_a, p_q_norm, p_kv_norm, p_q_b, p_kv_b, p_o = ctx.param_refs
            w_in_norm_dt, w_qkv_a_dt, _, _, w_q_b_dt, w_kv_b_dt, w_o_dt = ctx.w_dtypes
            q_qkv_a, q_q_b, q_kv_b, q_o = ctx.quantizers
            recipe = ctx.recipe
            act_dtype = ctx.activation_dtype
            device = grad_y.device
            M = B * T
            D = 64
            scale = 1.0 / math.sqrt(D)

            dgrad_split_acc = (
                recipe.fp8_gemm_dgrad.use_split_accumulator
                if hasattr(recipe, "fp8_gemm_dgrad")
                else _te_acc_dgrad
            )
            wgrad_split_acc = (
                recipe.fp8_gemm_wgrad.use_split_accumulator
                if hasattr(recipe, "fp8_gemm_wgrad")
                else _te_acc_wgrad
            )

            prefix_k = None
            prefix_v = None
            bwd_active_mask = None
            if has_remote:
                if recompute_prefix:
                    active_mask, prefix_c, prefix_r = rem_a, rem_b, rem_c
                    use_active_skip = (prefix_c.size(1) // 64) > int(top_m)
                    bwd_active_mask = active_mask if use_active_skip else None
                    prefix_k, prefix_v = expand_mla_prefix(
                        prefix_c,
                        prefix_r,
                        w_kv_b_bf16_recomp,
                        n_head=H,
                        qk_nope_head_dim=48,
                        v_head_dim=D,
                        active_block_mask=bwd_active_mask,
                    )
                else:
                    prefix_k, prefix_v = rem_a, rem_b

            # Pre-allocate SINGLE dqkv_latent [M, L_phys] buffer
            dqkv_latent = torch.empty((M, L_phys), device=device, dtype=act_dtype)

            # -----------------------------------------------------------------
            # 1-3. o_proj dgrad + Fused Gate Bwd (colwise FP8) + o_proj wgrad
            # -----------------------------------------------------------------
            go = _te_cast_if_needed(grad_y.reshape(M, C), act_dtype).contiguous()
            gate_off = 2 * R + 16
            gate_slice = qkv_latent[:, gate_off:L_log]
            dgate_slice = dqkv_latent[:, gate_off:L_log]
            if gate_kind == 0:
                gate_view = gate_slice.view(B, T, H, 1)
                dgate_view = dgate_slice.view(B, T, H, 1)
            elif gate_kind == 1:
                gate_view = gate_slice.view(B, T, 1, 1)
                dgate_view = None
            elif gate_kind == 2:
                gate_view = gate_slice.view(B, T, H, D)
                dgate_view = dgate_slice.view(B, T, H, D)
            else:
                gate_view = gate_slice.view(B, T, 1, D)
                dgate_view = None

            from .sm120_fp8_attn import parse_mla_sm120_fp8_attn_env

            sm120_bwd_cfg = parse_mla_sm120_fp8_attn_env()
            emit_do_fp8 = bool(
                sm120_bwd_cfg.bwd_enabled
                and out_bshd.is_cuda
                and torch.cuda.get_device_capability(device) >= (12, 0)
                and (T % 64) == 0
                and D == 64
            )
            do_fp8_buf = (
                torch.empty((B, H, T, D), device=device, dtype=torch.uint8) if emit_do_fp8 else None
            )
            scale_do_buf = (
                torch.empty((B * H, T), device=device, dtype=torch.float32) if emit_do_fp8 else None
            )
            delta_fp8_buf = (
                torch.empty((B * H, T), device=device, dtype=torch.float32) if emit_do_fp8 else None
            )

            do_bhtd = torch.empty((B, H, T, D), device=device, dtype=act_dtype)
            dw_o = None
            if use_fp8_o:
                o_in_q, _, o_go_q = q_o
                go_fp8 = _quantize_te_grad(go, o_go_q, need_wgrad=req_w_o)
                if isinstance(go_fp8, _te_QuantizedTensorStorage):
                    go_fp8.update_usage(rowwise_usage=True)
                if isinstance(w_o_saved, _te_QuantizedTensorStorage):
                    w_o_saved.update_usage(columnwise_usage=True)
                grad_gated, *_ = _te_general_gemm(
                    w_o_saved,
                    go_fp8,
                    layout="NN",
                    grad=True,
                    out_dtype=act_dtype,
                    use_split_accumulator=dgrad_split_acc,
                )
                o_in_scale = o_in_q.scale
                o_in_scale_inv = get_cached_fp8_scale_inv(o_in_scale, phase="fwd")
                gated_col_e4m3, _do_view, dgate_ret, delta_buf = launch_strided_gate_bwd(
                    out_bshd,
                    grad_gated,
                    gate_view,
                    kind=gate_kind,
                    activation=gate_act,
                    grad_y_out=do_bhtd.transpose(1, 2),
                    grad_gate_out=dgate_view,
                    compute_delta=True,
                    fp8_scale=o_in_scale,
                    do_fp8_out=do_fp8_buf,
                    scale_do_out=scale_do_buf,
                    delta_fp8_out=delta_fp8_buf,
                    do_fp8_max_val=sm120_bwd_cfg.qkv_max_val,
                )
                _WAVE24_MLA_STATS["fp8_gate_bwd_col_hits"] += 1
                _MLA_PIPELINE_STATS["free_do_bhtd_hits"] += 1
                if dgate_view is None:
                    dgate_slice.copy_(dgate_ret.reshape(M, -1))
                if req_w_o:
                    gated_col_wrap = _wrap_fp8_storage(
                        None, gated_col_e4m3, o_in_q, o_in_scale_inv, o_in_q.dtype
                    )
                    if isinstance(go_fp8, _te_QuantizedTensorStorage):
                        go_fp8.update_usage(columnwise_usage=True)
                    dw_o = te_gemm_wgrad_inplace_or_return(
                        gated_col_wrap,
                        go_fp8,
                        p_o,
                        act_dtype=act_dtype,
                        w_dtype=w_o_dt,
                        split_acc=wgrad_split_acc,
                    )
                    del gated_col_wrap
                del gated_col_e4m3, go_fp8, grad_gated
            else:
                grad_gated = torch.matmul(go, w_o_saved)
                gated_2d, _do_view, dgate_ret, delta_buf = launch_strided_gate_bwd(
                    out_bshd,
                    grad_gated,
                    gate_view,
                    kind=gate_kind,
                    activation=gate_act,
                    grad_y_out=do_bhtd.transpose(1, 2),
                    grad_gate_out=dgate_view,
                    compute_delta=True,
                    do_fp8_out=do_fp8_buf,
                    scale_do_out=scale_do_buf,
                    delta_fp8_out=delta_fp8_buf,
                    do_fp8_max_val=sm120_bwd_cfg.qkv_max_val,
                )
                _MLA_PIPELINE_STATS["free_do_bhtd_hits"] += 1
                if dgate_view is None:
                    dgate_slice.copy_(dgate_ret.reshape(M, -1))
                if req_w_o:
                    dw_o = bf16_mm_wgrad_inplace_or_return(
                        go.t(), gated_2d, p_o, out_dtype=w_o_dt
                    )
                del gated_2d, grad_gated

            # -----------------------------------------------------------------
            # 4-5. Landmark Attention Backward (SM120a TMA FP8 or split Triton)
            # -----------------------------------------------------------------
            dq_bshd, dkv_bshd, dkr_partial = _run_mla_attention_bwd(
                q_bshd,
                kv_bshd,
                qkv_latent,
                k_bhtd_saved,
                do_bhtd,
                lse_buf,
                delta_buf,
                prefix_k,
                prefix_v,
                routes,
                H=H,
                R=R,
                L_phys=L_phys,
                scale=scale,
                has_remote=has_remote,
                top_m=top_m,
                out_bshd=out_bshd,
                active_mask=bwd_active_mask,
                do_fp8=do_fp8_buf,
                scale_do=scale_do_buf,
                delta_fp8=delta_fp8_buf,
            )
            del do_bhtd, delta_buf, do_fp8_buf, scale_do_buf, delta_fp8_buf

            # -----------------------------------------------------------------
            # 6. q_b_proj & kv_b_proj backward GEMMs (lazy 1-byte E4M3 transpose!)
            # -----------------------------------------------------------------
            dq_2d = dq_bshd.view(M, H * D)
            dkv_2d = dkv_bshd.view(M, H * 112)
            dw_q_b = None
            dw_kv_b = None

            if use_fp8_q_b:
                q_b_in_q, _, q_b_go_q = q_q_b
                dq_fp8 = _quantize_te_grad(dq_2d, q_b_go_q, need_wgrad=req_w_q_b)
                if isinstance(dq_fp8, _te_QuantizedTensorStorage):
                    dq_fp8.update_usage(rowwise_usage=True)
                if isinstance(w_q_b_saved, _te_QuantizedTensorStorage):
                    w_q_b_saved.update_usage(columnwise_usage=True)
                dq_norm, *_ = _te_general_gemm(
                    w_q_b_saved,
                    dq_fp8,
                    layout="NN",
                    grad=True,
                    out_dtype=act_dtype,
                    use_split_accumulator=dgrad_split_acc,
                )
                if req_w_q_b and q_norm_save is not None:
                    q_norm_col = _transpose_e4m3_2d(q_norm_save)
                    q_norm_col_wrap = _wrap_fp8_storage(
                        None, q_norm_col, q_b_in_q, q_norm_scale_inv, q_b_in_q.dtype
                    )
                    if isinstance(dq_fp8, _te_QuantizedTensorStorage):
                        dq_fp8.update_usage(columnwise_usage=True)
                    dw_q_b = te_gemm_wgrad_inplace_or_return(
                        q_norm_col_wrap,
                        dq_fp8,
                        p_q_b,
                        act_dtype=act_dtype,
                        w_dtype=w_q_b_dt,
                        split_acc=wgrad_split_acc,
                    )
                    del q_norm_col_wrap, q_norm_col
                del dq_fp8
            else:
                dq_norm = torch.matmul(dq_2d, w_q_b_saved)
                if req_w_q_b and q_norm_save is not None:
                    dw_q_b = bf16_mm_wgrad_inplace_or_return(
                        dq_2d.t(), q_norm_save, p_q_b, out_dtype=w_q_b_dt
                    )

            if use_fp8_kv_b:
                kv_b_in_q, _, kv_b_go_q = q_kv_b
                dkv_fp8 = _quantize_te_grad(dkv_2d, kv_b_go_q, need_wgrad=req_w_kv_b)
                if isinstance(dkv_fp8, _te_QuantizedTensorStorage):
                    dkv_fp8.update_usage(rowwise_usage=True)
                if isinstance(w_kv_b_saved, _te_QuantizedTensorStorage):
                    w_kv_b_saved.update_usage(columnwise_usage=True)
                dkv_norm, *_ = _te_general_gemm(
                    w_kv_b_saved,
                    dkv_fp8,
                    layout="NN",
                    grad=True,
                    out_dtype=act_dtype,
                    use_split_accumulator=dgrad_split_acc,
                )
                if req_w_kv_b and kv_norm_save is not None:
                    kv_norm_col = _transpose_e4m3_2d(kv_norm_save)
                    kv_norm_col_wrap = _wrap_fp8_storage(
                        None, kv_norm_col, kv_b_in_q, kv_norm_scale_inv, kv_b_in_q.dtype
                    )
                    if isinstance(dkv_fp8, _te_QuantizedTensorStorage):
                        dkv_fp8.update_usage(columnwise_usage=True)
                    dw_kv_b = te_gemm_wgrad_inplace_or_return(
                        kv_norm_col_wrap,
                        dkv_fp8,
                        p_kv_b,
                        act_dtype=act_dtype,
                        w_dtype=w_kv_b_dt,
                        split_acc=wgrad_split_acc,
                    )
                    del kv_norm_col_wrap, kv_norm_col
                del dkv_fp8
            else:
                dkv_norm = torch.matmul(dkv_2d, w_kv_b_saved)
                if req_w_kv_b and kv_norm_save is not None:
                    dw_kv_b = bf16_mm_wgrad_inplace_or_return(
                        dkv_2d.t(), kv_norm_save, p_kv_b, out_dtype=w_kv_b_dt
                    )
            del dq_bshd, dkv_bshd, dq_2d, dkv_2d

            # -----------------------------------------------------------------
            # 7. Unified Dual-RMSNorm + dK_rope Bwd into dqkv_latent[:, 0:2R+16]
            # -----------------------------------------------------------------
            dw_q_ret, dw_kv_ret = _run_mla_dual_norm_krope_bwd(
                qkv_latent,
                w_q_norm_c,
                w_kv_norm_c,
                dq_norm,
                dkv_norm,
                rstd,
                dkr_partial,
                dqkv_latent,
                p_q_norm if req_w_q_norm else None,
                p_kv_norm if req_w_kv_norm else None,
                M=M,
                T=T,
                H=H,
                R=R,
                L_phys=L_phys,
            )
            if not req_w_q_norm:
                dw_q_ret = None
            if not req_w_kv_norm:
                dw_kv_ret = None
            del dq_norm, dkv_norm, dkr_partial

            # -----------------------------------------------------------------
            # 8. qkv_a_proj backward (+ PaddedTEManagedLinear NaN-safe zeroing!)
            #    + optional fused ln_1 backward
            # -----------------------------------------------------------------
            if L_phys > L_log:
                # CRITICAL: explicitly zero padded tail columns BEFORE TE grad quantizer
                # so CUDA allocator NaN poisoning never leaks into amax, dx, or dw_qkv_a!
                dqkv_latent[:, L_log:].zero_()

            needs_dx_qkv_a = bool(req_x or req_w_in_norm)
            dx_norm: torch.Tensor | None = None
            dw_qkv_a: torch.Tensor | None = None

            if use_fp8_qkv_a:
                qkv_a_in_q, _, qkv_a_go_q = q_qkv_a
                dqkv_fp8 = _quantize_te_grad(dqkv_latent, qkv_a_go_q, need_wgrad=req_w_qkv_a)
                if needs_dx_qkv_a and w_qkv_a_saved is not None:
                    if isinstance(dqkv_fp8, _te_QuantizedTensorStorage):
                        dqkv_fp8.update_usage(rowwise_usage=True)
                    if isinstance(w_qkv_a_saved, _te_QuantizedTensorStorage):
                        w_qkv_a_saved.update_usage(columnwise_usage=True)
                    dx_norm, *_ = _te_general_gemm(
                        w_qkv_a_saved,
                        dqkv_fp8,
                        layout="NN",
                        grad=True,
                        out_dtype=act_dtype,
                        use_split_accumulator=dgrad_split_acc,
                    )
                if req_w_qkv_a:
                    if x_norm_save is not None:
                        x_norm_col = _transpose_e4m3_2d(x_norm_save)
                        x_norm_col_wrap = _wrap_fp8_storage(
                            None, x_norm_col, qkv_a_in_q, x_norm_scale_inv, qkv_a_in_q.dtype
                        )
                        if isinstance(dqkv_fp8, _te_QuantizedTensorStorage):
                            dqkv_fp8.update_usage(columnwise_usage=True)
                        dw_qkv_a = te_gemm_wgrad_inplace_or_return(
                            x_norm_col_wrap,
                            dqkv_fp8,
                            p_qkv_a,
                            act_dtype=act_dtype,
                            w_dtype=w_qkv_a_dt,
                            split_acc=wgrad_split_acc,
                        )
                        del x_norm_col_wrap, x_norm_col
                    elif x2d is not None:
                        qkv_a_in_q.set_usage(rowwise=False, columnwise=True)
                        x_col_fp8 = qkv_a_in_q(x2d)
                        if isinstance(dqkv_fp8, _te_QuantizedTensorStorage):
                            dqkv_fp8.update_usage(columnwise_usage=True)
                        dw_qkv_a = te_gemm_wgrad_inplace_or_return(
                            x_col_fp8,
                            dqkv_fp8,
                            p_qkv_a,
                            act_dtype=act_dtype,
                            w_dtype=w_qkv_a_dt,
                            split_acc=wgrad_split_acc,
                        )
                        del x_col_fp8
                del dqkv_fp8
                if L_phys > L_log:
                    if dw_qkv_a is not None:
                        dw_qkv_a[L_log:].zero_()
                    elif p_qkv_a is not None and p_qkv_a.grad is not None:
                        p_qkv_a.grad[L_log:].zero_()
            else:
                if needs_dx_qkv_a and w_qkv_a_saved is not None:
                    dx_norm = torch.matmul(dqkv_latent, w_qkv_a_saved)
                if req_w_qkv_a:
                    if has_in_norm:
                        x_norm_for_wgrad = (
                            x_norm_save
                            if x_norm_save is not None
                            else _recompute_mla_rmsnorm_bf16(x2d, w_in_norm_c, ln1_rstd)
                        )
                    else:
                        x_norm_for_wgrad = x2d
                    dw_qkv_a = bf16_mm_wgrad_inplace_or_return(
                        dqkv_latent.t(), x_norm_for_wgrad, p_qkv_a, out_dtype=w_qkv_a_dt
                    )
                    if has_in_norm and x_norm_save is None:
                        del x_norm_for_wgrad
            del dqkv_latent

            dx: torch.Tensor | None = None
            dw_in_norm: torch.Tensor | None = None
            dres_used = False
            if has_in_norm:
                if needs_dx_qkv_a and dx_norm is not None:
                    dres_2d = (
                        _te_cast_if_needed(dres.reshape(M, C), act_dtype)
                        if (dres is not None and req_x)
                        else None
                    )
                    dx_2d, dw_in_norm = gdn2_frontend_rmsnorm_bwd(
                        dx_norm,
                        x2d,
                        w_in_norm_c,
                        ln1_rstd,
                        ln_weight_param=p_in_norm,
                        ln_w_dtype=w_in_norm_dt,
                        requires_dgrad=req_x,
                        requires_ln_wgrad=req_w_in_norm,
                        dx_residual=dres_2d,
                        record_stats=False,
                    )
                    if dres_2d is not None:
                        dres_used = True
                        from speed.model.residual_passthrough import record_residual_bwd_fused

                        record_residual_bwd_fused()
                    if req_x and dx_2d is not None:
                        dx = _te_cast_if_needed(dx_2d, ctx.x_dtype).view(B, T, C)
                    if use_fp8_qkv_a:
                        _WAVE24_MLA_STATS["fp8_in_norm_bwd_hits"] += 1
                    else:
                        _WAVE24_MLA_STATS["bf16_in_norm_bwd_hits"] += 1
            elif req_x and dx_norm is not None:
                dx = _te_cast_if_needed(dx_norm, ctx.x_dtype).view(B, T, C)

            if dres is not None and not dres_used and req_x:
                dres_cast = _te_cast_if_needed(dres, ctx.x_dtype).view(B, T, C)
                dx = dres_cast if dx is None else (dx + dres_cast)

            _WAVE24_MLA_STATS["fp8_fused_bwd_hits"] += 1

            if ctx.reduce_and_update_bwd_fp8_tensors and not _te_is_graph_capturing():
                _te_FP8GlobalStateManager.reduce_and_update_fp8_tensors(forward=False)

            return (
                dx,
                dw_in_norm,
                dw_qkv_a,
                dw_q_ret,
                dw_kv_ret,
                dw_q_b,
                dw_kv_b,
                dw_o,
                None,
                None,
                None,
            )



else:
    _FusedNoPEMLAFP8Func = None  # type: ignore[assignment]
