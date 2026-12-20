"""BF16 end-to-end zero-copy BSHD NoPE-Landmark MLA autograd Function."""

from __future__ import annotations

import math
from typing import Any

import torch

from speed.common_wgrad import bf16_mm_wgrad_inplace_or_return
from speed.fp8.norm_fp8 import gdn2_frontend_rmsnorm_bwd
from speed.landmark.mla_prefix import expand_mla_k_only, expand_mla_prefix

from .gating import (
    _fused_gate_linear_fwd_kernel,
    _resolve_gate_o_mode,
    launch_strided_gate_bwd,
    launch_strided_gate_fwd,
)
from .kernels_bshd import (
    _HAS_TRITON,
    _MLA_PIPELINE_STATS,
    _WAVE24_MLA_STATS,
    _build_remote_routes_and_active_mask_bshd,
    _mla_dual_rmsnorm_fwd_kernel,
    _mla_pack_k_bhtd_fwd_kernel,
    _recompute_mla_rmsnorm_bf16,
    _run_mla_attention_bwd,
    _run_mla_attention_fwd,
    _run_mla_dual_norm_krope_bwd,
    _run_mla_rmsnorm_bf16_fwd,
    triton,
)


class _FusedNoPEMLAFunc(torch.autograd.Function):
    """End-to-end zero-copy BSHD NoPE-Landmark MLA forward + backward autograd Function (BF16)."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_qkv_a: torch.Tensor,
        w_q_norm: torch.Tensor,
        w_kv_norm: torch.Tensor,
        w_q_b: torch.Tensor,
        w_kv_b: torch.Tensor,
        w_o: torch.Tensor,
        prefix_c: torch.Tensor | None,
        prefix_r: torch.Tensor | None,
        n_head: int,
        eps: float,
        gate_kind: int,
        gate_act: str,
        top_m: int,
        route_tile: int,
        query_chunk: int,
        recompute_prefix: bool,
        param_refs: tuple[Any, ...] | None = None,
        w_in_norm: torch.Tensor | None = None,
        in_norm_eps: float = 1e-5,
        slim_act: bool = False,
        need_kv_out: bool = True,
        p_in_norm: Any = None,
        residual_passthrough: bool = False,
    ):
        B, T, C = x.shape
        M = B * T
        H = int(n_head)
        R = int(w_q_norm.numel())
        L = int(w_qkv_a.size(0))
        D = 64
        scale = 1.0 / math.sqrt(D)
        x2d = x.contiguous().view(M, C)
        w_q_norm = w_q_norm.contiguous()
        w_kv_norm = w_kv_norm.contiguous()
        w_o = w_o.contiguous()

        has_in_norm = w_in_norm is not None
        ln1_rstd: torch.Tensor | None = None
        w_in_norm_c: torch.Tensor | None = None
        if has_in_norm:
            assert w_in_norm is not None
            w_in_norm_c = w_in_norm.to(dtype=x2d.dtype).contiguous()
            x_norm_bf16, ln1_rstd = _run_mla_rmsnorm_bf16_fwd(x2d, w_in_norm_c, float(in_norm_eps))
            qkv_latent = torch.matmul(x_norm_bf16, w_qkv_a.t())
            x_norm_save = None if slim_act else x_norm_bf16
            if slim_act:
                del x_norm_bf16
        else:
            qkv_latent = torch.matmul(x2d, w_qkv_a.t())
            x_norm_save = None

        # 2. Strided Dual-RMSNorm directly on qkv_latent[:, 0:R] & [:, R:2R] (ZERO copies!)
        q_norm = torch.empty((M, R), device=x.device, dtype=x.dtype)
        kv_norm = torch.empty((M, R), device=x.device, dtype=x.dtype)
        rstd = torch.empty((2, M), device=x.device, dtype=torch.float32)
        br = 1 << (R - 1).bit_length()
        _mla_dual_rmsnorm_fwd_kernel[(triton.cdiv(M, 4), 2)](
            qkv_latent,
            w_q_norm,
            w_kv_norm,
            q_norm,
            kv_norm,
            rstd,
            M,
            R=R,
            L=L,
            EPS=float(eps),
            BM=4,
            BR=br,
            num_warps=4,
        )

        # 3. q_b_proj & kv_b_proj GEMMs directly in BSHD layout!
        q_bshd = torch.matmul(q_norm, w_q_b.t()).view(B, T, H, D)
        kv_bshd = torch.matmul(kv_norm, w_kv_b.t()).view(B, T, H, 112)

        # 4. Optional sparse remote routing + true-skip prefix expansion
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

        # 5. Single-pass BSHD Landmark Attention Fwd (packless K or 3-CTA LSE_log2)
        out_bshd, lse_buf, k_bhtd_save = _run_mla_attention_fwd(
            q_bshd,
            kv_bshd,
            qkv_latent,
            prefix_k,
            prefix_v,
            routes,
            H=H,
            R=R,
            L_phys=L,
            scale=scale,
            has_remote=has_remote,
            top_m=top_m,
            slim_act=bool(slim_act),
        )

        # 6. Zero-copy Strided Gate + o_proj
        gate_off = 2 * R + 16
        gate_slice = qkv_latent[:, gate_off:]
        if gate_kind == 0:
            gate_view = gate_slice.view(B, T, H, 1)
        elif gate_kind == 1:
            gate_view = gate_slice.view(B, T, 1, 1)
        elif gate_kind == 2:
            gate_view = gate_slice.view(B, T, H, D)
        else:
            gate_view = gate_slice.view(B, T, 1, D)

        mode = _resolve_gate_o_mode()
        if mode == "strided_cublas":
            gated_2d = launch_strided_gate_fwd(
                out_bshd, gate_view, kind=int(gate_kind), activation=str(gate_act)
            )
            y_out = torch.matmul(gated_2d, w_o.t()).view(B, T, C)
            del gated_2d
        else:
            y_out = torch.empty((M, C), device=x.device, dtype=x.dtype)
            BM, BN, BK = 64, 128, 32
            _fused_gate_linear_fwd_kernel[(triton.cdiv(M, BM) * triton.cdiv(C, BN),)](
                out_bshd,
                gate_view,
                w_o,
                w_o,
                y_out,
                M,
                T,
                out_bshd.stride(0),
                out_bshd.stride(1),
                out_bshd.stride(2),
                gate_view.stride(0),
                gate_view.stride(1),
                gate_view.stride(2),
                N=C,
                K=H * D,
                H=H,
                D=D,
                GATE_KIND=int(gate_kind),
                NS_SIGMOID=(str(gate_act) == "ns_sigmoid"),
                HAS_BIAS=False,
                BLOCK_M=BM,
                BLOCK_N=BN,
                BLOCK_K=BK,
                GROUP_M=8,
                num_warps=4,
                num_stages=2,
            )
            y_out = y_out.view(B, T, C)

        base_save = [
            x2d, w_qkv_a, w_q_norm, w_kv_norm, w_q_b, w_kv_b, w_o,
            qkv_latent, q_norm, kv_norm, rstd,
            q_bshd, k_bhtd_save, kv_bshd, out_bshd, lse_buf,
            w_in_norm_c, ln1_rstd, x_norm_save,
        ]
        if has_remote:
            _MLA_PIPELINE_STATS["remote_fused_hits"] += 1
            if recompute_prefix:
                _MLA_PIPELINE_STATS["prefix_recompute_hits"] += 1
                base_save.extend([routes, active_mask, prefix_c.detach(), prefix_r.detach()])
            else:
                _MLA_PIPELINE_STATS["prefix_cached_hits"] += 1
                base_save.extend([routes, prefix_k, prefix_v])
        else:
            _MLA_PIPELINE_STATS["local_fused_hits"] += 1

        ctx.save_for_backward(*base_save)
        ctx.meta = (
            B, T, C, H, R, L, float(eps), int(gate_kind), str(gate_act),
            bool(has_remote), int(top_m), bool(recompute_prefix),
            bool(has_in_norm), bool(slim_act),
            w_in_norm.dtype if has_in_norm and w_in_norm is not None else None,
            bool(x.requires_grad),
            bool(w_in_norm is not None and w_in_norm.requires_grad),
        )
        ctx.param_refs = param_refs
        ctx.p_in_norm = p_in_norm
        ctx.residual_passthrough = bool(residual_passthrough)
        kv_out = (
            kv_norm.detach().view(B, T, R)
            if need_kv_out
            else torch.empty((B, 0, R), device=x.device, dtype=x.dtype)
        )
        k_rope_view = qkv_latent[:, 2 * R : 2 * R + 16].detach().view(B, T, 1, 16)
        ctx.mark_non_differentiable(kv_out, k_rope_view)
        if residual_passthrough:
            return y_out, kv_out, k_rope_view, x.view_as(x)
        return y_out, kv_out, k_rope_view

    @staticmethod
    def backward(ctx, *grad_outputs):
        if ctx.residual_passthrough:
            grad_y, _grad_kv_norm_unused, _grad_kr_unused, dres = grad_outputs
        else:
            grad_y, _grad_kv_norm_unused, _grad_kr_unused = grad_outputs
            dres = None
        if grad_y is None:
            return (dres,) + (None,) * 23
        from speed.fp8.compressed_mlp import bf16_mm_wgrad_inplace_or_return

        p_qkv_a, p_q_norm, p_kv_norm, p_q_b, p_kv_b, p_o = (
            ctx.param_refs
            if getattr(ctx, "param_refs", None) is not None
            else (None, None, None, None, None, None)
        )
        (
            B, T, C, H, R, L, eps, gate_kind, gate_act,
            has_remote, top_m, recompute_prefix,
            has_in_norm, slim_act, in_norm_w_dtype, req_x, req_w_in_norm,
        ) = ctx.meta
        M = B * T
        D = 64
        scale = 1.0 / math.sqrt(D)
        saved = ctx.saved_tensors
        (
            x2d, w_qkv_a, w_q_norm, w_kv_norm, w_q_b, w_kv_b, w_o,
            qkv_latent, q_norm, kv_norm, rstd,
            q_bshd, k_bhtd_saved, kv_bshd, out_bshd, lse_buf,
            w_in_norm_c, ln1_rstd, x_norm_saved,
        ) = saved[:19]

        routes = None
        prefix_k = None
        prefix_v = None
        if has_remote:
            if recompute_prefix:
                routes, active_mask, prefix_c, prefix_r = saved[19:23]
                use_active_skip = (prefix_c.size(1) // 64) > int(top_m)
                prefix_k, prefix_v = expand_mla_prefix(
                    prefix_c,
                    prefix_r,
                    w_kv_b,
                    n_head=H,
                    qk_nope_head_dim=48,
                    v_head_dim=D,
                    active_block_mask=active_mask if use_active_skip else None,
                )
            else:
                routes, prefix_k, prefix_v = saved[19:22]

        dqkv_latent = torch.empty((M, L), device=x2d.device, dtype=x2d.dtype)

        # 1. o_proj backward dx GEMM -> grad_gated [M, H*D]
        go = grad_y.reshape(M, C).contiguous()
        grad_gated = torch.matmul(go, w_o)

        # 2. Fused Gate Bwd + In-Register Delta + Direct Scatter into dqkv_latent[:, 2R+16:]
        gate_off = 2 * R + 16
        gate_slice = qkv_latent[:, gate_off:]
        dgate_slice = dqkv_latent[:, gate_off:]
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

        do_bhtd = torch.empty((B, H, T, D), device=x2d.device, dtype=x2d.dtype)
        gated_2d, _do_view, dgate_ret, delta_buf = launch_strided_gate_bwd(
            out_bshd,
            grad_gated,
            gate_view,
            kind=gate_kind,
            activation=gate_act,
            grad_y_out=do_bhtd.transpose(1, 2),
            grad_gate_out=dgate_view,
            compute_delta=True,
        )
        _MLA_PIPELINE_STATS["free_do_bhtd_hits"] += 1
        if dgate_view is None:
            dgate_slice.copy_(dgate_ret.reshape(M, -1))

        # 3. o_proj dW GEMM
        dw_o = bf16_mm_wgrad_inplace_or_return(go.t(), gated_2d, p_o, out_dtype=w_o.dtype)
        del gated_2d, grad_gated

        # 4-5. Landmark Attention Backward (TileLang fused or split Triton)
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
            L_phys=L,
            scale=scale,
            has_remote=has_remote,
            top_m=top_m,
            out_bshd=out_bshd,
        )
        del do_bhtd, delta_buf

        # 6. q_b_proj & kv_b_proj backward GEMMs
        dq_2d = dq_bshd.view(M, H * D)
        dkv_2d = dkv_bshd.view(M, H * 112)
        dq_norm = torch.matmul(dq_2d, w_q_b)
        dw_q_b = bf16_mm_wgrad_inplace_or_return(dq_2d.t(), q_norm, p_q_b, out_dtype=w_q_b.dtype)
        dkv_norm = torch.matmul(dkv_2d, w_kv_b)
        dw_kv_b = bf16_mm_wgrad_inplace_or_return(dkv_2d.t(), kv_norm, p_kv_b, out_dtype=w_kv_b.dtype)
        del dq_bshd, dkv_bshd, dq_2d, dkv_2d

        # 7. Unified Dual-RMSNorm + dK_rope Bwd writing directly into dqkv_latent[:, 0:2R+16]
        dw_q_ret, dw_kv_ret = _run_mla_dual_norm_krope_bwd(
            qkv_latent,
            w_q_norm,
            w_kv_norm,
            dq_norm,
            dkv_norm,
            rstd,
            dkr_partial,
            dqkv_latent,
            p_q_norm,
            p_kv_norm,
            M=M,
            T=T,
            H=H,
            R=R,
            L_phys=L,
        )
        del dq_norm, dkv_norm, dkr_partial

        # 8. qkv_a_proj + optional fused ln_1 backward
        dw_in_norm = None
        dres_used = False
        if has_in_norm:
            assert w_in_norm_c is not None and ln1_rstd is not None
            dx_norm = torch.matmul(dqkv_latent, w_qkv_a)
            x_norm_for_wgrad = (
                x_norm_saved
                if x_norm_saved is not None
                else _recompute_mla_rmsnorm_bf16(x2d, w_in_norm_c, ln1_rstd)
            )
            dw_qkv_a = bf16_mm_wgrad_inplace_or_return(
                dqkv_latent.t(), x_norm_for_wgrad, p_qkv_a, out_dtype=w_qkv_a.dtype
            )
            del x_norm_for_wgrad
            dres_2d = (
                dres.reshape(M, C).to(dtype=x2d.dtype)
                if (dres is not None and req_x)
                else None
            )
            dx_2d, dw_in_norm = gdn2_frontend_rmsnorm_bwd(
                dx_norm,
                x2d,
                w_in_norm_c,
                ln1_rstd,
                ln_weight_param=ctx.p_in_norm,
                ln_w_dtype=in_norm_w_dtype,
                requires_dgrad=req_x,
                requires_ln_wgrad=req_w_in_norm,
                dx_residual=dres_2d,
                record_stats=False,
            )
            if dres_2d is not None:
                dres_used = True
                from speed.model.residual_passthrough import record_residual_bwd_fused

                record_residual_bwd_fused()
            dx = dx_2d.view(B, T, C) if dx_2d is not None else None
            _WAVE24_MLA_STATS["bf16_in_norm_bwd_hits"] += 1
        else:
            dx = torch.matmul(dqkv_latent, w_qkv_a).view(B, T, C)
            dw_qkv_a = bf16_mm_wgrad_inplace_or_return(
                dqkv_latent.t(), x2d, p_qkv_a, out_dtype=w_qkv_a.dtype
            )
        if dres is not None and not dres_used and req_x:
            dres_v = dres.view(B, T, C).to(dtype=x2d.dtype)
            dx = dres_v if dx is None else (dx + dres_v)

        return (
            dx,
            dw_qkv_a,
            dw_q_ret,
            dw_kv_ret,
            dw_q_b,
            dw_kv_b,
            dw_o,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            dw_in_norm,
            None,
            None,
            None,
            None,
            None,
        )


