"""Fused Triton β-Guard & coalesced BF16 w-sigmoid forward/backward kernels.

Design goals (reusing Wave 19-27 optimization patterns):
- 2D coalesced ``[BLOCK_T, BLOCK_K]`` register-resident loads/stores (0 spill, ~90%+ HBM BW).
- Zero extra saved activations in autograd (saves only inputs already retained by core/in_proj).
- In-place ``dk_out`` / ``dg_out`` / ``dA_out`` / ``dbias_out`` accumulation in backward
  to eliminate temporary grad buffers and ``CUDAFunctor_add`` passes.
- In-place coalesced BF16 ``w_sigmoid`` fwd/bwd to eliminate FP32 cast/copy passes.
"""
from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except Exception:
    triton = None
    tl = None
    TRITON_AVAILABLE = False

from ..native import gdn2_apply_beta_guard, gdn2_log_gate


if TRITON_AVAILABLE:

    @triton.jit
    def _expm1_fp32(x):
        return tl.where(
            tl.abs(x) < 1e-4,
            x * (1.0 + 0.5 * x * (1.0 + x * (1.0 / 3.0))),
            tl.exp(x) - 1.0,
        )

    @triton.jit
    def _w_sigmoid_fwd_kernel(
        X_ptr,
        Y_ptr,
        n_elements,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(X_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        y = tl.sigmoid(x)
        tl.store(Y_ptr + offs, y, mask=mask)

    @triton.jit
    def _w_sigmoid_bwd_kernel(
        DY_ptr,
        Y_ptr,
        DX_ptr,
        n_elements,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        dy = tl.load(DY_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        y = tl.load(Y_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        dx = dy * y * (1.0 - y)
        tl.store(DX_ptr + offs, dx, mask=mask)

    @triton.jit
    def _beta_guard_fwd_kernel(
        B_ptr,
        K_ptr,
        G_ptr,
        A_log_ptr,
        DT_bias_ptr,
        OUT_ptr,
        stride_bn,
        stride_bh,
        stride_kn,
        stride_kh,
        stride_gn,
        stride_gh,
        stride_on,
        stride_oh,
        N_tokens,
        K_dim: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_T: tl.constexpr,
        B_IS_LOGITS: tl.constexpr,
        G_IS_RAW: tl.constexpr,
        SAFE_GATE: tl.constexpr,
        HAS_DT_BIAS: tl.constexpr,
        QK_L2NORMED: tl.constexpr,
        LOWER_BOUND: tl.constexpr,
        MARGIN: tl.constexpr,
        EPS: tl.constexpr,
    ):
        pid_t = tl.program_id(0)
        pid_h = tl.program_id(1)
        offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        offs_k = tl.arange(0, BLOCK_K)
        mask_t = offs_t < N_tokens
        mask_k = offs_k < K_dim
        mask = mask_t[:, None] & mask_k[None, :]

        a_val = 1.0
        dt_bias = tl.zeros([BLOCK_K], dtype=tl.float32)
        if G_IS_RAW:
            a_val = tl.exp(tl.load(A_log_ptr + pid_h).to(tl.float32))
            if HAS_DT_BIAS:
                dt_bias = tl.load(DT_bias_ptr + pid_h * K_dim + offs_k, mask=mask_k, other=0.0).to(tl.float32)

        b_off = offs_t[:, None] * stride_bn + pid_h * stride_bh + offs_k[None, :]
        k_off = offs_t[:, None] * stride_kn + pid_h * stride_kh + offs_k[None, :]
        g_off = offs_t[:, None] * stride_gn + pid_h * stride_gh + offs_k[None, :]
        o_off = offs_t[:, None] * stride_on + pid_h * stride_oh + offs_k[None, :]

        b_val = tl.load(B_ptr + b_off, mask=mask, other=0.0).to(tl.float32)
        if B_IS_LOGITS:
            b_val = tl.sigmoid(b_val)

        k_val = tl.load(K_ptr + k_off, mask=mask, other=0.0).to(tl.float32)
        if not QK_L2NORMED:
            k_sq_sum = tl.sum(k_val * k_val, axis=1)
            k_val = k_val * tl.math.rsqrt(k_sq_sum + 1e-6)[:, None]
        k2 = k_val * k_val

        g_val = tl.load(G_ptr + g_off, mask=mask, other=-20.0).to(tl.float32)
        if G_IS_RAW:
            u = g_val + dt_bias[None, :]
            if SAFE_GATE:
                g_val = LOWER_BOUND * tl.sigmoid(a_val * u)
            else:
                sp = tl.where(u > 20.0, u, tl.log(1.0 + tl.exp(tl.minimum(u, 20.0))))
                g_val = -a_val * sp
        g_val = tl.where(mask, g_val, -1e9)

        mu = tl.sum(tl.where(mask, b_val * k2, 0.0), axis=1)
        diff = b_val - mu[:, None]
        gamma_sq = tl.sum(tl.where(mask, diff * diff * k2, 0.0), axis=1)
        gamma = tl.sqrt(gamma_sq + EPS * EPS)

        g_max_raw = tl.max(g_val, axis=1)
        g_max = tl.minimum(tl.maximum(g_max_raw, -20.0), 0.0)
        one_minus_d2 = -_expm1_fp32(2.0 * g_max)
        r2_minus_1 = _expm1_fp32(-2.0 * g_max)
        gamma_max_sq = one_minus_d2 * (r2_minus_1 + mu * (2.0 - mu))
        gamma_max = tl.where(gamma_max_sq > 0.0, tl.sqrt(tl.maximum(gamma_max_sq, 0.0)), 0.0)

        alpha = tl.minimum((MARGIN * gamma_max) / gamma, 1.0)
        b_out = mu[:, None] + alpha[:, None] * diff
        tl.store(OUT_ptr + o_off, b_out, mask=mask)

    @triton.jit
    def _beta_guard_bwd_kernel(
        DB_out_ptr,
        B_ptr,
        K_ptr,
        G_ptr,
        A_log_ptr,
        DT_bias_ptr,
        DB_in_ptr,
        DK_in_ptr,
        DG_in_ptr,
        DA_log_ptr,
        DDT_bias_ptr,
        stride_don,
        stride_doh,
        stride_bn,
        stride_bh,
        stride_kn,
        stride_kh,
        stride_gn,
        stride_gh,
        stride_dbn,
        stride_dbh,
        stride_dkn,
        stride_dkh,
        stride_dgn,
        stride_dgh,
        N_tokens,
        K_dim: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_T: tl.constexpr,
        TILES_PER_CTA: tl.constexpr,
        B_IS_LOGITS: tl.constexpr,
        G_IS_RAW: tl.constexpr,
        SAFE_GATE: tl.constexpr,
        HAS_DT_BIAS: tl.constexpr,
        QK_L2NORMED: tl.constexpr,
        NEED_DA: tl.constexpr,
        NEED_DBIAS: tl.constexpr,
        ACCUM_DK: tl.constexpr,
        ACCUM_DG: tl.constexpr,
        LOWER_BOUND: tl.constexpr,
        MARGIN: tl.constexpr,
        EPS: tl.constexpr,
    ):
        pid_t = tl.program_id(0)
        pid_h = tl.program_id(1)
        offs_k = tl.arange(0, BLOCK_K)
        mask_k = offs_k < K_dim

        a_val = 1.0
        dt_bias = tl.zeros([BLOCK_K], dtype=tl.float32)
        if G_IS_RAW:
            a_val = tl.exp(tl.load(A_log_ptr + pid_h).to(tl.float32))
            if HAS_DT_BIAS:
                dt_bias = tl.load(DT_bias_ptr + pid_h * K_dim + offs_k, mask=mask_k, other=0.0).to(tl.float32)

        acc_dA_cta = tl.zeros((), dtype=tl.float32)
        acc_dbias_cta = tl.zeros([BLOCK_K], dtype=tl.float32)
        has_gmax_cta = tl.zeros((), dtype=tl.int32)

        base_tile = pid_t * TILES_PER_CTA
        for t_iter in range(TILES_PER_CTA):
            tile_idx = base_tile + t_iter
            offs_t = tile_idx * BLOCK_T + tl.arange(0, BLOCK_T)
            mask_t = offs_t < N_tokens
            if tl.sum(mask_t.to(tl.int32), axis=0) > 0:
                mask = mask_t[:, None] & mask_k[None, :]
                do_off = offs_t[:, None] * stride_don + pid_h * stride_doh + offs_k[None, :]
                b_off = offs_t[:, None] * stride_bn + pid_h * stride_bh + offs_k[None, :]
                k_off = offs_t[:, None] * stride_kn + pid_h * stride_kh + offs_k[None, :]
                g_off = offs_t[:, None] * stride_gn + pid_h * stride_gh + offs_k[None, :]
                db_off = offs_t[:, None] * stride_dbn + pid_h * stride_dbh + offs_k[None, :]
                dk_off = offs_t[:, None] * stride_dkn + pid_h * stride_dkh + offs_k[None, :]
                dg_off = offs_t[:, None] * stride_dgn + pid_h * stride_dgh + offs_k[None, :]

                v = tl.load(DB_out_ptr + do_off, mask=mask, other=0.0).to(tl.float32)
                b_val = tl.load(B_ptr + b_off, mask=mask, other=0.0).to(tl.float32)
                if B_IS_LOGITS:
                    b_val = tl.sigmoid(b_val)

                k_raw = tl.load(K_ptr + k_off, mask=mask, other=0.0).to(tl.float32)
                if not QK_L2NORMED:
                    k_sq_sum = tl.sum(k_raw * k_raw, axis=1)
                    r_k = tl.math.rsqrt(k_sq_sum + 1e-6)
                    k_val = k_raw * r_k[:, None]
                else:
                    r_k = tl.full([BLOCK_T], 1.0, dtype=tl.float32)
                    k_val = k_raw
                k2 = k_val * k_val

                g_raw = tl.load(G_ptr + g_off, mask=mask, other=-20.0).to(tl.float32)
                u = g_raw + dt_bias[None, :]
                if G_IS_RAW:
                    if SAFE_GATE:
                        p_sig = tl.sigmoid(a_val * u)
                        g_val = LOWER_BOUND * p_sig
                    else:
                        sp = tl.where(u > 20.0, u, tl.log(1.0 + tl.exp(tl.minimum(u, 20.0))))
                        p_sig = tl.sigmoid(u)
                        g_val = -a_val * sp
                else:
                    p_sig = tl.zeros([BLOCK_T, BLOCK_K], dtype=tl.float32)
                    g_val = g_raw
                g_masked = tl.where(mask, g_val, -1e9)

                mu = tl.sum(tl.where(mask, b_val * k2, 0.0), axis=1)
                diff = b_val - mu[:, None]
                gamma_sq = tl.sum(tl.where(mask, diff * diff * k2, 0.0), axis=1)
                gamma_sq_reg = gamma_sq + EPS * EPS
                gamma = tl.sqrt(gamma_sq_reg)

                g_max_raw = tl.max(g_masked, axis=1)
                g_max = tl.minimum(tl.maximum(g_max_raw, -20.0), 0.0)
                one_minus_d2 = -_expm1_fp32(2.0 * g_max)
                r2_minus_1 = _expm1_fp32(-2.0 * g_max)
                q_mu = mu * (2.0 - mu)
                M = one_minus_d2 * (r2_minus_1 + q_mu)
                pos_M = M > 0.0
                gamma_max = tl.where(pos_M, tl.sqrt(tl.maximum(M, 0.0)), 0.0)

                rho = (MARGIN * gamma_max) / gamma
                shrunk = (rho < 1.0) & pos_M & mask_t
                any_shrunk = tl.sum(shrunk.to(tl.int32), axis=0) > 0

                if any_shrunk:
                    alpha = tl.minimum(rho, 1.0)
                    s_v = tl.sum(tl.where(mask, v, 0.0), axis=1)
                    s_vd = tl.sum(tl.where(mask, v * diff, 0.0), axis=1)

                    g_gmax_norm = s_vd * (MARGIN / gamma)
                    safe_gmax = tl.where(pos_M, gamma_max, 1.0)
                    g_M = tl.where(shrunk, g_gmax_norm / (2.0 * safe_gmax), 0.0)

                    in_clamp = (g_max_raw > -20.0) & (g_max_raw < 0.0)
                    gmax_active = shrunk & in_clamp
                    any_gmax = tl.sum(gmax_active.to(tl.int32), axis=0) > 0
                    dM_dgmax = -2.0 * (1.0 - one_minus_d2) * (r2_minus_1 + q_mu) - 2.0 * one_minus_d2 * (1.0 + r2_minus_1)
                    g_gmax = tl.where(gmax_active, g_M * dM_dgmax, 0.0)

                    g_gamma_sq = tl.where(shrunk, -(s_vd * alpha) / (2.0 * gamma_sq_reg), 0.0)
                    dw_sum = tl.sum(tl.where(mask, diff * k2, 0.0), axis=1)

                    g_mu = (
                        (1.0 - alpha) * s_v
                        + g_M * (2.0 * one_minus_d2 * (1.0 - mu))
                        - 2.0 * g_gamma_sq * dw_sum
                    )
                    g_b = alpha[:, None] * v + (2.0 * g_gamma_sq)[:, None] * diff * k2 + g_mu[:, None] * k2
                    g_w = g_gamma_sq[:, None] * (diff * diff) + g_mu[:, None] * b_val
                    g_k = 2.0 * k_val * g_w

                    if B_IS_LOGITS:
                        g_b = g_b * b_val * (1.0 - b_val)

                    if not QK_L2NORMED:
                        dot_gk = tl.sum(tl.where(mask, g_k * k_val, 0.0), axis=1)
                        g_k = r_k[:, None] * (g_k - k_val * dot_gk[:, None])

                    tl.store(DB_in_ptr + db_off, g_b, mask=mask)
                    if ACCUM_DK:
                        mask_dk = mask & shrunk[:, None]
                        dk_prev = tl.load(DK_in_ptr + dk_off, mask=mask_dk, other=0.0).to(tl.float32)
                        tl.store(DK_in_ptr + dk_off, dk_prev + g_k, mask=mask_dk)
                    else:
                        tl.store(DK_in_ptr + dk_off, g_k, mask=mask)

                    if any_gmax:
                        is_max = (g_masked == g_max_raw[:, None]) & mask
                        tie_count = tl.maximum(tl.sum(is_max.to(tl.float32), axis=1), 1.0)
                        g_g = tl.where(is_max, (g_gmax / tie_count)[:, None], 0.0)
                        if G_IS_RAW:
                            if SAFE_GATE:
                                dg_du = LOWER_BOUND * p_sig * (1.0 - p_sig) * a_val
                                g_gin = g_g * dg_du
                                if NEED_DA:
                                    acc_dA_cta = acc_dA_cta + tl.sum(tl.where(mask, g_gin * u, 0.0))
                                if NEED_DBIAS:
                                    acc_dbias_cta = acc_dbias_cta + tl.sum(tl.where(mask, g_gin, 0.0), axis=0)
                            else:
                                dg_du = -a_val * p_sig
                                g_gin = g_g * dg_du
                                if NEED_DA:
                                    acc_dA_cta = acc_dA_cta + tl.sum(tl.where(mask, g_g * g_val, 0.0))
                                if NEED_DBIAS:
                                    acc_dbias_cta = acc_dbias_cta + tl.sum(tl.where(mask, g_gin, 0.0), axis=0)
                            has_gmax_cta = has_gmax_cta | 1
                        else:
                            g_gin = g_g
                        if ACCUM_DG:
                            mask_dg = is_max & gmax_active[:, None]
                            dg_prev = tl.load(DG_in_ptr + dg_off, mask=mask_dg, other=0.0).to(tl.float32)
                            tl.store(DG_in_ptr + dg_off, dg_prev + g_gin, mask=mask_dg)
                        else:
                            tl.store(DG_in_ptr + dg_off, g_gin, mask=mask)
                    else:
                        if not ACCUM_DG:
                            tl.store(DG_in_ptr + dg_off, tl.zeros([BLOCK_T, BLOCK_K], dtype=tl.float32), mask=mask)
                else:
                    g_b_pass = (v * b_val * (1.0 - b_val)) if B_IS_LOGITS else v
                    tl.store(DB_in_ptr + db_off, g_b_pass, mask=mask)
                    if not ACCUM_DK:
                        tl.store(DK_in_ptr + dk_off, tl.zeros([BLOCK_T, BLOCK_K], dtype=tl.float32), mask=mask)
                    if not ACCUM_DG:
                        tl.store(DG_in_ptr + dg_off, tl.zeros([BLOCK_T, BLOCK_K], dtype=tl.float32), mask=mask)

        if G_IS_RAW:
            if has_gmax_cta != 0:
                if NEED_DA:
                    tl.atomic_add(DA_log_ptr + pid_h, acc_dA_cta)
                if NEED_DBIAS:
                    tl.atomic_add(DDT_bias_ptr + pid_h * K_dim + offs_k, acc_dbias_cta, mask=mask_k)


def triton_w_sigmoid_fwd(x: torch.Tensor, *, inplace: bool = False) -> torch.Tensor:
    if not (TRITON_AVAILABLE and x.is_cuda):
        y = torch.sigmoid(x.float()).to(x.dtype)
        if inplace:
            x.copy_(y)
            return x
        return y
    x_c = x if x.is_contiguous() else x.contiguous()
    y = x_c if inplace else torch.empty_like(x_c)
    n = x_c.numel()
    BLOCK = 1024
    _w_sigmoid_fwd_kernel[(triton.cdiv(n, BLOCK),)](x_c, y, n, BLOCK=BLOCK, num_warps=4)
    return y


def triton_w_sigmoid_bwd(dy: torch.Tensor, y: torch.Tensor, *, inplace: bool = False) -> torch.Tensor:
    if not (TRITON_AVAILABLE and dy.is_cuda):
        dx = (dy.float() * y.float() * (1.0 - y.float())).to(dy.dtype)
        if inplace:
            dy.copy_(dx)
            return dy
        return dx
    dy_c = dy if dy.is_contiguous() else dy.contiguous()
    y_c = y if y.is_contiguous() else y.contiguous()
    dx = dy_c if inplace else torch.empty_like(dy_c)
    n = dy_c.numel()
    BLOCK = 1024
    _w_sigmoid_bwd_kernel[(triton.cdiv(n, BLOCK),)](dy_c, y_c, dx, n, BLOCK=BLOCK, num_warps=4)
    return dx


class _FusedWSigmoidFunc(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        y = triton_w_sigmoid_fwd(x, inplace=False)
        ctx.save_for_backward(y)
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        (y,) = ctx.saved_tensors
        return triton_w_sigmoid_bwd(dy, y, inplace=False)


def fused_w_sigmoid(x: torch.Tensor) -> torch.Tensor:
    return _FusedWSigmoidFunc.apply(x)


def _flatten_4d(t: torch.Tensor) -> tuple[torch.Tensor, tuple[int, ...]]:
    shape = tuple(t.shape)
    B, T, H, K = shape
    t_c = t if (t.stride(-1) == 1 and t.stride(0) == T * t.stride(1)) else t.contiguous()
    return t_c.view(B * T, H, K), shape


def triton_beta_guard_fwd(
    b_in: torch.Tensor,
    k: torch.Tensor,
    g_in: torch.Tensor,
    *,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    safe_gate: bool = False,
    lower_bound: float | None = None,
    b_is_logits: bool = False,
    g_is_raw: bool = False,
    qk_l2normed: bool = False,
    margin: float = 1.0,
    eps: float = 1e-6,
) -> torch.Tensor:
    if not (TRITON_AVAILABLE and b_in.is_cuda):
        b_act = torch.sigmoid(b_in.float()).to(b_in.dtype) if b_is_logits else b_in
        g_act = (
            gdn2_log_gate(g_in, A_log, dt_bias, lower_bound=lower_bound if safe_gate else None)
            if g_is_raw
            else g_in
        )
        return gdn2_apply_beta_guard(b_act, k, g_act, qk_l2normed=qk_l2normed, margin=margin, eps=eps)

    b_3d, orig_shape = _flatten_4d(b_in)
    k_3d, _ = _flatten_4d(k)
    g_3d, _ = _flatten_4d(g_in)
    N, H, K = b_3d.shape
    out = torch.empty_like(b_3d)

    BLOCK_K = triton.next_power_of_2(K)
    BLOCK_T = 32 if BLOCK_K <= 64 else 16
    grid = (triton.cdiv(N, BLOCK_T), H)

    a_ptr = A_log.contiguous() if (g_is_raw and A_log is not None) else b_3d
    dt_ptr = dt_bias.contiguous() if (g_is_raw and dt_bias is not None) else b_3d
    lb = float(lower_bound) if (safe_gate and lower_bound is not None) else -5.0

    _beta_guard_fwd_kernel[grid](
        b_3d,
        k_3d,
        g_3d,
        a_ptr,
        dt_ptr,
        out,
        b_3d.stride(0),
        b_3d.stride(1),
        k_3d.stride(0),
        k_3d.stride(1),
        g_3d.stride(0),
        g_3d.stride(1),
        out.stride(0),
        out.stride(1),
        N,
        K_dim=K,
        BLOCK_K=BLOCK_K,
        BLOCK_T=BLOCK_T,
        B_IS_LOGITS=bool(b_is_logits),
        G_IS_RAW=bool(g_is_raw),
        SAFE_GATE=bool(safe_gate and lower_bound is not None),
        HAS_DT_BIAS=bool(g_is_raw and dt_bias is not None),
        QK_L2NORMED=bool(qk_l2normed),
        LOWER_BOUND=lb,
        MARGIN=float(margin),
        EPS=float(eps),
        num_warps=4,
    )
    return out.view(orig_shape)


def triton_beta_guard_bwd(
    db_out: torch.Tensor,
    b_in: torch.Tensor,
    k: torch.Tensor,
    g_in: torch.Tensor,
    *,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    safe_gate: bool = False,
    lower_bound: float | None = None,
    b_is_logits: bool = False,
    g_is_raw: bool = False,
    qk_l2normed: bool = False,
    margin: float = 1.0,
    eps: float = 1e-6,
    need_dA: bool = True,
    need_dbias: bool = True,
    dk_accum: torch.Tensor | None = None,
    dg_accum: torch.Tensor | None = None,
    dA_accum: torch.Tensor | None = None,
    dbias_accum: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    if not (TRITON_AVAILABLE and db_out.is_cuda):
        with torch.enable_grad():
            b_d = b_in.detach().requires_grad_(True)
            k_d = k.detach().requires_grad_(True)
            g_d = g_in.detach().requires_grad_(True)
            a_d = A_log.detach().requires_grad_(True) if (g_is_raw and A_log is not None and need_dA) else A_log
            dt_d = dt_bias.detach().requires_grad_(True) if (g_is_raw and dt_bias is not None and need_dbias) else dt_bias
            b_act = torch.sigmoid(b_d.float()).to(b_d.dtype) if b_is_logits else b_d
            g_act = (
                gdn2_log_gate(g_d, a_d, dt_d, lower_bound=lower_bound if safe_gate else None)
                if g_is_raw
                else g_d
            )
            out = gdn2_apply_beta_guard(b_act, k_d, g_act, qk_l2normed=qk_l2normed, margin=margin, eps=eps)
            inputs = [b_d, k_d, g_d]
            if g_is_raw and a_d is not None and need_dA:
                inputs.append(a_d)
            if g_is_raw and dt_d is not None and need_dbias:
                inputs.append(dt_d)
            grads = torch.autograd.grad(out, inputs, db_out)
            idx = 3
            dA = grads[idx] if (g_is_raw and a_d is not None and need_dA) else None
            if dA is not None:
                idx += 1
            ddt = grads[idx] if (g_is_raw and dt_d is not None and need_dbias) else None
            dk_res = (dk_accum.add_(grads[1]) if dk_accum is not None else grads[1])
            dg_res = (dg_accum.add_(grads[2]) if dg_accum is not None else grads[2])
            if dA is not None and dA_accum is not None:
                dA = dA_accum.add_(dA)
            if ddt is not None and dbias_accum is not None:
                ddt = dbias_accum.add_(ddt)
            return grads[0], dk_res, dg_res, dA, ddt

    do_3d, orig_shape = _flatten_4d(db_out)
    b_3d, _ = _flatten_4d(b_in)
    k_3d, _ = _flatten_4d(k)
    g_3d, _ = _flatten_4d(g_in)
    N, H, K = b_3d.shape

    db_in = torch.empty_like(b_3d)
    accum_dk = dk_accum is not None and dk_accum.is_contiguous()
    accum_dg = dg_accum is not None and dg_accum.is_contiguous()
    dk_3d = dk_accum.view(N, H, K) if accum_dk else torch.empty_like(k_3d)
    dg_3d = dg_accum.view(N, H, K) if accum_dg else torch.empty_like(g_3d)

    do_dA = bool(g_is_raw and A_log is not None and need_dA)
    do_dbias = bool(g_is_raw and dt_bias is not None and need_dbias)
    direct_dA = do_dA and dA_accum is not None and dA_accum.dtype == torch.float32 and dA_accum.is_contiguous()
    direct_dbias = do_dbias and dbias_accum is not None and dbias_accum.dtype == torch.float32 and dbias_accum.is_contiguous()
    dA_fp32 = dA_accum.view(H) if direct_dA else (torch.zeros((H,), device=b_3d.device, dtype=torch.float32) if do_dA else b_3d)
    ddt_fp32 = dbias_accum.view(H * K) if direct_dbias else (torch.zeros((H * K,), device=b_3d.device, dtype=torch.float32) if do_dbias else b_3d)

    BLOCK_K = triton.next_power_of_2(K)
    BLOCK_T = 8 if BLOCK_K <= 64 else 16
    n_tiles = triton.cdiv(N, BLOCK_T)
    TILES_PER_CTA = 64 if n_tiles >= 512 else (16 if n_tiles >= 128 else (4 if n_tiles >= 32 else 1))
    num_warps_bwd = 2 if BLOCK_K <= 64 else 4
    grid = (triton.cdiv(n_tiles, TILES_PER_CTA), H)

    a_ptr = A_log.contiguous() if (g_is_raw and A_log is not None) else b_3d
    dt_ptr = dt_bias.contiguous() if (g_is_raw and dt_bias is not None) else b_3d
    lb = float(lower_bound) if (safe_gate and lower_bound is not None) else -5.0

    _beta_guard_bwd_kernel[grid](
        do_3d,
        b_3d,
        k_3d,
        g_3d,
        a_ptr,
        dt_ptr,
        db_in,
        dk_3d,
        dg_3d,
        dA_fp32,
        ddt_fp32,
        do_3d.stride(0),
        do_3d.stride(1),
        b_3d.stride(0),
        b_3d.stride(1),
        k_3d.stride(0),
        k_3d.stride(1),
        g_3d.stride(0),
        g_3d.stride(1),
        db_in.stride(0),
        db_in.stride(1),
        dk_3d.stride(0),
        dk_3d.stride(1),
        dg_3d.stride(0),
        dg_3d.stride(1),
        N,
        K_dim=K,
        BLOCK_K=BLOCK_K,
        BLOCK_T=BLOCK_T,
        TILES_PER_CTA=TILES_PER_CTA,
        B_IS_LOGITS=bool(b_is_logits),
        G_IS_RAW=bool(g_is_raw),
        SAFE_GATE=bool(safe_gate and lower_bound is not None),
        HAS_DT_BIAS=bool(g_is_raw and dt_bias is not None),
        QK_L2NORMED=bool(qk_l2normed),
        NEED_DA=do_dA,
        NEED_DBIAS=do_dbias,
        ACCUM_DK=accum_dk,
        ACCUM_DG=accum_dg,
        LOWER_BOUND=lb,
        MARGIN=float(margin),
        EPS=float(eps),
        num_warps=num_warps_bwd,
    )
    dk_out = dk_accum if accum_dk else (dk_accum.add_(dk_3d.view(orig_shape)) if dk_accum is not None else dk_3d.view(orig_shape))
    dg_out = dg_accum if accum_dg else (dg_accum.add_(dg_3d.view(orig_shape)) if dg_accum is not None else dg_3d.view(orig_shape))
    if do_dA:
        dA_out = dA_accum if direct_dA else (dA_accum.add_(dA_fp32.to(dA_accum.dtype)) if dA_accum is not None else dA_fp32.to(A_log.dtype))
    else:
        dA_out = dA_accum
    if do_dbias:
        ddt_out = dbias_accum if direct_dbias else (dbias_accum.add_(ddt_fp32.view_as(dbias_accum).to(dbias_accum.dtype)) if dbias_accum is not None else ddt_fp32.view_as(dt_bias).to(dt_bias.dtype))
    else:
        ddt_out = dbias_accum
    return db_in.view(orig_shape), dk_out, dg_out, dA_out, ddt_out


class _FusedBetaGuardFunc(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        b_in: torch.Tensor,
        k: torch.Tensor,
        g_in: torch.Tensor,
        A_log: torch.Tensor | None,
        dt_bias: torch.Tensor | None,
        safe_gate: bool,
        lower_bound: float | None,
        b_is_logits: bool,
        g_is_raw: bool,
        qk_l2normed: bool,
        margin: float,
        eps: float,
    ) -> torch.Tensor:
        out = triton_beta_guard_fwd(
            b_in,
            k,
            g_in,
            A_log=A_log,
            dt_bias=dt_bias,
            safe_gate=safe_gate,
            lower_bound=lower_bound,
            b_is_logits=b_is_logits,
            g_is_raw=g_is_raw,
            qk_l2normed=qk_l2normed,
            margin=margin,
            eps=eps,
        )
        ctx.save_for_backward(b_in, k, g_in, A_log, dt_bias)
        ctx.meta = (safe_gate, lower_bound, b_is_logits, g_is_raw, qk_l2normed, margin, eps)
        return out

    @staticmethod
    def backward(ctx, db_out: torch.Tensor):
        b_in, k, g_in, A_log, dt_bias = ctx.saved_tensors
        safe_gate, lower_bound, b_is_logits, g_is_raw, qk_l2normed, margin, eps = ctx.meta
        db_in, dk_in, dg_in, dA, ddt = triton_beta_guard_bwd(
            db_out,
            b_in,
            k,
            g_in,
            A_log=A_log,
            dt_bias=dt_bias,
            safe_gate=safe_gate,
            lower_bound=lower_bound,
            b_is_logits=b_is_logits,
            g_is_raw=g_is_raw,
            qk_l2normed=qk_l2normed,
            margin=margin,
            eps=eps,
            need_dA=bool(ctx.needs_input_grad[3]),
            need_dbias=bool(ctx.needs_input_grad[4]),
        )
        return (
            db_in if ctx.needs_input_grad[0] else None,
            dk_in if ctx.needs_input_grad[1] else None,
            dg_in if ctx.needs_input_grad[2] else None,
            dA,
            ddt,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def fused_beta_guard(
    b_in: torch.Tensor,
    k: torch.Tensor,
    g_in: torch.Tensor,
    *,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    safe_gate: bool = False,
    lower_bound: float | None = None,
    b_is_logits: bool = False,
    g_is_raw: bool = False,
    qk_l2normed: bool = False,
    margin: float = 1.0,
    eps: float = 1e-6,
) -> torch.Tensor:
    return _FusedBetaGuardFunc.apply(
        b_in,
        k,
        g_in,
        A_log,
        dt_bias,
        bool(safe_gate),
        lower_bound,
        bool(b_is_logits),
        bool(g_is_raw),
        bool(qk_l2normed),
        float(margin),
        float(eps),
    )
