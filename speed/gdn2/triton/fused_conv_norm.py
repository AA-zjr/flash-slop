from __future__ import annotations

import torch
from torch.autograd.function import once_differentiable
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["T", "NT", "stride_xb", "stride_xt", "stride_pb", "stride_pt"])
def _qkv_conv_silu_l2norm_fwd_kernel(
    x_ptr, pre_ptr, w_ptr, b_ptr, q_ptr, k_ptr, v_ptr,
    stride_xb, stride_xt, stride_pb, stride_pt,
    T, NT,
    H: tl.constexpr, HV: tl.constexpr, K: tl.constexpr, V: tl.constexpr,
    W: tl.constexpr, BT: tl.constexpr, BD: tl.constexpr, EPS: tl.constexpr,
    HAS_PREFIX: tl.constexpr, HAS_BIAS: tl.constexpr,
):
    pid_bt = tl.program_id(0).to(tl.int64)
    i_sh = tl.program_id(1).to(tl.int64)
    i_b, i_t = pid_bt // NT, pid_bt % NT

    is_q = (i_sh < H).to(tl.int64)
    is_k = ((i_sh >= H) & (i_sh < 2 * H)).to(tl.int64)
    is_v = (i_sh >= 2 * H).to(tl.int64)
    i_h = is_q * i_sh + is_k * (i_sh - H) + is_v * (i_sh - 2 * H)
    d_cur = (1 - is_v) * K + is_v * V
    ch_base = is_q * (i_h * K) + is_k * (H * K + i_h * K) + is_v * (2 * H * K + i_h * V)

    o_t = i_t * BT + tl.arange(0, BT).to(tl.int64)
    o_d = tl.arange(0, BD).to(tl.int64)
    m_t = o_t < T
    m_d = o_d < d_cur
    m_td = m_t[:, None] & m_d[None, :]
    i_c = ch_base + o_d

    x_base = x_ptr + i_b * stride_xb
    pre_base = pre_ptr + i_b * stride_pb

    acc = tl.zeros([BT, BD], dtype=tl.float32)
    if HAS_BIAS:
        acc = acc + tl.load(b_ptr + i_c, mask=m_d, other=0.0).to(tl.float32)[None, :]

    for tap in tl.static_range(W):
        src_t = o_t - (W - 1 - tap)
        xv = tl.load(
            x_base + src_t[:, None] * stride_xt + i_c[None, :],
            mask=(m_t & (src_t >= 0))[:, None] & m_d[None, :],
            other=0.0,
        ).to(tl.float32)
        if HAS_PREFIX:
            p_t = src_t + (W - 1)
            xv = xv + tl.load(
                pre_base + p_t[:, None] * stride_pt + i_c[None, :],
                mask=(m_t & (src_t < 0))[:, None] & m_d[None, :],
                other=0.0,
            ).to(tl.float32)
        wv = tl.load(w_ptr + i_c * W + tap, mask=m_d, other=0.0).to(tl.float32)
        acc = acc + xv * wv[None, :]

    u = tl.where(m_td, acc * tl.sigmoid(acc), 0.0)
    if i_sh < 2 * H:
        rstd = tl.rsqrt(tl.sum(u * u, axis=1) + EPS)
        u = u * rstd[:, None]

    if i_sh < H:
        off = (i_b * T + o_t[:, None]) * (H * K) + i_h * K + o_d[None, :]
        tl.store(q_ptr + off, u.to(q_ptr.dtype.element_ty), mask=m_td)
    elif i_sh < 2 * H:
        off = (i_b * T + o_t[:, None]) * (H * K) + i_h * K + o_d[None, :]
        tl.store(k_ptr + off, u.to(k_ptr.dtype.element_ty), mask=m_td)
    else:
        off = (i_b * T + o_t[:, None]) * (HV * V) + i_h * V + o_d[None, :]
        tl.store(v_ptr + off, u.to(v_ptr.dtype.element_ty), mask=m_td)


@triton.jit(do_not_specialize=["T", "NT", "stride_xb", "stride_xt", "stride_pb", "stride_pt"])
def _qkv_conv_silu_l2norm_bwd_kernel(
    x_ptr, pre_ptr, w_ptr, b_ptr, dq_ptr, dk_ptr, dv_ptr,
    dx_ptr, dw_ptr, db_ptr,
    stride_xb, stride_xt, stride_pb, stride_pt,
    T, NT,
    C: tl.constexpr, H: tl.constexpr, HV: tl.constexpr, K: tl.constexpr, V: tl.constexpr,
    W: tl.constexpr, K_STEPS: tl.constexpr, BT: tl.constexpr, BD: tl.constexpr, EPS: tl.constexpr,
    HAS_PREFIX: tl.constexpr, HAS_BIAS: tl.constexpr,
    HAS_DX: tl.constexpr, HAS_DW: tl.constexpr, HAS_DB: tl.constexpr,
):
    pid_bt = tl.program_id(0).to(tl.int64)
    i_sh = tl.program_id(1).to(tl.int64)
    i_b, i_t = pid_bt // NT, pid_bt % NT

    is_q = (i_sh < H).to(tl.int64)
    is_k = ((i_sh >= H) & (i_sh < 2 * H)).to(tl.int64)
    is_v = (i_sh >= 2 * H).to(tl.int64)
    i_h = is_q * i_sh + is_k * (i_sh - H) + is_v * (i_sh - 2 * H)
    d_cur = (1 - is_v) * K + is_v * V
    ch_base = is_q * (i_h * K) + is_k * (H * K + i_h * K) + is_v * (2 * H * K + i_h * V)

    o_t = i_t * BT + tl.arange(0, BT).to(tl.int64)
    o_d = tl.arange(0, BD).to(tl.int64)
    m_t = o_t < T
    m_d = o_d < d_cur
    i_c = ch_base + o_d

    x_base = x_ptr + i_b * stride_xb
    pre_base = pre_ptr + i_b * stride_pb
    bias_v = (
        tl.load(b_ptr + i_c, mask=m_d, other=0.0).to(tl.float32)
        if HAS_BIAS else tl.zeros([BD], dtype=tl.float32)
    )
    dx_acc = tl.zeros([BT, BD], dtype=tl.float32)

    for k in tl.static_range(K_STEPS):
        tk = o_t + k
        m_tk = tk < T
        m_tkd = m_tk[:, None] & m_d[None, :]

        z = tl.zeros([BT, BD], dtype=tl.float32) + bias_v[None, :]
        for tap in tl.static_range(W):
            src_t = tk - (W - 1 - tap)
            xv = tl.load(
                x_base + src_t[:, None] * stride_xt + i_c[None, :],
                mask=(m_tk & (src_t >= 0))[:, None] & m_d[None, :],
                other=0.0,
            ).to(tl.float32)
            if HAS_PREFIX:
                p_t = src_t + (W - 1)
                xv = xv + tl.load(
                    pre_base + p_t[:, None] * stride_pt + i_c[None, :],
                    mask=(m_tk & (src_t < 0))[:, None] & m_d[None, :],
                    other=0.0,
                ).to(tl.float32)
            wv = tl.load(w_ptr + i_c * W + tap, mask=m_d, other=0.0).to(tl.float32)
            z = z + xv * wv[None, :]

        sig = tl.sigmoid(z)
        u = tl.where(m_tkd, z * sig, 0.0)
        dsilu = sig * (1.0 + z * (1.0 - sig))

        if i_sh < H:
            off = (i_b * T + tk[:, None]) * (H * K) + i_h * K + o_d[None, :]
            dy = tl.load(dq_ptr + off, mask=m_tkd, other=0.0).to(tl.float32)
        elif i_sh < 2 * H:
            off = (i_b * T + tk[:, None]) * (H * K) + i_h * K + o_d[None, :]
            dy = tl.load(dk_ptr + off, mask=m_tkd, other=0.0).to(tl.float32)
        else:
            off = (i_b * T + tk[:, None]) * (HV * V) + i_h * V + o_d[None, :]
            dy = tl.load(dv_ptr + off, mask=m_tkd, other=0.0).to(tl.float32)

        if i_sh < 2 * H:
            rstd = tl.rsqrt(tl.sum(u * u, axis=1) + EPS)
            dot = tl.sum(dy * u, axis=1)
            du = rstd[:, None] * dy - u * (rstd * rstd * rstd * dot)[:, None]
        else:
            du = dy

        dpre = tl.where(m_tkd, du * dsilu, 0.0)
        if HAS_DX:
            w_dx = tl.load(w_ptr + i_c * W + (W - 1 - k), mask=m_d, other=0.0).to(tl.float32)
            dx_acc = dx_acc + dpre * w_dx[None, :]

        if k == 0:
            if HAS_DB:
                tl.atomic_add(db_ptr + i_c, tl.sum(dpre, axis=0), mask=m_d)
            if HAS_DW:
                for tap in tl.static_range(W):
                    src_t = o_t - (W - 1 - tap)
                    xv = tl.load(
                        x_base + src_t[:, None] * stride_xt + i_c[None, :],
                        mask=(m_t & (src_t >= 0))[:, None] & m_d[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    if HAS_PREFIX:
                        p_t = src_t + (W - 1)
                        xv = xv + tl.load(
                            pre_base + p_t[:, None] * stride_pt + i_c[None, :],
                            mask=(m_t & (src_t < 0))[:, None] & m_d[None, :],
                            other=0.0,
                        ).to(tl.float32)
                    tl.atomic_add(dw_ptr + i_c * W + tap, tl.sum(dpre * xv, axis=0), mask=m_d)

    if HAS_DX:
        dx_off = (i_b * T + o_t[:, None]) * C + i_c[None, :]
        tl.store(dx_ptr + dx_off, dx_acc.to(dx_ptr.dtype.element_ty), mask=m_t[:, None] & m_d[None, :])


class _FusedQKVConvSiLUL2NormFunc(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, prefix, num_heads, num_v_heads, head_k_dim, head_v_dim, eps):
        if not x.is_cuda or x.ndim != 3:
            raise ValueError(f"Expected 3D CUDA input x, got ndim={x.ndim}, device={x.device}")
        B, T, C = x.shape
        if num_heads <= 0 or num_v_heads <= 0:
            raise ValueError(f"num_heads and num_v_heads must be positive, got {num_heads}, {num_v_heads}")
        if not (0 < head_k_dim <= 256 and 0 < head_v_dim <= 256):
            raise ValueError(f"head dims must be in (0, 256], got head_k_dim={head_k_dim}, head_v_dim={head_v_dim}")
        expected_c = 2 * num_heads * head_k_dim + num_v_heads * head_v_dim
        if C != expected_c:
            raise ValueError(f"Expected x.shape[2]={expected_c}, got {C}")
        if weight.ndim != 2 or weight.shape[0] != C or not (1 <= weight.shape[1] <= 8) or weight.device != x.device:
            raise ValueError(
                f"Expected weight shape ({C}, W) with 1<=W<=8 on {x.device}, "
                f"got shape={tuple(weight.shape)}, device={weight.device}"
            )
        W = weight.shape[1]
        if bias is not None and (bias.ndim != 1 or bias.shape[0] != C or bias.device != x.device):
            raise ValueError(
                f"Expected bias shape ({C},) on {x.device}, got shape={tuple(bias.shape)}, device={bias.device}"
            )
        if prefix is not None and (prefix.shape != (B, W - 1, C) or prefix.device != x.device or prefix.requires_grad):
            raise ValueError(
                f"Expected non-grad prefix shape {(B, W - 1, C)} on {x.device}, "
                f"got shape={tuple(prefix.shape)}, device={prefix.device}, requires_grad={prefix.requires_grad}"
            )

        if x.stride(-1) != 1 or (torch.is_grad_enabled() and not x.is_contiguous()):
            x = x.contiguous()
        weight = weight.contiguous()
        bias = None if bias is None else bias.contiguous()
        has_prefix = prefix is not None and W > 1
        if has_prefix:
            prefix = prefix.detach().to(dtype=x.dtype)
            if prefix.stride(-1) != 1:
                prefix = prefix.contiguous()
        else:
            prefix = None

        q = torch.empty((B, T, num_heads, head_k_dim), device=x.device, dtype=x.dtype)
        k = torch.empty_like(q)
        v = torch.empty((B, T, num_v_heads, head_v_dim), device=x.device, dtype=x.dtype)

        if B > 0 and T > 0:
            bt = 1 if T == 1 else 16
            bd = max(16, triton.next_power_of_2(max(head_k_dim, head_v_dim)))
            nt = triton.cdiv(T, bt)
            pre_arg = x if prefix is None else prefix
            with torch.cuda.device(x.device):
                _qkv_conv_silu_l2norm_fwd_kernel[(B * nt, 2 * num_heads + num_v_heads)](
                    x, pre_arg, weight, weight if bias is None else bias, q, k, v,
                    x.stride(0), x.stride(1), pre_arg.stride(0), pre_arg.stride(1),
                    T, nt,
                    H=num_heads, HV=num_v_heads, K=head_k_dim, V=head_v_dim,
                    W=W, BT=bt, BD=bd, EPS=eps,
                    HAS_PREFIX=has_prefix, HAS_BIAS=bias is not None,
                    num_warps=4,
                )

        ctx.save_for_backward(x, weight, bias, prefix)
        ctx.meta = (num_heads, num_v_heads, head_k_dim, head_v_dim, eps, has_prefix)
        return q, k, v

    @staticmethod
    @once_differentiable
    def backward(ctx, dq, dk, dv):
        x, weight, bias, prefix = ctx.saved_tensors
        num_heads, num_v_heads, head_k_dim, head_v_dim, eps, has_prefix = ctx.meta
        need_dx = ctx.needs_input_grad[0]
        need_dw = ctx.needs_input_grad[1]
        need_db = bias is not None and ctx.needs_input_grad[2]
        if not (need_dx or need_dw or need_db):
            return None, None, None, None, None, None, None, None, None

        B, T, C = x.shape
        W = weight.shape[1]
        if B == 0 or T == 0:
            dx = torch.empty((B, T, C), device=x.device, dtype=x.dtype) if need_dx else None
            dweight = torch.zeros_like(weight) if need_dw else None
            dbias = torch.zeros_like(bias) if need_db else None
            return dx, dweight, dbias, None, None, None, None, None, None

        dq = torch.zeros((B, T, num_heads, head_k_dim), device=x.device, dtype=x.dtype) if dq is None else dq.contiguous()
        dk = torch.zeros((B, T, num_heads, head_k_dim), device=x.device, dtype=x.dtype) if dk is None else dk.contiguous()
        dv = torch.zeros((B, T, num_v_heads, head_v_dim), device=x.device, dtype=x.dtype) if dv is None else dv.contiguous()

        bt = 1 if T == 1 else 64
        bd = max(16, triton.next_power_of_2(max(head_k_dim, head_v_dim)))
        nt = triton.cdiv(T, bt)
        pre_arg = x if prefix is None else prefix

        dx = torch.empty((B, T, C), device=x.device, dtype=x.dtype) if need_dx else None
        dw_f = torch.zeros((C, W), device=x.device, dtype=torch.float32) if need_dw else None
        db_f = torch.zeros((C,), device=x.device, dtype=torch.float32) if need_db else None
        dummy_f32 = None if (dw_f is not None and db_f is not None) else torch.empty(0, device=x.device, dtype=torch.float32)

        with torch.cuda.device(x.device):
            _qkv_conv_silu_l2norm_bwd_kernel[(B * nt, 2 * num_heads + num_v_heads)](
                x, pre_arg, weight, weight if bias is None else bias, dq, dk, dv,
                x if dx is None else dx,
                dummy_f32 if dw_f is None else dw_f,
                dummy_f32 if db_f is None else db_f,
                x.stride(0), x.stride(1), pre_arg.stride(0), pre_arg.stride(1),
                T, nt,
                C=C, H=num_heads, HV=num_v_heads, K=head_k_dim, V=head_v_dim,
                W=W, K_STEPS=W if need_dx else 1, BT=bt, BD=bd, EPS=eps,
                HAS_PREFIX=has_prefix, HAS_BIAS=bias is not None,
                HAS_DX=need_dx, HAS_DW=need_dw, HAS_DB=need_db,
                num_warps=4 if bt * bd <= 4096 else 8,
            )

        dweight = None if dw_f is None else dw_f.to(weight.dtype)
        dbias = None if db_f is None else db_f.to(bias.dtype)
        return dx, dweight, dbias, None, None, None, None, None, None


@torch._dynamo.disable
def fused_qkv_conv_silu_l2norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    num_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    prefix: torch.Tensor | None = None,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _FusedQKVConvSiLUL2NormFunc.apply(
        x, weight, bias, prefix, num_heads, num_v_heads, head_k_dim, head_v_dim, float(eps)
    )


def can_fuse_qkv_conv_silu_l2norm(x: torch.Tensor, head_k_dim: int, head_v_dim: int, kernel_size: int) -> bool:
    return (
        x.is_cuda
        and x.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and 0 < head_k_dim <= 256
        and 0 < head_v_dim <= 256
        and 1 <= kernel_size <= 8
    )
