from __future__ import annotations

import os
import torch
from torch.autograd.function import once_differentiable
import triton
import triton.language as tl

from speed.fp8.compressed_mlp import record_wave20_hit
from .conv_norm_tilelang import (
    _BWD_G_TOKENS as _TL_BWD_G_TOKENS,
    can_use_tilelang_conv_norm,
    can_use_tilelang_conv_norm_bwd_fp8,
    get_tilelang_conv_norm_stats,
    record_tilelang_conv_norm_fallback,
    record_tilelang_conv_norm_hit,
    run_tilelang_conv_norm_bwd_fp8_into,
    run_tilelang_conv_norm_bwd_into,
    run_tilelang_conv_norm_fwd_into,
)


def _gdn2_conv_pack_qk2_enabled() -> bool:
    val = os.environ.get("GDN2_CONV_PACK_QK2", "1").strip()
    if val not in ("0", "1"):
        raise ValueError(f"Invalid GDN2_CONV_PACK_QK2={val!r}; expected '0' or '1'")
    return val == "1"


_FUSED_CONV_NORM_STATS: dict[str, object] = {
    "fwd_hits": 0,
    "bwd_hits": 0,
    "bwd_single_pass_hits": 0,
    "bwd_legacy_2pass_hits": 0,
    "last_fallback_reason": None,
}


def get_fused_conv_norm_stats(reset: bool = False) -> dict[str, object]:
    stats = dict(_FUSED_CONV_NORM_STATS)
    if reset:
        _FUSED_CONV_NORM_STATS["fwd_hits"] = 0
        _FUSED_CONV_NORM_STATS["bwd_hits"] = 0
        _FUSED_CONV_NORM_STATS["bwd_single_pass_hits"] = 0
        _FUSED_CONV_NORM_STATS["bwd_legacy_2pass_hits"] = 0
        _FUSED_CONV_NORM_STATS["last_fallback_reason"] = None
    return stats


def _in_checkpoint_replay_scope() -> bool:
    try:
        from fla.ops.kda import replay_cache
        active = getattr(replay_cache, "_ACTIVE_REPLAY", None)
        return active is not None and active.get() is not None
    except Exception:
        return False


@triton.jit(do_not_specialize=["T", "NT", "stride_xb", "stride_xt", "stride_pb", "stride_pt"])
def _qkv_conv_silu_l2norm_fwd_kernel(
    x_ptr, pre_ptr, w_ptr, b_ptr, q_ptr, k_ptr, v_ptr,
    stride_xb, stride_xt, stride_pb, stride_pt,
    T, NT,
    H: tl.constexpr, HV: tl.constexpr, K: tl.constexpr, V: tl.constexpr,
    W: tl.constexpr, BT: tl.constexpr, BD: tl.constexpr, EPS: tl.constexpr,
    HAS_PREFIX: tl.constexpr, HAS_BIAS: tl.constexpr,
    PACK_QK2: tl.constexpr,
):
    pid_bt = tl.program_id(0)
    i_sh = tl.program_id(1)
    i_b = (pid_bt // NT).to(tl.int64)
    i_t = pid_bt % NT

    H_HALF: tl.constexpr = H // 2
    if PACK_QK2:
        is_q = i_sh < H_HALF
        is_k = (i_sh >= H_HALF) & (i_sh < 2 * H_HALF)
        i_h = tl.where(is_q, i_sh, tl.where(is_k, i_sh - H_HALF, i_sh - 2 * H_HALF))
        ch_base = tl.where(is_q, i_h * BD, tl.where(is_k, H * K + i_h * BD, 2 * H * K + i_h * V))
        d_cur = BD
    else:
        is_q = i_sh < H
        is_k = (i_sh >= H) & (i_sh < 2 * H)
        i_h = tl.where(is_q, i_sh, tl.where(is_k, i_sh - H, i_sh - 2 * H))
        d_cur = tl.where(i_sh < 2 * H, K, V)
        ch_base = tl.where(is_q, i_h * K, tl.where(is_k, H * K + i_h * K, 2 * H * K + i_h * V))

    o_t = i_t * BT + tl.arange(0, BT)
    o_d = tl.arange(0, BD)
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
            x_base + src_t.to(tl.int64)[:, None] * stride_xt + i_c[None, :],
            mask=(m_t & (src_t >= 0))[:, None] & m_d[None, :],
            other=0.0,
        ).to(tl.float32)
        if HAS_PREFIX:
            p_t = src_t + (W - 1)
            xv = xv + tl.load(
                pre_base + p_t.to(tl.int64)[:, None] * stride_pt + i_c[None, :],
                mask=(m_t & (src_t < 0))[:, None] & m_d[None, :],
                other=0.0,
            ).to(tl.float32)
        wv = tl.load(w_ptr + i_c * W + tap, mask=m_d, other=0.0).to(tl.float32)
        acc = acc + xv * wv[None, :]

    u = tl.where(m_td, acc * tl.sigmoid(acc), 0.0)
    if PACK_QK2:
        if i_sh < 2 * H_HALF:
            u_2d = tl.reshape(u, [BT * 2, K])
            rstd = tl.rsqrt(tl.sum(u_2d * u_2d, axis=1) + EPS)
            u = tl.reshape(u_2d * rstd[:, None], [BT, BD])
    else:
        if i_sh < 2 * H:
            rstd = tl.rsqrt(tl.sum(u * u, axis=1) + EPS)
            u = u * rstd[:, None]

    row_off = i_b * T + o_t.to(tl.int64)
    if PACK_QK2:
        if i_sh < H_HALF:
            off = row_off[:, None] * (H * K) + i_h * BD + o_d[None, :]
            tl.store(q_ptr + off, u.to(q_ptr.dtype.element_ty), mask=m_td)
        elif i_sh < 2 * H_HALF:
            off = row_off[:, None] * (H * K) + i_h * BD + o_d[None, :]
            tl.store(k_ptr + off, u.to(k_ptr.dtype.element_ty), mask=m_td)
        else:
            off = row_off[:, None] * (HV * V) + i_h * V + o_d[None, :]
            tl.store(v_ptr + off, u.to(v_ptr.dtype.element_ty), mask=m_td)
    else:
        if i_sh < H:
            off = row_off[:, None] * (H * K) + i_h * K + o_d[None, :]
            tl.store(q_ptr + off, u.to(q_ptr.dtype.element_ty), mask=m_td)
        elif i_sh < 2 * H:
            off = row_off[:, None] * (H * K) + i_h * K + o_d[None, :]
            tl.store(k_ptr + off, u.to(k_ptr.dtype.element_ty), mask=m_td)
        else:
            off = row_off[:, None] * (HV * V) + i_h * V + o_d[None, :]
            tl.store(v_ptr + off, u.to(v_ptr.dtype.element_ty), mask=m_td)


@triton.jit(do_not_specialize=["T", "NT", "N_GROUPS", "stride_xb", "stride_xt", "stride_pb", "stride_pt"])
def _qkv_silu_l2norm_dpre_bwd_kernel(
    x_ptr, pre_ptr, w_ptr, b_ptr, dq_ptr, dk_ptr, dv_ptr,
    dpre_ptr, dw_partial_ptr, db_partial_ptr,
    stride_xb, stride_xt, stride_pb, stride_pt,
    T, NT, N_GROUPS,
    C: tl.constexpr, H: tl.constexpr, HV: tl.constexpr, K: tl.constexpr, V: tl.constexpr,
    W: tl.constexpr, W_PAD: tl.constexpr, G: tl.constexpr,
    BT: tl.constexpr, BD: tl.constexpr, EPS: tl.constexpr,
    HAS_PREFIX: tl.constexpr, HAS_BIAS: tl.constexpr,
    HAS_DX: tl.constexpr, HAS_DW: tl.constexpr, HAS_DB: tl.constexpr,
):
    pid_bg = tl.program_id(0).to(tl.int64)
    i_sh = tl.program_id(1).to(tl.int64)
    i_b, i_g = pid_bg // N_GROUPS, pid_bg % N_GROUPS

    is_q = (i_sh < H).to(tl.int64)
    is_k = ((i_sh >= H) & (i_sh < 2 * H)).to(tl.int64)
    is_v = (i_sh >= 2 * H).to(tl.int64)
    i_h = is_q * i_sh + is_k * (i_sh - H) + is_v * (i_sh - 2 * H)
    d_cur = (1 - is_v) * K + is_v * V
    ch_base = is_q * (i_h * K) + is_k * (H * K + i_h * K) + is_v * (2 * H * K + i_h * V)

    o_d = tl.arange(0, BD)
    m_d = o_d < d_cur
    i_c = ch_base.to(tl.int32) + o_d

    x_base = x_ptr + i_b * stride_xb
    pre_base = pre_ptr + i_b * stride_pb
    bias_v = (
        tl.load(b_ptr + i_c, mask=m_d, other=0.0).to(tl.float32)
        if HAS_BIAS else tl.zeros([BD], dtype=tl.float32)
    )

    db_acc = tl.zeros([BD], dtype=tl.float32)
    dw_acc = tl.zeros([W_PAD, BD], dtype=tl.float32)
    o_w = tl.arange(0, W_PAD)

    for g_step in range(G):
        i_t = i_g * G + g_step
        if i_t < NT:
            o_t = i_t * BT + tl.arange(0, BT)
            m_t = o_t < T
            m_td = m_t[:, None] & m_d[None, :]

            z = tl.zeros([BT, BD], dtype=tl.float32) + bias_v[None, :]
            for tap in tl.static_range(W):
                src_t = o_t - (W - 1 - tap)
                xv = tl.load(
                    x_base + src_t.to(tl.int64)[:, None] * stride_xt + i_c[None, :],
                    mask=(m_t & (src_t >= 0))[:, None] & m_d[None, :],
                    other=0.0,
                ).to(tl.float32)
                if HAS_PREFIX:
                    p_t = src_t + (W - 1)
                    xv = xv + tl.load(
                        pre_base + p_t.to(tl.int64)[:, None] * stride_pt + i_c[None, :],
                        mask=(m_t & (src_t < 0))[:, None] & m_d[None, :],
                        other=0.0,
                    ).to(tl.float32)
                wv = tl.load(w_ptr + i_c * W + tap, mask=m_d, other=0.0).to(tl.float32)
                z = z + xv * wv[None, :]

            sig = tl.sigmoid(z)
            u = tl.where(m_td, z * sig, 0.0)
            # Compute dsilu and release z before loading dy to curb live register peak.
            dsilu = sig * (1.0 + z * (1.0 - sig))

            row_off = i_b * T + o_t.to(tl.int64)
            if i_sh < H:
                off = row_off[:, None] * (H * K) + i_h * K + o_d[None, :]
                dy = tl.load(dq_ptr + off, mask=m_td, other=0.0).to(tl.float32)
            elif i_sh < 2 * H:
                off = row_off[:, None] * (H * K) + i_h * K + o_d[None, :]
                dy = tl.load(dk_ptr + off, mask=m_td, other=0.0).to(tl.float32)
            else:
                off = row_off[:, None] * (HV * V) + i_h * V + o_d[None, :]
                dy = tl.load(dv_ptr + off, mask=m_td, other=0.0).to(tl.float32)

            if i_sh < 2 * H:
                rstd = tl.rsqrt(tl.sum(u * u, axis=1) + EPS)
                dot = tl.sum(dy * u, axis=1)
                du = rstd[:, None] * dy - u * (rstd * rstd * rstd * dot)[:, None]
            else:
                du = dy

            dpre = tl.where(m_td, du * dsilu, 0.0)
            if HAS_DX:
                dpre_off = row_off[:, None] * C + i_c[None, :]
                tl.store(dpre_ptr + dpre_off, dpre, mask=m_td)

            if HAS_DB:
                db_acc = db_acc + tl.sum(dpre, axis=0)
            if HAS_DW:
                for tap in tl.static_range(W):
                    src_t = o_t - (W - 1 - tap)
                    xv = tl.load(
                        x_base + src_t.to(tl.int64)[:, None] * stride_xt + i_c[None, :],
                        mask=(m_t & (src_t >= 0))[:, None] & m_d[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    if HAS_PREFIX:
                        p_t = src_t + (W - 1)
                        xv = xv + tl.load(
                            pre_base + p_t.to(tl.int64)[:, None] * stride_pt + i_c[None, :],
                            mask=(m_t & (src_t < 0))[:, None] & m_d[None, :],
                            other=0.0,
                        ).to(tl.float32)
                    partial_tap = tl.sum(dpre * xv, axis=0)
                    dw_acc = dw_acc + tl.where(o_w[:, None] == tap, partial_tap[None, :], 0.0)

    if HAS_DB:
        tl.store(db_partial_ptr + pid_bg * C + i_c, db_acc, mask=m_d)
    if HAS_DW:
        dw_off = (pid_bg * C + i_c[None, :]) * W + o_w[:, None]
        tl.store(dw_partial_ptr + dw_off, dw_acc, mask=(o_w < W)[:, None] & m_d[None, :])


@triton.jit(do_not_specialize=["T", "N_GROUPS", "stride_xb", "stride_xt", "stride_pb", "stride_pt"])
def _qkv_conv_silu_l2norm_bwd_w4_fused_kernel(
    x_ptr, pre_ptr, w_ptr, b_ptr, dq_ptr, dk_ptr, dv_ptr,
    dx_ptr, dw_partial_ptr, db_partial_ptr,
    scale_ptr, amax_i32_ptr,
    stride_xb, stride_xt, stride_pb, stride_pt,
    T, N_GROUPS,
    C: tl.constexpr, H: tl.constexpr, HV: tl.constexpr, K: tl.constexpr, V: tl.constexpr,
    G_TOKENS: tl.constexpr, BD: tl.constexpr, EPS: tl.constexpr,
    HAS_PREFIX: tl.constexpr, HAS_BIAS: tl.constexpr,
    HAS_DX: tl.constexpr, HAS_DW: tl.constexpr, HAS_DB: tl.constexpr,
    PACK_QK2: tl.constexpr,
    WRITE_FP8_E5M2: tl.constexpr,
):
    """Wave 5-P0A + Wave 20 PACK_QK2: Single-pass sliding-window backward for W=4 causal conv1d + SiLU + QK L2Norm."""
    pid_bg = tl.program_id(0).to(tl.int64)
    i_sh = tl.program_id(1)
    i_b, i_g = pid_bg // N_GROUPS, pid_bg % N_GROUPS

    t_start = i_g * G_TOKENS
    if t_start >= T:
        return

    H_HALF: tl.constexpr = H // 2
    if PACK_QK2:
        is_q = i_sh < H_HALF
        is_k = (i_sh >= H_HALF) & (i_sh < 2 * H_HALF)
        i_h = tl.where(is_q, i_sh, tl.where(is_k, i_sh - H_HALF, i_sh - 2 * H_HALF))
        ch_base = tl.where(is_q, i_h * BD, tl.where(is_k, H * K + i_h * BD, 2 * H * K + i_h * V))
        d_cur = BD
    else:
        is_q = i_sh < H
        is_k = (i_sh >= H) & (i_sh < 2 * H)
        i_h = tl.where(is_q, i_sh, tl.where(is_k, i_sh - H, i_sh - 2 * H))
        d_cur = tl.where(i_sh < 2 * H, K, V)
        ch_base = tl.where(is_q, i_h * K, tl.where(is_k, H * K + i_h * K, 2 * H * K + i_h * V))

    o_d = tl.arange(0, BD)
    m_d = o_d < d_cur
    i_c = ch_base + o_d

    x_base = x_ptr + i_b * stride_xb
    pre_base = pre_ptr + i_b * stride_pb
    w0 = tl.load(w_ptr + i_c * 4 + 0, mask=m_d, other=0.0).to(tl.float32)
    w1 = tl.load(w_ptr + i_c * 4 + 1, mask=m_d, other=0.0).to(tl.float32)
    w2 = tl.load(w_ptr + i_c * 4 + 2, mask=m_d, other=0.0).to(tl.float32)
    w3 = tl.load(w_ptr + i_c * 4 + 3, mask=m_d, other=0.0).to(tl.float32)
    bias_v = (
        tl.load(b_ptr + i_c, mask=m_d, other=0.0).to(tl.float32)
        if HAS_BIAS else tl.zeros([BD], dtype=tl.float32)
    )

    # Preload 3 causal history taps x_eff[t_start - 3], [t_start - 2], [t_start - 1]
    s3 = t_start - 3
    xm3 = tl.load(x_base + s3 * stride_xt + i_c, mask=m_d & (s3 >= 0), other=0.0).to(tl.float32)
    if HAS_PREFIX:
        xm3 = xm3 + tl.load(pre_base + (s3 + 3) * stride_pt + i_c, mask=m_d & (s3 < 0) & (s3 >= -3), other=0.0).to(tl.float32)
    s2 = t_start - 2
    xm2 = tl.load(x_base + s2 * stride_xt + i_c, mask=m_d & (s2 >= 0), other=0.0).to(tl.float32)
    if HAS_PREFIX:
        xm2 = xm2 + tl.load(pre_base + (s2 + 3) * stride_pt + i_c, mask=m_d & (s2 < 0) & (s2 >= -3), other=0.0).to(tl.float32)
    s1 = t_start - 1
    xm1 = tl.load(x_base + s1 * stride_xt + i_c, mask=m_d & (s1 >= 0), other=0.0).to(tl.float32)
    if HAS_PREFIX:
        xm1 = xm1 + tl.load(pre_base + (s1 + 3) * stride_pt + i_c, mask=m_d & (s1 < 0) & (s1 >= -3), other=0.0).to(tl.float32)

    db_acc = tl.zeros([BD], dtype=tl.float32)
    dw0 = tl.zeros([BD], dtype=tl.float32)
    dw1 = tl.zeros([BD], dtype=tl.float32)
    dw2 = tl.zeros([BD], dtype=tl.float32)
    dw3 = tl.zeros([BD], dtype=tl.float32)

    dx_m3 = tl.zeros([BD], dtype=tl.float32)
    dx_m2 = tl.zeros([BD], dtype=tl.float32)
    dx_m1 = tl.zeros([BD], dtype=tl.float32)
    fp8_scale = tl.load(scale_ptr).to(tl.float32) if WRITE_FP8_E5M2 else 1.0
    cta_amax = 0.0

    b_t_base = i_b * T
    if PACK_QK2:
        if i_sh < H_HALF:
            dy_base = dq_ptr + i_h * BD + o_d
            dy_stride_t = H * K
        elif i_sh < 2 * H_HALF:
            dy_base = dk_ptr + i_h * BD + o_d
            dy_stride_t = H * K
        else:
            dy_base = dv_ptr + i_h * V + o_d
            dy_stride_t = HV * V
    else:
        if i_sh < H:
            dy_base = dq_ptr + i_h * K + o_d
            dy_stride_t = H * K
        elif i_sh < 2 * H:
            dy_base = dk_ptr + i_h * K + o_d
            dy_stride_t = H * K
        else:
            dy_base = dv_ptr + i_h * V + o_d
            dy_stride_t = HV * V

    # When HAS_DX, march 3 extra halo steps so dx[t_end - 3 .. t_end - 1] collect all 4 taps.
    n_valid = tl.minimum(G_TOKENS, T - t_start)
    n_steps = n_valid + (3 if HAS_DX else 0)
    for step in range(0, n_steps):
        t = t_start + step
        if t < T:
            x0 = tl.load(x_base + t * stride_xt + i_c, mask=m_d, other=0.0).to(tl.float32)
            z = bias_v + w0 * xm3 + w1 * xm2 + w2 * xm1 + w3 * x0
            sig = tl.sigmoid(z)
            u = tl.where(m_d, z * sig, 0.0)
            dsilu = sig * (1.0 + z * (1.0 - sig))

            dy = tl.load(dy_base + (b_t_base + t) * dy_stride_t, mask=m_d, other=0.0).to(tl.float32)
            if PACK_QK2:
                if i_sh < 2 * H_HALF:
                    u_pair = tl.reshape(u, [2, K])
                    dy_pair = tl.reshape(dy, [2, K])
                    rstd = tl.rsqrt(tl.sum(u_pair * u_pair, axis=1) + EPS)
                    dot = tl.sum(dy_pair * u_pair, axis=1)
                    du = tl.reshape(
                        rstd[:, None] * dy_pair - u_pair * (rstd * rstd * rstd * dot)[:, None],
                        [BD],
                    )
                else:
                    du = dy
            else:
                if i_sh < 2 * H:
                    rstd = tl.rsqrt(tl.sum(u * u, axis=0) + EPS)
                    dot = tl.sum(dy * u, axis=0)
                    du = rstd * dy - u * (rstd * rstd * rstd * dot)
                else:
                    du = dy
            dpre = tl.where(m_d, du * dsilu, 0.0)

            if step < G_TOKENS:
                if HAS_DB:
                    db_acc = db_acc + dpre
                if HAS_DW:
                    dw0 = dw0 + dpre * xm3
                    dw1 = dw1 + dpre * xm2
                    dw2 = dw2 + dpre * xm1
                    dw3 = dw3 + dpre * x0
            xm3 = xm2
            xm2 = xm1
            xm1 = x0
        else:
            dpre = tl.zeros([BD], dtype=tl.float32)

        if HAS_DX:
            dx_m3 = dx_m3 + dpre * w0
            dx_m2 = dx_m2 + dpre * w1
            dx_m1 = dx_m1 + dpre * w2
            dx_0 = dpre * w3
            if step >= 3:
                s_out = t - 3
                if s_out < T:
                    if WRITE_FP8_E5M2:
                        dx_bf = dx_m3.to(x_ptr.dtype.element_ty).to(tl.float32)
                        row_amax = tl.max(tl.where(m_d, tl.abs(dx_bf), 0.0), axis=0)
                        cta_amax = tl.maximum(cta_amax, row_amax)
                        dq_u32 = tl.inline_asm_elementwise(
                            asm="{ .reg .b16 tmp; cvt.rn.satfinite.e5m2x2.f32 tmp, $1, $1; cvt.u32.u16 $0, tmp; }",
                            constraints="=r,f",
                            args=[dx_bf * fp8_scale],
                            dtype=tl.int32,
                            is_pure=True,
                            pack=1,
                        )
                        tl.store(
                            dx_ptr + (b_t_base + s_out) * C + i_c,
                            dq_u32.to(tl.uint8),
                            mask=m_d,
                        )
                    else:
                        tl.store(
                            dx_ptr + (b_t_base + s_out) * C + i_c,
                            dx_m3.to(dx_ptr.dtype.element_ty),
                            mask=m_d,
                        )
            dx_m3 = dx_m2
            dx_m2 = dx_m1
            dx_m1 = dx_0

    if HAS_DX and WRITE_FP8_E5M2:
        amax_i32 = cta_amax.to(tl.int32, bitcast=True)
        if amax_i32 > tl.load(amax_i32_ptr, cache_modifier=".cg"):
            tl.atomic_max(amax_i32_ptr, amax_i32)

    if HAS_DB:
        tl.store(db_partial_ptr + pid_bg * C + i_c, db_acc, mask=m_d)
    if HAS_DW:
        dw_row = dw_partial_ptr + (pid_bg * C + i_c) * 4
        tl.store(dw_row + 0, dw0, mask=m_d)
        tl.store(dw_row + 1, dw1, mask=m_d)
        tl.store(dw_row + 2, dw2, mask=m_d)
        tl.store(dw_row + 3, dw3, mask=m_d)


@triton.jit(do_not_specialize=["T", "NT"])
def _qkv_conv_dx_bwd_kernel(
    dpre_ptr, w_ptr, dx_ptr,
    T, NT,
    C: tl.constexpr, W: tl.constexpr, BT: tl.constexpr, BD: tl.constexpr,
):
    pid_bt = tl.program_id(0).to(tl.int64)
    pid_c = tl.program_id(1)
    i_b, i_t = pid_bt // NT, pid_bt % NT

    o_t = i_t * BT + tl.arange(0, BT)
    i_c = pid_c * BD + tl.arange(0, BD)
    m_t = o_t < T
    m_c = i_c < C

    dx_acc = tl.zeros([BT, BD], dtype=tl.float32)
    for k in tl.static_range(W):
        tk = o_t + k
        m_tk = tk < T
        dpre_v = tl.load(
            dpre_ptr + (i_b * T + tk.to(tl.int64)[:, None]) * C + i_c[None, :],
            mask=m_tk[:, None] & m_c[None, :],
            other=0.0,
        ).to(tl.float32)
        w_v = tl.load(w_ptr + i_c * W + (W - 1 - k), mask=m_c, other=0.0).to(tl.float32)
        dx_acc = dx_acc + dpre_v * w_v[None, :]

    dx_off = (i_b * T + o_t.to(tl.int64)[:, None]) * C + i_c[None, :]
    tl.store(dx_ptr + dx_off, dx_acc.to(dx_ptr.dtype.element_ty), mask=m_t[:, None] & m_c[None, :])


class _FusedQKVConvSiLUL2NormFunc(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, prefix, num_heads, num_v_heads, head_k_dim, head_v_dim, eps, dx_fp8_box=None):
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

        if x.stride(-1) != 1 or (
            torch.is_grad_enabled() and not x.is_contiguous() and not _in_checkpoint_replay_scope()
        ):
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

        if B > 0 and T > 0:
            from speed.gdn2.cuda_kernels import (
                can_use_cuda_conv_norm_fwd,
                parse_gdn2_cuda_env,
                record_gdn2_cuda_fallback,
                record_gdn2_cuda_hit,
                run_cuda_conv_norm_fwd,
            )

            use_cuda_fwd, cuda_fwd_reason = can_use_cuda_conv_norm_fwd(
                x=x,
                weight=weight,
                bias=bias,
                prefix=prefix,
                num_heads=num_heads,
                num_v_heads=num_v_heads,
                head_k_dim=head_k_dim,
                head_v_dim=head_v_dim,
                eps=eps,
            )
            used_cuda_fwd = False
            if use_cuda_fwd:
                try:
                    with torch.cuda.device(x.device):
                        q, k, v = run_cuda_conv_norm_fwd(
                            x=x,
                            weight=weight,
                            bias=bias,
                            prefix=prefix,
                            num_heads=num_heads,
                            num_v_heads=num_v_heads,
                            head_k_dim=head_k_dim,
                            head_v_dim=head_v_dim,
                            eps=eps,
                        )
                    record_gdn2_cuda_hit("conv_fwd")
                    _FUSED_CONV_NORM_STATS["fwd_hits"] += 1
                    used_cuda_fwd = True
                except Exception as exc:
                    if parse_gdn2_cuda_env().conv_norm_fwd_require:
                        raise
                    record_gdn2_cuda_fallback("conv_fwd", f"cuda_exec_failed:{type(exc).__name__}")
            elif cuda_fwd_reason not in ("disabled", "yielded_to_require_tilelang"):
                record_gdn2_cuda_fallback("conv_fwd", cuda_fwd_reason)

            if not used_cuda_fwd:
                q = torch.empty((B, T, num_heads, head_k_dim), device=x.device, dtype=x.dtype)
                k = torch.empty_like(q)
                v = torch.empty((B, T, num_v_heads, head_v_dim), device=x.device, dtype=x.dtype)
                pack_qk2_enabled = _gdn2_conv_pack_qk2_enabled()
                bd = max(16, triton.next_power_of_2(max(head_k_dim, head_v_dim)))
                pack_qk2 = (
                    pack_qk2_enabled
                    and (num_heads % 2 == 0)
                    and (2 * head_k_dim == bd)
                    and (head_v_dim == bd)
                )
                use_tl, tl_reason = can_use_tilelang_conv_norm(
                    x=x,
                    weight=weight,
                    bias=bias,
                    prefix=prefix,
                    num_heads=num_heads,
                    num_v_heads=num_v_heads,
                    head_k_dim=head_k_dim,
                    head_v_dim=head_v_dim,
                    pack_qk2_enabled=pack_qk2_enabled,
                    is_backward=False,
                )
                if use_tl:
                    with torch.cuda.device(x.device):
                        run_tilelang_conv_norm_fwd_into(
                            x=x,
                            weight=weight,
                            bias=bias,
                            prefix=prefix,
                            q=q,
                            k=k,
                            v=v,
                            num_heads=num_heads,
                            head_k_dim=head_k_dim,
                            head_v_dim=head_v_dim,
                            eps=eps,
                        )
                    record_tilelang_conv_norm_hit("fwd")
                else:
                    record_tilelang_conv_norm_fallback("fwd", tl_reason)
                    bt = 1 if T == 1 else 16
                    nt = triton.cdiv(T, bt)
                    pre_arg = x if prefix is None else prefix
                    grid_heads = (num_heads + num_v_heads) if pack_qk2 else (2 * num_heads + num_v_heads)
                    with torch.cuda.device(x.device):
                        _qkv_conv_silu_l2norm_fwd_kernel[(B * nt, grid_heads)](
                            x, pre_arg, weight, weight if bias is None else bias, q, k, v,
                            x.stride(0), x.stride(1), pre_arg.stride(0), pre_arg.stride(1),
                            T, nt,
                            H=num_heads, HV=num_v_heads, K=head_k_dim, V=head_v_dim,
                            W=W, BT=bt, BD=bd, EPS=eps,
                            HAS_PREFIX=has_prefix, HAS_BIAS=bias is not None,
                            PACK_QK2=pack_qk2,
                            num_warps=4,
                        )
                _FUSED_CONV_NORM_STATS["fwd_hits"] += 1
                if pack_qk2:
                    record_wave20_hit("conv_pack_qk2_fwd_hits")
        else:
            q = torch.empty((B, T, num_heads, head_k_dim), device=x.device, dtype=x.dtype)
            k = torch.empty_like(q)
            v = torch.empty((B, T, num_v_heads, head_v_dim), device=x.device, dtype=x.dtype)

        ctx.save_for_backward(x, weight, bias, prefix)
        ctx.meta = (num_heads, num_v_heads, head_k_dim, head_v_dim, eps, has_prefix)
        ctx.dx_fp8_box = dx_fp8_box
        return q, k, v

    @staticmethod
    @once_differentiable
    def backward(ctx, dq, dk, dv):
        x, weight, bias, prefix = ctx.saved_tensors
        num_heads, num_v_heads, head_k_dim, head_v_dim, eps, has_prefix = ctx.meta
        dx_fp8_box = getattr(ctx, "dx_fp8_box", None)
        need_dx = ctx.needs_input_grad[0]
        need_dw = ctx.needs_input_grad[1]
        need_db = bias is not None and ctx.needs_input_grad[2]
        if not (need_dx or need_dw or need_db):
            return None, None, None, None, None, None, None, None, None, None

        B, T, C = x.shape
        W = weight.shape[1]
        if B == 0 or T == 0:
            dx = torch.empty((B, T, C), device=x.device, dtype=x.dtype) if need_dx else None
            dweight = torch.zeros_like(weight) if need_dw else None
            dbias = torch.zeros_like(bias) if need_db else None
            return dx, dweight, dbias, None, None, None, None, None, None, None

        dq = torch.zeros((B, T, num_heads, head_k_dim), device=x.device, dtype=x.dtype) if dq is None else dq.contiguous()
        dk = torch.zeros((B, T, num_heads, head_k_dim), device=x.device, dtype=x.dtype) if dk is None else dk.contiguous()
        dv = torch.zeros((B, T, num_v_heads, head_v_dim), device=x.device, dtype=x.dtype) if dv is None else dv.contiguous()

        bd = max(16, triton.next_power_of_2(max(head_k_dim, head_v_dim)))
        pre_arg = x if prefix is None else prefix
        want_single_pass = os.environ.get("GDN2_FUSED_CONV_BWD", "1") == "1"
        require_fused = os.environ.get("GDN2_REQUIRE_FUSED", "0") == "1"

        pack_qk2_enabled = _gdn2_conv_pack_qk2_enabled()

        # Phase 1 M3b: Pure CUDA conv-silu-l2norm backward (<=31 KiB SMEM, 3 CTAs/SM,
        # direct L2 atomicAdd dw/db, fused Wave 27 E5M2 row+col+amax epilogue).
        # Evaluated unconditionally so GDN2_REQUIRE_CUDA_CONV_NORM_BWD=1 fails closed
        # even when GDN2_FUSED_CONV_BWD=0 or W != 4.
        from speed.gdn2.cuda_kernels import (
            can_use_cuda_conv_norm_bwd,
            can_use_cuda_conv_norm_bwd_e5m2,
            parse_gdn2_cuda_env,
            record_gdn2_cuda_fallback,
            record_gdn2_cuda_hit,
            run_cuda_conv_norm_bwd_bf16,
            run_cuda_conv_norm_bwd_e5m2,
        )

        use_cuda_bwd, cuda_bwd_reason = can_use_cuda_conv_norm_bwd(
            x=x,
            weight=weight,
            bias=bias,
            prefix=prefix,
            dq=dq,
            dk=dk,
            dv=dv,
            num_heads=num_heads,
            num_v_heads=num_v_heads,
            head_k_dim=head_k_dim,
            head_v_dim=head_v_dim,
            want_single_pass=want_single_pass,
        )
        if use_cuda_bwd:
            try:
                use_cuda_fp8 = False
                if need_dx and dx_fp8_box is not None and dx_fp8_box.get("quantizer") is not None:
                    use_cuda_fp8, _cuda_fp8_reason = can_use_cuda_conv_norm_bwd_e5m2(
                        x=x,
                        bias=bias,
                        need_db=need_db,
                        quantizer=dx_fp8_box["quantizer"],
                    )
                if use_cuda_fp8:
                    from speed.fp8.compressed_mlp import _wrap_fp8_storage

                    in_go_q = dx_fp8_box["quantizer"]
                    need_wgrad = bool(dx_fp8_box.get("need_wgrad", True))
                    M_fp8 = B * T
                    dx_e5m2_row = torch.empty((M_fp8, C), device=x.device, dtype=torch.float8_e5m2)
                    dx_e5m2_col = (
                        torch.empty((C, M_fp8), device=x.device, dtype=torch.float8_e5m2)
                        if need_wgrad
                        else None
                    )
                    scale_inv = torch.reciprocal(in_go_q.scale)
                    with torch.cuda.device(x.device):
                        dweight, dbias = run_cuda_conv_norm_bwd_e5m2(
                            x=x,
                            weight=weight,
                            bias=bias,
                            prefix=prefix,
                            dq=dq,
                            dk=dk,
                            dv=dv,
                            dx_row_e5m2=dx_e5m2_row,
                            dx_col_e5m2=dx_e5m2_col,
                            fp8_scale=in_go_q.scale,
                            fp8_amax=in_go_q.amax,
                            num_heads=num_heads,
                            num_v_heads=num_v_heads,
                            head_k_dim=head_k_dim,
                            head_v_dim=head_v_dim,
                            eps=eps,
                            need_dw=need_dw,
                            need_db=need_db,
                        )
                    dx_fp8_box["quantized_grad"] = _wrap_fp8_storage(
                        dx_e5m2_row, dx_e5m2_col, in_go_q, scale_inv, in_go_q.dtype
                    )
                    dx = x.new_empty((1,), dtype=x.dtype).expand_as(x)
                    record_gdn2_cuda_hit("conv_bwd_e5m2")
                else:
                    with torch.cuda.device(x.device):
                        dx, dweight, dbias = run_cuda_conv_norm_bwd_bf16(
                            x=x,
                            weight=weight,
                            bias=bias,
                            prefix=prefix,
                            dq=dq,
                            dk=dk,
                            dv=dv,
                            num_heads=num_heads,
                            num_v_heads=num_v_heads,
                            head_k_dim=head_k_dim,
                            head_v_dim=head_v_dim,
                            eps=eps,
                            need_dx=need_dx,
                            need_dw=need_dw,
                            need_db=need_db,
                        )
                    record_gdn2_cuda_hit("conv_bwd_bf16")
                _FUSED_CONV_NORM_STATS["bwd_single_pass_hits"] += 1
                _FUSED_CONV_NORM_STATS["bwd_hits"] += 1
                return dx, dweight, dbias, None, None, None, None, None, None, None
            except Exception as exc:
                if parse_gdn2_cuda_env().conv_norm_require:
                    raise
                record_gdn2_cuda_fallback("conv_bwd", f"cuda_exec_failed:{type(exc).__name__}")
        elif cuda_bwd_reason != "disabled":
            record_gdn2_cuda_fallback("conv_bwd", cuda_bwd_reason)

        use_tl_bwd, tl_bwd_reason = can_use_tilelang_conv_norm(
            x=x,
            weight=weight,
            bias=bias,
            prefix=prefix,
            num_heads=num_heads,
            num_v_heads=num_v_heads,
            head_k_dim=head_k_dim,
            head_v_dim=head_v_dim,
            pack_qk2_enabled=pack_qk2_enabled,
            is_backward=True,
            want_single_pass=want_single_pass,
            dq=dq,
            dk=dk,
            dv=dv,
        )

        if want_single_pass and W == 4:
            pack_qk2 = (
                pack_qk2_enabled
                and (num_heads % 2 == 0)
                and (2 * head_k_dim == bd)
                and (head_v_dim == bd)
            )
            use_fused_dx_fp8 = (
                need_dx
                and dx_fp8_box is not None
                and dx_fp8_box.get("quantizer") is not None
                and ((B * T) % 16 == 0)
                and (C % 16 == 0)
                and os.environ.get("GDN2_REQUIRE_TILELANG_CONV_NORM", "0") != "1"
            )
            # Wave 27: when TileLang services this backward, fuse E5M2 row + col + amax straight into
            # the TileLang epilogue (no BF16 dx round-trip, no separate transpose kernel).
            use_tl_fp8 = False
            tl_fp8_reason = "not_armed"
            if use_tl_bwd and need_dx and dx_fp8_box is not None and dx_fp8_box.get("quantizer") is not None:
                use_tl_fp8, tl_fp8_reason = can_use_tilelang_conv_norm_bwd_fp8(
                    x=x,
                    bias=bias,
                    need_dw=need_dw,
                    need_db=need_db,
                    need_wgrad=bool(dx_fp8_box.get("need_wgrad", True)),
                    quantizer=dx_fp8_box["quantizer"],
                )
                if not use_tl_fp8:
                    record_tilelang_conv_norm_fallback("bwd_fp8", tl_fp8_reason)
            if use_tl_fp8:
                from speed.fp8.compressed_mlp import _wrap_fp8_storage

                in_go_q = dx_fp8_box["quantizer"]
                M_fp8 = B * T
                n_groups = triton.cdiv(T, _TL_BWD_G_TOKENS)
                total_groups = B * n_groups
                dx_e5m2_row = torch.empty((M_fp8, C), device=x.device, dtype=torch.float8_e5m2)
                dx_e5m2_col = torch.empty((C, M_fp8), device=x.device, dtype=torch.float8_e5m2)
                dw_partial = torch.empty((total_groups, C, W), device=x.device, dtype=torch.float32)
                db_partial = torch.empty((total_groups, C), device=x.device, dtype=torch.float32) if need_db else None
                scale_inv = torch.reciprocal(in_go_q.scale)
                with torch.cuda.device(x.device):
                    run_tilelang_conv_norm_bwd_fp8_into(
                        x=x,
                        weight=weight,
                        bias=bias,
                        prefix=prefix,
                        dq=dq,
                        dk=dk,
                        dv=dv,
                        dx_row=dx_e5m2_row,
                        dx_col=dx_e5m2_col,
                        scale=in_go_q.scale,
                        amax=in_go_q.amax,
                        dw_partial=dw_partial,
                        db_partial=db_partial,
                        num_heads=num_heads,
                        head_k_dim=head_k_dim,
                        head_v_dim=head_v_dim,
                        eps=eps,
                    )
                dx_fp8_box["quantized_grad"] = _wrap_fp8_storage(
                    dx_e5m2_row, dx_e5m2_col, in_go_q, scale_inv, in_go_q.dtype
                )
                # Placeholder grad for qkv_raw: the fused GDN-2 TE frontend consumes the boxed E5M2
                # tensor instead (qkv_raw has no other differentiable consumer; conv caches detach).
                dx = x.new_empty((1,), dtype=x.dtype).expand_as(x)
                record_tilelang_conv_norm_hit("bwd")
                record_tilelang_conv_norm_hit("bwd_fp8")
            elif use_fused_dx_fp8 and not use_tl_bwd:
                from speed.fp8.compressed_mlp import _e4m3_transpose_2d_kernel, _wrap_fp8_storage

                in_go_q = dx_fp8_box["quantizer"]
                need_wgrad = bool(dx_fp8_box.get("need_wgrad", True))
                g_tokens = 128 if T >= 128 else (64 if T >= 64 else max(1, triton.next_power_of_2(T)))
                n_groups = triton.cdiv(T, g_tokens)
                total_groups = B * n_groups
                M_fp8 = B * T
                dx_e5m2_row = torch.empty((M_fp8, C), device=x.device, dtype=torch.float8_e5m2)
                dw_partial = torch.empty((total_groups, C, W), device=x.device, dtype=torch.float32) if need_dw else None
                db_partial = torch.empty((total_groups, C), device=x.device, dtype=torch.float32) if need_db else None
                dummy_f32 = (
                    None
                    if (dw_partial is not None and db_partial is not None)
                    else torch.empty(0, device=x.device, dtype=torch.float32)
                )
                nw_bwd = int(os.environ.get("GDN2_CONV_BWD_WARPS", "4"))
                if nw_bwd not in (1, 2, 4, 8):
                    nw_bwd = 4
                grid_heads = (num_heads + num_v_heads) if pack_qk2 else (2 * num_heads + num_v_heads)
                scale_inv = torch.reciprocal(in_go_q.scale)
                with torch.cuda.device(x.device):
                    _qkv_conv_silu_l2norm_bwd_w4_fused_kernel[(total_groups, grid_heads)](
                        x, pre_arg, weight, weight if bias is None else bias, dq, dk, dv,
                        dx_e5m2_row.view(torch.uint8),
                        dummy_f32 if dw_partial is None else dw_partial,
                        dummy_f32 if db_partial is None else db_partial,
                        in_go_q.scale,
                        in_go_q.amax.view(torch.int32),
                        x.stride(0), x.stride(1), pre_arg.stride(0), pre_arg.stride(1),
                        T, n_groups,
                        C=C, H=num_heads, HV=num_v_heads, K=head_k_dim, V=head_v_dim,
                        G_TOKENS=g_tokens, BD=bd, EPS=eps,
                        HAS_PREFIX=has_prefix, HAS_BIAS=bias is not None,
                        HAS_DX=True, HAS_DW=need_dw, HAS_DB=need_db,
                        PACK_QK2=pack_qk2,
                        WRITE_FP8_E5M2=True,
                        num_warps=nw_bwd,
                        num_stages=2,
                    )
                    dx_e5m2_col = None
                    if need_wgrad:
                        dx_e5m2_col = torch.empty((C, M_fp8), device=x.device, dtype=torch.float8_e5m2)
                        _e4m3_transpose_2d_kernel[(triton.cdiv(M_fp8, 64), triton.cdiv(C, 64))](
                            dx_e5m2_row.view(torch.uint8),
                            dx_e5m2_col.view(torch.uint8),
                            M_fp8,
                            N=C,
                            BM=64,
                            BN=64,
                            num_warps=4,
                            num_stages=1,
                        )
                dx_fp8_box["quantized_grad"] = _wrap_fp8_storage(
                    dx_e5m2_row, dx_e5m2_col, in_go_q, scale_inv, in_go_q.dtype
                )
                dx = x.new_empty((1,), dtype=x.dtype).expand_as(x)
                if pack_qk2:
                    record_wave20_hit("conv_pack_qk2_bwd_hits")
            elif use_tl_bwd:
                n_groups = triton.cdiv(T, _TL_BWD_G_TOKENS)
                total_groups = B * n_groups
                dx = torch.empty((B, T, C), device=x.device, dtype=x.dtype) if need_dx else None
                dw_partial = torch.empty((total_groups, C, W), device=x.device, dtype=torch.float32) if need_dw else None
                db_partial = torch.empty((total_groups, C), device=x.device, dtype=torch.float32) if need_db else None
                with torch.cuda.device(x.device):
                    run_tilelang_conv_norm_bwd_into(
                        x=x,
                        weight=weight,
                        bias=bias,
                        prefix=prefix,
                        dq=dq,
                        dk=dk,
                        dv=dv,
                        dx=dx,
                        dw_partial=dw_partial,
                        db_partial=db_partial,
                        num_heads=num_heads,
                        head_k_dim=head_k_dim,
                        head_v_dim=head_v_dim,
                        eps=eps,
                    )
                record_tilelang_conv_norm_hit("bwd")
            else:
                record_tilelang_conv_norm_fallback("bwd", tl_bwd_reason)
                if T >= 128:
                    g_tokens = 128
                elif T >= 64:
                    g_tokens = 64
                else:
                    g_tokens = max(1, triton.next_power_of_2(T))
                n_groups = triton.cdiv(T, g_tokens)
                total_groups = B * n_groups
                dx = torch.empty((B, T, C), device=x.device, dtype=x.dtype) if need_dx else None
                dw_partial = torch.empty((total_groups, C, W), device=x.device, dtype=torch.float32) if need_dw else None
                db_partial = torch.empty((total_groups, C), device=x.device, dtype=torch.float32) if need_db else None
                dummy_f32 = (
                    None
                    if (dw_partial is not None and db_partial is not None)
                    else torch.empty(0, device=x.device, dtype=torch.float32)
                )
                dummy_x = x if dx is None else dx
                nw_bwd = int(os.environ.get("GDN2_CONV_BWD_WARPS", "4"))
                if nw_bwd not in (1, 2, 4, 8):
                    nw_bwd = 4
                grid_heads = (num_heads + num_v_heads) if pack_qk2 else (2 * num_heads + num_v_heads)
                with torch.cuda.device(x.device):
                    _qkv_conv_silu_l2norm_bwd_w4_fused_kernel[(total_groups, grid_heads)](
                        x, pre_arg, weight, weight if bias is None else bias, dq, dk, dv,
                        dummy_x,
                        dummy_f32 if dw_partial is None else dw_partial,
                        dummy_f32 if db_partial is None else db_partial,
                        x, x,
                        x.stride(0), x.stride(1), pre_arg.stride(0), pre_arg.stride(1),
                        T, n_groups,
                        C=C, H=num_heads, HV=num_v_heads, K=head_k_dim, V=head_v_dim,
                        G_TOKENS=g_tokens, BD=bd, EPS=eps,
                        HAS_PREFIX=has_prefix, HAS_BIAS=bias is not None,
                        HAS_DX=need_dx, HAS_DW=need_dw, HAS_DB=need_db,
                        PACK_QK2=pack_qk2,
                        WRITE_FP8_E5M2=False,
                        num_warps=nw_bwd,
                        num_stages=2,
                    )
            _FUSED_CONV_NORM_STATS["bwd_single_pass_hits"] += 1
            if pack_qk2:
                record_wave20_hit("conv_pack_qk2_bwd_hits")
        else:
            record_tilelang_conv_norm_fallback("bwd", tl_bwd_reason)
            if require_fused and W == 4:
                raise RuntimeError(
                    f"GDN2_REQUIRE_FUSED=1 but single-pass conv_silu_l2norm bwd disabled "
                    f"(GDN2_FUSED_CONV_BWD={os.environ.get('GDN2_FUSED_CONV_BWD', '1')}, W={W})"
                )
            _FUSED_CONV_NORM_STATS["bwd_legacy_2pass_hits"] += 1
            _FUSED_CONV_NORM_STATS["last_fallback_reason"] = (
                "flag_disabled" if not want_single_pass else f"unsupported_W:{W}"
            )
            bt = 1 if T == 1 else 16
            nt = triton.cdiv(T, bt)
            g_tiles = 1 if nt <= 2 else 8
            n_groups = triton.cdiv(nt, g_tiles)
            total_groups = B * n_groups
            w_pad = triton.next_power_of_2(W)

            dpre = torch.empty((B, T, C), device=x.device, dtype=torch.float32) if need_dx else None
            dw_partial = torch.empty((total_groups, C, W), device=x.device, dtype=torch.float32) if need_dw else None
            db_partial = torch.empty((total_groups, C), device=x.device, dtype=torch.float32) if need_db else None
            dummy_f32 = (
                None
                if (dpre is not None and dw_partial is not None and db_partial is not None)
                else torch.empty(0, device=x.device, dtype=torch.float32)
            )

            with torch.cuda.device(x.device):
                _qkv_silu_l2norm_dpre_bwd_kernel[(total_groups, 2 * num_heads + num_v_heads)](
                    x, pre_arg, weight, weight if bias is None else bias, dq, dk, dv,
                    dummy_f32 if dpre is None else dpre,
                    dummy_f32 if dw_partial is None else dw_partial,
                    dummy_f32 if db_partial is None else db_partial,
                    x.stride(0), x.stride(1), pre_arg.stride(0), pre_arg.stride(1),
                    T, nt, n_groups,
                    C=C, H=num_heads, HV=num_v_heads, K=head_k_dim, V=head_v_dim,
                    W=W, W_PAD=w_pad, G=g_tiles, BT=bt, BD=bd, EPS=eps,
                    HAS_PREFIX=has_prefix, HAS_BIAS=bias is not None,
                    HAS_DX=need_dx, HAS_DW=need_dw, HAS_DB=need_db,
                    num_warps=4,
                    num_stages=1,
                )

                dx = None
                if need_dx:
                    dx = torch.empty((B, T, C), device=x.device, dtype=x.dtype)
                    bt_dx = 1 if T == 1 else 16
                    bd_dx = 128
                    nt_dx = triton.cdiv(T, bt_dx)
                    _qkv_conv_dx_bwd_kernel[(B * nt_dx, triton.cdiv(C, bd_dx))](
                        dpre, weight, dx,
                        T, nt_dx,
                        C=C, W=W, BT=bt_dx, BD=bd_dx,
                        num_warps=4,
                    )
                    del dpre

        _FUSED_CONV_NORM_STATS["bwd_hits"] += 1
        dweight = None if dw_partial is None else dw_partial.sum(dim=0).to(weight.dtype)
        dbias = None if db_partial is None else db_partial.sum(dim=0).to(bias.dtype)
        return dx, dweight, dbias, None, None, None, None, None, None, None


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
    dx_fp8_box: dict | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _FusedQKVConvSiLUL2NormFunc.apply(
        x, weight, bias, prefix, num_heads, num_v_heads, head_k_dim, head_v_dim, float(eps), dx_fp8_box
    )


def can_fuse_qkv_conv_silu_l2norm(x: torch.Tensor, head_k_dim: int, head_v_dim: int, kernel_size: int) -> bool:
    return (
        x.is_cuda
        and x.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and 0 < head_k_dim <= 256
        and 0 < head_v_dim <= 256
        and 1 <= kernel_size <= 8
    )
