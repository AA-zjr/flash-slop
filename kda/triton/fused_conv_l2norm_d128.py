"""Fused KDA QKV short-conv + Q/K L2Norm (D128) — optimization for ``train.kda.native``.

Moved verbatim from the former monolithic ``train.py`` (inlined module
``kda_fused_conv_l2norm_d128``). Production-shape fusion for the RTX 5090
training path: one forward launch does causal depthwise conv, SiLU and the Q/K
L2 normalization, and returns the FP32 reciprocal norms the exact KDA backward
needs so it never recomputes them.

The backward keeps the tuned Dao causal-conv1d CUDA kernel and feeds it three
channel-last views (the convolution is depthwise, so the Q/K/V channel ranges
are mathematically independent), which deletes the large dconv pack.

Original module documentation, preserved verbatim from ``train.py``:

SM120 production-shape fusion for KDA QKV short-conv and Q/K L2Norm.
"""


from __future__ import annotations

import os


import torch
import triton
import triton.language as tl
try:
    from causal_conv1d.cpp_functions import causal_conv1d_bwd_function
except Exception as _causal_bwd_exc:
    raise RuntimeError(
        "Production fused KDA conv backward requires the Dao causal-conv1d CUDA "
        "extension for the legacy A/B path. Install causal-conv1d==1.6.2.post1 "
        "into the same environment, then run ./validate_env.sh."
    ) from _causal_bwd_exc

_R29_SPLIT_CONV_BWD = os.environ.get("R29_SPLIT_CONV_BWD", "1") == "1"
_R29_SPLIT_CONV_EXT = None  # split-dao3 uses the installed Dao kernel directly.
# Logical-context KDA uses the same fused conv+L2Norm/split-Dao frontend with a
# carried conv prefix, and memoizes packed Aqk/Akk across checkpoint replay.
_KDA_LOGICAL_FUSED_CONV = os.environ.get("KDA_LOGICAL_FUSED_CONV", "1") == "1"
_KDA_LOGICAL_A_MEMO = os.environ.get("KDA_LOGICAL_A_MEMO", "0") == "1"

# R29 split-gradient backward: keep dq/dk/dv split all the way into the
# already-optimized Dao causal-conv CUDA kernel.  The convolution is depthwise,
# so the Q/K/V channel ranges are mathematically independent.  Passing three
# channel-last views deletes the large dconv pack while retaining Dao's tuned
# backward implementation.  dx is preallocated once and each call writes its
# own channel slice directly.
KDA_FUSED_CONV_L2NORM_TUNING_ID = (
    "sm120-b1-t16383or16384-h20-d128-w4-bf16-pregrad-v5-split-dao3"
    if _R29_SPLIT_CONV_BWD
    else "sm120-b1-t16383or16384-h20-d128-w4-bf16-pregrad-v4-envpack"
)
_B, _H, _D, _W = 1, 20, 128, 4
_C = 3 * _H * _D
_TRAINING_TOKENS = (16383, 16384)
_FWD_BT, _FWD_WARPS = 64, 4
_BWD_BT = int(os.environ.get("KDA_FUSED_CONV_PACK_BT", "32"))
_BWD_WARPS = int(os.environ.get("KDA_FUSED_CONV_PACK_WARPS", "4"))
if _BWD_BT not in (8, 16, 32, 64):
    raise RuntimeError("KDA_FUSED_CONV_PACK_BT must be one of 8,16,32,64")
if _BWD_WARPS not in (1, 2, 4, 8):
    raise RuntimeError("KDA_FUSED_CONV_PACK_WARPS must be one of 1,2,4,8")


@triton.jit(do_not_specialize=["T"])
def _fused_conv_l2norm_d128_fwd_kernel(
    x,
    prefix,
    weight,
    bias,
    q,
    k,
    v,
    q_rstd,
    k_rstd,
    T,
    C: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    W: tl.constexpr,
    EPS: tl.constexpr,
    BT: tl.constexpr,
    HAS_PREFIX: tl.constexpr,
):
    i_t = tl.program_id(0).to(tl.int64)
    i_sh = tl.program_id(1)
    i_stream = i_sh // H
    i_h = i_sh - i_stream * H
    o_t = i_t * BT + tl.arange(0, BT)
    o_d = tl.arange(0, 128)
    m_t = o_t < T
    m_d = o_d < D
    i_c = i_stream * H * D + i_h * D + o_d

    b_bias = tl.load(bias + i_c, mask=m_d, other=0.0).to(tl.float32)
    b_y = tl.zeros([BT, 128], dtype=tl.float32) + b_bias[None, :]
    for i_w in range(W):
        i_src_t = o_t - (W - 1 - i_w)
        m_src = m_t & (i_src_t >= 0)
        p_x = x + i_src_t[:, None] * C + i_c[None, :]
        b_x = tl.load(
            p_x,
            mask=m_src[:, None] & m_d[None, :],
            other=0.0,
        ).to(tl.float32)
        if HAS_PREFIX:
            # Logical-context carry: the previous chunk's last W-1 conv inputs,
            # stored [B, W-1, C], replace the causal zero padding.
            m_pre = m_t & (i_src_t < 0)
            p_pre = prefix + (i_src_t + (W - 1))[:, None] * C + i_c[None, :]
            b_x += tl.load(
                p_pre,
                mask=m_pre[:, None] & m_d[None, :],
                other=0.0,
            ).to(tl.float32)
        b_w = tl.load(weight + i_c * W + i_w, mask=m_d, other=0.0).to(tl.float32)
        b_y += b_x * b_w[None, :]

    b_y = b_y * (1.0 / (1.0 + tl.exp(-b_y)))
    # Match the original Dao-conv -> BF16 tensor -> FLA-L2Norm boundary.
    b_y = b_y.to(tl.bfloat16).to(tl.float32)
    o_out = o_t[:, None] * (H * D) + i_h * D + o_d[None, :]
    m_out = m_t[:, None] & m_d[None, :]
    b_rstd = tl.zeros([BT], dtype=tl.float32)
    if i_stream < 2:
        b_rstd = 1.0 / tl.sqrt(tl.sum(b_y * b_y, axis=1) + EPS)
        b_y *= b_rstd[:, None]
    if i_stream == 0:
        tl.store(q + o_out, b_y.to(q.dtype.element_ty), mask=m_out)
        tl.store(q_rstd + o_t * H + i_h, b_rstd, mask=m_t)
    elif i_stream == 1:
        tl.store(k + o_out, b_y.to(k.dtype.element_ty), mask=m_out)
        tl.store(k_rstd + o_t * H + i_h, b_rstd, mask=m_t)
    else:
        tl.store(v + o_out, b_y.to(v.dtype.element_ty), mask=m_out)


@triton.jit(do_not_specialize=["T"])
def _pack_qkv_bwd_d128_kernel(
    dq,
    dk,
    dv,
    dconv,
    T,
    C: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    BT: tl.constexpr,
):
    i_t = tl.program_id(0).to(tl.int64)
    i_sh = tl.program_id(1)
    i_stream = i_sh // H
    i_h = i_sh - i_stream * H
    o_t = i_t * BT + tl.arange(0, BT)
    o_d = tl.arange(0, 128)
    m_t = o_t < T
    m_d = o_d < D
    m = m_t[:, None] & m_d[None, :]
    o_head = o_t[:, None] * (H * D) + i_h * D + o_d[None, :]
    if i_stream == 0:
        b_out = tl.load(dq + o_head, mask=m, other=0.0)
    elif i_stream == 1:
        b_out = tl.load(dk + o_head, mask=m, other=0.0)
    else:
        b_out = tl.load(dv + o_head, mask=m, other=0.0)

    o_combined = (
        o_t[:, None] * C
        + i_stream * H * D
        + i_h * D
        + o_d[None, :]
    )
    tl.store(dconv + o_combined, b_out.to(dconv.dtype.element_ty), mask=m)


def _validate(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> None:
    if x.ndim != 3 or x.shape[0] != _B or x.shape[1] not in _TRAINING_TOKENS or x.shape[2] != _C:
        raise ValueError(
            "fused KDA conv+L2Norm requires "
            f"x=[{_B}, T, {_C}] with T in {_TRAINING_TOKENS}, got {tuple(x.shape)}"
        )
    if tuple(weight.shape) != (_C, _W) or tuple(bias.shape) != (_C,):
        raise ValueError(
            f"fused KDA conv+L2Norm requires weight/bias={(_C, _W)}/{(_C,)}, "
            f"got {tuple(weight.shape)}/{tuple(bias.shape)}"
        )
    if x.dtype != torch.bfloat16 or weight.dtype != x.dtype or bias.dtype != x.dtype:
        raise TypeError("fused KDA conv+L2Norm requires BF16 x/weight/bias")
    if not x.is_cuda or not weight.is_cuda or not bias.is_cuda:
        raise RuntimeError("fused KDA conv+L2Norm requires CUDA tensors")
    if x.device != weight.device or x.device != bias.device:
        raise RuntimeError("fused KDA conv+L2Norm tensors must share a CUDA device")
    if torch.cuda.get_device_capability(x.device) != (12, 0):
        raise RuntimeError("fused KDA conv+L2Norm is restricted to SM120")
    if not x.is_contiguous() or not weight.is_contiguous() or not bias.is_contiguous():
        raise RuntimeError("fused KDA conv+L2Norm requires contiguous inputs")


def _validate_prefix(prefix: torch.Tensor | None, x: torch.Tensor) -> None:
    if prefix is None:
        return
    if tuple(prefix.shape) != (_B, _W - 1, _C):
        raise ValueError(
            f"fused KDA conv prefix must be [{_B}, {_W - 1}, {_C}], got {tuple(prefix.shape)}"
        )
    if prefix.dtype != x.dtype or prefix.device != x.device or not prefix.is_contiguous():
        raise ValueError("fused KDA conv prefix must be contiguous and match x dtype/device")
    if prefix.requires_grad:
        raise ValueError("fused KDA conv prefix is detached logical history")


class _FusedConvL2NormD128Function(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor,
                prefix: torch.Tensor | None = None):
        _validate(x, weight, bias)
        _validate_prefix(prefix, x)
        ctx.set_materialize_grads(False)
        T = x.shape[1]
        q = torch.empty((_B, T, _H, _D), device=x.device, dtype=x.dtype)
        k = torch.empty_like(q)
        v = torch.empty_like(q)
        q_rstd = torch.empty((_B, T, _H), device=x.device, dtype=torch.float32)
        k_rstd = torch.empty_like(q_rstd)
        _fused_conv_l2norm_d128_fwd_kernel[(triton.cdiv(T, _FWD_BT), 3 * _H)](
            x=x,
            prefix=x if prefix is None else prefix,
            weight=weight,
            bias=bias,
            q=q,
            k=k,
            v=v,
            q_rstd=q_rstd,
            k_rstd=k_rstd,
            T=T,
            C=_C,
            H=_H,
            D=_D,
            W=_W,
            EPS=1e-6,
            BT=_FWD_BT,
            HAS_PREFIX=prefix is not None,
            num_warps=_FWD_WARPS,
        )
        ctx.save_for_backward(x, weight, bias, prefix)
        return q, k, v, q_rstd, k_rstd

    @staticmethod
    def backward(
        ctx,
        dq: torch.Tensor,
        dk: torch.Tensor,
        dv: torch.Tensor,
        dq_rstd: torch.Tensor | None,
        dk_rstd: torch.Tensor | None,
    ):
        x, weight, bias, prefix = ctx.saved_tensors
        if dq is None or dk is None or dv is None:
            raise RuntimeError("fused KDA conv+L2Norm requires q/k/v gradients")
        T = x.shape[1]
        # The exact-KDA L2Norm backward normally produces contiguous tensors.
        # Avoid launching three redundant contiguous copies on the hot path.
        if not dq.is_contiguous():
            dq = dq.contiguous()
        if not dk.is_contiguous():
            dk = dk.contiguous()
        if not dv.is_contiguous():
            dv = dv.contiguous()
        if _R29_SPLIT_CONV_BWD:
            stream_channels = _H * _D
            dx = torch.empty_like(x)
            dweight_parts = []
            dbias_parts = []
            for stream_idx, grad in enumerate((dq, dk, dv)):
                c0 = stream_idx * stream_channels
                c1 = c0 + stream_channels
                x_part = x[..., c0:c1].transpose(1, 2)
                grad_part = grad.reshape(_B, T, stream_channels).transpose(1, 2)
                dx_part = dx[..., c0:c1].transpose(1, 2)
                # Dao channel-last initial state: [B, C, W-1] with stride(1)=1.
                init_part = None if prefix is None else prefix[..., c0:c1].transpose(1, 2)
                _, dw_part, db_part, _ = causal_conv1d_bwd_function(
                    x_part,
                    weight[c0:c1],
                    bias[c0:c1],
                    grad_part,
                    None,
                    init_part,
                    None,
                    dx_part,
                    False,
                    True,
                )
                dweight_parts.append(dw_part)
                dbias_parts.append(db_part)
            return dx, torch.cat(dweight_parts, dim=0), torch.cat(dbias_parts, dim=0), None

        # Explicit A/B fallback only. Production r29_fused never allocates dconv.
        dconv = torch.empty_like(x)
        _pack_qkv_bwd_d128_kernel[(triton.cdiv(T, _BWD_BT), 3 * _H)](
            dq=dq,
            dk=dk,
            dv=dv,
            dconv=dconv,
            T=T,
            C=_C,
            H=_H,
            D=_D,
            BT=_BWD_BT,
            num_warps=_BWD_WARPS,
            num_stages=1,
        )
        dx_c, dweight, dbias, _ = causal_conv1d_bwd_function(
            x.transpose(1, 2),
            weight,
            bias,
            dconv.transpose(1, 2),
            None,
            None if prefix is None else prefix.transpose(1, 2),
            None,
            None,
            False,
            True,
        )
        return dx_c.transpose(1, 2), dweight, dbias, None


@torch._dynamo.disable
def fused_causal_conv_qkv_l2norm_d128(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    prefix: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return normalized Q/K, V and FP32 reciprocal norms for exact KDA backward.

    ``prefix`` is the detached logical-context conv carry ``[B, W-1, C]`` (the
    previous chunk's last conv inputs); ``None`` is causal zero padding.
    """
    return _FusedConvL2NormD128Function.apply(x, weight, bias, prefix)


def _logical_fused_conv_prefix(
    cache: torch.Tensor | None,
    x: torch.Tensor,
    width: int,
) -> torch.Tensor | None:
    """Convert a Dao-layout conv carry ``[B, C, >=W-1]`` to the fused ``[B, W-1, C]``."""
    if cache is None:
        return None
    width = int(width)
    if cache.ndim != 3 or cache.shape[0] != x.shape[0] or cache.shape[1] != x.shape[-1]:
        raise RuntimeError(
            f"logical KDA conv carry must be [B, C, W-1] matching x, got {tuple(cache.shape)}"
        )
    if cache.shape[-1] < width - 1:
        raise RuntimeError(
            f"logical KDA conv carry width {cache.shape[-1]} is smaller than required {width - 1}"
        )
    prefix = cache[..., -(width - 1):].detach().transpose(1, 2)
    if prefix.dtype != x.dtype or prefix.device != x.device:
        prefix = prefix.to(device=x.device, dtype=x.dtype)
    if not prefix.is_contiguous():
        prefix = prefix.contiguous()
    return prefix
