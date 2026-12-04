from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from .native import (
    MLAGateConfig,
    activate_sdpa_output_gate,
    apply_sdpa_output_gate,
    compute_sdpa_output_gate_dim,
    normalize_gated_attention_config,
    shape_sdpa_output_gate_score,
)

_dynamo_disable = getattr(getattr(torch, "_dynamo", None), "disable", lambda fn: fn)

_HAS_TRITON = True
_TRITON_IMPORT_ERROR: Exception | None = None
try:
    import triton
    import triton.language as tl
except ImportError as _exc:
    _HAS_TRITON = False
    _TRITON_IMPORT_ERROR = _exc

    class _UnavailableTritonKernel:
        def __init__(self, name: str) -> None:
            self._name = name

        def _fail(self) -> None:
            raise RuntimeError(
                f"MLA gated-output Triton kernel {self._name!r} requires triton: "
                f"{_TRITON_IMPORT_ERROR}"
            )

        def __getitem__(self, _grid: Any) -> Any:
            self._fail()

        def __call__(self, *args: Any, **kwargs: Any) -> Any:
            self._fail()

    class _UnavailableTriton:
        @staticmethod
        def jit(fn: Any = None, **_kwargs: Any) -> Any:
            def _wrap(f: Any) -> Any:
                return _UnavailableTritonKernel(getattr(f, "__name__", "kernel"))

            return _wrap(fn) if fn is not None else _wrap

        @staticmethod
        def cdiv(a: int, b: int) -> int:
            return (a + b - 1) // b

    class _UnavailableTL:
        constexpr = Any

    triton = _UnavailableTriton()  # type: ignore[assignment]
    tl = _UnavailableTL()  # type: ignore[assignment]


# Pure gate config & math helpers are imported from .native; below is the
# Triton Fusion Island B (FusedGateLinearFunc) optimization.

_FUSED_GATE_STATS: dict[str, int] = {
    "fwd_hits": 0,
    "bwd_triton_hits": 0,
    "bwd_fallback_hits": 0,
}


def get_fused_gate_stats(reset: bool = False) -> dict[str, int]:
    stats = dict(_FUSED_GATE_STATS)
    if reset:
        for k in _FUSED_GATE_STATS:
            _FUSED_GATE_STATS[k] = 0
    return stats


def _gate_kind(granularity: str, head_specific: bool) -> int:
    if granularity == "headwise":
        return 0 if head_specific else 1
    return 2 if head_specific else 3


@triton.jit
def _fused_gate_linear_fwd_kernel(
    y_ptr,
    gate_ptr,
    weight_ptr,
    bias_ptr,
    out_ptr,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    GATE_KIND: tl.constexpr,
    NS_SIGMOID: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    grid_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid // grid_n
    pid_n = pid - pid_m * grid_n
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k_block in range(0, tl.cdiv(K, BLOCK_K)):
        kk = k_block * BLOCK_K + offs_k
        y = tl.load(
            y_ptr + offs_m[:, None] * K + kk[None, :],
            mask=(offs_m[:, None] < M) & (kk[None, :] < K),
            other=0.0,
        ).to(tl.float32)
        head = kk // D
        dim = kk - head * D
        if GATE_KIND == 0:
            gate_off = offs_m[:, None] * H + head[None, :]
        elif GATE_KIND == 1:
            gate_off = offs_m[:, None]
        elif GATE_KIND == 2:
            gate_off = offs_m[:, None] * K + kk[None, :]
        else:
            gate_off = offs_m[:, None] * D + dim[None, :]
        raw = tl.load(
            gate_ptr + gate_off,
            mask=(offs_m[:, None] < M) & (kk[None, :] < K),
            other=0.0,
        ).to(tl.float32)
        sig = tl.sigmoid(raw)
        gate = 0.5 + 0.5 * sig if NS_SIGMOID else sig
        a = (y * gate).to(y_ptr.dtype.element_ty)
        w = tl.load(
            weight_ptr + offs_n[None, :] * K + kk[:, None],
            mask=(offs_n[None, :] < N) & (kk[:, None] < K),
            other=0.0,
        )
        acc += tl.dot(a, w)
    if HAS_BIAS:
        bias = tl.load(bias_ptr + offs_n, mask=offs_n < N, other=0.0).to(tl.float32)
        acc += bias[None, :]
    tl.store(
        out_ptr + offs_m[:, None] * N + offs_n[None, :],
        acc.to(out_ptr.dtype.element_ty),
        mask=(offs_m[:, None] < M) & (offs_n[None, :] < N),
    )


@triton.jit(do_not_specialize=["M"])
def _fused_gate_bwd_kernel(
    y_ptr,
    grad_gated_ptr,
    gate_ptr,
    gated_out_ptr,
    grad_y_out_ptr,
    grad_gate_out_ptr,
    M,
    H: tl.constexpr,
    D: tl.constexpr,
    GATE_KIND: tl.constexpr,
    NS_SIGMOID: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Single-pass fused gate backward: emits gated=y*gate, grad_y=grad_gated*gate,
    and per-head/element grad_gate without materializing intermediate [M, H*D] tensors.
    """
    pid_m = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    dims = tl.arange(0, BLOCK_D)
    m_r = rows < M
    m_d = dims < D
    m_rd = m_r[:, None] & m_d[None, :]

    K = H * D
    base_off = rows.to(tl.int64)[:, None] * K + pid_h * D + dims[None, :]
    y = tl.load(y_ptr + base_off, mask=m_rd, other=0.0).to(tl.float32)
    gg = tl.load(grad_gated_ptr + base_off, mask=m_rd, other=0.0).to(tl.float32)

    if GATE_KIND == 0:
        raw = tl.load(gate_ptr + rows.to(tl.int64) * H + pid_h, mask=m_r, other=0.0).to(tl.float32)
        sig = tl.sigmoid(raw)
        gate = (0.5 + 0.5 * sig if NS_SIGMOID else sig)[:, None]
        deriv = ((0.5 if NS_SIGMOID else 1.0) * sig * (1.0 - sig))[:, None]
    elif GATE_KIND == 1:
        raw = tl.load(gate_ptr + rows.to(tl.int64), mask=m_r, other=0.0).to(tl.float32)
        sig = tl.sigmoid(raw)
        gate = (0.5 + 0.5 * sig if NS_SIGMOID else sig)[:, None]
        deriv = ((0.5 if NS_SIGMOID else 1.0) * sig * (1.0 - sig))[:, None]
    elif GATE_KIND == 2:
        raw = tl.load(gate_ptr + base_off, mask=m_rd, other=0.0).to(tl.float32)
        sig = tl.sigmoid(raw)
        gate = 0.5 + 0.5 * sig if NS_SIGMOID else sig
        deriv = (0.5 if NS_SIGMOID else 1.0) * sig * (1.0 - sig)
    else:
        raw = tl.load(
            gate_ptr + rows.to(tl.int64)[:, None] * D + dims[None, :], mask=m_rd, other=0.0
        ).to(tl.float32)
        sig = tl.sigmoid(raw)
        gate = 0.5 + 0.5 * sig if NS_SIGMOID else sig
        deriv = (0.5 if NS_SIGMOID else 1.0) * sig * (1.0 - sig)

    gated = y * gate
    grad_y = gg * gate
    tl.store(gated_out_ptr + base_off, gated.to(gated_out_ptr.dtype.element_ty), mask=m_rd)
    tl.store(grad_y_out_ptr + base_off, grad_y.to(grad_y_out_ptr.dtype.element_ty), mask=m_rd)

    raw_g = tl.where(m_rd, gg * y * deriv, 0.0)
    if GATE_KIND == 0 or GATE_KIND == 1:
        g_head = tl.sum(raw_g, axis=1)
        tl.store(
            grad_gate_out_ptr + rows.to(tl.int64) * H + pid_h,
            g_head.to(grad_gate_out_ptr.dtype.element_ty),
            mask=m_r,
        )
    else:
        tl.store(
            grad_gate_out_ptr + base_off,
            raw_g.to(grad_gate_out_ptr.dtype.element_ty),
            mask=m_rd,
        )


def _expand_gate_torch(gate_score, M, H, D, kind, activation, dtype):
    raw = gate_score.reshape(M, *gate_score.shape[2:]).float()
    sig = torch.sigmoid(raw)
    gate = 0.5 + 0.5 * sig if activation == "ns_sigmoid" else sig
    deriv = (0.5 if activation == "ns_sigmoid" else 1.0) * sig * (1.0 - sig)
    if kind == 0:
        gate = gate.view(M, H, 1).expand(M, H, D).reshape(M, H * D)
        deriv = deriv.view(M, H, 1).expand(M, H, D).reshape(M, H * D)
    elif kind == 1:
        gate = gate.view(M, 1, 1).expand(M, H, D).reshape(M, H * D)
        deriv = deriv.view(M, 1, 1).expand(M, H, D).reshape(M, H * D)
    elif kind == 2:
        gate = gate.view(M, H * D)
        deriv = deriv.view(M, H * D)
    else:
        gate = gate.view(M, 1, D).expand(M, H, D).reshape(M, H * D)
        deriv = deriv.view(M, 1, D).expand(M, H, D).reshape(M, H * D)
    return gate.to(dtype=dtype), deriv.to(dtype=dtype)


class FusedGateLinearFunc(torch.autograd.Function):
    @staticmethod
    def forward(ctx, y, gate_score, weight, bias, n_heads, head_dim, gate_kind, activation):
        y = y.contiguous()
        gate_score = gate_score.contiguous()
        weight = weight.contiguous()
        B, T, H, D = y.shape
        M, K, N = B * T, H * D, weight.size(0)
        if H != int(n_heads) or D != int(head_dim) or weight.size(1) != K:
            raise RuntimeError(
                f"Fused gate-o shape mismatch: y={tuple(y.shape)}, weight={tuple(weight.shape)}, "
                f"expected H={n_heads},D={head_dim}"
            )
        y2 = y.view(M, K)
        out = torch.empty((M, N), device=y.device, dtype=y.dtype)
        bias_tensor = bias if bias is not None else weight.new_empty((1,))
        BM, BN, BK = 32, 64, 32
        grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)
        _fused_gate_linear_fwd_kernel[grid](
            y2,
            gate_score,
            weight,
            bias_tensor,
            out,
            M,
            N,
            K,
            H,
            D,
            GATE_KIND=int(gate_kind),
            NS_SIGMOID=(str(activation) == "ns_sigmoid"),
            HAS_BIAS=(bias is not None),
            BLOCK_M=BM,
            BLOCK_N=BN,
            BLOCK_K=BK,
            num_warps=4,
        )
        _FUSED_GATE_STATS["fwd_hits"] += 1
        ctx.save_for_backward(y, gate_score, weight)
        ctx.bias_present = bias is not None
        ctx.meta = (B, T, H, D, int(gate_kind), str(activation))
        return out.view(B, T, N)

    @staticmethod
    def backward(ctx, grad_out):
        y, gate_score, weight = ctx.saved_tensors
        B, T, H, D, kind, activation = ctx.meta
        M, K = B * T, H * D
        go = grad_out.reshape(M, -1).contiguous()
        y2 = y.reshape(M, K).contiguous()
        grad_gated = torch.matmul(go, weight)

        block_d = 1 << (D - 1).bit_length()
        if _HAS_TRITON and y.is_cuda and 0 < D <= 256 and M > 0:
            gated = torch.empty((M, K), device=y.device, dtype=y.dtype)
            grad_y2 = torch.empty((M, K), device=y.device, dtype=y.dtype)
            if kind == 0:
                grad_gate_buf = torch.empty((M, H), device=y.device, dtype=gate_score.dtype)
            elif kind == 1:
                grad_gate_buf = torch.empty((M, H), device=y.device, dtype=torch.float32)
            elif kind == 2:
                grad_gate_buf = torch.empty((M, K), device=y.device, dtype=gate_score.dtype)
            else:
                grad_gate_buf = torch.empty((M, H, D), device=y.device, dtype=torch.float32)

            block_m = 8 if block_d <= 128 else 4
            grid = (triton.cdiv(M, block_m), H)
            _fused_gate_bwd_kernel[grid](
                y2,
                grad_gated,
                gate_score.contiguous(),
                gated,
                grad_y2,
                grad_gate_buf,
                M,
                H=H,
                D=D,
                GATE_KIND=int(kind),
                NS_SIGMOID=(str(activation) == "ns_sigmoid"),
                BLOCK_M=block_m,
                BLOCK_D=block_d,
                num_warps=4,
            )
            _FUSED_GATE_STATS["bwd_triton_hits"] += 1
            grad_y = grad_y2.view_as(y)
            if kind == 0:
                grad_gate = grad_gate_buf.view_as(gate_score)
            elif kind == 1:
                grad_gate = grad_gate_buf.sum(dim=-1, keepdim=True).view_as(gate_score).to(dtype=gate_score.dtype)
            elif kind == 2:
                grad_gate = grad_gate_buf.view_as(gate_score)
            else:
                grad_gate = grad_gate_buf.sum(dim=1, keepdim=True).view_as(gate_score).to(dtype=gate_score.dtype)
        else:
            _FUSED_GATE_STATS["bwd_fallback_hits"] += 1
            gate, deriv = _expand_gate_torch(gate_score, M, H, D, kind, activation, y.dtype)
            gated = y2 * gate
            grad_y = (grad_gated * gate).view_as(y)
            raw_grad_expanded = grad_gated * y2 * deriv
            if kind == 0:
                grad_gate = raw_grad_expanded.view(M, H, D).sum(dim=-1, keepdim=True)
            elif kind == 1:
                grad_gate = raw_grad_expanded.sum(dim=-1, keepdim=True).view(M, 1, 1)
            elif kind == 2:
                grad_gate = raw_grad_expanded.view(M, H, D)
            else:
                grad_gate = raw_grad_expanded.view(M, H, D).sum(dim=1, keepdim=True)
            grad_gate = grad_gate.view_as(gate_score).to(dtype=gate_score.dtype)

        grad_weight = torch.matmul(go.transpose(0, 1), gated).to(dtype=weight.dtype)
        grad_bias = go.sum(dim=0).to(dtype=grad_out.dtype) if ctx.bias_present else None
        return grad_y, grad_gate, grad_weight, grad_bias, None, None, None, None


@_dynamo_disable
def fused_gate_linear(
    y,
    gate_score,
    linear,
    n_heads,
    head_dim,
    granularity,
    head_specific,
    activation,
):
    kind = _gate_kind(granularity, head_specific)
    return FusedGateLinearFunc.apply(
        y,
        gate_score,
        linear.weight,
        linear.bias,
        int(n_heads),
        int(head_dim),
        int(kind),
        str(activation),
    )


def project_gated_output(
    y,
    gate_score,
    o_proj,
    *,
    fuse_gate_o_proj: bool,
    n_head: int,
    v_head_dim: int,
    granularity: str,
    head_specific: bool,
    activation: str,
):
    """Apply G1 SDPA output gate and output projection via fused Triton or eager path."""
    can_fuse = (
        gate_score is not None
        and fuse_gate_o_proj
        and y.is_cuda
        and isinstance(o_proj, nn.Linear)
        and y.dtype == torch.bfloat16
        and o_proj.weight.dtype == torch.bfloat16
    )
    if can_fuse:
        return fused_gate_linear(
            y,
            gate_score,
            o_proj,
            n_head,
            v_head_dim,
            granularity,
            head_specific,
            activation,
        )
    y = apply_sdpa_output_gate(
        y,
        gate_score,
        n_head=n_head,
        v_head_dim=v_head_dim,
        activation=activation,
    )
    B, T, _, _ = y.shape
    return o_proj(y.contiguous().view(B, T, int(n_head) * int(v_head_dim)))
