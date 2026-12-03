"""Fused SDPA-output context gate + O projection.

Optimization layer for ``train.mla.gated_attention.native``. Moved verbatim from
the former monolithic ``train.py`` (fusion island A/B).

Applies the query-dependent sigmoid gate inside the K-loop of the output GEMM,
so the gated ``[M, H*D]`` activation is never materialized. Backward uses the
torch-expanded gate to keep the weight/gate gradients exact.

``GATE_KIND`` encodes the same four ``GateSpec`` combinations the reference
handles: 0 = headwise/head-specific, 1 = headwise/shared, 2 = elementwise/
head-specific, 3 = elementwise/shared.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


def _gate_kind(granularity, head_specific):
    if granularity == "headwise":
        return 0 if head_specific else 1
    return 2 if head_specific else 3


@triton.jit
def _fused_gate_linear_fwd_kernel(
    y_ptr, gate_ptr, weight_ptr, bias_ptr, out_ptr,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    H: tl.constexpr, D: tl.constexpr,
    GATE_KIND: tl.constexpr, NS_SIGMOID: tl.constexpr, HAS_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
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
        sig = 1.0 / (1.0 + tl.exp(-raw))
        gate = 0.5 + 0.5 * sig if NS_SIGMOID else sig
        a = (y * gate).to(tl.bfloat16)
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
        acc,
        mask=(offs_m[:, None] < M) & (offs_n[None, :] < N),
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
            y2, gate_score, weight, bias_tensor, out,
            M, N, K, H, D,
            GATE_KIND=int(gate_kind),
            NS_SIGMOID=(str(activation) == "ns_sigmoid"),
            HAS_BIAS=(bias is not None),
            BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK,
            num_warps=4,
        )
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
        y2 = y.reshape(M, K)
        gate, deriv = _expand_gate_torch(gate_score, M, H, D, kind, activation, y.dtype)
        gated = y2 * gate
        grad_gated = torch.matmul(go, weight)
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


@torch._dynamo.disable
def fused_gate_linear(y, gate_score, linear, n_heads, head_dim, granularity, head_specific, activation):
    kind = _gate_kind(granularity, head_specific)
    return FusedGateLinearFunc.apply(
        y, gate_score, linear.weight, linear.bias,
        int(n_heads), int(head_dim), int(kind), str(activation),
    )
