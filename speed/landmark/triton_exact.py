# Copyright 2023 Amirkeivan Mohtashami, Martin Jaggi
# SPDX-License-Identifier: Apache-2.0

"""Exact fused Landmark Attention for regular landmark blocks.

The fused kernel is adapted from the Apache-2.0 Triton implementation
published with:
    Mohtashami & Jaggi, "Landmark Attention: Random-Access Infinite
    Context Length for Transformers" (NeurIPS 2023), arXiv:2305.16300.

Upstream source:
    https://github.com/epfml/landmark-attention/blob/main/llama/ltriton/flash_landmark_attention.py

The wrapper in this repository deliberately adds fail-closed validation and
CPU-safe imports.  The fused path assumes the layout used by the paper's
optimized implementation: the final position of every block is a landmark,
queries cover complete blocks, and any KV prefix preceding the query suffix
is block aligned.
"""

from __future__ import annotations

import math
import os
from typing import Optional

import torch
from torch import Tensor
from torch.autograd.function import once_differentiable
from .triton_split import split_backward, split_launch_plan

try:  # CPU-safe import: qualification modules must import without Triton.
    import triton
    import triton.language as tl
except Exception:  # pragma: no cover - exercised on hosts without Triton.
    triton = None
    tl = None


if triton is not None:

    @triton.jit
    def _fwd_kernel(
        Q,
        K,
        V,
        sm_scale,
        Out,
        sqz,
        sqh,
        sqm,
        sqd,
        skz,
        skh,
        skn,
        skd,
        svz,
        svh,
        svn,
        svd,
        soz,
        soh,
        som,
        sod,
        L,
        M,
        Z,
        H,
        N_CTX_Q,
        N_CTX_KV,
        BLOCK: tl.constexpr,
        BLOCK_DMODEL: tl.constexpr,
        N_PREFIX_Q: tl.constexpr,
    ):
        launch_idx = tl.program_id(1) * tl.num_programs(0) + tl.program_id(0)
        off_hz = launch_idx % tl.num_programs(1)
        rank = launch_idx // tl.num_programs(1)
        start_m = (tl.num_programs(0) - 1) - rank

        BLOCK_M: tl.constexpr = BLOCK
        BLOCK_N: tl.constexpr = BLOCK

        offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
        # A landmark query (last row in each block) has an effective causal
        # position one token earlier, preventing it from reading its own KV.
        offs_m_real = (start_m + N_PREFIX_Q) * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_m_real += tl.where(tl.arange(0, BLOCK_M) == BLOCK_M - 1, -1, 0)
        offs_n = tl.arange(0, BLOCK_N)
        offs_d = tl.arange(0, BLOCK_DMODEL)
        is_lm = (offs_n == BLOCK_N - 1)[None, :]

        LOG2E: tl.constexpr = 1.4426950408889634
        LN2: tl.constexpr = 0.6931471805599453
        qk_scale = sm_scale * LOG2E

        K_base = K + off_hz * skh
        V_base = V + off_hz * svh

        m_prev = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")
        l_prev = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, BLOCK_DMODEL], dtype=tl.float32)

        q_vals = tl.load(
            Q + off_hz * sqh + offs_m[:, None] * sqm + offs_d[None, :] * sqd,
            mask=offs_m[:, None] < N_CTX_Q,
            other=0.0,
        )

        # Previous complete blocks: ordinary tokens are normalized inside the
        # block and the block competes in the outer softmax through its final
        # landmark logit. Keep unnormalized FlashAttention-2 accumulator so we
        # divide by l_curr only once at the epilogue (eliminates per-block div
        # and 2D pointer arrays -> 0 spills).
        for kb in range(0, N_PREFIX_Q + start_m):
            n_cur = kb * BLOCK_N + offs_n
            k_vals = tl.load(
                K_base + n_cur[None, :] * skn + offs_d[:, None] * skd,
                mask=n_cur[None, :] < N_CTX_KV,
                other=0.0,
            )
            qk = tl.dot(q_vals, k_vals, allow_tf32=False) * qk_scale

            landmark_qk = tl.max(tl.where(is_lm, qk, float("-inf")), axis=1)
            normal_qk = tl.where(is_lm, float("-inf"), qk)
            normal_m = tl.max(normal_qk, axis=1)
            normal_p = tl.math.exp2(normal_qk - normal_m[:, None])
            inv_normal_denom = 1.0 / tl.sum(normal_p, axis=1)

            m_curr = tl.maximum(landmark_qk, m_prev)
            alpha = tl.math.exp2(m_prev - m_curr)
            landmark_p = tl.math.exp2(landmark_qk - m_curr)
            l_prev = l_prev * alpha + landmark_p
            acc = acc * alpha[:, None]

            v_vals = tl.load(
                V_base + n_cur[:, None] * svn + offs_d[None, :] * svd,
                mask=n_cur[:, None] < N_CTX_KV,
                other=0.0,
            )
            row_scale = landmark_p * inv_normal_denom
            grouped_p = (normal_p * row_scale[:, None]).to(Q.dtype.element_ty)
            acc += tl.dot(grouped_p, v_vals, allow_tf32=False)
            m_prev = m_curr

        # Current block is standard causal attention over ordinary tokens.  Its
        # landmark KV is naturally excluded from ordinary rows by causality and
        # from the landmark row by the effective-position adjustment above.
        n_cur = (N_PREFIX_Q + start_m) * BLOCK_N + offs_n
        k_vals = tl.load(
            K_base + n_cur[None, :] * skn + offs_d[:, None] * skd,
            mask=n_cur[None, :] < N_CTX_KV,
            other=0.0,
        )
        qk = tl.dot(q_vals, k_vals, allow_tf32=False) * qk_scale
        qk = tl.where(offs_m_real[:, None] >= n_cur[None, :], qk, float("-inf"))

        m_curr = tl.maximum(tl.max(qk, axis=1), m_prev)
        alpha = tl.math.exp2(m_prev - m_curr)
        p = tl.math.exp2(qk - m_curr[:, None])
        l_curr = tl.sum(p, axis=1) + l_prev * alpha
        acc = acc * alpha[:, None]
        v_vals = tl.load(
            V_base + n_cur[:, None] * svn + offs_d[None, :] * svd,
            mask=n_cur[:, None] < N_CTX_KV,
            other=0.0,
        )
        acc += tl.dot(p.to(Q.dtype.element_ty), v_vals, allow_tf32=False)
        acc = acc * (1.0 / l_curr)[:, None]

        offs_l = off_hz * N_CTX_Q + offs_m
        tl.store(L + offs_l, l_curr, mask=offs_m < N_CTX_Q)
        tl.store(M + offs_l, m_curr * LN2, mask=offs_m < N_CTX_Q)
        offs_o = off_hz * soh + offs_m[:, None] * som + offs_d[None, :] * sod
        tl.store(Out + offs_o, acc, mask=offs_m[:, None] < N_CTX_Q)


    @triton.jit
    def _bwd_preprocess(
        Out,
        soz,
        soh,
        som,
        sod,
        DO,
        L,
        slzh,
        slm,
        NewDO,
        Delta,
        N_CTX_Q,
        BLOCK_M: tl.constexpr,
        D_HEAD: tl.constexpr,
    ):
        launch_idx = tl.program_id(1) * tl.num_programs(0) + tl.program_id(0)
        off_hz = launch_idx % tl.num_programs(1)
        rank = launch_idx // tl.num_programs(1)
        start_m = (tl.num_programs(0) - 1) - rank
        off_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
        off_d = tl.arange(0, D_HEAD)
        off_o = off_hz * soh + off_m[:, None] * som + off_d[None, :] * sod
        off_l = off_hz * slzh + off_m * slm
        o = tl.load(Out + off_o).to(tl.float32)
        do = tl.load(DO + off_o).to(tl.float32)
        denom = tl.load(L + off_l).to(tl.float32)
        do = do / denom[:, None]
        delta = tl.sum(o * do, axis=1)
        tl.store(NewDO + off_o, do)
        tl.store(Delta + off_l, delta)


    @triton.jit
    def _bwd_kernel(
        Q,
        K,
        V,
        sm_scale,
        Out,
        DO,
        DQ,
        DK,
        DV,
        L,
        M,
        D,
        sqz,
        sqh,
        sqm,
        sqd,
        skz,
        skh,
        skn,
        skd,
        svz,
        svh,
        svn,
        svd,
        Z,
        H,
        N_CTX_Q,
        N_CTX_KV,
        BLOCK: tl.constexpr,
        BLOCK_DMODEL: tl.constexpr,
        N_PREFIX_Q: tl.constexpr,
    ):
        off_hz = tl.program_id(0)
        off_z = off_hz // H
        off_h = off_hz % H
        BLOCK_M: tl.constexpr = BLOCK
        BLOCK_N: tl.constexpr = BLOCK

        Q += off_z * sqz + off_h * sqh
        K += off_z * skz + off_h * skh
        V += off_z * svz + off_h * svh
        DO += off_z * sqz + off_h * sqh
        DQ += off_z * sqz + off_h * sqh
        DK += off_z * skz + off_h * skh
        DV += off_z * svz + off_h * svh

        offs_d = tl.arange(0, BLOCK_DMODEL)
        d_ptrs = D + off_hz * N_CTX_Q
        m_ptrs = M + off_hz * N_CTX_Q

        # One program owns a (batch, head), so dK/dV do not need atomics.
        for start_n in range(0, N_CTX_KV, BLOCK_N):
            start_n = tl.multiple_of(start_n, BLOCK_N)
            offs_n = start_n + tl.arange(0, BLOCK_N)
            k_ptrs = K + offs_n[:, None] * skn + offs_d[None, :] * skd
            v_ptrs = V + offs_n[:, None] * svn + offs_d[None, :] * svd
            k = tl.load(k_ptrs)
            v = tl.load(v_ptrs)
            dv = tl.zeros([BLOCK_N, BLOCK_DMODEL], dtype=tl.float32)
            dk = tl.zeros([BLOCK_N, BLOCK_DMODEL], dtype=tl.float32)

            if start_n < N_PREFIX_Q * BLOCK_M:
                start_q_index = 0
            elif N_CTX_Q <= start_n - N_PREFIX_Q * BLOCK_M:
                start_q_index = start_n - N_PREFIX_Q * BLOCK_M
            else:
                # This is the current block for the first query block that can
                # see it, hence ordinary causal softmax rather than landmark
                # grouped softmax.
                first_start_m = start_n - N_PREFIX_Q * BLOCK_M
                first_start_m = tl.multiple_of(first_start_m, BLOCK_M)
                offs_m = first_start_m + tl.arange(0, BLOCK_M)
                offs_m_real = offs_m + N_PREFIX_Q * BLOCK_M
                offs_m_real += tl.where(tl.arange(0, BLOCK_M) == BLOCK_M - 1, -1, 0)

                q_ptrs = Q + offs_m[:, None] * sqm + offs_d[None, :] * sqd
                do_ptrs = DO + offs_m[:, None] * sqm + offs_d[None, :] * sqd
                dq_ptrs = DQ + offs_m[:, None] * sqm + offs_d[None, :] * sqd
                q = tl.load(q_ptrs)
                qk = tl.dot(q, tl.trans(k), allow_tf32=False)
                qk = tl.where(offs_m_real[:, None] >= offs_n[None, :], qk, float("-inf"))
                m = tl.load(m_ptrs + offs_m)
                last_p = tl.exp(qk * sm_scale - m[:, None])
                do = tl.load(do_ptrs)
                dv += tl.dot(tl.trans(last_p.to(Q.dtype.element_ty)), do, allow_tf32=False)

                di = tl.load(d_ptrs + offs_m)
                last_dp = tl.dot(do, tl.trans(v), allow_tf32=False) - di[:, None]
                ds = last_p * last_dp * sm_scale
                dk += tl.dot(tl.trans(ds.to(Q.dtype.element_ty)), q, allow_tf32=False)
                dq = tl.load(dq_ptrs)
                dq += tl.dot(ds.to(Q.dtype.element_ty), k, allow_tf32=False)
                tl.store(dq_ptrs, dq)
                start_q_index = first_start_m + BLOCK_M

            # For later query blocks this KV block is a historical block.  Its
            # landmark logit gates the conditional softmax over ordinary tokens.
            for start_m in range(start_q_index, N_CTX_Q, BLOCK_M):
                start_m = tl.multiple_of(start_m, BLOCK_M)
                offs_m = start_m + tl.arange(0, BLOCK_M)
                q_ptrs = Q + offs_m[:, None] * sqm + offs_d[None, :] * sqd
                do_ptrs = DO + offs_m[:, None] * sqm + offs_d[None, :] * sqd
                dq_ptrs = DQ + offs_m[:, None] * sqm + offs_d[None, :] * sqd
                q = tl.load(q_ptrs)
                qk = tl.dot(q, tl.trans(k), allow_tf32=False) * sm_scale

                landmark_qk = tl.max(
                    tl.where(
                        tl.arange(0, BLOCK_N)[None, :] == BLOCK_N - 1,
                        qk,
                        float("-inf"),
                    ),
                    axis=1,
                )
                normal_qk = tl.where(
                    tl.arange(0, BLOCK_N)[None, :] == BLOCK_N - 1,
                    float("-inf"),
                    qk,
                )
                m = tl.load(m_ptrs + offs_m)
                p = tl.exp(landmark_qk - m)
                do = tl.load(do_ptrs)

                normal_m = tl.max(normal_qk, axis=1)
                normal_p = tl.exp(normal_qk - normal_m[:, None])
                normal_p_normalized = normal_p / tl.sum(normal_p, axis=1)[:, None]
                normal_kv = tl.dot(
                    normal_p_normalized.to(Q.dtype.element_ty), v, allow_tf32=False
                )
                normal_d = tl.sum(do * normal_kv, axis=1)

                dv += tl.dot(
                    tl.trans((p[:, None] * normal_p_normalized).to(Q.dtype.element_ty)),
                    do,
                    allow_tf32=False,
                )

                di = tl.load(d_ptrs + offs_m)
                landmark_ds = p * (normal_d - di)
                normal_dp = tl.dot(do, tl.trans(v), allow_tf32=False) - normal_d[:, None]
                normal_ds = p[:, None] * normal_p_normalized * normal_dp
                ds = tl.where(
                    tl.arange(0, BLOCK_N)[None, :] == BLOCK_N - 1,
                    landmark_ds[:, None],
                    normal_ds,
                ) * sm_scale

                dk += tl.dot(tl.trans(ds.to(Q.dtype.element_ty)), q, allow_tf32=False)
                dq = tl.load(dq_ptrs)
                dq += tl.dot(ds.to(Q.dtype.element_ty), k, allow_tf32=False)
                tl.store(dq_ptrs, dq)

            dv_ptrs = DV + offs_n[:, None] * svn + offs_d[None, :] * svd
            dk_ptrs = DK + offs_n[:, None] * skn + offs_d[None, :] * skd
            tl.store(dv_ptrs, dv)
            tl.store(dk_ptrs, dk)


class _FusedLandmarkAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q: Tensor, k: Tensor, v: Tensor, n_prefix_q: int, sm_scale: float, block_size: int, backward_impl: str):
        assert triton is not None
        q = q.contiguous()
        k = k.contiguous()
        v = v.contiguous()
        batch, heads, query_length, dim = q.shape

        out = torch.empty_like(q)
        grid = (triton.cdiv(query_length, block_size), batch * heads, 1)
        l = torch.empty((batch * heads, query_length), device=q.device, dtype=torch.float32)
        m = torch.empty_like(l)
        num_warps = 4 if dim <= 64 else 8
        num_stages = 2 if torch.cuda.get_device_capability(q.device)[0] >= 8 else 1
        _fwd_kernel[grid](
            q,
            k,
            v,
            sm_scale,
            out,
            q.stride(0), q.stride(1), q.stride(2), q.stride(3),
            k.stride(0), k.stride(1), k.stride(2), k.stride(3),
            v.stride(0), v.stride(1), v.stride(2), v.stride(3),
            out.stride(0), out.stride(1), out.stride(2), out.stride(3),
            l,
            m,
            batch,
            heads,
            query_length,
            k.shape[2],
            BLOCK=block_size,
            BLOCK_DMODEL=dim,
            N_PREFIX_Q=n_prefix_q,
            num_warps=num_warps,
            num_stages=num_stages,
        )
        ctx.save_for_backward(q, k, v, out, l, m)
        ctx.grid = grid
        ctx.sm_scale = sm_scale
        ctx.block_size = block_size
        ctx.dim = dim
        ctx.n_prefix_q = n_prefix_q
        ctx.backward_impl = backward_impl
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, do: Tensor):
        assert triton is not None
        block_size = ctx.block_size
        q, k, v, out, l, m = ctx.saved_tensors
        do = do.contiguous()
        if ctx.backward_impl == "split":
            dq, dk, dv = split_backward(q, k, v, out, do, l, m,
                                       block_size=block_size, scale=ctx.sm_scale)
            return dq, dk, dv, None, None, None, None
        dq = torch.zeros_like(q, dtype=torch.float32)
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)
        do_scaled = torch.empty_like(do)
        delta = torch.empty_like(l)

        _bwd_preprocess[(ctx.grid[0], ctx.grid[1])](
            out,
            out.stride(0), out.stride(1), out.stride(2), out.stride(3),
            do,
            l,
            l.stride(0),
            l.stride(1),
            do_scaled,
            delta,
            q.shape[2],
            BLOCK_M=block_size,
            D_HEAD=ctx.dim,
        )
        _bwd_kernel[(ctx.grid[1],)](
            q,
            k,
            v,
            ctx.sm_scale,
            out,
            do_scaled,
            dq,
            dk,
            dv,
            l,
            m,
            delta,
            q.stride(0), q.stride(1), q.stride(2), q.stride(3),
            k.stride(0), k.stride(1), k.stride(2), k.stride(3),
            v.stride(0), v.stride(1), v.stride(2), v.stride(3),
            q.shape[0],
            q.shape[1],
            q.shape[2],
            k.shape[2],
            BLOCK=block_size,
            BLOCK_DMODEL=ctx.dim,
            N_PREFIX_Q=ctx.n_prefix_q,
            num_warps=8,
            num_stages=1,
        )
        return dq, dk, dv, None, None, None, None


def triton_landmark_available() -> bool:
    """Return whether the Triton module is importable.

    CUDA availability is intentionally checked by the call site so importing
    this module remains safe on CPU-only validation hosts.
    """

    return triton is not None


def _validate_inputs(q: Tensor, k: Tensor, v: Tensor, block_size: int) -> int:
    if not q.is_cuda or not k.is_cuda or not v.is_cuda:
        raise ValueError("CUDA tensors are required for Triton Landmark Attention")
    if triton is None:
        raise RuntimeError("Triton is not installed")
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("q, k, and v must have shape [batch, heads, sequence, dim]")
    if q.shape[:2] != k.shape[:2] or k.shape != v.shape:
        raise ValueError("q/k/v batch-head dimensions must match and k/v shapes must match")
    if q.shape[-1] != k.shape[-1]:
        raise ValueError("q and k head dimensions must match")
    if q.dtype != k.dtype or q.dtype != v.dtype:
        raise ValueError("q, k, and v must use the same dtype")
    if q.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("Triton Landmark Attention supports FP16/BF16 inputs")
    if q.device != k.device or q.device != v.device:
        raise ValueError("q, k, and v must be on the same CUDA device")
    if block_size not in (32, 64, 128):
        raise ValueError("block_size must be one of 32, 64, or 128")
    if q.shape[-1] not in (16, 32, 64, 128):
        raise ValueError("head dimension must be one of 16, 32, 64, or 128")
    if q.shape[-2] == 0 or q.shape[-2] % block_size:
        raise ValueError("query sequence length must contain complete landmark blocks")
    if k.shape[-2] % block_size:
        raise ValueError("key/value sequence length must contain complete landmark blocks")
    history = k.shape[-2] - q.shape[-2]
    if history < 0 or history % block_size:
        raise ValueError("KV prefix length must be a non-negative multiple of block_size")
    return history // block_size


def resolve_backward_impl(value: Optional[str]) -> str:
    value = os.environ.get("LANDMARK_BWD_IMPL", "split") if value is None else value
    if value not in ("serial", "split"):
        raise ValueError("LANDMARK_BWD_IMPL must be serial or split")
    return value


def triton_landmark_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    block_size: int = 64,
    scale: Optional[float] = None,
    backward_impl: Optional[str] = None,
) -> Tensor:
    """Run exact regular-layout Landmark Grouped Softmax with fused Triton.

    This is an exact attention backend, not a HISA/sparse approximation.
    Landmark tokens are assumed to occupy ``block_size - 1`` in every block.
    """

    backward_impl = resolve_backward_impl(backward_impl)
    n_prefix_blocks = _validate_inputs(q, k, v, block_size)
    if scale is None:
        scale = 1.0 / math.sqrt(q.shape[-1])
    if not math.isfinite(float(scale)) or float(scale) <= 0.0:
        raise ValueError("scale must be a finite positive number")
    return _FusedLandmarkAttention.apply(
        q,
        k,
        v,
        n_prefix_blocks,
        float(scale),
        int(block_size),
        backward_impl,
    )


__all__ = ["triton_landmark_attention", "triton_landmark_available"]
