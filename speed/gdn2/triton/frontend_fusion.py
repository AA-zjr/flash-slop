"""GDN-2 frontend fusion (imports native parameters & function pool, applies Triton/TE)."""

from __future__ import annotations

import os
import types

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..native import (
    GDN2_BRANCHES,
    GDN2Attention,
    gdn2_conv_prefix,
    gdn2_conv_tail_cache,
)
from ..short_conv import CausalDepthwiseShortConv1d

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
    _TRITON_IMPORT_ERROR: str | None = None
except Exception as _exc:  # pragma: no cover - CPU-only hosts without Triton
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _TRITON_AVAILABLE = False
    _TRITON_IMPORT_ERROR = repr(_exc)

try:
    from .fused_conv_norm import can_fuse_qkv_conv_silu_l2norm, fused_qkv_conv_silu_l2norm
except Exception:
    can_fuse_qkv_conv_silu_l2norm = None
    fused_qkv_conv_silu_l2norm = None

try:
    from .fused_gates import can_fuse_bw_sigmoid, fused_bw_sigmoid
except Exception:
    can_fuse_bw_sigmoid = None
    fused_bw_sigmoid = None

_BRANCHES = GDN2_BRANCHES
_UNFUSED_SUBMODULES = (
    "q_proj", "k_proj", "v_proj", "q_conv1d", "k_conv1d", "v_conv1d",
    "f_proj", "b_proj", "w_proj", "g_proj",
)


_GDN2_FRONTEND_STATS: dict[str, Any] = {
    "split_linear_hits": 0,
    "split_linear_fallback_hits": 0,
    "te_split_in_proj_hits": 0,
    "te_fused_frontend_hits": 0,
    "te_fused_frontend_bwd_hits": 0,
    "te_fused_frontend_fallback_hits": 0,
    "fg_down_split_hits": 0,
    "g_up_2d_addmm_hits": 0,
    "last_fallback_reason": None,
}


def _inc_te_fused_frontend_bwd() -> None:
    _GDN2_FRONTEND_STATS["te_fused_frontend_bwd_hits"] += 1


def get_gdn2_frontend_stats(reset: bool = False) -> dict[str, Any]:
    stats = dict(_GDN2_FRONTEND_STATS)
    if reset:
        for k, v in _GDN2_FRONTEND_STATS.items():
            _GDN2_FRONTEND_STATS[k] = None if (k == "last_fallback_reason" or v is None or isinstance(v, str)) else 0
    return stats


_WAVE23_LOWRANK_STATS: dict[str, Any] = {
    "dual_up_fwd_hits": 0,
    "single_up_fwd_hits": 0,
    "dual_dgrad_bwd_hits": 0,
    "single_dgrad_bwd_hits": 0,
    "dual_wgrad_bwd_hits": 0,
    "single_wgrad_bwd_hits": 0,
    "fused_bias_wgrad_hits": 0,
    "fallback_hits": 0,
    "last_fallback_reason": None,
}

_CUDA_CC_CACHE: dict[int, tuple[int, int]] = {}


def get_wave23_lowrank_stats(reset: bool = False) -> dict[str, Any]:
    stats = dict(_WAVE23_LOWRANK_STATS)
    if reset:
        for k, v in _WAVE23_LOWRANK_STATS.items():
            _WAVE23_LOWRANK_STATS[k] = (
                None if (k == "last_fallback_reason" or v is None or isinstance(v, str)) else 0
            )
    return stats


def _get_cuda_cc(device: torch.device) -> tuple[int, int]:
    idx = int(device.index if device.index is not None else torch.cuda.current_device())
    cc = _CUDA_CC_CACHE.get(idx)
    if cc is None:
        cc = tuple(int(x) for x in torch.cuda.get_device_capability(idx))
        _CUDA_CC_CACHE[idx] = cc
    return cc


def parse_lowrank_gemm_env() -> tuple[str, bool, str]:
    """Validate Wave 23 low-rank GEMM env flags fail-closed.

    Returns ``(gemm_mode, require_gemm, wgrad_mode)``.
    """
    gemm_mode = os.environ.get("GDN2_FUSED_LOWRANK_GEMM", "auto").strip().lower()
    if gemm_mode not in ("auto", "0", "1"):
        raise ValueError(
            f"Invalid GDN2_FUSED_LOWRANK_GEMM={gemm_mode!r}; expected 'auto', '0', or '1'"
        )
    req_raw = os.environ.get("GDN2_REQUIRE_FUSED_LOWRANK_GEMM", "0").strip()
    if req_raw not in ("0", "1"):
        raise ValueError(
            f"Invalid GDN2_REQUIRE_FUSED_LOWRANK_GEMM={req_raw!r}; expected '0' or '1'"
        )
    require_gemm = req_raw == "1"
    wgrad_mode = os.environ.get("GDN2_FUSED_LOWRANK_WGRAD", "0").strip().lower()
    if wgrad_mode not in ("auto", "0", "1"):
        raise ValueError(
            f"Invalid GDN2_FUSED_LOWRANK_WGRAD={wgrad_mode!r}; expected 'auto', '0', or '1'"
        )
    if require_gemm and gemm_mode == "0":
        raise RuntimeError(
            "GDN2_REQUIRE_FUSED_LOWRANK_GEMM=1 conflicts with GDN2_FUSED_LOWRANK_GEMM=0"
        )
    return gemm_mode, require_gemm, wgrad_mode


def _check_lowrank_gemm_capable(
    tensors: tuple[torch.Tensor, ...],
    *,
    m_dim: int,
    n_dim: int,
    r_dim: int,
    require_gemm: bool,
    op_name: str,
) -> tuple[bool, str | None]:
    if not _TRITON_AVAILABLE:
        reason = f"{op_name}:triton_unavailable({_TRITON_IMPORT_ERROR})"
    elif m_dim <= 0 or n_dim <= 0 or r_dim <= 0:
        reason = f"{op_name}:empty_shape(M={m_dim},N={n_dim},R={r_dim})"
    elif (r_dim % 16) != 0:
        reason = f"{op_name}:unaligned_R({r_dim})"
    elif any(not t.is_cuda for t in tensors):
        reason = f"{op_name}:non_cuda_tensor"
    elif any(t.dtype != torch.bfloat16 for t in tensors):
        dtypes = tuple(str(t.dtype) for t in tensors)
        reason = f"{op_name}:non_bf16_dtype({dtypes})"
    elif any(t.stride(-1) != 1 for t in tensors):
        strides = tuple(tuple(t.stride()) for t in tensors)
        reason = f"{op_name}:non_unit_inner_stride({strides})"
    else:
        cc = _get_cuda_cc(tensors[0].device)
        if cc < (8, 0):
            reason = f"{op_name}:unsupported_cc(sm_{cc[0]}{cc[1]})"
        else:
            return True, None

    _WAVE23_LOWRANK_STATS["fallback_hits"] += 1
    _WAVE23_LOWRANK_STATS["last_fallback_reason"] = reason
    if require_gemm:
        raise RuntimeError(f"GDN2_REQUIRE_FUSED_LOWRANK_GEMM=1 failed: {reason}")
    return False, reason


if _TRITON_AVAILABLE:

    @triton.jit(do_not_specialize=["M"])
    def _lowrank_dual_up_fwd_kernel(
        x0_ptr,
        x1_ptr,
        w0_ptr,
        w1_ptr,
        bias_ptr,
        y0_ptr,
        y1_ptr,
        M,
        N,
        R,
        stride_x0m,
        stride_x1m,
        stride_w0n,
        stride_w1n,
        stride_y0m,
        stride_y1m,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        GROUP_SIZE_M: tl.constexpr,
        NUM_BATCHES: tl.constexpr,
        BIAS_BATCH: tl.constexpr,
        EVEN_M: tl.constexpr,
        EVEN_N: tl.constexpr,
        EVEN_R: tl.constexpr,
    ):
        """Fused 1- or 2-batch low-rank BF16 up-projection: y = x @ w.T (+ optional bias)."""
        pid = tl.program_id(0)
        pid_b = tl.program_id(1)
        num_pid_m = tl.cdiv(M, BM)
        num_pid_n = tl.cdiv(N, BN)
        num_pid_in_group = GROUP_SIZE_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_SIZE_M
        group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_SIZE_M)
        pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m

        if NUM_BATCHES == 1:
            x_ptr = x0_ptr
            stride_xm = stride_x0m
            w_ptr = w0_ptr
            stride_wn = stride_w0n
            y_ptr = y0_ptr
            stride_ym = stride_y0m
        else:
            if pid_b == 0:
                x_ptr = x0_ptr
                stride_xm = stride_x0m
                w_ptr = w0_ptr
                stride_wn = stride_w0n
                y_ptr = y0_ptr
                stride_ym = stride_y0m
            else:
                x_ptr = x1_ptr
                stride_xm = stride_x1m
                w_ptr = w1_ptr
                stride_wn = stride_w1n
                y_ptr = y1_ptr
                stride_ym = stride_y1m

        offs_m = (pid_m * BM + tl.arange(0, BM)).to(tl.int64)
        offs_n = (pid_n * BN + tl.arange(0, BN)).to(tl.int64)
        offs_k = tl.arange(0, BK)

        if not EVEN_M:
            m_mask = offs_m < M
        if not EVEN_N:
            n_mask = offs_n < N

        x_ptrs = x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :]
        w_ptrs = w_ptr + offs_n[:, None] * stride_wn + offs_k[None, :]

        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k_start in range(0, R, BK):
            if EVEN_R:
                if EVEN_M:
                    x_tile = tl.load(x_ptrs)
                else:
                    x_tile = tl.load(x_ptrs, mask=m_mask[:, None], other=0.0)
                if EVEN_N:
                    w_tile = tl.load(w_ptrs)
                else:
                    w_tile = tl.load(w_ptrs, mask=n_mask[:, None], other=0.0)
            else:
                k_mask = (k_start + offs_k) < R
                if EVEN_M:
                    x_tile = tl.load(x_ptrs, mask=k_mask[None, :], other=0.0)
                else:
                    x_tile = tl.load(x_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)
                if EVEN_N:
                    w_tile = tl.load(w_ptrs, mask=k_mask[None, :], other=0.0)
                else:
                    w_tile = tl.load(w_ptrs, mask=n_mask[:, None] & k_mask[None, :], other=0.0)
            acc = tl.dot(x_tile, tl.trans(w_tile), acc)
            x_ptrs += BK
            w_ptrs += BK

        if BIAS_BATCH == 0:
            if pid_b == 0:
                if EVEN_N:
                    b_vec = tl.load(bias_ptr + offs_n).to(tl.float32)
                else:
                    b_vec = tl.load(bias_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)
                acc = acc + b_vec[None, :]
        elif BIAS_BATCH == 1:
            if pid_b == 1:
                if EVEN_N:
                    b_vec = tl.load(bias_ptr + offs_n).to(tl.float32)
                else:
                    b_vec = tl.load(bias_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)
                acc = acc + b_vec[None, :]

        y_ptrs = y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :]
        y_val = acc.to(y_ptr.dtype.element_ty)
        if EVEN_M and EVEN_N:
            tl.store(y_ptrs, y_val)
        elif EVEN_M:
            tl.store(y_ptrs, y_val, mask=n_mask[None, :])
        elif EVEN_N:
            tl.store(y_ptrs, y_val, mask=m_mask[:, None])
        else:
            tl.store(y_ptrs, y_val, mask=m_mask[:, None] & n_mask[None, :])

    @triton.jit(do_not_specialize=["M"])
    def _lowrank_dual_dgrad_bwd_kernel(
        dy0_ptr,
        dy1_ptr,
        w0_ptr,
        w1_ptr,
        dx0_ptr,
        dx1_ptr,
        M,
        N,
        R,
        stride_dy0m,
        stride_dy1m,
        stride_w0n,
        stride_w1n,
        stride_dx0m,
        stride_dx1m,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        NUM_BATCHES: tl.constexpr,
        EVEN_M: tl.constexpr,
        EVEN_N: tl.constexpr,
        EVEN_R: tl.constexpr,
    ):
        """Fused 1- or 2-batch low-rank BF16 dgrad: dx = dy @ w into arbitrary row-strided dx."""
        pid_m = tl.program_id(0)
        pid_r = tl.program_id(1)
        pid_b = tl.program_id(2)

        if NUM_BATCHES == 1:
            dy_ptr = dy0_ptr
            stride_dym = stride_dy0m
            w_ptr = w0_ptr
            stride_wn = stride_w0n
            dx_ptr = dx0_ptr
            stride_dxm = stride_dx0m
        else:
            if pid_b == 0:
                dy_ptr = dy0_ptr
                stride_dym = stride_dy0m
                w_ptr = w0_ptr
                stride_wn = stride_w0n
                dx_ptr = dx0_ptr
                stride_dxm = stride_dx0m
            else:
                dy_ptr = dy1_ptr
                stride_dym = stride_dy1m
                w_ptr = w1_ptr
                stride_wn = stride_w1n
                dx_ptr = dx1_ptr
                stride_dxm = stride_dx1m

        offs_m = (pid_m * BM + tl.arange(0, BM)).to(tl.int64)
        offs_r = (pid_r * BN + tl.arange(0, BN)).to(tl.int64)
        offs_k = tl.arange(0, BK)

        if not EVEN_M:
            m_mask = offs_m < M
        if not EVEN_R:
            r_mask = offs_r < R

        dy_ptrs = dy_ptr + offs_m[:, None] * stride_dym + offs_k[None, :]
        w_ptrs = w_ptr + offs_k[:, None].to(tl.int64) * stride_wn + offs_r[None, :]

        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k_start in range(0, N, BK):
            if EVEN_N:
                if EVEN_M:
                    dy_tile = tl.load(dy_ptrs)
                else:
                    dy_tile = tl.load(dy_ptrs, mask=m_mask[:, None], other=0.0)
                if EVEN_R:
                    w_tile = tl.load(w_ptrs)
                else:
                    w_tile = tl.load(w_ptrs, mask=r_mask[None, :], other=0.0)
            else:
                k_mask = (k_start + offs_k) < N
                if EVEN_M:
                    dy_tile = tl.load(dy_ptrs, mask=k_mask[None, :], other=0.0)
                else:
                    dy_tile = tl.load(dy_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)
                if EVEN_R:
                    w_tile = tl.load(w_ptrs, mask=k_mask[:, None], other=0.0)
                else:
                    w_tile = tl.load(w_ptrs, mask=k_mask[:, None] & r_mask[None, :], other=0.0)
            acc = tl.dot(dy_tile, w_tile, acc)
            dy_ptrs += BK
            w_ptrs += BK * stride_wn

        dx_ptrs = dx_ptr + offs_m[:, None] * stride_dxm + offs_r[None, :]
        dx_val = acc.to(dx_ptr.dtype.element_ty)
        if EVEN_M and EVEN_R:
            tl.store(dx_ptrs, dx_val)
        elif EVEN_M:
            tl.store(dx_ptrs, dx_val, mask=r_mask[None, :])
        elif EVEN_R:
            tl.store(dx_ptrs, dx_val, mask=m_mask[:, None])
        else:
            tl.store(dx_ptrs, dx_val, mask=m_mask[:, None] & r_mask[None, :])

    @triton.jit(do_not_specialize=["M"])
    def _lowrank_dual_wgrad_splitk_kernel(
        dy0_ptr,
        dy1_ptr,
        x0_ptr,
        x1_ptr,
        partials_ptr,
        bias_partials_ptr,
        M,
        N,
        R,
        stride_dy0m,
        stride_dy1m,
        stride_x0m,
        stride_x1m,
        BM_N: tl.constexpr,
        BN_R: tl.constexpr,
        BK: tl.constexpr,
        SPLIT_K: tl.constexpr,
        NUM_BATCHES: tl.constexpr,
        BIAS_BATCH: tl.constexpr,
        EVEN_SPLIT: tl.constexpr,
        EVEN_N: tl.constexpr,
        EVEN_R: tl.constexpr,
    ):
        """Split-K 1- or 2-batch low-rank BF16 wgrad + optional fused bias-grad partial."""
        pid_nr = tl.program_id(0)
        pid_sk = tl.program_id(1)
        pid_b = tl.program_id(2)

        num_pid_r = tl.cdiv(R, BN_R)
        pid_n = pid_nr // num_pid_r
        pid_r = pid_nr % num_pid_r

        if NUM_BATCHES == 1:
            dy_ptr = dy0_ptr
            stride_dym = stride_dy0m
            x_ptr = x0_ptr
            stride_xm = stride_x0m
        else:
            if pid_b == 0:
                dy_ptr = dy0_ptr
                stride_dym = stride_dy0m
                x_ptr = x0_ptr
                stride_xm = stride_x0m
            else:
                dy_ptr = dy1_ptr
                stride_dym = stride_dy1m
                x_ptr = x1_ptr
                stride_xm = stride_x1m

        offs_n = (pid_n * BM_N + tl.arange(0, BM_N)).to(tl.int64)
        offs_r = (pid_r * BN_R + tl.arange(0, BN_R)).to(tl.int64)
        offs_k = tl.arange(0, BK)

        if not EVEN_N:
            n_mask = offs_n < N
        if not EVEN_R:
            r_mask = offs_r < R

        rows_per_split = tl.cdiv(tl.cdiv(M, SPLIT_K), BK) * BK
        m_start = pid_sk * rows_per_split
        m_end = tl.minimum(m_start + rows_per_split, M)

        init_k = (m_start + offs_k).to(tl.int64)
        dy_ptrs = dy_ptr + init_k[:, None] * stride_dym + offs_n[None, :]
        x_ptrs = x_ptr + init_k[:, None] * stride_xm + offs_r[None, :]

        acc = tl.zeros((BM_N, BN_R), dtype=tl.float32)
        if BIAS_BATCH != -1:
            bias_acc = tl.zeros((BM_N,), dtype=tl.float32)

        for k_start in range(m_start, m_end, BK):
            if EVEN_SPLIT:
                if EVEN_N:
                    dy_tile = tl.load(dy_ptrs)
                else:
                    dy_tile = tl.load(dy_ptrs, mask=n_mask[None, :], other=0.0)
                if EVEN_R:
                    x_tile = tl.load(x_ptrs)
                else:
                    x_tile = tl.load(x_ptrs, mask=r_mask[None, :], other=0.0)
            else:
                k_mask = (k_start + offs_k) < m_end
                if EVEN_N:
                    dy_tile = tl.load(dy_ptrs, mask=k_mask[:, None], other=0.0)
                else:
                    dy_tile = tl.load(dy_ptrs, mask=k_mask[:, None] & n_mask[None, :], other=0.0)
                if EVEN_R:
                    x_tile = tl.load(x_ptrs, mask=k_mask[:, None], other=0.0)
                else:
                    x_tile = tl.load(x_ptrs, mask=k_mask[:, None] & r_mask[None, :], other=0.0)
            acc = tl.dot(tl.trans(dy_tile), x_tile, acc)
            if BIAS_BATCH != -1:
                if (pid_b == BIAS_BATCH) & (pid_r == 0):
                    bias_acc = bias_acc + tl.sum(dy_tile.to(tl.float32), axis=0)
            dy_ptrs += BK * stride_dym
            x_ptrs += BK * stride_xm

        p_base = (pid_b * SPLIT_K + pid_sk).to(tl.int64) * N * R
        p_ptrs = partials_ptr + p_base + offs_n[:, None] * R + offs_r[None, :]
        if EVEN_N and EVEN_R:
            tl.store(p_ptrs, acc)
        elif EVEN_N:
            tl.store(p_ptrs, acc, mask=r_mask[None, :])
        elif EVEN_R:
            tl.store(p_ptrs, acc, mask=n_mask[:, None])
        else:
            tl.store(p_ptrs, acc, mask=n_mask[:, None] & r_mask[None, :])

        if BIAS_BATCH != -1:
            if (pid_b == BIAS_BATCH) & (pid_r == 0):
                bp_ptrs = bias_partials_ptr + pid_sk.to(tl.int64) * N + offs_n
                if EVEN_N:
                    tl.store(bp_ptrs, bias_acc)
                else:
                    tl.store(bp_ptrs, bias_acc, mask=n_mask)

    @triton.jit
    def _lowrank_wgrad_reduce_kernel(
        partials_ptr,
        bias_partials_ptr,
        out0_ptr,
        out1_ptr,
        out_bias_ptr,
        NR,
        N,
        n_w_blocks,
        SPLIT_K: tl.constexpr,
        NUM_BATCHES: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        ACCUM0: tl.constexpr,
        ACCUM1: tl.constexpr,
        ACCUM_BIAS: tl.constexpr,
        BLOCK_E: tl.constexpr,
    ):
        """Fused Split-K partial reduction directly into param.grad (+ optional bias param.grad)."""
        pid = tl.program_id(0)
        offs = tl.arange(0, BLOCK_E)

        if pid < n_w_blocks:
            idx = pid.to(tl.int64) * BLOCK_E + offs
            mask = idx < NR
            acc = tl.zeros((BLOCK_E,), dtype=tl.float32)
            for s in tl.static_range(0, SPLIT_K):
                acc += tl.load(partials_ptr + (idx + s * NR), mask=mask, other=0.0)
            if ACCUM0:
                acc += tl.load(out0_ptr + idx, mask=mask, other=0.0).to(tl.float32)
            tl.store(out0_ptr + idx, acc.to(out0_ptr.dtype.element_ty), mask=mask)
        else:
            if NUM_BATCHES == 2:
                if pid < 2 * n_w_blocks:
                    idx = (pid - n_w_blocks).to(tl.int64) * BLOCK_E + offs
                    mask = idx < NR
                    acc = tl.zeros((BLOCK_E,), dtype=tl.float32)
                    for s in tl.static_range(0, SPLIT_K):
                        acc += tl.load(partials_ptr + (idx + (SPLIT_K + s) * NR), mask=mask, other=0.0)
                    if ACCUM1:
                        acc += tl.load(out1_ptr + idx, mask=mask, other=0.0).to(tl.float32)
                    tl.store(out1_ptr + idx, acc.to(out1_ptr.dtype.element_ty), mask=mask)
                else:
                    if HAS_BIAS:
                        b_pid = pid - 2 * n_w_blocks
                        idx = b_pid.to(tl.int64) * BLOCK_E + offs
                        mask = idx < N
                        acc = tl.zeros((BLOCK_E,), dtype=tl.float32)
                        for s in tl.static_range(0, SPLIT_K):
                            acc += tl.load(bias_partials_ptr + (idx + s * N), mask=mask, other=0.0)
                        if ACCUM_BIAS:
                            acc += tl.load(out_bias_ptr + idx, mask=mask, other=0.0).to(tl.float32)
                        tl.store(out_bias_ptr + idx, acc.to(out_bias_ptr.dtype.element_ty), mask=mask)
            else:
                if HAS_BIAS:
                    b_pid = pid - n_w_blocks
                    idx = b_pid.to(tl.int64) * BLOCK_E + offs
                    mask = idx < N
                    acc = tl.zeros((BLOCK_E,), dtype=tl.float32)
                    for s in tl.static_range(0, SPLIT_K):
                        acc += tl.load(bias_partials_ptr + (idx + s * N), mask=mask, other=0.0)
                    if ACCUM_BIAS:
                        acc += tl.load(out_bias_ptr + idx, mask=mask, other=0.0).to(tl.float32)
                    tl.store(out_bias_ptr + idx, acc.to(out_bias_ptr.dtype.element_ty), mask=mask)


def _choose_wgrad_split_k(m_dim: int, n_dim: int, num_batches: int, bm_n: int = 64, bk: int = 64) -> int:
    base_tiles = ((n_dim + bm_n - 1) // bm_n) * num_batches
    max_splits_by_m = max(1, m_dim // (4 * bk))
    split_k = 1
    while split_k < 16 and split_k * 2 <= max_splits_by_m and base_tiles * split_k < 256:
        split_k *= 2
    return split_k


def _prepare_wgrad_target(
    param: Any,
    shape: tuple[int, ...],
    device: torch.device,
    fallback_dtype: torch.dtype,
    can_accum_fn,
) -> tuple[torch.Tensor, bool, bool]:
    """Return ``(out_buf, accum, assign_inplace)`` for in-place or returned wgrad/bias-grad."""
    target_dtype = param.dtype if isinstance(param, nn.Parameter) else fallback_dtype
    if (
        can_accum_fn(param, target_dtype)
        and target_dtype in (torch.bfloat16, torch.float32, torch.float16)
        and param.device == device
        and tuple(param.shape) == shape
    ):
        existing = param.grad
        if existing is None:
            return torch.empty_like(param), False, True
        if (
            existing.dtype == target_dtype
            and existing.device == param.device
            and existing.shape == param.shape
            and existing.is_contiguous()
        ):
            return existing, True, True
    return torch.empty(shape, device=device, dtype=fallback_dtype), False, False


def lowrank_up_single(
    x_2d: torch.Tensor,
    w: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Single low-rank BF16 up-projection ``x_2d @ w.T (+ bias)`` via Triton or cuBLAS fallback."""
    gemm_mode, require_gemm, _ = parse_lowrank_gemm_env()
    m_dim, r_dim = int(x_2d.shape[0]), int(x_2d.shape[1])
    n_dim = int(w.shape[0])
    if gemm_mode != "0":
        check_tensors = (x_2d, w, bias) if bias is not None else (x_2d, w)
        ok, _ = _check_lowrank_gemm_capable(
            check_tensors,
            m_dim=m_dim,
            n_dim=n_dim,
            r_dim=r_dim,
            require_gemm=require_gemm,
            op_name="up_single",
        )
        if ok:
            y = torch.empty((m_dim, n_dim), device=x_2d.device, dtype=x_2d.dtype)
            bm, bn, bk = 64, 128, 64
            grid = (triton.cdiv(m_dim, bm) * triton.cdiv(n_dim, bn), 1)
            _lowrank_dual_up_fwd_kernel[grid](
                x_2d,
                x_2d,
                w,
                w,
                bias if bias is not None else y,
                y,
                y,
                m_dim,
                n_dim,
                r_dim,
                int(x_2d.stride(0)),
                int(x_2d.stride(0)),
                int(w.stride(0)),
                int(w.stride(0)),
                int(y.stride(0)),
                int(y.stride(0)),
                BM=bm,
                BN=bn,
                BK=bk,
                GROUP_SIZE_M=8,
                NUM_BATCHES=1,
                BIAS_BATCH=0 if bias is not None else -1,
                EVEN_M=(m_dim % bm == 0),
                EVEN_N=(n_dim % bn == 0),
                EVEN_R=(r_dim % bk == 0),
                num_warps=8,
                num_stages=2,
            )
            _WAVE23_LOWRANK_STATS["single_up_fwd_hits"] += 1
            return y
    if bias is not None:
        return F.linear(x_2d, w, bias)
    return torch.mm(x_2d, w.t())


def lowrank_up_dual(
    x0_2d: torch.Tensor,
    w0: torch.Tensor,
    x1_2d: torch.Tensor,
    w1: torch.Tensor,
    *,
    bias1: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dual low-rank BF16 up-projection ``(x0 @ w0.T, x1 @ w1.T + bias1)`` in 1 Triton launch."""
    gemm_mode, require_gemm, _ = parse_lowrank_gemm_env()
    if gemm_mode != "0":
        if x0_2d.shape != x1_2d.shape or w0.shape != w1.shape:
            return (
                lowrank_up_single(x0_2d, w0),
                lowrank_up_single(x1_2d, w1, bias=bias1),
            )
        m_dim, r_dim = int(x0_2d.shape[0]), int(x0_2d.shape[1])
        n_dim = int(w0.shape[0])
        check_tensors = (x0_2d, x1_2d, w0, w1, bias1) if bias1 is not None else (x0_2d, x1_2d, w0, w1)
        ok, _ = _check_lowrank_gemm_capable(
            check_tensors,
            m_dim=m_dim,
            n_dim=n_dim,
            r_dim=r_dim,
            require_gemm=require_gemm,
            op_name="up_dual",
        )
        if ok:
            y0 = torch.empty((m_dim, n_dim), device=x0_2d.device, dtype=x0_2d.dtype)
            y1 = torch.empty((m_dim, n_dim), device=x1_2d.device, dtype=x1_2d.dtype)
            bm, bn, bk = 64, 128, 64
            grid = (triton.cdiv(m_dim, bm) * triton.cdiv(n_dim, bn), 2)
            _lowrank_dual_up_fwd_kernel[grid](
                x0_2d,
                x1_2d,
                w0,
                w1,
                bias1 if bias1 is not None else y0,
                y0,
                y1,
                m_dim,
                n_dim,
                r_dim,
                int(x0_2d.stride(0)),
                int(x1_2d.stride(0)),
                int(w0.stride(0)),
                int(w1.stride(0)),
                int(y0.stride(0)),
                int(y1.stride(0)),
                BM=bm,
                BN=bn,
                BK=bk,
                GROUP_SIZE_M=8,
                NUM_BATCHES=2,
                BIAS_BATCH=1 if bias1 is not None else -1,
                EVEN_M=(m_dim % bm == 0),
                EVEN_N=(n_dim % bn == 0),
                EVEN_R=(r_dim % bk == 0),
                num_warps=8,
                num_stages=2,
            )
            _WAVE23_LOWRANK_STATS["dual_up_fwd_hits"] += 1
            return y0, y1
    y0 = torch.mm(x0_2d, w0.t())
    y1 = F.linear(x1_2d, w1, bias1) if bias1 is not None else torch.mm(x1_2d, w1.t())
    return y0, y1


def lowrank_dgrad_single(
    dy_2d: torch.Tensor,
    w: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Single low-rank BF16 dgrad ``dy_2d @ w`` directly into arbitrary row-strided ``out``."""
    gemm_mode, require_gemm, _ = parse_lowrank_gemm_env()
    m_dim, n_dim = int(dy_2d.shape[0]), int(dy_2d.shape[1])
    r_dim = int(w.shape[1])
    if out is None:
        out = torch.empty((m_dim, r_dim), device=dy_2d.device, dtype=dy_2d.dtype)
    if gemm_mode != "0":
        ok, _ = _check_lowrank_gemm_capable(
            (dy_2d, w, out),
            m_dim=m_dim,
            n_dim=n_dim,
            r_dim=r_dim,
            require_gemm=require_gemm,
            op_name="dgrad_single",
        )
        if ok:
            bm, bn, bk = 64, 128, 64
            grid = (triton.cdiv(m_dim, bm), triton.cdiv(r_dim, bn), 1)
            _lowrank_dual_dgrad_bwd_kernel[grid](
                dy_2d,
                dy_2d,
                w,
                w,
                out,
                out,
                m_dim,
                n_dim,
                r_dim,
                int(dy_2d.stride(0)),
                int(dy_2d.stride(0)),
                int(w.stride(0)),
                int(w.stride(0)),
                int(out.stride(0)),
                int(out.stride(0)),
                BM=bm,
                BN=bn,
                BK=bk,
                NUM_BATCHES=1,
                EVEN_M=(m_dim % bm == 0),
                EVEN_N=(n_dim % bk == 0),
                EVEN_R=(r_dim % bn == 0),
                num_warps=8,
                num_stages=2,
            )
            _WAVE23_LOWRANK_STATS["single_dgrad_bwd_hits"] += 1
            return out
    torch.mm(dy_2d, w, out=out)
    return out


def lowrank_dgrad_dual(
    dy0_2d: torch.Tensor,
    w0: torch.Tensor,
    dy1_2d: torch.Tensor,
    w1: torch.Tensor,
    *,
    out0: torch.Tensor | None = None,
    out1: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dual low-rank BF16 dgrad ``(dy0 @ w0, dy1 @ w1)`` into strided slots in 1 Triton launch."""
    gemm_mode, require_gemm, _ = parse_lowrank_gemm_env()
    m0, n0 = int(dy0_2d.shape[0]), int(dy0_2d.shape[1])
    r0 = int(w0.shape[1])
    m1, n1 = int(dy1_2d.shape[0]), int(dy1_2d.shape[1])
    r1 = int(w1.shape[1])
    if out0 is None:
        out0 = torch.empty((m0, r0), device=dy0_2d.device, dtype=dy0_2d.dtype)
    if out1 is None:
        out1 = torch.empty((m1, r1), device=dy1_2d.device, dtype=dy1_2d.dtype)
    if gemm_mode != "0":
        if (m0, n0, r0) != (m1, n1, r1):
            return (
                lowrank_dgrad_single(dy0_2d, w0, out=out0),
                lowrank_dgrad_single(dy1_2d, w1, out=out1),
            )
        ok, _ = _check_lowrank_gemm_capable(
            (dy0_2d, dy1_2d, w0, w1, out0, out1),
            m_dim=m0,
            n_dim=n0,
            r_dim=r0,
            require_gemm=require_gemm,
            op_name="dgrad_dual",
        )
        if ok:
            bm, bn, bk, warps = 64, 128, 64, 8
            grid = (triton.cdiv(m0, bm), triton.cdiv(r0, bn), 2)
            _lowrank_dual_dgrad_bwd_kernel[grid](
                dy0_2d,
                dy1_2d,
                w0,
                w1,
                out0,
                out1,
                m0,
                n0,
                r0,
                int(dy0_2d.stride(0)),
                int(dy1_2d.stride(0)),
                int(w0.stride(0)),
                int(w1.stride(0)),
                int(out0.stride(0)),
                int(out1.stride(0)),
                BM=bm,
                BN=bn,
                BK=bk,
                NUM_BATCHES=2,
                EVEN_M=(m0 % bm == 0),
                EVEN_N=(n0 % bk == 0),
                EVEN_R=(r0 % bn == 0),
                num_warps=warps,
                num_stages=2,
            )
            _WAVE23_LOWRANK_STATS["dual_dgrad_bwd_hits"] += 1
            return out0, out1
    torch.mm(dy0_2d, w0, out=out0)
    torch.mm(dy1_2d, w1, out=out1)
    return out0, out1


def lowrank_wgrad_single(
    dy_2d: torch.Tensor,
    x_2d: torch.Tensor,
    param: Any,
    *,
    out_dtype: torch.dtype,
    need_bias: bool = False,
    bias_param: Any = None,
    bias_out_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Single Split-K Triton wgrad (+ optional fused bias grad) accumulating in-place when safe."""
    from speed.fp8.compressed_mlp import (
        bf16_bias_wgrad_inplace_or_return,
        bf16_mm_wgrad_inplace_or_return,
        can_accum_wgrad_inplace,
        record_wave19_hit,
    )

    gemm_mode, require_gemm, wgrad_mode = parse_lowrank_gemm_env()
    m_dim, n_dim = int(dy_2d.shape[0]), int(dy_2d.shape[1])
    r_dim = int(x_2d.shape[1])
    if gemm_mode != "0" and wgrad_mode != "0":
        ok, _ = _check_lowrank_gemm_capable(
            (dy_2d, x_2d),
            m_dim=m_dim,
            n_dim=n_dim,
            r_dim=r_dim,
            require_gemm=require_gemm,
            op_name="wgrad_single",
        )
        if ok:
            bm_n, bn_r, bk = 64, 128, 64
            split_k = _choose_wgrad_split_k(m_dim, n_dim, 1, bm_n=bm_n, bk=bk)
            partials = torch.empty((1, split_k, n_dim, r_dim), device=dy_2d.device, dtype=torch.float32)
            bias_partials = (
                torch.empty((split_k, n_dim), device=dy_2d.device, dtype=torch.float32)
                if need_bias
                else partials
            )
            grid_sk = (triton.cdiv(n_dim, bm_n) * triton.cdiv(r_dim, bn_r), split_k, 1)
            _lowrank_dual_wgrad_splitk_kernel[grid_sk](
                dy_2d,
                dy_2d,
                x_2d,
                x_2d,
                partials,
                bias_partials,
                m_dim,
                n_dim,
                r_dim,
                int(dy_2d.stride(0)),
                int(dy_2d.stride(0)),
                int(x_2d.stride(0)),
                int(x_2d.stride(0)),
                BM_N=bm_n,
                BN_R=bn_r,
                BK=bk,
                SPLIT_K=split_k,
                NUM_BATCHES=1,
                BIAS_BATCH=0 if need_bias else -1,
                EVEN_SPLIT=(m_dim % (split_k * bk) == 0),
                EVEN_N=(n_dim % bm_n == 0),
                EVEN_R=(r_dim % bn_r == 0),
                num_warps=8,
                num_stages=2,
            )

            out0, accum0, inplace0 = _prepare_wgrad_target(
                param, (n_dim, r_dim), dy_2d.device, out_dtype, can_accum_wgrad_inplace
            )
            if need_bias:
                b_fb_dt = bias_out_dtype if bias_out_dtype is not None else dy_2d.dtype
                out_b, accum_b, inplace_b = _prepare_wgrad_target(
                    bias_param, (n_dim,), dy_2d.device, b_fb_dt, can_accum_wgrad_inplace
                )
            else:
                out_b, accum_b, inplace_b = out0, False, False

            block_e = 1024
            nr = n_dim * r_dim
            n_w_blocks = triton.cdiv(nr, block_e)
            n_b_blocks = triton.cdiv(n_dim, block_e) if need_bias else 0
            _lowrank_wgrad_reduce_kernel[(n_w_blocks + n_b_blocks,)](
                partials,
                bias_partials,
                out0,
                out0,
                out_b,
                nr,
                n_dim,
                n_w_blocks,
                SPLIT_K=split_k,
                NUM_BATCHES=1,
                HAS_BIAS=need_bias,
                ACCUM0=accum0,
                ACCUM1=False,
                ACCUM_BIAS=accum_b,
                BLOCK_E=block_e,
                num_warps=4,
            )
            del partials
            if need_bias:
                del bias_partials

            if inplace0:
                if param.grad is None:
                    param.grad = out0
                record_wave19_hit("bf16_mm_wgrad_inplace_hits")
                ret_w = None
            else:
                ret_w = out0

            if need_bias:
                if inplace_b:
                    if bias_param.grad is None:
                        bias_param.grad = out_b
                    record_wave19_hit("bf16_bias_wgrad_inplace_hits")
                    ret_b = None
                else:
                    ret_b = out_b
                _WAVE23_LOWRANK_STATS["fused_bias_wgrad_hits"] += 1
            else:
                ret_b = None

            _WAVE23_LOWRANK_STATS["single_wgrad_bwd_hits"] += 1
            return ret_w, ret_b

    ret_w = bf16_mm_wgrad_inplace_or_return(dy_2d.t(), x_2d, param, out_dtype=out_dtype)
    ret_b = (
        bf16_bias_wgrad_inplace_or_return(dy_2d, bias_param, out_dtype=bias_out_dtype)
        if need_bias
        else None
    )
    return ret_w, ret_b


def lowrank_wgrad_dual(
    dy0_2d: torch.Tensor,
    x0_2d: torch.Tensor,
    param0: Any,
    dy1_2d: torch.Tensor,
    x1_2d: torch.Tensor,
    param1: Any,
    *,
    out_dtype0: torch.dtype,
    out_dtype1: torch.dtype,
    need_bias1: bool = False,
    bias1_param: Any = None,
    bias1_out_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Dual Split-K Triton wgrad (+ optional fused bias1 grad) accumulating in-place when safe."""
    from speed.fp8.compressed_mlp import (
        bf16_bias_wgrad_inplace_or_return,
        bf16_mm_wgrad_inplace_or_return,
        can_accum_wgrad_inplace,
        record_wave19_hit,
    )

    gemm_mode, require_gemm, wgrad_mode = parse_lowrank_gemm_env()
    m0, n0 = int(dy0_2d.shape[0]), int(dy0_2d.shape[1])
    r0 = int(x0_2d.shape[1])
    m1, n1 = int(dy1_2d.shape[0]), int(dy1_2d.shape[1])
    r1 = int(x1_2d.shape[1])
    if gemm_mode != "0" and wgrad_mode != "0":
        if (m0, n0, r0) != (m1, n1, r1):
            dw0, _ = lowrank_wgrad_single(dy0_2d, x0_2d, param0, out_dtype=out_dtype0)
            dw1, db1 = lowrank_wgrad_single(
                dy1_2d,
                x1_2d,
                param1,
                out_dtype=out_dtype1,
                need_bias=need_bias1,
                bias_param=bias1_param,
                bias_out_dtype=bias1_out_dtype,
            )
            return dw0, dw1, db1
        ok, _ = _check_lowrank_gemm_capable(
            (dy0_2d, dy1_2d, x0_2d, x1_2d),
            m_dim=m0,
            n_dim=n0,
            r_dim=r0,
            require_gemm=require_gemm,
            op_name="wgrad_dual",
        )
        if ok:
            bm_n, bn_r, bk = 64, 128, 64
            split_k = _choose_wgrad_split_k(m0, n0, 2, bm_n=bm_n, bk=bk)
            partials = torch.empty((2, split_k, n0, r0), device=dy0_2d.device, dtype=torch.float32)
            bias_partials = (
                torch.empty((split_k, n0), device=dy1_2d.device, dtype=torch.float32)
                if need_bias1
                else partials
            )
            grid_sk = (triton.cdiv(n0, bm_n) * triton.cdiv(r0, bn_r), split_k, 2)
            _lowrank_dual_wgrad_splitk_kernel[grid_sk](
                dy0_2d,
                dy1_2d,
                x0_2d,
                x1_2d,
                partials,
                bias_partials,
                m0,
                n0,
                r0,
                int(dy0_2d.stride(0)),
                int(dy1_2d.stride(0)),
                int(x0_2d.stride(0)),
                int(x1_2d.stride(0)),
                BM_N=bm_n,
                BN_R=bn_r,
                BK=bk,
                SPLIT_K=split_k,
                NUM_BATCHES=2,
                BIAS_BATCH=1 if need_bias1 else -1,
                EVEN_SPLIT=(m0 % (split_k * bk) == 0),
                EVEN_N=(n0 % bm_n == 0),
                EVEN_R=(r0 % bn_r == 0),
                num_warps=8,
                num_stages=2,
            )

            out0, accum0, inplace0 = _prepare_wgrad_target(
                param0, (n0, r0), dy0_2d.device, out_dtype0, can_accum_wgrad_inplace
            )
            out1, accum1, inplace1 = _prepare_wgrad_target(
                param1, (n0, r0), dy1_2d.device, out_dtype1, can_accum_wgrad_inplace
            )
            if need_bias1:
                b_fb_dt = bias1_out_dtype if bias1_out_dtype is not None else dy1_2d.dtype
                out_b, accum_b, inplace_b = _prepare_wgrad_target(
                    bias1_param, (n0,), dy1_2d.device, b_fb_dt, can_accum_wgrad_inplace
                )
            else:
                out_b, accum_b, inplace_b = out0, False, False

            block_e = 1024
            nr = n0 * r0
            n_w_blocks = triton.cdiv(nr, block_e)
            n_b_blocks = triton.cdiv(n0, block_e) if need_bias1 else 0
            _lowrank_wgrad_reduce_kernel[(2 * n_w_blocks + n_b_blocks,)](
                partials,
                bias_partials,
                out0,
                out1,
                out_b,
                nr,
                n0,
                n_w_blocks,
                SPLIT_K=split_k,
                NUM_BATCHES=2,
                HAS_BIAS=need_bias1,
                ACCUM0=accum0,
                ACCUM1=accum1,
                ACCUM_BIAS=accum_b,
                BLOCK_E=block_e,
                num_warps=4,
            )
            del partials
            if need_bias1:
                del bias_partials

            if inplace0:
                if param0.grad is None:
                    param0.grad = out0
                record_wave19_hit("bf16_mm_wgrad_inplace_hits")
                ret_w0 = None
            else:
                ret_w0 = out0

            if inplace1:
                if param1.grad is None:
                    param1.grad = out1
                record_wave19_hit("bf16_mm_wgrad_inplace_hits")
                ret_w1 = None
            else:
                ret_w1 = out1

            if need_bias1:
                if inplace_b:
                    if bias1_param.grad is None:
                        bias1_param.grad = out_b
                    record_wave19_hit("bf16_bias_wgrad_inplace_hits")
                    ret_b1 = None
                else:
                    ret_b1 = out_b
                _WAVE23_LOWRANK_STATS["fused_bias_wgrad_hits"] += 1
            else:
                ret_b1 = None

            _WAVE23_LOWRANK_STATS["dual_wgrad_bwd_hits"] += 1
            return ret_w0, ret_w1, ret_b1

    ret_w0 = bf16_mm_wgrad_inplace_or_return(dy0_2d.t(), x0_2d, param0, out_dtype=out_dtype0)
    ret_w1 = bf16_mm_wgrad_inplace_or_return(dy1_2d.t(), x1_2d, param1, out_dtype=out_dtype1)
    ret_b1 = (
        bf16_bias_wgrad_inplace_or_return(dy1_2d, bias1_param, out_dtype=bias1_out_dtype)
        if need_bias1
        else None
    )
    return ret_w0, ret_w1, ret_b1


class _FusedSplitLinearFunc(torch.autograd.Function):
    """Linear projection (no bias) fused with output split along the last dim.

    Forward runs a single concatenated GEMM (identical to ``F.linear(x, W).split(...)``),
    while backward computes ``dx`` via ``mm`` + in-place ``addmm_`` and writes each
    ``dW`` block directly into ``dW[start:end]`` via ``torch.mm(..., out=...)``.
    This eliminates ``SplitWithSizesBackward0``'s ``CatArrayBatchedCopy`` (~25 ms / 8L,
    ~204 MiB peak temp buffer per GDN-2 layer) without changing forward semantics or
    ``state_dict`` layout.
    """

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        split_sizes: tuple[int, ...],
    ):
        ctx.set_materialize_grads(False)
        orig_shape = x.shape
        in_features = orig_shape[-1]
        out_features = weight.shape[0]

        run_dtype = x.dtype
        if x.is_cuda and torch.is_autocast_enabled("cuda"):
            run_dtype = torch.get_autocast_dtype("cuda")
        x_2d = x.reshape(-1, in_features)
        if x_2d.dtype != run_dtype:
            x_2d = x_2d.to(run_dtype)
        w_run = weight if weight.dtype == run_dtype else weight.to(run_dtype)

        proj = torch.mm(x_2d, w_run.t()).view(*orig_shape[:-1], out_features)
        ctx.save_for_backward(x_2d, w_run)
        ctx.orig_shape = orig_shape
        ctx.x_dtype = x.dtype
        ctx.w_dtype = weight.dtype
        ctx.split_sizes = split_sizes
        _GDN2_FRONTEND_STATS["split_linear_hits"] += 1
        return proj.split(split_sizes, dim=-1)

    @staticmethod
    def backward(ctx, *grad_outputs):
        x_2d, w_run = ctx.saved_tensors
        split_sizes = ctx.split_sizes
        need_dx = ctx.needs_input_grad[0]
        need_dw = ctx.needs_input_grad[1]
        if not (need_dx or need_dw):
            return None, None, None

        run_dtype = w_run.dtype
        dx_2d = None
        dW = torch.empty_like(w_run) if need_dw else None

        offset = 0
        for size, dy in zip(split_sizes, grad_outputs):
            end = offset + size
            if dy is None:
                if dW is not None:
                    dW[offset:end].zero_()
                offset = end
                continue

            dy_2d = dy.reshape(-1, size)
            if dy_2d.dtype != run_dtype:
                dy_2d = dy_2d.to(run_dtype)

            if need_dx:
                w_slice = w_run[offset:end]
                if dx_2d is None:
                    dx_2d = torch.mm(dy_2d, w_slice)
                else:
                    dx_2d.addmm_(dy_2d, w_slice, beta=1.0, alpha=1.0)

            if dW is not None:
                torch.mm(dy_2d.t(), x_2d, out=dW[offset:end])

            offset = end

        if need_dx:
            if dx_2d is None:
                dx = torch.zeros(ctx.orig_shape, device=x_2d.device, dtype=ctx.x_dtype)
            else:
                dx = dx_2d.view(ctx.orig_shape)
                if dx.dtype != ctx.x_dtype:
                    dx = dx.to(ctx.x_dtype)
        else:
            dx = None

        if dW is not None and dW.dtype != ctx.w_dtype:
            dW = dW.to(ctx.w_dtype)
        return dx, dW, None


def _in_checkpoint_replay_scope() -> bool:
    try:
        from fla.ops.kda import replay_cache

        active = getattr(replay_cache, "_ACTIVE_REPLAY", None)
        return active is not None and active.get() is not None
    except Exception:
        return False


def _in_checkpoint_recompute_replay() -> bool:
    """Return True strictly during backward recompute replay (NOT original checkpoint forward)."""
    try:
        from fla.ops.kda import replay_cache

        active = getattr(replay_cache, "_ACTIVE_REPLAY", None)
        scope = None if active is None else active.get()
        return bool(scope is not None and getattr(scope, "replay", False))
    except Exception:
        return False


def _is_2d_mm_compatible(t: torch.Tensor) -> bool:
    """Return True iff ``t`` can be reshaped to 2D ``(B*T, C)`` without copying."""
    if t.stride(-1) != 1:
        return False
    if t.ndim == 2:
        return True
    if t.ndim == 3:
        return t.size(0) <= 1 or t.stride(0) == t.size(1) * t.stride(1)
    return False


class _FusedGDN2LowRankUpFunc(torch.autograd.Function):
    """Fused low-rank up-projections (f_up, b_up, w_up, g_up) with zero-copy packed dgrad & in-place wgrad."""

    @staticmethod
    def forward(
        ctx,
        f0: torch.Tensor,
        b0: torch.Tensor,
        w0: torch.Tensor,
        g0: torch.Tensor,
        fw: torch.Tensor,
        bw: torch.Tensor,
        ww: torch.Tensor,
        gw: torch.Tensor,
        gb: torch.Tensor | None,
        shape_meta: tuple[int, int, int, int, int, int],
        param_refs: tuple[Any, Any, Any, Any, Any],
    ):
        from speed.fp8.compressed_mlp import record_wave19_hit

        ctx.set_materialize_grads(False)
        B, T, H, K, HV, V = shape_meta
        run_dtype = f0.dtype
        if f0.is_cuda and torch.is_autocast_enabled("cuda"):
            run_dtype = torch.get_autocast_dtype("cuda")

        f0_2d = (f0 if f0.dtype == run_dtype else f0.to(run_dtype)).reshape(-1, f0.shape[-1])
        b0_2d = (b0 if b0.dtype == run_dtype else b0.to(run_dtype)).reshape(-1, b0.shape[-1])
        w0_2d = (w0 if w0.dtype == run_dtype else w0.to(run_dtype)).reshape(-1, w0.shape[-1])
        g0_2d = (g0 if g0.dtype == run_dtype else g0.to(run_dtype)).reshape(-1, g0.shape[-1])

        fw_c = fw if fw.dtype == run_dtype else fw.to(run_dtype)
        bw_c = bw if bw.dtype == run_dtype else bw.to(run_dtype)
        ww_c = ww if ww.dtype == run_dtype else ww.to(run_dtype)
        gw_c = gw if gw.dtype == run_dtype else gw.to(run_dtype)
        gb_c = None if gb is None else (gb if gb.dtype == run_dtype else gb.to(run_dtype))

        raw_g_2d, b_flat_2d = lowrank_up_dual(f0_2d, fw_c, b0_2d, bw_c)
        raw_g = raw_g_2d.view(B, T, H, K)
        b_flat = b_flat_2d.view(B, T, H * K)
        w_flat_2d, gate_2d = lowrank_up_dual(w0_2d, ww_c, g0_2d, gw_c, bias1=gb_c)
        w_flat = w_flat_2d.view(B, T, HV * V)
        gate_4d = gate_2d.view(B, T, HV, V)
        if gb_c is not None:
            _GDN2_FRONTEND_STATS["g_up_2d_addmm_hits"] += 1

        record_wave19_hit("lowrank_up_fused_hits")

        ctx.save_for_backward(f0_2d, b0_2d, w0_2d, g0_2d, fw_c, bw_c, ww_c, gw_c)
        ctx.shape_meta = shape_meta
        ctx.param_refs = param_refs
        ctx.dtypes = (
            f0.dtype, b0.dtype, w0.dtype, g0.dtype,
            fw.dtype, bw.dtype, ww.dtype, gw.dtype,
            gb.dtype if gb is not None else None,
        )
        ctx.has_gb = gb is not None
        return raw_g, b_flat, w_flat, gate_4d

    @staticmethod
    def backward(ctx, d_raw_g, d_b_flat, d_w_flat, d_gate):
        from speed.fp8.compressed_mlp import bf16_bias_wgrad_inplace_or_return

        f0_2d, b0_2d, w0_2d, g0_2d, fw_c, bw_c, ww_c, gw_c = ctx.saved_tensors
        B, T, H, K, HV, V = ctx.shape_meta
        f_p, b_p, w_p, g_p, gb_p = ctx.param_refs
        f0_dt, b0_dt, w0_dt, g0_dt, fw_dt, bw_dt, ww_dt, gw_dt, gb_dt = ctx.dtypes
        run_dtype = fw_c.dtype
        M = B * T
        df_c = int(f0_2d.shape[-1])
        db_c = int(b0_2d.shape[-1])
        dw_c = int(w0_2d.shape[-1])
        dg_c = int(g0_2d.shape[-1])

        use_packed = bool(
            ctx.needs_input_grad[0]
            and ctx.needs_input_grad[1]
            and ctx.needs_input_grad[2]
            and ctx.needs_input_grad[3]
            and f0_dt == run_dtype
            and b0_dt == run_dtype
            and w0_dt == run_dtype
            and g0_dt == run_dtype
        )
        dfgbw_buf = (
            torch.empty((M, df_c + db_c + dw_c + dg_c), device=f0_2d.device, dtype=run_dtype)
            if use_packed
            else None
        )

        def _prep_dy_2d(t: torch.Tensor | None, width: int) -> torch.Tensor | None:
            if t is None:
                return None
            t_c = t if t.dtype == run_dtype else t.to(run_dtype)
            t_2d = t_c.reshape(-1, width)
            if t_2d.stride(-1) != 1:
                t_2d = t_2d.contiguous()
            return t_2d

        dg_2d = _prep_dy_2d(d_raw_g, H * K)
        db_2d = _prep_dy_2d(d_b_flat, H * K)
        dw_2d = _prep_dy_2d(d_w_flat, HV * V)
        dgate_2d = _prep_dy_2d(d_gate, HV * V)

        # Pair 1: (f_up, b_up) [N = H * K]
        df0 = db0 = dfw = dbw = None
        need_df0 = dg_2d is not None and ctx.needs_input_grad[0]
        need_db0 = db_2d is not None and ctx.needs_input_grad[1]
        if need_df0 and need_db0:
            if dfgbw_buf is not None:
                f_slot = dfgbw_buf[:, 0:df_c]
                b_slot = dfgbw_buf[:, df_c : df_c + db_c]
                lowrank_dgrad_dual(dg_2d, fw_c, db_2d, bw_c, out0=f_slot, out1=b_slot)
                df0 = f_slot.view(B, T, df_c)
                db0 = b_slot.view(B, T, db_c)
            else:
                df0_2d, db0_2d = lowrank_dgrad_dual(dg_2d, fw_c, db_2d, bw_c)
                df0 = df0_2d.view(B, T, df_c)
                db0 = db0_2d.view(B, T, db_c)
                if df0.dtype != f0_dt:
                    df0 = df0.to(f0_dt)
                if db0.dtype != b0_dt:
                    db0 = db0.to(b0_dt)
        else:
            if need_df0:
                if dfgbw_buf is not None:
                    f_slot = dfgbw_buf[:, 0:df_c]
                    lowrank_dgrad_single(dg_2d, fw_c, out=f_slot)
                    df0 = f_slot.view(B, T, df_c)
                else:
                    df0 = lowrank_dgrad_single(dg_2d, fw_c).view(B, T, df_c)
                    if df0.dtype != f0_dt:
                        df0 = df0.to(f0_dt)
            elif dfgbw_buf is not None and d_raw_g is None:
                f_slot = dfgbw_buf[:, 0:df_c]
                f_slot.zero_()
                df0 = f_slot.view(B, T, df_c)
            if need_db0:
                if dfgbw_buf is not None:
                    b_slot = dfgbw_buf[:, df_c : df_c + db_c]
                    lowrank_dgrad_single(db_2d, bw_c, out=b_slot)
                    db0 = b_slot.view(B, T, db_c)
                else:
                    db0 = lowrank_dgrad_single(db_2d, bw_c).view(B, T, db_c)
                    if db0.dtype != b0_dt:
                        db0 = db0.to(b0_dt)
            elif dfgbw_buf is not None and d_b_flat is None:
                b_slot = dfgbw_buf[:, df_c : df_c + db_c]
                b_slot.zero_()
                db0 = b_slot.view(B, T, db_c)

        need_dfw = dg_2d is not None and ctx.needs_input_grad[4]
        need_dbw = db_2d is not None and ctx.needs_input_grad[5]
        if need_dfw and need_dbw:
            dfw, dbw, _ = lowrank_wgrad_dual(
                dg_2d, f0_2d, f_p,
                db_2d, b0_2d, b_p,
                out_dtype0=fw_dt,
                out_dtype1=bw_dt,
            )
        elif need_dfw:
            dfw, _ = lowrank_wgrad_single(dg_2d, f0_2d, f_p, out_dtype=fw_dt)
        elif need_dbw:
            dbw, _ = lowrank_wgrad_single(db_2d, b0_2d, b_p, out_dtype=bw_dt)

        # Pair 2: (w_up, g_up) [N = HV * V]
        dw0 = dg0 = dww = dgw = dgb = None
        need_dw0 = dw_2d is not None and ctx.needs_input_grad[2]
        need_dg0 = dgate_2d is not None and ctx.needs_input_grad[3]
        if need_dw0 and need_dg0:
            if dfgbw_buf is not None:
                w_slot = dfgbw_buf[:, df_c + db_c : df_c + db_c + dw_c]
                g_slot = dfgbw_buf[:, df_c + db_c + dw_c : df_c + db_c + dw_c + dg_c]
                lowrank_dgrad_dual(dw_2d, ww_c, dgate_2d, gw_c, out0=w_slot, out1=g_slot)
                dw0 = w_slot.view(B, T, dw_c)
                dg0 = g_slot.view(B, T, dg_c)
            else:
                dw0_2d, dg0_2d = lowrank_dgrad_dual(dw_2d, ww_c, dgate_2d, gw_c)
                dw0 = dw0_2d.view(B, T, dw_c)
                dg0 = dg0_2d.view(B, T, dg_c)
                if dw0.dtype != w0_dt:
                    dw0 = dw0.to(w0_dt)
                if dg0.dtype != g0_dt:
                    dg0 = dg0.to(g0_dt)
        else:
            if need_dw0:
                if dfgbw_buf is not None:
                    w_slot = dfgbw_buf[:, df_c + db_c : df_c + db_c + dw_c]
                    lowrank_dgrad_single(dw_2d, ww_c, out=w_slot)
                    dw0 = w_slot.view(B, T, dw_c)
                else:
                    dw0 = lowrank_dgrad_single(dw_2d, ww_c).view(B, T, dw_c)
                    if dw0.dtype != w0_dt:
                        dw0 = dw0.to(w0_dt)
            elif dfgbw_buf is not None and d_w_flat is None:
                w_slot = dfgbw_buf[:, df_c + db_c : df_c + db_c + dw_c]
                w_slot.zero_()
                dw0 = w_slot.view(B, T, dw_c)
            if need_dg0:
                if dfgbw_buf is not None:
                    g_slot = dfgbw_buf[:, df_c + db_c + dw_c : df_c + db_c + dw_c + dg_c]
                    lowrank_dgrad_single(dgate_2d, gw_c, out=g_slot)
                    dg0 = g_slot.view(B, T, dg_c)
                else:
                    dg0 = lowrank_dgrad_single(dgate_2d, gw_c).view(B, T, dg_c)
                    if dg0.dtype != g0_dt:
                        dg0 = dg0.to(g0_dt)
            elif dfgbw_buf is not None and d_gate is None:
                g_slot = dfgbw_buf[:, df_c + db_c + dw_c : df_c + db_c + dw_c + dg_c]
                g_slot.zero_()
                dg0 = g_slot.view(B, T, dg_c)

        need_dww = dw_2d is not None and ctx.needs_input_grad[6]
        need_dgw = dgate_2d is not None and ctx.needs_input_grad[7]
        need_dgb = dgate_2d is not None and ctx.has_gb and ctx.needs_input_grad[8]
        if need_dww and need_dgw:
            dww, dgw, dgb = lowrank_wgrad_dual(
                dw_2d, w0_2d, w_p,
                dgate_2d, g0_2d, g_p,
                out_dtype0=ww_dt,
                out_dtype1=gw_dt,
                need_bias1=need_dgb,
                bias1_param=gb_p,
                bias1_out_dtype=gb_dt,
            )
        elif need_dww:
            dww, _ = lowrank_wgrad_single(dw_2d, w0_2d, w_p, out_dtype=ww_dt)
            if need_dgb:
                dgb = bf16_bias_wgrad_inplace_or_return(dgate_2d, gb_p, out_dtype=gb_dt)
        elif need_dgw:
            dgw, dgb = lowrank_wgrad_single(
                dgate_2d,
                g0_2d,
                g_p,
                out_dtype=gw_dt,
                need_bias=need_dgb,
                bias_param=gb_p,
                bias_out_dtype=gb_dt,
            )
        elif need_dgb:
            dgb = bf16_bias_wgrad_inplace_or_return(dgate_2d, gb_p, out_dtype=gb_dt)

        return df0, db0, dw0, dg0, dfw, dbw, dww, dgw, dgb, None, None


def fused_gdn2_project(
    self: GDN2Attention,
    x: torch.Tensor,
    conv_cache=None,
    output_final_state: bool = False,
    *,
    return_lowrank_gates: bool = False,
    packed_conv_cache: bool = False,
):
    """Optimized fused GDN-2 frontend bound onto a native GDN2Attention instance."""
    B, T, _ = x.shape
    kd, vd, hv = self.key_dim, self.value_dim, self.head_v_dim
    br = int(getattr(self, "bw_rank", 0) or 0)
    if return_lowrank_gates and br <= 0:
        raise RuntimeError("return_lowrank_gates=True requires bw_rank > 0")
    split_decay = bool(getattr(self, "_split_decay_from_in_proj", False))
    split_bw = bool(getattr(self, "_split_bw_from_in_proj", False))
    split_te_outputs = bool(getattr(self, "_split_te_outputs", False))
    needs_norm_out = split_decay or split_bw or split_te_outputs

    if split_te_outputs:
        _GDN2_FRONTEND_STATS["te_split_in_proj_hits"] += 1
        fgbw_down_mod = getattr(self, "fgbw_down", None)
        fg_down_mod = getattr(self, "fg_down", None)
        f_down_mod = getattr(self, "f_down", None)
        b_down_mod = getattr(self, "b_down", None)
        w_down_mod = getattr(self, "w_down", None)
        g_down_mod = getattr(self, "g_down", None)
        fuses_in_norm = bool(getattr(self, "fuses_in_norm", False))
        use_fused_te = False
        if os.environ.get("GDN2_FP8_FUSED_SPLIT_FRONTEND", "1") == "1" and x.is_cuda:
            from speed.fp8.modules import (
                can_use_fused_gdn2_te_frontend,
                te_fused_gdn2_frontend_apply,
            )
            from speed.fp8.runtime import is_fp8_runtime_enabled

            if br > 0:
                eligible, reason = can_use_fused_gdn2_te_frontend(
                    self.in_proj,
                    None,
                    None,
                    fgbw_down=fgbw_down_mod,
                    bw_rank=br,
                )
            else:
                eligible, reason = can_use_fused_gdn2_te_frontend(
                    self.in_proj,
                    self.b_proj,
                    self.w_proj,
                    fg_down=fg_down_mod,
                    f_down=f_down_mod,
                    g_down=g_down_mod,
                )
            if eligible:
                use_fused_te = True
            else:
                _GDN2_FRONTEND_STATS["te_fused_frontend_fallback_hits"] += 1
                _GDN2_FRONTEND_STATS["last_fallback_reason"] = reason
                if (
                    os.environ.get("GDN2_REQUIRE_FP8_FUSED_FRONTEND", "0") == "1"
                    and is_fp8_runtime_enabled()
                ):
                    raise RuntimeError(
                        f"GDN2_REQUIRE_FP8_FUSED_FRONTEND=1 failed: {reason}"
                    )

        dqkv_fp8_box: dict[str, Any] | None = None
        if br > 0:
            if use_fused_te:
                assert fgbw_down_mod is not None
                _GDN2_FRONTEND_STATS["te_fused_frontend_hits"] += 1
                _GDN2_FRONTEND_STATS["fg_down_split_hits"] += 1
                _GDN2_FRONTEND_STATS["split_linear_hits"] += 1
                if self.use_short_conv:
                    dqkv_fp8_box = {}
                qkv_raw, b0, w0, f0, g0 = te_fused_gdn2_frontend_apply(
                    x,
                    self.in_proj,
                    None,
                    None,
                    fgbw_down_weight=fgbw_down_mod.weight,
                    hv=hv,
                    bw_rank=br,
                    fuses_in_norm=fuses_in_norm,
                    on_bwd_cb=_inc_te_fused_frontend_bwd,
                    dqkv_fp8_box_out=dqkv_fp8_box,
                )
            else:
                if fuses_in_norm:
                    qkv_raw, x_norm = self.in_proj(x)
                else:
                    qkv_raw = self.in_proj(x)
                    x_norm = x
                if fgbw_down_mod is not None:
                    _GDN2_FRONTEND_STATS["fg_down_split_hits"] += 1
                    f0, b0, w0, g0 = _FusedSplitLinearFunc.apply(
                        x_norm, fgbw_down_mod.weight, (hv, br, br, hv)
                    )
                else:
                    f0 = f_down_mod(x_norm)
                    b0 = b_down_mod(x_norm)
                    w0 = w_down_mod(x_norm)
                    g0 = g_down_mod(x_norm)
            if torch.is_grad_enabled() and not _in_checkpoint_replay_scope():
                if not _is_2d_mm_compatible(f0):
                    f0 = f0.contiguous()
                if not _is_2d_mm_compatible(b0):
                    b0 = b0.contiguous()
                if not _is_2d_mm_compatible(w0):
                    w0 = w0.contiguous()
                if not _is_2d_mm_compatible(g0):
                    g0 = g0.contiguous()
            _lr_up_fused = False
            if not return_lowrank_gates:
                _lr_up_env = os.environ.get("GDN2_FUSED_LOWRANK_UP", "1").strip()
                if _lr_up_env not in ("0", "1"):
                    raise ValueError(
                        f"Invalid GDN2_FUSED_LOWRANK_UP={_lr_up_env!r}; expected '0' or '1'"
                    )
                if (
                    _lr_up_env == "1"
                    and x.is_cuda
                    and type(self.f_up) is nn.Linear
                    and type(self.b_up) is nn.Linear
                    and type(self.w_up) is nn.Linear
                    and type(self.g_up) is nn.Linear
                    and self.f_up.bias is None
                    and self.b_up.bias is None
                    and self.w_up.bias is None
                ):
                    raw_g, b_flat, w_flat, g0 = _FusedGDN2LowRankUpFunc.apply(
                        f0,
                        b0,
                        w0,
                        g0,
                        self.f_up.weight,
                        self.b_up.weight,
                        self.w_up.weight,
                        self.g_up.weight,
                        self.g_up.bias,
                        (B, T, self.num_heads, self.head_k_dim, self.num_v_heads, self.head_v_dim),
                        (
                            self.f_up.weight,
                            self.b_up.weight,
                            self.w_up.weight,
                            self.g_up.weight,
                            self.g_up.bias,
                        ),
                    )
                    _lr_up_fused = True
                else:
                    b_flat = self.b_up(b0)
                    w_flat = self.w_up(w0)
        else:
            if use_fused_te:
                _GDN2_FRONTEND_STATS["te_fused_frontend_hits"] += 1
                if fg_down_mod is not None:
                    _GDN2_FRONTEND_STATS["fg_down_split_hits"] += 1
                    _GDN2_FRONTEND_STATS["split_linear_hits"] += 1
                qkv_raw, b_flat, w_flat, f0, g0 = te_fused_gdn2_frontend_apply(
                    x,
                    self.in_proj,
                    self.b_proj,
                    self.w_proj,
                    fg_down_weight=fg_down_mod.weight if fg_down_mod is not None else None,
                    f_down_weight=f_down_mod.weight if f_down_mod is not None else None,
                    g_down_weight=g_down_mod.weight if g_down_mod is not None else None,
                    hv=hv,
                    fuses_in_norm=fuses_in_norm,
                    on_bwd_cb=_inc_te_fused_frontend_bwd,
                )
            else:
                if fuses_in_norm:
                    qkv_raw, x_norm = self.in_proj(x)
                else:
                    qkv_raw = self.in_proj(x)
                    x_norm = x
                b_flat = self.b_proj(x_norm)
                w_flat = self.w_proj(x_norm)
                if fg_down_mod is not None:
                    _GDN2_FRONTEND_STATS["fg_down_split_hits"] += 1
                    f0, g0 = _FusedSplitLinearFunc.apply(x_norm, fg_down_mod.weight, (hv, hv))
                else:
                    f0 = self.f_down(x_norm)
                    g0 = self.g_down(x_norm)
            if torch.is_grad_enabled() and not _in_checkpoint_replay_scope():
                if not f0.is_contiguous():
                    f0 = f0.contiguous()
                if not g0.is_contiguous():
                    g0 = g0.contiguous()
    else:
        split_sizes = [2 * kd + vd]
        if not split_decay:
            split_sizes.append(hv)
        if not split_bw:
            split_sizes.extend([br, br] if br > 0 else [kd, vd])
        split_sizes.append(hv)

        if (
            not getattr(self, "fuses_in_norm", False)
            and type(self.in_proj) is nn.Linear
            and self.in_proj.bias is None
        ):
            x_norm = x
            parts = list(_FusedSplitLinearFunc.apply(x, self.in_proj.weight, tuple(split_sizes)))
        else:
            _GDN2_FRONTEND_STATS["split_linear_fallback_hits"] += 1
            if getattr(self, "fuses_in_norm", False) and needs_norm_out:
                proj, x_norm = self.in_proj(x)
            else:
                proj = self.in_proj(x)
                x_norm = x
            parts = list(proj.split(split_sizes, dim=-1))
        cursor = 0
        qkv_raw = parts[cursor]
        cursor += 1
        if split_decay:
            assert self.f_down is not None
            f0 = self.f_down(x_norm)
        else:
            f0 = parts[cursor]
            cursor += 1
        if br > 0:
            if split_bw:
                assert self.bw_proj is not None
                b0, w0 = self.bw_proj(x_norm).split([br, br], dim=-1)
            else:
                b0 = parts[cursor]
                w0 = parts[cursor + 1]
                cursor += 2
            g0 = parts[cursor]
            if torch.is_grad_enabled() and not _in_checkpoint_replay_scope():
                if not _is_2d_mm_compatible(f0):
                    f0 = f0.contiguous()
                if not _is_2d_mm_compatible(b0):
                    b0 = b0.contiguous()
                if not _is_2d_mm_compatible(w0):
                    w0 = w0.contiguous()
                if not _is_2d_mm_compatible(g0):
                    g0 = g0.contiguous()
            _lr_up_fused = False
            if not return_lowrank_gates:
                b_flat = self.b_up(b0)
                w_flat = self.w_up(w0)
        else:
            if split_bw:
                assert self.bw_proj is not None
                b_flat, w_flat = self.bw_proj(x_norm).split([kd, vd], dim=-1)
            else:
                b_flat = parts[cursor]
                w_flat = parts[cursor + 1]
                cursor += 2
            g0 = parts[cursor]
            if torch.is_grad_enabled() and not _in_checkpoint_replay_scope():
                f0, g0 = f0.contiguous(), g0.contiguous()

    if return_lowrank_gates:
        raw_g = None
    elif not (br > 0 and locals().get("_lr_up_fused", False)):
        raw_g = self.f_up(f0).view(B, T, self.num_heads, self.head_k_dim)

    new_cache = None
    qk_l2normed = False
    if not self.use_short_conv:
        q, k, v = F.silu(qkv_raw).split([kd, kd, vd], dim=-1)
        q = q.view(B, T, self.num_heads, self.head_k_dim)
        k = k.view(B, T, self.num_heads, self.head_k_dim)
        v = v.view(B, T, self.num_v_heads, self.head_v_dim)
    else:
        prefix = gdn2_conv_prefix(conv_cache, qkv_raw, kd, vd, self.short_conv_kernel_size)
        if conv_cache is not None and output_final_state:
            new_cache = gdn2_conv_tail_cache(
                qkv_raw,
                prefix,
                kd,
                vd,
                self.short_conv_kernel_size,
                packed=packed_conv_cache,
                zero_copy_view=packed_conv_cache and _in_checkpoint_recompute_replay(),
            )
        if (
            fused_qkv_conv_silu_l2norm is not None
            and can_fuse_qkv_conv_silu_l2norm is not None
            and can_fuse_qkv_conv_silu_l2norm(
                qkv_raw, self.head_k_dim, self.head_v_dim, self.short_conv_kernel_size
            )
        ):
            weight, bias = self.qkv_conv1d.conv_weight_bias()
            _armed_dx_box = (
                dqkv_fp8_box
                if (locals().get("dqkv_fp8_box") is not None and dqkv_fp8_box.get("quantizer") is not None)
                else None
            )
            q, k, v = fused_qkv_conv_silu_l2norm(
                qkv_raw,
                weight,
                bias,
                num_heads=self.num_heads,
                num_v_heads=self.num_v_heads,
                head_k_dim=self.head_k_dim,
                head_v_dim=self.head_v_dim,
                prefix=prefix,
                dx_fp8_box=_armed_dx_box,
            )
            qk_l2normed = True
        else:
            if conv_cache is None:
                qkv = self.qkv_conv1d(qkv_raw, activation="silu")
            else:
                cache_cat = None if prefix is None else prefix.transpose(1, 2)
                qkv, _ = self.qkv_conv1d.forward_with_state(qkv_raw, cache_cat, False, "silu")
            q, k, v = qkv.split([kd, kd, vd], dim=-1)
            q = q.view(B, T, self.num_heads, self.head_k_dim)
            k = k.view(B, T, self.num_heads, self.head_k_dim)
            v = v.view(B, T, self.num_v_heads, self.head_v_dim)

    if return_lowrank_gates:
        return q, k, v, f0, b0, w0, g0, new_cache, qk_l2normed, False

    bw_activated = False
    _defer_bw_to_kernel = (
        os.environ.get("GDN2_FUSED_BW_IN_KERNEL", "1") == "1"
        and b_flat.is_cuda
        and w_flat.is_cuda
        and b_flat.stride(-1) == 1
        and w_flat.stride(-1) == 1
        and self.num_v_heads == self.num_heads
        and getattr(self, "_gdn2_core_supports_bw_fusion", False)
    )
    if _defer_bw_to_kernel:
        # Wave 9B: Pass zero-copy strided slices of monolithic in_proj straight into
        # GDN-2 kernels for in-kernel sigmoid + backward chain-rule (saves 26.4 ms/step
        # and -80 MiB/layer saved VRAM by sharing proj storage with qkv_raw).
        b_in = b_flat.unflatten(-1, (self.num_heads, self.head_k_dim))
        w_in = w_flat.unflatten(-1, (self.num_v_heads, self.head_v_dim))
    elif (
        fused_bw_sigmoid is not None
        and can_fuse_bw_sigmoid is not None
        and can_fuse_bw_sigmoid(b_flat, w_flat)
    ):
        b_scale = 2.0 if self.allow_neg_eigval else 1.0
        b_act, w_act = fused_bw_sigmoid(b_flat, w_flat, b_scale=b_scale, out_dtype=q.dtype)
        b_in = b_act.view(B, T, self.num_heads, self.head_k_dim)
        w_in = w_act.view(B, T, self.num_v_heads, self.head_v_dim)
        bw_activated = True
    else:
        b_in = b_flat.unflatten(-1, (self.num_heads, self.head_k_dim))
        w_in = w_flat.unflatten(-1, (self.num_v_heads, self.head_v_dim))

    return q, k, v, raw_g, b_in, w_in, g0, new_cache, qk_l2normed, bw_activated


def fuse_gdn2_frontend(
    attn: GDN2Attention,
    *,
    split_decay: bool = False,
    split_bw: bool = False,
    split_te_outputs: bool = False,
    fuse_in_norm: bool = False,
    in_norm: nn.Module | None = None,
) -> GDN2Attention:
    if attn.fused:
        raise RuntimeError("GDN-2 frontend is already fused")

    kd, vd, hv = attn.key_dim, attn.value_dim, attn.head_v_dim
    br = int(getattr(attn, "bw_rank", 0) or 0)
    ref = attn.q_proj.weight
    factory = {"device": ref.device, "dtype": ref.dtype}

    in_sources: list[nn.Module] = [attn.q_proj, attn.k_proj, attn.v_proj]
    if not split_te_outputs:
        if not split_decay:
            in_sources.append(attn.f_proj[0])
        if not split_bw:
            if br > 0:
                in_sources.extend([attn.b_proj[0], attn.w_proj[0]])
            else:
                in_sources.extend([attn.b_proj, attn.w_proj])
        in_sources.append(attn.g_proj[0])

    in_out = sum(int(m.weight.shape[0]) for m in in_sources)
    needs_norm_out = bool(split_decay or split_bw or split_te_outputs)

    fused_norm_linear = None
    if fuse_in_norm:
        from speed.fp8.modules import build_fused_norm_linear

        eps = float(getattr(in_norm, "eps", 1e-5)) if in_norm is not None else 1e-5
        fused_norm_linear = build_fused_norm_linear(
            attn.hidden_size,
            in_out,
            eps=eps,
            return_layernorm_output=needs_norm_out,
        )

    if fused_norm_linear is not None:
        in_proj: nn.Module = fused_norm_linear.to(**factory)
        with torch.no_grad():
            if in_norm is not None and hasattr(in_norm, "weight"):
                nw = in_proj._norm_weight_parameter()
                nw.copy_(in_norm.weight.to(device=nw.device, dtype=nw.dtype))
                nw.requires_grad_(in_norm.weight.requires_grad)
            else:
                in_proj._norm_weight_parameter().fill_(1.0)
            in_proj.weight.copy_(torch.cat([m.weight for m in in_sources], dim=0))
        attn.fuses_in_norm = True
    else:
        in_proj = nn.Linear(attn.hidden_size, in_out, bias=False, **factory)
        with torch.no_grad():
            in_proj.weight.copy_(torch.cat([m.weight for m in in_sources], dim=0))
        attn.fuses_in_norm = False

    in_proj.weight.requires_grad_(any(m.weight.requires_grad for m in in_sources))
    in_proj.train(attn.q_proj.training)

    f_down = None
    g_down = None
    fg_down = None
    fgbw_down = None
    b_down = None
    w_down = None
    b_up = None
    w_up = None
    bw_proj = None
    b_proj_mod = None
    w_proj_mod = None
    if br > 0:
        b0_src, b1_src = attn.b_proj[0], attn.b_proj[1]
        w0_src, w1_src = attn.w_proj[0], attn.w_proj[1]
        b_up = nn.Linear(br, kd, bias=False, **factory)
        w_up = nn.Linear(br, vd, bias=False, **factory)
        with torch.no_grad():
            b_up.weight.copy_(b1_src.weight)
            w_up.weight.copy_(w1_src.weight)
        b_up.weight.requires_grad_(b1_src.weight.requires_grad)
        w_up.weight.requires_grad_(w1_src.weight.requires_grad)
        b_up.train(b1_src.training)
        w_up.train(w1_src.training)

        if split_te_outputs:
            if split_decay and os.environ.get("GDN2_FP8_FUSE_FG_DOWN", "1") == "1":
                fgbw_down = nn.Linear(attn.hidden_size, 2 * hv + 2 * br, bias=False, **factory)
                with torch.no_grad():
                    fgbw_down.weight.copy_(
                        torch.cat(
                            [attn.f_proj[0].weight, b0_src.weight, w0_src.weight, attn.g_proj[0].weight],
                            dim=0,
                        )
                    )
                fgbw_down.weight.requires_grad_(
                    attn.f_proj[0].weight.requires_grad
                    or b0_src.weight.requires_grad
                    or w0_src.weight.requires_grad
                    or attn.g_proj[0].weight.requires_grad
                )
                fgbw_down.train(attn.f_proj[0].training)
            else:
                f_down = nn.Linear(attn.hidden_size, hv, bias=False, **factory)
                b_down = nn.Linear(attn.hidden_size, br, bias=False, **factory)
                w_down = nn.Linear(attn.hidden_size, br, bias=False, **factory)
                g_down = nn.Linear(attn.hidden_size, hv, bias=False, **factory)
                with torch.no_grad():
                    f_down.weight.copy_(attn.f_proj[0].weight)
                    b_down.weight.copy_(b0_src.weight)
                    w_down.weight.copy_(w0_src.weight)
                    g_down.weight.copy_(attn.g_proj[0].weight)
                f_down.weight.requires_grad_(attn.f_proj[0].weight.requires_grad)
                b_down.weight.requires_grad_(b0_src.weight.requires_grad)
                w_down.weight.requires_grad_(w0_src.weight.requires_grad)
                g_down.weight.requires_grad_(attn.g_proj[0].weight.requires_grad)
                f_down.train(attn.f_proj[0].training)
                b_down.train(b0_src.training)
                w_down.train(w0_src.training)
                g_down.train(attn.g_proj[0].training)
        else:
            if split_decay:
                f_down = nn.Linear(attn.hidden_size, hv, bias=False, **factory)
                with torch.no_grad():
                    f_down.weight.copy_(attn.f_proj[0].weight)
                f_down.weight.requires_grad_(attn.f_proj[0].weight.requires_grad)
                f_down.train(attn.f_proj[0].training)

            if split_bw:
                bw_proj = nn.Linear(attn.hidden_size, 2 * br, bias=False, **factory)
                with torch.no_grad():
                    bw_proj.weight.copy_(torch.cat([b0_src.weight, w0_src.weight], dim=0))
                bw_proj.weight.requires_grad_(
                    b0_src.weight.requires_grad or w0_src.weight.requires_grad
                )
                bw_proj.train(b0_src.training)
    elif split_te_outputs:
        b_proj_mod = nn.Linear(attn.hidden_size, kd, bias=False, **factory)
        w_proj_mod = nn.Linear(attn.hidden_size, vd, bias=False, **factory)
        with torch.no_grad():
            b_proj_mod.weight.copy_(attn.b_proj.weight)
            w_proj_mod.weight.copy_(attn.w_proj.weight)
        b_proj_mod.weight.requires_grad_(attn.b_proj.weight.requires_grad)
        w_proj_mod.weight.requires_grad_(attn.w_proj.weight.requires_grad)
        b_proj_mod.train(attn.b_proj.training)
        w_proj_mod.train(attn.w_proj.training)
        if split_decay and os.environ.get("GDN2_FP8_FUSE_FG_DOWN", "1") == "1":
            fg_down = nn.Linear(attn.hidden_size, 2 * hv, bias=False, **factory)
            with torch.no_grad():
                fg_down.weight.copy_(
                    torch.cat([attn.f_proj[0].weight, attn.g_proj[0].weight], dim=0)
                )
            fg_down.weight.requires_grad_(
                attn.f_proj[0].weight.requires_grad or attn.g_proj[0].weight.requires_grad
            )
            fg_down.train(attn.f_proj[0].training)
        else:
            f_down = nn.Linear(attn.hidden_size, hv, bias=False, **factory)
            g_down = nn.Linear(attn.hidden_size, hv, bias=False, **factory)
            with torch.no_grad():
                f_down.weight.copy_(attn.f_proj[0].weight)
                g_down.weight.copy_(attn.g_proj[0].weight)
            f_down.weight.requires_grad_(attn.f_proj[0].weight.requires_grad)
            g_down.weight.requires_grad_(attn.g_proj[0].weight.requires_grad)
            f_down.train(attn.f_proj[0].training)
            g_down.train(attn.g_proj[0].training)
    else:
        if split_decay:
            f_down = nn.Linear(attn.hidden_size, hv, bias=False, **factory)
            with torch.no_grad():
                f_down.weight.copy_(attn.f_proj[0].weight)
            f_down.weight.requires_grad_(attn.f_proj[0].weight.requires_grad)
            f_down.train(attn.f_proj[0].training)

        if split_bw:
            bw_proj = nn.Linear(attn.hidden_size, kd + vd, bias=False, **factory)
            with torch.no_grad():
                bw_proj.weight.copy_(torch.cat([attn.b_proj.weight, attn.w_proj.weight], dim=0))
            bw_proj.weight.requires_grad_(
                attn.b_proj.weight.requires_grad or attn.w_proj.weight.requires_grad
            )
            bw_proj.train(attn.b_proj.training)

    f_up = nn.Linear(hv, kd, bias=False, **factory)
    g_up = nn.Linear(hv, vd, bias=True, **factory)
    with torch.no_grad():
        f_up.weight.copy_(attn.f_proj[1].weight)
        g_up.weight.copy_(attn.g_proj[1].weight)
        g_up.bias.copy_(attn.g_proj[1].bias)

    f_up.weight.requires_grad_(attn.f_proj[1].weight.requires_grad)
    g_up.weight.requires_grad_(attn.g_proj[1].weight.requires_grad)
    g_up.bias.requires_grad_(attn.g_proj[1].bias.requires_grad)
    f_up.train(attn.f_proj[1].training)
    g_up.train(attn.g_proj[1].training)

    qkv_conv1d = None
    if attn.use_short_conv:
        sources = (attn.q_conv1d, attn.k_conv1d, attn.v_conv1d)
        qkv_conv1d = CausalDepthwiseShortConv1d(2 * kd + vd, attn.short_conv_kernel_size).to(**factory)
        with torch.no_grad():
            qkv_conv1d.conv.weight.copy_(torch.cat([c.conv.weight for c in sources], dim=0))
            qkv_conv1d.conv.bias.copy_(torch.cat([c.conv.bias for c in sources], dim=0))
        qkv_conv1d.conv.weight.requires_grad_(any(c.conv.weight.requires_grad for c in sources))
        qkv_conv1d.conv.bias.requires_grad_(any(c.conv.bias.requires_grad for c in sources))
        qkv_conv1d.train(sources[0].training)

    for name in _UNFUSED_SUBMODULES:
        if hasattr(attn, name):
            delattr(attn, name)

    attn.in_proj = in_proj
    attn.f_down = f_down
    attn.g_down = g_down
    attn.fg_down = fg_down
    attn.fgbw_down = fgbw_down
    attn.b_down = b_down
    attn.w_down = w_down
    attn.b_up = b_up
    attn.w_up = w_up
    attn.bw_proj = bw_proj
    if split_te_outputs:
        attn.b_proj = b_proj_mod
        attn.w_proj = w_proj_mod
    attn.f_up = f_up
    attn.g_up = g_up
    if qkv_conv1d is not None:
        attn.qkv_conv1d = qkv_conv1d
    attn._split_decay_from_in_proj = bool(split_decay)
    attn._split_bw_from_in_proj = bool(split_bw)
    attn._split_te_outputs = bool(split_te_outputs)
    attn.fused = True
    attn._project_qkv_gates = types.MethodType(fused_gdn2_project, attn)
    return attn


def install_fused_gdn2_frontends(root, **kwargs) -> int:
    modules = [root] if isinstance(root, GDN2Attention) else [
        m for _, m in root.named_modules() if isinstance(m, GDN2Attention)
    ]
    fused = 0
    for attn in modules:
        if not attn.fused:
            fuse_gdn2_frontend(attn, **kwargs)
            fused += 1
    return fused


def export_unfused_frontend(attn: GDN2Attention, prefix: str = "") -> dict:
    if not attn.fused:
        return {}
    if getattr(attn, "fuses_in_norm", False):
        raise RuntimeError("Cannot export unfused frontend when fuses_in_norm=True (would drop layer_norm_weight)")
    kd, vd, hv = attn.key_dim, attn.value_dim, attn.head_v_dim
    br = int(getattr(attn, "bw_rank", 0) or 0)
    split_decay = bool(getattr(attn, "_split_decay_from_in_proj", False))
    split_bw = bool(getattr(attn, "_split_bw_from_in_proj", False))

    if getattr(attn, "_split_te_outputs", False):
        q, k, v = torch.split(attn.in_proj.weight.detach(), [kd, kd, vd], dim=0)
        if br > 0:
            if getattr(attn, "fgbw_down", None) is not None:
                f0, b, wp, g0 = torch.split(attn.fgbw_down.weight.detach(), [hv, br, br, hv], dim=0)
            else:
                f0 = attn.f_down.weight.detach()
                b = attn.b_down.weight.detach()
                wp = attn.w_down.weight.detach()
                g0 = attn.g_down.weight.detach()
        else:
            b = attn.b_proj.weight.detach()
            wp = attn.w_proj.weight.detach()
            if getattr(attn, "fg_down", None) is not None:
                f0, g0 = torch.split(attn.fg_down.weight.detach(), [hv, hv], dim=0)
            else:
                f0 = attn.f_down.weight.detach()
                g0 = attn.g_down.weight.detach()
    else:
        split_sizes = [kd, kd, vd]
        if not split_decay:
            split_sizes.append(hv)
        if not split_bw:
            split_sizes.extend([br, br] if br > 0 else [kd, vd])
        split_sizes.append(hv)

        parts = list(torch.split(attn.in_proj.weight.detach(), split_sizes, dim=0))
        q, k, v = parts[0], parts[1], parts[2]
        cursor = 3
        if split_decay:
            assert attn.f_down is not None
            f0 = attn.f_down.weight.detach()
        else:
            f0 = parts[cursor]
            cursor += 1
        if split_bw:
            assert attn.bw_proj is not None
            b, wp = torch.split(attn.bw_proj.weight.detach(), [br, br] if br > 0 else [kd, vd], dim=0)
        else:
            b, wp = parts[cursor], parts[cursor + 1]
            cursor += 2
        g0 = parts[cursor]

    out = {
        f"{prefix}q_proj.weight": q.clone(),
        f"{prefix}k_proj.weight": k.clone(),
        f"{prefix}v_proj.weight": v.clone(),
        f"{prefix}f_proj.0.weight": f0.clone(),
        f"{prefix}g_proj.0.weight": g0.clone(),
        f"{prefix}f_proj.1.weight": attn.f_up.weight.detach().clone(),
        f"{prefix}g_proj.1.weight": attn.g_up.weight.detach().clone(),
        f"{prefix}g_proj.1.bias": attn.g_up.bias.detach().clone(),
    }
    if br > 0:
        assert attn.b_up is not None and attn.w_up is not None
        out[f"{prefix}b_proj.0.weight"] = b.clone()
        out[f"{prefix}b_proj.1.weight"] = attn.b_up.weight.detach().clone()
        out[f"{prefix}w_proj.0.weight"] = wp.clone()
        out[f"{prefix}w_proj.1.weight"] = attn.w_up.weight.detach().clone()
    else:
        out[f"{prefix}b_proj.weight"] = b.clone()
        out[f"{prefix}w_proj.weight"] = wp.clone()
    if attn.use_short_conv:
        cw = attn.qkv_conv1d.conv.weight.detach()
        cb = attn.qkv_conv1d.conv.bias.detach()
        for name, sw, sb in zip(_BRANCHES, torch.split(cw, [kd, kd, vd], dim=0), torch.split(cb, [kd, kd, vd], dim=0)):
            out[f"{prefix}{name}_conv1d.conv.weight"] = sw.clone()
            out[f"{prefix}{name}_conv1d.conv.bias"] = sb.clone()
    return out
