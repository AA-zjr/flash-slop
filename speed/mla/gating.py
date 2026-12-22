from __future__ import annotations

import os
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


_FUSED_GATE_STATS: dict[str, int] = {
    "fwd_hits": 0,
    "fwd_strided_cublas_hits": 0,
    "fwd_triton_gemm_hits": 0,
    "bwd_triton_hits": 0,
    "bwd_fused_delta_hits": 0,
    "bwd_fused_do_fp8_hits": 0,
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


def _resolve_gate_o_mode() -> str:
    mode = os.environ.get("MLA_GATE_O_MODE", "auto").strip().lower()
    if mode in ("auto", "strided_cublas"):
        return "strided_cublas"
    if mode in ("triton_gemm", "fused_gemm"):
        return "triton_gemm"
    raise RuntimeError(
        f"MLA_GATE_O_MODE must be auto|strided_cublas|triton_gemm, got {mode!r}"
    )


@triton.jit(do_not_specialize=["M", "T", "stride_y_b", "stride_y_t", "stride_y_h", "stride_g_b", "stride_g_t", "stride_g_h"])
def _mla_gate_fwd_kernel(
    y_ptr,
    gate_ptr,
    gated_out_ptr,
    M,
    T,
    stride_y_b,
    stride_y_t,
    stride_y_h,
    stride_g_b,
    stride_g_t,
    stride_g_h,
    H: tl.constexpr,
    D: tl.constexpr,
    GATE_KIND: tl.constexpr,
    NS_SIGMOID: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Zero-copy strided gate forward: accepts BSHD or BHTD-transposed y and
    strided gate_score (e.g. slice inside qkv_latent) without .contiguous() copies.
    """
    pid_m = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    dims = tl.arange(0, BLOCK_D)
    m_r = rows < M
    m_d = dims < D
    m_rd = m_r[:, None] & m_d[None, :]

    b = rows // T
    t = rows - b * T
    y_off = b[:, None] * stride_y_b + t[:, None] * stride_y_t + pid_h * stride_y_h + dims[None, :]
    y = tl.load(y_ptr + y_off, mask=m_rd, other=0.0).to(tl.float32)

    if GATE_KIND == 0:
        raw = tl.load(gate_ptr + b * stride_g_b + t * stride_g_t + pid_h * stride_g_h, mask=m_r, other=0.0).to(tl.float32)
        sig = tl.sigmoid(raw)
        gate = (0.5 + 0.5 * sig if NS_SIGMOID else sig)[:, None]
    elif GATE_KIND == 1:
        raw = tl.load(gate_ptr + b * stride_g_b + t * stride_g_t, mask=m_r, other=0.0).to(tl.float32)
        sig = tl.sigmoid(raw)
        gate = (0.5 + 0.5 * sig if NS_SIGMOID else sig)[:, None]
    elif GATE_KIND == 2:
        g_off = b[:, None] * stride_g_b + t[:, None] * stride_g_t + pid_h * stride_g_h + dims[None, :]
        raw = tl.load(gate_ptr + g_off, mask=m_rd, other=0.0).to(tl.float32)
        sig = tl.sigmoid(raw)
        gate = 0.5 + 0.5 * sig if NS_SIGMOID else sig
    else:
        g_off = b[:, None] * stride_g_b + t[:, None] * stride_g_t + dims[None, :]
        raw = tl.load(gate_ptr + g_off, mask=m_rd, other=0.0).to(tl.float32)
        sig = tl.sigmoid(raw)
        gate = 0.5 + 0.5 * sig if NS_SIGMOID else sig

    gated = (y * gate).to(gated_out_ptr.dtype.element_ty)
    out_off = rows[:, None] * (H * D) + pid_h * D + dims[None, :]
    tl.store(gated_out_ptr + out_off, gated, mask=m_rd)


@triton.jit(do_not_specialize=["M", "T", "stride_y_b", "stride_y_t", "stride_y_h", "stride_g_b", "stride_g_t", "stride_g_h"])
def _mla_gate_fp8_fwd_kernel(
    y_ptr,
    gate_ptr,
    scale_ptr,
    amax_i32_ptr,
    gated_e4m3_ptr,
    M,
    T,
    stride_y_b,
    stride_y_t,
    stride_y_h,
    stride_g_b,
    stride_g_t,
    stride_g_h,
    H: tl.constexpr,
    D: tl.constexpr,
    GATE_KIND: tl.constexpr,
    NS_SIGMOID: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """SM89+ zero-copy strided gate forward -> rowwise E4M3 + DelayedScaling amax update."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    dims = tl.arange(0, BLOCK_D)
    m_r = rows < M
    m_d = dims < D
    m_rd = m_r[:, None] & m_d[None, :]

    b = rows // T
    t = rows - b * T
    y_off = b[:, None] * stride_y_b + t[:, None] * stride_y_t + pid_h * stride_y_h + dims[None, :]
    y = tl.load(y_ptr + y_off, mask=m_rd, other=0.0).to(tl.float32)

    if GATE_KIND == 0:
        raw = tl.load(gate_ptr + b * stride_g_b + t * stride_g_t + pid_h * stride_g_h, mask=m_r, other=0.0).to(tl.float32)
        sig = tl.sigmoid(raw)
        gate = (0.5 + 0.5 * sig if NS_SIGMOID else sig)[:, None]
    elif GATE_KIND == 1:
        raw = tl.load(gate_ptr + b * stride_g_b + t * stride_g_t, mask=m_r, other=0.0).to(tl.float32)
        sig = tl.sigmoid(raw)
        gate = (0.5 + 0.5 * sig if NS_SIGMOID else sig)[:, None]
    elif GATE_KIND == 2:
        g_off = b[:, None] * stride_g_b + t[:, None] * stride_g_t + pid_h * stride_g_h + dims[None, :]
        raw = tl.load(gate_ptr + g_off, mask=m_rd, other=0.0).to(tl.float32)
        sig = tl.sigmoid(raw)
        gate = 0.5 + 0.5 * sig if NS_SIGMOID else sig
    else:
        g_off = b[:, None] * stride_g_b + t[:, None] * stride_g_t + dims[None, :]
        raw = tl.load(gate_ptr + g_off, mask=m_rd, other=0.0).to(tl.float32)
        sig = tl.sigmoid(raw)
        gate = 0.5 + 0.5 * sig if NS_SIGMOID else sig

    # Match TE BF16 rounding boundary before amax & E4M3 quantization
    gated_bf16 = (y * gate).to(y_ptr.dtype.element_ty)
    gated_f = gated_bf16.to(tl.float32)

    cta_amax = tl.max(tl.max(tl.where(m_rd, tl.abs(gated_f), 0.0), axis=1), axis=0)
    amax_i32 = cta_amax.to(tl.int32, bitcast=True)
    if amax_i32 > tl.load(amax_i32_ptr, cache_modifier=".cg"):
        tl.atomic_max(amax_i32_ptr, amax_i32)

    scale = tl.load(scale_ptr).to(tl.float32)
    yq_u32 = tl.inline_asm_elementwise(
        asm="{ .reg .b16 tmp; cvt.rn.satfinite.e4m3x2.f32 tmp, $1, $1; cvt.u32.u16 $0, tmp; }",
        constraints="=r,f",
        args=[gated_f * scale],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    )
    out_off = rows[:, None] * (H * D) + pid_h * D + dims[None, :]
    tl.store(gated_e4m3_ptr + out_off, yq_u32.to(tl.uint8), mask=m_rd)


@triton.jit(do_not_specialize=["M", "T", "stride_y_b", "stride_y_t", "stride_y_h", "stride_g_b", "stride_g_t", "stride_g_h"])
def _fused_gate_linear_fwd_kernel(
    y_ptr,
    gate_ptr,
    weight_ptr,
    bias_ptr,
    out_ptr,
    M,
    T,
    stride_y_b,
    stride_y_t,
    stride_y_h,
    stride_g_b,
    stride_g_t,
    stride_g_h,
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
    GROUP_M: tl.constexpr,
):
    """L2-swizzled strided fused gate + o_proj GEMM (used when MLA_GATE_O_MODE=triton_gemm)."""
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m.to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n.to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    m_mask = offs_m < M
    n_mask = offs_n < N
    b = offs_m // T
    t = offs_m - b * T
    y_row_base = b * stride_y_b + t * stride_y_t
    g_row_base = b * stride_g_b + t * stride_g_t

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k_block in range(0, tl.cdiv(K, BLOCK_K)):
        kk = k_block * BLOCK_K + offs_k
        k_mask = kk < K
        head = kk // D
        dim = kk - head * D
        y_off = y_row_base[:, None] + head[None, :].to(tl.int64) * stride_y_h + dim[None, :]
        y = tl.load(y_ptr + y_off, mask=m_mask[:, None] & k_mask[None, :], other=0.0).to(tl.float32)
        if GATE_KIND == 0:
            gate_off = g_row_base[:, None] + head[None, :].to(tl.int64) * stride_g_h
        elif GATE_KIND == 1:
            gate_off = g_row_base[:, None]
        elif GATE_KIND == 2:
            gate_off = g_row_base[:, None] + head[None, :].to(tl.int64) * stride_g_h + dim[None, :]
        else:
            gate_off = g_row_base[:, None] + dim[None, :]
        raw = tl.load(gate_ptr + gate_off, mask=m_mask[:, None] & k_mask[None, :], other=0.0).to(tl.float32)
        sig = tl.sigmoid(raw)
        gate = 0.5 + 0.5 * sig if NS_SIGMOID else sig
        a = (y * gate).to(y_ptr.dtype.element_ty)
        w = tl.load(
            weight_ptr + offs_n[None, :] * K + kk[:, None],
            mask=n_mask[None, :] & k_mask[:, None],
            other=0.0,
        )
        acc += tl.dot(a, w)
    if HAS_BIAS:
        bias = tl.load(bias_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)
        acc += bias[None, :]
    tl.store(
        out_ptr + offs_m[:, None] * N + offs_n[None, :],
        acc.to(out_ptr.dtype.element_ty),
        mask=m_mask[:, None] & n_mask[None, :],
    )


@triton.jit(
    do_not_specialize=[
        "M", "T",
        "stride_y_b", "stride_y_t", "stride_y_h",
        "stride_g_b", "stride_g_t", "stride_g_h",
        "stride_gy_b", "stride_gy_t", "stride_gy_h",
        "stride_gg_b", "stride_gg_t", "stride_gg_h",
    ]
)
def _fused_gate_bwd_kernel(
    y_ptr,
    grad_gated_ptr,
    gate_ptr,
    gated_out_ptr,
    grad_y_out_ptr,
    grad_gate_out_ptr,
    delta_out_ptr,
    o_in_scale_ptr,
    do_fp8_out_ptr,
    scale_do_out_ptr,
    delta_fp8_out_ptr,
    M,
    T,
    stride_y_b,
    stride_y_t,
    stride_y_h,
    stride_g_b,
    stride_g_t,
    stride_g_h,
    stride_gy_b,
    stride_gy_t,
    stride_gy_h,
    stride_gg_b,
    stride_gg_t,
    stride_gg_h,
    H: tl.constexpr,
    D: tl.constexpr,
    GATE_KIND: tl.constexpr,
    NS_SIGMOID: tl.constexpr,
    COMPUTE_DELTA: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_D: tl.constexpr,
    FP8_GATED_COL: tl.constexpr = False,
    EMIT_DO_FP8: tl.constexpr = False,
    DO_FP8_MAX_VAL: tl.constexpr = 28.0,
    EMIT_GATED: tl.constexpr = True,
):
    """Single-pass strided fused gate backward:
    - Reads strided y (BSHD or BHTD view) & strided gate_score (directly inside qkv_latent)
    - Emits contiguous gated=y*gate (for o_proj dW GEMM)
    - Emits grad_y directly in caller's layout (zero do.contiguous() copy!)
    - Emits grad_gate directly into caller's destination (e.g. dqkv_latent slice, zero CatArray!)
    - Optionally computes Landmark Delta = sum(y * grad_y_bf16, dim=-1) in-register (zero _delta_kernel!)
    """
    pid_m = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    dims = tl.arange(0, BLOCK_D)
    m_r = rows < M
    m_d = dims < D
    m_rd = m_r[:, None] & m_d[None, :]

    b = rows // T
    t = rows - b * T
    K = H * D
    contig_off = rows[:, None] * K + pid_h * D + dims[None, :]
    y_off = b[:, None] * stride_y_b + t[:, None] * stride_y_t + pid_h * stride_y_h + dims[None, :]
    y = tl.load(y_ptr + y_off, mask=m_rd, other=0.0).to(tl.float32)
    gg = tl.load(grad_gated_ptr + contig_off, mask=m_rd, other=0.0).to(tl.float32)

    if GATE_KIND == 0:
        raw = tl.load(gate_ptr + b * stride_g_b + t * stride_g_t + pid_h * stride_g_h, mask=m_r, other=0.0).to(tl.float32)
        sig = tl.sigmoid(raw)
        gate = (0.5 + 0.5 * sig if NS_SIGMOID else sig)[:, None]
        deriv = ((0.5 if NS_SIGMOID else 1.0) * sig * (1.0 - sig))[:, None]
    elif GATE_KIND == 1:
        raw = tl.load(gate_ptr + b * stride_g_b + t * stride_g_t, mask=m_r, other=0.0).to(tl.float32)
        sig = tl.sigmoid(raw)
        gate = (0.5 + 0.5 * sig if NS_SIGMOID else sig)[:, None]
        deriv = ((0.5 if NS_SIGMOID else 1.0) * sig * (1.0 - sig))[:, None]
    elif GATE_KIND == 2:
        g_off = b[:, None] * stride_g_b + t[:, None] * stride_g_t + pid_h * stride_g_h + dims[None, :]
        raw = tl.load(gate_ptr + g_off, mask=m_rd, other=0.0).to(tl.float32)
        sig = tl.sigmoid(raw)
        gate = 0.5 + 0.5 * sig if NS_SIGMOID else sig
        deriv = (0.5 if NS_SIGMOID else 1.0) * sig * (1.0 - sig)
    else:
        g_off = b[:, None] * stride_g_b + t[:, None] * stride_g_t + dims[None, :]
        raw = tl.load(gate_ptr + g_off, mask=m_rd, other=0.0).to(tl.float32)
        sig = tl.sigmoid(raw)
        gate = 0.5 + 0.5 * sig if NS_SIGMOID else sig
        deriv = (0.5 if NS_SIGMOID else 1.0) * sig * (1.0 - sig)

    grad_y_cast = (gg * gate).to(grad_y_out_ptr.dtype.element_ty)
    if EMIT_GATED:
        gated_bf16 = (y * gate).to(y_ptr.dtype.element_ty)
        if FP8_GATED_COL:
            scale_o = tl.load(o_in_scale_ptr).to(tl.float32)
            gq_u32 = tl.inline_asm_elementwise(
                asm="{ .reg .b16 tmp; cvt.rn.satfinite.e4m3x2.f32 tmp, $1, $1; cvt.u32.u16 $0, tmp; }",
                constraints="=r,f",
                args=[gated_bf16.to(tl.float32) * scale_o],
                dtype=tl.int32,
                is_pure=True,
                pack=1,
            )
            gq_t = tl.trans(gq_u32.to(tl.uint8))
            col_off = (pid_h * D + dims[:, None]).to(tl.int64) * M + rows[None, :]
            tl.store(gated_out_ptr + col_off, gq_t, mask=m_d[:, None] & m_r[None, :])
        else:
            tl.store(gated_out_ptr + contig_off, gated_bf16.to(gated_out_ptr.dtype.element_ty), mask=m_rd)
    gy_off = b[:, None] * stride_gy_b + t[:, None] * stride_gy_t + pid_h * stride_gy_h + dims[None, :]
    tl.store(grad_y_out_ptr + gy_off, grad_y_cast, mask=m_rd)

    if COMPUTE_DELTA:
        # Bit-exact match with _delta_kernel (uses BF16-rounded dO cast to fp32)
        y_cast = y.to(y_ptr.dtype.element_ty).to(tl.float32)
        delta_val = tl.sum(tl.where(m_rd, y_cast * grad_y_cast.to(tl.float32), 0.0), axis=1)
        tl.store(delta_out_ptr + (b * H + pid_h) * T + t, delta_val, mask=m_r)

    if EMIT_DO_FP8:
        gy_f = grad_y_cast.to(tl.float32)
        amax_do = tl.maximum(tl.max(tl.where(m_rd, tl.abs(gy_f), 0.0), axis=1), 1.0e-12)
        s_do = tl.inline_asm_elementwise(
            asm="div.rn.f32 $0, $1, $2;",
            constraints="=f,f,f",
            args=[amax_do, tl.full([BLOCK_M], DO_FP8_MAX_VAL, tl.float32)],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )
        inv_s_do = tl.inline_asm_elementwise(
            asm="rcp.rn.f32 $0, $1;",
            constraints="=f,f",
            args=[s_do],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )
        do_u32 = tl.inline_asm_elementwise(
            asm="{ .reg .b16 tmp; cvt.rn.satfinite.e4m3x2.f32 tmp, $1, $1; cvt.u32.u16 $0, tmp; }",
            constraints="=r,f",
            args=[gy_f * inv_s_do[:, None]],
            dtype=tl.int32,
            is_pure=True,
            pack=1,
        )
        do_bhtd_off = ((b * H + pid_h) * T + t)[:, None] * D + dims[None, :]
        tl.store(do_fp8_out_ptr + do_bhtd_off, do_u32.to(tl.uint8), mask=m_rd)
        tl.store(scale_do_out_ptr + (b * H + pid_h) * T + t, s_do, mask=m_r)
        if COMPUTE_DELTA:
            do_deq = tl.inline_asm_elementwise(
                asm="{ .reg .b16 u16, h0, h1; .reg .b32 h2; cvt.u16.u32 u16, $1; cvt.rn.f16x2.e4m3x2 h2, u16; mov.b32 {h0, h1}, h2; cvt.f32.f16 $0, h0; }",
                constraints="=f,r",
                args=[do_u32],
                dtype=tl.float32,
                is_pure=True,
                pack=1,
            )
            y_cast_f = y.to(y_ptr.dtype.element_ty).to(tl.float32)
            delta_fp8_val = tl.sum(tl.where(m_rd, y_cast_f * do_deq, 0.0), axis=1) * s_do
            tl.store(delta_fp8_out_ptr + (b * H + pid_h) * T + t, delta_fp8_val, mask=m_r)

    raw_g = tl.where(m_rd, gg * y * deriv, 0.0)
    if GATE_KIND == 0 or GATE_KIND == 1:
        g_head = tl.sum(raw_g, axis=1)
        tl.store(
            grad_gate_out_ptr + b * stride_gg_b + t * stride_gg_t + pid_h * stride_gg_h,
            g_head.to(grad_gate_out_ptr.dtype.element_ty),
            mask=m_r,
        )
    else:
        gg_off = b[:, None] * stride_gg_b + t[:, None] * stride_gg_t + pid_h * stride_gg_h + dims[None, :]
        tl.store(
            grad_gate_out_ptr + gg_off,
            raw_g.to(grad_gate_out_ptr.dtype.element_ty),
            mask=m_rd,
        )


def _norm_strided_y(y: torch.Tensor) -> torch.Tensor:
    """Keep BSHD or BHTD-transposed y zero-copy when dim-stride == 1."""
    if y.stride(-1) == 1:
        return y
    return y.contiguous()


def _norm_strided_gate(gate_score: torch.Tensor, kind: int) -> torch.Tensor:
    """Keep strided gate_score (e.g. slice inside qkv_latent) zero-copy when dim-stride == 1."""
    if kind in (0, 1):
        if gate_score.stride(-1) == 1:
            return gate_score
        return gate_score.contiguous()
    if gate_score.stride(-1) == 1:
        return gate_score
    return gate_score.contiguous()


def launch_strided_gate_fwd(
    y: torch.Tensor,
    gate_score: torch.Tensor,
    *,
    kind: int,
    activation: str,
) -> torch.Tensor:
    """Compute gated = y * act(gate_score) into contiguous [M, H*D] without copying strided inputs."""
    y_s = _norm_strided_y(y)
    g_s = _norm_strided_gate(gate_score, kind)
    B, T, H, D = y_s.shape
    M = B * T
    gated = torch.empty((M, H * D), device=y_s.device, dtype=y_s.dtype)
    block_d = 1 << (D - 1).bit_length()
    block_m = 8 if block_d <= 128 else 4
    grid = (triton.cdiv(M, block_m), H)
    _mla_gate_fwd_kernel[grid](
        y_s,
        g_s,
        gated,
        M,
        T,
        y_s.stride(0),
        y_s.stride(1),
        y_s.stride(2),
        g_s.stride(0),
        g_s.stride(1),
        g_s.stride(2),
        H=H,
        D=D,
        GATE_KIND=int(kind),
        NS_SIGMOID=(str(activation) == "ns_sigmoid"),
        BLOCK_M=block_m,
        BLOCK_D=block_d,
        num_warps=4,
    )
    return gated


def launch_strided_gate_fp8_fwd(
    y: torch.Tensor,
    gate_score: torch.Tensor,
    scale: torch.Tensor,
    amax_i32: torch.Tensor,
    *,
    kind: int,
    activation: str,
) -> torch.Tensor:
    """Compute gated = y * act(gate_score) -> rowwise E4M3 [M, H*D] + amax update on SM89+."""
    y_s = _norm_strided_y(y)
    g_s = _norm_strided_gate(gate_score, kind)
    B, T, H, D = y_s.shape
    M = B * T
    gated_e4m3 = torch.empty((M, H * D), device=y_s.device, dtype=torch.float8_e4m3fn)
    block_d = 1 << (D - 1).bit_length()
    block_m = 16 if block_d <= 128 else 8
    grid = (triton.cdiv(M, block_m), H)
    _mla_gate_fp8_fwd_kernel[grid](
        y_s,
        g_s,
        scale,
        amax_i32,
        gated_e4m3.view(torch.uint8),
        M,
        T,
        y_s.stride(0),
        y_s.stride(1),
        y_s.stride(2),
        g_s.stride(0),
        g_s.stride(1),
        g_s.stride(2),
        H=H,
        D=D,
        GATE_KIND=int(kind),
        NS_SIGMOID=(str(activation) == "ns_sigmoid"),
        BLOCK_M=block_m,
        BLOCK_D=block_d,
        num_warps=4,
    )
    return gated_e4m3


def launch_strided_gate_bwd(
    y: torch.Tensor,
    grad_gated: torch.Tensor,
    gate_score: torch.Tensor,
    *,
    kind: int,
    activation: str,
    grad_y_out: torch.Tensor | None = None,
    grad_gate_out: torch.Tensor | None = None,
    compute_delta: bool = False,
    fp8_scale: torch.Tensor | None = None,
    do_fp8_out: torch.Tensor | None = None,
    scale_do_out: torch.Tensor | None = None,
    delta_fp8_out: torch.Tensor | None = None,
    do_fp8_max_val: float = 28.0,
    emit_gated: bool = True,
) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Run strided single-pass gate backward with optional in-register Landmark Delta,
    optional direct scatter of grad_gate into a pre-allocated buffer (e.g. dqkv_latent),
    and optional SM89+ transposed FP8 E4M3 columnwise gated output [H*D, M] for o_proj wgrad.
    Returns (gated_2d_or_col_e4m3_or_None, grad_y, grad_gate, delta_or_None).
    """
    y_s = _norm_strided_y(y)
    g_s = _norm_strided_gate(gate_score, kind)
    B, T, H, D = y_s.shape
    M, K = B * T, H * D
    grad_gated_c = grad_gated.reshape(M, K).contiguous()
    block_d = 1 << (D - 1).bit_length()
    use_fp8_col = bool(emit_gated and fp8_scale is not None)
    if not emit_gated:
        gated = None
        gated_out_ptr = y_s  # dummy non-null pointer (never accessed when EMIT_GATED=False)
        o_scale_ptr = y_s
    elif use_fp8_col:
        gated = torch.empty((K, M), device=y_s.device, dtype=torch.float8_e4m3fn)
        gated_out_ptr = gated.view(torch.uint8)
        o_scale_ptr = fp8_scale
    else:
        gated = torch.empty((M, K), device=y_s.device, dtype=y_s.dtype)
        gated_out_ptr = gated
        o_scale_ptr = y_s  # dummy non-null pointer (never accessed when FP8_GATED_COL=False)
    if grad_y_out is None:
        grad_y_buf = torch.empty((B, T, H, D), device=y_s.device, dtype=y_s.dtype)
    else:
        grad_y_buf = grad_y_out

    direct_gg = grad_gate_out is not None and kind in (0, 2)
    if direct_gg:
        gg_buf = grad_gate_out
        assert gg_buf is not None
        s_gg_b, s_gg_t, s_gg_h = gg_buf.stride(0), gg_buf.stride(1), gg_buf.stride(2)
    else:
        if kind == 0:
            gg_buf = torch.empty((B, T, H, 1), device=y_s.device, dtype=gate_score.dtype)
            s_gg_b, s_gg_t, s_gg_h = gg_buf.stride(0), gg_buf.stride(1), gg_buf.stride(2)
        elif kind == 1:
            gg_buf = torch.empty((B, T, H, 1), device=y_s.device, dtype=torch.float32)
            s_gg_b, s_gg_t, s_gg_h = gg_buf.stride(0), gg_buf.stride(1), gg_buf.stride(2)
        elif kind == 2:
            gg_buf = torch.empty((B, T, H, D), device=y_s.device, dtype=gate_score.dtype)
            s_gg_b, s_gg_t, s_gg_h = gg_buf.stride(0), gg_buf.stride(1), gg_buf.stride(2)
        else:
            gg_buf = torch.empty((B, T, H, D), device=y_s.device, dtype=torch.float32)
            s_gg_b, s_gg_t, s_gg_h = gg_buf.stride(0), gg_buf.stride(1), gg_buf.stride(2)

    if compute_delta:
        delta_buf = torch.empty((B * H, T), device=y_s.device, dtype=torch.float32)
        delta_ptr = delta_buf
    else:
        delta_buf = None
        delta_ptr = y_s  # dummy non-null pointer (never accessed when COMPUTE_DELTA=False)

    emit_do_fp8 = do_fp8_out is not None and scale_do_out is not None
    do_fp8_ptr = do_fp8_out.view(torch.uint8) if emit_do_fp8 else y_s
    scale_do_ptr = scale_do_out if emit_do_fp8 else y_s
    delta_fp8_ptr = delta_fp8_out if (emit_do_fp8 and compute_delta and delta_fp8_out is not None) else y_s

    if use_fp8_col:
        block_m = 16 if block_d <= 128 else 8
    else:
        block_m = 8 if block_d <= 128 else 4
    grid = (triton.cdiv(M, block_m), H)
    _fused_gate_bwd_kernel[grid](
        y_s,
        grad_gated_c,
        g_s,
        gated_out_ptr,
        grad_y_buf,
        gg_buf,
        delta_ptr,
        o_scale_ptr,
        do_fp8_ptr,
        scale_do_ptr,
        delta_fp8_ptr,
        M,
        T,
        y_s.stride(0),
        y_s.stride(1),
        y_s.stride(2),
        g_s.stride(0),
        g_s.stride(1),
        g_s.stride(2),
        grad_y_buf.stride(0),
        grad_y_buf.stride(1),
        grad_y_buf.stride(2),
        s_gg_b,
        s_gg_t,
        s_gg_h,
        H=H,
        D=D,
        GATE_KIND=int(kind),
        NS_SIGMOID=(str(activation) == "ns_sigmoid"),
        COMPUTE_DELTA=bool(compute_delta),
        BLOCK_M=block_m,
        BLOCK_D=block_d,
        FP8_GATED_COL=bool(use_fp8_col),
        EMIT_DO_FP8=bool(emit_do_fp8),
        DO_FP8_MAX_VAL=float(do_fp8_max_val),
        EMIT_GATED=bool(emit_gated),
        num_warps=4,
    )
    _FUSED_GATE_STATS["bwd_triton_hits"] += 1
    if compute_delta:
        _FUSED_GATE_STATS["bwd_fused_delta_hits"] += 1
    if emit_do_fp8:
        _FUSED_GATE_STATS["bwd_fused_do_fp8_hits"] += 1

    if direct_gg:
        grad_gate = gg_buf
    elif kind == 0:
        grad_gate = gg_buf.view_as(gate_score)
    elif kind == 1:
        grad_gate = gg_buf.sum(dim=2, keepdim=True).view_as(gate_score).to(dtype=gate_score.dtype)
    elif kind == 2:
        grad_gate = gg_buf.view_as(gate_score)
    else:
        grad_gate = gg_buf.sum(dim=2, keepdim=True).view_as(gate_score).to(dtype=gate_score.dtype)

    return gated, grad_y_buf, grad_gate, delta_buf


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
    def forward(ctx, y, gate_score, weight, bias, n_heads, head_dim, gate_kind, activation, do_handoff=None):
        y_s = _norm_strided_y(y)
        g_s = _norm_strided_gate(gate_score, int(gate_kind))
        weight = weight.contiguous()
        B, T, H, D = y_s.shape
        M, K, N = B * T, H * D, weight.size(0)
        if H != int(n_heads) or D != int(head_dim) or weight.size(1) != K:
            raise RuntimeError(
                f"Fused gate-o shape mismatch: y={tuple(y.shape)}, weight={tuple(weight.shape)}, "
                f"expected H={n_heads},D={head_dim}"
            )
        mode = _resolve_gate_o_mode()
        if mode == "strided_cublas" and 0 < D <= 256 and M > 0:
            gated = launch_strided_gate_fwd(y_s, g_s, kind=int(gate_kind), activation=str(activation))
            out = torch.matmul(gated, weight.t())
            if bias is not None:
                out = out + bias
            _FUSED_GATE_STATS["fwd_strided_cublas_hits"] += 1
        else:
            out = torch.empty((M, N), device=y_s.device, dtype=y_s.dtype)
            bias_tensor = bias if bias is not None else weight.new_empty((1,))
            BM, BN, BK = 64, 64, 32
            grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)
            _fused_gate_linear_fwd_kernel[grid](
                y_s,
                g_s,
                weight,
                bias_tensor,
                out,
                M,
                T,
                y_s.stride(0),
                y_s.stride(1),
                y_s.stride(2),
                g_s.stride(0),
                g_s.stride(1),
                g_s.stride(2),
                N=N,
                K=K,
                H=H,
                D=D,
                GATE_KIND=int(gate_kind),
                NS_SIGMOID=(str(activation) == "ns_sigmoid"),
                HAS_BIAS=(bias is not None),
                BLOCK_M=BM,
                BLOCK_N=BN,
                BLOCK_K=BK,
                GROUP_M=8,
                num_warps=4,
                num_stages=2,
            )
            _FUSED_GATE_STATS["fwd_triton_gemm_hits"] += 1
        _FUSED_GATE_STATS["fwd_hits"] += 1
        # Save zero-copy strided views (no extra y/gate_score clones, no saved gated!)
        ctx.save_for_backward(y_s, g_s, weight)
        ctx.bias_present = bias is not None
        ctx.meta = (B, T, H, D, int(gate_kind), str(activation))
        ctx.do_handoff = do_handoff
        return out.view(B, T, N)

    @staticmethod
    def backward(ctx, grad_out):
        y_s, g_s, weight = ctx.saved_tensors
        B, T, H, D, kind, activation = ctx.meta
        M, K = B * T, H * D
        go = grad_out.reshape(M, -1).contiguous()
        grad_gated = torch.matmul(go, weight)

        if _HAS_TRITON and y_s.is_cuda and 0 < D <= 256 and M > 0:
            handoff = ctx.do_handoff
            want_delta = bool(handoff is not None and D == 64 and y_s.dtype == torch.bfloat16)
            do_max_val = float(handoff[0]) if (want_delta and len(handoff) >= 2) else 0.0
            want_do_fp8 = bool(want_delta and do_max_val > 0.0 and (T % 64) == 0)
            do_fp8_buf = (
                torch.empty((B, H, T, D), device=y_s.device, dtype=torch.uint8)
                if want_do_fp8
                else None
            )
            scale_do_buf = (
                torch.empty((B * H, T), device=y_s.device, dtype=torch.float32)
                if want_do_fp8
                else None
            )
            delta_fp8_buf = (
                torch.empty((B * H, T), device=y_s.device, dtype=torch.float32)
                if want_do_fp8
                else None
            )
            gated, grad_y, grad_gate, delta_buf = launch_strided_gate_bwd(
                y_s,
                grad_gated,
                g_s,
                kind=kind,
                activation=activation,
                compute_delta=want_delta,
                do_fp8_out=do_fp8_buf,
                scale_do_out=scale_do_buf,
                delta_fp8_out=delta_fp8_buf,
                do_fp8_max_val=(do_max_val if want_do_fp8 else 28.0),
            )
            if want_delta and handoff is not None:
                handoff[1] = (
                    grad_y.data_ptr(),
                    do_fp8_buf,
                    scale_do_buf,
                    delta_buf,
                    delta_fp8_buf,
                )
        else:
            _FUSED_GATE_STATS["bwd_fallback_hits"] += 1
            y2 = y_s.reshape(M, K).contiguous()
            gate, deriv = _expand_gate_torch(g_s, M, H, D, kind, activation, y_s.dtype)
            gated = y2 * gate
            grad_y = (grad_gated * gate).view(B, T, H, D)
            raw_grad_expanded = grad_gated * y2 * deriv
            if kind == 0:
                grad_gate = raw_grad_expanded.view(M, H, D).sum(dim=-1, keepdim=True)
            elif kind == 1:
                grad_gate = raw_grad_expanded.sum(dim=-1, keepdim=True).view(M, 1, 1)
            elif kind == 2:
                grad_gate = raw_grad_expanded.view(M, H, D)
            else:
                grad_gate = raw_grad_expanded.view(M, H, D).sum(dim=1, keepdim=True)
            grad_gate = grad_gate.view_as(g_s).to(dtype=g_s.dtype)

        grad_weight = torch.matmul(go.transpose(0, 1), gated).to(dtype=weight.dtype)
        grad_bias = go.sum(dim=0).to(dtype=grad_out.dtype) if ctx.bias_present else None
        return grad_y, grad_gate, grad_weight, grad_bias, None, None, None, None, None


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
    *,
    do_handoff: list[Any] | None = None,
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
        do_handoff,
    )


class _StridedGateFunc(torch.autograd.Function):
    """Zero-copy strided SDPA gate autograd wrapper for TE FP8 o_proj modules."""

    @staticmethod
    def forward(ctx, y, gate_score, gate_kind: int, activation: str, do_handoff=None):
        y_s = _norm_strided_y(y)
        g_s = _norm_strided_gate(gate_score, int(gate_kind))
        gated_2d = launch_strided_gate_fwd(
            y_s, g_s, kind=int(gate_kind), activation=str(activation)
        )
        ctx.save_for_backward(y_s, g_s)
        ctx.meta = (int(gate_kind), str(activation))
        ctx.do_handoff = do_handoff
        return gated_2d

    @staticmethod
    def backward(ctx, grad_gated):
        if grad_gated is None:
            return None, None, None, None, None
        y_s, g_s = ctx.saved_tensors
        kind, activation = ctx.meta
        B, T, H, D = y_s.shape
        handoff = ctx.do_handoff
        want_delta = bool(handoff is not None and D == 64 and y_s.is_cuda and y_s.dtype == torch.bfloat16)
        do_max_val = float(handoff[0]) if (want_delta and len(handoff) >= 2) else 0.0
        want_do_fp8 = bool(want_delta and do_max_val > 0.0 and (T % 64) == 0)
        do_fp8_buf = (
            torch.empty((B, H, T, D), device=y_s.device, dtype=torch.uint8)
            if want_do_fp8
            else None
        )
        scale_do_buf = (
            torch.empty((B * H, T), device=y_s.device, dtype=torch.float32)
            if want_do_fp8
            else None
        )
        delta_fp8_buf = (
            torch.empty((B * H, T), device=y_s.device, dtype=torch.float32)
            if want_do_fp8
            else None
        )
        _, grad_y, grad_gate, delta_buf = launch_strided_gate_bwd(
            y_s,
            grad_gated,
            g_s,
            kind=kind,
            activation=activation,
            compute_delta=want_delta,
            do_fp8_out=do_fp8_buf,
            scale_do_out=scale_do_buf,
            delta_fp8_out=delta_fp8_buf,
            do_fp8_max_val=(do_max_val if want_do_fp8 else 28.0),
            emit_gated=False,
        )
        if want_delta and handoff is not None:
            handoff[1] = (
                grad_y.data_ptr(),
                do_fp8_buf,
                scale_do_buf,
                delta_buf,
                delta_fp8_buf,
            )
        return grad_y, grad_gate, None, None, None


def _can_use_fused_gate_te_fp8_linear(y: torch.Tensor, o_proj: Any) -> bool:
    from speed.fp8.modules import is_te_linear, is_te_padded_linear
    from speed.fp8.runtime import USE_TE, is_fp8_runtime_enabled
    from speed.fp8.te_compat import (
        TE_HELPERS_OK,
        _te_FP8GlobalStateManager,
        _te_QuantizedTensor,
        _te_is_cpu_offload_enabled,
        _te_is_graph_capturing,
    )

    if not (_HAS_TRITON and USE_TE and TE_HELPERS_OK):
        return False
    if not (is_te_linear(o_proj) and not is_te_padded_linear(o_proj)):
        return False
    if not getattr(o_proj, "training", False) or not torch.is_grad_enabled():
        return False
    if hasattr(torch, "compiler") and torch.compiler.is_compiling():
        return False
    if not is_fp8_runtime_enabled() or _te_FP8GlobalStateManager is None or not _te_FP8GlobalStateManager.is_fp8_enabled():
        return False
    if _te_FP8GlobalStateManager.is_fp8_calibration() or _te_is_cpu_offload_enabled():
        return False
    if _te_is_graph_capturing() or _te_FP8GlobalStateManager.fp8_graph_capturing():
        return False
    recipe = _te_FP8GlobalStateManager.get_fp8_recipe()
    if recipe is None or not recipe.delayed():
        return False
    if not y.is_cuda or y.dtype != torch.bfloat16 or y.ndim != 4:
        return False
    if torch.cuda.get_device_capability(y.device) < (8, 9):
        return False
    raw_bias = getattr(o_proj, "bias", None)
    has_bias = bool(getattr(o_proj, "use_bias", False)) or (isinstance(raw_bias, torch.Tensor) and raw_bias.numel() > 0)
    if has_bias or bool(getattr(o_proj, "return_bias", False)):
        return False
    if int(getattr(o_proj, "tp_size", 1)) != 1 or bool(getattr(o_proj, "sequence_parallel", False)):
        return False
    if bool(getattr(o_proj, "fuse_wgrad_accumulation", False)):
        return False
    wgrad_store = getattr(o_proj, "wgrad_store", None)
    if wgrad_store is not None and wgrad_store.delay_wgrad_compute():
        return False
    w = getattr(o_proj, "weight", None)
    if w is None or (_te_QuantizedTensor is not None and isinstance(w, _te_QuantizedTensor)):
        return False
    B, T, H, D = y.shape
    M, K, N = B * T, H * D, int(getattr(o_proj, "out_features", 0))
    if int(getattr(o_proj, "in_features", 0)) != K:
        return False
    if M <= 0 or (M % 16) != 0 or (K % 16) != 0 or N <= 0 or (N % 16) != 0 or D > 256:
        return False
    return True


class _FusedStridedGateTEFP8LinearFunc(torch.autograd.Function):
    """Fused strided gate + SM89+ TE DelayedScaling FP8 o_proj (zero BF16 gated_2d)."""

    @staticmethod
    def forward(ctx, y: torch.Tensor, gate_score: torch.Tensor, weight: torch.Tensor, non_tensor_args: tuple[Any, ...]):
        from speed.fp8.te_compat import (
            _get_te_quantized_weight,
            _te_FP8GlobalStateManager,
            _te_acc_fprop,
            _te_cast_if_needed,
            _te_clear_tensor_data,
            _te_general_gemm,
            _te_in_recompute_phase,
            _te_is_recompute_enabled,
            _te_prepare_for_saving,
            _te_requires_grad,
            _wrap_fp8_storage,
        )

        (
            o_proj,
            is_first_microbatch,
            is_grad_enabled,
            activation_dtype,
            o_in_q,
            o_w_q,
            o_go_q,
            recipe,
            gate_kind,
            activation,
            do_handoff,
        ) = non_tensor_args

        if ctx is not None:
            ctx.set_materialize_grads(False)

        y_s = _norm_strided_y(y)
        g_s = _norm_strided_gate(gate_score, int(gate_kind))
        B, T, H, D = y_s.shape
        N = int(o_proj.out_features)
        req_y = bool(is_grad_enabled and y.requires_grad)
        req_g = bool(is_grad_enabled and gate_score.requires_grad)
        req_w = bool(is_grad_enabled and weight.requires_grad)

        from speed.fp8.scale_inv_cache import get_cached_fp8_scale_and_inv

        o_in_q.set_usage(rowwise=True, columnwise=False)
        o_in_scale_saved, o_in_scale_inv = get_cached_fp8_scale_and_inv(o_in_q.scale, phase="fwd")
        gated_e4m3 = launch_strided_gate_fp8_fwd(
            y_s,
            g_s,
            o_in_q.scale,
            o_in_q.amax.view(torch.int32),
            kind=int(gate_kind),
            activation=str(activation),
        )
        gated_fp8 = _wrap_fp8_storage(gated_e4m3, None, o_in_q, o_in_scale_inv, o_in_q.dtype)

        w_colwise = bool(
            (is_grad_enabled and (req_y or req_g))
            or (_te_is_recompute_enabled() and not _te_in_recompute_phase())
        )
        w_o_fp8 = _get_te_quantized_weight(
            o_proj,
            weight,
            o_w_q,
            is_first_microbatch=is_first_microbatch,
            skip_fp8_weight_update=None,
            columnwise_usage=w_colwise,
            activation_dtype=activation_dtype,
        )

        fprop_split_acc = (
            recipe.fp8_gemm_fprop.use_split_accumulator
            if hasattr(recipe, "fp8_gemm_fprop")
            else _te_acc_fprop
        )
        out_2d, *_ = _te_general_gemm(
            w_o_fp8,
            gated_fp8,
            out_dtype=activation_dtype,
            use_split_accumulator=fprop_split_acc,
        )
        _te_clear_tensor_data(gated_fp8)
        del gated_fp8, gated_e4m3

        from .kernels_bshd import _WAVE24_MLA_STATS

        _WAVE24_MLA_STATS["fp8_gate_fwd_hits"] += 1
        _FUSED_GATE_STATS["fwd_hits"] += 1

        if is_grad_enabled and ctx is not None:
            saved_w = w_o_fp8 if (req_y or req_g) else None
            tensors_to_save, tensor_objects = _te_prepare_for_saving(
                y_s,
                g_s,
                o_in_scale_saved,
                o_in_scale_inv,
                saved_w,
            )
            ctx.save_for_backward(*tensors_to_save)
            ctx.tensor_objects = tensor_objects
            ctx.meta = (B, T, H, D, N, int(gate_kind), str(activation), req_y, req_g, req_w)
            ctx.y_dtype = y.dtype
            ctx.w_dtype = weight.dtype
            ctx.activation_dtype = activation_dtype
            ctx.weight_param = weight
            ctx.quantizers = (o_in_q, o_go_q)
            ctx.recipe = recipe
            ctx.do_handoff = do_handoff

            ctx.reduce_and_update_bwd_fp8_tensors = False
            if _te_requires_grad(y, gate_score, weight):
                _first = _te_FP8GlobalStateManager.IS_FIRST_FP8_MODULE
                ctx.reduce_and_update_bwd_fp8_tensors = _te_FP8GlobalStateManager.is_first_fp8_module()
                if _te_in_recompute_phase():
                    _te_FP8GlobalStateManager.IS_FIRST_FP8_MODULE = _first

        return _te_cast_if_needed(out_2d, y.dtype).view(B, T, N)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor | None):
        from speed.fp8.compressed_mlp import te_gemm_wgrad_inplace_or_return
        from speed.fp8.te_compat import (
            _quantize_te_grad,
            _te_FP8GlobalStateManager,
            _te_QuantizedTensorStorage,
            _te_acc_dgrad,
            _te_acc_wgrad,
            _te_cast_if_needed,
            _te_general_gemm,
            _te_is_graph_capturing,
            _te_restore_from_saved,
            _wrap_fp8_storage,
        )

        y_s, g_s, o_in_scale, o_in_scale_inv, w_o_fp8 = _te_restore_from_saved(
            ctx.tensor_objects, ctx.saved_tensors
        )
        ctx.tensor_objects = None
        if grad_out is None:
            return None, None, None, None

        B, T, H, D, N, kind, activation, req_y, req_g, req_w = ctx.meta
        M = B * T
        o_in_q, o_go_q = ctx.quantizers
        recipe = ctx.recipe
        act_dtype = ctx.activation_dtype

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

        grad_y = None
        grad_gate = None
        dw_ret = None
        if req_y or req_g or req_w:
            go = _te_cast_if_needed(grad_out.reshape(M, N), act_dtype).contiguous()
            go_fp8 = _quantize_te_grad(go, o_go_q, need_wgrad=req_w)

            if req_y or req_g:
                if isinstance(go_fp8, _te_QuantizedTensorStorage):
                    go_fp8.update_usage(rowwise_usage=True)
                if isinstance(w_o_fp8, _te_QuantizedTensorStorage):
                    w_o_fp8.update_usage(columnwise_usage=True)
                grad_gated, *_ = _te_general_gemm(
                    w_o_fp8,
                    go_fp8,
                    layout="NN",
                    grad=True,
                    out_dtype=act_dtype,
                    use_split_accumulator=dgrad_split_acc,
                )
            else:
                grad_gated = torch.zeros((M, H * D), device=y_s.device, dtype=act_dtype)

            handoff = getattr(ctx, "do_handoff", None)
            want_delta = bool(handoff is not None and req_y and D == 64 and y_s.dtype == torch.bfloat16)
            do_max_val = float(handoff[0]) if (want_delta and len(handoff) >= 2) else 0.0
            want_do_fp8 = bool(want_delta and do_max_val > 0.0 and (T % 64) == 0)
            do_fp8_buf = (
                torch.empty((B, H, T, D), device=y_s.device, dtype=torch.uint8)
                if want_do_fp8
                else None
            )
            scale_do_buf = (
                torch.empty((B * H, T), device=y_s.device, dtype=torch.float32)
                if want_do_fp8
                else None
            )
            delta_fp8_buf = (
                torch.empty((B * H, T), device=y_s.device, dtype=torch.float32)
                if want_do_fp8
                else None
            )

            gated_col_e4m3, gy_buf, gg_buf, delta_buf = launch_strided_gate_bwd(
                y_s,
                grad_gated,
                g_s,
                kind=kind,
                activation=activation,
                compute_delta=want_delta,
                fp8_scale=(o_in_scale if req_w else None),
                do_fp8_out=do_fp8_buf,
                scale_do_out=scale_do_buf,
                delta_fp8_out=delta_fp8_buf,
                do_fp8_max_val=(do_max_val if want_do_fp8 else 28.0),
                emit_gated=req_w,
            )
            if want_delta and handoff is not None:
                handoff[1] = (
                    gy_buf.data_ptr(),
                    do_fp8_buf,
                    scale_do_buf,
                    delta_buf,
                    delta_fp8_buf,
                )
            if req_y:
                grad_y = gy_buf
            if req_g:
                grad_gate = gg_buf
            if req_w:
                assert gated_col_e4m3 is not None
                from .kernels_bshd import _WAVE24_MLA_STATS

                _WAVE24_MLA_STATS["fp8_gate_bwd_col_hits"] += 1
                gated_col_wrap = _wrap_fp8_storage(
                    None, gated_col_e4m3, o_in_q, o_in_scale_inv, o_in_q.dtype
                )
                if isinstance(go_fp8, _te_QuantizedTensorStorage):
                    go_fp8.update_usage(columnwise_usage=True)
                dw_ret = te_gemm_wgrad_inplace_or_return(
                    gated_col_wrap,
                    go_fp8,
                    ctx.weight_param,
                    act_dtype=act_dtype,
                    w_dtype=ctx.w_dtype,
                    split_acc=wgrad_split_acc,
                )

        if ctx.reduce_and_update_bwd_fp8_tensors and not _te_is_graph_capturing():
            _te_FP8GlobalStateManager.reduce_and_update_fp8_tensors(forward=False)

        return grad_y, grad_gate, dw_ret, None


def _run_fused_gate_te_fp8_linear(
    y: torch.Tensor,
    gate_score: torch.Tensor,
    o_proj: Any,
    *,
    kind: int,
    activation: str,
    do_handoff: list[Any] | None = None,
) -> torch.Tensor:
    from speed.fp8.runtime import get_te_first_microbatch
    from speed.fp8.te_compat import _te_FP8GlobalStateManager, _te_is_custom

    is_grad_enabled = torch.is_grad_enabled()
    first_mb = get_te_first_microbatch() if o_proj.training else None
    B, T, H, D = y.shape
    dummy_in = y.reshape(B * T, H * D) if y.is_contiguous() else y
    with o_proj.prepare_forward(dummy_in, allow_non_contiguous=True):
        inp_q, w_q, _, _, _, go_q = o_proj._get_quantizers(False, False, is_grad_enabled)
        if (
            inp_q is None
            or w_q is None
            or (is_grad_enabled and go_q is None)
            or _te_is_custom(inp_q)
            or _te_is_custom(w_q)
            or (go_q is not None and _te_is_custom(go_q))
        ):
            gated_2d = _StridedGateFunc.apply(y, gate_score, int(kind), str(activation), do_handoff)
            return o_proj(gated_2d.view(B, T, H * D))
        recipe = _te_FP8GlobalStateManager.get_fp8_recipe()
        non_tensor_args = (
            o_proj,
            first_mb,
            is_grad_enabled,
            o_proj.activation_dtype,
            inp_q,
            w_q,
            go_q,
            recipe,
            int(kind),
            str(activation),
            do_handoff,
        )
        return _FusedStridedGateTEFP8LinearFunc.apply(y, gate_score, o_proj.weight, non_tensor_args)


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
    do_handoff: list[Any] | None = None,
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
            do_handoff=do_handoff,
        )
    if (
        gate_score is not None
        and _HAS_TRITON
        and y.is_cuda
        and y.dtype == torch.bfloat16
        and 0 < int(v_head_dim) <= 256
    ):
        from speed.fp8.modules import is_te_linear

        if is_te_linear(o_proj):
            B, T, _, _ = y.shape
            kind = _gate_kind(granularity, head_specific)
            if _can_use_fused_gate_te_fp8_linear(y, o_proj):
                return _run_fused_gate_te_fp8_linear(
                    y,
                    gate_score,
                    o_proj,
                    kind=int(kind),
                    activation=str(activation),
                    do_handoff=do_handoff,
                )
            gated_2d = _StridedGateFunc.apply(y, gate_score, int(kind), str(activation), do_handoff)
            return o_proj(gated_2d.view(B, T, int(n_head) * int(v_head_dim)))
    y = apply_sdpa_output_gate(
        y,
        gate_score,
        n_head=n_head,
        v_head_dim=v_head_dim,
        activation=activation,
    )
    B, T, _, _ = y.shape
    return o_proj(y.contiguous().view(B, T, int(n_head) * int(v_head_dim)))
