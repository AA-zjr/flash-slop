"""Wave 4+6 zero-copy BSHD/hybrid fused NoPE-Landmark MLA pipeline.

Eliminates:
- All [B,T,H,D] <-> [B,H,T,D] QKV packing/transpose copies (_mla_pack_qkv_heads_{fwd,bwd})
- All split-slice .contiguous() copies (q_latent, kv_latent, k_rope, gate_score, y, do)
- All backward CatArrayBatchedCopy reassembly of dqkv_latent (pre-allocated in-place buffer)
- Separate _remote_sparse_merge_fwd_kernel & _remote_sparse_dq_kernel HBM round-trips
  (fused single-pass local + remote Fwd and dQ at num_warps=4 with tl.math.exp2)
- Separate _delta_kernel (fused in-register into _fused_gate_bwd_kernel)
- Separate q_a_layernorm / kv_a_layernorm fwd/bwd + reduce/cast tails (dual RMSNorm + dk_rope)
- W=8 cross-warp SMEM reduction bottleneck in _dkdv_kernel (W=4 + Head-Grouped L2 swizzle)
- Redundant 48K unrouted prefix expansion (true-skip active_block_mask)

Wave 6 MLA kernel upgrades:
- 2D tiled _mla_pack_k_bhtd_fwd_kernel (40 regs vs 80 regs, 2x occ, zero div/mod)
- Single FlashAttention-2 LSE_log2 buffer replacing (L, M) (-50% LSE VRAM/HBM)
- 3-CTA/SM _mla_landmark_bshd_fwd_kernel (preload V + maxnreg=168 -> 165-166 regs, 0 spills, 24 KiB SMEM)
- Zero-cost contiguous do_bhtd written directly by _fused_gate_bwd_kernel (0 extra launches/bytes)
- FFMA logit scaling + pdp=p*dp reuse + direct pre-transposed v_t/kt + S=3 dQ (48 KiB SMEM, 0 spills)
- Hoisted dp=do@vt + pdp reuse in _mla_landmark_bshd_dkdv_kernel (255 -> 223 regs, 0 spills)

Supports ALL 4 MLA SDPA-output gate kinds (elementwise & headwise, head-specific & shared),
both sigmoid & ns_sigmoid activations, both local-only and block-sparse remote logical chunks,
with 100% unchanged NativeMLASelfAttention state_dict and fail-closed hit/fallback counters.
"""

from __future__ import annotations

import contextlib
import math
import os
from typing import Any

import torch
import torch.nn as nn

from speed.landmark.mla_prefix import expand_mla_k_only, expand_mla_prefix
from speed.landmark.triton_split import (
    _resolve_dkdv_default_cfg,
    _resolve_dkdv_hoist_dp,
)

from .gating import (
    _gate_kind,
    _resolve_gate_o_mode,
    _fused_gate_linear_fwd_kernel,
    launch_strided_gate_bwd,
    launch_strided_gate_fp8_fwd,
    launch_strided_gate_fwd,
)
from .native import NativeMLASelfAttention
from .sparse_landmark import (
    _effective_remote_top_m,
    _hisa_token_prune_active,
    _retain_detached_compressed_mla_tail,
)

_HAS_TRITON = True
try:
    import triton
    import triton.language as tl
except ImportError:
    _HAS_TRITON = False
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]

try:
    from speed.fp8.runtime import (
        USE_TE as _USE_TE,
        get_te_first_microbatch as _get_te_first_microbatch,
        is_fp8_runtime_enabled as _is_fp8_runtime_enabled,
    )
    from speed.fp8.modules import (
        _FUSED_FRONTEND_HELPERS_OK as _TE_MLA_HELPERS_OK,
        _get_te_quantized_weight,
        _quantize_te_grad,
        _te_FP8GlobalStateManager,
        _te_QuantizedTensor,
        _te_QuantizedTensorStorage,
        _te_acc_dgrad,
        _te_acc_fprop,
        _te_acc_wgrad,
        _te_cast_if_needed,
        _te_clear_tensor_data,
        _te_general_gemm,
        _te_in_recompute_phase,
        _te_is_cpu_offload_enabled,
        _te_is_custom,
        _te_is_graph_capturing,
        _te_is_recompute_enabled,
        _te_prepare_for_saving,
        _te_requires_grad,
        _te_restore_from_saved,
        _te_tex,
        is_te_linear,
        is_te_padded_linear,
    )
    from speed.fp8.compressed_mlp import (
        _wrap_fp8_storage,
        gdn2_frontend_rmsnorm_bwd,
        gdn2_frontend_rmsnorm_fp8_fwd,
        te_gemm_wgrad_inplace_or_return,
    )
    try:
        from speed.fp8.compressed_mlp import _e4m3_transpose_2d_kernel
    except ImportError:
        _e4m3_transpose_2d_kernel = None  # type: ignore[assignment]
except Exception:
    _USE_TE = False
    _TE_MLA_HELPERS_OK = False
    _get_te_first_microbatch = lambda: None  # type: ignore[assignment]
    _is_fp8_runtime_enabled = lambda: False  # type: ignore[assignment]
    _get_te_quantized_weight = None
    _quantize_te_grad = None
    _te_FP8GlobalStateManager = None
    _te_QuantizedTensor = None
    _te_QuantizedTensorStorage = None
    _te_acc_dgrad = False
    _te_acc_fprop = False
    _te_acc_wgrad = False
    _te_cast_if_needed = None
    _te_clear_tensor_data = None
    _te_general_gemm = None
    _te_in_recompute_phase = None
    _te_is_cpu_offload_enabled = None
    _te_is_custom = None
    _te_is_graph_capturing = None
    _te_is_recompute_enabled = None
    _te_prepare_for_saving = None
    _te_requires_grad = None
    _te_restore_from_saved = None
    _te_tex = None
    is_te_linear = lambda _m: False  # type: ignore[assignment]
    is_te_padded_linear = lambda _m: False  # type: ignore[assignment]
    _wrap_fp8_storage = None
    gdn2_frontend_rmsnorm_bwd = None
    gdn2_frontend_rmsnorm_fp8_fwd = None
    te_gemm_wgrad_inplace_or_return = None
    _e4m3_transpose_2d_kernel = None  # type: ignore[assignment]


_MLA_PIPELINE_STATS: dict[str, Any] = {
    "local_fused_hits": 0,
    "remote_fused_hits": 0,
    "fallback_hits": 0,
    "last_fallback_reason": None,
    "prefix_cached_hits": 0,
    "prefix_recompute_hits": 0,
    "active_block_skip_calls": 0,
    "lse_log2_hits": 0,
    "free_do_bhtd_hits": 0,
    "fwd_3cta_hits": 0,
    "dkdv_qt64_hits": 0,
    "dkdv_hoist_dp_hits": 0,
}

_WAVE24_MLA_STATS: dict[str, Any] = {
    "fp8_fused_fwd_hits": 0,
    "fp8_fused_bwd_hits": 0,
    "fp8_in_norm_fwd_hits": 0,
    "fp8_in_norm_bwd_hits": 0,
    "bf16_in_norm_fwd_hits": 0,
    "bf16_in_norm_bwd_hits": 0,
    "fp8_dual_norm_fwd_hits": 0,
    "fp8_gate_fwd_hits": 0,
    "fp8_gate_bwd_col_hits": 0,
    "slim_act_hits": 0,
    "k_remat_bwd_hits": 0,
    "fused_remote_topk_hits": 0,
    "padded_qkv_a_hits": 0,
    "fp8_fallback_hits": 0,
    "last_fallback_reason": None,
}


def _resolve_mla_fp8_fused_pipeline() -> str:
    raw = os.environ.get("MLA_FP8_FUSED_PIPELINE", "auto").strip().lower()
    if raw not in ("auto", "0", "1"):
        raise RuntimeError(f"MLA_FP8_FUSED_PIPELINE must be auto|0|1, got {raw!r}")
    return raw


def _resolve_mla_require_fp8_fused_pipeline() -> bool:
    raw = os.environ.get("MLA_REQUIRE_FP8_FUSED_PIPELINE", "0").strip().lower()
    if raw not in ("0", "1"):
        raise RuntimeError(f"MLA_REQUIRE_FP8_FUSED_PIPELINE must be 0|1, got {raw!r}")
    return raw == "1"


def _resolve_mla_fuse_in_norm_policy() -> str:
    raw = os.environ.get("MLA_FUSE_IN_NORM", "auto").strip().lower()
    if raw not in ("auto", "0", "1"):
        raise RuntimeError(f"MLA_FUSE_IN_NORM must be auto|0|1, got {raw!r}")
    return raw


def _resolve_mla_slim_saved_act() -> bool:
    raw = os.environ.get("MLA_SLIM_SAVED_ACT", "auto").strip().lower()
    if raw not in ("auto", "0", "1"):
        raise RuntimeError(f"MLA_SLIM_SAVED_ACT must be auto|0|1, got {raw!r}")
    return raw != "0"


def get_mla_pipeline_stats(reset: bool = False) -> dict[str, Any]:
    stats = dict(_MLA_PIPELINE_STATS)
    if reset:
        for k in list(_MLA_PIPELINE_STATS):
            _MLA_PIPELINE_STATS[k] = None if k == "last_fallback_reason" else 0
    return stats


def get_wave24_mla_stats(reset: bool = False) -> dict[str, Any]:
    stats = dict(_WAVE24_MLA_STATS)
    if reset:
        for k in list(_WAVE24_MLA_STATS):
            _WAVE24_MLA_STATS[k] = None if k == "last_fallback_reason" else 0
    return stats


def _record_fallback(reason: str) -> None:
    _MLA_PIPELINE_STATS["fallback_hits"] += 1
    _MLA_PIPELINE_STATS["last_fallback_reason"] = reason
    _WAVE24_MLA_STATS["fp8_fallback_hits"] += 1
    _WAVE24_MLA_STATS["last_fallback_reason"] = reason
    if os.environ.get("MLA_REQUIRE_FUSED", "0") == "1":
        raise RuntimeError(f"MLA_REQUIRE_FUSED=1 but fused BSHD pipeline bypassed: {reason}")
    if _resolve_mla_require_fp8_fused_pipeline():
        raise RuntimeError(
            f"MLA_REQUIRE_FP8_FUSED_PIPELINE=1 but FP8 fused MLA pipeline bypassed: {reason}"
        )


def _check_ok(res: Any) -> bool:
    return bool(res[0]) if isinstance(res, tuple) else bool(res)


def _get_remote_router_api():
    try:
        from speed.mla.remote_router_triton import (
            can_use_fused_remote_topk,
            launch_fused_remote_topk_and_active_mask,
        )

        return (can_use_fused_remote_topk, launch_fused_remote_topk_and_active_mask)
    except Exception:
        return None


def _get_in_norm_from_holder(attn: NativeMLASelfAttention) -> nn.Module | None:
    holder = getattr(attn, "_in_norm_holder", None)
    if isinstance(holder, tuple) and len(holder) == 1 and holder[0] is not None:
        return holder[0]
    return None


def _transpose_e4m3_2d(src_u8: torch.Tensor) -> torch.Tensor:
    """Coalesced 2D 1-byte E4M3 transpose [M, N] -> [N, M] (immune to TE fp8_transpose GIL bug)."""
    if not _HAS_TRITON or _e4m3_transpose_2d_kernel is None:
        raise RuntimeError("_transpose_e4m3_2d requires Triton and _e4m3_transpose_2d_kernel")
    M, N = int(src_u8.shape[0]), int(src_u8.shape[1])
    dst = torch.empty((N, M), device=src_u8.device, dtype=torch.float8_e4m3fn)
    _e4m3_transpose_2d_kernel[(triton.cdiv(M, 64), triton.cdiv(N, 64))](
        src_u8,
        dst.view(torch.uint8),
        M,
        N=N,
        BM=64,
        BN=64,
        num_warps=4,
        num_stages=1,
    )
    return dst


if _HAS_TRITON:

    # -----------------------------------------------------------------------
    # 0. Fused BF16 Input RMSNorm (when ln_1 is fused with BF16 qkv_a_proj)
    # -----------------------------------------------------------------------

    @triton.jit(do_not_specialize=["n_rows"])
    def _mla_rmsnorm_bf16_fwd_kernel(
        x_ptr,
        ln_w_ptr,
        y_bf16_ptr,
        rstd_ptr,
        n_rows,
        n_cols: tl.constexpr,
        eps: tl.constexpr,
        GROUP_M: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Grouped single-pass RMSNorm matching TE 1/sqrt -> (BF16, rstd)."""
        pid = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_C)
        mask = offs < n_cols
        w = tl.load(ln_w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        row_begin = pid * GROUP_M
        for r in range(0, GROUP_M):
            row = row_begin + r
            if row < n_rows:
                base = row * n_cols
                xf = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
                rstd = 1.0 / tl.sqrt(tl.sum(xf * xf, axis=0) / n_cols + eps)
                tl.store(rstd_ptr + row, rstd)
                y_bf16 = (xf * rstd * w).to(y_bf16_ptr.dtype.element_ty)
                tl.store(y_bf16_ptr + base + offs, y_bf16, mask=mask)

    @triton.jit(do_not_specialize=["n_rows"])
    def _mla_recompute_rmsnorm_bf16_kernel(
        x_ptr,
        ln_w_ptr,
        rstd_ptr,
        y_bf16_ptr,
        n_rows,
        n_cols: tl.constexpr,
        GROUP_M: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Bit-exact recompute of y_bf16 = (x * rstd * w).to(bf16) from saved (x, w, rstd)."""
        pid = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_C)
        mask = offs < n_cols
        w = tl.load(ln_w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        row_begin = pid * GROUP_M
        for r in range(0, GROUP_M):
            row = row_begin + r
            if row < n_rows:
                base = row * n_cols
                xf = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
                rstd = tl.load(rstd_ptr + row).to(tl.float32)
                y_bf16 = (xf * rstd * w).to(y_bf16_ptr.dtype.element_ty)
                tl.store(y_bf16_ptr + base + offs, y_bf16, mask=mask)

    # -----------------------------------------------------------------------
    # 1. Fused Strided Dual-RMSNorm Fwd (BF16 & SM89+ FP8) & Dual-RMSNorm + dK_rope Bwd
    # -----------------------------------------------------------------------

    @triton.jit(do_not_specialize=["M"])
    def _mla_dual_rmsnorm_fp8_fwd_kernel(
        A,
        WQ,
        WK,
        SCALE_Q,
        AMAX_Q_I32,
        SCALE_KV,
        AMAX_KV_I32,
        Q_e4m3,
        KV_e4m3,
        KV_bf16_out,
        RS,
        M,
        R: tl.constexpr,
        L: tl.constexpr,
        EPS: tl.constexpr,
        GROUP_M: tl.constexpr,
        BR: tl.constexpr,
        SAVE_KV_BF16: tl.constexpr,
    ):
        """SM89+ strided Dual-RMSNorm -> rowwise E4M3 + DelayedScaling amax + optional BF16 kv_out."""
        pid = tl.program_id(0).to(tl.int64)
        which = tl.program_id(1)
        cols = tl.arange(0, BR)
        m_c = cols < R
        if which == 0:
            w = tl.load(WQ + cols, mask=m_c, other=0.0).to(tl.float32)
            scale = tl.load(SCALE_Q).to(tl.float32)
            out_e4m3_ptr = Q_e4m3
            amax_ptr = AMAX_Q_I32
        else:
            w = tl.load(WK + cols, mask=m_c, other=0.0).to(tl.float32)
            scale = tl.load(SCALE_KV).to(tl.float32)
            out_e4m3_ptr = KV_e4m3
            amax_ptr = AMAX_KV_I32

        cta_amax = 0.0
        row_begin = pid * GROUP_M
        for r in range(0, GROUP_M):
            row = row_begin + r
            if row < M:
                xf = tl.load(A + row * L + which * R + cols, mask=m_c, other=0.0).to(tl.float32)
                rstd = 1.0 / tl.sqrt(tl.sum(xf * xf, axis=0) / R + EPS)
                tl.store(RS + which * M + row, rstd)
                y_bf16 = (xf * rstd * w).to(A.dtype.element_ty)
                if SAVE_KV_BF16 and which == 1:
                    tl.store(KV_bf16_out + row * R + cols, y_bf16, mask=m_c)
                y_b = y_bf16.to(tl.float32)
                row_amax = tl.max(tl.where(m_c, tl.abs(y_b), 0.0), axis=0)
                cta_amax = tl.maximum(cta_amax, row_amax)
                yq_u32 = tl.inline_asm_elementwise(
                    asm="{ .reg .b16 tmp; cvt.rn.satfinite.e4m3x2.f32 tmp, $1, $1; cvt.u32.u16 $0, tmp; }",
                    constraints="=r,f",
                    args=[y_b * scale],
                    dtype=tl.int32,
                    is_pure=True,
                    pack=1,
                )
                tl.store(out_e4m3_ptr + row * R + cols, yq_u32.to(tl.uint8), mask=m_c)

        amax_i32 = cta_amax.to(tl.int32, bitcast=True)
        if amax_i32 > tl.load(amax_ptr, cache_modifier=".cg"):
            tl.atomic_max(amax_ptr, amax_i32)

    @triton.jit(do_not_specialize=["M"])
    def _mla_dual_rmsnorm_fwd_kernel(
        A,
        WQ,
        WK,
        Q_out,
        K_out,
        RS,
        M,
        R: tl.constexpr,
        L: tl.constexpr,
        EPS: tl.constexpr,
        BM: tl.constexpr,
        BR: tl.constexpr,
    ):
        """Read q_latent (A[:, :R]) and kv_latent (A[:, R:2R]) directly via stride L."""
        rows = tl.program_id(0).to(tl.int64) * BM + tl.arange(0, BM)
        which = tl.program_id(1)
        cols = tl.arange(0, BR)
        m_r = rows < M
        m_c = cols < R
        m_rc = m_r[:, None] & m_c[None, :]
        x = tl.load(
            A + rows[:, None] * L + which * R + cols[None, :],
            mask=m_rc,
            other=0.0,
        ).to(tl.float32)
        if which == 0:
            w = tl.load(WQ + cols, mask=m_c, other=0.0).to(tl.float32)
            out_ptr = Q_out
        else:
            w = tl.load(WK + cols, mask=m_c, other=0.0).to(tl.float32)
            out_ptr = K_out
        rs = tl.rsqrt(tl.sum(x * x, axis=1) / R + EPS)
        y = (x * rs[:, None] * w[None, :]).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + rows[:, None] * R + cols[None, :], y, mask=m_rc)
        tl.store(RS + which * M + rows, rs, mask=m_r)

    @triton.jit(do_not_specialize=["M", "T"])
    def _mla_dual_rmsnorm_krope_bwd_kernel(
        A,
        WQ,
        WK,
        GQ,
        GK,
        RS,
        DKR_PARTIAL,
        GA,
        PW,
        M,
        T,
        H: tl.constexpr,
        R: tl.constexpr,
        L: tl.constexpr,
        GROUP_M: tl.constexpr,
        BR: tl.constexpr,
    ):
        """Unified 3-lane backward writing directly into pre-allocated dqkv_latent (GA):
          which == 0: q_a_layernorm bwd -> GA[:, 0:R] + partial dW_q
          which == 1: kv_a_layernorm bwd -> GA[:, R:2R] + partial dW_kv
          which == 2: reduce dK_rope_partial [B, H, T, 16] across H -> GA[:, 2R:2R+16]
        Eliminates 2x CatArrayBatchedCopy, 1x extra_bwd launch, and all atomics.
        """
        pid = tl.program_id(0).to(tl.int64)
        which = tl.program_id(1)
        row_begin = pid * GROUP_M

        if which == 2:
            # Reduce [B, H, T, 16] across H heads into GA[:, 2R : 2R+16]
            offs_r = tl.arange(0, 16)
            for idx in range(0, GROUP_M):
                row = row_begin + idx
                if row < M:
                    b = row // T
                    t = row - b * T
                    acc = tl.zeros((16,), dtype=tl.float32)
                    for h in range(0, H):
                        off = ((b * H + h) * T + t) * 16 + offs_r
                        acc += tl.load(DKR_PARTIAL + off).to(tl.float32)
                    tl.store(
                        GA + row * L + 2 * R + offs_r,
                        acc.to(GA.dtype.element_ty),
                    )
            return

        cols = tl.arange(0, BR)
        m_c = cols < R
        if which == 0:
            w = tl.load(WQ + cols, mask=m_c, other=0.0).to(tl.float32)
            gp = GQ
        else:
            w = tl.load(WK + cols, mask=m_c, other=0.0).to(tl.float32)
            gp = GK
        dw_acc = tl.zeros((BR,), dtype=tl.float32)
        for idx in range(0, GROUP_M):
            row = row_begin + idx
            if row < M:
                x = tl.load(A + row * L + which * R + cols, mask=m_c, other=0.0).to(tl.float32)
                g = tl.load(gp + row * R + cols, mask=m_c, other=0.0).to(tl.float32)
                rs = tl.load(RS + which * M + row).to(tl.float32)
                gn = g * w
                dot = tl.sum(gn * x, axis=0)
                dx = rs * gn - x * (rs * rs * rs * dot / R)
                tl.store(GA + row * L + which * R + cols, dx.to(GA.dtype.element_ty), mask=m_c)
                dw_acc += g * x * rs
        num_groups = tl.num_programs(0).to(tl.int64)
        tl.store(PW + (which * num_groups + pid) * R + cols, dw_acc, mask=m_c)

    @triton.jit(do_not_specialize=["NUM_GROUPS"])
    def _mla_dual_dw_reduce_kernel(
        PW,
        DWQ,
        DWK,
        NUM_GROUPS,
        R: tl.constexpr,
        BR: tl.constexpr,
        ACCUM_Q: tl.constexpr = False,
        ACCUM_KV: tl.constexpr = False,
    ):
        """Reduce both partial dW_q and dW_kv in one 2-CTA launch with optional in-place accumulation."""
        which = tl.program_id(0)
        cols = tl.arange(0, BR)
        m_c = cols < R
        acc = tl.zeros((BR,), dtype=tl.float32)
        base = which.to(tl.int64) * NUM_GROUPS * R
        for g in range(0, NUM_GROUPS):
            acc += tl.load(PW + base + g.to(tl.int64) * R + cols, mask=m_c, other=0.0)
        if which == 0:
            if ACCUM_Q:
                acc += tl.load(DWQ + cols, mask=m_c, other=0.0).to(tl.float32)
            tl.store(DWQ + cols, acc.to(DWQ.dtype.element_ty), mask=m_c)
        else:
            if ACCUM_KV:
                acc += tl.load(DWK + cols, mask=m_c, other=0.0).to(tl.float32)
            tl.store(DWK + cols, acc.to(DWK.dtype.element_ty), mask=m_c)

    # -----------------------------------------------------------------------
    # 2. Zero-Copy Strided Remote Router + Active Block Bitmap
    # -----------------------------------------------------------------------

    @triton.jit(do_not_specialize=["NQ", "NR", "stride_q_b", "stride_q_r", "stride_q_h"])
    def _mla_remote_score_bshd_kernel(
        Q,
        LandmarkK,
        Scores,
        NQ,
        NR,
        stride_q_b,
        stride_q_r,
        stride_q_h,
        H: tl.constexpr,
        D: tl.constexpr,
        BQ: tl.constexpr,
        BR: tl.constexpr,
    ):
        """Score router queries directly from BSHD Q[:, ::route_tile, :, :] without copying."""
        q_tile = tl.program_id(0)
        bh = tl.program_id(1)
        r_tile = tl.program_id(2)
        b = bh // H
        h = bh - b * H
        rows = q_tile * BQ + tl.arange(0, BQ)
        rem = r_tile * BR + tl.arange(0, BR)
        dims = tl.arange(0, D)
        q = tl.load(
            Q + b.to(tl.int64) * stride_q_b + rows[:, None].to(tl.int64) * stride_q_r + h * stride_q_h + dims[None, :],
            mask=rows[:, None] < NQ,
            other=0.0,
        )
        k = tl.load(
            LandmarkK + (bh.to(tl.int64) * NR + rem[None, :].to(tl.int64)) * D + dims[:, None],
            mask=rem[None, :] < NR,
            other=0.0,
        )
        score = tl.dot(q, k, allow_tf32=False)
        tl.store(
            Scores + (bh.to(tl.int64) * NQ + rows[:, None].to(tl.int64)) * NR + rem[None, :],
            score,
            mask=(rows[:, None] < NQ) & (rem[None, :] < NR),
        )

    @triton.jit(do_not_specialize=["N_ELEMS", "NUM_TILES", "NUM_BLOCKS"])
    def _mla_cast_routes_and_mark_active_kernel(
        Ids64,
        Routes32,
        ActiveMask,
        N_ELEMS,
        NUM_TILES,
        NUM_BLOCKS,
        TOPM: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Cast int64 topk indices to int32 AND mark active [BH, NUM_BLOCKS] bitmap in one launch."""
        idx = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        m = idx < N_ELEMS
        val = tl.load(Ids64 + idx, mask=m, other=0).to(tl.int32)
        tl.store(Routes32 + idx, val, mask=m)
        bh = idx // (NUM_TILES * TOPM)
        tl.store(ActiveMask + bh * NUM_BLOCKS + val.to(tl.int64), tl.full((BLOCK,), 1, dtype=tl.uint8), mask=m)

    # -----------------------------------------------------------------------
    # 2b. Ultra-Lightweight 2D Tiled K-Only Pack (K_nope + shared K_rope -> [B, H, T, 64])
    #     Q, V, Out stay 100% zero-copy BSHD; ZERO pack_bwd! (~0.12ms @ 8K, 40 regs)
    # -----------------------------------------------------------------------

    @triton.jit(do_not_specialize=["T"])
    def _mla_pack_k_bhtd_fwd_kernel(
        KV,
        A,
        K_out,
        T,
        H: tl.constexpr,
        R: tl.constexpr,
        L_STRIDE: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        """2D tiled K-only pack: K = [K_nope (48), K_rope (16)] -> contiguous [B, H, T, 64].
        Eliminates 1D div/mod address math (80 -> 40 regs, 2x occupancy, 1.15x faster).
        """
        pid_t = tl.program_id(0)
        bh = tl.program_id(1)
        b = bh // H
        h = bh - b * H
        ts = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        m_t = ts < T
        dims = tl.arange(0, 64)
        bt = b.to(tl.int64) * T + ts.to(tl.int64)
        skvt: tl.constexpr = H * 112
        is_nope = dims < 48
        d_nope = tl.where(is_nope, dims, 0)
        d_rope = tl.where(is_nope, 0, dims - 48)
        kn = tl.load(
            KV + bt[:, None] * skvt + h * 112 + d_nope[None, :],
            mask=m_t[:, None] & is_nope[None, :],
            other=0.0,
        )
        kr = tl.load(
            A + bt[:, None] * L_STRIDE + 2 * R + d_rope[None, :],
            mask=m_t[:, None] & (~is_nope[None, :]),
            other=0.0,
        )
        out_off = (bh.to(tl.int64) * T + ts[:, None].to(tl.int64)) * 64 + dims[None, :]
        tl.store(K_out + out_off, tl.where(is_nope[None, :], kn, kr), mask=m_t[:, None])

    # -----------------------------------------------------------------------
    # 3. Single-Pass 3-CTA/SM BSHD Landmark Attention Fwd (Local + Optional Remote)
    # -----------------------------------------------------------------------

    @triton.jit(do_not_specialize=["NQ", "NP"])
    def _mla_landmark_bshd_fwd_kernel(
        Q,
        K,
        KV,
        PrefixK,
        PrefixV,
        Routes,
        Out,
        LSE_out,
        NQ,
        NP,
        H: tl.constexpr,
        SCALE: tl.constexpr,
        HAS_REMOTE: tl.constexpr,
        TOPM: tl.constexpr,
    ):
        """Single-pass BSHD Landmark forward (BLK=64, D=64, 0 spills, W=4, 3 CTAs/SM @ <=168 regs).
        - Reads Q [B, T, H, 64] and V=KV[..., 48:112] directly in BSHD (zero copy)
          and packed K [B, H, T, 64] via single unmasked 128-bit loads.
        - Preloads V alongside K inside inner loops + int32 intra-head offsets +
          single FlashAttention-2 LSE_log2 = m_curr + log2(l_curr) output (-50% LSE VRAM/HBM).
        - Writes Out directly in BSHD [B, T, H, 64] (zero transpose copy!).
        """
        BLK: tl.constexpr = 64
        D: tl.constexpr = 64
        KV_H_STRIDE: tl.constexpr = 112
        LOG2E: tl.constexpr = 1.4426950408889634
        SCALE_LOG2: tl.constexpr = SCALE * LOG2E

        num_m = tl.num_programs(0)
        num_bh = tl.num_programs(1)
        group_h = tl.minimum(4, num_bh)
        launch_idx = tl.program_id(1) * num_m + tl.program_id(0)
        group_size = num_m * group_h
        group_id = launch_idx // group_size
        rem = launch_idx - group_id * group_size
        first_bh = group_id * group_h
        cur_group_h = tl.minimum(group_h, num_bh - first_bh)
        bh = first_bh + (rem % cur_group_h)
        rank = rem // cur_group_h
        start_m = (num_m - 1) - rank

        b = bh // H
        h = bh - b * H
        offs_m = start_m * BLK + tl.arange(0, BLK)
        offs_n = tl.arange(0, BLK)
        offs_d = tl.arange(0, D)
        is_lm = (offs_n == BLK - 1)[None, :]

        sqt: tl.constexpr = H * D
        skvt: tl.constexpr = H * KV_H_STRIDE
        bh_nq = bh.to(tl.int64) * NQ
        b_nq = b.to(tl.int64) * NQ

        q_vals = tl.load(Q + (b_nq + offs_m[:, None]) * sqt + h * D + offs_d[None, :])

        m_prev = tl.zeros([BLK], dtype=tl.float32) - float("inf")
        l_prev = tl.zeros([BLK], dtype=tl.float32)
        acc = tl.zeros([BLK, D], dtype=tl.float32)

        # Phase 1: Sparse remote blocks (when HAS_REMOTE=True, route_tile == 64 == BLK)
        if HAS_REMOTE:
            route_base = (bh.to(tl.int64) * num_m + start_m) * TOPM
            pk_base = PrefixK + bh.to(tl.int64) * NP * D
            pv_base = PrefixV + bh.to(tl.int64) * NP * D
            for r_idx in range(0, TOPM):
                block_id = tl.load(Routes + route_base + r_idx)
                r_tok = block_id * BLK + offs_n
                k_rem = tl.load(pk_base + r_tok[None, :] * D + offs_d[:, None])
                v_rem = tl.load(pv_base + r_tok[:, None] * D + offs_d[None, :])
                qk = tl.dot(q_vals, k_rem, allow_tf32=False) * SCALE_LOG2
                landmark_qk = tl.max(tl.where(is_lm, qk, -float("inf")), axis=1)
                normal_qk = tl.where(is_lm, -float("inf"), qk)
                normal_m = tl.max(normal_qk, axis=1)
                normal_p = tl.math.exp2(normal_qk - normal_m[:, None])
                inv_denom = 1.0 / tl.sum(normal_p, axis=1)

                m_curr = tl.maximum(m_prev, landmark_qk)
                alpha = tl.math.exp2(m_prev - m_curr)
                remote_mass = tl.math.exp2(landmark_qk - m_curr)
                l_prev = l_prev * alpha + remote_mass
                acc = acc * alpha[:, None]
                row_scale = remote_mass * inv_denom
                acc += tl.dot((normal_p * row_scale[:, None]).to(Q.dtype.element_ty), v_rem, allow_tf32=False)
                m_prev = m_curr

        # Phase 2: Local historical blocks 0 .. start_m - 1 (unmasked K + preloaded BSHD V)
        k_base = K + bh_nq * D
        v_base = KV + b_nq * skvt + h * KV_H_STRIDE + 48
        for kb in range(0, start_m):
            n_cur = kb * BLK + offs_n
            k_vals = tl.load(k_base + n_cur[None, :] * D + offs_d[:, None])
            v_vals = tl.load(v_base + n_cur[:, None] * skvt + offs_d[None, :])
            qk = tl.dot(q_vals, k_vals, allow_tf32=False) * SCALE_LOG2

            landmark_qk = tl.max(tl.where(is_lm, qk, -float("inf")), axis=1)
            normal_qk = tl.where(is_lm, -float("inf"), qk)
            normal_m = tl.max(normal_qk, axis=1)
            normal_p = tl.math.exp2(normal_qk - normal_m[:, None])
            inv_denom = 1.0 / tl.sum(normal_p, axis=1)

            m_curr = tl.maximum(m_prev, landmark_qk)
            alpha = tl.math.exp2(m_prev - m_curr)
            landmark_p = tl.math.exp2(landmark_qk - m_curr)
            l_prev = l_prev * alpha + landmark_p
            acc = acc * alpha[:, None]
            row_scale = landmark_p * inv_denom
            acc += tl.dot((normal_p * row_scale[:, None]).to(Q.dtype.element_ty), v_vals, allow_tf32=False)
            m_prev = m_curr

        # Phase 3: Local diagonal causal block (kb == start_m)
        n_cur = start_m * BLK + offs_n
        k_vals = tl.load(k_base + n_cur[None, :] * D + offs_d[:, None])
        v_vals = tl.load(v_base + n_cur[:, None] * skvt + offs_d[None, :])
        offs_m_real = offs_m + tl.where(tl.arange(0, BLK) == BLK - 1, -1, 0)
        qk = tl.dot(q_vals, k_vals, allow_tf32=False)
        qk = tl.where(offs_m_real[:, None] >= (start_m * BLK + offs_n[None, :]), qk, -float("inf"))

        m_curr = tl.maximum(tl.max(qk, axis=1) * SCALE_LOG2, m_prev)
        alpha = tl.math.exp2(m_prev - m_curr)
        p = tl.math.exp2(qk * SCALE_LOG2 - m_curr[:, None])
        l_curr = tl.sum(p, axis=1) + l_prev * alpha
        acc = acc * alpha[:, None]
        acc += tl.dot(p.to(Q.dtype.element_ty), v_vals, allow_tf32=False)
        acc = acc * (1.0 / l_curr)[:, None]

        tl.store(LSE_out + bh_nq + offs_m, m_curr + tl.math.log2(l_curr))
        o_ptrs = Out + (b_nq + offs_m[:, None]) * sqt + h * D + offs_d[None, :]
        tl.store(o_ptrs, acc.to(Out.dtype.element_ty))

    # -----------------------------------------------------------------------
    # 4. Single-Pass Hybrid BSHD/BHTD Landmark Backward dQ (Local + Optional Remote)
    # -----------------------------------------------------------------------

    @triton.jit(do_not_specialize=["NQ", "NP"])
    def _mla_landmark_bshd_dq_kernel(
        Q,
        K,
        KV,
        PrefixK,
        PrefixV,
        Routes,
        DO_BHTD,
        LSE_in,
        Delta,
        DQ,
        NQ,
        NP,
        H: tl.constexpr,
        SCALE: tl.constexpr,
        HAS_REMOTE: tl.constexpr,
        TOPM: tl.constexpr,
    ):
        """Single-pass dQ covering BOTH remote sparse blocks and local causal blocks:
        - Reads contiguous DO_BHTD (produced for free by _fused_gate_bwd_kernel)
        - Single LSE_log2 input + FFMA logit scaling + pdp=p*dp reuse + direct v_t loads
        - Zero-cond single-p algebra with gate>1e-30 underflow guard -> 0 spills at S=3 (48 KiB SMEM).
        """
        BLK: tl.constexpr = 64
        D: tl.constexpr = 64
        KV_H_STRIDE: tl.constexpr = 112
        LOG2E: tl.constexpr = 1.4426950408889634
        SCALE_LOG2: tl.constexpr = SCALE * LOG2E

        num_q = tl.num_programs(0)
        num_bh = tl.num_programs(1)
        group_h = tl.minimum(4, num_bh)
        launch_idx = tl.program_id(1) * num_q + tl.program_id(0)
        group_size = num_q * group_h
        group_id = launch_idx // group_size
        rem = launch_idx - group_id * group_size
        first_bh = group_id * group_h
        cur_group_h = tl.minimum(group_h, num_bh - first_bh)
        bh = first_bh + (rem % cur_group_h)
        rank = rem // cur_group_h
        pid = (num_q - 1) - rank

        b = bh // H
        h = bh - b * H
        rows = pid * BLK + tl.arange(0, BLK)
        cols = tl.arange(0, BLK)
        dims = tl.arange(0, D)
        is_lm = (cols == BLK - 1)[None, :]

        sqt: tl.constexpr = H * D
        skvt: tl.constexpr = H * KV_H_STRIDE
        bh_nq = bh.to(tl.int64) * NQ
        b_nq = b.to(tl.int64) * NQ

        q_off = (b_nq + rows[:, None]) * sqt + h * D + dims[None, :]
        q = tl.load(Q + q_off)
        do = tl.load(DO_BHTD + (bh_nq + rows[:, None]) * D + dims[None, :])
        lse_log2 = tl.load(LSE_in + bh_nq + rows).to(tl.float32)
        delta = tl.load(Delta + bh_nq + rows).to(tl.float32)
        dq = tl.zeros((BLK, D), dtype=tl.float32)

        # Phase 1: Sparse remote blocks
        if HAS_REMOTE:
            route_base = (bh.to(tl.int64) * num_q + pid) * TOPM
            pk_base = PrefixK + bh.to(tl.int64) * NP * D
            pv_base = PrefixV + bh.to(tl.int64) * NP * D
            for r_idx in range(0, TOPM):
                block_id = tl.load(Routes + route_base + r_idx)
                r_tok = block_id * BLK + cols
                k_rem = tl.load(pk_base + r_tok[:, None] * D + dims[None, :])
                vt_rem = tl.load(pv_base + r_tok[None, :] * D + dims[:, None])
                s = tl.dot(q, tl.trans(k_rem), allow_tf32=False)
                lm = tl.max(tl.where(is_lm, s, -float("inf")), axis=1) * SCALE_LOG2
                s_n = tl.where(is_lm, -float("inf"), s)
                s_m = tl.max(s_n, axis=1) * SCALE_LOG2
                p = tl.math.exp2(s_n * SCALE_LOG2 - s_m[:, None])
                gate = tl.math.exp2(lm - lse_log2)
                p = p * (gate / tl.sum(p, axis=1))[:, None]
                dp = tl.dot(do, vt_rem, allow_tf32=False)
                pdp = p * dp
                gate_avg = tl.sum(pdp, axis=1)
                inv_g = tl.where(gate > 1.0e-30, 1.0 / gate, 0.0)
                avg = gate_avg * inv_g
                ds = tl.where(is_lm, (gate_avg - gate * delta)[:, None], pdp - p * avg[:, None])
                dq += tl.dot(ds.to(Q.dtype.element_ty), k_rem, allow_tf32=False)

        # Phase 2: Local historical blocks 0 .. pid - 1
        k_base = K + bh_nq * D
        v_base = KV + b_nq * skvt + h * KV_H_STRIDE + 48
        for kb in range(0, pid):
            n_cur = kb * BLK + cols
            k = tl.load(k_base + n_cur[:, None] * D + dims[None, :])
            vt = tl.load(v_base + n_cur[None, :] * skvt + dims[:, None])
            s = tl.dot(q, tl.trans(k), allow_tf32=False)
            lm = tl.max(tl.where(is_lm, s, -float("inf")), axis=1) * SCALE_LOG2
            s_n = tl.where(is_lm, -float("inf"), s)
            s_m = tl.max(s_n, axis=1) * SCALE_LOG2
            p = tl.math.exp2(s_n * SCALE_LOG2 - s_m[:, None])
            gate = tl.math.exp2(lm - lse_log2)
            p = p * (gate / tl.sum(p, axis=1))[:, None]
            dp = tl.dot(do, vt, allow_tf32=False)
            pdp = p * dp
            gate_avg = tl.sum(pdp, axis=1)
            inv_g = tl.where(gate > 1.0e-30, 1.0 / gate, 0.0)
            avg = gate_avg * inv_g
            ds = tl.where(is_lm, (gate_avg - gate * delta)[:, None], pdp - p * avg[:, None])
            dq += tl.dot(ds.to(Q.dtype.element_ty), k, allow_tf32=False)

        # Phase 3: Local diagonal causal block (kb == pid)
        n_cur = pid * BLK + cols
        k = tl.load(k_base + n_cur[:, None] * D + dims[None, :])
        vt = tl.load(v_base + n_cur[None, :] * skvt + dims[:, None])
        effective = cols - tl.where(cols == BLK - 1, 1, 0)
        s = tl.dot(q, tl.trans(k), allow_tf32=False)
        s = tl.where(effective[:, None] >= cols[None, :], s, -float("inf"))
        p = tl.math.exp2(s * SCALE_LOG2 - lse_log2[:, None])
        dp = tl.dot(do, vt, allow_tf32=False)
        ds = p * (dp - delta[:, None])
        dq += tl.dot(ds.to(Q.dtype.element_ty), k, allow_tf32=False)

        tl.store(DQ + q_off, (dq * SCALE).to(DQ.dtype.element_ty))

    # -----------------------------------------------------------------------
    # 5. Hybrid BSHD/BHTD Landmark Backward dK_nope / dV / dK_rope_partial (223 regs, 0 spills!)
    # -----------------------------------------------------------------------

    @triton.jit(do_not_specialize=["NQ"])
    def _mla_landmark_bshd_dkdv_kernel(
        Q,
        K,
        KV,
        DO_BHTD,
        LSE_in,
        Delta,
        DKV,
        DKR_PARTIAL,
        NQ,
        H: tl.constexpr,
        QT: tl.constexpr,
        SCALE: tl.constexpr,
        HOIST_DP: tl.constexpr = False,
    ):
        """Zero-spill QT=64/32 W=4 dK/dV kernel (HOIST_DP=True @ QT=64 Triton <=3.6: 220 regs, 0 spills on sm_120a):
        - Reads contiguous DO_BHTD (free from _fused_gate_bwd_kernel) + pre-transposed kt/vt
        - Single LSE_log2 + FFMA logit scaling; HOIST_DP=True hoists dp=do@vt & reuses pdp=p*dp
          (0 spills on Triton <=3.6), while HOIST_DP=False serializes lifetimes as fallback for Triton >=3.7
        - Writes dK_nope & dV directly into dKV [B, T, H, 112] (zero pack_bwd!) and
          dK_rope into [B, H, T, 16] partial (zero atomics; reduced inside dual-RMSNorm bwd).
        """
        BLK: tl.constexpr = 64
        D: tl.constexpr = 64
        KV_H_STRIDE: tl.constexpr = 112
        LOG2E: tl.constexpr = 1.4426950408889634
        SCALE_LOG2: tl.constexpr = SCALE * LOG2E

        num_kb = tl.num_programs(0)
        num_bh = tl.num_programs(1)
        group_h = tl.minimum(4, num_bh)
        launch_idx = tl.program_id(1) * num_kb + tl.program_id(0)
        group_size = num_kb * group_h
        group_id = launch_idx // group_size
        rem = launch_idx - group_id * group_size
        first_bh = group_id * group_h
        cur_group_h = tl.minimum(group_h, num_bh - first_bh)
        bh = first_bh + (rem % cur_group_h)
        kb = rem // cur_group_h

        b = bh // H
        h = bh - b * H
        cols = tl.arange(0, BLK)
        dims = tl.arange(0, D)
        qr = tl.arange(0, QT)
        is_lm = (cols == BLK - 1)[None, :]

        sqt: tl.constexpr = H * D
        skvt: tl.constexpr = H * KV_H_STRIDE
        bh_nq = bh.to(tl.int64) * NQ
        b_nq = b.to(tl.int64) * NQ

        n_cur = kb * BLK + cols
        kt = tl.load(K + (bh_nq + n_cur[None, :]) * D + dims[:, None])
        vt = tl.load(KV + (b_nq + n_cur[None, :]) * skvt + h * KV_H_STRIDE + 48 + dims[:, None])

        dk = tl.zeros((BLK, D), dtype=tl.float32)
        dv = tl.zeros((BLK, D), dtype=tl.float32)

        q_base = Q + b_nq * sqt + h * D
        do_base = DO_BHTD + bh_nq * D

        # 1. Local causal query block
        for part in range(0, BLK, QT):
            rows = kb * BLK + part + qr
            q = tl.load(q_base + rows[:, None] * sqt + dims[None, :])
            if HOIST_DP:
                do = tl.load(do_base + rows[:, None] * D + dims[None, :])
            lse_log2 = tl.load(LSE_in + bh_nq + rows).to(tl.float32)
            if HOIST_DP:
                delta = tl.load(Delta + bh_nq + rows).to(tl.float32)
            local_r = part + qr
            effective = local_r - tl.where(local_r == BLK - 1, 1, 0)
            s = tl.dot(q, kt, allow_tf32=False) * SCALE_LOG2
            if HOIST_DP:
                dp = tl.dot(do, vt, allow_tf32=False)
            s = tl.where(effective[:, None] >= cols[None, :], s, -float("inf"))
            p = tl.math.exp2(s - lse_log2[:, None])
            if not HOIST_DP:
                do = tl.load(do_base + rows[:, None] * D + dims[None, :])
            dv += tl.dot(tl.trans(p.to(Q.dtype.element_ty)), do, allow_tf32=False)
            if not HOIST_DP:
                dp = tl.dot(do, vt, allow_tf32=False)
                delta = tl.load(Delta + bh_nq + rows).to(tl.float32)
            ds = p * (dp - delta[:, None])
            dk += tl.dot(tl.trans(ds.to(Q.dtype.element_ty)), q, allow_tf32=False)

        # 2. Strictly later query blocks treat kb as historical
        start = (kb + 1) * BLK
        for row_start in range(start, NQ, QT):
            rows = row_start + qr
            q = tl.load(q_base + rows[:, None] * sqt + dims[None, :])
            if HOIST_DP:
                do = tl.load(do_base + rows[:, None] * D + dims[None, :])
            lse_log2 = tl.load(LSE_in + bh_nq + rows).to(tl.float32)
            if HOIST_DP:
                delta = tl.load(Delta + bh_nq + rows).to(tl.float32)
            s = tl.dot(q, kt, allow_tf32=False) * SCALE_LOG2
            if HOIST_DP:
                dp = tl.dot(do, vt, allow_tf32=False)
            lm = tl.max(tl.where(is_lm, s, -float("inf")), axis=1)
            s = tl.where(is_lm, -float("inf"), s)
            s_m = tl.max(s, axis=1)
            p = tl.math.exp2(s - s_m[:, None])
            gate = tl.math.exp2(lm - lse_log2)
            p = p * (gate / tl.sum(p, axis=1))[:, None]
            if not HOIST_DP:
                do = tl.load(do_base + rows[:, None] * D + dims[None, :])
            dv += tl.dot(tl.trans(p.to(Q.dtype.element_ty)), do, allow_tf32=False)
            if HOIST_DP:
                pdp = p * dp
                gate_avg = tl.sum(pdp, axis=1)
                inv_g = tl.where(gate > 1.0e-30, 1.0 / gate, 0.0)
                avg = gate_avg * inv_g
                ds = tl.where(is_lm, (gate_avg - gate * delta)[:, None], pdp - p * avg[:, None])
            else:
                dp = tl.dot(do, vt, allow_tf32=False)
                gate_avg = tl.sum(p * dp, axis=1)
                inv_g = tl.where(gate > 1.0e-30, 1.0 / gate, 0.0)
                avg = gate_avg * inv_g
                delta = tl.load(Delta + bh_nq + rows).to(tl.float32)
                ds = tl.where(is_lm, (gate_avg - gate * delta)[:, None], p * (dp - avg[:, None]))
            dk += tl.dot(tl.trans(ds.to(Q.dtype.element_ty)), q, allow_tf32=False)

        # Store dK_nope & dV directly into dKV [B, T, H, 112], and dK_rope into [B, H, T, 16]
        dk_scaled = dk * SCALE
        dkv_row = DKV + (b_nq + n_cur[:, None]) * skvt + h * KV_H_STRIDE
        tl.store(dkv_row + tl.minimum(dims, 47)[None, :], dk_scaled.to(DKV.dtype.element_ty), mask=(dims < 48)[None, :])
        tl.store(dkv_row + 48 + dims[None, :], dv.to(DKV.dtype.element_ty))
        tl.store(
            DKR_PARTIAL + (bh_nq + n_cur[:, None]) * 16 + tl.maximum(dims - 48, 0)[None, :],
            dk_scaled.to(DKR_PARTIAL.dtype.element_ty),
            mask=(dims >= 48)[None, :],
        )


def _build_remote_routes_and_active_mask_bshd(
    q_bshd: torch.Tensor,
    prefix_compressed_kv: torch.Tensor,
    prefix_k_rope: torch.Tensor,
    kv_b_weight: torch.Tensor,
    *,
    n_head: int,
    qk_nope_head_dim: int,
    v_head_dim: int,
    block_size: int,
    top_m: int,
    route_tile: int,
    query_chunk: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-copy strided BSHD remote router returning (routes_i32 [B,H,NRQ,TOPM], active_mask [BH,NR])."""
    B, NQ, H, D = q_bshd.shape
    num_remote_blocks = prefix_compressed_kv.size(1) // block_size
    num_routers = NQ // route_tile
    with torch.no_grad():
        # Zero-copy strided landmark slices!
        landmark_c = prefix_compressed_kv[:, block_size - 1 :: block_size]
        landmark_r = prefix_k_rope[:, block_size - 1 :: block_size]
        landmark_k = expand_mla_k_only(
            landmark_c,
            landmark_r,
            kv_b_weight,
            n_head=n_head,
            qk_nope_head_dim=qk_nope_head_dim,
            v_head_dim=v_head_dim,
        )
        routers_bshd = q_bshd[:, ::route_tile, :, :].detach()
        rt_api = _get_remote_router_api()
        use_fused_topk: bool | None = None
        score_chunks: list[torch.Tensor] = []
        route_chunks: list[torch.Tensor] = []
        for start in range(0, num_routers, query_chunk):
            qpart = routers_bshd[:, start : start + query_chunk, :, :]
            qn = qpart.size(1)
            scores = torch.empty((B, H, qn, num_remote_blocks), device=q_bshd.device, dtype=torch.float32)
            grid = (triton.cdiv(qn, 16), B * H, triton.cdiv(num_remote_blocks, 32))
            _mla_remote_score_bshd_kernel[grid](
                qpart,
                landmark_k,
                scores,
                qn,
                num_remote_blocks,
                qpart.stride(0),
                qpart.stride(1),
                qpart.stride(2),
                H=H,
                D=D,
                BQ=16,
                BR=32,
                num_warps=4,
                num_stages=1,
            )
            if use_fused_topk is None:
                use_fused_topk = bool(
                    rt_api is not None and _check_ok(rt_api[0](scores, top_m=top_m))
                )
            if use_fused_topk:
                score_chunks.append(scores)
            else:
                route_chunks.append(
                    torch.topk(scores, k=top_m, dim=-1, largest=True, sorted=True).indices
                )
        if use_fused_topk and rt_api is not None:
            routes32, active_mask = rt_api[1](
                score_chunks,
                top_m=top_m,
                num_remote_blocks=num_remote_blocks,
            )
            _WAVE24_MLA_STATS["fused_remote_topk_hits"] += 1
            return routes32, active_mask
        ids64 = route_chunks[0] if len(route_chunks) == 1 else torch.cat(route_chunks, dim=2)
        ids64 = ids64.contiguous()
        routes32 = torch.empty_like(ids64, dtype=torch.int32)
        active_mask = torch.zeros((B * H, num_remote_blocks), device=q_bshd.device, dtype=torch.uint8)
        n_elems = ids64.numel()
        _mla_cast_routes_and_mark_active_kernel[(triton.cdiv(n_elems, 256),)](
            ids64,
            routes32,
            active_mask,
            n_elems,
            num_routers,
            num_remote_blocks,
            TOPM=top_m,
            BLOCK=256,
            num_warps=4,
        )
        return routes32, active_mask


def _resolve_dkdv_bshd_cfg(device: torch.device) -> tuple[int, int, int]:
    return _resolve_dkdv_default_cfg(device)


def _run_mla_rmsnorm_bf16_fwd(
    x2d: torch.Tensor,
    w_in_norm: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    M, C = int(x2d.shape[0]), int(x2d.shape[1])
    w_c = w_in_norm.to(dtype=x2d.dtype).contiguous()
    y_bf16 = torch.empty((M, C), device=x2d.device, dtype=x2d.dtype)
    rstd = torch.empty((M,), device=x2d.device, dtype=torch.float32)
    block_c = max(128, 1 << (C - 1).bit_length())
    group_m = 8 if M >= 128 else 1
    norm_warps = 8 if block_c >= 2048 else 4
    _mla_rmsnorm_bf16_fwd_kernel[(triton.cdiv(M, group_m),)](
        x2d,
        w_c,
        y_bf16,
        rstd,
        M,
        n_cols=C,
        eps=float(eps),
        GROUP_M=group_m,
        BLOCK_C=block_c,
        num_warps=norm_warps,
    )
    _WAVE24_MLA_STATS["bf16_in_norm_fwd_hits"] += 1
    return y_bf16, rstd


def _recompute_mla_rmsnorm_bf16(
    x2d: torch.Tensor,
    w_in_norm: torch.Tensor,
    rstd: torch.Tensor,
) -> torch.Tensor:
    M, C = int(x2d.shape[0]), int(x2d.shape[1])
    w_c = w_in_norm.to(dtype=x2d.dtype).contiguous()
    y_bf16 = torch.empty((M, C), device=x2d.device, dtype=x2d.dtype)
    block_c = max(128, 1 << (C - 1).bit_length())
    group_m = 8 if M >= 128 else 1
    norm_warps = 8 if block_c >= 2048 else 4
    _mla_recompute_rmsnorm_bf16_kernel[(triton.cdiv(M, group_m),)](
        x2d,
        w_c,
        rstd,
        y_bf16,
        M,
        n_cols=C,
        GROUP_M=group_m,
        BLOCK_C=block_c,
        num_warps=norm_warps,
    )
    return y_bf16


def _run_mla_attention_fwd(
    q_bshd: torch.Tensor,
    kv_bshd: torch.Tensor,
    qkv_latent: torch.Tensor,
    prefix_k: torch.Tensor | None,
    prefix_v: torch.Tensor | None,
    routes: torch.Tensor | None,
    *,
    H: int,
    R: int,
    L_phys: int,
    scale: float,
    has_remote: bool,
    top_m: int,
    slim_act: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    B, T = int(q_bshd.size(0)), int(q_bshd.size(1))
    D = 64
    cc_major = torch.cuda.get_device_capability(q_bshd.device)[0]

    k_bhtd = torch.empty((B, H, T, D), device=q_bshd.device, dtype=q_bshd.dtype)
    _mla_pack_k_bhtd_fwd_kernel[(triton.cdiv(T, 32), B * H)](
        kv_bshd,
        qkv_latent,
        k_bhtd,
        T,
        H=H,
        R=R,
        L_STRIDE=L_phys,
        BLOCK_T=32,
        num_warps=4,
    )
    out_bshd = torch.empty((B, T, H, D), device=q_bshd.device, dtype=q_bshd.dtype)
    lse_buf = torch.empty((B * H, T), device=q_bshd.device, dtype=torch.float32)
    dummy_ptr = q_bshd
    np_len = int(prefix_k.size(2)) if (has_remote and prefix_k is not None) else 0
    fwd_kw: dict[str, Any] = {
        "num_warps": 4,
        "num_stages": 2 if cc_major >= 8 else 1,
    }
    if cc_major >= 8:
        fwd_kw["maxnreg"] = 168
        _MLA_PIPELINE_STATS["fwd_3cta_hits"] += 1
    _mla_landmark_bshd_fwd_kernel[(T // 64, B * H)](
        q_bshd,
        k_bhtd,
        kv_bshd,
        prefix_k if has_remote else dummy_ptr,
        prefix_v if has_remote else dummy_ptr,
        routes if has_remote else dummy_ptr,
        out_bshd,
        lse_buf,
        T,
        np_len,
        H=H,
        SCALE=scale,
        HAS_REMOTE=has_remote,
        TOPM=int(top_m) if has_remote else 1,
        **fwd_kw,
    )
    _MLA_PIPELINE_STATS["lse_log2_hits"] += 1
    if slim_act:
        _WAVE24_MLA_STATS["slim_act_hits"] += 1
        del k_bhtd
        return out_bshd, lse_buf, None
    return out_bshd, lse_buf, k_bhtd


def _run_mla_attention_bwd(
    q_bshd: torch.Tensor,
    kv_bshd: torch.Tensor,
    qkv_latent: torch.Tensor,
    k_bhtd_saved: torch.Tensor | None,
    do_bhtd: torch.Tensor,
    lse_buf: torch.Tensor,
    delta_buf: torch.Tensor,
    prefix_k: torch.Tensor | None,
    prefix_v: torch.Tensor | None,
    routes: torch.Tensor | None,
    *,
    H: int,
    R: int,
    L_phys: int,
    scale: float,
    has_remote: bool,
    top_m: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T = int(q_bshd.size(0)), int(q_bshd.size(1))
    D = 64

    if k_bhtd_saved is None:
        k_bhtd = torch.empty((B, H, T, D), device=q_bshd.device, dtype=q_bshd.dtype)
        _mla_pack_k_bhtd_fwd_kernel[(triton.cdiv(T, 32), B * H)](
            kv_bshd,
            qkv_latent,
            k_bhtd,
            T,
            H=H,
            R=R,
            L_STRIDE=L_phys,
            BLOCK_T=32,
            num_warps=4,
        )
        _WAVE24_MLA_STATS["k_remat_bwd_hits"] += 1
    else:
        k_bhtd = k_bhtd_saved

    np_len = int(prefix_k.size(2)) if (has_remote and prefix_k is not None) else 0
    dq_bshd = torch.empty((B, T, H, D), device=q_bshd.device, dtype=q_bshd.dtype)
    dummy_ptr = q_bshd
    cc_major = torch.cuda.get_device_capability(q_bshd.device)[0]
    _mla_landmark_bshd_dq_kernel[(T // 64, B * H)](
        q_bshd,
        k_bhtd,
        kv_bshd,
        prefix_k if has_remote else dummy_ptr,
        prefix_v if has_remote else dummy_ptr,
        routes if has_remote else dummy_ptr,
        do_bhtd,
        lse_buf,
        delta_buf,
        dq_bshd,
        T,
        np_len,
        H=H,
        SCALE=scale,
        HAS_REMOTE=has_remote,
        TOPM=int(top_m) if has_remote else 1,
        num_warps=4,
        num_stages=3 if cc_major >= 8 else 1,
    )

    dkv_bshd = torch.empty((B, T, H, 112), device=q_bshd.device, dtype=q_bshd.dtype)
    dkr_partial = torch.empty((B, H, T, 16), device=q_bshd.device, dtype=q_bshd.dtype)
    dkdv_qt, dkdv_warps, dkdv_stages = _resolve_dkdv_bshd_cfg(q_bshd.device)
    dkdv_hoist_dp = _resolve_dkdv_hoist_dp(q_bshd.device, dkdv_qt)
    if dkdv_qt == 64:
        _MLA_PIPELINE_STATS["dkdv_qt64_hits"] += 1
    if dkdv_hoist_dp:
        _MLA_PIPELINE_STATS["dkdv_hoist_dp_hits"] += 1
    _mla_landmark_bshd_dkdv_kernel[(T // 64, B * H)](
        q_bshd,
        k_bhtd,
        kv_bshd,
        do_bhtd,
        lse_buf,
        delta_buf,
        dkv_bshd,
        dkr_partial,
        T,
        H=H,
        QT=dkdv_qt,
        SCALE=scale,
        HOIST_DP=dkdv_hoist_dp,
        num_warps=dkdv_warps,
        num_stages=dkdv_stages,
    )
    return dq_bshd, dkv_bshd, dkr_partial


def _run_mla_dual_norm_krope_bwd(
    qkv_latent: torch.Tensor,
    w_q_norm: torch.Tensor,
    w_kv_norm: torch.Tensor,
    dq_norm: torch.Tensor,
    dkv_norm: torch.Tensor,
    rstd: torch.Tensor,
    dkr_partial: torch.Tensor,
    dqkv_latent: torch.Tensor,
    p_q_norm: Any,
    p_kv_norm: Any,
    *,
    M: int,
    T: int,
    H: int,
    R: int,
    L_phys: int,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    from speed.fp8.compressed_mlp import can_accum_wgrad_inplace, record_wave19_hit

    group_m = 64
    num_groups = triton.cdiv(M, group_m)
    pw = torch.empty((2, num_groups, R), device=qkv_latent.device, dtype=torch.float32)
    br = 1 << (R - 1).bit_length()
    if dkr_partial.ndim == 4:
        lanes = 3
        dkr_arg = dkr_partial
    else:
        lanes = 2
        dqkv_latent[:, 2 * R : 2 * R + 16].copy_(
            dkr_partial.reshape(M, 16).to(dtype=dqkv_latent.dtype)
        )
        dkr_arg = qkv_latent  # unused when lanes == 2
    _mla_dual_rmsnorm_krope_bwd_kernel[(num_groups, lanes)](
        qkv_latent,
        w_q_norm,
        w_kv_norm,
        dq_norm,
        dkv_norm,
        rstd,
        dkr_arg,
        dqkv_latent,
        pw,
        M,
        T,
        H=H,
        R=R,
        L=L_phys,
        GROUP_M=group_m,
        BR=br,
        num_warps=4,
    )

    accum_q = False
    dw_q_ret = None
    if can_accum_wgrad_inplace(p_q_norm, w_q_norm.dtype) and p_q_norm.shape == w_q_norm.shape:
        ex_q = p_q_norm.grad
        if ex_q is None:
            dw_q_dst = torch.empty_like(p_q_norm)
            p_q_norm.grad = dw_q_dst
            record_wave19_hit("rmsnorm_dw_inplace_hits")
        elif (
            ex_q.dtype == w_q_norm.dtype
            and ex_q.device == p_q_norm.device
            and ex_q.shape == p_q_norm.shape
            and ex_q.is_contiguous()
        ):
            dw_q_dst = ex_q
            accum_q = True
            record_wave19_hit("rmsnorm_dw_inplace_hits")
        else:
            dw_q_dst = torch.empty_like(w_q_norm)
            dw_q_ret = dw_q_dst
    else:
        dw_q_dst = torch.empty_like(w_q_norm)
        dw_q_ret = dw_q_dst

    accum_kv = False
    dw_kv_ret = None
    if can_accum_wgrad_inplace(p_kv_norm, w_kv_norm.dtype) and p_kv_norm.shape == w_kv_norm.shape:
        ex_kv = p_kv_norm.grad
        if ex_kv is None:
            dw_kv_dst = torch.empty_like(p_kv_norm)
            p_kv_norm.grad = dw_kv_dst
            record_wave19_hit("rmsnorm_dw_inplace_hits")
        elif (
            ex_kv.dtype == w_kv_norm.dtype
            and ex_kv.device == p_kv_norm.device
            and ex_kv.shape == p_kv_norm.shape
            and ex_kv.is_contiguous()
        ):
            dw_kv_dst = ex_kv
            accum_kv = True
            record_wave19_hit("rmsnorm_dw_inplace_hits")
        else:
            dw_kv_dst = torch.empty_like(w_kv_norm)
            dw_kv_ret = dw_kv_dst
    else:
        dw_kv_dst = torch.empty_like(w_kv_norm)
        dw_kv_ret = dw_kv_dst

    _mla_dual_dw_reduce_kernel[(2,)](
        pw,
        dw_q_dst,
        dw_kv_dst,
        num_groups,
        R=R,
        BR=br,
        ACCUM_Q=accum_q,
        ACCUM_KV=accum_kv,
        num_warps=4,
    )
    del pw
    return dw_q_ret, dw_kv_ret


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


if _USE_TE and _TE_MLA_HELPERS_OK:

    class _FusedNoPEMLAFP8Func(torch.autograd.Function):
        """Wave 24 TE DelayedScaling FP8 Fused NoPE-Landmark MLA autograd Function.

        Supports:
        - Fused Block.ln_1 + SM89 E4M3 quantization (gdn2_frontend_rmsnorm_fp8_fwd / bwd)
        - Mixed precision (e.g. MLA_QKV_A_PRECISION=bf16 or fp8 with PaddedTEManagedLinear 548->560)
        - Fused Dual-RMSNorm + SM89 bit-exact E4M3 quantization (q_b_proj & kv_b_proj)
        - Fused Gate + SM89 bit-exact E4M3 fwd & colwise-transposed bwd (o_proj)
        - Saved-tensor slimming (MLA_SLIM_SAVED_ACT): drops k_bhtd (-40 MiB), BF16 norms, gated
        - Locked external module integration (TileLang packless fwd/fused bwd + fused remote router)
        """

        @staticmethod
        def forward(
            ctx,
            x: torch.Tensor,
            w_in_norm: torch.Tensor | None,
            w_qkv_a: torch.Tensor,
            w_q_norm: torch.Tensor,
            w_kv_norm: torch.Tensor,
            w_q_b: torch.Tensor,
            w_kv_b: torch.Tensor,
            w_o: torch.Tensor,
            prefix_c: torch.Tensor | None,
            prefix_r: torch.Tensor | None,
            non_tensor_args: tuple[Any, ...],
        ):
            (
                mod_qkv_a,
                mod_q_b,
                mod_kv_b,
                mod_o,
                q_qkv_a,
                q_q_b,
                q_kv_b,
                q_o,
                recipe,
                is_first_microbatch,
                skip_fp8_weight_update,
                is_grad_enabled,
                activation_dtype,
                n_head,
                eps,
                in_norm_eps,
                gate_kind,
                gate_act,
                top_m,
                route_tile,
                query_chunk,
                recompute_prefix,
                slim_act,
                need_kv_out,
                param_refs,
                residual_passthrough,
            ) = non_tensor_args

            if ctx is not None:
                ctx.set_materialize_grads(False)

            B, T, C = int(x.size(0)), int(x.size(1)), int(x.size(2))
            M = B * T
            H = int(n_head)
            R = int(w_q_norm.numel())
            L_phys = int(w_qkv_a.size(0))
            L_log = int(getattr(mod_qkv_a, "logical_out_features", L_phys))
            D = 64
            scale = 1.0 / math.sqrt(D)
            if L_phys > L_log:
                _WAVE24_MLA_STATS["padded_qkv_a_hits"] += 1

            fprop_split_acc = (
                recipe.fp8_gemm_fprop.use_split_accumulator
                if hasattr(recipe, "fp8_gemm_fprop")
                else _te_acc_fprop
            )

            use_fp8_qkv_a = q_qkv_a is not None
            use_fp8_q_b = q_q_b is not None
            use_fp8_kv_b = q_kv_b is not None
            use_fp8_o = q_o is not None
            has_in_norm = w_in_norm is not None

            req_x = bool(is_grad_enabled and x.requires_grad)
            req_w_in_norm = bool(is_grad_enabled and w_in_norm is not None and w_in_norm.requires_grad)
            req_w_qkv_a = bool(is_grad_enabled and w_qkv_a.requires_grad)
            req_w_q_norm = bool(is_grad_enabled and w_q_norm.requires_grad)
            req_w_kv_norm = bool(is_grad_enabled and w_kv_norm.requires_grad)
            req_w_q_b = bool(is_grad_enabled and w_q_b.requires_grad)
            req_w_kv_b = bool(is_grad_enabled and w_kv_b.requires_grad)
            req_w_o = bool(is_grad_enabled and w_o.requires_grad)
            needs_dx_qkv_a = bool(req_x or req_w_in_norm)
            is_orig_recomp = bool(
                _te_is_recompute_enabled is not None
                and _te_in_recompute_phase is not None
                and _te_is_recompute_enabled()
                and not _te_in_recompute_phase()
            )

            x2d = _te_cast_if_needed(x.reshape(M, C), activation_dtype).contiguous()
            w_q_norm_c = _te_cast_if_needed(w_q_norm, activation_dtype).contiguous()
            w_kv_norm_c = _te_cast_if_needed(w_kv_norm, activation_dtype).contiguous()

            # -----------------------------------------------------------------
            # 1. Fused ln_1 + qkv_a_proj (TE FP8 or BF16)
            # -----------------------------------------------------------------
            ln1_rstd: torch.Tensor | None = None
            w_in_norm_c: torch.Tensor | None = None
            x_norm_save: torch.Tensor | None = None
            x_norm_scale_inv: torch.Tensor | None = None
            x2d_to_save: torch.Tensor | None = None

            if use_fp8_qkv_a:
                qkv_a_in_q, qkv_a_w_q, _ = q_qkv_a
                w_qkv_a_fp8 = _get_te_quantized_weight(
                    mod_qkv_a,
                    w_qkv_a,
                    qkv_a_w_q,
                    is_first_microbatch=is_first_microbatch,
                    skip_fp8_weight_update=skip_fp8_weight_update,
                    columnwise_usage=bool((is_grad_enabled and needs_dx_qkv_a) or is_orig_recomp),
                    activation_dtype=activation_dtype,
                )
                if has_in_norm:
                    assert w_in_norm is not None
                    w_in_norm_c = _te_cast_if_needed(w_in_norm, activation_dtype).contiguous()
                    qkv_a_in_q.set_usage(rowwise=True, columnwise=False)
                    _, x_norm_fp8, ln1_rstd = gdn2_frontend_rmsnorm_fp8_fwd(
                        x2d,
                        w_in_norm_c,
                        float(in_norm_eps),
                        qkv_a_in_q,
                        need_bf16=False,
                        need_rstd=bool(is_grad_enabled and needs_dx_qkv_a),
                        need_colwise=False,
                    )
                    _WAVE24_MLA_STATS["fp8_in_norm_fwd_hits"] += 1
                    qkv_latent, *_ = _te_general_gemm(
                        w_qkv_a_fp8,
                        x_norm_fp8,
                        out_dtype=activation_dtype,
                        use_split_accumulator=fprop_split_acc,
                    )
                    if is_grad_enabled:
                        if needs_dx_qkv_a:
                            x2d_to_save = x2d
                        if req_w_qkv_a:
                            x_norm_save = getattr(x_norm_fp8, "_data", None)
                            x_norm_scale_inv = getattr(x_norm_fp8, "_scale_inv", None)
                    del x_norm_fp8
                else:
                    qkv_a_in_q.set_usage(rowwise=True, columnwise=False)
                    x_fp8 = qkv_a_in_q(x2d)
                    qkv_latent, *_ = _te_general_gemm(
                        w_qkv_a_fp8,
                        x_fp8,
                        out_dtype=activation_dtype,
                        use_split_accumulator=fprop_split_acc,
                    )
                    if is_grad_enabled and req_w_qkv_a:
                        x_norm_save = getattr(x_fp8, "_data", None)
                        x_norm_scale_inv = getattr(x_fp8, "_scale_inv", None)
                        if x_norm_save is None:
                            x2d_to_save = x2d
                    del x_fp8
                w_qkv_a_save: Any = w_qkv_a_fp8 if (is_grad_enabled and needs_dx_qkv_a) else None
            else:
                if has_in_norm:
                    assert w_in_norm is not None
                    w_in_norm_c = _te_cast_if_needed(w_in_norm, activation_dtype).contiguous()
                    x_norm_bf16, ln1_rstd = _run_mla_rmsnorm_bf16_fwd(
                        x2d, w_in_norm_c, float(in_norm_eps)
                    )
                    qkv_latent = torch.matmul(x_norm_bf16, w_qkv_a.t())
                    if is_grad_enabled:
                        x2d_to_save = x2d
                        x_norm_save = None if slim_act else x_norm_bf16
                    del x_norm_bf16
                else:
                    qkv_latent = torch.matmul(x2d, w_qkv_a.t())
                    if is_grad_enabled and req_w_qkv_a:
                        x2d_to_save = x2d
                w_qkv_a_save = w_qkv_a if (is_grad_enabled and needs_dx_qkv_a) else None

            # -----------------------------------------------------------------
            # 2. Fused Dual-RMSNorm + SM89 Bit-Exact E4M3 Quantization (q_b & kv_b)
            # -----------------------------------------------------------------
            rstd = torch.empty((2, M), device=x2d.device, dtype=torch.float32)
            br = 1 << (R - 1).bit_length()
            kv_out_bf16: torch.Tensor

            if use_fp8_q_b and use_fp8_kv_b:
                q_b_in_q, q_b_w_q, _ = q_q_b
                kv_b_in_q, kv_b_w_q, _ = q_kv_b
                q_b_in_q.set_usage(rowwise=True, columnwise=False)
                kv_b_in_q.set_usage(rowwise=True, columnwise=False)
                q_norm_e4m3 = torch.empty((M, R), device=x2d.device, dtype=torch.float8_e4m3fn)
                kv_norm_e4m3 = torch.empty((M, R), device=x2d.device, dtype=torch.float8_e4m3fn)
                kv_hist_buf = (
                    torch.empty((M, R), device=x2d.device, dtype=activation_dtype)
                    if need_kv_out
                    else torch.empty((1,), device=x2d.device, dtype=activation_dtype)
                )
                q_norm_scale_inv = torch.reciprocal(q_b_in_q.scale)
                kv_norm_scale_inv = torch.reciprocal(kv_b_in_q.scale)
                group_m_dual = 8 if M >= 128 else 1
                _mla_dual_rmsnorm_fp8_fwd_kernel[(triton.cdiv(M, group_m_dual), 2)](
                    qkv_latent,
                    w_q_norm_c,
                    w_kv_norm_c,
                    q_b_in_q.scale,
                    q_b_in_q.amax.view(torch.int32),
                    kv_b_in_q.scale,
                    kv_b_in_q.amax.view(torch.int32),
                    q_norm_e4m3.view(torch.uint8),
                    kv_norm_e4m3.view(torch.uint8),
                    kv_hist_buf,
                    rstd,
                    M,
                    R=R,
                    L=L_phys,
                    EPS=float(eps),
                    GROUP_M=group_m_dual,
                    BR=br,
                    SAVE_KV_BF16=bool(need_kv_out),
                    num_warps=4,
                )
                _WAVE24_MLA_STATS["fp8_dual_norm_fwd_hits"] += 1

                q_norm_fp8 = _wrap_fp8_storage(
                    q_norm_e4m3, None, q_b_in_q, q_norm_scale_inv, q_b_in_q.dtype
                )
                kv_norm_fp8 = _wrap_fp8_storage(
                    kv_norm_e4m3, None, kv_b_in_q, kv_norm_scale_inv, kv_b_in_q.dtype
                )
                w_q_b_fp8 = _get_te_quantized_weight(
                    mod_q_b,
                    w_q_b,
                    q_b_w_q,
                    is_first_microbatch=is_first_microbatch,
                    skip_fp8_weight_update=skip_fp8_weight_update,
                    columnwise_usage=bool(is_grad_enabled or is_orig_recomp),
                    activation_dtype=activation_dtype,
                )
                w_kv_b_fp8 = _get_te_quantized_weight(
                    mod_kv_b,
                    w_kv_b,
                    kv_b_w_q,
                    is_first_microbatch=is_first_microbatch,
                    skip_fp8_weight_update=skip_fp8_weight_update,
                    columnwise_usage=bool(is_grad_enabled or is_orig_recomp),
                    activation_dtype=activation_dtype,
                )
                q_proj_2d, *_ = _te_general_gemm(
                    w_q_b_fp8,
                    q_norm_fp8,
                    out_dtype=activation_dtype,
                    use_split_accumulator=fprop_split_acc,
                )
                kv_proj_2d, *_ = _te_general_gemm(
                    w_kv_b_fp8,
                    kv_norm_fp8,
                    out_dtype=activation_dtype,
                    use_split_accumulator=fprop_split_acc,
                )
                q_bshd = q_proj_2d.view(B, T, H, D)
                kv_bshd = kv_proj_2d.view(B, T, H, 112)
                del q_norm_fp8, kv_norm_fp8

                q_norm_save: torch.Tensor | None = (
                    q_norm_e4m3.view(torch.uint8) if (is_grad_enabled and req_w_q_b) else None
                )
                kv_norm_save: torch.Tensor | None = (
                    kv_norm_e4m3.view(torch.uint8) if (is_grad_enabled and req_w_kv_b) else None
                )
                w_q_b_save: Any = w_q_b_fp8 if is_grad_enabled else None
                w_kv_b_save: Any = w_kv_b_fp8 if is_grad_enabled else None
                kv_out_bf16 = (
                    kv_hist_buf.detach().view(B, T, R)
                    if need_kv_out
                    else torch.empty((B, 0, R), device=x2d.device, dtype=activation_dtype)
                )
            else:
                q_norm_bf16 = torch.empty((M, R), device=x2d.device, dtype=activation_dtype)
                kv_norm_bf16 = torch.empty((M, R), device=x2d.device, dtype=activation_dtype)
                _mla_dual_rmsnorm_fwd_kernel[(triton.cdiv(M, 4), 2)](
                    qkv_latent,
                    w_q_norm_c,
                    w_kv_norm_c,
                    q_norm_bf16,
                    kv_norm_bf16,
                    rstd,
                    M,
                    R=R,
                    L=L_phys,
                    EPS=float(eps),
                    BM=4,
                    BR=br,
                    num_warps=4,
                )
                if use_fp8_q_b:
                    q_b_in_q, q_b_w_q, _ = q_q_b
                    q_b_in_q.set_usage(rowwise=True, columnwise=False)
                    q_n_fp8 = q_b_in_q(q_norm_bf16)
                    w_q_b_fp8 = _get_te_quantized_weight(
                        mod_q_b,
                        w_q_b,
                        q_b_w_q,
                        is_first_microbatch=is_first_microbatch,
                        skip_fp8_weight_update=skip_fp8_weight_update,
                        columnwise_usage=bool(is_grad_enabled or is_orig_recomp),
                        activation_dtype=activation_dtype,
                    )
                    q_proj_2d, *_ = _te_general_gemm(
                        w_q_b_fp8,
                        q_n_fp8,
                        out_dtype=activation_dtype,
                        use_split_accumulator=fprop_split_acc,
                    )
                    q_bshd = q_proj_2d.view(B, T, H, D)
                    q_norm_save = getattr(q_n_fp8, "_data", None) if (is_grad_enabled and req_w_q_b) else None
                    q_norm_scale_inv = getattr(q_n_fp8, "_scale_inv", None)
                    w_q_b_save = w_q_b_fp8 if is_grad_enabled else None
                    del q_n_fp8
                else:
                    q_bshd = torch.matmul(q_norm_bf16, w_q_b.t()).view(B, T, H, D)
                    q_norm_save = q_norm_bf16 if (is_grad_enabled and req_w_q_b) else None
                    q_norm_scale_inv = None
                    w_q_b_save = w_q_b if is_grad_enabled else None

                if use_fp8_kv_b:
                    kv_b_in_q, kv_b_w_q, _ = q_kv_b
                    kv_b_in_q.set_usage(rowwise=True, columnwise=False)
                    kv_n_fp8 = kv_b_in_q(kv_norm_bf16)
                    w_kv_b_fp8 = _get_te_quantized_weight(
                        mod_kv_b,
                        w_kv_b,
                        kv_b_w_q,
                        is_first_microbatch=is_first_microbatch,
                        skip_fp8_weight_update=skip_fp8_weight_update,
                        columnwise_usage=bool(is_grad_enabled or is_orig_recomp),
                        activation_dtype=activation_dtype,
                    )
                    kv_proj_2d, *_ = _te_general_gemm(
                        w_kv_b_fp8,
                        kv_n_fp8,
                        out_dtype=activation_dtype,
                        use_split_accumulator=fprop_split_acc,
                    )
                    kv_bshd = kv_proj_2d.view(B, T, H, 112)
                    kv_norm_save = getattr(kv_n_fp8, "_data", None) if (is_grad_enabled and req_w_kv_b) else None
                    kv_norm_scale_inv = getattr(kv_n_fp8, "_scale_inv", None)
                    w_kv_b_save = w_kv_b_fp8 if is_grad_enabled else None
                    del kv_n_fp8
                else:
                    kv_bshd = torch.matmul(kv_norm_bf16, w_kv_b.t()).view(B, T, H, 112)
                    kv_norm_save = kv_norm_bf16 if (is_grad_enabled and req_w_kv_b) else None
                    kv_norm_scale_inv = None
                    w_kv_b_save = w_kv_b if is_grad_enabled else None

                kv_out_bf16 = (
                    kv_norm_bf16.detach().view(B, T, R)
                    if need_kv_out
                    else torch.empty((B, 0, R), device=x2d.device, dtype=activation_dtype)
                )

            # -----------------------------------------------------------------
            # 3. Optional sparse remote routing + true-skip prefix expansion
            # -----------------------------------------------------------------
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

            # -----------------------------------------------------------------
            # 4. Single-pass BSHD Landmark Attention Fwd (slim_act drops k_bhtd!)
            # -----------------------------------------------------------------
            out_bshd, lse_buf, k_bhtd_save = _run_mla_attention_fwd(
                q_bshd,
                kv_bshd,
                qkv_latent,
                prefix_k,
                prefix_v,
                routes,
                H=H,
                R=R,
                L_phys=L_phys,
                scale=scale,
                has_remote=has_remote,
                top_m=top_m,
                slim_act=bool(slim_act),
            )

            # -----------------------------------------------------------------
            # 5. Fused Strided Gate + SM89 E4M3 Quant + o_proj GEMM
            # -----------------------------------------------------------------
            gate_off = 2 * R + 16
            gate_slice = qkv_latent[:, gate_off:L_log]
            if gate_kind == 0:
                gate_view = gate_slice.view(B, T, H, 1)
            elif gate_kind == 1:
                gate_view = gate_slice.view(B, T, 1, 1)
            elif gate_kind == 2:
                gate_view = gate_slice.view(B, T, H, D)
            else:
                gate_view = gate_slice.view(B, T, 1, D)

            if use_fp8_o:
                o_in_q, o_w_q, _ = q_o
                o_in_q.set_usage(rowwise=True, columnwise=False)
                o_in_scale_inv = torch.reciprocal(o_in_q.scale)
                gated_e4m3 = launch_strided_gate_fp8_fwd(
                    out_bshd,
                    gate_view,
                    o_in_q.scale,
                    o_in_q.amax.view(torch.int32),
                    kind=int(gate_kind),
                    activation=str(gate_act),
                )
                _WAVE24_MLA_STATS["fp8_gate_fwd_hits"] += 1
                gated_fp8 = _wrap_fp8_storage(
                    gated_e4m3, None, o_in_q, o_in_scale_inv, o_in_q.dtype
                )
                w_o_fp8 = _get_te_quantized_weight(
                    mod_o,
                    w_o,
                    o_w_q,
                    is_first_microbatch=is_first_microbatch,
                    skip_fp8_weight_update=skip_fp8_weight_update,
                    columnwise_usage=bool(is_grad_enabled or is_orig_recomp),
                    activation_dtype=activation_dtype,
                )
                y_out_2d, *_ = _te_general_gemm(
                    w_o_fp8,
                    gated_fp8,
                    out_dtype=activation_dtype,
                    use_split_accumulator=fprop_split_acc,
                )
                y_out = _te_cast_if_needed(y_out_2d, x.dtype).view(B, T, C)
                del gated_fp8, gated_e4m3
                w_o_save: Any = w_o_fp8 if is_grad_enabled else None
            else:
                gated_2d = launch_strided_gate_fwd(
                    out_bshd, gate_view, kind=int(gate_kind), activation=str(gate_act)
                )
                y_out = torch.matmul(gated_2d, w_o.contiguous().t()).view(B, T, C)
                del gated_2d
                w_o_save = w_o.contiguous() if is_grad_enabled else None

            if has_remote:
                _MLA_PIPELINE_STATS["remote_fused_hits"] += 1
                if recompute_prefix:
                    _MLA_PIPELINE_STATS["prefix_recompute_hits"] += 1
                else:
                    _MLA_PIPELINE_STATS["prefix_cached_hits"] += 1
            else:
                _MLA_PIPELINE_STATS["local_fused_hits"] += 1
            _WAVE24_MLA_STATS["fp8_fused_fwd_hits"] += 1

            k_rope_view = qkv_latent[:, 2 * R : 2 * R + 16].detach().view(B, T, 1, 16)

            if is_grad_enabled and ctx is not None:
                tensors_to_save, tensor_objects = _te_prepare_for_saving(
                    x2d_to_save,
                    ln1_rstd,
                    w_in_norm_c,
                    x_norm_save,
                    x_norm_scale_inv,
                    w_qkv_a_save,
                    w_q_norm_c,
                    w_kv_norm_c,
                    w_q_b_save,
                    w_kv_b_save,
                    w_kv_b if (has_remote and recompute_prefix) else None,
                    w_o_save,
                    qkv_latent,
                    q_norm_save,
                    q_norm_scale_inv,
                    kv_norm_save,
                    kv_norm_scale_inv,
                    rstd,
                    q_bshd,
                    k_bhtd_save,
                    kv_bshd,
                    out_bshd,
                    lse_buf,
                    routes if has_remote else None,
                    active_mask if (has_remote and recompute_prefix) else (prefix_k if has_remote else None),
                    prefix_c.detach() if (has_remote and recompute_prefix) else (prefix_v if has_remote else None),
                    prefix_r.detach() if (has_remote and recompute_prefix) else None,
                )
                ctx.save_for_backward(*tensors_to_save)
                ctx.tensor_objects = tensor_objects
                ctx.meta = (
                    B, T, C, H, R, L_phys, L_log,
                    float(eps), int(gate_kind), str(gate_act),
                    bool(has_remote), int(top_m), bool(recompute_prefix),
                    bool(has_in_norm), bool(slim_act),
                    bool(use_fp8_qkv_a), bool(use_fp8_q_b), bool(use_fp8_kv_b), bool(use_fp8_o),
                    req_x, req_w_in_norm, req_w_qkv_a, req_w_q_norm, req_w_kv_norm,
                    req_w_q_b, req_w_kv_b, req_w_o,
                )
                ctx.x_dtype = x.dtype
                ctx.activation_dtype = activation_dtype
                ctx.w_dtypes = (
                    w_in_norm.dtype if w_in_norm is not None else None,
                    w_qkv_a.dtype,
                    w_q_norm.dtype,
                    w_kv_norm.dtype,
                    w_q_b.dtype,
                    w_kv_b.dtype,
                    w_o.dtype,
                )
                ctx.param_refs = param_refs
                ctx.quantizers = (q_qkv_a, q_q_b, q_kv_b, q_o)
                ctx.recipe = recipe

                ctx.reduce_and_update_bwd_fp8_tensors = False
                if _te_requires_grad(
                    *(
                        t
                        for t in (x, w_in_norm, w_qkv_a, w_q_norm, w_kv_norm, w_q_b, w_kv_b, w_o)
                        if t is not None
                    )
                ):
                    _first_fp8_module = _te_FP8GlobalStateManager.IS_FIRST_FP8_MODULE
                    ctx.reduce_and_update_bwd_fp8_tensors = (
                        _te_FP8GlobalStateManager.is_first_fp8_module()
                    )
                    if _te_in_recompute_phase():
                        _te_FP8GlobalStateManager.IS_FIRST_FP8_MODULE = _first_fp8_module

                ctx.mark_non_differentiable(kv_out_bf16, k_rope_view)
                ctx.residual_passthrough = bool(residual_passthrough)

            if residual_passthrough:
                return y_out, kv_out_bf16, k_rope_view, x.view_as(x)
            return y_out, kv_out_bf16, k_rope_view

        @staticmethod
        def backward(ctx, *grad_outputs):
            if ctx.residual_passthrough:
                grad_y, _grad_kv_norm_unused, _grad_kr_unused, dres = grad_outputs
            else:
                grad_y, _grad_kv_norm_unused, _grad_kr_unused = grad_outputs
                dres = None
            restored = _te_restore_from_saved(ctx.tensor_objects, ctx.saved_tensors)
            ctx.tensor_objects = None
            if grad_y is None:
                return (dres,) + (None,) * 10

            from speed.fp8.compressed_mlp import bf16_mm_wgrad_inplace_or_return

            (
                x2d,
                ln1_rstd,
                w_in_norm_c,
                x_norm_save,
                x_norm_scale_inv,
                w_qkv_a_saved,
                w_q_norm_c,
                w_kv_norm_c,
                w_q_b_saved,
                w_kv_b_saved,
                w_kv_b_bf16_recomp,
                w_o_saved,
                qkv_latent,
                q_norm_save,
                q_norm_scale_inv,
                kv_norm_save,
                kv_norm_scale_inv,
                rstd,
                q_bshd,
                k_bhtd_saved,
                kv_bshd,
                out_bshd,
                lse_buf,
                routes,
                rem_a,
                rem_b,
                rem_c,
            ) = restored

            (
                B, T, C, H, R, L_phys, L_log,
                eps, gate_kind, gate_act,
                has_remote, top_m, recompute_prefix,
                has_in_norm, slim_act,
                use_fp8_qkv_a, use_fp8_q_b, use_fp8_kv_b, use_fp8_o,
                req_x, req_w_in_norm, req_w_qkv_a, req_w_q_norm, req_w_kv_norm,
                req_w_q_b, req_w_kv_b, req_w_o,
            ) = ctx.meta
            p_in_norm, p_qkv_a, p_q_norm, p_kv_norm, p_q_b, p_kv_b, p_o = ctx.param_refs
            w_in_norm_dt, w_qkv_a_dt, _, _, w_q_b_dt, w_kv_b_dt, w_o_dt = ctx.w_dtypes
            q_qkv_a, q_q_b, q_kv_b, q_o = ctx.quantizers
            recipe = ctx.recipe
            act_dtype = ctx.activation_dtype
            device = grad_y.device
            M = B * T
            D = 64
            scale = 1.0 / math.sqrt(D)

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

            prefix_k = None
            prefix_v = None
            if has_remote:
                if recompute_prefix:
                    active_mask, prefix_c, prefix_r = rem_a, rem_b, rem_c
                    use_active_skip = (prefix_c.size(1) // 64) > int(top_m)
                    prefix_k, prefix_v = expand_mla_prefix(
                        prefix_c,
                        prefix_r,
                        w_kv_b_bf16_recomp,
                        n_head=H,
                        qk_nope_head_dim=48,
                        v_head_dim=D,
                        active_block_mask=active_mask if use_active_skip else None,
                    )
                else:
                    prefix_k, prefix_v = rem_a, rem_b

            # Pre-allocate SINGLE dqkv_latent [M, L_phys] buffer
            dqkv_latent = torch.empty((M, L_phys), device=device, dtype=act_dtype)

            # -----------------------------------------------------------------
            # 1-3. o_proj dgrad + Fused Gate Bwd (colwise FP8) + o_proj wgrad
            # -----------------------------------------------------------------
            go = _te_cast_if_needed(grad_y.reshape(M, C), act_dtype).contiguous()
            gate_off = 2 * R + 16
            gate_slice = qkv_latent[:, gate_off:L_log]
            dgate_slice = dqkv_latent[:, gate_off:L_log]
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

            do_bhtd = torch.empty((B, H, T, D), device=device, dtype=act_dtype)
            dw_o = None
            if use_fp8_o:
                o_in_q, _, o_go_q = q_o
                go_fp8 = _quantize_te_grad(go, o_go_q, need_wgrad=req_w_o)
                if isinstance(go_fp8, _te_QuantizedTensorStorage):
                    go_fp8.update_usage(rowwise_usage=True)
                if isinstance(w_o_saved, _te_QuantizedTensorStorage):
                    w_o_saved.update_usage(columnwise_usage=True)
                grad_gated, *_ = _te_general_gemm(
                    w_o_saved,
                    go_fp8,
                    layout="NN",
                    grad=True,
                    out_dtype=act_dtype,
                    use_split_accumulator=dgrad_split_acc,
                )
                o_in_scale = o_in_q.scale
                o_in_scale_inv = torch.reciprocal(o_in_scale)
                gated_col_e4m3, _do_view, dgate_ret, delta_buf = launch_strided_gate_bwd(
                    out_bshd,
                    grad_gated,
                    gate_view,
                    kind=gate_kind,
                    activation=gate_act,
                    grad_y_out=do_bhtd.transpose(1, 2),
                    grad_gate_out=dgate_view,
                    compute_delta=True,
                    fp8_scale=o_in_scale,
                )
                _WAVE24_MLA_STATS["fp8_gate_bwd_col_hits"] += 1
                _MLA_PIPELINE_STATS["free_do_bhtd_hits"] += 1
                if dgate_view is None:
                    dgate_slice.copy_(dgate_ret.reshape(M, -1))
                if req_w_o:
                    gated_col_wrap = _wrap_fp8_storage(
                        None, gated_col_e4m3, o_in_q, o_in_scale_inv, o_in_q.dtype
                    )
                    if isinstance(go_fp8, _te_QuantizedTensorStorage):
                        go_fp8.update_usage(columnwise_usage=True)
                    dw_o = te_gemm_wgrad_inplace_or_return(
                        gated_col_wrap,
                        go_fp8,
                        p_o,
                        act_dtype=act_dtype,
                        w_dtype=w_o_dt,
                        split_acc=wgrad_split_acc,
                    )
                    del gated_col_wrap
                del gated_col_e4m3, go_fp8, grad_gated
            else:
                grad_gated = torch.matmul(go, w_o_saved)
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
                if req_w_o:
                    dw_o = bf16_mm_wgrad_inplace_or_return(
                        go.t(), gated_2d, p_o, out_dtype=w_o_dt
                    )
                del gated_2d, grad_gated

            # -----------------------------------------------------------------
            # 4-5. Landmark Attention Backward (TileLang fused or split Triton)
            # -----------------------------------------------------------------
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
                L_phys=L_phys,
                scale=scale,
                has_remote=has_remote,
                top_m=top_m,
            )
            del do_bhtd, delta_buf

            # -----------------------------------------------------------------
            # 6. q_b_proj & kv_b_proj backward GEMMs (lazy 1-byte E4M3 transpose!)
            # -----------------------------------------------------------------
            dq_2d = dq_bshd.view(M, H * D)
            dkv_2d = dkv_bshd.view(M, H * 112)
            dw_q_b = None
            dw_kv_b = None

            if use_fp8_q_b:
                q_b_in_q, _, q_b_go_q = q_q_b
                dq_fp8 = _quantize_te_grad(dq_2d, q_b_go_q, need_wgrad=req_w_q_b)
                if isinstance(dq_fp8, _te_QuantizedTensorStorage):
                    dq_fp8.update_usage(rowwise_usage=True)
                if isinstance(w_q_b_saved, _te_QuantizedTensorStorage):
                    w_q_b_saved.update_usage(columnwise_usage=True)
                dq_norm, *_ = _te_general_gemm(
                    w_q_b_saved,
                    dq_fp8,
                    layout="NN",
                    grad=True,
                    out_dtype=act_dtype,
                    use_split_accumulator=dgrad_split_acc,
                )
                if req_w_q_b and q_norm_save is not None:
                    q_norm_col = _transpose_e4m3_2d(q_norm_save)
                    q_norm_col_wrap = _wrap_fp8_storage(
                        None, q_norm_col, q_b_in_q, q_norm_scale_inv, q_b_in_q.dtype
                    )
                    if isinstance(dq_fp8, _te_QuantizedTensorStorage):
                        dq_fp8.update_usage(columnwise_usage=True)
                    dw_q_b = te_gemm_wgrad_inplace_or_return(
                        q_norm_col_wrap,
                        dq_fp8,
                        p_q_b,
                        act_dtype=act_dtype,
                        w_dtype=w_q_b_dt,
                        split_acc=wgrad_split_acc,
                    )
                    del q_norm_col_wrap, q_norm_col
                del dq_fp8
            else:
                dq_norm = torch.matmul(dq_2d, w_q_b_saved)
                if req_w_q_b and q_norm_save is not None:
                    dw_q_b = bf16_mm_wgrad_inplace_or_return(
                        dq_2d.t(), q_norm_save, p_q_b, out_dtype=w_q_b_dt
                    )

            if use_fp8_kv_b:
                kv_b_in_q, _, kv_b_go_q = q_kv_b
                dkv_fp8 = _quantize_te_grad(dkv_2d, kv_b_go_q, need_wgrad=req_w_kv_b)
                if isinstance(dkv_fp8, _te_QuantizedTensorStorage):
                    dkv_fp8.update_usage(rowwise_usage=True)
                if isinstance(w_kv_b_saved, _te_QuantizedTensorStorage):
                    w_kv_b_saved.update_usage(columnwise_usage=True)
                dkv_norm, *_ = _te_general_gemm(
                    w_kv_b_saved,
                    dkv_fp8,
                    layout="NN",
                    grad=True,
                    out_dtype=act_dtype,
                    use_split_accumulator=dgrad_split_acc,
                )
                if req_w_kv_b and kv_norm_save is not None:
                    kv_norm_col = _transpose_e4m3_2d(kv_norm_save)
                    kv_norm_col_wrap = _wrap_fp8_storage(
                        None, kv_norm_col, kv_b_in_q, kv_norm_scale_inv, kv_b_in_q.dtype
                    )
                    if isinstance(dkv_fp8, _te_QuantizedTensorStorage):
                        dkv_fp8.update_usage(columnwise_usage=True)
                    dw_kv_b = te_gemm_wgrad_inplace_or_return(
                        kv_norm_col_wrap,
                        dkv_fp8,
                        p_kv_b,
                        act_dtype=act_dtype,
                        w_dtype=w_kv_b_dt,
                        split_acc=wgrad_split_acc,
                    )
                    del kv_norm_col_wrap, kv_norm_col
                del dkv_fp8
            else:
                dkv_norm = torch.matmul(dkv_2d, w_kv_b_saved)
                if req_w_kv_b and kv_norm_save is not None:
                    dw_kv_b = bf16_mm_wgrad_inplace_or_return(
                        dkv_2d.t(), kv_norm_save, p_kv_b, out_dtype=w_kv_b_dt
                    )
            del dq_bshd, dkv_bshd, dq_2d, dkv_2d

            # -----------------------------------------------------------------
            # 7. Unified Dual-RMSNorm + dK_rope Bwd into dqkv_latent[:, 0:2R+16]
            # -----------------------------------------------------------------
            dw_q_ret, dw_kv_ret = _run_mla_dual_norm_krope_bwd(
                qkv_latent,
                w_q_norm_c,
                w_kv_norm_c,
                dq_norm,
                dkv_norm,
                rstd,
                dkr_partial,
                dqkv_latent,
                p_q_norm if req_w_q_norm else None,
                p_kv_norm if req_w_kv_norm else None,
                M=M,
                T=T,
                H=H,
                R=R,
                L_phys=L_phys,
            )
            if not req_w_q_norm:
                dw_q_ret = None
            if not req_w_kv_norm:
                dw_kv_ret = None
            del dq_norm, dkv_norm, dkr_partial

            # -----------------------------------------------------------------
            # 8. qkv_a_proj backward (+ PaddedTEManagedLinear NaN-safe zeroing!)
            #    + optional fused ln_1 backward
            # -----------------------------------------------------------------
            if L_phys > L_log:
                # CRITICAL: explicitly zero padded tail columns BEFORE TE grad quantizer
                # so CUDA allocator NaN poisoning never leaks into amax, dx, or dw_qkv_a!
                dqkv_latent[:, L_log:].zero_()

            needs_dx_qkv_a = bool(req_x or req_w_in_norm)
            dx_norm: torch.Tensor | None = None
            dw_qkv_a: torch.Tensor | None = None

            if use_fp8_qkv_a:
                qkv_a_in_q, _, qkv_a_go_q = q_qkv_a
                dqkv_fp8 = _quantize_te_grad(dqkv_latent, qkv_a_go_q, need_wgrad=req_w_qkv_a)
                if needs_dx_qkv_a and w_qkv_a_saved is not None:
                    if isinstance(dqkv_fp8, _te_QuantizedTensorStorage):
                        dqkv_fp8.update_usage(rowwise_usage=True)
                    if isinstance(w_qkv_a_saved, _te_QuantizedTensorStorage):
                        w_qkv_a_saved.update_usage(columnwise_usage=True)
                    dx_norm, *_ = _te_general_gemm(
                        w_qkv_a_saved,
                        dqkv_fp8,
                        layout="NN",
                        grad=True,
                        out_dtype=act_dtype,
                        use_split_accumulator=dgrad_split_acc,
                    )
                if req_w_qkv_a:
                    if x_norm_save is not None:
                        x_norm_col = _transpose_e4m3_2d(x_norm_save)
                        x_norm_col_wrap = _wrap_fp8_storage(
                            None, x_norm_col, qkv_a_in_q, x_norm_scale_inv, qkv_a_in_q.dtype
                        )
                        if isinstance(dqkv_fp8, _te_QuantizedTensorStorage):
                            dqkv_fp8.update_usage(columnwise_usage=True)
                        dw_qkv_a = te_gemm_wgrad_inplace_or_return(
                            x_norm_col_wrap,
                            dqkv_fp8,
                            p_qkv_a,
                            act_dtype=act_dtype,
                            w_dtype=w_qkv_a_dt,
                            split_acc=wgrad_split_acc,
                        )
                        del x_norm_col_wrap, x_norm_col
                    elif x2d is not None:
                        qkv_a_in_q.set_usage(rowwise=False, columnwise=True)
                        x_col_fp8 = qkv_a_in_q(x2d)
                        if isinstance(dqkv_fp8, _te_QuantizedTensorStorage):
                            dqkv_fp8.update_usage(columnwise_usage=True)
                        dw_qkv_a = te_gemm_wgrad_inplace_or_return(
                            x_col_fp8,
                            dqkv_fp8,
                            p_qkv_a,
                            act_dtype=act_dtype,
                            w_dtype=w_qkv_a_dt,
                            split_acc=wgrad_split_acc,
                        )
                        del x_col_fp8
                del dqkv_fp8
                if L_phys > L_log:
                    if dw_qkv_a is not None:
                        dw_qkv_a[L_log:].zero_()
                    elif p_qkv_a is not None and p_qkv_a.grad is not None:
                        p_qkv_a.grad[L_log:].zero_()
            else:
                if needs_dx_qkv_a and w_qkv_a_saved is not None:
                    dx_norm = torch.matmul(dqkv_latent, w_qkv_a_saved)
                if req_w_qkv_a:
                    if has_in_norm:
                        x_norm_for_wgrad = (
                            x_norm_save
                            if x_norm_save is not None
                            else _recompute_mla_rmsnorm_bf16(x2d, w_in_norm_c, ln1_rstd)
                        )
                    else:
                        x_norm_for_wgrad = x2d
                    dw_qkv_a = bf16_mm_wgrad_inplace_or_return(
                        dqkv_latent.t(), x_norm_for_wgrad, p_qkv_a, out_dtype=w_qkv_a_dt
                    )
                    if has_in_norm and x_norm_save is None:
                        del x_norm_for_wgrad
            del dqkv_latent

            dx: torch.Tensor | None = None
            dw_in_norm: torch.Tensor | None = None
            dres_used = False
            if has_in_norm:
                if needs_dx_qkv_a and dx_norm is not None:
                    dres_2d = (
                        _te_cast_if_needed(dres.reshape(M, C), act_dtype)
                        if (dres is not None and req_x)
                        else None
                    )
                    dx_2d, dw_in_norm = gdn2_frontend_rmsnorm_bwd(
                        dx_norm,
                        x2d,
                        w_in_norm_c,
                        ln1_rstd,
                        ln_weight_param=p_in_norm,
                        ln_w_dtype=w_in_norm_dt,
                        requires_dgrad=req_x,
                        requires_ln_wgrad=req_w_in_norm,
                        dx_residual=dres_2d,
                    )
                    if dres_2d is not None:
                        dres_used = True
                        from speed.model.residual_passthrough import record_residual_bwd_fused

                        record_residual_bwd_fused()
                    if req_x and dx_2d is not None:
                        dx = _te_cast_if_needed(dx_2d, ctx.x_dtype).view(B, T, C)
                    if use_fp8_qkv_a:
                        _WAVE24_MLA_STATS["fp8_in_norm_bwd_hits"] += 1
                    else:
                        _WAVE24_MLA_STATS["bf16_in_norm_bwd_hits"] += 1
            elif req_x and dx_norm is not None:
                dx = _te_cast_if_needed(dx_norm, ctx.x_dtype).view(B, T, C)

            if dres is not None and not dres_used and req_x:
                dres_cast = _te_cast_if_needed(dres, ctx.x_dtype).view(B, T, C)
                dx = dres_cast if dx is None else (dx + dres_cast)

            _WAVE24_MLA_STATS["fp8_fused_bwd_hits"] += 1

            if ctx.reduce_and_update_bwd_fp8_tensors and not _te_is_graph_capturing():
                _te_FP8GlobalStateManager.reduce_and_update_fp8_tensors(forward=False)

            return (
                dx,
                dw_in_norm,
                dw_qkv_a,
                dw_q_ret,
                dw_kv_ret,
                dw_q_b,
                dw_kv_b,
                dw_o,
                None,
                None,
                None,
            )


def _check_te_mla_linear(mod: Any, name: str, *, allow_padded: bool) -> str | None:
    if is_te_padded_linear(mod) and not allow_padded:
        return f"padded_linear_unsupported:{name}"
    raw_bias = getattr(mod, "bias", None)
    has_bias = bool(getattr(mod, "use_bias", False)) or (
        isinstance(raw_bias, torch.Tensor) and raw_bias.numel() > 0
    )
    if has_bias or bool(getattr(mod, "return_bias", False)):
        return f"bias_unsupported:{name}"
    if bool(getattr(mod, "gemm_bias_unfused_add", False)):
        return f"unfused_bias_add_unsupported:{name}"
    if int(getattr(mod, "tp_size", 1)) != 1 or bool(getattr(mod, "sequence_parallel", False)):
        return f"tp_unsupported:{name}"
    if bool(getattr(mod, "fuse_wgrad_accumulation", False)):
        return f"fuse_wgrad_accum_unsupported:{name}"
    wgrad_store = getattr(mod, "wgrad_store", None)
    if wgrad_store is not None and wgrad_store.delay_wgrad_compute():
        return f"delay_wgrad_unsupported:{name}"
    w = getattr(mod, "weight", None)
    if w is None or (_te_QuantizedTensor is not None and isinstance(w, _te_QuantizedTensor)):
        return f"fp8_primary_weight_unsupported:{name}"
    if w.dtype != torch.bfloat16:
        return f"non_bf16_weight:{name}"
    in_f = int(getattr(mod, "in_features", 0))
    out_f = int(getattr(mod, "out_features", 0))
    if in_f <= 0 or (in_f % 16) != 0 or out_f <= 0 or (out_f % 16) != 0:
        return f"unaligned_te_linear_dims:{name}:{in_f}x{out_f}"
    return None


def can_use_fused_mla_pipeline(
    attn: NativeMLASelfAttention,
    x: torch.Tensor,
    *,
    memory: dict[str, Any] | None = None,
    max_history_tokens: int = 0,
) -> tuple[bool, str | None]:
    if os.environ.get("MLA_FUSED_PIPELINE", "1") != "1":
        return False, "env_disabled:MLA_FUSED_PIPELINE=0"
    fp8_policy = _resolve_mla_fp8_fused_pipeline()
    req_fp8 = _resolve_mla_require_fp8_fused_pipeline()
    fuse_in_norm_policy = _resolve_mla_fuse_in_norm_policy()
    _resolve_mla_slim_saved_act()

    if not _HAS_TRITON:
        return False, "triton_unavailable"
    if not x.is_cuda or x.dtype != torch.bfloat16:
        return False, f"unsupported_input:{x.device.type}:{x.dtype}"
    if not (attn.landmark_enabled and attn.landmark_backend == "triton" and attn.landmark_block_size == 64):
        return False, "requires_triton_landmark_block64"
    if not attn.use_nope:
        return False, "requires_nope"
    if attn.q_rank <= 0 or attn.q_rank != attn.kv_rank or attn.q_rank not in (32, 64, 128, 256, 512):
        return False, f"unsupported_ranks:q={attn.q_rank},kv={attn.kv_rank}"
    if (attn.qk_nope_head_dim, attn.qk_rope_head_dim, attn.v_head_dim) != (48, 16, 64):
        return False, "requires_48_16_64_dims"
    if not (attn.gated_attention_enabled and attn.gated_attention_position == "sdpa"):
        return False, "requires_sdpa_gate"
    if os.environ.get("LANDMARK_BWD_IMPL", "split") != "split":
        return False, "requires_split_bwd"
    B, T, C = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
    if T <= 0 or (T % 64) != 0:
        return False, f"unaligned_T:{T}"

    has_te_linear = False
    for nm, mod, allow_pad in (
        ("qkv_a_proj", attn.qkv_a_proj, True),
        ("q_b_proj", attn.q_b_proj, False),
        ("kv_b_proj", attn.kv_b_proj, False),
        ("o_proj", attn.o_proj, False),
    ):
        if is_te_linear(mod):
            has_te_linear = True
            err = _check_te_mla_linear(mod, nm, allow_padded=allow_pad)
            if err is not None:
                return False, err
        elif type(mod) is nn.Linear:
            if mod.bias is not None or mod.weight.dtype != torch.bfloat16:
                return False, f"non_standard_linear:{nm}"
        else:
            return False, f"non_standard_linear:{nm}"

    if has_te_linear:
        if fp8_policy == "0":
            return False, "env_disabled:MLA_FP8_FUSED_PIPELINE=0"
        if not (_USE_TE and _TE_MLA_HELPERS_OK):
            return False, "te_helpers_unavailable"
        if not _is_fp8_runtime_enabled():
            return False, "fp8_runtime_disabled"
        if _te_FP8GlobalStateManager is None or not _te_FP8GlobalStateManager.is_fp8_enabled():
            return False, "fp8_autocast_inactive"
        if _te_FP8GlobalStateManager.is_fp8_calibration():
            return False, "fp8_calibration_active"
        if _te_is_graph_capturing() or _te_FP8GlobalStateManager.fp8_graph_capturing():
            return False, "graph_capturing_unsupported"
        if _te_is_cpu_offload_enabled():
            return False, "cpu_offload_unsupported"
        recipe = _te_FP8GlobalStateManager.get_fp8_recipe()
        if recipe is None or not recipe.delayed():
            return False, f"requires_delayed_scaling_recipe:{type(recipe).__name__}"
        cc = torch.cuda.get_device_capability(x.device)
        if cc < (8, 9):
            return False, f"cc_below_sm89:{cc}"
        expected_log = 2 * int(attn.q_rank) + 16 + int(attn.sdpa_output_gate_dim)
        actual_log = int(getattr(attn.qkv_a_proj, "logical_out_features", attn.qkv_a_proj.out_features))
        if actual_log != expected_log:
            return False, f"qkv_a_logical_out_mismatch:{actual_log}!={expected_log}"
    elif req_fp8:
        return False, "no_te_fp8_linears_present"

    in_norm = _get_in_norm_from_holder(attn)
    if in_norm is not None and fuse_in_norm_policy != "0":
        if getattr(in_norm, "zero_centered_gamma", False):
            return False, "in_norm_zero_centered_gamma"
        if not hasattr(in_norm, "weight") or in_norm.weight.dtype not in (torch.bfloat16, torch.float32):
            return False, "unsupported_in_norm_weight_dtype"
        if C > 4096:
            return False, f"in_norm_C_gt_4096:{C}"

    qn, kvn = attn.q_a_layernorm, attn.kv_a_layernorm
    if qn is None or kvn is None:
        return False, "missing_norms"
    if getattr(qn, "zero_centered_gamma", False) or getattr(kvn, "zero_centered_gamma", False):
        return False, "zero_centered_gamma"
    if float(qn.eps) != float(kvn.eps):
        return False, "mismatched_norm_eps"
    if qn.weight.dtype != torch.bfloat16 or kvn.weight.dtype != torch.bfloat16:
        return False, "non_bf16_norm_weight"
    if attn.remote_top_m <= 0 and (memory is not None or int(max_history_tokens) > 0):
        return False, "exact_remote_mode"
    if memory is not None:
        if attn.remote_route_tile != 64:
            return False, f"remote_route_tile_not_64:{attn.remote_route_tile}"
        if _hisa_token_prune_active(
            attn.hisa_enabled, attn.hisa_block_top_m, attn.hisa_token_top_k, attn.landmark_block_size
        ):
            return False, "hisa_token_prune_active"
        pc = memory.get("compressed_kv")
        pr = memory.get("k_rope")
        if pc is None or pr is None:
            return False, "missing_compressed_memory"
        if pc.ndim != 3 or pr.ndim != 4 or pc.size(0) != B or pr.size(0) != B:
            return False, "bad_memory_shape"
        if pc.size(1) != pr.size(1) or pc.size(1) % 64 != 0:
            return False, "bad_memory_len"
        if pc.dtype != torch.bfloat16 or pr.dtype != torch.bfloat16:
            return False, "non_bf16_memory"
    return True, None


def run_fused_mla_forward(attn: NativeMLASelfAttention, x: torch.Tensor) -> torch.Tensor:
    ok, reason = can_use_fused_mla_pipeline(attn, x, memory=None)
    if not ok:
        _record_fallback(reason or "unknown")
        in_norm = _get_in_norm_from_holder(attn)
        if in_norm is not None:
            x = in_norm(x)
        return NativeMLASelfAttention.forward(attn, x)
    y, _ = run_fused_mla_logical_chunk(attn, x, memory=None, max_history_tokens=0)
    return y


def run_fused_mla_logical_chunk(
    attn: NativeMLASelfAttention,
    x: torch.Tensor,
    memory: dict[str, Any] | None = None,
    max_history_tokens: int = 0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    from .optimize import resolve_mla_recompute_prefix

    ok, reason = can_use_fused_mla_pipeline(
        attn, x, memory=memory, max_history_tokens=max_history_tokens
    )
    in_norm = _get_in_norm_from_holder(attn)
    if not ok:
        _record_fallback(reason or "unknown")
        if in_norm is not None:
            x = in_norm(x)
        return NativeMLASelfAttention.forward_logical_chunk(
            attn, x, memory=memory, max_history_tokens=max_history_tokens
        )

    # If block.attn_fuses_norm was installed but MLA_FUSE_IN_NORM=0 at runtime, apply ln_1 eagerly!
    if in_norm is not None and _resolve_mla_fuse_in_norm_policy() == "0":
        x = in_norm(x)
        in_norm = None

    prefix_c = None
    prefix_r = None
    top_m = 0
    recompute_prefix = True
    if memory is not None:
        pc = memory["compressed_kv"]
        pr = memory["k_rope"]
        if pc.size(1) > 0:
            prefix_c = pc.contiguous()
            prefix_r = pr.contiguous()
            top_m = _effective_remote_top_m(attn.hisa_enabled, attn.hisa_block_top_m, attn.remote_top_m)
            num_remote_blocks = prefix_c.size(1) // 64
            if top_m > num_remote_blocks:
                raise RuntimeError(
                    f"effective remote top_m={top_m} exceeds available remote blocks={num_remote_blocks}"
                )
            prefix_bytes = 2 * x.size(0) * attn.n_head * prefix_c.size(1) * 64 * 2
            n_mla_layers = int(getattr(attn, "_total_mla_layers", 1))
            recompute_prefix = resolve_mla_recompute_prefix(
                getattr(attn, "recompute_prefix_policy", "auto"),
                device=x.device,
                prefix_bytes=prefix_bytes,
                n_mla_layers=n_mla_layers,
            )

    kind = _gate_kind(attn.gated_attention_granularity, attn.gated_attention_head_specific)
    slim_act = _resolve_mla_slim_saved_act()
    need_kv_out = int(max_history_tokens) > 0
    has_te_linear = any(
        is_te_linear(m) for m in (attn.qkv_a_proj, attn.q_b_proj, attn.kv_b_proj, attn.o_proj)
    )
    res_req = None
    if in_norm is not None and torch.is_grad_enabled() and x.requires_grad:
        from speed.model.residual_passthrough import claim_residual_passthrough

        res_req = claim_residual_passthrough(x, "mla_fp8" if has_te_linear else "mla_bf16")

    if has_te_linear:
        if _te_FP8GlobalStateManager.fp8_graph_capturing():
            skip_fp8_weight_update = _te_FP8GlobalStateManager.get_skip_fp8_weight_update_tensor()
        else:
            skip_fp8_weight_update = None
        is_first_microbatch = _get_te_first_microbatch() if attn.training else None
        if skip_fp8_weight_update is not None:
            is_first_microbatch = False
        is_grad_enabled = torch.is_grad_enabled()
        recipe = _te_FP8GlobalStateManager.get_fp8_recipe()

        with contextlib.ExitStack() as stack:
            x_in = x
            activation_dtype = x.dtype
            q_map: dict[str, tuple[Any, Any, Any] | None] = {}
            for name, mod in (
                ("qkv_a", attn.qkv_a_proj),
                ("q_b", attn.q_b_proj),
                ("kv_b", attn.kv_b_proj),
                ("o", attn.o_proj),
            ):
                if is_te_linear(mod):
                    x_in = stack.enter_context(mod.prepare_forward(x_in, allow_non_contiguous=True))
                    activation_dtype = mod.activation_dtype
                    in_q, w_q, _, _, _, go_q = mod._get_quantizers(False, False, is_grad_enabled)
                    if (
                        in_q is None
                        or w_q is None
                        or (is_grad_enabled and go_q is None)
                        or _te_is_custom(in_q)
                        or _te_is_custom(w_q)
                        or (go_q is not None and _te_is_custom(go_q))
                        or not (hasattr(in_q, "scale") and hasattr(in_q, "amax"))
                        or getattr(in_q, "dtype", None) != _te_tex.DType.kFloat8E4M3
                    ):
                        raise RuntimeError(
                            f"Unsupported or missing TE DelayedScaling E4M3 quantizer for MLA.{name}"
                        )
                    q_map[name] = (in_q, w_q, go_q)
                else:
                    q_map[name] = None

            w_in_norm = in_norm.weight if in_norm is not None else None
            in_norm_eps = float(in_norm.eps) if in_norm is not None else 1e-5
            non_tensor_args = (
                attn.qkv_a_proj,
                attn.q_b_proj,
                attn.kv_b_proj,
                attn.o_proj,
                q_map["qkv_a"],
                q_map["q_b"],
                q_map["kv_b"],
                q_map["o"],
                recipe,
                is_first_microbatch,
                skip_fp8_weight_update,
                is_grad_enabled,
                activation_dtype,
                attn.n_head,
                float(attn.q_a_layernorm.eps),
                in_norm_eps,
                kind,
                attn.gated_attention_activation,
                top_m,
                attn.remote_route_tile,
                attn.remote_route_query_chunk,
                recompute_prefix,
                slim_act,
                need_kv_out,
                (
                    w_in_norm,
                    attn.qkv_a_proj.weight,
                    attn.q_a_layernorm.weight,
                    attn.kv_a_layernorm.weight,
                    attn.q_b_proj.weight,
                    attn.kv_b_proj.weight,
                    attn.o_proj.weight,
                ),
                res_req is not None,
            )
            if is_grad_enabled:
                mla_out = _FusedNoPEMLAFP8Func.apply(
                    x_in,
                    w_in_norm,
                    attn.qkv_a_proj.weight,
                    attn.q_a_layernorm.weight,
                    attn.kv_a_layernorm.weight,
                    attn.q_b_proj.weight,
                    attn.kv_b_proj.weight,
                    attn.o_proj.weight,
                    prefix_c,
                    prefix_r,
                    non_tensor_args,
                )
                if res_req is not None:
                    y_out, current_kv_norm, current_k_rope, x_res = mla_out
                    res_req.publish(x_res)
                else:
                    y_out, current_kv_norm, current_k_rope = mla_out
            else:
                y_out, current_kv_norm, current_k_rope = _FusedNoPEMLAFP8Func.forward(
                    None,
                    x_in,
                    w_in_norm,
                    attn.qkv_a_proj.weight,
                    attn.q_a_layernorm.weight,
                    attn.kv_a_layernorm.weight,
                    attn.q_b_proj.weight,
                    attn.kv_b_proj.weight,
                    attn.o_proj.weight,
                    prefix_c,
                    prefix_r,
                    non_tensor_args,
                )
    else:
        w_in_norm = in_norm.weight if in_norm is not None else None
        in_norm_eps = float(in_norm.eps) if in_norm is not None else 1e-5
        mla_out = _FusedNoPEMLAFunc.apply(
            x,
            attn.qkv_a_proj.weight,
            attn.q_a_layernorm.weight,
            attn.kv_a_layernorm.weight,
            attn.q_b_proj.weight,
            attn.kv_b_proj.weight,
            attn.o_proj.weight,
            prefix_c,
            prefix_r,
            attn.n_head,
            float(attn.q_a_layernorm.eps),
            kind,
            attn.gated_attention_activation,
            top_m,
            attn.remote_route_tile,
            attn.remote_route_query_chunk,
            recompute_prefix,
            (
                attn.qkv_a_proj.weight,
                attn.q_a_layernorm.weight,
                attn.kv_a_layernorm.weight,
                attn.q_b_proj.weight,
                attn.kv_b_proj.weight,
                attn.o_proj.weight,
            ),
            w_in_norm,
            in_norm_eps,
            slim_act,
            need_kv_out,
            w_in_norm,
            res_req is not None,
        )
        if res_req is not None:
            y_out, current_kv_norm, current_k_rope, x_res = mla_out
            res_req.publish(x_res)
        else:
            y_out, current_kv_norm, current_k_rope = mla_out

    new_memory = _retain_detached_compressed_mla_tail(
        prefix_c,
        prefix_r,
        current_kv_norm,
        current_k_rope,
        max_history_tokens=int(max_history_tokens),
    )
    return y_out, new_memory
