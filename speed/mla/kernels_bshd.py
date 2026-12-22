"""BSHD NoPE-Landmark MLA Triton kernels, launchers, and pipeline telemetry."""

from __future__ import annotations

import math
import os
from typing import Any

import torch
import torch.nn as nn

from speed.common_wgrad import (
    TRITON_AVAILABLE as _HAS_TRITON,
    tl,
    transpose_e4m3_2d as _transpose_e4m3_2d,
    triton,
)
from speed.landmark.mla_prefix import expand_mla_k_only, expand_mla_prefix

from .config import (
    _effective_remote_top_m,
    _hisa_token_prune_active,
    _resolve_dkdv_default_cfg,
    _resolve_dkdv_hoist_dp,
)
from .native import NativeMLASelfAttention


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
    "umolt_fp8_norm_linear_hits": 0,
    "umolt_fp8_norm_linear_strided_hits": 0,
    "umolt_fp8_norm_linear_fallback_hits": 0,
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
else:
    _mla_rmsnorm_bf16_fwd_kernel = None  # type: ignore[assignment]
    _mla_dual_rmsnorm_fp8_fwd_kernel = None  # type: ignore[assignment]
    _mla_dual_rmsnorm_fwd_kernel = None  # type: ignore[assignment]
    _mla_dual_rmsnorm_krope_bwd_kernel = None  # type: ignore[assignment]
    _mla_dual_dw_reduce_kernel = None  # type: ignore[assignment]
    _mla_remote_score_bshd_kernel = None  # type: ignore[assignment]
    _mla_pack_k_bhtd_fwd_kernel = None  # type: ignore[assignment]
    _mla_landmark_bshd_fwd_kernel = None  # type: ignore[assignment]
    _mla_landmark_bshd_dq_kernel = None  # type: ignore[assignment]
    _mla_landmark_bshd_dkdv_kernel = None  # type: ignore[assignment]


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
    k_norm_weight: torch.Tensor | None = None,
    k_norm_eps: float = 1e-6,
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
            k_norm_weight=k_norm_weight,
            k_norm_eps=k_norm_eps,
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
    active_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    B, T = int(q_bshd.size(0)), int(q_bshd.size(1))
    D = 64
    cc_major = torch.cuda.get_device_capability(q_bshd.device)[0]

    # Optional SM120a TMA FP8 Landmark forward fast path (fail-closed when REQUIRE=1).
    from .sm120_fp8_attn import (
        can_use_mla_sm120_fp8_fwd,
        parse_mla_sm120_fp8_attn_env,
        record_mla_sm120_fp8_attn_fallback,
        run_mla_landmark_fwd_sm120_fp8,
    )

    sm120_cfg = parse_mla_sm120_fp8_attn_env()
    if sm120_cfg.fwd_enabled:
        ok, reason = can_use_mla_sm120_fp8_fwd(
            q_bshd,
            kv_bshd,
            qkv_latent,
            has_remote=has_remote,
            prefix_k=prefix_k,
            prefix_v=prefix_v,
            routes=routes,
            cfg=sm120_cfg,
        )
        if ok:
            try:
                out_bshd, lse_buf, _packed = run_mla_landmark_fwd_sm120_fp8(
                    q_bshd,
                    kv_bshd,
                    qkv_latent,
                    prefix_k,
                    prefix_v,
                    routes,
                    active_mask=active_mask,
                    R=R,
                    L_phys=L_phys,
                    scale=scale,
                    has_remote=has_remote,
                    cfg=sm120_cfg,
                )
                _MLA_PIPELINE_STATS["lse_log2_hits"] += 1
                if slim_act:
                    _WAVE24_MLA_STATS["slim_act_hits"] += 1
                    return out_bshd, lse_buf, None
                # Non-slim fallback still materializes BF16 k_bhtd for legacy Triton bwd.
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
                return out_bshd, lse_buf, k_bhtd
            except Exception as exc:
                record_mla_sm120_fp8_attn_fallback(
                    f"runtime_error:{type(exc).__name__}:{exc}",
                    require=sm120_cfg.require,
                )
        else:
            record_mla_sm120_fp8_attn_fallback(reason, require=sm120_cfg.require)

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
    out_bshd: torch.Tensor | None = None,
    active_mask: torch.Tensor | None = None,
    do_fp8: torch.Tensor | None = None,
    scale_do: torch.Tensor | None = None,
    delta_fp8: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T = int(q_bshd.size(0)), int(q_bshd.size(1))
    D = 64

    # Optional SM120a TMA FP8 Landmark backward fast path (fail-closed when REQUIRE=1).
    from .sm120_fp8_attn import (
        can_use_mla_sm120_fp8_bwd,
        parse_mla_sm120_fp8_attn_env,
        record_mla_sm120_fp8_attn_fallback,
        run_mla_landmark_bwd_sm120_fp8,
    )

    sm120_cfg = parse_mla_sm120_fp8_attn_env()
    if sm120_cfg.bwd_enabled:
        ok, reason = can_use_mla_sm120_fp8_bwd(
            q_bshd,
            kv_bshd,
            qkv_latent,
            do_bhtd,
            lse_buf,
            delta_buf,
            has_remote=has_remote,
            prefix_k=prefix_k,
            prefix_v=prefix_v,
            routes=routes,
            cfg=sm120_cfg,
        )
        if ok:
            try:
                return run_mla_landmark_bwd_sm120_fp8(
                    q_bshd,
                    kv_bshd,
                    qkv_latent,
                    do_bhtd,
                    lse_buf,
                    delta_buf,
                    prefix_k,
                    prefix_v,
                    routes,
                    out_bshd=out_bshd,
                    active_mask=active_mask,
                    do_fp8=do_fp8,
                    scale_do=scale_do,
                    delta_fp8=delta_fp8,
                    R=R,
                    L_phys=L_phys,
                    scale=scale,
                    has_remote=has_remote,
                    cfg=sm120_cfg,
                )
            except Exception as exc:
                record_mla_sm120_fp8_attn_fallback(
                    f"bwd_runtime_error:{type(exc).__name__}:{exc}",
                    require=sm120_cfg.require,
                )
        else:
            record_mla_sm120_fp8_attn_fallback(reason, require=sm120_cfg.require)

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


