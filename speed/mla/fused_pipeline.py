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


def get_mla_pipeline_stats(reset: bool = False) -> dict[str, Any]:
    stats = dict(_MLA_PIPELINE_STATS)
    if reset:
        for k in list(_MLA_PIPELINE_STATS):
            _MLA_PIPELINE_STATS[k] = None if k == "last_fallback_reason" else 0
    return stats


def _record_fallback(reason: str) -> None:
    _MLA_PIPELINE_STATS["fallback_hits"] += 1
    _MLA_PIPELINE_STATS["last_fallback_reason"] = reason
    if os.environ.get("MLA_REQUIRE_FUSED", "0") == "1":
        raise RuntimeError(f"MLA_REQUIRE_FUSED=1 but fused BSHD pipeline bypassed: {reason}")


if _HAS_TRITON:

    # -----------------------------------------------------------------------
    # 1. Fused Strided Dual-RMSNorm Fwd & Dual-RMSNorm + dK_rope Bwd
    # -----------------------------------------------------------------------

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
    ):
        """Reduce both partial dW_q and dW_kv in one 2-CTA launch (replaces 2x reduce + 2x cast)."""
        which = tl.program_id(0)
        cols = tl.arange(0, BR)
        m_c = cols < R
        acc = tl.zeros((BR,), dtype=tl.float32)
        base = which.to(tl.int64) * NUM_GROUPS * R
        for g in range(0, NUM_GROUPS):
            acc += tl.load(PW + base + g.to(tl.int64) * R + cols, mask=m_c, other=0.0)
        if which == 0:
            tl.store(DWQ + cols, acc.to(DWQ.dtype.element_ty), mask=m_c)
        else:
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
        """Zero-spill QT=64/32 W=4 dK/dV kernel (HOIST_DP=True @ QT=64 Triton <3.6: 221 regs, 0 spills):
        - Reads contiguous DO_BHTD (free from _fused_gate_bwd_kernel) + pre-transposed kt/vt
        - Single LSE_log2 + FFMA logit scaling; HOIST_DP=True hoists dp=do@vt & reuses pdp=p*dp,
          while HOIST_DP=False serializes lifetimes for 0 spills on Triton >=3.6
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
        route_chunks = []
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
            route_chunks.append(torch.topk(scores, k=top_m, dim=-1, largest=True, sorted=True).indices)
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


class _FusedNoPEMLAFunc(torch.autograd.Function):
    """End-to-end zero-copy BSHD NoPE-Landmark MLA forward + backward autograd Function."""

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

        # 1. qkv_a_proj GEMM -> qkv_latent [M, L]
        qkv_latent = torch.matmul(x2d, w_qkv_a.t())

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

        # 3. q_b_proj & kv_b_proj GEMMs directly in BSHD layout + 2D tiled K-only pack!
        q_bshd = torch.matmul(q_norm, w_q_b.t()).view(B, T, H, D)
        kv_bshd = torch.matmul(kv_norm, w_kv_b.t()).view(B, T, H, 112)
        k_bhtd = torch.empty((B, H, T, D), device=x.device, dtype=x.dtype)
        _mla_pack_k_bhtd_fwd_kernel[(triton.cdiv(T, 32), B * H)](
            kv_bshd,
            qkv_latent,
            k_bhtd,
            T,
            H=H,
            R=R,
            L_STRIDE=L,
            BLOCK_T=32,
            num_warps=4,
        )

        # 4. Optional sparse remote routing + true-skip prefix expansion
        has_remote = prefix_c is not None and prefix_r is not None
        routes = None
        active_mask = None
        prefix_k = None
        prefix_v = None
        np_len = 0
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
            np_len = int(prefix_k.size(2))

        # 5. Single-pass 3-CTA/SM BSHD Landmark Attention Fwd (single LSE_log2, 0-spill!)
        out_bshd = torch.empty((B, T, H, D), device=x.device, dtype=x.dtype)
        lse_buf = torch.empty((B * H, T), device=x.device, dtype=torch.float32)
        dummy_ptr = q_bshd
        cc_major = torch.cuda.get_device_capability(x.device)[0]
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

        # 6. Zero-copy Strided Gate + o_proj (reads BSHD out_bshd & qkv_latent gate slice directly!)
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

        # Save minimal tensors (zero duplicate y_contig, gate_contig, q_heads, current_v; single lse_buf!)
        if has_remote:
            _MLA_PIPELINE_STATS["remote_fused_hits"] += 1
            if recompute_prefix:
                _MLA_PIPELINE_STATS["prefix_recompute_hits"] += 1
                ctx.save_for_backward(
                    x2d, w_qkv_a, w_q_norm, w_kv_norm, w_q_b, w_kv_b, w_o,
                    qkv_latent, q_norm, kv_norm, rstd,
                    q_bshd, k_bhtd, kv_bshd, out_bshd, lse_buf,
                    routes, active_mask, prefix_c.detach(), prefix_r.detach(),
                )
            else:
                _MLA_PIPELINE_STATS["prefix_cached_hits"] += 1
                ctx.save_for_backward(
                    x2d, w_qkv_a, w_q_norm, w_kv_norm, w_q_b, w_kv_b, w_o,
                    qkv_latent, q_norm, kv_norm, rstd,
                    q_bshd, k_bhtd, kv_bshd, out_bshd, lse_buf,
                    routes, prefix_k, prefix_v,
                )
        else:
            _MLA_PIPELINE_STATS["local_fused_hits"] += 1
            ctx.save_for_backward(
                x2d, w_qkv_a, w_q_norm, w_kv_norm, w_q_b, w_kv_b, w_o,
                qkv_latent, q_norm, kv_norm, rstd,
                q_bshd, k_bhtd, kv_bshd, out_bshd, lse_buf,
            )

        ctx.meta = (
            B, T, C, H, R, L, float(eps), int(gate_kind), str(gate_act),
            bool(has_remote), int(top_m), bool(recompute_prefix),
        )
        # Return detached kv_norm & k_rope_slice for history retention without breaking autograd
        kv_out = kv_norm.detach().view(B, T, R)
        k_rope_view = qkv_latent[:, 2 * R : 2 * R + 16].detach().view(B, T, 1, 16)
        ctx.mark_non_differentiable(kv_out, k_rope_view)
        return y_out, kv_out, k_rope_view

    @staticmethod
    def backward(ctx, grad_y, _grad_kv_norm_unused, _grad_kr_unused):
        if grad_y is None:
            return (None,) * 17
        (
            B, T, C, H, R, L, eps, gate_kind, gate_act,
            has_remote, top_m, recompute_prefix,
        ) = ctx.meta
        M = B * T
        D = 64
        scale = 1.0 / math.sqrt(D)
        saved = ctx.saved_tensors
        (
            x2d, w_qkv_a, w_q_norm, w_kv_norm, w_q_b, w_kv_b, w_o,
            qkv_latent, q_norm, kv_norm, rstd,
            q_bshd, k_bhtd, kv_bshd, out_bshd, lse_buf,
        ) = saved[:16]

        routes = None
        prefix_k = None
        prefix_v = None
        np_len = 0
        if has_remote:
            if recompute_prefix:
                routes, active_mask, prefix_c, prefix_r = saved[16:20]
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
                routes, prefix_k, prefix_v = saved[16:19]
            np_len = int(prefix_k.size(2))

        # Pre-allocate SINGLE dqkv_latent [M, L] buffer (ZERO CatArrayBatchedCopy!)
        dqkv_latent = torch.empty((M, L), device=x2d.device, dtype=x2d.dtype)

        # 1. o_proj backward dx GEMM -> grad_gated [M, H*D]
        go = grad_y.reshape(M, C).contiguous()
        grad_gated = torch.matmul(go, w_o)

        # 2. Fused Gate Bwd + In-Register Delta + Direct Scatter into dqkv_latent[:, 2R+16:]!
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

        # Write grad_y directly into contiguous do_bhtd [B, H, T, D] for FREE (0 extra launches/bytes!)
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
            # Shared gate (kind 1 or 3): copy tiny reduced gradient into dqkv_latent
            dgate_slice.copy_(dgate_ret.reshape(M, -1))

        # 3. o_proj dW GEMM
        dw_o = torch.matmul(go.t(), gated_2d).to(dtype=w_o.dtype)
        del gated_2d, grad_gated

        # 4. Single-Pass Hybrid BSHD/BHTD Landmark dQ (Local + Optional Remote, S=3 48 KiB SMEM, 0-spill!)
        dq_bshd = torch.empty((B, T, H, D), device=x2d.device, dtype=x2d.dtype)
        dummy_ptr = q_bshd
        cc_major = torch.cuda.get_device_capability(x2d.device)[0]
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

        # 5. Direct BSHD dK_nope/dV -> dkv_bshd [B, T, H, 112] + dK_rope_partial [B, H, T, 16] (0-spill!)
        dkv_bshd = torch.empty((B, T, H, 112), device=x2d.device, dtype=x2d.dtype)
        dkr_partial = torch.empty((B, H, T, 16), device=x2d.device, dtype=x2d.dtype)
        dkdv_qt, dkdv_warps, dkdv_stages = _resolve_dkdv_bshd_cfg(x2d.device)
        dkdv_hoist_dp = _resolve_dkdv_hoist_dp(x2d.device, dkdv_qt)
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
        del do_bhtd, delta_buf

        # 6. q_b_proj & kv_b_proj backward GEMMs (zero pack_bwd!)
        dq_2d = dq_bshd.view(M, H * D)
        dkv_2d = dkv_bshd.view(M, H * 112)
        dq_norm = torch.matmul(dq_2d, w_q_b)
        dw_q_b = torch.matmul(dq_2d.t(), q_norm).to(dtype=w_q_b.dtype)
        dkv_norm = torch.matmul(dkv_2d, w_kv_b)
        dw_kv_b = torch.matmul(dkv_2d.t(), kv_norm).to(dtype=w_kv_b.dtype)
        del dq_bshd, dkv_bshd, dq_2d, dkv_2d

        # 7. Unified 3-lane Dual-RMSNorm + dK_rope Bwd writing directly into dqkv_latent[:, 0:2R+16]
        group_m = 64
        num_groups = triton.cdiv(M, group_m)
        pw = torch.empty((2, num_groups, R), device=x2d.device, dtype=torch.float32)
        br = 1 << (R - 1).bit_length()
        _mla_dual_rmsnorm_krope_bwd_kernel[(num_groups, 3)](
            qkv_latent,
            w_q_norm,
            w_kv_norm,
            dq_norm,
            dkv_norm,
            rstd,
            dkr_partial,
            dqkv_latent,
            pw,
            M,
            T,
            H=H,
            R=R,
            L=L,
            GROUP_M=group_m,
            BR=br,
            num_warps=4,
        )
        dw_q_norm = torch.empty_like(w_q_norm)
        dw_kv_norm = torch.empty_like(w_kv_norm)
        _mla_dual_dw_reduce_kernel[(2,)](
            pw,
            dw_q_norm,
            dw_kv_norm,
            num_groups,
            R=R,
            BR=br,
            num_warps=4,
        )
        del dq_norm, dkv_norm, dkr_partial, pw

        # 8. qkv_a_proj backward GEMMs (ZERO CatArrayBatchedCopy!)
        dx = torch.matmul(dqkv_latent, w_qkv_a).view(B, T, C)
        dw_qkv_a = torch.matmul(dqkv_latent.t(), x2d).to(dtype=w_qkv_a.dtype)
        return (
            dx,
            dw_qkv_a,
            dw_q_norm,
            dw_kv_norm,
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
        )


def can_use_fused_mla_pipeline(
    attn: NativeMLASelfAttention,
    x: torch.Tensor,
    *,
    memory: dict[str, Any] | None = None,
    max_history_tokens: int = 0,
) -> tuple[bool, str | None]:
    if os.environ.get("MLA_FUSED_PIPELINE", "1") != "1":
        return False, "env_disabled:MLA_FUSED_PIPELINE=0"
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
    B, T, _ = x.shape
    if T <= 0 or (T % 64) != 0:
        return False, f"unaligned_T:{T}"
    for nm, mod in (
        ("qkv_a_proj", attn.qkv_a_proj),
        ("q_b_proj", attn.q_b_proj),
        ("kv_b_proj", attn.kv_b_proj),
        ("o_proj", attn.o_proj),
    ):
        if type(mod) is not nn.Linear or mod.bias is not None or mod.weight.dtype != torch.bfloat16:
            return False, f"non_standard_linear:{nm}"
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
    if not ok:
        _record_fallback(reason or "unknown")
        return NativeMLASelfAttention.forward_logical_chunk(
            attn, x, memory=memory, max_history_tokens=max_history_tokens
        )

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
    y_out, current_kv_norm, current_k_rope = _FusedNoPEMLAFunc.apply(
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
    )
    new_memory = _retain_detached_compressed_mla_tail(
        prefix_c,
        prefix_r,
        current_kv_norm,
        current_k_rope,
        max_history_tokens=int(max_history_tokens),
    )
    return y_out, new_memory
