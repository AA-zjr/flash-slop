"""Wave 24 MLA Task A: Standalone TileLang 5-Dot seqk_parallel Fused Landmark
Backward + Packless-K Forward.

Eliminates:
  1. ``_mla_pack_k_bhtd_fwd_kernel`` and the 40 MiB/layer ``k_bhtd`` tensor by
     loading ``K_nope = kv_bshd[..., :48]`` and broadcast ``K_rope =
     qkv_latent[:, 2*r_rank : 2*r_rank+16]`` (via ``qkv_latent.stride(0)`` so
     both unpadded ``L=548`` and padded ``L=560`` work zero-copy) directly into
     the ``[64, 64]`` K tile inside both forward and backward kernels.
  2. Split local backward recomputation (7 MMAs across 2 launches -> 5 MMAs in
     1 ``seqk_parallel`` TileLang kernel ``_mla_landmark_local_seqk_bwd_tl``)
     with Head-Grouped L2 Swizzle (``group_h=4``, 16 MiB active ``dq_accum``
     working set inside 96 MiB L2) and LPT ordering (heavy ``kb=0`` first).
  3. ``torch.zeros()`` on ``dq_accum`` when ``has_remote=True`` by initializing
     ``dq_accum`` directly via ``tl.store`` inside ``_mla_remote_only_dq_kernel``.

NOTE: Do NOT enable PEP 563 postponed evaluation of annotations in this file
because TileLang ``@T.prim_func`` evaluates parameter type annotations at runtime.
"""

import functools
import os
import re
import subprocess
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch

_LOG2E = 1.4426950408889634
_VALID_ENABLE_MODES = frozenset({"auto", "0", "1"})
_VALID_BOOL_FLAGS = frozenset({"0", "1"})

_HAS_TRITON = True
try:
    import triton
    import triton.language as tl
except ImportError:
    _HAS_TRITON = False
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]

_TILELANG_MOD: Any = None
_TILELANG_CHECKED: bool = False
_TILELANG_IMPORT_ERR: Optional[str] = None
T: Any = None


def _get_tilelang():
    """Lazily import ``tilelang`` once; return module or None."""
    global _TILELANG_MOD, _TILELANG_CHECKED, _TILELANG_IMPORT_ERR, T
    if not _TILELANG_CHECKED:
        _TILELANG_CHECKED = True
        try:
            import tilelang  # type: ignore[import-not-found]
            import tilelang.language as _T  # type: ignore[import-not-found]

            _TILELANG_MOD = tilelang
            T = _T
            _TILELANG_IMPORT_ERR = None
        except Exception as exc:
            _TILELANG_MOD = None
            T = None
            _TILELANG_IMPORT_ERR = f"{type(exc).__name__}: {exc}"
    return _TILELANG_MOD


def is_tilelang_available() -> bool:
    return _get_tilelang() is not None


def get_tilelang_import_error() -> Optional[str]:
    _get_tilelang()
    return _TILELANG_IMPORT_ERR


# ---------------------------------------------------------------------------
# Fail-closed env validators & runtime stats
# ---------------------------------------------------------------------------

_MLA_TL_BWD_STATS: Dict[str, Any] = {
    "seqk_tl_bwd_hits": 0,
    "remote_dq_init_hits": 0,
    "packless_fwd_hits": 0,
    "packless_bwd_hits": 0,
    "fallback_hits": 0,
    "last_fallback_reason": None,
}


def get_mla_tilelang_bwd_stats(reset: bool = False) -> Dict[str, Any]:
    stats = dict(_MLA_TL_BWD_STATS)
    if reset:
        for k in list(_MLA_TL_BWD_STATS):
            _MLA_TL_BWD_STATS[k] = None if k == "last_fallback_reason" else 0
    return stats


def _record_fallback(reason: str) -> None:
    _MLA_TL_BWD_STATS["fallback_hits"] += 1
    _MLA_TL_BWD_STATS["last_fallback_reason"] = reason


def validate_mla_packless_k_env() -> str:
    """Fail-closed validation of ``MLA_PACKLESS_K`` (default ``"0"``, opt-in via ``"1"``/``"auto"``)."""
    packless_mode = os.environ.get("MLA_PACKLESS_K", "0").strip().lower()
    if packless_mode not in _VALID_ENABLE_MODES:
        raise RuntimeError(
            f"MLA_PACKLESS_K must be one of {sorted(_VALID_ENABLE_MODES)}, got {packless_mode!r}"
        )
    return packless_mode


def validate_mla_tilelang_bwd_env() -> Tuple[str, bool]:
    """Fail-closed validation of Wave 24 MLA TileLang backward & packless env vars (default ``"0"``, opt-in)."""
    mode = os.environ.get("MLA_TILELANG_FUSED_BWD", "0").strip().lower()
    if mode not in _VALID_ENABLE_MODES:
        raise RuntimeError(
            f"MLA_TILELANG_FUSED_BWD must be one of {sorted(_VALID_ENABLE_MODES)}, got {mode!r}"
        )
    req_raw = os.environ.get("MLA_REQUIRE_TILELANG_FUSED_BWD", "0").strip()
    if req_raw not in _VALID_BOOL_FLAGS:
        raise RuntimeError(
            f"MLA_REQUIRE_TILELANG_FUSED_BWD must be '0' or '1', got {req_raw!r}"
        )
    validate_mla_packless_k_env()
    require = req_raw == "1"
    if require and mode == "0":
        raise RuntimeError(
            "MLA_REQUIRE_TILELANG_FUSED_BWD=1 conflicts with MLA_TILELANG_FUSED_BWD=0"
        )
    return mode, require


# ---------------------------------------------------------------------------
# Eligibility checks (fail-closed)
# ---------------------------------------------------------------------------


def _check_qkv_latent(
    qkv_latent: Optional[torch.Tensor],
    *,
    expected_rows: int,
    r_rank: int,
    device: torch.device,
) -> Optional[str]:
    if qkv_latent is None:
        return "missing_qkv_latent"
    if not qkv_latent.is_cuda:
        return "qkv_latent_non_cuda"
    if qkv_latent.device != device:
        return "qkv_latent_device_mismatch"
    if qkv_latent.dtype != torch.bfloat16:
        return f"qkv_latent_dtype={qkv_latent.dtype}"
    if qkv_latent.ndim != 2:
        return f"qkv_latent_ndim={qkv_latent.ndim}"
    if int(qkv_latent.shape[0]) != expected_rows:
        return f"qkv_latent_rows={qkv_latent.shape[0]}!=expected={expected_rows}"
    if int(r_rank) <= 0:
        return f"invalid_r_rank={r_rank}"
    min_cols = 2 * int(r_rank) + 16
    if int(qkv_latent.shape[1]) < min_cols:
        return f"qkv_latent_cols={qkv_latent.shape[1]}<min={min_cols}"
    if int(qkv_latent.stride(1)) != 1:
        return f"qkv_latent_stride1={qkv_latent.stride(1)}!=1"
    if int(qkv_latent.stride(0)) < min_cols:
        return f"qkv_latent_stride0={qkv_latent.stride(0)}<min={min_cols}"
    if expected_rows > 0 and ((expected_rows - 1) * int(qkv_latent.stride(0)) + min_cols) >= (1 << 31):
        return "qkv_latent_flat_index_overflow"
    return None


def can_use_mla_packless_k(
    q_bshd: torch.Tensor,
    kv_bshd: torch.Tensor,
    qkv_latent: torch.Tensor,
    *,
    r_rank: int,
) -> Tuple[bool, str]:
    """Check whether packless-K MLA Landmark forward can service this call."""
    packless_mode = validate_mla_packless_k_env()
    if packless_mode == "0":
        return False, "disabled"

    reason: Optional[str] = None
    if not _HAS_TRITON:
        reason = "triton_unavailable"
    elif not (q_bshd.is_cuda and kv_bshd.is_cuda and qkv_latent.is_cuda):
        reason = "non_cuda"
    elif q_bshd.device != kv_bshd.device:
        reason = "device_mismatch"
    elif q_bshd.dtype != torch.bfloat16 or kv_bshd.dtype != torch.bfloat16:
        reason = f"unsupported_dtype:q={q_bshd.dtype},kv={kv_bshd.dtype}"
    elif q_bshd.ndim != 4 or kv_bshd.ndim != 4:
        reason = f"unsupported_ndim:q={q_bshd.ndim},kv={kv_bshd.ndim}"
    elif not q_bshd.is_contiguous() or not kv_bshd.is_contiguous():
        reason = "non_contiguous_q_or_kv"
    else:
        B, T, H, D = q_bshd.shape
        if B <= 0 or H <= 0 or T <= 0 or (T % 64) != 0 or D != 64:
            reason = f"unsupported_q_shape={tuple(q_bshd.shape)}"
        elif tuple(kv_bshd.shape) != (B, T, H, 112):
            reason = f"unsupported_kv_shape={tuple(kv_bshd.shape)}"
        else:
            reason = _check_qkv_latent(
                qkv_latent,
                expected_rows=B * T,
                r_rank=int(r_rank),
                device=q_bshd.device,
            )

    if reason is not None:
        _record_fallback(f"packless:{reason}")
        return False, reason
    return True, "ok"


def can_use_mla_tilelang_bwd(
    q_bshd: torch.Tensor,
    kv_bshd: torch.Tensor,
    do_bhtd: torch.Tensor,
    lse_buf: torch.Tensor,
    delta_buf: torch.Tensor,
    *,
    k_bhtd: Optional[torch.Tensor] = None,
    qkv_latent: Optional[torch.Tensor] = None,
    r_rank: int = 256,
) -> Tuple[bool, str]:
    """Check whether Wave 24 5-dot seqk_parallel TileLang MLA backward is eligible."""
    mode, require = validate_mla_tilelang_bwd_env()
    if mode == "0":
        _record_fallback("disabled")
        return False, "disabled"

    packless_mode = validate_mla_packless_k_env()
    reason: Optional[str] = None

    if not is_tilelang_available():
        reason = f"tilelang_unavailable ({get_tilelang_import_error()})"
    elif not (
        q_bshd.is_cuda
        and kv_bshd.is_cuda
        and do_bhtd.is_cuda
        and lse_buf.is_cuda
        and delta_buf.is_cuda
    ):
        reason = "non_cuda"
    elif (
        kv_bshd.device != q_bshd.device
        or do_bhtd.device != q_bshd.device
        or lse_buf.device != q_bshd.device
        or delta_buf.device != q_bshd.device
    ):
        reason = "device_mismatch"
    else:
        cc_major = int(torch.cuda.get_device_capability(q_bshd.device)[0])
        smem_optin = int(
            getattr(torch.cuda.get_device_properties(q_bshd.device), "shared_memory_per_block_optin", 0)
        )
        if cc_major < 8:
            reason = f"unsupported_cc_major={cc_major}"
        elif smem_optin < 48 * 1024:
            reason = f"smem_optin_too_small={smem_optin}"
        elif (
            q_bshd.dtype != torch.bfloat16
            or kv_bshd.dtype != torch.bfloat16
            or do_bhtd.dtype != torch.bfloat16
        ):
            reason = f"unsupported_bf16_dtype:q={q_bshd.dtype},kv={kv_bshd.dtype},do={do_bhtd.dtype}"
        elif lse_buf.dtype != torch.float32 or delta_buf.dtype != torch.float32:
            reason = f"unsupported_stat_dtype:lse={lse_buf.dtype},delta={delta_buf.dtype}"
        elif q_bshd.ndim != 4 or kv_bshd.ndim != 4 or do_bhtd.ndim != 4:
            reason = f"unsupported_ndim:q={q_bshd.ndim},kv={kv_bshd.ndim},do={do_bhtd.ndim}"
        elif not (
            q_bshd.is_contiguous()
            and kv_bshd.is_contiguous()
            and do_bhtd.is_contiguous()
            and lse_buf.is_contiguous()
            and delta_buf.is_contiguous()
        ):
            reason = "non_contiguous_inputs"
        else:
            B, T, H, D = q_bshd.shape
            if B <= 0 or H <= 0 or T <= 0 or (T % 64) != 0 or D != 64:
                reason = f"unsupported_q_shape={tuple(q_bshd.shape)}"
            elif tuple(kv_bshd.shape) != (B, T, H, 112):
                reason = f"unsupported_kv_shape={tuple(kv_bshd.shape)}"
            elif tuple(do_bhtd.shape) != (B, H, T, 64):
                reason = f"unsupported_do_shape={tuple(do_bhtd.shape)}"
            elif tuple(lse_buf.shape) != (B * H, T):
                reason = f"unsupported_lse_shape={tuple(lse_buf.shape)}"
            elif tuple(delta_buf.shape) != (B * H, T):
                reason = f"unsupported_delta_shape={tuple(delta_buf.shape)}"
            elif k_bhtd is not None:
                if not k_bhtd.is_cuda or k_bhtd.device != q_bshd.device:
                    reason = "k_bhtd_device_mismatch"
                elif k_bhtd.dtype != torch.bfloat16:
                    reason = f"k_bhtd_dtype={k_bhtd.dtype}"
                elif not k_bhtd.is_contiguous():
                    reason = "k_bhtd_non_contiguous"
                elif tuple(k_bhtd.shape) != (B, H, T, 64):
                    reason = f"unsupported_k_shape={tuple(k_bhtd.shape)}"
            else:
                if packless_mode == "0":
                    reason = "packless_disabled"
                elif qkv_latent is None:
                    reason = "missing_k_bhtd_and_qkv_latent"
                else:
                    reason = _check_qkv_latent(
                        qkv_latent,
                        expected_rows=B * T,
                        r_rank=int(r_rank),
                        device=q_bshd.device,
                    )

    if reason is not None:
        if require:
            raise RuntimeError(
                f"MLA_REQUIRE_TILELANG_FUSED_BWD=1 but TileLang fused MLA backward is ineligible: {reason}"
            )
        _record_fallback(reason)
        return False, reason

    return True, "ok"


# ---------------------------------------------------------------------------
# Triton Kernels: Packless-K Forward & Remote-Only dQ Init
# ---------------------------------------------------------------------------

if _HAS_TRITON:

    @triton.jit(do_not_specialize=["NQ", "NP", "stride_a_row"])
    def _mla_landmark_packless_bshd_fwd_kernel(
        Q,
        KV,
        A,
        PrefixK,
        PrefixV,
        Routes,
        Out,
        LSE_out,
        NQ,
        NP,
        stride_a_row,
        H: tl.constexpr,
        R: tl.constexpr,
        SCALE: tl.constexpr,
        HAS_REMOTE: tl.constexpr,
        TOPM: tl.constexpr,
    ):
        """Single-pass 3-CTA/SM Packless-K BSHD Landmark forward (BLK=64, D=64, W=4, S=2, maxnreg=168).

        Loads K_nope = KV[..., :48] and broadcast K_rope = A[:, 2*R : 2*R+16] (using
        dynamic stride_a_row so both unpadded L=548 and padded L=560 work zero-copy)
        directly into the [64, 64] K tile, eliminating _mla_pack_k_bhtd_fwd_kernel and
        the 40 MiB/layer k_bhtd buffer.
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
        is_nope = offs_d < 48
        d_nope = tl.where(is_nope, offs_d, 0)
        d_rope = tl.where(is_nope, 0, offs_d - 48)

        sqt: tl.constexpr = H * D
        skvt: tl.constexpr = H * KV_H_STRIDE
        bh_nq = bh.to(tl.int64) * NQ
        b_nq = b.to(tl.int64) * NQ
        stride_a_i64 = stride_a_row.to(tl.int64)

        q_vals = tl.load(Q + (b_nq + offs_m[:, None]) * sqt + h * D + offs_d[None, :])

        m_prev = tl.zeros([BLK], dtype=tl.float32) - float("inf")
        l_prev = tl.zeros([BLK], dtype=tl.float32)
        acc = tl.zeros([BLK, D], dtype=tl.float32)

        # Phase 1: Sparse remote blocks (route_tile == 64 == BLK)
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

        # Phase 2: Local historical blocks 0 .. start_m - 1 (packless K_nope + K_rope & BSHD V)
        kn_base = KV + b_nq * skvt + h * KV_H_STRIDE
        v_base = kn_base + 48
        kr_base = A + b_nq * stride_a_i64 + 2 * R
        for kb in range(0, start_m):
            n_cur = kb * BLK + offs_n
            n_kv = n_cur[:, None] * skvt
            n_a = n_cur[:, None].to(tl.int64) * stride_a_i64
            kn = tl.load(kn_base + n_kv + d_nope[None, :], mask=is_nope[None, :], other=0.0)
            kr = tl.load(kr_base + n_a + d_rope[None, :], mask=(~is_nope)[None, :], other=0.0)
            k_vals = tl.where(is_nope[None, :], kn, kr)
            v_vals = tl.load(v_base + n_kv + offs_d[None, :])
            qk = tl.dot(q_vals, tl.trans(k_vals), allow_tf32=False) * SCALE_LOG2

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
        n_kv = n_cur[:, None] * skvt
        n_a = n_cur[:, None].to(tl.int64) * stride_a_i64
        kn = tl.load(kn_base + n_kv + d_nope[None, :], mask=is_nope[None, :], other=0.0)
        kr = tl.load(kr_base + n_a + d_rope[None, :], mask=(~is_nope)[None, :], other=0.0)
        k_vals = tl.where(is_nope[None, :], kn, kr)
        v_vals = tl.load(v_base + n_kv + offs_d[None, :])
        offs_m_real = offs_m + tl.where(tl.arange(0, BLK) == BLK - 1, -1, 0)
        qk = tl.dot(q_vals, tl.trans(k_vals), allow_tf32=False)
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

    @triton.jit(do_not_specialize=["NQ", "NP"])
    def _mla_remote_only_dq_kernel(
        Q,
        PrefixK,
        PrefixV,
        Routes,
        DO_BHTD,
        LSE_in,
        Delta,
        DQ_ACCUM,
        NQ,
        NP,
        H: tl.constexpr,
        SCALE: tl.constexpr,
        TOPM: tl.constexpr,
    ):
        """Step A remote-only sparse TOPM 3-dot dQ initializer (W=4, S=3, 0 spills).

        Computes ONLY the sparse remote TOPM dQ contribution (scaled by SCALE) and
        writes directly via tl.store into FP32 DQ_ACCUM [B, T, H, 64] (zero torch.zeros()!).
        """
        BLK: tl.constexpr = 64
        D: tl.constexpr = 64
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
        pid = rem // cur_group_h

        b = bh // H
        h = bh - b * H
        rows = pid * BLK + tl.arange(0, BLK)
        cols = tl.arange(0, BLK)
        dims = tl.arange(0, D)
        is_lm = (cols == BLK - 1)[None, :]

        sqt: tl.constexpr = H * D
        bh_nq = bh.to(tl.int64) * NQ
        b_nq = b.to(tl.int64) * NQ

        q_off = (b_nq + rows[:, None]) * sqt + h * D + dims[None, :]
        q = tl.load(Q + q_off)
        do = tl.load(DO_BHTD + (bh_nq + rows[:, None]) * D + dims[None, :])
        lse_log2 = tl.load(LSE_in + bh_nq + rows).to(tl.float32)
        delta = tl.load(Delta + bh_nq + rows).to(tl.float32)
        dq = tl.zeros((BLK, D), dtype=tl.float32)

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
            safe_g = tl.where(gate > 1.0e-30, gate, 1.0)
            inv_g = tl.where(gate > 1.0e-30, 1.0 / safe_g, 0.0)
            avg = gate_avg * inv_g
            ds = tl.where(is_lm, (gate_avg - gate * delta)[:, None], pdp - p * avg[:, None])
            dq += tl.dot(ds.to(Q.dtype.element_ty), k_rem, allow_tf32=False)

        tl.store(DQ_ACCUM + q_off, dq * SCALE)


# ---------------------------------------------------------------------------
# TileLang 0.1.16 5-Dot seqk_parallel Fused Local Backward Kernel
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=16)
def _get_compiled_mla_bwd_kernel(
    packless: bool,
    num_warps: int = 16,
):
    """Build & cache the Wave 24 5-dot seqk_parallel TileLang local backward kernel.

    Head count ``H`` is dynamic so all head counts share the same 2 compiled binaries
    (``packless=False`` and ``packless=True``).
    """
    tilelang = _get_tilelang()
    if tilelang is None or T is None:
        raise RuntimeError(f"tilelang is not installed: {get_tilelang_import_error()}")

    _PACKLESS = bool(packless)
    _threads = int(num_warps) * 32
    _dtype = T.bfloat16

    pass_cfg: Dict[Any, Any] = {
        tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
        tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
        tilelang.PassConfigKey.TL_DEVICE_COMPILE_FLAGS: ["--maxrregcount=128"],
    }

    @tilelang.jit(pass_configs=pass_cfg)
    def _build():
        B_d, T_d, H_d = T.dynamic("B, T, H")
        num_kb = T.ceildiv(T_d, 64)

        q_s = (B_d, T_d, H_d, 64)
        kv_s = (B_d, T_d, H_d, 112)
        do_s = (B_d, H_d, T_d, 64)
        stat_s = (B_d, H_d, T_d)
        k_s = (B_d, H_d, T_d, 64)
        dkr_s = (B_d, H_d, T_d, 16)

        @T.macro
        def _body(
            q_bshd,
            kv_bshd,
            do_bhtd,
            lse_3d,
            delta_3d,
            k_bhtd,
            qkv_latent_flat,
            a_stride,
            rope_off,
            dq_accum,
            dkv_bshd,
            dkr_partial,
            scale,
            scale_log2,
        ):
            with T.Kernel(num_kb, B_d * H_d, threads=_threads) as (bx, by):
                # Head-Grouped L2 Swizzle (group_h=4 -> 16 MiB active dq_accum in 96 MiB L2)
                # with LPT ordering (kb = rank so heavy kb=0 blocks launch first!)
                num_bh = B_d * H_d
                group_h = T.min(4, num_bh)
                launch_idx = by * num_kb + bx
                group_size = num_kb * group_h
                group_id = launch_idx // group_size
                rem = launch_idx - group_id * group_size
                first_bh = group_id * group_h
                cur_group_h = T.min(group_h, num_bh - first_bh)
                i_bh = first_bh + (rem % cur_group_h)
                kb = rem // cur_group_h

                i_b = i_bh // H_d
                i_h = i_bh % H_d
                k_start = kb * 64

                # Shared memory budget:
                # 5 x (64, 64) BF16 = 40,960 B + 3 x (64,) FP32 = 768 B -> 41,728 B (<= 49,152 B -> 2 CTAs/SM)
                s_k = T.alloc_shared((64, 64), _dtype)
                s_v = T.alloc_shared((64, 64), _dtype)
                s_q = T.alloc_shared((64, 64), _dtype)
                s_do = T.alloc_shared((64, 64), _dtype)
                s_p = T.alloc_shared((64, 64), _dtype)
                s_lse = T.alloc_shared((64,), T.float32)
                s_delta = T.alloc_shared((64,), T.float32)
                s_lm = T.alloc_shared((64,), T.float32)

                # Persistent FP32 accumulators for dK and dV (8 regs/thread each at W=16)
                f_dk = T.alloc_fragment((64, 64), T.float32)
                f_dv = T.alloc_fragment((64, 64), T.float32)
                T.clear(f_dk)
                T.clear(f_dv)

                # Loop-local FP32 fragments (f_dp reused as f_dq after dS!)
                f_s = T.alloc_fragment((64, 64), T.float32)
                f_dp = T.alloc_fragment((64, 64), T.float32)
                f_sm = T.alloc_fragment((64,), T.float32)
                f_sum_p = T.alloc_fragment((64,), T.float32)
                f_gate_avg = T.alloc_fragment((64,), T.float32)

                # Load persistent K [64, 64] and V [64, 64] for block kb once into SMEM
                if _PACKLESS:
                    T.async_copy(kv_bshd[i_b, k_start : k_start + 64, i_h, 48:112], s_v)
                    bt_k = i_b * T_d + k_start
                    for r, c in T.Parallel(64, 64):
                        if c < 48:
                            s_k[r, c] = kv_bshd[i_b, k_start + r, i_h, c]
                        else:
                            s_k[r, c] = qkv_latent_flat[
                                (bt_k + r) * a_stride + rope_off + (c - 48)
                            ]
                    T.ptx_wait_group(0)
                    T.sync_threads()
                else:
                    T.async_copy(k_bhtd[i_b, i_h, k_start : k_start + 64, 0:64], s_k)
                    T.async_copy(kv_bshd[i_b, k_start : k_start + 64, i_h, 48:112], s_v)
                    T.ptx_wait_group(0)
                    T.sync_threads()

                # ================================================================
                # Unified 5-MMA Loop: qb = kb (diagonal, qb_off==0) & kb+1..num_kb-1 (historical)
                # Keeps exactly 5 T.gemm calls total for fast ptxas compilation!
                # ================================================================
                num_q_iters = num_kb - kb
                for qb_off in T.serial(num_q_iters):
                    qb = kb + qb_off
                    q_start = qb * 64

                    T.async_copy(q_bshd[i_b, q_start : q_start + 64, i_h, 0:64], s_q)
                    T.async_copy(do_bhtd[i_b, i_h, q_start : q_start + 64, 0:64], s_do)
                    for tid in T.Parallel(_threads):
                        if tid < 64:
                            s_lse[tid] = lse_3d[i_b, i_h, q_start + tid]
                            s_delta[tid] = delta_3d[i_b, i_h, q_start + tid]
                    T.ptx_wait_group(0)
                    T.sync_threads()

                    # MMA 1: S = Q @ K^T, MMA 2: dP = dO @ V^T
                    T.clear(f_s)
                    T.gemm(s_q, s_k, f_s, transpose_B=True)
                    T.clear(f_dp)
                    T.gemm(s_do, s_v, f_dp, transpose_B=True)

                    # CTA-uniform branch: compute P -> s_p (and diag dS in f_s / hist pdp in f_dp)
                    if qb_off == 0:
                        # Diagonal causal mask: landmark query row 63 has effective_r = 62 (never attends to col 63)
                        for r, c in T.Parallel(64, 64):
                            eff_r = T.if_then_else(r == 63, 62, r)
                            p_val = T.if_then_else(
                                eff_r >= c,
                                T.exp2(f_s[r, c] * scale_log2 - s_lse[r]),
                                0.0,
                            )
                            s_p[r, c] = T.cast(p_val, _dtype)
                            f_s[r, c] = p_val * (f_dp[r, c] - s_delta[r])
                    else:
                        # Extract landmark score s_lm[r] = s[r, 63] * scale_log2, mask col 63 for normal max
                        for r, c in T.Parallel(64, 64):
                            s_scaled = f_s[r, c] * scale_log2
                            if c == 63:
                                s_lm[r] = s_scaled
                            f_s[r, c] = T.if_then_else(c == 63, -1.0e38, s_scaled)
                        T.sync_threads()

                        # Row-wise max over normal tokens c in 0..62
                        T.reduce_max(f_s, f_sm, dim=1, clear=True)

                        # Unnormalized conditional softmax exp2(s - s_m), col 63 explicitly 0.0
                        for r, c in T.Parallel(64, 64):
                            f_s[r, c] = T.if_then_else(c == 63, 0.0, T.exp2(f_s[r, c] - f_sm[r]))

                        # Row-wise sum over normal tokens c in 0..62 (always >= 1.0)
                        T.reduce_sum(f_s, f_sum_p, dim=1, clear=True)

                        # Gated probability p = (gate / sum_p) * exp2(s - s_m), stage P_bf16 -> s_p,
                        # and overwrite f_dp in-place with pdp = p * dp (col 63 explicitly 0.0)
                        for r, c in T.Parallel(64, 64):
                            gate = T.exp2(s_lm[r] - s_lse[r])
                            p_val = f_s[r, c] * (gate / f_sum_p[r])
                            s_p[r, c] = T.cast(p_val, _dtype)
                            f_s[r, c] = p_val
                            f_dp[r, c] = T.if_then_else(c == 63, 0.0, p_val * f_dp[r, c])
                    T.sync_threads()

                    # MMA 3: dV += P^T @ dO
                    T.gemm(s_p, s_do, f_dv, transpose_A=True)

                    # CTA-uniform branch: stage dS -> s_p
                    if qb_off == 0:
                        T.sync_threads()
                        for r, c in T.Parallel(64, 64):
                            s_p[r, c] = T.cast(f_s[r, c], _dtype)
                    else:
                        # Row-wise gate_avg = sum_{c<63} p[r, c] * dp[r, c]
                        T.reduce_sum(f_dp, f_gate_avg, dim=1, clear=True)
                        T.sync_threads()

                        # Factorized Landmark dS with safe gate > 1e-30 underflow guard -> stage into s_p
                        for r, c in T.Parallel(64, 64):
                            gate = T.exp2(s_lm[r] - s_lse[r])
                            safe_g = T.if_then_else(gate > 1.0e-30, gate, 1.0)
                            inv_g = T.if_then_else(gate > 1.0e-30, 1.0 / safe_g, 0.0)
                            ga = f_gate_avg[r]
                            avg = ga * inv_g
                            ds_val = T.if_then_else(
                                c == 63,
                                ga - gate * s_delta[r],
                                f_dp[r, c] - f_s[r, c] * avg,
                            )
                            s_p[r, c] = T.cast(ds_val, _dtype)
                    T.sync_threads()

                    # MMA 4: dK += dS^T @ Q, MMA 5: dQ_tile = dS @ K (reusing f_dp)
                    T.gemm(s_p, s_q, f_dk, transpose_A=True)
                    T.clear(f_dp)
                    T.gemm(s_p, s_k, f_dp)
                    for r, c in T.Parallel(64, 64):
                        T.atomic_add(dq_accum[i_b, q_start + r, i_h, c], f_dp[r, c] * scale)
                    T.sync_threads()

                # ================================================================
                # Epilogue: store dK_nope [0:48], dV [48:112] -> dkv_bshd,
                #           and dK_rope [48:64] -> dkr_partial
                # ================================================================
                for r, c in T.Parallel(64, 64):
                    s_q[r, c] = T.cast(f_dk[r, c] * scale, _dtype)
                    s_do[r, c] = T.cast(f_dv[r, c], _dtype)
                T.sync_threads()

                T.copy(s_do, dkv_bshd[i_b, k_start : k_start + 64, i_h, 48:112])
                for r, c in T.Parallel(64, 64):
                    if c < 48:
                        dkv_bshd[i_b, k_start + r, i_h, c] = s_q[r, c]
                    else:
                        dkr_partial[i_b, i_h, k_start + r, c - 48] = s_q[r, c]

        if _PACKLESS:
            A_len_d = T.dynamic("A_len")
            a_s = (A_len_d,)

            @T.prim_func
            def _mla_landmark_local_seqk_bwd_tl(
                q_bshd: T.Tensor(q_s, _dtype),
                kv_bshd: T.Tensor(kv_s, _dtype),
                do_bhtd: T.Tensor(do_s, _dtype),
                lse_3d: T.Tensor(stat_s, T.float32),
                delta_3d: T.Tensor(stat_s, T.float32),
                qkv_latent_flat: T.Tensor(a_s, _dtype),
                dq_accum: T.Tensor(q_s, T.float32),
                dkv_bshd: T.Tensor(kv_s, _dtype),
                dkr_partial: T.Tensor(dkr_s, _dtype),
                a_stride: T.int32,
                rope_off: T.int32,
                scale: T.float32,
                scale_log2: T.float32,
            ):
                _body(
                    q_bshd,
                    kv_bshd,
                    do_bhtd,
                    lse_3d,
                    delta_3d,
                    do_bhtd,
                    qkv_latent_flat,
                    a_stride,
                    rope_off,
                    dq_accum,
                    dkv_bshd,
                    dkr_partial,
                    scale,
                    scale_log2,
                )

            return _mla_landmark_local_seqk_bwd_tl
        else:
            @T.prim_func
            def _mla_landmark_local_seqk_bwd_tl(
                q_bshd: T.Tensor(q_s, _dtype),
                kv_bshd: T.Tensor(kv_s, _dtype),
                do_bhtd: T.Tensor(do_s, _dtype),
                lse_3d: T.Tensor(stat_s, T.float32),
                delta_3d: T.Tensor(stat_s, T.float32),
                k_bhtd: T.Tensor(k_s, _dtype),
                dq_accum: T.Tensor(q_s, T.float32),
                dkv_bshd: T.Tensor(kv_s, _dtype),
                dkr_partial: T.Tensor(dkr_s, _dtype),
                scale: T.float32,
                scale_log2: T.float32,
            ):
                _body(
                    q_bshd,
                    kv_bshd,
                    do_bhtd,
                    lse_3d,
                    delta_3d,
                    k_bhtd,
                    q_bshd,
                    0,
                    0,
                    dq_accum,
                    dkv_bshd,
                    dkr_partial,
                    scale,
                    scale_log2,
                )

            return _mla_landmark_local_seqk_bwd_tl

    return _build()


def get_compiled_mla_tilelang_bwd_kernel(
    *,
    H: Optional[int] = None,
    packless: bool = False,
    num_warps: int = 16,
):
    """Return compiled Wave 24 5-dot seqk_parallel TileLang backward kernel (H is dynamic)."""
    del H
    return _get_compiled_mla_bwd_kernel(
        packless=bool(packless),
        num_warps=int(num_warps),
    )


def inspect_mla_tilelang_bwd_resources(k_obj: Any) -> Dict[str, Any]:
    """Fail-closed inspection of compiled TileLang kernel REG / SHARED / LOCAL usage."""
    target_sym = "_mla_landmark_local_seqk_bwd_tl"
    candidates: list = []
    seen_ids: set = set()
    dyn_smem_attr = 0

    def _collect(obj: Any, depth: int) -> None:
        nonlocal dyn_smem_attr
        if obj is None or id(obj) in seen_ids or depth > 3:
            return
        seen_ids.add(id(obj))
        if isinstance(obj, (str, Path)):
            s = str(obj)
            if s.endswith((".so", ".cubin")) and os.path.isfile(s):
                candidates.append(s)
            return
        attrs = getattr(obj, "attrs", None)
        if attrs is not None:
            try:
                if "dyn_shared_memory_buf" in attrs:
                    dyn_smem_attr = max(dyn_smem_attr, int(attrs["dyn_shared_memory_buf"]))
            except Exception:
                pass
        for attr in (
            "libpath",
            "lib_path",
            "cubin_path",
            "so_path",
            "adapter",
            "lib_generator",
            "artifact",
            "kernel",
            "mod",
            "prim_func",
        ):
            if hasattr(obj, attr):
                try:
                    _collect(getattr(obj, attr), depth + 1)
                except Exception:
                    pass
        try:
            d = vars(obj)
        except TypeError:
            d = None
        if isinstance(d, dict):
            for v in d.values():
                if isinstance(v, (str, Path)):
                    _collect(v, depth + 1)
                elif depth < 2 and hasattr(v, "__dict__"):
                    _collect(v, depth + 1)

    _collect(k_obj, 0)

    lib_path: Optional[str] = candidates[0] if candidates else None
    if lib_path is None:
        cache_roots = []
        env_dir = os.environ.get("TILELANG_CACHE_DIR", "").strip()
        if env_dir:
            cache_roots.append(Path(env_dir))
        cache_roots.append(Path.home() / ".tilelang" / "cache")
        matched: list = []
        for root in cache_roots:
            if not root.is_dir():
                continue
            for p in root.rglob("*"):
                if p.is_file() and p.suffix in (".so", ".cubin"):
                    try:
                        blob = p.read_bytes()
                        if target_sym.encode("ascii") in blob:
                            matched.append((p.stat().st_mtime, str(p)))
                    except Exception:
                        pass
        if matched:
            matched.sort(reverse=True)
            lib_path = matched[0][1]

    if not lib_path or not os.path.isfile(lib_path):
        raise RuntimeError(
            f"Fail-closed: could not locate compiled TileLang .so/.cubin for {target_sym}"
        )

    def _run_cuobjdump(path: str) -> Optional[Tuple[int, int, int, int]]:
        proc = subprocess.run(
            ["cuobjdump", "-res-usage", path],
            capture_output=True,
            text=True,
            check=False,
        )
        out_txt = proc.stdout + "\n" + proc.stderr
        sec_txt = out_txt
        m_fn = re.search(
            rf"Function\s+\S*{target_sym}\S*:.*?(?=\n\s*Function\s+|\Z)",
            out_txt,
            flags=re.DOTALL,
        )
        if m_fn:
            sec_txt = m_fn.group(0)
        m_reg = re.search(r"REG:(\d+)", sec_txt)
        m_smem = re.search(r"SHARED:(\d+)", sec_txt)
        m_loc = re.search(r"LOCAL:(\d+)", sec_txt)
        m_stk = re.search(r"STACK:(\d+)", sec_txt)
        if m_reg and m_loc:
            return (
                int(m_reg.group(1)),
                int(m_smem.group(1)) if m_smem else 0,
                int(m_loc.group(1)),
                int(m_stk.group(1)) if m_stk else 0,
            )
        return None

    parent_dir = Path(lib_path).parent
    probe_files: list = []
    for ext in (".cubin", ".fatbin", ".so", ".o"):
        for p in sorted(parent_dir.glob(f"*{ext}")):
            sp = str(p)
            if sp not in probe_files:
                probe_files.append(sp)
    if lib_path not in probe_files:
        probe_files.append(lib_path)

    parsed: Optional[Tuple[int, int, int, int]] = None
    resolved_bin = lib_path
    for pf in probe_files:
        parsed = _run_cuobjdump(pf)
        if parsed is not None:
            resolved_bin = pf
            break

    if parsed is None:
        import struct
        import tempfile

        blob = Path(lib_path).read_bytes()
        off = 0
        while True:
            idx = blob.find(b"\x7fELF", off)
            if idx < 0 or idx + 20 > len(blob):
                break
            e_machine = struct.unpack_from("<H", blob, idx + 18)[0]
            if e_machine == 190:
                with tempfile.NamedTemporaryFile(suffix=".cubin", delete=False) as tf:
                    tf.write(blob[idx:])
                    tmp_cubin = tf.name
                try:
                    parsed = _run_cuobjdump(tmp_cubin)
                    if parsed is not None:
                        resolved_bin = f"{lib_path}@elf+{idx}"
                        break
                finally:
                    try:
                        os.unlink(tmp_cubin)
                    except OSError:
                        pass
            off = idx + 4

    if parsed is None:
        siblings = sorted(p.name for p in parent_dir.iterdir()) if parent_dir.is_dir() else []
        raise RuntimeError(
            f"Fail-closed: could not parse REG/LOCAL from cuobjdump -res-usage in {parent_dir} "
            f"(siblings={siblings})"
        )

    n_reg, n_smem, n_loc, n_stk = parsed
    dyn_smem = dyn_smem_attr
    src_blobs: list = []
    get_src = getattr(k_obj, "get_kernel_source", None)
    if callable(get_src):
        try:
            src_blobs.append(str(get_src()))
        except Exception:
            pass
    if parent_dir.is_dir():
        for p in sorted(parent_dir.iterdir()):
            if p.is_file() and p.suffix in (".cu", ".cc", ".cpp", ".c", ".h", ".json", ".txt"):
                try:
                    src_blobs.append(p.read_text(encoding="utf-8", errors="ignore"))
                except Exception:
                    pass
    for txt in src_blobs:
        for pat in (
            r"cudaFuncAttributeMaxDynamicSharedMemorySize\s*,\s*(\d+)",
            r'"dyn_shared_memory_buf"\s*:\s*(\d+)',
            r"dyn_shared_memory_buf\s*[:=]\s*(\d+)",
            r"dyn_smem_bytes\s*=\s*(\d+)",
            r"smem_size\s*=\s*(\d+)",
        ):
            for m_d in re.finditer(pat, txt):
                dyn_smem = max(dyn_smem, int(m_d.group(1)))
    if dyn_smem == 0:
        for txt in src_blobs:
            for m_off in re.finditer(r"buf_dyn_shmem\s*\+\s*(\d+)", txt):
                dyn_smem = max(dyn_smem, int(m_off.group(1)))

    return {
        "libpath": resolved_bin,
        "REG": n_reg,
        "SHARED": n_smem,
        "DYN_SHARED": dyn_smem,
        "SHARED_TOTAL": max(n_smem, dyn_smem),
        "LOCAL": n_loc,
        "STACK": n_stk,
    }


# ---------------------------------------------------------------------------
# Public Launch Entrypoints
# ---------------------------------------------------------------------------


def _as_zero_copy_flat_latent(qkv_latent: torch.Tensor, *, min_cols: int) -> Tuple[torch.Tensor, int]:
    """Return a zero-copy 1D contiguous view covering ``qkv_latent`` rows with ``stride(0)``."""
    M = int(qkv_latent.shape[0])
    stride0 = int(qkv_latent.stride(0))
    if qkv_latent.is_contiguous():
        return qkv_latent.reshape(-1), stride0
    needed = (M - 1) * stride0 + min_cols
    flat = torch.empty(0, dtype=qkv_latent.dtype, device=qkv_latent.device).set_(
        qkv_latent.untyped_storage(),
        int(qkv_latent.storage_offset()),
        (needed,),
        (1,),
    )
    return flat, stride0


def _validate_remote_tensors(
    *,
    B: int,
    T: int,
    H: int,
    device: torch.device,
    dtype: torch.dtype,
    prefix_k: Optional[torch.Tensor],
    prefix_v: Optional[torch.Tensor],
    routes: Optional[torch.Tensor],
    top_m: int,
) -> int:
    if prefix_k is None or prefix_v is None or routes is None:
        raise RuntimeError("has_remote=True requires prefix_k, prefix_v, and routes")
    if int(top_m) <= 0:
        raise RuntimeError(f"has_remote=True requires top_m >= 1, got {top_m}")
    if not (prefix_k.is_cuda and prefix_v.is_cuda and routes.is_cuda):
        raise RuntimeError("Remote prefix_k, prefix_v, routes must be CUDA tensors")
    if prefix_k.device != device or prefix_v.device != device or routes.device != device:
        raise RuntimeError("Remote tensors must match q_bshd device")
    if prefix_k.dtype != dtype or prefix_v.dtype != dtype:
        raise RuntimeError(f"Remote prefix dtype mismatch: pk={prefix_k.dtype}, pv={prefix_v.dtype}, expected={dtype}")
    if routes.dtype != torch.int32:
        raise RuntimeError(f"Remote routes must be int32, got {routes.dtype}")
    if not (prefix_k.is_contiguous() and prefix_v.is_contiguous() and routes.is_contiguous()):
        raise RuntimeError("Remote prefix_k, prefix_v, routes must be contiguous")
    if prefix_k.ndim != 4 or prefix_v.ndim != 4 or prefix_k.shape != prefix_v.shape:
        raise RuntimeError(f"Invalid prefix shapes: pk={tuple(prefix_k.shape)}, pv={tuple(prefix_v.shape)}")
    NP = int(prefix_k.shape[2])
    if tuple(prefix_k.shape) != (B, H, NP, 64) or NP <= 0 or (NP % 64) != 0:
        raise RuntimeError(f"Invalid prefix shape {tuple(prefix_k.shape)} for B={B}, H={H}")
    expected_routes = (B, H, T // 64, int(top_m))
    if tuple(routes.shape) != expected_routes:
        raise RuntimeError(f"Invalid routes shape {tuple(routes.shape)}, expected {expected_routes}")
    return NP


def launch_mla_landmark_packless_fwd(
    q_bshd: torch.Tensor,
    kv_bshd: torch.Tensor,
    qkv_latent: torch.Tensor,
    prefix_k: Optional[torch.Tensor],
    prefix_v: Optional[torch.Tensor],
    routes: Optional[torch.Tensor],
    *,
    r_rank: int,
    scale: float,
    has_remote: bool,
    top_m: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Launch 3-CTA/SM Triton Packless-K Landmark Forward returning (out_bshd, lse_buf)."""
    if not _HAS_TRITON:
        raise RuntimeError("Triton is not installed for launch_mla_landmark_packless_fwd")
    if not (q_bshd.is_cuda and kv_bshd.is_cuda and qkv_latent.is_cuda):
        raise RuntimeError("launch_mla_landmark_packless_fwd requires CUDA tensors")
    B, T, H, D = q_bshd.shape
    if D != 64 or T <= 0 or (T % 64) != 0 or tuple(kv_bshd.shape) != (B, T, H, 112):
        raise RuntimeError(
            f"Invalid shapes for packless fwd: q={tuple(q_bshd.shape)}, kv={tuple(kv_bshd.shape)}"
        )
    err = _check_qkv_latent(
        qkv_latent,
        expected_rows=B * T,
        r_rank=int(r_rank),
        device=q_bshd.device,
    )
    if err is not None:
        raise RuntimeError(f"Invalid qkv_latent for packless fwd: {err}")

    np_len = 0
    if has_remote:
        np_len = _validate_remote_tensors(
            B=B,
            T=T,
            H=H,
            device=q_bshd.device,
            dtype=q_bshd.dtype,
            prefix_k=prefix_k,
            prefix_v=prefix_v,
            routes=routes,
            top_m=int(top_m),
        )

    out_bshd = torch.empty((B, T, H, 64), device=q_bshd.device, dtype=q_bshd.dtype)
    lse_buf = torch.empty((B * H, T), device=q_bshd.device, dtype=torch.float32)
    dummy_ptr = q_bshd
    cc_major = int(torch.cuda.get_device_capability(q_bshd.device)[0])
    fwd_kw: Dict[str, Any] = {
        "num_warps": 4,
        "num_stages": 2 if cc_major >= 8 else 1,
    }
    if cc_major >= 8:
        fwd_kw["maxnreg"] = 168

    _mla_landmark_packless_bshd_fwd_kernel[(T // 64, B * H)](
        q_bshd,
        kv_bshd,
        qkv_latent,
        prefix_k if has_remote else dummy_ptr,
        prefix_v if has_remote else dummy_ptr,
        routes if has_remote else dummy_ptr,
        out_bshd,
        lse_buf,
        T,
        np_len,
        int(qkv_latent.stride(0)),
        H=H,
        R=int(r_rank),
        SCALE=float(scale),
        HAS_REMOTE=bool(has_remote),
        TOPM=int(top_m) if has_remote else 1,
        **fwd_kw,
    )
    _MLA_TL_BWD_STATS["packless_fwd_hits"] += 1
    return out_bshd, lse_buf


def launch_mla_landmark_fused_bwd(
    q_bshd: torch.Tensor,
    kv_bshd: torch.Tensor,
    do_bhtd: torch.Tensor,
    lse_buf: torch.Tensor,
    delta_buf: torch.Tensor,
    *,
    k_bhtd: Optional[torch.Tensor] = None,
    qkv_latent: Optional[torch.Tensor] = None,
    r_rank: int = 256,
    prefix_k: Optional[torch.Tensor] = None,
    prefix_v: Optional[torch.Tensor] = None,
    routes: Optional[torch.Tensor] = None,
    scale: float,
    has_remote: bool = False,
    top_m: int = 1,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Launch Wave 24 5-dot seqk_parallel Fused Landmark Backward (+ Remote dQ Init).

    Returns ``(dq_bshd [B,T,H,64] bf16, dkv_bshd [B,T,H,112] bf16, dkr_partial [B,H,T,16] bf16)``.
    """
    ok, reason = can_use_mla_tilelang_bwd(
        q_bshd,
        kv_bshd,
        do_bhtd,
        lse_buf,
        delta_buf,
        k_bhtd=k_bhtd,
        qkv_latent=qkv_latent,
        r_rank=int(r_rank),
    )
    if not ok:
        raise RuntimeError(f"launch_mla_landmark_fused_bwd called on ineligible inputs: {reason}")

    B, T, H, _ = q_bshd.shape
    num_kb = T // 64
    cc_major = int(torch.cuda.get_device_capability(q_bshd.device)[0])
    scale_f = float(scale)
    scale_log2_f = scale_f * _LOG2E

    # Step A: Initialize dq_accum [B, T, H, 64] FP32
    if has_remote:
        if not _HAS_TRITON:
            raise RuntimeError("has_remote=True requires Triton for _mla_remote_only_dq_kernel")
        np_len = _validate_remote_tensors(
            B=B,
            T=T,
            H=H,
            device=q_bshd.device,
            dtype=q_bshd.dtype,
            prefix_k=prefix_k,
            prefix_v=prefix_v,
            routes=routes,
            top_m=int(top_m),
        )
        dq_accum = torch.empty((B, T, H, 64), device=q_bshd.device, dtype=torch.float32)
        rem_kw: Dict[str, Any] = {
            "num_warps": 8,
            "num_stages": 2 if cc_major >= 8 else 1,
        }
        if cc_major >= 8:
            rem_kw["maxnreg"] = 128
        _mla_remote_only_dq_kernel[(num_kb, B * H)](
            q_bshd,
            prefix_k,
            prefix_v,
            routes,
            do_bhtd,
            lse_buf,
            delta_buf,
            dq_accum,
            T,
            np_len,
            H=H,
            SCALE=scale_f,
            TOPM=int(top_m),
            **rem_kw,
        )
        _MLA_TL_BWD_STATS["remote_dq_init_hits"] += 1
    else:
        dq_accum = torch.zeros((B, T, H, 64), device=q_bshd.device, dtype=torch.float32)

    # Step B: TileLang 5-Dot seqk_parallel Local Backward (atomic_add into dq_accum + direct dkv/dkr stores)
    dkv_bshd = torch.empty((B, T, H, 112), device=q_bshd.device, dtype=q_bshd.dtype)
    dkr_partial = torch.empty((B, H, T, 16), device=q_bshd.device, dtype=q_bshd.dtype)
    lse_3d = lse_buf.view(B, H, T)
    delta_3d = delta_buf.view(B, H, T)

    packless = k_bhtd is None
    kernel = get_compiled_mla_tilelang_bwd_kernel(H=H, packless=packless, num_warps=16)

    if packless:
        assert qkv_latent is not None
        rope_off = 2 * int(r_rank)
        flat_a, a_stride = _as_zero_copy_flat_latent(qkv_latent, min_cols=rope_off + 16)
        kernel(
            q_bshd,
            kv_bshd,
            do_bhtd,
            lse_3d,
            delta_3d,
            flat_a,
            dq_accum,
            dkv_bshd,
            dkr_partial,
            int(a_stride),
            int(rope_off),
            scale_f,
            scale_log2_f,
        )
        _MLA_TL_BWD_STATS["packless_bwd_hits"] += 1
    else:
        assert k_bhtd is not None
        kernel(
            q_bshd,
            kv_bshd,
            do_bhtd,
            lse_3d,
            delta_3d,
            k_bhtd,
            dq_accum,
            dkv_bshd,
            dkr_partial,
            scale_f,
            scale_log2_f,
        )

    _MLA_TL_BWD_STATS["seqk_tl_bwd_hits"] += 1
    dq_bshd = dq_accum.to(q_bshd.dtype)
    return dq_bshd, dkv_bshd, dkr_partial
