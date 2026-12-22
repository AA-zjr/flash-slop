"""Mixture-of-Loops Attention (MoLA) joint sequence + depth softmax kernels.

Implements exact two-stage joint softmax from U-MoLT (arXiv:2611.34923):
  1. Sequence attention (strict prefix ``j < t`` for Encoder MoLA, or inclusive
     causal ``j <= t`` for Decoder cross-attention) over either exact Landmark
     grouped-softmax (with optional sparse remote prefix) or standard attention,
     returning ``(seq_out, seq_lse_ln)``.
  2. Depth-slot merge over ``L`` same-position depth KV pairs ``[B, T, L, H_kv, D]``
     sharing the same softmax normalizer ``joint_lse_ln``.
  3. Backward passes ``(out_joint, joint_lse_ln)`` into sequence backward and
     merges depth gradients ``dQ = dQ_seq + dQ_depth``, ``dK_depth``, ``dV_depth``.

Controls (registered in ``speed/runtime/bootstrap.py``):
  - ``MOLA_BACKEND``: ``"auto"`` | ``"triton"`` | ``"eager"`` (default ``"auto"``)
  - ``MOLA_REQUIRE_TRITON``: ``"0"`` | ``"1"`` (fail-closed when ``"1"``)
"""

from __future__ import annotations

import math
import os
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from speed.common_wgrad import TRITON_AVAILABLE as _HAS_TRITON, tl, triton

_FLASH_ATTN_AVAILABLE: bool = bool(
    getattr(torch.backends.cuda, "is_flash_attention_available", lambda: False)()
)

_MOLA_STATS: dict[str, Any] = {
    "sm120_fp8_landmark_hits": 0,
    "triton_landmark_hits": 0,
    "triton_flash_hits": 0,
    "eager_hits": 0,
    "depth_merge_triton_hits": 0,
    "depth_merge_direct_hits": 0,
    "depth_merge_cuda_hits": 0,
    "depth_merge_bwd_cuda_hits": 0,
    "depth_merge_passthrough_hits": 0,
    "depth_merge_own_seq_merge_hits": 0,
    "depth_merge_eager_hits": 0,
    "prefix_recompute_hits": 0,
    "prefix_cached_hits": 0,
    "fused_pack_kv_qknorm_hits": 0,
    "fused_pack_kv_qknorm_cuda_hits": 0,
    "fused_q_qknorm64_cuda_hits": 0,
    "bwd_do_handoff_hits": 0,
    "cuda_glue_fallback_hits": 0,
    "last_cuda_glue_fallback_reason": None,
    "fallback_hits": 0,
    "last_fallback_reason": None,
}


def get_mola_stats(reset: bool = False) -> dict[str, Any]:
    """Return runtime hit/fallback telemetry for MoLA kernels."""
    out = dict(_MOLA_STATS)
    if reset:
        for k in list(_MOLA_STATS):
            _MOLA_STATS[k] = None if k in ("last_fallback_reason", "last_cuda_glue_fallback_reason") else 0
    return out


def _record_cuda_glue_fallback(reason: str, *, require_cuda_glue: bool = False) -> None:
    _MOLA_STATS["cuda_glue_fallback_hits"] += 1
    _MOLA_STATS["last_cuda_glue_fallback_reason"] = str(reason)
    if require_cuda_glue:
        raise RuntimeError(
            f"MOLA_REQUIRE_CUDA_GLUE=1 but CUDA MoLA glue fast path was bypassed: {reason}"
        )


def _resolve_mola_backend() -> tuple[str, bool]:
    backend = os.environ.get("MOLA_BACKEND", "auto").strip().lower()
    if backend not in ("auto", "triton", "eager"):
        raise RuntimeError(
            f"MOLA_BACKEND must be one of: auto, triton, eager; got {backend!r}"
        )
    req_raw = os.environ.get("MOLA_REQUIRE_TRITON", "0").strip()
    if req_raw not in ("0", "1"):
        raise RuntimeError(
            f"MOLA_REQUIRE_TRITON must be '0' or '1'; got {req_raw!r}"
        )
    req = req_raw == "1"
    if req and backend == "eager":
        raise RuntimeError("MOLA_REQUIRE_TRITON=1 conflicts with MOLA_BACKEND=eager")
    return backend, req


def _record_mola_fallback(reason: str, *, require_triton: bool = False) -> None:
    _MOLA_STATS["fallback_hits"] += 1
    _MOLA_STATS["last_fallback_reason"] = str(reason)
    if require_triton:
        raise RuntimeError(
            f"MOLA_REQUIRE_TRITON=1 but Triton MoLA fast path was bypassed: {reason}"
        )


def _acc_dtype(x: torch.Tensor) -> torch.dtype:
    return torch.float64 if x.dtype == torch.float64 else torch.float32


# ===========================================================================
# Pure PyTorch Exact Reference Pool (CPU / Eager / Gate-0 Numerical Oracle)
# ===========================================================================


def mola_depth_merge_eager(
    q: torch.Tensor,
    seq_out: torch.Tensor,
    seq_lse_ln: torch.Tensor,
    depth_k: torch.Tensor,
    depth_v: torch.Tensor,
    *,
    scale: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact online-softmax merge of sequence attention with ``L`` same-position depth slots.

    Args:
      q: ``[B, T, H_q, D]``
      seq_out: ``[B, T, H_q, D]`` (must be finite; zeros where ``seq_lse_ln == -inf``)
      seq_lse_ln: ``[B, H_q, T]`` natural-log LSE (``-inf`` when sequence prefix is empty)
      depth_k: ``[B, T, L, H_kv, D]``
      depth_v: ``[B, T, L, H_kv, Dv]``

    Returns:
      ``(out [B, T, H_q, Dv], joint_lse_ln [B, H_q, T])``
    """
    _MOLA_STATS["depth_merge_eager_hits"] += 1
    B, T, H_q, D = q.shape
    L = int(depth_k.shape[2])
    H_kv = int(depth_k.shape[3])
    if H_q % H_kv != 0:
        raise RuntimeError(f"MoLA H_q={H_q} must be divisible by H_kv={H_kv}")
    if L <= 0:
        return seq_out, seq_lse_ln

    acc_dt = _acc_dtype(q)
    sc = (float(D) ** -0.5) if scale is None else float(scale)
    groups = H_q // H_kv
    dk = depth_k.repeat_interleave(groups, dim=3) if groups > 1 else depth_k
    dv = depth_v.repeat_interleave(groups, dim=3) if groups > 1 else depth_v

    qf = q.to(acc_dt)
    dkf = dk.to(acc_dt)
    dvf = dv.to(acc_dt)
    dep_scores = torch.einsum("bthd,btlhd->bhtl", qf, dkf) * sc  # [B, H_q, T, L]

    lse_f = seq_lse_ln.to(acc_dt)  # [B, H_q, T]
    has_seq = torch.isfinite(lse_f)  # False when -inf (e.g. strict t=0)

    # Compute joint LSE stably across {seq_lse_ln, dep_scores[..., 0..L-1]}.
    dep_max = dep_scores.max(dim=-1).values  # [B, H_q, T]
    m_joint = torch.where(has_seq, torch.maximum(lse_f, dep_max), dep_max)
    seq_exp = torch.where(has_seq, torch.exp(torch.where(has_seq, lse_f - m_joint, torch.zeros_like(m_joint))), torch.zeros_like(m_joint))
    dep_exp = torch.exp(dep_scores - m_joint.unsqueeze(-1))  # [B, H_q, T, L]
    denom = seq_exp + dep_exp.sum(dim=-1)  # [B, H_q, T]
    joint_lse = m_joint + torch.log(denom)

    w_seq = (seq_exp / denom).transpose(1, 2).unsqueeze(-1)  # [B, T, H_q, 1]
    w_dep = (dep_exp / denom.unsqueeze(-1)).permute(0, 2, 3, 1).unsqueeze(-1)  # [B, T, L, H_q, 1]
    seq_safe = torch.where(has_seq.transpose(1, 2).unsqueeze(-1), seq_out.to(acc_dt), torch.zeros_like(seq_out, dtype=acc_dt))
    out = w_seq * seq_safe + (w_dep * dvf).sum(dim=2)
    return out.to(q.dtype), joint_lse.to(acc_dt)


def mola_joint_attention_eager(
    q: torch.Tensor,
    k_seq: torch.Tensor,
    v_seq: torch.Tensor,
    depth_kv: Sequence[tuple[torch.Tensor, torch.Tensor]] = (),
    *,
    strict: bool = False,
    landmark_enabled: bool = False,
    landmark_block_size: int = 64,
    scale: float | None = None,
    query_start: int | None = None,
) -> torch.Tensor:
    """Exact pure-PyTorch MoLA joint sequence + depth attention.

    Supports both standard causal/strict-causal attention and Landmark grouped-softmax
    attention, with arbitrary sequence/prefix lengths and GQA head ratios.

    Args:
      q: ``[B, Tq, H_q, D]``
      k_seq: ``[B, Tk, H_kv, D]``
      v_seq: ``[B, Tk, H_kv, Dv]``
      depth_kv: sequence of ``(k_slot, v_slot)`` each ``[B, Tq, H_kv, D/Dv]``
      strict: if ``True``, sequence attention only sees ``j < pos(q)``; else ``j <= pos(q)``.
    """
    _MOLA_STATS["eager_hits"] += 1
    B, Tq, H_q, D = q.shape
    Tk = int(k_seq.shape[1])
    H_kv = int(k_seq.shape[2])
    if H_q % H_kv != 0:
        raise RuntimeError(f"MoLA H_q={H_q} must be divisible by H_kv={H_kv}")
    sc = (float(D) ** -0.5) if scale is None else float(scale)

    if landmark_enabled:
        from speed.landmark.reference import landmark_attention_factorized

        groups = H_q // H_kv
        k_exp = k_seq.repeat_interleave(groups, dim=2) if groups > 1 else k_seq
        v_exp = v_seq.repeat_interleave(groups, dim=2) if groups > 1 else v_seq
        seq_out_bhtd, seq_lse_ln = landmark_attention_factorized(
            q.transpose(1, 2).contiguous(),
            k_exp.transpose(1, 2).contiguous(),
            v_exp.transpose(1, 2).contiguous(),
            block_size=int(landmark_block_size),
            scale=sc,
            query_start=query_start,
            strict_causal=bool(strict),
            return_lse=True,
        )
        seq_out = seq_out_bhtd.transpose(1, 2)
        if not depth_kv:
            return seq_out.to(q.dtype)
        depth_k = torch.stack([slot[0] for slot in depth_kv], dim=2)
        depth_v = torch.stack([slot[1] for slot in depth_kv], dim=2)
        out, _ = mola_depth_merge_eager(q, seq_out, seq_lse_ln, depth_k, depth_v, scale=sc)
        return out

    # Standard (non-Landmark) exact joint softmax matching u_molt._joint_attention.
    groups = H_q // H_kv
    k_exp = k_seq.repeat_interleave(groups, dim=2) if groups > 1 else k_seq
    v_exp = v_seq.repeat_interleave(groups, dim=2) if groups > 1 else v_seq
    acc_dt = _acc_dtype(q)
    qa = q.to(acc_dt)
    q_start = (Tk - Tq) if query_start is None else int(query_start)
    q_pos = torch.arange(q_start, q_start + Tq, device=q.device)
    k_pos = torch.arange(Tk, device=q.device)
    allowed = (k_pos[None, :] < q_pos[:, None]) if strict else (k_pos[None, :] <= q_pos[:, None])

    if Tk > 0:
        seq_scores = torch.einsum("bqhd,bkhd->bhqk", qa, k_exp.to(acc_dt)) * sc
        seq_scores = seq_scores.masked_fill(~allowed[None, None], -float("inf"))
    else:
        seq_scores = qa.new_empty((B, H_q, Tq, 0))

    if depth_kv:
        dk = torch.stack([slot[0] for slot in depth_kv], dim=2)
        dv = torch.stack([slot[1] for slot in depth_kv], dim=2)
        if groups > 1:
            dk = dk.repeat_interleave(groups, dim=3)
            dv = dv.repeat_interleave(groups, dim=3)
        dep_scores = torch.einsum("bqhd,bqlhd->bhql", qa, dk.to(acc_dt)) * sc
        if Tk > 0:
            probs = torch.cat((seq_scores, dep_scores), dim=-1).softmax(dim=-1)
            out = torch.einsum("bhqk,bkhd->bqhd", probs[..., :Tk], v_exp.to(acc_dt))
            out = out + torch.einsum("bhql,bqlhd->bqhd", probs[..., Tk:], dv.to(acc_dt))
        else:
            probs = dep_scores.softmax(dim=-1)
            out = torch.einsum("bhql,bqlhd->bqhd", probs, dv.to(acc_dt))
    else:
        if Tk == 0:
            return torch.zeros((B, Tq, H_q, v_seq.shape[-1]), device=q.device, dtype=q.dtype)
        any_allowed = allowed.any(dim=-1)
        seq_safe = seq_scores.masked_fill(~any_allowed[None, None, :, None], 0.0)
        probs = seq_safe.softmax(dim=-1).masked_fill(~allowed[None, None], 0.0)
        out = torch.einsum("bhqk,bkhd->bqhd", probs, v_exp.to(acc_dt))
    return out.to(q.dtype)


# ===========================================================================
# Fused Triton Kernels (CUDA): Depth Merge + BSHD Strict/Inclusive Landmark
# ===========================================================================

if _HAS_TRITON:

    @triton.jit(do_not_specialize=["N", "T", "L"])
    def _mola_depth_merge_fwd_kernel(
        Q,
        SEQ_OUT,
        SEQ_LSE,
        DEPTH_K,
        DEPTH_V,
        OUT,
        JOINT_LSE,
        N,
        T,
        L,
        scale,
        s_qb,
        s_qt,
        s_qh,
        s_sb,
        s_st,
        s_sh,
        s_lb,
        s_lh,
        s_kb,
        s_kt,
        s_kl,
        s_kh,
        G: tl.constexpr,
        D: tl.constexpr,
        BLOCK_T: tl.constexpr,
        LSE_IS_LOG2: tl.constexpr = False,
    ):
        """NaN-safe fused online-softmax depth merge supporting seq_lse == -inf (strict t=0)."""
        LOG2E: tl.constexpr = 1.4426950408889634
        eff_scale = scale * LOG2E if LSE_IS_LOG2 else scale

        hkv = tl.program_id(1)
        rows = tl.arange(0, BLOCK_T * G)
        token = tl.program_id(0).to(tl.int64) * BLOCK_T + (rows // G)
        valid = token < N
        b = token // T
        t = token - b * T
        head = hkv * G + (rows % G)
        d = tl.arange(0, D)

        q_row = (b * s_qb + t * s_qt + head * s_qh)[:, None] + d[None, :]
        qv = tl.load(Q + q_row, mask=valid[:, None], other=0.0).to(tl.float32)
        s_row = (b * s_sb + t * s_st + head * s_sh)[:, None] + d[None, :]
        o = tl.load(SEQ_OUT + s_row, mask=valid[:, None], other=0.0).to(tl.float32)
        lse_row = b * s_lb + head * s_lh + t
        m = tl.load(SEQ_LSE + lse_row, mask=valid, other=-float("inf")).to(tl.float32)

        has_seq = m > -float("inf")
        acc = tl.where(has_seq, 1.0, 0.0)
        o = tl.where(has_seq[:, None], o, 0.0)

        slot_row = b * s_kb + t * s_kt + hkv * s_kh
        for slot in range(L):
            kv_row = (slot_row + slot * s_kl)[:, None] + d[None, :]
            k_slot = tl.load(DEPTH_K + kv_row, mask=valid[:, None], other=0.0).to(tl.float32)
            v_slot = tl.load(DEPTH_V + kv_row, mask=valid[:, None], other=0.0).to(tl.float32)
            score = tl.sum(qv * k_slot, axis=1) * eff_scale
            m_new = tl.maximum(m, score)
            if LSE_IS_LOG2:
                keep = tl.where(m > -float("inf"), tl.math.exp2(m - m_new), 0.0)
                add = tl.math.exp2(score - m_new)
            else:
                keep = tl.where(m > -float("inf"), tl.exp(m - m_new), 0.0)
                add = tl.exp(score - m_new)
            acc = acc * keep + add
            o = o * keep[:, None] + add[:, None] * v_slot
            m = m_new

        inv_acc = tl.where(acc > 0.0, 1.0 / acc, 0.0)
        tl.store(OUT + q_row, (o * inv_acc[:, None]).to(OUT.dtype.element_ty), mask=valid[:, None])
        if LSE_IS_LOG2:
            joint_lse = tl.where(acc > 0.0, m + tl.math.log2(acc), -float("inf"))
        else:
            joint_lse = tl.where(acc > 0.0, m + tl.log(acc), -float("inf"))
        tl.store(JOINT_LSE + lse_row, joint_lse, mask=valid)

    @triton.jit(do_not_specialize=["N", "T", "L"])
    def _mola_depth_merge_bwd_kernel(
        Q,
        DEPTH_K,
        DEPTH_V,
        OUT,
        GRAD_OUT,
        JOINT_LSE,
        DQ_SEQ,
        DQ,
        D_DEPTH_K,
        D_DEPTH_V,
        N,
        T,
        L,
        scale,
        s_qb,
        s_qt,
        s_qh,
        s_lb,
        s_lh,
        s_kb,
        s_kt,
        s_kl,
        s_kh,
        s_db,
        s_dt,
        s_dh,
        G: tl.constexpr,
        D: tl.constexpr,
        BLOCK_T: tl.constexpr,
        LSE_IS_LOG2: tl.constexpr = False,
    ):
        """Fused depth-slot backward adding dQ_depth directly onto dQ_seq."""
        LOG2E: tl.constexpr = 1.4426950408889634
        eff_scale = scale * LOG2E if LSE_IS_LOG2 else scale

        hkv = tl.program_id(1)
        rows = tl.arange(0, BLOCK_T * G)
        token = tl.program_id(0).to(tl.int64) * BLOCK_T + (rows // G)
        valid = token < N
        b = token // T
        t = token - b * T
        head = hkv * G + (rows % G)
        d = tl.arange(0, D)

        tokens = tl.program_id(0).to(tl.int64) * BLOCK_T + tl.arange(0, BLOCK_T)
        token_valid = tokens < N

        q_row = (b * s_qb + t * s_qt + head * s_qh)[:, None] + d[None, :]
        qv = tl.load(Q + q_row, mask=valid[:, None], other=0.0).to(tl.float32)
        do = tl.load(GRAD_OUT + q_row, mask=valid[:, None], other=0.0).to(tl.float32)
        ov = tl.load(OUT + q_row, mask=valid[:, None], other=0.0).to(tl.float32)
        delta = tl.sum(do * ov, axis=1)
        lse = tl.load(JOINT_LSE + b * s_lb + head * s_lh + t, mask=valid, other=0.0).to(tl.float32)
        lse_ok = lse > -float("inf")
        lse_safe = tl.where(lse_ok, lse, 0.0)

        slot_row = b * s_kb + t * s_kt + hkv * s_kh
        slot_token = (tokens // T) * s_kb + (tokens % T) * s_kt + hkv * s_kh
        dq_acc = tl.zeros([BLOCK_T * G, D], dtype=tl.float32)

        for slot in range(L):
            kv_row = (slot_row + slot * s_kl)[:, None] + d[None, :]
            k_slot = tl.load(DEPTH_K + kv_row, mask=valid[:, None], other=0.0).to(tl.float32)
            v_slot = tl.load(DEPTH_V + kv_row, mask=valid[:, None], other=0.0).to(tl.float32)
            s_val = tl.sum(qv * k_slot, axis=1) * eff_scale - lse_safe
            if LSE_IS_LOG2:
                prob = tl.where(lse_ok, tl.math.exp2(s_val), 0.0)
            else:
                prob = tl.where(lse_ok, tl.exp(s_val), 0.0)
            d_score = prob * (tl.sum(do * v_slot, axis=1) - delta)
            dq_acc += d_score[:, None] * k_slot
            dk = tl.sum(tl.reshape(d_score[:, None] * qv, (BLOCK_T, G, D)), axis=1) * scale
            dv = tl.sum(tl.reshape(prob[:, None] * do, (BLOCK_T, G, D)), axis=1)
            kv_token = (slot_token + slot * s_kl)[:, None] + d[None, :]
            tl.store(D_DEPTH_K + kv_token, dk.to(D_DEPTH_K.dtype.element_ty), mask=token_valid[:, None])
            tl.store(D_DEPTH_V + kv_token, dv.to(D_DEPTH_V.dtype.element_ty), mask=token_valid[:, None])

        seq_row = (b * s_db + t * s_dt + head * s_dh)[:, None] + d[None, :]
        dq_seq_v = tl.load(DQ_SEQ + seq_row, mask=valid[:, None], other=0.0).to(tl.float32)
        dq_total = dq_seq_v + dq_acc * scale
        tl.store(DQ + q_row, dq_total.to(DQ.dtype.element_ty), mask=valid[:, None])

    @triton.jit(do_not_specialize=["N", "T"])
    def _mola_depth_merge_direct_fwd_kernel(
        Q,
        SEQ_OUT,
        SEQ_LSE,
        K0, V0,
        K1, V1,
        K2, V2,
        K3, V3,
        OUT,
        JOINT_LSE,
        N,
        T,
        scale,
        s_qb, s_qt, s_qh,
        s_sb, s_st, s_sh,
        s_lb, s_lh,
        s_kb, s_kt, s_kh,
        NUM_SLOTS: tl.constexpr,
        G: tl.constexpr,
        D: tl.constexpr,
        BLOCK_T: tl.constexpr,
        LSE_IS_LOG2: tl.constexpr = True,
    ):
        """Zero-stack 1..4-slot fused depth merge (eliminates torch.stack copy & VRAM pin)."""
        LOG2E: tl.constexpr = 1.4426950408889634
        eff_scale = scale * LOG2E if LSE_IS_LOG2 else scale

        hkv = tl.program_id(1)
        rows = tl.arange(0, BLOCK_T * G)
        token = tl.program_id(0).to(tl.int64) * BLOCK_T + (rows // G)
        valid = token < N
        b = token // T
        t = token - b * T
        head = hkv * G + (rows % G)
        d = tl.arange(0, D)

        q_row = (b * s_qb + t * s_qt + head * s_qh)[:, None] + d[None, :]
        qv = tl.load(Q + q_row, mask=valid[:, None], other=0.0).to(tl.float32)
        s_row = (b * s_sb + t * s_st + head * s_sh)[:, None] + d[None, :]
        o = tl.load(SEQ_OUT + s_row, mask=valid[:, None], other=0.0).to(tl.float32)
        lse_row = b * s_lb + head * s_lh + t
        m = tl.load(SEQ_LSE + lse_row, mask=valid, other=-float("inf")).to(tl.float32)

        has_seq = m > -float("inf")
        acc = tl.where(has_seq, 1.0, 0.0)
        o = tl.where(has_seq[:, None], o, 0.0)
        kv_row = (b * s_kb + t * s_kt + hkv * s_kh)[:, None] + d[None, :]

        if NUM_SLOTS >= 1:
            ks = tl.load(K0 + kv_row, mask=valid[:, None], other=0.0).to(tl.float32)
            vs = tl.load(V0 + kv_row, mask=valid[:, None], other=0.0).to(tl.float32)
            sc = tl.sum(qv * ks, axis=1) * eff_scale
            m_new = tl.maximum(m, sc)
            keep = tl.where(m > -float("inf"), tl.math.exp2(m - m_new) if LSE_IS_LOG2 else tl.exp(m - m_new), 0.0)
            add = tl.math.exp2(sc - m_new) if LSE_IS_LOG2 else tl.exp(sc - m_new)
            acc = acc * keep + add
            o = o * keep[:, None] + add[:, None] * vs
            m = m_new
        if NUM_SLOTS >= 2:
            ks = tl.load(K1 + kv_row, mask=valid[:, None], other=0.0).to(tl.float32)
            vs = tl.load(V1 + kv_row, mask=valid[:, None], other=0.0).to(tl.float32)
            sc = tl.sum(qv * ks, axis=1) * eff_scale
            m_new = tl.maximum(m, sc)
            keep = tl.where(m > -float("inf"), tl.math.exp2(m - m_new) if LSE_IS_LOG2 else tl.exp(m - m_new), 0.0)
            add = tl.math.exp2(sc - m_new) if LSE_IS_LOG2 else tl.exp(sc - m_new)
            acc = acc * keep + add
            o = o * keep[:, None] + add[:, None] * vs
            m = m_new
        if NUM_SLOTS >= 3:
            ks = tl.load(K2 + kv_row, mask=valid[:, None], other=0.0).to(tl.float32)
            vs = tl.load(V2 + kv_row, mask=valid[:, None], other=0.0).to(tl.float32)
            sc = tl.sum(qv * ks, axis=1) * eff_scale
            m_new = tl.maximum(m, sc)
            keep = tl.where(m > -float("inf"), tl.math.exp2(m - m_new) if LSE_IS_LOG2 else tl.exp(m - m_new), 0.0)
            add = tl.math.exp2(sc - m_new) if LSE_IS_LOG2 else tl.exp(sc - m_new)
            acc = acc * keep + add
            o = o * keep[:, None] + add[:, None] * vs
            m = m_new
        if NUM_SLOTS >= 4:
            ks = tl.load(K3 + kv_row, mask=valid[:, None], other=0.0).to(tl.float32)
            vs = tl.load(V3 + kv_row, mask=valid[:, None], other=0.0).to(tl.float32)
            sc = tl.sum(qv * ks, axis=1) * eff_scale
            m_new = tl.maximum(m, sc)
            keep = tl.where(m > -float("inf"), tl.math.exp2(m - m_new) if LSE_IS_LOG2 else tl.exp(m - m_new), 0.0)
            add = tl.math.exp2(sc - m_new) if LSE_IS_LOG2 else tl.exp(sc - m_new)
            acc = acc * keep + add
            o = o * keep[:, None] + add[:, None] * vs
            m = m_new

        inv_acc = tl.where(acc > 0.0, 1.0 / acc, 0.0)
        tl.store(OUT + q_row, (o * inv_acc[:, None]).to(OUT.dtype.element_ty), mask=valid[:, None])
        joint_lse = tl.where(
            acc > 0.0,
            m + (tl.math.log2(acc) if LSE_IS_LOG2 else tl.log(acc)),
            -float("inf"),
        )
        tl.store(JOINT_LSE + lse_row, joint_lse, mask=valid)

    @triton.jit(do_not_specialize=["N", "T"])
    def _mola_depth_merge_direct_bwd_kernel(
        Q,
        K0, V0,
        K1, V1,
        K2, V2,
        K3, V3,
        OUT,
        GRAD_OUT,
        JOINT_LSE,
        DQ_SEQ,
        DQ,
        DK0, DV0,
        DK1, DV1,
        DK2, DV2,
        DK3, DV3,
        N,
        T,
        scale,
        s_qb, s_qt, s_qh,
        s_lb, s_lh,
        s_kb, s_kt, s_kh,
        s_db, s_dt, s_dh,
        NUM_SLOTS: tl.constexpr,
        G: tl.constexpr,
        D: tl.constexpr,
        BLOCK_T: tl.constexpr,
        LSE_IS_LOG2: tl.constexpr = True,
    ):
        """Zero-stack 1..4-slot depth backward writing directly to each slot's dK/dV."""
        LOG2E: tl.constexpr = 1.4426950408889634
        eff_scale = scale * LOG2E if LSE_IS_LOG2 else scale

        hkv = tl.program_id(1)
        rows = tl.arange(0, BLOCK_T * G)
        token = tl.program_id(0).to(tl.int64) * BLOCK_T + (rows // G)
        valid = token < N
        b = token // T
        t = token - b * T
        head = hkv * G + (rows % G)
        d = tl.arange(0, D)

        tokens = tl.program_id(0).to(tl.int64) * BLOCK_T + tl.arange(0, BLOCK_T)
        token_valid = tokens < N

        q_row = (b * s_qb + t * s_qt + head * s_qh)[:, None] + d[None, :]
        qv = tl.load(Q + q_row, mask=valid[:, None], other=0.0).to(tl.float32)
        do = tl.load(GRAD_OUT + q_row, mask=valid[:, None], other=0.0).to(tl.float32)
        ov = tl.load(OUT + q_row, mask=valid[:, None], other=0.0).to(tl.float32)
        delta = tl.sum(do * ov, axis=1)
        lse = tl.load(JOINT_LSE + b * s_lb + head * s_lh + t, mask=valid, other=0.0).to(tl.float32)
        lse_ok = lse > -float("inf")
        lse_safe = tl.where(lse_ok, lse, 0.0)

        kv_row = (b * s_kb + t * s_kt + hkv * s_kh)[:, None] + d[None, :]
        kv_token = ((tokens // T) * s_kb + (tokens % T) * s_kt + hkv * s_kh)[:, None] + d[None, :]
        dq_acc = tl.zeros([BLOCK_T * G, D], dtype=tl.float32)

        if NUM_SLOTS >= 1:
            ks = tl.load(K0 + kv_row, mask=valid[:, None], other=0.0).to(tl.float32)
            vs = tl.load(V0 + kv_row, mask=valid[:, None], other=0.0).to(tl.float32)
            sv = tl.sum(qv * ks, axis=1) * eff_scale - lse_safe
            prob = tl.where(lse_ok, tl.math.exp2(sv) if LSE_IS_LOG2 else tl.exp(sv), 0.0)
            dsc = prob * (tl.sum(do * vs, axis=1) - delta)
            dq_acc += dsc[:, None] * ks
            dk = tl.sum(tl.reshape(dsc[:, None] * qv, (BLOCK_T, G, D)), axis=1) * scale
            dv = tl.sum(tl.reshape(prob[:, None] * do, (BLOCK_T, G, D)), axis=1)
            tl.store(DK0 + kv_token, dk.to(DK0.dtype.element_ty), mask=token_valid[:, None])
            tl.store(DV0 + kv_token, dv.to(DV0.dtype.element_ty), mask=token_valid[:, None])
        if NUM_SLOTS >= 2:
            ks = tl.load(K1 + kv_row, mask=valid[:, None], other=0.0).to(tl.float32)
            vs = tl.load(V1 + kv_row, mask=valid[:, None], other=0.0).to(tl.float32)
            sv = tl.sum(qv * ks, axis=1) * eff_scale - lse_safe
            prob = tl.where(lse_ok, tl.math.exp2(sv) if LSE_IS_LOG2 else tl.exp(sv), 0.0)
            dsc = prob * (tl.sum(do * vs, axis=1) - delta)
            dq_acc += dsc[:, None] * ks
            dk = tl.sum(tl.reshape(dsc[:, None] * qv, (BLOCK_T, G, D)), axis=1) * scale
            dv = tl.sum(tl.reshape(prob[:, None] * do, (BLOCK_T, G, D)), axis=1)
            tl.store(DK1 + kv_token, dk.to(DK1.dtype.element_ty), mask=token_valid[:, None])
            tl.store(DV1 + kv_token, dv.to(DV1.dtype.element_ty), mask=token_valid[:, None])
        if NUM_SLOTS >= 3:
            ks = tl.load(K2 + kv_row, mask=valid[:, None], other=0.0).to(tl.float32)
            vs = tl.load(V2 + kv_row, mask=valid[:, None], other=0.0).to(tl.float32)
            sv = tl.sum(qv * ks, axis=1) * eff_scale - lse_safe
            prob = tl.where(lse_ok, tl.math.exp2(sv) if LSE_IS_LOG2 else tl.exp(sv), 0.0)
            dsc = prob * (tl.sum(do * vs, axis=1) - delta)
            dq_acc += dsc[:, None] * ks
            dk = tl.sum(tl.reshape(dsc[:, None] * qv, (BLOCK_T, G, D)), axis=1) * scale
            dv = tl.sum(tl.reshape(prob[:, None] * do, (BLOCK_T, G, D)), axis=1)
            tl.store(DK2 + kv_token, dk.to(DK2.dtype.element_ty), mask=token_valid[:, None])
            tl.store(DV2 + kv_token, dv.to(DV2.dtype.element_ty), mask=token_valid[:, None])
        if NUM_SLOTS >= 4:
            ks = tl.load(K3 + kv_row, mask=valid[:, None], other=0.0).to(tl.float32)
            vs = tl.load(V3 + kv_row, mask=valid[:, None], other=0.0).to(tl.float32)
            sv = tl.sum(qv * ks, axis=1) * eff_scale - lse_safe
            prob = tl.where(lse_ok, tl.math.exp2(sv) if LSE_IS_LOG2 else tl.exp(sv), 0.0)
            dsc = prob * (tl.sum(do * vs, axis=1) - delta)
            dq_acc += dsc[:, None] * ks
            dk = tl.sum(tl.reshape(dsc[:, None] * qv, (BLOCK_T, G, D)), axis=1) * scale
            dv = tl.sum(tl.reshape(prob[:, None] * do, (BLOCK_T, G, D)), axis=1)
            tl.store(DK3 + kv_token, dk.to(DK3.dtype.element_ty), mask=token_valid[:, None])
            tl.store(DV3 + kv_token, dv.to(DV3.dtype.element_ty), mask=token_valid[:, None])

        seq_row = (b * s_db + t * s_dt + head * s_dh)[:, None] + d[None, :]
        dq_seq_v = tl.load(DQ_SEQ + seq_row, mask=valid[:, None], other=0.0).to(tl.float32)
        dq_total = dq_seq_v + dq_acc * scale
        tl.store(DQ + q_row, dq_total.to(DQ.dtype.element_ty), mask=valid[:, None])

    @triton.jit(do_not_specialize=["T"])
    def _mola_delta_bshd_kernel(
        OUT,
        DO,
        DELTA,
        T,
        H: tl.constexpr,
        D: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        """Single-pass BF16-read Delta = sum(Out * dO, dim=-1) -> [B, H, T] FP32."""
        pid_t = tl.program_id(0)
        bh = tl.program_id(1)
        b = bh // H
        h = bh - b * H
        ts = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        m_t = ts < T
        dims = tl.arange(0, D)
        sqt: tl.constexpr = H * D
        row_off = (b.to(tl.int64) * T + ts[:, None].to(tl.int64)) * sqt + h * D + dims[None, :]
        o = tl.load(OUT + row_off, mask=m_t[:, None], other=0.0).to(tl.float32)
        do = tl.load(DO + row_off, mask=m_t[:, None], other=0.0).to(tl.float32)
        delta = tl.sum(o * do, axis=1)
        tl.store(DELTA + bh.to(tl.int64) * T + ts, delta, mask=m_t)

    @triton.jit(do_not_specialize=["T"])
    def _mola_pack_k_bhtd_kernel(
        K_BSHD,
        K_BHTD,
        T,
        H: tl.constexpr,
        D: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        """2D tiled BSHD [B, T, H, D] -> contiguous BHTD [B, H, T, D] K pack."""
        pid_t = tl.program_id(0)
        bh = tl.program_id(1)
        b = bh // H
        h = bh - b * H
        ts = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        m_t = ts < T
        dims = tl.arange(0, D)
        sqt: tl.constexpr = H * D
        in_off = (b.to(tl.int64) * T + ts[:, None].to(tl.int64)) * sqt + h * D + dims[None, :]
        k = tl.load(K_BSHD + in_off, mask=m_t[:, None], other=0.0)
        out_off = (bh.to(tl.int64) * T + ts[:, None].to(tl.int64)) * D + dims[None, :]
        tl.store(K_BHTD + out_off, k, mask=m_t[:, None])

    @triton.jit(do_not_specialize=["M"])
    def _umolt_pack_kv_qknorm_fwd_kernel(
        KV_BSHD,
        K_ROPE,
        K_NORM_W,
        K_OUT,
        V_OUT,
        K_NOPE_SAVE,
        RSTD_OUT,
        M,
        H: tl.constexpr,
        D_NOPE: tl.constexpr,
        D_ROPE: tl.constexpr,
        D_V: tl.constexpr,
        EPS: tl.constexpr,
        HAS_NORM: tl.constexpr,
        SAVE_COMPACT: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        """Fused single-pass [k_nope(48), k_rope(16)] + RMSNorm(64) + contiguous V split."""
        pid_m = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)
        rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        m_r = rows < M
        dims = tl.arange(0, 64)
        kv_stride: tl.constexpr = D_NOPE + D_V
        kv_row = (rows[:, None] * H + h) * kv_stride

        # Contiguous V [B, T, H, 64]
        v = tl.load(KV_BSHD + kv_row + D_NOPE + dims[None, :], mask=m_r[:, None], other=0.0)
        out_row = (rows[:, None] * H + h) * 64 + dims[None, :]
        tl.store(V_OUT + out_row, v, mask=m_r[:, None])

        # K = [k_nope (0..47), k_rope (48..63)]
        is_nope = dims < D_NOPE
        d_nope = tl.where(is_nope, dims, 0)
        d_rope = tl.where(is_nope, 0, dims - D_NOPE)
        kn = tl.load(KV_BSHD + kv_row + d_nope[None, :], mask=m_r[:, None] & is_nope[None, :], other=0.0)
        kr = tl.load(
            K_ROPE + rows[:, None] * D_ROPE + d_rope[None, :],
            mask=m_r[:, None] & (~is_nope[None, :]),
            other=0.0,
        )
        if SAVE_COMPACT:
            # Save only 48-dim k_nope (48 MiB vs 64 MiB k_cat -> -16 MiB/layer!)
            kn_off = (rows[:, None] * H + h) * D_NOPE + d_nope[None, :]
            tl.store(K_NOPE_SAVE + kn_off, kn, mask=m_r[:, None] & is_nope[None, :])
        k_tile = tl.where(is_nope[None, :], kn, kr)
        if HAS_NORM:
            kw = tl.load(K_NORM_W + dims).to(tl.float32)
            kf = k_tile.to(tl.float32)
            rstd = 1.0 / tl.sqrt(tl.sum(kf * kf, axis=1) / 64.0 + EPS)
            if SAVE_COMPACT:
                tl.store(RSTD_OUT + rows * H + h, rstd, mask=m_r)
            k_tile = (kf * rstd[:, None] * kw[None, :]).to(K_OUT.dtype.element_ty)
        tl.store(K_OUT + out_row, k_tile, mask=m_r[:, None])

    @triton.jit(do_not_specialize=["M"])
    def _umolt_pack_kv_qknorm_bwd_kernel(
        DK_OUT,
        DV_OUT,
        K_NOPE_SAVE,
        K_ROPE,
        K_NORM_W,
        RSTD,
        DKV_OUT,
        DKR_PARTIAL,
        DW_PART,
        M,
        H: tl.constexpr,
        D_NOPE: tl.constexpr,
        D_ROPE: tl.constexpr,
        D_V: tl.constexpr,
        HAS_NORM: tl.constexpr,
        GROUP_M: tl.constexpr,
    ):
        """Fused RMSNorm(64) bwd + direct dKV [M, H, 112] assembly + partial dK_rope/dW."""
        pid = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)
        num_g = tl.num_programs(0).to(tl.int64)
        dims = tl.arange(0, 64)
        is_nope = dims < D_NOPE
        d_nope = tl.where(is_nope, dims, 0)
        d_rope = tl.where(is_nope, 0, dims - D_NOPE)
        kv_stride: tl.constexpr = D_NOPE + D_V
        if HAS_NORM:
            w = tl.load(K_NORM_W + dims).to(tl.float32)
            dw_acc = tl.zeros((64,), dtype=tl.float32)

        row_begin = pid * GROUP_M
        for r in range(0, GROUP_M):
            row = row_begin + r
            if row < M:
                in_base = (row * H + h) * 64
                kv_base = (row * H + h) * kv_stride
                dv = tl.load(DV_OUT + in_base + dims)
                tl.store(DKV_OUT + kv_base + D_NOPE + dims, dv)

                dk = tl.load(DK_OUT + in_base + dims).to(tl.float32)
                if HAS_NORM:
                    kn = tl.load(
                        K_NOPE_SAVE + (row * H + h) * D_NOPE + d_nope,
                        mask=is_nope,
                        other=0.0,
                    ).to(tl.float32)
                    kr = tl.load(
                        K_ROPE + row * D_ROPE + d_rope,
                        mask=(~is_nope),
                        other=0.0,
                    ).to(tl.float32)
                    x = tl.where(is_nope, kn, kr)
                    rs = tl.load(RSTD + row * H + h).to(tl.float32)
                    gn = dk * w
                    dot = tl.sum(gn * x, axis=0)
                    dx = rs * gn - x * (rs * rs * rs * dot / 64.0)
                    dw_acc += dk * x * rs
                else:
                    dx = dk

                dx_cast = dx.to(DKV_OUT.dtype.element_ty)
                tl.store(DKV_OUT + kv_base + d_nope, dx_cast, mask=is_nope)
                tl.store(
                    DKR_PARTIAL + (row * H + h) * D_ROPE + d_rope,
                    dx.to(DKR_PARTIAL.dtype.element_ty),
                    mask=(~is_nope),
                )

        if HAS_NORM:
            tl.store(DW_PART + (h * num_g + pid) * 64 + dims, dw_acc)

    @triton.jit(do_not_specialize=["M"])
    def _umolt_dkr_reduce_kernel(
        DKR_PARTIAL,
        DKR_OUT,
        M,
        H: tl.constexpr,
        D_ROPE: tl.constexpr,
        GROUP_M: tl.constexpr,
    ):
        """Reduce partial dK_rope [M, H, 16] across H heads -> [M, 16]."""
        pid = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, 16)
        row_begin = pid * GROUP_M
        for r in range(0, GROUP_M):
            row = row_begin + r
            if row < M:
                acc = tl.zeros((16,), dtype=tl.float32)
                for h in range(0, H):
                    acc += tl.load(DKR_PARTIAL + (row * H + h) * D_ROPE + offs).to(tl.float32)
                tl.store(DKR_OUT + row * D_ROPE + offs, acc.to(DKR_OUT.dtype.element_ty))

    @triton.jit(do_not_specialize=["NQ", "NP"])
    def _mola_landmark_seq_fwd_kernel(
        Q,
        K_BHTD,
        V,
        PrefixK,
        PrefixV,
        Routes,
        Out,
        LSE_log2_out,
        NQ,
        NP,
        H: tl.constexpr,
        D: tl.constexpr,
        BLK: tl.constexpr,
        SCALE: tl.constexpr,
        STRICT_CAUSAL: tl.constexpr,
        HAS_REMOTE: tl.constexpr,
        TOPM: tl.constexpr,
    ):
        """Hybrid BSHD Q/V/Out + BHTD K Landmark sequence attention forward (strict j<t or inclusive j<=t).

        Outputs ``Out [B, T, H, D]`` and log2 ``LSE_log2_out [B, H, T]`` (``-inf`` when
        a strict-causal row has zero visible keys, e.g. ``t == 0`` with ``HAS_REMOTE=False``).
        """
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
        bh_nq = bh.to(tl.int64) * NQ
        b_nq = b.to(tl.int64) * NQ

        q_vals = tl.load(Q + (b_nq + offs_m[:, None]) * sqt + h * D + offs_d[None, :])
        m_prev = tl.zeros([BLK], dtype=tl.float32) - float("inf")
        l_prev = tl.zeros([BLK], dtype=tl.float32)
        acc = tl.zeros([BLK, D], dtype=tl.float32)

        # Phase 1: Sparse remote prefix blocks (strictly before current chunk)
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
                alpha = tl.where(m_prev > -float("inf"), tl.math.exp2(m_prev - m_curr), 0.0)
                remote_mass = tl.math.exp2(landmark_qk - m_curr)
                l_prev = l_prev * alpha + remote_mass
                acc = acc * alpha[:, None]
                row_scale = remote_mass * inv_denom
                acc += tl.dot((normal_p * row_scale[:, None]).to(Q.dtype.element_ty), v_rem, allow_tf32=False)
                m_prev = m_curr

        # Phase 2: Local historical blocks 0 .. start_m - 1 (contiguous BHTD K + preloaded BSHD V)
        k_base = K_BHTD + bh_nq * D
        v_base = V + b_nq * sqt + h * D
        for kb in range(0, start_m):
            n_cur = kb * BLK + offs_n
            k_vals = tl.load(k_base + n_cur[None, :] * D + offs_d[:, None])
            v_vals = tl.load(v_base + n_cur[:, None] * sqt + offs_d[None, :])
            qk = tl.dot(q_vals, k_vals, allow_tf32=False) * SCALE_LOG2

            landmark_qk = tl.max(tl.where(is_lm, qk, -float("inf")), axis=1)
            normal_qk = tl.where(is_lm, -float("inf"), qk)
            normal_m = tl.max(normal_qk, axis=1)
            normal_p = tl.math.exp2(normal_qk - normal_m[:, None])
            inv_denom = 1.0 / tl.sum(normal_p, axis=1)

            m_curr = tl.maximum(m_prev, landmark_qk)
            alpha = tl.where(m_prev > -float("inf"), tl.math.exp2(m_prev - m_curr), 0.0)
            landmark_p = tl.math.exp2(landmark_qk - m_curr)
            l_prev = l_prev * alpha + landmark_p
            acc = acc * alpha[:, None]
            row_scale = landmark_p * inv_denom
            acc += tl.dot((normal_p * row_scale[:, None]).to(Q.dtype.element_ty), v_vals, allow_tf32=False)
            m_prev = m_curr

        # Phase 3: Local diagonal block (kb == start_m)
        n_cur = start_m * BLK + offs_n
        k_vals = tl.load(k_base + n_cur[None, :] * D + offs_d[:, None])
        v_vals = tl.load(v_base + n_cur[:, None] * sqt + offs_d[None, :])
        qk = tl.dot(q_vals, k_vals, allow_tf32=False)
        local_r = tl.arange(0, BLK)
        if STRICT_CAUSAL:
            mask_diag = local_r[:, None] > offs_n[None, :]
        else:
            effective = local_r - tl.where(local_r == BLK - 1, 1, 0)
            mask_diag = effective[:, None] >= offs_n[None, :]
        qk = tl.where(mask_diag, qk, -float("inf"))

        row_max = tl.max(qk, axis=1) * SCALE_LOG2
        m_curr = tl.maximum(row_max, m_prev)
        has_any = m_curr > -float("inf")
        m_safe = tl.where(has_any, m_curr, 0.0)
        alpha = tl.where(m_prev > -float("inf"), tl.math.exp2(m_prev - m_safe), 0.0)
        p = tl.where(has_any[:, None], tl.math.exp2(qk * SCALE_LOG2 - m_safe[:, None]), 0.0)
        l_curr = tl.sum(p, axis=1) + l_prev * alpha
        acc = acc * alpha[:, None]
        acc += tl.dot(p.to(Q.dtype.element_ty), v_vals, allow_tf32=False)

        inv_l = tl.where(l_curr > 0.0, 1.0 / l_curr, 0.0)
        acc = acc * inv_l[:, None]
        lse_log2 = tl.where(l_curr > 0.0, m_safe + tl.math.log2(l_curr), -float("inf"))

        tl.store(LSE_log2_out + bh_nq + offs_m, lse_log2)
        o_ptrs = Out + (b_nq + offs_m[:, None]) * sqt + h * D + offs_d[None, :]
        tl.store(o_ptrs, acc.to(Out.dtype.element_ty))

    @triton.jit(do_not_specialize=["NQ", "NP"])
    def _mola_landmark_seq_dq_kernel(
        Q,
        K_BHTD,
        V,
        PrefixK,
        PrefixV,
        Routes,
        DO,
        LSE_log2_in,
        Delta,
        DQ,
        NQ,
        NP,
        H: tl.constexpr,
        D: tl.constexpr,
        BLK: tl.constexpr,
        SCALE: tl.constexpr,
        STRICT_CAUSAL: tl.constexpr,
        HAS_REMOTE: tl.constexpr,
        TOPM: tl.constexpr,
    ):
        """Hybrid BSHD/BHTD Landmark backward dQ using joint_lse_log2 and joint delta."""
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
        bh_nq = bh.to(tl.int64) * NQ
        b_nq = b.to(tl.int64) * NQ

        q_off = (b_nq + rows[:, None]) * sqt + h * D + dims[None, :]
        q = tl.load(Q + q_off)
        do = tl.load(DO + q_off)
        lse_raw = tl.load(LSE_log2_in + bh_nq + rows).to(tl.float32)
        lse_ok = lse_raw > -float("inf")
        lse_log2 = tl.where(lse_ok, lse_raw, 0.0)
        delta = tl.load(Delta + bh_nq + rows).to(tl.float32)
        dq = tl.zeros((BLK, D), dtype=tl.float32)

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
                gate = tl.where(lse_ok, tl.math.exp2(lm - lse_log2), 0.0)
                p = p * (gate / tl.sum(p, axis=1))[:, None]
                dp = tl.dot(do, vt_rem, allow_tf32=False)
                pdp = p * dp
                gate_avg = tl.sum(pdp, axis=1)
                inv_g = tl.where(gate > 1.0e-30, 1.0 / gate, 0.0)
                avg = gate_avg * inv_g
                ds = tl.where(is_lm, (gate_avg - gate * delta)[:, None], pdp - p * avg[:, None])
                dq += tl.dot(ds.to(Q.dtype.element_ty), k_rem, allow_tf32=False)

        k_base = K_BHTD + bh_nq * D
        v_base = V + b_nq * sqt + h * D
        for kb in range(0, pid):
            n_cur = kb * BLK + cols
            k = tl.load(k_base + n_cur[:, None] * D + dims[None, :])
            vt = tl.load(v_base + n_cur[None, :] * sqt + dims[:, None])
            s = tl.dot(q, tl.trans(k), allow_tf32=False)
            lm = tl.max(tl.where(is_lm, s, -float("inf")), axis=1) * SCALE_LOG2
            s_n = tl.where(is_lm, -float("inf"), s)
            s_m = tl.max(s_n, axis=1) * SCALE_LOG2
            p = tl.math.exp2(s_n * SCALE_LOG2 - s_m[:, None])
            gate = tl.where(lse_ok, tl.math.exp2(lm - lse_log2), 0.0)
            p = p * (gate / tl.sum(p, axis=1))[:, None]
            dp = tl.dot(do, vt, allow_tf32=False)
            pdp = p * dp
            gate_avg = tl.sum(pdp, axis=1)
            inv_g = tl.where(gate > 1.0e-30, 1.0 / gate, 0.0)
            avg = gate_avg * inv_g
            ds = tl.where(is_lm, (gate_avg - gate * delta)[:, None], pdp - p * avg[:, None])
            dq += tl.dot(ds.to(Q.dtype.element_ty), k, allow_tf32=False)

        n_cur = pid * BLK + cols
        k = tl.load(k_base + n_cur[:, None] * D + dims[None, :])
        vt = tl.load(v_base + n_cur[None, :] * sqt + dims[:, None])
        s = tl.dot(q, tl.trans(k), allow_tf32=False)
        if STRICT_CAUSAL:
            mask_diag = cols[:, None] > cols[None, :]
        else:
            effective = cols - tl.where(cols == BLK - 1, 1, 0)
            mask_diag = effective[:, None] >= cols[None, :]
        s = tl.where(mask_diag, s, -float("inf"))
        p = tl.where(lse_ok[:, None], tl.math.exp2(s * SCALE_LOG2 - lse_log2[:, None]), 0.0)
        dp = tl.dot(do, vt, allow_tf32=False)
        ds = p * (dp - delta[:, None])
        dq += tl.dot(ds.to(Q.dtype.element_ty), k, allow_tf32=False)

        tl.store(DQ + q_off, (dq * SCALE).to(DQ.dtype.element_ty))

    @triton.jit(do_not_specialize=["NQ"])
    def _mola_landmark_seq_dkdv_kernel(
        Q,
        K_BHTD,
        V,
        DO,
        LSE_log2_in,
        Delta,
        DK,
        DV,
        NQ,
        H: tl.constexpr,
        D: tl.constexpr,
        BLK: tl.constexpr,
        QT: tl.constexpr,
        SCALE: tl.constexpr,
        STRICT_CAUSAL: tl.constexpr,
        HOIST_DP: tl.constexpr = False,
    ):
        """Zero-spill QT=64/32 W=4 dK/dV kernel using joint_lse_log2 and HOIST_DP."""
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
        bh_nq = bh.to(tl.int64) * NQ
        b_nq = b.to(tl.int64) * NQ

        n_cur = kb * BLK + cols
        k_base = K_BHTD + bh_nq * D
        v_base = V + b_nq * sqt + h * D
        kt = tl.load(k_base + n_cur[None, :] * D + dims[:, None])
        vt = tl.load(v_base + n_cur[None, :] * sqt + dims[:, None])

        dk = tl.zeros((BLK, D), dtype=tl.float32)
        dv = tl.zeros((BLK, D), dtype=tl.float32)

        q_base = Q + b_nq * sqt + h * D
        do_base = DO + b_nq * sqt + h * D

        # 1. Local diagonal query block
        for part in range(0, BLK, QT):
            rows = kb * BLK + part + qr
            q = tl.load(q_base + rows[:, None] * sqt + dims[None, :])
            do = tl.load(do_base + rows[:, None] * sqt + dims[None, :])
            lse_raw = tl.load(LSE_log2_in + bh_nq + rows).to(tl.float32)
            lse_ok = lse_raw > -float("inf")
            lse_log2 = tl.where(lse_ok, lse_raw, 0.0)
            delta = tl.load(Delta + bh_nq + rows).to(tl.float32)

            local_r = part + qr
            s = tl.dot(q, kt, allow_tf32=False) * SCALE_LOG2
            if STRICT_CAUSAL:
                mask_diag = local_r[:, None] > cols[None, :]
            else:
                effective = local_r - tl.where(local_r == BLK - 1, 1, 0)
                mask_diag = effective[:, None] >= cols[None, :]
            s = tl.where(mask_diag, s, -float("inf"))
            p = tl.where(lse_ok[:, None], tl.math.exp2(s - lse_log2[:, None]), 0.0)
            dv += tl.dot(tl.trans(p.to(Q.dtype.element_ty)), do, allow_tf32=False)
            dp = tl.dot(do, vt, allow_tf32=False)
            ds = p * (dp - delta[:, None])
            dk += tl.dot(tl.trans(ds.to(Q.dtype.element_ty)), q, allow_tf32=False)

        # 2. Strictly later query blocks treat kb as historical
        start = (kb + 1) * BLK
        for row_start in range(start, NQ, QT):
            rows = row_start + qr
            q = tl.load(q_base + rows[:, None] * sqt + dims[None, :])
            do = tl.load(do_base + rows[:, None] * sqt + dims[None, :])
            lse_raw = tl.load(LSE_log2_in + bh_nq + rows).to(tl.float32)
            lse_ok = lse_raw > -float("inf")
            lse_log2 = tl.where(lse_ok, lse_raw, 0.0)

            s = tl.dot(q, kt, allow_tf32=False) * SCALE_LOG2
            lm = tl.max(tl.where(is_lm, s, -float("inf")), axis=1)
            s_n = tl.where(is_lm, -float("inf"), s)
            s_m = tl.max(s_n, axis=1)
            if HOIST_DP:
                dp = tl.dot(do, vt, allow_tf32=False)
                p = tl.math.exp2(s_n - s_m[:, None])
                gate = tl.where(lse_ok, tl.math.exp2(lm - lse_log2), 0.0)
                p = p * (gate / tl.sum(p, axis=1))[:, None]
                dv += tl.dot(tl.trans(p.to(Q.dtype.element_ty)), do, allow_tf32=False)
                pdp = p * dp
                gate_avg = tl.sum(pdp, axis=1)
                inv_g = tl.where(gate > 1.0e-30, 1.0 / gate, 0.0)
                avg = gate_avg * inv_g
                delta = tl.load(Delta + bh_nq + rows).to(tl.float32)
                ds = tl.where(is_lm, (gate_avg - gate * delta)[:, None], pdp - p * avg[:, None])
            else:
                p = tl.math.exp2(s_n - s_m[:, None])
                gate = tl.where(lse_ok, tl.math.exp2(lm - lse_log2), 0.0)
                p = p * (gate / tl.sum(p, axis=1))[:, None]
                dv += tl.dot(tl.trans(p.to(Q.dtype.element_ty)), do, allow_tf32=False)
                dp = tl.dot(do, vt, allow_tf32=False)
                pdp = p * dp
                gate_avg = tl.sum(pdp, axis=1)
                inv_g = tl.where(gate > 1.0e-30, 1.0 / gate, 0.0)
                avg = gate_avg * inv_g
                delta = tl.load(Delta + bh_nq + rows).to(tl.float32)
                ds = tl.where(is_lm, (gate_avg - gate * delta)[:, None], pdp - p * avg[:, None])
            dk += tl.dot(tl.trans(ds.to(Q.dtype.element_ty)), q, allow_tf32=False)

        out_off = (b_nq + n_cur[:, None]) * sqt + h * D + dims[None, :]
        tl.store(DK + out_off, (dk * SCALE).to(DK.dtype.element_ty))
        tl.store(DV + out_off, dv.to(DV.dtype.element_ty))

else:
    _mola_depth_merge_fwd_kernel = None  # type: ignore[assignment]
    _mola_depth_merge_bwd_kernel = None  # type: ignore[assignment]
    _mola_depth_merge_direct_fwd_kernel = None  # type: ignore[assignment]
    _mola_depth_merge_direct_bwd_kernel = None  # type: ignore[assignment]
    _mola_delta_bshd_kernel = None  # type: ignore[assignment]
    _mola_pack_k_bhtd_kernel = None  # type: ignore[assignment]
    _umolt_pack_kv_qknorm_fwd_kernel = None  # type: ignore[assignment]
    _umolt_pack_kv_qknorm_bwd_kernel = None  # type: ignore[assignment]
    _umolt_dkr_reduce_kernel = None  # type: ignore[assignment]
    _mola_landmark_seq_fwd_kernel = None  # type: ignore[assignment]
    _mola_landmark_seq_dq_kernel = None  # type: ignore[assignment]
    _mola_landmark_seq_dkdv_kernel = None  # type: ignore[assignment]


class _UMoLTPackKVQKNormFunc(torch.autograd.Function):
    """Single-pass CUDA/Triton [k_nope(48), k_rope(16)] + RMSNorm(64) + contiguous V split."""

    @staticmethod
    def forward(
        ctx,
        kv_bshd: torch.Tensor,
        k_rope: torch.Tensor,
        k_norm_weight: torch.Tensor | None,
        eps: float,
        k_norm_param: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        from .sm120_fp8_attn import (
            can_use_mola_cuda_glue_device,
            load_mla_sm120_ext,
            parse_mola_cuda_glue_env,
        )

        kv_c = kv_bshd.contiguous()
        kr_c = k_rope.contiguous()
        B, T, H, kv_dim = kv_c.shape
        M = B * T
        d_rope = int(kr_c.shape[-1])
        d_v = 64
        d_nope = kv_dim - d_v
        has_norm = k_norm_weight is not None
        need_grad = bool(any(ctx.needs_input_grad[:3]))
        save_compact = bool(has_norm and need_grad)
        kw_c = k_norm_weight.contiguous() if has_norm else None

        glue_mode, req_cuda_glue = parse_mola_cuda_glue_env()
        ok_dev, dev_reason = can_use_mola_cuda_glue_device(kv_c.device)
        can_cuda = bool(
            ok_dev
            and kv_c.dtype == torch.bfloat16
            and kr_c.dtype == torch.bfloat16
            and (not has_norm or (kw_c is not None and kw_c.dtype in (torch.float32, torch.bfloat16)))
        )
        used_cuda = False
        k_nope_save: torch.Tensor | None = None
        rstd_out: torch.Tensor | None = None

        if can_cuda:
            try:
                ext = load_mla_sm120_ext()
                k_out, v_out, k_nope_save, rstd_out = ext.umolt_pack_kv_qknorm_fwd(
                    kv_c,
                    kr_c,
                    kw_c if has_norm else None,
                    float(eps),
                    bool(save_compact),
                )
                _MOLA_STATS["fused_pack_kv_qknorm_cuda_hits"] += 1
                used_cuda = True
            except Exception as exc:
                _record_cuda_glue_fallback(
                    f"pack_kv_qknorm_fwd_error:{type(exc).__name__}:{exc}",
                    require_cuda_glue=req_cuda_glue,
                )
        elif glue_mode != "0" and req_cuda_glue:
            _record_cuda_glue_fallback(
                f"pack_kv_qknorm_fwd:{dev_reason if not ok_dev else 'unsupported_dtype'}",
                require_cuda_glue=True,
            )

        if not used_cuda:
            if not _HAS_TRITON:
                raise RuntimeError("umolt_pack_kv_qknorm requires CUDA glue or Triton")
            k_out = torch.empty((B, T, H, 64), device=kv_c.device, dtype=kv_c.dtype)
            v_out = torch.empty((B, T, H, 64), device=kv_c.device, dtype=kv_c.dtype)
            k_nope_save = (
                torch.empty((B, T, H, d_nope), device=kv_c.device, dtype=kv_c.dtype)
                if save_compact
                else kv_c
            )
            rstd_out = (
                torch.empty((M, H), device=kv_c.device, dtype=torch.float32)
                if save_compact
                else kv_c
            )
            kw_arg = kw_c if has_norm else kv_c
            block_m = 8 if M >= 32 else 1
            _umolt_pack_kv_qknorm_fwd_kernel[(triton.cdiv(M, block_m), H)](
                kv_c,
                kr_c,
                kw_arg,
                k_out,
                v_out,
                k_nope_save,
                rstd_out,
                M,
                H=H,
                D_NOPE=d_nope,
                D_ROPE=d_rope,
                D_V=d_v,
                EPS=float(eps),
                HAS_NORM=has_norm,
                SAVE_COMPACT=save_compact,
                BLOCK_M=block_m,
                num_warps=4,
            )

        _MOLA_STATS["fused_pack_kv_qknorm_hits"] += 1

        if need_grad:
            ctx.save_for_backward(
                k_nope_save if save_compact else None,
                kr_c if save_compact else None,
                kw_c if has_norm else None,
                rstd_out if save_compact else None,
            )
            ctx.meta = (
                B,
                T,
                H,
                d_nope,
                d_rope,
                d_v,
                has_norm,
                kv_c.dtype,
                kr_c.dtype,
                k_norm_weight.dtype if has_norm else None,
                used_cuda,
            )
            ctx.k_norm_param = k_norm_param
        return k_out, v_out

    @staticmethod
    def backward(ctx, grad_k: torch.Tensor | None, grad_v: torch.Tensor | None):
        k_nope_save, kr_c, kw_c, rstd = ctx.saved_tensors
        B, T, H, d_nope, d_rope, d_v, has_norm, kv_dtype, kr_dtype, kw_dtype, used_cuda = ctx.meta
        M = B * T
        device = (grad_k if grad_k is not None else grad_v).device
        dk_c = (
            grad_k.contiguous()
            if grad_k is not None
            else torch.zeros((B, T, H, 64), device=device, dtype=kv_dtype)
        )
        dv_c = (
            grad_v.contiguous()
            if grad_v is not None
            else torch.zeros((B, T, H, 64), device=device, dtype=kv_dtype)
        )

        if used_cuda:
            from speed.common_wgrad import _WAVE19_DEFRAG_STATS, can_accum_wgrad_inplace
            from .sm120_fp8_attn import load_mla_sm120_ext

            ext = load_mla_sm120_ext()
            need_dw = bool(has_norm and ctx.needs_input_grad[2])
            dw_accum_f32: torch.Tensor | None = None
            inplace_dw = False
            if need_dw:
                param = ctx.k_norm_param
                if (
                    can_accum_wgrad_inplace(param, torch.float32)
                    and param.device == device
                    and int(param.numel()) == 64
                ):
                    existing = param.grad
                    if existing is None:
                        dw_accum_f32 = torch.zeros_like(param)
                        param.grad = dw_accum_f32
                        inplace_dw = True
                    elif (
                        existing.dtype == torch.float32
                        and existing.device == device
                        and existing.shape == param.shape
                        and existing.is_contiguous()
                    ):
                        dw_accum_f32 = existing
                        inplace_dw = True

            kr_arg = kr_c if kr_c is not None else torch.empty((B, T, 1, d_rope), device=device, dtype=kr_dtype)
            dkv_out, dkr_out, dw_f32 = ext.umolt_pack_kv_qknorm_bwd(
                dk_c,
                dv_c,
                k_nope_save if has_norm else None,
                kr_arg,
                kw_c if has_norm else None,
                rstd if has_norm else None,
                dw_accum_f32 if inplace_dw else None,
                bool(need_dw),
            )
            dw_ret: torch.Tensor | None = None
            if inplace_dw:
                _WAVE19_DEFRAG_STATS["rmsnorm_dw_inplace_hits"] += 1
            elif need_dw and dw_f32 is not None:
                dw_ret = dw_f32.to(dtype=kw_dtype) if kw_dtype is not None and dw_f32.dtype != kw_dtype else dw_f32
            return dkv_out, dkr_out, dw_ret, None, None

        dkv_out = torch.empty((B, T, H, d_nope + d_v), device=device, dtype=kv_dtype)
        dkr_partial = torch.empty((M, H, d_rope), device=device, dtype=torch.float32)

        group_m = 32 if M >= 128 else max(1, M)
        num_g = triton.cdiv(M, group_m)
        dw_part = (
            torch.empty((H * num_g, 64), device=device, dtype=torch.float32)
            if has_norm
            else dkv_out
        )
        _umolt_pack_kv_qknorm_bwd_kernel[(num_g, H)](
            dk_c,
            dv_c,
            k_nope_save if has_norm else dkv_out,
            kr_c if has_norm else dkv_out,
            kw_c if has_norm else dkv_out,
            rstd if has_norm else dkv_out,
            dkv_out,
            dkr_partial,
            dw_part,
            M,
            H=H,
            D_NOPE=d_nope,
            D_ROPE=d_rope,
            D_V=d_v,
            HAS_NORM=has_norm,
            GROUP_M=group_m,
            num_warps=4,
        )
        dkr_out = torch.empty((B, T, 1, d_rope), device=device, dtype=kr_dtype)
        red_gm = 16 if M >= 64 else 1
        _umolt_dkr_reduce_kernel[(triton.cdiv(M, red_gm),)](
            dkr_partial,
            dkr_out,
            M,
            H=H,
            D_ROPE=d_rope,
            GROUP_M=red_gm,
            num_warps=4,
        )
        del dkr_partial

        dw_ret = None
        if has_norm and ctx.needs_input_grad[2]:
            from speed.common_wgrad import rmsnorm_dw_inplace_or_return

            dw_ret = rmsnorm_dw_inplace_or_return(
                dw_part,
                ctx.k_norm_param,
                out_dtype=kw_dtype,
            )
        return dkv_out, dkr_out, dw_ret, None, None


class _UMoLTRMSNorm64Func(torch.autograd.Function):
    """Fast SM90/SM120 CUDA D=64 QK-RMSNorm (for U-MoLT q_qk_norm [B, T, H, 64])."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float, weight_param: Any) -> torch.Tensor:
        from .sm120_fp8_attn import load_mla_sm120_ext

        x_c = x.contiguous()
        w_c = weight.contiguous()
        need_grad = bool(ctx.needs_input_grad[0] or ctx.needs_input_grad[1])
        ext = load_mla_sm120_ext()
        y, rstd = ext.umolt_rmsnorm64_fwd(x_c, w_c, float(eps), bool(need_grad))
        _MOLA_STATS["fused_q_qknorm64_cuda_hits"] += 1
        if need_grad:
            ctx.save_for_backward(x_c, w_c, rstd)
            ctx.w_dtype = weight.dtype
            ctx.weight_param = weight_param
        return y

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor | None):
        if grad_y is None:
            return None, None, None, None
        from speed.common_wgrad import _WAVE19_DEFRAG_STATS, can_accum_wgrad_inplace
        from .sm120_fp8_attn import load_mla_sm120_ext

        x_c, w_c, rstd = ctx.saved_tensors
        dy_c = grad_y.contiguous()
        need_dw = bool(ctx.needs_input_grad[1])
        dw_accum_f32: torch.Tensor | None = None
        inplace_dw = False
        if need_dw:
            param = ctx.weight_param
            if (
                can_accum_wgrad_inplace(param, torch.float32)
                and param.device == x_c.device
                and int(param.numel()) == 64
            ):
                existing = param.grad
                if existing is None:
                    dw_accum_f32 = torch.zeros_like(param)
                    param.grad = dw_accum_f32
                    inplace_dw = True
                elif (
                    existing.dtype == torch.float32
                    and existing.device == x_c.device
                    and existing.shape == param.shape
                    and existing.is_contiguous()
                ):
                    dw_accum_f32 = existing
                    inplace_dw = True

        ext = load_mla_sm120_ext()
        dx, dw_f32 = ext.umolt_rmsnorm64_bwd(
            dy_c,
            x_c,
            w_c,
            rstd,
            dw_accum_f32 if inplace_dw else None,
            bool(need_dw),
        )
        dw_ret: torch.Tensor | None = None
        if inplace_dw:
            _WAVE19_DEFRAG_STATS["rmsnorm_dw_inplace_hits"] += 1
        elif need_dw and dw_f32 is not None:
            dw_ret = dw_f32.to(dtype=ctx.w_dtype) if dw_f32.dtype != ctx.w_dtype else dw_f32
        return (dx if ctx.needs_input_grad[0] else None), dw_ret, None, None


def umolt_rmsnorm64(x: torch.Tensor, norm_mod: Any | None) -> torch.Tensor | None:
    """Fast CUDA D=64 QK-RMSNorm for BF16 tensors (returns None if ineligible)."""
    if norm_mod is None or not x.is_cuda or x.dtype != torch.bfloat16 or x.ndim < 2 or int(x.shape[-1]) != 64:
        return None
    if bool(getattr(norm_mod, "zero_centered_gamma", False)):
        return None
    w = getattr(norm_mod, "weight", None)
    if w is None or not w.is_cuda or int(w.numel()) != 64 or w.dtype not in (torch.float32, torch.bfloat16):
        return None
    from .sm120_fp8_attn import can_use_mola_cuda_glue_device, parse_mola_cuda_glue_env

    mode, req_cuda_glue = parse_mola_cuda_glue_env()
    ok_dev, dev_reason = can_use_mola_cuda_glue_device(x.device)
    if not ok_dev:
        if mode != "0" and req_cuda_glue:
            _record_cuda_glue_fallback(f"rmsnorm64:{dev_reason}", require_cuda_glue=True)
        return None
    eps = float(getattr(norm_mod, "eps", 1e-6))
    try:
        return _UMoLTRMSNorm64Func.apply(x, w, eps, w)
    except Exception as exc:
        _record_cuda_glue_fallback(
            f"rmsnorm64_error:{type(exc).__name__}:{exc}",
            require_cuda_glue=req_cuda_glue,
        )
        return None


def umolt_pack_kv_qknorm(
    kv_bshd: torch.Tensor,
    k_rope: torch.Tensor,
    k_norm_mod: Any | None,
    *,
    qk_nope_head_dim: int,
    v_head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Fused NoPE [k_nope, k_rope] + QK-RMSNorm + contiguous V split (returns None if ineligible)."""
    if not (kv_bshd.is_cuda and k_rope.is_cuda):
        return None
    if kv_bshd.dtype not in (torch.bfloat16, torch.float16) or k_rope.dtype != kv_bshd.dtype:
        return None
    if int(qk_nope_head_dim) != 48 or int(v_head_dim) != 64 or int(k_rope.shape[-1]) != 16:
        return None
    if kv_bshd.ndim != 4 or k_rope.ndim != 4 or int(kv_bshd.shape[-1]) != 112:
        return None
    if not _HAS_TRITON:
        from .sm120_fp8_attn import can_use_mola_cuda_glue_device

        ok_dev, _ = can_use_mola_cuda_glue_device(kv_bshd.device)
        if not (ok_dev and kv_bshd.dtype == torch.bfloat16):
            return None
    kw = None
    eps = 1e-6
    if k_norm_mod is not None:
        if bool(getattr(k_norm_mod, "zero_centered_gamma", False)):
            return None
        kw = getattr(k_norm_mod, "weight", None)
        if kw is None or not kw.is_cuda or int(kw.numel()) != 64:
            return None
        eps = float(getattr(k_norm_mod, "eps", 1e-6))
    return _UMoLTPackKVQKNormFunc.apply(kv_bshd, k_rope, kw, eps, kw)


def _depth_merge_launch_cfg(q: torch.Tensor, depth_k: torch.Tensor, lse: torch.Tensor, scale: float):
    b, t, heads, dim = q.shape
    slots, kv_heads = int(depth_k.shape[2]), int(depth_k.shape[3])
    group = heads // kv_heads
    block_t = max(1, 32 // group)
    grid = (triton.cdiv(b * t, block_t), kv_heads)
    sizes = (b * t, t, slots, float(scale))
    strides = (*q.stride()[:3], *lse.stride()[:2], *depth_k.stride()[:4])
    meta = dict(G=group, D=dim, BLOCK_T=block_t, num_warps=4)
    return grid, sizes, strides, meta


def _depth_merge_direct_launch_cfg(q: torch.Tensor, k0: torch.Tensor, lse: torch.Tensor, scale: float):
    b, t, heads, dim = q.shape
    kv_heads = int(k0.shape[2])
    group = heads // kv_heads
    block_t = max(1, 32 // group)
    grid = (triton.cdiv(b * t, block_t), kv_heads)
    sizes = (b * t, t, float(scale))
    strides = (*q.stride()[:3], *lse.stride()[:2], *k0.stride()[:3])
    meta = dict(G=group, D=dim, BLOCK_T=block_t, num_warps=4)
    return grid, sizes, strides, meta


def _can_use_triton_landmark_mola(
    q: torch.Tensor,
    k_seq: torch.Tensor,
    v_seq: torch.Tensor,
    depth_kv: Sequence[tuple[torch.Tensor, torch.Tensor]],
    *,
    landmark_block_size: int,
    prefix_k: torch.Tensor | None,
    prefix_v: torch.Tensor | None,
    prefix_compressed: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, float, int] | None,
    routes: torch.Tensor | None,
    top_m: int,
) -> tuple[bool, str]:
    if not _HAS_TRITON:
        return False, "triton_unavailable"
    if not (q.is_cuda and k_seq.is_cuda and v_seq.is_cuda):
        return False, "non_cuda"
    if q.dtype not in (torch.bfloat16, torch.float16) or k_seq.dtype != q.dtype or v_seq.dtype != q.dtype:
        return False, f"unsupported_dtype:{q.dtype}"
    B, T, H, D = q.shape
    if k_seq.shape != (B, T, H, D) or v_seq.shape != (B, T, H, D):
        return False, f"shape_mismatch:q={tuple(q.shape)},k={tuple(k_seq.shape)},v={tuple(v_seq.shape)}"
    if int(landmark_block_size) != 64 or T <= 0 or (T % 64) != 0:
        return False, f"unsupported_landmark_T:{T}_blk:{landmark_block_size}"
    if D not in (32, 64, 128):
        return False, f"unsupported_head_dim:{D}"
    if depth_kv:
        h_kv0 = int(depth_kv[0][0].shape[2]) if depth_kv[0][0].ndim == 4 else 0
        if h_kv0 <= 0 or H % h_kv0 != 0 or (H // h_kv0) not in (1, 2, 4, 8, 16, 32):
            return False, "unsupported_gqa_ratio"
        for dk_s, dv_s in depth_kv:
            if (
                not (dk_s.is_cuda and dv_s.is_cuda)
                or dk_s.dtype != q.dtype
                or dv_s.dtype != q.dtype
                or tuple(dk_s.shape) != (B, T, h_kv0, D)
                or tuple(dv_s.shape) != (B, T, h_kv0, D)
            ):
                return False, "bad_depth_kv_shape_or_dtype"
    has_pre = prefix_k is not None or prefix_v is not None
    has_comp = prefix_compressed is not None
    if has_pre or has_comp or routes is not None:
        if routes is None or not routes.is_cuda or routes.dtype != torch.int32:
            return False, "bad_remote_routes"
        if routes.ndim != 4 or tuple(routes.shape[:3]) != (B, H, T // 64) or int(routes.size(3)) != int(top_m) or int(top_m) <= 0:
            return False, f"bad_remote_routes_shape:{tuple(routes.shape)}_topm:{top_m}"
        if has_comp:
            pc, pr, w_kv_b, _amask, _knw, _kneps, _dnope = prefix_compressed
            if not (pc.is_cuda and pr.is_cuda and w_kv_b.is_cuda):
                return False, "non_cuda_compressed_prefix"
            NP = int(pc.size(1))
            if pc.ndim != 3 or pr.ndim != 4 or int(pc.size(0)) != B or int(pr.size(0)) != B or int(pr.size(1)) != NP:
                return False, "bad_compressed_prefix_shape"
            if NP <= 0 or (NP % 64) != 0:
                return False, "unaligned_remote_prefix"
        else:
            if prefix_k is None or prefix_v is None:
                return False, "incomplete_remote_prefix"
            if not (prefix_k.is_cuda and prefix_v.is_cuda) or prefix_k.dtype != q.dtype or prefix_v.dtype != q.dtype:
                return False, "bad_remote_dtype"
            if prefix_k.ndim != 4 or prefix_v.ndim != 4 or prefix_k.shape != prefix_v.shape:
                return False, "bad_remote_prefix_shape"
            NP = int(prefix_k.size(2))
            if int(prefix_k.size(0)) != B or int(prefix_k.size(1)) != H or int(prefix_k.size(3)) != D or NP <= 0 or (NP % 64) != 0:
                return False, "unaligned_remote_prefix"
    return True, "ok"


def _can_use_triton_flash_mola(
    q: torch.Tensor,
    k_seq: torch.Tensor,
    v_seq: torch.Tensor,
    depth_kv: Sequence[tuple[torch.Tensor, torch.Tensor]],
) -> tuple[bool, str]:
    if not (_HAS_TRITON and _FLASH_ATTN_AVAILABLE):
        return False, "flash_or_triton_unavailable"
    if not (q.is_cuda and k_seq.is_cuda and v_seq.is_cuda) or torch.version.hip is not None:
        return False, "non_nvidia_cuda"
    if torch.cuda.get_device_capability(q.device)[0] < 8:
        return False, "cc_below_sm80"
    if q.dtype not in (torch.bfloat16, torch.float16) or k_seq.dtype != q.dtype or v_seq.dtype != q.dtype:
        return False, f"unsupported_dtype:{q.dtype}"
    B, T, H, D = q.shape
    if T <= 0 or k_seq.shape[1] != T or v_seq.shape[1] != T or v_seq.shape[-1] != D:
        return False, "unaligned_seq_len_or_vdim"
    if D not in (16, 32, 64, 128):
        return False, f"unsupported_head_dim:{D}"
    H_kv = int(k_seq.shape[2])
    if H % H_kv != 0 or (H // H_kv) not in (1, 2, 4, 8, 16, 32):
        return False, "unsupported_gqa_ratio"
    if not depth_kv:
        return False, "no_depth_slots"
    for dk_s, dv_s in depth_kv:
        if (
            not (dk_s.is_cuda and dv_s.is_cuda)
            or dk_s.dtype != q.dtype
            or dv_s.dtype != q.dtype
            or tuple(dk_s.shape) != (B, T, H_kv, D)
            or tuple(dv_s.shape) != (B, T, H_kv, D)
        ):
            return False, "depth_kv_shape_or_dtype_mismatch"
    return True, "ok"


def _expand_compressed_remote_prefix(
    prefix_c: torch.Tensor,
    prefix_r: torch.Tensor,
    w_kv_b: torch.Tensor,
    active_mask: torch.Tensor | None,
    k_norm_w: torch.Tensor | None,
    k_norm_eps: float,
    *,
    n_head: int,
    qk_nope_head_dim: int,
    v_head_dim: int,
    top_m: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    from speed.landmark.mla_prefix import expand_mla_prefix

    num_remote_blocks = int(prefix_c.size(1)) // 64
    eff_mask = active_mask if (active_mask is not None and num_remote_blocks > int(top_m)) else None
    pk, pv = expand_mla_prefix(
        prefix_c,
        prefix_r,
        w_kv_b,
        n_head=n_head,
        qk_nope_head_dim=qk_nope_head_dim,
        v_head_dim=v_head_dim,
        active_block_mask=eff_mask,
        k_norm_weight=k_norm_w,
        k_norm_eps=k_norm_eps,
    )
    return pk.contiguous(), pv.contiguous(), eff_mask


class _MoLALandmarkAttentionFunc(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k_seq: torch.Tensor,
        v_seq: torch.Tensor,
        dk0: torch.Tensor | None,
        dv0: torch.Tensor | None,
        dk1: torch.Tensor | None,
        dv1: torch.Tensor | None,
        dk2: torch.Tensor | None,
        dv2: torch.Tensor | None,
        dk3: torch.Tensor | None,
        dv3: torch.Tensor | None,
        depth_k_stack: torch.Tensor | None,
        depth_v_stack: torch.Tensor | None,
        prefix_k_in: torch.Tensor | None,
        prefix_v_in: torch.Tensor | None,
        prefix_c: torch.Tensor | None,
        prefix_r: torch.Tensor | None,
        w_kv_b: torch.Tensor | None,
        active_mask: torch.Tensor | None,
        k_norm_w: torch.Tensor | None,
        routes: torch.Tensor | None,
        strict_causal: bool,
        top_m: int,
        scale: float,
        num_direct_slots: int,
        recompute_prefix: bool,
        k_norm_eps: float,
        qk_nope_head_dim: int,
        do_handoff: list[Any] | None = None,
        return_depth_passthrough: bool = False,
    ):
        q = q.contiguous()
        k_seq_orig = k_seq
        v_seq_orig = v_seq
        k_seq = k_seq.contiguous()
        v_seq = v_seq.contiguous()

        direct_slots = int(num_direct_slots)
        has_direct = direct_slots > 0
        has_stack = (not has_direct) and depth_k_stack is not None and depth_v_stack is not None and int(depth_k_stack.shape[2]) > 0
        has_depth = has_direct or has_stack

        d_ks_orig = [dk0, dk1, dk2, dk3]
        d_vs_orig = [dv0, dv1, dv2, dv3]
        own_is_seq = bool(
            has_direct
            and d_ks_orig[direct_slots - 1] is k_seq_orig
            and d_vs_orig[direct_slots - 1] is v_seq_orig
        )
        d_ks = [dk0, dk1, dk2, dk3]
        d_vs = [dv0, dv1, dv2, dv3]
        if has_direct:
            for idx in range(direct_slots):
                assert d_ks[idx] is not None and d_vs[idx] is not None
                d_ks[idx] = d_ks[idx].contiguous()
                d_vs[idx] = d_vs[idx].contiguous()
        elif has_stack:
            assert depth_k_stack is not None and depth_v_stack is not None
            depth_k_stack = depth_k_stack.contiguous()
            depth_v_stack = depth_v_stack.contiguous()

        has_comp_remote = prefix_c is not None and prefix_r is not None and w_kv_b is not None and routes is not None
        has_pre_remote = prefix_k_in is not None and prefix_v_in is not None and routes is not None
        has_remote = has_comp_remote or has_pre_remote

        B, T, H, D = q.shape
        BLK = 64
        prefix_k: torch.Tensor | None = None
        prefix_v: torch.Tensor | None = None
        eff_mask: torch.Tensor | None = None
        if has_remote:
            assert routes is not None
            routes = routes.contiguous()
            if has_comp_remote:
                assert prefix_c is not None and prefix_r is not None and w_kv_b is not None
                with torch.no_grad():
                    prefix_k, prefix_v, eff_mask = _expand_compressed_remote_prefix(
                        prefix_c,
                        prefix_r,
                        w_kv_b,
                        active_mask,
                        k_norm_w,
                        float(k_norm_eps),
                        n_head=H,
                        qk_nope_head_dim=int(qk_nope_head_dim),
                        v_head_dim=D,
                        top_m=int(top_m),
                    )
            else:
                assert prefix_k_in is not None and prefix_v_in is not None
                prefix_k = prefix_k_in.contiguous()
                prefix_v = prefix_v_in.contiguous()
                eff_mask = active_mask

        # Prefer SM120a TMA FP8 MoLA Landmark Attention forward when enabled (fail-closed if REQUIRE=1)
        from .sm120_fp8_attn import (
            can_use_mola_sm120_fp8_fwd,
            parse_mla_sm120_fp8_attn_env,
            record_mla_sm120_fp8_attn_fallback,
            run_mola_landmark_fwd_sm120_fp8,
        )

        sm120_cfg = parse_mla_sm120_fp8_attn_env()
        used_sm120_fwd = False
        if sm120_cfg.fwd_enabled:
            ok_fp8, reason_fp8 = can_use_mola_sm120_fp8_fwd(
                q,
                k_seq,
                v_seq,
                has_remote=has_remote,
                prefix_k=prefix_k,
                prefix_v=prefix_v,
                routes=routes,
                cfg=sm120_cfg,
            )
            if ok_fp8:
                try:
                    seq_out, seq_lse_log2 = run_mola_landmark_fwd_sm120_fp8(
                        q,
                        k_seq,
                        v_seq,
                        prefix_k,
                        prefix_v,
                        routes,
                        active_mask=eff_mask,
                        scale=float(scale),
                        has_remote=has_remote,
                        strict_causal=bool(strict_causal),
                        cfg=sm120_cfg,
                    )
                    _MOLA_STATS["sm120_fp8_landmark_hits"] += 1
                    used_sm120_fwd = True
                except Exception as exc:
                    record_mla_sm120_fp8_attn_fallback(
                        f"mola_fwd_runtime_error:{type(exc).__name__}:{exc}",
                        require=sm120_cfg.require,
                    )
            else:
                record_mla_sm120_fp8_attn_fallback(f"mola:{reason_fp8}", require=sm120_cfg.require)

        if not used_sm120_fwd:
            k_bhtd = torch.empty((B, H, T, D), device=q.device, dtype=q.dtype)
            _mola_pack_k_bhtd_kernel[(triton.cdiv(T, 32), B * H)](
                k_seq, k_bhtd, T, H=H, D=D, BLOCK_T=32, num_warps=4
            )
            seq_out = torch.empty_like(q)
            seq_lse_log2 = torch.empty((B, H, T), device=q.device, dtype=torch.float32)
            np_len = int(prefix_k.size(2)) if (has_remote and prefix_k is not None) else 0
            cc_major = torch.cuda.get_device_capability(q.device)[0]
            fwd_kw: dict[str, Any] = {
                "num_warps": 4,
                "num_stages": 2 if cc_major >= 8 else 1,
            }
            if cc_major >= 8 and D <= 64:
                fwd_kw["maxnreg"] = 168
            _mola_landmark_seq_fwd_kernel[(T // BLK, B * H)](
                q,
                k_bhtd,
                v_seq,
                prefix_k if has_remote else q,
                prefix_v if has_remote else q,
                routes if has_remote else q,
                seq_out,
                seq_lse_log2,
                T,
                np_len,
                H=H,
                D=D,
                BLK=BLK,
                SCALE=float(scale),
                STRICT_CAUSAL=bool(strict_causal),
                HAS_REMOTE=bool(has_remote),
                TOPM=int(top_m) if has_remote else 1,
                **fwd_kw,
            )
            del k_bhtd
            _MOLA_STATS["triton_landmark_hits"] += 1

        if has_direct:
            k0 = d_ks[0]
            assert k0 is not None
            from .sm120_fp8_attn import (
                can_use_mola_cuda_glue_device,
                load_mla_sm120_ext,
                parse_mola_cuda_glue_env,
            )

            glue_mode, req_cuda_glue = parse_mola_cuda_glue_env()
            ok_dev, dev_reason = can_use_mola_cuda_glue_device(q.device)
            can_cuda_dm = bool(
                ok_dev
                and q.dtype == torch.bfloat16
                and D == 64
                and int(k0.shape[2]) == H
                and seq_out.is_contiguous()
                and seq_lse_log2.is_contiguous()
            )
            used_cuda_dm = False
            if can_cuda_dm:
                try:
                    ext = load_mla_sm120_ext()
                    out, joint_lse_log2 = ext.mola_depth_merge_direct_fwd(
                        q,
                        seq_out,
                        seq_lse_log2,
                        [d_ks[i] for i in range(direct_slots)],
                        [d_vs[i] for i in range(direct_slots)],
                        float(scale),
                        True,
                    )
                    _MOLA_STATS["depth_merge_cuda_hits"] += 1
                    _MOLA_STATS["depth_merge_direct_hits"] += 1
                    used_cuda_dm = True
                except Exception as exc:
                    _record_cuda_glue_fallback(
                        f"depth_merge_fwd_error:{type(exc).__name__}:{exc}",
                        require_cuda_glue=req_cuda_glue,
                    )
            elif glue_mode != "0" and req_cuda_glue and q.dtype == torch.bfloat16 and D == 64 and int(k0.shape[2]) == H:
                _record_cuda_glue_fallback(f"depth_merge_fwd:{dev_reason}", require_cuda_glue=True)

            if not used_cuda_dm:
                out = torch.empty_like(q)
                joint_lse_log2 = torch.empty_like(seq_lse_log2)
                grid, sizes, strides, meta = _depth_merge_direct_launch_cfg(q, k0, seq_lse_log2, scale)
                _mola_depth_merge_direct_fwd_kernel[grid](
                    q,
                    seq_out,
                    seq_lse_log2,
                    d_ks[0], d_vs[0],
                    d_ks[1] if direct_slots >= 2 else k0, d_vs[1] if direct_slots >= 2 else k0,
                    d_ks[2] if direct_slots >= 3 else k0, d_vs[2] if direct_slots >= 3 else k0,
                    d_ks[3] if direct_slots >= 4 else k0, d_vs[3] if direct_slots >= 4 else k0,
                    out,
                    joint_lse_log2,
                    *sizes,
                    *strides[:3],
                    seq_out.stride(0),
                    seq_out.stride(1),
                    seq_out.stride(2),
                    *strides[3:],
                    NUM_SLOTS=direct_slots,
                    LSE_IS_LOG2=True,
                    **meta,
                )
                _MOLA_STATS["depth_merge_triton_hits"] += 1
                _MOLA_STATS["depth_merge_direct_hits"] += 1
        elif has_stack:
            assert depth_k_stack is not None and depth_v_stack is not None
            out = torch.empty_like(q)
            joint_lse_log2 = torch.empty_like(seq_lse_log2)
            grid, sizes, strides, meta = _depth_merge_launch_cfg(q, depth_k_stack, seq_lse_log2, scale)
            _mola_depth_merge_fwd_kernel[grid](
                q,
                seq_out,
                seq_lse_log2,
                depth_k_stack,
                depth_v_stack,
                out,
                joint_lse_log2,
                *sizes,
                *strides[:3],
                seq_out.stride(0),
                seq_out.stride(1),
                seq_out.stride(2),
                *strides[3:],
                LSE_IS_LOG2=True,
                **meta,
            )
            _MOLA_STATS["depth_merge_triton_hits"] += 1
        else:
            out = seq_out
            joint_lse_log2 = seq_lse_log2

        do_recompute_prefix = bool(has_comp_remote and recompute_prefix)
        if has_remote:
            if do_recompute_prefix:
                _MOLA_STATS["prefix_recompute_hits"] += 1
                del prefix_k, prefix_v
                prefix_k = None
                prefix_v = None
            else:
                _MOLA_STATS["prefix_cached_hits"] += 1

        ctx.save_for_backward(
            q,
            k_seq,
            v_seq,
            d_ks[0] if has_direct else None,
            d_vs[0] if has_direct else None,
            d_ks[1] if (has_direct and direct_slots >= 2) else None,
            d_vs[1] if (has_direct and direct_slots >= 2) else None,
            d_ks[2] if (has_direct and direct_slots >= 3) else None,
            d_vs[2] if (has_direct and direct_slots >= 3) else None,
            d_ks[3] if (has_direct and direct_slots >= 4) else None,
            d_vs[3] if (has_direct and direct_slots >= 4) else None,
            depth_k_stack if has_stack else None,
            depth_v_stack if has_stack else None,
            prefix_k if (has_remote and not do_recompute_prefix) else None,
            prefix_v if (has_remote and not do_recompute_prefix) else None,
            prefix_c.detach() if do_recompute_prefix and prefix_c is not None else None,
            prefix_r.detach() if do_recompute_prefix and prefix_r is not None else None,
            w_kv_b.detach() if do_recompute_prefix and w_kv_b is not None else None,
            eff_mask if has_remote else None,
            k_norm_w.detach() if (do_recompute_prefix and k_norm_w is not None) else None,
            routes if has_remote else None,
            out,
            joint_lse_log2,
        )
        emit_pt = bool(return_depth_passthrough and has_direct)
        ctx.meta = (
            bool(strict_causal),
            int(direct_slots),
            bool(has_stack),
            bool(has_remote),
            bool(do_recompute_prefix),
            int(top_m),
            float(scale),
            float(k_norm_eps),
            int(qk_nope_head_dim),
            bool(own_is_seq),
            bool(emit_pt),
        )
        ctx.do_handoff = do_handoff
        if emit_pt:
            pt_views: list[torch.Tensor] = [out]
            for idx in range(direct_slots):
                sk = d_ks[idx]
                sv = d_vs[idx]
                assert sk is not None and sv is not None
                pt_views.append(sk.view_as(sk))
                pt_views.append(sv.view_as(sv))
            return tuple(pt_views)
        return out

    @staticmethod
    def backward(ctx, *grad_outputs: torch.Tensor | None):
        (
            q,
            k_seq,
            v_seq,
            dk0, dv0,
            dk1, dv1,
            dk2, dv2,
            dk3, dv3,
            depth_k_stack,
            depth_v_stack,
            prefix_k,
            prefix_v,
            prefix_c,
            prefix_r,
            w_kv_b,
            eff_mask,
            k_norm_w,
            routes,
            out,
            joint_lse_log2,
        ) = ctx.saved_tensors
        (
            strict_causal,
            direct_slots,
            has_stack,
            has_remote,
            do_recompute_prefix,
            top_m,
            scale,
            k_norm_eps,
            qk_nope_head_dim,
            own_is_seq,
            emit_pt,
        ) = ctx.meta
        grad_out_in = grad_outputs[0]
        assert grad_out_in is not None
        grad_out = grad_out_in.contiguous()
        pt_k_grads: list[torch.Tensor | None] = [None, None, None, None]
        pt_v_grads: list[torch.Tensor | None] = [None, None, None, None]
        if emit_pt and direct_slots > 0:
            for idx in range(direct_slots):
                gk = grad_outputs[1 + 2 * idx] if (1 + 2 * idx) < len(grad_outputs) else None
                gv = grad_outputs[2 + 2 * idx] if (2 + 2 * idx) < len(grad_outputs) else None
                pt_k_grads[idx] = gk.contiguous() if gk is not None else None
                pt_v_grads[idx] = gv.contiguous() if gv is not None else None

        B, T, H, D = q.shape
        BLK = 64

        do_fp8_in: torch.Tensor | None = None
        scale_do_in: torch.Tensor | None = None
        delta_bf16_in: torch.Tensor | None = None
        delta_fp8_in: torch.Tensor | None = None
        handoff = getattr(ctx, "do_handoff", None)
        if handoff is not None and len(handoff) >= 2 and handoff[1] is not None:
            payload = handoff[1]
            handoff[1] = None
            if payload[0] == grad_out.data_ptr():
                _, do_fp8_in, scale_do_in, delta_bf16_in, delta_fp8_in = payload
                _MOLA_STATS["bwd_do_handoff_hits"] += 1

        if has_remote and do_recompute_prefix:
            assert prefix_c is not None and prefix_r is not None and w_kv_b is not None
            with torch.no_grad():
                prefix_k, prefix_v, eff_mask = _expand_compressed_remote_prefix(
                    prefix_c,
                    prefix_r,
                    w_kv_b,
                    eff_mask,
                    k_norm_w,
                    float(k_norm_eps),
                    n_head=H,
                    qk_nope_head_dim=int(qk_nope_head_dim),
                    v_head_dim=D,
                    top_m=int(top_m),
                )

        from .sm120_fp8_attn import (
            can_use_mola_sm120_fp8_bwd,
            parse_mla_sm120_fp8_attn_env,
            record_mla_sm120_fp8_attn_fallback,
            run_mola_landmark_bwd_sm120_fp8,
        )

        sm120_cfg = parse_mla_sm120_fp8_attn_env()
        used_sm120_bwd = False
        delta_for_depth: torch.Tensor | None = delta_bf16_in
        if sm120_cfg.bwd_enabled:
            ok_fp8, reason_fp8 = can_use_mola_sm120_fp8_bwd(
                q,
                k_seq,
                v_seq,
                grad_out,
                out,
                joint_lse_log2,
                has_remote=has_remote,
                prefix_k=prefix_k,
                prefix_v=prefix_v,
                routes=routes,
                cfg=sm120_cfg,
            )
            if ok_fp8:
                try:
                    dq_seq, dk_seq, dv_seq, delta_from_pack = run_mola_landmark_bwd_sm120_fp8(
                        q,
                        k_seq,
                        v_seq,
                        grad_out,
                        out,
                        joint_lse_log2,
                        prefix_k,
                        prefix_v,
                        routes,
                        active_mask=eff_mask,
                        do_fp8_in=do_fp8_in,
                        scale_do_in=scale_do_in,
                        delta_bf16_in=delta_bf16_in,
                        delta_fp8_in=delta_fp8_in,
                        return_delta=True,
                        scale=float(scale),
                        has_remote=has_remote,
                        strict_causal=bool(strict_causal),
                        cfg=sm120_cfg,
                    )
                    delta_for_depth = delta_from_pack
                    used_sm120_bwd = True
                except Exception as exc:
                    record_mla_sm120_fp8_attn_fallback(
                        f"mola_bwd_runtime_error:{type(exc).__name__}:{exc}",
                        require=sm120_cfg.require,
                    )
            else:
                record_mla_sm120_fp8_attn_fallback(f"mola_bwd:{reason_fp8}", require=sm120_cfg.require)

        if not used_sm120_bwd:
            from .config import _resolve_dkdv_default_cfg, _resolve_dkdv_hoist_dp

            if delta_bf16_in is not None and tuple(delta_bf16_in.shape) in ((B, H, T), (B * H, T)):
                delta = delta_bf16_in.reshape(B, H, T)
            else:
                delta = torch.empty((B, H, T), device=q.device, dtype=torch.float32)
                _mola_delta_bshd_kernel[(triton.cdiv(T, 32), B * H)](
                    out, grad_out, delta, T, H=H, D=D, BLOCK_T=32, num_warps=4
                )
            delta_for_depth = delta
            k_bhtd = torch.empty((B, H, T, D), device=q.device, dtype=q.dtype)
            _mola_pack_k_bhtd_kernel[(triton.cdiv(T, 32), B * H)](
                k_seq, k_bhtd, T, H=H, D=D, BLOCK_T=32, num_warps=4
            )
            dq_seq = torch.empty_like(q)
            dk_seq = torch.empty_like(k_seq)
            dv_seq = torch.empty_like(v_seq)
            np_len = int(prefix_k.size(2)) if (has_remote and prefix_k is not None) else 0
            cc_major = torch.cuda.get_device_capability(q.device)[0]

            _mola_landmark_seq_dq_kernel[(T // BLK, B * H)](
                q,
                k_bhtd,
                v_seq,
                prefix_k if has_remote else q,
                prefix_v if has_remote else q,
                routes if has_remote else q,
                grad_out,
                joint_lse_log2,
                delta,
                dq_seq,
                T,
                np_len,
                H=H,
                D=D,
                BLK=BLK,
                SCALE=float(scale),
                STRICT_CAUSAL=bool(strict_causal),
                HAS_REMOTE=bool(has_remote),
                TOPM=int(top_m) if has_remote else 1,
                num_warps=4,
                num_stages=3 if (cc_major >= 8 and D <= 64) else (2 if cc_major >= 8 else 1),
            )

            if D <= 64:
                qt, dkdv_warps, dkdv_stages = _resolve_dkdv_default_cfg(q.device)
                hoist_dp = _resolve_dkdv_hoist_dp(q.device, qt)
            else:
                qt, dkdv_warps, dkdv_stages, hoist_dp = 32, 4, (2 if cc_major >= 8 else 1), False
            _mola_landmark_seq_dkdv_kernel[(T // BLK, B * H)](
                q,
                k_bhtd,
                v_seq,
                grad_out,
                joint_lse_log2,
                delta,
                dk_seq,
                dv_seq,
                T,
                H=H,
                D=D,
                BLK=BLK,
                QT=qt,
                SCALE=float(scale),
                STRICT_CAUSAL=bool(strict_causal),
                HOIST_DP=hoist_dp,
                num_warps=dkdv_warps,
                num_stages=dkdv_stages,
            )
            del k_bhtd

        # Release expanded remote prefix immediately before depth merge backward!
        prefix_k = None
        prefix_v = None

        g_dks: list[torch.Tensor | None] = [None, None, None, None]
        g_dvs: list[torch.Tensor | None] = [None, None, None, None]
        g_stack_k: torch.Tensor | None = None
        g_stack_v: torch.Tensor | None = None

        if direct_slots > 0:
            assert dk0 is not None and dv0 is not None
            slot_ks = [dk0, dk1, dk2, dk3]
            slot_vs = [dv0, dv1, dv2, dv3]
            from .sm120_fp8_attn import (
                can_use_mola_cuda_glue_device,
                load_mla_sm120_ext,
                parse_mola_cuda_glue_env,
            )

            glue_mode, req_cuda_glue = parse_mola_cuda_glue_env()
            ok_dev, dev_reason = can_use_mola_cuda_glue_device(q.device)
            can_cuda_dm = bool(
                ok_dev
                and q.dtype == torch.bfloat16
                and D == 64
                and int(dk0.shape[2]) == H
                and dq_seq.is_contiguous()
                and joint_lse_log2.is_contiguous()
            )
            used_cuda_dm = False
            if can_cuda_dm:
                try:
                    ext = load_mla_sm120_ext()
                    fold_own = bool(
                        own_is_seq
                        and ctx.needs_input_grad[1]
                        and ctx.needs_input_grad[2]
                        and dk_seq.is_contiguous()
                        and dv_seq.is_contiguous()
                    )
                    need_dk_list = [
                        (False if (fold_own and i == direct_slots - 1) else bool(ctx.needs_input_grad[3 + 2 * i]))
                        for i in range(direct_slots)
                    ]
                    need_dv_list = [
                        (False if (fold_own and i == direct_slots - 1) else bool(ctx.needs_input_grad[4 + 2 * i]))
                        for i in range(direct_slots)
                    ]
                    dk_acc_list = [pt_k_grads[i] for i in range(direct_slots)]
                    dv_acc_list = [pt_v_grads[i] for i in range(direct_slots)]
                    delta_arg = (
                        delta_for_depth.contiguous()
                        if (delta_for_depth is not None and delta_for_depth.dtype == torch.float32)
                        else None
                    )
                    dq_ret, ret_dks, ret_dvs = ext.mola_depth_merge_direct_bwd(
                        q,
                        [slot_ks[i] for i in range(direct_slots)],
                        [slot_vs[i] for i in range(direct_slots)],
                        None if delta_arg is not None else out,
                        grad_out,
                        joint_lse_log2,
                        delta_arg,
                        dq_seq,
                        dk_acc_list,
                        dv_acc_list,
                        need_dk_list,
                        need_dv_list,
                        dk_seq if fold_own else None,
                        dv_seq if fold_own else None,
                        True,
                        float(scale),
                        True,
                    )
                    for idx in range(direct_slots):
                        g_dks[idx] = ret_dks[idx]
                        g_dvs[idx] = ret_dvs[idx]
                    _MOLA_STATS["depth_merge_bwd_cuda_hits"] += 1
                    if any(x is not None for x in dk_acc_list) or any(x is not None for x in dv_acc_list):
                        _MOLA_STATS["depth_merge_passthrough_hits"] += 1
                    if fold_own:
                        _MOLA_STATS["depth_merge_own_seq_merge_hits"] += 1
                    used_cuda_dm = True
                except Exception as exc:
                    _record_cuda_glue_fallback(
                        f"depth_merge_bwd_error:{type(exc).__name__}:{exc}",
                        require_cuda_glue=req_cuda_glue,
                    )
            elif glue_mode != "0" and req_cuda_glue and q.dtype == torch.bfloat16 and D == 64 and int(dk0.shape[2]) == H:
                _record_cuda_glue_fallback(f"depth_merge_bwd:{dev_reason}", require_cuda_glue=True)

            if not used_cuda_dm:
                dq_total = torch.empty_like(q)
                out_ks: list[torch.Tensor] = []
                out_vs: list[torch.Tensor] = []
                for idx in range(direct_slots):
                    sk = slot_ks[idx]
                    sv = slot_vs[idx]
                    assert sk is not None and sv is not None
                    out_ks.append(torch.empty_like(sk))
                    out_vs.append(torch.empty_like(sv))
                grid, sizes, strides, meta = _depth_merge_direct_launch_cfg(q, dk0, joint_lse_log2, scale)
                _mola_depth_merge_direct_bwd_kernel[grid](
                    q,
                    dk0, dv0,
                    dk1 if direct_slots >= 2 else dk0, dv1 if direct_slots >= 2 else dv0,
                    dk2 if direct_slots >= 3 else dk0, dv2 if direct_slots >= 3 else dv0,
                    dk3 if direct_slots >= 4 else dk0, dv3 if direct_slots >= 4 else dv0,
                    out,
                    grad_out,
                    joint_lse_log2,
                    dq_seq,
                    dq_total,
                    out_ks[0], out_vs[0],
                    out_ks[1] if direct_slots >= 2 else out_ks[0], out_vs[1] if direct_slots >= 2 else out_vs[0],
                    out_ks[2] if direct_slots >= 3 else out_ks[0], out_vs[2] if direct_slots >= 3 else out_vs[0],
                    out_ks[3] if direct_slots >= 4 else out_ks[0], out_vs[3] if direct_slots >= 4 else out_vs[0],
                    *sizes,
                    *strides,
                    dq_seq.stride(0),
                    dq_seq.stride(1),
                    dq_seq.stride(2),
                    NUM_SLOTS=direct_slots,
                    LSE_IS_LOG2=True,
                    **meta,
                )
                for idx in range(direct_slots):
                    if ctx.needs_input_grad[3 + 2 * idx]:
                        gk_i = out_ks[idx]
                        if pt_k_grads[idx] is not None:
                            gk_i = gk_i + pt_k_grads[idx]
                        g_dks[idx] = gk_i
                    if ctx.needs_input_grad[4 + 2 * idx]:
                        gv_i = out_vs[idx]
                        if pt_v_grads[idx] is not None:
                            gv_i = gv_i + pt_v_grads[idx]
                        g_dvs[idx] = gv_i
                dq_ret = dq_total
        elif has_stack:
            assert depth_k_stack is not None and depth_v_stack is not None
            dq_total = torch.empty_like(q)
            g_stack_k = torch.empty_like(depth_k_stack)
            g_stack_v = torch.empty_like(depth_v_stack)
            grid, sizes, strides, meta = _depth_merge_launch_cfg(q, depth_k_stack, joint_lse_log2, scale)
            _mola_depth_merge_bwd_kernel[grid](
                q,
                depth_k_stack,
                depth_v_stack,
                out,
                grad_out,
                joint_lse_log2,
                dq_seq,
                dq_total,
                g_stack_k,
                g_stack_v,
                *sizes,
                *strides,
                dq_seq.stride(0),
                dq_seq.stride(1),
                dq_seq.stride(2),
                LSE_IS_LOG2=True,
                **meta,
            )
            dq_ret = dq_total
        else:
            dq_ret = dq_seq

        return (
            dq_ret,
            dk_seq,
            dv_seq,
            g_dks[0], g_dvs[0],
            g_dks[1], g_dvs[1],
            g_dks[2], g_dvs[2],
            g_dks[3], g_dvs[3],
            g_stack_k,
            g_stack_v,
            None, None, None, None, None, None, None, None,
            None, None, None, None, None, None, None, None, None,
        )


class _MoLAFlashAttentionFunc(torch.autograd.Function):
    """Non-Landmark CUDA FlashAttention + fused Triton depth merge (inclusive causal)."""

    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k_seq: torch.Tensor,
        v_seq: torch.Tensor,
        depth_k: torch.Tensor,
        depth_v: torch.Tensor,
        scale: float,
    ) -> torch.Tensor:
        q = q.contiguous()
        depth_k = depth_k.contiguous()
        depth_v = depth_v.contiguous()
        flash = torch.ops.aten._scaled_dot_product_flash_attention(
            q.transpose(1, 2),
            k_seq.transpose(1, 2),
            v_seq.transpose(1, 2),
            0.0,
            True,
            False,
            scale=float(scale),
        )
        seq_out, seq_lse = flash[:2]
        out = torch.empty_like(q)
        joint_lse = torch.empty_like(seq_lse)
        grid, sizes, strides, meta = _depth_merge_launch_cfg(q, depth_k, seq_lse, scale)
        _mola_depth_merge_fwd_kernel[grid](
            q,
            seq_out,
            seq_lse,
            depth_k,
            depth_v,
            out,
            joint_lse,
            *sizes,
            *strides[:3],
            seq_out.stride(0),
            seq_out.stride(2),
            seq_out.stride(1),
            *strides[3:],
            **meta,
        )
        _MOLA_STATS["triton_flash_hits"] += 1
        _MOLA_STATS["depth_merge_triton_hits"] += 1
        cum_q, cum_k, max_q, max_k, seed, offset = flash[2:8]
        ctx.save_for_backward(q, k_seq, v_seq, depth_k, depth_v, out, joint_lse, cum_q, cum_k, seed, offset)
        ctx.max_qk = (max_q, max_k)
        ctx.scale = float(scale)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        q, k_seq, v_seq, depth_k, depth_v, out, joint_lse, cum_q, cum_k, seed, offset = ctx.saved_tensors
        grad_out = grad_out.contiguous()
        scale = float(ctx.scale)
        dq_seq, dk_seq, dv_seq = torch.ops.aten._scaled_dot_product_flash_attention_backward(
            grad_out.transpose(1, 2),
            q.transpose(1, 2),
            k_seq.transpose(1, 2),
            v_seq.transpose(1, 2),
            out.transpose(1, 2),
            joint_lse,
            cum_q,
            cum_k,
            *ctx.max_qk,
            0.0,
            True,
            seed,
            offset,
            scale=scale,
        )
        dq_total = torch.empty_like(q)
        d_depth_k = torch.empty_like(depth_k)
        d_depth_v = torch.empty_like(depth_v)
        grid, sizes, strides, meta = _depth_merge_launch_cfg(q, depth_k, joint_lse, scale)
        _mola_depth_merge_bwd_kernel[grid](
            q,
            depth_k,
            depth_v,
            out,
            grad_out,
            joint_lse,
            dq_seq,
            dq_total,
            d_depth_k,
            d_depth_v,
            *sizes,
            *strides,
            dq_seq.stride(0),
            dq_seq.stride(2),
            dq_seq.stride(1),
            **meta,
        )
        return dq_total, dk_seq.transpose(1, 2), dv_seq.transpose(1, 2), d_depth_k, d_depth_v, None


def _run_flash_mola(
    q: torch.Tensor,
    k_seq: torch.Tensor,
    v_seq: torch.Tensor,
    depth_k: torch.Tensor,
    depth_v: torch.Tensor,
    *,
    strict: bool,
    scale: float,
) -> torch.Tensor:
    if not strict:
        return _MoLAFlashAttentionFunc.apply(q, k_seq, v_seq, depth_k, depth_v, float(scale))
    b, t, hq, d = q.shape
    hkv = int(k_seq.shape[2])
    q0 = q[:, :1].reshape(b, 1, hkv, hq // hkv, d).float()
    scores = torch.einsum("btkgd,btlkd->btkgl", q0, depth_k[:, :1].float()) * float(scale)
    first = torch.einsum("btkgl,btlkd->btkgd", scores.softmax(dim=-1), depth_v[:, :1].float())
    first = first.reshape(b, 1, hq, d).to(q.dtype)
    if t == 1:
        return first + (k_seq[:, :0].sum() + v_seq[:, :0].sum())
    rest = _MoLAFlashAttentionFunc.apply(
        q[:, 1:], k_seq[:, :-1], v_seq[:, :-1], depth_k[:, 1:], depth_v[:, 1:], float(scale)
    )
    return torch.cat((first, rest), dim=1)


def mola_attention(
    q: torch.Tensor,
    k_seq: torch.Tensor,
    v_seq: torch.Tensor,
    depth_kv: Sequence[tuple[torch.Tensor, torch.Tensor]] = (),
    *,
    strict: bool = False,
    landmark_enabled: bool = False,
    landmark_block_size: int = 64,
    prefix_k: torch.Tensor | None = None,
    prefix_v: torch.Tensor | None = None,
    prefix_compressed: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, float, int] | None = None,
    recompute_prefix: bool = False,
    routes: torch.Tensor | None = None,
    top_m: int = 0,
    scale: float | None = None,
    query_start: int | None = None,
    do_handoff: list[Any] | None = None,
    return_depth_passthrough: bool = False,
) -> Any:
    """Unified fail-closed dispatcher for U-MoLT MoLA & Decoder cross-attention."""
    backend, require_triton = _resolve_mola_backend()
    D = int(q.shape[-1])
    sc = (float(D) ** -0.5) if scale is None else float(scale)

    def _wrap_pt(out_t: torch.Tensor) -> Any:
        if return_depth_passthrough:
            return out_t, [(slot[0], slot[1]) for slot in depth_kv]
        return out_t

    if backend != "eager":
        if landmark_enabled and query_start is None:
            ok, reason = _can_use_triton_landmark_mola(
                q,
                k_seq,
                v_seq,
                depth_kv,
                landmark_block_size=int(landmark_block_size),
                prefix_k=prefix_k,
                prefix_v=prefix_v,
                prefix_compressed=prefix_compressed,
                routes=routes,
                top_m=int(top_m),
            )
            if ok:
                n_slots = len(depth_kv)
                if 1 <= n_slots <= 4:
                    dks = [depth_kv[i][0] if i < n_slots else None for i in range(4)]
                    dvs = [depth_kv[i][1] if i < n_slots else None for i in range(4)]
                    depth_k_stack = None
                    depth_v_stack = None
                    num_direct = n_slots
                elif n_slots > 4:
                    dks = [None, None, None, None]
                    dvs = [None, None, None, None]
                    depth_k_stack = torch.stack([slot[0] for slot in depth_kv], dim=2)
                    depth_v_stack = torch.stack([slot[1] for slot in depth_kv], dim=2)
                    num_direct = 0
                else:
                    dks = [None, None, None, None]
                    dvs = [None, None, None, None]
                    depth_k_stack = None
                    depth_v_stack = None
                    num_direct = 0
                if prefix_compressed is not None:
                    pc, pr, w_kv_b, amask, knw, kneps, dnope = prefix_compressed
                else:
                    pc = pr = w_kv_b = amask = knw = None
                    kneps = 1e-6
                    dnope = 48
                want_pt = bool(return_depth_passthrough and num_direct > 0)
                res = _MoLALandmarkAttentionFunc.apply(
                    q,
                    k_seq,
                    v_seq,
                    dks[0], dvs[0],
                    dks[1], dvs[1],
                    dks[2], dvs[2],
                    dks[3], dvs[3],
                    depth_k_stack,
                    depth_v_stack,
                    prefix_k,
                    prefix_v,
                    pc,
                    pr,
                    w_kv_b,
                    amask,
                    knw,
                    routes,
                    bool(strict),
                    int(top_m),
                    float(sc),
                    int(num_direct),
                    bool(recompute_prefix),
                    float(kneps),
                    int(dnope),
                    do_handoff,
                    want_pt,
                )
                if want_pt:
                    out_t = res[0]
                    pt_slots = [(res[1 + 2 * i], res[2 + 2 * i]) for i in range(num_direct)]
                    return out_t, pt_slots
                return _wrap_pt(res)
            _record_mola_fallback(f"landmark_triton:{reason}", require_triton=require_triton)
        elif not landmark_enabled and query_start is None and prefix_k is None and prefix_compressed is None:
            if depth_kv:
                ok, reason = _can_use_triton_flash_mola(q, k_seq, v_seq, depth_kv)
                if ok:
                    depth_k = torch.stack([slot[0] for slot in depth_kv], dim=2)
                    depth_v = torch.stack([slot[1] for slot in depth_kv], dim=2)
                    return _wrap_pt(_run_flash_mola(q, k_seq, v_seq, depth_k, depth_v, strict=bool(strict), scale=sc))
                _record_mola_fallback(f"flash_mola:{reason}", require_triton=require_triton)
            elif not strict:
                # Decoder cross-attention without Landmark: PyTorch Flash/SDPA directly.
                return _wrap_pt(
                    F.scaled_dot_product_attention(
                        q.transpose(1, 2),
                        k_seq.transpose(1, 2),
                        v_seq.transpose(1, 2),
                        is_causal=True,
                        scale=sc,
                    ).transpose(1, 2)
                )
        elif require_triton:
            _record_mola_fallback("unsupported_query_start_or_prefix_for_triton", require_triton=True)

    # Eager fallback (or explicit MOLA_BACKEND=eager / CPU / cached decode).
    if prefix_compressed is not None and prefix_k is None:
        pc, pr, w_kv_b, amask, knw, kneps, dnope = prefix_compressed
        with torch.no_grad():
            prefix_k, prefix_v, _ = _expand_compressed_remote_prefix(
                pc,
                pr,
                w_kv_b,
                None,
                knw,
                float(kneps),
                n_head=int(q.shape[2]),
                qk_nope_head_dim=int(dnope),
                v_head_dim=D,
                top_m=0,
            )
    if prefix_k is not None and prefix_v is not None:
        # Prefix tensors from expand_mla_prefix are [B, H, NP, D]; convert to [B, NP, H, D].
        pk_bshd = prefix_k.transpose(1, 2)
        pv_bshd = prefix_v.transpose(1, 2)
        k_full = torch.cat((pk_bshd, k_seq), dim=1)
        v_full = torch.cat((pv_bshd, v_seq), dim=1)
        eff_q_start = int(pk_bshd.shape[1]) if query_start is None else int(query_start)
        return _wrap_pt(
            mola_joint_attention_eager(
                q,
                k_full,
                v_full,
                depth_kv=depth_kv,
                strict=bool(strict),
                landmark_enabled=bool(landmark_enabled),
                landmark_block_size=int(landmark_block_size),
                scale=sc,
                query_start=eff_q_start,
            )
        )
    return _wrap_pt(
        mola_joint_attention_eager(
            q,
            k_seq,
            v_seq,
            depth_kv=depth_kv,
            strict=bool(strict),
            landmark_enabled=bool(landmark_enabled),
            landmark_block_size=int(landmark_block_size),
            scale=sc,
            query_start=query_start,
        )
    )
