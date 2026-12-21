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
    "triton_landmark_hits": 0,
    "triton_flash_hits": 0,
    "eager_hits": 0,
    "depth_merge_triton_hits": 0,
    "depth_merge_eager_hits": 0,
    "fallback_hits": 0,
    "last_fallback_reason": None,
}


def get_mola_stats(reset: bool = False) -> dict[str, Any]:
    """Return runtime hit/fallback telemetry for MoLA kernels."""
    out = dict(_MOLA_STATS)
    if reset:
        for k in list(_MOLA_STATS):
            _MOLA_STATS[k] = None if k == "last_fallback_reason" else 0
    return out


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
    ):
        """NaN-safe fused online-softmax depth merge supporting seq_lse == -inf (strict t=0)."""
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
            score = tl.sum(qv * k_slot, axis=1) * scale
            m_new = tl.maximum(m, score)
            keep = tl.where(m > -float("inf"), tl.exp(m - m_new), 0.0)
            add = tl.exp(score - m_new)
            acc = acc * keep + add
            o = o * keep[:, None] + add[:, None] * v_slot
            m = m_new

        inv_acc = tl.where(acc > 0.0, 1.0 / acc, 0.0)
        tl.store(OUT + q_row, (o * inv_acc[:, None]).to(OUT.dtype.element_ty), mask=valid[:, None])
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
    ):
        """Fused depth-slot backward adding dQ_depth directly onto dQ_seq."""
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
            prob = tl.where(lse_ok, tl.exp(tl.sum(qv * k_slot, axis=1) * scale - lse_safe), 0.0)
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

    @triton.jit(do_not_specialize=["NQ", "NP"])
    def _mola_landmark_seq_fwd_kernel(
        Q,
        K,
        V,
        PrefixK,
        PrefixV,
        Routes,
        Out,
        LSE_ln_out,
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
        """Contiguous BSHD Landmark sequence attention forward (strict j<t or inclusive j<=t).

        Outputs ``Out [B, T, H, D]`` and natural-log ``LSE_ln_out [B, H, T]`` (``-inf`` when
        a strict-causal row has zero visible keys, e.g. ``t == 0`` with ``HAS_REMOTE=False``).
        """
        LOG2E: tl.constexpr = 1.4426950408889634
        LN2: tl.constexpr = 0.6931471805599453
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

        # Phase 2: Local historical blocks 0 .. start_m - 1 (all strictly < start_m * BLK)
        k_base = K + b_nq * sqt + h * D
        v_base = V + b_nq * sqt + h * D
        for kb in range(0, start_m):
            n_cur = kb * BLK + offs_n
            k_vals = tl.load(k_base + n_cur[None, :] * sqt + offs_d[:, None])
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
        k_vals = tl.load(k_base + n_cur[None, :] * sqt + offs_d[:, None])
        v_vals = tl.load(v_base + n_cur[:, None] * sqt + offs_d[None, :])
        qk = tl.dot(q_vals, k_vals, allow_tf32=False)
        local_r = tl.arange(0, BLK)
        if STRICT_CAUSAL:
            # Strict prefix j < t: real token o in 0..62 sees 0..o-1; landmark 63 sees 0..62.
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
        lse_ln = tl.where(l_curr > 0.0, (m_safe + tl.math.log2(l_curr)) * LN2, -float("inf"))

        tl.store(LSE_ln_out + bh_nq + offs_m, lse_ln)
        o_ptrs = Out + (b_nq + offs_m[:, None]) * sqt + h * D + offs_d[None, :]
        tl.store(o_ptrs, acc.to(Out.dtype.element_ty))

    @triton.jit(do_not_specialize=["NQ", "NP"])
    def _mola_landmark_seq_dq_kernel(
        Q,
        K,
        V,
        PrefixK,
        PrefixV,
        Routes,
        DO,
        LSE_ln_in,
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
        """BSHD Landmark backward dQ using joint_lse_ln and joint delta."""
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
        lse_ln = tl.load(LSE_ln_in + bh_nq + rows).to(tl.float32)
        lse_ok = lse_ln > -float("inf")
        lse_log2 = tl.where(lse_ok, lse_ln * LOG2E, 0.0)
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

        k_base = K + b_nq * sqt + h * D
        v_base = V + b_nq * sqt + h * D
        for kb in range(0, pid):
            n_cur = kb * BLK + cols
            k = tl.load(k_base + n_cur[:, None] * sqt + dims[None, :])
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
        k = tl.load(k_base + n_cur[:, None] * sqt + dims[None, :])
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
        K,
        V,
        DO,
        LSE_ln_in,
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
    ):
        """BSHD Landmark backward dK/dV using joint_lse_ln and joint delta."""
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
        k_base = K + b_nq * sqt + h * D
        v_base = V + b_nq * sqt + h * D
        kt = tl.load(k_base + n_cur[None, :] * sqt + dims[:, None])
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
            lse_ln = tl.load(LSE_ln_in + bh_nq + rows).to(tl.float32)
            lse_ok = lse_ln > -float("inf")
            lse_log2 = tl.where(lse_ok, lse_ln * LOG2E, 0.0)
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
            lse_ln = tl.load(LSE_ln_in + bh_nq + rows).to(tl.float32)
            lse_ok = lse_ln > -float("inf")
            lse_log2 = tl.where(lse_ok, lse_ln * LOG2E, 0.0)
            delta = tl.load(Delta + bh_nq + rows).to(tl.float32)

            s = tl.dot(q, kt, allow_tf32=False) * SCALE_LOG2
            lm = tl.max(tl.where(is_lm, s, -float("inf")), axis=1)
            s_n = tl.where(is_lm, -float("inf"), s)
            s_m = tl.max(s_n, axis=1)
            p = tl.math.exp2(s_n - s_m[:, None])
            gate = tl.where(lse_ok, tl.math.exp2(lm - lse_log2), 0.0)
            p = p * (gate / tl.sum(p, axis=1))[:, None]
            dv += tl.dot(tl.trans(p.to(Q.dtype.element_ty)), do, allow_tf32=False)
            dp = tl.dot(do, vt, allow_tf32=False)
            pdp = p * dp
            gate_avg = tl.sum(pdp, axis=1)
            inv_g = tl.where(gate > 1.0e-30, 1.0 / gate, 0.0)
            avg = gate_avg * inv_g
            ds = tl.where(is_lm, (gate_avg - gate * delta)[:, None], pdp - p * avg[:, None])
            dk += tl.dot(tl.trans(ds.to(Q.dtype.element_ty)), q, allow_tf32=False)

        out_off = (b_nq + n_cur[:, None]) * sqt + h * D + dims[None, :]
        tl.store(DK + out_off, (dk * SCALE).to(DK.dtype.element_ty))
        tl.store(DV + out_off, dv.to(DV.dtype.element_ty))

else:
    _mola_depth_merge_fwd_kernel = None  # type: ignore[assignment]
    _mola_depth_merge_bwd_kernel = None  # type: ignore[assignment]
    _mola_landmark_seq_fwd_kernel = None  # type: ignore[assignment]
    _mola_landmark_seq_dq_kernel = None  # type: ignore[assignment]
    _mola_landmark_seq_dkdv_kernel = None  # type: ignore[assignment]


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


def _can_use_triton_landmark_mola(
    q: torch.Tensor,
    k_seq: torch.Tensor,
    v_seq: torch.Tensor,
    depth_k: torch.Tensor | None,
    *,
    landmark_block_size: int,
    prefix_k: torch.Tensor | None,
    prefix_v: torch.Tensor | None,
    routes: torch.Tensor | None,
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
    if depth_k is not None:
        if depth_k.dtype != q.dtype or depth_k.shape[0] != B or depth_k.shape[1] != T or depth_k.shape[-1] != D:
            return False, "bad_depth_kv_shape"
        if H % int(depth_k.shape[3]) != 0 or (H // int(depth_k.shape[3])) not in (1, 2, 4, 8, 16, 32):
            return False, "unsupported_gqa_ratio"
    if prefix_k is not None or prefix_v is not None or routes is not None:
        if prefix_k is None or prefix_v is None or routes is None:
            return False, "incomplete_remote_prefix"
        if prefix_k.dtype != q.dtype or prefix_v.dtype != q.dtype or routes.dtype != torch.int32:
            return False, "bad_remote_dtype"
        if prefix_k.size(2) <= 0 or (prefix_k.size(2) % 64) != 0:
            return False, "unaligned_remote_prefix"
    return True, "ok"


def _can_use_triton_flash_mola(
    q: torch.Tensor,
    k_seq: torch.Tensor,
    v_seq: torch.Tensor,
    depth_k: torch.Tensor | None,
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
    if depth_k is None or int(depth_k.shape[2]) <= 0:
        return False, "no_depth_slots"
    if depth_k.shape[3] != H_kv or depth_k.shape[-1] != D:
        return False, "depth_kv_shape_mismatch"
    return True, "ok"


class _MoLALandmarkAttentionFunc(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k_seq: torch.Tensor,
        v_seq: torch.Tensor,
        depth_k: torch.Tensor | None,
        depth_v: torch.Tensor | None,
        prefix_k: torch.Tensor | None,
        prefix_v: torch.Tensor | None,
        routes: torch.Tensor | None,
        strict_causal: bool,
        top_m: int,
        scale: float,
    ) -> torch.Tensor:
        q = q.contiguous()
        k_seq = k_seq.contiguous()
        v_seq = v_seq.contiguous()
        has_depth = depth_k is not None and depth_v is not None and int(depth_k.shape[2]) > 0
        if has_depth:
            assert depth_k is not None and depth_v is not None
            depth_k = depth_k.contiguous()
            depth_v = depth_v.contiguous()
        has_remote = prefix_k is not None and prefix_v is not None and routes is not None
        if has_remote:
            assert prefix_k is not None and prefix_v is not None and routes is not None
            prefix_k = prefix_k.contiguous()
            prefix_v = prefix_v.contiguous()
            routes = routes.contiguous()

        B, T, H, D = q.shape
        BLK = 64
        seq_out = torch.empty_like(q)
        seq_lse_ln = torch.empty((B, H, T), device=q.device, dtype=torch.float32)
        np_len = int(prefix_k.size(2)) if (has_remote and prefix_k is not None) else 0
        cc_major = torch.cuda.get_device_capability(q.device)[0]
        fwd_kw: dict[str, Any] = {
            "num_warps": 4,
            "num_stages": 2 if cc_major >= 8 else 1,
        }
        _mola_landmark_seq_fwd_kernel[(T // BLK, B * H)](
            q,
            k_seq,
            v_seq,
            prefix_k if has_remote else q,
            prefix_v if has_remote else q,
            routes if has_remote else q,
            seq_out,
            seq_lse_ln,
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
        _MOLA_STATS["triton_landmark_hits"] += 1

        if has_depth:
            assert depth_k is not None and depth_v is not None
            out = torch.empty_like(q)
            joint_lse_ln = torch.empty_like(seq_lse_ln)
            grid, sizes, strides, meta = _depth_merge_launch_cfg(q, depth_k, seq_lse_ln, scale)
            _mola_depth_merge_fwd_kernel[grid](
                q,
                seq_out,
                seq_lse_ln,
                depth_k,
                depth_v,
                out,
                joint_lse_ln,
                *sizes,
                *strides[:3],
                seq_out.stride(0),
                seq_out.stride(1),
                seq_out.stride(2),
                *strides[3:],
                **meta,
            )
            _MOLA_STATS["depth_merge_triton_hits"] += 1
        else:
            out = seq_out
            joint_lse_ln = seq_lse_ln

        ctx.save_for_backward(
            q,
            k_seq,
            v_seq,
            depth_k if has_depth else None,
            depth_v if has_depth else None,
            prefix_k if has_remote else None,
            prefix_v if has_remote else None,
            routes if has_remote else None,
            out,
            joint_lse_ln,
        )
        ctx.meta = (bool(strict_causal), bool(has_depth), bool(has_remote), int(top_m), float(scale))
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        q, k_seq, v_seq, depth_k, depth_v, prefix_k, prefix_v, routes, out, joint_lse_ln = ctx.saved_tensors
        strict_causal, has_depth, has_remote, top_m, scale = ctx.meta
        grad_out = grad_out.contiguous()
        B, T, H, D = q.shape
        BLK = 64

        delta = (grad_out.float() * out.float()).sum(dim=-1).transpose(1, 2).contiguous()  # [B, H, T]
        dq_seq = torch.empty_like(q)
        dk_seq = torch.empty_like(k_seq)
        dv_seq = torch.empty_like(v_seq)
        np_len = int(prefix_k.size(2)) if (has_remote and prefix_k is not None) else 0
        cc_major = torch.cuda.get_device_capability(q.device)[0]

        _mola_landmark_seq_dq_kernel[(T // BLK, B * H)](
            q,
            k_seq,
            v_seq,
            prefix_k if has_remote else q,
            prefix_v if has_remote else q,
            routes if has_remote else q,
            grad_out,
            joint_lse_ln,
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
            num_stages=2 if cc_major >= 8 else 1,
        )

        qt = 32 if D >= 64 else 64
        _mola_landmark_seq_dkdv_kernel[(T // BLK, B * H)](
            q,
            k_seq,
            v_seq,
            grad_out,
            joint_lse_ln,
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
            num_warps=4,
            num_stages=2 if cc_major >= 8 else 1,
        )

        if has_depth:
            assert depth_k is not None and depth_v is not None
            dq_total = torch.empty_like(q)
            d_depth_k = torch.empty_like(depth_k)
            d_depth_v = torch.empty_like(depth_v)
            grid, sizes, strides, meta = _depth_merge_launch_cfg(q, depth_k, joint_lse_ln, scale)
            _mola_depth_merge_bwd_kernel[grid](
                q,
                depth_k,
                depth_v,
                out,
                grad_out,
                joint_lse_ln,
                dq_seq,
                dq_total,
                d_depth_k,
                d_depth_v,
                *sizes,
                *strides,
                dq_seq.stride(0),
                dq_seq.stride(1),
                dq_seq.stride(2),
                **meta,
            )
            return dq_total, dk_seq, dv_seq, d_depth_k, d_depth_v, None, None, None, None, None, None
        return dq_seq, dk_seq, dv_seq, None, None, None, None, None, None, None, None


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
    routes: torch.Tensor | None = None,
    top_m: int = 0,
    scale: float | None = None,
    query_start: int | None = None,
) -> torch.Tensor:
    """Unified fail-closed dispatcher for U-MoLT MoLA & Decoder cross-attention."""
    backend, require_triton = _resolve_mola_backend()
    D = int(q.shape[-1])
    sc = (float(D) ** -0.5) if scale is None else float(scale)

    depth_k: torch.Tensor | None = None
    depth_v: torch.Tensor | None = None
    if depth_kv:
        depth_k = torch.stack([slot[0] for slot in depth_kv], dim=2)
        depth_v = torch.stack([slot[1] for slot in depth_kv], dim=2)

    if backend != "eager":
        if landmark_enabled and query_start is None:
            ok, reason = _can_use_triton_landmark_mola(
                q,
                k_seq,
                v_seq,
                depth_k,
                landmark_block_size=int(landmark_block_size),
                prefix_k=prefix_k,
                prefix_v=prefix_v,
                routes=routes,
            )
            if ok:
                return _MoLALandmarkAttentionFunc.apply(
                    q,
                    k_seq,
                    v_seq,
                    depth_k,
                    depth_v,
                    prefix_k,
                    prefix_v,
                    routes,
                    bool(strict),
                    int(top_m),
                    float(sc),
                )
            _record_mola_fallback(f"landmark_triton:{reason}", require_triton=require_triton)
        elif not landmark_enabled and query_start is None and prefix_k is None:
            if depth_k is not None and depth_v is not None:
                ok, reason = _can_use_triton_flash_mola(q, k_seq, v_seq, depth_k)
                if ok:
                    return _run_flash_mola(q, k_seq, v_seq, depth_k, depth_v, strict=bool(strict), scale=sc)
                _record_mola_fallback(f"flash_mola:{reason}", require_triton=require_triton)
            elif not strict:
                # Decoder cross-attention without Landmark: PyTorch Flash/SDPA directly.
                return F.scaled_dot_product_attention(
                    q.transpose(1, 2),
                    k_seq.transpose(1, 2),
                    v_seq.transpose(1, 2),
                    is_causal=True,
                    scale=sc,
                ).transpose(1, 2)
        elif require_triton:
            _record_mola_fallback("unsupported_query_start_or_prefix_for_triton", require_triton=True)

    # Eager fallback (or explicit MOLA_BACKEND=eager / CPU / cached decode).
    if prefix_k is not None and prefix_v is not None:
        # Prefix tensors from expand_mla_prefix are [B, H, NP, D]; convert to [B, NP, H, D].
        pk_bshd = prefix_k.transpose(1, 2)
        pv_bshd = prefix_v.transpose(1, 2)
        k_full = torch.cat((pk_bshd, k_seq), dim=1)
        v_full = torch.cat((pv_bshd, v_seq), dim=1)
        eff_q_start = int(pk_bshd.shape[1]) if query_start is None else int(query_start)
        return mola_joint_attention_eager(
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
    return mola_joint_attention_eager(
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
