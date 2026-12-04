"""Triton-accelerated two-stage HISA indexer.

The mathematical contract follows HISA (arXiv:2603.28458):
1. mean-pool token index keys into fixed-size block representatives;
2. score/select top-M blocks;
3. run the original token score only inside those candidate blocks;
4. select top-K token ids for downstream sparse attention.

HISA changes the indexing/search path only.  It does not change Landmark
Grouped Softmax or downstream attention normalization.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
from torch import Tensor

from .hisa import HISAResult, flat_token_topk

try:  # Keep import/qualification CPU-safe.
    import triton
    import triton.language as tl
except Exception:  # pragma: no cover - exercised on hosts without Triton.
    triton = None
    tl = None


if triton is not None:

    @triton.jit
    def _mean_pool_blocks_kernel(
        K,
        Pooled,
        sk_bh,
        sk_t,
        sk_d,
        sp_bh,
        sp_block,
        sp_d,
        NUM_BLOCKS: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        D_HEAD: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0)
        bh = pid // NUM_BLOCKS
        block = pid - bh * NUM_BLOCKS
        offs_t = block * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D_HEAD
        values = tl.load(
            K + bh * sk_bh + offs_t[:, None] * sk_t + offs_d[None, :] * sk_d,
            mask=mask_d[None, :],
            other=0.0,
        ).to(tl.float32)
        pooled = tl.sum(values, axis=0) / BLOCK_SIZE
        tl.store(
            Pooled + bh * sp_bh + block * sp_block + offs_d * sp_d,
            pooled,
            mask=mask_d,
        )


    @triton.jit
    def _block_score_kernel(
        Q,
        Pooled,
        Scores,
        scale,
        sq_bh,
        sq_q,
        sq_d,
        sp_bh,
        sp_block,
        sp_d,
        ss_bh,
        ss_q,
        ss_block,
        NUM_QUERIES: tl.constexpr,
        NUM_BLOCKS: tl.constexpr,
        D_HEAD: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        q_linear = tl.program_id(0)
        block_tile = tl.program_id(1)
        bh = q_linear // NUM_QUERIES
        q_idx = q_linear - bh * NUM_QUERIES
        offs_d = tl.arange(0, BLOCK_D)
        offs_m = block_tile * BLOCK_M + tl.arange(0, BLOCK_M)
        q = tl.load(
            Q + bh * sq_bh + q_idx * sq_q + offs_d * sq_d,
            mask=offs_d < D_HEAD,
            other=0.0,
        ).to(tl.float32)
        p = tl.load(
            Pooled
            + bh * sp_bh
            + offs_m[:, None] * sp_block
            + offs_d[None, :] * sp_d,
            mask=(offs_m[:, None] < NUM_BLOCKS) & (offs_d[None, :] < D_HEAD),
            other=0.0,
        ).to(tl.float32)
        scores = tl.sum(p * q[None, :], axis=1) * scale
        tl.store(
            Scores + bh * ss_bh + q_idx * ss_q + offs_m * ss_block,
            scores,
            mask=offs_m < NUM_BLOCKS,
        )


    @triton.jit
    def _block_score_tc_kernel(
        Q,
        Pooled,
        Scores,
        scale,
        sq_bh,
        sq_q,
        sq_d,
        sp_bh,
        sp_block,
        sp_d,
        ss_bh,
        ss_q,
        ss_block,
        NUM_QUERIES: tl.constexpr,
        NUM_BLOCKS: tl.constexpr,
        D_HEAD: tl.constexpr,
        BLOCK_Q: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        q_tile_linear = tl.program_id(0)
        block_tile = tl.program_id(1)
        num_q_tiles = tl.cdiv(NUM_QUERIES, BLOCK_Q)
        bh = q_tile_linear // num_q_tiles
        q_tile = q_tile_linear - bh * num_q_tiles
        offs_q = q_tile * BLOCK_Q + tl.arange(0, BLOCK_Q)
        offs_m = block_tile * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, BLOCK_D)
        q = tl.load(
            Q + bh * sq_bh + offs_q[:, None] * sq_q + offs_d[None, :] * sq_d,
            mask=(offs_q[:, None] < NUM_QUERIES) & (offs_d[None, :] < D_HEAD),
            other=0.0,
        )
        p = tl.load(
            Pooled
            + bh * sp_bh
            + offs_m[:, None] * sp_block
            + offs_d[None, :] * sp_d,
            mask=(offs_m[:, None] < NUM_BLOCKS) & (offs_d[None, :] < D_HEAD),
            other=0.0,
        )
        scores = tl.dot(q, tl.trans(p), allow_tf32=False) * scale
        tl.store(
            Scores
            + bh * ss_bh
            + offs_q[:, None] * ss_q
            + offs_m[None, :] * ss_block,
            scores,
            mask=(offs_q[:, None] < NUM_QUERIES) & (offs_m[None, :] < NUM_BLOCKS),
        )


    @triton.jit
    def _candidate_score_kernel(
        Q,
        K,
        CandidateIds,
        Scores,
        scale,
        sq_bh,
        sq_q,
        sq_d,
        sk_bh,
        sk_t,
        sk_d,
        si_bh,
        si_q,
        si_c,
        ss_bh,
        ss_q,
        ss_c,
        NUM_QUERIES: tl.constexpr,
        CANDIDATES: tl.constexpr,
        D_HEAD: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        q_linear = tl.program_id(0)
        candidate_tile = tl.program_id(1)
        bh = q_linear // NUM_QUERIES
        q_idx = q_linear - bh * NUM_QUERIES
        offs_d = tl.arange(0, BLOCK_D)
        offs_c = candidate_tile * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_c = offs_c < CANDIDATES
        q = tl.load(
            Q + bh * sq_bh + q_idx * sq_q + offs_d * sq_d,
            mask=offs_d < D_HEAD,
            other=0.0,
        ).to(tl.float32)
        token_ids = tl.load(
            CandidateIds + bh * si_bh + q_idx * si_q + offs_c * si_c,
            mask=mask_c,
            other=0,
        )
        keys = tl.load(
            K
            + bh * sk_bh
            + token_ids[:, None] * sk_t
            + offs_d[None, :] * sk_d,
            mask=mask_c[:, None] & (offs_d[None, :] < D_HEAD),
            other=0.0,
        ).to(tl.float32)
        scores = tl.sum(keys * q[None, :], axis=1) * scale
        tl.store(
            Scores + bh * ss_bh + q_idx * ss_q + offs_c * ss_c,
            scores,
            mask=mask_c,
        )


    @triton.jit
    def _fused_candidate_topk_packed(
        Q,
        K,
        Blocks,
        Mask,
        sq_bh,
        sq_q,
        sk_bh,
        sk_t,
        sb_bh,
        sb_q,
        sm_bh,
        sm_q,
        NQ: tl.constexpr,
        TOPK: tl.constexpr,
        M: tl.constexpr,
        BLK: tl.constexpr,
        D: tl.constexpr,
        SCALE: tl.constexpr,
        BISECT: tl.constexpr,
    ):
        """Score the M selected blocks in-register, bisect the TOPK-th value and
        pack the selected real-token bits into M*BLK//8 bytes (LSB-first)."""
        q_linear = tl.program_id(0)
        bh = q_linear // NQ
        qi = q_linear - bh * NQ
        dims = tl.arange(0, D)
        rows = tl.arange(0, BLK)
        ri = tl.arange(0, M)
        q = tl.load(Q + bh * sq_bh + qi * sq_q + dims).to(tl.float32)
        bh_k_base = bh.to(tl.int64) * sk_bh
        tile = tl.full((M, BLK), -float("inf"), tl.float32)
        for i in tl.static_range(M):
            base = tl.load(Blocks + bh * sb_bh + qi * sb_q + i).to(tl.int64) * BLK
            keys = tl.load(
                K + bh_k_base + (base + rows[:, None]) * sk_t + dims[None, :],
            ).to(tl.float32)
            s = tl.sum(keys * q[None, :], axis=1) * SCALE
            s = tl.where(rows == BLK - 1, -float("inf"), s)
            tile = tl.where(ri[:, None] == i, s[None, :], tile)
        flat = tl.reshape(tile, (M * BLK,))
        # finite floor: the -inf landmark slots would poison the bisection midpoints
        lo = tl.min(tl.where(flat > -float("inf"), flat, float("inf")), axis=0)
        hi = tl.max(flat, axis=0)
        for _ in tl.static_range(BISECT):
            mid = 0.5 * (lo + hi)
            # stall guard: once the gap reaches 1 ulp the midpoint rounds back
            # onto lo; test the upper end directly so lo can land on the exact
            # TOPK-th value instead of stalling one ulp below tied candidates.
            mid = tl.where(mid <= lo, hi, mid)
            cnt = tl.sum((flat >= mid).to(tl.int32), axis=0)
            lo = tl.where(cnt >= TOPK, mid, lo)
            hi = tl.where(cnt >= TOPK, hi, mid)
        # Exact TOPK: lo is the TOPK-th largest value; ties at lo are filled in
        # index order (stable-argsort rule) instead of over-selecting.
        finite = flat > -float("inf")
        gt = (flat > lo) & finite
        eq = (flat == lo) & finite
        eq_rank = tl.cumsum(eq.to(tl.int32), axis=0) - eq.to(tl.int32)
        sel = (gt | (eq & (eq_rank < TOPK - tl.sum(gt.to(tl.int32), axis=0)))).to(tl.uint8)
        bits = tl.reshape(sel, (M * BLK // 8, 8)).to(tl.int32)
        packed = tl.sum(bits * (1 << tl.arange(0, 8))[None, :], axis=1).to(tl.uint8)
        tl.store(Mask + bh * sm_bh + qi * sm_q + tl.arange(0, M * BLK // 8), packed)


    @triton.jit
    def _candidate_block_score_tiled_kernel(
        Q,
        K,
        Blocks,
        CandScores,
        sq_bh,
        sq_q,
        sk_bh,
        sk_t,
        sb_bh,
        sb_q,
        sc_bh,
        sc_q,
        NQ: tl.constexpr,
        M: tl.constexpr,
        BLK: tl.constexpr,
        D: tl.constexpr,
        BLOCKS_PER_CTA: tl.constexpr,
        SCALE: tl.constexpr,
    ):
        """De-fused Stage 2a: score BLOCKS_PER_CTA candidate blocks per CTA into L2."""
        q_linear = tl.program_id(0)
        pid_m = tl.program_id(1)
        bh = q_linear // NQ
        qi = q_linear - bh * NQ
        dims = tl.arange(0, D)
        rows = tl.arange(0, BLK)
        q = tl.load(Q + bh * sq_bh + qi * sq_q + dims).to(tl.float32)
        bh_k_base = bh.to(tl.int64) * sk_bh
        bh_b_base = bh * sb_bh + qi * sb_q
        bh_c_base = bh * sc_bh + qi * sc_q
        for j in range(BLOCKS_PER_CTA):
            rank = pid_m * BLOCKS_PER_CTA + j
            if rank < M:
                base = tl.load(Blocks + bh_b_base + rank).to(tl.int64) * BLK
                keys = tl.load(
                    K + bh_k_base + (base + rows[:, None]) * sk_t + dims[None, :],
                ).to(tl.float32)
                s = tl.sum(keys * q[None, :], axis=1) * SCALE
                s = tl.where(rows == BLK - 1, -float("inf"), s)
                tl.store(CandScores + bh_c_base + rank * BLK + rows, s)


    @triton.jit
    def _candidate_scores_topk_pack_kernel(
        CandScores,
        Mask,
        sc_bh,
        sc_q,
        sm_bh,
        sm_q,
        NQ: tl.constexpr,
        TOPK: tl.constexpr,
        M: tl.constexpr,
        BLK: tl.constexpr,
        BISECT: tl.constexpr,
    ):
        """De-fused Stage 2b: bisect L2-resident candidate scores and bit-pack Mask."""
        q_linear = tl.program_id(0)
        bh = q_linear // NQ
        qi = q_linear - bh * NQ
        offs = tl.arange(0, M * BLK)
        flat = tl.load(CandScores + bh * sc_bh + qi * sc_q + offs).to(tl.float32)
        lo = tl.min(tl.where(flat > -float("inf"), flat, float("inf")), axis=0)
        hi = tl.max(flat, axis=0)
        for _ in tl.static_range(BISECT):
            mid = 0.5 * (lo + hi)
            mid = tl.where(mid <= lo, hi, mid)
            cnt = tl.sum((flat >= mid).to(tl.int32), axis=0)
            lo = tl.where(cnt >= TOPK, mid, lo)
            hi = tl.where(cnt >= TOPK, hi, mid)
        finite = flat > -float("inf")
        gt = (flat > lo) & finite
        eq = (flat == lo) & finite
        eq_rank = tl.cumsum(eq.to(tl.int32), axis=0) - eq.to(tl.int32)
        sel = (gt | (eq & (eq_rank < TOPK - tl.sum(gt.to(tl.int32), axis=0)))).to(tl.uint8)
        bits = tl.reshape(sel, (M * BLK // 8, 8)).to(tl.int32)
        packed = tl.sum(bits * (1 << tl.arange(0, 8))[None, :], axis=1).to(tl.uint8)
        tl.store(Mask + bh * sm_bh + qi * sm_q + tl.arange(0, M * BLK // 8), packed)


def triton_hisa_available() -> bool:
    return triton is not None


def _stable_topk(scores: Tensor, k: int) -> tuple[Tensor, Tensor]:
    order = torch.argsort(scores, dim=-1, descending=True, stable=True)
    indices = order[..., :k]
    return scores.gather(-1, indices), indices


def _topk(scores: Tensor, k: int, deterministic: bool) -> tuple[Tensor, Tensor]:
    if deterministic:
        return _stable_topk(scores, k)
    return torch.topk(scores, k=k, dim=-1, largest=True, sorted=True)


def _validate_inputs(
    q: Tensor,
    k: Tensor,
    *,
    block_size: int,
    block_top_m: int,
    token_top_k: int,
) -> tuple[int, int, int, int, int]:
    if not q.is_cuda or not k.is_cuda:
        raise ValueError("CUDA tensors are required for Triton HISA")
    if triton is None:
        raise RuntimeError("Triton is not installed")
    if q.ndim != 4 or k.ndim != 4:
        raise ValueError("q and k must have shape [batch, heads, sequence, dim]")
    if q.shape[:2] != k.shape[:2] or q.shape[-1] != k.shape[-1]:
        raise ValueError("q and k batch/head/feature dimensions must match")
    if q.device != k.device:
        raise ValueError("q and k must be on the same CUDA device")
    if q.dtype != k.dtype:
        raise ValueError("q and k must use the same dtype")
    if q.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("Triton HISA supports FP16/BF16 inputs")
    if block_size not in (32, 64, 128, 256):
        raise ValueError("block_size must be one of 32, 64, 128, or 256")
    if q.shape[-1] <= 0 or q.shape[-1] > 128:
        raise ValueError("head dimension must be in [1, 128]")
    if k.shape[-2] == 0 or k.shape[-2] % block_size:
        raise ValueError("key sequence length must be divisible by block_size")
    num_blocks = k.shape[-2] // block_size
    if block_top_m <= 0 or block_top_m > num_blocks:
        raise ValueError(f"block_top_m={block_top_m} is invalid for {num_blocks} blocks")
    candidates = block_top_m * block_size
    if token_top_k <= 0 or token_top_k > candidates:
        raise ValueError(
            f"token_top_k={token_top_k} is invalid for {candidates} candidate tokens"
        )
    return q.shape[0], q.shape[1], q.shape[2], q.shape[-1], num_blocks


def _pool_hisa_keys(k: Tensor, *, block_size: int) -> Tensor:
    """Pool one immutable key snapshot for reuse across query chunks."""
    batch, heads, tokens, dim = k.shape
    if block_size <= 0 or tokens % block_size:
        raise ValueError("pooled keys require block-aligned history")
    kv = k.contiguous().view(batch * heads, tokens, dim)
    num_blocks = tokens // block_size
    pooled = torch.empty((batch * heads, num_blocks, dim), device=k.device, dtype=k.dtype)
    _mean_pool_blocks_kernel[(batch * heads * num_blocks,)](
        kv, pooled, *kv.stride(), *pooled.stride(),
        NUM_BLOCKS=num_blocks, BLOCK_SIZE=block_size, D_HEAD=dim,
        BLOCK_D=triton.next_power_of_2(dim), num_warps=4,
    )
    return pooled


def triton_hisa_token_topk(
    q: Tensor,
    k: Tensor,
    *,
    block_size: int,
    block_top_m: int,
    token_top_k: int,
    scale: Optional[float] = None,
    deterministic: bool = False,
    audit_flat: bool = False,
    exclude_block_last_token: bool = False,
    pooled_keys: Optional[Tensor] = None,
) -> HISAResult:
    """Run HISA coarse block filtering plus exact candidate-token refinement.

    The expensive dense score formation is implemented in Triton.  Top-k is
    intentionally delegated to PyTorch CUDA primitives: it is deterministic
    via stable argsort in audit mode and fast via ``torch.topk`` otherwise.
    This keeps the search semantics explicit while leaving room for a future
    SM120-specific fused selection kernel if profiling shows top-k dominates.
    """

    batch, heads, queries, dim, num_blocks = _validate_inputs(
        q,
        k,
        block_size=block_size,
        block_top_m=block_top_m,
        token_top_k=token_top_k,
    )
    if exclude_block_last_token and token_top_k > block_top_m * (block_size - 1):
        raise ValueError("token_top_k exceeds real-token candidate capacity")
    if exclude_block_last_token and audit_flat:
        raise ValueError("flat recall audit does not support landmark exclusion")
    if scale is None:
        scale = 1.0 / math.sqrt(dim)
    if not math.isfinite(float(scale)) or float(scale) <= 0.0:
        raise ValueError("scale must be a finite positive number")

    q = q.contiguous()
    k = k.contiguous()
    bh = batch * heads
    qv = q.view(bh, queries, dim)
    kv = k.view(bh, k.shape[-2], dim)

    block_d = triton.next_power_of_2(dim)
    if pooled_keys is None:
        pooled = _pool_hisa_keys(k, block_size=block_size)
    else:
        if (pooled_keys.shape != (bh, num_blocks, dim)
            or pooled_keys.device != k.device or pooled_keys.dtype != k.dtype
            or not pooled_keys.is_contiguous()):
            raise ValueError("pooled keys geometry, dtype, device or layout mismatch")
        pooled = pooled_keys

    block_scores = torch.empty((bh, queries, num_blocks), device=q.device, dtype=torch.float32)
    block_m = 32 if num_blocks <= 32 else 64
    _block_score_kernel[(bh * queries, triton.cdiv(num_blocks, block_m))](
        qv,
        pooled,
        block_scores,
        float(scale),
        qv.stride(0),
        qv.stride(1),
        qv.stride(2),
        pooled.stride(0),
        pooled.stride(1),
        pooled.stride(2),
        block_scores.stride(0),
        block_scores.stride(1),
        block_scores.stride(2),
        NUM_QUERIES=queries,
        NUM_BLOCKS=num_blocks,
        D_HEAD=dim,
        BLOCK_D=block_d,
        BLOCK_M=block_m,
        num_warps=4,
    )
    block_rank_scores = block_scores.to(q.dtype) if deterministic else block_scores
    _, block_indices_flat = _topk(block_rank_scores, block_top_m, deterministic)

    offsets = torch.arange(block_size, device=q.device, dtype=block_indices_flat.dtype)
    candidate_indices = (
        block_indices_flat.unsqueeze(-1) * block_size + offsets
    ).flatten(start_dim=-2)
    if deterministic:
        # Matching the reference oracle removes selected-block order as a
        # source of tie-breaking differences in the token-level stable sort.
        candidate_indices = torch.sort(candidate_indices, dim=-1, stable=True).values

    candidates = candidate_indices.shape[-1]
    candidate_scores = torch.empty((bh, queries, candidates), device=q.device, dtype=torch.float32)
    block_c = 64 if candidates >= 64 else triton.next_power_of_2(candidates)
    _candidate_score_kernel[(bh * queries, triton.cdiv(candidates, block_c))](
        qv,
        kv,
        candidate_indices,
        candidate_scores,
        float(scale),
        qv.stride(0),
        qv.stride(1),
        qv.stride(2),
        kv.stride(0),
        kv.stride(1),
        kv.stride(2),
        candidate_indices.stride(0),
        candidate_indices.stride(1),
        candidate_indices.stride(2),
        candidate_scores.stride(0),
        candidate_scores.stride(1),
        candidate_scores.stride(2),
        NUM_QUERIES=queries,
        CANDIDATES=candidates,
        D_HEAD=dim,
        BLOCK_D=block_d,
        BLOCK_C=block_c,
        num_warps=4,
    )
    if exclude_block_last_token:
        candidate_scores.masked_fill_(candidate_indices.remainder(block_size) == block_size - 1, -float("inf"))
    candidate_rank_scores = candidate_scores.to(q.dtype) if deterministic else candidate_scores
    selected_scores, selected_offsets = _topk(candidate_rank_scores, token_top_k, deterministic)
    selected_tokens = candidate_indices.gather(-1, selected_offsets)

    block_indices = block_indices_flat.view(batch, heads, queries, block_top_m)
    selected_tokens = selected_tokens.view(batch, heads, queries, token_top_k)
    selected_scores = selected_scores.view(batch, heads, queries, token_top_k)
    candidate_indices_4d = candidate_indices.view(batch, heads, queries, candidates)

    candidate_recall: Optional[Tensor] = None
    if audit_flat:
        flat = flat_token_topk(
            q,
            k,
            token_top_k=token_top_k,
            scale=float(scale),
            deterministic=True,
        )
        membership = flat.token_indices.unsqueeze(-1).eq(candidate_indices_4d.unsqueeze(-2))
        candidate_recall = membership.any(dim=-1).to(torch.float32).mean(dim=-1)

    return HISAResult(
        token_indices=selected_tokens,
        token_scores=selected_scores,
        block_indices=block_indices,
        candidate_recall=candidate_recall,
    )


__all__ = ["triton_hisa_token_topk", "triton_hisa_available"]
