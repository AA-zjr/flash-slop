"""Wave 24 MLA Task B: Single-kernel fused strided remote landmark top-M router + active-block bitmap.

Replaces ``torch.topk(scores, k=top_m, dim=-1, largest=True, sorted=True)`` (which explodes
into ~12 CUDA micro-kernel launches per call via ``mbtopk``/``sbtopk``/``DeviceRadixSort``/
``bitonicSort`` plus an int64 ``ids64`` allocation and ``torch.cat``) and
``_mla_cast_routes_and_mark_active_kernel`` with ONE zero-spill Triton kernel per score chunk:

- Grid ``(qn, B * H)`` (5,120 CTAs at 16K ``B=1, H=20, QN=256`` -> >30x SM saturation on L40S/H100/5090).
- Loads each FP32 score row ``[NR]`` once into registers (``BLOCK_N = max(64, next_pow2(NR))``,
  ``num_warps = 4`` for ``BLOCK_N <= 256``, ``8`` for ``BLOCK_N <= 1024``, ``16`` for ``2048``
  -> <= 4 elements/thread, ``REG <= 64``, 0 PTX local spills).
- Performs deterministic descending top-M selection with lowest-index tie-breaking via
  a compact runtime ``range(0, TOPM)`` loop and register-resident ``avail`` mask (handling
  all-``-inf`` rows cleanly without 64x unroll register bloat).
- Writes contiguous ``routes32 [B, H, total_qn, top_m]`` (int32) directly at each chunk's
  ``q_offset`` (zero ``ids64``, zero ``torch.cat``) and marks ``active_mask [B*H, NR]`` (uint8)
  in the same kernel.

Hardware preflight summary:
- Targets: portable SIMT FP32/int32/uint8 Triton kernel for sm_80/sm_89 (L40S), sm_90a (Hopper),
  and sm_120a (RTX 5090); no wgmma/TMEM/cluster dependencies.
- Resources: <= 64 regs/thread, < 1 KiB SMEM (cross-warp reduction scratch), 0 local spills.
- Allocations: only outputs ``routes32`` (empty) and ``active_mask`` (zeros); no host syncs,
  no atomics, no spin-locks.
"""

from __future__ import annotations

import os
from typing import Any, Sequence

import torch

_HAS_TRITON = True
try:
    import triton
    import triton.language as tl
except ImportError:
    _HAS_TRITON = False
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]


_SUPPORTED_TOP_M: tuple[int, ...] = (16, 32, 64)
_MAX_REMOTE_BLOCKS: int = 2048

_MLA_REMOTE_ROUTER_STATS: dict[str, Any] = {
    "fused_topk_hits": 0,
    "fallback_hits": 0,
    "last_fallback_reason": None,
}


def validate_mla_remote_router_env() -> tuple[str, bool]:
    """Validate Wave 24 fused remote router env flags fail-closed.

    Env flags:
      - ``MLA_FUSED_REMOTE_ROUTER``: ``"auto"`` | ``"0"`` | ``"1"`` (default ``"auto"``)
      - ``MLA_REQUIRE_FUSED_REMOTE_ROUTER``: ``"0"`` | ``"1"`` (default ``"0"``)

    Returns ``(mode, require_fused)``.
    Raises ``ValueError`` on invalid flag values and ``RuntimeError`` when
    ``MLA_REQUIRE_FUSED_REMOTE_ROUTER=1`` conflicts with ``MLA_FUSED_REMOTE_ROUTER=0``.
    """
    mode = os.environ.get("MLA_FUSED_REMOTE_ROUTER", "auto").strip().lower()
    if mode not in ("auto", "0", "1"):
        raise ValueError(
            f"Invalid MLA_FUSED_REMOTE_ROUTER={mode!r}; expected 'auto', '0', or '1'"
        )
    req_raw = os.environ.get("MLA_REQUIRE_FUSED_REMOTE_ROUTER", "0").strip()
    if req_raw not in ("0", "1"):
        raise ValueError(
            f"Invalid MLA_REQUIRE_FUSED_REMOTE_ROUTER={req_raw!r}; expected '0' or '1'"
        )
    require_fused = req_raw == "1"
    if require_fused and mode == "0":
        raise RuntimeError(
            "MLA_REQUIRE_FUSED_REMOTE_ROUTER=1 conflicts with MLA_FUSED_REMOTE_ROUTER=0"
        )
    return mode, require_fused


def get_mla_remote_router_stats(reset: bool = False) -> dict[str, Any]:
    """Return hit/fallback telemetry for the fused remote top-M router."""
    stats = dict(_MLA_REMOTE_ROUTER_STATS)
    if reset:
        _MLA_REMOTE_ROUTER_STATS["fused_topk_hits"] = 0
        _MLA_REMOTE_ROUTER_STATS["fallback_hits"] = 0
        _MLA_REMOTE_ROUTER_STATS["last_fallback_reason"] = None
    return stats


def record_mla_remote_router_fallback(reason: str) -> None:
    """Record a fallback event and enforce MLA_REQUIRE_FUSED_REMOTE_ROUTER=1."""
    _, require_fused = validate_mla_remote_router_env()
    _MLA_REMOTE_ROUTER_STATS["fallback_hits"] += 1
    _MLA_REMOTE_ROUTER_STATS["last_fallback_reason"] = reason
    if require_fused:
        raise RuntimeError(
            f"MLA_REQUIRE_FUSED_REMOTE_ROUTER=1 but fused remote top-k router was bypassed: {reason}"
        )


def can_use_fused_remote_topk(
    scores: torch.Tensor,
    *,
    top_m: int,
) -> tuple[bool, str]:
    """Check eligibility for the fused Triton remote top-M + active-mask kernel.

    Eligible when:
      - ``MLA_FUSED_REMOTE_ROUTER`` is not ``"0"``
      - Triton is available
      - ``scores`` is a CUDA FP32 contiguous 4D tensor ``[B, H, QN, NR]``
      - ``top_m in (16, 32, 64)``
      - ``0 < top_m <= NR <= 2048`` and ``B, H, QN > 0``

    Raises ``RuntimeError`` when ``MLA_REQUIRE_FUSED_REMOTE_ROUTER=1`` and disabled or ineligible.
    """
    mode, require_fused = validate_mla_remote_router_env()
    if mode == "0":
        return False, "disabled_by_env"

    reason: str | None = None
    if not isinstance(scores, torch.Tensor):
        reason = f"not_a_tensor:{type(scores).__name__}"
    elif scores.ndim != 4:
        reason = f"unsupported_ndim:{scores.ndim}"
    elif scores.dtype != torch.float32:
        reason = f"unsupported_dtype:{scores.dtype}"
    elif not scores.is_contiguous():
        reason = f"non_contiguous(shape={tuple(scores.shape)},stride={tuple(scores.stride())})"
    elif top_m not in _SUPPORTED_TOP_M:
        reason = f"unsupported_top_m:{top_m}"
    else:
        b, h, qn, nr = scores.shape
        if b <= 0 or h <= 0 or qn <= 0:
            reason = f"empty_scores_shape:{tuple(scores.shape)}"
        elif not (0 < top_m <= nr <= _MAX_REMOTE_BLOCKS):
            reason = f"unsupported_nr:{nr}(top_m={top_m},max={_MAX_REMOTE_BLOCKS})"
        elif not scores.is_cuda:
            reason = f"non_cuda:{scores.device.type}"
        elif not _HAS_TRITON:
            reason = "triton_unavailable"

    if reason is not None:
        if require_fused:
            raise RuntimeError(
                f"MLA_REQUIRE_FUSED_REMOTE_ROUTER=1 but fused remote top-k router is ineligible: {reason}"
            )
        return False, reason

    return True, "ok"


if _HAS_TRITON:

    @triton.jit(do_not_specialize=["QN_CHUNK", "TOTAL_QN", "Q_OFFSET", "NR", "TOPM"])
    def _mla_topk_routes_and_active_mask_kernel(
        Scores,
        Routes32,
        ActiveMask,
        QN_CHUNK,
        TOTAL_QN,
        Q_OFFSET,
        NR,
        TOPM,
        BLOCK_N: tl.constexpr,
    ):
        """Fused descending top-M router with deterministic lowest-index tie-break + uint8 active bitmap.

        Grid: ``(QN_CHUNK, B * H)``.
        Each CTA owns one query row ``(bh, q_idx)`` of length ``NR <= BLOCK_N <= 2048``.
        """
        q_idx = tl.program_id(0).to(tl.int64)
        bh = tl.program_id(1).to(tl.int64)

        offs = tl.arange(0, BLOCK_N)
        avail = offs < NR

        score_row_base = (bh * QN_CHUNK + q_idx) * NR
        vals = tl.load(Scores + score_row_base + offs, mask=avail, other=-float("inf"))

        routes_ptr = Routes32 + (bh * TOTAL_QN + Q_OFFSET + q_idx) * TOPM
        active_ptr = ActiveMask + bh * NR
        one_u8 = tl.full((), 1, dtype=tl.uint8)

        for rank in range(0, TOPM):
            max_v = tl.max(vals, axis=0)
            best_idx = tl.min(tl.where(avail & (vals == max_v), offs, 2147483647), axis=0)
            tl.store(routes_ptr + rank, best_idx.to(tl.int32))
            tl.store(active_ptr + best_idx.to(tl.int64), one_u8, mask=best_idx < NR)
            not_picked = offs != best_idx
            avail = avail & not_picked
            vals = tl.where(not_picked, vals, -float("inf"))

else:
    _mla_topk_routes_and_active_mask_kernel = None  # type: ignore[assignment]


def _pytorch_fallback_topk_and_active_mask(
    scores_chunks: Sequence[torch.Tensor],
    *,
    top_m: int,
    num_remote_blocks: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference PyTorch fallback matching ``torch.topk(..., sorted=True)`` + active bitmap."""
    first = scores_chunks[0]
    B, H = first.size(0), first.size(1)
    route_chunks = [
        torch.topk(sc, k=top_m, dim=-1, largest=True, sorted=True).indices
        for sc in scores_chunks
    ]
    ids64 = route_chunks[0] if len(route_chunks) == 1 else torch.cat(route_chunks, dim=2)
    routes32 = ids64.to(dtype=torch.int32).contiguous()
    active_mask = torch.zeros((B * H, num_remote_blocks), device=first.device, dtype=torch.uint8)
    flat_idx = ids64.reshape(B * H, -1)
    active_mask.scatter_(1, flat_idx, 1)
    return routes32, active_mask


@torch.no_grad()
def launch_fused_remote_topk_and_active_mask(
    scores_chunks: list[torch.Tensor],
    *,
    top_m: int,
    num_remote_blocks: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute sorted top-M remote landmark routes (int32) and active-block bitmap (uint8).

    Args:
        scores_chunks: Non-empty list of ``[B, H, qn_i, NR]`` FP32 contiguous score chunks
            (typically ``len == 1`` at ``query_chunk=2048, QN=256``).
        top_m: Number of remote landmark blocks to select per router query (16, 32, or 64
            for the fused Triton kernel).
        num_remote_blocks: Total number of remote landmark blocks ``NR``.

    Returns:
        ``(routes32, active_mask)`` where:
          - ``routes32`` is ``[B, H, sum(qn_i), top_m]`` ``torch.int32`` contiguous
          - ``active_mask`` is ``[B * H, num_remote_blocks]`` ``torch.uint8`` contiguous
    """
    if not scores_chunks:
        raise ValueError("scores_chunks must be a non-empty list of 4D score tensors")

    first = scores_chunks[0]
    if not isinstance(first, torch.Tensor) or first.ndim != 4:
        raise ValueError(
            f"scores_chunks[0] must be a 4D tensor [B, H, qn, NR], got {type(first).__name__}"
            + (f" shape={tuple(first.shape)}" if isinstance(first, torch.Tensor) else "")
        )

    B, H, _, NR = first.shape
    if NR != num_remote_blocks:
        raise ValueError(
            f"scores_chunks[0].size(-1)={NR} does not match num_remote_blocks={num_remote_blocks}"
        )
    if top_m <= 0 or top_m > num_remote_blocks:
        raise ValueError(f"Invalid top_m={top_m} for num_remote_blocks={num_remote_blocks}")

    total_qn = 0
    for idx, chunk in enumerate(scores_chunks):
        if not isinstance(chunk, torch.Tensor) or chunk.ndim != 4:
            raise ValueError(f"scores_chunks[{idx}] must be a 4D tensor [B, H, qn, NR]")
        cb, ch, cqn, cnr = chunk.shape
        if cb != B or ch != H or cnr != num_remote_blocks:
            raise ValueError(
                f"scores_chunks[{idx}] shape {tuple(chunk.shape)} incompatible with "
                f"(B={B}, H={H}, *, NR={num_remote_blocks})"
            )
        if cqn <= 0:
            raise ValueError(f"scores_chunks[{idx}] has empty query dimension qn={cqn}")
        if chunk.device != first.device:
            raise ValueError(
                f"scores_chunks[{idx}] device {chunk.device} does not match {first.device}"
            )
        total_qn += cqn

    eligible = True
    fallback_reason = "ok"
    for chunk in scores_chunks:
        ok, reason = can_use_fused_remote_topk(chunk, top_m=top_m)
        if not ok:
            eligible = False
            fallback_reason = reason
            break

    if not eligible:
        _MLA_REMOTE_ROUTER_STATS["fallback_hits"] += 1
        _MLA_REMOTE_ROUTER_STATS["last_fallback_reason"] = fallback_reason
        return _pytorch_fallback_topk_and_active_mask(
            scores_chunks,
            top_m=top_m,
            num_remote_blocks=num_remote_blocks,
        )

    device = first.device
    routes32 = torch.empty((B, H, total_qn, top_m), device=device, dtype=torch.int32)
    active_mask = torch.zeros((B * H, num_remote_blocks), device=device, dtype=torch.uint8)

    block_n = max(64, triton.next_power_of_2(num_remote_blocks))
    if block_n <= 256:
        num_warps = 4
    elif block_n <= 1024:
        num_warps = 8
    else:
        num_warps = 16
    q_offset = 0
    for chunk in scores_chunks:
        qn_chunk = chunk.size(2)
        _mla_topk_routes_and_active_mask_kernel[(qn_chunk, B * H)](
            chunk,
            routes32,
            active_mask,
            qn_chunk,
            total_qn,
            q_offset,
            num_remote_blocks,
            top_m,
            BLOCK_N=block_n,
            num_warps=num_warps,
            num_stages=1,
            maxnreg=64,
        )
        q_offset += qn_chunk

    _MLA_REMOTE_ROUTER_STATS["fused_topk_hits"] += 1
    return routes32, active_mask


__all__ = [
    "_mla_topk_routes_and_active_mask_kernel",
    "can_use_fused_remote_topk",
    "get_mla_remote_router_stats",
    "launch_fused_remote_topk_and_active_mask",
    "record_mla_remote_router_fallback",
    "validate_mla_remote_router_env",
]
