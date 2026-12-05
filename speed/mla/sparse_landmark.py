from __future__ import annotations

import math
from typing import Any

import torch

from speed.common import nvtx_range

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
                f"MLA sparse Landmark Triton kernel {self._name!r} requires triton: "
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


def _causal_tile_landmark_topk_reference(
    q,
    prefix_k,
    *,
    block_size: int,
    top_m: int,
    route_tile: int,
):
    """Audit oracle for causal tile-shared remote routing.

    The first query row in each tile chooses the remote Landmark blocks for the
    whole tile.  Because that row is not later than any consumer in the tile,
    the candidate set cannot leak future current-chunk information backward.
    """
    if q.ndim != 4 or prefix_k.ndim != 4:
        raise ValueError("q/prefix_k must have shape [B,H,T,D]")
    block_size = int(block_size)
    route_tile = int(route_tile)
    top_m = int(top_m)
    if route_tile <= 0 or q.shape[-2] % route_tile:
        raise ValueError("query length must be divisible by route_tile")
    routers = q[..., ::route_tile, :]
    if prefix_k.shape[-2] % block_size:
        raise ValueError("remote prefix must contain complete Landmark blocks")
    num_blocks = prefix_k.shape[-2] // block_size
    if top_m <= 0 or top_m > num_blocks:
        raise ValueError("top_m must select at least one and at most every remote block")
    landmark_k = prefix_k[..., block_size - 1 :: block_size, :]
    scores = torch.einsum("bhqd,bhrd->bhqr", routers, landmark_k)
    return torch.topk(scores, k=top_m, dim=-1, largest=True, sorted=True).indices


def _retain_detached_compressed_mla_tail(
    prefix_compressed_kv,
    prefix_k_rope,
    current_compressed_kv,
    current_k_rope,
    *,
    max_history_tokens: int,
):
    """Retain compressed detached MLA history for the next logical chunk."""
    max_history_tokens = int(max_history_tokens)
    if max_history_tokens < 0:
        raise ValueError("max_history_tokens must be non-negative")
    current_compressed_kv = current_compressed_kv.detach()
    current_k_rope = current_k_rope.detach()
    if prefix_compressed_kv is not None:
        if prefix_k_rope is None:
            raise ValueError("compressed MLA history requires k_rope")
        if prefix_compressed_kv.shape[:1] != current_compressed_kv.shape[:1]:
            raise ValueError("compressed MLA history batch geometry changed")
        if prefix_compressed_kv.shape[-1] != current_compressed_kv.shape[-1]:
            raise ValueError("compressed MLA latent rank changed")
        if (
            prefix_k_rope.shape[0] != current_k_rope.shape[0]
            or prefix_k_rope.shape[-2:] != current_k_rope.shape[-2:]
        ):
            raise ValueError("compressed MLA RoPE geometry changed")
    if max_history_tokens == 0:
        return {
            "compressed_kv": current_compressed_kv[:, :0].detach(),
            "k_rope": current_k_rope[:, :0].detach(),
        }
    cur_len = current_compressed_kv.size(1)
    if cur_len >= max_history_tokens:
        return {
            "compressed_kv": current_compressed_kv[:, -max_history_tokens:].contiguous().detach(),
            "k_rope": current_k_rope[:, -max_history_tokens:].contiguous().detach(),
        }
    if prefix_compressed_kv is None:
        combined_c = current_compressed_kv
        combined_r = current_k_rope
    else:
        keep_prefix = max_history_tokens - cur_len
        if prefix_compressed_kv.size(1) > keep_prefix:
            prefix_c = prefix_compressed_kv[:, -keep_prefix:].detach()
            prefix_r = prefix_k_rope[:, -keep_prefix:].detach()
        else:
            prefix_c = prefix_compressed_kv.detach()
            prefix_r = prefix_k_rope.detach()
        combined_c = torch.cat((prefix_c, current_compressed_kv), dim=1)
        combined_r = torch.cat((prefix_r, current_k_rope), dim=1)
    return {
        "compressed_kv": combined_c.contiguous().detach(),
        "k_rope": combined_r.contiguous().detach(),
    }


def _require_sparse_remote_landmark_kernels():
    """Return the exact/split Triton modules required by sparse logical MLA."""
    import speed.landmark.triton_exact as exact_mod
    import speed.landmark.triton_split as split_mod

    required_exact = ("_fwd_kernel",)
    required_split = ("split_backward",)
    if any(not hasattr(exact_mod, name) for name in required_exact):
        raise RuntimeError(
            "Sparse remote Landmark requires the bundled exact Triton forward kernel"
        )
    if any(not hasattr(split_mod, name) for name in required_split):
        raise RuntimeError(
            "Sparse remote Landmark requires the bundled split backward kernels"
        )
    return exact_mod, split_mod


def _expand_detached_mla_prefix_from_weight(
    prefix_compressed_kv,
    prefix_k_rope,
    kv_b_weight,
    *,
    n_head: int,
    qk_nope_head_dim: int,
    v_head_dim: int,
):
    """Shared MLA history expansion used by forward and HISA backward replay."""
    from speed.landmark.mla_prefix import expand_mla_prefix

    return expand_mla_prefix(
        prefix_compressed_kv,
        prefix_k_rope,
        kv_b_weight,
        n_head=n_head,
        qk_nope_head_dim=qk_nope_head_dim,
        v_head_dim=v_head_dim,
    )


@triton.jit
def _remote_landmark_score_kernel(
    Q,
    LandmarkK,
    Scores,
    NQ: tl.constexpr,
    NR: tl.constexpr,
    D: tl.constexpr,
    BQ: tl.constexpr,
    BR: tl.constexpr,
):
    q_tile = tl.program_id(0)
    bh = tl.program_id(1)
    r_tile = tl.program_id(2)
    rows = q_tile * BQ + tl.arange(0, BQ)
    rem = r_tile * BR + tl.arange(0, BR)
    dims = tl.arange(0, D)
    q = tl.load(
        Q + (bh * NQ + rows[:, None]) * D + dims[None, :],
        mask=rows[:, None] < NQ,
        other=0.0,
    )
    k = tl.load(
        LandmarkK + (bh * NR + rem[None, :]) * D + dims[:, None],
        mask=rem[None, :] < NR,
        other=0.0,
    )
    score = tl.dot(q, k, allow_tf32=False)
    tl.store(
        Scores + (bh * NQ + rows[:, None]) * NR + rem[None, :],
        score,
        mask=(rows[:, None] < NQ) & (rem[None, :] < NR),
    )


@triton.jit
def _remote_sparse_merge_fwd_kernel(
    Q,
    PrefixK,
    PrefixV,
    Routes,
    Out,
    L,
    M,
    NQ: tl.constexpr,
    NP: tl.constexpr,
    D: tl.constexpr,
    BLK: tl.constexpr,
    ROUTE_TILE: tl.constexpr,
    TOPM: tl.constexpr,
    SCALE: tl.constexpr,
):
    LOG2E: tl.constexpr = 1.4426950408889634
    LN2: tl.constexpr = 0.6931471805599453
    SCALE_LOG2: tl.constexpr = SCALE * LOG2E
    tile = tl.program_id(0)
    bh = tl.program_id(1)
    rows = tile * ROUTE_TILE + tl.arange(0, ROUTE_TILE)
    dims = tl.arange(0, D)
    cols = tl.arange(0, BLK)
    is_landmark = cols == BLK - 1
    qoff = (bh * NQ + rows[:, None]) * D + dims[None, :]
    q = tl.load(Q + qoff)
    l_prev = tl.load(L + bh * NQ + rows).to(tl.float32)
    m_prev = tl.load(M + bh * NQ + rows).to(tl.float32) * LOG2E
    # Unnormalized FlashAttention-2 running accumulator: single division at epilogue
    acc = tl.load(Out + qoff).to(tl.float32) * l_prev[:, None]
    num_tiles: tl.constexpr = NQ // ROUTE_TILE

    for rank in range(0, TOPM):
        block_id = tl.load(Routes + (bh * num_tiles + tile) * TOPM + rank)
        koff = (bh * NP + block_id * BLK + cols[:, None]) * D + dims[None, :]
        k = tl.load(PrefixK + koff)
        qk = tl.dot(q, tl.trans(k), allow_tf32=False) * SCALE_LOG2
        landmark_qk = tl.max(tl.where(is_landmark[None, :], qk, -float("inf")), axis=1)
        normal_qk = tl.where(is_landmark[None, :], -float("inf"), qk)
        normal_m = tl.max(normal_qk, axis=1)
        normal_p = tl.math.exp2(normal_qk - normal_m[:, None])
        inv_denom = 1.0 / tl.sum(normal_p, axis=1)
        v = tl.load(PrefixV + koff)

        m_curr = tl.maximum(m_prev, landmark_qk)
        alpha = tl.math.exp2(m_prev - m_curr)
        remote_mass = tl.math.exp2(landmark_qk - m_curr)
        l_prev = l_prev * alpha + remote_mass
        acc = acc * alpha[:, None]
        row_scale = remote_mass * inv_denom
        acc += tl.dot((normal_p * row_scale[:, None]).to(q.dtype), v, allow_tf32=False)
        m_prev = m_curr

    tl.store(Out + qoff, acc * (1.0 / l_prev)[:, None])
    tl.store(L + bh * NQ + rows, l_prev)
    tl.store(M + bh * NQ + rows, m_prev * LN2)


@triton.jit
def _remote_sparse_dq_kernel(
    Q,
    PrefixK,
    PrefixV,
    Routes,
    Delta,
    DO,
    L,
    M,
    DQ,
    NQ: tl.constexpr,
    NP: tl.constexpr,
    D: tl.constexpr,
    BLK: tl.constexpr,
    ROUTE_TILE: tl.constexpr,
    TOPM: tl.constexpr,
    SCALE: tl.constexpr,
):
    LOG2E: tl.constexpr = 1.4426950408889634
    SCALE_LOG2: tl.constexpr = SCALE * LOG2E
    tile = tl.program_id(0)
    bh = tl.program_id(1)
    rows = tile * ROUTE_TILE + tl.arange(0, ROUTE_TILE)
    dims = tl.arange(0, D)
    cols = tl.arange(0, BLK)
    is_landmark = cols == BLK - 1
    qoff = (bh * NQ + rows[:, None]) * D + dims[None, :]
    q = tl.load(Q + qoff)
    do = tl.load(DO + qoff)
    delta = tl.load(Delta + bh * NQ + rows).to(tl.float32)
    m_log2 = tl.load(M + bh * NQ + rows).to(tl.float32) * LOG2E
    inv_l = 1.0 / tl.load(L + bh * NQ + rows).to(tl.float32)
    dq = tl.zeros((ROUTE_TILE, D), dtype=tl.float32)
    num_tiles: tl.constexpr = NQ // ROUTE_TILE

    for rank in range(0, TOPM):
        block_id = tl.load(Routes + (bh * num_tiles + tile) * TOPM + rank)
        koff = (bh * NP + block_id * BLK + cols[:, None]) * D + dims[None, :]
        k = tl.load(PrefixK + koff)
        v = tl.load(PrefixV + koff)
        qk = tl.dot(q, tl.trans(k), allow_tf32=False) * SCALE_LOG2
        landmark_qk = tl.max(tl.where(is_landmark[None, :], qk, -float("inf")), axis=1)
        normal_qk = tl.where(is_landmark[None, :], -float("inf"), qk)
        normal_m = tl.max(normal_qk, axis=1)
        cond = tl.math.exp2(normal_qk - normal_m[:, None])
        cond = cond * (1.0 / tl.sum(cond, axis=1))[:, None]
        gate = tl.math.exp2(landmark_qk - m_log2) * inv_l
        dp = tl.dot(do, tl.trans(v), allow_tf32=False)
        avg = tl.sum(cond * dp, axis=1)
        p = gate[:, None] * cond
        ds = tl.where(
            is_landmark[None, :],
            gate[:, None] * (avg - delta)[:, None],
            p * (dp - avg[:, None]),
        )
        dq += tl.dot(ds.to(q.dtype), k, allow_tf32=False)

    dq_existing = tl.load(DQ + qoff).to(tl.float32)
    tl.store(DQ + qoff, dq_existing + dq * SCALE)


def _build_causal_tile_remote_routes_cuda(
    q_heads,
    prefix_compressed_kv,
    prefix_k_rope,
    kv_b_weight,
    *,
    n_head: int,
    qk_nope_head_dim: int,
    v_head_dim: int,
    block_size: int,
    top_m: int,
    route_tile: int,
    query_chunk: int,
):
    """Build causal tile-shared Top-M routes without materializing token scores."""
    if not q_heads.is_cuda:
        raise RuntimeError("sparse remote Landmark routing requires CUDA")
    B, H, NQ, D = q_heads.shape
    block_size = int(block_size)
    top_m = int(top_m)
    route_tile = int(route_tile)
    query_chunk = int(query_chunk)
    if H != int(n_head) or D != int(qk_nope_head_dim) + int(prefix_k_rope.size(-1)):
        raise RuntimeError("sparse remote router head geometry mismatch")
    if NQ % route_tile:
        raise RuntimeError("route tile must divide the physical query length")
    if prefix_compressed_kv.size(1) % block_size:
        raise RuntimeError("remote compressed history must be Landmark-block aligned")
    num_remote_blocks = prefix_compressed_kv.size(1) // block_size
    if top_m <= 0 or top_m > num_remote_blocks:
        raise RuntimeError(
            f"LANDMARK_REMOTE_TOP_M={top_m} is invalid for {num_remote_blocks} remote blocks"
        )
    if query_chunk <= 0:
        raise RuntimeError("LANDMARK_REMOTE_ROUTE_QUERY_CHUNK must be positive")

    with torch.no_grad():
        landmark_c = prefix_compressed_kv[:, block_size - 1 :: block_size]
        landmark_r = prefix_k_rope[:, block_size - 1 :: block_size]
        from speed.landmark.mla_prefix import expand_mla_k_only

        landmark_k = expand_mla_k_only(
            landmark_c,
            landmark_r,
            kv_b_weight,
            n_head=n_head,
            qk_nope_head_dim=qk_nope_head_dim,
            v_head_dim=v_head_dim,
        )
        routers = q_heads[:, :, ::route_tile, :].detach().contiguous()
        num_routers = routers.size(2)
        route_chunks = []
        for start in range(0, num_routers, query_chunk):
            qpart = routers[:, :, start : start + query_chunk].contiguous()
            qn = qpart.size(2)
            scores = torch.empty(
                (B, H, qn, num_remote_blocks),
                device=qpart.device,
                dtype=torch.float32,
            )
            grid = (
                triton.cdiv(qn, 16),
                B * H,
                triton.cdiv(num_remote_blocks, 32),
            )
            _remote_landmark_score_kernel[grid](
                qpart,
                landmark_k,
                scores,
                NQ=qn,
                NR=num_remote_blocks,
                D=D,
                BQ=16,
                BR=32,
                num_warps=4,
                num_stages=1,
            )
            route_chunks.append(
                torch.topk(scores, k=top_m, dim=-1, largest=True, sorted=True)
                .indices.to(torch.int32)
            )
        if len(route_chunks) == 1:
            return route_chunks[0].contiguous()
        return torch.cat(route_chunks, dim=2).contiguous()


class _SparseRemoteLogicalLandmarkAttention(torch.autograd.Function):
    """Exact local Landmark attention plus sparse detached remote blocks."""

    @staticmethod
    def forward(
        ctx,
        q,
        current_k,
        current_v,
        prefix_compressed_kv,
        prefix_k_rope,
        kv_b_weight,
        route_ids,
        n_head,
        qk_nope_head_dim,
        v_head_dim,
        block_size,
        route_tile,
        scale,
        recompute_prefix=True,
    ):
        exact_mod, _ = _require_sparse_remote_landmark_kernels()
        q = q.contiguous()
        current_k = current_k.contiguous()
        current_v = current_v.contiguous()
        prefix_compressed_kv = prefix_compressed_kv.contiguous()
        prefix_k_rope = prefix_k_rope.contiguous()
        route_ids = route_ids.contiguous()
        B, H, NQ, D = q.shape
        block_size = int(block_size)
        route_tile = int(route_tile)
        top_m = int(route_ids.size(-1))
        if H != int(n_head) or D != 64 or block_size != 64:
            raise RuntimeError(
                "sparse logical Landmark is qualified only for H-compatible D=64, block=64"
            )
        if route_tile not in (16, 32, 64) or NQ % route_tile:
            raise RuntimeError(
                "LANDMARK_REMOTE_ROUTE_TILE must be 16, 32, or 64 and divide NQ"
            )
        if q.dtype not in (torch.float16, torch.bfloat16) or not q.is_cuda:
            raise RuntimeError("sparse logical Landmark requires CUDA FP16/BF16 tensors")
        if current_k.shape != q.shape or current_v.shape != q.shape:
            raise RuntimeError("sparse logical Landmark requires equal q/k/v D=64 geometry")
        if route_ids.shape != (B, H, NQ // route_tile, top_m):
            raise RuntimeError("sparse logical Landmark route tensor has invalid shape")

        prefix_k, prefix_v = _expand_detached_mla_prefix_from_weight(
            prefix_compressed_kv,
            prefix_k_rope,
            kv_b_weight,
            n_head=n_head,
            qk_nope_head_dim=qk_nope_head_dim,
            v_head_dim=v_head_dim,
        )
        NP = prefix_k.size(2)
        out = torch.empty_like(q)
        l = torch.empty((B * H, NQ), device=q.device, dtype=torch.float32)
        m = torch.empty_like(l)
        grid_local = (triton.cdiv(NQ, block_size), B * H, 1)
        exact_mod._fwd_kernel[grid_local](
            q,
            current_k,
            current_v,
            float(scale),
            out,
            q.stride(0),
            q.stride(1),
            q.stride(2),
            q.stride(3),
            current_k.stride(0),
            current_k.stride(1),
            current_k.stride(2),
            current_k.stride(3),
            current_v.stride(0),
            current_v.stride(1),
            current_v.stride(2),
            current_v.stride(3),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            out.stride(3),
            l,
            m,
            B,
            H,
            NQ,
            NQ,
            BLOCK=block_size,
            BLOCK_DMODEL=D,
            N_PREFIX_Q=0,
            num_warps=4 if D <= 64 else 8,
            num_stages=2 if torch.cuda.get_device_capability(q.device)[0] >= 8 else 1,
        )
        _remote_sparse_merge_fwd_kernel[(NQ // route_tile, B * H)](
            q,
            prefix_k,
            prefix_v,
            route_ids,
            out,
            l,
            m,
            NQ=NQ,
            NP=NP,
            D=D,
            BLK=block_size,
            ROUTE_TILE=route_tile,
            TOPM=top_m,
            SCALE=float(scale),
            num_warps=4,
            num_stages=2,
        )
        ctx.recompute_prefix = bool(recompute_prefix)
        if ctx.recompute_prefix:
            ctx.save_for_backward(
                q,
                current_k,
                current_v,
                prefix_compressed_kv,
                prefix_k_rope,
                kv_b_weight,
                route_ids,
                out,
                l,
                m,
            )
        else:
            ctx.save_for_backward(
                q,
                current_k,
                current_v,
                prefix_k,
                prefix_v,
                route_ids,
                out,
                l,
                m,
            )
        ctx.n_head = int(n_head)
        ctx.qk_nope_head_dim = int(qk_nope_head_dim)
        ctx.v_head_dim = int(v_head_dim)
        ctx.block_size = block_size
        ctx.route_tile = route_tile
        ctx.scale = float(scale)
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, do):
        _, split_mod = _require_sparse_remote_landmark_kernels()
        if ctx.recompute_prefix:
            (
                q,
                current_k,
                current_v,
                prefix_compressed_kv,
                prefix_k_rope,
                kv_b_weight,
                route_ids,
                out,
                l,
                m,
            ) = ctx.saved_tensors
            prefix_k, prefix_v = _expand_detached_mla_prefix_from_weight(
                prefix_compressed_kv,
                prefix_k_rope,
                kv_b_weight,
                n_head=ctx.n_head,
                qk_nope_head_dim=ctx.qk_nope_head_dim,
                v_head_dim=ctx.v_head_dim,
            )
        else:
            (
                q,
                current_k,
                current_v,
                prefix_k,
                prefix_v,
                route_ids,
                out,
                l,
                m,
            ) = ctx.saved_tensors
        do = do.contiguous()
        dq, dk, dv, delta = split_mod.split_backward(
            q,
            current_k,
            current_v,
            out,
            do,
            l,
            m,
            block_size=ctx.block_size,
            scale=ctx.scale,
            return_delta=True,
        )
        with nvtx_range("LANDMARK/BWD/REMOTE_DQ"):
            _remote_sparse_dq_kernel[
                (q.size(2) // ctx.route_tile, q.size(0) * q.size(1))
            ](
                q,
                prefix_k,
                prefix_v,
                route_ids,
                delta,
                do,
                l,
                m,
                dq,
                NQ=q.size(2),
                NP=prefix_k.size(2),
                D=q.size(3),
                BLK=ctx.block_size,
                ROUTE_TILE=ctx.route_tile,
                TOPM=route_ids.size(-1),
                SCALE=ctx.scale,
                num_warps=4,
                num_stages=2,
            )
        return dq, dk, dv, None, None, None, None, None, None, None, None, None, None, None


_SPARSE_REMOTE_CUDA_SELFTEST_DONE: bool = False


def is_sparse_remote_cuda_selftest_done() -> bool:
    return bool(_SPARSE_REMOTE_CUDA_SELFTEST_DONE)


def reset_sparse_remote_cuda_selftest_state() -> None:
    global _SPARSE_REMOTE_CUDA_SELFTEST_DONE
    _SPARSE_REMOTE_CUDA_SELFTEST_DONE = False


def _validate_sparse_remote_cuda_once(*, top_m: int, route_tile: int) -> None:
    """Compile and numerically audit the production sparse CUDA path once."""
    global _SPARSE_REMOTE_CUDA_SELFTEST_DONE
    if _SPARSE_REMOTE_CUDA_SELFTEST_DONE:
        return
    if not torch.cuda.is_available():
        raise RuntimeError("Sparse remote Landmark CUDA self-test requires CUDA")

    from speed.landmark.reference import landmark_attention_factorized

    dev = torch.cuda.current_device()
    block = 64
    top_m = int(top_m)
    route_tile = int(route_tile)
    if top_m not in (16, 32, 64) or route_tile not in (16, 32, 64):
        raise RuntimeError(
            "Sparse remote Landmark CUDA self-test received an unqualified config"
        )
    n_head = 1
    qk_nope = 48
    rope_dim = 16
    v_dim = 64
    rank = 256
    nq = block
    nprefix = block * top_m
    scale = 1.0 / math.sqrt(64)
    dtype = torch.bfloat16

    with torch.random.fork_rng(devices=[dev], enabled=True):
        torch.manual_seed(920260905)
        torch.cuda.manual_seed_all(920260905)

        q0 = torch.randn((1, 1, nq, 64), device="cuda", dtype=dtype)
        k0 = torch.randn_like(q0)
        v0 = torch.randn_like(q0)
        prefix_c = torch.randn((1, nprefix, rank), device="cuda", dtype=dtype)
        prefix_r = torch.randn((1, nprefix, 1, rope_dim), device="cuda", dtype=dtype)
        weight = (
            torch.randn((n_head * (qk_nope + v_dim), rank), device="cuda", dtype=dtype)
            * 0.02
        )
        with torch.no_grad():
            p_k, p_v = _expand_detached_mla_prefix_from_weight(
                prefix_c,
                prefix_r,
                weight,
                n_head=n_head,
                qk_nope_head_dim=qk_nope,
                v_head_dim=v_dim,
            )
            route_probe = _build_causal_tile_remote_routes_cuda(
                q0,
                prefix_c,
                prefix_r,
                weight,
                n_head=n_head,
                qk_nope_head_dim=qk_nope,
                v_head_dim=v_dim,
                block_size=block,
                top_m=min(4, top_m),
                route_tile=route_tile,
                query_chunk=32,
            )
            route_ref = _causal_tile_landmark_topk_reference(
                q0.float(),
                p_k.float(),
                block_size=block,
                top_m=min(4, top_m),
                route_tile=route_tile,
            )
            if not torch.equal(route_probe.long(), route_ref.long()):
                raise RuntimeError("Sparse remote Landmark CUDA self-test router mismatch")

        routes = torch.arange(top_m, device="cuda", dtype=torch.int32).view(
            1, 1, 1, top_m
        )
        routes = routes.expand(1, 1, nq // route_tile, top_m).contiguous()
        upstream = torch.randn_like(q0)

        q = q0.detach().clone().requires_grad_(True)
        ck = k0.detach().clone().requires_grad_(True)
        cv = v0.detach().clone().requires_grad_(True)
        got = _SparseRemoteLogicalLandmarkAttention.apply(
            q,
            ck,
            cv,
            prefix_c,
            prefix_r,
            weight,
            routes,
            n_head,
            qk_nope,
            v_dim,
            block,
            route_tile,
            scale,
        )
        got_grads = torch.autograd.grad((got * upstream).sum(), (q, ck, cv))

        rq = q0.float().requires_grad_(True)
        rk = k0.float().requires_grad_(True)
        rv = v0.float().requires_grad_(True)
        ref = landmark_attention_factorized(
            rq,
            torch.cat((p_k.float(), rk), dim=-2),
            torch.cat((p_v.float(), rv), dim=-2),
            block_size=block,
            scale=scale,
            query_start=nprefix,
        )
        ref_grads = torch.autograd.grad(
            (ref * upstream.float()).sum(), (rq, rk, rv)
        )
        torch.cuda.synchronize()

        torch.testing.assert_close(got.float(), ref.detach(), rtol=0.06, atol=0.06)
        for got_grad, ref_grad in zip(got_grads, ref_grads):
            torch.testing.assert_close(
                got_grad.float(), ref_grad.detach(), rtol=0.10, atol=0.10
            )

    _SPARSE_REMOTE_CUDA_SELFTEST_DONE = True
    print(
        "✅ Sparse remote Landmark CUDA self-test: PASS | "
        f"block64/top{top_m}/tile{route_tile} | router+fwd+dQ+dK+dV"
    )


validate_sparse_remote_cuda_once = _validate_sparse_remote_cuda_once


def _hisa_token_prune_active(
    hisa_enabled: bool,
    hisa_block_top_m: int,
    hisa_token_top_k: int,
    landmark_block_size: int,
) -> bool:
    """True only when HISA fine-grained token pruning actually executes."""
    return bool(hisa_enabled) and (
        0 < int(hisa_token_top_k) < int(hisa_block_top_m) * (int(landmark_block_size) - 1)
    )


hisa_token_prune_active = _hisa_token_prune_active


def _effective_remote_top_m(
    hisa_enabled: bool,
    hisa_block_top_m: int,
    remote_top_m: int,
) -> int:
    return int(hisa_block_top_m) if bool(hisa_enabled) else int(remote_top_m)


effective_remote_top_m = _effective_remote_top_m
