"""MLA-side sparse remote Landmark logical chunk.

This is the *caller*: it owns the MLA projection/packing/gating sequence and
delegates every Landmark and HISA capability to the MLA-private
``train.mla.landmark`` subpackage. Nothing outside MLA should import either.

Complements ``train.mla.native.MLAAttention.forward_logical_chunk``, which is
the exact oracle (``remote_top_m == 0``): history is carried as fully expanded
K/V. Here remote history stays **compressed** (latent ``compressed_kv`` plus
``k_rope``), Landmark blocks are scored against it, and only the selected Top-M
remote blocks are routed. Routing is tile-causal, so a later current-chunk row
can never change an earlier row's selected set.
"""

from __future__ import annotations

import math
import os

import torch

from ..landmark.api import exact_landmark_attention
from ..landmark.sparse_remote import (
    _build_causal_tile_remote_routes_cuda,
    _expand_detached_mla_prefix_from_weight,
    _retain_detached_compressed_mla_tail,
    _SparseRemoteLogicalLandmarkAttention,
)

VALID_TOP_M = (0, 16, 32, 64)
VALID_ROUTE_TILE = (16, 32, 64)


def validate_sparse_remote_geometry(
    *,
    remote_top_m: int,
    route_tile: int,
    route_query_chunk: int,
) -> None:
    if int(remote_top_m) not in VALID_TOP_M:
        raise RuntimeError(f"LANDMARK_REMOTE_TOP_M must be one of: {', '.join(map(str, VALID_TOP_M))}")
    if int(route_tile) not in VALID_ROUTE_TILE:
        raise RuntimeError(f"LANDMARK_REMOTE_ROUTE_TILE must be one of: {', '.join(map(str, VALID_ROUTE_TILE))}")
    if int(route_query_chunk) <= 0:
        raise RuntimeError("LANDMARK_REMOTE_ROUTE_QUERY_CHUNK must be positive")


def sparse_remote_logical_chunk(
    attn,
    x,
    memory=None,
    *,
    max_history_tokens: int = 0,
    remote_top_m: int = 32,
    route_tile: int = 16,
    route_query_chunk: int = 2048,
    block_top_m: int = 32,
    token_top_k: int = 1024,
    hisa: bool = True,
    backend: str = "triton",
):
    """Run one physical MLA chunk against compressed remote Landmark history.

    Args:
        attn: the ``MLAAttention`` module supplying projections, packing and the
            gated output projection.
        x: ``[B, T, C]`` pre-normalized hidden states for this chunk.
        memory: previous chunk's ``{"compressed_kv", "k_rope"}`` or None.
        remote_top_m: how many remote Landmark blocks to route; ``0`` selects the
            exact expanded-prefix oracle.
        hisa: use hierarchical block-then-token HISA routing instead of plain
            tile-causal Top-M block routing.

    Returns:
        ``(y, new_memory)`` with ``new_memory`` detached and compressed.
    """
    validate_sparse_remote_geometry(
        remote_top_m=remote_top_m,
        route_tile=route_tile,
        route_query_chunk=route_query_chunk,
    )
    if not attn.landmark_enabled:
        raise RuntimeError("logical-context MLA requires Landmark Attention")
    if not attn.use_nope:
        raise RuntimeError(
            "logical-context training currently requires MLA_USE_NOPE=1; "
            "remote RoPE position remapping is not yet qualified"
        )
    if backend != "triton":
        raise RuntimeError("sparse logical Landmark requires LANDMARK_BACKEND=triton")
    if os.environ.get("LANDMARK_BWD_IMPL", "split") != "split":
        raise RuntimeError("sparse logical Landmark requires LANDMARK_BWD_IMPL=split")

    B, T, _ = x.size()
    block_size = attn.landmark_block_size
    if block_size != 64 or attn.q_head_dim != 64 or attn.v_head_dim != 64:
        raise RuntimeError(
            "sparse logical Landmark is qualified only for block64 and q/k/v head dim64"
        )
    if T % block_size:
        raise RuntimeError(
            f"logical Landmark chunk T={T} must be divisible by block={block_size}"
        )
    if T % route_tile:
        raise RuntimeError("LANDMARK_REMOTE_ROUTE_TILE must divide the physical model length")

    q, compressed_kv, k_rope, gate_score = attn._compute_q_kv_rope(x)
    kv = attn.kv_b_proj(compressed_kv).view(
        B, T, attn.n_head, attn.qk_nope_head_dim + attn.v_head_dim
    )
    k_nope, v = kv.split([attn.qk_nope_head_dim, attn.v_head_dim], dim=-1)
    q_packed, k_packed, _ = attn._pack_qk(q, k_nope, k_rope, 0, T)
    q_heads = q_packed.transpose(1, 2).contiguous()
    current_k = k_packed.transpose(1, 2).contiguous()
    current_v = v.transpose(1, 2).contiguous()
    scale = 1.0 / math.sqrt(attn.q_head_dim)

    prefix_compressed_kv = None
    prefix_k_rope = None
    if memory is None:
        y_heads = exact_landmark_attention(
            q_heads, current_k, current_v, block_size=block_size, backend=backend,
        )
    else:
        prefix_compressed_kv = memory.get("compressed_kv")
        prefix_k_rope = memory.get("k_rope")
        if prefix_compressed_kv is None or prefix_k_rope is None:
            raise RuntimeError("sparse logical MLA memory requires compressed_kv and k_rope")
        if prefix_compressed_kv.ndim != 3 or prefix_k_rope.ndim != 4:
            raise RuntimeError("sparse logical MLA memory rank changed")
        if prefix_compressed_kv.size(0) != B or prefix_k_rope.size(0) != B:
            raise RuntimeError("sparse logical MLA memory batch geometry changed")
        if prefix_compressed_kv.size(1) != prefix_k_rope.size(1):
            raise RuntimeError("sparse logical MLA latent/RoPE history length mismatch")
        if prefix_compressed_kv.size(1) % block_size:
            raise RuntimeError("sparse logical MLA history must be Landmark-block aligned")
        num_remote_blocks = prefix_compressed_kv.size(1) // block_size
        if remote_top_m > num_remote_blocks:
            raise RuntimeError(
                f"LANDMARK_REMOTE_TOP_M={remote_top_m} exceeds "
                f"available remote blocks={num_remote_blocks}"
            )

        if hisa:
            from ..landmark.hisa_training import build_hisa_routes, hisa_remote_attention
            with torch.no_grad():
                prefix_k, prefix_v = _expand_detached_mla_prefix_from_weight(
                    prefix_compressed_kv.detach(), prefix_k_rope.detach(),
                    attn.kv_b_proj.weight.detach(), n_head=attn.n_head,
                    qk_nope_head_dim=attn.qk_nope_head_dim, v_head_dim=attn.v_head_dim,
                )
                route_ids, selected = build_hisa_routes(
                    q_heads, prefix_k, block_size=block_size,
                    block_top_m=block_top_m,
                    token_top_k=token_top_k, route_tile=route_tile,
                    query_chunk=route_query_chunk,
                )
            y_heads = hisa_remote_attention(
                q_heads, current_k, current_v, prefix_k, prefix_v, route_ids, selected,
                route_tile=route_tile, block_size=block_size,
                scale=scale,
                prefix_compressed_kv=prefix_compressed_kv,
                prefix_k_rope=prefix_k_rope,
                prefix_weight=attn.kv_b_proj.weight,
            )
        else:
            route_ids = _build_causal_tile_remote_routes_cuda(
                q_heads,
                prefix_compressed_kv,
                prefix_k_rope,
                attn.kv_b_proj.weight,
                n_head=attn.n_head,
                qk_nope_head_dim=attn.qk_nope_head_dim,
                v_head_dim=attn.v_head_dim,
                block_size=block_size,
                top_m=remote_top_m,
                route_tile=route_tile,
                query_chunk=route_query_chunk,
            )
            y_heads = _SparseRemoteLogicalLandmarkAttention.apply(
                q_heads,
                current_k,
                current_v,
                prefix_compressed_kv,
                prefix_k_rope,
                attn.kv_b_proj.weight,
                route_ids,
                attn.n_head,
                attn.qk_nope_head_dim,
                attn.v_head_dim,
                block_size,
                route_tile,
                scale,
            )

    new_memory = _retain_detached_compressed_mla_tail(
        prefix_compressed_kv,
        prefix_k_rope,
        compressed_kv,
        k_rope,
        max_history_tokens=int(max_history_tokens),
    )
    y = attn._project_gated_output(y_heads.transpose(1, 2), gate_score)
    return y, new_memory
