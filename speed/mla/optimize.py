"""MLA optimization installer: imports native parameters/functions and installs CUDA/Triton/Landmark."""

from __future__ import annotations

import math
import os
import types
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from speed.common import retain_detached_kv_tail
from speed.rmsnorm import install_rmsnorm_optimizations

from .backends import FLASH_ATTN_IMPORT_ERROR, USE_FLASH_ATTN, flash_attn_func
from .fused_pipeline import (
    get_mla_pipeline_stats,
    run_fused_mla_forward,
    run_fused_mla_logical_chunk,
)
from .gating import project_gated_output
from .native import NativeMLASelfAttention, logical_linear_weight
from .pack import fused_mla_pack_k, fused_mla_pack_qk_rope, fused_mla_pack_qkv_heads
from .rope import apply_rope_triton
from .sparse_landmark import (
    _SparseRemoteLogicalLandmarkAttention,
    _build_causal_tile_remote_routes_cuda,
    _effective_remote_top_m,
    _expand_detached_mla_prefix_from_weight,
    _hisa_token_prune_active,
    _retain_detached_compressed_mla_tail,
)


def resolve_mla_recompute_prefix(
    policy: str = "auto",
    device: torch.device | None = None,
    *,
    prefix_bytes: int | None = None,
    n_mla_layers: int = 1,
) -> bool:
    """Resolve whether backward should recompute detached MLA prefix expansion.

    When ``prefix_bytes`` is supplied, ``auto`` caches expanded ``(prefix_k, prefix_v)``
    whenever ``n_mla_layers * prefix_bytes <= 5%`` of device VRAM on >=20 GiB GPUs
    (e.g. L4 22G at 8L@16K uses only 80 MiB = 0.35% VRAM; H100 80G at 32L@64K uses
    1.92 GiB = 2.4% VRAM), while still recomputing on tight footprints (RTX 5090 32G
    at 32L@64K where 1.92 GiB > 5% VRAM = 1.60 GiB, or T4 16G).
    """
    p = str(policy or "auto").strip().lower()
    if p in ("1", "true", "yes"):
        return True
    if p in ("0", "false", "no"):
        return False
    if p != "auto":
        raise RuntimeError(f"MLA_RECOMPUTE_PREFIX must be auto|0|1, got {policy!r}")
    if device is not None and device.type == "cuda" and torch.cuda.is_available():
        total_mem = int(torch.cuda.get_device_properties(device).total_memory)
        if total_mem >= (40 << 30):
            return False
        if prefix_bytes is not None and total_mem >= (20 << 30):
            total_prefix = max(1, int(n_mla_layers)) * int(prefix_bytes)
            return total_prefix > int(0.05 * total_mem)
        return True
    return True


def _opt_apply_rope(self: NativeMLASelfAttention, x, cos, sin):
    return apply_rope_triton(x, cos, sin)


def _opt_pack_qk(self: NativeMLASelfAttention, q, k_nope, k_rope, start_pos, T):
    can_fuse = (
        self.fuse_qkv_rope_pack
        and q.is_cuda
        and q.dtype in (torch.float16, torch.bfloat16, torch.float32)
    )
    if not can_fuse:
        return self._pack_qk_reference(q, k_nope, k_rope, start_pos, T)
    if self.use_nope:
        return q.contiguous(), fused_mla_pack_k(k_nope, k_rope), k_rope
    cos, sin = self._rope_cos_sin(q, start_pos=start_pos, T=T)
    return fused_mla_pack_qk_rope(q, k_nope, k_rope, cos, sin)


def _opt_pack_qkv_heads(self: NativeMLASelfAttention, q, kv_proj, k_rope, B, T):
    if (
        self.fuse_qkv_rope_pack
        and q.is_cuda
        and self.use_nope
        and self.q_head_dim == self.v_head_dim
    ):
        return fused_mla_pack_qkv_heads(
            q, kv_proj, k_rope, self.n_head, self.qk_nope_head_dim, self.v_head_dim
        )
    return NativeMLASelfAttention._pack_qkv_heads(self, q, kv_proj, k_rope, B, T)


def _opt_project_gated_output(self: NativeMLASelfAttention, y, gate_score):
    return project_gated_output(
        y,
        gate_score,
        self.o_proj,
        fuse_gate_o_proj=self.fuse_gate_o_proj,
        n_head=self.n_head,
        v_head_dim=self.v_head_dim,
        granularity=self.gated_attention_granularity,
        head_specific=self.gated_attention_head_specific,
        activation=self.gated_attention_activation,
    )


def _opt_sdpa_core(self: NativeMLASelfAttention, q_packed, k_packed, v, *, is_causal=True):
    if self.landmark_enabled:
        from speed.landmark.api import exact_landmark_attention

        if not is_causal:
            raise RuntimeError("Landmark MLA production path requires causal attention")
        T = q_packed.size(1)
        if T % self.landmark_block_size:
            raise RuntimeError(
                f"Landmark MLA requires full blocks: T={T}, block={self.landmark_block_size}"
            )
        return exact_landmark_attention(
            q_packed.transpose(1, 2).contiguous(),
            k_packed.transpose(1, 2).contiguous(),
            v.transpose(1, 2).contiguous(),
            block_size=self.landmark_block_size,
            backend=self.landmark_backend,
        ).transpose(1, 2)

    can_use_flash = (
        self.attention_backend in ("flash", "auto")
        and USE_FLASH_ATTN
        and q_packed.is_cuda
        and q_packed.dtype in (torch.float16, torch.bfloat16)
        and self.flash_supported_shape
    )
    if can_use_flash:
        return flash_attn_func(
            q_packed,
            k_packed,
            v if v.stride(-1) == 1 else v.contiguous(),
            dropout_p=0.0,
            causal=is_causal,
        )
    if self.attention_backend == "flash":
        reason = []
        if not USE_FLASH_ATTN:
            reason.append(f"flash-attn import failed: {FLASH_ATTN_IMPORT_ERROR}")
        if not q_packed.is_cuda:
            reason.append("input is not CUDA")
        if q_packed.dtype not in (torch.float16, torch.bfloat16):
            reason.append(f"dtype={q_packed.dtype} is not fp16/bf16")
        if not self.flash_supported_shape:
            reason.append(
                f"flash-attn requires MLA_V_HEAD_DIM == q_head_dim "
                f"({self.v_head_dim} != {self.q_head_dim})"
            )
        raise RuntimeError(
            "MLA_ATTENTION_BACKEND=flash requested but unavailable: " + "; ".join(reason)
        )
    return F.scaled_dot_product_attention(
        q_packed.transpose(1, 2),
        k_packed.transpose(1, 2),
        v.transpose(1, 2),
        is_causal=is_causal,
    ).transpose(1, 2)


def _opt_logical_chunk_attention(
    self: NativeMLASelfAttention,
    q_heads,
    current_k,
    current_v,
    compressed_kv,
    k_rope,
    memory,
    max_history_tokens: int,
):
    from speed.landmark.api import exact_landmark_attention

    B, _, T, _ = q_heads.shape
    if self.remote_top_m == 0:
        if memory is None:
            all_k = current_k
            all_v = current_v
        else:
            prefix_k = memory.get("k")
            prefix_v = memory.get("v")
            if prefix_k is None or prefix_v is None:
                raise RuntimeError("exact logical MLA memory requires both k and v")
            if prefix_k.shape[:2] != current_k.shape[:2] or prefix_v.shape[:2] != current_v.shape[:2]:
                raise RuntimeError("logical MLA memory batch/head geometry changed")
            if prefix_k.size(-2) % self.landmark_block_size:
                raise RuntimeError("logical MLA history must be Landmark-block aligned")
            all_k = torch.cat((prefix_k, current_k), dim=-2).contiguous()
            all_v = torch.cat((prefix_v, current_v), dim=-2).contiguous()
        y_heads = exact_landmark_attention(
            q_heads,
            all_k,
            all_v,
            block_size=self.landmark_block_size,
            backend=self.landmark_backend,
        )
        new_memory = retain_detached_kv_tail(
            all_k, all_v, max_history_tokens=int(max_history_tokens)
        )
        return y_heads, new_memory

    if os.environ.get("LANDMARK_BWD_IMPL", "split") != "split":
        raise RuntimeError("sparse logical Landmark requires LANDMARK_BWD_IMPL=split")
    if self.landmark_backend != "triton":
        raise RuntimeError("sparse logical Landmark requires LANDMARK_BACKEND=triton")
    if self.landmark_block_size != 64 or self.q_head_dim != 64 or self.v_head_dim != 64:
        raise RuntimeError(
            "sparse logical Landmark is qualified only for block64 and q/k/v head dim64"
        )
    if T % self.remote_route_tile:
        raise RuntimeError(
            "LANDMARK_REMOTE_ROUTE_TILE must divide the physical model length"
        )

    prefix_compressed_kv = None
    prefix_k_rope = None
    _prefix_bytes = None
    if memory is not None and memory.get("compressed_kv") is not None:
        _prefix_bytes = 2 * B * self.n_head * memory["compressed_kv"].size(1) * self.q_head_dim * 2
    recompute_prefix = resolve_mla_recompute_prefix(
        getattr(self, "recompute_prefix_policy", "auto"),
        device=q_heads.device,
        prefix_bytes=_prefix_bytes,
        n_mla_layers=int(getattr(self, "_total_mla_layers", 1)),
    )

    if memory is None:
        y_heads = exact_landmark_attention(
            q_heads,
            current_k,
            current_v,
            block_size=self.landmark_block_size,
            backend=self.landmark_backend,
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
        if prefix_compressed_kv.size(1) % self.landmark_block_size:
            raise RuntimeError("sparse logical MLA history must be Landmark-block aligned")
        num_remote_blocks = prefix_compressed_kv.size(1) // self.landmark_block_size
        effective_top_m = _effective_remote_top_m(
            self.hisa_enabled, self.hisa_block_top_m, self.remote_top_m
        )
        if effective_top_m > num_remote_blocks:
            raise RuntimeError(
                f"effective remote top_m={effective_top_m} exceeds "
                f"available remote blocks={num_remote_blocks}"
            )
        use_hisa_token_prune = _hisa_token_prune_active(
            self.hisa_enabled,
            self.hisa_block_top_m,
            self.hisa_token_top_k,
            self.landmark_block_size,
        )
        kv_b_w = logical_linear_weight(self.kv_b_proj)
        if use_hisa_token_prune:
            from speed.landmark.hisa_training import build_hisa_routes, hisa_remote_attention

            with torch.no_grad():
                prefix_k, prefix_v = _expand_detached_mla_prefix_from_weight(
                    prefix_compressed_kv.detach(),
                    prefix_k_rope.detach(),
                    kv_b_w.detach(),
                    n_head=self.n_head,
                    qk_nope_head_dim=self.qk_nope_head_dim,
                    v_head_dim=self.v_head_dim,
                )
                route_ids, selected = build_hisa_routes(
                    q_heads,
                    prefix_k,
                    block_size=self.landmark_block_size,
                    block_top_m=self.hisa_block_top_m,
                    token_top_k=self.hisa_token_top_k,
                    route_tile=self.remote_route_tile,
                    query_chunk=self.remote_route_query_chunk,
                    prefix_compressed_kv=prefix_compressed_kv.detach(),
                    prefix_k_rope=prefix_k_rope.detach(),
                    kv_b_weight=kv_b_w.detach(),
                    qk_nope_head_dim=self.qk_nope_head_dim,
                    v_head_dim=self.v_head_dim,
                )
            y_heads = hisa_remote_attention(
                q_heads,
                current_k,
                current_v,
                prefix_k,
                prefix_v,
                route_ids,
                selected,
                route_tile=self.remote_route_tile,
                block_size=self.landmark_block_size,
                scale=1.0 / math.sqrt(self.q_head_dim),
                prefix_compressed_kv=prefix_compressed_kv if recompute_prefix else None,
                prefix_k_rope=prefix_k_rope if recompute_prefix else None,
                prefix_weight=kv_b_w if recompute_prefix else None,
            )
        else:
            route_ids = _build_causal_tile_remote_routes_cuda(
                q_heads,
                prefix_compressed_kv,
                prefix_k_rope,
                kv_b_w,
                n_head=self.n_head,
                qk_nope_head_dim=self.qk_nope_head_dim,
                v_head_dim=self.v_head_dim,
                block_size=self.landmark_block_size,
                top_m=effective_top_m,
                route_tile=self.remote_route_tile,
                query_chunk=self.remote_route_query_chunk,
            )
            y_heads = _SparseRemoteLogicalLandmarkAttention.apply(
                q_heads,
                current_k,
                current_v,
                prefix_compressed_kv,
                prefix_k_rope,
                kv_b_w,
                route_ids,
                self.n_head,
                self.qk_nope_head_dim,
                self.v_head_dim,
                self.landmark_block_size,
                self.remote_route_tile,
                1.0 / math.sqrt(self.q_head_dim),
                recompute_prefix,
            )

    new_memory = _retain_detached_compressed_mla_tail(
        prefix_compressed_kv,
        prefix_k_rope,
        compressed_kv,
        k_rope,
        max_history_tokens=int(max_history_tokens),
    )
    return y_heads, new_memory


def _opt_unified_forward(self: NativeMLASelfAttention, x):
    from speed.landmark.mla_unified import unified_forward

    return unified_forward(self, x)


def _opt_unified_logical(self: NativeMLASelfAttention, x, memory=None, max_history_tokens=0):
    from speed.landmark.mla_unified import unified_logical

    return unified_logical(self, x, memory, max_history_tokens)


def _opt_fused_pipeline_forward(self: NativeMLASelfAttention, x):
    return run_fused_mla_forward(self, x)


def _opt_fused_pipeline_logical(self: NativeMLASelfAttention, x, memory=None, max_history_tokens=0):
    return run_fused_mla_logical_chunk(self, x, memory=memory, max_history_tokens=max_history_tokens)


def _iter_mla_with_blocks(root: nn.Module) -> list[tuple[nn.Module | None, NativeMLASelfAttention]]:
    if isinstance(root, NativeMLASelfAttention):
        return [(None, root)]
    found: list[tuple[nn.Module | None, NativeMLASelfAttention]] = []
    seen: set[int] = set()
    for _, mod in root.named_modules():
        attn = getattr(mod, "attn", None)
        if isinstance(attn, NativeMLASelfAttention) and id(attn) not in seen:
            seen.add(id(attn))
            found.append((mod, attn))
    for _, mod in root.named_modules():
        if isinstance(mod, NativeMLASelfAttention) and id(mod) not in seen:
            seen.add(id(mod))
            found.append((None, mod))
    return found


def _resolve_mla_fuse_in_norm() -> bool:
    raw = os.environ.get("MLA_FUSE_IN_NORM", "auto").strip().lower()
    if raw in ("auto", "1"):
        return True
    if raw == "0":
        return False
    raise RuntimeError(f"MLA_FUSE_IN_NORM must be auto|0|1, got {raw!r}")


def install_mla_optimizations(root: nn.Module, config: Any) -> dict[str, Any]:
    """Install RMSNorm, Triton RoPE/Pack/Gate, FlashAttn/Landmark/HISA/Unified onto native MLA."""
    pairs = _iter_mla_with_blocks(root)
    if not pairs:
        return {
            "mla_layers": 0,
            "rmsnorm_upgraded": 0,
            "unified": False,
            "fused_pipeline": False,
            "fused_in_norm": 0,
        }

    if bool(getattr(config, "hisa_enabled", False)):
        from speed.landmark.hisa_training import validate_hisa_config

        validate_hisa_config(config)

    fuse_rmsnorm = bool(getattr(config, "fuse_rmsnorm", True))
    recompute_policy = str(getattr(config, "mla_recompute_prefix", "auto")).lower()
    use_unified = os.environ.get("LANDMARK_MLA_UNIFIED", "0") == "1"
    use_fused_pipeline = (not use_unified) and (os.environ.get("MLA_FUSED_PIPELINE", "1") == "1")
    want_fuse_in_norm = use_fused_pipeline and _resolve_mla_fuse_in_norm()

    rmsnorm_upgraded = 0
    fused_in_norm = 0
    for block, attn in pairs:
        rmsnorm_upgraded += install_rmsnorm_optimizations(attn, fuse_rmsnorm=fuse_rmsnorm)
        attn.recompute_prefix_policy = recompute_policy
        attn._total_mla_layers = len(pairs)
        attn._apply_rope = types.MethodType(_opt_apply_rope, attn)
        attn._pack_qk = types.MethodType(_opt_pack_qk, attn)
        attn._pack_qkv_heads = types.MethodType(_opt_pack_qkv_heads, attn)
        attn._project_gated_output = types.MethodType(_opt_project_gated_output, attn)
        attn._sdpa_core = types.MethodType(_opt_sdpa_core, attn)
        attn._logical_chunk_attention = types.MethodType(_opt_logical_chunk_attention, attn)
        if use_unified:
            attn.forward = types.MethodType(_opt_unified_forward, attn)
            attn.forward_logical_chunk = types.MethodType(_opt_unified_logical, attn)
        elif use_fused_pipeline:
            attn.forward = types.MethodType(_opt_fused_pipeline_forward, attn)
            attn.forward_logical_chunk = types.MethodType(_opt_fused_pipeline_logical, attn)

        if want_fuse_in_norm and block is not None and not bool(getattr(block, "is_mtp_block", False)):
            ln_1 = getattr(block, "ln_1", None)
            can_fuse_norm = (
                attn.landmark_enabled
                and attn.use_nope
                and attn.q_rank > 0
                and ln_1 is not None
                and not isinstance(ln_1, nn.Identity)
                and hasattr(ln_1, "weight")
                and hasattr(ln_1, "eps")
                and not bool(getattr(ln_1, "zero_centered_gamma", False))
            )
            if can_fuse_norm:
                # 1-tuple holder avoids registering block.ln_1 as a duplicate submodule (state_dict invariant!)
                attn._in_norm_holder = (ln_1,)
                block.attn_fuses_norm = True
                fused_in_norm += 1
        elif block is not None and getattr(attn, "_in_norm_holder", None) is not None:
            attn._in_norm_holder = None
            block.attn_fuses_norm = False

    return {
        "mla_layers": len(pairs),
        "rmsnorm_upgraded": rmsnorm_upgraded,
        "unified": use_unified,
        "fused_pipeline": use_fused_pipeline,
        "recompute_prefix_policy": recompute_policy,
        "fused_in_norm": fused_in_norm,
    }
