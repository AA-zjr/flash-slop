"""Pure PyTorch MLA canonical parameter schema and reference function pool.

Zero dependency on Triton, FlashAttention, Transformer Engine, FP8, or CUDA
Landmark kernels. Optimizations live in ``speed.mla.optimize`` and sibling
kernel modules, importing parameters and reference functions from here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from speed.common import (
    resolve_inference_dtype as _resolve_inference_dtype,
    retain_detached_kv_tail,
    validate_cache_capacity as _validate_cache_capacity,
)
from speed.rmsnorm.native import NativeRMSNorm


# ===========================================================================
# Pure PyTorch MLA G1 SDPA-output gate & RoPE / Pack function pool
# ===========================================================================


@dataclass(frozen=True)
class MLAGateConfig:
    """Validated configuration for MLA G1 SDPA-output gated attention."""

    enabled: bool = True
    position: str = "sdpa"
    granularity: str = "elementwise"
    head_specific: bool = True
    activation: str = "sigmoid"


def normalize_gated_attention_config(
    *,
    enabled: bool = True,
    position: str = "sdpa",
    granularity: str = "elementwise",
    head_specific: bool = True,
    activation: str = "sigmoid",
) -> MLAGateConfig:
    pos = str(position).lower()
    gran = str(granularity).lower()
    act = str(activation).lower()
    if gran in ("element", "element-wise", "element_wise"):
        gran = "elementwise"
    if gran in ("head", "head-wise", "head_wise"):
        gran = "headwise"
    if act in ("ns-sigmoid", "nonsparse_sigmoid", "non_sparse_sigmoid"):
        act = "ns_sigmoid"
    if pos != "sdpa":
        raise RuntimeError(
            "GATED_ATTENTION implements the paper's G1 SDPA-output gate; position must be 'sdpa'"
        )
    if gran not in ("elementwise", "headwise"):
        raise RuntimeError(
            "GATED_ATTENTION_GRANULARITY must be one of: elementwise, headwise"
        )
    if act not in ("sigmoid", "ns_sigmoid"):
        raise RuntimeError(
            "GATED_ATTENTION_ACTIVATION must be one of: sigmoid, ns_sigmoid"
        )
    return MLAGateConfig(
        enabled=bool(enabled),
        position=pos,
        granularity=gran,
        head_specific=bool(head_specific),
        activation=act,
    )


def compute_sdpa_output_gate_dim(
    enabled: bool,
    granularity: str,
    head_specific: bool,
    n_head: int,
    v_head_dim: int,
) -> int:
    if not enabled:
        return 0
    if granularity == "headwise":
        return int(n_head) if head_specific else 1
    return int(n_head) * int(v_head_dim) if head_specific else int(v_head_dim)


def shape_sdpa_output_gate_score(
    gate_score,
    B: int,
    T: int,
    *,
    granularity: str,
    head_specific: bool,
    n_head: int,
    v_head_dim: int,
):
    if gate_score is None:
        return None
    if granularity == "headwise":
        if head_specific:
            return gate_score.view(B, T, n_head, 1)
        return gate_score.view(B, T, 1, 1)
    if head_specific:
        return gate_score.view(B, T, n_head, v_head_dim)
    return gate_score.view(B, T, 1, v_head_dim)


def activate_sdpa_output_gate(gate_score, activation: str, dtype):
    if gate_score is None:
        return None
    if activation == "sigmoid":
        return torch.sigmoid(gate_score).to(dtype=dtype)
    if activation == "ns_sigmoid":
        return (0.5 + 0.5 * torch.sigmoid(gate_score)).to(dtype=dtype)
    raise RuntimeError(f"Unsupported GATED_ATTENTION_ACTIVATION={activation!r}")


def apply_sdpa_output_gate(
    y,
    gate_score,
    *,
    n_head: int,
    v_head_dim: int,
    activation: str,
):
    if gate_score is None:
        return y
    B, T, H, D = y.shape
    if H != n_head or D != v_head_dim:
        raise RuntimeError(
            f"SDPA gate expected y [B,T,{n_head},{v_head_dim}], got {tuple(y.shape)}"
        )
    if gate_score.shape[:-1] != (B, T, H) and gate_score.shape[:-1] != (B, T, 1):
        raise RuntimeError(
            f"Bad SDPA gate shape {tuple(gate_score.shape)} for y {tuple(y.shape)}"
        )
    if gate_score.size(-1) not in (1, D):
        raise RuntimeError(
            f"Bad SDPA gate last dim {gate_score.size(-1)}; expected 1 or {D}"
        )
    gate = activate_sdpa_output_gate(gate_score, activation, y.dtype)
    return y * gate


def apply_rope_ref(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Pure PyTorch RoPE matching TritonRoPEFunc half-split layout."""
    d_half = x.size(-1) // 2
    x1 = x[..., :d_half]
    x2 = x[..., d_half:]
    c = cos.view(1, x.size(1), 1, d_half)
    s = sin.view(1, x.size(1), 1, d_half)
    return torch.cat((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1)


def pack_qk_ref(
    q: torch.Tensor,
    k_nope: torch.Tensor,
    k_rope: torch.Tensor,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    *,
    use_nope: bool,
    n_head: int,
    qk_nope_head_dim: int,
    qk_rope_head_dim: int,
    rope_fn=apply_rope_ref,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T = q.size(0), q.size(1)
    if use_nope:
        q_packed = q.contiguous()
        k_packed = torch.cat(
            (k_nope, k_rope.expand(B, T, n_head, qk_rope_head_dim)),
            dim=-1,
        ).contiguous()
        return q_packed, k_packed, k_rope
    assert cos is not None and sin is not None
    q_nope, q_rope = q.split([qk_nope_head_dim, qk_rope_head_dim], dim=-1)
    q_rope = rope_fn(q_rope, cos, sin)
    k_rope_rot = rope_fn(k_rope, cos, sin)
    q_packed = torch.cat((q_nope, q_rope), dim=-1).contiguous()
    k_packed = torch.cat(
        (k_nope, k_rope_rot.expand(B, T, n_head, qk_rope_head_dim)),
        dim=-1,
    ).contiguous()
    return q_packed, k_packed, k_rope_rot


def logical_linear_weight(mod: nn.Module) -> torch.Tensor:
    """Return unpadded logical weight rows for both nn.Linear and PaddedTEManagedLinear."""
    logical_out = getattr(mod, "logical_out_features", None)
    if logical_out is not None:
        return mod.weight[: int(logical_out)]
    return mod.weight


_logical_linear_weight = logical_linear_weight


class NativeMLASelfAttention(nn.Module):
    """Canonical pure-PyTorch Multi-Head Latent Attention (MLA).

    Holds authoritative parameters and pure-PyTorch math. Accelerated backends
    (TE/Triton RMSNorm, Triton RoPE/Pack, FusedGateLinear, FlashAttention2,
    Triton Landmark/HISA/Unified) are installed explicitly via
    ``speed.mla.install_mla_optimizations``.
    """

    attention_kind = "native_mla"

    def __init__(self, config: Any, layer_idx: int | None = None, *, rmsnorm_cls: Any = None):
        super().__init__()
        self.layer_idx = -1 if layer_idx is None else int(layer_idx)
        assert config.n_embd % config.n_head == 0, "n_embd must be divisible by n_head"
        assert config.mla_kv_rank > 0, "MLA_KV_RANK must be positive"
        assert config.mla_q_rank >= 0, "MLA_Q_RANK must be >= 0; set 0 to disable Q low-rank"
        assert config.mla_qk_rope_head_dim > 0, "MLA_QK_ROPE_HEAD_DIM must be positive for native MLA"
        assert config.mla_qk_rope_head_dim % 2 == 0, "MLA_QK_ROPE_HEAD_DIM must be even for RoPE"
        assert config.mla_qk_nope_head_dim > 0, "MLA_QK_NOPE_HEAD_DIM must be positive"
        assert config.mla_v_head_dim > 0, "MLA_V_HEAD_DIM must be positive"

        self.landmark_enabled = (
            bool(getattr(config, "landmark_enabled", False))
            and self.layer_idx >= 0
            and self.layer_idx < int(getattr(config, "n_layer", 0))
        )
        self.landmark_backend = str(getattr(config, "landmark_backend", "triton")).lower()
        self.landmark_block_size = int(getattr(config, "landmark_block_size", 64))
        self.hisa_enabled = bool(getattr(config, "hisa_enabled", False))
        self.hisa_block_top_m = int(getattr(config, "hisa_block_top_m", 32))
        self.hisa_token_top_k = int(getattr(config, "hisa_token_top_k", 0))
        self.remote_top_m = int(getattr(config, "landmark_remote_top_m", 32))
        self.remote_route_tile = int(getattr(config, "landmark_remote_route_tile", 64))
        self.remote_route_query_chunk = int(
            getattr(config, "landmark_remote_route_query_chunk", 2048)
        )
        if self.remote_top_m not in (0, 16, 32, 64):
            raise RuntimeError("LANDMARK_REMOTE_TOP_M must be one of: 0, 16, 32, 64")
        if self.remote_route_tile not in (16, 32, 64):
            raise RuntimeError("LANDMARK_REMOTE_ROUTE_TILE must be one of: 16, 32, 64")
        if self.remote_route_query_chunk <= 0:
            raise RuntimeError("LANDMARK_REMOTE_ROUTE_QUERY_CHUNK must be positive")

        self.n_head = config.n_head
        self.qk_nope_head_dim = int(config.mla_qk_nope_head_dim)
        self.qk_rope_head_dim = int(config.mla_qk_rope_head_dim)
        self.q_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        self.v_head_dim = int(config.mla_v_head_dim)
        self.kv_rank = int(config.mla_kv_rank)
        self.q_rank = int(config.mla_q_rank)

        self.q_size = self.n_head * self.q_head_dim
        self.v_size = self.n_head * self.v_head_dim
        self.kv_b_size = self.n_head * (self.qk_nope_head_dim + self.v_head_dim)
        self.use_nope = bool(getattr(config, "mla_use_nope", False))
        self.attention_backend = str(getattr(config, "mla_attention_backend", "flash")).lower()
        if self.attention_backend not in ("flash", "sdpa", "auto"):
            raise RuntimeError("MLA_ATTENTION_BACKEND must be one of: flash, sdpa, auto")
        self.flash_supported_shape = self.q_head_dim == self.v_head_dim
        if self.landmark_enabled and self.q_head_dim != self.v_head_dim:
            raise RuntimeError(
                "Exact Landmark MLA requires q/k/value head dimensions to match "
                f"({self.q_head_dim} != {self.v_head_dim})"
            )
        if self.landmark_backend not in ("triton", "reference"):
            raise RuntimeError("LANDMARK_BACKEND must be one of: triton, reference")
        self.fuse_qkv_rope_pack = bool(getattr(config, "mla_fuse_qkv_rope_pack", True))
        self.fuse_gate_o_proj = bool(getattr(config, "mla_fuse_gate_o_proj", True))
        self.recompute_prefix_policy = str(getattr(config, "mla_recompute_prefix", "auto")).lower()

        gate_cfg = normalize_gated_attention_config(
            enabled=bool(getattr(config, "gated_attention_enabled", True)),
            position=str(getattr(config, "gated_attention_position", "sdpa")),
            granularity=str(getattr(config, "gated_attention_granularity", "elementwise")),
            head_specific=bool(getattr(config, "gated_attention_head_specific", True)),
            activation=str(getattr(config, "gated_attention_activation", "sigmoid")),
        )
        self.gated_attention_enabled = gate_cfg.enabled
        self.gated_attention_position = gate_cfg.position
        self.gated_attention_granularity = gate_cfg.granularity
        self.gated_attention_head_specific = gate_cfg.head_specific
        self.gated_attention_activation = gate_cfg.activation

        self.sdpa_output_gate_dim = compute_sdpa_output_gate_dim(
            self.gated_attention_enabled,
            self.gated_attention_granularity,
            self.gated_attention_head_specific,
            self.n_head,
            self.v_head_dim,
        )

        norm_cls = rmsnorm_cls if rmsnorm_cls is not None else NativeRMSNorm
        fuse_rmsnorm = bool(getattr(config, "fuse_rmsnorm", True))

        if self.q_rank > 0:
            self.qkv_a_proj = nn.Linear(
                config.n_embd,
                self.q_rank + self.kv_rank + self.qk_rope_head_dim + self.sdpa_output_gate_dim,
                bias=config.bias,
            )
            self.q_a_layernorm = norm_cls(self.q_rank, fuse_rmsnorm=fuse_rmsnorm)
            self.q_b_proj = nn.Linear(self.q_rank, self.q_size, bias=False)
            self.q_proj = None
            self.kv_a_proj_with_mqa = None
        else:
            self.qkv_a_proj = None
            self.q_a_layernorm = None
            self.q_b_proj = None
            self.q_proj = nn.Linear(
                config.n_embd, self.q_size + self.sdpa_output_gate_dim, bias=config.bias
            )
            self.kv_a_proj_with_mqa = nn.Linear(
                config.n_embd,
                self.kv_rank + self.qk_rope_head_dim,
                bias=config.bias,
            )

        self.kv_a_layernorm = norm_cls(self.kv_rank, fuse_rmsnorm=fuse_rmsnorm)
        self.kv_b_proj = nn.Linear(self.kv_rank, self.kv_b_size, bias=False)
        self.o_proj = nn.Linear(self.v_size, config.n_embd, bias=config.bias)

        inv_freq = 1.0 / (
            10000.0
            ** (torch.arange(0, self.qk_rope_head_dim, 2).float() / self.qk_rope_head_dim)
        )
        t = torch.arange(config.block_size).float()
        freqs = torch.outer(t, inv_freq)
        self.register_buffer("cos_cached", torch.cos(freqs), persistent=False)
        self.register_buffer("sin_cached", torch.sin(freqs), persistent=False)

    def _shape_sdpa_output_gate_score(self, gate_score, B, T):
        return shape_sdpa_output_gate_score(
            gate_score,
            B,
            T,
            granularity=self.gated_attention_granularity,
            head_specific=self.gated_attention_head_specific,
            n_head=self.n_head,
            v_head_dim=self.v_head_dim,
        )

    def _compute_q_kv_rope(self, x):
        B, T, _ = x.size()
        gate_score = None
        if self.q_rank > 0:
            qkv_latent = self.qkv_a_proj(x)
            if self.sdpa_output_gate_dim > 0:
                q_latent, kv_plus_rope, gate_score = qkv_latent.split(
                    [
                        self.q_rank,
                        self.kv_rank + self.qk_rope_head_dim,
                        self.sdpa_output_gate_dim,
                    ],
                    dim=-1,
                )
                gate_score = self._shape_sdpa_output_gate_score(gate_score, B, T)
            else:
                q_latent, kv_plus_rope = qkv_latent.split(
                    [self.q_rank, self.kv_rank + self.qk_rope_head_dim],
                    dim=-1,
                )
            q = self.q_b_proj(self.q_a_layernorm(q_latent))
        else:
            q = self.q_proj(x)
            if self.sdpa_output_gate_dim > 0:
                q, gate_score = q.split([self.q_size, self.sdpa_output_gate_dim], dim=-1)
                gate_score = self._shape_sdpa_output_gate_score(gate_score, B, T)
            kv_plus_rope = self.kv_a_proj_with_mqa(x)
        q = q.view(B, T, self.n_head, self.q_head_dim)
        compressed_kv, k_rope = kv_plus_rope.split(
            [self.kv_rank, self.qk_rope_head_dim], dim=-1
        )
        compressed_kv = self.kv_a_layernorm(compressed_kv)
        k_rope = k_rope.view(B, T, 1, self.qk_rope_head_dim)
        return q, compressed_kv, k_rope, gate_score

    def _compute_q(self, x):
        q, _, _, _ = self._compute_q_kv_rope(x)
        return q.split([self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)

    def _compute_compressed_kv_and_rope(self, x):
        _, compressed_kv, k_rope, _ = self._compute_q_kv_rope(x)
        return compressed_kv, k_rope

    def _rope_cos_sin(self, x, start_pos, T):
        end_pos = int(start_pos) + int(T)
        if end_pos > self.cos_cached.size(0):
            raise RuntimeError(
                f"MLA RoPE position {end_pos} exceeds block_size cache {self.cos_cached.size(0)}"
            )
        return (
            self.cos_cached[start_pos:end_pos].to(x.dtype),
            self.sin_cached[start_pos:end_pos].to(x.dtype),
        )

    def _apply_rope(self, x, cos, sin):
        return apply_rope_ref(x, cos, sin)

    def _activate_sdpa_output_gate(self, gate_score, dtype):
        return activate_sdpa_output_gate(
            gate_score, self.gated_attention_activation, dtype
        )

    def _apply_sdpa_output_gate(self, y, gate_score):
        return apply_sdpa_output_gate(
            y,
            gate_score,
            n_head=self.n_head,
            v_head_dim=self.v_head_dim,
            activation=self.gated_attention_activation,
        )

    def _pack_qk_reference(self, q, k_nope, k_rope, start_pos, T):
        cos, sin = (None, None) if self.use_nope else self._rope_cos_sin(q, start_pos=start_pos, T=T)
        return pack_qk_ref(
            q,
            k_nope,
            k_rope,
            cos,
            sin,
            use_nope=self.use_nope,
            n_head=self.n_head,
            qk_nope_head_dim=self.qk_nope_head_dim,
            qk_rope_head_dim=self.qk_rope_head_dim,
            rope_fn=self._apply_rope,
        )

    def _pack_qk(self, q, k_nope, k_rope, start_pos, T):
        return self._pack_qk_reference(q, k_nope, k_rope, start_pos, T)

    def _pack_qkv_heads(self, q, kv_proj, k_rope, B, T):
        kv = kv_proj.view(B, T, self.n_head, self.qk_nope_head_dim + self.v_head_dim)
        k_nope, v = kv.split([self.qk_nope_head_dim, self.v_head_dim], dim=-1)
        q_packed, k_packed, _ = self._pack_qk(q, k_nope, k_rope, 0, T)
        return (
            q_packed.transpose(1, 2).contiguous(),
            k_packed.transpose(1, 2).contiguous(),
            v.transpose(1, 2).contiguous(),
        )

    def _project_gated_output(self, y, gate_score):
        y = self._apply_sdpa_output_gate(y, gate_score)
        B, T, _, _ = y.shape
        return self.o_proj(y.contiguous().view(B, T, self.v_size))

    def _sdpa_core(self, q_packed, k_packed, v, *, is_causal=True):
        if self.landmark_enabled:
            from speed.landmark.reference import landmark_attention_factorized

            if not is_causal:
                raise RuntimeError("Landmark MLA path requires causal attention")
            T = q_packed.size(1)
            if T % self.landmark_block_size:
                raise RuntimeError(
                    f"Landmark MLA requires full blocks: T={T}, block={self.landmark_block_size}"
                )
            return landmark_attention_factorized(
                q_packed.transpose(1, 2).contiguous(),
                k_packed.transpose(1, 2).contiguous(),
                v.transpose(1, 2).contiguous(),
                block_size=self.landmark_block_size,
            ).transpose(1, 2)
        return F.scaled_dot_product_attention(
            q_packed.transpose(1, 2),
            k_packed.transpose(1, 2),
            v.transpose(1, 2),
            is_causal=is_causal,
        ).transpose(1, 2)

    def _expanded_attention_from_parts(
        self, q, compressed_kv, k_rope, gate_score=None, start_pos=0, is_causal=True
    ):
        B, T, _, _ = q.size()
        kv = self.kv_b_proj(compressed_kv).view(
            B, T, self.n_head, self.qk_nope_head_dim + self.v_head_dim
        )
        k_nope, v = kv.split([self.qk_nope_head_dim, self.v_head_dim], dim=-1)
        q_packed, k_packed, k_rope_rot = self._pack_qk(q, k_nope, k_rope, start_pos, T)
        y = self._sdpa_core(q_packed, k_packed, v, is_causal=is_causal)
        return self._project_gated_output(y, gate_score), k_rope_rot

    def _logical_chunk_attention(
        self,
        q_heads,
        current_k,
        current_v,
        compressed_kv,
        k_rope,
        memory,
        max_history_tokens: int,
    ):
        from speed.landmark.reference import landmark_attention_factorized

        if memory is None:
            all_k = current_k
            all_v = current_v
        else:
            prefix_k = memory.get("k")
            prefix_v = memory.get("v")
            if prefix_k is None or prefix_v is None:
                c_kv = memory.get("compressed_kv")
                k_rp = memory.get("k_rope")
                if c_kv is None or k_rp is None:
                    raise RuntimeError("exact logical MLA memory requires both k and v")
                with torch.no_grad():
                    b_p, np_p = int(c_kv.size(0)), int(c_kv.size(1))
                    kv_p = self.kv_b_proj(c_kv.to(dtype=current_k.dtype)).view(
                        b_p, np_p, self.n_head, self.qk_nope_head_dim + self.v_head_dim
                    )
                    k_nope_p, v_p = kv_p.split(
                        [self.qk_nope_head_dim, self.v_head_dim], dim=-1
                    )
                    k_rp_4d = k_rp.unsqueeze(2) if k_rp.ndim == 3 else k_rp
                    k_rope_p = k_rp_4d.to(dtype=k_nope_p.dtype).expand(
                        b_p, np_p, self.n_head, self.qk_rope_head_dim
                    )
                    prefix_k = torch.cat((k_nope_p, k_rope_p), dim=-1).transpose(1, 2).contiguous()
                    prefix_v = v_p.transpose(1, 2).contiguous()
            all_k = torch.cat((prefix_k, current_k), dim=-2).contiguous()
            all_v = torch.cat((prefix_v, current_v), dim=-2).contiguous()
        y_heads = landmark_attention_factorized(
            q_heads, all_k, all_v, block_size=self.landmark_block_size
        )
        new_memory = retain_detached_kv_tail(
            all_k, all_v, max_history_tokens=int(max_history_tokens)
        )
        return y_heads, new_memory

    def forward(self, x):
        q, compressed_kv, k_rope, gate_score = self._compute_q_kv_rope(x)
        y, _ = self._expanded_attention_from_parts(
            q,
            compressed_kv,
            k_rope,
            gate_score=gate_score,
            start_pos=0,
            is_causal=True,
        )
        return y

    def forward_logical_chunk(self, x, memory=None, max_history_tokens=0):
        if not self.landmark_enabled:
            raise RuntimeError("logical-context MLA requires Landmark Attention")
        if not self.use_nope:
            raise RuntimeError(
                "logical-context training currently requires MLA_USE_NOPE=1; "
                "remote RoPE position remapping is not yet qualified"
            )
        B, T, _ = x.size()
        if T % self.landmark_block_size:
            raise RuntimeError(
                f"logical Landmark chunk T={T} must be divisible by block={self.landmark_block_size}"
            )
        q, compressed_kv, k_rope, gate_score = self._compute_q_kv_rope(x)
        kv_proj = self.kv_b_proj(compressed_kv)
        q_heads, current_k, current_v = self._pack_qkv_heads(q, kv_proj, k_rope, B, T)
        y_heads, new_memory = self._logical_chunk_attention(
            q_heads,
            current_k,
            current_v,
            compressed_kv,
            k_rope,
            memory,
            int(max_history_tokens),
        )
        y = y_heads.transpose(1, 2)
        y = self._project_gated_output(y, gate_score)
        return y, new_memory

    def forward_prefill(self, x, max_cache_len=None, cache_dtype=None):
        B, T, _ = x.size()
        q, compressed_kv, k_rope, gate_score = self._compute_q_kv_rope(x)
        y, k_rope_rot = self._expanded_attention_from_parts(
            q,
            compressed_kv,
            k_rope,
            gate_score=gate_score,
            start_pos=0,
            is_causal=True,
        )
        max_cache_len = _validate_cache_capacity(
            max_cache_len, T, self.cos_cached.size(0), "MLA cache"
        )
        cache_dtype = (
            compressed_kv.dtype
            if cache_dtype is None
            else _resolve_inference_dtype(cache_dtype)
        )
        compressed_cache = torch.empty(
            (B, max_cache_len, self.kv_rank),
            device=compressed_kv.device,
            dtype=cache_dtype,
        )
        k_rope_cache = torch.empty(
            (B, max_cache_len, self.qk_rope_head_dim),
            device=k_rope_rot.device,
            dtype=cache_dtype,
        )
        compressed_cache[:, :T].copy_(compressed_kv.to(dtype=cache_dtype))
        k_rope_cache[:, :T].copy_(k_rope_rot.squeeze(2).to(dtype=cache_dtype))
        cache = {
            "kind": "native_mla",
            "compressed_kv": compressed_cache,
            "k_rope": k_rope_cache,
            "seq_len": int(T),
            "max_seq_len": int(max_cache_len),
            "preallocated": True,
        }
        return y, cache

    def decode_step(self, x, cache=None):
        B, T, _ = x.size()
        if T != 1:
            raise RuntimeError(f"MLA decode_step expects T=1, got T={T}")

        past_len = (
            0 if cache is None else int(cache.get("seq_len", cache["compressed_kv"].size(1)))
        )
        q, compressed_new, k_rope_new, gate_score = self._compute_q_kv_rope(x)
        q_nope, q_rope = q.split([self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)

        if self.use_nope:
            q_rope = q_rope.squeeze(1)
            k_rope_new = k_rope_new.squeeze(2)
        else:
            cos, sin = self._rope_cos_sin(x, start_pos=past_len, T=1)
            q_rope = self._apply_rope(q_rope, cos, sin).squeeze(1)
            k_rope_new = self._apply_rope(k_rope_new, cos, sin).squeeze(2)
        q_nope = q_nope.squeeze(1)

        if cache is None:
            compressed_cache = compressed_new.contiguous()
            k_rope_cache = k_rope_new.contiguous()
            new_cache = {
                "kind": "native_mla",
                "compressed_kv": compressed_cache,
                "k_rope": k_rope_cache,
                "seq_len": int(1),
                "max_seq_len": int(1),
                "preallocated": False,
            }
        elif cache.get("preallocated", False):
            max_seq_len = int(cache.get("max_seq_len", cache["compressed_kv"].size(1)))
            if past_len >= max_seq_len:
                raise RuntimeError(
                    f"MLA cache capacity exceeded: seq_len={past_len}, max_seq_len={max_seq_len}"
                )
            cache["compressed_kv"][:, past_len : past_len + 1].copy_(
                compressed_new.to(dtype=cache["compressed_kv"].dtype)
            )
            cache["k_rope"][:, past_len : past_len + 1].copy_(
                k_rope_new.to(dtype=cache["k_rope"].dtype)
            )
            cache["seq_len"] = int(past_len + 1)
            compressed_cache = cache["compressed_kv"][:, : past_len + 1]
            k_rope_cache = cache["k_rope"][:, : past_len + 1]
            new_cache = cache
        else:
            compressed_cache = torch.cat(
                [cache["compressed_kv"], compressed_new], dim=1
            ).contiguous()
            k_rope_cache = torch.cat([cache["k_rope"], k_rope_new], dim=1).contiguous()
            new_cache = {
                "kind": "native_mla",
                "compressed_kv": compressed_cache,
                "k_rope": k_rope_cache,
                "seq_len": int(past_len + 1),
                "max_seq_len": int(past_len + 1),
                "preallocated": False,
            }

        kv_b_weight = logical_linear_weight(self.kv_b_proj).view(
            self.n_head,
            self.qk_nope_head_dim + self.v_head_dim,
            self.kv_rank,
        )
        if kv_b_weight.dtype != q_nope.dtype:
            kv_b_weight = kv_b_weight.to(dtype=q_nope.dtype)
        w_k_nope = kv_b_weight[:, : self.qk_nope_head_dim, :]
        w_v = kv_b_weight[:, self.qk_nope_head_dim :, :]

        compressed_attn = (
            compressed_cache.to(dtype=q_nope.dtype)
            if compressed_cache.dtype != q_nope.dtype
            else compressed_cache
        )
        k_rope_attn = (
            k_rope_cache.to(dtype=q_rope.dtype)
            if k_rope_cache.dtype != q_rope.dtype
            else k_rope_cache
        )

        q_nope_abs = torch.matmul(
            q_nope.unsqueeze(-2),
            w_k_nope.unsqueeze(0),
        ).squeeze(-2)
        score_nope = torch.bmm(q_nope_abs, compressed_attn.transpose(1, 2))
        score_rope = torch.bmm(q_rope, k_rope_attn.transpose(1, 2))
        scores = (score_nope + score_rope) * (self.q_head_dim ** -0.5)
        att = F.softmax(scores.float(), dim=-1).to(dtype=q_nope.dtype)

        latent_ctx = torch.bmm(att, compressed_attn)
        value_ctx = torch.matmul(
            latent_ctx.unsqueeze(-2),
            w_v.transpose(1, 2).unsqueeze(0),
        ).squeeze(-2)
        if gate_score is not None:
            value_ctx = self._apply_sdpa_output_gate(
                value_ctx.unsqueeze(1), gate_score
            ).squeeze(1)
        y = self.o_proj(value_ctx.contiguous().view(B, 1, self.v_size))
        return y, new_cache
