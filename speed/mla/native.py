"""Pure PyTorch MLA canonical parameter schema and reference function pool.

Zero dependency on Triton, FlashAttention, Transformer Engine, FP8, or CUDA
Landmark kernels. Optimizations live in ``speed.mla.optimize`` and sibling
kernel modules, importing parameters and reference functions from here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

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

        umolt_enabled = bool(getattr(config, "umolt_enabled", False))
        n_layer_cfg = int(getattr(config, "n_layer", 0))
        if umolt_enabled and 0 <= self.layer_idx < n_layer_cfg:
            enc_layers = int(getattr(config, "umolt_encoder_layers", 0)) or (n_layer_cfg // 2)
            self.umolt_role = "encoder" if self.layer_idx < enc_layers else "decoder"
        else:
            self.umolt_role = "none"
        self.umolt_qk_norm = bool(getattr(config, "umolt_qk_norm", True)) and self.umolt_role != "none"

        if self.umolt_role == "decoder" and self.q_rank > 0:
            # U-MoLT Decoder cross-attention: Q+gate come from decoder residual Y^{r,d},
            # while KV comes from normalized encoder output z^r (zero extra parameters).
            self.qkv_a_proj = None
            self.q_a_proj = nn.Linear(
                config.n_embd,
                self.q_rank + self.sdpa_output_gate_dim,
                bias=config.bias,
            )
            self.q_a_layernorm = norm_cls(self.q_rank, fuse_rmsnorm=fuse_rmsnorm)
            self.q_b_proj = nn.Linear(self.q_rank, self.q_size, bias=False)
            self.q_proj = None
            self.kv_a_proj_with_mqa = nn.Linear(
                config.n_embd,
                self.kv_rank + self.qk_rope_head_dim,
                bias=config.bias,
            )
        elif self.q_rank > 0:
            self.qkv_a_proj = nn.Linear(
                config.n_embd,
                self.q_rank + self.kv_rank + self.qk_rope_head_dim + self.sdpa_output_gate_dim,
                bias=config.bias,
            )
            self.q_a_proj = None
            self.q_a_layernorm = norm_cls(self.q_rank, fuse_rmsnorm=fuse_rmsnorm)
            self.q_b_proj = nn.Linear(self.q_rank, self.q_size, bias=False)
            self.q_proj = None
            self.kv_a_proj_with_mqa = None
        else:
            self.qkv_a_proj = None
            self.q_a_proj = None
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

        if self.umolt_role == "encoder":
            # U-MoLT Encoder MoLA low-rank Memory KV projected from z^{r-1} (Eq. 4).
            self.kv_mem_a_proj = nn.Linear(
                config.n_embd,
                self.kv_rank + self.qk_rope_head_dim,
                bias=config.bias,
            )
            self.kv_mem_a_layernorm = norm_cls(self.kv_rank, fuse_rmsnorm=fuse_rmsnorm)
            self.kv_mem_b_proj = nn.Linear(self.kv_rank, self.kv_b_size, bias=False)
        else:
            self.kv_mem_a_proj = None
            self.kv_mem_a_layernorm = None
            self.kv_mem_b_proj = None

        if self.umolt_qk_norm:
            self.q_qk_norm = norm_cls(self.q_head_dim, fuse_rmsnorm=fuse_rmsnorm)
            if self.umolt_role == "encoder":
                self.k_loc_qk_norm = norm_cls(self.q_head_dim, fuse_rmsnorm=fuse_rmsnorm)
                self.k_mem_qk_norm = norm_cls(self.q_head_dim, fuse_rmsnorm=fuse_rmsnorm)
                self.k_enc_qk_norm = None
            else:
                self.k_loc_qk_norm = None
                self.k_mem_qk_norm = None
                self.k_enc_qk_norm = norm_cls(self.q_head_dim, fuse_rmsnorm=fuse_rmsnorm)
        else:
            self.q_qk_norm = None
            self.k_loc_qk_norm = None
            self.k_mem_qk_norm = None
            self.k_enc_qk_norm = None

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

    def _compute_q_kv_rope(
        self,
        x,
        *,
        skip_local_kv: bool = False,
        in_norm: nn.Module | None = None,
    ):
        B, T, _ = x.size()
        gate_score = None
        if self.q_rank > 0:
            if in_norm is not None:
                from speed.fp8.modules import fused_rmsnorm_te_linear

                qkv_latent = fused_rmsnorm_te_linear(
                    x, in_norm, self.qkv_a_proj, owner="umolt_enc_mla"
                )
            else:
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
            x_in = in_norm(x) if in_norm is not None else x
            q = self.q_proj(x_in)
            if self.sdpa_output_gate_dim > 0:
                q, gate_score = q.split([self.q_size, self.sdpa_output_gate_dim], dim=-1)
                gate_score = self._shape_sdpa_output_gate_score(gate_score, B, T)
            kv_plus_rope = None if skip_local_kv else self.kv_a_proj_with_mqa(x_in)
        q = q.view(B, T, self.n_head, self.q_head_dim)
        if skip_local_kv:
            return q, None, None, gate_score
        assert kv_plus_rope is not None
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

    def _project_gated_output(self, y, gate_score, *, do_handoff=None):
        del do_handoff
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

    # =========================================================================
    # U-MoLT-CT1 Encoder (MoLA) & Decoder (re-proj Cross-Attention) Methods
    # =========================================================================

    def _get_umolt_in_norm(self) -> nn.Module | None:
        holder = getattr(self, "_in_norm_holder", None)
        if isinstance(holder, tuple) and len(holder) == 1 and holder[0] is not None:
            return holder[0]
        return None

    def _apply_umolt_qk_norm(self, x: torch.Tensor, norm_mod: nn.Module | None) -> torch.Tensor:
        if norm_mod is None:
            return x
        if x.is_cuda and x.dtype == torch.bfloat16 and int(x.shape[-1]) == 64:
            from .mola import umolt_rmsnorm64

            fused = umolt_rmsnorm64(x, norm_mod)
            if fused is not None:
                return fused
        return norm_mod(x.contiguous())

    def _make_umolt_do_handoff(
        self, q: torch.Tensor, gate_score: torch.Tensor | None
    ) -> list[Any] | None:
        if not (
            self.training
            and torch.is_grad_enabled()
            and self.gated_attention_enabled
            and gate_score is not None
            and self.landmark_enabled
            and q.is_cuda
            and q.dtype == torch.bfloat16
            and int(q.shape[-1]) == 64
        ):
            return None
        from .sm120_fp8_attn import parse_mla_sm120_fp8_attn_env

        sm120_cfg = parse_mla_sm120_fp8_attn_env()
        do_max_val = (
            float(sm120_cfg.qkv_max_val)
            if (sm120_cfg.bwd_enabled and torch.cuda.get_device_capability(q.device) >= (12, 0))
            else 0.0
        )
        return [do_max_val, None]

    def _pack_umolt_q(self, q: torch.Tensor, start_pos: int, T: int) -> torch.Tensor:
        q_normed = self._apply_umolt_qk_norm(q, self.q_qk_norm)
        if self.use_nope:
            return q_normed.contiguous()
        cos, sin = self._rope_cos_sin(q_normed, start_pos=start_pos, T=T)
        q_nope, q_rope = q_normed.split([self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)
        q_rope = self._apply_rope(q_rope, cos, sin)
        return torch.cat((q_nope, q_rope), dim=-1).contiguous()

    def _pack_umolt_k(
        self,
        k_nope: torch.Tensor,
        k_rope: torch.Tensor,
        k_norm_mod: nn.Module | None,
        start_pos: int,
        T: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B = k_nope.size(0)
        k_cat = torch.cat(
            (k_nope, k_rope.expand(B, T, self.n_head, self.qk_rope_head_dim)),
            dim=-1,
        )
        k_normed = self._apply_umolt_qk_norm(k_cat, k_norm_mod)
        if self.use_nope:
            return k_normed.contiguous(), k_rope
        cos, sin = self._rope_cos_sin(k_normed, start_pos=start_pos, T=T)
        kn_part, kr_part = k_normed.split([self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)
        kr_part = self._apply_rope(kr_part, cos, sin)
        k_rope_rot = self._apply_rope(k_rope, cos, sin)
        return torch.cat((kn_part, kr_part), dim=-1).contiguous(), k_rope_rot

    def _pack_umolt_kv_from_proj(
        self,
        kv_proj: torch.Tensor,
        k_rope: torch.Tensor,
        k_norm_mod: nn.Module | None,
        start_pos: int,
        B: int,
        T: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        kv = kv_proj.view(B, T, self.n_head, self.qk_nope_head_dim + self.v_head_dim)
        if self.use_nope:
            from .mola import umolt_pack_kv_qknorm

            fused = umolt_pack_kv_qknorm(
                kv,
                k_rope,
                k_norm_mod,
                qk_nope_head_dim=self.qk_nope_head_dim,
                v_head_dim=self.v_head_dim,
            )
            if fused is not None:
                k_out, v_out = fused
                return k_out, v_out, k_rope
        k_nope, v = kv.split([self.qk_nope_head_dim, self.v_head_dim], dim=-1)
        k_packed, k_rope_rot = self._pack_umolt_k(
            k_nope, k_rope, k_norm_mod, start_pos=start_pos, T=T
        )
        return k_packed, v.contiguous(), k_rope_rot

    def project_umolt_local_qkv(
        self,
        x: torch.Tensor,
        *,
        start_pos: int = 0,
        skip_local_kv: bool = False,
        need_memory_bf16: bool = True,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        """Project Q, gate, and optional Local KV (k_loc, v_loc) from Encoder layer input X^{r,l}."""
        B, T, _ = x.size()
        in_norm = self._get_umolt_in_norm()
        if self.q_rank > 0:
            from speed.fp8.modules import fused_rmsnorm_te_linear

            if in_norm is not None:
                qkv_latent = fused_rmsnorm_te_linear(
                    x, in_norm, self.qkv_a_proj, owner="umolt_enc_mla"
                )
            else:
                qkv_latent = self.qkv_a_proj(x)
            gate_score = None
            if self.sdpa_output_gate_dim > 0:
                q_latent, kv_plus_rope, gate_raw = qkv_latent.split(
                    [
                        self.q_rank,
                        self.kv_rank + self.qk_rope_head_dim,
                        self.sdpa_output_gate_dim,
                    ],
                    dim=-1,
                )
                gate_score = self._shape_sdpa_output_gate_score(gate_raw, B, T)
            else:
                q_latent, kv_plus_rope = qkv_latent.split(
                    [self.q_rank, self.kv_rank + self.qk_rope_head_dim],
                    dim=-1,
                )
            q_raw = fused_rmsnorm_te_linear(
                q_latent,
                self.q_a_layernorm,
                self.q_b_proj,
                owner="umolt_enc_qb",
                allow_residual_passthrough=False,
            ).view(B, T, self.n_head, self.q_head_dim)
            q_packed = self._pack_umolt_q(q_raw, start_pos=start_pos, T=T)
            if skip_local_kv:
                return q_packed, None, None, gate_score, None, None
            kv_latent, k_rope = kv_plus_rope.split(
                [self.kv_rank, self.qk_rope_head_dim], dim=-1
            )
            k_rope = k_rope.view(B, T, 1, self.qk_rope_head_dim)
            if need_memory_bf16:
                kv_proj, compressed_kv = fused_rmsnorm_te_linear(
                    kv_latent,
                    self.kv_a_layernorm,
                    self.kv_b_proj,
                    owner="umolt_enc_kvb",
                    allow_residual_passthrough=False,
                    return_norm_bf16=True,
                )
            else:
                kv_proj = fused_rmsnorm_te_linear(
                    kv_latent,
                    self.kv_a_layernorm,
                    self.kv_b_proj,
                    owner="umolt_enc_kvb",
                    allow_residual_passthrough=False,
                    return_norm_bf16=False,
                )
                compressed_kv = None
            k_loc, v_loc, k_rope_rot = self._pack_umolt_kv_from_proj(
                kv_proj, k_rope, self.k_loc_qk_norm, start_pos=start_pos, B=B, T=T
            )
            return q_packed, k_loc, v_loc, gate_score, compressed_kv, k_rope_rot

        q_raw, compressed_kv, k_rope, gate_score = self._compute_q_kv_rope(
            x, skip_local_kv=skip_local_kv, in_norm=in_norm
        )
        q_packed = self._pack_umolt_q(q_raw, start_pos=start_pos, T=T)
        if skip_local_kv:
            return q_packed, None, None, gate_score, None, None
        assert compressed_kv is not None and k_rope is not None
        kv_proj = self.kv_b_proj(compressed_kv)
        k_loc, v_loc, k_rope_rot = self._pack_umolt_kv_from_proj(
            kv_proj, k_rope, self.k_loc_qk_norm, start_pos=start_pos, B=B, T=T
        )
        return q_packed, k_loc, v_loc, gate_score, compressed_kv, k_rope_rot

    def project_umolt_memory_kv(
        self,
        z_prev: torch.Tensor,
        *,
        start_pos: int = 0,
        need_memory_bf16: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
        """Project Encoder Memory KV (k_mem, v_mem) from preceding loop output z^{r-1}."""
        if (
            self.kv_mem_a_proj is None
            or self.kv_mem_a_layernorm is None
            or self.kv_mem_b_proj is None
        ):
            raise RuntimeError(
                f"project_umolt_memory_kv called on MLA layer {self.layer_idx} with role={self.umolt_role!r}"
            )
        from speed.fp8.modules import fused_rmsnorm_te_linear

        B, T, _ = z_prev.size()
        kv_plus_rope = self.kv_mem_a_proj(z_prev)
        kv_latent, k_rope = kv_plus_rope.split(
            [self.kv_rank, self.qk_rope_head_dim], dim=-1
        )
        k_rope = k_rope.view(B, T, 1, self.qk_rope_head_dim)
        if need_memory_bf16:
            kv_proj, compressed_mem = fused_rmsnorm_te_linear(
                kv_latent,
                self.kv_mem_a_layernorm,
                self.kv_mem_b_proj,
                owner="umolt_enc_kv_mem",
                allow_residual_passthrough=False,
                return_norm_bf16=True,
            )
        else:
            kv_proj = fused_rmsnorm_te_linear(
                kv_latent,
                self.kv_mem_a_layernorm,
                self.kv_mem_b_proj,
                owner="umolt_enc_kv_mem",
                allow_residual_passthrough=False,
                return_norm_bf16=False,
            )
            compressed_mem = None
        k_mem, v_mem, k_rope_rot = self._pack_umolt_kv_from_proj(
            kv_proj, k_rope, self.k_mem_qk_norm, start_pos=start_pos, B=B, T=T
        )
        return k_mem, v_mem, compressed_mem, k_rope_rot

    def project_umolt_decoder_q(
        self, y: torch.Tensor, *, start_pos: int = 0
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Project Decoder cross-attention Q + gate from decoder residual Y^{r,d}."""
        B, T, _ = y.size()
        in_norm = self._get_umolt_in_norm()
        gate_score = None
        if self.q_rank > 0:
            if self.q_a_proj is None or self.q_a_layernorm is None or self.q_b_proj is None:
                raise RuntimeError(
                    f"project_umolt_decoder_q requires split q_a_proj on decoder layer {self.layer_idx}"
                )
            from speed.fp8.modules import fused_rmsnorm_te_linear

            if in_norm is not None:
                q_a_out = fused_rmsnorm_te_linear(
                    y, in_norm, self.q_a_proj, owner="umolt_dec_mla"
                )
            else:
                q_a_out = self.q_a_proj(y)
            if self.sdpa_output_gate_dim > 0:
                q_latent, gate_raw = q_a_out.split(
                    [self.q_rank, self.sdpa_output_gate_dim], dim=-1
                )
                gate_score = self._shape_sdpa_output_gate_score(gate_raw, B, T)
            else:
                q_latent = q_a_out
            q_raw = fused_rmsnorm_te_linear(
                q_latent,
                self.q_a_layernorm,
                self.q_b_proj,
                owner="umolt_dec_qb",
                allow_residual_passthrough=False,
            )
        else:
            assert self.q_proj is not None
            y_in = in_norm(y) if in_norm is not None else y
            q_raw = self.q_proj(y_in)
            if self.sdpa_output_gate_dim > 0:
                q_raw, gate_raw = q_raw.split([self.q_size, self.sdpa_output_gate_dim], dim=-1)
                gate_score = self._shape_sdpa_output_gate_score(gate_raw, B, T)
        q_raw = q_raw.view(B, T, self.n_head, self.q_head_dim)
        q_packed = self._pack_umolt_q(q_raw, start_pos=start_pos, T=T)
        return q_packed, gate_score

    def project_umolt_decoder_kv(
        self,
        z_curr: torch.Tensor,
        *,
        start_pos: int = 0,
        need_memory_bf16: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
        """Project per-layer Decoder KV (k_enc, v_enc) from shared encoder output z^r."""
        if self.kv_a_proj_with_mqa is None:
            raise RuntimeError(
                f"project_umolt_decoder_kv requires kv_a_proj_with_mqa on decoder layer {self.layer_idx}"
            )
        from speed.fp8.modules import fused_rmsnorm_te_linear

        B, T, _ = z_curr.size()
        kv_plus_rope = self.kv_a_proj_with_mqa(z_curr)
        kv_latent, k_rope = kv_plus_rope.split(
            [self.kv_rank, self.qk_rope_head_dim], dim=-1
        )
        k_rope = k_rope.view(B, T, 1, self.qk_rope_head_dim)
        if need_memory_bf16:
            kv_proj, compressed_enc = fused_rmsnorm_te_linear(
                kv_latent,
                self.kv_a_layernorm,
                self.kv_b_proj,
                owner="umolt_dec_kvb",
                allow_residual_passthrough=False,
                return_norm_bf16=True,
            )
        else:
            kv_proj = fused_rmsnorm_te_linear(
                kv_latent,
                self.kv_a_layernorm,
                self.kv_b_proj,
                owner="umolt_dec_kvb",
                allow_residual_passthrough=False,
                return_norm_bf16=False,
            )
            compressed_enc = None
        k_enc, v_enc, k_rope_rot = self._pack_umolt_kv_from_proj(
            kv_proj, k_rope, self.k_enc_qk_norm, start_pos=start_pos, B=B, T=T
        )
        return k_enc, v_enc, compressed_enc, k_rope_rot

    def _prepare_umolt_remote_prefix(
        self,
        q_packed: torch.Tensor,
        memory: dict[str, Any] | None,
        kv_b_mod: nn.Module,
        k_norm_mod: nn.Module | None,
    ) -> tuple[
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, float, int] | None,
        torch.Tensor | None,
        int,
        bool,
    ]:
        if memory is None:
            return None, None, 0, False
        pc = memory.get("compressed_kv")
        pr = memory.get("k_rope")
        if pc is None or pr is None or int(pc.size(1)) == 0:
            return None, None, 0, False
        if not self.use_nope:
            raise RuntimeError(
                "U-MoLT logical-context remote prefix requires MLA_USE_NOPE=1; "
                "remote RoPE position remapping is not qualified"
            )
        from speed.mla.config import _effective_remote_top_m
        from speed.mla.optimize import resolve_mla_recompute_prefix

        B, T, H, D = q_packed.shape
        NP = int(pc.size(1))
        w_kv_b = logical_linear_weight(kv_b_mod).detach()
        if w_kv_b.dtype != q_packed.dtype:
            w_kv_b = w_kv_b.to(dtype=q_packed.dtype)
        w_kv_b = w_kv_b.contiguous()
        pr_4d = pr.unsqueeze(2) if pr.ndim == 3 else pr
        pc_c = pc.to(dtype=q_packed.dtype).contiguous()
        pr_c = pr_4d.to(dtype=q_packed.dtype).contiguous()
        k_norm_w = (
            k_norm_mod.weight.detach().contiguous()
            if (k_norm_mod is not None and hasattr(k_norm_mod, "weight"))
            else None
        )
        k_norm_eps = float(getattr(k_norm_mod, "eps", 1e-6)) if k_norm_mod is not None else 1e-6

        with torch.no_grad():
            eff_top_m = 0
            routes = None
            active_mask = None
            if (
                self.landmark_enabled
                and q_packed.is_cuda
                and self.remote_top_m > 0
                and (NP % self.landmark_block_size) == 0
                and (T % self.landmark_block_size) == 0
            ):
                if int(self.remote_route_tile) != int(self.landmark_block_size):
                    raise RuntimeError(
                        f"U-MoLT remote routing requires LANDMARK_REMOTE_ROUTE_TILE==LANDMARK_BLOCK_SIZE "
                        f"({self.remote_route_tile} != {self.landmark_block_size})"
                    )
                eff_top_m = _effective_remote_top_m(
                    self.hisa_enabled, self.hisa_block_top_m, self.remote_top_m
                )
                num_remote_blocks = NP // self.landmark_block_size
                if eff_top_m > num_remote_blocks:
                    raise RuntimeError(
                        f"U-MoLT effective remote top_m={eff_top_m} exceeds remote blocks={num_remote_blocks}"
                    )
                from speed.mla.kernels_bshd import _build_remote_routes_and_active_mask_bshd

                routes, active_mask = _build_remote_routes_and_active_mask_bshd(
                    q_packed,
                    pc_c,
                    pr_c,
                    w_kv_b,
                    n_head=H,
                    qk_nope_head_dim=self.qk_nope_head_dim,
                    v_head_dim=self.v_head_dim,
                    block_size=self.landmark_block_size,
                    top_m=eff_top_m,
                    route_tile=self.remote_route_tile,
                    query_chunk=self.remote_route_query_chunk,
                    k_norm_weight=k_norm_w,
                    k_norm_eps=k_norm_eps,
                )

        prefix_bytes = 2 * B * H * NP * D * q_packed.element_size()
        recompute_prefix = resolve_mla_recompute_prefix(
            self.recompute_prefix_policy,
            device=q_packed.device,
            prefix_bytes=prefix_bytes,
            n_mla_layers=int(getattr(self, "_total_mla_layers", 1)),
        )
        prefix_compressed = (
            pc_c,
            pr_c,
            w_kv_b,
            active_mask,
            k_norm_w,
            k_norm_eps,
            int(self.qk_nope_head_dim),
        )
        return prefix_compressed, routes, int(eff_top_m), bool(recompute_prefix)

    def forward_umolt_encoder(
        self,
        x: torch.Tensor,
        *,
        prev_z: torch.Tensor | None = None,
        prev_depth_kv: Sequence[tuple[torch.Tensor, torch.Tensor]] = (),
        depth_sources: str = "all",
        memory: dict[str, Any] | None = None,
        max_history_tokens: int = 0,
        start_pos: int = 0,
        is_first_mem_kv: bool | None = None,
        return_updated_depth_bank: bool = False,
    ) -> tuple[torch.Tensor, Any, dict[str, torch.Tensor]]:
        """Run U-MoLT Encoder MoLA (strict-prefix sequence KV + current-loop depth KV)."""
        from .config import _retain_detached_compressed_mla_tail
        from .mola import mola_attention

        need_hist = int(max_history_tokens) > 0
        skip_local_kv = bool(depth_sources == "first" and prev_depth_kv and prev_z is not None)
        q, k_loc, v_loc, gate_score, c_loc, kr_loc = self.project_umolt_local_qkv(
            x,
            start_pos=start_pos,
            skip_local_kv=skip_local_kv,
            need_memory_bf16=bool(need_hist and prev_z is None),
        )
        own_kv = None if skip_local_kv else (k_loc, v_loc)
        if prev_z is not None:
            prev_te_first = None
            set_te_fn = None
            if is_first_mem_kv is not None:
                from speed.fp8.runtime import get_te_first_microbatch, set_te_first_microbatch

                prev_te_first = get_te_first_microbatch()
                set_te_fn = set_te_first_microbatch
                set_te_fn(bool(is_first_mem_kv), update_root=False)
            try:
                k_seq, v_seq, c_seq, kr_seq = self.project_umolt_memory_kv(
                    prev_z, start_pos=start_pos, need_memory_bf16=need_hist
                )
            finally:
                if set_te_fn is not None:
                    set_te_fn(prev_te_first, update_root=False)
            kv_b_pref = self.kv_mem_b_proj
            knorm_pref = self.k_mem_qk_norm
        else:
            assert k_loc is not None and v_loc is not None and kr_loc is not None
            k_seq, v_seq, c_seq, kr_seq = k_loc, v_loc, c_loc, kr_loc
            kv_b_pref = self.kv_b_proj
            knorm_pref = self.k_loc_qk_norm

        if depth_sources == "first":
            effective_depth_kv = [prev_depth_kv[0]] if prev_depth_kv else [own_kv]
        else:
            assert own_kv is not None
            effective_depth_kv = [*prev_depth_kv, own_kv]

        prefix_compressed, routes, eff_top_m, recompute_prefix = self._prepare_umolt_remote_prefix(
            q, memory, kv_b_pref, knorm_pref
        )
        do_handoff = self._make_umolt_do_handoff(q, gate_score)
        want_pt = bool(return_updated_depth_bank and depth_sources == "all")
        attn_res = mola_attention(
            q,
            k_seq,
            v_seq,
            depth_kv=effective_depth_kv,
            strict=True,
            landmark_enabled=self.landmark_enabled,
            landmark_block_size=self.landmark_block_size,
            prefix_compressed=prefix_compressed,
            recompute_prefix=recompute_prefix,
            routes=routes,
            top_m=eff_top_m,
            do_handoff=do_handoff,
            return_depth_passthrough=want_pt,
        )
        if want_pt:
            y, updated_depth_bank = attn_res
        else:
            y = attn_res
            updated_depth_bank = own_kv
        out = self._project_gated_output(y, gate_score, do_handoff=do_handoff)
        if need_hist:
            assert c_seq is not None and kr_seq is not None
            prev_c = None if memory is None else memory.get("compressed_kv")
            prev_r = None if memory is None else memory.get("k_rope")
            new_memory = _retain_detached_compressed_mla_tail(
                prev_c,
                prev_r,
                c_seq.detach(),
                kr_seq.detach(),
                max_history_tokens=int(max_history_tokens),
            )
        else:
            B = int(q.size(0))
            new_memory = {
                "compressed_kv": q.new_empty((B, 0, self.kv_rank)),
                "k_rope": q.new_empty((B, 0, 1, self.qk_rope_head_dim)),
            }
        return out, updated_depth_bank, new_memory

    def forward_umolt_decoder(
        self,
        y: torch.Tensor,
        z_curr: torch.Tensor,
        *,
        memory: dict[str, Any] | None = None,
        max_history_tokens: int = 0,
        start_pos: int = 0,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Run U-MoLT Decoder re-proj causal cross-attention (Q from Y^{r,d}, KV from z^r)."""
        from .config import _retain_detached_compressed_mla_tail
        from .mola import mola_attention

        need_hist = int(max_history_tokens) > 0
        q, gate_score = self.project_umolt_decoder_q(y, start_pos=start_pos)
        k_enc, v_enc, c_enc, kr_enc = self.project_umolt_decoder_kv(
            z_curr, start_pos=start_pos, need_memory_bf16=need_hist
        )
        prefix_compressed, routes, eff_top_m, recompute_prefix = self._prepare_umolt_remote_prefix(
            q, memory, self.kv_b_proj, self.k_enc_qk_norm
        )
        do_handoff = self._make_umolt_do_handoff(q, gate_score)
        attn_out = mola_attention(
            q,
            k_enc,
            v_enc,
            depth_kv=(),
            strict=False,
            landmark_enabled=self.landmark_enabled,
            landmark_block_size=self.landmark_block_size,
            prefix_compressed=prefix_compressed,
            recompute_prefix=recompute_prefix,
            routes=routes,
            top_m=eff_top_m,
            do_handoff=do_handoff,
        )
        out = self._project_gated_output(attn_out, gate_score, do_handoff=do_handoff)
        if need_hist:
            assert c_enc is not None
            prev_c = None if memory is None else memory.get("compressed_kv")
            prev_r = None if memory is None else memory.get("k_rope")
            new_memory = _retain_detached_compressed_mla_tail(
                prev_c,
                prev_r,
                c_enc.detach(),
                kr_enc.detach(),
                max_history_tokens=int(max_history_tokens),
            )
        else:
            B = int(q.size(0))
            new_memory = {
                "compressed_kv": q.new_empty((B, 0, self.kv_rank)),
                "k_rope": q.new_empty((B, 0, 1, self.qk_rope_head_dim)),
            }
        return out, new_memory

    def forward_umolt_encoder_cached(
        self,
        x: torch.Tensor,
        *,
        seq_cache: tuple[torch.Tensor, torch.Tensor] | None,
        prev_depth_kv: Sequence[tuple[torch.Tensor, torch.Tensor]] = (),
        depth_sources: str = "all",
        start_pos: int,
        first_loop: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None, tuple[torch.Tensor, torch.Tensor] | None]:
        """Cached prefill / single-token MoL decode for Encoder MLA."""
        from .mola import mola_attention, mola_joint_attention_eager

        skip_local_kv = bool((not first_loop) and depth_sources == "first" and prev_depth_kv)
        q, k_loc, v_loc, gate_score, _, _ = self.project_umolt_local_qkv(
            x, start_pos=start_pos, skip_local_kv=skip_local_kv
        )
        own_kv = None if skip_local_kv else (k_loc, v_loc)
        if depth_sources == "first":
            effective_depth_kv = [prev_depth_kv[0]] if prev_depth_kv else [own_kv]
        else:
            assert own_kv is not None
            effective_depth_kv = [*prev_depth_kv, own_kv]

        if first_loop:
            assert k_loc is not None and v_loc is not None
            if seq_cache is None:
                seq_kv = (k_loc, v_loc)
            else:
                seq_kv = (
                    torch.cat((seq_cache[0], k_loc), dim=1),
                    torch.cat((seq_cache[1], v_loc), dim=1),
                )
            new_cache: tuple[torch.Tensor, torch.Tensor] | None = seq_kv
        else:
            if seq_cache is None:
                ref_k = prev_depth_kv[0][0] if prev_depth_kv else k_loc
                assert ref_k is not None
                seq_kv = (ref_k[:, :0], ref_k[:, :0])
            else:
                seq_kv = seq_cache
            new_cache = seq_cache

        if int(start_pos) == 0 and int(q.size(1)) > 1 and int(seq_kv[0].size(1)) == int(q.size(1)):
            y = mola_attention(
                q,
                seq_kv[0],
                seq_kv[1],
                depth_kv=effective_depth_kv,
                strict=True,
                landmark_enabled=False,
            )
        else:
            y = mola_joint_attention_eager(
                q,
                seq_kv[0],
                seq_kv[1],
                depth_kv=effective_depth_kv,
                strict=True,
                landmark_enabled=False,
                query_start=int(start_pos),
            )
        return self._project_gated_output(y, gate_score), own_kv, new_cache

    def forward_umolt_decoder_cached(
        self,
        y: torch.Tensor,
        z_curr: torch.Tensor,
        *,
        dec_cache: tuple[torch.Tensor, torch.Tensor] | None,
        start_pos: int,
        last_token_only: bool = False,
        project_only: bool = False,
    ) -> tuple[torch.Tensor | None, tuple[torch.Tensor, torch.Tensor]]:
        """Cached prefill / single-token decode for Decoder re-proj cross-attention."""
        from .mola import mola_attention, mola_joint_attention_eager

        k_enc, v_enc, _, _ = self.project_umolt_decoder_kv(z_curr, start_pos=start_pos)
        if dec_cache is None:
            new_cache = (k_enc, v_enc)
        else:
            new_cache = (
                torch.cat((dec_cache[0], k_enc), dim=1),
                torch.cat((dec_cache[1], v_enc), dim=1),
            )
        if project_only:
            return None, new_cache

        if last_token_only:
            q_start = int(start_pos) + int(z_curr.size(1)) - 1
            y_q = y[:, -1:]
        else:
            q_start = int(start_pos)
            y_q = y
        q, gate_score = self.project_umolt_decoder_q(y_q, start_pos=q_start)
        if q_start == 0 and int(q.size(1)) > 1 and int(new_cache[0].size(1)) == int(q.size(1)):
            attn_out = mola_attention(
                q,
                new_cache[0],
                new_cache[1],
                depth_kv=(),
                strict=False,
                landmark_enabled=False,
            )
        else:
            attn_out = mola_joint_attention_eager(
                q,
                new_cache[0],
                new_cache[1],
                depth_kv=(),
                strict=False,
                landmark_enabled=False,
                query_start=q_start,
            )
        return self._project_gated_output(attn_out, gate_score), new_cache
