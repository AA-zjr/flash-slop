"""Original (reference) Multi-head Latent Attention.

Pure PyTorch — no triton, fla, Transformer Engine, flash-attn or causal-conv1d.
This is the numerical gold standard for the optimizations in
``train.mla.triton``.

Training / prefill path::

    x -> qkv_a_proj -> [q_latent | compressed_kv | k_rope | gate_score]
    q_latent -> q_a_layernorm -> q_b_proj -> q
    compressed_kv -> kv_a_layernorm -> kv_b_proj -> [k_nope | v]
    (q, k_nope, k_rope) -> pack (+ optional RoPE) -> SDPA / grouped-softmax
    y -> context gate -> o_proj

The SDPA-output context gate is not implemented here: it lives in the
MLA-private ``train.mla.gated_attention`` subpackage and this module only holds
one ``GateSpec`` and calls it. Likewise Landmark Attention and HISA live in the
MLA-private ``train.mla.landmark``.

Decode path caches only ``compressed_kv`` and rotated ``k_rope``. The noPE key
projection is absorbed into the query-side score computation::

    q_nope . (W_k_up c_i) = (q_nope W_k_up) . c_i

and values are reconstructed after softmax from the latent context::

    sum_i a_i (W_v_up c_i) = W_v_up sum_i a_i c_i

The only external dependency is the package's own pure-PyTorch
logical-context helpers in ``train.common``.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..common import resolve_inference_dtype, retain_detached_kv_tail, validate_cache_capacity
from ..rmsnorm import RMSNorm
from ..rope import apply_rope
from .gated_attention import GateSpec
from .landmark.reference import landmark_attention_factorized


class MLAAttention(nn.Module):
    """Native MLA attention with decoupled RoPE and joint KV latent compression."""

    attention_kind = "native_mla"

    def __init__(self, config, layer_idx=None):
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
        self.landmark_block_size = int(getattr(config, "landmark_block_size", 64))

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

        if self.landmark_enabled and self.q_head_dim != self.v_head_dim:
            raise RuntimeError(
                "Exact Landmark MLA requires q/k/value head dimensions to match "
                f"({self.q_head_dim} != {self.v_head_dim})"
            )

        self.gated_attention_position = "sdpa"
        self.output_gate = GateSpec.from_config(config, self.n_head, self.v_head_dim)

        # W_theta is fused into the query-side projection: exactly equivalent to a
        # separate gate projection X @ W_theta because the added output rows are
        # independent parameters.
        self.sdpa_output_gate_dim = (
            self.output_gate.output_dim if self.output_gate is not None else 0
        )

        # Query low-rank path. DeepSeek-V2 uses q_a -> norm -> q_b.
        # Q_RANK=0 is supported as an ablation.
        if self.q_rank > 0:
            self.qkv_a_proj = nn.Linear(
                config.n_embd,
                self.q_rank + self.kv_rank + self.qk_rope_head_dim + self.sdpa_output_gate_dim,
                bias=config.bias,
            )
            self.q_a_layernorm = RMSNorm(self.q_rank)
            self.q_b_proj = nn.Linear(self.q_rank, self.q_size, bias=False)
            self.q_proj = None
            self.kv_a_proj_with_mqa = None
        else:
            self.qkv_a_proj = None
            self.q_a_layernorm = None
            self.q_b_proj = None
            self.q_proj = nn.Linear(config.n_embd, self.q_size + self.sdpa_output_gate_dim, bias=config.bias)
            self.kv_a_proj_with_mqa = nn.Linear(
                config.n_embd,
                self.kv_rank + self.qk_rope_head_dim,
                bias=config.bias,
            )

        # KV joint latent path. kv_a also emits the per-token RoPE key channel.
        self.kv_a_layernorm = RMSNorm(self.kv_rank)
        self.kv_b_proj = nn.Linear(self.kv_rank, self.kv_b_size, bias=False)

        self.o_proj = nn.Linear(self.v_size, config.n_embd, bias=config.bias)

        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, self.qk_rope_head_dim, 2).float() / self.qk_rope_head_dim))
        t = torch.arange(config.block_size).float()
        freqs = torch.outer(t, inv_freq)
        self.register_buffer("cos_cached", torch.cos(freqs), persistent=False)
        self.register_buffer("sin_cached", torch.sin(freqs), persistent=False)

    # ------------------------------------------------------------------
    # projections
    # ------------------------------------------------------------------
    @property
    def gated_attention_enabled(self):
        """Duck-typed view of ``output_gate`` for the MLA-private unified path."""
        return self.output_gate is not None

    @property
    def gated_attention_granularity(self):
        return self.output_gate.granularity

    @property
    def gated_attention_head_specific(self):
        return self.output_gate.head_specific

    @property
    def gated_attention_activation(self):
        return self.output_gate.activation

    def _compute_q_kv_rope(self, x):
        B, T, _ = x.size()
        gate_score = None
        if self.q_rank > 0:
            qkv_latent = self.qkv_a_proj(x)
            if self.sdpa_output_gate_dim > 0:
                q_latent, kv_plus_rope, gate_score = qkv_latent.split(
                    [self.q_rank, self.kv_rank + self.qk_rope_head_dim, self.sdpa_output_gate_dim],
                    dim=-1,
                )
                gate_score = self.output_gate.shape_score(gate_score, B, T)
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
                gate_score = self.output_gate.shape_score(gate_score, B, T)
            kv_plus_rope = self.kv_a_proj_with_mqa(x)
        q = q.view(B, T, self.n_head, self.q_head_dim)
        compressed_kv, k_rope = kv_plus_rope.split([self.kv_rank, self.qk_rope_head_dim], dim=-1)
        compressed_kv = self.kv_a_layernorm(compressed_kv)
        k_rope = k_rope.view(B, T, 1, self.qk_rope_head_dim)
        return q, compressed_kv, k_rope, gate_score

    def _rope_cos_sin(self, x, start_pos, T):
        end_pos = int(start_pos) + int(T)
        if end_pos > self.cos_cached.size(0):
            raise RuntimeError(
                f"MLA RoPE position {end_pos} exceeds block_size cache {self.cos_cached.size(0)}"
            )
        return self.cos_cached[start_pos:end_pos].to(x.dtype), self.sin_cached[start_pos:end_pos].to(x.dtype)

    # ------------------------------------------------------------------
    # SDPA-output context gate (Qiu et al., 2025)
    #   implemented in the MLA-private train.mla.gated_attention subpackage
    # ------------------------------------------------------------------
    def _project_gated_output(self, y, gate_score):
        if self.output_gate is not None:
            y = self.output_gate.apply(y, gate_score)
        B, T, _, _ = y.shape
        return self.o_proj(y.contiguous().view(B, T, self.v_size))

    # ------------------------------------------------------------------
    # attention core
    # ------------------------------------------------------------------
    def _pack_qk(self, q, k_nope, k_rope, start_pos, T):
        """Concatenate the noPE and RoPE key channels into one packed head dim."""
        B = q.size(0)
        if self.use_nope:
            k_packed = torch.cat(
                (k_nope, k_rope.expand(B, T, self.n_head, self.qk_rope_head_dim)),
                dim=-1,
            ).contiguous()
            return q.contiguous(), k_packed, k_rope

        cos, sin = self._rope_cos_sin(q, start_pos=start_pos, T=T)
        q_nope, q_rope = q.split([self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)
        q_rope = apply_rope(q_rope, cos, sin)
        k_rope_rot = apply_rope(k_rope, cos, sin)
        q_packed = torch.cat((q_nope, q_rope), dim=-1).contiguous()
        k_packed = torch.cat(
            (k_nope, k_rope_rot.expand(B, T, self.n_head, self.qk_rope_head_dim)),
            dim=-1,
        ).contiguous()
        return q_packed, k_packed, k_rope_rot

    def _attend(self, q_packed, k_packed, v, *, is_causal=True):
        """Return ``[B, T, H, v_head_dim]`` attention output."""
        if self.landmark_enabled:
            if not is_causal:
                raise RuntimeError("Landmark MLA production path requires causal attention")
            T = q_packed.size(1)
            if T % self.landmark_block_size:
                raise RuntimeError(
                    f"Landmark MLA requires full blocks: T={T}, block={self.landmark_block_size}"
                )
            # landmark_attention_factorized expects [B, H, T, D].
            return landmark_attention_factorized(
                q_packed.transpose(1, 2),
                k_packed.transpose(1, 2),
                v.transpose(1, 2),
                block_size=self.landmark_block_size,
            ).transpose(1, 2)
        return F.scaled_dot_product_attention(
            q_packed.transpose(1, 2),
            k_packed.transpose(1, 2),
            v.transpose(1, 2),
            is_causal=is_causal,
        ).transpose(1, 2)

    def _expanded_attention_from_parts(self, q, compressed_kv, k_rope, gate_score=None, start_pos=0, is_causal=True):
        B, T, _, _ = q.size()
        kv = self.kv_b_proj(compressed_kv).view(B, T, self.n_head, self.qk_nope_head_dim + self.v_head_dim)
        k_nope, v = kv.split([self.qk_nope_head_dim, self.v_head_dim], dim=-1)
        q_packed, k_packed, k_rope_rot = self._pack_qk(q, k_nope, k_rope, start_pos, T)
        y = self._attend(q_packed, k_packed, v, is_causal=is_causal)
        return self._project_gated_output(y, gate_score), k_rope_rot

    # ------------------------------------------------------------------
    # public protocol
    # ------------------------------------------------------------------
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

    def forward_logical_chunk(self, x, memory=None, max_history_tokens=0, memory_ops=None):
        """Train one physical chunk inside a larger logical context.

        The reference path is the exact oracle: history is carried as expanded
        K/V and the current chunk attends over ``prefix + current`` with exact
        Landmark grouped-softmax. Sparse remote routing is an optimization and
        lives in ``train.mla.triton.sparse_remote_landmark``.

        ``memory_ops`` is the opt-in cross-chunk window implementation from
        ``train.loop.triton``; ``None`` keeps the eager ``torch.cat`` plus
        ``retain_detached_kv_tail`` pair. This module stays pure PyTorch either
        way — the hook is injected, never imported here.
        """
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
        kv = self.kv_b_proj(compressed_kv).view(
            B, T, self.n_head, self.qk_nope_head_dim + self.v_head_dim
        )
        k_nope, v = kv.split([self.qk_nope_head_dim, self.v_head_dim], dim=-1)
        q_packed, k_packed, _ = self._pack_qk(q, k_nope, k_rope, 0, T)
        q_heads = q_packed.transpose(1, 2).contiguous()
        current_k = k_packed.transpose(1, 2).contiguous()
        current_v = v.transpose(1, 2).contiguous()

        if memory is None:
            if memory_ops is not None:
                all_k, all_v, new_memory = memory_ops(
                    None,
                    None,
                    current_k,
                    current_v,
                    max_history_tokens=int(max_history_tokens),
                )
            else:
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
            if memory_ops is not None:
                all_k, all_v, new_memory = memory_ops(
                    prefix_k,
                    prefix_v,
                    current_k,
                    current_v,
                    max_history_tokens=int(max_history_tokens),
                )
            else:
                all_k = torch.cat((prefix_k, current_k), dim=-2).contiguous()
                all_v = torch.cat((prefix_v, current_v), dim=-2).contiguous()

        y_heads = landmark_attention_factorized(
            q_heads,
            all_k,
            all_v,
            block_size=self.landmark_block_size,
        )
        if memory_ops is None:
            # The fused path already produced the next chunk's window while it
            # built the concatenation; it does not depend on the attention output.
            new_memory = retain_detached_kv_tail(
                all_k,
                all_v,
                max_history_tokens=int(max_history_tokens),
            )

        y = self._project_gated_output(y_heads.transpose(1, 2), gate_score)
        return y, new_memory

    def forward_prefill(self, x, max_cache_len=None, cache_dtype=None):
        """Full-sequence MLA prefill with preallocated compressed latent KV cache.

        Numerically the same path as :meth:`forward`. The cache stores only
        ``compressed_kv`` ``[B, max_cache_len, kv_rank]`` and rotated ``k_rope``
        ``[B, max_cache_len, rope_dim]``; no expanded K/V is cached.
        """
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

        max_cache_len = validate_cache_capacity(max_cache_len, T, self.cos_cached.size(0), "MLA cache")
        cache_dtype = compressed_kv.dtype if cache_dtype is None else resolve_inference_dtype(cache_dtype)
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
        """Decode one token using the MLA latent KV cache + absorbed noPE score.

        ``x`` must be ``[B, 1, C]``. The cache length defines the absolute RoPE
        position for the current token.
        """
        B, T, _ = x.size()
        if T != 1:
            raise RuntimeError(f"MLA decode_step expects T=1, got T={T}")

        past_len = 0 if cache is None else int(cache.get("seq_len", cache["compressed_kv"].size(1)))
        q, compressed_new, k_rope_new, gate_score = self._compute_q_kv_rope(x)
        q_nope, q_rope = q.split([self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)

        if self.use_nope:
            q_rope = q_rope.squeeze(1)          # [B, H, rope_dim]
            k_rope_new = k_rope_new.squeeze(2)  # [B, 1, rope_dim]
        else:
            cos, sin = self._rope_cos_sin(x, start_pos=past_len, T=1)
            q_rope = apply_rope(q_rope, cos, sin).squeeze(1)          # [B, H, rope_dim]
            k_rope_new = apply_rope(k_rope_new, cos, sin).squeeze(2)  # [B, 1, rope_dim]
        q_nope = q_nope.squeeze(1)                                      # [B, H, nope_dim]

        if cache is None:
            compressed_cache = compressed_new.contiguous()
            k_rope_cache = k_rope_new.contiguous()
            new_cache = {
                "kind": "native_mla",
                "compressed_kv": compressed_cache,
                "k_rope": k_rope_cache,
                "seq_len": 1,
                "max_seq_len": 1,
                "preallocated": False,
            }
        elif cache.get("preallocated", False):
            max_seq_len = int(cache.get("max_seq_len", cache["compressed_kv"].size(1)))
            if past_len >= max_seq_len:
                raise RuntimeError(f"MLA cache capacity exceeded: seq_len={past_len}, max_seq_len={max_seq_len}")
            cache["compressed_kv"][:, past_len:past_len + 1].copy_(compressed_new.to(dtype=cache["compressed_kv"].dtype))
            cache["k_rope"][:, past_len:past_len + 1].copy_(k_rope_new.to(dtype=cache["k_rope"].dtype))
            cache["seq_len"] = int(past_len + 1)
            compressed_cache = cache["compressed_kv"][:, :past_len + 1]
            k_rope_cache = cache["k_rope"][:, :past_len + 1]
            new_cache = cache
        else:
            compressed_cache = torch.cat([cache["compressed_kv"], compressed_new], dim=1).contiguous()
            k_rope_cache = torch.cat([cache["k_rope"], k_rope_new], dim=1).contiguous()
            new_cache = {
                "kind": "native_mla",
                "compressed_kv": compressed_cache,
                "k_rope": k_rope_cache,
                "seq_len": int(past_len + 1),
                "max_seq_len": int(past_len + 1),
                "preallocated": False,
            }

        kv_b_weight = self.kv_b_proj.weight.view(
            self.n_head,
            self.qk_nope_head_dim + self.v_head_dim,
            self.kv_rank,
        )
        if kv_b_weight.dtype != q_nope.dtype:
            kv_b_weight = kv_b_weight.to(dtype=q_nope.dtype)
        w_k_nope = kv_b_weight[:, :self.qk_nope_head_dim, :]  # [H, nope_dim, kv_rank]
        w_v = kv_b_weight[:, self.qk_nope_head_dim:, :]       # [H, v_dim, kv_rank]

        compressed_attn = compressed_cache.to(dtype=q_nope.dtype)
        k_rope_attn = k_rope_cache.to(dtype=q_rope.dtype)

        # Absorbed noPE score: q_nope . (W_k_up c_i) == (q_nope W_k_up) . c_i
        q_nope_abs = torch.matmul(
            q_nope.unsqueeze(-2),
            w_k_nope.unsqueeze(0),
        ).squeeze(-2)
        score_nope = torch.bmm(q_nope_abs, compressed_attn.transpose(1, 2))
        score_rope = torch.bmm(q_rope, k_rope_attn.transpose(1, 2))
        scores = (score_nope + score_rope) * (self.q_head_dim ** -0.5)
        att = F.softmax(scores.float(), dim=-1).to(dtype=q_nope.dtype)

        # Latent value aggregation, then reconstruct per-head values.
        latent_ctx = torch.bmm(att, compressed_attn)
        value_ctx = torch.matmul(
            latent_ctx.unsqueeze(-2),
            w_v.transpose(1, 2).unsqueeze(0),
        ).squeeze(-2)
        if self.output_gate is not None:
            value_ctx = self.output_gate.apply(value_ctx.unsqueeze(1), gate_score).squeeze(1)
        y = self.o_proj(value_ctx.contiguous().view(B, 1, self.v_size))
        return y, new_cache
