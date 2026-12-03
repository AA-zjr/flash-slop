"""Original (reference) Kimi Delta Attention.

Pure PyTorch — no fla, no triton, no Transformer Engine, no causal-conv1d.
This is the numerical gold standard for the optimizations in
``train.kda.triton``.

Implements the gated delta rule exactly as written in Eq. (1)::

    S <- Diag(alpha_t) S
    S <- S + beta_t k_t (v_t - S^T k_t)^T
    o_t = S^T (scale * q_t)

with ``log(alpha_t)`` from :func:`kda_log_gate`, q/k L2-normalized per head,
and the per-head output passed through RMSNorm x sigmoid(gate) before the
output projection. The recurrence is an explicit O(T) Python loop, which is
exactly what ``train.kda.triton.chunk_kda`` replaces with a chunked kernel.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..common import detach_state_tree, resolve_inference_dtype
from .short_conv import CausalDepthwiseShortConv1d


def kda_log_gate(raw_g, A_log, dt_bias=None, lower_bound=None):
    """KDA log-space decay. Default: log(alpha) = -exp(A_log) * softplus(raw + bias).
    With ``lower_bound`` (safe gate): log(alpha) = lower_bound * sigmoid(exp(A_log) * (raw + bias)),
    bounded to [lower_bound, 0)."""
    B, T, H, D = raw_g.shape
    g = raw_g.float()
    if dt_bias is not None:
        g = g + dt_bias.view(1, 1, H, D).float()
    if lower_bound is not None:
        return (lower_bound * torch.sigmoid(A_log.view(1, 1, H, 1).float().exp() * g)).to(raw_g.dtype)
    return (-A_log.view(1, 1, H, 1).float().exp() * F.softplus(g)).to(raw_g.dtype)


@torch._dynamo.disable
def kda_recurrent_reference(q, k, v, g, beta, initial_state=None, output_final_state=False, scale=None):
    """Exact eager KDA recurrence matching Eq. (1).

    q,k,v: [B,T,H,D]; g: log(alpha) [B,T,H,D]; beta: [B,T,H].
    Implements:
      S <- Diag(alpha_t) S
      S <- S + beta_t k_t (v_t - S^T k_t)^T
      o_t = S^T (scale * q_t)
    """
    dtype = v.dtype
    B, T, H, D = q.shape
    if scale is None:
        scale = D ** -0.5
    q = F.normalize(q.float(), p=2, dim=-1, eps=1e-6) * float(scale)
    k = F.normalize(k.float(), p=2, dim=-1, eps=1e-6)
    v = v.float()
    g = g.float()
    beta = beta.float()
    if initial_state is None:
        state = q.new_zeros(B, H, D, D)
    else:
        state = initial_state.float()
    out = []
    for t in range(T):
        q_t = q[:, t]
        k_t = k[:, t]
        v_t = v[:, t]
        alpha_t = g[:, t].exp()
        beta_t = beta[:, t]
        state = state * alpha_t[..., None]
        pred = torch.einsum("bhkd,bhk->bhd", state, k_t)
        delta_v = v_t - pred
        state = state + torch.einsum("bhk,bhd->bhkd", beta_t[..., None] * k_t, delta_v)
        out_t = torch.einsum("bhk,bhkd->bhd", q_t, state)
        out.append(out_t)
    out = torch.stack(out, dim=1).to(dtype)
    return out, (state if output_final_state else None)


class HeadwiseRMSNormGated(nn.Module):
    """RMSNorm over each KDA head, followed by sigmoid gate multiplication."""

    def __init__(self, head_dim: int, eps: float = 1e-5):
        super().__init__()
        self.head_dim = int(head_dim)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(self.head_dim))

    def forward(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        if x.shape != gate.shape:
            raise RuntimeError(
                f"headwise gated norm expects matching x/gate shapes, got {tuple(x.shape)} vs {tuple(gate.shape)}"
            )
        if x.size(-1) != self.head_dim:
            raise RuntimeError(f"headwise gated norm expects last dim {self.head_dim}, got {x.size(-1)}")
        y = x.float() * torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        y = y.to(dtype=x.dtype) * self.weight.to(dtype=x.dtype)
        return y * torch.sigmoid(gate).to(dtype=x.dtype)


class KDAAttention(nn.Module):
    """Kimi Delta Attention token mixer."""

    attention_kind = "kda"

    def __init__(self, config, layer_idx):
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.hidden_size = int(config.n_embd)
        self.num_heads = int(config.n_head)
        self.head_dim = int(getattr(config, "kda_head_dim", 128))
        self.short_conv_kernel_size = int(getattr(config, "kda_short_conv_kernel_size", 4))
        self.safe_gate = bool(getattr(config, "kda_safe_gate", False))
        self.lower_bound = (
            float(getattr(config, "kda_gate_lower_bound", -5.0)) if self.safe_gate else None
        )
        if self.head_dim <= 0:
            raise RuntimeError("KDA_HEAD_DIM must be positive")
        if self.safe_gate and not (-5.0 <= self.lower_bound < 0.0):
            raise RuntimeError(
                f"KDA_SAFE_GATE=1 requires KDA_GATE_LOWER_BOUND in [-5,0), got {self.lower_bound}"
            )

        projection_size = self.num_heads * self.head_dim
        self.qkv_proj = nn.Linear(self.hidden_size, projection_size * 3, bias=False)
        self.qkv_conv1d = CausalDepthwiseShortConv1d(
            projection_size * 3,
            self.short_conv_kernel_size,
        )

        self.A_log = nn.Parameter(torch.log(torch.empty(self.num_heads, dtype=torch.float32).uniform_(1, 16)))
        self.fgb_proj = nn.Linear(self.hidden_size, self.head_dim * 2 + self.num_heads, bias=False)
        self.f_b_proj = nn.Linear(self.head_dim, projection_size, bias=False)
        self.dt_bias = nn.Parameter(torch.zeros(projection_size, dtype=torch.float32))
        self.g_b_proj = nn.Linear(self.head_dim, projection_size, bias=False)
        self.o_norm = HeadwiseRMSNormGated(self.head_dim)
        self.o_proj = nn.Linear(projection_size, self.hidden_size, bias=False)

    def _shape_heads(self, x):
        B, T, _ = x.shape
        return x.view(B, T, self.num_heads, self.head_dim)

    def _project_qkv_g_beta(self, x, conv_cache=None, output_final_state=False):
        qkv_projected = self.qkv_proj(x)
        if conv_cache is None:
            qkv = self.qkv_conv1d(qkv_projected, activation="silu")
            new_conv_cache = None
        else:
            if any(key in conv_cache for key in ("q", "k", "v")):
                raise RuntimeError("Old split q/k/v KDA conv cache is incompatible with fused qkv_conv1d")
            qkv, qkv_cache = self.qkv_conv1d.forward_with_state(
                qkv_projected,
                conv_cache.get("qkv"),
                output_final_state=True,
                activation="silu",
            )
            new_conv_cache = {"qkv": qkv_cache} if output_final_state else None
        q, k, v = torch.chunk(qkv, 3, dim=-1)
        q = self._shape_heads(q)
        k = self._shape_heads(k)
        v = self._shape_heads(v)

        f_latent, beta_logits, g_latent = self.fgb_proj(x).split(
            [self.head_dim, self.num_heads, self.head_dim],
            dim=-1,
        )
        raw_g = self._shape_heads(self.f_b_proj(f_latent))
        gate = self._shape_heads(self.g_b_proj(g_latent))
        return q, k, v, raw_g, beta_logits, gate, new_conv_cache

    def _activate_gate_beta(self, raw_g, beta_logits, dtype):
        g = kda_log_gate(raw_g, self.A_log, self.dt_bias, lower_bound=self.lower_bound)
        beta = torch.sigmoid(beta_logits.float()).to(dtype=dtype)
        return g, beta

    def _kda_core(self, q, k, v, raw_g, beta_logits, initial_state=None, output_final_state=False):
        g, beta = self._activate_gate_beta(raw_g, beta_logits, q.dtype)
        return kda_recurrent_reference(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            initial_state=initial_state,
            output_final_state=output_final_state,
            scale=self.head_dim ** -0.5,
        )

    def _finish(self, o, gate, x_size):
        o = self.o_norm(o, gate)
        return self.o_proj(o.contiguous().view(x_size[0], x_size[1], self.num_heads * self.head_dim))

    # ------------------------------------------------------------------
    # public protocol
    # ------------------------------------------------------------------
    def forward(self, x):
        q, k, v, raw_g, beta_logits, gate, _ = self._project_qkv_g_beta(x)
        o, _ = self._kda_core(q, k, v, raw_g, beta_logits, output_final_state=False)
        return self._finish(o, gate, x.shape)

    def forward_logical_chunk(self, x, memory=None):
        """Carry exact KDA recurrence + short-conv state across chunks.

        Historical state is detached between chunks, keeping the autograd graph
        bounded to one physical chunk while preserving the forward recurrence.
        """
        conv_cache = {} if memory is None else memory.get("conv", {})
        recurrent_state = None if memory is None else memory.get("recurrent_state")
        if recurrent_state is not None:
            recurrent_state = recurrent_state.detach()
        q, k, v, raw_g, beta_logits, gate, new_conv_cache = self._project_qkv_g_beta(
            x, conv_cache=conv_cache, output_final_state=True
        )
        o, recurrent_state = self._kda_core(
            q, k, v, raw_g, beta_logits,
            initial_state=recurrent_state,
            output_final_state=True,
        )
        y = self._finish(o, gate, x.shape)
        if recurrent_state is None:
            raise RuntimeError("logical KDA path did not return a recurrent_state")
        new_memory = {
            "conv": detach_state_tree(new_conv_cache),
            "recurrent_state": recurrent_state.detach(),
        }
        return y, new_memory

    def forward_prefill(self, x, max_cache_len=None, cache_dtype=None):
        q, k, v, raw_g, beta_logits, gate, conv_cache = self._project_qkv_g_beta(
            x, conv_cache={}, output_final_state=True
        )
        o, recurrent_state = self._kda_core(
            q, k, v, raw_g, beta_logits, output_final_state=True
        )
        y = self._finish(o, gate, x.shape)
        if cache_dtype is not None:
            recurrent_state = recurrent_state.to(dtype=resolve_inference_dtype(cache_dtype))
        cache = {
            "kind": "kda",
            "conv": conv_cache,
            "recurrent_state": recurrent_state,
            "seq_len": int(x.size(1)),
            "max_seq_len": int(max_cache_len if max_cache_len is not None else x.size(1)),
            "preallocated": False,
        }
        return y, cache

    def decode_step(self, x, cache=None):
        if x.size(1) != 1:
            raise RuntimeError(f"KDA decode_step expects T=1, got {x.size(1)}")
        if cache is None:
            conv_cache = {}
            recurrent_state = None
            seq_len = 0
        else:
            conv_cache = cache.get("conv", {})
            recurrent_state = cache.get("recurrent_state")
            seq_len = int(cache.get("seq_len", 0))
        q, k, v, raw_g, beta_logits, gate, new_conv_cache = self._project_qkv_g_beta(
            x,
            conv_cache=conv_cache,
            output_final_state=True,
        )
        o, recurrent_state = self._kda_core(
            q, k, v, raw_g, beta_logits,
            initial_state=recurrent_state,
            output_final_state=True,
        )
        y = self._finish(o, gate, (x.size(0), 1))
        new_cache = {
            "kind": "kda",
            "conv": new_conv_cache,
            "recurrent_state": recurrent_state,
            "seq_len": seq_len + 1,
            "max_seq_len": int(cache.get("max_seq_len", seq_len + 1)) if cache is not None else seq_len + 1,
            "preallocated": False,
        }
        return y, new_cache
