"""Pure PyTorch Kimi Delta Attention (KDA) canonical parameter schema & reference function pool.

Zero dependency on FLA, Triton, Dao causal-conv1d, Transformer Engine, NVFP4, or
FP8. All optimizations (Dao/FLA short conv, fused conv+L2Norm, FLA chunk_kda,
R20/R27 exact memo, Triton HeadwiseRMSNormGated, NVFP4/FP8 precision adapters)
live outside this file and explicitly import native parameters and functions via
``speed.kda.optimize``.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..common import detach_state_tree, resolve_inference_dtype as _resolve_inference_dtype
from ..logical_context import normalize_dao_conv_initial_state
from .precision import CANONICAL_KDA_PRECISION, KDAPrecisionConfig


def is_kimi_kda_layer(config, layer_idx):
    """Layerwise Kimi Linear schedule: 3 KDA/GDN2 layers followed by 1 MLA layer."""
    if not bool(getattr(config, "kimi_linear_enabled", False)):
        return False
    ratio = max(1, int(getattr(config, "kda_to_mla_ratio", 3)))
    layer_no = int(layer_idx) + 1
    if layer_no == int(getattr(config, "n_layer", layer_no)):
        return False
    return (layer_no % (ratio + 1)) != 0


def kda_log_gate(
    raw_g,
    A_log,
    dt_bias=None,
    lower_bound=None,
    *,
    gate_dtype: torch.dtype = torch.float32,
):
    """KDA log-space decay: -exp(A_log) * softplus(raw + bias), or safe lower-bounded sigmoid."""
    B, T, H, D = raw_g.shape
    g = raw_g.to(dtype=gate_dtype)
    if dt_bias is not None:
        g = g + dt_bias.view(1, 1, H, D).to(dtype=gate_dtype)
    if lower_bound is not None:
        return (
            lower_bound
            * torch.sigmoid(A_log.view(1, 1, H, 1).to(dtype=gate_dtype).exp() * g)
        ).to(raw_g.dtype)
    return (-A_log.view(1, 1, H, 1).to(dtype=gate_dtype).exp() * F.softplus(g)).to(
        raw_g.dtype
    )


@torch._dynamo.disable
def kda_recurrent_reference(
    q, k, v, g, beta, initial_state=None, output_final_state=False, scale=None
):
    """Exact eager KDA recurrence matching Eq. (1)."""
    dtype = v.dtype
    B, T, H, D = q.shape
    if scale is None:
        scale = D ** -0.5
    q = F.normalize(q.float(), p=2, dim=-1, eps=1e-6) * float(scale)
    k = F.normalize(k.float(), p=2, dim=-1, eps=1e-6)
    v = v.float()
    g = g.float()
    beta = beta.float()
    state = q.new_zeros(B, H, D, D) if initial_state is None else initial_state.float()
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


class NativeCausalDepthwiseShortConv1d(nn.Module):
    """Pure PyTorch depthwise causal short convolution holding canonical `.conv`."""

    def __init__(self, hidden_size: int, kernel_size: int = 4):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.kernel_size = int(kernel_size)
        if self.kernel_size < 1:
            raise RuntimeError("KDA short-conv kernel_size must be positive")
        self.conv = nn.Conv1d(
            self.hidden_size,
            self.hidden_size,
            kernel_size=self.kernel_size,
            groups=self.hidden_size,
            bias=True,
        )

    def _conv_weight_bias(self, dtype: torch.dtype):
        weight = self.conv.weight.squeeze(1)
        bias = self.conv.bias
        if weight.dtype != dtype:
            weight = weight.to(dtype=dtype)
        if bias is not None and bias.dtype != dtype:
            bias = bias.to(dtype=dtype)
        return weight, bias

    @staticmethod
    def _activate(y: torch.Tensor, activation: str | None) -> torch.Tensor:
        if activation is None:
            return y
        if activation in ("silu", "swish"):
            return F.silu(y)
        raise RuntimeError(f"Unsupported short-conv activation: {activation!r}")

    def forward(self, x: torch.Tensor, activation: str | None = None) -> torch.Tensor:
        x_pad = F.pad(x.transpose(1, 2), (self.kernel_size - 1, 0))
        y = self.conv(x_pad).transpose(1, 2)
        return self._activate(y, activation)

    def forward_with_state(
        self,
        x: torch.Tensor,
        cache: torch.Tensor | None = None,
        output_final_state: bool = False,
        activation: str | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        x_c = x.transpose(1, 2)
        w = self.kernel_size - 1
        prefix = (
            x_c.new_empty(x_c.shape[0], x_c.shape[1], 0)
            if w == 0
            else normalize_dao_conv_initial_state(cache, x_c, state_width=w)
        )
        x_full = torch.cat([prefix, x_c], dim=-1)
        y = self._activate(self.conv(x_full).transpose(1, 2), activation)
        if not output_final_state:
            return y, None
        if w == 0:
            return y, x_c.new_empty(x_c.shape[0], x_c.shape[1], 0)
        tail = x_full[:, :, -w:].detach().transpose(1, 2).clone(
            memory_format=torch.contiguous_format
        ).transpose(1, 2)
        return y, tail


class NativeHeadwiseRMSNormGated(nn.Module):
    """Pure PyTorch headwise RMSNorm with multiplicative sigmoid gate."""

    def __init__(self, head_dim: int, eps: float = 1e-5, norm_dtype: torch.dtype = torch.float32):
        super().__init__()
        if norm_dtype != torch.float32:
            raise RuntimeError(
                f"HeadwiseRMSNormGated currently supports norm_dtype=torch.float32 only, got {norm_dtype!r}"
            )
        self.head_dim = int(head_dim)
        self.weight = nn.Parameter(torch.ones(int(head_dim)))
        self.eps = float(eps)
        self.norm_dtype = norm_dtype

    def forward(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        y = x.float() * torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        y = y.to(dtype=x.dtype) * self.weight.to(dtype=x.dtype)
        return y * torch.sigmoid(gate).to(dtype=x.dtype)


class KimiDeltaAttention(nn.Module):
    """Canonical pure-PyTorch Kimi Delta Attention token mixer.

    Holds authoritative BF16 ``nn.Linear`` / ``nn.Conv1d`` parameters and pure
    PyTorch math. External optimizations (Dao/FLA conv, fused conv+L2Norm, FLA
    chunk_kda, R20/R27 memo, Triton norm-gate, NVFP4/FP8 precision adapters)
    are installed explicitly via ``speed.kda.install_kda_optimizations``.
    """

    attention_kind = "kda"

    def __init__(self, config, layer_idx, *, precision_config: KDAPrecisionConfig | None = None):
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.precision_config = (
            precision_config
            if precision_config is not None
            else getattr(config, "kda_precision_config", None)
            or KDAPrecisionConfig.from_env_and_config(config)
        )
        self.compute_dtype = self.precision_config.torch_compute_dtype
        self.gate_dtype = self.precision_config.torch_gate_dtype
        self.state_dtype = self.precision_config.torch_state_dtype
        self.norm_dtype = self.precision_config.torch_norm_dtype
        self.active_precision: dict[str, str] = {
            "qkv": CANONICAL_KDA_PRECISION,
            "o": CANONICAL_KDA_PRECISION,
            "gate_proj": CANONICAL_KDA_PRECISION,
            "compute": self.precision_config.compute_dtype,
            "gate": self.precision_config.gate_dtype,
            "state": self.precision_config.state_dtype,
            "norm": self.precision_config.norm_dtype,
        }
        self.active_precision_adapters: dict[str, str] = {
            "qkv": "native_bf16",
            "o": "native_bf16",
            "gate_proj": "native_bf16",
        }
        self.hidden_size = int(config.n_embd)
        self.num_heads = int(config.n_head)
        self.head_dim = int(getattr(config, "kda_head_dim", 128))
        self.short_conv_kernel_size = int(getattr(config, "kda_short_conv_kernel_size", 4))
        self.chunk_size = int(getattr(config, "kda_chunk_size", 64))
        self.use_fla = bool(getattr(config, "kda_use_fla", True))
        self.fuse_gate_beta = bool(getattr(config, "kda_fuse_gate_beta", True))
        self.safe_gate = bool(getattr(config, "kda_safe_gate", False))
        self.lower_bound = (
            float(getattr(config, "kda_gate_lower_bound", -5.0)) if self.safe_gate else None
        )
        self.disable_internal_recompute = False
        self.fused_conv_l2norm_d128 = False

        if self.head_dim <= 0:
            raise RuntimeError("KDA_HEAD_DIM must be positive")
        if self.chunk_size not in (32, 64):
            raise RuntimeError("KDA_CHUNK_SIZE must be 32 or 64 for fla-core compatibility")

        projection_size = self.num_heads * self.head_dim
        self.qkv_proj = nn.Linear(self.hidden_size, projection_size * 3, bias=False)
        self.qkv_conv1d = NativeCausalDepthwiseShortConv1d(
            projection_size * 3,
            self.short_conv_kernel_size,
        )
        self.A_log = nn.Parameter(
            torch.log(torch.empty(self.num_heads, dtype=torch.float32).uniform_(1, 16))
        )
        self.fgb_proj = nn.Linear(
            self.hidden_size, self.head_dim * 2 + self.num_heads, bias=False
        )
        self.f_b_proj = nn.Linear(self.head_dim, projection_size, bias=False)
        self.dt_bias = nn.Parameter(torch.zeros(projection_size, dtype=torch.float32))
        self.g_b_proj = nn.Linear(self.head_dim, projection_size, bias=False)
        self.o_norm = NativeHeadwiseRMSNormGated(
            self.head_dim,
            norm_dtype=self.norm_dtype,
        )
        self.o_proj = nn.Linear(projection_size, self.hidden_size, bias=False)

    def mark_projection_precision(
        self, slot: str, precision: str, *, adapter_name: str
    ) -> None:
        if slot not in ("qkv", "o", "gate_proj"):
            raise ValueError(f"Unknown KDA projection slot: {slot!r}")
        self.active_precision[slot] = str(precision)
        self.active_precision_adapters[slot] = str(adapter_name)

    def precision_diagnostics(self) -> dict[str, Any]:
        return {
            "layer_idx": self.layer_idx,
            "configured": self.precision_config.to_dict(),
            "active": dict(self.active_precision),
            "adapters": dict(self.active_precision_adapters),
            "qkv_class": type(self.qkv_proj).__name__,
            "o_class": type(self.o_proj).__name__,
        }

    def _shape_heads(self, x):
        B, T, _ = x.shape
        return x.view(B, T, self.num_heads, self.head_dim)

    def _project_qkv_g_beta(self, x, conv_cache=None, output_final_state=False):
        if (
            self.compute_dtype != x.dtype
            and not self.precision_config.uses_external_projection_adapter
        ):
            x = x.to(dtype=self.compute_dtype)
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
        return (
            q,
            k,
            v,
            raw_g,
            beta_logits,
            gate,
            new_conv_cache,
            False,
            None,
        )

    def _activate_gate_beta(self, raw_g, beta_logits, dtype):
        g = kda_log_gate(
            raw_g,
            self.A_log,
            self.dt_bias,
            lower_bound=self.lower_bound,
            gate_dtype=self.gate_dtype,
        )
        beta = torch.sigmoid(beta_logits.to(dtype=self.gate_dtype)).to(dtype=dtype)
        return g, beta

    @torch._dynamo.disable
    def _kda_core(
        self,
        q,
        k,
        v,
        raw_g,
        beta_logits,
        initial_state=None,
        output_final_state=False,
        qk_pre_normalized=False,
        qk_precomputed_norm_stats=None,
    ):
        del qk_pre_normalized, qk_precomputed_norm_stats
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

    @torch._dynamo.disable
    def _kda_core_logical(
        self,
        q,
        k,
        v,
        raw_g,
        beta_logits,
        *,
        initial_state,
        qk_pre_normalized=False,
        qk_precomputed_norm_stats=None,
    ):
        return self._kda_core(
            q,
            k,
            v,
            raw_g,
            beta_logits,
            initial_state=initial_state,
            output_final_state=True,
            qk_pre_normalized=qk_pre_normalized,
            qk_precomputed_norm_stats=qk_precomputed_norm_stats,
        )

    def forward(self, x):
        q, k, v, raw_g, beta_logits, gate, _, qk_pre_normalized, qk_norm_stats = (
            self._project_qkv_g_beta(x)
        )
        o, _ = self._kda_core(
            q,
            k,
            v,
            raw_g,
            beta_logits,
            output_final_state=False,
            qk_pre_normalized=qk_pre_normalized,
            qk_precomputed_norm_stats=qk_norm_stats,
        )
        o = self.o_norm(o, gate)
        y = self.o_proj(o.contiguous().view(x.size(0), x.size(1), self.num_heads * self.head_dim))
        return y.to(dtype=x.dtype) if y.dtype != x.dtype else y

    def forward_logical_chunk(self, x, memory=None):
        conv_cache = {} if memory is None else memory.get("conv", {})
        recurrent_state = None if memory is None else memory.get("recurrent_state")
        if recurrent_state is not None:
            recurrent_state = recurrent_state.detach()
        q, k, v, raw_g, beta_logits, gate, new_conv_cache, qk_pre_normalized, qk_norm_stats = (
            self._project_qkv_g_beta(x, conv_cache=conv_cache, output_final_state=True)
        )
        o, recurrent_state = self._kda_core_logical(
            q,
            k,
            v,
            raw_g,
            beta_logits,
            initial_state=recurrent_state,
            qk_pre_normalized=qk_pre_normalized,
            qk_precomputed_norm_stats=qk_norm_stats,
        )
        o = self.o_norm(o, gate)
        y = self.o_proj(o.contiguous().view(x.size(0), x.size(1), self.num_heads * self.head_dim))
        if recurrent_state is None:
            raise RuntimeError("logical KDA path did not return a recurrent_state")
        if recurrent_state.dtype != self.state_dtype:
            recurrent_state = recurrent_state.to(dtype=self.state_dtype)
        if y.dtype != x.dtype:
            y = y.to(dtype=x.dtype)
        new_memory = {
            "conv": detach_state_tree(new_conv_cache),
            "recurrent_state": recurrent_state.detach(),
        }
        return y, new_memory

    def forward_prefill(self, x, max_cache_len=None, cache_dtype=None):
        q, k, v, raw_g, beta_logits, gate, conv_cache, qk_pre_normalized, qk_norm_stats = (
            self._project_qkv_g_beta(x, conv_cache={}, output_final_state=True)
        )
        o, recurrent_state = self._kda_core(
            q,
            k,
            v,
            raw_g,
            beta_logits,
            output_final_state=True,
            qk_pre_normalized=qk_pre_normalized,
            qk_precomputed_norm_stats=qk_norm_stats,
        )
        o = self.o_norm(o, gate)
        y = self.o_proj(o.contiguous().view(x.size(0), x.size(1), self.num_heads * self.head_dim))
        if cache_dtype is not None:
            recurrent_state = recurrent_state.to(dtype=_resolve_inference_dtype(cache_dtype))
        elif recurrent_state is not None and recurrent_state.dtype != self.state_dtype:
            recurrent_state = recurrent_state.to(dtype=self.state_dtype)
        if y.dtype != x.dtype:
            y = y.to(dtype=x.dtype)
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
        q, k, v, raw_g, beta_logits, gate, new_conv_cache, _, _ = self._project_qkv_g_beta(
            x, conv_cache=conv_cache, output_final_state=True
        )
        g, beta = self._activate_gate_beta(raw_g, beta_logits, q.dtype)
        o, recurrent_state = kda_recurrent_reference(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            initial_state=recurrent_state,
            output_final_state=True,
            scale=self.head_dim ** -0.5,
        )
        o = self.o_norm(o, gate)
        y = self.o_proj(o.contiguous().view(x.size(0), 1, self.num_heads * self.head_dim))
        if recurrent_state is not None and recurrent_state.dtype != self.state_dtype:
            recurrent_state = recurrent_state.to(dtype=self.state_dtype)
        if y.dtype != x.dtype:
            y = y.to(dtype=x.dtype)
        new_cache = {
            "kind": "kda",
            "conv": new_conv_cache,
            "recurrent_state": recurrent_state,
            "seq_len": seq_len + 1,
            "max_seq_len": int(cache.get("max_seq_len", seq_len + 1)) if cache is not None else seq_len + 1,
            "preallocated": False,
        }
        return y, new_cache
