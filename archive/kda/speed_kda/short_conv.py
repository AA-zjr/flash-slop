"""Depthwise causal short convolution used before KDA q/k/v activations."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..logical_context import normalize_dao_conv_initial_state
from .backends import (
    USE_CAUSAL_CONV1D,
    USE_FLA_CONV,
    causal_conv1d_fn,
    fla_causal_conv1d,
)
from .native import NativeCausalDepthwiseShortConv1d


def upgrade_short_conv_to_accelerated(
    mod: NativeCausalDepthwiseShortConv1d,
    *,
    backend: str = "fla",
    use_fused: bool = True,
) -> "CausalDepthwiseShortConv1d":
    """Upgrade a pure NativeCausalDepthwiseShortConv1d to Dao/FLA accelerated conv."""
    if isinstance(mod, CausalDepthwiseShortConv1d):
        return mod
    ref_w = mod.conv.weight
    acc = CausalDepthwiseShortConv1d(
        mod.hidden_size,
        mod.kernel_size,
        backend=backend,
        use_fused=use_fused,
    ).to(device=ref_w.device, dtype=ref_w.dtype)
    with torch.no_grad():
        acc.conv.weight.copy_(mod.conv.weight)
        if mod.conv.bias is not None and acc.conv.bias is not None:
            acc.conv.bias.copy_(mod.conv.bias)
    acc.conv.weight.requires_grad_(mod.conv.weight.requires_grad)
    if mod.conv.bias is not None and acc.conv.bias is not None:
        acc.conv.bias.requires_grad_(mod.conv.bias.requires_grad)
    acc.train(mod.training)
    return acc


class CausalDepthwiseShortConv1d(nn.Module):
    """Depthwise causal short convolution used before KDA q/k/v activations."""
    def __init__(self, hidden_size, kernel_size=4, backend="fla", use_fused=True):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.kernel_size = int(kernel_size)
        self.backend = str(backend).lower()
        self.use_fused = bool(use_fused)
        if self.backend in ("causal_conv1d", "causal-conv1d"):
            self.backend = "dao"
        if self.backend in ("pytorch", "eager"):
            self.backend = "torch"
        if self.backend not in ("fla", "dao", "torch", "auto"):
            raise RuntimeError("KDA_CONV_BACKEND must be one of: fla, dao, torch, auto")
        self.conv = nn.Conv1d(
            self.hidden_size,
            self.hidden_size,
            kernel_size=self.kernel_size,
            groups=self.hidden_size,
            bias=True,
        )

    def _can_use_fla(self, x, activation):
        return (
            self.backend in ("fla", "auto")
            and USE_FLA_CONV
            and x.is_cuda
            and activation in (None, "silu", "swish")
            and x.dtype in (torch.float16, torch.bfloat16, torch.float32)
        )

    def _can_use_dao(self, x, activation):
        return (
            self.backend in ("dao", "auto")
            and self.use_fused
            and USE_CAUSAL_CONV1D
            and x.is_cuda
            and self.kernel_size in (2, 3, 4)
            and activation in (None, "silu", "swish")
            and x.dtype in (torch.float16, torch.bfloat16, torch.float32)
        )

    def _conv_weight_bias(self, dtype):
        weight = self.conv.weight.squeeze(1)
        bias = self.conv.bias
        if weight.dtype != dtype:
            weight = weight.to(dtype=dtype)
        if bias is not None and bias.dtype != dtype:
            bias = bias.to(dtype=dtype)
        return weight, bias

    @torch._dynamo.disable
    def _fla_forward(self, x, activation):
        weight, bias = self._conv_weight_bias(x.dtype)
        y, _ = fla_causal_conv1d(
            x=x,
            weight=weight,
            bias=bias,
            activation=activation,
            backend="triton",
        )
        return y

    @torch._dynamo.disable
    def _fla_forward_with_state(self, x, cache, activation, output_final_state):
        weight, bias = self._conv_weight_bias(x.dtype)
        y, final_state = fla_causal_conv1d(
            x=x,
            weight=weight,
            bias=bias,
            initial_state=cache,
            output_final_state=output_final_state,
            activation=activation,
            backend="triton",
        )
        return y, final_state

    @torch._dynamo.disable
    def _fused_forward(self, x_c, activation):
        weight, bias = self._conv_weight_bias(x_c.dtype)
        return causal_conv1d_fn(x_c, weight, bias, activation=activation)

    @torch._dynamo.disable
    def _fused_forward_with_state(self, x_c, prefix, activation):
        weight, bias = self._conv_weight_bias(x_c.dtype)
        return causal_conv1d_fn(
            x_c,
            weight,
            bias,
            initial_states=prefix,
            return_final_states=True,
            activation=activation,
        )

    def _fla_cache(self, cache, x):
        if cache is None:
            return None
        cache = cache.to(dtype=x.dtype, device=x.device)
        if cache.size(-1) == self.kernel_size:
            return cache
        if cache.size(-1) == self.kernel_size - 1:
            return F.pad(cache, (1, 0))
        raise RuntimeError(
            f"KDA short-conv cache length {cache.size(-1)} is incompatible with kernel_size={self.kernel_size}"
        )

    def _prefix_cache(self, cache, x_c):
        try:
            return normalize_dao_conv_initial_state(
                cache,
                x_c,
                state_width=self.kernel_size - 1,
            )
        except ValueError as exc:
            raise RuntimeError(
                f"KDA short-conv cache is incompatible with kernel_size={self.kernel_size}: {exc}"
            ) from exc

    def forward(self, x, activation=None):
        # x: [B, T, C]. FLA keeps causal padding + conv + activation fused.
        if self._can_use_fla(x, activation):
            return self._fla_forward(x, activation)
        x_c = x.transpose(1, 2)
        if self._can_use_dao(x_c, activation):
            return self._fused_forward(x_c, activation).transpose(1, 2)
        x_pad = F.pad(x_c, (self.kernel_size - 1, 0))
        y = self.conv(x_pad).transpose(1, 2)
        return F.silu(y) if activation in ("silu", "swish") else y

    def forward_with_state(self, x, cache=None, output_final_state=False, activation=None):
        if self._can_use_fla(x, activation):
            y, final_state = self._fla_forward_with_state(
                x,
                self._fla_cache(cache, x),
                activation,
                output_final_state,
            )
            return y, final_state.detach() if output_final_state and final_state is not None else None

        x_c = x.transpose(1, 2)
        prefix = self._prefix_cache(cache, x_c)
        if self._can_use_dao(x_c, activation):
            y, final_state = self._fused_forward_with_state(x_c, prefix, activation)
            new_cache = final_state.detach() if output_final_state else None
            return y.transpose(1, 2), new_cache
        x_full = torch.cat([prefix, x_c], dim=-1)
        y = self.conv(x_full).transpose(1, 2)
        y = F.silu(y) if activation in ("silu", "swish") else y
        # clone, not a view: a detached slice still pins the whole
        # [B, C, T + W - 1] conv input storage in the cache.
        new_cache = (
            x_full[:, :, -(self.kernel_size - 1):].detach().clone()
            if output_final_state else None
        )
        return y, new_cache
