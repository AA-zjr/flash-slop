"""Original (reference) causal depthwise short convolution.

Pure PyTorch — no fla, no Dao causal-conv1d. This is the numerical gold
standard for ``train.kda.triton.short_conv`` and for the fused conv + L2Norm
kernel in ``train.kda.triton.fused_conv_l2norm_d128``.

Used before the KDA q/k/v activations. Input and output are ``[B, T, C]``; the
recurrent carry is the last ``kernel_size - 1`` conv *inputs* in Dao layout
``[B, C, W-1]``.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..common import normalize_dao_conv_initial_state


class CausalDepthwiseShortConv1d(nn.Module):
    """Depthwise causal short convolution used before KDA q/k/v activations."""

    def __init__(self, hidden_size: int, kernel_size: int = 4):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.kernel_size = int(kernel_size)
        if self.kernel_size < 1:
            raise RuntimeError("short-conv kernel_size must be positive")
        self.conv = nn.Conv1d(
            self.hidden_size,
            self.hidden_size,
            kernel_size=self.kernel_size,
            groups=self.hidden_size,
            bias=True,
        )

    def conv_weight_bias(self, dtype):
        """Depthwise weight as ``[C, K]`` plus bias, cast to ``dtype``."""
        weight = self.conv.weight.squeeze(1)
        bias = self.conv.bias
        if weight.dtype != dtype:
            weight = weight.to(dtype=dtype)
        if bias is not None and bias.dtype != dtype:
            bias = bias.to(dtype=dtype)
        return weight, bias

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

    @staticmethod
    def _maybe_silu(y, activation):
        return F.silu(y) if activation in ("silu", "swish") else y

    def forward(self, x: torch.Tensor, activation: str | None = None) -> torch.Tensor:
        """``x``: ``[B, T, C]`` -> ``[B, T, C]`` with causal zero padding."""
        x_c = x.transpose(1, 2)
        x_pad = F.pad(x_c, (self.kernel_size - 1, 0))
        return self._maybe_silu(self.conv(x_pad).transpose(1, 2), activation)

    def forward_with_state(
        self,
        x: torch.Tensor,
        cache: torch.Tensor | None = None,
        output_final_state: bool = False,
        activation: str | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Conv over ``cache ++ x``; return the new ``[B, C, W-1]`` carry."""
        x_c = x.transpose(1, 2)
        prefix = self._prefix_cache(cache, x_c)
        x_full = torch.cat([prefix, x_c], dim=-1)
        y = self._maybe_silu(self.conv(x_full).transpose(1, 2), activation)
        # clone, not a view: a detached slice still pins the whole
        # [B, C, T + W - 1] conv input storage in the cache.
        new_cache = (
            x_full[:, :, -(self.kernel_size - 1):].detach().clone()
            if output_final_state else None
        )
        return y, new_cache
