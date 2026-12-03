from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..logical_context import normalize_dao_conv_initial_state


class CausalDepthwiseShortConv1d(nn.Module):
    def __init__(self, hidden_size: int, kernel_size: int = 4):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.kernel_size = int(kernel_size)
        if self.kernel_size < 1:
            raise RuntimeError("short-conv kernel_size must be positive")
        self.conv = nn.Conv1d(
            self.hidden_size, self.hidden_size,
            kernel_size=self.kernel_size, groups=self.hidden_size, bias=True,
        )

    def conv_weight_bias(self, dtype: torch.dtype | None = None):
        w = self.conv.weight.squeeze(1)
        b = self.conv.bias
        if dtype is not None:
            w = w.to(dtype=dtype)
            b = None if b is None else b.to(dtype=dtype)
        return w, b

    def _prefix_cache(self, cache: torch.Tensor | None, x_c: torch.Tensor) -> torch.Tensor:
        w = self.kernel_size - 1
        if w == 0:
            return x_c.new_empty(x_c.shape[0], x_c.shape[1], 0)
        return normalize_dao_conv_initial_state(cache, x_c, state_width=w)

    @staticmethod
    def _activate(y: torch.Tensor, activation: str | None) -> torch.Tensor:
        if activation is None:
            return y
        if activation in ("silu", "swish"):
            return F.silu(y)
        raise ValueError(f"Unsupported short-conv activation: {activation!r}")

    def forward(self, x: torch.Tensor, activation: str | None = None) -> torch.Tensor:
        x_pad = F.pad(x.transpose(1, 2), (self.kernel_size - 1, 0))
        return self._activate(self.conv(x_pad).transpose(1, 2), activation)

    def forward_with_state(
        self,
        x: torch.Tensor,
        cache: torch.Tensor | None = None,
        output_final_state: bool = False,
        activation: str | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        x_c = x.transpose(1, 2)
        x_full = torch.cat([self._prefix_cache(cache, x_c), x_c], dim=-1)
        y = self._activate(self.conv(x_full).transpose(1, 2), activation)
        if not output_final_state:
            return y, None
        w = self.kernel_size - 1
        if w == 0:
            return y, x_c.new_empty(x_c.shape[0], x_c.shape[1], 0)
        tail = x_full[:, :, -w:].detach().transpose(1, 2).clone(memory_format=torch.contiguous_format).transpose(1, 2)
        return y, tail
