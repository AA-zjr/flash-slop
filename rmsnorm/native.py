"""Original (reference) RMSNorm.

Pure PyTorch, no third-party operator dependency. This is the numerical gold
standard for ``train.rmsnorm.triton.rmsnorm``.
"""

from __future__ import annotations

import torch
import torch.nn as nn


def rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Functional RMSNorm over the last dimension, computed in fp32."""
    x_float = x.float()
    y = x_float * torch.rsqrt(x_float.pow(2).mean(-1, keepdim=True) + float(eps))
    return y.to(dtype=x.dtype) * weight.to(dtype=x.dtype)


class RMSNorm(nn.Module):
    """RMSNorm with a state-dict-compatible ``weight`` parameter."""

    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(self.dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return rmsnorm(x, self.weight, self.eps)

    def extra_repr(self) -> str:
        return f"dim={self.dim}, eps={self.eps}"
