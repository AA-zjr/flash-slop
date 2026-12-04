"""Pure PyTorch RMSNorm canonical parameter schema and reference function pool.

Zero dependency on Triton, Transformer Engine, or any external accelerator.
"""

from __future__ import annotations

import torch
import torch.nn as nn


def rmsnorm_ref(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """Pure PyTorch RMSNorm reference matching TE / Triton numerical semantics."""
    x_f = x.float()
    y = x_f * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    return y.to(dtype=x.dtype) * weight.to(dtype=x.dtype)


class NativeRMSNorm(nn.Module):
    """Canonical pure-PyTorch RMSNorm holding the authoritative `weight` parameter."""

    def __init__(self, dim: int, eps: float = 1e-5, fuse_rmsnorm: bool = True):
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.fuse_rmsnorm = bool(fuse_rmsnorm)
        self.weight = nn.Parameter(torch.ones(int(dim)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return rmsnorm_ref(x, self.weight, self.eps)
