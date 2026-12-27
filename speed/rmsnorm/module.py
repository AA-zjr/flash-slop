from __future__ import annotations

import os
from typing import Any

import torch
import torch.nn as nn

from speed.runtime.logging import log_rank0

from .native import NativeRMSNorm, rmsnorm_ref
from .triton_kernel import (
    MAX_FUSED_RMSNORM_COLS,
    can_fuse_add_rmsnorm,
    fused_add_rmsnorm,
    fused_rmsnorm,
)

# Kept in module globals so speed/landmark/mla_unified/adapter.py can inspect
# getattr(norm.forward, "__globals__", {}).get("TE_RMSNORM_BACKEND").
TE_RMSNORM_BACKEND: str = os.environ.get("RMSNORM_BACKEND", "auto").lower()
USE_TE_RMSNORM: bool = False
TE_RMSNORM_IMPORT_ERROR: str | None = None
_TE_RMSNORM_BASE: Any = None

try:
    from transformer_engine.pytorch import RMSNorm as _te_rmsnorm_cls

    _TE_RMSNORM_BASE = _te_rmsnorm_cls
    USE_TE_RMSNORM = True
except Exception as _exc:
    _TE_RMSNORM_BASE = None
    USE_TE_RMSNORM = False
    TE_RMSNORM_IMPORT_ERROR = repr(_exc)


if USE_TE_RMSNORM:

    class RMSNorm(_TE_RMSNORM_BASE):
        """TE fused RMSNorm with a state-dict-compatible `weight` parameter."""

        def __init__(self, dim: int, eps: float = 1e-5, fuse_rmsnorm: bool = True):
            # Construct on CPU so the existing model.to(device, dtype) flow remains
            # authoritative and CPU configuration remains import-safe.
            super().__init__(int(dim), eps=float(eps), device="cpu")
            self.dim = int(dim)
            self.eps = float(eps)
            self.fuse_rmsnorm = bool(fuse_rmsnorm)

        def _can_use_triton(self, x):
            return (
                self.fuse_rmsnorm
                and TE_RMSNORM_BACKEND == "triton"
                and x.is_cuda
                and self.weight.is_cuda
                and x.size(-1) == self.dim
                and 0 < self.dim <= MAX_FUSED_RMSNORM_COLS
                and x.dtype in (torch.float16, torch.bfloat16, torch.float32)
                and self.weight.dtype in (torch.float16, torch.bfloat16, torch.float32)
            )

        def can_fuse_residual_add(self, residual: torch.Tensor, delta: torch.Tensor) -> bool:
            return (
                self.fuse_rmsnorm
                and TE_RMSNORM_BACKEND != "eager"
                and residual.size(-1) == self.dim
                and can_fuse_add_rmsnorm(residual, delta, self.weight)
            )

        def forward_add(self, residual: torch.Tensor, delta: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            if self.can_fuse_residual_add(residual, delta):
                return fused_add_rmsnorm(residual, delta, self.weight, self.eps)
            x_sum = residual + delta
            return x_sum, self.forward(x_sum)

        def forward(self, x):
            if self.fuse_rmsnorm and TE_RMSNORM_BACKEND in ("te", "auto") and x.is_cuda:
                return super().forward(x)
            if self._can_use_triton(x):
                return fused_rmsnorm(x, self.weight, self.eps)
            return rmsnorm_ref(x, self.weight, self.eps)

else:

    class RMSNorm(nn.Module):
        """Fused Triton / eager RMSNorm when Transformer Engine is unavailable."""

        def __init__(self, dim: int, eps: float = 1e-5, fuse_rmsnorm: bool = True):
            super().__init__()
            self.dim = int(dim)
            self.weight = nn.Parameter(torch.ones(int(dim)))
            self.eps = float(eps)
            self.fuse_rmsnorm = bool(fuse_rmsnorm)

        def _can_use_fused(self, x):
            return (
                self.fuse_rmsnorm
                and TE_RMSNORM_BACKEND != "eager"
                and x.is_cuda
                and self.weight.is_cuda
                and x.size(-1) == self.dim
                and 0 < self.dim <= MAX_FUSED_RMSNORM_COLS
                and x.dtype in (torch.float16, torch.bfloat16, torch.float32)
                and self.weight.dtype in (torch.float16, torch.bfloat16, torch.float32)
            )

        def can_fuse_residual_add(self, residual: torch.Tensor, delta: torch.Tensor) -> bool:
            return (
                self.fuse_rmsnorm
                and TE_RMSNORM_BACKEND != "eager"
                and residual.size(-1) == self.dim
                and can_fuse_add_rmsnorm(residual, delta, self.weight)
            )

        def forward_add(self, residual: torch.Tensor, delta: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            if self.can_fuse_residual_add(residual, delta):
                return fused_add_rmsnorm(residual, delta, self.weight, self.eps)
            x_sum = residual + delta
            return x_sum, self.forward(x_sum)

        def forward(self, x):
            if self._can_use_fused(x):
                return fused_rmsnorm(x, self.weight, self.eps)
            return rmsnorm_ref(x, self.weight, self.eps)


def validate_rmsnorm_backend(
    backend: str | None = None,
    *,
    use_te: bool | None = None,
) -> str:
    """Validate RMSNORM_BACKEND setting and warn if TE fallback occurs."""
    resolved = TE_RMSNORM_BACKEND if backend is None else str(backend).lower()
    te_available = USE_TE_RMSNORM if use_te is None else bool(use_te)
    if resolved not in ("auto", "te", "triton", "eager"):
        raise RuntimeError("RMSNORM_BACKEND must be one of: auto, te, triton, eager")
    if resolved == "te" and not te_available:
        log_rank0(
            "⚠️ RMSNORM_BACKEND=te requested but Transformer Engine is unavailable; "
            "using Triton RMSNorm fallback."
        )
    return resolved


def resolve_effective_rmsnorm_backend(
    *,
    fuse_rmsnorm: bool,
    max_dim: int,
    device: str,
    backend: str | None = None,
    use_te: bool | None = None,
) -> str:
    """Return the effective runtime RMSNorm backend ('te', 'triton', or 'eager')."""
    resolved = TE_RMSNORM_BACKEND if backend is None else str(backend).lower()
    te_available = USE_TE_RMSNORM if use_te is None else bool(use_te)
    effective = "eager"
    if bool(fuse_rmsnorm) and resolved != "eager" and str(device).startswith("cuda"):
        if te_available and resolved in ("te", "auto"):
            effective = "te"
        elif 0 < int(max_dim) <= MAX_FUSED_RMSNORM_COLS:
            effective = "triton"
    return effective


def _parent_for_fqn(root: nn.Module, fqn: str) -> nn.Module:
    cur: Any = root
    for part in str(fqn).split(".")[:-1]:
        modules = getattr(cur, "_modules", {})
        cur = modules[part] if part in modules else getattr(cur, part)
    return cur


def install_rmsnorm_optimizations(
    root: nn.Module,
    *,
    fuse_rmsnorm: bool = True,
    backend: str | None = None,
) -> int:
    """Upgrade every canonical NativeRMSNorm under `root` to accelerated RMSNorm.

    Preserves exact parameter values, device, dtype, requires_grad, eps, training
    mode, and state_dict key (`weight`).
    """
    if backend is not None:
        validate_rmsnorm_backend(backend)
    upgraded = 0
    for fqn, mod in list(root.named_modules()):
        if type(mod) is not NativeRMSNorm:
            continue
        new_norm = RMSNorm(
            mod.dim,
            eps=mod.eps,
            fuse_rmsnorm=bool(fuse_rmsnorm and mod.fuse_rmsnorm),
        )
        new_norm = new_norm.to(device=mod.weight.device, dtype=mod.weight.dtype)
        with torch.no_grad():
            new_norm.weight.copy_(mod.weight)
        new_norm.weight.requires_grad_(mod.weight.requires_grad)
        new_norm.train(mod.training)
        if not fqn:
            break
        parent = _parent_for_fqn(root, fqn)
        child_name = fqn.split(".")[-1]
        setattr(parent, child_name, new_norm)
        upgraded += 1
    return upgraded
