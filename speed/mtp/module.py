"""DeepSeek-style Multi-Token Prediction (MTP) module and builder."""

from __future__ import annotations

from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F


class _FallbackRMSNorm(nn.Module):
    """Minimal pure-PyTorch RMSNorm used only when neither rmsnorm_cls nor speed.rmsnorm is supplied."""

    def __init__(self, dim: int, eps: float = 1e-5, fuse_rmsnorm: bool = True):
        super().__init__()
        self.dim = int(dim)
        self.weight = nn.Parameter(torch.ones(int(dim)))
        self.eps = float(eps)
        self.fuse_rmsnorm = bool(fuse_rmsnorm)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return y.to(dtype=x.dtype) * self.weight.to(dtype=x.dtype)


def _resolve_default_rmsnorm_cls() -> Any:
    try:
        from speed.rmsnorm.native import NativeRMSNorm

        return NativeRMSNorm
    except Exception:
        return _FallbackRMSNorm


def _default_checkpoint(fn: Callable[..., Any], *args: Any) -> Any:
    try:
        from speed.loop2.checkpoint import activation_checkpoint

        return activation_checkpoint(fn, *args)
    except Exception:
        return torch.utils.checkpoint.checkpoint(fn, *args, use_reentrant=False)


class MTPModule(nn.Module):
    """DeepSeek-style sequential MTP module.

    For depth d, the module combines the previous-depth representation h_i^{d-1}
    with the shared embedding of the teacher-forced token x_{i+d}, runs one
    causal Transformer block, and uses the shared lm_head outside this module to
    predict x_{i+d+1}. Embedding and output head are physically shared with the
    main model.
    """

    def __init__(
        self,
        config: Any,
        depth_idx: int,
        *,
        block_cls: Callable[..., nn.Module],
        rmsnorm_cls: Any = None,
        checkpoint_fn: Callable[..., Any] | None = None,
    ):
        super().__init__()
        self.depth_idx = int(depth_idx)
        norm_cls = (
            rmsnorm_cls if rmsnorm_cls is not None else _resolve_default_rmsnorm_cls()
        )
        fuse_rmsnorm = bool(getattr(config, "fuse_rmsnorm", True))
        self.h_norm = norm_cls(config.n_embd, fuse_rmsnorm=fuse_rmsnorm)
        self.e_norm = norm_cls(config.n_embd, fuse_rmsnorm=fuse_rmsnorm)
        self.h_proj = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.e_proj = nn.Linear(config.n_embd, config.n_embd, bias=False)
        # Use the same token mixer family as the trunk. layer_idx is offset so
        # MTP modules do not accidentally alias the final trunk-layer schedule.
        self.block = block_cls(config, layer_idx=int(config.n_layer) + int(depth_idx))
        self._checkpoint_fn = checkpoint_fn

    def forward(
        self,
        prev_hidden: torch.Tensor,
        future_emb: torch.Tensor,
        checkpoint_block: bool = False,
        pad_tail: int = 0,
    ) -> torch.Tensor:
        pad_tail = int(pad_tail)
        if prev_hidden.size(1) % 16 != 0 and pad_tail > 0:
            align_pad = min(pad_tail, (16 - prev_hidden.size(1) % 16) % 16)
            prev_hidden = F.pad(prev_hidden, (0, 0, 0, align_pad))
            future_emb = F.pad(future_emb, (0, 0, 0, align_pad))
            x = self.h_proj(self.h_norm(prev_hidden)) + self.e_proj(
                self.e_norm(future_emb)
            )
            if align_pad > 0:
                x = x.clone()
                x[:, -align_pad:, :] = 0
            rem_pad = pad_tail - align_pad
            if rem_pad > 0:
                x = F.pad(x, (0, 0, 0, rem_pad))
        else:
            x = self.h_proj(self.h_norm(prev_hidden)) + self.e_proj(
                self.e_norm(future_emb)
            )
            if pad_tail > 0:
                x = F.pad(x, (0, 0, 0, pad_tail))
        if checkpoint_block and self.training:
            ckpt_fn = (
                self._checkpoint_fn
                if self._checkpoint_fn is not None
                else _default_checkpoint
            )
            return ckpt_fn(self.block, x)
        return self.block(x)


def build_mtp_modules(
    config: Any,
    *,
    block_cls: Callable[..., nn.Module],
    rmsnorm_cls: Any = None,
    checkpoint_fn: Callable[..., Any] | None = None,
) -> nn.ModuleList:
    """Build the configured ModuleList of sequential MTP modules."""
    depth = max(0, int(getattr(config, "mtp_depth", 0)))
    return nn.ModuleList(
        [
            MTPModule(
                config,
                depth_idx=i + 1,
                block_cls=block_cls,
                rmsnorm_cls=rmsnorm_cls,
                checkpoint_fn=checkpoint_fn,
            )
            for i in range(depth)
        ]
    )
