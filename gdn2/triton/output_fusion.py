from __future__ import annotations

import types

import torch

from ..native import HeadwiseRMSNormGated
from .gdn2_core import iter_gdn2_modules

try:
    from ...kda.triton.headwise_rmsnorm_gated import (
        MAX_FUSED_NORM_GATE_COLS,
        fused_headwise_rmsnorm_gated,
    )
    FUSION_AVAILABLE = True
    _FUSION_IMPORT_ERROR = None
except Exception as exc:
    fused_headwise_rmsnorm_gated = None
    MAX_FUSED_NORM_GATE_COLS = 1024
    FUSION_AVAILABLE = False
    _FUSION_IMPORT_ERROR = repr(exc)

_FUSED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def can_fuse_output_norm(norm: HeadwiseRMSNormGated, x: torch.Tensor, gate: torch.Tensor) -> bool:
    return (
        FUSION_AVAILABLE
        and x.is_cuda
        and x.device == gate.device == norm.weight.device
        and x.shape == gate.shape
        and x.size(-1) == norm.head_dim
        and 0 < norm.head_dim <= MAX_FUSED_NORM_GATE_COLS
        and x.dtype in _FUSED_DTYPES
        and gate.dtype in _FUSED_DTYPES
        and norm.weight.dtype in _FUSED_DTYPES
    )


def apply_fused_headwise_rmsnorm_gated(norm: HeadwiseRMSNormGated, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    if can_fuse_output_norm(norm, x, gate):
        return fused_headwise_rmsnorm_gated(x, gate, norm.weight, norm.eps)
    return HeadwiseRMSNormGated.forward(norm, x, gate)


def install_fused_gdn2_output_norm(root) -> int:
    if not FUSION_AVAILABLE:
        raise RuntimeError(f"Fused GDN-2 output norm unavailable: {_FUSION_IMPORT_ERROR}")
    installed = 0
    for attn in iter_gdn2_modules(root, require=False):
        changed = bool(getattr(attn, "_force_eager_out_norm", False))
        attn._force_eager_out_norm = False
        norm = getattr(attn, "o_norm", None)
        if isinstance(norm, HeadwiseRMSNormGated) and not getattr(norm, "_gdn2_fused", False):
            norm.forward = types.MethodType(apply_fused_headwise_rmsnorm_gated, norm)
            norm._gdn2_fused = True
            changed = True
        if changed:
            installed += 1
    return installed


def restore_eager_output_norm(root) -> int:
    restored = 0
    for attn in iter_gdn2_modules(root, require=False):
        was_auto_fused = bool(getattr(attn, "fused", False)) and not getattr(attn, "_force_eager_out_norm", False)
        attn._force_eager_out_norm = True
        norm = getattr(attn, "o_norm", None)
        was_patched = isinstance(norm, HeadwiseRMSNormGated) and getattr(norm, "_gdn2_fused", False)
        if was_patched:
            norm.__dict__.pop("forward", None)
            norm.__dict__.pop("_gdn2_fused", None)
        if was_auto_fused or was_patched:
            restored += 1
    return restored
