"""Gated DeltaNet 2 (GDN-2).

Pure PyTorch canonical parameters & function pool live in ``speed.gdn2.native``
(zero dependency on Triton/FLA/TE/FP8). Optimizations live in
``speed.gdn2.optimize`` and ``speed.gdn2.triton`` and explicitly import native.
"""

from __future__ import annotations

from .native import (
    GDN2_BRANCHES,
    GDN2Attention,
    HeadwiseRMSNormGated,
    gdn2_activate_gates,
    gdn2_conv_prefix,
    gdn2_conv_tail_cache,
    gdn2_log_gate,
    gdn2_recurrent_reference,
)
from .optimize import get_gdn2_runtime_stats, install_gdn2_optimizations

GDN2_SOURCE_FILES: tuple[str, ...] = (
    "speed/gdn2/__init__.py",
    "speed/gdn2/native.py",
    "speed/gdn2/short_conv.py",
    "speed/gdn2/optimize.py",
    "speed/gdn2/triton/__init__.py",
    "speed/gdn2/triton/chunk_gdn2.py",
    "speed/gdn2/triton/decode_graph.py",
    "speed/gdn2/triton/frontend_fusion.py",
    "speed/gdn2/triton/fused_conv_norm.py",
    "speed/gdn2/triton/fused_gates.py",
    "speed/gdn2/triton/gdn2_core.py",
    "speed/gdn2/triton/headwise_rmsnorm_gated.py",
    "speed/gdn2/triton/output_fusion.py",
)

__all__ = [
    "GDN2_BRANCHES",
    "GDN2_SOURCE_FILES",
    "GDN2Attention",
    "HeadwiseRMSNormGated",
    "gdn2_activate_gates",
    "gdn2_conv_prefix",
    "gdn2_conv_tail_cache",
    "gdn2_log_gate",
    "gdn2_recurrent_reference",
    "get_gdn2_runtime_stats",
    "install_gdn2_optimizations",
]
