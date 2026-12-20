"""Gated DeltaNet 2 (GDN-2).

Pure PyTorch canonical parameters & function pool live in ``speed.gdn2.native``
(zero dependency on Triton/FLA/TE/FP8). Optimizations live in
``speed.gdn2.optimize`` and ``speed.gdn2.triton`` and explicitly import native.
"""

from __future__ import annotations

from .cuda_intracard_cp import (
    GDN2IntraCPCache,
    GDN2IntraCPConfig,
    get_intracard_cp_stats,
    load_gdn2_intracard_cp_ext,
    parse_intracard_cp_env,
)
from .cuda_kernels import (
    GDN2CudaConfig,
    get_gdn2_cuda_stats,
    load_gdn2_cuda_ext,
    parse_gdn2_cuda_env,
)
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
    "speed/gdn2/autocp.py",
    "speed/gdn2/cuda_build.py",
    "speed/gdn2/cuda_intracard_cp.py",
    "speed/gdn2/cuda_kernels.py",
    "speed/gdn2/cuobjdump.py",
    "speed/gdn2/native.py",
    "speed/gdn2/short_conv.py",
    "speed/gdn2/optimize.py",
    "speed/gdn2/triton/__init__.py",
    "speed/gdn2/triton/beta_guard.py",
    "speed/gdn2/triton/chunk_gdn2.py",
    "speed/gdn2/triton/frontend_fusion.py",
    "speed/gdn2/triton/fused_conv_norm.py",
    "speed/gdn2/triton/gdn2_core.py",
    "speed/gdn2/triton/gdn2_replay_bwd.py",
    "speed/gdn2/triton/gdn2_replay_fwd.py",
    "speed/gdn2/triton/headwise_rmsnorm_gated.py",
    "speed/gdn2/triton/output_fusion.py",
    "speed/src/gdn2_cuda/gdn2_bwd_cp_fused.cu",
    "speed/src/gdn2_cuda/gdn2_conv_lowrank_intra_wy.cu",
    "speed/src/gdn2_cuda/gdn2_conv_norm_bwd.cu",
    "speed/src/gdn2_cuda/gdn2_cuda.cpp",
    "speed/src/gdn2_cuda/gdn2_cuda_common.cuh",
    "speed/src/gdn2_cuda/gdn2_fwd_h_o_rmsnorm.cu",
    "speed/src/gdn2_cuda/gdn2_recompute_gate_wy.cu",
    "speed/src/gdn2_cuda/gdn2_rmsnorm_gate_bwd.cu",
    "speed/src/gdn2_intracard_cp/gdn2_cp_merge.cu",
    "speed/src/gdn2_intracard_cp/gdn2_cp_plan.cu",
    "speed/src/gdn2_intracard_cp/gdn2_cp_prepare.cu",
    "speed/src/gdn2_intracard_cp/gdn2_intracard_cp.cpp",
    "speed/src/gdn2_intracard_cp/gdn2_intracard_cp.h",
)

__all__ = [
    "GDN2_BRANCHES",
    "GDN2_SOURCE_FILES",
    "GDN2Attention",
    "GDN2CudaConfig",
    "GDN2IntraCPCache",
    "GDN2IntraCPConfig",
    "HeadwiseRMSNormGated",
    "gdn2_activate_gates",
    "gdn2_conv_prefix",
    "gdn2_conv_tail_cache",
    "gdn2_log_gate",
    "gdn2_recurrent_reference",
    "get_gdn2_cuda_stats",
    "get_gdn2_runtime_stats",
    "get_intracard_cp_stats",
    "install_gdn2_optimizations",
    "load_gdn2_cuda_ext",
    "load_gdn2_intracard_cp_ext",
    "parse_gdn2_cuda_env",
    "parse_intracard_cp_env",
]
