from __future__ import annotations

from .config import (
    _effective_remote_top_m,
    _hisa_token_prune_active,
    _resolve_dkdv_default_cfg,
    _resolve_dkdv_hoist_dp,
    _retain_detached_compressed_mla_tail,
    effective_remote_top_m,
    hisa_token_prune_active,
    validate_hisa_config,
)
from .fused_pipeline import (
    can_use_fused_mla_pipeline,
    get_mla_pipeline_stats,
    run_fused_mla_forward,
    run_fused_mla_logical_chunk,
)
from .gating import (
    FusedGateLinearFunc,
    MLAGateConfig,
    _expand_gate_torch,
    _gate_kind,
    activate_sdpa_output_gate,
    apply_sdpa_output_gate,
    compute_sdpa_output_gate_dim,
    fused_gate_linear,
    normalize_gated_attention_config,
    project_gated_output,
    shape_sdpa_output_gate_score,
)
from .mola import (
    get_mola_stats,
    mola_attention,
    mola_depth_merge_eager,
    mola_joint_attention_eager,
)
from .native import (
    NativeMLASelfAttention,
    apply_rope_ref,
    logical_linear_weight,
    pack_qk_ref,
)
from .optimize import install_mla_optimizations, resolve_mla_recompute_prefix
from .sm120_fp8_attn import get_mla_sm120_fp8_attn_stats

MLA_SOURCE_FILES: tuple[str, ...] = (
    "speed/mla/__init__.py",
    "speed/mla/config.py",
    "speed/mla/gating.py",
    "speed/mla/kernels_bshd.py",
    "speed/mla/mola.py",
    "speed/mla/pipeline_bf16.py",
    "speed/mla/pipeline_fp8.py",
    "speed/mla/fused_pipeline.py",
    "speed/mla/native.py",
    "speed/mla/optimize.py",
    "speed/mla/remote_router_triton.py",
    "speed/mla/sm120_fp8_attn.py",
    "speed/mla/ncu_debug.py",
)

__all__ = [
    "FusedGateLinearFunc",
    "MLAGateConfig",
    "MLA_SOURCE_FILES",
    "NativeMLASelfAttention",
    "activate_sdpa_output_gate",
    "apply_rope_ref",
    "apply_sdpa_output_gate",
    "can_use_fused_mla_pipeline",
    "compute_sdpa_output_gate_dim",
    "effective_remote_top_m",
    "fused_gate_linear",
    "get_mla_pipeline_stats",
    "get_mla_sm120_fp8_attn_stats",
    "get_mola_stats",
    "hisa_token_prune_active",
    "install_mla_optimizations",
    "logical_linear_weight",
    "mola_attention",
    "mola_depth_merge_eager",
    "mola_joint_attention_eager",
    "normalize_gated_attention_config",
    "pack_qk_ref",
    "project_gated_output",
    "resolve_mla_recompute_prefix",
    "run_fused_mla_forward",
    "run_fused_mla_logical_chunk",
    "shape_sdpa_output_gate_score",
    "validate_hisa_config",
]
