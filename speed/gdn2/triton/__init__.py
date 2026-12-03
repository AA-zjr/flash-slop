from __future__ import annotations

import importlib

from .chunk_gdn2 import (
    FLA_GDN2_API_SIGNATURE,
    FLA_GDN2_IMPORT_ERROR,
    FLA_GDN2_RECURRENT_SUPPORTS_GATE_FUSION,
    FLA_GDN2_RECURRENT_SUPPORTS_QK_L2NORM_FUSION,
    FLA_GDN2_RECURRENT_SUPPORTS_SAFE_GATE,
    FLA_GDN2_SUPPORTS_GATE_FUSION,
    FLA_GDN2_SUPPORTS_QK_L2NORM_FUSION,
    FLA_GDN2_SUPPORTS_REPLAY_CACHE,
    FLA_PACKAGE_VERSIONS,
    GDN2_CHUNK_SIZE,
    GDN2_REQUIRE_FLA,
    GDN2_REQUIRE_GATE_FUSION,
    USE_FLA_GDN2,
    fla_chunk_gdn2,
    fla_fused_recurrent_gdn2,
)
from .decode_graph import GraphedGDN2Decode, graph_gdn2_decode
from .frontend_fusion import (
    export_unfused_frontend,
    fuse_gdn2_frontend,
    install_fused_gdn2_frontends,
)
from .gdn2_core import (
    chunk_gdn2_core,
    install_chunk_gdn2_core,
    iter_gdn2_modules,
    restore_reference_core,
)

_LAZY = {
    "fused_qkv_conv_silu_l2norm": ".fused_conv_norm",
    "can_fuse_qkv_conv_silu_l2norm": ".fused_conv_norm",
    "fused_bw_sigmoid": ".fused_gates",
    "can_fuse_bw_sigmoid": ".fused_gates",
    "apply_fused_headwise_rmsnorm_gated": ".output_fusion",
    "install_fused_gdn2_output_norm": ".output_fusion",
    "restore_eager_output_norm": ".output_fusion",
}

__all__ = [
    "fla_chunk_gdn2",
    "fla_fused_recurrent_gdn2",
    "USE_FLA_GDN2",
    "FLA_GDN2_IMPORT_ERROR",
    "FLA_GDN2_API_SIGNATURE",
    "FLA_GDN2_SUPPORTS_GATE_FUSION",
    "FLA_GDN2_SUPPORTS_QK_L2NORM_FUSION",
    "FLA_GDN2_RECURRENT_SUPPORTS_GATE_FUSION",
    "FLA_GDN2_RECURRENT_SUPPORTS_QK_L2NORM_FUSION",
    "FLA_GDN2_RECURRENT_SUPPORTS_SAFE_GATE",
    "FLA_GDN2_SUPPORTS_REPLAY_CACHE",
    "FLA_PACKAGE_VERSIONS",
    "GDN2_CHUNK_SIZE",
    "GDN2_REQUIRE_FLA",
    "GDN2_REQUIRE_GATE_FUSION",
    "chunk_gdn2_core",
    "install_chunk_gdn2_core",
    "restore_reference_core",
    "iter_gdn2_modules",
    "fuse_gdn2_frontend",
    "install_fused_gdn2_frontends",
    "export_unfused_frontend",
    "GraphedGDN2Decode",
    "graph_gdn2_decode",
    *_LAZY.keys(),
]


def __getattr__(name: str):
    if name in _LAZY:
        mod = importlib.import_module(_LAZY[name], __name__)
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
