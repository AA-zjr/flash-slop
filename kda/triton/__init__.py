"""KDA optimization layer. Import explicitly to opt in.

One module per optimization, named after it:

``chunk_kda``                frozen FLA chunked delta-rule operator + SM120 policy probe
``kda_core``                 bind chunk_kda onto ``KDAAttention._kda_core`` (prefill fast path)
``headwise_rmsnorm_gated``   fused per-head RMSNorm x sigmoid(gate)
``fused_conv_l2norm_d128``   fused QKV short-conv + Q/K L2Norm with reciprocal-norm export
``short_conv``               FLA / Dao causal-conv1d backend probes
"""

from .chunk_kda import (
    FLA_KDA_API_SIGNATURE,
    FLA_KDA_IMPORT_ERROR,
    FLA_KDA_SUPPORTS_DISABLE_RECOMPUTE,
    FLA_KDA_SUPPORTS_GATE_BETA_FUSION,
    FLA_KDA_SUPPORTS_PRECOMPUTED_QK_NORM,
    FLA_RTX5090_POLICY_ACTIVE,
    FLA_RTX5090_POLICY_ID,
    USE_FLA_KDA,
    assert_fla_tilelang_dispatch_once,
    fla_chunk_kda,
    fla_fused_recurrent_kda,
)
from .fused_conv_l2norm_d128 import (
    KDA_FUSED_CONV_L2NORM_TUNING_ID,
    fused_causal_conv_qkv_l2norm_d128,
)
from .fused_conv_l2norm_d128 import (
    _logical_fused_conv_prefix as logical_fused_conv_prefix,
)
from .headwise_rmsnorm_gated import (
    MAX_FUSED_NORM_GATE_COLS,
    FusedHeadwiseRMSNormGatedFunc,
    fused_headwise_rmsnorm_gated,
)
from .kda_core import (
    chunk_kda_core,
    install_chunk_kda_core,
    iter_kda_modules,
    restore_reference_core,
)
from .short_conv import (
    CAUSAL_CONV1D_IMPORT_ERROR,
    FLA_CONV_IMPORT_ERROR,
    USE_CAUSAL_CONV1D,
    USE_FLA_CONV,
    causal_conv1d_fn,
    fla_causal_conv1d,
)

__all__ = [
    "fla_chunk_kda",
    "fla_fused_recurrent_kda",
    "USE_FLA_KDA",
    "FLA_KDA_IMPORT_ERROR",
    "FLA_KDA_API_SIGNATURE",
    "FLA_KDA_SUPPORTS_GATE_BETA_FUSION",
    "FLA_KDA_SUPPORTS_DISABLE_RECOMPUTE",
    "FLA_KDA_SUPPORTS_PRECOMPUTED_QK_NORM",
    "FLA_RTX5090_POLICY_ACTIVE",
    "FLA_RTX5090_POLICY_ID",
    "assert_fla_tilelang_dispatch_once",
    "chunk_kda_core",
    "install_chunk_kda_core",
    "restore_reference_core",
    "iter_kda_modules",
    "fused_headwise_rmsnorm_gated",
    "FusedHeadwiseRMSNormGatedFunc",
    "MAX_FUSED_NORM_GATE_COLS",
    "fused_causal_conv_qkv_l2norm_d128",
    "logical_fused_conv_prefix",
    "KDA_FUSED_CONV_L2NORM_TUNING_ID",
    "fla_causal_conv1d",
    "causal_conv1d_fn",
    "USE_FLA_CONV",
    "USE_CAUSAL_CONV1D",
    "FLA_CONV_IMPORT_ERROR",
    "CAUSAL_CONV1D_IMPORT_ERROR",
]
