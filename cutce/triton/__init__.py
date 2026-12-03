"""Large-vocab linear cross entropy optimization backends."""

from .cut_cross_entropy import (
    CUTCE_DENSE_IGNORE,
    CUTCE_DENSE_IGNORE_GRAPH_AVAILABLE,
    CUTCE_DENSE_IGNORE_GRAPH_ERROR,
    CUTCE_FILTER_EPS,
    CUTCE_FUSE_MAIN_MTP,
    CUTCE_IMPL,
    CUT_CE_IMPORT_ERROR,
    CUT_CE_VERSION,
    LOSS_REQUIRE_BACKEND,
    LOSS_VALIDATION_ATOL,
    LOSS_VALIDATION_RTOL,
    USE_CUT_CE,
    cutce_call_kwargs,
    dense_ignore_linear_cross_entropy,
    linear_cross_entropy,
)
from .liger_flce import (
    LIGER_FLCE_IMPORT_ERROR,
    USE_LIGER_FLCE,
    build_liger_flce_loss,
)

__all__ = [
    "linear_cross_entropy",
    "dense_ignore_linear_cross_entropy",
    "cutce_call_kwargs",
    "build_liger_flce_loss",
    "USE_CUT_CE",
    "CUT_CE_VERSION",
    "CUT_CE_IMPORT_ERROR",
    "CUTCE_IMPL",
    "CUTCE_FILTER_EPS",
    "CUTCE_DENSE_IGNORE",
    "CUTCE_DENSE_IGNORE_GRAPH_AVAILABLE",
    "CUTCE_DENSE_IGNORE_GRAPH_ERROR",
    "CUTCE_FUSE_MAIN_MTP",
    "USE_LIGER_FLCE",
    "LIGER_FLCE_IMPORT_ERROR",
    "LOSS_REQUIRE_BACKEND",
    "LOSS_VALIDATION_ATOL",
    "LOSS_VALIDATION_RTOL",
]
