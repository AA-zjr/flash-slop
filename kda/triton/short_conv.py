"""Fused short-conv backends — optimization for ``train.kda.short_conv``.

Moved verbatim from the former monolithic ``train.py`` ("Optional Flash Linear
Attention short convolution backend" and "Optional Dao-AILab causal-conv1d
backend"). Both fuse causal padding + depthwise conv + activation into one
launch; FLA additionally fuses the recurrent state carry.

Neither probe raises on a missing package: the flags stay False and
``train.kda.short_conv`` keeps its pure-PyTorch path.
"""

from __future__ import annotations


USE_FLA_CONV = False
FLA_CONV_IMPORT_ERROR = None
try:
    from fla.modules.convolution import causal_conv1d as fla_causal_conv1d
    USE_FLA_CONV = True
    print("✅ fla-core causal_conv1d detected. KDA frontend short conv can use FLA Triton.")
except Exception as e:
    FLA_CONV_IMPORT_ERROR = repr(e)
    print(f"⚠️ fla-core causal_conv1d unavailable: {FLA_CONV_IMPORT_ERROR}.")


# ===========================================================================
# Optional Dao-AILab causal-conv1d backend
# ===========================================================================
USE_CAUSAL_CONV1D = False
CAUSAL_CONV1D_IMPORT_ERROR = None
try:
    from causal_conv1d import causal_conv1d_fn
    USE_CAUSAL_CONV1D = True
    print("✅ causal-conv1d detected. KDA short conv can fuse causal padding + depthwise conv + SiLU.")
except Exception as e:
    CAUSAL_CONV1D_IMPORT_ERROR = repr(e)
    print(f"⚠️ Dao causal-conv1d unavailable: {CAUSAL_CONV1D_IMPORT_ERROR}. FLA/PyTorch short-conv backends remain available.")
