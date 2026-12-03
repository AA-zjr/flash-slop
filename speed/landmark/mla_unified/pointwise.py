"""Compatibility shim — implementation moved to ``train.mla.landmark.mla_unifiedpointwise``.

Landmark Attention and HISA now live inside the MLA package as a private
capability layer. This module keeps the historical ``speed.landmark`` import
path resolvable for ``train.py`` and ``tests/landmark`` without duplicating code.
"""

import sys as _sys

from train.mla.landmark.mla_unified import pointwise as _impl

_sys.modules[__name__] = _impl
