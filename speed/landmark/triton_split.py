"""Compatibility shim — implementation moved to ``train.mla.landmarktriton_split``.

Landmark Attention and HISA now live inside the MLA package as a private
capability layer. This module keeps the historical ``speed.landmark`` import
path resolvable for ``train.py`` and ``tests/landmark`` without duplicating code.
"""

import sys as _sys

from train.mla.landmark import triton_split as _impl

_sys.modules[__name__] = _impl
