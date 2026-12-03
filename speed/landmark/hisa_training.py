"""Compatibility shim — implementation moved to ``train.mla.landmarkhisa_training``.

Landmark Attention and HISA now live inside the MLA package as a private
capability layer. This module keeps the historical ``speed.landmark`` import
path resolvable for ``train.py`` and ``tests/landmark`` without duplicating code.
"""

import sys as _sys

from train.mla.landmark import hisa_training as _impl

_sys.modules[__name__] = _impl
