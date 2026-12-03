"""Compatibility shim package — implementation moved to ``train.mla.landmark``.

Landmark Attention and HISA were separated out of the MLA architecture into the
MLA-private ``train.mla.landmark`` subpackage. This package keeps every
historical ``speed.landmark.*`` import path resolvable for ``train.py`` and
``tests/landmark`` by aliasing each submodule to its new home; no code is
duplicated here.

Submodules stay lazy, so importing this package does not import Triton or
initialize CUDA (see ``tests/landmark/test_import_guards.py``).
"""

from train.mla import landmark as _impl

for _name in _impl.__all__:
    globals()[_name] = getattr(_impl, _name)
del _name

__all__ = list(_impl.__all__)
