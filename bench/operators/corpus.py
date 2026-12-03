"""Case registry and lazy module loading."""

from __future__ import annotations

import importlib

CASE_MODULES = {
    "bf16_mlp": "train.bench.operators.modules.bf16_mlp",
    "gdn2": "train.bench.operators.modules.gdn2",
    "kda": "train.bench.operators.modules.kda",
    "mla": "train.bench.operators.modules.mla",
}


class BenchDependencyError(RuntimeError):
    """A case's owning module cannot be imported on this host."""


def load_case(name: str):
    if name not in CASE_MODULES:
        raise KeyError(f"unknown case {name!r}; available: {sorted(CASE_MODULES)}")
    module = importlib.import_module(CASE_MODULES[name])
    problem = module.availability()
    if problem is not None:
        raise BenchDependencyError(
            f"case {name!r} is unavailable on this host: {problem}"
        )
    return module
