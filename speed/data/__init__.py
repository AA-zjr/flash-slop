"""Standalone, minimal-API data pipeline package for SBSTRUCT1 online-FIM training.

Kept strictly Python-stdlib-only at import time (lazy exports via ``__getattr__``)
so ``speed.data.curriculum`` can be imported during pre-torch bootstrap.
"""

from __future__ import annotations

DATA_SOURCE_FILES = (
    "speed/data/__init__.py",
    "speed/data/curriculum.py",
    "speed/data/external_val.py",
    "speed/data/pipeline.py",
    "speed/data/sbstruct.py",
    "speed/data/tokenizer.py",
)

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "DEFAULT_EXTERNAL_VAL_AXES": ("speed.data.external_val", "DEFAULT_EXTERNAL_VAL_AXES"),
    "EXTVAL_SCHEMA": ("speed.data.external_val", "EXTVAL_SCHEMA"),
    "ExternalValAxisPack": ("speed.data.external_val", "ExternalValAxisPack"),
    "ExternalValSuite": ("speed.data.external_val", "ExternalValSuite"),
    "evaluate_external_val": ("speed.data.external_val", "evaluate_external_val"),
    "load_external_val_pack": ("speed.data.external_val", "load_external_val_pack"),
    "save_external_val_axis": ("speed.data.external_val", "save_external_val_axis"),
    "write_external_val_manifest": ("speed.data.external_val", "write_external_val_manifest"),
    "evaluate_holdout": ("speed.data.pipeline", "evaluate_holdout"),
    "open_train_stream": ("speed.data.pipeline", "open_train_stream"),
    "StructuredOnlinePacker": ("speed.data.sbstruct", "StructuredOnlinePacker"),
    "dataset_manifest": ("speed.data.sbstruct", "dataset_manifest"),
    "load_tokenizer": ("speed.data.tokenizer", "load_tokenizer"),
}


def __getattr__(name: str):
    if name in _LAZY_EXPORTS:
        import importlib

        mod_name, attr_name = _LAZY_EXPORTS[name]
        mod = importlib.import_module(mod_name)
        val = getattr(mod, attr_name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "DATA_SOURCE_FILES",
    "DEFAULT_EXTERNAL_VAL_AXES",
    "EXTVAL_SCHEMA",
    "ExternalValAxisPack",
    "ExternalValSuite",
    "StructuredOnlinePacker",
    "dataset_manifest",
    "evaluate_external_val",
    "evaluate_holdout",
    "load_external_val_pack",
    "load_tokenizer",
    "open_train_stream",
    "save_external_val_axis",
    "write_external_val_manifest",
]
