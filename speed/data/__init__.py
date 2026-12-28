"""Standalone, minimal-API data pipeline package for SBSTRUCT1 online-FIM training."""

from __future__ import annotations

from .external_val import (
    DEFAULT_EXTERNAL_VAL_AXES,
    EXTVAL_SCHEMA,
    ExternalValAxisPack,
    ExternalValSuite,
    evaluate_external_val,
    load_external_val_pack,
    save_external_val_axis,
    write_external_val_manifest,
)

DATA_SOURCE_FILES = (
    "speed/data/__init__.py",
    "speed/data/curriculum.py",
    "speed/data/external_val.py",
    "speed/data/pipeline.py",
    "speed/data/sbstruct.py",
    "speed/data/tokenizer.py",
)

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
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
