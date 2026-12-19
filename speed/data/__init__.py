"""Standalone, minimal-API data pipeline package for SBSTRUCT1 online-FIM training."""

from __future__ import annotations

from .pipeline import evaluate_holdout, open_train_stream
from .sbstruct import StructuredOnlinePacker, dataset_manifest
from .tokenizer import load_tokenizer

DATA_SOURCE_FILES = (
    "speed/data/__init__.py",
    "speed/data/pipeline.py",
    "speed/data/sbstruct.py",
    "speed/data/tokenizer.py",
)

__all__ = [
    "DATA_SOURCE_FILES",
    "StructuredOnlinePacker",
    "dataset_manifest",
    "evaluate_holdout",
    "load_tokenizer",
    "open_train_stream",
]
