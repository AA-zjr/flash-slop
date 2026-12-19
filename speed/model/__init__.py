"""Pure-native GPT model package (config, block, GPT)."""

from __future__ import annotations

from .block import Block
from .config import GPTConfig
from .gpt import GPT

MODEL_SOURCE_FILES: tuple[str, ...] = (
    "speed/model/__init__.py",
    "speed/model/block.py",
    "speed/model/config.py",
    "speed/model/gpt.py",
    "speed/model/recompute_planner.py",
    "speed/model/residual_passthrough.py",
)

__all__ = [
    "Block",
    "GPT",
    "GPTConfig",
    "MODEL_SOURCE_FILES",
]
