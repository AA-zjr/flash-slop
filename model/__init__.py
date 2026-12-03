"""Reference model skeleton.

Single public interface: :class:`GPT`. :class:`GPTConfig` is its input, and
``Block`` / ``MTPModule`` are reachable through ``train.model.block`` and
``train.model.mtp``.
"""

from .block import Block
from .config import GPTConfig, is_kimi_kda_layer
from .gpt import GPT
from .mtp import MTPModule

__all__ = ["GPT", "GPTConfig", "Block", "MTPModule", "is_kimi_kda_layer"]
