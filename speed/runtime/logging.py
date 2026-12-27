"""Lightweight stdlib-only rank-0 and verbose logging helpers."""

from __future__ import annotations

import os
from typing import Any


def is_rank0() -> bool:
    """Return True on rank 0 (or single-process runs before DDP init)."""
    raw = os.environ.get("RANK", "").strip()
    if not raw:
        return True
    try:
        return int(raw) == 0
    except ValueError:
        return raw == "0"


def is_verbose_logging() -> bool:
    """Return True when LOG_VERBOSE=1 enables detailed startup diagnostics and full step lines."""
    return os.environ.get("LOG_VERBOSE", "0").strip().lower() in ("1", "true", "yes", "on")


def log_rank0(*args: Any, **kwargs: Any) -> None:
    """Print only on global rank 0 (safe before torch.distributed initialization)."""
    if is_rank0():
        print(*args, **kwargs)


def log_verbose(*args: Any, **kwargs: Any) -> None:
    """Print only on global rank 0 when LOG_VERBOSE=1."""
    if is_rank0() and is_verbose_logging():
        print(*args, **kwargs)
