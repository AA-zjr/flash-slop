"""Pytest bootstrap and shared fixtures for the speed/ test suite."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest
import torch

from tests.helpers import require_cuda

REPO_ROOT = Path(__file__).resolve().parent.parent
for extra in (
    REPO_ROOT / "scripts",
    REPO_ROOT / "fla",
    REPO_ROOT / "speed" / "overlays" / "fla",
    REPO_ROOT,
):
    s = str(extra)
    if extra.is_dir() and s not in sys.path:
        sys.path.insert(0, s)


@pytest.fixture
def cuda_device() -> torch.device:
    return require_cuda()


@pytest.fixture
def seed_42() -> None:
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
