"""Static architecture contracts (explicitly isolated under @pytest.mark.contract)."""

from __future__ import annotations

import py_compile
from pathlib import Path
import subprocess
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


@pytest.mark.contract
@pytest.mark.cpu
def test_no_hardcode_kernel_discipline_audit() -> None:
    script = REPO_ROOT / ".agents/skills/no-hardcode-kernel-discipline/scripts/audit_hardcode_and_antipatterns.py"
    assert script.is_file(), f"Missing kernel discipline audit script: {script}"
    proc = subprocess.run(
        [sys.executable, str(script), str(REPO_ROOT / "speed")],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Kernel discipline violations found:\n{proc.stdout}\n{proc.stderr}"


@pytest.mark.contract
@pytest.mark.cpu
def test_speed_overlays_compile_cleanly() -> None:
    overlay_root = REPO_ROOT / "speed" / "overlays" / "fla"
    py_files = sorted(p for p in overlay_root.rglob("*.py") if "__pycache__" not in str(p))
    assert len(py_files) > 0
    for p in py_files:
        py_compile.compile(str(p), doraise=True)
