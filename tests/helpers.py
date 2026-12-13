"""Shared test utilities: explicit skip guards, numerical parity checks, and cubin inspection."""

from __future__ import annotations

import os
from pathlib import Path
import re
import struct
import subprocess
import tempfile
from typing import Any

import pytest
import torch

_DEFAULT_TOLS: dict[str, dict[str, float | None]] = {
    "fp32": {"atol": 1e-4, "rtol": 1e-4, "min_cos": None},
    "bf16": {"atol": 2e-2, "rtol": 2e-2, "min_cos": None},
    "fp16": {"atol": 1e-2, "rtol": 1e-2, "min_cos": None},
    "fp8": {"atol": 5e-2, "rtol": 5e-2, "min_cos": 0.98},
}


def require_cuda() -> torch.device:
    """Return cuda device or explicitly skip via pytest.skip (never silent return)."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU required")
    return torch.device("cuda")


def require_triton() -> None:
    """Ensure Triton is importable or explicitly skip."""
    try:
        import triton  # noqa: F401
    except ImportError as exc:
        pytest.skip(f"Triton required: {exc}")


def require_tilelang() -> None:
    """Ensure TileLang is importable or explicitly skip."""
    try:
        import tilelang  # noqa: F401
    except ImportError as exc:
        pytest.skip(f"TileLang required: {exc}")


def require_te() -> None:
    """Ensure TransformerEngine PyTorch is importable or explicitly skip."""
    try:
        import transformer_engine.pytorch  # noqa: F401
    except ImportError as exc:
        pytest.skip(f"TransformerEngine required: {exc}")


def assert_parity(
    actual: torch.Tensor,
    ref: torch.Tensor,
    *,
    atol: float | None = None,
    rtol: float | None = None,
    min_cos: float | None = None,
    dtype: str = "bf16",
    name: str = "tensor",
) -> dict[str, float]:
    """Strict numerical parity assertion: checks shape, finiteness, max/rel error, and optional cosine."""
    assert tuple(actual.shape) == tuple(ref.shape), (
        f"{name}: shape mismatch actual={tuple(actual.shape)} vs ref={tuple(ref.shape)}"
    )
    a = actual.detach().float()
    r = ref.detach().float()
    assert torch.isfinite(a).all(), f"{name}: actual contains NaN/Inf"
    assert torch.isfinite(r).all(), f"{name}: ref contains NaN/Inf"

    defaults = _DEFAULT_TOLS.get(dtype.lower(), _DEFAULT_TOLS["bf16"])
    eff_atol = float(defaults["atol"] if atol is None else atol)
    eff_rtol = float(defaults["rtol"] if rtol is None else rtol)
    eff_cos = defaults["min_cos"] if min_cos is None else min_cos

    diff = (a - r).abs()
    max_abs = float(diff.max().item()) if diff.numel() else 0.0
    mean_abs = float(diff.mean().item()) if diff.numel() else 0.0

    a_flat = a.reshape(-1)
    r_flat = r.reshape(-1)
    denom = float(a_flat.norm().item() * r_flat.norm().item())
    cos_sim = float(torch.dot(a_flat, r_flat).item() / denom) if denom > 1e-12 else 1.0

    allowed = eff_atol + eff_rtol * r.abs()
    within = bool((diff <= allowed).all().item()) if diff.numel() else True
    if eff_cos is not None:
        assert cos_sim >= eff_cos, (
            f"{name}: cos_sim={cos_sim:.6f} < {eff_cos} (max_abs={max_abs:.6g}, mean_abs={mean_abs:.6g})"
        )
    assert within, (
        f"{name}: parity failed (atol={eff_atol}, rtol={eff_rtol}): "
        f"max_abs={max_abs:.6g}, mean_abs={mean_abs:.6g}, cos_sim={cos_sim:.6f}"
    )
    return {"max_abs": max_abs, "mean_abs": mean_abs, "cos_sim": cos_sim}


def inspect_tl_cubin_resources(sym_substr: str) -> dict[str, Any]:
    """Inspect latest cached TileLang .so cubin for REG/LOCAL via cuobjdump."""
    res: dict[str, Any] = {"sym": sym_substr, "REG": -1, "LOCAL": -1}
    cache_dir = Path.home() / ".tilelang" / "cache"
    if not cache_dir.is_dir():
        return res
    newest: tuple[float, Path] | None = None
    needle = sym_substr.encode("ascii")
    for so_path in cache_dir.rglob("*.so"):
        try:
            if needle in so_path.read_bytes():
                mtime = so_path.stat().st_mtime
                if newest is None or mtime > newest[0]:
                    newest = (mtime, so_path)
        except OSError:
            continue
    if newest is None:
        return res
    blob = newest[1].read_bytes()
    off = 0
    while True:
        idx = blob.find(b"\x7fELF", off)
        if idx < 0 or idx + 20 > len(blob):
            break
        if struct.unpack_from("<H", blob, idx + 18)[0] == 190:
            with tempfile.NamedTemporaryFile(suffix=".cubin", delete=False) as tf:
                tf.write(blob[idx:])
                tmp = tf.name
            try:
                out = subprocess.run(
                    ["cuobjdump", "-res-usage", tmp],
                    capture_output=True,
                    text=True,
                    check=False,
                ).stdout
                m_reg = re.search(r"REG:(\d+)", out)
                m_loc = re.search(r"LOCAL:(\d+)", out)
                if m_reg:
                    res["REG"] = int(m_reg.group(1))
                    res["LOCAL"] = int(m_loc.group(1)) if m_loc else 0
                    break
            finally:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
        off = idx + 4
    return res
