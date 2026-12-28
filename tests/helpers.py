"""Shared test utilities: explicit skip guards, numerical parity checks, and cubin inspection."""

from __future__ import annotations

import math
import os
from pathlib import Path
import re
import struct
import subprocess
import tempfile
from typing import Any

import pytest

try:
    import torch
except ImportError:  # pragma: no cover - allows pure-Python tests on torch-free hosts
    torch = None

_DEFAULT_TOLS: dict[str, dict[str, float | None]] = {
    "fp32": {"atol": 1e-4, "rtol": 1e-4, "min_cos": None},
    "bf16": {"atol": 2e-2, "rtol": 2e-2, "min_cos": None},
    "fp16": {"atol": 1e-2, "rtol": 1e-2, "min_cos": None},
    "fp8": {"atol": 5e-2, "rtol": 5e-2, "min_cos": 0.98},
}


def require_cuda():
    """Return cuda device or explicitly skip via pytest.skip (never silent return)."""
    if torch is None or not torch.cuda.is_available():
        pytest.skip("CUDA GPU required")
    return torch.device("cuda")


def require_triton() -> None:
    """Ensure Triton is importable or explicitly skip."""
    try:
        import triton  # noqa: F401
    except ImportError as exc:
        pytest.skip(f"Triton required: {exc}")


def require_fla() -> None:
    """Ensure upstream fla-core backends are importable or explicitly skip."""
    try:
        import fla.backends  # noqa: F401
    except ImportError as exc:
        pytest.skip(f"fla-core required: {exc}")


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


def poison_cuda_allocator(device: Any, num_chunks: int = 4, chunk_mb: int = 16) -> None:
    """Fill and release CUDA allocator blocks with NaN to expose unmasked torch.empty reads."""
    if torch is None:
        raise RuntimeError("poison_cuda_allocator requires PyTorch")
    elems = (int(chunk_mb) * 1024 * 1024) // 4
    blocks = [
        torch.full((elems,), float("nan"), device=device, dtype=torch.float32)
        for _ in range(int(num_chunks))
    ]
    torch.cuda.synchronize(device)
    del blocks


def compute_parity_metrics(actual: Any, ref: Any) -> dict[str, float]:
    """Compute exact float64 cosine similarity, relative L2, and max/mean abs diagnostics."""
    if torch is None:
        raise RuntimeError("compute_parity_metrics requires PyTorch")
    a = actual.detach().double()
    r = ref.detach().double()
    a_finite = bool(torch.isfinite(a).all().item()) if a.numel() else True
    r_finite = bool(torch.isfinite(r).all().item()) if r.numel() else True
    if not (a_finite and r_finite):
        return {
            "max_abs": float("nan"),
            "mean_abs": float("nan"),
            "cos_sim": float("nan"),
            "rel_l2": float("nan"),
            "ref_max_abs": float("nan"),
            "ref_rms": float("nan"),
            "actual_finite": float(a_finite),
            "ref_finite": float(r_finite),
        }

    diff = (a - r).abs()
    max_abs = float(diff.max().item()) if diff.numel() else 0.0
    mean_abs = float(diff.mean().item()) if diff.numel() else 0.0
    ref_max_abs = float(r.abs().max().item()) if r.numel() else 0.0
    ref_rms = float(r.pow(2).mean().sqrt().item()) if r.numel() else 0.0

    a_flat = a.reshape(-1)
    r_flat = r.reshape(-1)
    na = float(a_flat.norm().item()) if a_flat.numel() else 0.0
    nr = float(r_flat.norm().item()) if r_flat.numel() else 0.0
    diff_norm = float((a_flat - r_flat).norm().item()) if a_flat.numel() else 0.0
    denom = na * nr
    if denom > 1e-24:
        cos_sim = float(torch.dot(a_flat, r_flat).item() / denom)
    elif max(na, nr) <= 1e-12:
        cos_sim = 1.0
    else:
        cos_sim = 0.0

    if nr > 1e-12:
        rel_l2 = diff_norm / nr
    elif diff_norm <= 1e-12:
        rel_l2 = 0.0
    else:
        rel_l2 = float("inf")

    return {
        "max_abs": max_abs,
        "mean_abs": mean_abs,
        "cos_sim": cos_sim,
        "rel_l2": rel_l2,
        "ref_max_abs": ref_max_abs,
        "ref_rms": ref_rms,
        "actual_finite": 1.0,
        "ref_finite": 1.0,
    }


def _dtype_ulp_at_scale(scale: float, dtype: str) -> float:
    """Return 1 ULP for the given compute dtype at magnitude `scale` (> 0)."""
    if not math.isfinite(scale) or scale <= 0.0:
        return 0.0
    mantissa_bits_map = {
        "fp32": 23,
        "fp16": 10,
        "bf16": 7,
        "fp8": 3,
    }
    mbits = mantissa_bits_map.get(dtype.lower(), 7)
    exp2 = math.floor(math.log2(scale))
    return math.ldexp(1.0, exp2 - mbits)


def assert_grad_parity(
    actual: Any,
    ref: Any,
    *,
    atol: float = 6e-2,
    rtol: float = 6e-2,
    min_cos: float = 0.998,
    max_rel_l2: float = 3e-2,
    ulp_mult: float = 4.0,
    dtype: str = "bf16",
    name: str = "grad",
) -> dict[str, float]:
    """ULP-aware gradient parity check combining float64 cosine, rel_l2, and ref-scaled atol.

    Designed for unnormalized summed weight gradients (e.g. ``(y * dy).sum().backward()`` over
    long sequences) where cancellation + BF16 rounding can produce 1-2 ULPs at the tensor's
    reference magnitude (e.g. 0.09375-0.25 at scale 8-32) while global ``cos_sim >= 0.9999``
    and ``rel_l2 <= 0.01``. The ULP floor is derived strictly from ``ref`` (never ``actual``)
    so spikes or scaling bugs in ``actual`` cannot widen their own tolerance.
    """
    if torch is None:
        raise RuntimeError("assert_grad_parity requires PyTorch")
    assert tuple(actual.shape) == tuple(ref.shape), (
        f"{name}: shape mismatch actual={tuple(actual.shape)} vs ref={tuple(ref.shape)}"
    )
    a = actual.detach().double()
    r = ref.detach().double()
    assert torch.isfinite(a).all(), f"{name}: actual contains NaN/Inf"
    assert torch.isfinite(r).all(), f"{name}: ref contains NaN/Inf"

    metrics = compute_parity_metrics(actual, ref)
    max_abs = metrics["max_abs"]
    mean_abs = metrics["mean_abs"]
    cos_sim = metrics["cos_sim"]
    rel_l2 = metrics["rel_l2"]
    ref_max_abs = metrics["ref_max_abs"]
    actual_max_abs = float(a.abs().max().item()) if a.numel() else 0.0

    ulp_at_ref = _dtype_ulp_at_scale(ref_max_abs, dtype)
    eff_atol = max(float(atol), float(ulp_mult) * ulp_at_ref)
    eff_rtol = float(rtol)

    # Enforce global direction (cos_sim) and magnitude (rel_l2) whenever gradient is non-trivial
    if max(ref_max_abs, actual_max_abs) > 0.25 * float(atol):
        assert cos_sim >= min_cos, (
            f"{name}: grad cos_sim={cos_sim:.6f} < {min_cos} "
            f"(rel_l2={rel_l2:.6g}, max_abs={max_abs:.6g}, mean_abs={mean_abs:.6g}, ref_max={ref_max_abs:.6g})"
        )
        assert rel_l2 <= max_rel_l2, (
            f"{name}: grad rel_l2={rel_l2:.6g} > {max_rel_l2} "
            f"(cos_sim={cos_sim:.6f}, max_abs={max_abs:.6g}, mean_abs={mean_abs:.6g}, ref_max={ref_max_abs:.6g})"
        )

    diff = (a - r).abs()
    allowed = eff_atol + eff_rtol * r.abs()
    within = bool((diff <= allowed).all().item()) if diff.numel() else True
    assert within, (
        f"{name}: grad elementwise parity failed "
        f"(eff_atol={eff_atol:.6g} [base={atol}, {ulp_mult}xULP({dtype})={ulp_mult * ulp_at_ref:.6g}], "
        f"rtol={eff_rtol}): max_abs={max_abs:.6g}, mean_abs={mean_abs:.6g}, "
        f"cos_sim={cos_sim:.6f}, rel_l2={rel_l2:.6g}, ref_max={ref_max_abs:.6g}"
    )
    return {
        "max_abs": max_abs,
        "mean_abs": mean_abs,
        "cos_sim": cos_sim,
        "rel_l2": rel_l2,
        "eff_atol": eff_atol,
    }


def assert_parity(
    actual: Any,
    ref: Any,
    *,
    atol: float | None = None,
    rtol: float | None = None,
    min_cos: float | None = None,
    dtype: str = "bf16",
    name: str = "tensor",
) -> dict[str, float]:
    """Strict numerical parity assertion: checks shape, finiteness, max/rel error, and exact float64 cosine."""
    if torch is None:
        raise RuntimeError("assert_parity requires PyTorch")
    assert tuple(actual.shape) == tuple(ref.shape), (
        f"{name}: shape mismatch actual={tuple(actual.shape)} vs ref={tuple(ref.shape)}"
    )
    a = actual.detach().double()
    r = ref.detach().double()
    assert torch.isfinite(a).all(), f"{name}: actual contains NaN/Inf"
    assert torch.isfinite(r).all(), f"{name}: ref contains NaN/Inf"

    defaults = _DEFAULT_TOLS.get(dtype.lower(), _DEFAULT_TOLS["bf16"])
    eff_atol = float(defaults["atol"] if atol is None else atol)
    eff_rtol = float(defaults["rtol"] if rtol is None else rtol)
    eff_cos = defaults["min_cos"] if min_cos is None else min_cos

    metrics = compute_parity_metrics(actual, ref)
    max_abs = metrics["max_abs"]
    mean_abs = metrics["mean_abs"]
    cos_sim = metrics["cos_sim"]

    diff = (a - r).abs()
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
