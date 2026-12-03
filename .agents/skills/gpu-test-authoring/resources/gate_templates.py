"""Reusable anti-cheating verification primitives for GPU Gate tests.

Copy or import these helpers in ``tests/`` to enforce:
1. CUDA caching allocator NaN poisoning (catches unmasked torch.empty / overwrite bugs)
2. Full Forward + Backward differential parity (outputs, input grads, param grads)
3. torch.profiler kernel ledger assertions (catches silent fallbacks & kernel storms)
4. Peak VRAM ceiling & Step-2-to-Step-N zero-leak checks
"""

from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Callable, Iterable, Mapping

import torch


def poison_cuda_allocator(
    device: torch.device | str = "cuda",
    num_chunks: int = 8,
    chunk_mb: int = 16,
) -> None:
    """Fill and release CUDA allocator blocks with NaN to expose unmasked reads.

    Call before running operators that allocate ``torch.empty`` scratchpads,
    packed triangles, or overwrite-on-first-microbatch gradient accumulators.
    """
    dev = torch.device(device)
    if dev.type != "cuda":
        return
    elems = (chunk_mb * 1024 * 1024) // 4
    blocks = [
        torch.full((elems,), float("nan"), device=dev, dtype=torch.float32)
        for _ in range(num_chunks)
    ]
    torch.cuda.synchronize(dev)
    del blocks


@dataclass(frozen=True)
class TensorDiff:
    name: str
    max_abs: float
    rel_l2: float
    cosine: float
    has_nonfinite: bool


def compare_tensors(name: str, actual: torch.Tensor, expected: torch.Tensor) -> TensorDiff:
    a = actual.detach().float().reshape(-1)
    e = expected.detach().float().reshape(-1)
    nonfinite = bool((~torch.isfinite(a)).any().item() or (~torch.isfinite(e)).any().item())
    if nonfinite:
        return TensorDiff(name=name, max_abs=float("inf"), rel_l2=float("inf"), cosine=0.0, has_nonfinite=True)
    diff = a - e
    max_abs = float(diff.abs().max().item()) if diff.numel() else 0.0
    e_norm = float(e.norm().item())
    d_norm = float(diff.norm().item())
    rel_l2 = d_norm / max(e_norm, 1e-12)
    a_norm = float(a.norm().item())
    if a_norm < 1e-12 and e_norm < 1e-12:
        cosine = 1.0
    else:
        cosine = float(torch.dot(a, e).item() / max(a_norm * e_norm, 1e-12))
    return TensorDiff(name=name, max_abs=max_abs, rel_l2=rel_l2, cosine=cosine, has_nonfinite=False)


def assert_fwd_bwd_parity(
    actual_tensors: Mapping[str, torch.Tensor | None],
    expected_tensors: Mapping[str, torch.Tensor | None],
    *,
    max_rel_l2: float = 1e-2,
    min_cosine: float = 0.999,
    max_abs: float | None = None,
) -> list[TensorDiff]:
    """Assert numerical parity across outputs, input grads, and parameter grads."""
    if set(actual_tensors) != set(expected_tensors):
        raise AssertionError(
            f"Tensor key mismatch: actual={sorted(actual_tensors)} expected={sorted(expected_tensors)}"
        )
    reports: list[TensorDiff] = []
    failures: list[str] = []
    for name in sorted(actual_tensors):
        act = actual_tensors[name]
        exp = expected_tensors[name]
        if (act is None) != (exp is None):
            failures.append(f"{name}: None mismatch (actual={act is None}, expected={exp is None})")
            continue
        if act is None:
            continue
        if tuple(act.shape) != tuple(exp.shape):
            failures.append(f"{name}: shape mismatch {tuple(act.shape)} != {tuple(exp.shape)}")
            continue
        rep = compare_tensors(name, act, exp)
        reports.append(rep)
        if rep.has_nonfinite:
            failures.append(f"{name}: contains NaN/Inf")
        elif rep.rel_l2 > max_rel_l2 or rep.cosine < min_cosine or (max_abs is not None and rep.max_abs > max_abs):
            failures.append(
                f"{name}: max_abs={rep.max_abs:.3e}, rel_l2={rep.rel_l2:.3e} (limit {max_rel_l2:.3e}), "
                f"cos={rep.cosine:.6f} (limit {min_cosine:.6f})"
            )
    if failures:
        raise AssertionError("Fwd/Bwd parity failed:\n  - " + "\n  - ".join(failures))
    return reports


@dataclass
class KernelLedger:
    total_launches: int
    by_name: Counter[str]

    def count_matching(self, substring: str) -> int:
        needle = substring.lower()
        return sum(cnt for name, cnt in self.by_name.items() if needle in name.lower())

    def assert_contains(self, substring: str, min_count: int = 1) -> None:
        found = self.count_matching(substring)
        if found < min_count:
            top = self.by_name.most_common(12)
            raise AssertionError(
                f"Expected >= {min_count} CUDA kernels matching {substring!r}, found {found}. "
                f"Top kernels: {top}"
            )

    def assert_max_launches(self, limit: int) -> None:
        if self.total_launches > limit:
            top = self.by_name.most_common(12)
            raise AssertionError(
                f"CUDA kernel launch regression: {self.total_launches} > {limit}. Top kernels: {top}"
            )


def capture_kernel_ledger(fn: Callable[[], None]) -> KernelLedger:
    """Capture actual CUDA kernel launches for one step without needing NCU."""
    torch.cuda.synchronize()
    activities = [torch.profiler.ProfilerActivity.CUDA]
    with torch.profiler.profile(activities=activities) as prof:
        fn()
        torch.cuda.synchronize()
    counts: Counter[str] = Counter()
    total = 0
    for evt in prof.key_averages():
        if getattr(evt, "device_type", None) == torch.autograd.DeviceType.CUDA and evt.count > 0:
            counts[evt.key] += int(evt.count)
            total += int(evt.count)
    return KernelLedger(total_launches=total, by_name=counts)


@contextmanager
def assert_no_memory_growth(
    step_fn: Callable[[int], None],
    *,
    warmup_steps: int = 2,
    check_steps: int = 3,
    max_peak_gib: float | None = None,
    allowed_growth_mb: float = 4.0,
    device: torch.device | str = "cuda",
):
    """Run multi-step workload and verify VRAM stability and ceiling."""
    dev = torch.device(device)
    for step in range(warmup_steps):
        step_fn(step)
    torch.cuda.synchronize(dev)
    torch.cuda.reset_peak_memory_stats(dev)
    baseline_alloc = torch.cuda.memory_allocated(dev)
    peaks: list[int] = []
    for offset in range(check_steps):
        step_fn(warmup_steps + offset)
        torch.cuda.synchronize(dev)
        peaks.append(torch.cuda.max_memory_allocated(dev))
    final_alloc = torch.cuda.memory_allocated(dev)
    growth_mb = (final_alloc - baseline_alloc) / (1024**2)
    peak_gib = max(peaks) / (1024**3)
    yield {"peak_gib": peak_gib, "growth_mb": growth_mb}
    if growth_mb > allowed_growth_mb:
        raise AssertionError(
            f"Persistent VRAM leak detected across {check_steps} steps: +{growth_mb:.2f} MiB "
            f"(limit {allowed_growth_mb:.2f} MiB)"
        )
    if max_peak_gib is not None and peak_gib > max_peak_gib:
        raise AssertionError(
            f"Peak VRAM ceiling exceeded: {peak_gib:.2f} GiB > {max_peak_gib:.2f} GiB"
        )


def assert_true_skip_speedup(
    dense_fn: Callable[[], None],
    sparse_fn: Callable[[], None],
    *,
    min_speedup: float = 1.20,
    warmup: int = 3,
    iters: int = 10,
) -> tuple[float, float]:
    """Catch zero-skip fake optimizations by comparing dense vs sparse/masked GPU time."""
    def _time_ms(fn: Callable[[], None]) -> float:
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            fn()
        end.record()
        end.synchronize()
        return start.elapsed_time(end) / iters

    dense_ms = _time_ms(dense_fn)
    sparse_ms = _time_ms(sparse_fn)
    ratio = dense_ms / max(sparse_ms, 1e-9)
    if ratio < min_speedup:
        raise AssertionError(
            f"Zero-skip suspected: dense={dense_ms:.3f}ms, sparse/masked={sparse_ms:.3f}ms, "
            f"speedup={ratio:.2f}x < required {min_speedup:.2f}x"
        )
    return dense_ms, sparse_ms


def assert_all_finite(tensors: Iterable[tuple[str, torch.Tensor | None]]) -> None:
    bad = [
        name
        for name, t in tensors
        if t is not None and bool((~torch.isfinite(t)).any().item())
    ]
    if bad:
        raise AssertionError(f"Non-finite values detected in: {bad}")
