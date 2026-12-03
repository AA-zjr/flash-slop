"""Timing harness: CUDA-event / wall-clock microbenchmarks with NVTX marks.

The same stage callables are used for (a) the staged module run consumed by a
global ``nsys`` capture and (b) isolated microbenchmarks — one code path, two
observation modes.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass

import torch

from ...common import nvtx_range


@dataclass
class TimingResult:
    times: list[float]  # seconds, one per iteration
    impl: str
    device: str

    @property
    def p50(self) -> float:
        return statistics.median(self.times)

    @property
    def p99(self) -> float:
        if len(self.times) < 20:
            return max(self.times)
        ordered = sorted(self.times)
        return ordered[math.ceil(0.99 * len(ordered)) - 1]

    @property
    def mean(self) -> float:
        return statistics.fmean(self.times)


class Timer:
    """Per-iteration wall timing with device-appropriate sync."""

    def __init__(self, device: torch.device):
        self.device = device
        self.cuda = device.type == "cuda" and torch.cuda.is_available()

    def time(self, fn) -> float:
        if self.cuda:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            fn()
            end.record()
            end.synchronize()
            return start.elapsed_time(end) / 1e3
        import time

        start = time.perf_counter()
        fn()
        return time.perf_counter() - start


class L2Flush:
    """Stream ``bytes`` through a scratch buffer between timed iterations."""

    def __init__(self, device: torch.device, nbytes: int):
        self.enabled = device.type == "cuda" and nbytes > 0
        if self.enabled:
            self.buffer = torch.empty(nbytes, dtype=torch.uint8, device=device)
            self.nbytes = nbytes

    def __call__(self):
        if self.enabled:
            self.buffer.fill_(0)


def microbench(
    fn,
    *,
    device: torch.device,
    warmup: int = 5,
    iters: int = 20,
    nvtx_name: str | None = None,
    l2_flush_bytes: int = 128 * 1024 * 1024,
    impl: str = "-",
) -> TimingResult:
    """Warm up, then time ``iters`` isolated calls of one stage."""
    flush = L2Flush(device, l2_flush_bytes if device.type == "cuda" else 0)
    timer = Timer(device)
    with torch.no_grad():
        for _ in range(warmup):
            fn()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        times = []
        for _ in range(iters):
            flush()
            if nvtx_name is not None:
                with nvtx_range(nvtx_name):
                    times.append(timer.time(fn))
            else:
                times.append(timer.time(fn))
    return TimingResult(times=times, impl=impl, device=str(device))


@dataclass
class Stage:
    """One operator inside a module: model + isolated runner.

    ``fn`` closes over precomputed inputs held by the owning plan, so running
    the stages in list order reproduces the module forward, and re-running a
    single stage is a valid microbenchmark.
    """

    name: str
    flops: int
    nbytes: int
    fn: callable
    nvtx: str


@dataclass
class ModulePlan:
    """Staged decomposition of one module forward at one geometry/impl."""

    case: str
    impl: str  # "reference" | "optimized"
    geometry_name: str
    device: torch.device
    stages: list

    def run_all(self):
        """Execute every stage in order = full module forward, NVTX-marked."""
        outputs = []
        with torch.no_grad():
            with nvtx_range(f"bench:{self.case}:module"):
                for stage in self.stages:
                    with nvtx_range(stage.nvtx):
                        outputs.append(stage.fn())
        return outputs
