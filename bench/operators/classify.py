"""Roofline classification: is a stage memory- or compute-bound?"""

from __future__ import annotations

from dataclasses import dataclass

from .spec import HardwarePeaks

# Stages shorter than this are dominated by launch/sync overhead rather than
# either roof; the classifier says so instead of inventing a bound.
LAUNCH_BOUND_SECONDS = 5e-6


@dataclass(frozen=True)
class BoundInfo:
    bound: str  # "compute" | "memory" | "balanced" | "launch-latency"
    tflops: float
    gbps: float
    compute_frac: float
    mem_frac: float
    ai: float  # arithmetic intensity, FLOP/byte
    note: str = ""


def classify_stage(flops: int, nbytes: int, seconds: float, peaks: HardwarePeaks) -> BoundInfo:
    tflops, gbps, compute_frac, mem_frac = peaks.ratios(flops, nbytes, seconds)
    ai = flops / nbytes if nbytes else float("inf")
    if seconds < LAUNCH_BOUND_SECONDS:
        return BoundInfo("launch-latency", tflops, gbps, compute_frac, mem_frac, ai,
                         note="stage shorter than launch overhead; roofline meaningless")
    if compute_frac > 1.25 * mem_frac:
        bound = "compute"
    elif mem_frac > 1.25 * compute_frac:
        bound = "memory"
    else:
        bound = "balanced"
    note = ""
    if peaks.source in ("cpu-approx", "fallback-guess"):
        note = f"peaks={peaks.source}; classification approximate"
    return BoundInfo(bound, tflops, gbps, compute_frac, mem_frac, ai, note)
