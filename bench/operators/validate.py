"""Validate the framework's roofline judgment against ncu's measured metrics.

For every stage we have:
  * our verdict  — analytical FLOP/byte model + benchmark p50  (classify.py)
  * ncu's ground truth — measured SM/Memory/DRAM % of peak, absolute DRAM GB/s,
    and per-kernel durations from a full ``--set full`` capture

The validator recomputes the bound from ncu's own SOL percentages using the
*same* thresholds as our classifier, then reports agreement plus the numeric
gaps (our modeled GB/s vs measured DRAM GB/s, our p50 vs ncu kernel-time sum)
so a wrong analytical model can't hide behind a lucky verdict.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

from .report import render_table, fmt_seconds, fmt_rate


@dataclass(frozen=True)
class StageVerdict:
    stage: str
    our_bound: str
    ncu_bound: str
    our_p50_us: float
    ncu_kernel_us: float
    our_gbps: float
    ncu_gbps: float | None
    our_tflops: float
    ncu_tflops: float | None
    ncu_compute_pct: float | None
    ncu_memory_pct: float | None

    @property
    def bound_agrees(self) -> bool:
        if self.ncu_bound == "unknown":
            return False
        if {self.our_bound, self.ncu_bound} <= {"memory", "balanced", "compute"}:
            # "launch-latency" from our side has no ncu counterpart here
            return self.our_bound == self.ncu_bound
        return self.our_bound == self.ncu_bound

    @property
    def verdict(self) -> str:
        return "AGREE" if self.bound_agrees else "DISAGREE"


def compare_stage(stage_row: dict, ncu_stage) -> StageVerdict:
    """``stage_row``: one stage dict from a baseline JSON (run --json output)."""
    our_p50_us = stage_row["p50"] * 1e6
    our_gbps = stage_row["gbps"]
    our_tflops = stage_row["tflops"]
    if ncu_stage is None:
        return StageVerdict(
            stage=stage_row["stage"], our_bound=stage_row["bound"], ncu_bound="no-ncu-data",
            our_p50_us=our_p50_us, ncu_kernel_us=float("nan"),
            our_gbps=our_gbps, ncu_gbps=None, our_tflops=our_tflops, ncu_tflops=None,
            ncu_compute_pct=None, ncu_memory_pct=None,
        )
    ncu_tflops = None  # derived only when a peak is provided via compare()
    return StageVerdict(
        stage=stage_row["stage"], our_bound=stage_row["bound"], ncu_bound=ncu_stage.ncu_bound(),
        our_p50_us=our_p50_us, ncu_kernel_us=ncu_stage.total_duration_us,
        our_gbps=our_gbps, ncu_gbps=ncu_stage.dram_gbps, our_tflops=our_tflops,
        ncu_tflops=ncu_tflops, ncu_compute_pct=ncu_stage.compute_pct,
        ncu_memory_pct=ncu_stage.memory_pct,
    )


def compare(baseline_json: dict, ncu_stages: dict) -> list:
    verdicts = []
    for entry in baseline_json["results"]:
        for s in entry["stages"]:
            verdicts.append(compare_stage(s, ncu_stages.get(s["stage"])))
    return verdicts


def render(verdicts: list, peaks_tflops: float | None = None) -> str:
    headers = ["stage", "our bound", "ncu bound", "our p50", "ncu kernels",
               "our GB/s", "ncu GB/s", "our TF/s", "ncu SM%", "ncu MEM%", "verdict"]
    rows = []
    for v in verdicts:
        rows.append([
            v.stage, v.our_bound, v.ncu_bound,
            f"{v.our_p50_us:.1f}us", f"{v.ncu_kernel_us:.1f}us" if v.ncu_kernel_us == v.ncu_kernel_us else "-",
            fmt_rate(v.our_gbps, "GB/s"), fmt_rate(v.ncu_gbps, "GB/s") if v.ncu_gbps else "-",
            fmt_rate(v.our_tflops, "TF/s"),
            f"{v.ncu_compute_pct:.1f}%" if v.ncu_compute_pct is not None else "-",
            f"{v.ncu_memory_pct:.1f}%" if v.ncu_memory_pct is not None else "-",
            v.verdict,
        ])
    agree = sum(1 for v in verdicts if v.bound_agrees)
    judged = sum(1 for v in verdicts if v.ncu_bound != "unknown" and v.ncu_bound != "no-ncu-data")
    lines = ["roofline-judgment validation (ours vs ncu --set full)",
             render_table(headers, rows),
             f"agreement: {agree}/{judged} judged stages"
             + (f" ({agree}/{len(verdicts)} incl. unjudgeable)" if judged != len(verdicts) else "")]
    return "\n".join(lines)


def save_report(path: str, verdicts: list, note: str = "") -> None:
    payload = {
        "note": note,
        "verdicts": [v.__dict__ for v in verdicts],
        "agreement": sum(1 for v in verdicts if v.bound_agrees),
    }
    with open(path, "w") as fh:
        json.dump(payload, fh, indent=2)
