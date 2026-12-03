"""Formatted tables and JSON baselines for drift detection."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path


def render_table(headers: list[str], rows: list[list], indent: str = "  ") -> str:
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(str(cell)))
    sep = indent + "-+-".join("-" * w for w in widths)
    lines = [indent + " | ".join(h.ljust(w) for h, w in zip(headers, widths)), sep]
    for row in rows:
        lines.append(indent + " | ".join(str(c).ljust(w) for c, w in zip(row, widths)))
    return "\n".join(lines)


def fmt_seconds(seconds: float) -> str:
    if seconds >= 1e-3:
        return f"{seconds * 1e3:.2f}ms"
    if seconds >= 1e-6:
        return f"{seconds * 1e6:.1f}us"
    return f"{seconds * 1e9:.0f}ns"


def fmt_rate(value: float, unit: str) -> str:
    if value >= 100:
        return f"{value:.0f}{unit}"
    if value >= 10:
        return f"{value:.1f}{unit}"
    return f"{value:.2f}{unit}"


@dataclass
class StageRow:
    stage: str
    impl: str
    p50: float
    p99: float
    tflops: float
    gbps: float
    ai: float
    bound: str
    note: str = ""


@dataclass
class BenchResult:
    case: str
    geometry: str
    device: str
    impl: str
    peaks_source: str
    created: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    stages: list = field(default_factory=list)

    def rows(self) -> list:
        out = []
        for s in self.stages:
            out.append([
                s.stage, s.impl, fmt_seconds(s.p50), fmt_seconds(s.p99),
                fmt_rate(s.tflops, "TF/s"), fmt_rate(s.gbps, "GB/s"),
                f"{s.ai:.0f}", s.bound, s.note,
            ])
        return out

    HEADERS = ["stage", "impl", "p50", "p99", "TFLOP/s", "GB/s", "AI f/b", "bound", "note"]

    def table(self, title: str) -> str:
        lines = [title, render_table(self.HEADERS, self.rows())]
        total = sum(s.p50 for s in self.stages)
        lines.append(f"  (staged p50 sum: {fmt_seconds(total)})")
        return "\n".join(lines)

    def to_json_dict(self) -> dict:
        return {
            "case": self.case, "geometry": self.geometry, "device": self.device,
            "impl": self.impl, "peaks_source": self.peaks_source,
            "created": self.created,
            "stages": [
                {"stage": s.stage, "impl": s.impl, "p50": s.p50, "p99": s.p99,
                 "tflops": s.tflops, "gbps": s.gbps, "ai": s.ai, "bound": s.bound}
                for s in self.stages
            ],
        }


def write_baseline(path: str | Path, results: list) -> None:
    Path(path).write_text(json.dumps(
        {"results": [r.to_json_dict() for r in results]}, indent=2, sort_keys=False))


def diff_baseline(path: str | Path, results: list, threshold: float = 0.15) -> str:
    """Compare fresh results against a stored baseline; flag |Δ|>threshold."""
    data = json.loads(Path(path).read_text())
    old = {}
    for entry in data["results"]:
        for s in entry["stages"]:
            old[(entry["case"], entry["impl"], s["stage"])] = s["p50"]
    headers = ["case", "impl", "stage", "baseline p50", "now p50", "Δ", "verdict"]
    rows = []
    for r in results:
        for s in r.stages:
            key = (r.case, r.impl, s.stage)
            if key not in old:
                continue
            base = old[key]
            delta = (s.p50 - base) / base
            verdict = "REGRESSION" if delta > threshold else ("faster" if delta < -threshold else "ok")
            rows.append([r.case, r.impl, s.stage, fmt_seconds(base), fmt_seconds(s.p50),
                         f"{delta:+.0%}", verdict])
    if not rows:
        return "baseline diff: no matching stages"
    return render_table(headers, rows)
