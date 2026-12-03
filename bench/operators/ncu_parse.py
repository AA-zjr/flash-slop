"""Parse ncu exports (CSV primary, text fallback) into per-kernel records.

Formats were written against ncu 2024+ exports; parsing is tolerant and
degrades to ``unparsed`` entries instead of raising — the full text log is
always kept alongside for manual inspection.
"""

from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass, field


@dataclass
class KernelRecord:
    kernel: str
    duration_us: float | None = None
    compute_pct: float | None = None      # Compute (SM) Throughput, % of peak
    memory_pct: float | None = None       # Memory Throughput (max of pipes), % of peak
    dram_pct: float | None = None         # DRAM Throughput, % of peak
    dram_gbps: float | None = None        # absolute DRAM GB/s (Memory Workload Analysis)
    rule_notes: list = field(default_factory=list)

    def ncu_bound(self, threshold: float = 1.25) -> str:
        """ncu-side verdict from its own SOL percentages, same thresholds as
        :mod:`train.bench.operators.classify` so the comparison is fair."""
        if self.compute_pct is None or self.memory_pct is None:
            return "unknown"
        if self.compute_pct > threshold * self.memory_pct:
            return "compute"
        if self.memory_pct > threshold * self.compute_pct:
            return "memory"
        return "balanced"


def _num(text: str) -> float:
    return float(str(text).replace(",", "").strip())


def parse_details_csv(csv_text: str) -> list:
    """Parse ``ncu --import x.ncu-rep --page details --csv`` output."""
    reader = csv.DictReader(io.StringIO(csv_text))
    records: dict[tuple, KernelRecord] = {}
    order: list = []
    for row in reader:
        kernel = (row.get("Kernel Name") or "").strip()
        section = (row.get("Section Name") or "").strip()
        metric = (row.get("Metric Name") or "").strip()
        unit = (row.get("Metric Unit") or "").strip()
        raw = (row.get("Metric Value") or "").strip()
        if not kernel or not raw:
            continue
        key = (row.get("ID", ""), kernel)
        rec = records.get(key)
        if rec is None:
            rec = KernelRecord(kernel=kernel)
            records[key] = rec
            order.append(key)
        try:
            value = _num(raw)
        except ValueError:
            if section.startswith("Rule"):
                rec.rule_notes.append(f"{section}: {metric} {raw}")
            continue
        if section.startswith("GPU Speed Of Light"):
            if metric == "Duration":
                rec.duration_us = value * {"ns": 1e-3, "us": 1.0, "usecond": 1.0,
                                           "ms": 1e3, "msecond": 1e3, "s": 1e6}.get(unit, 1.0)
            elif metric == "Compute (SM) Throughput":
                rec.compute_pct = value
            elif metric == "Memory Throughput" and unit == "%":
                rec.memory_pct = value
            elif metric == "DRAM Throughput":
                rec.dram_pct = value
        elif section.startswith("Memory Workload Analysis") and metric == "Memory Throughput":
            if unit in ("Gbyte/s", "GB/s"):
                rec.dram_gbps = value
            elif unit in ("Mbyte/s", "MB/s"):
                rec.dram_gbps = value / 1e3
            elif unit in ("Tbyte/s", "TB/s"):
                rec.dram_gbps = value * 1e3
        elif section.startswith("Rule"):
            rec.rule_notes.append(f"{section}: {metric} {raw} {unit}".strip())
    return [records[k] for k in order]


_TEXT_METRIC = re.compile(
    r"^\s{4,}(Duration|Compute \(SM\) Throughput|Memory Throughput|DRAM Throughput)\s{2,}"
    r"([\d,.]+)\s*(%|us|usecond|ns|ms|msecond|Gbyte/s|Mbyte/s|Tbyte/s)\s*$"
)
_TEXT_KERNEL = re.compile(r"^  (\S[^\n]*?)\s*$")


def parse_details_text(text: str) -> list:
    """Fallback parser for the human-readable ``--page details`` export."""
    records = []
    current = None
    for line in text.splitlines():
        metric = _TEXT_METRIC.match(line)
        if metric and current is not None:
            name, value, unit = metric.group(1), _num(metric.group(2)), metric.group(3)
            if name == "Duration":
                current.duration_us = value * {"ns": 1e-3, "us": 1.0, "ms": 1e3,
                                               "usecond": 1.0, "msecond": 1e3}.get(unit, 1.0)
            elif name == "Compute (SM) Throughput":
                current.compute_pct = value
            elif name == "Memory Throughput":
                if unit == "%":
                    current.memory_pct = value
                elif current.dram_gbps is None:
                    current.dram_gbps = value * {"Gbyte/s": 1, "Mbyte/s": 1e-3,
                                                 "Tbyte/s": 1e3}.get(unit, 1.0)
            elif name == "DRAM Throughput":
                current.dram_pct = value
            continue
        header = _TEXT_KERNEL.match(line)
        if header and "Section:" not in line and "==PROF==" not in line:
            name = header.group(1)
            if name.startswith(("$", "==")) or name.lower().startswith(("ncu", "report")):
                continue
            current = KernelRecord(kernel=name)
            records.append(current)
    return [r for r in records if r.duration_us is not None or r.compute_pct is not None]


def parse_details(csv_text: str | None, text: str | None) -> list:
    if csv_text:
        records = parse_details_csv(csv_text)
        if records:
            return records
    if text:
        return parse_details_text(text)
    return []


@dataclass
class StageNCU:
    """All kernels of one NVTX stage aggregated."""

    stage: str
    kernels: list

    @property
    def total_duration_us(self) -> float:
        return sum(k.duration_us or 0.0 for k in self.kernels)

    def _weighted(self, attr: str) -> float | None:
        pairs = [(getattr(k, attr), k.duration_us or 0.0) for k in self.kernels]
        pairs = [(v, w) for v, w in pairs if v is not None and w > 0]
        if not pairs:
            return None
        total_w = sum(w for _, w in pairs)
        return sum(v * w for v, w in pairs) / total_w

    @property
    def compute_pct(self):
        return self._weighted("compute_pct")

    @property
    def memory_pct(self):
        return self._weighted("memory_pct")

    @property
    def dram_pct(self):
        return self._weighted("dram_pct")

    @property
    def dram_gbps(self):
        return self._weighted("dram_gbps")

    def ncu_bound(self) -> str:
        if self.compute_pct is None or self.memory_pct is None:
            return "unknown"
        if self.compute_pct > 1.25 * self.memory_pct:
            return "compute"
        if self.memory_pct > 1.25 * self.compute_pct:
            return "memory"
        return "balanced"
