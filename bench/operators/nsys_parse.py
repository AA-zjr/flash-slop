"""Parse nsys stats CSV exports (NVTX GPU projections / kernel summaries)."""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass


@dataclass
class NvtxRange:
    name: str
    instances: int
    total_us: float
    avg_us: float


def _us(value: str, unit_hint_ns: bool) -> float:
    v = float(str(value).replace(",", "").strip())
    return v / 1e3 if unit_hint_ns else v


def parse_nvtx_csv(csv_text: str) -> dict:
    """Parse ``nsys stats --report nvtx_gpu_proj_sum --format csv`` output.

    Column names vary slightly across nsys releases; the parser matches on
    suffixes ("Total Time", "Avg Time") and treats the units as ns (nsys
    default for these reports).
    """
    reader = csv.DictReader(io.StringIO(csv_text))
    ranges = {}
    for row in reader:
        name = (row.get("Range") or row.get("Range Name") or "").strip()
        if not name:
            continue
        total_key = next((k for k in row if k and "Total Time" in k), None)
        avg_key = next((k for k in row if k and "Avg Time" in k), None)
        inst_key = next((k for k in row if k and "Instances" in k), None)
        if total_key is None or not (row.get(total_key) or "").strip():
            continue
        ranges[name] = NvtxRange(
            name=name,
            instances=int(float(row.get(inst_key) or 1)),
            total_us=_us(row[total_key], True),
            avg_us=_us(row[avg_key], True) if avg_key and (row.get(avg_key) or "").strip() else 0.0,
        )
    return ranges


def stage_ranges(ranges: dict, case: str) -> dict:
    """Keep only ``bench:<case>:*`` ranges, keyed by stage name."""
    prefix = f"bench:{case}:"
    out = {}
    for name, r in ranges.items():
        if name.startswith(prefix):
            out[name[len(prefix):]] = r
    return out
