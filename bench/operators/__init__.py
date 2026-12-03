"""Operator-level benchmark: two-tier NVTX drill-down with roofline output.

Public entry: ``python -m train.bench.operators <command>`` — see ``list``.
``profile`` captures complete nsys/ncu logs; ``validate`` checks our roofline
verdicts against ncu's measured metrics; ``selftest`` verifies that chain on
CPU with fixtures.
"""

from .driver import drill, main, ncu_command, nsys_command, run_case

__all__ = ["run_case", "drill", "nsys_command", "ncu_command", "main"]
