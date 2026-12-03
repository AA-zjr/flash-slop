"""Operator benchmark framework.

Two-tier design:

Tier 1 (module level) — every architecture module (KDA / GDN-2 / MLA ...) runs
staged under one ``bench:<case>:module`` NVTX range, each stage wrapped in
``bench:<case>:<stage>``. A global ``nsys`` capture attributes wall time to the
slow module.

Tier 2 (operator level) — stages flagged slow by tier 1 are re-run as isolated
microbenchmarks (warmup + N iterations, optional L2 flush, CUDA-event timing),
classified on a roofline (memory- vs compute-bound) from each stage's
analytical FLOP/byte model, and rendered as a formatted table with the exact
``ncu`` command to explain the worst stage. Every case runs against the pure
PyTorch ``native`` reference; the optimized (triton/overlay) implementation is
used automatically when installed on the host.
"""

from __future__ import annotations
