# Adapted from FlashQLA AutoCP (flash_qla/ops/gated_delta_rule/chunk/cp/autocp/)
# Original FlashQLA code:
#   Copyright (c) 2026 The Qwen team, Alibaba Group.
#   Licensed under The MIT License [see LICENSE for details]
#
# GDN-2 Intra-Card Context Parallelism adaptations:
#   Models GDN-2's per-channel log2 decay (gk_last), fused Stage 1 (S+M)
#   prepare, CPCache bidirectional M_bwd = M_fwd^T and h_only recompute reuse,
#   adaptive TILE_V=16/32 Stage 2 boundary merges, and Stage 3 inline warmup.
"""Wave-aware AutoCP latency model and partition selector for GDN-2 Intra-Card CP.

Pure Python (stdlib only; zero mandatory torch/CUDA/numpy dependency at import
or decision time) so CPU Gate 0 tests and static checks run fast everywhere.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
import csv
from dataclasses import dataclass, replace
import functools
import heapq
import math
import os
from pathlib import Path
from typing import Any

# =============================================================================
# Constants
# =============================================================================

VALID_MODES: tuple[str, ...] = ("train", "infer", "fwd_only", "bwd_only")
DEFAULT_MIN_CHUNKS: int = 16
DEFAULT_MAX_PARTITIONS: int = 16
DEFAULT_AUTOCP_MARGIN: float = 0.05
DEFAULT_CHUNK_SIZE: int = 64
DEFAULT_DECAY_TOL_LOG2: float = -10.0 / math.log(2.0)  # -14.426950408889635 (e^-10)
DEFAULT_STRONG_WARMUP_CHUNKS: int = 4

COEFS_DIR: Path = Path(__file__).resolve().parent / "autocp_coefs"

CANONICAL_KERNEL_ROWS: tuple[str, ...] = (
    "fwd_h_o_pre_v16",
    "fwd_h_o_pre_v32",
    "recompute_h_v16",
    "recompute_h_v32",
    "bwd_dhu_v16",
    "bwd_dhu_v32",
    "prepare_fwd",
    "merge_fwd_v16",
    "merge_fwd_v32",
    "prepare_bwd",
    "prepare_m_bwd",
    "merge_bwd_v16",
    "merge_bwd_v32",
)

COEF_CSV_COLUMNS: tuple[str, ...] = (
    "kernel",
    "a",
    "b",
    "c",
    "sm_count",
    "chunk_size",
    "arch",
    "source",
)

# Canonical SM counts for known target GPUs when `arch` is omitted.
_SM_COUNT_TO_ARCH: dict[int, str] = {
    142: "sm89",   # NVIDIA L40S
    132: "sm90",   # NVIDIA H100 SXM
    170: "sm120",  # NVIDIA GeForce RTX 5090
    188: "sm120",  # NVIDIA RTX PRO 6000 Blackwell
}

_ARCH_DEFAULT_SM_COUNT: dict[str, int] = {
    "sm89": 142,
    "sm90": 132,
    "sm120": 170,
    "generic": 128,
}

# Effective sustained HBM bandwidth (GB/s) for roofline lower-bounding.
# Anchored to L40S measured calibration (631 GB/s, 864 peak) and ~84% peak on sm90/sm120.
_ARCH_EFF_HBM_BW_GBS: dict[str, float] = {
    "sm89": 631.0,
    "sm90": 2800.0,
    "sm120": 1500.0,
    "generic": 800.0,
}

# Hardware-roofline analytic prior tables (ms): t_hat = a * depth + b * u + c.
# Anchored to measured L40S GDN-2 orig_fwd (~506 us at NT=256, BV=32, 80 CTAs)
# and FlashQLA sm90/sm120 measured proportions, scaled by per-SM Tensor Core
# throughput & HBM bandwidth. Tagged source="analytic_prior" (calibrated=False)
# until replaced by measured GPU calibration via fit_autocp_coefs / save_coefs_csv.
_ANALYTIC_PRIORS: dict[str, dict[str, tuple[float, float, float]]] = {
    # L40S (sm89, 142 SMs, 362 BF16 TFLOPS, 181 TF32 TFLOPS, 864 GB/s)
    "sm89": {
        "fwd_h_o_pre_v16": (0.00125, 1.5e-5, 0.010),
        "fwd_h_o_pre_v32": (0.00195, 2.0e-5, 0.010),
        "recompute_h_v16": (0.00080, 1.3e-5, 0.009),
        "recompute_h_v32": (0.00120, 1.8e-5, 0.009),
        "bwd_dhu_v16":     (0.00135, 1.5e-5, 0.010),
        "bwd_dhu_v32":     (0.00215, 2.0e-5, 0.010),
        "prepare_fwd":     (0.00205, 2.2e-5, 0.012),
        "merge_fwd_v16":   (0.00105, 0.8e-5, 0.008),
        "merge_fwd_v32":   (0.00180, 1.0e-5, 0.008),
        "prepare_bwd":     (0.00100, 1.2e-5, 0.009),
        "prepare_m_bwd":   (0.00170, 2.0e-5, 0.012),
        "merge_bwd_v16":   (0.00105, 0.8e-5, 0.008),
        "merge_bwd_v32":   (0.00180, 1.0e-5, 0.008),
    },
    # H100 SXM (sm90, 132 SMs, 989 BF16 TFLOPS, 495 TF32 TFLOPS, 3350 GB/s)
    "sm90": {
        "fwd_h_o_pre_v16": (0.00060, 0.9e-5, 0.007),
        "fwd_h_o_pre_v32": (0.00092, 1.2e-5, 0.007),
        "recompute_h_v16": (0.00040, 0.8e-5, 0.006),
        "recompute_h_v32": (0.00058, 1.1e-5, 0.006),
        "bwd_dhu_v16":     (0.00068, 0.9e-5, 0.007),
        "bwd_dhu_v32":     (0.00105, 1.2e-5, 0.007),
        "prepare_fwd":     (0.00095, 1.3e-5, 0.009),
        "merge_fwd_v16":   (0.00052, 0.5e-5, 0.006),
        "merge_fwd_v32":   (0.00090, 0.7e-5, 0.006),
        "prepare_bwd":     (0.00050, 0.8e-5, 0.007),
        "prepare_m_bwd":   (0.00082, 1.2e-5, 0.009),
        "merge_bwd_v16":   (0.00052, 0.5e-5, 0.006),
        "merge_bwd_v32":   (0.00090, 0.7e-5, 0.006),
    },
    # RTX 5090 (sm120, 170 SMs, 419 BF16 TFLOPS, 209 TF32 TFLOPS, 1792 GB/s)
    # Updated M4a (NV_TILES=4 prepare v2) + M4b (fwd_h_o_rmsnorm) + M1b (bwd_cp_fused) priors
    "sm120": {
        "fwd_h_o_pre_v16": (0.00096, 1.2e-5, 0.010),
        "fwd_h_o_pre_v32": (0.00145, 1.2e-5, 0.010),
        "recompute_h_v16": (0.00062, 1.0e-5, 0.009),
        "recompute_h_v32": (0.00094, 1.4e-5, 0.009),
        "bwd_dhu_v16":     (0.00095, 0.9e-5, 0.010),
        "bwd_dhu_v32":     (0.00140, 1.4e-5, 0.010),
        "prepare_fwd":     (0.00055, 0.8e-5, 0.008),
        "merge_fwd_v16":   (0.00082, 0.6e-5, 0.008),
        "merge_fwd_v32":   (0.00142, 0.8e-5, 0.008),
        "prepare_bwd":     (0.00038, 0.6e-5, 0.008),
        "prepare_m_bwd":   (0.00085, 1.0e-5, 0.009),
        "merge_bwd_v16":   (0.00082, 0.6e-5, 0.008),
        "merge_bwd_v32":   (0.00142, 0.8e-5, 0.008),
    },
}


# =============================================================================
# Data Structures
# =============================================================================


@dataclass(frozen=True)
class KernelCoef:
    """Linear latency proxy coefficients: ``t_ms = a * depth + b * u + c``."""

    a: float
    b: float
    c: float
    source: str = "analytic_prior"

    def predict(self, depth: float, u: float) -> float:
        return max(0.0, self.a * float(depth) + self.b * float(u) + self.c)


@dataclass(frozen=True)
class GDN2AutoCPCoefs:
    """Architecture coefficient table for GDN-2 AutoCP latency prediction."""

    arch: str
    sm_count: int
    chunk_size: int
    kernels: dict[str, KernelCoef]
    source_path: str | None = None
    eff_hbm_bw_gbs: float | None = None

    @property
    def calibrated(self) -> bool:
        """True iff every coefficient row in this table came from GPU measurement."""
        return bool(self.kernels) and all(
            coef.source == "measured" for coef in self.kernels.values()
        )

    def lookup(self, row: str, fallback_kernel: str | None = None) -> KernelCoef:
        """Resolve a tiled kernel row with graceful fallback to base row / prior."""
        if row in self.kernels:
            return self.kernels[row]
        if fallback_kernel and fallback_kernel in self.kernels:
            return self.kernels[fallback_kernel]
        # Strip trailing _v16 / _v32 suffix if a caller fitted un-tiled kernel rows.
        for suffix in ("_v16", "_v32"):
            if row.endswith(suffix):
                base = row[: -len(suffix)]
                if base in self.kernels:
                    return self.kernels[base]
        # Physics fallback if a partial custom table omits a rarely used row.
        prior_map = _ANALYTIC_PRIORS.get(self.arch, _ANALYTIC_PRIORS["sm89"])
        if row in prior_map:
            a, b, c = prior_map[row]
            return KernelCoef(a=a, b=b, c=c, source="analytic_prior")
        if fallback_kernel and fallback_kernel in prior_map:
            a, b, c = prior_map[fallback_kernel]
            return KernelCoef(a=a, b=b, c=c, source="analytic_prior")
        raise KeyError(f"Unknown AutoCP kernel coefficient row {row!r}")


@dataclass(frozen=True)
class GDN2KernelFeatures:
    """Structural schedule depth and CTA counts for every GDN-2 kernel at P."""

    nt: int
    num_partitions: int
    batch_size: int
    num_v_heads: int
    head_v_dim: int
    sm_count: int
    partition_lengths: tuple[int, ...]
    tile_v_fwd: int
    tile_v_recomp: int
    tile_v_bwd: int
    merge_tile_v: int
    use_cp_cache: bool
    is_train: bool
    skip_strong_in_prepare: bool
    depth: dict[str, float]
    u: dict[str, int]
    rows: dict[str, str]
    hbm_mb: dict[str, float] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.hbm_mb is None:
            object.__setattr__(self, "hbm_mb", {})

    @property
    def enable_cp(self) -> bool:
        return self.num_partitions >= 2


@dataclass(frozen=True)
class GDN2AutoCPDecision:
    """Structured AutoCP partition decision with truthful telemetry."""

    enable_cp: bool
    num_partitions: int
    pred_serial_ms: float
    pred_cp_ms: float
    speedup_ratio: float
    reason: str
    arch: str
    calibrated: bool
    candidates_evaluated: int
    kernel_breakdown: dict[str, float]


# =============================================================================
# Architecture & Coefficient Table I/O
# =============================================================================


def normalize_arch(arch: str | None = None, sm_count: int | None = None) -> str:
    """Normalize arch strings ('sm_89', '9.0', 'sm_120a') or infer from SM count."""
    if arch is not None and str(arch).strip():
        raw = str(arch).strip().lower().replace("_", "").replace("-", "")
        if raw.endswith("a") and raw[:-1].startswith("sm") and raw[2:-1].isdigit():
            raw = raw[:-1]
        if raw.startswith("compute") and raw[7:].isdigit():
            raw = "sm" + raw[7:]
        elif "." in raw:
            parts = raw.split(".")
            if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                raw = f"sm{int(parts[0])}{int(parts[1])}"
        elif raw.isdigit():
            raw = f"sm{raw}"
        return raw
    if sm_count is not None:
        inferred = _SM_COUNT_TO_ARCH.get(int(sm_count))
        if inferred is not None:
            return inferred
    return "generic"


def arch_from_compute_capability(major: int, minor: int) -> str:
    """Format CUDA compute capability tuple (major, minor) into canonical arch tag."""
    return f"sm{int(major)}{int(minor)}"


def coefs_path_for(arch: str) -> Path | None:
    """Return the shipped CSV path for `arch` if present on disk, else None."""
    norm = normalize_arch(arch)
    path = COEFS_DIR / f"{norm}.csv"
    return path if path.is_file() else None


def analytic_prior_coefs(
    arch: str = "generic",
    *,
    sm_count: int | None = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> GDN2AutoCPCoefs:
    """Construct physics-based analytic prior coefficients for any architecture.

    Never crashes on unknown architectures: falls back cleanly to a conservative
    generic roofline table scaled from SM89, tagged `source='analytic_prior'`.
    """
    norm = normalize_arch(arch, sm_count=sm_count)
    table = _ANALYTIC_PRIORS.get(norm, _ANALYTIC_PRIORS["sm89"])
    resolved_sm = (
        int(sm_count)
        if (sm_count is not None and int(sm_count) >= 1)
        else _ARCH_DEFAULT_SM_COUNT.get(norm, _ARCH_DEFAULT_SM_COUNT["generic"])
    )
    scale = float(chunk_size) / float(DEFAULT_CHUNK_SIZE)
    kernels = {
        name: KernelCoef(a=a * scale, b=b, c=c, source="analytic_prior")
        for name, (a, b, c) in table.items()
    }
    return GDN2AutoCPCoefs(
        arch=norm,
        sm_count=resolved_sm,
        chunk_size=int(chunk_size),
        kernels=kernels,
        source_path=None,
        eff_hbm_bw_gbs=_ARCH_EFF_HBM_BW_GBS.get(norm, _ARCH_EFF_HBM_BW_GBS["generic"]),
    )


def _read_coefs_csv_uncached(path: Path, expected_arch: str | None = None) -> GDN2AutoCPCoefs:
    if not path.is_file():
        raise FileNotFoundError(f"AutoCP coefficient CSV not found: {path}")
    kernels: dict[str, KernelCoef] = {}
    sm_count: int | None = None
    chunk_size: int | None = None
    csv_arch: str | None = None

    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(
            line for line in f if line.strip() and not line.lstrip().startswith("#")
        )
        for row in reader:
            name = (row.get("kernel") or "").strip()
            if not name:
                continue
            if name in kernels:
                raise ValueError(f"Duplicate kernel row {name!r} in {path}")
            a = float(row["a"])
            b = float(row["b"])
            c = float(row["c"])
            src = (row.get("source") or "analytic_prior").strip() or "analytic_prior"
            if src not in ("analytic_prior", "measured"):
                raise ValueError(
                    f"Invalid source {src!r} for kernel {name!r} in {path}; "
                    f"expected 'analytic_prior' or 'measured'"
                )
            kernels[name] = KernelCoef(a=a, b=b, c=c, source=src)
            if row.get("sm_count"):
                sm_count = int(row["sm_count"])
            elif row.get("P"):
                sm_count = int(row["P"])
            if row.get("chunk_size"):
                chunk_size = int(row["chunk_size"])
            elif row.get("chunk"):
                chunk_size = int(row["chunk"])
            if row.get("arch"):
                csv_arch = normalize_arch(row["arch"])

    if not kernels:
        raise ValueError(f"AutoCP coefficient CSV has no kernel rows: {path}")

    resolved_arch = csv_arch or normalize_arch(expected_arch)
    return GDN2AutoCPCoefs(
        arch=resolved_arch,
        sm_count=sm_count if sm_count is not None else _ARCH_DEFAULT_SM_COUNT.get(resolved_arch, 128),
        chunk_size=chunk_size if chunk_size is not None else DEFAULT_CHUNK_SIZE,
        kernels=kernels,
        source_path=str(path),
        eff_hbm_bw_gbs=_ARCH_EFF_HBM_BW_GBS.get(resolved_arch, _ARCH_EFF_HBM_BW_GBS["generic"]),
    )


@functools.lru_cache(maxsize=16)
def _load_default_coefs_cached(norm_arch: str, sm_count: int | None) -> GDN2AutoCPCoefs:
    path = coefs_path_for(norm_arch)
    if path is not None:
        coefs = _read_coefs_csv_uncached(path, expected_arch=norm_arch)
        if sm_count is not None and int(sm_count) >= 1 and int(sm_count) != coefs.sm_count:
            return replace(coefs, sm_count=int(sm_count))
        return coefs
    return analytic_prior_coefs(norm_arch, sm_count=sm_count)


def load_coefs_csv(
    path: str | os.PathLike[str] | None = None,
    *,
    arch: str | None = None,
    sm_count: int | None = None,
) -> GDN2AutoCPCoefs:
    """Load GDN-2 AutoCP coefficients from CSV, falling back to analytic priors for unknown arch.

    If `path` is explicitly provided, missing or malformed CSVs raise fail-closed.
    If `path` is None, looks up `autocp_coefs/<arch>.csv` and falls back to a
    physics-based analytic prior (`calibrated=False`) for unknown architectures.
    """
    if path is not None:
        return _read_coefs_csv_uncached(Path(path), expected_arch=arch)
    norm_arch = normalize_arch(arch, sm_count=sm_count)
    return _load_default_coefs_cached(norm_arch, int(sm_count) if sm_count is not None else None)


def save_coefs_csv(
    path: str | os.PathLike[str],
    coefs: GDN2AutoCPCoefs,
) -> Path:
    """Write a `GDN2AutoCPCoefs` table to CSV (creating parent directories as needed)."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ordered_names = [k for k in CANONICAL_KERNEL_ROWS if k in coefs.kernels]
    for k in sorted(coefs.kernels):
        if k not in ordered_names:
            ordered_names.append(k)

    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(COEF_CSV_COLUMNS)
        for name in ordered_names:
            kc = coefs.kernels[name]
            writer.writerow([
                name,
                f"{kc.a:.8g}",
                f"{kc.b:.8g}",
                f"{kc.c:.8g}",
                int(coefs.sm_count),
                int(coefs.chunk_size),
                coefs.arch,
                kc.source,
            ])
    return out_path


# =============================================================================
# Core Scheduling & Partition Geometry
# =============================================================================


def schedule_depth(
    runs: Sequence[tuple[float, int]],
    copies: int,
    sm_count: int,
) -> float:
    """Greedy min-heap SM makespan simulator directly adapted from FlashQLA `utils.py`.

    Each entry `(d, count)` in `runs` represents `count * copies` CTAs, each
    performing `d` work units on one SM. CTAs are greedily assigned to the
    earliest-available SM(s); returns the makespan across all `sm_count` SMs.
    """
    sm_count = int(sm_count)
    copies = int(copies)
    if sm_count < 1:
        raise ValueError(f"sm_count must be >= 1, got {sm_count}")
    if copies < 0:
        raise ValueError(f"copies must be >= 0, got {copies}")
    if copies == 0 or not runs:
        return 0.0

    free: dict[float, int] = {0.0: sm_count}
    times: list[float] = [0.0]
    end = 0.0

    for d_raw, count_raw in runs:
        d = float(d_raw)
        count = int(count_raw)
        if d < 0.0 or math.isnan(d):
            raise ValueError(f"run work d must be >= 0 and finite, got {d_raw!r}")
        if count < 0:
            raise ValueError(f"run count must be >= 0, got {count_raw!r}")
        need = count * copies
        if need == 0 or d == 0.0:
            continue
        while need:
            t = times[0]
            n = free[t]
            k = n if n <= need else need
            if k == n:
                del free[t]
                heapq.heappop(times)
            else:
                free[t] = n - k
            t1 = t + d
            if t1 in free:
                free[t1] += k
            else:
                free[t1] = k
                heapq.heappush(times, t1)
            if t1 > end:
                end = t1
            need -= k
    return end


def partition_chunk_lengths(nt: int, p: int) -> list[int]:
    """Exact match to `partition_chunk_start/end` (`(k * NT) // P`) in `gdn2_intracard_cp.h`."""
    nt = int(nt)
    p = int(p)
    if nt < 0:
        raise ValueError(f"nt must be >= 0, got {nt}")
    if p < 1:
        raise ValueError(f"p must be >= 1, got {p}")
    return [((k + 1) * nt) // p - (k * nt) // p for k in range(p)]


def select_merge_tile_v(
    batch_size: int,
    num_v_heads: int,
    head_v_dim: int,
    sm_count: int,
) -> int:
    """Adaptive Stage 2 merge `TILE_V` selector matching `gdn2_cp_merge.cu`.

    Dispatches `TILE_V=16` (2x CTAs, half SMEM for `s_S`) when the `TILE_V=32`
    grid under-fills the GPU (`ceil(V / 32) * B * HV < sm_count` and `V >= 16`),
    otherwise dispatches `TILE_V=32`.
    """
    nv32 = max(1, (int(head_v_dim) + 31) // 32)
    if int(head_v_dim) >= 16 and nv32 * int(batch_size) * int(num_v_heads) < int(sm_count):
        return 16
    return 32


def warmup_from_gk_last_avg(
    avg_gk_last_per_head: Sequence[float],
    tau_log2: float = DEFAULT_DECAY_TOL_LOG2,
) -> list[float]:
    """Convert per-head mean chunk log2 decay (`gk_last`) into warmup chunk counts."""
    if not (math.isfinite(tau_log2) and tau_log2 < 0.0):
        return [math.inf for _ in avg_gk_last_per_head]
    out: list[float] = []
    for avg in avg_gk_last_per_head:
        a = float(avg)
        if a >= -1e-12 or math.isnan(a):
            out.append(math.inf)
        else:
            out.append(float(max(1, math.ceil(tau_log2 / a))))
    return out


def wave_candidates(
    nt: int,
    base_ctas: int,
    sm_count: int,
    *,
    min_chunks: int = DEFAULT_MIN_CHUNKS,
    max_partitions: int = DEFAULT_MAX_PARTITIONS,
) -> list[int]:
    """Generate valid CP partition counts `P in [2, min(max_partitions, nt // min_chunks)]`.

    Focuses on hardware execution-wave boundaries (multiples/near-multiples of
    `sm_count` for `base_ctas * P`), strict makespan-factor Pareto improvements,
    small tail-breakers (`2, 3`), and powers of two. Does NOT blindly restrict
    to powers of 2 and does NOT skip when `base_ctas >= sm_count` (solving the
    1.x-wave tail problem such as L40S 160 CTAs on 142 SMs).
    """
    nt = int(nt)
    base_ctas = int(base_ctas)
    sm_count = int(sm_count)
    min_chunks = int(min_chunks)
    max_partitions = int(max_partitions)

    if sm_count < 1:
        raise ValueError(f"sm_count must be >= 1, got {sm_count}")
    if base_ctas < 1:
        raise ValueError(f"base_ctas must be >= 1, got {base_ctas}")
    if min_chunks < 1:
        raise ValueError(f"min_chunks must be >= 1, got {min_chunks}")

    max_p = min(max_partitions, nt // min_chunks)
    if max_p < 2:
        return []

    cands: set[int] = set()

    # 1. Smallest partition counts (minimal CP overhead & 1.x-wave tail relief).
    cands.add(2)
    if max_p >= 3:
        cands.add(3)

    # 2. Powers of two within bounds.
    p_pow = 2
    while p_pow <= max_p:
        cands.add(p_pow)
        p_pow *= 2

    # 3. Strict Pareto frontier of normalized makespan: ceil(P * base_ctas / sm_count) / P.
    # Captures every P that beats all smaller P on wave fill, including when base_ctas >= sm_count.
    best_factor = ((base_ctas + sm_count - 1) // sm_count) / 1.0
    for p in range(2, max_p + 1):
        waves = (p * base_ctas + sm_count - 1) // sm_count
        factor = waves / float(p)
        if factor < best_factor - 1e-12:
            best_factor = factor
            cands.add(p)

    # 4. Execution-wave fill boundaries: largest P fitting inside w waves (floor(w*SM / base_ctas)).
    # Crucial when multiple P tie on recurrent makespan while shrinking prepare_fwd partition length
    # (e.g., RTX 5090 sm=170, base_ctas=80 -> P=2, 4, 6, 8 all achieve 0.5x makespan).
    if base_ctas < sm_count:
        max_waves = min(max_p * 2, (max_p * base_ctas + sm_count - 1) // sm_count)
        for w in range(1, max_waves + 1):
            p_lo = (w * sm_count) // base_ctas
            if 2 <= p_lo <= max_p:
                cands.add(p_lo)

    return sorted(cands)


# =============================================================================
# Structural Feature Builder
# =============================================================================


def _resolve_warmup_per_head(
    num_v_heads: int,
    warmup_per_head: Sequence[float] | None,
    weak_head_frac: float | None,
    strong_warmup_chunks: int,
) -> list[float]:
    if warmup_per_head is not None:
        if len(warmup_per_head) != num_v_heads:
            raise ValueError(
                f"warmup_per_head length ({len(warmup_per_head)}) != num_v_heads ({num_v_heads})"
            )
        out: list[float] = []
        for w in warmup_per_head:
            wf = float(w)
            if math.isnan(wf) or wf < 0.0:
                raise ValueError(f"Invalid warmup length {w!r}; expected >= 0 or inf")
            out.append(wf)
        return out

    frac = 1.0 if weak_head_frac is None else float(weak_head_frac)
    if math.isnan(frac) or not (0.0 <= frac <= 1.0):
        raise ValueError(f"weak_head_frac must be in [0.0, 1.0], got {weak_head_frac!r}")
    sw = int(strong_warmup_chunks)
    if sw < 1:
        raise ValueError(f"strong_warmup_chunks must be >= 1, got {strong_warmup_chunks}")
    n_weak = int(round(num_v_heads * frac))
    n_strong = num_v_heads - n_weak
    return [float(sw)] * n_strong + [math.inf] * n_weak


def _counter_to_runs(counts: Counter[float]) -> list[tuple[float, int]]:
    # Longest-work CTAs first matches FlashQLA run ordering and minimizes
    # deterministic makespan jitter on ragged partitions.
    return sorted(((d, c) for d, c in counts.items() if d > 0.0 and c > 0), reverse=True)


def _tile_v_row_tag(tile_v: int) -> str:
    return "v16" if int(tile_v) <= 16 else "v32"


def build_struct_features(
    nt: int,
    num_partitions: int,
    batch_size: int,
    num_v_heads: int,
    head_v_dim: int,
    sm_count: int,
    *,
    tile_v_fwd: int = 32,
    tile_v_recomp: int = 32,
    tile_v_bwd: int = 16,
    warmup_per_head: Sequence[float] | None = None,
    weak_head_frac: float | None = None,
    strong_warmup_chunks: int = DEFAULT_STRONG_WARMUP_CHUNKS,
    is_train: bool = True,
    use_cp_cache: bool = True,
    skip_strong_in_prepare: bool = True,
) -> GDN2KernelFeatures:
    """Compute critical schedule depth (`depth[k]`) and CTA population (`u[k]`) for all GDN-2 kernels."""
    nt = int(nt)
    p = int(num_partitions)
    batch_size = int(batch_size)
    num_v_heads = int(num_v_heads)
    head_v_dim = int(head_v_dim)
    sm_count = int(sm_count)
    tile_v_fwd = int(tile_v_fwd)
    tile_v_recomp = int(tile_v_recomp)
    tile_v_bwd = int(tile_v_bwd)

    if nt < 1:
        raise ValueError(f"nt must be >= 1, got {nt}")
    if p < 1:
        raise ValueError(f"num_partitions must be >= 1, got {p}")
    if batch_size < 1 or num_v_heads < 1 or head_v_dim < 1:
        raise ValueError(
            f"batch_size, num_v_heads, head_v_dim must be >= 1; got {(batch_size, num_v_heads, head_v_dim)}"
        )
    if sm_count < 1:
        raise ValueError(f"sm_count must be >= 1, got {sm_count}")

    lens = tuple(partition_chunk_lengths(nt, p))
    warmups = _resolve_warmup_per_head(
        num_v_heads, warmup_per_head, weak_head_frac, strong_warmup_chunks
    )

    nv_fwd = max(1, (head_v_dim + tile_v_fwd - 1) // tile_v_fwd)
    nv_recomp = max(1, (head_v_dim + tile_v_recomp - 1) // tile_v_recomp)
    nv_bwd = max(1, (head_v_dim + tile_v_bwd - 1) // tile_v_bwd)
    nv_prep = max(1, (head_v_dim + 31) // 32)  # Stage 1 CUDA prepare uses kTileV=32
    merge_tile_v = select_merge_tile_v(batch_size, num_v_heads, head_v_dim, sm_count)
    nv_merge = max(1, (head_v_dim + merge_tile_v - 1) // merge_tile_v)

    bhv = batch_size * num_v_heads
    rows = {
        "fwd_h_o_pre": f"fwd_h_o_pre_{_tile_v_row_tag(tile_v_fwd)}",
        "recompute_h": f"recompute_h_{_tile_v_row_tag(tile_v_recomp)}",
        "bwd_dhu":     f"bwd_dhu_{_tile_v_row_tag(tile_v_bwd)}",
        "prepare_fwd": "prepare_fwd",
        "merge_fwd":   f"merge_fwd_{_tile_v_row_tag(merge_tile_v)}",
        "prepare_bwd": "prepare_bwd",
        "prepare_m_bwd": "prepare_m_bwd",
        "merge_bwd":   f"merge_bwd_{_tile_v_row_tag(merge_tile_v)}",
    }

    # Per-chunk BF16 unique HBM footprint (MB) per (batch_item, head) at K=64, BT=64.
    k_eff = DEFAULT_CHUNK_SIZE
    bt_eff = DEFAULT_CHUNK_SIZE
    chunk_tok_mb = (batch_size * bt_eff * 2.0) / 1e6
    fwd_v_mult = 4 if tile_v_fwd <= 16 else 2  # BV=16 saves h + v_new; BV=32 orig_fwd writes o_pre only
    hbm_per_chunk_fwd = chunk_tok_mb * (3 * k_eff + bt_eff + fwd_v_mult * head_v_dim)
    hbm_per_chunk_recomp = chunk_tok_mb * (2 * k_eff + 3 * head_v_dim)
    hbm_per_chunk_bwd = chunk_tok_mb * (3 * k_eff + bt_eff + 3 * head_v_dim)
    hbm_per_chunk_prep_s = chunk_tok_mb * (2 * k_eff + head_v_dim)
    hbm_per_chunk_prep_m = chunk_tok_mb * (2 * k_eff)
    hbm_per_chunk_prep_bwd = chunk_tok_mb * (3 * k_eff + bt_eff + head_v_dim)

    if p == 1:
        single_run = [(float(nt), 1)]
        depth = {
            "fwd_h_o_pre":   schedule_depth(single_run, nv_fwd * bhv, sm_count),
            "recompute_h":   schedule_depth(single_run, nv_recomp * bhv, sm_count),
            "bwd_dhu":       schedule_depth(single_run, nv_bwd * bhv, sm_count),
            "prepare_fwd":   0.0,
            "merge_fwd":     0.0,
            "prepare_bwd":   0.0,
            "prepare_m_bwd": 0.0,
            "merge_bwd":     0.0,
        }
        u = {
            "fwd_h_o_pre":   nv_fwd * bhv,
            "recompute_h":   nv_recomp * bhv,
            "bwd_dhu":       nv_bwd * bhv,
            "prepare_fwd":   0,
            "merge_fwd":     0,
            "prepare_bwd":   0,
            "prepare_m_bwd": 0,
            "merge_bwd":     0,
        }
        total_head_chunks = float(num_v_heads * nt)
        hbm_mb = {
            "fwd_h_o_pre":   total_head_chunks * hbm_per_chunk_fwd,
            "recompute_h":   total_head_chunks * hbm_per_chunk_recomp,
            "bwd_dhu":       total_head_chunks * hbm_per_chunk_bwd,
            "prepare_fwd":   0.0,
            "merge_fwd":     0.0,
            "prepare_bwd":   0.0,
            "prepare_m_bwd": 0.0,
            "merge_bwd":     0.0,
        }
        return GDN2KernelFeatures(
            nt=nt,
            num_partitions=1,
            batch_size=batch_size,
            num_v_heads=num_v_heads,
            head_v_dim=head_v_dim,
            sm_count=sm_count,
            partition_lengths=lens,
            tile_v_fwd=tile_v_fwd,
            tile_v_recomp=tile_v_recomp,
            tile_v_bwd=tile_v_bwd,
            merge_tile_v=merge_tile_v,
            use_cp_cache=bool(use_cp_cache),
            is_train=bool(is_train),
            skip_strong_in_prepare=bool(skip_strong_in_prepare),
            depth=depth,
            u=u,
            rows=rows,
            hbm_mb=hbm_mb,
        )

    # Per-head forward & backward decay classification across partition boundaries.
    fwd_stage3_counts: Counter[float] = Counter()
    bwd_stage3_counts: Counter[float] = Counter()
    prep_fwd_counts: Counter[float] = Counter()
    merge_fwd_counts: Counter[float] = Counter()
    prep_bwd_ds_counts: Counter[float] = Counter()
    prep_bwd_m_counts: Counter[float] = Counter()
    merge_bwd_counts: Counter[float] = Counter()
    prep_fwd_s_chunks = 0.0
    prep_fwd_m_only_chunks = 0.0
    prep_bwd_ds_chunks = 0.0
    prep_bwd_m_chunks = 0.0

    # In fused prepare_sm_fwd, warps 0..3 compute S across nv_prep V-tiles while
    # warps 4..7 compute M[K, K] in parallel. Scaling factor equals 1.0 at V=128
    # (nv_prep=4), 0.75 when M-bound at V<=96, and scales linearly for V>128.
    prep_sm_v_scale = max(0.75, 0.25 * nv_prep)
    prep_m_only_scale = 0.75  # p=P-1 M-only CTA skips S warps
    # use_v2=True prepare_bwd processes up to NV_TILES=4 (V<=128) in 1 CTA per (p, bhv);
    # only V>128 spawns (nv_prep - 4) overflow v1 CTAs.
    prep_bwd_v_scale = 0.25 * min(nv_prep, 4)
    prep_bwd_overflow = max(0, nv_prep - 4)

    compute_bwd_cache = bool(is_train and use_cp_cache)
    prep_fwd_parts = p if compute_bwd_cache else (p - 1)

    for w_h in warmups:
        # Forward boundary p in 1..P-1 looks back over partition p-1 (len lens[p-1]).
        fwd_wins = [0] * p
        for part in range(1, p):
            prev_len = lens[part - 1]
            if math.isfinite(w_h) and 0.0 < w_h <= prev_len:
                fwd_wins[part] = int(math.ceil(w_h))
        has_weak_fwd = any(fwd_wins[part] == 0 for part in range(1, p))

        # Backward boundary p in 0..P-2 looks forward over partition p+1 (len lens[p+1]).
        bwd_wins = [0] * p
        for part in range(p - 1):
            next_len = lens[part + 1]
            if math.isfinite(w_h) and 0.0 < w_h <= next_len:
                bwd_wins[part] = int(math.ceil(w_h))
        has_weak_bwd = any(bwd_wins[part] == 0 for part in range(p - 1))

        # Stage 3 forward (fwd_h_o_pre & recompute_h): partition length + inline warmup.
        for part in range(p):
            inline_w = (
                fwd_wins[part]
                if (skip_strong_in_prepare and part > 0 and not has_weak_fwd and fwd_wins[part] > 0)
                else 0
            )
            fwd_stage3_counts[float(lens[part] + inline_w)] += 1

        # Stage 3 backward (bwd_dhu): partition length + inline warmup.
        for part in range(p):
            inline_w = (
                bwd_wins[part]
                if (skip_strong_in_prepare and part < p - 1 and not has_weak_bwd and bwd_wins[part] > 0)
                else 0
            )
            bwd_stage3_counts[float(lens[part] + inline_w)] += 1

        # Stage 1 forward (fused S+M prepare_fwd): grid (prep_fwd_parts, B * HV).
        for part in range(p - 1):
            wlen = fwd_wins[part + 1]
            if wlen == 0:
                # Weak boundary: computes S_tilde + M_fwd across the full partition.
                prep_fwd_counts[float(lens[part]) * prep_sm_v_scale] += 1
                prep_fwd_s_chunks += float(lens[part])
            elif not (skip_strong_in_prepare and not has_weak_fwd):
                # Strong boundary on a mixed head (or skip disabled): S_tilde warmup only.
                prep_fwd_counts[float(wlen) * (0.25 * nv_prep)] += 1
                prep_fwd_s_chunks += float(wlen)
        if compute_bwd_cache:
            # p = P - 1 computes M_fwd[P-1] only if bwd_wins[P-2] == 0 (weak tail).
            if bwd_wins[p - 2] == 0:
                prep_fwd_counts[float(lens[p - 1]) * prep_m_only_scale] += 1
                prep_fwd_m_only_chunks += float(lens[p - 1])

        # Stage 2 forward merge: whole-head true-skip if no weak boundary.
        if has_weak_fwd:
            n_weak_steps = sum(1 for part in range(1, p) if fwd_wins[part] == 0)
            merge_fwd_counts[float(n_weak_steps)] += 1

        # Stage 1 backward dS_tilde: use_v2=True grid (P - 1, B * HV) for NV_TILES<=4,
        # plus (nv_prep - 4) overflow CTAs when V > 128.
        for part in range(1, p):
            wlen = bwd_wins[part - 1]
            if wlen == 0:
                prep_bwd_ds_counts[float(lens[part]) * prep_bwd_v_scale] += 1
                if prep_bwd_overflow > 0:
                    prep_bwd_ds_counts[float(lens[part])] += prep_bwd_overflow
                prep_bwd_ds_chunks += float(lens[part])
                if not use_cp_cache:
                    prep_bwd_m_counts[float(lens[part])] += 1
                    prep_bwd_m_chunks += float(lens[part])
            elif not (skip_strong_in_prepare and not has_weak_bwd):
                prep_bwd_ds_counts[float(wlen) * prep_bwd_v_scale] += 1
                if prep_bwd_overflow > 0:
                    prep_bwd_ds_counts[float(wlen)] += prep_bwd_overflow
                prep_bwd_ds_chunks += float(wlen)

        # Stage 2 backward merge: whole-head true-skip if no weak boundary.
        if has_weak_bwd:
            n_weak_steps_bwd = sum(1 for part in range(p - 1) if bwd_wins[part] == 0)
            merge_bwd_counts[float(n_weak_steps_bwd)] += 1

    fwd_s3_runs = _counter_to_runs(fwd_stage3_counts)
    bwd_s3_runs = _counter_to_runs(bwd_stage3_counts)
    prep_fwd_runs = _counter_to_runs(prep_fwd_counts)
    merge_fwd_runs = _counter_to_runs(merge_fwd_counts)
    prep_bwd_ds_runs = _counter_to_runs(prep_bwd_ds_counts)
    prep_bwd_m_runs = _counter_to_runs(prep_bwd_m_counts)
    merge_bwd_runs = _counter_to_runs(merge_bwd_counts)

    depth = {
        "fwd_h_o_pre":   schedule_depth(fwd_s3_runs, nv_fwd * batch_size, sm_count),
        "recompute_h":   schedule_depth(fwd_s3_runs, nv_recomp * batch_size, sm_count),
        "bwd_dhu":       schedule_depth(bwd_s3_runs, nv_bwd * batch_size, sm_count),
        "prepare_fwd":   schedule_depth(prep_fwd_runs, batch_size, sm_count),
        "merge_fwd":     schedule_depth(merge_fwd_runs, nv_merge * batch_size, sm_count),
        "prepare_bwd":   schedule_depth(prep_bwd_ds_runs, batch_size, sm_count),
        "prepare_m_bwd": (
            0.0 if use_cp_cache else schedule_depth(prep_bwd_m_runs, batch_size, sm_count)
        ),
        "merge_bwd":     schedule_depth(merge_bwd_runs, nv_merge * batch_size, sm_count),
    }

    u = {
        "fwd_h_o_pre":   nv_fwd * bhv * p,
        "recompute_h":   nv_recomp * bhv * p,
        "bwd_dhu":       nv_bwd * bhv * p,
        "prepare_fwd":   prep_fwd_parts * bhv,
        "merge_fwd":     nv_merge * bhv,
        "prepare_bwd":   (1 + prep_bwd_overflow) * (p - 1) * bhv,
        "prepare_m_bwd": 0 if use_cp_cache else (p - 1) * bhv,
        "merge_bwd":     nv_merge * bhv,
    }

    fwd_s3_total_chunks = sum(d * cnt for d, cnt in fwd_stage3_counts.items())
    bwd_s3_total_chunks = sum(d * cnt for d, cnt in bwd_stage3_counts.items())
    hbm_mb = {
        "fwd_h_o_pre":   fwd_s3_total_chunks * hbm_per_chunk_fwd,
        "recompute_h":   fwd_s3_total_chunks * hbm_per_chunk_recomp,
        "bwd_dhu":       bwd_s3_total_chunks * hbm_per_chunk_bwd,
        "prepare_fwd":   prep_fwd_s_chunks * hbm_per_chunk_prep_s + prep_fwd_m_only_chunks * hbm_per_chunk_prep_m,
        "merge_fwd":     0.0,
        "prepare_bwd":   prep_bwd_ds_chunks * hbm_per_chunk_prep_bwd,
        "prepare_m_bwd": 0.0 if use_cp_cache else prep_bwd_m_chunks * hbm_per_chunk_prep_m,
        "merge_bwd":     0.0,
    }

    return GDN2KernelFeatures(
        nt=nt,
        num_partitions=p,
        batch_size=batch_size,
        num_v_heads=num_v_heads,
        head_v_dim=head_v_dim,
        sm_count=sm_count,
        partition_lengths=lens,
        tile_v_fwd=tile_v_fwd,
        tile_v_recomp=tile_v_recomp,
        tile_v_bwd=tile_v_bwd,
        merge_tile_v=merge_tile_v,
        use_cp_cache=bool(use_cp_cache),
        is_train=bool(is_train),
        skip_strong_in_prepare=bool(skip_strong_in_prepare),
        depth=depth,
        u=u,
        rows=rows,
        hbm_mb=hbm_mb,
    )


# =============================================================================
# Latency Prediction & Decision Policy
# =============================================================================


def predict_latency(
    coefs: GDN2AutoCPCoefs,
    feat: GDN2KernelFeatures,
    *,
    mode: str = "train",
    include_recompute_h: bool = True,
) -> tuple[float, dict[str, float], bool]:
    """Predict total latency (ms), per-kernel breakdown, and calibration status."""
    if mode not in VALID_MODES:
        raise ValueError(f"Invalid AutoCP mode {mode!r}; expected one of {VALID_MODES}")

    breakdown: dict[str, float] = {}
    all_measured = True

    def _price(kernel: str, mult: float = 1.0, *, target_key: str | None = None) -> None:
        nonlocal all_measured
        kc = coefs.lookup(feat.rows[kernel], fallback_kernel=kernel)
        if kc.source != "measured":
            all_measured = False
        t_wave = max(0.0, kc.a * float(feat.depth[kernel]) + kc.c)
        hbm_mb = feat.hbm_mb.get(kernel, 0.0)
        if coefs.eff_hbm_bw_gbs is not None and coefs.eff_hbm_bw_gbs > 0.0 and hbm_mb > 0.0:
            # Occupancy-aware HBM roofline: single-GPU controller parallelism gives ~35%
            # baseline bandwidth plus ~0.85 * (bw / sm_count) per active CTA (floored at 10 GB/s),
            # saturating full eff_hbm_bw_gbs around ~75% SM occupancy while throttling 20-40 CTA grids.
            bw_full = float(coefs.eff_hbm_bw_gbs)
            per_cta_bw = max(10.0, 0.85 * bw_full / max(1.0, float(feat.sm_count)))
            eff_bw = min(bw_full, 0.35 * bw_full + float(feat.u[kernel]) * per_cta_bw)
            t_bw = hbm_mb / eff_bw
        else:
            t_bw = 0.0
        t_ms = mult * (max(t_wave, t_bw) + max(0.0, kc.b * float(feat.u[kernel])))
        key = target_key or kernel
        breakdown[key] = breakdown.get(key, 0.0) + t_ms

    if mode in ("infer", "fwd_only"):
        _price("fwd_h_o_pre")
        if feat.enable_cp:
            _price("prepare_fwd")
            _price("merge_fwd")
    elif mode == "bwd_only":
        _price("bwd_dhu")
        if feat.enable_cp:
            _price("prepare_bwd")
            if not feat.use_cp_cache:
                _price("prepare_m_bwd", target_key="prepare_bwd")
            _price("merge_bwd")
    else:  # mode == "train"
        _price("fwd_h_o_pre")
        if include_recompute_h:
            _price("recompute_h")
        _price("bwd_dhu")
        if feat.enable_cp:
            # Without CPCache, h_only recompute cannot reuse h_init_cp and must
            # re-run Stage 0-2 forward preparation a second time.
            fwd_prep_mult = 2.0 if (include_recompute_h and not feat.use_cp_cache) else 1.0
            _price("prepare_fwd", mult=fwd_prep_mult)
            _price("merge_fwd", mult=fwd_prep_mult)
            _price("prepare_bwd")
            if not feat.use_cp_cache:
                _price("prepare_m_bwd", target_key="prepare_bwd")
            _price("merge_bwd")

    total_ms = sum(breakdown.values())
    return total_ms, breakdown, all_measured


def clear_autocp_caches() -> None:
    """Clear memoized AutoCP CSV coefficient and decision caches."""
    _load_default_coefs_cached.cache_clear()
    _decide_intracard_cp_cached.cache_clear()


@functools.lru_cache(maxsize=256)
def _decide_intracard_cp_cached(
    nt: int,
    batch_size: int,
    num_v_heads: int,
    head_v_dim: int,
    sm_count: int,
    mode: str,
    arch: str | None,
    tile_v_fwd: int,
    tile_v_recomp: int,
    tile_v_bwd: int,
    use_cp_cache: bool,
    include_recompute_h: bool,
    skip_strong_in_prepare: bool,
    warmup_per_head_key: tuple[float, ...] | None,
    weak_head_frac: float | None,
    strong_warmup_chunks: int,
    min_chunks: int,
    max_partitions: int,
    margin: float,
    force_cp: bool,
    candidates_key: tuple[int, ...] | None,
) -> GDN2AutoCPDecision:
    return _decide_intracard_cp_impl(
        nt=nt,
        batch_size=batch_size,
        num_v_heads=num_v_heads,
        head_v_dim=head_v_dim,
        sm_count=sm_count,
        mode=mode,
        arch=arch,
        tile_v_fwd=tile_v_fwd,
        tile_v_recomp=tile_v_recomp,
        tile_v_bwd=tile_v_bwd,
        use_cp_cache=use_cp_cache,
        include_recompute_h=include_recompute_h,
        skip_strong_in_prepare=skip_strong_in_prepare,
        warmup_per_head=warmup_per_head_key,
        weak_head_frac=weak_head_frac,
        strong_warmup_chunks=strong_warmup_chunks,
        min_chunks=min_chunks,
        max_partitions=max_partitions,
        margin=margin,
        force_cp=force_cp,
        candidates=candidates_key,
        coefs=None,
        coefs_path=None,
    )


def decide_intracard_cp(
    nt: int,
    batch_size: int,
    num_v_heads: int,
    head_v_dim: int,
    sm_count: int,
    *,
    mode: str = "train",
    arch: str | None = None,
    tile_v_fwd: int = 32,
    tile_v_recomp: int = 32,
    tile_v_bwd: int = 16,
    use_cp_cache: bool = True,
    include_recompute_h: bool = True,
    skip_strong_in_prepare: bool = True,
    warmup_per_head: Sequence[float] | None = None,
    weak_head_frac: float | None = None,
    strong_warmup_chunks: int = DEFAULT_STRONG_WARMUP_CHUNKS,
    min_chunks: int = DEFAULT_MIN_CHUNKS,
    max_partitions: int = DEFAULT_MAX_PARTITIONS,
    margin: float = DEFAULT_AUTOCP_MARGIN,
    force_cp: bool = False,
    candidates: Sequence[int] | None = None,
    coefs: GDN2AutoCPCoefs | None = None,
    coefs_path: str | os.PathLike[str] | None = None,
) -> GDN2AutoCPDecision:
    """Decide whether to enable GDN-2 Intra-Card CP and select the optimal partition count P."""
    if mode not in VALID_MODES:
        raise ValueError(f"Invalid AutoCP mode {mode!r}; expected one of {VALID_MODES}")
    margin_f = float(margin)
    if math.isnan(margin_f) or margin_f < 0.0:
        raise ValueError(f"margin must be finite and >= 0.0, got {margin_f!r}")

    nt_i = int(nt)
    bs_i = int(batch_size)
    hv_i = int(num_v_heads)
    v_i = int(head_v_dim)
    sm_i = int(sm_count)
    min_c_i = int(min_chunks)
    max_p_i = int(max_partitions)

    if nt_i < 0:
        raise ValueError(f"nt must be >= 0, got {nt_i}")
    if bs_i < 1 or hv_i < 1 or v_i < 1:
        raise ValueError(
            f"batch_size, num_v_heads, head_v_dim must be >= 1; got {(bs_i, hv_i, v_i)}"
        )

    if coefs is None and coefs_path is None:
        warmup_key = None if warmup_per_head is None else tuple(float(x) for x in warmup_per_head)
        cand_key = None if candidates is None else tuple(int(p) for p in candidates)
        weak_key = None if weak_head_frac is None else float(weak_head_frac)
        return _decide_intracard_cp_cached(
            nt_i,
            bs_i,
            hv_i,
            v_i,
            sm_i,
            mode,
            arch,
            int(tile_v_fwd),
            int(tile_v_recomp),
            int(tile_v_bwd),
            bool(use_cp_cache),
            bool(include_recompute_h),
            bool(skip_strong_in_prepare),
            warmup_key,
            weak_key,
            int(strong_warmup_chunks),
            min_c_i,
            max_p_i,
            margin_f,
            bool(force_cp),
            cand_key,
        )

    return _decide_intracard_cp_impl(
        nt=nt_i,
        batch_size=bs_i,
        num_v_heads=hv_i,
        head_v_dim=v_i,
        sm_count=sm_i,
        mode=mode,
        arch=arch,
        tile_v_fwd=int(tile_v_fwd),
        tile_v_recomp=int(tile_v_recomp),
        tile_v_bwd=int(tile_v_bwd),
        use_cp_cache=bool(use_cp_cache),
        include_recompute_h=bool(include_recompute_h),
        skip_strong_in_prepare=bool(skip_strong_in_prepare),
        warmup_per_head=warmup_per_head,
        weak_head_frac=weak_head_frac,
        strong_warmup_chunks=int(strong_warmup_chunks),
        min_chunks=min_c_i,
        max_partitions=max_p_i,
        margin=margin_f,
        force_cp=bool(force_cp),
        candidates=candidates,
        coefs=coefs,
        coefs_path=coefs_path,
    )


def _decide_intracard_cp_impl(
    *,
    nt: int,
    batch_size: int,
    num_v_heads: int,
    head_v_dim: int,
    sm_count: int,
    mode: str,
    arch: str | None,
    tile_v_fwd: int,
    tile_v_recomp: int,
    tile_v_bwd: int,
    use_cp_cache: bool,
    include_recompute_h: bool,
    skip_strong_in_prepare: bool,
    warmup_per_head: Sequence[float] | None,
    weak_head_frac: float | None,
    strong_warmup_chunks: int,
    min_chunks: int,
    max_partitions: int,
    margin: float,
    force_cp: bool,
    candidates: Sequence[int] | None,
    coefs: GDN2AutoCPCoefs | None,
    coefs_path: str | os.PathLike[str] | None,
) -> GDN2AutoCPDecision:

    resolved_coefs = (
        coefs
        if coefs is not None
        else load_coefs_csv(
            coefs_path,
            arch=arch,
            sm_count=sm_count if sm_count >= 1 else None,
        )
    )
    resolved_arch = resolved_coefs.arch

    # Handle invalid SM count gracefully instead of crashing caller paths on CPU.
    if sm_count < 1:
        return GDN2AutoCPDecision(
            enable_cp=False,
            num_partitions=1,
            pred_serial_ms=0.0,
            pred_cp_ms=0.0,
            speedup_ratio=1.0,
            reason=f"invalid_sm_count_{sm_count}",
            arch=resolved_arch,
            calibrated=resolved_coefs.calibrated,
            candidates_evaluated=0,
            kernel_breakdown={},
        )

    if nt == 0:
        return GDN2AutoCPDecision(
            enable_cp=False,
            num_partitions=1,
            pred_serial_ms=0.0,
            pred_cp_ms=0.0,
            speedup_ratio=1.0,
            reason="nt_too_small_NT0",
            arch=resolved_arch,
            calibrated=resolved_coefs.calibrated,
            candidates_evaluated=0,
            kernel_breakdown={},
        )

    is_train = mode == "train"
    feat_kw: dict[str, Any] = dict(
        batch_size=batch_size,
        num_v_heads=num_v_heads,
        head_v_dim=head_v_dim,
        sm_count=sm_count,
        tile_v_fwd=int(tile_v_fwd),
        tile_v_recomp=int(tile_v_recomp),
        tile_v_bwd=int(tile_v_bwd),
        warmup_per_head=warmup_per_head,
        weak_head_frac=weak_head_frac,
        strong_warmup_chunks=strong_warmup_chunks,
        is_train=is_train,
        use_cp_cache=bool(use_cp_cache),
        skip_strong_in_prepare=bool(skip_strong_in_prepare),
    )

    serial_feat = build_struct_features(nt, 1, **feat_kw)
    serial_ms, serial_breakdown, serial_measured = predict_latency(
        resolved_coefs,
        serial_feat,
        mode=mode,
        include_recompute_h=include_recompute_h,
    )

    # Build candidate set across all active recurrent & prepare base CTA grids.
    max_p_allowed = min(max_partitions, nt // max(1, min_chunks))
    if candidates is not None:
        cand_list = sorted({int(p) for p in candidates if 2 <= int(p) <= min(max_partitions, nt)})
    elif max_p_allowed < 2:
        cand_list = []
    else:
        bhv = batch_size * num_v_heads
        nv_fwd = max(1, (head_v_dim + int(tile_v_fwd) - 1) // int(tile_v_fwd))
        nv_recomp = max(1, (head_v_dim + int(tile_v_recomp) - 1) // int(tile_v_recomp))
        nv_bwd = max(1, (head_v_dim + int(tile_v_bwd) - 1) // int(tile_v_bwd))

        base_cta_sets: set[int] = set()
        if mode in ("infer", "fwd_only", "train"):
            base_cta_sets.add(nv_fwd * bhv)
            base_cta_sets.add(bhv)  # prepare_fwd grid = P * B * HV wave boundary
        if mode == "train" and include_recompute_h:
            base_cta_sets.add(nv_recomp * bhv)
        if mode in ("bwd_only", "train"):
            base_cta_sets.add(nv_bwd * bhv)

        merged_cands: set[int] = set()
        for base_ctas in base_cta_sets:
            merged_cands.update(
                wave_candidates(
                    nt,
                    base_ctas,
                    sm_count,
                    min_chunks=min_chunks,
                    max_partitions=max_partitions,
                )
            )
        cand_list = sorted(merged_cands)

    if not cand_list:
        return GDN2AutoCPDecision(
            enable_cp=False,
            num_partitions=1,
            pred_serial_ms=serial_ms,
            pred_cp_ms=serial_ms,
            speedup_ratio=1.0,
            reason=f"nt_too_small_NT{nt}",
            arch=resolved_arch,
            calibrated=serial_measured,
            candidates_evaluated=0,
            kernel_breakdown=serial_breakdown,
        )

    best_p = 1
    best_ms = math.inf
    best_breakdown: dict[str, float] = serial_breakdown
    best_measured = serial_measured

    for p in cand_list:
        feat = build_struct_features(nt, p, **feat_kw)
        cp_ms, cp_breakdown, cp_measured = predict_latency(
            resolved_coefs,
            feat,
            mode=mode,
            include_recompute_h=include_recompute_h,
        )
        # Tie-break toward smaller P (lower state memory & boundary count).
        if cp_ms < best_ms - 1e-12:
            best_p = p
            best_ms = cp_ms
            best_breakdown = cp_breakdown
            best_measured = cp_measured

    rel_gain = (serial_ms - best_ms) / max(serial_ms, 1e-9)
    meets_margin = rel_gain >= margin
    enable_cp = bool(force_cp or meets_margin)
    speedup_ratio = serial_ms / max(best_ms, 1e-9)

    if enable_cp:
        reason = "autocp_speedup" if meets_margin else "forced_cp"
        return GDN2AutoCPDecision(
            enable_cp=True,
            num_partitions=best_p,
            pred_serial_ms=serial_ms,
            pred_cp_ms=best_ms,
            speedup_ratio=speedup_ratio,
            reason=reason,
            arch=resolved_arch,
            calibrated=bool(serial_measured and best_measured),
            candidates_evaluated=len(cand_list),
            kernel_breakdown=best_breakdown,
        )

    reason = "below_margin" if best_ms < serial_ms else "no_speedup"
    return GDN2AutoCPDecision(
        enable_cp=False,
        num_partitions=1,
        pred_serial_ms=serial_ms,
        pred_cp_ms=best_ms,
        speedup_ratio=speedup_ratio,
        reason=reason,
        arch=resolved_arch,
        calibrated=bool(serial_measured and best_measured),
        candidates_evaluated=len(cand_list),
        kernel_breakdown=serial_breakdown,
    )


# =============================================================================
# Pure-Python OLS / NNLS Coefficient Fitter (Zero numpy/scipy Dependency)
# =============================================================================


def _solve_linear_system(a_mat: list[list[float]], b_vec: list[float]) -> list[float] | None:
    """Gaussian elimination with partial pivoting for tiny k x k (k <= 3) systems."""
    k = len(b_vec)
    if k == 0:
        return []
    aug = [list(a_mat[i]) + [b_vec[i]] for i in range(k)]
    for col in range(k):
        pivot_row = max(range(col, k), key=lambda r: abs(aug[r][col]))
        pivot = aug[pivot_row][col]
        if abs(pivot) < 1e-14:
            return None
        if pivot_row != col:
            aug[col], aug[pivot_row] = aug[pivot_row], aug[col]
        inv_p = 1.0 / aug[col][col]
        for j in range(col, k + 1):
            aug[col][j] *= inv_p
        for r in range(k):
            if r == col:
                continue
            factor = aug[r][col]
            if factor != 0.0:
                for j in range(col, k + 1):
                    aug[r][j] -= factor * aug[col][j]
    return [aug[i][k] for i in range(k)]


def _fit_subset_ls(
    xs: list[tuple[float, float, float]],
    ys: list[float],
    active: tuple[int, ...],
) -> tuple[float, float, float]:
    """Solve OLS restricted to active parameter indices in {0, 1, 2}."""
    k = len(active)
    if k == 0:
        return (0.0, 0.0, 0.0)
    xtx = [[0.0] * k for _ in range(k)]
    xty = [0.0] * k
    for row, y in zip(xs, ys):
        for i, ai in enumerate(active):
            vi = row[ai]
            xty[i] += vi * y
            for j, aj in enumerate(active):
                xtx[i][j] += vi * row[aj]

    sol = _solve_linear_system(xtx, xty)
    if sol is None:
        # Mild ridge fallback only for rank-deficient degenerate sample sets.
        diag_scale = max((xtx[i][i] for i in range(k)), default=1.0)
        ridge = max(1e-12, 1e-10 * diag_scale)
        for i in range(k):
            xtx[i][i] += ridge
        sol = _solve_linear_system(xtx, xty)
        if sol is None:
            sol = [0.0] * k

    out = [0.0, 0.0, 0.0]
    for i, ai in enumerate(active):
        out[ai] = sol[i]
    return (out[0], out[1], out[2])


def _rss(
    xs: list[tuple[float, float, float]],
    ys: list[float],
    beta: tuple[float, float, float],
) -> float:
    a, b, c = beta
    total = 0.0
    for (x0, x1, x2), y in zip(xs, ys):
        err = (a * x0 + b * x1 + c * x2) - y
        total += err * err
    return total


def _fit_single_kernel(
    rows: list[tuple[float, float, float]],
    *,
    nonneg: bool = False,
) -> tuple[float, float, float]:
    if len(rows) < 3:
        raise ValueError(f"Need at least 3 samples to fit (a, b, c), got {len(rows)}")
    xs = [(float(d), float(u), 1.0) for d, u, _ in rows]
    ys = [float(t) for _, _, t in rows]

    if not nonneg:
        beta = _fit_subset_ls(xs, ys, (0, 1, 2))
        if beta[0] < 0.0:
            # Enforce physical monotonicity a >= 0 by refitting (b, c) with a = 0.
            beta = _fit_subset_ls(xs, ys, (1, 2))
        return beta

    # Exact 3-variable active-set NNLS: evaluate all 2^3 subsets and pick the
    # feasible nonnegative solution minimizing residual sum of squares.
    subsets: tuple[tuple[int, ...], ...] = (
        (0, 1, 2),
        (0, 1),
        (0, 2),
        (1, 2),
        (0,),
        (1,),
        (2,),
        (),
    )
    best_beta = (0.0, 0.0, 0.0)
    best_err = math.inf
    for sub in subsets:
        cand = _fit_subset_ls(xs, ys, sub)
        if cand[0] >= -1e-12 and cand[1] >= -1e-12 and cand[2] >= -1e-12:
            clamped = (max(0.0, cand[0]), max(0.0, cand[1]), max(0.0, cand[2]))
            err = _rss(xs, ys, clamped)
            if err < best_err:
                best_err = err
                best_beta = clamped
    return best_beta


def _extract_sample_tuple(item: Any) -> tuple[float, float, float]:
    if isinstance(item, Mapping):
        depth = float(item["depth"])
        u = float(item["u"])
        if "time_ms" in item:
            t = float(item["time_ms"])
        elif "latency_ms" in item:
            t = float(item["latency_ms"])
        elif "ms" in item:
            t = float(item["ms"])
        else:
            raise KeyError("Sample dict must contain 'time_ms' (or 'latency_ms' / 'ms')")
        return (depth, u, t)
    if isinstance(item, (tuple, list)) and len(item) == 3:
        return (float(item[0]), float(item[1]), float(item[2]))
    raise TypeError(f"Unsupported sample entry {item!r}; expected (depth, u, time_ms) or dict")


def fit_autocp_coefs(
    samples: Mapping[str, Sequence[Any]] | Sequence[Mapping[str, Any]],
    *,
    arch: str = "generic",
    sm_count: int = 142,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    nonneg: bool = False,
    source: str = "measured",
    eff_hbm_bw_gbs: float | None = None,
) -> GDN2AutoCPCoefs:
    """Fit per-kernel linear latency models ``t_ms = a * depth + b * u + c`` in pure Python.

    Accepts either:
      - ``{kernel_name: [(depth, u, time_ms), ...]}`` (or list of dicts), or
      - ``[{"kernel": name, "depth": d, "u": u, "time_ms": t}, ...]``.

    When ``nonneg=False`` (default), performs OLS with physical ``a >= 0``
    enforcement (matching FlashQLA ``fit.py``). When ``nonneg=True``, solves
    exact 3-parameter NNLS (``a >= 0, b >= 0, c >= 0``).
    """
    if source not in ("measured", "analytic_prior"):
        raise ValueError(f"source must be 'measured' or 'analytic_prior', got {source!r}")

    grouped: dict[str, list[tuple[float, float, float]]] = {}
    if isinstance(samples, Mapping):
        for k_name, entries in samples.items():
            grouped[str(k_name).strip()] = [_extract_sample_tuple(e) for e in entries]
    else:
        for entry in samples:
            if not isinstance(entry, Mapping) or "kernel" not in entry:
                raise TypeError("Sequence samples must be dicts containing a 'kernel' key")
            k_name = str(entry["kernel"]).strip()
            grouped.setdefault(k_name, []).append(_extract_sample_tuple(entry))

    if not grouped:
        raise ValueError("samples must contain at least one kernel")

    fitted: dict[str, KernelCoef] = {}
    for k_name, rows in grouped.items():
        a, b, c = _fit_single_kernel(rows, nonneg=nonneg)
        fitted[k_name] = KernelCoef(a=a, b=b, c=c, source=source)

    norm_arch = normalize_arch(arch, sm_count=sm_count)
    resolved_bw = (
        float(eff_hbm_bw_gbs)
        if eff_hbm_bw_gbs is not None
        else _ARCH_EFF_HBM_BW_GBS.get(norm_arch, _ARCH_EFF_HBM_BW_GBS["generic"])
    )
    return GDN2AutoCPCoefs(
        arch=norm_arch,
        sm_count=int(sm_count),
        chunk_size=int(chunk_size),
        kernels=fitted,
        source_path=None,
        eff_hbm_bw_gbs=resolved_bw,
    )


__all__ = [
    "CANONICAL_KERNEL_ROWS",
    "COEFS_DIR",
    "COEF_CSV_COLUMNS",
    "DEFAULT_AUTOCP_MARGIN",
    "DEFAULT_CHUNK_SIZE",
    "DEFAULT_DECAY_TOL_LOG2",
    "DEFAULT_MAX_PARTITIONS",
    "DEFAULT_MIN_CHUNKS",
    "DEFAULT_STRONG_WARMUP_CHUNKS",
    "GDN2AutoCPCoefs",
    "GDN2AutoCPDecision",
    "GDN2KernelFeatures",
    "KernelCoef",
    "VALID_MODES",
    "analytic_prior_coefs",
    "arch_from_compute_capability",
    "build_struct_features",
    "clear_autocp_caches",
    "coefs_path_for",
    "decide_intracard_cp",
    "fit_autocp_coefs",
    "load_coefs_csv",
    "normalize_arch",
    "partition_chunk_lengths",
    "predict_latency",
    "save_coefs_csv",
    "schedule_depth",
    "select_merge_tile_v",
    "warmup_from_gk_last_avg",
    "wave_candidates",
]
