"""Pure-stdlib curriculum schedule interpolation and structural-switch separation guards."""

from __future__ import annotations

import math
from typing import Sequence

# Default mainstream WSD curriculum: steady balanced main mix (0-75%) smoothly ramped
# into gentle annealing (75-100%) across a 5% cosine transition window [72.5%, 77.5%],
# conserving the 250B natural corpus token mix (code 38.75% / NL 36.50% / math 24.75%)
# without extreme single-domain swings or overlap with Stage 2/3 structural switches.
DEFAULT_WSD_BOUNDARIES: tuple[float, ...] = (0.75,)
DEFAULT_WSD_TRANSITION_FRAC: float = 0.05
DEFAULT_WSD_STRUCTURAL_MARGIN_FRAC: float = 0.02
DEFAULT_WSD_WEIGHTS: tuple[tuple[float, float, float], ...] = (
    (38.0, 40.0, 22.0),  # P0: Stable balanced main mix (code / NL / math)
    (41.0, 26.0, 33.0),  # P1: Gentle annealing mix (elevated math & code)
)
DEFAULT_WSD_FIM: tuple[tuple[float, float, float], ...] = (
    (0.55, 0.00, 0.45),
    (0.75, 0.00, 0.70),
)

# Legacy 4-phase hard-domain curriculum retained for explicit caller configs & tests.
DEFAULT_4PHASE_BOUNDARIES: tuple[float, float, float] = (0.33, 0.66, 0.85)
DEFAULT_4PHASE_WEIGHTS: tuple[tuple[float, float, float], ...] = (
    (15.0, 75.0, 10.0),  # P0: Natural Language dominant
    (75.0, 15.0, 10.0),  # P1: Code dominant
    (20.0, 10.0, 70.0),  # P2: Math dominant
    (35.0, 33.0, 32.0),  # P3: Annealing balanced
)
DEFAULT_4PHASE_FIM: tuple[tuple[float, float, float], ...] = (
    (0.25, 0.00, 0.15),
    (0.75, 0.00, 0.50),
    (0.85, 0.00, 0.90),
    (0.80, 0.00, 0.80),
)
_PHASE_LABELS: tuple[str, ...] = ("NL", "CODE", "MATH", "ANNEAL")
_PHASE_LABELS_WSD: tuple[str, ...] = ("MAIN", "ANNEAL")


def _normalize_phase_weights(
    weights: Sequence[Sequence[float]],
    n_phases: int,
) -> list[tuple[float, float, float]]:
    rows = [tuple(float(x) for x in r) for r in weights]
    if len(rows) != n_phases:
        raise ValueError(
            f"curriculum_phase_weights has {len(rows)} phases, expected {n_phases}"
        )
    normalized: list[tuple[float, float, float]] = []
    for p, row in enumerate(rows):
        if len(row) != 3:
            raise ValueError(
                f"curriculum phase {p} weights must have 3 entries (code, web/NL, math), got {row!r}"
            )
        if any((not math.isfinite(v)) or v < 0.0 for v in row):
            raise ValueError(
                f"curriculum phase {p} weights must be finite and >= 0, got {row!r}"
            )
        total = float(sum(row))
        if total <= 0.0:
            raise ValueError(
                f"curriculum phase {p} weights must sum to > 0, got {row!r}"
            )
        normalized.append((row[0] / total, row[1] / total, row[2] / total))
    return normalized


def compute_curriculum_transition_windows(
    boundary_fracs: Sequence[float],
    transition_frac: float,
) -> list[tuple[float, float]]:
    """Compute and validate non-overlapping centered transition ramp windows ``[(lo, hi), ...]``."""
    bounds = tuple(float(x) for x in boundary_fracs)
    prev_b = 0.0
    for b in bounds:
        if not (math.isfinite(b) and prev_b < b < 1.0):
            raise ValueError(
                f"curriculum_boundary_fracs must be strictly increasing in (0, 1), got {bounds!r}"
            )
        prev_b = b
    t_frac = float(transition_frac)
    if not (math.isfinite(t_frac) and 0.0 <= t_frac < 1.0):
        raise ValueError(
            f"curriculum_transition_frac must be finite and in [0, 1), got {transition_frac!r}"
        )
    if not bounds:
        return []
    if t_frac == 0.0:
        return [(b, b) for b in bounds]
    half = 0.5 * t_frac
    windows: list[tuple[float, float]] = []
    for idx, b in enumerate(bounds):
        lo = b - half
        hi = b + half
        if lo < -1e-12 or hi > 1.0 + 1e-12:
            raise ValueError(
                f"curriculum transition window #{idx} [{lo:.4f}, {hi:.4f}] for boundary={b} and "
                f"transition_frac={t_frac} exceeds [0, 1]"
            )
        lo_c = max(0.0, lo)
        hi_c = min(1.0, hi)
        if windows and lo_c < windows[-1][1] - 1e-12:
            raise ValueError(
                f"overlapping curriculum transition windows: #{idx - 1}={windows[-1]} and "
                f"#{idx}=({lo_c:.4f}, {hi_c:.4f}) under transition_frac={t_frac}"
            )
        windows.append((lo_c, hi_c))
    return windows


def interpolate_curriculum_schedule(
    progress: float,
    boundary_fracs: Sequence[float],
    phase_weights: Sequence[Sequence[float]],
    phase_fim_ratios: Sequence[Sequence[float]],
    transition_frac: float,
    *,
    progress_floor: float = 0.0,
    phase_floor: int = 0,
) -> tuple[tuple[float, float, float], tuple[float, float, float], int, bool, float]:
    """Evaluate C1-smooth cosine-interpolated domain weights and FIM ratios at ``progress``.

    Returns ``(weights, fim_ratios, discrete_phase, in_transition, eff_progress)``.
    """
    bounds = tuple(float(x) for x in boundary_fracs)
    n_phases = len(bounds) + 1
    norm_w = _normalize_phase_weights(phase_weights, n_phases)
    fims = [tuple(float(v) for v in row) for row in phase_fim_ratios]
    windows = compute_curriculum_transition_windows(bounds, transition_frac)

    raw_u = min(1.0, max(0.0, float(progress)))
    floor_u = min(1.0, max(0.0, float(progress_floor)))
    p_floor = min(n_phases - 1, max(0, int(phase_floor)))
    u = max(raw_u, floor_u)

    for i, (lo, hi) in enumerate(windows):
        if hi > lo and lo < u < hi:
            t = (u - lo) / (hi - lo)
            alpha = 0.5 * (1.0 - math.cos(math.pi * t))
            w0, w1 = norm_w[i], norm_w[i + 1]
            f0, f1 = fims[i], fims[i + 1]
            w_raw = tuple((1.0 - alpha) * w0[g] + alpha * w1[g] for g in range(3))
            w_sum = sum(w_raw)
            w_out = (w_raw[0] / w_sum, w_raw[1] / w_sum, w_raw[2] / w_sum)
            f_out = (
                (1.0 - alpha) * f0[0] + alpha * f1[0],
                (1.0 - alpha) * f0[1] + alpha * f1[1],
                (1.0 - alpha) * f0[2] + alpha * f1[2],
            )
            disc_phase = max(p_floor, i if u < bounds[i] else i + 1)
            return w_out, f_out, disc_phase, True, u

    disc_phase = n_phases - 1
    for i, b in enumerate(bounds):
        if u < b:
            disc_phase = i
            break
    disc_phase = max(p_floor, disc_phase)
    return norm_w[disc_phase], fims[disc_phase], disc_phase, False, u


def validate_structural_data_switch_separation(
    *,
    switch_step: int,
    curriculum_total_steps: int,
    boundary_fracs: Sequence[float],
    transition_frac: float,
    switch_span_steps: int = 0,
    margin_frac: float = DEFAULT_WSD_STRUCTURAL_MARGIN_FRAC,
    reason: str = "structural_switch",
) -> None:
    """Fail closed if a structural/context switch overlaps any curriculum data-transition window."""
    total = int(curriculum_total_steps)
    if total <= 0:
        raise RuntimeError(f"curriculum_total_steps must be > 0, got {curriculum_total_steps!r}")
    sw_step = int(switch_step)
    if sw_step < 0:
        return
    span = max(0, int(switch_span_steps))
    margin = float(margin_frac)
    if not (math.isfinite(margin) and 0.0 <= margin < 0.5):
        raise RuntimeError(
            f"CURRICULUM_STRUCTURAL_MARGIN_FRAC must be finite and in [0, 0.5), got {margin_frac!r}"
        )
    windows = compute_curriculum_transition_windows(boundary_fracs, transition_frac)
    sw_lo = float(sw_step) / float(total)
    sw_hi = float(sw_step + span) / float(total)
    for idx, (lo, hi) in enumerate(windows):
        guard_lo = max(0.0, lo - margin)
        guard_hi = min(1.0, hi + margin)
        if sw_lo <= guard_hi + 1e-12 and sw_hi >= guard_lo - 1e-12:
            lo_step = int(round(lo * total))
            hi_step = int(round(hi * total))
            g_lo_step = int(round(guard_lo * total))
            g_hi_step = int(round(guard_hi * total))
            raise RuntimeError(
                f"Structural/context switch ({reason}) at step {sw_step}"
                + (f"..{sw_step + span}" if span > 0 else "")
                + f" ({sw_lo * 100:.2f}%..{sw_hi * 100:.2f}% of curriculum_total_steps={total}) "
                f"overlaps curriculum data-mix transition window #{idx} "
                f"[{lo_step}..{hi_step}] (guarded zone [{g_lo_step}..{g_hi_step}], "
                f"margin={margin:.3f}). Structural switches and data-mix switches MUST NOT "
                "share a window; adjust CURRICULUM_BOUNDARY_FRACS, CURRICULUM_TRANSITION_FRAC, "
                "CURRICULUM_TOTAL_STEPS, or the stage switch step."
            )
