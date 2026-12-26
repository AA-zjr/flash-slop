"""Gate 0 CPU Unit & Contract Tests for GDN-2 Intra-Card CP AutoCP, Vector-Decay Math & Registry.

100% pure Python (zero CUDA / PyTorch dependency) so this suite runs fast on any host.
All expected values are derived independently from first-principles makespan arithmetic,
exact GDN-2 chunk recurrences, and static repository scans (strict Role Isolation).
"""

from __future__ import annotations

from contextlib import contextmanager
import math
import os
from pathlib import Path
import random
import re
import sys
import types

import pytest


REPO_ROOT = Path(__file__).resolve().parents[3]


def _ensure_torchfree_gdn2_package() -> None:
    """Allow importing pure-Python `speed.gdn2.{autocp,cuda_intracard_cp}` when torch is absent.

    `speed/gdn2/__init__.py` eagerly imports `.native` (which requires torch). When torch IS
    installed we use the real package untouched; only on torch-free CPU hosts do we register
    namespace shells pointing at the real directories on disk so both `speed.gdn2.autocp` and
    `speed.gdn2.cuda_intracard_cp` execute their real source files cleanly.
    """
    if "speed.gdn2" in sys.modules:
        return
    try:
        import torch  # noqa: F401
        return
    except ImportError:
        pass

    if "speed" not in sys.modules:
        pkg_speed = types.ModuleType("speed")
        pkg_speed.__path__ = [str(REPO_ROOT / "speed")]  # type: ignore[attr-defined]
        sys.modules["speed"] = pkg_speed
    pkg_gdn2 = types.ModuleType("speed.gdn2")
    pkg_gdn2.__path__ = [str(REPO_ROOT / "speed" / "gdn2")]  # type: ignore[attr-defined]
    sys.modules["speed.gdn2"] = pkg_gdn2


_ensure_torchfree_gdn2_package()


@contextmanager
def _temp_env(overrides: dict[str, str | None]):
    prev = {k: os.environ.get(k) for k in overrides}
    try:
        for k, v in overrides.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        yield
    finally:
        for k, v in prev.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


# =============================================================================
# 1. Exact Manual Makespan Verification for schedule_depth
# =============================================================================


@pytest.mark.cpu
def test_schedule_depth_exact_manual_makespan_cpu() -> None:
    from speed.gdn2.autocp import schedule_depth

    # Single wave (CTAs <= SMs): 80 CTAs of length 256 on 142 SMs -> makespan = 256.
    assert schedule_depth([(256.0, 1)], copies=80, sm_count=142) == pytest.approx(256.0)

    # Exact full multiple of waves: 284 CTAs on 142 SMs -> 2 waves * 64 = 128.
    assert schedule_depth([(64.0, 2)], copies=142, sm_count=142) == pytest.approx(128.0)

    # Partial wave / tail wave (L40S bwd_dhu BV=16): 160 CTAs of 256 on 142 SMs ->
    # 142 CTAs run in wave 1 [0..256], remaining 18 CTAs run in wave 2 [256..512] -> makespan = 512.
    assert schedule_depth([(256.0, 1)], copies=160, sm_count=142) == pytest.approx(512.0)

    # Partial wave with P=2: 320 CTAs of 128 on 142 SMs -> ceil(320/142)=3 waves * 128 = 384 (< 512!).
    assert schedule_depth([(128.0, 2)], copies=160, sm_count=142) == pytest.approx(384.0)

    # Partial wave with P=6: 960 CTAs of length ~42.67 on 142 SMs (42*4 + 43*2 = 256 -> 6 partitions):
    # Longest-first greedy simulation on 142 SMs:
    # 2*160=320 CTAs of work 43, then 4*160=640 CTAs of work 42.
    # Wave 1 (142 SMs): 142 x 43 -> finish at 43
    # Wave 2 (142 SMs): 142 x 43 -> finish at 86
    # Wave 3: 36 x 43 (finish 129) + 106 x 42 (finish 128) -> free={128: 106, 129: 36}
    # Remaining 534 x 42:
    #   next 106 at t=128 -> 170; next 36 at t=129 -> 171 (rem 392)
    #   next 106 at t=170 -> 212; next 36 at t=171 -> 213 (rem 250)
    #   next 106 at t=212 -> 254; next 36 at t=213 -> 255 (rem 108)
    #   next 106 at t=254 -> 296; last 2 at t=255 -> 297!
    assert schedule_depth([(43.0, 2), (42.0, 4)], copies=160, sm_count=142) == pytest.approx(297.0)

    # Heterogeneous run lengths on 4 SMs (hand-worked min-heap trace):
    # runs = [(10, 2), (6, 3), (4, 1)], copies=1, sm_count=4:
    #   (10, 2) -> SMs at [10, 10, 0, 0]
    #   (6, 3)  -> 2 SMs at 0->6, 1 SM at 6->12 -> SMs at [12, 10, 10, 6]
    #   (4, 1)  -> 1 SM at 6->10 -> SMs at [12, 10, 10, 10] -> makespan = 12.
    assert schedule_depth([(10.0, 2), (6.0, 3), (4.0, 1)], copies=1, sm_count=4) == pytest.approx(12.0)

    # Heterogeneous with copies=2 on 3 SMs:
    # runs = [(7, 1), (5, 1), (3, 1)], copies=2 -> 2x7, 2x5, 2x3:
    #   2x7 -> [7, 7, 0]
    #   2x5 -> 1 at 0->5, 1 at 5->10 -> [10, 7, 7]
    #   2x3 -> 2 at 7->10 -> [10, 10, 10] -> makespan = 10.
    assert schedule_depth([(7.0, 1), (5.0, 1), (3.0, 1)], copies=2, sm_count=3) == pytest.approx(10.0)

    # Edge cases: empty runs / zero copies / invalid inputs
    assert schedule_depth([], copies=10, sm_count=4) == 0.0
    assert schedule_depth([(10.0, 2)], copies=0, sm_count=4) == 0.0
    assert schedule_depth([(0.0, 5)], copies=10, sm_count=4) == 0.0
    with pytest.raises(ValueError):
        schedule_depth([(10.0, 1)], copies=1, sm_count=0)
    with pytest.raises(ValueError):
        schedule_depth([(-1.0, 1)], copies=1, sm_count=4)
    with pytest.raises(ValueError):
        schedule_depth([(10.0, 1)], copies=-1, sm_count=4)


# =============================================================================
# 2. Wave Candidates, Cross-Arch AutoCP Decisions, CPCache, CSV & Fitting
# =============================================================================


@pytest.mark.cpu
def test_wave_candidates_and_l40s_bwd_tail_wave_cpu() -> None:
    from speed.gdn2.autocp import decide_intracard_cp, partition_chunk_lengths, wave_candidates

    # Partition geometry exactness (must sum to NT and match floor((k+1)*NT/P) - floor(k*NT/P))
    for nt in (17, 64, 128, 255, 256):
        for p in (1, 2, 3, 4, 6, 7, 8):
            lens = partition_chunk_lengths(nt, p)
            assert len(lens) == p
            assert sum(lens) == nt
            assert max(lens) - min(lens) <= 1

    # L40S bwd_dhu (sm89, 142 SMs, B=1, HV=20, V=128, BV=16 -> base_ctas=160 > 142!):
    # wave_candidates MUST NOT return empty or only powers of 2; it must explore tail-breaking P.
    cands_l40s_bwd = wave_candidates(nt=256, base_ctas=160, sm_count=142)
    assert len(cands_l40s_bwd) >= 4
    assert 2 in cands_l40s_bwd and 3 in cands_l40s_bwd
    # Must include non-power-of-two Pareto tail-breakers (e.g., 5, 6, 7 where 960/142=6.76 waves)
    assert any(p not in (2, 4, 8, 16) for p in cands_l40s_bwd)
    assert all(2 <= p <= 16 for p in cands_l40s_bwd)

    # Verify calibrated L40S sm89 HV=20 (HBM-bandwidth saturated at 631 GB/s):
    # AutoCP MUST still evaluate tail-breaking candidates (>= 4), report calibrated=True
    # (all active rows are measured), and suppress CP to enable_cp=False, P=1 across all modes!
    for mode in ("train", "fwd_only", "bwd_only"):
        dec_l40s_sat = decide_intracard_cp(
            nt=256,
            batch_size=1,
            num_v_heads=20,
            head_v_dim=128,
            sm_count=142,
            mode=mode,
            arch="sm89",
            tile_v_bwd=16,
            use_cp_cache=True,
        )
        assert dec_l40s_sat.candidates_evaluated >= 4
        assert dec_l40s_sat.enable_cp is False
        assert dec_l40s_sat.num_partitions == 1
        assert dec_l40s_sat.reason == "no_speedup"
        assert dec_l40s_sat.pred_cp_ms >= dec_l40s_sat.pred_serial_ms
        assert dec_l40s_sat.calibrated is True

    # Under-saturated L40S sm89 (HV=4..8, where wave depth dominates HBM floor):
    # MUST enable CP (P >= 2) with calibrated=True and real predicted speedup!
    for hv_under in (4, 8):
        for mode in ("train", "fwd_only"):
            dec_l40s_under = decide_intracard_cp(
                nt=256,
                batch_size=1,
                num_v_heads=hv_under,
                head_v_dim=128,
                sm_count=142,
                mode=mode,
                arch="sm89",
                use_cp_cache=True,
            )
            assert dec_l40s_under.arch == "sm89"
            assert dec_l40s_under.enable_cp is True
            assert dec_l40s_under.num_partitions >= 2
            assert dec_l40s_under.pred_cp_ms < dec_l40s_under.pred_serial_ms
            assert dec_l40s_under.speedup_ratio > 1.05
            assert dec_l40s_under.calibrated is True
            assert "fwd_h_o_pre" in dec_l40s_under.kernel_breakdown
            assert "prepare_fwd" in dec_l40s_under.kernel_breakdown
    dec_l40s_hv4_bwd = decide_intracard_cp(
        nt=256, batch_size=1, num_v_heads=4, head_v_dim=128, sm_count=142,
        mode="bwd_only", arch="sm89", tile_v_bwd=16, use_cp_cache=True,
    )
    assert dec_l40s_hv4_bwd.enable_cp is True and dec_l40s_hv4_bwd.num_partitions >= 2
    assert dec_l40s_hv4_bwd.calibrated is True

    # H100 SXM (sm90, 132 SMs, 2800 GB/s HBM -> NOT bandwidth-saturated at HV=20):
    # train and bwd_only MUST enable CP (P >= 2) with truthful calibrated=False (analytic_prior CSV).
    for mode in ("train", "bwd_only"):
        dec_h100 = decide_intracard_cp(
            nt=256,
            batch_size=1,
            num_v_heads=20,
            head_v_dim=128,
            sm_count=132,
            mode=mode,
            arch="sm90",
            use_cp_cache=True,
        )
        assert dec_h100.arch == "sm90"
        assert dec_h100.enable_cp is True
        assert dec_h100.num_partitions >= 2
        assert dec_h100.pred_cp_ms < dec_h100.pred_serial_ms
        assert dec_h100.calibrated is False
        assert "bwd_dhu" in dec_h100.kernel_breakdown

    # Large batch (B=4 -> 320+ fwd / 640+ bwd CTAs already saturating all SMs) stays P=1 across all arches
    for arch, sm_count in (("sm89", 142), ("sm90", 132), ("sm120", 170)):
        dec_b4 = decide_intracard_cp(
            nt=256,
            batch_size=4,
            num_v_heads=20,
            head_v_dim=128,
            sm_count=sm_count,
            mode="train",
            arch=arch,
            use_cp_cache=True,
        )
        assert dec_b4.enable_cp is False
        assert dec_b4.num_partitions == 1

    # RTX 5090 (sm120, 170 SMs, 1500 GB/s, 13/13 rows calibrated):
    # - bwd_only at HV=20 NT=256 (16K) stays P=1 (no_speedup), calibrated=True
    # - M4a+M4b unlocks enable_cp=True (P >= 2) at HV=20 NT=256 & NT=512 (train & fwd_only), calibrated=True
    # - under-saturated HV=4..8 train at NT=256 -> MUST enable CP (P >= 2), calibrated=True
    dec_5090_bwd = decide_intracard_cp(
        nt=256,
        batch_size=1,
        num_v_heads=20,
        head_v_dim=128,
        sm_count=170,
        mode="bwd_only",
        arch="sm120",
        tile_v_bwd=16,
        use_cp_cache=True,
    )
    assert dec_5090_bwd.enable_cp is False and dec_5090_bwd.num_partitions == 1
    assert dec_5090_bwd.calibrated is True

    dec_5090_train_16k = decide_intracard_cp(
        nt=256,
        batch_size=1,
        num_v_heads=20,
        head_v_dim=128,
        sm_count=170,
        mode="train",
        arch="sm120",
        tile_v_fwd=128,
        use_cp_cache=True,
    )
    assert dec_5090_train_16k.enable_cp is True and dec_5090_train_16k.num_partitions >= 2
    assert dec_5090_train_16k.calibrated is True

    dec_5090_fwd_16k = decide_intracard_cp(
        nt=256,
        batch_size=1,
        num_v_heads=20,
        head_v_dim=128,
        sm_count=170,
        mode="fwd_only",
        arch="sm120",
        tile_v_fwd=32,
    )
    assert dec_5090_fwd_16k.enable_cp is True and dec_5090_fwd_16k.num_partitions >= 2
    assert dec_5090_fwd_16k.calibrated is True

    dec_5090_fwd_32k = decide_intracard_cp(
        nt=512,
        batch_size=1,
        num_v_heads=20,
        head_v_dim=128,
        sm_count=170,
        mode="fwd_only",
        arch="sm120",
        tile_v_fwd=32,
    )
    assert dec_5090_fwd_32k.enable_cp is True and dec_5090_fwd_32k.num_partitions >= 2
    assert dec_5090_fwd_32k.calibrated is True

    dec_5090_under = decide_intracard_cp(
        nt=256,
        batch_size=1,
        num_v_heads=8,
        head_v_dim=128,
        sm_count=170,
        mode="train",
        arch="sm120",
        use_cp_cache=True,
    )
    assert dec_5090_under.enable_cp is True and dec_5090_under.num_partitions >= 2
    assert dec_5090_under.calibrated is True


@pytest.mark.cpu
def test_autocp_short_sequences_and_cp_cache_monotonicity_cpu() -> None:
    from speed.gdn2.autocp import decide_intracard_cp

    # Short sequences (NT=16, NT=32): must stay P=1 unless force_cp=True (and NT=16 < 2*16 stays P=1 even forced)
    for arch, sm_count in (("sm89", 142), ("sm90", 132), ("sm120", 170)):
        dec_nt16 = decide_intracard_cp(16, 1, 20, 128, sm_count, mode="train", arch=arch)
        assert dec_nt16.enable_cp is False and dec_nt16.num_partitions == 1
        dec_nt16_forced = decide_intracard_cp(16, 1, 20, 128, sm_count, mode="train", arch=arch, force_cp=True)
        assert dec_nt16_forced.enable_cp is False and dec_nt16_forced.num_partitions == 1

        dec_nt32 = decide_intracard_cp(32, 1, 20, 128, sm_count, mode="train", arch=arch)
        assert dec_nt32.enable_cp is False and dec_nt32.num_partitions == 1
        dec_nt32_forced = decide_intracard_cp(32, 1, 20, 128, sm_count, mode="train", arch=arch, force_cp=True)
        assert dec_nt32_forced.enable_cp is True and dec_nt32_forced.num_partitions == 2
        assert dec_nt32_forced.reason == "forced_cp"

    # use_cp_cache=True must STRICTLY reduce predicted CP latency vs use_cp_cache=False
    for arch, sm_count in (("sm89", 142), ("sm90", 132), ("sm120", 170)):
        for mode in ("train", "bwd_only"):
            for include_recomp in (True, False):
                if mode == "bwd_only" and not include_recomp:
                    continue
                dec_cached = decide_intracard_cp(
                    256, 1, 20, 128, sm_count,
                    mode=mode, arch=arch, use_cp_cache=True,
                    include_recompute_h=include_recomp,
                )
                dec_uncached = decide_intracard_cp(
                    256, 1, 20, 128, sm_count,
                    mode=mode, arch=arch, use_cp_cache=False,
                    include_recompute_h=include_recomp,
                )
                assert dec_cached.pred_cp_ms < dec_uncached.pred_cp_ms, (
                    f"{arch}/{mode}/recomp={include_recomp}: expected cached ({dec_cached.pred_cp_ms:.4f}ms) "
                    f"< uncached ({dec_uncached.pred_cp_ms:.4f}ms)"
                )

    # Invalid mode must fail closed with ValueError; invalid sm_count returns P=1 gracefully
    with pytest.raises(ValueError):
        decide_intracard_cp(256, 1, 20, 128, 142, mode="bogus_mode")
    dec_bad_sm = decide_intracard_cp(256, 1, 20, 128, 0, mode="train", arch="sm89")
    assert dec_bad_sm.enable_cp is False and dec_bad_sm.num_partitions == 1


@pytest.mark.cpu
def test_autocp_csv_loading_fallback_and_fit_recovery_cpu(tmp_path: Path) -> None:
    from speed.gdn2.autocp import (
        CANONICAL_KERNEL_ROWS,
        decide_intracard_cp,
        fit_autocp_coefs,
        load_coefs_csv,
        save_coefs_csv,
    )

    # 1. Verify sm89, sm90, sm120 CSV loading & truthful row-level / decision-level calibration
    sm89_measured_rows = {
        "fwd_h_o_pre_v16",
        "fwd_h_o_pre_v32",
        "recompute_h_v16",
        "recompute_h_v32",
        "bwd_dhu_v16",
        "prepare_fwd",
        "merge_fwd_v16",
        "prepare_bwd",
        "merge_bwd_v16",
    }
    sm89_unmeasured_rows = {
        "bwd_dhu_v32",
        "merge_fwd_v32",
        "prepare_m_bwd",
        "merge_bwd_v32",
    }
    assert sm89_measured_rows | sm89_unmeasured_rows == set(CANONICAL_KERNEL_ROWS)
    assert not (sm89_measured_rows & sm89_unmeasured_rows)

    expected_sms = {"sm89": 142, "sm90": 132, "sm120": 170}
    for arch, exp_sm in expected_sms.items():
        coefs = load_coefs_csv(arch=arch)
        assert coefs.arch == arch
        assert coefs.sm_count == exp_sm
        assert coefs.source_path is not None and Path(coefs.source_path).is_file()
        assert coefs.eff_hbm_bw_gbs is not None and coefs.eff_hbm_bw_gbs > 0.0
        # Full-table calibrated: sm120 is 13/13 measured (True); sm89 has 9/13 measured + 4 auxiliary
        # analytic_prior (False); sm90 is 100% analytic_prior (False).
        assert coefs.calibrated is (arch == "sm120")
        for row in CANONICAL_KERNEL_ROWS:
            assert row in coefs.kernels
            kc = coefs.kernels[row]
            expected_src = (
                "measured"
                if (arch == "sm120" or (arch == "sm89" and row in sm89_measured_rows))
                else "analytic_prior"
            )
            assert kc.source == expected_src, (
                f"{arch}.csv row {row!r}: expected source={expected_src!r}, got {kc.source!r}"
            )
            assert kc.a > 0.0 and kc.b >= 0.0 and kc.c >= 0.0

    # Active sm89 decision (use_cp_cache=True) touches ONLY measured rows -> dec.calibrated is True;
    # uncached sm89 train/bwd_only touches analytic_prior prepare_m_bwd -> dec.calibrated is False!
    dec_sm89_active = decide_intracard_cp(256, 1, 20, 128, 142, mode="train", arch="sm89", use_cp_cache=True)
    assert dec_sm89_active.calibrated is True
    dec_sm89_uncached = decide_intracard_cp(256, 1, 20, 128, 142, mode="train", arch="sm89", use_cp_cache=False)
    assert dec_sm89_uncached.calibrated is False

    # Aliases normalize properly ('sm_90a', 'sm_120a', '8.9')
    assert load_coefs_csv(arch="sm_90a").arch == "sm90"
    assert load_coefs_csv(arch="sm_120a").arch == "sm120"
    assert load_coefs_csv(arch="8.9").arch == "sm89"

    # 2. Unknown architecture falls back to physics analytic prior without crashing
    unk = load_coefs_csv(arch="sm999", sm_count=108)
    assert unk.arch == "sm999"
    assert unk.sm_count == 108
    assert unk.source_path is None
    assert unk.calibrated is False
    dec_unk = decide_intracard_cp(256, 1, 20, 128, 108, mode="train", arch="sm999")
    assert dec_unk.arch == "sm999" and dec_unk.calibrated is False and dec_unk.pred_serial_ms > 0.0

    # Explicit missing path must fail closed
    with pytest.raises(FileNotFoundError):
        load_coefs_csv(tmp_path / "does_not_exist.csv")

    # 3. Synthetic noisy linear data recovery via fit_autocp_coefs (OLS & NNLS) + CSV round-trip
    rng = random.Random(20260410)
    truth = {
        "fwd_h_o_pre_v32": (0.00210, 1.8e-5, 0.0110),
        "recompute_h_v32": (0.00125, 1.4e-5, 0.0085),
        "bwd_dhu_v16": (0.00140, 1.6e-5, 0.0105),
        "prepare_fwd": (0.00190, 2.1e-5, 0.0130),
        "merge_fwd_v16": (0.00100, 0.9e-5, 0.0075),
        "prepare_bwd": (0.00095, 1.1e-5, 0.0090),
        "merge_bwd_v16": (0.00100, 0.9e-5, 0.0075),
    }
    samples: dict[str, list[tuple[float, float, float]]] = {}
    for kname, (a_true, b_true, c_true) in truth.items():
        rows = []
        for _ in range(80):
            depth = rng.uniform(16.0, 512.0)
            u_ctas = float(rng.randint(40, 2048))
            noise = rng.gauss(0.0, 1.5e-4)  # tiny realistic timing jitter
            t_ms = a_true * depth + b_true * u_ctas + c_true + noise
            rows.append((depth, u_ctas, t_ms))
        samples[kname] = rows

    for nonneg in (False, True):
        fitted = fit_autocp_coefs(samples, arch="sm89", sm_count=142, nonneg=nonneg, source="measured")
        assert fitted.calibrated is True
        for kname, (a_true, b_true, c_true) in truth.items():
            kc = fitted.kernels[kname]
            assert kc.source == "measured"
            assert math.isclose(kc.a, a_true, rel_tol=0.02, abs_tol=5e-5)
            assert math.isclose(kc.b, b_true, rel_tol=0.05, abs_tol=2e-6)
            assert math.isclose(kc.c, c_true, rel_tol=0.05, abs_tol=5e-4)

    # Save & reload measured CSV -> calibrated stays True and decide_intracard_cp reports calibrated=True
    csv_out = tmp_path / "measured_sm89.csv"
    full_samples = dict(samples)
    for row in CANONICAL_KERNEL_ROWS:
        if row not in full_samples:
            full_samples[row] = [(d, float(u), 0.001 * d + 1e-5 * u + 0.01) for d, u in ((16, 40), (64, 160), (256, 80), (128, 640))]
    measured_full = fit_autocp_coefs(full_samples, arch="sm89", sm_count=142, nonneg=True, source="measured")
    save_coefs_csv(csv_out, measured_full)
    reloaded = load_coefs_csv(csv_out)
    assert reloaded.calibrated is True
    dec_meas = decide_intracard_cp(256, 1, 20, 128, 142, mode="train", coefs=reloaded)
    assert dec_meas.calibrated is True


@pytest.mark.cpu
def test_autocp_hbm_roofline_bandwidth_sensitivity_cpu() -> None:
    """Verify physical HBM-bandwidth roofline floor max(t_wave, hbm_mb / eff_hbm_bw_gbs) + b * u.

    1. First-principles unique HBM footprint check for P=1 vs P>=2.
    2. Exact roofline formula check in predict_latency & monotonic response to eff_hbm_bw_gbs.
    3. Doubling eff_hbm_bw_gbs on bandwidth-saturated L40S HV=20 fwd_only flips P=1 -> P>=2.
    4. Halving HV on L40S (HV=20 -> HV=10 fwd_only, HV=20 -> HV=8 train) flips P=1 -> P>=2.
    5. Lowering eff_hbm_bw_gbs suppresses CP from P>=2 -> P=1 on both L40S HV=4 and H100 HV=20.
    """
    from dataclasses import replace
    from speed.gdn2.autocp import (
        build_struct_features,
        decide_intracard_cp,
        load_coefs_csv,
        predict_latency,
    )

    coefs_sm89 = load_coefs_csv(arch="sm89")
    assert coefs_sm89.eff_hbm_bw_gbs == pytest.approx(631.0)

    # 1. Independent first-principles HBM traffic check at B=1, NT=256, HV=20, V=128, K=64, BT=64
    feat_p1 = build_struct_features(256, 1, 1, 20, 128, 142, tile_v_fwd=32, tile_v_bwd=16)
    chunk_tok_mb = (1 * 64 * 2.0) / 1e6
    exp_fwd_mb = 20 * 256 * chunk_tok_mb * (3 * 64 + 64 + 2 * 128)
    exp_recomp_mb = 20 * 256 * chunk_tok_mb * (2 * 64 + 3 * 128)
    exp_bwd_mb = 20 * 256 * chunk_tok_mb * (3 * 64 + 64 + 3 * 128)
    assert feat_p1.hbm_mb["fwd_h_o_pre"] == pytest.approx(exp_fwd_mb, rel=1e-9)
    assert feat_p1.hbm_mb["recompute_h"] == pytest.approx(exp_recomp_mb, rel=1e-9)
    assert feat_p1.hbm_mb["bwd_dhu"] == pytest.approx(exp_bwd_mb, rel=1e-9)
    assert feat_p1.hbm_mb["prepare_fwd"] == 0.0 and feat_p1.hbm_mb["prepare_bwd"] == 0.0

    # P=4 adds prepare_fwd and prepare_bwd unique HBM reads
    feat_p4 = build_struct_features(256, 4, 1, 20, 128, 142, tile_v_fwd=32, tile_v_bwd=16)
    assert feat_p4.hbm_mb["prepare_fwd"] > 0.0
    assert feat_p4.hbm_mb["prepare_bwd"] > 0.0

    # 2. Exact HBM roofline dominance check in predict_latency:
    # At ultra-low BW (100 GB/s), t_bw >> t_wave so total_ms == hbm_mb/bw + b*u for fwd_only P=1.
    coefs_ultra_low = replace(coefs_sm89, eff_hbm_bw_gbs=100.0)
    t_low, bd_low, _ = predict_latency(coefs_ultra_low, feat_p1, mode="fwd_only", include_recompute_h=False)
    kc_fwd = coefs_sm89.lookup("fwd_h_o_pre_v32")
    exp_t_low = exp_fwd_mb / 100.0 + kc_fwd.b * feat_p1.u["fwd_h_o_pre"]
    assert t_low == pytest.approx(exp_t_low, rel=1e-9)
    assert bd_low["fwd_h_o_pre"] == pytest.approx(exp_t_low, rel=1e-9)

    # Monotonicity: lowering eff_hbm_bw_gbs never decreases predicted latency
    t_base, _, _ = predict_latency(coefs_sm89, feat_p1, mode="fwd_only", include_recompute_h=False)
    coefs_2x = replace(coefs_sm89, eff_hbm_bw_gbs=coefs_sm89.eff_hbm_bw_gbs * 2.0)
    t_2x, _, _ = predict_latency(coefs_2x, feat_p1, mode="fwd_only", include_recompute_h=False)
    assert t_low > t_base > t_2x

    # 3. Doubling eff_hbm_bw_gbs on L40S HV=20 fwd_only flips HBM-saturated P=1 -> P>=2!
    dec_sat = decide_intracard_cp(256, 1, 20, 128, 142, mode="fwd_only", coefs=coefs_sm89)
    dec_2x = decide_intracard_cp(256, 1, 20, 128, 142, mode="fwd_only", coefs=coefs_2x)
    assert dec_sat.enable_cp is False and dec_sat.num_partitions == 1
    assert dec_2x.enable_cp is True and dec_2x.num_partitions >= 2
    assert dec_2x.pred_cp_ms < dec_2x.pred_serial_ms

    # 4. Halving HV on L40S (reducing HBM bytes 2x at fixed 631 GB/s) flips P=1 -> P>=2!
    dec_hv20_fwd = decide_intracard_cp(256, 1, 20, 128, 142, mode="fwd_only", arch="sm89")
    dec_hv10_fwd = decide_intracard_cp(256, 1, 10, 128, 142, mode="fwd_only", arch="sm89")
    assert dec_hv20_fwd.enable_cp is False and dec_hv20_fwd.num_partitions == 1
    assert dec_hv10_fwd.enable_cp is True and dec_hv10_fwd.num_partitions >= 2

    dec_hv20_train = decide_intracard_cp(256, 1, 20, 128, 142, mode="train", arch="sm89")
    dec_hv8_train = decide_intracard_cp(256, 1, 8, 128, 142, mode="train", arch="sm89")
    assert dec_hv20_train.enable_cp is False and dec_hv20_train.num_partitions == 1
    assert dec_hv8_train.enable_cp is True and dec_hv8_train.num_partitions >= 2

    # 5. Lowering eff_hbm_bw_gbs suppresses CP from P>=2 -> P=1 on both L40S HV=4 and H100 HV=20!
    dec_sm89_hv4_ok = decide_intracard_cp(256, 1, 4, 128, 142, mode="train", coefs=coefs_sm89)
    dec_sm89_hv4_low = decide_intracard_cp(256, 1, 4, 128, 142, mode="train", coefs=coefs_ultra_low)
    assert dec_sm89_hv4_ok.enable_cp is True and dec_sm89_hv4_ok.num_partitions >= 2
    assert dec_sm89_hv4_low.enable_cp is False and dec_sm89_hv4_low.num_partitions == 1

    coefs_sm90 = load_coefs_csv(arch="sm90")
    coefs_sm90_low = replace(coefs_sm90, eff_hbm_bw_gbs=500.0)
    dec_sm90_ok = decide_intracard_cp(256, 1, 20, 128, 132, mode="train", coefs=coefs_sm90)
    dec_sm90_low = decide_intracard_cp(256, 1, 20, 128, 132, mode="train", coefs=coefs_sm90_low)
    assert dec_sm90_ok.enable_cp is True and dec_sm90_ok.num_partitions >= 2
    assert dec_sm90_low.enable_cp is False and dec_sm90_low.num_partitions == 1


@pytest.mark.cpu
def test_fit_autocp_coefs_preserves_eff_hbm_bw_roundtrip_cpu(tmp_path: Path) -> None:
    """fit_autocp_coefs() MUST resolve arch default eff_hbm_bw_gbs identically to
    save_coefs_csv -> load_coefs_csv, and honor explicit custom eff_hbm_bw_gbs overrides.
    """
    from speed.gdn2.autocp import (
        CANONICAL_KERNEL_ROWS,
        decide_intracard_cp,
        fit_autocp_coefs,
        load_coefs_csv,
        save_coefs_csv,
    )

    samples = {
        row: [
            (16.0, 40.0, 0.001 * 16.0 + 1e-5 * 40.0 + 0.01),
            (64.0, 160.0, 0.001 * 64.0 + 1e-5 * 160.0 + 0.01),
            (256.0, 80.0, 0.001 * 256.0 + 1e-5 * 80.0 + 0.01),
            (128.0, 640.0, 0.001 * 128.0 + 1e-5 * 640.0 + 0.01),
        ]
        for row in CANONICAL_KERNEL_ROWS
    }

    # 1. Default eff_hbm_bw_gbs resolves arch defaults identically across sm89/sm90/sm120/unknown
    for arch, sm, exp_bw in (("sm89", 142, 631.0), ("sm90", 132, 2800.0), ("sm120", 170, 1500.0), ("sm999", 108, 800.0)):
        fitted_arch = fit_autocp_coefs(samples, arch=arch, sm_count=sm, nonneg=True, source="measured")
        assert fitted_arch.eff_hbm_bw_gbs == pytest.approx(exp_bw)

    # 2. Exact in-memory vs save_coefs_csv -> load_coefs_csv round-trip parity on sm89
    fitted = fit_autocp_coefs(samples, arch="sm89", sm_count=142, nonneg=True, source="measured")
    csv_out = tmp_path / "roundtrip_sm89.csv"
    save_coefs_csv(csv_out, fitted)
    reloaded = load_coefs_csv(csv_out)

    assert fitted.eff_hbm_bw_gbs == pytest.approx(631.0)
    assert fitted.eff_hbm_bw_gbs == reloaded.eff_hbm_bw_gbs
    dec_fit = decide_intracard_cp(256, 1, 20, 128, 142, mode="train", coefs=fitted)
    dec_rel = decide_intracard_cp(256, 1, 20, 128, 142, mode="train", coefs=reloaded)
    assert dec_fit.enable_cp is False and dec_fit.num_partitions == 1
    assert dec_fit.enable_cp == dec_rel.enable_cp
    assert dec_fit.num_partitions == dec_rel.num_partitions
    assert math.isclose(dec_fit.pred_serial_ms, dec_rel.pred_serial_ms, rel_tol=1e-6)
    assert math.isclose(dec_fit.pred_cp_ms, dec_rel.pred_cp_ms, rel_tol=1e-6)

    # 3. Custom eff_hbm_bw_gbs override is preserved and shifts HBM-saturated decision cleanly
    fitted_custom = fit_autocp_coefs(
        samples, arch="sm89", sm_count=142, nonneg=True, source="measured", eff_hbm_bw_gbs=2400.0
    )
    assert fitted_custom.eff_hbm_bw_gbs == pytest.approx(2400.0)
    dec_custom = decide_intracard_cp(256, 1, 20, 128, 142, mode="train", coefs=fitted_custom)
    assert dec_custom.enable_cp is True and dec_custom.num_partitions >= 2
    assert dec_custom.pred_cp_ms < dec_fit.pred_cp_ms


# =============================================================================
# 3. Pure-Python Mathematical Identity: GDN-2 Vector Decay M_bwd == M_fwd^T
#    & Bidirectional Decay Window Planning Equivalence
# =============================================================================


def _mat_mul(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    m, k_dim, n = len(a), len(a[0]), len(b[0])
    out = [[0.0] * n for _ in range(m)]
    for i in range(m):
        ai = a[i]
        oi = out[i]
        for kk in range(k_dim):
            aik = ai[kk]
            bk = b[kk]
            for j in range(n):
                oi[j] += aik * bk[j]
    return out


def _mat_t(a: list[list[float]]) -> list[list[float]]:
    m, n = len(a), len(a[0])
    return [[a[i][j] for i in range(m)] for j in range(n)]


def _eye(k_dim: int) -> list[list[float]]:
    return [[1.0 if i == j else 0.0 for j in range(k_dim)] for i in range(k_dim)]


def _max_abs_diff(a: list[list[float]], b: list[list[float]]) -> float:
    return max(abs(a[i][j] - b[i][j]) for i in range(len(a)) for j in range(len(a[0])))


@pytest.mark.cpu
@pytest.mark.parametrize("K,NT,P", [(8, 12, 4), (12, 16, 4), (16, 17, 4)])
def test_gdn2_vector_decay_m_transpose_identity_and_affine_recurrence_cpu(
    K: int, NT: int, P: int
) -> None:
    """Independently compute M_fwd[p] and M_bwd[p] from raw GDN-2 chunk recurrences.

    Forward chunk step (with u_c = 0):
        v_sub = W_c @ S
        S <- diag(2^gk_last_c) S - K_c^T @ v_sub  = (diag(2^gk_last_c) - K_c^T W_c) S
    Backward chunk step (with do_c = 0, dv_init = 0):
        dv = K_c @ dS
        dS <- diag(2^gk_last_c) dS - W_c^T @ dv    = (diag(2^gk_last_c) - W_c^T K_c) dS

    Because T_c_bwd = T_c_fwd^T and partition order reverses in backward,
    M_bwd[p] == M_fwd[p]^T MUST hold EXACTLY for every partition p in 0..P-1.
    """
    rng = random.Random(7000 + K * 31 + NT * 7 + P)
    BT = 4  # compact chunk size for fast exact pure-Python matmuls
    V = 6

    # Generate physically contractive random chunk tensors (K_c, W_c, U_c, Q_c, dO_c, gk_last_c)
    K_chunks: list[list[list[float]]] = []
    W_chunks: list[list[list[float]]] = []
    U_chunks: list[list[list[float]]] = []
    Q_chunks: list[list[list[float]]] = []
    dO_chunks: list[list[list[float]]] = []
    gk_chunks: list[list[float]] = []

    for _c in range(NT):
        kc = [[rng.uniform(-0.25, 0.25) for _ in range(K)] for _ in range(BT)]
        wc = [[rng.uniform(-0.20, 0.20) for _ in range(K)] for _ in range(BT)]
        uc = [[rng.uniform(-0.3, 0.3) for _ in range(V)] for _ in range(BT)]
        qc = [[rng.uniform(-0.25, 0.25) for _ in range(K)] for _ in range(BT)]
        doc = [[rng.uniform(-0.3, 0.3) for _ in range(V)] for _ in range(BT)]
        # Heterogeneous per-channel vector decay in [-1.2, -0.02]
        gkc = [rng.uniform(-1.2, -0.02) for _ in range(K)]
        K_chunks.append(kc)
        W_chunks.append(wc)
        U_chunks.append(uc)
        Q_chunks.append(qc)
        dO_chunks.append(doc)
        gk_chunks.append(gkc)

    # 1. Independently compute M_fwd[p] and M_bwd[p] from the raw chunk recurrences
    M_fwd: list[list[list[float]]] = []
    M_bwd: list[list[list[float]]] = []
    S_tilde: list[list[list[float]]] = []
    dS_tilde: list[list[list[float]]] = []
    scale = K ** -0.5

    for p in range(P):
        c_start = (p * NT) // P
        c_end = ((p + 1) * NT) // P

        # Forward recurrence on M = I_K (homogeneous) and S = 0 (particular)
        m_f = _eye(K)
        s_p = [[0.0] * V for _ in range(K)]
        for c in range(c_start, c_end):
            kc, wc, uc, gkc = K_chunks[c], W_chunks[c], U_chunks[c], gk_chunks[c]
            decay = [math.pow(2.0, g) for g in gkc]
            kc_t = _mat_t(kc)

            # Homogeneous transition: M <- diag(2^g) M - K^T (W M)
            wm = _mat_mul(wc, m_f)
            kt_wm = _mat_mul(kc_t, wm)
            m_f = [[decay[i] * m_f[i][j] - kt_wm[i][j] for j in range(K)] for i in range(K)]

            # Particular state: v_new = u - W S; S <- diag(2^g) S + K^T v_new
            ws = _mat_mul(wc, s_p)
            v_new = [[uc[t][j] - ws[t][j] for j in range(V)] for t in range(BT)]
            kt_vn = _mat_mul(kc_t, v_new)
            s_p = [[decay[i] * s_p[i][j] + kt_vn[i][j] for j in range(V)] for i in range(K)]

        # Backward recurrence on M_bwd = I_K (homogeneous) and dS = 0 (particular) in reverse chunk order
        m_b = _eye(K)
        ds_p = [[0.0] * V for _ in range(K)]
        for c in range(c_end - 1, c_start - 1, -1):
            qc, kc, wc, doc, gkc = Q_chunks[c], K_chunks[c], W_chunks[c], dO_chunks[c], gk_chunks[c]
            decay = [math.pow(2.0, g) for g in gkc]
            wc_t = _mat_t(wc)
            qc_t = _mat_t(qc)

            # Homogeneous backward transition: M_bwd <- diag(2^g) M_bwd - W^T (K M_bwd)
            km = _mat_mul(kc, m_b)
            wt_km = _mat_mul(wc_t, km)
            m_b = [[decay[i] * m_b[i][j] - wt_km[i][j] for j in range(K)] for i in range(K)]

            # Particular backward state: dv = K dS; dS <- diag(2^g) dS + scale * Q^T dO - W^T dv
            dv = _mat_mul(kc, ds_p)
            qt_do = _mat_mul(qc_t, doc)
            wt_dv = _mat_mul(wc_t, dv)
            ds_p = [
                [decay[i] * ds_p[i][j] + scale * qt_do[i][j] - wt_dv[i][j] for j in range(V)]
                for i in range(K)
            ]

        # Exact mathematical identity: M_bwd[p] == M_fwd[p]^T
        err = _max_abs_diff(m_b, _mat_t(m_f))
        assert err < 1e-5, f"M_bwd[{p}] != M_fwd[{p}]^T: max_abs_diff={err:.3e}"

        M_fwd.append(m_f)
        M_bwd.append(m_b)
        S_tilde.append(s_p)
        dS_tilde.append(ds_p)

    # 2. Verify full serial vs CP boundary merge using ONLY M_fwd[p] (fwd) and M_fwd[p]^T (bwd)!
    h0 = [[rng.uniform(-0.3, 0.3) for _ in range(V)] for _ in range(K)]
    dht = [[rng.uniform(-0.3, 0.3) for _ in range(V)] for _ in range(K)]

    # Serial forward boundary states at partition starts
    h_serial_bounds: list[list[list[float]]] = []
    h_cur = [row[:] for row in h0]
    p_starts = {(p * NT) // P: p for p in range(P)}
    for c in range(NT):
        if c in p_starts:
            h_serial_bounds.append([row[:] for row in h_cur])
        kc, wc, uc, gkc = K_chunks[c], W_chunks[c], U_chunks[c], gk_chunks[c]
        decay = [math.pow(2.0, g) for g in gkc]
        ws = _mat_mul(wc, h_cur)
        v_new = [[uc[t][j] - ws[t][j] for j in range(V)] for t in range(BT)]
        kt_vn = _mat_mul(_mat_t(kc), v_new)
        h_cur = [[decay[i] * h_cur[i][j] + kt_vn[i][j] for j in range(V)] for i in range(K)]

    # CP forward merge: H_init[p] = S_tilde[p-1] + M_fwd[p-1] @ H_init[p-1]
    h_cp = [h0]
    for p in range(1, P):
        prod = _mat_mul(M_fwd[p - 1], h_cp[p - 1])
        h_next = [[S_tilde[p - 1][i][j] + prod[i][j] for j in range(V)] for i in range(K)]
        h_cp.append(h_next)
        assert _max_abs_diff(h_next, h_serial_bounds[p]) < 1e-5

    # Serial backward boundary states entering each partition p from its right end (chunk c_end - 1)
    dh_serial_bounds: list[list[list[float]]] = [None] * P  # type: ignore[list-item]
    dh_cur = [row[:] for row in dht]
    p_ends = {((p + 1) * NT) // P - 1: p for p in range(P)}
    for c in range(NT - 1, -1, -1):
        if c in p_ends:
            dh_serial_bounds[p_ends[c]] = [row[:] for row in dh_cur]
        qc, kc, wc, doc, gkc = Q_chunks[c], K_chunks[c], W_chunks[c], dO_chunks[c], gk_chunks[c]
        decay = [math.pow(2.0, g) for g in gkc]
        dv = _mat_mul(kc, dh_cur)
        qt_do = _mat_mul(_mat_t(qc), doc)
        wt_dv = _mat_mul(_mat_t(wc), dv)
        dh_cur = [
            [decay[i] * dh_cur[i][j] + scale * qt_do[i][j] - wt_dv[i][j] for j in range(V)]
            for i in range(K)
        ]

    # CP backward merge using M_fwd[p+1]^T (ZERO separate M_bwd!)
    dh_cp: list[list[list[float]]] = [None] * P  # type: ignore[list-item]
    dh_cp[P - 1] = dht
    for p in range(P - 2, -1, -1):
        prod = _mat_mul(_mat_t(M_fwd[p + 1]), dh_cp[p + 1])
        dh_prev = [[dS_tilde[p + 1][i][j] + prod[i][j] for j in range(V)] for i in range(K)]
        dh_cp[p] = dh_prev
        assert _max_abs_diff(dh_prev, dh_serial_bounds[p]) < 1e-5


@pytest.mark.cpu
def test_bidirectional_decay_window_planning_equivalence_cpu() -> None:
    """Verify Stage 0 bidirectional decay-window planning properties on interior & tail partitions.

    For non-positive chunk decays gk_last <= 0:
    1. On every interior partition p in 1..P-2, total partition decay sum is commutative, so
       (fwd_win[h][p+1] == 0) == (bwd_win[h][p-1] == 0) MUST hold identically!
    2. Positive window lengths fwd_win[h][p+1] and bwd_win[h][p-1] CAN differ when decay is
       asymmetric inside partition p (front-loaded vs back-loaded), proving backward cannot
       simply reuse fwd_win values.
    3. Tail partition p = P-1 can be weak for backward (bwd_win[h][P-2] == 0) even when ALL
       forward boundaries p = 1..P-1 are strong (head_has_weak_fwd == 0), proving fused
       prepare_fwd(compute_bwd_cache=True) MUST still compute M_fwd[P-1]!
    """
    from speed.gdn2.cuda_intracard_cp import DEFAULT_DECAY_TOL_LOG2, plan_decay_windows_reference

    NT, P, K = 32, 4, 12  # 8 chunks per partition: [0..7], [8..15], [16..23], [24..31]
    rng = random.Random(12345)

    # Head 0: random non-positive mixed decay across all chunks
    # Head 1: asymmetric strong inside interior partition p=1 (chunks 8..9 very strong -8.0, chunks 10..15 mild -0.2)
    #         -> bwd_win[0] scans forward from chunk 8 and hits tau in 2 chunks;
    #            fwd_win[2] scans backward from chunk 15 and needs all 7 chunks!
    # Head 2: ALL forward partitions p=0,1,2 are strong (-4.0/chunk), ONLY tail partition p=3 is weak (-0.1/chunk)!
    #         -> fwd_win = [0, 4, 4, 4] (all strong in fwd!), bwd_win[2] == 0 (weak tail in bwd!)
    # Head 3: ONE slow channel in interior partition p=2 makes both fwd_win[3]==0 and bwd_win[1]==0.
    HV = 4
    gk_last: list[list[list[float]]] = [[[0.0] * K for _ in range(HV)] for _ in range(NT)]

    for c in range(NT):
        # Head 0: random non-positive decays
        gk_last[c][0] = [rng.uniform(-3.0, -0.05) for _ in range(K)]
        # Head 1: strong everywhere except asymmetric p=1 ([8..15])
        if 8 <= c <= 9:
            gk_last[c][1] = [-8.0] * K
        elif 10 <= c <= 15:
            gk_last[c][1] = [-0.2] * K
        else:
            gk_last[c][1] = [-5.0] * K
        # Head 2: strong on p=0,1,2 (chunks 0..23), weak on tail p=3 (chunks 24..31)
        if c < 24:
            gk_last[c][2] = [-4.0] * K
        else:
            gk_last[c][2] = [-0.1] * K
        # Head 3: strong everywhere except channel K-1 on interior p=2 (chunks 16..23)
        if 16 <= c <= 23:
            gk_last[c][3] = [-5.0] * (K - 1) + [-0.1]
        else:
            gk_last[c][3] = [-5.0] * K

    fwd_win, bwd_win = plan_decay_windows_reference(gk_last, P=P, tau_log2=DEFAULT_DECAY_TOL_LOG2)

    # Property 1: Interior partition weakness equivalence for ALL heads
    for h in range(HV):
        for p in range(1, P - 1):
            fwd_weak_p = fwd_win[h][p + 1] == 0
            bwd_weak_p = bwd_win[h][p - 1] == 0
            assert fwd_weak_p == bwd_weak_p, (
                f"Interior partition p={p} head={h}: fwd_win[{p+1}]={fwd_win[h][p+1]} vs "
                f"bwd_win[{p-1}]={bwd_win[h][p-1]}"
            )

    # Property 2: Asymmetric interior partition p=1 (head 1) has strictly different positive windows!
    assert bwd_win[1][0] == 2  # chunks 8,9 -> -16.0 <= -14.427
    assert fwd_win[1][2] == 8  # chunks 15..10 (-1.2) + 9 (-9.2) + 8 (-17.2) -> 8 chunks
    assert bwd_win[1][0] != fwd_win[1][2]

    # Property 3: Tail partition p=P-1 (head 2) is weak in bwd even though ALL fwd boundaries are strong!
    assert fwd_win[2] == [0, 4, 4, 4]
    assert bwd_win[2][P - 2] == 0
    assert bwd_win[2][0] == 4 and bwd_win[2][1] == 4 and bwd_win[2][P - 1] == 0

    # Property 4: Single slow channel on interior partition p=2 (head 3) marks both fwd[3] & bwd[1] weak
    assert fwd_win[3][3] == 0 and bwd_win[3][1] == 0
    assert fwd_win[3][1] > 0 and fwd_win[3][2] > 0
    assert bwd_win[3][0] > 0 and bwd_win[3][2] > 0


@pytest.mark.cpu
def test_compute_transition_matrices_reference_matches_independent_recurrence_cpu() -> None:
    """Cross-check speed.gdn2.cuda_intracard_cp.compute_transition_matrices_reference with GVA."""
    from speed.gdn2.cuda_intracard_cp import compute_transition_matrices_reference

    rng = random.Random(9090)
    H, HV, K, BT, NT, P = 2, 4, 8, 4, 12, 4
    T = NT * BT - 1  # non-multiple T to exercise tail-chunk bounds

    k_seq = [[[rng.uniform(-0.2, 0.2) for _ in range(K)] for _ in range(H)] for _ in range(T)]
    w_seq = [[[rng.uniform(-0.2, 0.2) for _ in range(K)] for _ in range(HV)] for _ in range(T)]
    gk_last = [[[rng.uniform(-1.0, -0.05) for _ in range(K)] for _ in range(HV)] for _ in range(NT)]

    m_fwd, m_bwd = compute_transition_matrices_reference(k_seq, w_seq, gk_last, P=P, chunk_size=BT)
    assert len(m_fwd) == HV and len(m_bwd) == HV

    for hv in range(HV):
        hk = hv // (HV // H)
        for p in range(P):
            assert _max_abs_diff(m_bwd[hv][p], _mat_t(m_fwd[hv][p])) < 1e-10

            # Independently verify by applying raw forward chunk recurrence to basis vectors e_j
            c_start = (p * NT) // P
            c_end = ((p + 1) * NT) // P
            s_basis = _eye(K)
            for c in range(c_start, c_end):
                t0 = c * BT
                t1 = min(T, t0 + BT)
                kc = [k_seq[t][hk] for t in range(t0, t1)]
                wc = [w_seq[t][hv] for t in range(t0, t1)]
                decay = [math.pow(2.0, g) for g in gk_last[c][hv]]
                ws = _mat_mul(wc, s_basis)
                kt_ws = _mat_mul(_mat_t(kc), ws)
                s_basis = [[decay[i] * s_basis[i][j] - kt_ws[i][j] for j in range(K)] for i in range(K)]
            assert _max_abs_diff(m_fwd[hv][p], s_basis) < 1e-10


# =============================================================================
# 4. Fail-Closed Env Validation, REQUIRE=1 Semantics & Single Registry Contract
# =============================================================================


@pytest.mark.cpu
def test_fail_closed_env_validation_and_require_contract_cpu() -> None:
    from speed.gdn2.cuda_intracard_cp import (
        DEFAULT_AUTOCP_MARGIN,
        DEFAULT_DECAY_TOL_LOG2,
        can_use_intracard_cp,
        evaluate_intracard_cp,
        get_intracard_cp_stats,
        parse_intracard_cp_env,
        resolve_num_partitions,
        validate_intracard_cp_env,
    )

    clean_env: dict[str, str | None] = {
        "GDN2_INTRACARD_CP": None,
        "GDN2_REQUIRE_INTRACARD_CP": None,
        "GDN2_INTRACARD_CP_PARTITIONS": None,
        "GDN2_INTRACARD_CP_DECAY_TOL_LOG2": None,
        "GDN2_INTRACARD_CP_CACHE": None,
        "GDN2_INTRACARD_CP_AUTOCP_MARGIN": None,
        "GDN2_INTRACARD_CP_FORCE": None,
        "GDN2_INTRACARD_CP_STAGE3_WARPS": None,
        "GDN2_INTRACARD_CP_STAGE3_STAGES": None,
        "GDN2_INTRACARD_CP_PTXAS_VERBOSE": None,
        "GDN2_INTRACARD_CP_BUILD_VERBOSE": None,
    }

    # 1. Default values across all 11 flags
    with _temp_env(clean_env):
        cfg = parse_intracard_cp_env()
        assert cfg.enabled is False
        assert cfg.required is False
        assert cfg.partitions_cfg == "auto"
        assert math.isclose(cfg.tau_log2, DEFAULT_DECAY_TOL_LOG2, rel_tol=1e-5)
        assert cfg.cache_enabled is True
        assert math.isclose(cfg.autocp_margin, DEFAULT_AUTOCP_MARGIN, rel_tol=1e-6)
        assert cfg.force_cp is False
        assert cfg.stage3_warps is None
        assert cfg.stage3_stages is None
        assert cfg.ptxas_verbose is False
        assert cfg.build_verbose is False

        en, req, p_cfg, tol = validate_intracard_cp_env()
        assert (en, req, p_cfg) == (False, False, "auto")
        assert math.isclose(tol, DEFAULT_DECAY_TOL_LOG2, rel_tol=1e-5)

    # 2. Fail-closed invalid values across ALL 11 env vars
    invalid_cases: list[dict[str, str | None]] = [
        {**clean_env, "GDN2_INTRACARD_CP": "yes"},
        {**clean_env, "GDN2_INTRACARD_CP": "2"},
        {**clean_env, "GDN2_INTRACARD_CP": ""},
        {**clean_env, "GDN2_REQUIRE_INTRACARD_CP": "true"},
        {**clean_env, "GDN2_INTRACARD_CP": "0", "GDN2_REQUIRE_INTRACARD_CP": "1"},
        {**clean_env, "GDN2_INTRACARD_CP": "1", "GDN2_INTRACARD_CP_PARTITIONS": "1"},
        {**clean_env, "GDN2_INTRACARD_CP": "1", "GDN2_INTRACARD_CP_PARTITIONS": "17"},
        {**clean_env, "GDN2_INTRACARD_CP": "1", "GDN2_INTRACARD_CP_PARTITIONS": "bogus"},
        {**clean_env, "GDN2_INTRACARD_CP": "1", "GDN2_INTRACARD_CP_DECAY_TOL_LOG2": "0.1"},
        {**clean_env, "GDN2_INTRACARD_CP": "1", "GDN2_INTRACARD_CP_DECAY_TOL_LOG2": "nan"},
        {**clean_env, "GDN2_INTRACARD_CP": "1", "GDN2_INTRACARD_CP_DECAY_TOL_LOG2": "inf"},
        {**clean_env, "GDN2_INTRACARD_CP": "1", "GDN2_INTRACARD_CP_CACHE": "yes"},
        {**clean_env, "GDN2_INTRACARD_CP": "1", "GDN2_INTRACARD_CP_AUTOCP_MARGIN": "-0.01"},
        {**clean_env, "GDN2_INTRACARD_CP": "1", "GDN2_INTRACARD_CP_AUTOCP_MARGIN": "nan"},
        {**clean_env, "GDN2_INTRACARD_CP": "1", "GDN2_INTRACARD_CP_AUTOCP_MARGIN": "inf"},
        {**clean_env, "GDN2_INTRACARD_CP": "1", "GDN2_INTRACARD_CP_FORCE": "2"},
        # STAGE3_WARPS invalid values (only 2|4|8 allowed)
        {**clean_env, "GDN2_INTRACARD_CP_STAGE3_WARPS": "0"},
        {**clean_env, "GDN2_INTRACARD_CP_STAGE3_WARPS": "3"},
        {**clean_env, "GDN2_INTRACARD_CP_STAGE3_WARPS": "16"},
        {**clean_env, "GDN2_INTRACARD_CP_STAGE3_WARPS": "-4"},
        {**clean_env, "GDN2_INTRACARD_CP_STAGE3_WARPS": ""},
        {**clean_env, "GDN2_INTRACARD_CP_STAGE3_WARPS": "abc"},
        # STAGE3_STAGES invalid values (only 1..4 allowed)
        {**clean_env, "GDN2_INTRACARD_CP_STAGE3_STAGES": "0"},
        {**clean_env, "GDN2_INTRACARD_CP_STAGE3_STAGES": "5"},
        {**clean_env, "GDN2_INTRACARD_CP_STAGE3_STAGES": "-1"},
        {**clean_env, "GDN2_INTRACARD_CP_STAGE3_STAGES": ""},
        {**clean_env, "GDN2_INTRACARD_CP_STAGE3_STAGES": "abc"},
        # PTXAS_VERBOSE & BUILD_VERBOSE invalid values (only 0|1 allowed)
        {**clean_env, "GDN2_INTRACARD_CP_PTXAS_VERBOSE": "2"},
        {**clean_env, "GDN2_INTRACARD_CP_PTXAS_VERBOSE": "yes"},
        {**clean_env, "GDN2_INTRACARD_CP_PTXAS_VERBOSE": ""},
        {**clean_env, "GDN2_INTRACARD_CP_BUILD_VERBOSE": "2"},
        {**clean_env, "GDN2_INTRACARD_CP_BUILD_VERBOSE": "yes"},
        {**clean_env, "GDN2_INTRACARD_CP_BUILD_VERBOSE": ""},
    ]
    for env_case in invalid_cases:
        with _temp_env(env_case):
            with pytest.raises(RuntimeError):
                validate_intracard_cp_env()

    # Valid explicit values for Stage 3 warps (2|4|8), stages (1..4), and verbose flags (0|1)
    for w_val in (2, 4, 8):
        with _temp_env({**clean_env, "GDN2_INTRACARD_CP_STAGE3_WARPS": str(w_val)}):
            assert parse_intracard_cp_env().stage3_warps == w_val
    for s_val in (1, 2, 3, 4):
        with _temp_env({**clean_env, "GDN2_INTRACARD_CP_STAGE3_STAGES": str(s_val)}):
            assert parse_intracard_cp_env().stage3_stages == s_val
    for flag_val, exp_bool in (("0", False), ("1", True)):
        with _temp_env({
            **clean_env,
            "GDN2_INTRACARD_CP_PTXAS_VERBOSE": flag_val,
            "GDN2_INTRACARD_CP_BUILD_VERBOSE": flag_val,
        }):
            cfg_v = parse_intracard_cp_env()
            assert cfg_v.ptxas_verbose is exp_bool
            assert cfg_v.build_verbose is exp_bool

    # Valid extreme values (-inf tau, margin=0.0, cache=0, force=1)
    with _temp_env({
        **clean_env,
        "GDN2_INTRACARD_CP": "1",
        "GDN2_INTRACARD_CP_DECAY_TOL_LOG2": "-inf",
        "GDN2_INTRACARD_CP_CACHE": "0",
        "GDN2_INTRACARD_CP_AUTOCP_MARGIN": "0.0",
        "GDN2_INTRACARD_CP_FORCE": "1",
    }):
        cfg = parse_intracard_cp_env()
        assert cfg.enabled and math.isinf(cfg.tau_log2) and cfg.tau_log2 < 0
        assert cfg.cache_enabled is False and cfg.autocp_margin == 0.0 and cfg.force_cp is True

    # 3. GDN2_REQUIRE_INTRACARD_CP=1 capability checks vs L40S BV=16 auto success
    base_kw = dict(
        is_cuda=True,
        dtype_is_bf16=True,
        gk_is_present=True,
        g_is_none=True,
        cu_seqlens_is_none=True,
        state_v_first=False,
        chunk_size=64,
        B=1,
        NT=256,
        H=20,
        HV=20,
        K=64,
        V=128,
        sm_count=142,
        tile_v=16,
        mode="bwd_only",
        arch="sm89",
    )
    with _temp_env({
        **clean_env,
        "GDN2_INTRACARD_CP": "1",
        "GDN2_REQUIRE_INTRACARD_CP": "1",
        "GDN2_INTRACARD_CP_PARTITIONS": "auto",
    }):
        # Must succeed with P >= 2 on L40S BV=16 bwd_only (both with cache=True and cache=False!)
        for cache_flag in (True, False):
            ok, reason, P, _tol = can_use_intracard_cp(**base_kw, use_cp_cache=cache_flag)
            assert ok is True and reason == "ok" and P >= 2

        # Must raise fail-closed on EVERY capability violation
        for overrides in (
            {"K": 128},
            {"K": 12},  # not % 8 == 0
            {"V": 12},  # not % 8 == 0
            {"cu_seqlens_is_none": False},  # varlen
            {"dtype_is_bf16": False},       # non-bf16
            {"is_cuda": False},             # non-cuda
            {"gk_is_present": False},       # missing gk
            {"g_is_none": False},           # scalar g unsupported
            {"state_v_first": True},
            {"chunk_size": 32},
            {"H": 6, "HV": 20},             # HV % H != 0
            {"NT": 8},                      # NT < 2 * MIN_CHUNKS
        ):
            with pytest.raises(RuntimeError, match="GDN2_REQUIRE_INTRACARD_CP=1"):
                can_use_intracard_cp(**{**base_kw, **overrides})

    # 4. Stats tracking & resolve_num_partitions AutoCP integration
    get_intracard_cp_stats(reset=True)
    with _temp_env({
        **clean_env,
        "GDN2_INTRACARD_CP": "1",
        "GDN2_REQUIRE_INTRACARD_CP": "0",
        "GDN2_INTRACARD_CP_PARTITIONS": "auto",
    }):
        # Under-saturated L40S HV=4 bwd_only enables CP; HBM-saturated L40S HV=20 skips cleanly!
        ok_hi, _, p_hi, _, dec_hi, _ = evaluate_intracard_cp(
            **{**base_kw, "H": 4, "HV": 4}, use_cp_cache=True
        )
        assert ok_hi is True and p_hi >= 2 and dec_hi is not None and dec_hi.calibrated is True
        ok_skip, reason_skip, p_skip, _, dec_skip, _ = evaluate_intracard_cp(
            **base_kw, use_cp_cache=True
        )
        assert ok_skip is False and p_skip == 1 and reason_skip == "no_speedup"
        assert dec_skip is not None and dec_skip.calibrated is True
        st = get_intracard_cp_stats()
        assert st["autocp_enabled_hits"] == 1
        assert st["autocp_skipped_hits"] == 1
        assert st["fallback_hits"] == 1

        # resolve_num_partitions matches calibrated roofline AutoCP across L40S / H100 / 5090
        assert resolve_num_partitions(256, 1, 20, 128, sm_count=142, partitions_cfg="auto") == 1  # L40S HBM-saturated
        assert resolve_num_partitions(256, 1, 8, 128, sm_count=142, partitions_cfg="auto") >= 2   # L40S under-saturated
        assert resolve_num_partitions(256, 1, 4, 128, sm_count=142, partitions_cfg="auto") >= 2   # L40S under-saturated
        assert resolve_num_partitions(256, 1, 20, 128, sm_count=132, partitions_cfg="auto", include_recompute_h=True) >= 2  # H100 sm90 train+recompute
        assert resolve_num_partitions(256, 1, 20, 128, sm_count=132, partitions_cfg="auto", mode="bwd_only", tile_v=16) >= 2  # H100 sm90 bwd tail-wave
        assert resolve_num_partitions(256, 1, 20, 128, sm_count=170, partitions_cfg="auto", mode="fwd_only") >= 2  # M4a+M4b unlocked 5090 16K HV=20 fwd_only
        assert resolve_num_partitions(256, 1, 20, 128, sm_count=170, partitions_cfg="auto", tile_v=128, tile_v_bwd=128, mode="train") >= 2  # M4b+M1b unlocked 5090 16K HV=20 train
        assert resolve_num_partitions(256, 1, 20, 128, sm_count=170, partitions_cfg="auto", include_recompute_h=True, mode="train") >= 2  # 5090 16K HV=20 train+recompute
        assert resolve_num_partitions(256, 1, 20, 128, sm_count=170, partitions_cfg="auto", mode="bwd_only", tile_v=16) == 1  # 5090 16K HV=20 bwd_only stays P=1
        assert resolve_num_partitions(512, 1, 20, 128, sm_count=170, partitions_cfg="auto", mode="fwd_only") >= 2  # measured 5090 32K fwd_only
        assert resolve_num_partitions(256, 1, 8, 128, sm_count=170, partitions_cfg="auto") >= 2  # measured 5090 under-saturated train
        assert resolve_num_partitions(256, 4, 20, 128, sm_count=142, partitions_cfg="auto") == 1
        assert resolve_num_partitions(16, 1, 20, 128, sm_count=142, partitions_cfg="auto") == 1
        assert resolve_num_partitions(256, 1, 20, 128, sm_count=142, partitions_cfg=8) == 8


@pytest.mark.contract
@pytest.mark.cpu
def test_intracard_cp_single_registry_check_cpu() -> None:
    """Single Registry Contract: EVERY GDN2_*INTRACARD_CP* env var in speed/gdn2/ and
    speed/overlays/ MUST be registered in speed/runtime/bootstrap.py (fixed & caller_overrides).
    """
    env_pattern = re.compile(r'["\'](GDN2_(?:REQUIRE_)?INTRACARD_CP[A-Z0-9_]*)["\']')

    referenced: dict[str, set[str]] = {}
    speed_root = REPO_ROOT / "speed"
    assert speed_root.is_dir(), f"Missing scan root: {speed_root}"
    for py_file in sorted(speed_root.rglob("*.py")):
        if "__pycache__" in py_file.parts:
            continue
        rel_path = py_file.relative_to(REPO_ROOT).as_posix()
        if rel_path == "speed/runtime/bootstrap.py":
            continue
        text = py_file.read_text(encoding="utf-8")
        for m in env_pattern.finditer(text):
            flag = m.group(1)
            referenced.setdefault(flag, set()).add(rel_path)

    # Sanity check: ensure we actually discovered all 11 core flags (catches broken regex)
    expected_core = {
        "GDN2_INTRACARD_CP",
        "GDN2_REQUIRE_INTRACARD_CP",
        "GDN2_INTRACARD_CP_PARTITIONS",
        "GDN2_INTRACARD_CP_DECAY_TOL_LOG2",
        "GDN2_INTRACARD_CP_CACHE",
        "GDN2_INTRACARD_CP_AUTOCP_MARGIN",
        "GDN2_INTRACARD_CP_FORCE",
        "GDN2_INTRACARD_CP_STAGE3_WARPS",
        "GDN2_INTRACARD_CP_STAGE3_STAGES",
        "GDN2_INTRACARD_CP_PTXAS_VERBOSE",
        "GDN2_INTRACARD_CP_BUILD_VERBOSE",
    }
    assert expected_core.issubset(referenced.keys()), (
        f"Missing expected flags in scan: {sorted(expected_core - set(referenced))}"
    )

    bootstrap_path = REPO_ROOT / "speed" / "runtime" / "bootstrap.py"
    bootstrap_text = bootstrap_path.read_text(encoding="utf-8")

    # Verify each referenced flag appears in BOTH fixed={...} and caller_overrides={...}
    fixed_idx = bootstrap_text.index("fixed: dict[str, str] = {")
    overrides_idx = bootstrap_text.index("caller_overrides = {", fixed_idx)
    fixed_block = bootstrap_text[fixed_idx:overrides_idx]
    overrides_block = bootstrap_text[overrides_idx : bootstrap_text.index("}", overrides_idx) + 1]

    missing_fixed = [f for f in sorted(referenced) if f'"{f}":' not in fixed_block]
    missing_overrides = [f for f in sorted(referenced) if f'"{f}"' not in overrides_block]

    assert not missing_fixed, (
        f"Unregistered INTRACARD_CP env vars in bootstrap.py fixed dict: {missing_fixed} "
        f"(sources: { {f: sorted(referenced[f]) for f in missing_fixed} })"
    )
    assert not missing_overrides, (
        f"Unregistered INTRACARD_CP env vars in bootstrap.py caller_overrides: {missing_overrides} "
        f"(sources: { {f: sorted(referenced[f]) for f in missing_overrides} })"
    )


@pytest.mark.cpu
def test_cp_cache_symmetry_guards_cpu() -> None:
    """Verify GDN2IntraCPCache rejects any parameter/shape/device/initial_state drift."""
    from speed.gdn2.cuda_intracard_cp import GDN2IntraCPCache

    class _FakeCudaTensor:
        def __init__(self, shape: tuple[int, ...], device: str = "cuda:0", contiguous: bool = True, ptr: int = 100):
            self.shape = shape
            self.device = device
            self.is_cuda = device.startswith("cuda")
            self._contiguous = contiguous
            self._ptr = ptr

        def is_contiguous(self) -> bool:
            return self._contiguous

        def numel(self) -> int:
            n = 1
            for s in self.shape:
                n *= s
            return n

        def data_ptr(self) -> int:
            return self._ptr

    B, T, NT, HV, K, V, P = 1, 256, 4, 20, 64, 128, 4
    h0_a = _FakeCudaTensor((B, HV, K, V), ptr=1001)
    h0_b = _FakeCudaTensor((B, HV, K, V), ptr=2002)

    cache = GDN2IntraCPCache(
        P=P,
        tau_log2=-14.42695,
        gk_is_last_only=True,
        h_init=_FakeCudaTensor((B, P, HV, K, V)),
        m_fwd=_FakeCudaTensor((B, P, HV, K, K)),
        fwd_win=_FakeCudaTensor((B * HV, P)),
        bwd_win=_FakeCudaTensor((B * HV, P)),
        weak_fwd=_FakeCudaTensor((B * HV,)),
        weak_bwd=_FakeCudaTensor((B * HV,)),
        B=B,
        T=T,
        NT=NT,
        HV=HV,
        K=K,
        V=V,
        has_initial_state=True,
        initial_state_ptr=h0_a.data_ptr(),
    )

    fwd_kw = dict(B=B, T=T, NT=NT, HV=HV, K=K, V=V, device="cuda:0", gk_is_last_only=True, tau_log2=-14.42695, initial_state=h0_a)
    bwd_kw = dict(B=B, T=T, NT=NT, HV=HV, K=K, device="cuda:0", gk_is_last_only=True, tau_log2=-14.42695)

    assert cache.is_valid_for_fwd_recompute(**fwd_kw) is True
    assert cache.is_valid_for_bwd(**bwd_kw) is True

    # Compact gk_last [B,NT,HV,K] and full gk [B,T,HV,K] share identical chunk-end decays,
    # so core-recompute materialization (gk_is_last_only=True -> False) must still hit CPCache.
    assert cache.is_valid_for_fwd_recompute(**{**fwd_kw, "gk_is_last_only": False}) is True
    assert cache.is_valid_for_bwd(**{**bwd_kw, "gk_is_last_only": False}) is True

    # Each true symmetry violation must reject cleanly
    assert cache.is_valid_for_fwd_recompute(**{**fwd_kw, "tau_log2": float("-inf")}) is False
    assert cache.is_valid_for_fwd_recompute(**{**fwd_kw, "device": "cuda:1"}) is False
    assert cache.is_valid_for_fwd_recompute(**{**fwd_kw, "initial_state": None}) is False
    assert cache.is_valid_for_fwd_recompute(**{**fwd_kw, "initial_state": h0_b}) is False
    assert cache.is_valid_for_fwd_recompute(**{**fwd_kw, "T": T - 1}) is False
    assert cache.is_valid_for_fwd_recompute(**{**fwd_kw, "V": 64}) is False

    assert cache.is_valid_for_bwd(**{**bwd_kw, "tau_log2": -5.0}) is False
    assert cache.is_valid_for_bwd(**{**bwd_kw, "device": "cuda:1"}) is False
    assert cache.is_valid_for_bwd(**{**bwd_kw, "K": 32}) is False

    # Slim bwd-only cache (keep_fwd_h_init_in_cache=False on save_h=True layers) saves 2/3 VRAM:
    # must reject fwd recompute while hitting bwd M_fwd^T reuse.
    cache_bwd_only = GDN2IntraCPCache(
        P=P, tau_log2=-14.42695, gk_is_last_only=True,
        h_init=None, m_fwd=cache.m_fwd,
        fwd_win=None, bwd_win=cache.bwd_win,
        weak_fwd=None, weak_bwd=cache.weak_bwd,
        B=B, T=T, NT=NT, HV=HV, K=K, V=V,
    )
    assert cache_bwd_only.is_valid_for_fwd_recompute(**fwd_kw) is False
    assert cache_bwd_only.is_valid_for_bwd(**bwd_kw) is True

    # Empty {0} m_fwd (compute_bwd_cache=False) must reject backward reuse
    cache_no_m = GDN2IntraCPCache(
        P=P, tau_log2=-14.42695, gk_is_last_only=True,
        h_init=cache.h_init, m_fwd=_FakeCudaTensor((0,)),
        fwd_win=cache.fwd_win, bwd_win=_FakeCudaTensor((0,)),
        weak_fwd=cache.weak_fwd, weak_bwd=_FakeCudaTensor((0,)),
    )
    assert cache_no_m.is_valid_for_bwd(**bwd_kw) is False


@pytest.mark.cpu
def test_autocp_margin_monotonicity_and_force_cp_env_cpu() -> None:
    """Verify GDN2_INTRACARD_CP_AUTOCP_MARGIN monotonicity and GDN2_INTRACARD_CP_FORCE override."""
    from speed.gdn2.cuda_intracard_cp import evaluate_intracard_cp

    clean_env: dict[str, str | None] = {
        "GDN2_INTRACARD_CP": "1",
        "GDN2_REQUIRE_INTRACARD_CP": "0",
        "GDN2_INTRACARD_CP_PARTITIONS": "auto",
        "GDN2_INTRACARD_CP_CACHE": "1",
        "GDN2_INTRACARD_CP_AUTOCP_MARGIN": None,
        "GDN2_INTRACARD_CP_FORCE": "0",
        "GDN2_INTRACARD_CP_STAGE3_WARPS": None,
        "GDN2_INTRACARD_CP_STAGE3_STAGES": None,
        "GDN2_INTRACARD_CP_PTXAS_VERBOSE": None,
        "GDN2_INTRACARD_CP_BUILD_VERBOSE": None,
    }
    eval_kw = dict(
        is_cuda=True,
        dtype_is_bf16=True,
        gk_is_present=True,
        g_is_none=True,
        cu_seqlens_is_none=True,
        state_v_first=False,
        chunk_size=64,
        B=1,
        NT=256,
        H=8,
        HV=8,
        K=64,
        V=128,
        sm_count=142,
        tile_v=32,
        mode="train",
        arch="sm89",
    )

    # Low margin (0.01) enables CP on under-saturated L40S HV=8; extreme margin (0.99) skips via below_margin.
    with _temp_env({**clean_env, "GDN2_INTRACARD_CP_AUTOCP_MARGIN": "0.01"}):
        ok_lo, reason_lo, p_lo, _, dec_lo, _ = evaluate_intracard_cp(**eval_kw)
        assert ok_lo is True and reason_lo == "ok" and p_lo >= 2
        assert dec_lo is not None and dec_lo.reason == "autocp_speedup" and dec_lo.calibrated is True

    with _temp_env({**clean_env, "GDN2_INTRACARD_CP_AUTOCP_MARGIN": "0.99"}):
        ok_hi, reason_hi, p_hi, _, dec_hi, _ = evaluate_intracard_cp(**eval_kw)
        assert ok_hi is False and p_hi == 1 and reason_hi == "below_margin"
        assert dec_hi is not None and dec_hi.reason == "below_margin"

    # Enabling GDN2_INTRACARD_CP_FORCE=1 overrides both below_margin (HV=8) and HBM-saturated no_speedup (HV=20).
    with _temp_env({**clean_env, "GDN2_INTRACARD_CP_AUTOCP_MARGIN": "0.99", "GDN2_INTRACARD_CP_FORCE": "1"}):
        ok_f, reason_f, p_f, _, dec_f, _ = evaluate_intracard_cp(**eval_kw)
        assert ok_f is True and reason_f == "ok" and p_f >= 2
        assert dec_f is not None and dec_f.reason == "forced_cp"

        ok_sat_f, reason_sat_f, p_sat_f, _, dec_sat_f, _ = evaluate_intracard_cp(
            **{**eval_kw, "H": 20, "HV": 20}
        )
        assert ok_sat_f is True and reason_sat_f == "ok" and p_sat_f >= 2
        assert dec_sat_f is not None and dec_sat_f.reason == "forced_cp"



