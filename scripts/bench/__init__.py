"""Modular hardware profiler and E2E benchmark package backing bench.py."""

from __future__ import annotations

from .e2e import (
    _SimpleGPUMuonAdamW,
    _auto_e2e_preset,
    _build_e2e_config,
    _parse_cupti_profiler,
    run_e2e_anatomy,
)
from .hardware import (
    GpuSpec,
    NVMLHardwareMonitor,
    SM120_PRO6000_REF,
    SM120_REF,
    _cleanup_cuda,
    _extract_kernel_stats,
    _lookup_gpu_spec,
    categorize_kernel_name,
    check_parity,
    classify_roofline,
    compute_mixed_precision_roofline,
    compute_occupancy,
    estimate_model_flops_per_step,
    inspect_triton_kernels,
    make_bench_runner,
    resolve_nvml_device_index,
    run_hardware_calibration,
    setup_repo_paths,
    merge_intervals,
)
from .report import diagnose_bottlenecks, format_report, run_dry_run_check
from .suites import (
    run_gdn2_suite,
    run_kda_rmsnorm_rope_suite,
    run_landmark_suite,
    run_loss_mtp_suite,
    run_optimizer_suite,
    run_te_fp8_suite,
)
