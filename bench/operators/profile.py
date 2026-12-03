"""Full-log profiling orchestration: nsys + ncu captures with complete exports.

Everything the tools emit is kept — human-readable full pages, CSV pages, the
nsys sqlite database and every subprocess transcript. No summarizing step
discards raw output; parsing for the validator is additive on top of the
artifacts, never a replacement.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from .corpus import load_case
from .ncu_parse import StageNCU, parse_details
from .nsys_parse import parse_nvtx_csv, stage_ranges
from .spec import geometry_by_name


class ToolMissingError(RuntimeError):
    pass


def ensure_tools(required: tuple = ("nsys", "ncu")) -> None:
    missing = [t for t in required if shutil.which(t) is None]
    if missing:
        raise ToolMissingError(f"profiling requires {missing} on PATH")


def _run(cmd: list, *, log_path: Path, env: dict | None = None) -> None:
    """Run a capture command, tee its complete console output to ``log_path``."""
    merged = dict(os.environ)
    if env:
        merged.update(env)
    with open(log_path, "w") as log:
        log.write("$ " + " ".join(cmd) + "\n\n")
        log.flush()
        result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=merged)
    if result.returncode != 0:
        print(f"⚠️ command failed (exit {result.returncode}), full log: {log_path}",
              file=sys.stderr)


def profile_case(
    case: str,
    geometry: str,
    *,
    impl: str = "optimized",
    stages: list | None = None,
    iters: int = 5,
    out_root: str = "runs",
    dtype: str = "bf16",
) -> Path:
    """Capture the complete nsys + ncu evidence for one case/geometry.

    Layout under ``<out_root>/<case>_<geometry>_<ts>/``::

        nsys/bench.nsys-rep        raw capture
        nsys/stats_all.txt         full ``nsys stats --report all`` text log
        nsys/nvtx_gpu_proj_sum.csv parsed-by-validator NVTX table
        nsys/bench.sqlite          full sqlite export
        nsys/<step>.log            every subprocess transcript
        ncu/<stage>.ncu-rep        full-set capture per stage
        ncu/<stage>_details.txt    complete human-readable details page
        ncu/<stage>_details.csv    machine-readable details page
        ncu/<stage>_raw.csv        every collected metric, raw page
        baseline.json              our bench numbers for the validator
        validate_report.txt/.json  ours-vs-ncu verdicts
    """
    ensure_tools()
    run_dir = Path(out_root) / f"{case}_{geometry}_{datetime.now():%Y%m%d_%H%M%S}"
    nsys_dir = run_dir / "nsys"
    ncu_dir = run_dir / "ncu"
    nsys_dir.mkdir(parents=True, exist_ok=True)
    ncu_dir.mkdir(parents=True, exist_ok=True)

    case_mod = load_case(case)
    if stages is None:
        geo = geometry_by_name(geometry)
        import torch

        plan = case_mod.build(geo, torch.device("cuda"), {"bf16": torch.bfloat16,
                                                          "fp16": torch.float16,
                                                          "fp32": torch.float32}[dtype],
                              impl="reference")
        stages = [s.name for s in plan.stages]

    bench_cmd = [
        sys.executable, "-m", "train.bench.operators", "run", case,
        "--geometry", geometry, "--dtype", dtype, "--impl", impl,
        "--iters", str(iters),
    ]

    # ---- global nsys capture (tier 1 evidence) -----------------------------
    rep = nsys_dir / "bench"
    _run(
        ["nsys", "profile", "-o", str(rep), "--trace=cuda,nvtx,osrt",
         "-e", "NSYS_NVTX=1", *bench_cmd],
        log_path=nsys_dir / "profile.log",
    )
    _run(["nsys", "stats", "--report", "all", str(rep) + ".nsys-rep"],
         log_path=nsys_dir / "stats_all.txt")
    _run(["nsys", "stats", "--report", "nvtx_gpu_proj_sum", "--format", "csv",
          "--output", str(nsys_dir / "nvtx"), str(rep) + ".nsys-rep"],
         log_path=nsys_dir / "stats_nvtx.log")
    _run(["nsys", "export", "--type", "sqlite", "-o", str(nsys_dir / "bench.sqlite"),
          str(rep) + ".nsys-rep"],
         log_path=nsys_dir / "export_sqlite.log")

    # ---- per-stage ncu full-set captures (tier 2 evidence) ------------------
    effective_impl = impl
    for stage in stages:
        _run(
            ["ncu", "--set", "full", "--target-processes", "all", "--nvtx",
             "--nvtx-include", f"bench:{case}:{stage}/", "-o", str(ncu_dir / stage),
             *bench_cmd],
            log_path=ncu_dir / f"{stage}_capture.log",
            env={"BENCH_NCU_STAGE": stage},
        )
        rep_file = ncu_dir / f"{stage}.ncu-rep"
        if not rep_file.exists():
            print(f"⚠️ ncu produced no report for stage {stage} "
                  f"(see {ncu_dir / (stage + '_capture.log')})", file=sys.stderr)
            continue
        _run(["ncu", "--import", str(rep_file), "--page", "details"],
             log_path=ncu_dir / f"{stage}_details.txt")
        _run(["ncu", "--import", str(rep_file), "--page", "details", "--csv"],
             log_path=ncu_dir / f"{stage}_details.csv")
        _run(["ncu", "--import", str(rep_file), "--page", "raw", "--csv"],
             log_path=ncu_dir / f"{stage}_raw.csv")

    # ---- our numbers for the same geometry, then validate -------------------
    from .driver import run_case
    import torch

    result = run_case(case, geometry, impl="reference",
                      dtype={"bf16": torch.bfloat16, "fp16": torch.float16,
                             "fp32": torch.float32}[dtype])
    baseline_path = run_dir / "baseline.json"
    baseline_path.write_text(json.dumps(result.to_json_dict(), indent=2))
    validate_rundir(run_dir, case, baseline_path)
    return run_dir


def parse_rundir(run_dir: str | Path, case: str):
    """Load all artifacts of a profile run: per-stage ncu + nsys NVTX ranges."""
    run_dir = Path(run_dir)
    ncu_stages = {}
    for csv_path in sorted((run_dir / "ncu").glob("*_details.csv")):
        stage = csv_path.name[: -len("_details.csv")]
        records = parse_details(csv_path.read_text(),
                                (run_dir / "ncu" / f"{stage}_details.txt").read_text()
                                if (run_dir / "ncu" / f"{stage}_details.txt").exists() else None)
        if records:
            ncu_stages[stage] = StageNCU(stage=stage, kernels=records)
    nsys_ranges = {}
    for csv_path in sorted((run_dir / "nsys").glob("nvtx*.csv")):
        nsys_ranges.update(parse_nvtx_csv(csv_path.read_text()))
    return ncu_stages, stage_ranges(nsys_ranges, case)


def validate_rundir(run_dir: str | Path, case: str, baseline_path: str | Path) -> list:
    """Recompute ours-vs-ncu verdicts from the saved artifacts."""
    from .validate import compare, render, save_report

    run_dir = Path(run_dir)
    baseline = json.loads(Path(baseline_path).read_text())
    if "results" not in baseline:  # a single run_case() result dict
        baseline = {"results": [baseline]}
    ncu_stages, nsys_ranges = parse_rundir(run_dir, case)

    verdicts = compare(baseline, ncu_stages)
    report = render(verdicts)
    nsys_lines = [f"nsys NVTX ranges for {case}:"]
    for name, r in sorted(nsys_ranges.items()):
        nsys_lines.append(f"  {name:16s} n={r.instances} total={r.total_us:.1f}us avg={r.avg_us:.1f}us")
    full = report + "\n" + "\n".join(nsys_lines)
    (run_dir / "validate_report.txt").write_text(full)
    save_report(str(run_dir / "validate_report.json"), verdicts,
                note=f"case={case} rundir={run_dir}")
    print(full)
    return verdicts
