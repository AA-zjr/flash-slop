"""Two-tier driver: staged module run -> auto drill-down of slow stages.

Tier 1 runs each case's stages once (module-level NVTX ranges, light timing)
to find where the time goes. Tier 2 re-runs every stage above ``slow_share``
of the staged sum as an isolated microbenchmark — warmup + N iterations, L2
flush between iterations on CUDA, roofline classification, formatted table,
plus the exact ``ncu`` command to explain the worst offender. The reference
(``native``) implementation always runs; the optimized one is added when the
host has the kernels.
"""

from __future__ import annotations

import argparse
import sys

import torch

from .classify import classify_stage
from .corpus import BenchDependencyError, CASE_MODULES, load_case
from .harness import microbench
from .report import BenchResult, StageRow, write_baseline, diff_baseline
from .spec import GEOMETRIES, geometry_by_name, hardware_peaks


def _dtype(name: str) -> torch.dtype:
    return {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[name]


def _device(name: str | None) -> torch.device:
    if name:
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _peaks_for(device: torch.device):
    if device.type == "cuda":
        return hardware_peaks(torch.cuda.get_device_name(device), "cuda")
    return hardware_peaks("", "cpu")


def run_case(
    case: str,
    geometry_name: str,
    *,
    impl: str = "reference",
    dtype: torch.dtype = torch.float32,
    device: torch.device | None = None,
    warmup: int = 5,
    iters: int = 20,
    lite: bool = False,
) -> BenchResult:
    """Microbenchmark every stage of one case at one geometry/implementation."""
    device = device or _device(None)
    case_mod = load_case(case)
    plan = case_mod.build(geometry_by_name(geometry_name), device, dtype, impl=impl)
    peaks = _peaks_for(device)
    plan.run_all()  # staged forward under bench:<case>:module NVTX (nsys tier 1)

    stage_rows = []
    for stage in plan.stages:
        timing = microbench(
            stage.fn,
            device=device,
            warmup=1 if lite else warmup,
            iters=3 if lite else iters,
            nvtx_name=stage.nvtx,
            impl=impl,
        )
        info = classify_stage(stage.flops, stage.nbytes, timing.p50, peaks)
        stage_rows.append(StageRow(
            stage=stage.name, impl=impl, p50=timing.p50, p99=timing.p99,
            tflops=info.tflops, gbps=info.gbps, ai=info.ai,
            bound=info.bound, note=info.note,
        ))
    return BenchResult(
        case=case, geometry=geometry_name, device=str(device), impl=impl,
        peaks_source=peaks.source, stages=stage_rows,
    )


def drill(
    cases: list[str],
    geometry_name: str,
    *,
    dtype: torch.dtype = torch.float32,
    device: torch.device | None = None,
    slow_share: float = 0.2,
    warmup: int = 5,
    iters: int = 20,
    baseline: str | None = None,
) -> list:
    """Tier 1 (staged survey) -> tier 2 (isolated microbench of slow stages)."""
    device = device or _device(None)
    peaks = _peaks_for(device)

    # ---- tier 1: light staged survey across cases -------------------------
    tier1 = {}
    for case in cases:
        try:
            lite = run_case(case, geometry_name, impl="reference", dtype=dtype,
                            device=device, warmup=1, iters=3, lite=True)
        except BenchDependencyError as exc:
            print(f"⚠️ skipping {case}: {exc}")
            continue
        tier1[case] = lite
        print(lite.table(f"[tier 1] {case} @ {geometry_name} (staged survey)"))
        print()
    if not tier1:
        print("no runnable cases on this host", file=sys.stderr)
        return []

    # ---- tier 2: isolate stages above the time-share threshold ------------
    results = []
    for case, lite in tier1.items():
        total = sum(s.p50 for s in lite.stages) or 1.0
        slow = {s.stage for s in lite.stages if s.p50 / total >= slow_share}
        if not slow:
            slow = {max(lite.stages, key=lambda s: s.p50).stage}
        print(f"[tier 2] {case}: drilling stages {sorted(slow)} "
              f"(>= {slow_share:.0%} of staged sum)")

        case_mod = load_case(case)
        plan = case_mod.build(geometry_by_name(geometry_name), device, dtype, impl="reference")
        rows = []
        for stage in plan.stages:
            if stage.name not in slow:
                continue
            timing = microbench(stage.fn, device=device, warmup=warmup, iters=iters,
                                nvtx_name=stage.nvtx, impl="reference")
            info = classify_stage(stage.flops, stage.nbytes, timing.p50, peaks)
            rows.append(StageRow(
                stage=stage.name, impl="reference", p50=timing.p50, p99=timing.p99,
                tflops=info.tflops, gbps=info.gbps, ai=info.ai,
                bound=info.bound, note=info.note,
            ))
        result = BenchResult(
            case=case, geometry=geometry_name, device=str(device), impl="reference",
            peaks_source=peaks.source, stages=rows,
        )
        print(result.table(f"[tier 2] {case} isolated microbench"))
        worst = max(rows, key=lambda r: r.p50)
        print(f"  worst: {worst.stage} ({worst.bound}) -> {ncu_command(case, geometry_name, worst.stage)}")
        print()
        results.append(result)
    return results


# ---------------------------------------------------------------------------
# Profiler relay commands
# ---------------------------------------------------------------------------

def nsys_command(case: str, geometry_name: str, impl: str = "reference", iters: int = 3) -> str:
    """Global capture: module/stage NVTX ranges appear in the nsys timeline."""
    return (
        f"nsys profile -o bench_{case}_{geometry_name} --trace=cuda,nvtx,osrt "
        f"-e NSYS_NVTX=1 python -m train.bench.operators run {case} "
        f"--geometry {geometry_name} --impl {impl} --iters {iters}"
    )


def ncu_command(case: str, geometry_name: str, stage: str, impl: str = "optimized") -> str:
    """Kernel-level relay: profile only the named stage via its NVTX range."""
    return (
        f"ncu --set full --target-processes all --nvtx "
        f'--nvtx-include "bench:{case}:{stage}/" -o {case}_{stage} '
        f"python -m train.bench.operators run {case} --geometry {geometry_name} "
        f"--impl {impl} --iters 1 --warmup 0"
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="train.bench.operators")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("list", help="cases and geometries")
    p = sub.add_parser("run", help="stage-by-stage microbench of one case")
    p.add_argument("case", choices=sorted(CASE_MODULES))
    p.add_argument("--geometry", default="prefill_mid")
    p.add_argument("--impl", default="reference", choices=["reference", "optimized", "both"])
    p.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    p.add_argument("--device", default=None)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--json", default=None, help="write results as a JSON baseline")

    p = sub.add_parser("drill", help="tier-1 survey + auto tier-2 of slow stages")
    p.add_argument("cases", nargs="+", choices=sorted(CASE_MODULES))
    p.add_argument("--geometry", default="prefill_mid")
    p.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    p.add_argument("--device", default=None)
    p.add_argument("--slow-share", type=float, default=0.2)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--json", default=None)

    p = sub.add_parser("nsys-cmd", help="print the nsys capture command")
    p.add_argument("case", choices=sorted(CASE_MODULES))
    p.add_argument("--geometry", default="prefill_mid")
    p.add_argument("--impl", default="reference")

    p = sub.add_parser("ncu-cmd", help="print the ncu command for one stage")
    p.add_argument("case", choices=sorted(CASE_MODULES))
    p.add_argument("--geometry", default="prefill_mid")
    p.add_argument("--stage", required=True)
    p.add_argument("--impl", default="optimized")

    p = sub.add_parser("profile", help="full nsys+ncu capture with complete exports, then validate")
    p.add_argument("case", choices=sorted(CASE_MODULES))
    p.add_argument("--geometry", default="prefill_mid")
    p.add_argument("--impl", default="optimized")
    p.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    p.add_argument("--stages", default=None, help="comma-separated subset, default all")
    p.add_argument("--iters", type=int, default=5)
    p.add_argument("--out-root", default="runs")

    p = sub.add_parser("validate", help="re-run ours-vs-ncu validation from saved artifacts")
    p.add_argument("rundir")
    p.add_argument("case", choices=sorted(CASE_MODULES))
    p.add_argument("--baseline", default=None, help="default <rundir>/baseline.json")

    sub.add_parser("selftest", help="CPU self-test of parsers/classifier/validator (fixtures)")

    args = parser.parse_args(argv)

    if args.cmd == "list":
        print("cases:", ", ".join(sorted(CASE_MODULES)))
        print("geometries:")
        for name, geo in GEOMETRIES.items():
            print(f"  {name:14s} B={geo.batch} T={geo.seq_len} H={geo.heads} D={geo.head_dim}")
        return 0

    if args.cmd == "nsys-cmd":
        print(nsys_command(args.case, args.geometry, args.impl))
        return 0
    if args.cmd == "ncu-cmd":
        print(ncu_command(args.case, args.geometry, args.stage, args.impl))
        return 0

    if args.cmd == "selftest":
        from .selftest import run_selftest
        return 0 if run_selftest() else 1

    if args.cmd == "profile":
        from .profile import profile_case
        try:
            run_dir = profile_case(
                args.case, args.geometry, impl=args.impl,
                stages=[s.strip() for s in args.stages.split(",")] if args.stages else None,
                iters=args.iters, out_root=args.out_root, dtype=args.dtype,
            )
        except BenchDependencyError as exc:
            print(f"⚠️ {exc}", file=sys.stderr)
            return 1
        print(f"\ncomplete artifacts under: {run_dir}")
        return 0

    if args.cmd == "validate":
        from pathlib import Path as _P

        from .profile import validate_rundir
        baseline = args.baseline or str(_P(args.rundir) / "baseline.json")
        verdicts = validate_rundir(args.rundir, args.case, baseline)
        return 0 if verdicts else 1

    dtype = _dtype(args.dtype)
    device = _device(args.device)

    if args.cmd == "run":
        impls = ["reference", "optimized"] if args.impl == "both" else [args.impl]
        results = []
        for impl in impls:
            try:
                result = run_case(args.case, args.geometry, impl=impl, dtype=dtype,
                                  device=device, warmup=args.warmup, iters=args.iters)
            except BenchDependencyError as exc:
                print(f"⚠️ {exc}", file=sys.stderr)
                continue
            print(result.table(f"{args.case} @ {args.geometry} impl={impl} device={device}"))
            print()
            results.append(result)
        if args.json and results:
            write_baseline(args.json, results)
            print(f"baseline written: {args.json}")
        return 0 if results else 1

    if args.cmd == "drill":
        results = drill(args.cases, args.geometry, dtype=dtype, device=device,
                        slow_share=args.slow_share, warmup=args.warmup, iters=args.iters)
        if args.json and results:
            write_baseline(args.json, results)
            print(f"baseline written: {args.json}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
