#!/usr/bin/env python3
"""Fail-closed per-.so ``cuobjdump -res-usage`` resource gate for GDN-2 CUDA extensions.

Invokes ``cuobjdump -res-usage <single_so>`` **once per .so file** (never passing
multiple binaries to a single ``cuobjdump`` command), prints raw ``stdout``/``stderr``
on any non-zero exit or parse failure, emits ``CUOBJDUMP_SUMMARY_JSON`` before
asserting, and enforces ``LOCAL == 0``, ``STACK == 0``, target kernel presence,
and optional SMEM ceilings.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from speed.gdn2.cuda_kernels import run_cuobjdump_res_usage

DEFAULT_PHASE3_TARGET_KERNELS: tuple[str, ...] = (
    "gdn2_fwd_h_o_rmsnorm_kernel",
    "gdn2_rmsnorm_gate_bwd_pers_kernel",
    "gdn2_rmsnorm_gate_bwd_main_kernel",
    "gdn2_bwd_cp_fused_kernel",
)


def _parse_max_shared_spec(spec: str) -> tuple[str, int]:
    if "=" not in spec:
        raise ValueError(f"--max-shared expects KERNEL_SUBSTR=BYTES, got {spec!r}")
    substr, raw_limit = spec.split("=", 1)
    substr = substr.strip()
    if not substr:
        raise ValueError(f"--max-shared kernel substring must be non-empty, got {spec!r}")
    limit = int(raw_limit.strip())
    if limit < 0:
        raise ValueError(f"--max-shared byte limit must be >= 0, got {limit}")
    return substr, limit


def _summarize_target(entries: Sequence[dict[str, Any]], substr: str) -> dict[str, int]:
    matched = [e for e in entries if substr in e["symbol"]]
    if not matched:
        return {
            "count": 0,
            "max_REG": -1,
            "max_SHARED": -1,
            "max_LOCAL": -1,
            "max_STACK": -1,
        }
    return {
        "count": len(matched),
        "max_REG": max(int(e["REG"]) for e in matched),
        "max_SHARED": max(int(e["SHARED"]) for e in matched),
        "max_LOCAL": max(int(e["LOCAL"]) for e in matched),
        "max_STACK": max(int(e["STACK"]) for e in matched),
    }


def _build_default_extensions() -> list[str]:
    from speed.gdn2.cuda_intracard_cp import load_gdn2_intracard_cp_ext
    from speed.gdn2.cuda_kernels import load_gdn2_cuda_ext

    gdn2_ext = load_gdn2_cuda_ext()
    cp_ext = load_gdn2_intracard_cp_ext()
    paths: list[str] = []
    for mod in (gdn2_ext, cp_ext):
        so_path = getattr(mod, "__file__", None)
        if not so_path:
            raise RuntimeError(f"Loaded CUDA extension {mod!r} has no __file__ path")
        paths.append(os.fspath(so_path))
    return paths


def audit_cuobjdump_gate(
    so_paths: Sequence[str | os.PathLike[str]],
    *,
    require_kernels: Sequence[str] = (),
    max_shared_limits: Sequence[tuple[str, int]] = (),
    json_out: str | os.PathLike[str] | None = None,
) -> tuple[int, dict[str, Any], list[str]]:
    """Run per-.so ``cuobjdump -res-usage`` audit and print diagnostics before failing."""
    ordered_paths = list(dict.fromkeys(os.fspath(p) for p in so_paths if os.fspath(p)))
    print(f"[STEP B] Built extensions: {ordered_paths}", flush=True)
    if not ordered_paths:
        failures = ["No .so extension paths provided to audit_gdn2_cuobjdump"]
        summary: dict[str, Any] = {
            "libpaths": [],
            "per_file": [],
            "total_kernels": 0,
            "global_max_REG": -1,
            "global_max_SHARED": -1,
            "global_max_LOCAL": -1,
            "global_max_STACK": -1,
            "targets": {},
        }
        print(f"[STEP B] CUOBJDUMP_SUMMARY_JSON: {json.dumps(summary)}", flush=True)
        print(f"[STEP B] FAILURES: {json.dumps(failures)}", flush=True)
        return 1, summary, failures

    report = run_cuobjdump_res_usage(ordered_paths)

    for finfo in report["per_file"]:
        libpath = finfo["libpath"]
        rc = finfo["returncode"]
        cnt = finfo["count"]
        print(f"[STEP B] cuobjdump -res-usage {libpath}: rc={rc}, parsed_kernels={cnt}", flush=True)
        if rc != 0 or cnt == 0:
            raw_out = (finfo.get("stdout") or "").rstrip()
            raw_err = (finfo.get("stderr") or "").rstrip()
            print(f"[STEP B] RAW cuobjdump output for {libpath} (rc={rc}):", flush=True)
            print(f"[STEP B]   stdout: {raw_out or '<empty>'}", flush=True)
            print(f"[STEP B]   stderr: {raw_err or '<empty>'}", flush=True)

    target_order = list(dict.fromkeys([*require_kernels, *(k for k, _ in max_shared_limits)]))
    targets_summary = {
        sym: _summarize_target(report["entries"], sym)
        for sym in target_order
    }

    summary = {
        "libpaths": report["libpaths"],
        "per_file": [
            {
                "libpath": f["libpath"],
                "returncode": f["returncode"],
                "count": f["count"],
                "error": f["error"],
            }
            for f in report["per_file"]
        ],
        "total_kernels": report["total_kernels"],
        "global_max_REG": report["global_max_REG"],
        "global_max_SHARED": report["global_max_SHARED"],
        "global_max_LOCAL": report["global_max_LOCAL"],
        "global_max_STACK": report["global_max_STACK"],
        "targets": targets_summary,
    }

    print(
        f"[STEP B] Parsed {report['total_kernels']} CUDA kernel functions from cuobjdump "
        f"(across {len(ordered_paths)} .so file(s)):",
        flush=True,
    )
    print(f"[STEP B] CUOBJDUMP_SUMMARY_JSON: {json.dumps(summary)}", flush=True)

    if json_out is not None:
        out_path = Path(json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    failures: list[str] = list(report["errors"])
    if report["total_kernels"] <= 0:
        failures.append("No CUDA functions parsed from cuobjdump")
    else:
        if report["global_max_LOCAL"] != 0:
            failures.append(
                f"Global LOCAL spill detected: global_max_LOCAL={report['global_max_LOCAL']}"
            )
        if report["global_max_STACK"] != 0:
            failures.append(
                f"Global STACK frame detected: global_max_STACK={report['global_max_STACK']}"
            )

    for sym in require_kernels:
        t = targets_summary[sym]
        if t["count"] <= 0:
            failures.append(f"Missing target kernel {sym}")
            continue
        if t["max_LOCAL"] != 0:
            failures.append(f"Target kernel {sym} spilled to LOCAL ({t['max_LOCAL']} B)")
        if t["max_STACK"] != 0:
            failures.append(f"Target kernel {sym} used STACK ({t['max_STACK']} B)")

    for sym, max_bytes in max_shared_limits:
        t = targets_summary[sym]
        if t["count"] <= 0:
            if f"Missing target kernel {sym}" not in failures:
                failures.append(f"Missing target kernel {sym}")
            continue
        if t["max_SHARED"] > max_bytes:
            failures.append(
                f"Target kernel {sym} exceeded SMEM ceiling ({t['max_SHARED']} > {max_bytes} B)"
            )

    if failures:
        print(f"[STEP B] FAILURES: {json.dumps(failures)}", flush=True)
        return 1, summary, failures

    print("[STEP B] PASS: all cuobjdump resource gates green.", flush=True)
    return 0, summary, failures


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Per-.so fail-closed cuobjdump -res-usage gate for GDN-2 CUDA extensions."
    )
    parser.add_argument(
        "so_paths",
        nargs="*",
        help="Optional explicit .so/.cubin paths to inspect (invokes cuobjdump once per file).",
    )
    parser.add_argument(
        "--so",
        action="append",
        default=[],
        help="Additional .so/.cubin path to inspect (repeatable).",
    )
    parser.add_argument(
        "--build-extensions",
        action="store_true",
        help="Build/load gdn2_cuda and gdn2_intracard_cp extensions and inspect their .so binaries.",
    )
    parser.add_argument(
        "--default-phase3-targets",
        action="store_true",
        help="Require the 4 Phase 3 GDN-2 target kernels in addition to any --require-kernel flags.",
    )
    parser.add_argument(
        "--require-kernel",
        action="append",
        default=[],
        help="Kernel symbol substring that must exist with LOCAL==0 and STACK==0 (repeatable).",
    )
    parser.add_argument(
        "--max-shared",
        action="append",
        default=[],
        help="Per-kernel SMEM ceiling in the form KERNEL_SUBSTR=MAX_BYTES (repeatable).",
    )
    parser.add_argument(
        "--json-out",
        default=None,
        help="Optional path to write CUOBJDUMP_SUMMARY_JSON before asserting.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    paths: list[str] = []
    if args.build_extensions:
        paths.extend(_build_default_extensions())
    paths.extend(args.so)
    paths.extend(args.so_paths)

    require_kernels: list[str] = []
    if args.default_phase3_targets:
        require_kernels.extend(DEFAULT_PHASE3_TARGET_KERNELS)
    require_kernels.extend(args.require_kernel)
    require_kernels = list(dict.fromkeys(require_kernels))

    max_shared_limits = [_parse_max_shared_spec(spec) for spec in args.max_shared]
    rc, _summary, _failures = audit_cuobjdump_gate(
        paths,
        require_kernels=require_kernels,
        max_shared_limits=max_shared_limits,
        json_out=args.json_out,
    )
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
