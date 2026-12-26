#!/usr/bin/env python3
"""Zero-dependency repository hygiene & CUDA static safety gate for CI and local use.

Checks (collect-all; prints every failure before exiting non-zero):
  1. Root Apache-2.0 ``LICENSE`` presence & integrity.
  2. No forbidden binary artifacts, weights, profiler dumps, or >5 MiB tracked files.
  3. High-confidence secret / credential / cloud SSH endpoint leak scan across tracked text files.
  4. All-CUDA static safety audit across EVERY ``speed/src/**/*.{cu,cuh,cpp,h}``:
       - zero ``cudaDeviceSynchronize()`` calls
       - 16B+ alignment on every ``__shared__`` declaration (``alignas(16*k)``,
         ``__align__(16*k)``, or ``extern __shared__ (uint4|float4|int4)``)
       - ``cudaFuncSetAttribute(..., cudaFuncAttributeMaxDynamicSharedMemorySize, ...)``
         in every ``.cu`` file declaring ``extern __shared__``
       - ``__launch_bounds__`` on ``__global__`` kernels in ``gdn2_cuda``,
         ``mla_landmark_sm120``, ``fp8_sm120_gemm``, and fused ``gdn2_intracard_cp`` kernels
  5. Full Python syntax compilation (``py_compile``) across ALL tracked ``.py`` files.
  6. ``git diff --check`` whitespace / conflict-marker check (against ``--base-ref`` in PRs).
  7. Optional GitHub Actions step summary flagging GPU-hot paths needing RTX 5090 verification.
"""

from __future__ import annotations

import argparse
import ast
import operator
import os
import py_compile
import re
import subprocess
import sys
from pathlib import Path
from typing import Iterable

MAX_TRACKED_FILE_BYTES: int = 5 * (1 << 20)  # 5 MiB

FORBIDDEN_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".pt",
        ".pth",
        ".ckpt",
        ".safetensors",
        ".so",
        ".dylib",
        ".dll",
        ".whl",
        ".ncu-rep",
        ".nsys-rep",
        ".qdrep",
        ".sqlite",
        ".pem",
        ".key",
    }
)

# High-confidence credential & private cloud endpoint patterns (constructed via
# concatenation so this file never self-triggers its own secret scanner).
SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "private_key_block",
        re.compile(r"-----BEGIN " + r"(?:RSA |EC |DSA |OPENSSH |ENCRYPTED )?PRIVATE KEY-----"),
    ),
    ("huggingface_token", re.compile(r"\bhf_" + r"[A-Za-z0-9]{20,}\b")),
    ("github_pat", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_" + r"[A-Za-z0-9]{30,}\b")),
    ("aws_access_key", re.compile(r"\bAKIA" + r"[0-9A-Z]{16}\b")),
    ("openai_api_key", re.compile(r"\bsk-" + r"(?:proj-)?[A-Za-z0-9_-]{24,}\b")),
    ("openbayes_ssh_host", re.compile(r"ssh\.open" + r"bayes\.com")),
)

TEXT_SCAN_SKIP_SUFFIXES: frozenset[str] = frozenset(
    {".png", ".jpg", ".jpeg", ".gif", ".webp", ".pdf", ".ico", ".zip", ".gz", ".tar", ".bin"}
)

GPU_VERIFY_PREFIXES: tuple[str, ...] = (
    "speed/src/",
    "speed/fp8/",
    "speed/gdn2/",
    "speed/mla/",
    "speed/optim/",
    "speed/loss/",
    "speed/rmsnorm/",
    "speed/overlays/",
    "speed/runtime/act_offload.py",
)

_STRICT_LAUNCH_BOUNDS_DIRS: frozenset[str] = frozenset(
    {"gdn2_cuda", "mla_landmark_sm120", "fp8_sm120_gemm"}
)


_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.FloorDiv: operator.floordiv,
    ast.Div: operator.floordiv,
}


def _eval_int_expr(expr: str) -> int:
    def _eval(node: ast.AST) -> int:
        if isinstance(node, ast.Constant) and isinstance(node.value, int):
            return int(node.value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            v = _eval(node.operand)
            return v if isinstance(node.op, ast.UAdd) else -v
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
            return int(_BIN_OPS[type(node.op)](_eval(node.left), _eval(node.right)))
        raise ValueError(f"Unsupported constant expression: {expr!r}")

    return _eval(ast.parse(expr, mode="eval").body)


def _strip_cpp_comments(src: str) -> str:
    def _repl(match: re.Match[str]) -> str:
        return "\n" * match.group(0).count("\n")

    return re.sub(r"//[^\n]*|/\*.*?\*/", _repl, src, flags=re.S)


def _has_16b_alignment(line: str, *, is_extern: bool) -> bool:
    for m in re.finditer(r"\b(?:alignas|__align__)\s*\(\s*(\d+)\s*\)", line):
        val = int(m.group(1))
        if val >= 16 and (val % 16) == 0:
            return True
    if is_extern and re.search(r"\bextern\s+__shared__\s+(?:uint4|float4|int4)\b", line):
        return True
    return False


def check_license(repo_root: Path) -> list[str]:
    lic = repo_root / "LICENSE"
    if not lic.is_file():
        return ["Missing root LICENSE file (expected Apache License 2.0)"]
    text = lic.read_text(encoding="utf-8", errors="replace")
    if "Apache License" not in text or "Version 2.0" not in text:
        return ["Root LICENSE does not appear to be Apache License Version 2.0"]
    return []


def check_tracked_binaries(repo_root: Path, tracked_files: Iterable[str]) -> list[str]:
    errors: list[str] = []
    for rel in tracked_files:
        p = repo_root / rel
        if not p.is_file():
            continue
        suf = p.suffix.lower()
        if suf in FORBIDDEN_EXTENSIONS:
            errors.append(f"Forbidden binary/key artifact tracked in git: {rel}")
        sz = p.stat().st_size
        if sz > MAX_TRACKED_FILE_BYTES:
            errors.append(
                f"Oversized tracked file ({sz / (1 << 20):.2f} MiB > {MAX_TRACKED_FILE_BYTES / (1 << 20):.0f} MiB): {rel}"
            )
    return errors


def scan_text_for_secrets(text: str, *, label: str) -> list[str]:
    errors: list[str] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        for name, pat in SECRET_PATTERNS:
            if pat.search(line):
                errors.append(f"{label}:{lineno}: potential secret/endpoint leak ({name})")
    return errors


def check_secrets(repo_root: Path, tracked_files: Iterable[str]) -> list[str]:
    errors: list[str] = []
    for rel in tracked_files:
        p = repo_root / rel
        if not p.is_file() or p.suffix.lower() in TEXT_SCAN_SKIP_SUFFIXES:
            continue
        try:
            raw = p.read_bytes()
        except OSError:
            continue
        if b"\x00" in raw[:4096]:
            continue
        text = raw.decode("utf-8", errors="ignore")
        errors.extend(scan_text_for_secrets(text, label=rel))
    return errors


def audit_cuda_source_text(
    src: str,
    *,
    rel: str,
    subdir_name: str,
    suffix: str,
) -> list[str]:
    """Static safety checks on a single CUDA/C++ extension source file."""
    errors: list[str] = []
    stripped = _strip_cpp_comments(src)
    lines = stripped.splitlines()

    for lineno, line in enumerate(lines, start=1):
        if re.search(r"\bcudaDeviceSynchronize\b", line):
            errors.append(f"{rel}:{lineno}: forbidden cudaDeviceSynchronize() call")

    if suffix not in {".cu", ".cuh"}:
        return errors

    for lineno, line in enumerate(lines, start=1):
        if re.search(r"\b__shared__\b", line):
            is_extern = bool(re.search(r"\bextern\s+__shared__\b", line))
            if not _has_16b_alignment(line, is_extern=is_extern):
                errors.append(
                    f"{rel}:{lineno}: __shared__ declaration missing 16B+ alignment: {line.strip()}"
                )

    if suffix != ".cu":
        return errors

    if re.search(r"\bextern\s+__shared__\b", stripped):
        # Dynamic SMEM <= 48,128 B works without cudaFuncSetAttribute; anything larger or
        # dynamically sized MUST opt in via cudaFuncAttributeMaxDynamicSharedMemorySize.
        smem_fits_default = False
        m_smem = re.search(
            r"\bconstexpr\s+(?:int|unsigned|size_t)\s+kSmemBytes\s*=\s*([0-9\s\+\-\*\/\(\)]+)\s*;",
            stripped,
        )
        if m_smem:
            try:
                val = _eval_int_expr(m_smem.group(1))
                smem_fits_default = 0 < val <= 48_128
            except (SyntaxError, ValueError, ZeroDivisionError):
                smem_fits_default = False
        if not smem_fits_default and (
            "cudaFuncSetAttribute" not in stripped
            or "cudaFuncAttributeMaxDynamicSharedMemorySize" not in stripped
        ):
            errors.append(
                f"{rel}: uses `extern __shared__` (>48 KiB or dynamic size) without "
                "`cudaFuncSetAttribute(..., cudaFuncAttributeMaxDynamicSharedMemorySize, ...)`"
            )

    strict_dir = subdir_name in _STRICT_LAUNCH_BOUNDS_DIRS
    fused_launches = set(
        re.findall(r"(\w+)\s*(?:<[^>]+>)?\s*<<<\s*[^,]+,\s*block_fused", stripped)
    )
    for gm in re.finditer(r"__global__\s+([^{;]+)\{", stripped, flags=re.S):
        sig = " ".join(gm.group(1).split())
        kname_m = re.search(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(", sig)
        kname = kname_m.group(1) if kname_m else "<unknown>"
        need_lb = strict_dir or (kname in fused_launches) or kname.endswith("_v2_kernel")
        if need_lb and "__launch_bounds__" not in sig:
            errors.append(f"{rel}: __global__ kernel `{kname}` missing __launch_bounds__(...)")

    return errors


def check_all_cuda_sources(repo_root: Path) -> tuple[int, list[str]]:
    src_root = repo_root / "speed" / "src"
    if not src_root.is_dir():
        return 0, [f"Missing CUDA source root: {src_root}"]
    errors: list[str] = []
    scanned = 0
    for path in sorted(src_root.rglob("*")):
        if not path.is_file() or path.suffix not in {".cu", ".cuh", ".cpp", ".h"}:
            continue
        scanned += 1
        rel = path.relative_to(repo_root).as_posix()
        errors.extend(
            audit_cuda_source_text(
                path.read_text(encoding="utf-8"),
                rel=rel,
                subdir_name=path.parent.name,
                suffix=path.suffix,
            )
        )
    return scanned, errors


def check_all_tracked_py_compile(repo_root: Path, tracked_files: Iterable[str]) -> tuple[int, list[str]]:
    errors: list[str] = []
    count = 0
    for rel in tracked_files:
        if not rel.endswith(".py"):
            continue
        p = repo_root / rel
        if not p.is_file():
            continue
        count += 1
        try:
            py_compile.compile(str(p), doraise=True)
        except py_compile.PyCompileError as exc:
            errors.append(f"{rel}: {exc.msg}")
    return count, errors


def _git_ls_files(repo_root: Path) -> list[str]:
    proc = subprocess.run(
        ["git", "-C", str(repo_root), "ls-files"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"git ls-files failed: {proc.stderr.strip()}")
    return [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]


def _git_diff_check(repo_root: Path, base_ref: str | None) -> list[str]:
    cmd = ["git", "-C", str(repo_root), "diff", "--check"]
    if base_ref:
        cmd.append(f"{base_ref}...HEAD")
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        out = (proc.stdout + proc.stderr).strip()
        return [f"git diff --check failed:\n{out}"]
    return []


def _write_github_step_summary(repo_root: Path, base_ref: str | None) -> None:
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY", "").strip()
    if not summary_path or not base_ref:
        return
    proc = subprocess.run(
        ["git", "-C", str(repo_root), "diff", "--name-only", f"{base_ref}...HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return
    changed = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    gpu_hot = [f for f in changed if any(f.startswith(p) for p in GPU_VERIFY_PREFIXES)]
    cuda_hot = [f for f in changed if f.startswith("speed/src/") and f.endswith((".cu", ".cuh", ".cpp", ".h"))]

    lines = ["### CI Static & Hygiene Summary", ""]
    if gpu_hot:
        lines.append("> **GPU-hot paths modified** — maintainer/contributor GPU verification required before merge:")
        lines.append("")
        for f in gpu_hot[:20]:
            lines.append(f"- `{f}`")
        if len(gpu_hot) > 20:
            lines.append(f"- ... (+{len(gpu_hot) - 20} more)")
        lines.append("")
        if cuda_hot:
            lines.append(
                "- **CUDA Gate**: attach `cuobjdump -res-usage` (`STACK=0`, `LOCAL=0`, `0 spills`) "
                "and `compute-sanitizer` (`memcheck` / `initcheck` / `racecheck` = 0 errors)."
            )
        lines.append(
            "- **Parity & Perf Gate**: attach GPU fwd/bwd parity (`fallback_hits=0`) and same-GPU "
            "interleaved A/B (`real tok/s`, `@2500 MHz` normalized, VRAM headroom, allocator retries)."
        )
    else:
        lines.append("No GPU-hot paths modified — CPU CI + Static Hygiene is sufficient for merge.")
    lines.append("")
    Path(summary_path).open("a", encoding="utf-8").write("\n".join(lines))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Repository hygiene & CUDA static safety gate.")
    ap.add_argument("--repo-root", default=None, help="Repository root (default: auto-detect).")
    ap.add_argument(
        "--base-ref",
        default=None,
        help="Optional git base ref (e.g. origin/main) for PR diff checks and summary.",
    )
    ap.add_argument(
        "--github-step-summary",
        action="store_true",
        help="Append GPU verification checklist to $GITHUB_STEP_SUMMARY when running in GitHub Actions.",
    )
    args = ap.parse_args(argv)

    repo_root = (
        Path(args.repo_root).resolve()
        if args.repo_root
        else Path(__file__).resolve().parent.parent
    )
    tracked = _git_ls_files(repo_root)
    failures: list[str] = []

    lic_errs = check_license(repo_root)
    print(f"[1/6 {'FAIL' if lic_errs else 'PASS'}] Apache-2.0 LICENSE check")
    failures.extend(f"[1/6] {e}" for e in lic_errs)

    bin_errs = check_tracked_binaries(repo_root, tracked)
    print(f"[2/6 {'FAIL' if bin_errs else 'PASS'}] Binary & size guard ({len(tracked)} tracked files)")
    failures.extend(f"[2/6] {e}" for e in bin_errs)

    sec_errs = check_secrets(repo_root, tracked)
    print(f"[3/6 {'FAIL' if sec_errs else 'PASS'}] Secret & endpoint leak scan")
    failures.extend(f"[3/6] {e}" for e in sec_errs)

    cuda_n, cuda_errs = check_all_cuda_sources(repo_root)
    print(f"[4/6 {'FAIL' if cuda_errs else 'PASS'}] All-CUDA static safety ({cuda_n} files under speed/src/)")
    failures.extend(f"[4/6] {e}" for e in cuda_errs)

    py_n, py_errs = check_all_tracked_py_compile(repo_root, tracked)
    print(f"[5/6 {'FAIL' if py_errs else 'PASS'}] Full tracked Python py_compile ({py_n} files)")
    failures.extend(f"[5/6] {e}" for e in py_errs)

    diff_errs = _git_diff_check(repo_root, args.base_ref)
    print(f"[6/6 {'FAIL' if diff_errs else 'PASS'}] git diff --check")
    failures.extend(f"[6/6] {e}" for e in diff_errs)

    if args.github_step_summary:
        _write_github_step_summary(repo_root, args.base_ref)

    if failures:
        print("\n=== CI HYGIENE FAILURES ===", file=sys.stderr)
        for item in failures:
            print(item, file=sys.stderr)
        return 1

    print("\n[ci-hygiene] ALL CHECKS GREEN.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
