"""Fail-closed ``cuobjdump -res-usage`` parser and resource inspection helpers.

Pure stdlib module shared by GDN-2 CUDA kernel wrappers, resource gate CLIs
(``scripts/audit_gdn2_cuobjdump.py``), and CPU unit tests.
"""

from __future__ import annotations

import os
import re
import subprocess
from typing import Any, Sequence


def parse_cuobjdump_res_usage(
    raw_text: str,
    *,
    lib_path: str | None = None,
) -> list[dict[str, Any]]:
    """Parse CUDA ``cuobjdump -res-usage`` text across one or more fatbin sections.

    Handles standard CUDA 11/12/13 ``Resource usage:`` blocks (including multiple
    ``Fatbin elf code:`` sections linked into a single ``.so``) without bleeding
    metrics across sections.
    """
    entries: list[dict[str, Any]] = []
    cur_sym: str | None = None
    cur_buf: list[str] = []

    def _flush() -> None:
        nonlocal cur_sym, cur_buf
        if cur_sym is None:
            return
        sec = "\n".join(cur_buf)
        m_reg = re.search(r"\bREG:\s*(\d+)", sec)
        m_smem = re.search(r"\bSHARED:\s*(\d+)", sec)
        m_loc = re.search(r"\bLOCAL:\s*(\d+)", sec)
        m_stk = re.search(r"\bSTACK:\s*(\d+)", sec)
        if m_reg and m_loc:
            entry: dict[str, Any] = {
                "symbol": cur_sym,
                "REG": int(m_reg.group(1)),
                "SHARED": int(m_smem.group(1)) if m_smem else 0,
                "LOCAL": int(m_loc.group(1)),
                "STACK": int(m_stk.group(1)) if m_stk else 0,
            }
            if lib_path is not None:
                entry["libpath"] = lib_path
            entries.append(entry)
        cur_sym = None
        cur_buf = []

    for line in raw_text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if (
            stripped.startswith("Fatbin ")
            or stripped.startswith("Resource usage:")
            or stripped.startswith("Common:")
        ):
            _flush()
            continue
        m_fn = re.match(r"Function\s+([^\s:]+)\s*:(.*)$", stripped)
        if m_fn:
            _flush()
            cur_sym = m_fn.group(1)
            tail = m_fn.group(2).strip()
            if tail:
                cur_buf.append(tail)
            continue
        if cur_sym is not None:
            cur_buf.append(stripped)

    _flush()
    return entries


def _format_raw_cuobjdump_excerpt(stdout: str, stderr: str, *, max_chars: int = 2000) -> str:
    combined = ""
    if stdout.strip():
        combined += f"[stdout]\n{stdout.strip()}\n"
    if stderr.strip():
        combined += f"[stderr]\n{stderr.strip()}\n"
    if not combined:
        return "<empty output>"
    if len(combined) > max_chars:
        return combined[:max_chars] + f"\n... <truncated {len(combined) - max_chars} chars>"
    return combined.rstrip()


def run_cuobjdump_res_usage(
    lib_paths: Sequence[str | os.PathLike[str]],
) -> dict[str, Any]:
    """Run ``cuobjdump -res-usage`` once per ``.so``/``.cubin`` path and aggregate results.

    ``cuobjdump`` accepts only a single input binary per invocation; calling it with
    multiple ``.so`` files in one command fails and yields 0 parsed functions. This
    helper always invokes ``["cuobjdump", "-res-usage", single_path]`` per file and
    retains per-file ``returncode`` and raw stdout/stderr for fail-closed diagnostics.
    """
    if isinstance(lib_paths, (str, os.PathLike)):
        resolved_paths = [os.fspath(lib_paths)]
    else:
        resolved_paths = [os.fspath(p) for p in lib_paths]

    if not resolved_paths:
        raise ValueError("run_cuobjdump_res_usage requires at least one .so/.cubin path")

    all_entries: list[dict[str, Any]] = []
    per_file: list[dict[str, Any]] = []
    errors: list[str] = []

    for path_str in resolved_paths:
        if not path_str or not os.path.isfile(path_str):
            msg = f"Binary not found for cuobjdump: {path_str!r}"
            errors.append(msg)
            per_file.append(
                {
                    "libpath": path_str,
                    "returncode": -1,
                    "count": 0,
                    "stdout": "",
                    "stderr": msg,
                    "error": msg,
                }
            )
            continue

        try:
            proc = subprocess.run(
                ["cuobjdump", "-res-usage", path_str],
                capture_output=True,
                text=True,
                check=False,
            )
            rc = int(proc.returncode)
            stdout = proc.stdout or ""
            stderr = proc.stderr or ""
        except FileNotFoundError as exc:
            rc = 127
            stdout = ""
            stderr = str(exc)

        parsed = parse_cuobjdump_res_usage(stdout + "\n" + stderr, lib_path=path_str)
        file_err: str | None = None
        if rc != 0:
            file_err = f"cuobjdump -res-usage {path_str} exited with rc={rc}"
            errors.append(file_err)
        elif not parsed:
            file_err = f"Parsed 0 CUDA kernel functions from cuobjdump -res-usage {path_str}"
            errors.append(file_err)

        all_entries.extend(parsed)
        per_file.append(
            {
                "libpath": path_str,
                "returncode": rc,
                "count": len(parsed),
                "stdout": stdout,
                "stderr": stderr,
                "error": file_err,
            }
        )

    total = len(all_entries)
    return {
        "libpaths": resolved_paths,
        "total_kernels": total,
        "global_max_REG": max((e["REG"] for e in all_entries), default=-1),
        "global_max_SHARED": max((e["SHARED"] for e in all_entries), default=-1),
        "global_max_LOCAL": max((e["LOCAL"] for e in all_entries), default=-1),
        "global_max_STACK": max((e["STACK"] for e in all_entries), default=-1),
        "entries": all_entries,
        "per_file": per_file,
        "errors": errors,
    }


def inspect_cuda_kernel_resources(
    lib_path: str | os.PathLike[str] | None,
    symbol_substr: str,
    *,
    label: str = "CUDA extension",
) -> dict[str, Any]:
    """Fail-closed ``cuobjdump -res-usage`` inspection of compiled kernel(s) in ``lib_path``."""
    resolved = os.fspath(lib_path) if lib_path else ""
    if not resolved or not os.path.isfile(resolved):
        raise RuntimeError(f"Fail-closed: compiled {label} .so not found ({lib_path!r})")

    report = run_cuobjdump_res_usage([resolved])
    file_info = report["per_file"][0]
    raw_excerpt = _format_raw_cuobjdump_excerpt(file_info["stdout"], file_info["stderr"])

    if file_info["returncode"] != 0:
        raise RuntimeError(
            f"Fail-closed: cuobjdump -res-usage {resolved} failed (rc={file_info['returncode']}):\n"
            f"{raw_excerpt}"
        )

    all_entries = report["entries"]
    if not all_entries:
        raise RuntimeError(
            f"Fail-closed: parsed 0 CUDA kernel functions from cuobjdump -res-usage {resolved}:\n"
            f"{raw_excerpt}"
        )

    entries = [
        {
            "symbol": e["symbol"],
            "REG": e["REG"],
            "SHARED": e["SHARED"],
            "LOCAL": e["LOCAL"],
            "STACK": e["STACK"],
        }
        for e in all_entries
        if symbol_substr in e["symbol"]
    ]
    if not entries:
        raise RuntimeError(
            f"Fail-closed: symbol matching {symbol_substr!r} not found in cuobjdump -res-usage {resolved} "
            f"(parsed {len(all_entries)} kernels):\n{raw_excerpt}"
        )

    return {
        "libpath": resolved,
        "symbol_substr": symbol_substr,
        "count": len(entries),
        "max_REG": max(e["REG"] for e in entries),
        "max_SHARED": max(e["SHARED"] for e in entries),
        "max_LOCAL": max(e["LOCAL"] for e in entries),
        "max_STACK": max(e["STACK"] for e in entries),
        "entries": entries,
    }


__all__ = [
    "inspect_cuda_kernel_resources",
    "parse_cuobjdump_res_usage",
    "run_cuobjdump_res_usage",
]
