#!/usr/bin/env python3
"""Static AST + structural guard against hardcoding and GPU kernel anti-patterns.

Detects high-cost failure modes observed in real Wave 17-24 GPU profiles:
  - E_HARDCODE_FINAL_STATE: hardcoded `output_final_state=True` inside logical-chunk
    entry points (`forward_logical_chunk`, `forward_pre_o_logical_chunk`).
  - E_SPLIT_CLONE_PINGPONG: `.clone(memory_format=torch.contiguous_format).transpose(...)`
    inside a loop/comprehension (micro-copy storm).
  - E_TL_SIMT_MATMUL: scalar SIMT matmul (`for m in T.serial(...)` wrapping 2D
    `T.Parallel(...)` multiply-accumulate) inside a TileLang kernel/macro.
  - E_TL_WARP_STARVE: `for ... in T.serial(N)` (`N >= 16`) wrapping `if tid < ...`
    or `if tid == 0` inside `T.Parallel(...)` in a TileLang kernel/macro.
  - E_TL_BARRIER_STORM: excessive static `T.sync_threads()` (> 24) in a single
    TileLang kernel/macro body (excluding duplicated fallback else-branch).
  - E_TRITON_GLOBAL_SCRATCH_BARRIER: `@triton.jit` kernel with `>= 4`
    `tl.debug_barrier()` calls AND `num_stages=1` (register-wall + global scratchpad).
  - E_HARDCODE_MAGIC_SHAPE: hardcoded exact shape tuple equality (`x.shape == (1, ...)`)
    in production `speed/` code.

Inline escape hatch (must cite rule ID + concrete reason):
  `# kernel-discipline: allow(<RULE_ID>) <reason>`
"""

from __future__ import annotations

import argparse
import ast
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class Finding:
    path: Path
    line: int
    rule: str
    severity: str  # "ERROR" | "WARN"
    message: str


_ALLOW_RE = re.compile(r"kernel-discipline:\s*allow\(([^)]+)\)")


def _is_allowed(lines: list[str], lineno: int, rule: str) -> bool:
    for idx in (lineno - 1, lineno - 2):
        if 0 <= idx < len(lines):
            m = _ALLOW_RE.search(lines[idx])
            if m:
                allowed = {tok.strip() for tok in m.group(1).split(",")}
                if rule in allowed or "ALL" in allowed:
                    return True
    return False


def _call_attr_chain(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _call_attr_chain(node.value)
        return f"{parent}.{node.attr}" if parent else node.attr
    return ""


def _const_int(node: ast.AST | None) -> int | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        return int(node.value)
    return None


def _is_tilelang_func(node: ast.FunctionDef) -> bool:
    for dec in node.decorator_list:
        target = dec.func if isinstance(dec, ast.Call) else dec
        name = _call_attr_chain(target)
        if name in ("T.macro", "T.prim_func", "tilelang.jit", "tl.jit") or name.endswith(
            (".macro", ".prim_func", ".jit")
        ):
            if "triton" not in name:
                return True
    return False


def _is_triton_jit(node: ast.FunctionDef) -> bool:
    for dec in node.decorator_list:
        target = dec.func if isinstance(dec, ast.Call) else dec
        name = _call_attr_chain(target)
        if name in ("triton.jit", "triton.autotune"):
            return True
    return False


def _is_t_serial_call(node: ast.AST) -> tuple[bool, int | None]:
    if not isinstance(node, ast.Call):
        return False, None
    if _call_attr_chain(node.func) != "T.serial":
        return False, None
    n = _const_int(node.args[0]) if node.args else None
    return True, n


def _is_t_parallel_call(node: ast.AST) -> tuple[bool, int]:
    if not isinstance(node, ast.Call):
        return False, 0
    if _call_attr_chain(node.func) != "T.Parallel":
        return False, 0
    return True, len(node.args)


def _contains_mul_accum(stmts: Iterable[ast.AST]) -> bool:
    for stmt in stmts:
        for sub in ast.walk(stmt):
            if isinstance(sub, ast.Assign) and isinstance(sub.value, ast.BinOp):
                if isinstance(sub.value.op, (ast.Add, ast.Sub)):
                    for opnode in ast.walk(sub.value):
                        if isinstance(opnode, ast.BinOp) and isinstance(opnode.op, ast.Mult):
                            subs = [n for n in ast.walk(opnode) if isinstance(n, ast.Subscript)]
                            if len(subs) >= 1:
                                return True
            if isinstance(sub, ast.AugAssign) and isinstance(sub.op, (ast.Add, ast.Sub)):
                for opnode in ast.walk(sub.value):
                    if isinstance(opnode, ast.BinOp) and isinstance(opnode.op, ast.Mult):
                        subs = [n for n in ast.walk(opnode) if isinstance(n, ast.Subscript)]
                        if len(subs) >= 1:
                            return True
    return False


def _contains_small_tid_guard(stmts: Iterable[ast.AST]) -> str | None:
    for stmt in stmts:
        for sub in ast.walk(stmt):
            if isinstance(sub, ast.If) and isinstance(sub.test, ast.Compare):
                left = sub.test.left
                if isinstance(left, ast.Name) and left.id in ("tid", "tx", "thread_idx"):
                    if len(sub.test.ops) == 1 and isinstance(sub.test.ops[0], (ast.Lt, ast.LtE, ast.Eq)):
                        cmp_val = sub.test.comparators[0]
                        if isinstance(sub.test.ops[0], ast.Eq) and _const_int(cmp_val) == 0:
                            return f"if {left.id} == 0"
                        if isinstance(sub.test.ops[0], (ast.Lt, ast.LtE)):
                            c = _const_int(cmp_val)
                            if c is not None and c <= 64:
                                return f"if {left.id} < {c}"
                            if isinstance(cmp_val, ast.Name) and cmp_val.id in ("_K", "K", "_BK", "_BT"):
                                return f"if {left.id} < {cmp_val.id}"
    return None


def _count_sync_threads_main_branch(fn: ast.FunctionDef) -> int:
    """Count `T.sync_threads()` in the primary (fast) path, skipping `else` branches of `if _IS_EVEN_T:`."""
    count = 0

    def _walk(nodes: Iterable[ast.AST]) -> None:
        nonlocal count
        for n in nodes:
            if isinstance(n, ast.If):
                # Skip fallback `else:` of `if _IS_EVEN_T:` so even/odd codegen variants aren't double-counted.
                if isinstance(n.test, ast.Name) and n.test.id in ("_IS_EVEN_T", "IS_EVEN_T"):
                    _walk(n.body)
                    continue
                _walk(n.body)
                _walk(n.orelse)
                continue
            if isinstance(n, ast.Call) and _call_attr_chain(n.func) == "T.sync_threads":
                count += 1
            for child in ast.iter_child_nodes(n):
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    continue
                _walk([child])

    _walk(fn.body)
    return count


def audit_file(path: Path, repo_root: Path) -> list[Finding]:
    findings: list[Finding] = []
    try:
        src = path.read_text(encoding="utf-8")
    except Exception:
        return findings
    lines = src.splitlines()
    try:
        tree = ast.parse(src, filename=str(path))
    except SyntaxError:
        return findings

    rel = path.relative_to(repo_root) if path.is_relative_to(repo_root) else path
    rel_str = rel.as_posix()
    is_test = rel_str.startswith("tests/") or "/tests/" in rel_str or rel.name.startswith("test_")
    is_prod = rel_str.startswith("speed/") or rel_str.startswith("fla/")

    seen_findings: set[tuple[Path, int, str]] = set()

    def add(line: int, rule: str, severity: str, msg: str) -> None:
        if _is_allowed(lines, line, rule):
            return
        key = (rel, line, rule)
        if key in seen_findings:
            return
        seen_findings.add(key)
        findings.append(Finding(path=rel, line=line, rule=rule, severity=severity, message=msg))

    for node in ast.walk(tree):
        # 1. Hardcoded output_final_state=True inside logical-chunk forward methods
        if is_prod and isinstance(node, ast.FunctionDef) and node.name in (
            "forward_logical_chunk",
            "forward_pre_o_logical_chunk",
        ):
            has_param = any(
                a.arg in ("output_final_state", "need_next_state")
                for a in (*node.args.args, *node.args.kwonlyargs)
            )
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call):
                    for kw in sub.keywords:
                        if (
                            kw.arg == "output_final_state"
                            and isinstance(kw.value, ast.Constant)
                            and kw.value.value is True
                            and not has_param
                        ):
                            add(
                                sub.lineno,
                                "E_HARDCODE_FINAL_STATE",
                                "ERROR",
                                f"`output_final_state=True` hardcoded inside `{node.name}` without plumbing `output_final_state` parameter (wastes carry-state compute/copies on final chunk & checkpoint replay).",
                            )

        # 2. Split -> .clone(memory_format=torch.contiguous_format).transpose(...) inside loop/comprehension
        if is_prod and isinstance(node, (ast.DictComp, ast.ListComp, ast.For)):
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute) and sub.func.attr == "transpose":
                    recv = sub.func.value
                    if isinstance(recv, ast.Call) and isinstance(recv.func, ast.Attribute) and recv.func.attr == "clone":
                        add(
                            sub.lineno,
                            "E_SPLIT_CLONE_PINGPONG",
                            "ERROR",
                            "Per-branch `.clone(...).transpose(...)` inside a loop/comprehension creates a micro-copy kernel storm; keep a single packed contiguous tensor instead.",
                        )

        # 3. Hardcoded exact shape tuple comparison in production code (`x.shape == (1, 16384, ...)`)
        if is_prod and not is_test and isinstance(node, ast.Compare):
            if isinstance(node.left, ast.Attribute) and node.left.attr == "shape":
                if len(node.ops) == 1 and isinstance(node.ops[0], (ast.Eq, ast.NotEq)):
                    rhs = node.comparators[0]
                    if isinstance(rhs, ast.Tuple) and len(rhs.elts) >= 3:
                        if all(_const_int(e) is not None for e in rhs.elts):
                            add(
                                node.lineno,
                                "E_HARDCODE_MAGIC_SHAPE",
                                "ERROR",
                                "Exact hardcoded multi-dim `.shape == (...)` gate in production code; replace with capability/divisibility checks.",
                            )

        # 4. TileLang kernel anti-patterns (skip outer wrapper if it contains nested @T.macro / @T.prim_func)
        if isinstance(node, ast.FunctionDef) and _is_tilelang_func(node):
            has_nested_tl = any(
                isinstance(ch, ast.FunctionDef) and ch is not node and _is_tilelang_func(ch)
                for ch in ast.walk(node)
            )
            if has_nested_tl:
                continue
            # 4a. Barrier storm check
            n_sync = _count_sync_threads_main_branch(node)
            if n_sync > 24:
                add(
                    node.lineno,
                    "E_TL_BARRIER_STORM",
                    "ERROR",
                    f"TileLang function `{node.name}` has {n_sync} static `T.sync_threads()` calls on the main path (budget <= 24); eliminate store-buffer serialization and redundant syncs.",
                )
            # Walk loops inside this TileLang function
            for sub in ast.walk(node):
                if isinstance(sub, ast.For):
                    is_ser, ser_n = _is_t_serial_call(sub.iter)
                    if not is_ser:
                        continue
                    # 4b. SIMT scalar matmul inside T.serial(16+) wrapping 2D T.Parallel(...)
                    for inner in sub.body:
                        if isinstance(inner, ast.For):
                            is_par, par_dims = _is_t_parallel_call(inner.iter)
                            if is_par and par_dims >= 2:
                                # Exclude small reduction loops (e.g. T.Parallel(4, _K) or T.Parallel(2, _BD))
                                d0 = _const_int(inner.iter.args[0]) if inner.iter.args else None
                                if d0 is not None and d0 >= 16 and _contains_mul_accum(inner.body):
                                    add(
                                        sub.lineno,
                                        "E_TL_SIMT_MATMUL",
                                        "ERROR",
                                        f"Scalar SIMT matmul loop (`T.serial` -> `T.Parallel({d0}, ...)`) in `{node.name}`; lower `>=16x16` matrix multiplies to Tensor Core `T.gemm`.",
                                    )
                            # 4c. Warp-starving serial scan/reduction (`if tid < K` or `if tid == 0` inside T.serial(>=16))
                            if is_par and (ser_n is None or ser_n >= 16):
                                guard = _contains_small_tid_guard(inner.body)
                                if guard is not None:
                                    add(
                                        sub.lineno,
                                        "E_TL_WARP_STARVE",
                                        "ERROR",
                                        f"Warp-starving serial loop (`T.serial` -> `{guard}`) in `{node.name}`; use parallel sub-chunk scan or tree reduction across all active warps.",
                                    )

        # 5. Triton register-wall + global-scratchpad barrier storm
        if isinstance(node, ast.FunctionDef) and _is_triton_jit(node):
            debug_barriers = 0
            has_num_stages_1 = False
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call):
                    cname = _call_attr_chain(sub.func)
                    if cname == "tl.debug_barrier":
                        debug_barriers += 1
                    elif cname == "tl.range":
                        for kw in sub.keywords:
                            if kw.arg == "num_stages" and _const_int(kw.value) == 1:
                                has_num_stages_1 = True
            if debug_barriers >= 4 and has_num_stages_1:
                add(
                    node.lineno,
                    "E_TRITON_GLOBAL_SCRATCH_BARRIER",
                    "ERROR",
                    f"Triton kernel `{node.name}` combines `num_stages=1` with {debug_barriers} `tl.debug_barrier()` calls (register-wall + global scratchpad anti-pattern).",
                )

    return findings


def _git_changed_py(repo_root: Path) -> list[Path]:
    out: set[Path] = set()
    for cmd in (
        ["git", "diff", "--name-only", "--diff-filter=ACMRTUXB"],
        ["git", "diff", "--cached", "--name-only", "--diff-filter=ACMRTUXB"],
        ["git", "ls-files", "--others", "--exclude-standard"],
    ):
        r = subprocess.run(cmd, cwd=str(repo_root), capture_output=True, text=True, check=False)
        for line in r.stdout.splitlines():
            p = repo_root / line.strip()
            if p.suffix == ".py" and p.is_file():
                out.add(p)
    return sorted(out)


def main() -> int:
    ap = argparse.ArgumentParser(description="Audit Python/Triton/TileLang files for hardcoding & kernel anti-patterns.")
    ap.add_argument("paths", nargs="*", help="Explicit file or directory paths to scan.")
    ap.add_argument("--changed", action="store_true", help="Scan git-modified/staged/untracked `.py` files.")
    ap.add_argument("--repo-root", default=None, help="Repository root (default: auto-detect via git).")
    args = ap.parse_args()

    if args.repo_root:
        repo_root = Path(args.repo_root).resolve()
    else:
        r = subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True, check=False)
        repo_root = Path(r.stdout.strip()).resolve() if r.returncode == 0 else Path.cwd().resolve()

    targets: list[Path] = []
    if args.changed:
        targets.extend(_git_changed_py(repo_root))
    for raw in args.paths:
        p = Path(raw)
        if not p.is_absolute():
            p = (repo_root / p).resolve()
        if p.is_dir():
            targets.extend(sorted(p.rglob("*.py")))
        elif p.is_file():
            targets.append(p)

    # Deduplicate preserving order
    seen: set[Path] = set()
    uniq_targets: list[Path] = []
    for t in targets:
        if t not in seen:
            seen.add(t)
            uniq_targets.append(t)

    if not uniq_targets:
        print("[kernel-discipline] 0 Python files to audit — PASS")
        return 0

    all_findings: list[Finding] = []
    for t in uniq_targets:
        all_findings.extend(audit_file(t, repo_root))

    errors = [f for f in all_findings if f.severity == "ERROR"]
    warns = [f for f in all_findings if f.severity != "ERROR"]
    for f in all_findings:
        print(f"[{f.severity}] {f.path}:{f.line} {f.rule}: {f.message}")

    if errors:
        print(
            f"[kernel-discipline] FAIL: {len(errors)} error(s), {len(warns)} warning(s) across {len(uniq_targets)} file(s).",
            file=sys.stderr,
        )
        return 1
    print(f"[kernel-discipline] PASS: 0 errors, {len(warns)} warning(s) across {len(uniq_targets)} file(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
