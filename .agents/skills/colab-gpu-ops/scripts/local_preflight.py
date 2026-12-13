#!/usr/bin/env python3
"""Unified zero-GPU local pre-flight validator for Colab & Modal GPU runs.

Checks (collect-all; never exits before printing every failure):
  1. `git diff --check` in repository root.
  2. `py_compile` on all modified tracked `.py` files and all `--drivers` files.
  3. Syntax (`compile`) + scope-aware AST undefined-name check on all `--drivers`
     and their embedded Python worker string literals (`WORKER_SCRIPT`,
     `DIAG_WORKER`, etc.) to catch missing imports / `NameError` before upload.
  4. `cmp -s` byte-identity between modified `speed/overlays/fla/fla/...` files
     and their `fla/fla/...` mirrors (checked in both directions).
  5. `colab_profile_gdn2_landmark.py --dry-run-check`.
  6. Local CPU Gate 0 suite (`tests/test_spill_norm_muon_fixes.py --only gate0_`)
     using an auto-discovered local Python interpreter with `torch`.
"""

from __future__ import annotations

import argparse
import ast
import builtins
import filecmp
import glob
import os
import py_compile
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Iterable

_BUILTIN_NAMES: frozenset[str] = frozenset(dir(builtins)) | frozenset(
    {"__file__", "__name__", "__doc__", "__package__", "__spec__", "__builtins__", "__cached__"}
)
_EMBED_NAME_MARKERS: tuple[str, ...] = ("WORKER", "SCRIPT", "DIAG", "REMOTE", "RUNNER")


class _Scope:
    def __init__(self, kind: str, parent: _Scope | None) -> None:
        self.kind = kind  # "module", "function", "class", "comp"
        self.parent = parent
        self.defs: set[str] = set()
        self.globals: set[str] = set()
        self.nonlocals: set[str] = set()
        self.star_imported: bool = False

    def nearest_noncomp(self) -> _Scope:
        cur: _Scope | None = self
        while cur is not None and cur.kind == "comp":
            cur = cur.parent
        return cur if cur is not None else self

    def module_scope(self) -> _Scope:
        cur: _Scope = self
        while cur.parent is not None:
            cur = cur.parent
        return cur


def _bind_target_names(node: ast.AST, out: set[str], *, allow_walrus_escape: bool = False, scope: _Scope | None = None) -> None:
    if isinstance(node, ast.Name):
        if allow_walrus_escape and scope is not None and scope.kind == "comp":
            scope.nearest_noncomp().defs.add(node.id)
        else:
            out.add(node.id)
    elif isinstance(node, (ast.Tuple, ast.List)):
        for elt in node.elts:
            _bind_target_names(elt, out, allow_walrus_escape=allow_walrus_escape, scope=scope)
    elif isinstance(node, ast.Starred):
        _bind_target_names(node.value, out, allow_walrus_escape=allow_walrus_escape, scope=scope)


def _bind_pattern_names(pat: ast.AST, out: set[str]) -> None:
    if isinstance(pat, ast.MatchAs):
        if pat.name:
            out.add(pat.name)
        if pat.pattern is not None:
            _bind_pattern_names(pat.pattern, out)
    elif isinstance(pat, ast.MatchStar):
        if pat.name:
            out.add(pat.name)
    elif isinstance(pat, ast.MatchMapping):
        for p in pat.patterns:
            _bind_pattern_names(p, out)
        if pat.rest:
            out.add(pat.rest)
    elif isinstance(pat, ast.MatchSequence):
        for p in pat.patterns:
            _bind_pattern_names(p, out)
    elif isinstance(pat, ast.MatchOr):
        for p in pat.patterns:
            _bind_pattern_names(p, out)
    elif isinstance(pat, ast.MatchClass):
        for p in pat.patterns:
            _bind_pattern_names(p, out)
        for p in pat.kwd_patterns:
            _bind_pattern_names(p, out)


def _collect_scope_defs(stmts: Iterable[ast.AST], scope: _Scope) -> None:
    """Collect names bound in `scope` without descending into nested defs/classes/comps."""
    stack = list(stmts)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            scope.defs.add(node.name)
            continue
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp, ast.Lambda)):
            continue
        if isinstance(node, ast.Import):
            for alias in node.names:
                scope.defs.add(alias.asname or alias.name.split(".", 1)[0])
            continue
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name == "*":
                    scope.star_imported = True
                else:
                    scope.defs.add(alias.asname or alias.name)
            continue
        if isinstance(node, ast.Global):
            scope.globals.update(node.names)
            continue
        if isinstance(node, ast.Nonlocal):
            scope.nonlocals.update(node.names)
            continue
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            scope.defs.add(node.id)
            continue
        if isinstance(node, ast.NamedExpr):
            _bind_target_names(node.target, scope.defs, allow_walrus_escape=True, scope=scope)
            stack.append(node.value)
            continue
        if isinstance(node, ast.ExceptHandler):
            if node.name:
                scope.defs.add(node.name)
            stack.extend(node.body)
            if node.type is not None:
                stack.append(node.type)
            continue
        if hasattr(ast, "match_case") and isinstance(node, ast.match_case):
            _bind_pattern_names(node.pattern, scope.defs)
            if node.guard is not None:
                stack.append(node.guard)
            stack.extend(node.body)
            continue
        for child in ast.iter_child_nodes(node):
            stack.append(child)


def _arg_names(args: ast.arguments) -> set[str]:
    names: set[str] = set()
    for a in (*args.posonlyargs, *args.args, *args.kwonlyargs):
        names.add(a.arg)
    if args.vararg is not None:
        names.add(args.vararg.arg)
    if args.kwarg is not None:
        names.add(args.kwarg.arg)
    return names


class _UndefinedNameChecker(ast.NodeVisitor):
    def __init__(self, label: str, base_line: int, future_annotations: bool) -> None:
        self.label = label
        self.base_line = base_line
        self.future_annotations = future_annotations
        self.errors: list[str] = []
        self.scope = _Scope("module", None)

    def _is_defined(self, name: str) -> bool:
        if name in _BUILTIN_NAMES:
            return True
        if name in self.scope.globals:
            mod = self.scope.module_scope()
            return name in mod.defs or mod.star_imported
        if name in self.scope.nonlocals:
            cur = self.scope.parent
            while cur is not None and cur.parent is not None:
                if cur.kind != "class" and (name in cur.defs or cur.star_imported):
                    return True
                cur = cur.parent
            return False
        cur: _Scope | None = self.scope
        at_leaf = True
        while cur is not None:
            if cur.kind != "class" or at_leaf:
                if name in cur.defs or cur.star_imported:
                    return True
            at_leaf = False
            cur = cur.parent
        return False

    def _visit_annotation(self, ann: ast.AST | None) -> None:
        if ann is not None and not self.future_annotations:
            self.visit(ann)

    def _visit_list(self, nodes: Iterable[ast.AST]) -> None:
        for n in nodes:
            self.visit(n)

    def visit_Module(self, node: ast.Module) -> None:
        _collect_scope_defs(node.body, self.scope)
        self._visit_list(node.body)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_func(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_func(node)

    def _visit_func(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        # Decorators, defaults, annotations are evaluated in enclosing scope.
        self._visit_list(node.decorator_list)
        self._visit_list(node.args.defaults)
        for d in node.args.kw_defaults:
            if d is not None:
                self.visit(d)
        for a in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs):
            self._visit_annotation(a.annotation)
        if node.args.vararg is not None:
            self._visit_annotation(node.args.vararg.annotation)
        if node.args.kwarg is not None:
            self._visit_annotation(node.args.kwarg.annotation)
        self._visit_annotation(node.returns)

        fn_scope = _Scope("function", self.scope)
        fn_scope.defs.update(_arg_names(node.args))
        _collect_scope_defs(node.body, fn_scope)
        prev = self.scope
        self.scope = fn_scope
        try:
            self._visit_list(node.body)
        finally:
            self.scope = prev

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._visit_list(node.decorator_list)
        self._visit_list(node.bases)
        self._visit_list(node.keywords)
        cls_scope = _Scope("class", self.scope)
        _collect_scope_defs(node.body, cls_scope)
        prev = self.scope
        self.scope = cls_scope
        try:
            self._visit_list(node.body)
        finally:
            self.scope = prev

    def visit_Lambda(self, node: ast.Lambda) -> None:
        self._visit_list(node.args.defaults)
        for d in node.args.kw_defaults:
            if d is not None:
                self.visit(d)
        lam_scope = _Scope("function", self.scope)
        lam_scope.defs.update(_arg_names(node.args))
        prev = self.scope
        self.scope = lam_scope
        try:
            self.visit(node.body)
        finally:
            self.scope = prev

    def _visit_comp(self, generators: list[ast.comprehension], bodies: list[ast.AST]) -> None:
        # First generator iter runs in enclosing scope; remaining clauses & targets run in comp scope.
        if generators:
            self.visit(generators[0].iter)
        comp_scope = _Scope("comp", self.scope)
        for gen in generators:
            _bind_target_names(gen.target, comp_scope.defs)
        for ast_node in (*bodies, *(f for g in generators for f in g.ifs)):
            _collect_scope_defs([ast_node], comp_scope)

        prev = self.scope
        self.scope = comp_scope
        try:
            for idx, gen in enumerate(generators):
                if idx > 0:
                    self.visit(gen.iter)
                self.visit(gen.target)
                for cond in gen.ifs:
                    self.visit(cond)
            for b in bodies:
                self.visit(b)
        finally:
            self.scope = prev

    def visit_ListComp(self, node: ast.ListComp) -> None:
        self._visit_comp(node.generators, [node.elt])

    def visit_SetComp(self, node: ast.SetComp) -> None:
        self._visit_comp(node.generators, [node.elt])

    def visit_GeneratorExp(self, node: ast.GeneratorExp) -> None:
        self._visit_comp(node.generators, [node.elt])

    def visit_DictComp(self, node: ast.DictComp) -> None:
        self._visit_comp(node.generators, [node.key, node.value])

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        self._visit_annotation(node.annotation)
        if node.value is not None:
            self.visit(node.value)
        if isinstance(node.target, ast.Name) and node.value is None:
            # Declaration without assignment does not bind at runtime; allow skipping Name Store check.
            return
        self.visit(node.target)

    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, ast.Load) and not self._is_defined(node.id):
            lineno = self.base_line + node.lineno - 1
            self.errors.append(f"{self.label}:{lineno}: undefined name '{node.id}'")


def _has_future_annotations(tree: ast.Module) -> bool:
    for stmt in tree.body:
        if isinstance(stmt, ast.ImportFrom) and stmt.module == "__future__":
            if any(a.name == "annotations" for a in stmt.names):
                return True
    return False


def _extract_embedded_scripts(tree: ast.Module) -> list[tuple[str, int, str]]:
    """Find embedded Python worker script string constants in a driver module."""
    out: list[tuple[str, int, str]] = []
    seen_ids: set[int] = set()

    def _add(var_name: str, const_node: ast.Constant) -> None:
        if id(const_node) in seen_ids:
            return
        val = const_node.value
        if not isinstance(val, str):
            return
        seen_ids.add(id(const_node))
        end_lineno = getattr(const_node, "end_lineno", None)
        n_nl = val.count("\n")
        start_line = (end_lineno - n_nl) if isinstance(end_lineno, int) else const_node.lineno
        out.append((var_name, max(1, start_line), val))

    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            names = [t.id for t in node.targets if isinstance(t, ast.Name)]
            val = node.value.value
            if any(any(m in n.upper() for m in _EMBED_NAME_MARKERS) for n in names) or (
                val.count("\n") >= 14 and ("import " in val or "def " in val)
            ):
                _add(names[0] if names else "<embedded>", node.value)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            tname = node.target.id if isinstance(node.target, ast.Name) else "<embedded>"
            val = node.value.value
            if any(m in tname.upper() for m in _EMBED_NAME_MARKERS) or (
                val.count("\n") >= 14 and ("import " in val or "def " in val)
            ):
                _add(tname, node.value)
    return out


def lint_python_source(src: str, *, label: str, base_line: int = 1) -> list[str]:
    try:
        compile(src, label, "exec")
        tree = ast.parse(src, filename=label)
    except SyntaxError as exc:
        line = base_line + (exc.lineno or 1) - 1
        return [f"{label}:{line}: SyntaxError: {exc.msg}"]
    checker = _UndefinedNameChecker(label, base_line, _has_future_annotations(tree))
    checker.visit(tree)
    return checker.errors


def _git_modified_py_files(repo_root: Path) -> list[Path]:
    res = subprocess.run(
        ["git", "-C", str(repo_root), "status", "--porcelain", "-uall"],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        return []
    paths: list[Path] = []
    for line in res.stdout.splitlines():
        if len(line) < 4:
            continue
        status = line[:2]
        if "D" in status:
            continue
        rel = line[3:].strip()
        if " -> " in rel:
            rel = rel.split(" -> ", 1)[1].strip()
        if rel.endswith(".py"):
            p = repo_root / rel
            if p.is_file():
                paths.append(p)
    return paths


def _check_fla_mirrors(repo_root: Path) -> tuple[list[Path], list[str]]:
    """Verify modified `speed/overlays/fla/fla/...` files match `fla/fla/...` mirrors."""
    overlay_prefix = "speed/overlays/fla/fla/"
    fla_prefix = "fla/"
    overlay_modified: set[str] = set()
    fla_modified: set[str] = set()

    for p in _git_modified_py_files(repo_root):
        rel = p.relative_to(repo_root).as_posix()
        if rel.startswith(overlay_prefix):
            overlay_modified.add(rel[len(overlay_prefix):])

    fla_git = repo_root / "fla"
    if (fla_git / ".git").exists():
        res = subprocess.run(
            ["git", "-C", str(fla_git), "status", "--porcelain", "-uall"],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode == 0:
            for line in res.stdout.splitlines():
                if len(line) < 4 or "D" in line[:2]:
                    continue
                rel = line[3:].strip()
                if " -> " in rel:
                    rel = rel.split(" -> ", 1)[1].strip()
                if rel.startswith(fla_prefix) and rel.endswith(".py"):
                    sub = rel[len(fla_prefix):]
                    if (repo_root / overlay_prefix / sub).is_file():
                        fla_modified.add(sub)

    checked: list[Path] = []
    errs: list[str] = []
    for sub in sorted(overlay_modified | fla_modified):
        ov = repo_root / overlay_prefix / sub
        fl = repo_root / "fla/fla" / sub
        if not ov.is_file():
            errs.append(f"FLA mirror missing overlay file: {ov}")
            continue
        if not fl.is_file():
            errs.append(f"FLA mirror missing bundled file: {fl}")
            continue
        checked.append(ov)
        if not filecmp.cmp(str(ov), str(fl), shallow=False):
            errs.append(f"FLA mirror mismatch (`cmp -s`): {ov} != {fl}")
    return checked, errs


def _find_torch_python(repo_root: Path) -> tuple[str | None, str | None]:
    candidates: list[str] = [sys.executable]
    which_py = shutil.which("python3")
    if which_py:
        candidates.append(which_py)
    candidates.extend([
        "/usr/local/bin/python3",
        str(repo_root / ".venv/bin/python"),
        str(repo_root / "venv/bin/python"),
    ])
    candidates.extend(sorted(glob.glob("/Library/Frameworks/Python.framework/Versions/*/bin/python3")))
    candidates.extend(sorted(glob.glob("/opt/homebrew/bin/python3*")))
    candidates.extend(sorted(glob.glob(os.path.expanduser("~/miniconda3/envs/*/bin/python"))))
    candidates.extend(sorted(glob.glob(os.path.expanduser("~/miniforge3/envs/*/bin/python"))))
    candidates.extend(sorted(glob.glob(os.path.expanduser("~/.pyenv/versions/*/bin/python"))))

    seen: set[str] = set()
    for cand in candidates:
        if not cand or cand in seen:
            continue
        seen.add(cand)
        if not (os.path.isfile(cand) and os.access(cand, os.X_OK)):
            continue
        probe = subprocess.run(
            [cand, "-c", "import torch; print(torch.__version__)"],
            capture_output=True,
            text=True,
            check=False,
        )
        if probe.returncode == 0:
            return cand, probe.stdout.strip()
    return None, None


def main() -> int:
    parser = argparse.ArgumentParser(description="Zero-GPU local pre-flight validator for Colab & Modal runs.")
    parser.add_argument("--drivers", nargs="*", default=[], help="Remote Modal/Colab driver `.py` scripts to compile + AST-lint (including embedded worker strings).")
    parser.add_argument("--skip-gate0", action="store_true", help="Skip local CPU Gate 0 tests (only if host lacks PyTorch).")
    parser.add_argument("--repo-root", default=None, help="Repository root path (defaults to repo containing this script).")
    args = parser.parse_args()

    repo_root = Path(args.repo_root).resolve() if args.repo_root else Path(__file__).resolve().parents[4]
    failures: list[str] = []

    print(f"[preflight] repo_root={repo_root}")

    # 1. git diff --check
    r_diff = subprocess.run(["git", "-C", str(repo_root), "diff", "--check"], capture_output=True, text=True, check=False)
    if r_diff.returncode != 0:
        msg = (r_diff.stdout + r_diff.stderr).strip()
        failures.append(f"[1/6] git diff --check failed:\n{msg}")
        print("[1/6 FAIL] git diff --check")
    else:
        print("[1/6 PASS] git diff --check")

    # 2. py_compile on modified repo files + drivers
    driver_paths = [Path(d).resolve() for d in args.drivers]
    missing_drivers = [d for d in driver_paths if not d.is_file()]
    for md in missing_drivers:
        failures.append(f"[2/6] Missing --drivers file: {md}")

    compile_targets = list(dict.fromkeys(_git_modified_py_files(repo_root) + [d for d in driver_paths if d.is_file()]))
    compile_errs: list[str] = []
    for p in compile_targets:
        try:
            py_compile.compile(str(p), doraise=True)
        except py_compile.PyCompileError as exc:
            compile_errs.append(f"{p}: {exc.msg}")
    if compile_errs or missing_drivers:
        failures.extend(f"[2/6] py_compile error: {e}" for e in compile_errs)
        print(f"[2/6 FAIL] py_compile ({len(compile_targets)} files, {len(compile_errs) + len(missing_drivers)} errors)")
    else:
        print(f"[2/6 PASS] py_compile ({len(compile_targets)} files)")

    # 3. Driver + embedded worker AST undefined-name & compile lint
    ast_errs: list[str] = []
    embedded_checked = 0
    for dpath in driver_paths:
        if not dpath.is_file():
            continue
        src = dpath.read_text(encoding="utf-8")
        ast_errs.extend(lint_python_source(src, label=str(dpath), base_line=1))
        try:
            tree = ast.parse(src, filename=str(dpath))
        except SyntaxError:
            continue
        for var_name, start_line, sub_src in _extract_embedded_scripts(tree):
            embedded_checked += 1
            ast_errs.extend(lint_python_source(sub_src, label=f"{dpath}:{var_name}", base_line=start_line))
    if ast_errs:
        failures.extend(f"[3/6] driver/embedded AST error: {e}" for e in ast_errs)
        print(f"[3/6 FAIL] driver + embedded AST lint ({len(driver_paths)} drivers, {embedded_checked} embedded scripts, {len(ast_errs)} errors)")
    else:
        print(f"[3/6 PASS] driver + embedded AST lint ({len(driver_paths)} drivers, {embedded_checked} embedded scripts)")

    # 4. FLA overlay <-> bundled fla/ cmp -s check
    mirror_checked, mirror_errs = _check_fla_mirrors(repo_root)
    if mirror_errs:
        failures.extend(f"[4/6] {e}" for e in mirror_errs)
        print(f"[4/6 FAIL] FLA mirror cmp -s ({len(mirror_errs)} mismatches)")
    else:
        print(f"[4/6 PASS] FLA mirror cmp -s ({len(mirror_checked)} modified pairs verified)")

    # 5. colab_profile_gdn2_landmark.py --dry-run-check
    sub_env = os.environ.copy()
    sub_env["PYTHONPATH"] = f"{repo_root}:{repo_root / 'speed/overlays/fla'}:{repo_root / 'fla'}"
    dry_py = sys.executable if args.skip_gate0 else (_find_torch_python(repo_root)[0] or sys.executable)
    r_dry = subprocess.run(
        [dry_py, str(repo_root / "colab_profile_gdn2_landmark.py"), "--dry-run-check"],
        cwd=str(repo_root),
        env=sub_env,
        capture_output=True,
        text=True,
        check=False,
    )
    if r_dry.returncode != 0:
        failures.append(f"[5/6] colab_profile_gdn2_landmark.py --dry-run-check failed (rc={r_dry.returncode}):\n{(r_dry.stdout + r_dry.stderr).strip()}")
        print("[5/6 FAIL] colab_profile_gdn2_landmark.py --dry-run-check")
    else:
        last_line = [ln for ln in r_dry.stdout.splitlines() if ln.strip()][-1] if r_dry.stdout.strip() else "ok"
        print(f"[5/6 PASS] colab_profile_gdn2_landmark.py --dry-run-check | {last_line}")

    # 6. Local CPU Gate 0 tests
    if args.skip_gate0:
        print("[6/6 SKIP] local CPU Gate 0 (--skip-gate0)")
    else:
        torch_py, torch_ver = _find_torch_python(repo_root)
        if torch_py is None:
            failures.append("[6/6] No local Python interpreter with `import torch` found for Gate 0 CPU tests (install torch or pass --skip-gate0).")
            print("[6/6 FAIL] local CPU Gate 0 (torch not found)")
        else:
            r_g0 = subprocess.run(
                [torch_py, "-u", str(repo_root / "tests/test_spill_norm_muon_fixes.py"), "--only", "gate0_"],
                cwd=str(repo_root),
                env=sub_env,
                capture_output=True,
                text=True,
                check=False,
            )
            if r_g0.returncode != 0:
                failures.append(f"[6/6] Gate 0 CPU tests failed under {torch_py} (torch={torch_ver}, rc={r_g0.returncode}):\n{(r_g0.stdout + r_g0.stderr).strip()}")
                print(f"[6/6 FAIL] local CPU Gate 0 ({torch_py}, torch={torch_ver})")
            else:
                passed_line = [ln for ln in r_g0.stdout.splitlines() if "ALL TESTS PASSED" in ln]
                tag = passed_line[-1] if passed_line else "PASS"
                print(f"[6/6 PASS] local CPU Gate 0 ({torch_py}, torch={torch_ver}) | {tag}")

    # 7. Zero-hardcode & anti-inefficiency kernel discipline check on changed files
    audit_script = repo_root / ".agents/skills/no-hardcode-kernel-discipline/scripts/audit_hardcode_and_antipatterns.py"
    if audit_script.is_file():
        r_disc = subprocess.run(
            [sys.executable, str(audit_script), "--changed", "--repo-root", str(repo_root)],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=False,
        )
        if r_disc.returncode != 0:
            failures.append(
                f"[7/7] kernel-discipline audit failed (rc={r_disc.returncode}):\n"
                f"{(r_disc.stdout + r_disc.stderr).strip()}"
            )
            print("[7/7 FAIL] kernel-discipline audit (changed files)")
        else:
            last_line = [ln for ln in r_disc.stdout.splitlines() if ln.strip()][-1] if r_disc.stdout.strip() else "PASS"
            print(f"[7/7 PASS] kernel-discipline audit | {last_line}")

    if failures:
        print("\n=== PREFLIGHT FAILURES ===", file=sys.stderr)
        for item in failures:
            print(item, file=sys.stderr)
        return 1

    print("\n[preflight] ALL CHECKS GREEN — safe to upload / run remote GPU.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
