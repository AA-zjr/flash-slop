#!/usr/bin/env python3
"""Unified zero-GPU local pre-flight validator for OpenBayes RTX 5090, Colab & Modal GPU runs.

Checks (collect-all; never exits before printing every failure):
  1. `git diff --check` in repository root.
  2. `py_compile` on all modified tracked `.py` files and all `--drivers` files.
  3. Syntax (`compile`) + scope-aware AST undefined-name check on all `--drivers`
     and their embedded Python worker string literals (`WORKER_SCRIPT`,
     `DIAG_WORKER`, etc.) to catch missing imports / `NameError` before upload.
  4. `cmp -s` byte-identity between modified `speed/overlays/fla/fla/...` files
     and their `fla/fla/...` mirrors (checked in both directions).
  5. `colab_profile_gdn2_landmark.py --dry-run-check`.
  6. Unified local CPU + contract pytest suite (`pytest -m "cpu or contract" -q`)
     using an auto-discovered local Python interpreter with `torch` (or `uv run`
     bridging that interpreter with `pytest`).
  7. Zero-hardcode kernel-discipline audit (`audit_hardcode_and_antipatterns.py --changed`),
     CUDA static safety audit across `speed/src/gdn2_cuda/*.{cu,cuh,cpp}` &
     `speed/src/gdn2_intracard_cp/*.{cu,cuh,cpp}` (`alignas(16)`, `__launch_bounds__`,
     zero `cudaDeviceSynchronize()`, zero `&local_var`, static `__shared__ <= 48,128 B`
     or `extern __shared__` + `cudaFuncSetAttribute`), and OpenBayes R1 discipline
     doc verification (`TRITON_CACHE_DIR=/output/train/.triton_cache`, no online `.cu`
     edits, 5-8 min single-boot cap, and `以后问问题用中文`).
"""

from __future__ import annotations

import argparse
import ast
import builtins
import filecmp
import glob
import os
import py_compile
import re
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


def _resolve_pytest_cmd(torch_py: str) -> list[str] | None:
    """Return a command prefix to run pytest with the discovered torch Python."""
    probe = subprocess.run(
        [torch_py, "-m", "pytest", "--version"],
        capture_output=True,
        text=True,
        check=False,
    )
    if probe.returncode == 0:
        return [torch_py, "-m", "pytest"]
    uv_bin = shutil.which("uv")
    if uv_bin:
        return [uv_bin, "run", "--no-project", "--python", torch_py, "--with", "pytest", "pytest"]
    return None


_SM120_MAX_STATIC_SMEM_BYTES = 48_128

_CUDA_TYPE_SIZES: dict[str, int] = {
    "uint8_t": 1,
    "int8_t": 1,
    "char": 1,
    "unsigned char": 1,
    "uint16_t": 2,
    "int16_t": 2,
    "short": 2,
    "unsigned short": 2,
    "__nv_bfloat16": 2,
    "__half": 2,
    "half": 2,
    "__nv_fp8_e4m3": 1,
    "__nv_fp8_e5m2": 1,
    "__nv_fp8x2_storage_t": 2,
    "float": 4,
    "int": 4,
    "int32_t": 4,
    "uint32_t": 4,
    "unsigned int": 4,
    "__nv_bfloat162": 4,
    "__half2": 4,
    "double": 8,
    "int64_t": 8,
    "uint64_t": 8,
    "float2": 8,
    "uint2": 8,
    "int2": 8,
    "float4": 16,
    "uint4": 16,
    "int4": 16,
}

# Pre-existing Phase-1 files where uint2/uint4 register unpacks use
# `reinterpret_cast<const __nv_bfloat16*>(&*_raw)`; all other/new files must have 0.
_LEGACY_RAW_REINTERPRET_FILES: frozenset[str] = frozenset({
    "speed/src/gdn2_cuda/gdn2_conv_norm_bwd.cu",
    "speed/src/gdn2_cuda/gdn2_wy_intra_bwd.cu",
})


def _strip_cpp_comments(src: str) -> str:
    """Strip // and /* */ comments while preserving line count."""
    def _repl(match: re.Match[str]) -> str:
        text = match.group(0)
        return "\n" * text.count("\n")

    return re.sub(r"//[^\n]*|/\*.*?\*/", _repl, src, flags=re.S)


def _eval_cpp_const_expr(expr: str, env: dict[str, int]) -> int | None:
    """Safely evaluate simple integer C++ constexpr dimension expressions."""
    cleaned = expr.strip()
    if not cleaned:
        return None
    # Substitute known identifiers; handle simple ternary `cond ? a : b` via Python if-else
    cleaned = cleaned.replace("&&", " and ").replace("||", " or ").replace("!", " not ")
    cleaned = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", cleaned)
    # Convert C ternary `a ? b : c` (only single-level simple expressions)
    if "?" in cleaned and ":" in cleaned:
        parts = cleaned.split("?", 1)
        cond = parts[0].strip()
        branches = parts[1].split(":", 1)
        if len(branches) == 2:
            cleaned = f"(({branches[0].strip()}) if ({cond}) else ({branches[1].strip()}))"
    try:
        node = ast.parse(cleaned, mode="eval")
    except SyntaxError:
        return None

    def _eval_node(n: ast.AST) -> int | None:
        if isinstance(n, ast.Expression):
            return _eval_node(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, bool)):
            return int(n.value)
        if isinstance(n, ast.Name):
            return env.get(n.id)
        if isinstance(n, ast.UnaryOp):
            v = _eval_node(n.operand)
            if v is None:
                return None
            if isinstance(n.op, ast.USub):
                return -v
            if isinstance(n.op, ast.UAdd):
                return v
            if isinstance(n.op, ast.Not):
                return int(not v)
            return None
        if isinstance(n, ast.BinOp):
            lv = _eval_node(n.left)
            rv = _eval_node(n.right)
            if lv is None or rv is None:
                return None
            if isinstance(n.op, ast.Add):
                return lv + rv
            if isinstance(n.op, ast.Sub):
                return lv - rv
            if isinstance(n.op, ast.Mult):
                return lv * rv
            if isinstance(n.op, ast.FloorDiv) or isinstance(n.op, ast.Div):
                return (lv // rv) if rv != 0 else None
            if isinstance(n.op, ast.Mod):
                return (lv % rv) if rv != 0 else None
            if isinstance(n.op, ast.LShift):
                return lv << rv
            if isinstance(n.op, ast.RShift):
                return lv >> rv
            return None
        if isinstance(n, ast.BoolOp):
            vals = [_eval_node(v) for v in n.values]
            if any(v is None for v in vals):
                return None
            if isinstance(n.op, ast.And):
                return int(all(bool(v) for v in vals))
            if isinstance(n.op, ast.Or):
                return int(any(bool(v) for v in vals))
            return None
        if isinstance(n, ast.Compare) and len(n.ops) == 1 and len(n.comparators) == 1:
            lv = _eval_node(n.left)
            rv = _eval_node(n.comparators[0])
            if lv is None or rv is None:
                return None
            op = n.ops[0]
            if isinstance(op, ast.Eq):
                return int(lv == rv)
            if isinstance(op, ast.NotEq):
                return int(lv != rv)
            if isinstance(op, ast.Lt):
                return int(lv < rv)
            if isinstance(op, ast.LtE):
                return int(lv <= rv)
            if isinstance(op, ast.Gt):
                return int(lv > rv)
            if isinstance(op, ast.GtE):
                return int(lv >= rv)
            return None
        if isinstance(n, ast.IfExp):
            cv = _eval_node(n.test)
            if cv is None:
                return None
            return _eval_node(n.body if cv else n.orelse)
        return None

    return _eval_node(node)


def _collect_cpp_constexpr_env(texts: Iterable[str]) -> dict[str, int]:
    """Collect worst-case template & constexpr integer constants from CUDA files."""
    env: dict[str, int] = {
        "K_DIM": 64,
        "V_DIM": 128,
        "V": 128,
        "R_DIM": 128,
        "R": 128,
        "BT": 64,
        "BV": 32,
        "NV_TILES": 4,
        "FP8_OUT": 1,
        "FP8_COLWISE": 1,
        "IS_EVEN_T": 1,
        "GDN2_CUDA_SM": 120,
    }
    ce_pat = re.compile(r"\bconstexpr\s+(?:int|uint32_t|size_t|int64_t)\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*([^;]+);")
    # Iterate twice so dependent constants resolve cleanly
    for _ in range(2):
        for text in texts:
            for m in ce_pat.finditer(text):
                name, expr = m.group(1), m.group(2)
                val = _eval_cpp_const_expr(expr, env)
                if val is not None:
                    env[name] = val
    return env


def _estimate_static_shared_bytes(decl_line: str, env: dict[str, int]) -> int | None:
    """Return byte size for a static __shared__ primitive array declaration if resolvable."""
    if re.search(r"\bextern\s+__shared__\b", decl_line):
        return 0
    m = re.search(
        r"\b__shared__\s+(?:const\s+)?([A-Za-z_][A-Za-z0-9_ ]*?)\s+[A-Za-z_][A-Za-z0-9_]*\s*((?:\[[^\]]+\])+)\s*;",
        decl_line,
    )
    if not m:
        return None
    ctype = " ".join(m.group(1).split())
    elem_bytes = _CUDA_TYPE_SIZES.get(ctype)
    if elem_bytes is None:
        return None
    dims_str = m.group(2)
    total_elems = 1
    for dim_m in re.finditer(r"\[([^\]]+)\]", dims_str):
        dim_val = _eval_cpp_const_expr(dim_m.group(1), env)
        if dim_val is None or dim_val < 0:
            return None
        total_elems *= dim_val
    return total_elems * elem_bytes


def _check_cuda_static_safety(repo_root: Path) -> tuple[int, list[str]]:
    """Scan ALL speed/src/gdn2_cuda/*.{cu,cuh,cpp} and speed/src/gdn2_intracard_cp/*.{cu,cuh,cpp}."""
    dirs = (
        repo_root / "speed" / "src" / "gdn2_cuda",
        repo_root / "speed" / "src" / "gdn2_intracard_cp",
    )
    errors: list[str] = []
    scanned_files = 0

    for src_dir in dirs:
        if not src_dir.is_dir():
            errors.append(f"Missing CUDA source directory: {src_dir}")
            continue
        all_files = sorted(
            p for p in src_dir.iterdir()
            if p.is_file() and p.suffix in {".cu", ".cuh", ".cpp", ".h"}
        )
        stripped_map: dict[Path, str] = {
            p: _strip_cpp_comments(p.read_text(encoding="utf-8"))
            for p in all_files
        }
        const_env = _collect_cpp_const_env_texts = _collect_cpp_constexpr_env(stripped_map.values())
        _ = _collect_cpp_const_env_texts

        for path in all_files:
            scanned_files += 1
            rel = path.relative_to(repo_root).as_posix()
            stripped = stripped_map[path]
            lines = stripped.splitlines()

            # 1. Zero cudaDeviceSynchronize() across ALL *.{cu,cuh,cpp,h}
            for lineno, line in enumerate(lines, start=1):
                if re.search(r"\bcudaDeviceSynchronize\b", line):
                    errors.append(f"{rel}:{lineno}: forbidden cudaDeviceSynchronize() call")

            if path.suffix not in {".cu", ".cuh"}:
                continue

            # 2. Static __shared__ MUST carry alignas(16); extern __shared__ MUST use 16B-aligned type (uint4/float4/int4) or __align__(16)/alignas(16)
            for lineno, line in enumerate(lines, start=1):
                if re.search(r"\b__shared__\b", line):
                    is_extern_decl = bool(re.search(r"\bextern\s+__shared__\b", line))
                    if is_extern_decl:
                        has_align16 = bool(
                            re.search(r"\b(?:alignas|__align__)\s*\(\s*16\s*\)", line)
                            or re.search(r"\bextern\s+__shared__\s+(?:uint4|float4|int4)\b", line)
                        )
                        if not has_align16:
                            errors.append(
                                f"{rel}:{lineno}: extern __shared__ must use 16B-aligned type (uint4/float4/int4) "
                                f"or __align__(16)/alignas(16): {line.strip()}"
                            )
                    else:
                        if not re.search(r"\balignas\s*\(\s*16\s*\)", line):
                            errors.append(f"{rel}:{lineno}: __shared__ declaration missing alignas(16): {line.strip()}")

                        # 3. No static __shared__ array exceeding 48,128 B on sm_120a
                        sz = _estimate_static_shared_bytes(line, const_env)
                        if sz is not None and sz > _SM120_MAX_STATIC_SMEM_BYTES:
                            errors.append(
                                f"{rel}:{lineno}: static __shared__ array is {sz} B (> {_SM120_MAX_STATIC_SMEM_BYTES} B on sm_120a); "
                                "must use extern __shared__ + cudaFuncSetAttribute"
                            )

            # 4. Zero &local_var (reinterpret_cast<...>(&local_var) on register/stack locals)
            re_cast_addr = re.compile(r"reinterpret_cast\s*<[^>]+>\s*\(\s*&\s*([A-Za-z_][A-Za-z0-9_]*)")
            for lineno, line in enumerate(lines, start=1):
                for m in re_cast_addr.finditer(line):
                    ident = m.group(1)
                    if ident.startswith(("s_", "ov", "st", "dst", "src", "smem", "gmem", "out")):
                        continue
                    if rel in _LEGACY_RAW_REINTERPRET_FILES and ident.endswith("_raw"):
                        continue
                    errors.append(
                        f"{rel}:{lineno}: forbidden &local_var (`&{ident}`) breaks CUDA 12.9 SROA; "
                        "use value-returning helpers (bf16x2_u32_to_f32x2 / make_uint2 / float (&arr)[N])"
                    )

            if path.suffix != ".cu":
                continue

            # 5. Per-kernel static __shared__ sum <= 48,128 B & extern __shared__ -> cudaFuncSetAttribute
            has_extern_shared = bool(re.search(r"\bextern\s+__shared__\b", stripped))
            if has_extern_shared:
                if "cudaFuncSetAttribute" not in stripped or "cudaFuncAttributeMaxDynamicSharedMemorySize" not in stripped:
                    errors.append(
                        f"{rel}: uses `extern __shared__` without `cudaFuncSetAttribute(..., cudaFuncAttributeMaxDynamicSharedMemorySize, ...)`"
                    )

            # 6. __launch_bounds__ check + per-kernel static SMEM sum
            global_sig_pat = re.compile(r"__global__\s+([^{;]+)\{", re.S)
            is_gdn2_cuda_dir = (src_dir.name == "gdn2_cuda")
            fused_launches = set(re.findall(r"(\w+)\s*(?:<[^>]+>)?\s*<<<\s*[^,]+,\s*block_fused", stripped))

            for gm in global_sig_pat.finditer(stripped):
                sig = " ".join(gm.group(1).split())
                kname_m = re.search(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(", sig)
                kname = kname_m.group(1) if kname_m else "<unknown>"
                require_lb = is_gdn2_cuda_dir or (kname in fused_launches) or kname.endswith("_v2_kernel")
                if require_lb and "__launch_bounds__" not in sig:
                    errors.append(f"{rel}: __global__ kernel `{kname}` missing __launch_bounds__(...)")

                # Extract kernel body by brace matching to sum static __shared__ declarations
                body_start = gm.end()
                depth = 1
                pos = body_start
                n = len(stripped)
                while pos < n and depth > 0:
                    ch = stripped[pos]
                    if ch == "{":
                        depth += 1
                    elif ch == "}":
                        depth -= 1
                    pos += 1
                body = stripped[body_start : pos - 1]
                kernel_env = dict(const_env)
                for km in re.finditer(
                    r"\bconstexpr\s+(?:int|uint32_t|size_t|int64_t)\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*([^;]+);",
                    body,
                ):
                    kv = _eval_cpp_const_expr(km.group(2), kernel_env)
                    if kv is not None:
                        kernel_env[km.group(1)] = kv
                total_kernel_static = 0
                for bline in body.splitlines():
                    if re.search(r"\b__shared__\b", bline):
                        sz = _estimate_static_shared_bytes(bline, kernel_env)
                        if sz is not None:
                            total_kernel_static += sz
                if total_kernel_static > _SM120_MAX_STATIC_SMEM_BYTES:
                    errors.append(
                        f"{rel}: kernel `{kname}` static __shared__ sum is {total_kernel_static} B "
                        f"(> {_SM120_MAX_STATIC_SMEM_BYTES} B on sm_120a); use extern __shared__ + cudaFuncSetAttribute"
                    )

    return scanned_files, errors


def _check_openbayes_r1_discipline(repo_root: Path) -> list[str]:
    """Verify colab-gpu-discipline.md & colab-gpu-ops/SKILL.md enforce R1 rules."""
    docs = (
        repo_root / ".agents" / "rules" / "colab-gpu-discipline.md",
        repo_root / ".agents" / "skills" / "colab-gpu-ops" / "SKILL.md",
    )
    errors: list[str] = []
    for doc in docs:
        rel = doc.relative_to(repo_root).as_posix()
        if not doc.is_file():
            errors.append(f"Missing OpenBayes R1 discipline doc: {rel}")
            continue
        text = doc.read_text(encoding="utf-8")
        if "TRITON_CACHE_DIR=/output/train/.triton_cache" not in text:
            errors.append(f"{rel}: missing `TRITON_CACHE_DIR=/output/train/.triton_cache`")
        if "/output/train/speed/build" not in text:
            errors.append(f"{rel}: missing `/output/train/speed/build` persistent CUDA build dir")
        if ("严禁" not in text) or (".cu" not in text) or ("bayes gear stop a2jm6r9klmpu" not in text):
            errors.append(f"{rel}: missing no-online-`.cu`-edit ban & immediate `bayes gear stop a2jm6r9klmpu` rule")
        if ("5–8" not in text) and ("5-8" not in text):
            errors.append(f"{rel}: missing 5-8 min single-boot time cap")
        if "以后问问题用中文" not in text:
            errors.append(f"{rel}: missing Chinese communication preference (`以后问问题用中文`)")
        if "cuobjdump --dump-resource-usage /output/train/speed/build/*.so" in text:
            errors.append(
                f"{rel}: forbidden multi-file/wrong-glob `cuobjdump --dump-resource-usage /output/train/speed/build/*.so` "
                "(must invoke `cuobjdump -res-usage` once per `.so` under `/output/train/speed/build/*/*.so`)"
            )
        if "bayes gear status a2jm6r9klmpu" in text:
            errors.append(
                f"{rel}: invalid `bayes gear status a2jm6r9klmpu` (`bayes gear status` takes no positional job ID; "
                "use `bayes gear info a2jm6r9klmpu` or `bayes gear status`)"
            )
    return errors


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
        failures.append(f"[1/7] git diff --check failed:\n{msg}")
        print("[1/7 FAIL] git diff --check")
    else:
        print("[1/7 PASS] git diff --check")

    # 2. py_compile on modified repo files + drivers
    driver_paths = [Path(d).resolve() for d in args.drivers]
    missing_drivers = [d for d in driver_paths if not d.is_file()]
    for md in missing_drivers:
        failures.append(f"[2/7] Missing --drivers file: {md}")

    compile_targets = list(dict.fromkeys(_git_modified_py_files(repo_root) + [d for d in driver_paths if d.is_file()]))
    compile_errs: list[str] = []
    for p in compile_targets:
        try:
            py_compile.compile(str(p), doraise=True)
        except py_compile.PyCompileError as exc:
            compile_errs.append(f"{p}: {exc.msg}")
    if compile_errs or missing_drivers:
        failures.extend(f"[2/7] py_compile error: {e}" for e in compile_errs)
        print(f"[2/7 FAIL] py_compile ({len(compile_targets)} files, {len(compile_errs) + len(missing_drivers)} errors)")
    else:
        print(f"[2/7 PASS] py_compile ({len(compile_targets)} files)")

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
        failures.extend(f"[3/7] driver/embedded AST error: {e}" for e in ast_errs)
        print(f"[3/7 FAIL] driver + embedded AST lint ({len(driver_paths)} drivers, {embedded_checked} embedded scripts, {len(ast_errs)} errors)")
    else:
        print(f"[3/7 PASS] driver + embedded AST lint ({len(driver_paths)} drivers, {embedded_checked} embedded scripts)")

    # 4. FLA overlay <-> bundled fla/ cmp -s check
    mirror_checked, mirror_errs = _check_fla_mirrors(repo_root)
    if mirror_errs:
        failures.extend(f"[4/7] {e}" for e in mirror_errs)
        print(f"[4/7 FAIL] FLA mirror cmp -s ({len(mirror_errs)} mismatches)")
    else:
        print(f"[4/7 PASS] FLA mirror cmp -s ({len(mirror_checked)} modified pairs verified)")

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
        failures.append(f"[5/7] colab_profile_gdn2_landmark.py --dry-run-check failed (rc={r_dry.returncode}):\n{(r_dry.stdout + r_dry.stderr).strip()}")
        print("[5/7 FAIL] colab_profile_gdn2_landmark.py --dry-run-check")
    else:
        last_line = [ln for ln in r_dry.stdout.splitlines() if ln.strip()][-1] if r_dry.stdout.strip() else "ok"
        print(f"[5/7 PASS] colab_profile_gdn2_landmark.py --dry-run-check | {last_line}")

    # 6. Unified local CPU + contract pytest suite
    if args.skip_gate0:
        print("[6/7 SKIP] unified CPU + contract pytest (--skip-gate0)")
    else:
        torch_py, torch_ver = _find_torch_python(repo_root)
        if torch_py is None:
            failures.append("[6/7] No local Python interpreter with `import torch` found for unified CPU+contract pytest (install torch or pass --skip-gate0).")
            print("[6/7 FAIL] unified CPU + contract pytest (torch not found)")
        else:
            pytest_cmd = _resolve_pytest_cmd(torch_py)
            if pytest_cmd is None:
                failures.append(
                    f"[6/7] Found torch under {torch_py} (torch={torch_ver}) but neither `pytest` nor `uv` is available."
                )
                print(f"[6/7 FAIL] unified CPU + contract pytest (pytest/uv not found for {torch_py})")
            else:
                r_g0 = subprocess.run(
                    [*pytest_cmd, "-m", "cpu or contract", "-q"],
                    cwd=str(repo_root),
                    env=sub_env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if r_g0.returncode != 0:
                    failures.append(
                        f"[6/7] Unified CPU+contract pytest failed under {torch_py} "
                        f"(torch={torch_ver}, rc={r_g0.returncode}):\n"
                        f"{(r_g0.stdout + r_g0.stderr).strip()}"
                    )
                    print(f"[6/7 FAIL] unified CPU + contract pytest ({torch_py}, torch={torch_ver})")
                else:
                    summary_lines = [ln.strip() for ln in r_g0.stdout.splitlines() if ln.strip()]
                    tag = summary_lines[-1] if summary_lines else "PASS"
                    print(f"[6/7 PASS] unified CPU + contract pytest ({torch_py}, torch={torch_ver}) | {tag}")

    # 7. Zero-hardcode kernel discipline + CUDA static safety + OpenBayes R1 discipline checks
    step7_errs: list[str] = []
    step7_notes: list[str] = []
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
            step7_errs.append(
                f"kernel-discipline audit failed (rc={r_disc.returncode}):\n"
                f"{(r_disc.stdout + r_disc.stderr).strip()}"
            )
        else:
            last_line = [ln for ln in r_disc.stdout.splitlines() if ln.strip()][-1] if r_disc.stdout.strip() else "PASS"
            step7_notes.append(last_line)

    cuda_scanned, cuda_errs = _check_cuda_static_safety(repo_root)
    if cuda_errs:
        step7_errs.extend(cuda_errs)
    else:
        step7_notes.append(f"cuda-static={cuda_scanned} files")

    r1_errs = _check_openbayes_r1_discipline(repo_root)
    if r1_errs:
        step7_errs.extend(r1_errs)
    else:
        step7_notes.append("openbayes-r1=ok")

    if step7_errs:
        failures.extend(f"[7/7] {e}" for e in step7_errs)
        print(f"[7/7 FAIL] kernel-discipline + CUDA static + R1 audit ({len(step7_errs)} errors)")
    else:
        print(f"[7/7 PASS] kernel-discipline + CUDA static + R1 audit | {' | '.join(step7_notes)}")

    if failures:
        print("\n=== PREFLIGHT FAILURES ===", file=sys.stderr)
        for item in failures:
            print(item, file=sys.stderr)
        return 1

    print("\n[preflight] ALL CHECKS GREEN — safe to upload / run remote GPU.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
