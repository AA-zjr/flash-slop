"""L0 Static Architecture, Mirror Sync, Env Registry & CUDA Safety Contracts.

100% pure Python (zero torch/CUDA dependency) so every contract runs locally
under both torch-free and CPU-torch Python environments.
"""

from __future__ import annotations

import ast
import filecmp
from pathlib import Path
import py_compile
import re
import subprocess
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent

# Active non-legacy speed/ subpackages audited strictly by kernel-discipline.
_ACTIVE_DISCIPLINE_PACKAGES: tuple[str, ...] = (
    "speed/gdn2",
    "speed/overlays",
    "speed/model",
    "speed/mla",
    "speed/fp8",
    "speed/optim",
    "speed/loss",
    "speed/rmsnorm",
    "speed/runtime",
)

# Legacy FLA 0.5.1 KDA SM120 overlay modules that predate bundled FLA 0.6.0.
# Tracked explicitly in a strict xfail contract so active GDN-2/common/gla
# overlays remain 100% byte-identical while legacy drift stays visible.
_LEGACY_KDA_OVERLAY_RELS: frozenset[str] = frozenset({
    "ops/kda/chunk.py",
    "ops/kda/chunk_intra.py",
    "ops/kda/chunk_intra_gluon.py",
    "ops/kda/wy_fast.py",
    "ops/kda/backends/tilelang/chunk_bwd_dqkg.py",
})


def _git_modified_overlay_rels(repo_root: Path) -> set[str]:
    prefix = "speed/overlays/fla/fla/"
    proc = subprocess.run(
        ["git", "-C", str(repo_root), "status", "--porcelain", "-uall"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return set()
    out: set[str] = set()
    for line in proc.stdout.splitlines():
        if len(line) < 4 or "D" in line[:2]:
            continue
        rel = line[3:].strip()
        if " -> " in rel:
            rel = rel.split(" -> ", 1)[1].strip()
        if rel.startswith(prefix) and rel.endswith(".py"):
            sub = rel[len(prefix):]
            if not sub.endswith("__init__.py"):
                out.add(sub)
    return out


def check_fla_overlay_mirrors(
    overlay_root: Path,
    fla_root: Path,
    *,
    include_legacy_kda: bool = False,
    extra_required_rels: set[str] | None = None,
) -> tuple[list[str], list[str]]:
    """Verify non-__init__ overlay files match bundled fla/fla mirrors byte-for-byte.

    Returns ``(checked_rels, errors)``.
    """
    assert overlay_root.is_dir(), f"Missing overlay root: {overlay_root}"
    assert fla_root.is_dir(), f"Missing bundled fla root: {fla_root}"

    checked: list[str] = []
    errors: list[str] = []
    extra = extra_required_rels or set()

    for ov_path in sorted(overlay_root.rglob("*.py")):
        if "__pycache__" in ov_path.parts:
            continue
        rel = ov_path.relative_to(overlay_root).as_posix()
        if ov_path.name == "__init__.py":
            # Thin overlay __init__.py shims must extend __path__ to bundled fla/.
            text = ov_path.read_text(encoding="utf-8")
            if "__path__" not in text or "_bundled" not in text:
                errors.append(
                    f"Overlay package shim missing __path__/_bundled forwarding: {rel}"
                )
            continue

        if (not include_legacy_kda) and (rel in _LEGACY_KDA_OVERLAY_RELS) and (rel not in extra):
            continue

        fl_path = fla_root / rel
        checked.append(rel)
        if not fl_path.is_file():
            errors.append(f"Missing mirror in fla/fla: {rel}")
            continue
        if not filecmp.cmp(str(ov_path), str(fl_path), shallow=False):
            errors.append(f"Byte mismatch between speed/overlays/fla/fla/{rel} and fla/fla/{rel}")

    return checked, errors


def parse_bootstrap_registries(bootstrap_path: Path) -> tuple[set[str], set[str]]:
    """Extract exact string keys of `fixed` dict and `caller_overrides` set via AST."""
    tree = ast.parse(bootstrap_path.read_text(encoding="utf-8"), filename=str(bootstrap_path))
    fixed_keys: set[str] | None = None
    override_keys: set[str] | None = None

    for node in ast.walk(tree):
        if (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == "fixed"
            and isinstance(node.value, ast.Dict)
        ):
            fixed_keys = {
                k.value
                for k in node.value.keys
                if isinstance(k, ast.Constant) and isinstance(k.value, str)
            }
        elif (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == "caller_overrides"
            and isinstance(node.value, ast.Set)
        ):
            override_keys = {
                e.value
                for e in node.value.elts
                if isinstance(e, ast.Constant) and isinstance(e.value, str)
            }

    if fixed_keys is None or override_keys is None:
        raise AssertionError(
            f"Failed to locate fixed dict / caller_overrides set in {bootstrap_path}"
        )
    return fixed_keys, override_keys


def scan_intracard_cp_env_refs(speed_root: Path) -> dict[str, set[str]]:
    """Scan all Python files under `speed/` (excluding bootstrap.py) for GDN2_*INTRACARD_CP* flags."""
    env_pat = re.compile(r'["\'](GDN2_(?:REQUIRE_)?INTRACARD_CP[A-Z0-9_]*)["\']')
    refs: dict[str, set[str]] = {}
    for py_file in sorted(speed_root.rglob("*.py")):
        if "__pycache__" in py_file.parts:
            continue
        rel = py_file.relative_to(speed_root).as_posix()
        if rel == "runtime/bootstrap.py":
            continue
        text = py_file.read_text(encoding="utf-8")
        for m in env_pat.finditer(text):
            refs.setdefault(m.group(1), set()).add(f"speed/{rel}")
    return refs


def check_intracard_cp_cuda_static_contracts(
    cuda_src_dir: Path,
    py_wrapper_path: Path,
    *,
    strict_all_shared: bool = False,
) -> list[str]:
    """Static safety contract checks for speed/src/gdn2_intracard_cp CUDA & pybind code."""
    errors: list[str] = []
    cu_files = sorted(cuda_src_dir.glob("*.cu"))
    if not cu_files:
        return [f"No .cu files found under {cuda_src_dir}"]

    # 1. __shared__ alignas(16) check
    shared_decl_re = re.compile(r"\b__shared__\b[^;]*\[[^\]]+\]\s*;")
    for cu_path in cu_files:
        lines = cu_path.read_text(encoding="utf-8").splitlines()
        for lineno, raw_line in enumerate(lines, start=1):
            code_line = raw_line.split("//", 1)[0]
            if not shared_decl_re.search(code_line):
                continue
            is_tile_buf = (
                cu_path.name != "gdn2_cp_plan.cu"
                or "__nv_bfloat16" in code_line
                or "s_" in code_line
            )
            if (strict_all_shared or is_tile_buf) and "alignas(16)" not in code_line:
                errors.append(
                    f"{cu_path.name}:{lineno}: __shared__ array missing alignas(16): {code_line.strip()}"
                )

    # 2. Heavy 8-warp fused kernels (launched with kFusedThreadsPerBlock) must carry __launch_bounds__
    prepare_cu = (cuda_src_dir / "gdn2_cp_prepare.cu").read_text(encoding="utf-8")
    fused_launches = set(re.findall(r"(\w+)\s*(?:<[^>]+>)?\s*<<<\s*[^,]+,\s*block_fused", prepare_cu))
    if not fused_launches:
        errors.append("Expected at least one 8-warp fused kernel launched with block_fused")
    for kname in sorted(fused_launches):
        decl_pat = re.compile(
            rf"__global__\s+void\s+__launch_bounds__\s*\(\s*kFusedThreadsPerBlock\b[^)]*\)\s+{re.escape(kname)}\b"
        )
        if not decl_pat.search(prepare_cu):
            errors.append(
                f"8-warp fused kernel {kname!r} missing __launch_bounds__(kFusedThreadsPerBlock, ...)"
            )

    # 3. C++ pybind exports match Python wrapper calls (names, kwarg names, arg count)
    cpp_path = cuda_src_dir / "gdn2_intracard_cp.cpp"
    hdr_path = cuda_src_dir / "gdn2_intracard_cp.h"
    cpp_text = cpp_path.read_text(encoding="utf-8")
    hdr_text = hdr_path.read_text(encoding="utf-8")

    pybind_start = cpp_text.find("PYBIND11_MODULE(")
    if pybind_start < 0:
        errors.append(f"Missing PYBIND11_MODULE block in {cpp_path.name}")
        return errors
    pybind_block = cpp_text[pybind_start:]

    # Parse every m.def(...) call in PYBIND11_MODULE
    exports: dict[str, dict[str, object]] = {}
    for m in re.finditer(r'm\.def\s*\(\s*"([^"]+)"\s*,\s*&([A-Za-z0-9_]+)(.*?)\)\s*;', pybind_block, re.S):
        exp_name, cpp_fn, rest = m.group(1), m.group(2), m.group(3)
        py_args = re.findall(r'py::arg\(\s*"([^"]+)"\s*\)', rest)
        # Count total params & defaults from header declaration
        fn_pat = re.compile(rf"\b{re.escape(cpp_fn)}\s*\(([^)]*)\)", re.S)
        fn_m = fn_pat.search(hdr_text) or fn_pat.search(cpp_text)
        min_args = 0
        max_args = 0
        if fn_m:
            params = [p.strip() for p in fn_m.group(1).split(",") if p.strip()]
            max_args = len(params)
            n_defaults = sum(1 for p in params if "=" in p)
            min_args = max_args - n_defaults
        exports[exp_name] = {
            "cpp_fn": cpp_fn,
            "py_args": set(py_args),
            "min_args": min_args,
            "max_args": max_args,
        }

    expected_exports = {"plan", "prepare_fwd", "prepare_bwd", "prepare_m_only", "merge_only"}
    missing_exp = sorted(expected_exports - set(exports))
    if missing_exp:
        errors.append(f"Missing expected PYBIND11_MODULE exports in {cpp_path.name}: {missing_exp}")

    # Parse Python wrapper calls `ext.<method>(...)` via AST
    py_tree = ast.parse(py_wrapper_path.read_text(encoding="utf-8"), filename=str(py_wrapper_path))
    py_calls_found = 0
    for node in ast.walk(py_tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "ext"
        ):
            py_calls_found += 1
            meth = node.func.attr
            if meth not in exports:
                errors.append(
                    f"{py_wrapper_path.name}:{node.lineno}: calls ext.{meth}(), "
                    f"which is not exported in {cpp_path.name} ({sorted(exports)})"
                )
                continue
            spec = exports[meth]
            total_passed = len(node.args) + len(node.keywords)
            min_a = int(spec["min_args"])  # type: ignore[arg-type]
            max_a = int(spec["max_args"])  # type: ignore[arg-type]
            if not (min_a <= total_passed <= max_a):
                errors.append(
                    f"{py_wrapper_path.name}:{node.lineno}: ext.{meth}() passed {total_passed} args, "
                    f"C++ {spec['cpp_fn']} expects [{min_a}, {max_a}]"
                )
            py_args_set = spec["py_args"]
            assert isinstance(py_args_set, set)
            for kw in node.keywords:
                if kw.arg is not None and kw.arg not in py_args_set:
                    errors.append(
                        f"{py_wrapper_path.name}:{node.lineno}: ext.{meth}() passes unknown kwarg "
                        f"{kw.arg!r} not in py::arg list {sorted(py_args_set)}"
                    )

    if py_calls_found < 2:
        errors.append(
            f"Expected >= 2 ext.<method>() calls in {py_wrapper_path.name}, found {py_calls_found}"
        )

    return errors


@pytest.mark.contract
@pytest.mark.cpu
def test_no_hardcode_kernel_discipline_audit() -> None:
    """Zero errors/warnings on changed files and all active production speed/ packages."""
    script = (
        REPO_ROOT
        / ".agents/skills/no-hardcode-kernel-discipline/scripts/audit_hardcode_and_antipatterns.py"
    )
    assert script.is_file(), f"Missing kernel discipline audit script: {script}"

    proc_changed = subprocess.run(
        [sys.executable, str(script), "--changed", "--repo-root", str(REPO_ROOT)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_changed.returncode == 0, (
        f"Kernel discipline violations on changed files:\n{proc_changed.stdout}\n{proc_changed.stderr}"
    )

    targets = [str(REPO_ROOT / pkg) for pkg in _ACTIVE_DISCIPLINE_PACKAGES if (REPO_ROOT / pkg).exists()]
    assert len(targets) > 0
    proc_active = subprocess.run(
        [sys.executable, str(script), *targets],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_active.returncode == 0, (
        f"Kernel discipline violations in active speed/ packages:\n{proc_active.stdout}\n{proc_active.stderr}"
    )


@pytest.mark.contract
@pytest.mark.cpu
@pytest.mark.xfail(
    strict=True,
    reason=(
        "Known P1 production finding: speed/kda/native.py:402 hardcodes "
        "output_final_state=True inside forward_logical_chunk without plumbing output_final_state"
    ),
)
def test_legacy_kda_kernel_discipline_audit() -> None:
    script = (
        REPO_ROOT
        / ".agents/skills/no-hardcode-kernel-discipline/scripts/audit_hardcode_and_antipatterns.py"
    )
    proc = subprocess.run(
        [sys.executable, str(script), str(REPO_ROOT / "speed" / "kda")],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Legacy KDA discipline violations:\n{proc.stdout}\n{proc.stderr}"


@pytest.mark.contract
@pytest.mark.cpu
def test_speed_overlays_compile_cleanly() -> None:
    overlay_root = REPO_ROOT / "speed" / "overlays" / "fla"
    py_files = sorted(p for p in overlay_root.rglob("*.py") if "__pycache__" not in str(p))
    assert len(py_files) > 0
    for p in py_files:
        py_compile.compile(str(p), doraise=True)


@pytest.mark.contract
@pytest.mark.cpu
def test_speed_overlay_fla_mirrors_byte_identical() -> None:
    """Every active mirrored file in speed/overlays/fla/fla/** matches fla/fla/** byte-for-byte."""
    overlay_root = REPO_ROOT / "speed" / "overlays" / "fla" / "fla"
    fla_root = REPO_ROOT / "fla" / "fla"
    if not fla_root.is_dir():
        pytest.skip("Bundled fla/fla directory absent in this checkout")

    modified_rels = _git_modified_overlay_rels(REPO_ROOT)
    checked, errors = check_fla_overlay_mirrors(
        overlay_root,
        fla_root,
        include_legacy_kda=False,
        extra_required_rels=modified_rels,
    )
    assert len(checked) >= 10, f"Expected >= 10 mirrored overlay files, checked only {checked}"
    # Sanity-check critical GDN-2 + Intra-Card CP files were verified
    for must_have in (
        "ops/common/chunk_delta_h.py",
        "ops/gdn2/chunk_fwd.py",
        "ops/gdn2/chunk_bwd.py",
        "ops/gdn2/chunk_intra.py",
        "ops/gdn2/wy_fast.py",
        "ops/gdn2/wy_intra_gate_tilelang.py",
    ):
        assert must_have in checked, f"Critical overlay mirror was not verified: {must_have}"
    assert not errors, "FLA overlay <-> fla/fla mirror contract violations:\n" + "\n".join(errors)


@pytest.mark.contract
@pytest.mark.cpu
@pytest.mark.xfail(
    strict=True,
    reason=(
        "Known drift: 5 legacy FLA 0.5.1 KDA overlay files "
        "(ops/kda/{chunk,chunk_intra,chunk_intra_gluon,wy_fast}.py & backends/tilelang/chunk_bwd_dqkg.py) "
        "diverge from bundled FLA 0.6.0 fla/fla/"
    ),
)
def test_legacy_kda_overlay_fla_mirrors_byte_identical() -> None:
    overlay_root = REPO_ROOT / "speed" / "overlays" / "fla" / "fla"
    fla_root = REPO_ROOT / "fla" / "fla"
    if not fla_root.is_dir():
        pytest.skip("Bundled fla/fla directory absent in this checkout")
    _checked, errors = check_fla_overlay_mirrors(overlay_root, fla_root, include_legacy_kda=True)
    assert not errors, "Legacy KDA overlay drift:\n" + "\n".join(errors)


@pytest.mark.contract
@pytest.mark.cpu
def test_gdn2_intracard_cp_env_vars_dual_registered_in_bootstrap() -> None:
    """Every GDN2_*INTRACARD_CP* env var referenced in speed/ is dual-registered in bootstrap.py."""
    speed_root = REPO_ROOT / "speed"
    bootstrap_path = speed_root / "runtime" / "bootstrap.py"

    referenced = scan_intracard_cp_env_refs(speed_root)
    assert len(referenced) >= 11, f"Too few INTRACARD_CP env vars discovered: {sorted(referenced)}"
    for required_flag in (
        "GDN2_INTRACARD_CP",
        "GDN2_REQUIRE_INTRACARD_CP",
        "GDN2_INTRACARD_CP_STAGE3_WARPS",
        "GDN2_INTRACARD_CP_STAGE3_STAGES",
        "GDN2_INTRACARD_CP_PTXAS_VERBOSE",
        "GDN2_INTRACARD_CP_BUILD_VERBOSE",
    ):
        assert required_flag in referenced, f"Expected env flag not discovered in speed/: {required_flag}"

    fixed_keys, override_keys = parse_bootstrap_registries(bootstrap_path)
    missing_fixed = sorted(f for f in referenced if f not in fixed_keys)
    missing_overrides = sorted(f for f in referenced if f not in override_keys)
    assert not missing_fixed, (
        f"Unregistered INTRACARD_CP env vars in bootstrap.py fixed dict: {missing_fixed} "
        f"(sources={ {f: sorted(referenced[f]) for f in missing_fixed} })"
    )
    assert not missing_overrides, (
        f"Unregistered INTRACARD_CP env vars in bootstrap.py caller_overrides: {missing_overrides} "
        f"(sources={ {f: sorted(referenced[f]) for f in missing_overrides} })"
    )

    # Bidirectional check: catch typoed / orphaned INTRACARD_CP entries inside bootstrap.py
    cp_re = re.compile(r"^GDN2_(?:REQUIRE_)?INTRACARD_CP[A-Z0-9_]*$")
    boot_fixed_cp = {k for k in fixed_keys if cp_re.match(k)}
    boot_over_cp = {k for k in override_keys if cp_re.match(k)}
    assert boot_fixed_cp == boot_over_cp == set(referenced.keys()), (
        f"Bidirectional bootstrap.py mismatch: referenced={sorted(referenced)}, "
        f"fixed={sorted(boot_fixed_cp)}, overrides={sorted(boot_over_cp)}"
    )
    fixed_vals_cp = _parse_bootstrap_fixed_values(bootstrap_path)
    assert fixed_vals_cp.get("GDN2_INTRACARD_CP") == "1"
    assert fixed_vals_cp.get("GDN2_INTRACARD_CP_PARTITIONS") == "auto"
    assert fixed_vals_cp.get("GDN2_INTRACARD_CP_BUILD_DIR") == ""


@pytest.mark.contract
@pytest.mark.cpu
def test_gdn2_intracard_cp_cuda_static_safety_contracts() -> None:
    """Verify alignas(16) on CUDA tile __shared__ arrays, __launch_bounds__, and pybind ABI match."""
    cuda_src_dir = REPO_ROOT / "speed" / "src" / "gdn2_intracard_cp"
    py_wrapper_path = REPO_ROOT / "speed" / "gdn2" / "cuda_intracard_cp.py"
    errors = check_intracard_cp_cuda_static_contracts(
        cuda_src_dir,
        py_wrapper_path,
        strict_all_shared=False,
    )
    assert not errors, "CUDA static safety contract violations:\n" + "\n".join(errors)


@pytest.mark.contract
@pytest.mark.cpu
def test_gdn2_intracard_cp_cuda_all_shared_strict_alignas16() -> None:
    """Every __shared__ array across all CUDA sources MUST satisfy alignas(16), and
    gdn2_cp_plan.cu MUST remain zero-__shared__ / zero-__syncthreads() (warp-shuffle planner).
    """
    cuda_src_dir = REPO_ROOT / "speed" / "src" / "gdn2_intracard_cp"
    py_wrapper_path = REPO_ROOT / "speed" / "gdn2" / "cuda_intracard_cp.py"
    errors = check_intracard_cp_cuda_static_contracts(
        cuda_src_dir,
        py_wrapper_path,
        strict_all_shared=True,
    )
    assert not errors, "Strict CUDA __shared__ alignas(16) violations:\n" + "\n".join(errors)

    # Verify gdn2_cp_plan.cu has zero __shared__ arrays and zero __syncthreads() calls.
    plan_cu = cuda_src_dir / "gdn2_cp_plan.cu"
    plan_code = "\n".join(
        line.split("//", 1)[0] for line in plan_cu.read_text(encoding="utf-8").splitlines()
    )
    assert "__shared__" not in plan_code, (
        "gdn2_cp_plan.cu must use pure warp shuffles with zero __shared__ declarations"
    )
    assert "__syncthreads" not in plan_code, (
        "gdn2_cp_plan.cu must use pure warp shuffles with zero __syncthreads() barriers"
    )

    # Anti-tautology sanity check: verify aligned __shared__ arrays were actually scanned.
    shared_decl_re = re.compile(r"\balignas\s*\(\s*16\s*\)\s+__shared__\b[^;]*\[[^\]]+\]\s*;")
    total_aligned = sum(
        len(shared_decl_re.findall("\n".join(ln.split("//", 1)[0] for ln in p.read_text(encoding="utf-8").splitlines())))
        for p in sorted(cuda_src_dir.glob("*.cu"))
    )
    assert total_aligned >= 10, f"Expected >= 10 alignas(16) __shared__ arrays across *.cu, found {total_aligned}"


def _parse_bootstrap_fixed_values(bootstrap_path: Path) -> dict[str, str]:
    """Extract literal key -> value entries from `fixed: dict[str, str]` in bootstrap.py."""
    tree = ast.parse(bootstrap_path.read_text(encoding="utf-8"), filename=str(bootstrap_path))
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == "fixed"
            and isinstance(node.value, ast.Dict)
        ):
            out: dict[str, str] = {}
            for k, v in zip(node.value.keys, node.value.values):
                if isinstance(k, ast.Constant) and isinstance(k.value, str):
                    if isinstance(v, ast.Constant) and isinstance(v.value, str):
                        out[k.value] = v.value
            return out
    raise AssertionError(f"Failed to locate fixed dict in {bootstrap_path}")


@pytest.mark.contract
@pytest.mark.cpu
def test_p0_p1_env_flags_dual_registered_in_bootstrap() -> None:
    """Verify P0-1/P0-2/P1-2 env flags are registered in BOTH fixed and caller_overrides."""
    bootstrap_path = REPO_ROOT / "speed" / "runtime" / "bootstrap.py"
    fixed_keys, override_keys = parse_bootstrap_registries(bootstrap_path)
    fixed_vals = _parse_bootstrap_fixed_values(bootstrap_path)

    required_dual = {
        "LOSS_BACKEND": "fused_chunked",
        "CUTCE_ALLOW_LEGACY_OVERLAY": "0",
        "GDN2_REQUIRE_FUSED_DQKV_FP8_E5M2": "0",
        "GDN2_INTRACARD_CP_REUSE_REPLAY": "1",
    }
    for flag, expected_default in required_dual.items():
        assert flag in fixed_keys, f"{flag} missing from bootstrap.py fixed dict"
        assert flag in override_keys, f"{flag} missing from bootstrap.py caller_overrides set"
        assert fixed_vals.get(flag) == expected_default, (
            f"bootstrap.py fixed[{flag!r}]={fixed_vals.get(flag)!r}, expected {expected_default!r}"
        )


@pytest.mark.contract
@pytest.mark.cpu
def test_gdn2_outer_ckpt_dqkv_fp8_arming_static_contract() -> None:
    """P0-2 L0 contract: speed/fp8/modules.py must NEVER block dqkv_fp8_box arming with
    _is_outer_ckpt_orig_fwd() and must wire fallback counters + fail-closed env check.
    """
    modules_path = REPO_ROOT / "speed" / "fp8" / "modules.py"
    modules_src = modules_path.read_text(encoding="utf-8")
    tree = ast.parse(modules_src, filename=str(modules_path))

    apply_fn: ast.FunctionDef | None = None
    bwd_fn: ast.FunctionDef | None = None
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "te_fused_gdn2_frontend_apply":
            apply_fn = node
        elif isinstance(node, ast.ClassDef) and node.name == "_FusedGDN2SplitTEFrontendFunc":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "backward":
                    bwd_fn = item

    assert apply_fn is not None, "Missing te_fused_gdn2_frontend_apply in speed/fp8/modules.py"
    assert bwd_fn is not None, "Missing _FusedGDN2SplitTEFrontendFunc.backward in speed/fp8/modules.py"

    # 1. te_fused_gdn2_frontend_apply MUST NOT call _is_outer_ckpt_orig_fwd() (AST check ignores comments!)
    called_in_apply: set[str] = set()
    subscript_keys_in_apply: set[str] = set()
    for node in ast.walk(apply_fn):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                called_in_apply.add(node.func.id)
            elif isinstance(node.func, ast.Attribute):
                called_in_apply.add(node.func.attr)
        elif (
            isinstance(node, ast.Subscript)
            and isinstance(node.value, ast.Name)
            and node.value.id == "dqkv_fp8_box"
            and isinstance(node.slice, ast.Constant)
            and isinstance(node.slice.value, str)
        ):
            subscript_keys_in_apply.add(node.slice.value)

    assert "_is_outer_ckpt_orig_fwd" not in called_in_apply, (
        "Regression: te_fused_gdn2_frontend_apply calls _is_outer_ckpt_orig_fwd(), which "
        "disarms dqkv_fp8_box under non-reentrant outer checkpointing!"
    )
    for req_key in ("quantizer", "need_wgrad", "quantized_grad"):
        assert req_key in subscript_keys_in_apply, (
            f"te_fused_gdn2_frontend_apply must populate dqkv_fp8_box[{req_key!r}]"
        )

    # 2. _FusedGDN2SplitTEFrontendFunc.backward MUST wire hit/fallback counters + REQUIRE fail-closed raise
    bwd_str_consts: set[str] = set()
    bwd_called: set[str] = set()
    bwd_raises_runtime_err = False
    for node in ast.walk(bwd_fn):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            bwd_str_consts.add(node.value)
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                bwd_called.add(node.func.id)
            elif isinstance(node.func, ast.Attribute):
                bwd_called.add(node.func.attr)
        elif isinstance(node, ast.Raise) and isinstance(node.exc, ast.Call):
            if isinstance(node.exc.func, ast.Name) and node.exc.func.id == "RuntimeError":
                bwd_raises_runtime_err = True

    assert "gdn2_dqkv_fp8_e5m2_hits" in bwd_str_consts, (
        "_FusedGDN2SplitTEFrontendFunc.backward missing gdn2_dqkv_fp8_e5m2_hits counter"
    )
    assert "gdn2_dqkv_fp8_e5m2_fallback_hits" in bwd_str_consts, (
        "_FusedGDN2SplitTEFrontendFunc.backward missing gdn2_dqkv_fp8_e5m2_fallback_hits counter"
    )
    assert "GDN2_REQUIRE_FUSED_DQKV_FP8_E5M2" in bwd_str_consts, (
        "_FusedGDN2SplitTEFrontendFunc.backward missing GDN2_REQUIRE_FUSED_DQKV_FP8_E5M2 fail-closed check"
    )
    assert "record_wave23_fallback" in bwd_called, (
        "_FusedGDN2SplitTEFrontendFunc.backward must call record_wave23_fallback on missing E5M2 box"
    )
    assert bwd_raises_runtime_err, (
        "_FusedGDN2SplitTEFrontendFunc.backward must raise RuntimeError when GDN2_REQUIRE_FUSED_DQKV_FP8_E5M2=1"
    )

    # 3. Verify compressed_mlp.py stats dictionary registers both counters
    cmlp_path = REPO_ROOT / "speed" / "fp8" / "compressed_mlp.py"
    cmlp_tree = ast.parse(cmlp_path.read_text(encoding="utf-8"), filename=str(cmlp_path))
    wave23_keys: set[str] | None = None
    for node in ast.walk(cmlp_tree):
        if (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == "_WAVE23_FP8_STATS"
            and isinstance(node.value, ast.Dict)
        ):
            wave23_keys = {
                k.value for k in node.value.keys if isinstance(k, ast.Constant) and isinstance(k.value, str)
            }
            break
    assert wave23_keys is not None, "Missing _WAVE23_FP8_STATS in speed/fp8/compressed_mlp.py"
    assert "gdn2_dqkv_fp8_e5m2_hits" in wave23_keys
    assert "gdn2_dqkv_fp8_e5m2_fallback_hits" in wave23_keys


def scan_gdn2_cuda_env_refs(speed_root: Path) -> dict[str, set[str]]:
    """Scan all Python files under `speed/` (excluding bootstrap.py) for GDN2_(REQUIRE_)?CUDA_* flags."""
    env_pat = re.compile(r'["\'](GDN2_(?:REQUIRE_)?CUDA_[A-Z0-9_]+)["\']')
    refs: dict[str, set[str]] = {}
    for py_file in sorted(speed_root.rglob("*.py")):
        if "__pycache__" in py_file.parts:
            continue
        rel = py_file.relative_to(speed_root).as_posix()
        if rel == "runtime/bootstrap.py":
            continue
        text = py_file.read_text(encoding="utf-8")
        for m in env_pat.finditer(text):
            refs.setdefault(m.group(1), set()).add(f"speed/{rel}")
    return refs


def _strip_cpp_comments(src: str) -> str:
    """Remove // and /* */ comments while preserving newlines for line numbering."""
    def _repl(match: re.Match[str]) -> str:
        text = match.group(0)
        return "\n" * text.count("\n")

    return re.sub(r"//[^\n]*|/\*.*?\*/", _repl, src, flags=re.S)


def check_gdn2_cuda_static_contracts(
    cuda_src_dir: Path,
    py_wrapper_path: Path,
) -> list[str]:
    """Static safety & pybind ABI contract checks for Phase 1 pure CUDA `speed/src/gdn2_cuda/`."""
    errors: list[str] = []
    if not cuda_src_dir.is_dir():
        return [f"Missing CUDA source directory: {cuda_src_dir}"]

    cu_cuh_files = sorted([*cuda_src_dir.glob("*.cu"), *cuda_src_dir.glob("*.cuh")])
    all_cpp_files = sorted([*cu_cuh_files, *cuda_src_dir.glob("*.cpp")])
    if not cu_cuh_files:
        return [f"No .cu/.cuh files found under {cuda_src_dir}"]

    # 1. Every __shared__ declaration across *.{cu,cuh} MUST use alignas(16).
    total_aligned_shared = 0
    for src_path in cu_cuh_files:
        stripped = _strip_cpp_comments(src_path.read_text(encoding="utf-8"))
        for lineno, code_line in enumerate(stripped.splitlines(), start=1):
            if re.search(r"\b__shared__\b", code_line):
                if not re.search(r"\balignas\s*\(\s*16\s*\)", code_line):
                    errors.append(
                        f"{src_path.name}:{lineno}: __shared__ declaration missing alignas(16): "
                        f"{code_line.strip()}"
                    )
                else:
                    total_aligned_shared += 1

    if total_aligned_shared < 6:
        errors.append(
            f"Anti-tautology failure: expected >= 6 alignas(16) __shared__ declarations across "
            f"{cuda_src_dir}, found {total_aligned_shared}"
        )

    # 2. Zero cudaDeviceSynchronize calls anywhere in speed/src/gdn2_cuda/*.{cu,cuh,cpp}.
    for src_path in all_cpp_files:
        stripped = _strip_cpp_comments(src_path.read_text(encoding="utf-8"))
        for lineno, code_line in enumerate(stripped.splitlines(), start=1):
            if re.search(r"\bcudaDeviceSynchronize\b", code_line):
                errors.append(
                    f"{src_path.name}:{lineno}: forbidden cudaDeviceSynchronize() call in kernel extension"
                )

    # 3. Every __global__ kernel in *.cu must carry __launch_bounds__.
    global_count = 0
    for cu_path in sorted(cuda_src_dir.glob("*.cu")):
        stripped = _strip_cpp_comments(cu_path.read_text(encoding="utf-8"))
        for m in re.finditer(r"__global__\s+([^{;]+)\{", stripped, flags=re.S):
            global_count += 1
            sig = " ".join(m.group(1).split())
            if "__launch_bounds__" not in sig:
                errors.append(f"{cu_path.name}: __global__ kernel missing __launch_bounds__: {sig[:120]}")
    if global_count < 9:
        errors.append(f"Expected >= 9 __global__ kernels in {cuda_src_dir}, found {global_count}")

    # 3b. Any .cu using `extern __shared__` MUST call cudaFuncSetAttribute(..., cudaFuncAttributeMaxDynamicSharedMemorySize, ...)
    for cu_path in sorted(cuda_src_dir.glob("*.cu")):
        stripped = _strip_cpp_comments(cu_path.read_text(encoding="utf-8"))
        if re.search(r"\bextern\s+__shared__\b", stripped):
            if (
                "cudaFuncSetAttribute" not in stripped
                or "cudaFuncAttributeMaxDynamicSharedMemorySize" not in stripped
            ):
                errors.append(
                    f"{cu_path.name}: uses extern __shared__ without cudaFuncSetAttribute(..., cudaFuncAttributeMaxDynamicSharedMemorySize, ...)"
                )

    # 4. C++ PYBIND11_MODULE exports match Python wrapper ext.<method>() calls.
    cpp_path = cuda_src_dir / "gdn2_cuda.cpp"
    if not cpp_path.is_file():
        errors.append(f"Missing pybind wrapper: {cpp_path}")
        return errors
    cpp_text = _strip_cpp_comments(cpp_path.read_text(encoding="utf-8"))
    pybind_start = cpp_text.find("PYBIND11_MODULE(")
    if pybind_start < 0:
        errors.append(f"Missing PYBIND11_MODULE block in {cpp_path.name}")
        return errors
    pybind_block = cpp_text[pybind_start:]

    exports: dict[str, dict[str, object]] = {}
    for m in re.finditer(r'm\.def\s*\(\s*"([^"]+)"\s*,\s*&([A-Za-z0-9_]+)(.*?)\)\s*;', pybind_block, re.S):
        exp_name, cpp_fn, rest = m.group(1), m.group(2), m.group(3)
        py_args = re.findall(r'py::arg\(\s*"([^"]+)"\s*\)', rest)
        fn_pat = re.compile(rf"\b{re.escape(cpp_fn)}\s*\(([^)]*)\)", re.S)
        fn_m = fn_pat.search(cpp_text)
        min_args = 0
        max_args = 0
        if fn_m:
            params = [p.strip() for p in fn_m.group(1).split(",") if p.strip()]
            max_args = len(params)
            n_defaults = sum(1 for p in params if "=" in p)
            min_args = max_args - n_defaults
        exports[exp_name] = {
            "cpp_fn": cpp_fn,
            "py_args": set(py_args),
            "min_args": min_args,
            "max_args": max_args,
        }

    expected_exports = {
        "conv_silu_l2norm_w4_fwd",
        "conv_silu_l2norm_w4_bwd_bf16",
        "conv_silu_l2norm_w4_bwd_e5m2",
        "wy_intra_gate_bwd",
        "bwd_dhu",
        "rmsnorm_gate_lowrank_bwd",
        "conv_lowrank_intra_wy_fwd",
        "recompute_gate_wy",
        "fwd_h_o_rmsnorm",
        "bwd_cp_fused",
    }
    missing_exp = sorted(expected_exports - set(exports))
    if missing_exp:
        errors.append(f"Missing expected PYBIND11_MODULE exports in {cpp_path.name}: {missing_exp}")

    py_tree = ast.parse(py_wrapper_path.read_text(encoding="utf-8"), filename=str(py_wrapper_path))
    py_calls_found = 0
    for node in ast.walk(py_tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "ext"
        ):
            py_calls_found += 1
            meth = node.func.attr
            if meth not in exports:
                errors.append(
                    f"{py_wrapper_path.name}:{node.lineno}: calls ext.{meth}(), "
                    f"not exported in {cpp_path.name} ({sorted(exports)})"
                )
                continue
            spec = exports[meth]
            total_passed = len(node.args) + len(node.keywords)
            min_a = int(spec["min_args"])  # type: ignore[arg-type]
            max_a = int(spec["max_args"])  # type: ignore[arg-type]
            if not (min_a <= total_passed <= max_a):
                errors.append(
                    f"{py_wrapper_path.name}:{node.lineno}: ext.{meth}() passed {total_passed} args, "
                    f"C++ {spec['cpp_fn']} expects [{min_a}, {max_a}]"
                )
            py_args_set = spec["py_args"]
            assert isinstance(py_args_set, set)
            for kw in node.keywords:
                if kw.arg is not None and kw.arg not in py_args_set:
                    errors.append(
                        f"{py_wrapper_path.name}:{node.lineno}: ext.{meth}() passes unknown kwarg "
                        f"{kw.arg!r} not in py::arg list {sorted(py_args_set)}"
                    )

    if py_calls_found < 10:
        errors.append(
            f"Expected >= 10 ext.<method>() calls in {py_wrapper_path.name}, found {py_calls_found}"
        )

    return errors


@pytest.mark.contract
@pytest.mark.cpu
def test_gdn2_cuda_phase1_env_vars_dual_registered_in_bootstrap() -> None:
    """All Phase 1+2 GDN2_CUDA_* env vars are dual-registered in bootstrap.py fixed & caller_overrides."""
    speed_root = REPO_ROOT / "speed"
    bootstrap_path = speed_root / "runtime" / "bootstrap.py"

    required_defaults = {
        "GDN2_CUDA_WY_INTRA_BWD": "auto",
        "GDN2_REQUIRE_CUDA_WY_INTRA_BWD": "0",
        "GDN2_CUDA_CONV_NORM_FWD": "auto",
        "GDN2_REQUIRE_CUDA_CONV_NORM_FWD": "0",
        "GDN2_CUDA_CONV_NORM_BWD": "auto",
        "GDN2_REQUIRE_CUDA_CONV_NORM_BWD": "0",
        "GDN2_CUDA_BWD_DHU": "auto",
        "GDN2_REQUIRE_CUDA_BWD_DHU": "0",
        "GDN2_CUDA_RMSNORM_GATE_BWD": "auto",
        "GDN2_REQUIRE_CUDA_RMSNORM_GATE_BWD": "0",
        "GDN2_CUDA_CONV_LOWRANK_INTRA_WY": "auto",
        "GDN2_REQUIRE_CUDA_CONV_LOWRANK_INTRA_WY": "0",
        "GDN2_CUDA_RECOMPUTE_GATE_WY": "auto",
        "GDN2_REQUIRE_CUDA_RECOMPUTE_GATE_WY": "0",
        "GDN2_CUDA_FWD_H_O_RMSNORM": "auto",
        "GDN2_REQUIRE_CUDA_FWD_H_O_RMSNORM": "0",
        "GDN2_CUDA_BWD_CP_FUSED": "auto",
        "GDN2_REQUIRE_CUDA_BWD_CP_FUSED": "0",
        "GDN2_CUDA_BUILD_DIR": "",
        "GDN2_CUDA_PTXAS_VERBOSE": "0",
        "GDN2_CUDA_BUILD_VERBOSE": "0",
    }
    referenced = scan_gdn2_cuda_env_refs(speed_root)
    for flag in required_defaults:
        assert flag in referenced, f"Expected Phase 1+2 CUDA env flag not referenced in speed/: {flag}"

    fixed_keys, override_keys = parse_bootstrap_registries(bootstrap_path)
    fixed_vals = _parse_bootstrap_fixed_values(bootstrap_path)

    for flag, expected_default in required_defaults.items():
        assert flag in fixed_keys, f"{flag} missing from bootstrap.py fixed dict"
        assert flag in override_keys, f"{flag} missing from bootstrap.py caller_overrides set"
        assert fixed_vals.get(flag) == expected_default, (
            f"bootstrap.py fixed[{flag!r}]={fixed_vals.get(flag)!r}, expected {expected_default!r}"
        )

    # Bidirectional check: no unregistered or orphaned GDN2_(REQUIRE_)?CUDA_* flags in bootstrap.py
    cuda_re = re.compile(r"^GDN2_(?:REQUIRE_)?CUDA_[A-Z0-9_]+$")
    boot_fixed_cuda = {k for k in fixed_keys if cuda_re.match(k)}
    boot_over_cuda = {k for k in override_keys if cuda_re.match(k)}
    assert boot_fixed_cuda == boot_over_cuda == set(referenced.keys()), (
        f"Bidirectional GDN2_CUDA bootstrap.py mismatch: referenced={sorted(referenced)}, "
        f"fixed={sorted(boot_fixed_cuda)}, overrides={sorted(boot_over_cuda)}"
    )


@pytest.mark.contract
@pytest.mark.cpu
def test_gdn2_cuda_static_safety_contracts() -> None:
    """Verify alignas(16) on all __shared__, zero cudaDeviceSynchronize, __launch_bounds__, and pybind ABI."""
    cuda_src_dir = REPO_ROOT / "speed" / "src" / "gdn2_cuda"
    py_wrapper_path = REPO_ROOT / "speed" / "gdn2" / "cuda_kernels.py"
    errors = check_gdn2_cuda_static_contracts(cuda_src_dir, py_wrapper_path)
    assert not errors, "Phase 1 GDN-2 CUDA static safety contract violations:\n" + "\n".join(errors)
