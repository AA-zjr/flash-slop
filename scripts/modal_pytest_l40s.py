#!/usr/bin/env python3
"""Unified Modal L40S pytest runner for GPU kernel, lifecycle & integration tests.

Usage:
    modal run scripts/modal_pytest_l40s.py --marker gpu
    modal run scripts/modal_pytest_l40s.py --path "tests/kernels/gdn2/test_intracard_cp_cuda.py tests/kernels/gdn2/test_chunk_intra_core.py tests/integration/test_block_fwd_bwd.py" --marker gpu
    modal run scripts/modal_pytest_l40s.py --path tests/kernels/gdn2/test_intracard_cp_cuda.py --k "gate1" --sanitizer memcheck
"""
from __future__ import annotations

import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tarfile
import tempfile

import modal

REPO_ROOT = Path(__file__).resolve().parent.parent
app = modal.App("l40s-pytest-suite")
triton_vol = modal.Volume.from_name("train-fg-triton36-cache", create_if_missing=True)

image = (
    modal.Image.from_registry("nvcr.io/nvidia/pytorch:25.12-py3")
    .pip_install("pytest", "einops", "msgpack", "bitsandbytes", "nvidia-ml-py", "tilelang")
)

_EXCLUDE_ANYWHERE = frozenset({
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".DS_Store",
})
_EXCLUDE_TOP_LEVEL = frozenset({
    "TransformerEngine",
    "runs",
    "dist",
    "data",
    "build",
    ".venv",
    "venv",
    ".workbuddy",
    "checkpoints",
    "logs",
    "wandb",
})
_EXCLUDE_SUFFIXES = (".pyc", ".pyo", ".so", ".o", ".a")
_VALID_SANITIZERS = frozenset({"", "memcheck", "initcheck", "racecheck", "all"})
_SKIPPED_SUMMARY_RE = re.compile(r"(?:^|\s|,)\d+\s+skipped\b")


def _tar_filter(ti: tarfile.TarInfo) -> tarfile.TarInfo | None:
    rel = ti.name.lstrip("./")
    if not rel:
        return ti
    parts = Path(rel).parts
    if not parts:
        return ti
    if parts[0] in _EXCLUDE_TOP_LEVEL:
        return None
    if len(parts) >= 2 and parts[0] == "speed" and parts[1] == "build":
        return None
    for part in parts:
        if part in _EXCLUDE_ANYWHERE or part.startswith("._"):
            return None
    if ti.isfile() and parts[-1].endswith(_EXCLUDE_SUFFIXES):
        return None
    return ti


def _pack_workspace(src: Path, dest_tar: Path) -> None:
    prev_copyfile = os.environ.get("COPYFILE_DISABLE")
    os.environ["COPYFILE_DISABLE"] = "1"
    try:
        with tarfile.open(dest_tar, "w:gz") as tf:
            tf.add(src, arcname=".", filter=_tar_filter)
    finally:
        if prev_copyfile is None:
            os.environ.pop("COPYFILE_DISABLE", None)
        else:
            os.environ["COPYFILE_DISABLE"] = prev_copyfile


def _pytest_had_skips(stdout: str) -> bool:
    """Detect pytest skipped counts strictly from the final summary footer line."""
    lines = [ln.strip() for ln in stdout.splitlines() if ln.strip()]
    for line in reversed(lines[-10:]):
        if line.startswith("=") and line.endswith("="):
            return bool(_SKIPPED_SUMMARY_RE.search(line))
        if _SKIPPED_SUMMARY_RE.search(line) and (
            "passed" in line or "failed" in line or "error" in line or "in " in line
        ):
            return True
    return False


@app.function(
    image=image,
    gpu="L40S",
    timeout=1200,
    volumes={"/root/.triton/cache": triton_vol},
)
def run_remote_pytest(
    train_tar: bytes,
    test_path: str,
    marker: str,
    k_expr: str,
    strict_no_skip: bool,
    sanitizer: str,
    ptxas_verbose: bool = False,
    post_cmd: str = "",
) -> dict:
    root = Path("/content/train")
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix=".tar.gz", delete=False) as tf:
        tf.write(train_tar)
        train_tgz = tf.name
    try:
        subprocess.run(["tar", "-xzf", train_tgz, "-C", str(root)], check=True)
    finally:
        try:
            os.unlink(train_tgz)
        except OSError:
            pass

    env = os.environ.copy()
    env["PYTHONPATH"] = f"{root}:{root / 'speed/overlays/fla'}:{root / 'fla'}:{root / 'scripts'}"
    env["TRITON_CACHE_DIR"] = "/root/.triton/cache"
    env["SM120_FP4_ENABLED"] = "0"
    env["PYTHONUNBUFFERED"] = "1"

    test_targets = shlex.split(test_path) if test_path.strip() else ["tests/"]
    pytest_cmd = [sys.executable, "-m", "pytest", *test_targets, "-v", "-s", "--tb=short"]
    if marker:
        pytest_cmd.extend(["-m", marker])
    if k_expr:
        pytest_cmd.extend(["-k", k_expr])

    tools: list[str]
    if not sanitizer:
        tools = [""]
    elif sanitizer == "all":
        tools = ["memcheck", "initcheck", "racecheck"]
    else:
        tools = [sanitizer]

    # Pre-compile CUDA extensions outside compute-sanitizer so nvcc isn't traced.
    if tools != [""] or ptxas_verbose:
        pre_env = dict(env)
        if ptxas_verbose:
            pre_env["GDN2_CUDA_PTXAS_VERBOSE"] = "1"
            pre_env["GDN2_CUDA_BUILD_VERBOSE"] = "1"
        prebuild = subprocess.run(
            [
                sys.executable,
                "-c",
                "from speed.gdn2.cuda_intracard_cp import load_gdn2_intracard_cp_ext; "
                "from speed.gdn2.cuda_kernels import load_gdn2_cuda_ext, inspect_gdn2_cuda_kernel_resources; "
                "load_gdn2_intracard_cp_ext(); "
                "load_gdn2_cuda_ext(force_rebuild=True); "
                "print('[prebuild] gdn2_cuda_ext resources conv:', inspect_gdn2_cuda_kernel_resources('gdn2_conv_silu_l2norm_w4_bwd_kernel')); "
                "print('[prebuild] gdn2_cuda_ext resources bwd_cp:', inspect_gdn2_cuda_kernel_resources('gdn2_bwd_cp_fused_kernel'))",
            ],
            cwd=str(root),
            env=pre_env,
            capture_output=True,
            text=True,
            check=False,
        )
        print(prebuild.stdout, flush=True)
        if prebuild.stderr:
            print(prebuild.stderr, flush=True)
        if prebuild.returncode != 0:
            return {"returncode": prebuild.returncode, "skipped_found": False}

    overall_rc = 0
    any_skipped = False
    for tool in tools:
        if tool:
            cmd = ["compute-sanitizer", "--tool", tool, "--error-exitcode", "1", *pytest_cmd]
            print(f"\n=== compute-sanitizer ({tool}) ===", flush=True)
        else:
            cmd = pytest_cmd
        proc = subprocess.run(cmd, cwd=str(root), env=env, capture_output=True, text=True, check=False)
        print(proc.stdout, flush=True)
        if proc.stderr:
            print(proc.stderr, flush=True)
        if _pytest_had_skips(proc.stdout):
            any_skipped = True
        if proc.returncode != 0 and overall_rc == 0:
            overall_rc = proc.returncode

    if post_cmd.strip():
        print(f"\n=== post_cmd: {post_cmd} ===", flush=True)
        p_post = subprocess.run(
            shlex.split(post_cmd),
            cwd=str(root),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        print(p_post.stdout, flush=True)
        if p_post.stderr:
            print(p_post.stderr, flush=True)
        if p_post.returncode != 0 and overall_rc == 0:
            overall_rc = p_post.returncode

    triton_vol.commit()
    if strict_no_skip and any_skipped and overall_rc == 0:
        overall_rc = 2
    return {"returncode": overall_rc, "skipped_found": any_skipped}


@app.local_entrypoint()
def main(
    path: str = "tests/",
    marker: str = "gpu",
    k: str = "",
    strict_no_skip: bool = True,
    sanitizer: str = "",
    ptxas_verbose: bool = False,
    post_cmd: str = "",
) -> None:
    san = sanitizer.strip().lower()
    if san not in _VALID_SANITIZERS:
        raise SystemExit(f"Invalid --sanitizer={sanitizer!r}; expected one of {sorted(_VALID_SANITIZERS)}")
    with tempfile.TemporaryDirectory() as td:
        train_tgz = Path(td) / "train.tar.gz"
        _pack_workspace(REPO_ROOT, train_tgz)
        tar_bytes = train_tgz.read_bytes()
        print(f"[modal_pytest_l40s] packed workspace: {len(tar_bytes) / (1024 * 1024):.2f} MiB", flush=True)
        res = run_remote_pytest.remote(
            tar_bytes,
            path,
            marker,
            k,
            strict_no_skip,
            san,
            ptxas_verbose,
            post_cmd,
        )
    if res["returncode"] != 0:
        raise SystemExit(res["returncode"])
