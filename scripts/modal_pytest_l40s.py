#!/usr/bin/env python3
"""Modal L40S pytest runner for GPU kernel & integration tests.

Usage:
    modal run scripts/modal_pytest_l40s.py --marker gpu
    modal run scripts/modal_pytest_l40s.py --path tests/kernels/gdn2/test_wy_intra_gate_tl.py
"""
from __future__ import annotations

import os
from pathlib import Path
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


def _pack_dir(src: Path, dest_tar: Path) -> None:
    def _filter(ti: tarfile.TarInfo) -> tarfile.TarInfo | None:
        parts = Path(ti.name).parts
        if any(p in (".git", "__pycache__", "runs", ".pytest_cache") for p in parts):
            return None
        return ti

    with tarfile.open(dest_tar, "w:gz") as tf:
        tf.add(src, arcname=".", filter=_filter)


@app.function(
    image=image,
    gpu="L40S",
    timeout=1200,
    volumes={"/root/.triton/cache": triton_vol},
)
def run_remote_pytest(
    train_tar: bytes,
    fla_tar: bytes | None,
    test_path: str,
    marker: str,
    strict_no_skip: bool,
) -> dict:
    root = Path("/content/train")
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix=".tar.gz", delete=False) as tf:
        tf.write(train_tar)
        train_tgz = tf.name
    subprocess.run(["tar", "-xzf", train_tgz, "-C", str(root)], check=True)
    if fla_tar is not None:
        fla_dir = root / "fla"
        fla_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(suffix=".tar.gz", delete=False) as tf2:
            tf2.write(fla_tar)
            fla_tgz = tf2.name
        subprocess.run(["tar", "-xzf", fla_tgz, "-C", str(fla_dir)], check=True)

    env = os.environ.copy()
    env["PYTHONPATH"] = f"{root}:{root / 'speed/overlays/fla'}:{root / 'fla'}:{root / 'scripts'}"
    env["TRITON_CACHE_DIR"] = "/root/.triton/cache"
    env["SM120_FP4_ENABLED"] = "0"

    cmd = [sys.executable, "-m", "pytest", test_path, "-v", "--tb=short"]
    if marker:
        cmd.extend(["-m", marker])
    proc = subprocess.run(cmd, cwd=str(root), env=env, capture_output=True, text=True, check=False)
    print(proc.stdout, flush=True)
    if proc.stderr:
        print(proc.stderr, flush=True)

    triton_vol.commit()
    skipped_found = " skipped" in proc.stdout
    rc = proc.returncode
    if strict_no_skip and skipped_found:
        rc = 2
    return {"returncode": rc, "skipped_found": skipped_found}


@app.local_entrypoint()
def main(path: str = "tests/", marker: str = "gpu", strict_no_skip: bool = True) -> None:
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        train_tgz = td_p / "train.tar.gz"
        _pack_dir(REPO_ROOT, train_tgz)
        fla_bytes = None
        fla_dir = REPO_ROOT / "fla"
        if fla_dir.is_dir():
            fla_tgz = td_p / "fla.tar.gz"
            _pack_dir(fla_dir, fla_tgz)
            fla_bytes = fla_tgz.read_bytes()
        res = run_remote_pytest.remote(
            train_tgz.read_bytes(),
            fla_bytes,
            path,
            marker,
            strict_no_skip,
        )
    if res["returncode"] != 0:
        raise SystemExit(res["returncode"])
