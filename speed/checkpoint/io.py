"""Atomic checkpoint I/O, RNG serialization, code hashing, and payload validation."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import random
import shutil
from typing import Any, Sequence

import numpy as np
import torch

from speed.runtime.logging import log_rank0

LONGTRAIN_CHECKPOINT_SCHEMA = 3
LONGTRAIN_BACKEND_STATE_SCHEMA = 2


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compute_code_sha256(repo_root: str | Path, rel_paths: Sequence[str | Path]) -> str:
    try:
        root = Path(repo_root).resolve()
        h = hashlib.sha256()
        for rel in rel_paths:
            path = root / rel
            h.update(str(path.relative_to(root)).encode("utf-8"))
            h.update(b"\0")
            h.update(path.read_bytes())
            h.update(b"\0")
        return h.hexdigest()
    except Exception:
        return "unavailable"


def _fsync_parent_directory(path: str) -> None:
    parent = os.path.dirname(os.path.abspath(path)) or "."
    fd = os.open(parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_torch_save(payload: dict[str, Any], path: str) -> None:
    """Write a rolling checkpoint with a previous-generation fallback."""
    path = os.path.abspath(path)
    parent = os.path.dirname(path) or "."
    os.makedirs(parent, exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    previous = path + ".prev"
    try:
        free = shutil.disk_usage(parent).free
        existing_size = os.path.getsize(path) if os.path.exists(path) else 0
        required = max(
            existing_size + (512 << 20),
            int(float(os.environ.get("LONG_TRAIN_MIN_CHECKPOINT_FREE_GIB", "8")) * 1024**3),
        )
        if free < required:
            raise RuntimeError(
                f"insufficient free space for atomic checkpoint: free={free/1024**3:.2f}GiB "
                f"required>={required/1024**3:.2f}GiB path={path}"
            )
        with open(tmp, "wb") as handle:
            torch.save(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        if os.path.exists(path):
            os.replace(path, previous)
        os.replace(tmp, path)
        _fsync_parent_directory(path)
    finally:
        if os.path.exists(tmp):
            try:
                os.unlink(tmp)
            except OSError:
                pass


def maybe_create_milestone(path: str, step: int, *, long_train: bool = False) -> None:
    if not long_train:
        return
    interval = int(os.environ.get("LONG_TRAIN_MILESTONE_INTERVAL", "1000"))
    if interval <= 0 or int(step) <= 0 or int(step) % interval != 0:
        return
    if os.path.abspath(path) != os.path.abspath(os.environ.get("CHECKPOINT_PATH", path)):
        return
    root = os.environ.get("LONG_TRAIN_MILESTONE_DIR", "").strip()
    if not root:
        root = os.path.join(os.path.dirname(os.path.abspath(path)), "milestones")
    os.makedirs(root, exist_ok=True)
    target = os.path.join(root, f"step-{int(step):09d}.pt")
    if os.path.exists(target):
        return
    try:
        os.link(path, target)
        _fsync_parent_directory(target)
        log_rank0(f"📌 Long-train milestone hardlink created: {target}")
    except OSError as exc:
        # Milestones are extra retention, not part of the rolling checkpoint commit.
        log_rank0(f"⚠️ Could not create checkpoint milestone hardlink: {exc!r}")


def validate_checkpoint_payload(payload: dict[str, Any], *, long_train: bool = False) -> None:
    if not isinstance(payload, dict):
        raise RuntimeError("checkpoint payload is not a dict")
    schema = int(payload.get("checkpoint_schema", 1))
    if schema < LONGTRAIN_CHECKPOINT_SCHEMA:
        if long_train and os.environ.get("LONG_TRAIN_ALLOW_LEGACY_RESUME", "0") != "1":
            raise RuntimeError(
                f"long-train exact resume requires checkpoint schema {LONGTRAIN_CHECKPOINT_SCHEMA}; "
                f"got legacy schema {schema}. Set LONG_TRAIN_ALLOW_LEGACY_RESUME=1 only for an inexact migration."
            )
        return
    required = {"step", "model", "opt", "rng", "fp4_runtime", "runtime_state", "config", "dataset"}
    missing = sorted(required - set(payload))
    if missing:
        raise RuntimeError(f"long-train checkpoint is incomplete: missing={missing}")
    if int(payload["runtime_state"].get("step", -1)) != int(payload["step"]):
        raise RuntimeError("long-train checkpoint runtime step does not match payload step")


def _serialize_numpy_rng_state(state):
    return {
        "bit_generator": state[0],
        "keys": state[1].tolist(),
        "pos": int(state[2]),
        "has_gauss": int(state[3]),
        "cached_gaussian": float(state[4]),
    }


def _deserialize_numpy_rng_state(state):
    return (
        state["bit_generator"],
        np.array(state["keys"], dtype=np.uint32),
        int(state["pos"]),
        int(state["has_gauss"]),
        float(state["cached_gaussian"]),
    )


def capture_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": _serialize_numpy_rng_state(np.random.get_state()),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: dict[str, Any] | None) -> None:
    if not state:
        log_rank0("Checkpoint has no RNG state; resume data order and FIM sampling cannot be exact.")
        return
    if state.get("python") is not None:
        random.setstate(state["python"])
    if state.get("numpy") is not None:
        np.random.set_state(_deserialize_numpy_rng_state(state["numpy"]))
    if state.get("torch") is not None:
        torch.set_rng_state(state["torch"].cpu())
    if state.get("torch_cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([x.cpu() for x in state["torch_cuda"]])


def load_checkpoint_file(path: str | Path, map_location: Any) -> Any:
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def load_checkpoint(
    path: str | Path, map_location: Any, *, long_train: bool = False
) -> dict[str, Any]:
    candidates = [str(path)]
    if long_train:
        candidates.append(str(path) + ".prev")
    errors = []
    for candidate in candidates:
        if not os.path.exists(candidate):
            continue
        try:
            payload = load_checkpoint_file(candidate, map_location)
            if long_train:
                validate_checkpoint_payload(payload, long_train=True)
            if candidate != str(path):
                log_rank0(f"⚠️ Primary checkpoint unavailable/corrupt; resumed fallback {candidate}")
            return payload
        except Exception as exc:
            errors.append((candidate, repr(exc)))
    if errors:
        raise RuntimeError(f"all checkpoint candidates failed: {errors}")
    raise FileNotFoundError(str(path))
