"""Shared arch-specialized CUDA JIT extension loader for GDN-2 C++/CUDA extensions.

Pure stdlib at import time (defers ``import torch`` until ``load()``) so CPU-only
and torch-free contract/unit tests can import CUDA wrapper modules without pulling
in PyTorch.
"""

from __future__ import annotations

import contextlib
import fcntl
import os
from pathlib import Path
import threading
from typing import Any, Sequence

_DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[2]


def arch_nvcc_flags(
    major: int,
    minor: int,
    *,
    extra_sm_flags: Sequence[str] = (),
) -> list[str]:
    """Return canonical NVCC flags targeting ``sm_{major}{minor}`` (``a`` suffix on Hopper/Blackwell)."""
    sm = int(major) * 10 + int(minor)
    if sm >= 120:
        code = f"sm_{sm}a"
        arch = f"compute_{sm}a"
    elif sm == 90:
        code = "sm_90a"
        arch = "compute_90a"
    else:
        code = f"sm_{sm}"
        arch = f"compute_{sm}"
    flags = [
        "-O3",
        "-lineinfo",
        "--expt-relaxed-constexpr",
    ]
    for flag in extra_sm_flags:
        flags.append(flag.format(sm=sm))
    flags.append(f"-gencode=arch={arch},code={code}")
    return flags


class CudaExtensionLoader:
    """Thread-safe lazy JIT builder/loader for a single ``speed/src/<subdir>`` CUDA extension."""

    def __init__(
        self,
        *,
        label: str,
        ext_prefix: str,
        src_subdir: str,
        sources: Sequence[str],
        build_dir_env: str,
        required_headers: Sequence[str] = (),
        extra_sm_flags: Sequence[str] = (),
        min_sm: int = 80,
        min_sm_label: str | None = None,
        repo_root: Path | None = None,
    ) -> None:
        self.label = str(label)
        self.ext_prefix = str(ext_prefix)
        self.src_subdir = str(src_subdir)
        self.sources: tuple[str, ...] = tuple(sources)
        self.required_headers: tuple[str, ...] = tuple(required_headers)
        self.build_dir_env = str(build_dir_env)
        self.extra_sm_flags: tuple[str, ...] = tuple(extra_sm_flags)
        self.min_sm = int(min_sm)
        self.min_sm_label = str(min_sm_label or label)
        self._repo_root = _DEFAULT_REPO_ROOT if repo_root is None else Path(repo_root)
        self._lock = threading.Lock()
        self._module: Any = None
        self._load_error: str | None = None
        self._lib_path: str | None = None

    @property
    def cached_module(self) -> Any:
        return self._module

    @property
    def load_error(self) -> str | None:
        return self._load_error

    @property
    def lib_path(self) -> str | None:
        return self._lib_path

    def load(
        self,
        *,
        force_rebuild: bool = False,
        ptxas_verbose: bool = False,
        build_verbose: bool = False,
    ) -> Any:
        """Compile (once per GPU arch) and load the CUDA extension."""
        if self._module is not None and not force_rebuild:
            return self._module

        with self._lock:
            if self._module is not None and not force_rebuild:
                return self._module

            import torch
            from torch.utils.cpp_extension import load

            if not torch.cuda.is_available():
                self._load_error = "CUDA device unavailable"
                raise RuntimeError(self._load_error)

            major, minor = torch.cuda.get_device_capability()
            sm = major * 10 + minor
            if sm < self.min_sm:
                self._load_error = (
                    f"{self.min_sm_label} requires sm_{self.min_sm}+, got sm_{major}{minor}"
                )
                raise RuntimeError(self._load_error)

            src_dir = self._repo_root / "speed" / "src" / self.src_subdir
            for hdr in self.required_headers:
                hdr_path = src_dir / hdr
                if not hdr_path.is_file():
                    self._load_error = f"Missing CUDA header file: {hdr_path}"
                    raise RuntimeError(self._load_error)

            source_paths = [str(src_dir / fname) for fname in self.sources]
            for s in source_paths:
                if not Path(s).is_file():
                    self._load_error = f"Missing CUDA source file: {s}"
                    raise RuntimeError(self._load_error)

            ext_name = f"{self.ext_prefix}_sm{major}{minor}_ext"
            base_build_dir = (
                os.environ.get(self.build_dir_env, "").strip()
                or str(self._repo_root / "speed" / "build")
            )
            build_dir = Path(base_build_dir) / f"{self.ext_prefix}_sm{major}{minor}"
            build_dir.mkdir(parents=True, exist_ok=True)

            extra_cuda_cflags = arch_nvcc_flags(
                major,
                minor,
                extra_sm_flags=self.extra_sm_flags,
            )
            if ptxas_verbose:
                extra_cuda_cflags.append("--ptxas-options=-v")

            lock_path = build_dir / ".build.lock"
            lock_fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_EX)
                mod = load(
                    name=ext_name,
                    sources=source_paths,
                    extra_cflags=["-O3"],
                    extra_cuda_cflags=extra_cuda_cflags,
                    build_directory=str(build_dir),
                    verbose=bool(build_verbose),
                )
                self._module = mod
                self._load_error = None
                self._lib_path = getattr(mod, "__file__", str(build_dir / f"{ext_name}.so"))
                return mod
            except Exception as exc:
                self._load_error = f"Failed to build/load {self.label} extension: {exc}"
                raise RuntimeError(self._load_error) from exc
            finally:
                with contextlib.suppress(OSError):
                    fcntl.flock(lock_fd, fcntl.LOCK_UN)
                with contextlib.suppress(OSError):
                    os.close(lock_fd)


__all__ = [
    "CudaExtensionLoader",
    "arch_nvcc_flags",
]
