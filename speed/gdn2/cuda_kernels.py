"""Pure CUDA GDN-2 Phase 1 kernels (M3b conv-silu-l2norm bwd + M1a wy-intra-gate bwd).

Provides single-registry fail-closed env validation, arch-specialized JIT build/load,
capability checks, hit/fallback counters, and resource inspection helpers:
  - M3b ``conv_silu_l2norm_w4_bwd_{bf16,e5m2}``:
      256 threads (8 warps), <=31.0 KiB SMEM (3 CTAs/SM = 50% occ on sm_89/sm_120),
      warp-shuffle L2Norm (0 SMEM/barriers), native PTX ``cvt.rn.satfinite.e5m2x2.f32``,
      0-bank-conflict XOR transpose for colwise E5M2, direct L2 ``atomicAdd`` for ``dw/db``.
  - M1a ``wy_intra_gate_bwd``:
      256 threads (8 warps, 2x4 warp grid), <=45.0 KiB SMEM (2 CTAs/SM on sm_89/sm_120,
      4 CTAs/SM on sm_90), 0 SMEM bank conflicts (XOR swizzles), full FP32 register
      ``dq_raw/dk_raw/dw_flow`` across Phase 1->2, skips upper-right dead ``32x32`` ``dA``
      quadrant (-25% Phase 1 MMAs), coalesced 128-bit stores, warp-shuffle forward &
      reverse cumsum, direct L2 ``atomicAdd`` for ``dA_log`` and ``dt_bias``.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path
import re
import subprocess
import threading
from typing import Any, Optional, Sequence, Tuple

_VALID_MODES = frozenset({"auto", "0", "1"})
_VALID_BOOLS = frozenset({"0", "1"})

_GDN2_CUDA_STATS: dict[str, Any] = {
    "conv_fwd_hits": 0,
    "conv_fwd_fallback_hits": 0,
    "conv_bwd_bf16_hits": 0,
    "conv_bwd_e5m2_hits": 0,
    "conv_bwd_fallback_hits": 0,
    "wy_intra_bwd_hits": 0,
    "wy_intra_bwd_fallback_hits": 0,
    "bwd_dhu_hits": 0,
    "bwd_dhu_fallback_hits": 0,
    "rmsnorm_gate_bwd_hits": 0,
    "rmsnorm_gate_bwd_fallback_hits": 0,
    "conv_lowrank_intra_wy_orig_hits": 0,
    "conv_lowrank_intra_wy_retain_hits": 0,
    "conv_lowrank_intra_wy_fallback_hits": 0,
    "recompute_gate_wy_hits": 0,
    "recompute_gate_wy_fallback_hits": 0,
    "fwd_h_o_rmsnorm_bf16_hits": 0,
    "fwd_h_o_rmsnorm_fp8_hits": 0,
    "fwd_h_o_rmsnorm_cp_hits": 0,
    "fwd_h_o_rmsnorm_fallback_hits": 0,
    "bwd_cp_fused_hits": 0,
    "bwd_cp_fused_fallback_hits": 0,
    "last_fallback_reason": None,
}

_CUDA_SOURCES: tuple[str, ...] = (
    "gdn2_cuda.cpp",
    "gdn2_conv_norm_fwd.cu",
    "gdn2_conv_norm_bwd.cu",
    "gdn2_wy_intra_bwd.cu",
    "gdn2_bwd_dhu.cu",
    "gdn2_rmsnorm_gate_bwd.cu",
    "gdn2_conv_lowrank_intra_wy.cu",
    "gdn2_recompute_gate_wy.cu",
    "gdn2_fwd_h_o_rmsnorm.cu",
    "gdn2_bwd_cp_fused.cu",
)

_EXT_LOCK = threading.Lock()
_EXT_MODULE: Any = None
_EXT_LOAD_ERROR: str | None = None
_EXT_LIB_PATH: str | None = None


@dataclass(frozen=True)
class GDN2CudaConfig:
    """Validated pure CUDA GDN-2 kernel configuration."""

    wy_intra_mode: str
    wy_intra_require: bool
    conv_norm_fwd_mode: str
    conv_norm_fwd_require: bool
    conv_norm_mode: str
    conv_norm_require: bool
    bwd_dhu_mode: str
    bwd_dhu_require: bool
    rmsnorm_gate_bwd_mode: str
    rmsnorm_gate_bwd_require: bool
    conv_lowrank_intra_wy_mode: str
    conv_lowrank_intra_wy_require: bool
    recompute_gate_wy_mode: str
    recompute_gate_wy_require: bool
    fwd_h_o_rmsnorm_mode: str
    fwd_h_o_rmsnorm_require: bool
    bwd_cp_fused_mode: str
    bwd_cp_fused_require: bool
    ptxas_verbose: bool
    build_verbose: bool


def get_gdn2_cuda_stats(reset: bool = False) -> dict[str, Any]:
    """Return (and optionally reset) CUDA GDN-2 hit/fallback counters."""
    stats = dict(_GDN2_CUDA_STATS)
    if reset:
        for k in list(_GDN2_CUDA_STATS.keys()):
            _GDN2_CUDA_STATS[k] = None if k == "last_fallback_reason" else 0
    return stats


def record_gdn2_cuda_hit(kind: str) -> None:
    if kind == "conv_fwd":
        _GDN2_CUDA_STATS["conv_fwd_hits"] += 1
    elif kind == "conv_bwd_bf16":
        _GDN2_CUDA_STATS["conv_bwd_bf16_hits"] += 1
    elif kind == "conv_bwd_e5m2":
        _GDN2_CUDA_STATS["conv_bwd_e5m2_hits"] += 1
    elif kind == "wy_intra_bwd":
        _GDN2_CUDA_STATS["wy_intra_bwd_hits"] += 1
    elif kind == "bwd_dhu":
        _GDN2_CUDA_STATS["bwd_dhu_hits"] += 1
    elif kind == "rmsnorm_gate_bwd":
        _GDN2_CUDA_STATS["rmsnorm_gate_bwd_hits"] += 1
    elif kind == "conv_lowrank_intra_wy_orig":
        _GDN2_CUDA_STATS["conv_lowrank_intra_wy_orig_hits"] += 1
    elif kind == "conv_lowrank_intra_wy_retain":
        _GDN2_CUDA_STATS["conv_lowrank_intra_wy_retain_hits"] += 1
    elif kind == "recompute_gate_wy":
        _GDN2_CUDA_STATS["recompute_gate_wy_hits"] += 1
    elif kind == "fwd_h_o_rmsnorm_bf16":
        _GDN2_CUDA_STATS["fwd_h_o_rmsnorm_bf16_hits"] += 1
    elif kind == "fwd_h_o_rmsnorm_fp8":
        _GDN2_CUDA_STATS["fwd_h_o_rmsnorm_fp8_hits"] += 1
    elif kind == "fwd_h_o_rmsnorm_cp":
        _GDN2_CUDA_STATS["fwd_h_o_rmsnorm_cp_hits"] += 1
    elif kind == "bwd_cp_fused":
        _GDN2_CUDA_STATS["bwd_cp_fused_hits"] += 1
    else:
        raise ValueError(f"Unknown gdn2_cuda hit kind={kind!r}")


def record_gdn2_cuda_fallback(kind: str, reason: str) -> None:
    if kind == "conv_fwd":
        _GDN2_CUDA_STATS["conv_fwd_fallback_hits"] += 1
    elif kind == "conv_bwd":
        _GDN2_CUDA_STATS["conv_bwd_fallback_hits"] += 1
    elif kind == "wy_intra_bwd":
        _GDN2_CUDA_STATS["wy_intra_bwd_fallback_hits"] += 1
    elif kind == "bwd_dhu":
        _GDN2_CUDA_STATS["bwd_dhu_fallback_hits"] += 1
    elif kind == "rmsnorm_gate_bwd":
        _GDN2_CUDA_STATS["rmsnorm_gate_bwd_fallback_hits"] += 1
    elif kind == "conv_lowrank_intra_wy":
        _GDN2_CUDA_STATS["conv_lowrank_intra_wy_fallback_hits"] += 1
    elif kind == "recompute_gate_wy":
        _GDN2_CUDA_STATS["recompute_gate_wy_fallback_hits"] += 1
    elif kind == "fwd_h_o_rmsnorm":
        _GDN2_CUDA_STATS["fwd_h_o_rmsnorm_fallback_hits"] += 1
    elif kind == "bwd_cp_fused":
        _GDN2_CUDA_STATS["bwd_cp_fused_fallback_hits"] += 1
    else:
        raise ValueError(f"Unknown gdn2_cuda fallback kind={kind!r}")
    _GDN2_CUDA_STATS["last_fallback_reason"] = str(reason)


def parse_gdn2_cuda_env() -> GDN2CudaConfig:
    """Parse and fail-closed validate all Phase 1 GDN-2 CUDA kernel env vars."""
    wy_mode = os.environ.get("GDN2_CUDA_WY_INTRA_BWD", "auto").strip().lower()
    if wy_mode not in _VALID_MODES:
        raise RuntimeError(
            f"GDN2_CUDA_WY_INTRA_BWD must be one of {sorted(_VALID_MODES)}, got {wy_mode!r}"
        )
    wy_req_raw = os.environ.get("GDN2_REQUIRE_CUDA_WY_INTRA_BWD", "0").strip()
    if wy_req_raw not in _VALID_BOOLS:
        raise RuntimeError(
            f"GDN2_REQUIRE_CUDA_WY_INTRA_BWD must be '0' or '1', got {wy_req_raw!r}"
        )
    wy_req = wy_req_raw == "1"
    if wy_req and wy_mode == "0":
        raise RuntimeError(
            "GDN2_REQUIRE_CUDA_WY_INTRA_BWD=1 conflicts with GDN2_CUDA_WY_INTRA_BWD=0"
        )
    if wy_req and os.environ.get("GDN2_REQUIRE_TILELANG_WY_INTRA_FUSED", "0").strip() == "1":
        raise RuntimeError(
            "GDN2_REQUIRE_CUDA_WY_INTRA_BWD=1 conflicts with GDN2_REQUIRE_TILELANG_WY_INTRA_FUSED=1"
        )

    conv_fwd_mode = os.environ.get("GDN2_CUDA_CONV_NORM_FWD", "auto").strip().lower()
    if conv_fwd_mode not in _VALID_MODES:
        raise RuntimeError(
            f"GDN2_CUDA_CONV_NORM_FWD must be one of {sorted(_VALID_MODES)}, got {conv_fwd_mode!r}"
        )
    conv_fwd_req_raw = os.environ.get("GDN2_REQUIRE_CUDA_CONV_NORM_FWD", "0").strip()
    if conv_fwd_req_raw not in _VALID_BOOLS:
        raise RuntimeError(
            f"GDN2_REQUIRE_CUDA_CONV_NORM_FWD must be '0' or '1', got {conv_fwd_req_raw!r}"
        )
    conv_fwd_req = conv_fwd_req_raw == "1"
    if conv_fwd_req and conv_fwd_mode == "0":
        raise RuntimeError(
            "GDN2_REQUIRE_CUDA_CONV_NORM_FWD=1 conflicts with GDN2_CUDA_CONV_NORM_FWD=0"
        )
    if conv_fwd_req and os.environ.get("GDN2_REQUIRE_TILELANG_CONV_NORM", "0").strip() == "1":
        raise RuntimeError(
            "GDN2_REQUIRE_CUDA_CONV_NORM_FWD=1 conflicts with GDN2_REQUIRE_TILELANG_CONV_NORM=1"
        )

    conv_mode = os.environ.get("GDN2_CUDA_CONV_NORM_BWD", "auto").strip().lower()
    if conv_mode not in _VALID_MODES:
        raise RuntimeError(
            f"GDN2_CUDA_CONV_NORM_BWD must be one of {sorted(_VALID_MODES)}, got {conv_mode!r}"
        )
    conv_req_raw = os.environ.get("GDN2_REQUIRE_CUDA_CONV_NORM_BWD", "0").strip()
    if conv_req_raw not in _VALID_BOOLS:
        raise RuntimeError(
            f"GDN2_REQUIRE_CUDA_CONV_NORM_BWD must be '0' or '1', got {conv_req_raw!r}"
        )
    conv_req = conv_req_raw == "1"
    if conv_req and conv_mode == "0":
        raise RuntimeError(
            "GDN2_REQUIRE_CUDA_CONV_NORM_BWD=1 conflicts with GDN2_CUDA_CONV_NORM_BWD=0"
        )
    if conv_req and os.environ.get("GDN2_REQUIRE_TILELANG_CONV_NORM", "0").strip() == "1":
        raise RuntimeError(
            "GDN2_REQUIRE_CUDA_CONV_NORM_BWD=1 conflicts with GDN2_REQUIRE_TILELANG_CONV_NORM=1"
        )

    bwd_dhu_mode = os.environ.get("GDN2_CUDA_BWD_DHU", "auto").strip().lower()
    if bwd_dhu_mode not in _VALID_MODES:
        raise RuntimeError(
            f"GDN2_CUDA_BWD_DHU must be one of {sorted(_VALID_MODES)}, got {bwd_dhu_mode!r}"
        )
    bwd_dhu_req_raw = os.environ.get("GDN2_REQUIRE_CUDA_BWD_DHU", "0").strip()
    if bwd_dhu_req_raw not in _VALID_BOOLS:
        raise RuntimeError(
            f"GDN2_REQUIRE_CUDA_BWD_DHU must be '0' or '1', got {bwd_dhu_req_raw!r}"
        )
    bwd_dhu_req = bwd_dhu_req_raw == "1"
    if bwd_dhu_req and bwd_dhu_mode == "0":
        raise RuntimeError(
            "GDN2_REQUIRE_CUDA_BWD_DHU=1 conflicts with GDN2_CUDA_BWD_DHU=0"
        )
    if bwd_dhu_req and os.environ.get("GDN2_REQUIRE_INTRACARD_CP", "0").strip() == "1":
        raise RuntimeError(
            "GDN2_REQUIRE_CUDA_BWD_DHU=1 conflicts with GDN2_REQUIRE_INTRACARD_CP=1"
        )

    ptxas_raw = os.environ.get("GDN2_CUDA_PTXAS_VERBOSE", "0").strip()
    if ptxas_raw not in _VALID_BOOLS:
        raise RuntimeError(
            f"GDN2_CUDA_PTXAS_VERBOSE must be '0' or '1', got {ptxas_raw!r}"
        )
    bverb_raw = os.environ.get("GDN2_CUDA_BUILD_VERBOSE", "0").strip()
    if bverb_raw not in _VALID_BOOLS:
        raise RuntimeError(
            f"GDN2_CUDA_BUILD_VERBOSE must be '0' or '1', got {bverb_raw!r}"
        )

    def _parse_pair(mode_env: str, req_env: str) -> tuple[str, bool]:
        mode = os.environ.get(mode_env, "auto").strip().lower()
        if mode not in _VALID_MODES:
            raise RuntimeError(
                f"{mode_env} must be one of {sorted(_VALID_MODES)}, got {mode!r}"
            )
        req_raw = os.environ.get(req_env, "0").strip()
        if req_raw not in _VALID_BOOLS:
            raise RuntimeError(f"{req_env} must be '0' or '1', got {req_raw!r}")
        req = req_raw == "1"
        if req and mode == "0":
            raise RuntimeError(f"{req_env}=1 conflicts with {mode_env}=0")
        return mode, req

    rms_mode, rms_req = _parse_pair(
        "GDN2_CUDA_RMSNORM_GATE_BWD", "GDN2_REQUIRE_CUDA_RMSNORM_GATE_BWD"
    )
    conv_lr_mode, conv_lr_req = _parse_pair(
        "GDN2_CUDA_CONV_LOWRANK_INTRA_WY", "GDN2_REQUIRE_CUDA_CONV_LOWRANK_INTRA_WY"
    )
    rec_gw_mode, rec_gw_req = _parse_pair(
        "GDN2_CUDA_RECOMPUTE_GATE_WY", "GDN2_REQUIRE_CUDA_RECOMPUTE_GATE_WY"
    )
    fwd_ho_mode, fwd_ho_req = _parse_pair(
        "GDN2_CUDA_FWD_H_O_RMSNORM", "GDN2_REQUIRE_CUDA_FWD_H_O_RMSNORM"
    )
    bwd_cp_mode, bwd_cp_req = _parse_pair(
        "GDN2_CUDA_BWD_CP_FUSED", "GDN2_REQUIRE_CUDA_BWD_CP_FUSED"
    )

    return GDN2CudaConfig(
        wy_intra_mode=wy_mode,
        wy_intra_require=wy_req,
        conv_norm_fwd_mode=conv_fwd_mode,
        conv_norm_fwd_require=conv_fwd_req,
        conv_norm_mode=conv_mode,
        conv_norm_require=conv_req,
        bwd_dhu_mode=bwd_dhu_mode,
        bwd_dhu_require=bwd_dhu_req,
        rmsnorm_gate_bwd_mode=rms_mode,
        rmsnorm_gate_bwd_require=rms_req,
        conv_lowrank_intra_wy_mode=conv_lr_mode,
        conv_lowrank_intra_wy_require=conv_lr_req,
        recompute_gate_wy_mode=rec_gw_mode,
        recompute_gate_wy_require=rec_gw_req,
        fwd_h_o_rmsnorm_mode=fwd_ho_mode,
        fwd_h_o_rmsnorm_require=fwd_ho_req,
        bwd_cp_fused_mode=bwd_cp_mode,
        bwd_cp_fused_require=bwd_cp_req,
        ptxas_verbose=(ptxas_raw == "1"),
        build_verbose=(bverb_raw == "1"),
    )


def _arch_nvcc_flags(major: int, minor: int) -> list[str]:
    sm = major * 10 + minor
    if sm >= 120:
        code = f"sm_{sm}a"
        arch = f"compute_{sm}a"
    elif sm == 90:
        code = "sm_90a"
        arch = "compute_90a"
    else:
        code = f"sm_{sm}"
        arch = f"compute_{sm}"
    return [
        "-O3",
        "-lineinfo",
        "--expt-relaxed-constexpr",
        f"-DGDN2_CUDA_SM={sm}",
        f"-gencode=arch={arch},code={code}",
    ]


def get_gdn2_cuda_load_error() -> str | None:
    return _EXT_LOAD_ERROR


def load_gdn2_cuda_ext(*, force_rebuild: bool = False) -> Any:
    """Compile (once per arch) and load the Phase 1 pure CUDA GDN-2 extension."""
    global _EXT_MODULE, _EXT_LOAD_ERROR, _EXT_LIB_PATH
    if _EXT_MODULE is not None and not force_rebuild:
        return _EXT_MODULE

    with _EXT_LOCK:
        if _EXT_MODULE is not None and not force_rebuild:
            return _EXT_MODULE
        import torch
        from torch.utils.cpp_extension import load

        if not torch.cuda.is_available():
            _EXT_LOAD_ERROR = "CUDA device unavailable"
            raise RuntimeError(_EXT_LOAD_ERROR)

        major, minor = torch.cuda.get_device_capability()
        if (major * 10 + minor) < 80:
            _EXT_LOAD_ERROR = f"GDN-2 CUDA kernels require sm_80+, got sm_{major}{minor}"
            raise RuntimeError(_EXT_LOAD_ERROR)

        repo_root = Path(__file__).resolve().parents[2]
        src_dir = repo_root / "speed" / "src" / "gdn2_cuda"
        header = src_dir / "gdn2_cuda_common.cuh"
        if not header.is_file():
            _EXT_LOAD_ERROR = f"Missing CUDA header file: {header}"
            raise RuntimeError(_EXT_LOAD_ERROR)

        sources = [str(src_dir / fname) for fname in _CUDA_SOURCES]
        for s in sources:
            if not Path(s).is_file():
                _EXT_LOAD_ERROR = f"Missing CUDA source file: {s}"
                raise RuntimeError(_EXT_LOAD_ERROR)

        cfg = parse_gdn2_cuda_env()
        ext_name = f"gdn2_cuda_sm{major}{minor}_ext"
        base_build_dir = os.environ.get("GDN2_CUDA_BUILD_DIR", "").strip() or str(repo_root / "speed" / "build")
        build_dir = Path(base_build_dir) / f"gdn2_cuda_sm{major}{minor}"
        build_dir.mkdir(parents=True, exist_ok=True)
        extra_cuda_cflags = _arch_nvcc_flags(major, minor)
        if cfg.ptxas_verbose:
            extra_cuda_cflags.append("--ptxas-options=-v")

        try:
            _EXT_MODULE = load(
                name=ext_name,
                sources=sources,
                extra_cflags=["-O3"],
                extra_cuda_cflags=extra_cuda_cflags,
                build_directory=str(build_dir),
                verbose=cfg.build_verbose,
            )
            _EXT_LOAD_ERROR = None
            _EXT_LIB_PATH = getattr(_EXT_MODULE, "__file__", str(build_dir / f"{ext_name}.so"))
            return _EXT_MODULE
        except Exception as exc:
            _EXT_LOAD_ERROR = f"Failed to build/load gdn2_cuda extension: {exc}"
            raise RuntimeError(_EXT_LOAD_ERROR) from exc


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


def inspect_gdn2_cuda_kernel_resources(symbol_substr: str) -> dict[str, Any]:
    """Fail-closed ``cuobjdump -res-usage`` inspection of a compiled GDN-2 CUDA kernel."""
    ext = load_gdn2_cuda_ext()
    lib_path = getattr(ext, "__file__", _EXT_LIB_PATH)
    if not lib_path or not os.path.isfile(lib_path):
        raise RuntimeError(f"Fail-closed: compiled gdn2_cuda extension .so not found ({lib_path!r})")

    report = run_cuobjdump_res_usage([lib_path])
    file_info = report["per_file"][0]
    raw_excerpt = _format_raw_cuobjdump_excerpt(file_info["stdout"], file_info["stderr"])

    if file_info["returncode"] != 0:
        raise RuntimeError(
            f"Fail-closed: cuobjdump -res-usage {lib_path} failed (rc={file_info['returncode']}):\n"
            f"{raw_excerpt}"
        )

    all_entries = report["entries"]
    if not all_entries:
        raise RuntimeError(
            f"Fail-closed: parsed 0 CUDA kernel functions from cuobjdump -res-usage {lib_path}:\n"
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
            f"Fail-closed: symbol matching {symbol_substr!r} not found in cuobjdump -res-usage {lib_path} "
            f"(parsed {len(all_entries)} kernels):\n{raw_excerpt}"
        )

    return {
        "libpath": lib_path,
        "symbol_substr": symbol_substr,
        "count": len(entries),
        "max_REG": max(e["REG"] for e in entries),
        "max_SHARED": max(e["SHARED"] for e in entries),
        "max_LOCAL": max(e["LOCAL"] for e in entries),
        "max_STACK": max(e["STACK"] for e in entries),
        "entries": entries,
    }


def _cuda_sm_version(device: Any) -> int:
    import torch

    if not torch.cuda.is_available():
        return 0
    major, minor = torch.cuda.get_device_capability(device)
    return major * 10 + minor


# =============================================================================
# M3a: Pure CUDA QKV ShortConv1d(W=4) + SiLU + QK-L2Norm Forward
# =============================================================================


def can_use_cuda_conv_norm_fwd(
    *,
    x: Any,
    weight: Any,
    bias: Optional[Any],
    prefix: Optional[Any],
    num_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    eps: float = 1e-6,
) -> Tuple[bool, str]:
    """Check whether pure CUDA M3a ``conv_silu_l2norm_w4_fwd`` can service this call."""
    import torch

    cfg = parse_gdn2_cuda_env()
    if cfg.conv_norm_fwd_mode == "0":
        return False, "disabled"
    # Yield in auto mode when caller explicitly requires TileLang conv_norm.
    if (
        cfg.conv_norm_fwd_mode == "auto"
        and os.environ.get("GDN2_REQUIRE_TILELANG_CONV_NORM", "0").strip() == "1"
    ):
        return False, "yielded_to_require_tilelang"

    reason: str | None = None
    if not x.is_cuda:
        reason = "non_cuda"
    elif _cuda_sm_version(x.device) < 80:
        reason = f"unsupported_sm={_cuda_sm_version(x.device)}"
    elif x.ndim != 3:
        reason = f"unsupported_x_ndim={x.ndim}"
    elif x.dtype != torch.bfloat16:
        reason = f"unsupported_x_dtype={x.dtype}"
    elif x.stride(2) != 1 or x.stride(1) < 0 or x.stride(0) < 0:
        reason = f"x_unsupported_stride({tuple(x.stride())})"
    elif not math.isfinite(float(eps)):
        reason = f"non_finite_eps={eps}"
    else:
        B_sz, T_len, C = x.shape
        qk_dim = int(num_heads) * int(head_k_dim)
        v_dim = int(num_v_heads) * int(head_v_dim)
        expected_c = 2 * qk_dim + v_dim
        if B_sz <= 0 or T_len <= 0:
            reason = f"empty_BT=(B={B_sz},T={T_len})"
        elif int(num_heads) <= 0 or int(num_v_heads) <= 0:
            reason = f"unsupported_heads(H={num_heads},HV={num_v_heads})"
        elif int(head_k_dim) not in (64, 128):
            reason = f"unsupported_K={head_k_dim}"
        elif int(head_v_dim) <= 0:
            reason = f"unsupported_V={head_v_dim}"
        elif (qk_dim % 128) != 0:
            reason = f"unaligned_qk_dim={qk_dim}"
        elif (v_dim % 128) != 0:
            reason = f"unaligned_v_dim={v_dim}"
        elif C != expected_c:
            reason = f"channel_mismatch(C={C},expected={expected_c})"
        elif (
            weight.ndim != 2
            or tuple(weight.shape) != (C, 4)
            or not weight.is_cuda
            or weight.device != x.device
            or not weight.is_contiguous()
            or weight.dtype not in (torch.bfloat16, torch.float32)
        ):
            reason = f"unsupported_weight(shape={tuple(weight.shape)},dtype={weight.dtype})"
        elif bias is not None and (
            not bias.is_cuda
            or bias.device != x.device
            or not bias.is_contiguous()
            or bias.ndim != 1
            or bias.numel() != C
            or bias.dtype not in (torch.bfloat16, torch.float32)
        ):
            reason = f"unsupported_bias(shape={tuple(bias.shape)},dtype={bias.dtype})"
        elif prefix is not None and (
            prefix.requires_grad
            or not prefix.is_cuda
            or prefix.device != x.device
            or prefix.ndim != 3
            or prefix.stride(2) != 1
            or prefix.stride(1) < 0
            or prefix.stride(0) < 0
            or prefix.dtype != torch.bfloat16
            or tuple(prefix.shape) != (B_sz, 3, C)
        ):
            reason = (
                f"unsupported_prefix(shape={tuple(prefix.shape)},"
                f"stride={tuple(prefix.stride())},dtype={prefix.dtype})"
            )

    if reason is not None:
        if cfg.conv_norm_fwd_require:
            raise RuntimeError(
                f"GDN2_REQUIRE_CUDA_CONV_NORM_FWD=1 but CUDA conv_norm_fwd is ineligible: {reason}"
            )
        return False, reason

    return True, "ok"


def run_cuda_conv_norm_fwd(
    *,
    x: Any,
    weight: Any,
    bias: Optional[Any],
    prefix: Optional[Any],
    num_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    eps: float = 1e-6,
) -> Tuple[Any, Any, Any]:
    """Run pure CUDA M3a ``conv_silu_l2norm_w4_fwd``, returning ``(q, k, v)``."""
    ext = load_gdn2_cuda_ext()
    q_out, k_out, v_out = ext.conv_silu_l2norm_w4_fwd(
        x,
        prefix,
        weight,
        bias,
        int(num_heads),
        int(num_v_heads),
        int(head_k_dim),
        int(head_v_dim),
        float(eps),
    )
    return q_out, k_out, v_out


# =============================================================================
# M3b: Pure CUDA QKV ShortConv1d(W=4) + SiLU + QK-L2Norm Backward
# =============================================================================


def can_use_cuda_conv_norm_bwd(
    *,
    x: Any,
    weight: Any,
    bias: Optional[Any],
    prefix: Optional[Any],
    dq: Any,
    dk: Any,
    dv: Any,
    num_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    want_single_pass: bool = True,
) -> Tuple[bool, str]:
    """Check whether pure CUDA M3b ``conv_silu_l2norm_w4_bwd`` can service this call."""
    import torch

    cfg = parse_gdn2_cuda_env()
    if cfg.conv_norm_mode == "0":
        return False, "disabled"
    # Yield in auto mode when caller explicitly requires TileLang conv_norm.
    if (
        cfg.conv_norm_mode == "auto"
        and os.environ.get("GDN2_REQUIRE_TILELANG_CONV_NORM", "0").strip() == "1"
    ):
        return False, "yielded_to_require_tilelang"

    reason: str | None = None
    if not want_single_pass:
        reason = "bwd_single_pass_disabled"
    elif not x.is_cuda:
        reason = "non_cuda"
    elif _cuda_sm_version(x.device) < 80:
        reason = f"unsupported_sm={_cuda_sm_version(x.device)}"
    elif x.ndim != 3:
        reason = f"unsupported_x_ndim={x.ndim}"
    elif x.dtype != torch.bfloat16:
        reason = f"unsupported_x_dtype={x.dtype}"
    elif x.stride(2) != 1 or x.stride(1) < 0 or x.stride(0) < 0:
        reason = f"x_unsupported_stride({tuple(x.stride())})"
    else:
        B_sz, T_len, C = x.shape
        qk_dim = int(num_heads) * int(head_k_dim)
        v_dim = int(num_v_heads) * int(head_v_dim)
        expected_c = 2 * qk_dim + v_dim
        if B_sz <= 0 or T_len <= 0:
            reason = f"empty_BT=(B={B_sz},T={T_len})"
        elif int(head_k_dim) not in (64, 128):
            reason = f"unsupported_K={head_k_dim}"
        elif qk_dim <= 0 or (qk_dim % 128) != 0:
            reason = f"unaligned_qk_dim={qk_dim}"
        elif v_dim <= 0 or (v_dim % 128) != 0:
            reason = f"unaligned_v_dim={v_dim}"
        elif C != expected_c:
            reason = f"channel_mismatch(C={C},expected={expected_c})"
        elif (
            weight.ndim != 2
            or tuple(weight.shape) != (C, 4)
            or not weight.is_cuda
            or weight.device != x.device
            or not weight.is_contiguous()
            or weight.dtype not in (torch.bfloat16, torch.float32)
        ):
            reason = f"unsupported_weight(shape={tuple(weight.shape)},dtype={weight.dtype})"
        elif bias is not None and (
            not bias.is_cuda
            or bias.device != x.device
            or not bias.is_contiguous()
            or bias.ndim != 1
            or bias.numel() != C
            or bias.dtype not in (torch.bfloat16, torch.float32)
        ):
            reason = f"unsupported_bias(shape={tuple(bias.shape)},dtype={bias.dtype})"
        elif prefix is not None and (
            prefix.requires_grad
            or not prefix.is_cuda
            or prefix.device != x.device
            or prefix.ndim != 3
            or prefix.stride(2) != 1
            or prefix.stride(1) < 0
            or prefix.stride(0) < 0
            or prefix.dtype != torch.bfloat16
            or tuple(prefix.shape) != (B_sz, 3, C)
        ):
            reason = f"unsupported_prefix(shape={tuple(prefix.shape)},stride={tuple(prefix.stride())},dtype={prefix.dtype})"
        else:
            for nm, g_t, exp_s in (
                ("dq", dq, (B_sz, T_len, int(num_heads), int(head_k_dim))),
                ("dk", dk, (B_sz, T_len, int(num_heads), int(head_k_dim))),
                ("dv", dv, (B_sz, T_len, int(num_v_heads), int(head_v_dim))),
            ):
                if (
                    g_t is None
                    or not g_t.is_cuda
                    or g_t.device != x.device
                    or g_t.dtype != torch.bfloat16
                    or not g_t.is_contiguous()
                    or tuple(g_t.shape) != exp_s
                ):
                    reason = f"unsupported_{nm}"
                    break

    if reason is not None:
        if cfg.conv_norm_require:
            raise RuntimeError(
                f"GDN2_REQUIRE_CUDA_CONV_NORM_BWD=1 but CUDA conv_norm_bwd is ineligible: {reason}"
            )
        return False, reason

    return True, "ok"


def can_use_cuda_conv_norm_bwd_e5m2(
    *,
    x: Any,
    bias: Optional[Any],
    need_db: bool,
    quantizer: Any,
) -> Tuple[bool, str]:
    """Check whether pure CUDA M3b can emit Wave 27 fused FP8 E5M2 row (+ optional col) + amax."""
    import torch

    if need_db and bias is None:
        return False, "fp8_db_without_bias"
    if _cuda_sm_version(x.device) < 89:
        return False, f"fp8_requires_sm89_got_sm{_cuda_sm_version(x.device)}"
    B_sz, T_len, C = x.shape
    if ((B_sz * T_len) % 16) != 0 or (C % 16) != 0:
        return False, f"fp8_unaligned(M={B_sz * T_len},C={C})"
    scale = getattr(quantizer, "scale", None)
    amax = getattr(quantizer, "amax", None)
    if not isinstance(scale, torch.Tensor) or not isinstance(amax, torch.Tensor):
        return False, "fp8_quantizer_missing_scale_amax"
    if (
        scale.dtype != torch.float32
        or amax.dtype != torch.float32
        or scale.numel() != 1
        or amax.numel() != 1
        or not scale.is_contiguous()
        or not amax.is_contiguous()
        or scale.device != x.device
        or amax.device != x.device
    ):
        return False, (
            f"fp8_scale_amax_layout(scale={scale.dtype}/{tuple(scale.shape)},"
            f"amax={amax.dtype}/{tuple(amax.shape)})"
        )
    try:
        import transformer_engine_torch as _tex  # type: ignore[import-not-found]

        if getattr(quantizer, "dtype", None) != _tex.DType.kFloat8E5M2:
            return False, f"fp8_quantizer_not_e5m2({getattr(quantizer, 'dtype', None)})"
    except Exception as exc:
        return False, f"fp8_te_unavailable({type(exc).__name__})"
    return True, "ok"


def run_cuda_conv_norm_bwd_bf16(
    *,
    x: Any,
    weight: Any,
    bias: Optional[Any],
    prefix: Optional[Any],
    dq: Any,
    dk: Any,
    dv: Any,
    num_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    eps: float,
    need_dx: bool = True,
    need_dw: bool = True,
    need_db: bool = True,
) -> Tuple[Optional[Any], Optional[Any], Optional[Any]]:
    """Run pure CUDA M3b BF16 conv+SiLU+L2Norm backward, returning ``(dx, dweight, dbias)``."""
    ext = load_gdn2_cuda_ext()
    eff_need_db = bool(need_db and bias is not None)
    dx_t, dw_f32, db_f32 = ext.conv_silu_l2norm_w4_bwd_bf16(
        x,
        prefix,
        weight,
        bias,
        dq,
        dk,
        dv,
        int(num_heads),
        int(num_v_heads),
        int(head_k_dim),
        int(head_v_dim),
        float(eps),
        bool(need_dx),
        bool(need_dw),
        eff_need_db,
    )
    dx = dx_t if need_dx else None
    dweight = dw_f32.to(weight.dtype) if need_dw else None
    dbias = db_f32.to(bias.dtype) if eff_need_db else None
    return dx, dweight, dbias


def run_cuda_conv_norm_bwd_e5m2(
    *,
    x: Any,
    weight: Any,
    bias: Optional[Any],
    prefix: Optional[Any],
    dq: Any,
    dk: Any,
    dv: Any,
    dx_row_e5m2: Any,
    dx_col_e5m2: Optional[Any],
    fp8_scale: Any,
    fp8_amax: Any,
    num_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    eps: float,
    need_dw: bool = True,
    need_db: bool = True,
) -> Tuple[Optional[Any], Optional[Any]]:
    """Run pure CUDA M3b FP8 E5M2 conv+SiLU+L2Norm backward, returning ``(dweight, dbias)``."""
    import torch

    ext = load_gdn2_cuda_ext()
    eff_need_db = bool(need_db and bias is not None)
    dx_row_u8 = dx_row_e5m2.view(torch.uint8)
    dx_col_u8 = None if dx_col_e5m2 is None else dx_col_e5m2.view(torch.uint8)
    dw_f32, db_f32 = ext.conv_silu_l2norm_w4_bwd_e5m2(
        x,
        prefix,
        weight,
        bias,
        dq,
        dk,
        dv,
        dx_row_u8,
        dx_col_u8,
        fp8_scale,
        fp8_amax,
        int(num_heads),
        int(num_v_heads),
        int(head_k_dim),
        int(head_v_dim),
        float(eps),
        bool(need_dw),
        eff_need_db,
    )
    dweight = dw_f32.to(weight.dtype) if need_dw else None
    dbias = db_f32.to(bias.dtype) if eff_need_db else None
    return dweight, dbias


# =============================================================================
# M1a: Pure CUDA Fused WY + Intra-Gate Backward
# =============================================================================


def can_skip_v_new_for_cuda_wy_intra(
    *,
    q: Any,
    k: Any,
    v: Any,
    b: Any,
    w_gate: Any,
    g_org: Optional[Any],
    A_log: Optional[Any],
    dt_bias: Optional[Any],
    cu_seqlens: Optional[Any],
    BT: int,
    K: int,
    V: int,
    state_v_first: bool,
    safe_gate: bool,
    use_gate_in_kernel: bool,
    cp_context: Any = None,
) -> bool:
    """Return True iff backward is guaranteed to run pure CUDA M1a (recomputes ``v_new`` on-chip)."""
    import torch

    cfg = parse_gdn2_cuda_env()
    if cfg.wy_intra_mode == "0":
        return False
    if (
        cfg.wy_intra_mode == "auto"
        and os.environ.get("GDN2_REQUIRE_TILELANG_WY_INTRA_FUSED", "0").strip() == "1"
    ):
        return False
    if os.environ.get("GDN2_BWD_FACTORED_WY", "1") != "1":
        return False
    if os.environ.get("GDN2_FUSED_BWD_INTRA_GATE", "1") != "1":
        return False
    if os.environ.get("GDN2_BWD_FUSE_DAV", "1") != "1":
        return False
    if os.environ.get("GDN2_BWD_INTERMEDIATE_BF16", "1") != "1":
        return False
    if os.environ.get("GDN2_BWD_DA_BF16", "1") != "1":
        return False
    if (
        not q.is_cuda
        or _cuda_sm_version(q.device) < 80
        or cp_context is not None
        or cu_seqlens is not None
        or BT != 64
        or K not in (32, 64)
        or V < 32
        or (V % 32) != 0
        or state_v_first
        or not safe_gate
        or not use_gate_in_kernel
        or g_org is None
        or A_log is None
    ):
        return False
    if (
        A_log.dtype not in (torch.float32, torch.bfloat16)
        or not A_log.is_cuda
        or A_log.device != q.device
        or not A_log.is_contiguous()
        or A_log.numel() != q.shape[2]
    ):
        return False
    if dt_bias is not None and (
        dt_bias.dtype not in (torch.float32, torch.bfloat16)
        or not dt_bias.is_cuda
        or dt_bias.device != q.device
        or not dt_bias.is_contiguous()
        or dt_bias.numel() != q.shape[2] * K
    ):
        return False
    for t in (q, k, v, b, w_gate, g_org):
        if t.dtype != torch.bfloat16 or not t.is_cuda or t.device != q.device or not t.is_contiguous():
            return False
    return True


def can_use_cuda_wy_intra_bwd(
    *,
    q: Any,
    k: Any,
    v: Any,
    b: Any,
    w_gate: Any,
    g_org: Optional[Any],
    Akk: Any,
    h: Any,
    do: Any,
    dh: Any,
    dv: Any,
    A_log: Optional[Any],
    dt_bias: Optional[Any],
    cu_seqlens: Optional[Any],
    BT: int,
    K: int,
    V: int,
    state_v_first: bool,
    safe_gate: bool,
    inter_dtype: Any,
    dA_dtype: Any,
) -> Tuple[bool, str]:
    """Check whether pure CUDA M1a ``wy_intra_gate_bwd`` can service this call."""
    import torch

    cfg = parse_gdn2_cuda_env()
    if cfg.wy_intra_mode == "0":
        return False, "disabled"
    if (
        cfg.wy_intra_mode == "auto"
        and os.environ.get("GDN2_REQUIRE_TILELANG_WY_INTRA_FUSED", "0").strip() == "1"
    ):
        return False, "yielded_to_require_tilelang"

    reason: str | None = None
    if not q.is_cuda:
        reason = "non_cuda"
    elif _cuda_sm_version(q.device) < 80:
        reason = f"unsupported_sm={_cuda_sm_version(q.device)}"
    elif cu_seqlens is not None:
        reason = "varlen_unsupported"
    elif BT != 64:
        reason = f"unsupported_BT={BT}"
    elif K not in (32, 64):
        reason = f"unsupported_K={K}"
    elif V < 32 or (V % 32) != 0:
        reason = f"unsupported_V={V}"
    elif state_v_first:
        reason = "state_v_first_unsupported"
    elif not safe_gate:
        reason = "safe_gate_false"
    elif inter_dtype != torch.bfloat16:
        reason = f"unsupported_inter_dtype={inter_dtype}"
    elif dA_dtype != torch.bfloat16:
        reason = f"unsupported_dA_dtype={dA_dtype}"
    elif g_org is None or A_log is None:
        reason = "missing_g_org_or_A_log"
    elif (
        A_log.dtype not in (torch.float32, torch.bfloat16)
        or not A_log.is_cuda
        or A_log.device != q.device
        or not A_log.is_contiguous()
        or A_log.numel() != q.shape[2]
    ):
        reason = f"unsupported_A_log={A_log.dtype}_contig={A_log.is_contiguous()}_numel={A_log.numel()}"
    elif dt_bias is not None and (
        dt_bias.dtype not in (torch.float32, torch.bfloat16)
        or not dt_bias.is_cuda
        or dt_bias.device != q.device
        or not dt_bias.is_contiguous()
        or dt_bias.numel() != q.shape[2] * K
    ):
        reason = (
            f"unsupported_dt_bias={dt_bias.dtype}_contig={dt_bias.is_contiguous()}_numel={dt_bias.numel()}"
        )
    else:
        bf16_inputs = (q, k, v, b, w_gate, g_org, Akk, h, do, dh, dv)
        for idx, t in enumerate(bf16_inputs):
            if t.dtype != torch.bfloat16:
                reason = f"input_{idx}_dtype={t.dtype}"
                break
            if not t.is_cuda or t.device != q.device:
                reason = f"input_{idx}_device_mismatch"
                break
            if not t.is_contiguous():
                reason = f"input_{idx}_non_contiguous"
                break

    if reason is not None:
        if cfg.wy_intra_require:
            raise RuntimeError(
                f"GDN2_REQUIRE_CUDA_WY_INTRA_BWD=1 but CUDA wy_intra_gate_bwd is ineligible: {reason}"
            )
        return False, reason

    return True, "ok"


def run_cuda_wy_intra_gate_bwd(
    *,
    q: Any,
    k: Any,
    v: Any,
    b: Any,
    w_gate: Any,
    g_org: Any,
    Akk: Any,
    h: Any,
    do: Any,
    dh: Any,
    dv: Any,
    A_log: Any,
    dt_bias: Optional[Any],
    scale: float,
    lower_bound: Optional[float],
    b_scale: float = 2.0,
    fuse_bw_sigmoid: bool = True,
    fuse_w_sigmoid: Optional[bool] = None,
) -> Tuple[Any, Any, Any, Any, Any, Any, Any, Optional[Any]]:
    """Run pure CUDA M1a ``wy_intra_gate_bwd``, returning
    ``(dv2, dw, dq2, dk2, db2, dg_out, dA_log, dt_bias_grad)``.
    """
    ext = load_gdn2_cuda_ext()
    use_lb = lower_bound is not None
    lb_f = float(lower_bound) if use_lb else 0.0
    eff_fuse_w = bool(fuse_bw_sigmoid if fuse_w_sigmoid is None else fuse_w_sigmoid)
    dv2, dw, dq2, dk2, db2, dg_out, dA_log_f32, dt_bias_f32 = ext.wy_intra_gate_bwd(
        q,
        k,
        v,
        b,
        w_gate,
        g_org,
        Akk,
        h,
        do,
        dh,
        dv,
        A_log,
        dt_bias,
        float(scale),
        bool(use_lb),
        float(lb_f),
        float(b_scale),
        bool(fuse_bw_sigmoid),
        eff_fuse_w,
    )
    dA_log = dA_log_f32.to(A_log.dtype).view_as(A_log)
    dt_bias_grad = None if dt_bias is None else dt_bias_f32.to(dt_bias.dtype).view_as(dt_bias)
    return dv2, dw, dq2, dk2, db2, dg_out, dA_log, dt_bias_grad


# =============================================================================
# M2: Pure CUDA chunk_gdn2_bwd_dhu (4-stage cp.async reverse recurrence)
# =============================================================================


def can_use_cuda_bwd_dhu(
    *,
    q: Any,
    k: Any,
    w: Any,
    do: Any,
    dv: Optional[Any] = None,
    A: Optional[Any] = None,
    g: Optional[Any] = None,
    gk: Optional[Any] = None,
    h0: Optional[Any] = None,
    dht: Optional[Any] = None,
    scale: Optional[float] = None,
    state_v_first: bool = False,
    cu_seqlens: Optional[Any] = None,
    chunk_size: int = 64,
    gk_is_last_only: bool = False,
    use_cp: bool = False,
) -> Tuple[bool, str]:
    """Check whether pure CUDA M2 ``bwd_dhu`` can service this call."""
    import torch

    cfg = parse_gdn2_cuda_env()
    if cfg.bwd_dhu_mode == "0":
        return False, "disabled"
    if use_cp:
        if cfg.bwd_dhu_require:
            raise RuntimeError(
                "GDN2_REQUIRE_CUDA_BWD_DHU=1 conflicts with active Intra-Card CP path"
            )
        return False, "yielded_to_intracard_cp"

    reason: str | None = None
    if not q.is_cuda:
        reason = "non_cuda"
    elif _cuda_sm_version(q.device) < 80:
        reason = f"unsupported_sm={_cuda_sm_version(q.device)}"
    elif cu_seqlens is not None:
        reason = "varlen_unsupported"
    elif state_v_first:
        reason = "state_v_first_unsupported"
    elif g is not None:
        reason = "scalar_g_unsupported"
    elif gk is None:
        reason = "missing_gk"
    elif int(chunk_size) != 64:
        reason = f"unsupported_BT={chunk_size}"
    elif q.ndim != 4 or k.ndim != 4 or w.ndim != 4 or do.ndim != 4:
        reason = (
            f"unsupported_ndim(q={q.ndim},k={k.ndim},w={w.ndim},do={do.ndim})"
        )
    else:
        B_sz, T_len, H, K = int(q.shape[0]), int(q.shape[1]), int(q.shape[2]), int(q.shape[3])
        HV = int(w.shape[2])
        V = int(do.shape[3])
        NT = (T_len + 63) // 64
        if B_sz <= 0 or T_len <= 0 or H <= 0 or HV <= 0:
            reason = f"empty_dims(B={B_sz},T={T_len},H={H},HV={HV})"
        elif K not in (32, 64):
            reason = f"unsupported_K={K}"
        elif V < 16 or (V % 16) != 0:
            reason = f"unsupported_V={V}"
        elif HV < H or (HV % H) != 0:
            reason = f"unsupported_GQA(H={H},HV={HV})"
        elif scale is not None and not math.isfinite(float(scale)):
            reason = f"non_finite_scale={scale}"
        else:
            for nm, t, exp_shape in (
                ("q", q, (B_sz, T_len, H, K)),
                ("k", k, (B_sz, T_len, H, K)),
                ("w", w, (B_sz, T_len, HV, K)),
                ("do", do, (B_sz, T_len, HV, V)),
            ):
                if (
                    t.dtype != torch.bfloat16
                    or not t.is_cuda
                    or t.device != q.device
                    or not t.is_contiguous()
                    or tuple(t.shape) != exp_shape
                ):
                    reason = (
                        f"unsupported_{nm}(shape={tuple(t.shape)},expected={exp_shape},"
                        f"dtype={t.dtype},contig={t.is_contiguous()},device={t.device})"
                    )
                    break

            if reason is None:
                if dv is None:
                    if A is None:
                        reason = "missing_dv_and_A"
                    elif (
                        A.dtype != torch.bfloat16
                        or not A.is_cuda
                        or A.device != q.device
                        or not A.is_contiguous()
                        or tuple(A.shape) != (B_sz, T_len, HV, 64)
                    ):
                        reason = (
                            f"unsupported_A(shape={tuple(A.shape)},dtype={A.dtype},"
                            f"contig={A.is_contiguous()},device={A.device})"
                        )
                else:
                    if (
                        dv.dtype != torch.bfloat16
                        or not dv.is_cuda
                        or dv.device != q.device
                        or not dv.is_contiguous()
                        or tuple(dv.shape) != (B_sz, T_len, HV, V)
                    ):
                        reason = (
                            f"unsupported_dv(shape={tuple(dv.shape)},dtype={dv.dtype},"
                            f"contig={dv.is_contiguous()},device={dv.device})"
                        )

            if reason is None:
                exp_gk_shape = (B_sz, NT, HV, K) if gk_is_last_only else (B_sz, T_len, HV, K)
                if (
                    gk.dtype not in (torch.float32, torch.bfloat16)
                    or not gk.is_cuda
                    or gk.device != q.device
                    or not gk.is_contiguous()
                    or tuple(gk.shape) != exp_gk_shape
                ):
                    reason = (
                        f"unsupported_gk(shape={tuple(gk.shape)},expected={exp_gk_shape},"
                        f"dtype={gk.dtype},contig={gk.is_contiguous()},device={gk.device})"
                    )

            if reason is None and dht is not None:
                if (
                    dht.dtype not in (torch.float32, torch.bfloat16)
                    or not dht.is_cuda
                    or dht.device != q.device
                    or not dht.is_contiguous()
                    or tuple(dht.shape) != (B_sz, HV, K, V)
                ):
                    reason = (
                        f"unsupported_dht(shape={tuple(dht.shape)},dtype={dht.dtype},"
                        f"contig={dht.is_contiguous()},device={dht.device})"
                    )

            if reason is None and h0 is not None:
                if (
                    h0.dtype not in (torch.float32, torch.bfloat16)
                    or not h0.is_cuda
                    or h0.device != q.device
                    or not h0.is_contiguous()
                    or tuple(h0.shape) != (B_sz, HV, K, V)
                ):
                    reason = (
                        f"unsupported_h0(shape={tuple(h0.shape)},dtype={h0.dtype},"
                        f"contig={h0.is_contiguous()},device={h0.device})"
                    )

    if reason is not None:
        if cfg.bwd_dhu_require:
            raise RuntimeError(
                f"GDN2_REQUIRE_CUDA_BWD_DHU=1 but CUDA bwd_dhu is ineligible: {reason}"
            )
        return False, reason

    return True, "ok"


def run_cuda_bwd_dhu(
    *,
    q: Any,
    k: Any,
    w: Any,
    do: Any,
    gk: Any,
    dv: Optional[Any] = None,
    A: Optional[Any] = None,
    h0: Optional[Any] = None,
    dht: Optional[Any] = None,
    scale: Optional[float] = None,
    gk_is_last_only: bool = False,
) -> Tuple[Any, Optional[Any], Any]:
    """Run pure CUDA M2 ``bwd_dhu``, returning ``(dh, dh0, dv2)``."""
    ext = load_gdn2_cuda_ext()
    K = int(q.shape[-1])
    eff_scale = float(K**-0.5) if scale is None else float(scale)
    A_arg = A if dv is None else None
    dh, dh0, dv2 = ext.bwd_dhu(
        q,
        k,
        w,
        gk,
        do,
        A_arg,
        dv,
        h0,
        dht,
        eff_scale,
        bool(gk_is_last_only),
    )
    return dh, (dh0 if h0 is not None else None), dv2


def _has_uniform_bt_stride(t: Any) -> bool:
    if t.ndim != 4:
        return True
    B_sz, T_len = int(t.shape[0]), int(t.shape[1])
    return B_sz == 1 or int(t.stride(0)) == T_len * int(t.stride(1))


def can_use_cuda_rmsnorm_gate_lowrank_bwd(
    *,
    do_tensor: Any,
    o_pre: Any,
    g0: Any,
    gw: Any,
    gb: Optional[Any],
    norm_weight: Any,
    rstd: Any,
    dg0_out: Optional[Any] = None,
    d_norm_weight_out: Optional[Any] = None,
    dg_w_out: Optional[Any] = None,
    dg_b_out: Optional[Any] = None,
    need_dg0: bool = True,
    need_nw: bool = True,
    need_dgw: bool = True,
    need_dgb: bool = False,
    accum_wgrad_inplace: bool = False,
    accum_bgrad_inplace: bool = False,
) -> Tuple[bool, str]:
    """Fail-closed eligibility check for pure CUDA M2 ``rmsnorm_gate_lowrank_bwd``."""
    cfg = parse_gdn2_cuda_env()
    if cfg.rmsnorm_gate_bwd_mode == "0":
        return False, "disabled_by_env(GDN2_CUDA_RMSNORM_GATE_BWD=0)"

    import torch

    reason: str | None = None
    if not torch.cuda.is_available():
        reason = "cuda_unavailable"
    else:
        major, minor = torch.cuda.get_device_capability()
        if (major * 10 + minor) < 80:
            reason = f"unsupported_sm_{major}{minor}"
        elif (
            do_tensor.dtype != torch.bfloat16
            or o_pre.dtype != torch.bfloat16
            or not do_tensor.is_cuda
            or not o_pre.is_cuda
            or do_tensor.device != o_pre.device
            or do_tensor.ndim not in (3, 4)
            or o_pre.ndim not in (3, 4)
            or do_tensor.stride(-1) != 1
            or o_pre.stride(-1) != 1
            or not _has_uniform_bt_stride(do_tensor)
            or not _has_uniform_bt_stride(o_pre)
        ):
            reason = "unsupported_do_or_o_pre"
        else:
            if do_tensor.ndim == 4:
                M = int(do_tensor.shape[0]) * int(do_tensor.shape[1])
                HV, V = int(do_tensor.shape[2]), int(do_tensor.shape[3])
            else:
                M, HV, V = int(do_tensor.shape[0]), int(do_tensor.shape[1]), int(do_tensor.shape[2])
            if o_pre.ndim == 4:
                Mo = int(o_pre.shape[0]) * int(o_pre.shape[1])
                HVo, Vo = int(o_pre.shape[2]), int(o_pre.shape[3])
            else:
                Mo, HVo, Vo = int(o_pre.shape[0]), int(o_pre.shape[1]), int(o_pre.shape[2])

            if M <= 0 or HV <= 0 or (Mo, HVo, Vo) != (M, HV, V):
                reason = f"shape_mismatch(do={(M, HV, V)},o_pre={(Mo, HVo, Vo)})"
            elif V <= 0 or V > 128 or (V % 16) != 0:
                reason = f"unsupported_V({V})"
            elif (
                g0.dtype != torch.bfloat16
                or not g0.is_cuda
                or g0.device != do_tensor.device
                or g0.ndim not in (2, 3)
                or g0.stride(-1) != 1
                or (g0.ndim == 3 and (int(g0.shape[0]) * int(g0.shape[1]) != M or (int(g0.shape[0]) > 1 and int(g0.stride(0)) != int(g0.shape[1]) * int(g0.stride(1)))))
                or (g0.ndim == 2 and int(g0.shape[0]) != M)
            ):
                reason = "unsupported_g0"
            else:
                R = int(g0.shape[-1])
                if R <= 0 or R > 256 or (R % 16) != 0:
                    reason = f"unsupported_R({R})"
                elif (
                    gw.dtype != torch.bfloat16
                    or not gw.is_cuda
                    or gw.device != do_tensor.device
                    or gw.ndim not in (2, 3)
                    or gw.stride(-1) != 1
                    or (gw.ndim == 2 and tuple(gw.shape) != (HV * V, R))
                    or (gw.ndim == 3 and (tuple(gw.shape) != (HV, V, R) or int(gw.stride(0)) != V * int(gw.stride(1))))
                ):
                    reason = "unsupported_gw"
                elif gb is not None and (
                    gb.dtype != torch.bfloat16
                    or not gb.is_cuda
                    or gb.device != do_tensor.device
                    or not gb.is_contiguous()
                    or int(gb.numel()) != HV * V
                ):
                    reason = "unsupported_gb"
                elif need_dgb and gb is None:
                    reason = "need_dgb_without_gb"
                elif (
                    norm_weight.dtype not in (torch.float32, torch.bfloat16)
                    or not norm_weight.is_cuda
                    or norm_weight.device != do_tensor.device
                    or not norm_weight.is_contiguous()
                    or int(norm_weight.numel()) != V
                ):
                    reason = "unsupported_norm_weight"
                elif (
                    rstd.dtype != torch.float32
                    or not rstd.is_cuda
                    or rstd.device != do_tensor.device
                    or rstd.stride(-1) != 1
                    or not (
                        (rstd.ndim == 1 and rstd.is_contiguous() and int(rstd.numel()) == M * HV)
                        or (rstd.ndim == 2 and tuple(rstd.shape) == (M, HV))
                        or (rstd.ndim == 3 and int(rstd.shape[0]) * int(rstd.shape[1]) == M and int(rstd.shape[2]) == HV and (int(rstd.shape[0]) == 1 or int(rstd.stride(0)) == int(rstd.shape[1]) * int(rstd.stride(1))))
                    )
                ):
                    reason = "unsupported_rstd"
                elif accum_wgrad_inplace and dg_w_out is None:
                    reason = "accum_wgrad_inplace_missing_out"
                elif accum_bgrad_inplace and dg_b_out is None:
                    reason = "accum_bgrad_inplace_missing_out"
                elif need_dg0 and dg0_out is not None and (
                    dg0_out.dtype != torch.bfloat16
                    or not dg0_out.is_cuda
                    or dg0_out.device != do_tensor.device
                    or dg0_out.ndim not in (2, 3)
                    or dg0_out.stride(-1) != 1
                    or int(dg0_out.shape[-1]) != R
                    or (dg0_out.ndim == 2 and int(dg0_out.shape[0]) != M)
                    or (dg0_out.ndim == 3 and (int(dg0_out.shape[0]) * int(dg0_out.shape[1]) != M or (int(dg0_out.shape[0]) > 1 and int(dg0_out.stride(0)) != int(dg0_out.shape[1]) * int(dg0_out.stride(1)))))
                ):
                    reason = "unsupported_dg0_out"
                elif need_nw and d_norm_weight_out is not None and (
                    d_norm_weight_out.dtype != norm_weight.dtype
                    or not d_norm_weight_out.is_cuda
                    or d_norm_weight_out.device != do_tensor.device
                    or not d_norm_weight_out.is_contiguous()
                    or int(d_norm_weight_out.numel()) != V
                ):
                    reason = "unsupported_d_norm_weight_out"
                elif need_dgw and dg_w_out is not None and (
                    dg_w_out.dtype not in (torch.float32, torch.bfloat16)
                    or not dg_w_out.is_cuda
                    or dg_w_out.device != do_tensor.device
                    or dg_w_out.ndim not in (2, 3)
                    or dg_w_out.stride(-1) != 1
                    or (dg_w_out.ndim == 2 and tuple(dg_w_out.shape) != (HV * V, R))
                    or (dg_w_out.ndim == 3 and (tuple(dg_w_out.shape) != (HV, V, R) or int(dg_w_out.stride(0)) != V * int(dg_w_out.stride(1))))
                ):
                    reason = "unsupported_dg_w_out"
                elif need_dgb and dg_b_out is not None and (
                    dg_b_out.dtype not in (torch.float32, torch.bfloat16)
                    or not dg_b_out.is_cuda
                    or dg_b_out.device != do_tensor.device
                    or not dg_b_out.is_contiguous()
                    or int(dg_b_out.numel()) != HV * V
                ):
                    reason = "unsupported_dg_b_out"

    if reason is not None:
        if cfg.rmsnorm_gate_bwd_require:
            raise RuntimeError(
                f"GDN2_REQUIRE_CUDA_RMSNORM_GATE_BWD=1 but CUDA rmsnorm_gate_lowrank_bwd is ineligible: {reason}"
            )
        return False, reason
    return True, "ok"


def run_cuda_rmsnorm_gate_lowrank_bwd(
    *,
    do_tensor: Any,
    o_pre: Any,
    g0: Any,
    gw: Any,
    gb: Optional[Any],
    norm_weight: Any,
    rstd: Any,
    dg0_out: Optional[Any] = None,
    d_norm_weight_out: Optional[Any] = None,
    dg_w_out: Optional[Any] = None,
    dg_b_out: Optional[Any] = None,
    need_dg0: bool = True,
    need_nw: bool = True,
    need_dgw: bool = True,
    need_dgb: bool = False,
    accum_wgrad_inplace: bool = False,
    accum_bgrad_inplace: bool = False,
    g_split: int = 16,
) -> Tuple[Any, Optional[Any], Optional[Any], Optional[Any], Optional[Any]]:
    """Run pure CUDA M2 5-in-1 ``rmsnorm_gate_lowrank_bwd``."""
    ext = load_gdn2_cuda_ext()
    do_core, dg0_res, d_nw_res, dg_w_res, dg_b_res = ext.rmsnorm_gate_lowrank_bwd(
        do_tensor,
        o_pre,
        g0,
        gw,
        gb,
        norm_weight,
        rstd,
        dg0_out,
        d_norm_weight_out,
        dg_w_out,
        dg_b_out,
        bool(need_dg0),
        bool(need_nw),
        bool(need_dgw),
        bool(need_dgb),
        bool(accum_wgrad_inplace),
        bool(accum_bgrad_inplace),
        int(g_split),
    )
    return (
        do_core,
        dg0_res if need_dg0 else None,
        d_nw_res if need_nw else None,
        dg_w_res if need_dgw else None,
        dg_b_res if need_dgb else None,
    )


def can_use_cuda_conv_lowrank_intra_wy_fwd(
    *,
    qkv_raw: Any,
    conv_prefix: Optional[Any],
    conv_weight: Any,
    conv_bias: Optional[Any],
    f0: Any,
    fw: Any,
    b0: Any,
    bw: Any,
    w0: Any,
    ww: Any,
    A_log: Any,
    dt_bias: Optional[Any],
    num_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    eps: float = 1e-6,
    scale: Optional[float] = None,
) -> Tuple[bool, str]:
    """Fail-closed eligibility check for pure CUDA M3a 4-in-1 ``conv_lowrank_intra_wy_fwd``."""
    cfg = parse_gdn2_cuda_env()
    if cfg.conv_lowrank_intra_wy_mode == "0":
        return False, "disabled_by_env(GDN2_CUDA_CONV_LOWRANK_INTRA_WY=0)"

    import torch

    reason: str | None = None
    if not torch.cuda.is_available():
        reason = "cuda_unavailable"
    else:
        major, minor = torch.cuda.get_device_capability()
        if (major * 10 + minor) < 80:
            reason = f"unsupported_sm_{major}{minor}"
        elif (
            qkv_raw.dtype != torch.bfloat16
            or not qkv_raw.is_cuda
            or qkv_raw.ndim != 3
            or qkv_raw.stride(2) != 1
            or qkv_raw.stride(0) < 0
            or qkv_raw.stride(1) < 0
        ):
            reason = "unsupported_qkv_raw"
        else:
            B_sz, T_len, C_dim = (int(qkv_raw.shape[0]), int(qkv_raw.shape[1]), int(qkv_raw.shape[2]))
            H, HV, K, V = int(num_heads), int(num_v_heads), int(head_k_dim), int(head_v_dim)
            if B_sz <= 0 or T_len <= 0 or H <= 0 or HV < H or (HV % H) != 0:
                reason = f"invalid_dims(B={B_sz},T={T_len},H={H},HV={HV})"
            elif K <= 0 or K > 64 or (K % 8) != 0:
                reason = f"unsupported_K({K})"
            elif V <= 0 or (V % 8) != 0:
                reason = f"unsupported_V({V})"
            elif C_dim != 2 * H * K + HV * V:
                reason = f"qkv_C_mismatch({C_dim}!={2 * H * K + HV * V})"
            elif not (math.isfinite(eps) and eps > 0.0 and (scale is None or math.isfinite(scale))):
                reason = "non_finite_eps_or_scale"
            elif conv_prefix is not None and (
                conv_prefix.dtype != torch.bfloat16
                or not conv_prefix.is_cuda
                or conv_prefix.device != qkv_raw.device
                or conv_prefix.ndim != 3
                or tuple(conv_prefix.shape) != (B_sz, 3, C_dim)
                or conv_prefix.stride(2) != 1
            ):
                reason = "unsupported_conv_prefix"
            else:
                cw = conv_weight.squeeze(1) if (conv_weight.ndim == 3 and int(conv_weight.shape[1]) == 1) else conv_weight
                if (
                    cw.dtype not in (torch.float32, torch.bfloat16)
                    or not cw.is_cuda
                    or cw.device != qkv_raw.device
                    or not cw.is_contiguous()
                    or tuple(cw.shape) != (C_dim, 4)
                ):
                    reason = "unsupported_conv_weight"
                elif conv_bias is not None and (
                    conv_bias.dtype not in (torch.float32, torch.bfloat16)
                    or not conv_bias.is_cuda
                    or conv_bias.device != qkv_raw.device
                    or not conv_bias.is_contiguous()
                    or int(conv_bias.numel()) != C_dim
                ):
                    reason = "unsupported_conv_bias"
                elif (
                    A_log.dtype not in (torch.float32, torch.bfloat16)
                    or not A_log.is_cuda
                    or A_log.device != qkv_raw.device
                    or not A_log.is_contiguous()
                    or int(A_log.numel()) != H
                ):
                    reason = "unsupported_A_log"
                elif dt_bias is not None and (
                    dt_bias.dtype not in (torch.float32, torch.bfloat16)
                    or not dt_bias.is_cuda
                    or dt_bias.device != qkv_raw.device
                    or not dt_bias.is_contiguous()
                    or int(dt_bias.numel()) != H * K
                ):
                    reason = "unsupported_dt_bias"
                else:
                    for name, gb_t, gw_t, exp_rows in (
                        ("f", f0, fw, H * K),
                        ("b", b0, bw, H * K),
                        ("w", w0, ww, HV * V),
                    ):
                        if (
                            gb_t.dtype != torch.bfloat16
                            or not gb_t.is_cuda
                            or gb_t.device != qkv_raw.device
                            or gb_t.ndim != 3
                            or tuple(gb_t.shape[:2]) != (B_sz, T_len)
                            or gb_t.stride(2) != 1
                            or int(gb_t.shape[2]) <= 0
                            or int(gb_t.shape[2]) > 256
                        ):
                            reason = f"unsupported_{name}0"
                            break
                        if (
                            gw_t.dtype != torch.bfloat16
                            or not gw_t.is_cuda
                            or gw_t.device != qkv_raw.device
                            or gw_t.ndim != 2
                            or tuple(gw_t.shape) != (exp_rows, int(gb_t.shape[2]))
                            or gw_t.stride(1) != 1
                        ):
                            reason = f"unsupported_{name}w"
                            break

    if reason is not None:
        if cfg.conv_lowrank_intra_wy_require:
            raise RuntimeError(
                f"GDN2_REQUIRE_CUDA_CONV_LOWRANK_INTRA_WY=1 but CUDA conv_lowrank_intra_wy_fwd is ineligible: {reason}"
            )
        return False, reason
    return True, "ok"


def run_cuda_conv_lowrank_intra_wy_fwd(
    *,
    qkv_raw: Any,
    conv_prefix: Optional[Any],
    conv_weight: Any,
    conv_bias: Optional[Any],
    f0: Any,
    fw: Any,
    b0: Any,
    bw: Any,
    w0: Any,
    ww: Any,
    A_log: Any,
    dt_bias: Optional[Any],
    num_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    eps: float = 1e-6,
    scale: Optional[float] = None,
    use_lower_bound: bool = False,
    lower_bound: float = -5.0,
    b_scale: float = 1.0,
    use_bw_sigmoid: bool = True,
    use_w_sigmoid: bool = True,
    beta_guard: bool = False,
    beta_guard_margin: float = 0.0,
    beta_guard_b_is_logits: bool = True,
    save_qkv: bool = False,
    store_akk: bool = False,
    save_b_guarded: bool = False,
) -> tuple[Any, Optional[Any], Any, Any, Any, Any, Any, Optional[Any], Optional[Any], Optional[Any], Optional[Any]]:
    """Run pure CUDA M3a 4-in-1 ``conv_lowrank_intra_wy_fwd``."""
    ext = load_gdn2_cuda_ext()
    K = int(head_k_dim)
    eff_scale = float(K**-0.5) if scale is None else float(scale)
    (
        Aqk_out,
        Akk_out,
        w_wy_out,
        u_wy_out,
        qg_out,
        kg_out,
        g_last_out,
        q_out,
        k_out,
        v_out,
        b_guarded_out,
    ) = ext.conv_lowrank_intra_wy_fwd(
        qkv_raw,
        conv_prefix,
        conv_weight,
        conv_bias,
        f0,
        fw,
        b0,
        bw,
        w0,
        ww,
        A_log,
        dt_bias,
        int(num_heads),
        int(num_v_heads),
        K,
        int(head_v_dim),
        float(eps),
        eff_scale,
        bool(use_lower_bound),
        float(lower_bound),
        float(b_scale),
        bool(use_bw_sigmoid),
        bool(use_w_sigmoid),
        bool(beta_guard),
        float(beta_guard_margin),
        bool(beta_guard_b_is_logits),
        bool(save_qkv),
        bool(store_akk),
        bool(save_b_guarded),
    )
    return (
        Aqk_out,
        Akk_out if store_akk else None,
        w_wy_out,
        u_wy_out,
        qg_out,
        kg_out,
        g_last_out,
        q_out if save_qkv else None,
        k_out if save_qkv else None,
        v_out if save_qkv else None,
        b_guarded_out if (beta_guard and save_b_guarded) else None,
    )


def can_use_cuda_recompute_gate_wy(
    *,
    q: Any,
    k: Any,
    v: Any,
    b: Any,
    w_gate: Any,
    Akk: Any,
    g_org: Any,
    A_log: Any,
    dt_bias: Optional[Any] = None,
) -> Tuple[bool, str]:
    """Fail-closed eligibility check for pure CUDA M3a derived ``recompute_gate_wy``."""
    cfg = parse_gdn2_cuda_env()
    if cfg.recompute_gate_wy_mode == "0":
        return False, "disabled_by_env(GDN2_CUDA_RECOMPUTE_GATE_WY=0)"

    import torch

    reason: str | None = None
    if not torch.cuda.is_available():
        reason = "cuda_unavailable"
    else:
        major, minor = torch.cuda.get_device_capability()
        if (major * 10 + minor) < 80:
            reason = f"unsupported_sm_{major}{minor}"
        elif q.dtype != torch.bfloat16 or not q.is_cuda or not q.is_contiguous() or q.ndim != 4:
            reason = "unsupported_q"
        else:
            B_sz, T_len, H, K = (int(q.shape[0]), int(q.shape[1]), int(q.shape[2]), int(q.shape[3]))
            if v.ndim != 4:
                reason = "unsupported_v_ndim"
            else:
                HV, V = int(v.shape[2]), int(v.shape[3])
                if B_sz <= 0 or T_len <= 0 or H <= 0 or HV < H or (HV % H) != 0:
                    reason = f"invalid_dims(B={B_sz},T={T_len},H={H},HV={HV})"
                elif K <= 0 or K > 64 or (K % 8) != 0:
                    reason = f"unsupported_K({K})"
                elif V <= 0 or (V % 8) != 0:
                    reason = f"unsupported_V({V})"
                elif k.dtype != torch.bfloat16 or not k.is_cuda or k.device != q.device or not k.is_contiguous() or tuple(k.shape) != (B_sz, T_len, H, K):
                    reason = "unsupported_k"
                elif v.dtype != torch.bfloat16 or not v.is_cuda or v.device != q.device or not v.is_contiguous() or tuple(v.shape[:2]) != (B_sz, T_len):
                    reason = "unsupported_v"
                elif Akk.dtype != torch.bfloat16 or not Akk.is_cuda or Akk.device != q.device or not Akk.is_contiguous() or tuple(Akk.shape) != (B_sz, T_len, HV, 64):
                    reason = "unsupported_Akk"
                elif b.dtype != torch.bfloat16 or not b.is_cuda or b.device != q.device or b.ndim != 4 or tuple(b.shape) != (B_sz, T_len, H, K) or b.stride(3) != 1 or b.stride(2) != K:
                    reason = "unsupported_b"
                elif w_gate.dtype != torch.bfloat16 or not w_gate.is_cuda or w_gate.device != q.device or w_gate.ndim != 4 or tuple(w_gate.shape) != (B_sz, T_len, HV, V) or w_gate.stride(3) != 1 or w_gate.stride(2) != V:
                    reason = "unsupported_w_gate"
                elif g_org.dtype != torch.bfloat16 or not g_org.is_cuda or g_org.device != q.device or g_org.ndim != 4 or tuple(g_org.shape) != (B_sz, T_len, H, K) or g_org.stride(3) != 1 or g_org.stride(2) != K:
                    reason = "unsupported_g_org"
                elif A_log.dtype not in (torch.float32, torch.bfloat16) or not A_log.is_cuda or A_log.device != q.device or not A_log.is_contiguous() or int(A_log.numel()) != H:
                    reason = "unsupported_A_log"
                elif dt_bias is not None and (dt_bias.dtype not in (torch.float32, torch.bfloat16) or not dt_bias.is_cuda or dt_bias.device != q.device or not dt_bias.is_contiguous() or int(dt_bias.numel()) != H * K):
                    reason = "unsupported_dt_bias"

    if reason is not None:
        if cfg.recompute_gate_wy_require:
            raise RuntimeError(
                f"GDN2_REQUIRE_CUDA_RECOMPUTE_GATE_WY=1 but CUDA recompute_gate_wy is ineligible: {reason}"
            )
        return False, reason
    return True, "ok"


def run_cuda_recompute_gate_wy(
    *,
    q: Any,
    k: Any,
    v: Any,
    b: Any,
    w_gate: Any,
    Akk: Any,
    g_org: Any,
    A_log: Any,
    dt_bias: Optional[Any] = None,
    use_lower_bound: bool = False,
    lower_bound: float = -5.0,
    b_scale: float = 1.0,
    use_bw_sigmoid: bool = True,
    use_w_sigmoid: bool = True,
) -> tuple[Any, Any, Any, Any, Any]:
    """Run pure CUDA ``recompute_gate_wy`` returning ``(w_wy, u_wy, qg, kg, g_last)``."""
    ext = load_gdn2_cuda_ext()
    return tuple(
        ext.recompute_gate_wy(
            q,
            k,
            v,
            b,
            w_gate,
            Akk,
            g_org,
            A_log,
            dt_bias,
            bool(use_lower_bound),
            float(lower_bound),
            float(b_scale),
            bool(use_bw_sigmoid),
            bool(use_w_sigmoid),
        )
    )


def can_use_cuda_fwd_h_o_rmsnorm(
    *,
    q: Any,
    k: Any,
    w: Any,
    u: Any,
    gk: Any,
    gk_is_last_only: bool,
    A: Any,
    h0: Optional[Any] = None,
    h_init_cp: Optional[Any] = None,
    fwd_win_len: Optional[Any] = None,
    head_has_weak_fwd: Optional[Any] = None,
    norm_weight: Optional[Any] = None,
    out_gate_full: Optional[Any] = None,
    g0: Optional[Any] = None,
    gw: Optional[Any] = None,
    gb: Optional[Any] = None,
    fp8_scale: Optional[Any] = None,
    num_partitions: int = 1,
    store_bf16_y: bool = False,
    store_fp8: bool = False,
    allow_p1_underfill: bool = False,
    sm_count: Optional[int] = None,
) -> Tuple[bool, str]:
    """Fail-closed eligibility check for pure CUDA M4b ``fwd_h_o_rmsnorm``."""
    cfg = parse_gdn2_cuda_env()
    if cfg.fwd_h_o_rmsnorm_mode == "0":
        return False, "disabled_by_env(GDN2_CUDA_FWD_H_O_RMSNORM=0)"

    import torch

    reason: str | None = None
    if not torch.cuda.is_available():
        reason = "cuda_unavailable"
    else:
        major, minor = torch.cuda.get_device_capability()
        if (major * 10 + minor) < 80:
            reason = f"unsupported_sm_{major}{minor}"
        elif q.dtype != torch.bfloat16 or not q.is_cuda or not q.is_contiguous() or q.ndim != 4:
            reason = "unsupported_q"
        else:
            B_sz, T_len, H, K = (int(q.shape[0]), int(q.shape[1]), int(q.shape[2]), int(q.shape[3]))
            NT = (T_len + 63) // 64
            if w.ndim != 4 or u.ndim != 4:
                reason = "unsupported_w_or_u_ndim"
            else:
                HV, V = int(w.shape[2]), int(u.shape[3])
                P = int(num_partitions)
                if B_sz <= 0 or T_len <= 0 or H <= 0 or HV < H or (HV % H) != 0:
                    reason = f"invalid_dims(B={B_sz},T={T_len},H={H},HV={HV})"
                elif K <= 0 or K > 64 or (K % 8) != 0:
                    reason = f"unsupported_K({K})"
                elif V <= 0 or V > 128 or (V % 8) != 0:
                    reason = f"unsupported_V({V})"
                elif P < 1 or P > NT:
                    reason = f"invalid_num_partitions(P={P},NT={NT})"
                elif store_bf16_y and store_fp8:
                    reason = "both_bf16_and_fp8_requested"
                elif k.dtype != torch.bfloat16 or not k.is_cuda or k.device != q.device or not k.is_contiguous() or tuple(k.shape) != (B_sz, T_len, H, K):
                    reason = "unsupported_k"
                elif w.dtype != torch.bfloat16 or not w.is_cuda or w.device != q.device or not w.is_contiguous() or tuple(w.shape) != (B_sz, T_len, HV, K):
                    reason = "unsupported_w"
                elif u.dtype != torch.bfloat16 or not u.is_cuda or u.device != q.device or not u.is_contiguous() or tuple(u.shape) != (B_sz, T_len, HV, V):
                    reason = "unsupported_u"
                elif A.dtype != torch.bfloat16 or not A.is_cuda or A.device != q.device or not A.is_contiguous() or tuple(A.shape) != (B_sz, T_len, HV, 64):
                    reason = "unsupported_A"
                elif (
                    gk.dtype not in (torch.float32, torch.bfloat16)
                    or not gk.is_cuda
                    or gk.device != q.device
                    or not gk.is_contiguous()
                    or tuple(gk.shape) != ((B_sz, NT, HV, K) if gk_is_last_only else (B_sz, T_len, HV, K))
                ):
                    reason = "unsupported_gk"
                elif h0 is not None and (
                    h0.dtype not in (torch.float32, torch.bfloat16)
                    or not h0.is_cuda
                    or h0.device != q.device
                    or not h0.is_contiguous()
                    or tuple(h0.shape) != (B_sz, HV, K, V)
                ):
                    reason = "unsupported_h0"
                elif P >= 2 and (
                    h_init_cp is None
                    or fwd_win_len is None
                    or head_has_weak_fwd is None
                    or h_init_cp.dtype != torch.float32
                    or not h_init_cp.is_cuda
                    or h_init_cp.device != q.device
                    or not h_init_cp.is_contiguous()
                    or tuple(h_init_cp.shape) != (B_sz, P, HV, K, V)
                    or fwd_win_len.dtype != torch.int16
                    or not fwd_win_len.is_cuda
                    or fwd_win_len.device != q.device
                    or not fwd_win_len.is_contiguous()
                    or tuple(fwd_win_len.shape) not in ((B_sz, HV, P), (B_sz * HV, P))
                    or head_has_weak_fwd.dtype != torch.uint8
                    or not head_has_weak_fwd.is_cuda
                    or head_has_weak_fwd.device != q.device
                    or not head_has_weak_fwd.is_contiguous()
                    or tuple(head_has_weak_fwd.shape) not in ((B_sz, HV), (B_sz * HV,))
                ):
                    reason = "unsupported_cp_buffers"
                elif gw is not None and (
                    g0 is None
                    or g0.dtype != torch.bfloat16
                    or not g0.is_cuda
                    or g0.device != q.device
                    or g0.ndim not in (2, 3)
                    or g0.stride(-1) != 1
                    or int(g0.shape[-1]) <= 0
                    or (int(g0.shape[-1]) % 16) != 0
                    or gw.dtype != torch.bfloat16
                    or not gw.is_cuda
                    or gw.device != q.device
                    or gw.ndim not in (2, 3)
                    or gw.stride(-1) != 1
                    or (gb is not None and (gb.dtype not in (torch.float32, torch.bfloat16) or not gb.is_cuda or gb.device != q.device or not gb.is_contiguous() or int(gb.numel()) != HV * V))
                ):
                    reason = "unsupported_lowrank_gate"
                elif (store_bf16_y or store_fp8) and (
                    norm_weight is None
                    or norm_weight.dtype not in (torch.float32, torch.bfloat16)
                    or not norm_weight.is_cuda
                    or norm_weight.device != q.device
                    or not norm_weight.is_contiguous()
                    or int(norm_weight.numel()) != V
                    or (gw is None and out_gate_full is None)
                ):
                    reason = "missing_norm_or_gate_for_store_y"
                elif out_gate_full is not None and (
                    out_gate_full.dtype != torch.bfloat16
                    or not out_gate_full.is_cuda
                    or out_gate_full.device != q.device
                    or out_gate_full.ndim != 4
                    or tuple(out_gate_full.shape) != (B_sz, T_len, HV, V)
                    or out_gate_full.stride(3) != 1
                ):
                    reason = "unsupported_out_gate_full"
                elif store_fp8 and (
                    fp8_scale is None
                    or fp8_scale.dtype != torch.float32
                    or not fp8_scale.is_cuda
                    or fp8_scale.device != q.device
                    or not fp8_scale.is_contiguous()
                    or int(fp8_scale.numel()) < 1
                ):
                    reason = "unsupported_fp8_scale"
                elif (
                    not allow_p1_underfill
                    and cfg.fwd_h_o_rmsnorm_mode == "auto"
                    and (not cfg.fwd_h_o_rmsnorm_require)
                    and P == 1
                ):
                    eff_sm_count = (
                        int(sm_count)
                        if sm_count is not None
                        else int(torch.cuda.get_device_properties(q.device).multi_processor_count)
                    )
                    if (B_sz * HV) < max(32, eff_sm_count // 2):
                        reason = "p1_underfills_sms"

    if reason is not None:
        if cfg.fwd_h_o_rmsnorm_require:
            raise RuntimeError(
                f"GDN2_REQUIRE_CUDA_FWD_H_O_RMSNORM=1 but CUDA fwd_h_o_rmsnorm is ineligible: {reason}"
            )
        return False, reason
    return True, "ok"


def run_cuda_fwd_h_o_rmsnorm(
    *,
    q: Any,
    k: Any,
    w: Any,
    u: Any,
    gk: Any,
    gk_is_last_only: bool,
    A: Any,
    h0: Optional[Any] = None,
    h_init_cp: Optional[Any] = None,
    fwd_win_len: Optional[Any] = None,
    head_has_weak_fwd: Optional[Any] = None,
    norm_weight: Optional[Any] = None,
    norm_eps: float = 1e-6,
    out_gate_full: Optional[Any] = None,
    g0: Optional[Any] = None,
    gw: Optional[Any] = None,
    gb: Optional[Any] = None,
    fp8_scale: Optional[Any] = None,
    fp8_amax_in: Optional[Any] = None,
    fp8_out_row_in: Optional[Any] = None,
    fp8_out_col_in: Optional[Any] = None,
    num_partitions: int = 1,
    scale: Optional[float] = None,
    save_h: bool = False,
    save_v_new: bool = False,
    store_ht: bool = False,
    ht_is_fp32: bool = False,
    save_o_pre: bool = False,
    store_rstd: bool = False,
    store_bf16_y: bool = False,
    store_fp8: bool = False,
    store_fp8_col: bool = False,
) -> tuple[Optional[Any], Optional[Any], Optional[Any], Optional[Any], Optional[Any], Optional[Any], Optional[Any], Optional[Any], Optional[Any]]:
    """Run pure CUDA M4b ``fwd_h_o_rmsnorm``."""
    ext = load_gdn2_cuda_ext()
    K = int(q.shape[-1])
    eff_scale = float(K**-0.5) if scale is None else float(scale)
    (
        h_out,
        v_new_out,
        ht_out,
        o_pre_out,
        rstd_out,
        bf16_y_out,
        fp8_row_res,
        fp8_col_res,
        fp8_amax_res,
    ) = ext.fwd_h_o_rmsnorm(
        q,
        k,
        w,
        u,
        gk,
        bool(gk_is_last_only),
        A,
        h0,
        h_init_cp,
        fwd_win_len,
        head_has_weak_fwd,
        norm_weight,
        float(norm_eps),
        out_gate_full,
        g0,
        gw,
        gb,
        fp8_scale,
        fp8_amax_in,
        fp8_out_row_in,
        fp8_out_col_in,
        int(num_partitions),
        eff_scale,
        bool(save_h),
        bool(save_v_new),
        bool(store_ht),
        bool(ht_is_fp32),
        bool(save_o_pre),
        bool(store_rstd),
        bool(store_bf16_y),
        bool(store_fp8),
        bool(store_fp8_col),
    )
    return (
        h_out if save_h else None,
        v_new_out if save_v_new else None,
        ht_out if store_ht else None,
        o_pre_out if save_o_pre else None,
        rstd_out if store_rstd else None,
        bf16_y_out if store_bf16_y else None,
        fp8_row_res if store_fp8 else None,
        fp8_col_res if (store_fp8 and store_fp8_col) else None,
        fp8_amax_res if store_fp8 else None,
    )


def can_use_cuda_bwd_cp_fused(
    *,
    qg: Any,
    kg: Any,
    w_wy: Any,
    g_last: Any,
    gk_is_last_only: bool,
    Aqk: Any,
    q: Any,
    k: Any,
    v: Any,
    b: Any,
    w_gate: Any,
    g_org: Any,
    Akk: Any,
    h: Any,
    do_tensor: Any,
    A_log: Any,
    dt_bias: Optional[Any] = None,
    dh_init_cp: Optional[Any] = None,
    bwd_win_len: Optional[Any] = None,
    head_has_weak_bwd: Optional[Any] = None,
    num_partitions: int = 1,
) -> Tuple[bool, str]:
    """Fail-closed eligibility check for pure CUDA M1b ``bwd_cp_fused``."""
    cfg = parse_gdn2_cuda_env()
    if cfg.bwd_cp_fused_mode == "0":
        return False, "disabled_by_env(GDN2_CUDA_BWD_CP_FUSED=0)"

    import torch

    reason: str | None = None
    if not torch.cuda.is_available():
        reason = "cuda_unavailable"
    else:
        major, minor = torch.cuda.get_device_capability()
        if (major * 10 + minor) < 80:
            reason = f"unsupported_sm_{major}{minor}"
        elif q.dtype != torch.bfloat16 or not q.is_cuda or not q.is_contiguous() or q.ndim != 4:
            reason = "unsupported_q"
        else:
            B_sz, T_len, H, K = (int(q.shape[0]), int(q.shape[1]), int(q.shape[2]), int(q.shape[3]))
            NT = (T_len + 63) // 64
            P = int(num_partitions)
            if v.ndim != 4:
                reason = "unsupported_v_ndim"
            else:
                HV, V = int(v.shape[2]), int(v.shape[3])
                if B_sz <= 0 or T_len <= 0 or H <= 0 or HV < H or (HV % H) != 0:
                    reason = f"invalid_dims(B={B_sz},T={T_len},H={H},HV={HV})"
                elif K not in (32, 64):
                    reason = f"unsupported_K({K})"
                elif V not in (32, 64, 96, 128):
                    reason = f"unsupported_V({V})"
                elif P < 1 or P > NT:
                    reason = f"invalid_num_partitions(P={P},NT={NT})"
                elif any(
                    t.dtype != torch.bfloat16 or not t.is_cuda or t.device != q.device or not t.is_contiguous() or tuple(t.shape) != (B_sz, T_len, H, K)
                    for t in (k, qg, kg, g_org)
                ):
                    reason = "unsupported_k_qg_kg_or_g_org"
                elif w_wy.dtype != torch.bfloat16 or not w_wy.is_cuda or w_wy.device != q.device or not w_wy.is_contiguous() or tuple(w_wy.shape) != (B_sz, T_len, HV, K):
                    reason = "unsupported_w_wy"
                elif v.dtype != torch.bfloat16 or not v.is_cuda or v.device != q.device or not v.is_contiguous() or tuple(v.shape[:2]) != (B_sz, T_len):
                    reason = "unsupported_v"
                elif do_tensor.dtype != torch.bfloat16 or not do_tensor.is_cuda or do_tensor.device != q.device or not do_tensor.is_contiguous() or tuple(do_tensor.shape) != (B_sz, T_len, HV, V):
                    reason = "unsupported_do"
                elif h.dtype != torch.bfloat16 or not h.is_cuda or h.device != q.device or not h.is_contiguous() or tuple(h.shape) != (B_sz, NT, HV, K, V):
                    reason = "unsupported_h"
                elif b.dtype != torch.bfloat16 or not b.is_cuda or b.device != q.device or b.ndim != 4 or tuple(b.shape) != (B_sz, T_len, H, K) or b.stride(3) != 1 or b.stride(2) != K:
                    reason = "unsupported_b"
                elif w_gate.dtype != torch.bfloat16 or not w_gate.is_cuda or w_gate.device != q.device or w_gate.ndim != 4 or tuple(w_gate.shape) != (B_sz, T_len, HV, V) or w_gate.stride(3) != 1 or w_gate.stride(2) != V:
                    reason = "unsupported_w_gate"
                elif (
                    g_last.dtype not in (torch.float32, torch.bfloat16)
                    or not g_last.is_cuda
                    or g_last.device != q.device
                    or not g_last.is_contiguous()
                    or g_last.ndim != 4
                    or int(g_last.shape[0]) != B_sz
                    or int(g_last.shape[1]) != (NT if gk_is_last_only else T_len)
                    or int(g_last.shape[2]) not in (H, HV)
                    or int(g_last.shape[3]) != K
                ):
                    reason = "unsupported_g_last"
                elif Aqk.dtype != torch.bfloat16 or not Aqk.is_cuda or Aqk.device != q.device or not Aqk.is_contiguous() or Aqk.ndim != 4 or int(Aqk.shape[0]) != B_sz or int(Aqk.shape[1]) != T_len or int(Aqk.shape[2]) not in (H, HV) or int(Aqk.shape[3]) != 64:
                    reason = "unsupported_Aqk"
                elif Akk.dtype != torch.bfloat16 or not Akk.is_cuda or Akk.device != q.device or not Akk.is_contiguous() or Akk.ndim != 4 or int(Akk.shape[0]) != B_sz or int(Akk.shape[1]) != T_len or int(Akk.shape[2]) not in (H, HV) or int(Akk.shape[3]) != 64:
                    reason = "unsupported_Akk"
                elif A_log.dtype not in (torch.float32, torch.bfloat16) or not A_log.is_cuda or A_log.device != q.device or not A_log.is_contiguous() or int(A_log.numel()) != H:
                    reason = "unsupported_A_log"
                elif dt_bias is not None and (dt_bias.dtype not in (torch.float32, torch.bfloat16) or not dt_bias.is_cuda or dt_bias.device != q.device or not dt_bias.is_contiguous() or int(dt_bias.numel()) != H * K):
                    reason = "unsupported_dt_bias"
                elif dh_init_cp is not None and (
                    dh_init_cp.dtype not in (torch.float32, torch.bfloat16)
                    or not dh_init_cp.is_cuda
                    or dh_init_cp.device != q.device
                    or not dh_init_cp.is_contiguous()
                    or tuple(dh_init_cp.shape) != (B_sz, P, HV, K, V)
                ):
                    reason = "unsupported_dh_init_cp"
                elif (bwd_win_len is not None) and (
                    head_has_weak_bwd is None
                    or bwd_win_len.dtype != torch.int16
                    or not bwd_win_len.is_cuda
                    or bwd_win_len.device != q.device
                    or not bwd_win_len.is_contiguous()
                    or tuple(bwd_win_len.shape) not in ((B_sz, HV, P), (B_sz * HV, P))
                    or head_has_weak_bwd.dtype != torch.uint8
                    or not head_has_weak_bwd.is_cuda
                    or head_has_weak_bwd.device != q.device
                    or not head_has_weak_bwd.is_contiguous()
                    or tuple(head_has_weak_bwd.shape) not in ((B_sz, HV), (B_sz * HV,))
                ):
                    reason = "unsupported_bwd_win_len"

    if reason is not None:
        if cfg.bwd_cp_fused_require:
            raise RuntimeError(
                f"GDN2_REQUIRE_CUDA_BWD_CP_FUSED=1 but CUDA bwd_cp_fused is ineligible: {reason}"
            )
        return False, reason
    return True, "ok"


def run_cuda_bwd_cp_fused(
    *,
    qg: Any,
    kg: Any,
    w_wy: Any,
    g_last: Any,
    gk_is_last_only: bool,
    Aqk: Any,
    q: Any,
    k: Any,
    v: Any,
    b: Any,
    w_gate: Any,
    g_org: Any,
    Akk: Any,
    h: Any,
    do_tensor: Any,
    A_log: Any,
    dt_bias: Optional[Any] = None,
    dh_init_cp: Optional[Any] = None,
    bwd_win_len: Optional[Any] = None,
    head_has_weak_bwd: Optional[Any] = None,
    num_partitions: int = 1,
    scale: Optional[float] = None,
    use_lower_bound: bool = False,
    lower_bound: float = -5.0,
    b_scale: float = 1.0,
    fuse_bw_sigmoid: bool = True,
    fuse_w_sigmoid: bool = True,
    need_dh0: bool = False,
) -> tuple[Any, Any, Any, Any, Any, Any, Any, Optional[Any], Optional[Any]]:
    """Run pure CUDA M1b ``bwd_cp_fused``."""
    ext = load_gdn2_cuda_ext()
    K = int(q.shape[-1])
    eff_scale = float(K**-0.5) if scale is None else float(scale)
    dq, dk, dv_out, db, dw_gate, dg_org, dA_log_f32, dt_bias_f32, dh0 = ext.bwd_cp_fused(
        qg,
        kg,
        w_wy,
        g_last,
        bool(gk_is_last_only),
        Aqk,
        q,
        k,
        v,
        b,
        w_gate,
        g_org,
        Akk,
        h,
        do_tensor,
        A_log,
        dt_bias,
        dh_init_cp,
        bwd_win_len,
        head_has_weak_bwd,
        int(num_partitions),
        eff_scale,
        bool(use_lower_bound),
        float(lower_bound),
        float(b_scale),
        bool(fuse_bw_sigmoid),
        bool(fuse_w_sigmoid),
        bool(need_dh0),
    )
    dA_log = dA_log_f32.to(A_log.dtype).view_as(A_log)
    dt_bias_grad = None if dt_bias is None else dt_bias_f32.to(dt_bias.dtype).view_as(dt_bias)
    return (
        dq,
        dk,
        dv_out,
        db,
        dw_gate,
        dg_org,
        dA_log,
        dt_bias_grad,
        dh0 if need_dh0 else None,
    )
