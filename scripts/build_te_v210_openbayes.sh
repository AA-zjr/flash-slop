#!/usr/bin/env bash
# Build and cache pinned NVIDIA Transformer Engine v2.10 (769ed778) wheel for OpenBayes RTX 5090 (sm_120).
#
# Reuses /output/train/wheels/te_v2.10_py310_cu129_sm120/ across restarts so subsequent
# OpenBayes boots install TE in ~2 seconds with zero recompilation.
set -euo pipefail

WHEEL_DIR="${TE_WHEEL_DIR:-/output/train/wheels/te_v2.10_py310_cu129_sm120}"
TE_SRC_DIR="${TE_SRC_DIR:-/output/train/TransformerEngine}"
mkdir -p "${WHEEL_DIR}"

existing_whl="$(ls -1 "${WHEEL_DIR}"/transformer_engine-2.10.0-*.whl 2>/dev/null | head -n 1 || true)"
if [[ -n "${existing_whl}" ]]; then
    echo "[te-v2.10] Found cached wheel: ${existing_whl}"
    python3 -m pip install -q pydantic einops packaging onnxscript
    python3 -m pip install -q --no-deps --force-reinstall "${existing_whl}"
else
    if [[ ! -f "${TE_SRC_DIR}/setup.py" ]]; then
        echo "[te-v2.10] ERROR: TE v2.10 source directory missing at ${TE_SRC_DIR}" >&2
        exit 1
    fi
    echo "[te-v2.10] Installing minimal build prerequisites..."
    python3 -m pip install -q --upgrade pip wheel setuptools packaging pydantic einops onnxscript "pybind11[global]" ninja cmake

    # Auto-detect cuDNN headers/libs from system or PyTorch's bundled nvidia-cudnn-cu12
    if [[ -z "${CUDNN_PATH:-}" ]]; then
        cudnn_cand="$(python3 -c '
import glob, os, sysconfig
cands = [
    "/usr/local/cuda",
    "/usr",
]
for base in (sysconfig.get_paths().get("purelib", ""), sysconfig.get_paths().get("platlib", "")):
    if base:
        cands.append(os.path.join(base, "nvidia", "cudnn"))
for c in cands:
    if os.path.isfile(os.path.join(c, "include", "cudnn.h")):
        print(c)
        break
' || true)"
        if [[ -n "${cudnn_cand}" ]]; then
            export CUDNN_PATH="${cudnn_cand}"
            echo "[te-v2.10] Detected CUDNN_PATH=${CUDNN_PATH}"
        fi
    fi

    export NVTE_FRAMEWORK="pytorch"
    # TE v2.10 CMake strips "120" into NVTE_GENERIC_ARCHS/NVTE_SPECIFIC_ARCHS (120+120f);
    # keeping "89" alongside "120" keeps CMAKE_CUDA_ARCHITECTURES non-empty while skipping 70/80/90/100.
    export NVTE_CUDA_ARCHS="89;120"
    export TORCH_CUDA_ARCH_LIST="12.0"
    export NVTE_SKIP_SUBMODULE_CHECKS_DURING_BUILD="1"
    export NVTE_RELEASE_BUILD="0"
    export MAX_JOBS="${MAX_JOBS:-4}"
    export NVTE_BUILD_THREADS_PER_JOB="${NVTE_BUILD_THREADS_PER_JOB:-1}"

    echo "[te-v2.10] Building TransformerEngine v2.10 (NVTE_CUDA_ARCHS=${NVTE_CUDA_ARCHS}, MAX_JOBS=${MAX_JOBS}, threads/job=${NVTE_BUILD_THREADS_PER_JOB})..."
    t0="$(date +%s)"
    python3 -m pip wheel --no-build-isolation --no-deps -v -w "${WHEEL_DIR}" "${TE_SRC_DIR}"
    t1="$(date +%s)"
    echo "[te-v2.10] Wheel build completed in $((t1 - t0))s."

    existing_whl="$(ls -1 "${WHEEL_DIR}"/transformer_engine-2.10.0-*.whl 2>/dev/null | head -n 1 || true)"
    if [[ -z "${existing_whl}" ]]; then
        echo "[te-v2.10] ERROR: wheel not produced in ${WHEEL_DIR}" >&2
        ls -la "${WHEEL_DIR}" >&2
        exit 1
    fi
    python3 -m pip install -q --no-deps --force-reinstall "${existing_whl}"
fi

# Verify TE v2.10 runtime + all 22 private API symbols fail-closed
python3 - <<'PY'
import os
os.environ["TE_REQUIRE_VERSION"] = "2.10.0"
from speed.runtime.bootstrap import validate_te_version
from speed.fp8.runtime import USE_TE, TE_VERSION, TE_IMPORT_ERROR
from speed.fp8.te_compat import (
    TE_HELPERS_OK,
    TE_HELPERS_IMPORT_ERROR,
    TE_FP8_CE_HELPERS_OK,
    TE_FP8_CE_IMPORT_ERROR,
    TE_MISSING_SYMBOLS,
)
print(
    f"[te-v2.10] VERIFY: USE_TE={USE_TE} TE_VERSION={TE_VERSION} "
    f"HELPERS_OK={TE_HELPERS_OK} CE_HELPERS_OK={TE_FP8_CE_HELPERS_OK}"
)
assert USE_TE, f"USE_TE=False: {TE_IMPORT_ERROR}"
validate_te_version(actual_version=TE_VERSION)
assert TE_HELPERS_OK, f"TE_HELPERS_OK=False: missing={TE_MISSING_SYMBOLS} err={TE_HELPERS_IMPORT_ERROR}"
assert TE_FP8_CE_HELPERS_OK, f"TE_FP8_CE_HELPERS_OK=False: err={TE_FP8_CE_IMPORT_ERROR}"
print("[te-v2.10] ALL 22 PRIVATE TE API SYMBOLS VERIFIED OK!")
PY
