"""SM120 NVFP4 quantization policy, streams and the shared FP4 GEMM wrapper.

Defines which tensors are quantized row-wise vs column-wise, the weight /
activation / gradient quantizer construction, the prefetch and wgrad streams
used to overlap quantization with compute, and ``_gemm`` — the single place that
calls into Transformer Engine's NVFP4 GEMM. Every FP4 module in this package
builds on this layer.

Original module documentation, preserved verbatim from ``train.py``:

RTX 5090 / SM120 low-level NVFP4 trunk MLP research operator.

This module deliberately does not enter Transformer Engine autocast or recipe
contexts.  It owns the exact quantizers needed by the 1280 <-> 5120 trunk MLP
and calls the low-level TE normalization, activation, quantization, and GEMM
interfaces directly.

The production FP8 release does not import this file.
"""


from __future__ import annotations

from transformer_engine.pytorch.tensor.storage.nvfp4_tensor_storage import NVFP4TensorStorage

from .quant import allocate_sm120_nvfp4_buffers


from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import os
import torch
from torch import nn

# Import the package loader before its wheel-local pybind module.  The TE wheel
# keeps transformer_engine_torch inside transformer_engine/wheel_lib rather
# than at the site-packages root.
import transformer_engine  # noqa: F401
import transformer_engine_torch as tex
import triton
import triton.language as tl
from transformer_engine.pytorch.constants import DType, TE_DType
from transformer_engine.pytorch.cpp_extensions.gemm import get_cublas_workspace
from transformer_engine.pytorch.tensor import NVFP4Quantizer



@dataclass(frozen=True)
class SM120FP4Policy:
    """Numerical policy fixed to the TE NVFP4 training defaults."""

    with_rht: bool = True
    with_2d_weight_quantization: bool = True
    gradient_stochastic_rounding: bool = True
    row_scaled_activation: bool = False
    delayed_activation_scaling: bool = True
    require_fused_norm_quant: bool = True
    require_fused_silu_quant: bool = True
    require_fused_dsilu_quant: bool = True
    parallel_wgrad: bool = True


def _mark_internal(quantizer: NVFP4Quantizer, *, internal: bool) -> NVFP4Quantizer:
    quantizer.internal = bool(internal)
    quantizer.optimize_for_gemm = True
    return quantizer


def _weight_quantizer(policy: SM120FP4Policy) -> NVFP4Quantizer:
    return _mark_internal(
        NVFP4Quantizer(
            fp4_dtype=DType.kFloat4E2M1,
            rowwise=True,
            columnwise=True,
            with_rht=False,
            with_post_rht_amax=False,
            with_2d_quantization=policy.with_2d_weight_quantization,
            stochastic_rounding=False,
            row_scaled_nvfp4=False,
        ),
        # Weight tensors survive all 64 microbatches in an optimizer step.
        internal=False,
    )


def _activation_quantizer(
    policy: SM120FP4Policy,
) -> NVFP4Quantizer:
    if policy.row_scaled_activation:
        raise RuntimeError(
            "row-scaled NVFP4 is unsupported by the SM120 cuBLAS GEMM path"
        )
    return _mark_internal(
        NVFP4Quantizer(
            fp4_dtype=DType.kFloat4E2M1,
            rowwise=True,
            columnwise=True,
            with_rht=policy.with_rht,
            with_post_rht_amax=policy.with_rht,
            with_2d_quantization=False,
            stochastic_rounding=False,
            row_scaled_nvfp4=False,
        ),
        internal=True,
    )


def _gradient_quantizer(policy: SM120FP4Policy) -> NVFP4Quantizer:
    return _mark_internal(
        NVFP4Quantizer(
            fp4_dtype=DType.kFloat4E2M1,
            rowwise=True,
            columnwise=True,
            with_rht=policy.with_rht,
            with_post_rht_amax=policy.with_rht,
            with_2d_quantization=False,
            stochastic_rounding=policy.gradient_stochastic_rounding,
            row_scaled_nvfp4=False,
        ),
        internal=True,
    )


def _is_nvfp4(value: Any) -> bool:
    return "NVFP4" in type(value).__name__ and hasattr(value, "_fp4_dtype")


def _nvfp4_columnwise_only_alias(value: Any) -> NVFP4TensorStorage:
    """Return a zero-copy NVFP4 alias retaining only Wgrad-oriented data.

    Transformer Engine configures linear inputs as columnwise-only for Wgrad.
    Keeping a storage alias instead of the full forward descriptor prevents an
    autograd context from retaining the shared rowwise fprop scratch.
    """
    if not isinstance(value, NVFP4TensorStorage):
        raise TypeError(f"Expected NVFP4TensorStorage, got {type(value)!r}")
    meta = value.get_metadata()
    if meta.get("columnwise_data") is None or meta.get("columnwise_scale_inv") is None:
        raise RuntimeError("NVFP4 Wgrad alias requires columnwise payload")
    meta["rowwise_data"] = None
    meta["rowwise_scale_inv"] = None
    # The scalar amax metadata is tiny.  Keep it so delayed-scaling bookkeeping
    # remains self-contained even though the rowwise packed payload is absent.
    return NVFP4TensorStorage(**meta)


def _nvfp4_rowwise_only_alias(value: Any) -> NVFP4TensorStorage:
    """Return a zero-copy NVFP4 alias exposing only fprop-oriented data."""
    if not isinstance(value, NVFP4TensorStorage):
        raise TypeError(f"Expected NVFP4TensorStorage, got {type(value)!r}")
    meta = value.get_metadata()
    if meta.get("rowwise_data") is None or meta.get("rowwise_scale_inv") is None:
        raise RuntimeError("NVFP4 fprop alias requires rowwise payload")
    meta["columnwise_data"] = None
    meta["columnwise_scale_inv"] = None
    return NVFP4TensorStorage(**meta)


_GEMM_WORKSPACES: Dict[int, torch.Tensor] = {}
_R22_FP4_WEIGHT_PREFETCH = os.environ.get("R22_FP4_WEIGHT_PREFETCH", "1") == "1"
_R22_FP4_WGRAD_GEMM_ACCUM = os.environ.get("R22_FP4_WGRAD_GEMM_ACCUM", "0") == "1"
_R22_FP4_PREFETCH_STREAMS: Dict[int, torch.cuda.Stream] = {}

def _r22_fp4_prefetch_stream(device_index: int) -> torch.cuda.Stream:
    stream = _R22_FP4_PREFETCH_STREAMS.get(int(device_index))
    if stream is None:
        stream = torch.cuda.Stream(device=int(device_index))
        _R22_FP4_PREFETCH_STREAMS[int(device_index)] = stream
    return stream
# Concurrent Wgrad lanes need disjoint cuBLASLt scratch.  The R20 baseline used
# one auxiliary lane; R21 can split FC2 and FC1 Wgrad onto two independent
# lanes without changing the mathematical dependency graph.
_AUX_GEMM_WORKSPACES: Dict[Tuple[int, int], torch.Tensor] = {}
_WGRAD_STREAMS: Dict[Tuple[int, int], torch.cuda.Stream] = {}
_WGRAD_LANES = int(os.environ.get("SM120_FP4_WGRAD_LANES", "1"))
if _WGRAD_LANES not in (1, 2):
    raise RuntimeError("SM120_FP4_WGRAD_LANES must be 1 or 2")


def _wgrad_stream(device_index: int, lane: int = 0) -> torch.cuda.Stream:
    lane = int(lane)
    if lane < 0 or lane >= _WGRAD_LANES:
        raise RuntimeError(
            f"Wgrad lane {lane} is outside configured lane count {_WGRAD_LANES}"
        )
    key = (int(device_index), lane)
    stream = _WGRAD_STREAMS.get(key)
    if stream is None:
        stream = torch.cuda.Stream(device=device_index)
        _WGRAD_STREAMS[key] = stream
    return stream


def _mlp_wgrad_lanes() -> Tuple[int, int]:
    # lane0 owns FC2 Wgrad.  With two lanes, FC1 Wgrad can start as soon as the
    # dSiLU quantization is ready instead of waiting behind a still-running FC2
    # Wgrad.  One-lane mode is bit-for-bit the original R20 enqueue topology.
    return (0, 1 if _WGRAD_LANES >= 2 else 0)

# The two backward quantization products are scratch: each one is consumed by
# its Dgrad/Wgrad GEMMs before the autograd engine can move to the next trunk
# MLP on the same CUDA stream.  Sharing only their packed data/scale storage
# removes ~3.4 GiB at the production 32-layer/16K shape while preserving a
# private delayed-amax history and RNG counter per layer.
_SHARED_GRAD_SCRATCH_ENABLED = os.environ.get(
    "SM120_FP4_SHARED_GRAD_SCRATCH", "1"
) == "1"
_SHARED_GRAD_PACKED_STORAGE: Dict[Tuple[int, int, int], SM120NVFP4Buffers] = {}

# R20's eight MLA MLP-residual checkpoints never consume the original forward's
# FP4 fc2 input during backward: TE non-reentrant checkpointing triggers one
# complete MLP replay when ctx.saved_tensors are unpacked.  They reuse one
# packed fc2-input workspace while keeping private delayed-amax metadata.  The
# 24 KDA MLPs remain private and recompute only their BF16 FC1 output in custom
# backward.
_SHARED_RECOMPUTE_FC2_ENABLED = os.environ.get(
    "SM120_FP4_SHARED_RECOMPUTE_FC2", "1"
) == "1"
_SHARED_RECOMPUTE_FC2_PACKED_STORAGE: Dict[Tuple[int, int, int], SM120NVFP4Buffers] = {}

# R26 production memory mode.  These switches deliberately shorten activation
# lifetime without changing the canonical BF16 parameter/gradient state.
_R26_EPHEMERAL_MLP_Q_LN = os.environ.get("R26_EPHEMERAL_MLP_Q_LN", "1") == "1"
_R26_EPHEMERAL_MLP_FC2_INPUT = os.environ.get("R26_EPHEMERAL_MLP_FC2_INPUT", "1") == "1"
_R29_FUSED_FC1_SILU_FP4 = os.environ.get("R29_FUSED_FC1_SILU_FP4", "1") == "1"


def _allocate_shared_grad_buffers(tensor: torch.Tensor) -> SM120NVFP4Buffers:
    if not _SHARED_GRAD_SCRATCH_ENABLED:
        return allocate_sm120_nvfp4_buffers(tensor)
    device_index = int(tensor.device.index or 0)
    key = (device_index, int(tensor.shape[0]), int(tensor.shape[1]))
    shared = _SHARED_GRAD_PACKED_STORAGE.get(key)
    if shared is None:
        shared = allocate_sm120_nvfp4_buffers(tensor)
        _SHARED_GRAD_PACKED_STORAGE[key] = shared
        return shared
    return allocate_sm120_nvfp4_buffers(tensor, shared_storage=shared)


def _allocate_shared_recompute_fc2_buffers(tensor: torch.Tensor) -> SM120NVFP4Buffers:
    if not _SHARED_RECOMPUTE_FC2_ENABLED:
        return allocate_sm120_nvfp4_buffers(tensor)
    device_index = int(tensor.device.index or 0)
    key = (device_index, int(tensor.shape[0]), int(tensor.shape[1]))
    shared = _SHARED_RECOMPUTE_FC2_PACKED_STORAGE.get(key)
    if shared is None:
        shared = allocate_sm120_nvfp4_buffers(tensor)
        _SHARED_RECOMPUTE_FC2_PACKED_STORAGE[key] = shared
        return shared
    return allocate_sm120_nvfp4_buffers(tensor, shared_storage=shared)


def _gemm(
    a: Any,
    b: Any,
    *,
    layout: str = "TN",
    out_dtype: torch.dtype = torch.bfloat16,
    grad: bool = False,
    auxiliary_workspace: bool = False,
    auxiliary_workspace_lane: int = 0,
    out: torch.Tensor | None = None,
    accumulate: bool = False,
) -> torch.Tensor:
    transa = layout[0] == "T"
    transb = layout[1] == "T"
    device_index = int(a.device.index or 0)
    primary_workspace = _GEMM_WORKSPACES.get(device_index)
    if primary_workspace is None:
        primary_workspace = get_cublas_workspace(device_index, False, False)
        _GEMM_WORKSPACES[device_index] = primary_workspace
    if auxiliary_workspace:
        lane = int(auxiliary_workspace_lane)
        if lane < 0 or lane >= _WGRAD_LANES:
            raise RuntimeError(
                f"auxiliary GEMM workspace lane {lane} exceeds {_WGRAD_LANES}"
            )
        key = (device_index, lane)
        workspace = _AUX_GEMM_WORKSPACES.get(key)
        if workspace is None:
            # Concurrent cuBLASLt calls must never alias their scratch space.
            workspace = torch.empty_like(primary_workspace)
            _AUX_GEMM_WORKSPACES[key] = workspace
    else:
        workspace = primary_workspace
    if out is not None:
        if not out.is_contiguous():
            raise RuntimeError("R22 GEMM accumulation output must be contiguous")
        if out.dtype != out_dtype:
            raise RuntimeError(
                f"R22 GEMM output dtype mismatch: tensor={out.dtype} requested={out_dtype}"
            )
    out, _, _, _ = tex.generic_gemm(
        a,
        transa,
        b,
        transb,
        out,
        None,
        TE_DType[out_dtype],
        None,
        TE_DType[torch.bfloat16],
        False,
        None,
        grad,
        workspace,
        workspace.shape[0],
        bool(accumulate),
        False,
        comm_overlap=None,
        comm_type=None,
        extra_output=None,
        bulk_overlap=False,
        alpha=1.0,
        beta=1.0 if accumulate else 0.0,
    )
    return out


# R29 fixed-shape FC1 producer fusion. The Tensor-Core dot consumes the same
# NVFP4 rowwise data/scales as cuBLASLt, preserves the old BF16 FC1 boundary,
# applies SiLU in-register, and emits only the rowwise NVFP4 payload required by
# FC2 fprop. Backward still rebuilds its own columnwise Wgrad representation.
_R29_FC1_M = 16384
_R29_FC1_K = 1280
_R29_FC1_N = 5120
_R29_FC1_BM = 128
_R29_FC1_BN = 128
_R29_FC1_BK = 256
_R29_FC1_VEC = 16
_R29_FC1_GLOBAL_DENOM = 448.0 * 6.0
