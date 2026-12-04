"""Shared SM120 NVFP4 quantization policy, GEMM workspace/stream dispatch,
shared scratch allocation, and lazy long-train slot restoration.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import torch

from .quant import (
    NVFP4TensorStorage,
    SM120NVFP4Buffers,
    _require_te_nvfp4,
    allocate_sm120_nvfp4_buffers,
    is_sm120_fp4_env_enabled,
)

# Import the package loader before its wheel-local pybind module.  The TE wheel
# keeps transformer_engine_torch inside transformer_engine/wheel_lib rather
# than at the site-packages root.
_TE_POLICY_IMPORT_ERROR: Optional[Exception] = None
if is_sm120_fp4_env_enabled():
    import transformer_engine  # noqa: F401
    import transformer_engine_torch as tex
    from transformer_engine.pytorch.constants import DType, TE_DType
    from transformer_engine.pytorch.cpp_extensions.gemm import get_cublas_workspace
    from transformer_engine.pytorch.tensor import NVFP4Quantizer
else:
    try:
        import transformer_engine  # noqa: F401
        import transformer_engine_torch as tex
        from transformer_engine.pytorch.constants import DType, TE_DType
        from transformer_engine.pytorch.cpp_extensions.gemm import get_cublas_workspace
        from transformer_engine.pytorch.tensor import NVFP4Quantizer
    except ImportError as _exc:
        tex = None  # type: ignore[assignment]
        DType = None  # type: ignore[assignment]
        TE_DType = None  # type: ignore[assignment]
        get_cublas_workspace = None  # type: ignore[assignment]
        NVFP4Quantizer = None  # type: ignore[assignment]
        _TE_POLICY_IMPORT_ERROR = _exc


def _require_te_policy() -> None:
    if (
        tex is None
        or DType is None
        or TE_DType is None
        or get_cublas_workspace is None
        or NVFP4Quantizer is None
    ):
        raise RuntimeError(
            "SM120 NVFP4 requires Transformer Engine NVFP4/GEMM support: "
            f"{_TE_POLICY_IMPORT_ERROR}"
        )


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
    _require_te_policy()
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
    _require_te_policy()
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
    _require_te_policy()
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
    _require_te_nvfp4()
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
    _require_te_nvfp4()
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
_SHARED_GRAD_SCRATCH_ENABLED = (
    os.environ.get("SM120_FP4_SHARED_GRAD_SCRATCH", "1") == "1"
)
_SHARED_GRAD_PACKED_STORAGE: Dict[Tuple[int, int, int], SM120NVFP4Buffers] = {}

# R20's eight MLA MLP-residual checkpoints never consume the original forward's
# FP4 fc2 input during backward: TE non-reentrant checkpointing triggers one
# complete MLP replay when ctx.saved_tensors are unpacked.  They reuse one
# packed fc2-input workspace while keeping private delayed-amax metadata.  The
# 24 KDA MLPs remain private and recompute only their BF16 FC1 output in custom
# backward.
_SHARED_RECOMPUTE_FC2_ENABLED = (
    os.environ.get("SM120_FP4_SHARED_RECOMPUTE_FC2", "1") == "1"
)
_SHARED_RECOMPUTE_FC2_PACKED_STORAGE: Dict[Tuple[int, int, int], SM120NVFP4Buffers] = {}

# R26 production memory mode.  These switches deliberately shorten activation
# lifetime without changing the canonical BF16 parameter/gradient state.
_R26_EPHEMERAL_MLP_Q_LN = os.environ.get("R26_EPHEMERAL_MLP_Q_LN", "1") == "1"
_R26_EPHEMERAL_MLP_FC2_INPUT = (
    os.environ.get("R26_EPHEMERAL_MLP_FC2_INPUT", "1") == "1"
)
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
    _require_te_policy()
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


def _longtrain_module_expected_slots(module: Any) -> set[str]:
    expected = getattr(module, "_fp4_expected_slots", None)
    if expected is not None:
        return set(expected)
    return set()


@torch.no_grad()
def _longtrain_restore_fp4_slot_if_pending(module: Any, slot: str) -> None:
    pending = getattr(module, "_longtrain_pending_runtime_state", None)
    if not pending:
        return
    slots = pending.get("slots", {})
    if slot not in slots:
        raise RuntimeError(
            f"long-train FP4 resume has no saved state for {type(module).__name__}/{slot}"
        )
    buffers = module._quant_buffers[slot]
    saved = slots[slot]
    for name in ("row_amax", "column_amax", "row_amax_next", "column_amax_next"):
        target = getattr(buffers, name)
        value = saved[name]
        if not isinstance(value, torch.Tensor) or value.numel() != target.numel():
            raise RuntimeError(
                f"long-train FP4 saved {name} mismatch for {type(module).__name__}/{slot}"
            )
        target.copy_(value.to(device=target.device, dtype=target.dtype))
    module._delayed_initialized[slot] = bool(saved.get("delayed_initialized", False))
    saved_sr = pending.get("sr_offsets", {}).get(slot)
    if saved_sr is not None:
        offset = module._sr_offset_tensor(slot, buffers.row_amax.device)
        offset.copy_(saved_sr.to(device=offset.device, dtype=offset.dtype))
        if getattr(module, "_is_release_trunk_fp4_mlp", False):
            module._r20_last_audited_sr_offsets[slot] = int(saved_sr.item())
    restored = set(pending.get("_restored_slots", ()))
    restored.add(slot)
    pending["_restored_slots"] = sorted(restored)
    if restored == _longtrain_module_expected_slots(module):
        module._longtrain_pending_runtime_state = None
