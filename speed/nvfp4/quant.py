"""Python storage adapter for the ordinary-CUDA SM120 NVFP4 quantizer."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import torch


def is_sm120_fp4_env_enabled() -> bool:
    """Return whether SM120 NVFP4 is enabled by the active runtime environment."""
    return (
        os.environ.get("FP8_ENABLED", "0") != "1"
        and os.environ.get("SM120_FP4_ENABLED", "1") == "1"
    )


_TE_NVFP4_IMPORT_ERROR: Optional[Exception] = None
if is_sm120_fp4_env_enabled():
    from transformer_engine.pytorch.constants import DType
    from transformer_engine.pytorch.tensor.storage.nvfp4_tensor_storage import (
        NVFP4TensorStorage,
    )
else:
    try:
        from transformer_engine.pytorch.constants import DType
        from transformer_engine.pytorch.tensor.storage.nvfp4_tensor_storage import (
            NVFP4TensorStorage,
        )
    except ImportError as _exc:
        DType = None  # type: ignore[assignment]
        NVFP4TensorStorage = None  # type: ignore[assignment]
        _TE_NVFP4_IMPORT_ERROR = _exc


def _require_te_nvfp4() -> None:
    if NVFP4TensorStorage is None or DType is None:
        raise RuntimeError(
            "SM120 NVFP4 requires Transformer Engine NVFP4 support: "
            f"{_TE_NVFP4_IMPORT_ERROR}"
        )


_DEFAULT_EXTENSION_DIR = Path(__file__).resolve().parents[1] / "lib"
_extension_dir = Path(
    os.environ.get("SM120_NVFP4_EXTENSION_DIR", _DEFAULT_EXTENSION_DIR)
)
_ext: Any = None


def get_nvfp4_ext(*, load: bool = True) -> Any:
    """Return the compiled SM120 NVFP4 CUDA extension, loading on demand."""
    global _ext
    if _ext is None and load:
        if str(_extension_dir) not in sys.path:
            sys.path.insert(0, str(_extension_dir))
        try:
            import sm120_nvfp4_quant_ext as _loaded_ext
        except ImportError as exc:  # pragma: no cover - fail-closed runtime guard
            raise RuntimeError(
                f"SM120 NVFP4 extension is not available in {_extension_dir}; "
                "run the isolated build first"
            ) from exc
        _ext = _loaded_ext
    return _ext


def get_nvfp4_ext_path(*, load: bool = False) -> str:
    """Return the resolved path of the loaded SM120 NVFP4 extension, if any."""
    ext = get_nvfp4_ext(load=load)
    if ext is None:
        return ""
    return str(getattr(ext, "__file__", ""))


if is_sm120_fp4_env_enabled():
    get_nvfp4_ext(load=True)


_MODES = {"identity": 0, "silu": 1, "dsilu": 2}


@dataclass
class SM120NVFP4Buffers:
    """Persistent raw output buffers for one quantization call site."""

    row_data: torch.Tensor
    row_scale: torch.Tensor
    column_data: torch.Tensor
    column_scale: torch.Tensor
    row_amax: torch.Tensor
    column_amax: torch.Tensor
    row_amax_next: torch.Tensor
    column_amax_next: torch.Tensor
    storage: NVFP4TensorStorage


def swap_sm120_nvfp4_delayed_amax(buffers: SM120NVFP4Buffers) -> None:
    """Advance delayed scaling by exchanging the two scalar buffer pairs.

    The quantizer and every consumer GEMM are enqueued on the current CUDA
    stream.  Once the consumers have been enqueued, the next invocation may
    use the just-produced amax tensors as its active pair and recycle the old
    pair as its output.  This is a host-side descriptor update: it preserves
    the exact scalar values while avoiding six tiny device copies per MLP.

    Pointer exchange is intentionally an eager-only optimization.  A CUDA
    Graph requires stable argument addresses and is outside this backend's
    supported scope.
    """

    buffers.row_amax, buffers.row_amax_next = (
        buffers.row_amax_next,
        buffers.row_amax,
    )
    buffers.column_amax, buffers.column_amax_next = (
        buffers.column_amax_next,
        buffers.column_amax,
    )
    buffers.storage._amax_rowwise = buffers.row_amax
    buffers.storage._amax_columnwise = buffers.column_amax


def allocate_sm120_nvfp4_buffers(
    tensor: torch.Tensor,
    *,
    shared_storage: Optional[SM120NVFP4Buffers] = None,
    shared_rowwise_storage: Optional[SM120NVFP4Buffers] = None,
    shared_columnwise_storage: Optional[SM120NVFP4Buffers] = None,
) -> SM120NVFP4Buffers:
    """Allocate one graph-stable NVFP4 workspace.

    ``shared_storage`` aliases both packed orientations.  R28 additionally allows
    aliasing just one orientation.  This is useful for forward/Wgrad tensors: the
    rowwise payload is consumed by fprop immediately and can be one global scratch,
    while only the columnwise payload must survive until Wgrad.  Delayed-amax
    tensors and the storage descriptor always remain private to the caller.
    """
    _require_te_nvfp4()

    if tensor.ndim != 2:
        raise ValueError("SM120 NVFP4 buffers require a 2D tensor")
    rows, cols = map(int, tensor.shape)
    if rows <= 0 or rows % 128 or cols not in (1280, 2560, 5120, 7680):
        raise ValueError(f"Unsupported SM120 NVFP4 workspace shape: {(rows, cols)}")
    if shared_storage is not None and (
        shared_rowwise_storage is not None or shared_columnwise_storage is not None
    ):
        raise RuntimeError(
            "shared_storage cannot be combined with orientation-specific sharing"
        )
    if shared_storage is not None:
        shared_rowwise_storage = shared_storage
        shared_columnwise_storage = shared_storage

    byte_options = {"device": tensor.device, "dtype": torch.uint8}
    row_shape = (rows, cols // 2)
    row_scale_shape = (rows, ((cols // 16 + 3) // 4) * 4)
    column_shape = (cols, rows // 2)
    column_scale_shape = (cols, ((rows // 16 + 3) // 4) * 4)

    def _shared_tensor(
        owner: Optional[SM120NVFP4Buffers],
        name: str,
        shape: tuple[int, ...],
    ) -> Optional[torch.Tensor]:
        if owner is None:
            return None
        value = getattr(owner, name)
        if value is None:
            raise RuntimeError(f"Shared NVFP4 {name} is None")
        if tuple(value.shape) != tuple(shape) or value.dtype != torch.uint8:
            raise RuntimeError(
                f"Shared NVFP4 {name} mismatch: got={tuple(value.shape)}/{value.dtype}, "
                f"expected={shape}/{torch.uint8}"
            )
        if value.device != tensor.device:
            raise RuntimeError(
                f"Shared NVFP4 {name} is on {value.device}, expected {tensor.device}"
            )
        return value

    row_data = _shared_tensor(shared_rowwise_storage, "row_data", row_shape)
    row_scale = _shared_tensor(shared_rowwise_storage, "row_scale", row_scale_shape)
    column_data = _shared_tensor(shared_columnwise_storage, "column_data", column_shape)
    column_scale = _shared_tensor(
        shared_columnwise_storage, "column_scale", column_scale_shape
    )
    if row_data is None:
        row_data = torch.empty(row_shape, **byte_options)
    if row_scale is None:
        row_scale = torch.empty(row_scale_shape, **byte_options)
    if column_data is None:
        column_data = torch.empty(column_shape, **byte_options)
    if column_scale is None:
        column_scale = torch.empty(column_scale_shape, **byte_options)

    # Delayed scaling remains layer-local even when one or both packed directions
    # are shared.  These scalars are tiny and must not inherit another layer's
    # history.
    row_amax = torch.empty((1,), device=tensor.device, dtype=torch.float32)
    column_amax = torch.empty((1,), device=tensor.device, dtype=torch.float32)
    row_amax_next = torch.empty((1,), device=tensor.device, dtype=torch.float32)
    column_amax_next = torch.empty((1,), device=tensor.device, dtype=torch.float32)
    storage = NVFP4TensorStorage(
        rowwise_data=row_data,
        rowwise_scale_inv=row_scale.view(torch.float8_e4m3fn),
        columnwise_data=column_data,
        columnwise_scale_inv=column_scale.view(torch.float8_e4m3fn),
        amax_rowwise=row_amax,
        amax_columnwise=column_amax,
        fp4_dtype=DType.kFloat4E2M1,
        quantizer=None,
        with_gemm_swizzled_scales=False,
        row_scaled_nvfp4=False,
        nvfp4_use_4over6=False,
        nvfp4_e4m3_max=448,
        fake_dtype=tensor.dtype,
    )
    return SM120NVFP4Buffers(
        row_data=row_data,
        row_scale=row_scale,
        column_data=column_data,
        column_scale=column_scale,
        row_amax=row_amax,
        column_amax=column_amax,
        row_amax_next=row_amax_next,
        column_amax_next=column_amax_next,
        storage=storage,
    )


def quantize_sm120_nvfp4(
    tensor: torch.Tensor,
    *,
    quantizer: object,
    mode: str = "identity",
    auxiliary: Optional[torch.Tensor] = None,
    stochastic_rounding: bool = False,
    seed: int = 20260809,
    offset: int = 0,
    buffers: Optional[SM120NVFP4Buffers] = None,
    delayed: bool = False,
    initialize_delayed: bool = False,
    rng_offset_tensor: Optional[torch.Tensor] = None,
) -> NVFP4TensorStorage:
    _require_te_nvfp4()
    ext = get_nvfp4_ext(load=True)
    if mode not in _MODES:
        raise ValueError(f"Unsupported quantization mode: {mode}")
    if buffers is None:
        raw_buffers = ext.quantize(
            tensor,
            auxiliary,
            _MODES[mode],
            bool(stochastic_rounding),
            int(seed),
            int(offset),
        )
        row_data, row_scale, column_data, column_scale, row_amax, column_amax = raw_buffers
    else:
        if delayed:
            ext.quantize_out_delayed(
                tensor,
                auxiliary,
                _MODES[mode],
                bool(stochastic_rounding),
                int(seed),
                int(offset),
                bool(initialize_delayed),
                buffers.row_data,
                buffers.row_scale,
                buffers.column_data,
                buffers.column_scale,
                buffers.row_amax,
                buffers.column_amax,
                buffers.row_amax_next,
                buffers.column_amax_next,
                rng_offset_tensor,
            )
            return buffers.storage
        ext.quantize_out(
            tensor,
            auxiliary,
            _MODES[mode],
            bool(stochastic_rounding),
            int(seed),
            int(offset),
            buffers.row_data,
            buffers.row_scale,
            buffers.column_data,
            buffers.column_scale,
            buffers.row_amax,
            buffers.column_amax,
            rng_offset_tensor,
        )
        return buffers.storage
    # The CUDA kernel writes raw E4M3 bits.  Expose the buffers with the same
    # dtype metadata as TE without copying or converting those bits.
    row_scale = row_scale.view(torch.float8_e4m3fn)
    column_scale = column_scale.view(torch.float8_e4m3fn)
    return NVFP4TensorStorage(
        rowwise_data=row_data,
        rowwise_scale_inv=row_scale,
        columnwise_data=column_data,
        columnwise_scale_inv=column_scale,
        amax_rowwise=row_amax,
        amax_columnwise=column_amax,
        fp4_dtype=DType.kFloat4E2M1,
        quantizer=quantizer,
        with_gemm_swizzled_scales=False,
        row_scaled_nvfp4=False,
        nvfp4_use_4over6=False,
        nvfp4_e4m3_max=448,
        fake_dtype=tensor.dtype,
    )
