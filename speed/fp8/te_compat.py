"""Unified Transformer Engine v2.10 private-API compatibility shim.

Centralizes all private TE symbol imports (previously duplicated across
modules.py, compressed_mlp.py, mla/fused_pipeline.py, and loss/fused_chunked_ce.py),
imports ``transformer_engine`` before ``transformer_engine_torch`` so wheel_lib
registration always succeeds, and reports exact missing symbols on failure.
"""

from __future__ import annotations

from typing import Any

import torch

from .runtime import USE_TE

TE_HELPERS_OK: bool = False
TE_HELPERS_IMPORT_ERROR: str | None = None
TE_MISSING_SYMBOLS: tuple[str, ...] = ()

TE_FP8_CE_HELPERS_OK: bool = False
TE_FP8_CE_IMPORT_ERROR: str | None = None

_te_tex: Any = None
_te_general_gemm: Any = None
_te_apply_normalization: Any = None
_te_FP8GlobalStateManager: Any = None
_te_QuantizedTensor: Any = None
_te_QuantizedTensorStorage: Any = None
_te_Float8TensorStorage: Any = None
_te_Float8CurrentScalingQuantizer: Any = None
_te_prepare_for_saving: Any = None
_te_restore_from_saved: Any = None
_te_in_recompute_phase: Any = None
_te_is_recompute_enabled: Any = None
_te_is_graph_capturing: Any = None
_te_cast_if_needed: Any = None
_te_clear_tensor_data: Any = None
_te_requires_grad: Any = None
_te_is_cpu_offload_enabled: Any = None
_te_is_custom: Any = None
_te_acc_fprop: bool = False
_te_acc_dgrad: bool = False
_te_acc_wgrad: bool = False


def _try_import(mod_path: str, attr: str | None = None) -> tuple[Any, str | None]:
    try:
        mod = __import__(mod_path, fromlist=[attr] if attr else [])
        return (getattr(mod, attr) if attr else mod), None
    except Exception as exc:
        label = f"{mod_path}.{attr}" if attr else mod_path
        return None, f"{label}: {exc!r}"


if USE_TE:
    _missing: list[str] = []
    # Always import top-level transformer_engine before transformer_engine_torch
    # so wheel_lib shared libraries are registered in Python's loader.
    _, _root_err = _try_import("transformer_engine.pytorch")
    if _root_err is not None:
        _missing.append(_root_err)

    _te_tex, _e = _try_import("transformer_engine_torch")
    if _e:
        _missing.append(_e)
    _te_general_gemm, _e = _try_import("transformer_engine.pytorch.cpp_extensions", "general_gemm")
    if _e:
        _missing.append(_e)
    _te_apply_normalization, _e = _try_import(
        "transformer_engine.pytorch.module._common", "apply_normalization"
    )
    if _e:
        _missing.append(_e)
    for _attr_src, _target in (
        ("_2X_ACC_FPROP", "_te_acc_fprop"),
        ("_2X_ACC_DGRAD", "_te_acc_dgrad"),
        ("_2X_ACC_WGRAD", "_te_acc_wgrad"),
    ):
        _val, _e = _try_import("transformer_engine.pytorch.module.base", _attr_src)
        if _e:
            _missing.append(_e)
        else:
            globals()[_target] = bool(_val)
    _te_FP8GlobalStateManager, _e = _try_import(
        "transformer_engine.pytorch.quantization", "FP8GlobalStateManager"
    )
    if _e:
        _missing.append(_e)
    for _attr_src, _target in (
        ("QuantizedTensor", "_te_QuantizedTensor"),
        ("QuantizedTensorStorage", "_te_QuantizedTensorStorage"),
        ("prepare_for_saving", "_te_prepare_for_saving"),
        ("restore_from_saved", "_te_restore_from_saved"),
    ):
        _val, _e = _try_import("transformer_engine.pytorch.quantized_tensor", _attr_src)
        if _e:
            _missing.append(_e)
        else:
            globals()[_target] = _val

    _te_Float8TensorStorage, _e1 = _try_import(
        "transformer_engine.pytorch.tensor.storage.float8_tensor_storage", "Float8TensorStorage"
    )
    if _e1:
        _te_Float8TensorStorage, _e2 = _try_import(
            "transformer_engine.pytorch.tensor.float8_tensor", "Float8TensorStorage"
        )
        if _e2:
            _missing.append(f"{_e1}; fallback={_e2}")

    _te_Float8CurrentScalingQuantizer, _ce_e1 = _try_import(
        "transformer_engine.pytorch.tensor.float8_tensor", "Float8CurrentScalingQuantizer"
    )
    if _ce_e1:
        _te_Float8CurrentScalingQuantizer, _ce_e2 = _try_import(
            "transformer_engine.pytorch.quantized_tensor", "Float8CurrentScalingQuantizer"
        )
    else:
        _ce_e2 = None

    for _mod_path, _attr_src, _target in (
        ("transformer_engine.pytorch.distributed", "in_fp8_activation_recompute_phase", "_te_in_recompute_phase"),
        ("transformer_engine.pytorch.distributed", "is_fp8_activation_recompute_enabled", "_te_is_recompute_enabled"),
        ("transformer_engine.pytorch.graph", "is_graph_capturing", "_te_is_graph_capturing"),
        ("transformer_engine.pytorch.utils", "cast_if_needed", "_te_cast_if_needed"),
        ("transformer_engine.pytorch.utils", "clear_tensor_data", "_te_clear_tensor_data"),
        ("transformer_engine.pytorch.utils", "requires_grad", "_te_requires_grad"),
        ("transformer_engine.pytorch.cpu_offload", "is_cpu_offload_enabled", "_te_is_cpu_offload_enabled"),
        ("transformer_engine.pytorch.tensor.utils", "is_custom", "_te_is_custom"),
    ):
        _val, _e = _try_import(_mod_path, _attr_src)
        if _e:
            _missing.append(_e)
        else:
            globals()[_target] = _val

    TE_MISSING_SYMBOLS = tuple(_missing)
    TE_HELPERS_OK = len(_missing) == 0
    if not TE_HELPERS_OK:
        TE_HELPERS_IMPORT_ERROR = "; ".join(_missing)

    _ce_missing: list[str] = []
    if _te_tex is None:
        _ce_missing.append("transformer_engine_torch")
    if _te_general_gemm is None:
        _ce_missing.append("general_gemm")
    if _te_Float8TensorStorage is None:
        _ce_missing.append("Float8TensorStorage")
    if _te_Float8CurrentScalingQuantizer is None:
        _ce_missing.append(f"Float8CurrentScalingQuantizer({_ce_e1}; {_ce_e2})")
    if _te_clear_tensor_data is None:
        _ce_missing.append("clear_tensor_data")
    TE_FP8_CE_HELPERS_OK = len(_ce_missing) == 0
    if not TE_FP8_CE_HELPERS_OK:
        TE_FP8_CE_IMPORT_ERROR = "; ".join(_ce_missing)


def _wrap_fp8_storage(
    row_fp8: torch.Tensor | None,
    col_fp8: torch.Tensor | None,
    quantizer: Any,
    scale_inv: torch.Tensor,
    fp8_dtype: Any,
) -> Any:
    """Wrap rowwise/colwise raw uint8/E4M3 buffers in a TE Float8TensorStorage."""
    return _te_Float8TensorStorage(
        data=row_fp8.view(torch.uint8) if row_fp8 is not None else None,
        fp8_scale_inv=scale_inv,
        fp8_dtype=fp8_dtype,
        data_transpose=col_fp8.view(torch.uint8) if col_fp8 is not None else None,
        quantizer=quantizer,
    )


def _get_te_quantized_weight(
    mod: Any,
    weight: torch.Tensor,
    weight_quantizer: Any,
    *,
    is_first_microbatch: bool | None,
    skip_fp8_weight_update: torch.Tensor | None,
    columnwise_usage: bool,
    activation_dtype: torch.dtype,
):
    is_weight_q = isinstance(weight, _te_QuantizedTensor)
    if is_weight_q:
        weight_quantizer = weight._quantizer
    elif weight_quantizer is not None:
        weight_quantizer.set_usage(rowwise=True, columnwise=columnwise_usage)
    update_ws = is_first_microbatch is None or bool(is_first_microbatch)
    weightmat = mod.get_weight_workspace(
        tensor=weight,
        quantizer=weight_quantizer,
        cache_name=(None if is_first_microbatch is None else "weight"),
        update_workspace=update_ws,
        skip_update_flag=skip_fp8_weight_update,
        fsdp_group=mod.fsdp_group,
        workspace_dtype=activation_dtype,
    )
    weightmat.update_usage(rowwise_usage=True)
    return weightmat


def _quantize_te_grad(grad: torch.Tensor, quantizer: Any, *, need_wgrad: bool):
    grad_2d = grad.reshape(-1, grad.shape[-1]).contiguous()
    # TE's quantize kernel requires rowwise=True whenever quantizing gradients.
    quantizer.set_usage(rowwise=True, columnwise=need_wgrad)
    return quantizer(grad_2d)
