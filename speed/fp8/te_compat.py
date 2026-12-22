"""Unified Transformer Engine v2.10 private-API compatibility shim.

Centralizes all private TE symbol imports (previously duplicated across
modules.py, compressed_mlp.py, mla/fused_pipeline.py, and loss/fused_chunked_ce.py),
imports ``transformer_engine`` before ``transformer_engine_torch`` so wheel_lib
registration always succeeds, and reports exact missing symbols on failure.
"""

from __future__ import annotations

import os
from typing import Any, Callable

import torch

from .runtime import USE_TE, get_fp8_recipe
from .scale_inv_cache import (
    refresh_fp8_scale_inv_cache,
    reset_fp8_scale_inv_cache,
    set_fp8_scale_inv_te_hook_installed,
)
from .sm120_gemm import (
    MODE_F32_CTRL,
    MODE_NAMES,
    TILE_96x128_4W_CPASYNC,
    TILE_96x128_4W_TMA,
    fp8_sm120_gemm_tn_devscale,
    is_sm120_fp8_margin_settling,
    parse_sm120_fp8_gemm_env,
    record_sm120_fp8_gemm_bypass,
    record_sm120_fp8_gemm_fallback,
    record_sm120_fp8_gemm_hit,
    required_fp8_margin_for_mode,
    resolve_sm120_fp8_effective_mode,
    select_sm120_fp8_split_k,
    select_sm120_fp8_tile,
)

TE_HELPERS_OK: bool = False
TE_HELPERS_IMPORT_ERROR: str | None = None
TE_MISSING_SYMBOLS: tuple[str, ...] = ()

TE_FP8_CE_HELPERS_OK: bool = False
TE_FP8_CE_IMPORT_ERROR: str | None = None

_te_tex: Any = None
_te_raw_general_gemm: Any = None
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
    _te_raw_general_gemm, _e = _try_import("transformer_engine.pytorch.cpp_extensions", "general_gemm")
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
    if _te_raw_general_gemm is None:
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


_CUDA_DEV_PROPS_CACHE: dict[int, tuple[tuple[int, int], int]] = {}


def _get_cuda_dev_props(device: torch.device) -> tuple[tuple[int, int], int]:
    idx = 0 if device.index is None else int(device.index)
    cached = _CUDA_DEV_PROPS_CACHE.get(idx)
    if cached is not None:
        return cached
    props = torch.cuda.get_device_properties(idx)
    val = ((int(props.major), int(props.minor)), int(props.multi_processor_count))
    _CUDA_DEV_PROPS_CACHE[idx] = val
    return val


def _active_te_fp8_recipe() -> Any:
    recipe = get_fp8_recipe()
    if recipe is not None:
        return recipe
    if _te_FP8GlobalStateManager is not None:
        try:
            return _te_FP8GlobalStateManager.get_fp8_recipe()
        except Exception:
            return None
    return None


def _dispatch_sm120_te_general_gemm(
    raw_gemm_fn: Callable[..., Any],
    A: Any,
    B: Any,
    *args: Any,
    _gemm_fn: Callable[..., torch.Tensor] | None = None,
    _tex_mod: Any = None,
    _current_scaling_cls: Any = None,
    _recipe_fn: Callable[[], Any] | None = None,
    _device_props_fn: Callable[[torch.device], tuple[tuple[int, int], int]] | None = None,
    **kwargs: Any,
) -> Any:
    """Fail-closed SM120 FP8 TMA promotion dispatcher wrapping TE ``general_gemm``."""
    if os.environ.get("SM120_FP8_GEMM", "0").strip() == "0":
        return raw_gemm_fn(A, B, *args, **kwargs)

    cfg = parse_sm120_fp8_gemm_env()

    def _call_raw() -> Any:
        return raw_gemm_fn(A, B, *args, **kwargs)

    def _bypass(reason: str) -> Any:
        record_sm120_fp8_gemm_bypass(reason)
        return _call_raw()

    def _fallback(reason: str) -> Any:
        record_sm120_fp8_gemm_fallback(reason)
        if cfg.require:
            raise RuntimeError(
                f"SM120_REQUIRE_FP8_GEMM=1 failed (scope={cfg.scope}, mode={cfg.mode_name}, "
                f"layout={layout}): {reason}"
            )
        return _call_raw()

    layout = str(kwargs.get("layout", "TN"))
    out_dtype = kwargs.get("out_dtype", None)
    quantization_params = kwargs.get("quantization_params", None)
    gelu = bool(kwargs.get("gelu", False))
    gelu_in = kwargs.get("gelu_in", None)
    accumulate = bool(kwargs.get("accumulate", False))
    out = kwargs.get("out", None)
    bias = kwargs.get("bias", None)
    ub = kwargs.get("ub", None)
    ub_type = kwargs.get("ub_type", None)
    extra_output = kwargs.get("extra_output", None)
    bulk_overlap = bool(kwargs.get("bulk_overlap", False))
    alpha = kwargs.get("alpha", 1.0)
    beta = kwargs.get("beta", None)

    _KNOWN_KWARGS = frozenset({
        "out_dtype", "quantization_params", "gelu", "gelu_in", "accumulate",
        "layout", "out", "bias", "use_split_accumulator", "grad", "ub", "ub_type",
        "extra_output", "bulk_overlap", "alpha", "beta", "workspace",
    })
    if args or any(k not in _KNOWN_KWARGS for k in kwargs):
        return _bypass("unsupported_extra_args")
    if layout not in cfg.allowed_layouts:
        return _bypass(f"scope_excluded:{layout}")
    if (
        quantization_params is not None
        or gelu
        or gelu_in is not None
        or bias is not None
        or ub is not None
        or ub_type is not None
        or extra_output is not None
        or bulk_overlap
    ):
        return _bypass("unsupported_fused_epilogue")
    if float(alpha) != 1.0:
        return _bypass(f"unsupported_alpha:{alpha}")
    if accumulate:
        if beta is not None and float(beta) != 1.0:
            return _bypass(f"unsupported_accum_beta:{beta}")
    else:
        if beta is not None and float(beta) != 0.0:
            return _bypass(f"unsupported_beta:{beta}")

    a_scale_inv = getattr(A, "_scale_inv", None)
    b_scale_inv = getattr(B, "_scale_inv", None)
    a_fp8_dt = getattr(A, "_fp8_dtype", None)
    b_fp8_dt = getattr(B, "_fp8_dtype", None)
    if a_scale_inv is None or b_scale_inv is None or a_fp8_dt is None or b_fp8_dt is None:
        return _bypass("not_te_fp8_storage")

    tex_mod = _te_tex if _tex_mod is None else _tex_mod
    e4m3_dt = getattr(getattr(tex_mod, "DType", None), "kFloat8E4M3", None)
    if e4m3_dt is None:
        return _fallback("missing_te_e4m3_dtype_enum")
    if a_fp8_dt != e4m3_dt or b_fp8_dt != e4m3_dt:
        return _bypass("non_e4m3_operand")

    qa = getattr(A, "_quantizer", None)
    qb = getattr(B, "_quantizer", None)
    qids = tuple(id(q) for q in (qa, qb) if q is not None)
    eff_mode, mode_src = resolve_sm120_fp8_effective_mode(
        layout,
        base_mode=cfg.mode_for_layout(layout),
        quantizer_ids=qids,
    )

    cs_cls = _te_Float8CurrentScalingQuantizer if _current_scaling_cls is None else _current_scaling_cls
    if eff_mode != MODE_F32_CTRL and cs_cls is not None:
        if isinstance(qa, cs_cls) or isinstance(qb, cs_cls):
            return _bypass("current_scaling_unmargined")

    # Enforce overflow-free TE DelayedScaling margin before running FP16-acc modes.
    if eff_mode != MODE_F32_CTRL:
        if is_sm120_fp8_margin_settling():
            return _fallback("margin_settling_blocks_fp16acc")
        recipe = _active_te_fp8_recipe() if _recipe_fn is None else _recipe_fn()
        req_margin = required_fp8_margin_for_mode(eff_mode)
        is_delayed = bool(recipe is not None and callable(getattr(recipe, "delayed", None)) and recipe.delayed())
        obs_margin = int(getattr(recipe, "margin", 0)) if recipe is not None else -1
        if not is_delayed or obs_margin < req_margin:
            return _fallback(
                f"insufficient_fp8_margin(recipe={type(recipe).__name__},mode={MODE_NAMES.get(eff_mode, eff_mode)},margin={obs_margin},req={req_margin})"
            )

    # Extract row-major (a_mat [M, K], b_mat [N, K]) for TN/NN/NT without any transpose copy.
    if layout == "TN":
        a_mat = getattr(B, "_data", None)
        scale_a = b_scale_inv
        b_mat = getattr(A, "_data", None)
        scale_b = a_scale_inv
    elif layout == "NN":
        if bool(getattr(A, "_transpose_invalid", False)):
            return _fallback("a_transpose_invalid")
        a_mat = getattr(B, "_data", None)
        scale_a = b_scale_inv
        b_mat = getattr(A, "_transpose", None)
        scale_b = a_scale_inv
    elif layout == "NT":
        if bool(getattr(A, "_transpose_invalid", False)) or bool(getattr(B, "_transpose_invalid", False)):
            return _fallback("nt_transpose_invalid")
        a_mat = getattr(B, "_transpose", None)
        scale_a = b_scale_inv
        b_mat = getattr(A, "_transpose", None)
        scale_b = a_scale_inv
    else:
        return _bypass(f"unsupported_layout:{layout}")

    if not isinstance(a_mat, torch.Tensor) or not isinstance(b_mat, torch.Tensor):
        return _fallback("missing_fp8_data_tensor")

    if a_mat.ndim > 2 and a_mat.is_contiguous():
        a_mat = a_mat.view(-1, a_mat.shape[-1])
    if b_mat.ndim > 2 and b_mat.is_contiguous():
        b_mat = b_mat.view(-1, b_mat.shape[-1])
    if a_mat.ndim != 2 or b_mat.ndim != 2:
        return _fallback(f"non_2d_operands(a={tuple(a_mat.shape)},b={tuple(b_mat.shape)})")

    M, K = int(a_mat.shape[0]), int(a_mat.shape[1])
    N, K_b = int(b_mat.shape[0]), int(b_mat.shape[1])
    if K != K_b or M <= 0 or N <= 0 or K <= 0:
        return _fallback(f"shape_mismatch(a={(M, K)},b={(N, K_b)})")

    if not (a_mat.is_contiguous() and b_mat.is_contiguous()):
        return _fallback("non_contiguous_fp8_operand")
    if a_mat.device != b_mat.device:
        return _fallback("operand_device_mismatch")
    if _gemm_fn is None and not a_mat.is_cuda:
        return _fallback("non_cuda_operand")
    if (a_mat.data_ptr() & 15) != 0 or (b_mat.data_ptr() & 15) != 0:
        return _fallback("unaligned_fp8_ptr")
    if (
        not isinstance(scale_a, torch.Tensor)
        or not isinstance(scale_b, torch.Tensor)
        or scale_a.dtype != torch.float32
        or scale_b.dtype != torch.float32
        or scale_a.numel() != 1
        or scale_b.numel() != 1
        or not scale_a.is_contiguous()
        or not scale_b.is_contiguous()
        or scale_a.device != a_mat.device
        or scale_b.device != a_mat.device
    ):
        return _fallback("unsupported_scale_inv_layout")

    tile_id = select_sm120_fp8_tile(M, N, K, tile_pref=cfg.tile_pref)
    k_align = 128 if tile_id in (1, 2) else 64
    if (K % k_align) != 0:
        if cfg.tile_pref == "auto" and (K % 64) == 0:
            tile_id = TILE_96x128_4W_TMA
        else:
            return _bypass(f"k_unaligned(K={K},align={k_align})")

    dev_props_fn = _get_cuda_dev_props if _device_props_fn is None else _device_props_fn
    cc, sm_count = dev_props_fn(a_mat.device)
    if tile_id != TILE_96x128_4W_CPASYNC:
        if cc < (12, 0):
            return _fallback(f"tma_requires_sm120_got_sm{cc[0]}{cc[1]}")
    elif cc < (8, 9):
        return _fallback(f"cpasync_requires_sm89_got_sm{cc[0]}{cc[1]}")

    # For small-output, huge-K Wgrad shapes (e.g. MLA o_proj / q_b_proj / kv_b_proj / qkv_a_proj
    # and GDN2 fgbw_down), engage deterministic Split-K to saturate all SMs on RTX 5090.
    split_k = 1
    if layout == "NT" and cfg.tile_pref == "auto" and K >= 1024:
        bm = 128 if tile_id in (1, 2) else 96
        num_ctas = ((M + bm - 1) // bm) * ((N + 127) // 128)
        if num_ctas < sm_count:
            if cfg.split_k_enabled:
                split_k = select_sm120_fp8_split_k(M, N, K, tile_id=tile_id, sm_count=sm_count)
            if split_k <= 1 and K >= 4096:
                return _bypass("wgrad_underfills_sms")

    eff_out_dtype = out.dtype if out is not None else (out_dtype if out_dtype is not None else torch.bfloat16)
    if eff_out_dtype not in (torch.bfloat16, torch.float32):
        return _bypass(f"unsupported_out_dtype:{eff_out_dtype}")
    if out is not None:
        if (
            out.device != a_mat.device
            or not out.is_contiguous()
            or tuple(out.shape) != (M, N)
            or (out_dtype is not None and out.dtype != out_dtype)
        ):
            return _fallback(
                f"unsupported_out_tensor(shape={tuple(out.shape)},dtype={out.dtype},expect={(M, N)}/{out_dtype})"
            )

    gemm_fn = fp8_sm120_gemm_tn_devscale if _gemm_fn is None else _gemm_fn
    try:
        res = gemm_fn(
            a_mat,
            b_mat,
            scale_a,
            scale_b,
            out=out,
            mode=eff_mode,
            tile=tile_id,
            out_dtype=eff_out_dtype,
            accumulate=bool(accumulate),
            split_k=int(split_k),
        )
    except Exception as exc:
        return _fallback(f"kernel_exec_failed:{type(exc).__name__}:{exc}")

    record_sm120_fp8_gemm_hit(layout, tile_id, split_k=split_k, mode=eff_mode, recovery_src=mode_src)
    return (res, None, None, None)


def _sm120_aware_te_general_gemm(*args: Any, **kwargs: Any) -> Any:
    assert _te_raw_general_gemm is not None
    return _dispatch_sm120_te_general_gemm(_te_raw_general_gemm, *args, **kwargs)


if _te_raw_general_gemm is not None:
    _te_general_gemm = _sm120_aware_te_general_gemm


def _lookup_class_descriptor(cls_obj: type, attr: str) -> Any:
    for base in cls_obj.__mro__:
        if attr in base.__dict__:
            return base.__dict__[attr]
    return None


def _install_te_scale_inv_cache_hooks_on(manager_cls: Any) -> bool:
    if manager_cls is None or not isinstance(manager_cls, type):
        return False
    if getattr(manager_cls, "_speed_scale_inv_cache_hooked", False):
        return True
    reduce_desc = _lookup_class_descriptor(manager_cls, "reduce_and_update_fp8_tensors")
    if reduce_desc is None:
        return False

    if isinstance(reduce_desc, classmethod):
        _orig_reduce = reduce_desc.__func__

        @classmethod
        def _wrapped_reduce_and_update(cls, forward: bool = True, *args: Any, **kwargs: Any) -> Any:
            res = _orig_reduce(cls, forward, *args, **kwargs)
            refresh_fp8_scale_inv_cache("fwd" if bool(forward) else "bwd")
            return res

        manager_cls.reduce_and_update_fp8_tensors = _wrapped_reduce_and_update
    elif isinstance(reduce_desc, staticmethod):
        _orig_reduce_s = reduce_desc.__func__

        @staticmethod
        def _wrapped_reduce_and_update_s(forward: bool = True, *args: Any, **kwargs: Any) -> Any:
            res = _orig_reduce_s(forward, *args, **kwargs)
            refresh_fp8_scale_inv_cache("fwd" if bool(forward) else "bwd")
            return res

        manager_cls.reduce_and_update_fp8_tensors = _wrapped_reduce_and_update_s
    else:
        return False

    reset_desc = _lookup_class_descriptor(manager_cls, "reset")
    if isinstance(reset_desc, classmethod):
        _orig_reset = reset_desc.__func__

        @classmethod
        def _wrapped_reset(cls, *args: Any, **kwargs: Any) -> Any:
            res = _orig_reset(cls, *args, **kwargs)
            reset_fp8_scale_inv_cache()
            return res

        manager_cls.reset = _wrapped_reset
    elif isinstance(reset_desc, staticmethod):
        _orig_reset_s = reset_desc.__func__

        @staticmethod
        def _wrapped_reset_s(*args: Any, **kwargs: Any) -> Any:
            res = _orig_reset_s(*args, **kwargs)
            reset_fp8_scale_inv_cache()
            return res

        manager_cls.reset = _wrapped_reset_s

    manager_cls._speed_scale_inv_cache_hooked = True
    return True


def _install_te_scale_inv_cache_hooks() -> bool:
    ok = _install_te_scale_inv_cache_hooks_on(_te_FP8GlobalStateManager)
    if USE_TE and not ok:
        alt_mgr, _ = _try_import("transformer_engine.pytorch.fp8", "FP8GlobalStateManager")
        if alt_mgr is not None and alt_mgr is not _te_FP8GlobalStateManager:
            ok = _install_te_scale_inv_cache_hooks_on(alt_mgr) or ok
    set_fp8_scale_inv_te_hook_installed(ok)
    return ok


if USE_TE and _te_FP8GlobalStateManager is not None:
    _install_te_scale_inv_cache_hooks()
