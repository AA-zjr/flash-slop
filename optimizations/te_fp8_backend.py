"""NVIDIA Transformer Engine FP8 backend — parked, unwired.

FP8 is not on the current compute mainline; BF16 is. The TE probe, the mutable
TE global state, ``TEManagedLinear`` and the module predicates live in
``train.bf16_gemm.optimized`` — this module must not declare its own copies, or
the ``global``-written FP8 state would diverge from the one the TE modules
actually read.

Kept here, FP8-only:
  * the TE state export required before a long-train checkpoint
  * ``_build_te_fp8_recipe`` — delayed / current / MXFP8 block-scaling recipes
  * ``apply_fp8_training_if_enabled`` — in-place conversion of selected GEMMs
"""

from __future__ import annotations

import os

import torch
from torch import nn

from ..bf16_gemm.optimized import te_backend as _te_backend
from ..bf16_gemm.optimized.module_utils import _parent_module_for_fqn
from ..bf16_gemm.optimized.te_backend import (
    TE_IMPORT_ERROR,
    TE_VERSION,
    USE_TE,
    TEDelayedScaling,
    TEFloat8CurrentScaling,
    TEFormat,
    TEMXFP8BlockScaling,
    set_te_first_microbatch,
    te,
)
from ..bf16_gemm.optimized.te_linear import TEManagedLinear

_INTEGRATED_LONG_TRAIN = os.environ.get("LONG_TRAIN", "0") == "1"


def _longtrain_require_te_state_export(model: nn.Module) -> None:
    """Fail closed if an active TE Linear cannot export its FP8 extra state."""
    if not (_INTEGRATED_LONG_TRAIN and USE_TE and _te_backend.TE_FP8_RUNTIME_ENABLED):
        return
    missing = [
        name
        for name, module in model.named_modules()
        if isinstance(module, TEManagedLinear) and "_extra_state" not in module.state_dict()
    ]
    if missing:
        raise RuntimeError(
            "long-train exact resume requires Transformer Engine _extra_state; "
            f"missing for {missing[:16]}"
        )


def _build_te_fp8_recipe(config):
    recipe_name = str(getattr(config, "fp8_recipe", "delayed")).lower()
    format_name = str(getattr(config, "fp8_format", "hybrid")).lower()
    if format_name in ("hybrid", "e4m3_e5m2"):
        fp8_format = TEFormat.HYBRID
    elif format_name in ("e4m3", "e4m3_only"):
        fp8_format = TEFormat.E4M3
    else:
        raise RuntimeError("TE_FP8_FORMAT must be one of: hybrid, e4m3")

    if recipe_name in ("delayed", "delayed_scaling", "hybrid", "tensorwise"):
        return TEDelayedScaling(
            margin=int(getattr(config, "fp8_margin", 0)),
            fp8_format=fp8_format,
            amax_history_len=max(1, int(getattr(config, "fp8_amax_history_len", 16))),
            amax_compute_algo=str(getattr(config, "fp8_amax_compute_algo", "max")),
        ), "delayed"
    if recipe_name in ("current", "current_scaling", "rowwise", "rowwise_with_gw_hp"):
        if TEFloat8CurrentScaling is None:
            raise RuntimeError("This Transformer Engine build does not provide Float8CurrentScaling")
        return TEFloat8CurrentScaling(fp8_format=fp8_format), "current"
    if recipe_name in ("mxfp8", "mx", "block32"):
        if TEMXFP8BlockScaling is None:
            raise RuntimeError("This Transformer Engine build does not provide MXFP8BlockScaling")
        return TEMXFP8BlockScaling(fp8_format=TEFormat.E4M3), "mxfp8"
    raise RuntimeError("TE_FP8_RECIPE must be one of: delayed, current, mxfp8")


_MLA_LINEAR_NAMES = {"qkv_a_proj", "q_proj", "kv_a_proj_with_mqa", "q_b_proj", "kv_b_proj", "o_proj"}
_KDA_QKV_O_NAMES = {"qkv_proj", "o_proj"}


def apply_fp8_training_if_enabled(model, config):
    """Replace selected nn.Linear modules with NVIDIA TE Linear modules."""
    enabled = bool(getattr(config, "fp8_enabled", False))
    if not enabled:
        _te_backend.TE_FP8_RUNTIME_ENABLED = False
        print("🔢 TE FP8: disabled")
        return model
    if not USE_TE:
        raise RuntimeError(
            "FP8_ENABLED=1 requested, but NVIDIA Transformer Engine is unavailable. "
            "Install it with: pip install --no-build-isolation 'transformer_engine[pytorch]'. "
            f"Import error: {TE_IMPORT_ERROR}"
        )

    if hasattr(te, "is_fp8_available"):
        try:
            available, reason = te.is_fp8_available(return_reason=True)
        except TypeError:
            available, reason = bool(te.is_fp8_available()), ""
        if not available:
            raise RuntimeError(f"Transformer Engine FP8 is unavailable on this GPU/runtime: {reason}")
    if str(getattr(config, "fp8_recipe", "delayed")).lower() == "mxfp8" and hasattr(te, "is_mxfp8_available"):
        try:
            mx_available, mx_reason = te.is_mxfp8_available(return_reason=True)
        except TypeError:
            mx_available, mx_reason = bool(te.is_mxfp8_available()), ""
        if not mx_available:
            raise RuntimeError(f"Transformer Engine MXFP8 is unavailable on this GPU/runtime: {mx_reason}")

    scope = str(getattr(config, "fp8_scope", "mlp_mla_kda_qkv_o")).lower()
    valid_scopes = {
        "mlp", "mla_proj", "mlp_mla", "kda_qkv_o", "mlp_kda_qkv_o",
        "mlp_mla_kda_qkv_o", "attn_proj", "all_linear",
    }
    if scope not in valid_scopes:
        raise RuntimeError(f"FP8_SCOPE must be one of {sorted(valid_scopes)}, got {scope!r}")

    def _attn_linear_matches(fqn, names, kind):
        if ".attn." not in fqn or fqn.split(".")[-1] not in names:
            return False
        try:
            parent = _parent_module_for_fqn(model, fqn)
        except Exception:
            return False
        return getattr(parent, "attention_kind", "") == kind

    def _selected(fqn, mod):
        if not isinstance(mod, nn.Linear):
            return False
        if fqn == "lm_head" or fqn.startswith("transformer.wte"):
            return False
        if (not bool(getattr(config, "fp8_include_mtp", False))) and fqn.startswith("mtp_modules."):
            return False
        if bool(getattr(config, "mla_fuse_gate_o_proj", True)) and fqn.endswith(".attn.o_proj"):
            try:
                parent = _parent_module_for_fqn(model, fqn)
            except Exception:
                parent = None
            if getattr(parent, "attention_kind", "") == "native_mla":
                return False
        # TE FP8 GEMMs require both feature dimensions to be divisible by 16.
        if int(mod.in_features) % 16 != 0 or int(mod.out_features) % 16 != 0:
            return False
        is_mla = _attn_linear_matches(fqn, _MLA_LINEAR_NAMES, "native_mla")
        is_kda_qkv_o = _attn_linear_matches(fqn, _KDA_QKV_O_NAMES, "kda")
        if scope == "mlp":
            return ".mlp." in fqn
        if scope == "mla_proj":
            return is_mla
        if scope == "mlp_mla":
            return ".mlp." in fqn or is_mla
        if scope == "kda_qkv_o":
            return is_kda_qkv_o
        if scope == "mlp_kda_qkv_o":
            return ".mlp." in fqn or is_kda_qkv_o
        if scope == "mlp_mla_kda_qkv_o":
            return ".mlp." in fqn or is_mla or is_kda_qkv_o
        if scope == "attn_proj":
            return ".mlp." in fqn or ".attn." in fqn
        return True

    recipe, normalized_recipe_name = _build_te_fp8_recipe(config)
    config.fp8_recipe = normalized_recipe_name
    converted_names = []
    for fqn, old in list(model.named_modules()):
        if not _selected(fqn, old):
            continue
        parent = _parent_module_for_fqn(model, fqn)
        child_name = fqn.split(".")[-1]
        kwargs = {
            "bias": old.bias is not None,
            "params_dtype": old.weight.dtype,
            "device": old.weight.device,
        }
        try:
            new = TEManagedLinear(old.in_features, old.out_features, **kwargs)
        except TypeError:
            # Older TE releases lack one of the newer kwargs.
            kwargs.pop("params_dtype", None)
            new = TEManagedLinear(old.in_features, old.out_features, **kwargs).to(dtype=old.weight.dtype)
        with torch.no_grad():
            new.weight.copy_(old.weight)
            if old.bias is not None and new.bias is not None:
                new.bias.copy_(old.bias)
        new.weight.requires_grad_(old.weight.requires_grad)
        if old.bias is not None and new.bias is not None:
            new.bias.requires_grad_(old.bias.requires_grad)
        new.train(old.training)
        parent._modules[child_name] = new
        converted_names.append(fqn)

    already_fused_mlp = any(getattr(m, "is_fused_mlp", False) for m in model.modules())
    if not converted_names and not already_fused_mlp:
        raise RuntimeError("FP8_ENABLED=1 but no eligible Linear modules matched FP8_SCOPE")

    _te_backend.TE_FP8_RECIPE_OBJECT = recipe
    _te_backend.TE_FP8_CACHE_WEIGHTS = bool(getattr(config, "fp8_cache_weights", True))
    _te_backend.TE_FP8_RUNTIME_ENABLED = True
    set_te_first_microbatch(True)
    print(
        f"🔢 TE FP8: enabled | TE={TE_VERSION} | recipe={normalized_recipe_name} | "
        f"format={getattr(config, 'fp8_format', 'hybrid')} | scope={scope} | "
        f"cache_weights={_te_backend.TE_FP8_CACHE_WEIGHTS} | include_mtp={bool(getattr(config, 'fp8_include_mtp', False))} | "
        f"converted_linear={len(converted_names)}"
    )
    print("   TE FP8 sample modules: " + ", ".join(converted_names[:12]) + (" ..." if len(converted_names) > 12 else ""))
    return model
