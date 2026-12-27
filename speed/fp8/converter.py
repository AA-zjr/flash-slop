from __future__ import annotations

import os
from typing import Any

import torch
import torch.nn as nn

from speed.runtime.logging import log_rank0, log_verbose

from .modules import (
    PaddedTEManagedLinear,
    TEManagedLinear,
    is_te_fp8_module,
    is_te_fused_mlp,
    is_te_fused_norm_linear,
    is_te_linear,
    is_te_padded_linear,
    parent_module_for_fqn,
)
from .runtime import (
    TE_IMPORT_ERROR,
    TE_VERSION,
    USE_TE,
    build_te_fp8_recipe,
    configure_fp8_runtime,
    get_fp8_cache_weights,
    is_fp8_runtime_enabled,
    te,
)

VALID_FP8_SCOPES: tuple[str, ...] = (
    "mlp",
    "mla_proj",
    "mlp_mla",
    "kda_qkv_o",
    "mlp_kda_qkv_o",
    "mlp_mla_kda_qkv_o",
    "attn_proj",
    "all_linear",
)

_MLA_IN_SCOPES = frozenset({"mla_proj", "mlp_mla", "mlp_mla_kda_qkv_o", "attn_proj", "all_linear"})
_LINEAR_ATTN_IN_SCOPES = frozenset(
    {"kda_qkv_o", "mlp_kda_qkv_o", "mlp_mla_kda_qkv_o", "attn_proj", "all_linear"}
)
_MTP_PROJ_IN_SCOPES = frozenset(
    {"mlp", "mlp_mla", "mlp_kda_qkv_o", "mlp_mla_kda_qkv_o", "attn_proj", "all_linear"}
)


def _logical_2d_param_count(module: Any) -> int:
    """Count logical 2D weight parameters of a TE module (excluding output padding)."""
    if is_te_padded_linear(module):
        weight = getattr(module, "weight", None)
        if weight is not None and getattr(weight, "ndim", 0) == 2:
            return int(module.logical_out_features) * int(weight.size(1))
    total = 0
    for _, param in module.named_parameters(recurse=False):
        if param is not None and getattr(param, "ndim", 0) == 2:
            total += int(param.numel())
    return total


def _resolve_attn_owner(model: nn.Module, fqn: str) -> tuple[Any | None, str]:
    """Return (enclosing_attn_module, relative_child_path) if fqn lives inside `.attn.`."""
    parts = str(fqn).split(".")
    if "attn" not in parts:
        return None, parts[-1]
    attn_idx = parts.index("attn")
    if attn_idx == len(parts) - 1:
        return None, parts[-1]
    cur: Any = model
    for part in parts[: attn_idx + 1]:
        modules = getattr(cur, "_modules", {})
        cur = modules[part] if part in modules else getattr(cur, part)
    return cur, ".".join(parts[attn_idx + 1 :])


def _classify_component(model: nn.Module, fqn: str) -> str:
    if fqn == "lm_head":
        return "lm_head"
    if fqn.startswith("mtp_modules."):
        return "mtp"
    if ".mlp" in fqn:
        return "mlp"
    attn_mod, _ = _resolve_attn_owner(model, fqn)
    if attn_mod is not None:
        kind = getattr(attn_mod, "attention_kind", "")
        if kind == "gdn2":
            return "gdn2"
        if kind == "kda":
            return "kda"
        if kind == "native_mla":
            return "mla"
    return "other"


def _read_precision_policies(config: Any) -> dict[str, str]:
    policies = {
        "gdn2_decay": str(getattr(config, "gdn2_decay_precision", "bf16")).lower(),
        "gdn2_bw": str(getattr(config, "gdn2_bw_precision", "fp8")).lower(),
        "gdn2_out_gate": str(getattr(config, "gdn2_out_gate_precision", "bf16")).lower(),
        "gdn2_fgbw_down": str(getattr(config, "gdn2_fgbw_down_precision", "bf16")).lower(),
        "mla_qkv_a": str(getattr(config, "mla_qkv_a_precision", "bf16")).lower(),
    }
    for key, val in policies.items():
        if val not in ("bf16", "fp8"):
            raise RuntimeError(f"Invalid FP8 precision policy {key}={val!r}; expected 'bf16' or 'fp8'")
    return policies


def summarize_fp8_coverage(model: nn.Module) -> dict[str, Any]:
    """Return truthful runtime and structural TE FP8 matrix coverage for `model`."""
    te_linear_count = 0
    te_padded_linear_count = 0
    te_fused_mlp_count = 0
    te_fused_norm_linear_count = 0
    bf16_hidden_linear_count = 0
    lm_head_linear_count = 0
    te_fp8_hidden_2d_params = 0
    bf16_hidden_2d_params = 0
    padded_linear_names: list[str] = []

    components: dict[str, dict[str, Any]] = {
        name: {
            "fp8_params": 0,
            "bf16_params": 0,
            "fp8_pct": 0.0,
            "fp8_modules": 0,
            "bf16_modules": 0,
        }
        for name in ("mlp", "gdn2", "kda", "mla", "mtp", "lm_head", "other")
    }

    for fqn, mod in model.named_modules():
        if is_te_linear(mod):
            te_linear_count += 1
            if is_te_padded_linear(mod):
                te_padded_linear_count += 1
                padded_linear_names.append(fqn)
            p = _logical_2d_param_count(mod)
            te_fp8_hidden_2d_params += p
            comp = components[_classify_component(model, fqn)]
            comp["fp8_params"] += p
            comp["fp8_modules"] += 1
        elif is_te_fused_mlp(mod):
            te_fused_mlp_count += 1
            p = _logical_2d_param_count(mod)
            te_fp8_hidden_2d_params += p
            comp = components[_classify_component(model, fqn)]
            comp["fp8_params"] += p
            comp["fp8_modules"] += 1
        elif is_te_fused_norm_linear(mod):
            te_fused_norm_linear_count += 1
            p = _logical_2d_param_count(mod)
            te_fp8_hidden_2d_params += p
            comp = components[_classify_component(model, fqn)]
            comp["fp8_params"] += p
            comp["fp8_modules"] += 1
        elif type(mod) is nn.Linear:
            if fqn == "lm_head":
                lm_head_linear_count += 1
                weight = getattr(mod, "weight", None)
                if weight is not None:
                    components["lm_head"]["bf16_params"] += int(weight.numel())
                components["lm_head"]["bf16_modules"] += 1
            elif fqn.startswith("transformer.wte"):
                continue
            else:
                bf16_hidden_linear_count += 1
                weight = getattr(mod, "weight", None)
                p = int(weight.numel()) if weight is not None else 0
                bf16_hidden_2d_params += p
                comp = components[_classify_component(model, fqn)]
                comp["bf16_params"] += p
                comp["bf16_modules"] += 1

    runtime_enabled = is_fp8_runtime_enabled()
    for comp in components.values():
        tot = comp["fp8_params"] + comp["bf16_params"]
        comp["fp8_pct"] = (
            100.0 * float(comp["fp8_params"]) / float(tot)
            if (tot > 0 and runtime_enabled)
            else 0.0
        )

    total_hidden_2d = te_fp8_hidden_2d_params + bf16_hidden_2d_params
    structural_pct = (
        100.0 * float(te_fp8_hidden_2d_params) / float(total_hidden_2d)
        if total_hidden_2d > 0
        else 0.0
    )
    return {
        "runtime_enabled": runtime_enabled,
        "te_linear_count": te_linear_count,
        "te_padded_linear_count": te_padded_linear_count,
        "te_fused_mlp_count": te_fused_mlp_count,
        "te_fused_norm_linear_count": te_fused_norm_linear_count,
        "bf16_hidden_linear_count": bf16_hidden_linear_count,
        "lm_head_linear_count": lm_head_linear_count,
        "te_fp8_hidden_2d_params": te_fp8_hidden_2d_params,
        "bf16_hidden_2d_params": bf16_hidden_2d_params,
        "structural_te_hidden_2d_pct": structural_pct,
        "active_fp8_hidden_2d_pct": structural_pct if runtime_enabled else 0.0,
        "padded_linear_names": padded_linear_names,
        "unaligned_in_skipped_names": list(
            getattr(model, "_te_fp8_unaligned_in_skipped", ())
        ),
        "by_component": components,
    }


def apply_fp8_training_if_enabled(model: nn.Module, config: Any) -> nn.Module:
    """Replace selected nn.Linear modules with NVIDIA TE Linear modules."""
    enabled = bool(getattr(config, "fp8_enabled", False))
    if not enabled:
        configure_fp8_runtime(enabled=False)
        model._te_fp8_padded_linear_count = 0
        model._te_fp8_unaligned_in_skipped = []
        log_rank0("🔢 TE FP8: disabled")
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
            raise RuntimeError(
                f"Transformer Engine FP8 is unavailable on this GPU/runtime: {reason}"
            )
    if (
        str(getattr(config, "fp8_recipe", "delayed")).lower() == "mxfp8"
        and hasattr(te, "is_mxfp8_available")
    ):
        try:
            mx_available, mx_reason = te.is_mxfp8_available(return_reason=True)
        except TypeError:
            mx_available, mx_reason = bool(te.is_mxfp8_available()), ""
        if not mx_available:
            raise RuntimeError(
                f"Transformer Engine MXFP8 is unavailable on this GPU/runtime: {mx_reason}"
            )

    scope = str(getattr(config, "fp8_scope", "mlp_kda_qkv_o")).lower()
    if scope not in VALID_FP8_SCOPES:
        raise RuntimeError(
            f"FP8_SCOPE must be one of {sorted(VALID_FP8_SCOPES)}, got {scope!r}"
        )

    policies = _read_precision_policies(config)
    require_full_coverage = bool(getattr(config, "fp8_require_full_coverage", False))

    if scope in _MLA_IN_SCOPES and os.environ.get("LANDMARK_MLA_UNIFIED", "0") == "1":
        raise RuntimeError(
            "FP8_ENABLED=1 with MLA in FP8_SCOPE is incompatible with LANDMARK_MLA_UNIFIED=1 "
            "(unified MLA requires ordinary BF16 nn.Linear and raw torch.mm). "
            "Set LANDMARK_MLA_UNIFIED=0 or exclude MLA from FP8_SCOPE."
        )

    recipe, normalized_recipe_name = build_te_fp8_recipe(config)
    config.fp8_recipe = normalized_recipe_name
    converted_names: list[str] = []
    padded_names: list[str] = []
    unaligned_in_skipped_names: list[str] = []
    mla_o_proj_fused_skipped: list[str] = []

    def _is_native_mla_linear_fqn(fqn: str) -> bool:
        attn_mod, rel = _resolve_attn_owner(model, fqn)
        if attn_mod is None or getattr(attn_mod, "attention_kind", "") != "native_mla":
            return False
        if rel in {"q_b_proj", "kv_b_proj", "kv_mem_b_proj", "o_proj", "q_proj"}:
            return True
        if rel in {"qkv_a_proj", "q_a_proj", "kv_a_proj_with_mqa", "kv_mem_a_proj"}:
            return policies["mla_qkv_a"] == "fp8"
        return False

    def _is_kda_or_gdn2_linear_fqn(fqn: str) -> bool:
        attn_mod, rel = _resolve_attn_owner(model, fqn)
        if attn_mod is None:
            return False
        kind = getattr(attn_mod, "attention_kind", "")
        if kind == "kda":
            pcfg = getattr(config, "kda_precision_config", None)
            if rel == "qkv_proj":
                return pcfg is None or pcfg.qkv_precision == "fp8"
            if rel == "o_proj":
                return pcfg is None or pcfg.o_precision == "fp8"
            if rel in {"fgb_proj", "f_b_proj", "g_b_proj"}:
                return pcfg is not None and pcfg.gate_proj_precision == "fp8"
            return False
        if kind == "gdn2":
            if rel in {"in_proj", "q_proj", "k_proj", "v_proj", "o_proj"}:
                return True
            if rel in {"b_proj", "w_proj", "bw_proj"}:
                if int(getattr(attn_mod, "bw_rank", 0) or 0) > 0:
                    return False
                return policies["gdn2_bw"] == "fp8"
            if rel in {"g_up", "g_proj.0", "g_proj.1"}:
                return policies["gdn2_out_gate"] == "fp8"
            if rel in {"f_down", "f_up", "f_proj.0", "f_proj.1"}:
                return policies["gdn2_decay"] == "fp8"
            if rel == "fgbw_down":
                return policies["gdn2_fgbw_down"] == "fp8"
            if rel in {
                "g_down",
                "fg_down",
                "b_down",
                "w_down",
                "b_up",
                "w_up",
                "b_proj.0",
                "b_proj.1",
                "w_proj.0",
                "w_proj.1",
            }:
                return False
            return False
        return False

    def _is_mtp_input_proj_fqn(fqn: str) -> bool:
        parts = str(fqn).split(".")
        return (
            len(parts) == 3
            and parts[0] == "mtp_modules"
            and parts[2] in {"h_proj", "e_proj"}
        )

    _allow_fp8_mla_o_proj = (
        not bool(getattr(config, "mla_fuse_gate_o_proj", True))
    ) or (
        os.environ.get("MLA_FUSED_PIPELINE", "1").strip() == "1"
        and os.environ.get("MLA_FP8_FUSED_PIPELINE", "auto").strip().lower() != "0"
    )

    def _matches_scope(fqn: str, mod: nn.Module) -> bool:
        if not isinstance(mod, nn.Linear):
            return False
        if fqn == "lm_head" or fqn.startswith("transformer.wte"):
            return False
        include_mtp = bool(getattr(config, "fp8_include_mtp", False))
        if (not include_mtp) and fqn.startswith("mtp_modules."):
            return False
        if (not _allow_fp8_mla_o_proj) and fqn.endswith(".attn.o_proj"):
            attn_mod, _ = _resolve_attn_owner(model, fqn)
            if getattr(attn_mod, "attention_kind", "") == "native_mla":
                if scope in _MLA_IN_SCOPES:
                    mla_o_proj_fused_skipped.append(fqn)
                return False
        if include_mtp and scope in _MTP_PROJ_IN_SCOPES and _is_mtp_input_proj_fqn(fqn):
            return True
        if scope == "mlp":
            return ".mlp." in fqn
        if scope == "mla_proj":
            return _is_native_mla_linear_fqn(fqn)
        if scope == "mlp_mla":
            return (".mlp." in fqn) or _is_native_mla_linear_fqn(fqn)
        if scope == "kda_qkv_o":
            return _is_kda_or_gdn2_linear_fqn(fqn)
        if scope == "mlp_kda_qkv_o":
            return (".mlp." in fqn) or _is_kda_or_gdn2_linear_fqn(fqn)
        if scope == "mlp_mla_kda_qkv_o":
            return (
                (".mlp." in fqn)
                or _is_native_mla_linear_fqn(fqn)
                or _is_kda_or_gdn2_linear_fqn(fqn)
            )
        if scope == "attn_proj":
            return (
                (".mlp." in fqn)
                or _is_native_mla_linear_fqn(fqn)
                or _is_kda_or_gdn2_linear_fqn(fqn)
            )
        # scope == "all_linear": still enforce attention precision policies (e.g.
        # keep GDN2 decay f_down/f_up and MLA qkv_a_proj in BF16 when configured).
        attn_mod, _ = _resolve_attn_owner(model, fqn)
        if attn_mod is not None:
            kind = getattr(attn_mod, "attention_kind", "")
            if kind == "native_mla":
                return _is_native_mla_linear_fqn(fqn)
            if kind in ("kda", "gdn2"):
                return _is_kda_or_gdn2_linear_fqn(fqn)
        return True

    for fqn, old in list(model.named_modules()):
        if not _matches_scope(fqn, old):
            continue
        # TE FP8 GEMMs require in_features % 16 == 0; out_features % pad_align != 0 uses PaddedTEManagedLinear.
        # Under SM120_FP8_GEMM != 0, align padded outputs to 64 (e.g. MLA qkv_a_proj 548 -> 576)
        # so dgrad (NN, K=576) also hits the K%64-aligned SM120 TMA FP8 GEMM kernel.
        if int(old.in_features) % 16 != 0:
            unaligned_in_skipped_names.append(fqn)
            continue
        parent = parent_module_for_fqn(model, fqn)
        child_name = str(fqn).split(".")[-1]
        kwargs = {
            "bias": old.bias is not None,
            "params_dtype": old.weight.dtype,
            "device": old.weight.device,
        }
        pad_align = 64 if os.environ.get("SM120_FP8_GEMM", "0").strip() != "0" else 16
        needs_pad = int(old.out_features) % pad_align != 0
        linear_cls = PaddedTEManagedLinear if needs_pad else TEManagedLinear
        if needs_pad:
            kwargs["pad_align"] = pad_align
        try:
            new = linear_cls(old.in_features, old.out_features, **kwargs)
        except TypeError:
            kwargs.pop("params_dtype", None)
            new = linear_cls(old.in_features, old.out_features, **kwargs).to(
                dtype=old.weight.dtype
            )
        with torch.no_grad():
            if needs_pad:
                new.weight[: old.out_features].copy_(old.weight)
                new.weight[old.out_features :].zero_()
                if old.bias is not None and new.bias is not None:
                    new.bias[: old.out_features].copy_(old.bias)
                    new.bias[old.out_features :].zero_()
                padded_names.append(fqn)
            else:
                new.weight.copy_(old.weight)
                if old.bias is not None and new.bias is not None:
                    new.bias.copy_(old.bias)
        new.weight.requires_grad_(old.weight.requires_grad)
        if old.bias is not None and new.bias is not None:
            new.bias.requires_grad_(old.bias.requires_grad)
        new.train(old.training)
        parent._modules[child_name] = new
        if getattr(parent, "attention_kind", "") == "kda" and hasattr(
            parent, "mark_projection_precision"
        ):
            if child_name == "qkv_proj":
                parent.mark_projection_precision("qkv", "fp8", adapter_name="te_fp8")
            elif child_name == "o_proj":
                parent.mark_projection_precision("o", "fp8", adapter_name="te_fp8")
            elif child_name in {"fgb_proj", "f_b_proj", "g_b_proj"}:
                parent.mark_projection_precision(
                    "gate_proj", "fp8", adapter_name="te_fp8"
                )
        converted_names.append(fqn)

    if mla_o_proj_fused_skipped:
        msg = (
            f"MLA_FUSE_GATE_O_PROJ=1 skipped {len(mla_o_proj_fused_skipped)} MLA o_proj "
            "modules from TE FP8 (50.5% of MLA params); set MLA_FUSE_GATE_O_PROJ=0 for FP8 o_proj."
        )
        if require_full_coverage:
            raise RuntimeError(msg)
        log_rank0(f"⚠️ {msg}")

    already_fused_te = any(
        is_te_fused_mlp(m) or is_te_fused_norm_linear(m) for m in model.modules()
    )
    if not converted_names and not already_fused_te:
        raise RuntimeError(
            "FP8_ENABLED=1 but no eligible Linear modules matched FP8_SCOPE"
        )

    configure_fp8_runtime(
        enabled=True,
        recipe=recipe,
        cache_weights=bool(getattr(config, "fp8_cache_weights", True)),
    )
    model._te_fp8_padded_linear_count = len(padded_names)
    model._te_fp8_unaligned_in_skipped = list(unaligned_in_skipped_names)
    coverage = summarize_fp8_coverage(model)
    model._te_fp8_coverage = coverage

    log_rank0(
        f"🔢 TE FP8: TE={TE_VERSION} | {normalized_recipe_name}/{getattr(config, 'fp8_format', 'hybrid')} | "
        f"scope={scope} (mtp={int(bool(getattr(config, 'fp8_include_mtp', False)))}, "
        f"cache_w={int(bool(get_fp8_cache_weights()))}) | "
        f"linear={len(converted_names)} (pad={len(padded_names)}), "
        f"fused_mlp={coverage['te_fused_mlp_count']}, fused_norm={coverage['te_fused_norm_linear_count']} | "
        f"hidden_2d_fp8={coverage['active_fp8_hidden_2d_pct']:.1f}%"
    )
    comp_parts = [
        f"{k}={v['fp8_pct']:.1f}%({v['fp8_modules']}fp8/{v['bf16_modules']}bf16)"
        for k, v in coverage["by_component"].items()
        if (v["fp8_modules"] + v["bf16_modules"]) > 0
    ]
    if comp_parts:
        log_verbose("   TE FP8 by component: " + " | ".join(comp_parts))
    log_verbose(
        "   TE FP8 policies: "
        f"gdn2_decay={policies['gdn2_decay']} gdn2_bw={policies['gdn2_bw']} "
        f"gdn2_out_gate={policies['gdn2_out_gate']} mla_qkv_a={policies['mla_qkv_a']}"
    )
    log_verbose(
        "   TE FP8 sample modules: "
        + ", ".join(converted_names[:12])
        + (" ..." if len(converted_names) > 12 else "")
    )
    if unaligned_in_skipped_names:
        log_rank0(
            "⚠️ TE FP8 skipped "
            f"{len(unaligned_in_skipped_names)} in-scope Linear modules due to in_features % 16 != 0: "
            + ", ".join(unaligned_in_skipped_names[:12])
            + (" ..." if len(unaligned_in_skipped_names) > 12 else "")
        )
    return model


def verify_fp8_precision_contract(model: nn.Module, config: Any) -> dict[str, Any]:
    """Fail closed if active GDN2/MLA FP8 module assignments drift from precision policy."""
    coverage = summarize_fp8_coverage(model)
    if not bool(getattr(config, "fp8_enabled", False)):
        return coverage

    scope = str(getattr(config, "fp8_scope", "mlp_kda_qkv_o")).lower()
    include_mtp = bool(getattr(config, "fp8_include_mtp", False))
    mla_fuse_gate_o = bool(getattr(config, "mla_fuse_gate_o_proj", True))
    allow_fp8_mla_o = (not mla_fuse_gate_o) or (
        os.environ.get("MLA_FUSED_PIPELINE", "1").strip() == "1"
        and os.environ.get("MLA_FP8_FUSED_PIPELINE", "auto").strip().lower() != "0"
    )
    policies = _read_precision_policies(config)

    def _expect(fqn: str, mod: Any, want_fp8: bool, label: str) -> None:
        if mod is None:
            return
        actual_fp8 = is_te_fp8_module(mod)
        if want_fp8 and not actual_fp8:
            raise RuntimeError(
                f"FP8 precision contract failed: {fqn} ({label}) expected TE FP8, "
                f"got {type(mod).__name__}"
            )
        if (not want_fp8) and actual_fp8:
            raise RuntimeError(
                f"FP8 precision contract failed: {fqn} ({label}) must stay BF16, "
                f"got TE FP8 {type(mod).__name__}"
            )

    for fqn, mod in model.named_modules():
        if (not include_mtp) and fqn.startswith("mtp_modules."):
            continue
        kind = getattr(mod, "attention_kind", "")
        if kind == "gdn2" and scope in _LINEAR_ATTN_IN_SCOPES:
            if bool(getattr(mod, "fused", False)):
                _expect(f"{fqn}.in_proj", getattr(mod, "in_proj", None), True, "gdn2.in_proj")
                _expect(f"{fqn}.o_proj", getattr(mod, "o_proj", None), True, "gdn2.o_proj")
                _expect(
                    f"{fqn}.f_down",
                    getattr(mod, "f_down", None),
                    policies["gdn2_decay"] == "fp8",
                    "gdn2.decay",
                )
                _expect(
                    f"{fqn}.f_up",
                    getattr(mod, "f_up", None),
                    policies["gdn2_decay"] == "fp8",
                    "gdn2.decay",
                )
                bw_rank = int(getattr(mod, "bw_rank", 0) or 0)
                if bw_rank > 0:
                    _expect(
                        f"{fqn}.fgbw_down",
                        getattr(mod, "fgbw_down", None),
                        policies["gdn2_fgbw_down"] == "fp8",
                        "gdn2.fgbw_down",
                    )
                    _expect(f"{fqn}.b_down", getattr(mod, "b_down", None), False, "gdn2.b_down")
                    _expect(f"{fqn}.w_down", getattr(mod, "w_down", None), False, "gdn2.w_down")
                    _expect(f"{fqn}.g_down", getattr(mod, "g_down", None), False, "gdn2.g_down")
                    _expect(f"{fqn}.bw_proj", getattr(mod, "bw_proj", None), False, "gdn2.bw_down")
                    _expect(f"{fqn}.b_up", getattr(mod, "b_up", None), False, "gdn2.b_up")
                    _expect(f"{fqn}.w_up", getattr(mod, "w_up", None), False, "gdn2.w_up")
                elif getattr(mod, "_split_te_outputs", False):
                    fg_down_mod = getattr(mod, "fg_down", None)
                    if fg_down_mod is not None:
                        _expect(f"{fqn}.fg_down", fg_down_mod, False, "gdn2.fg_down")
                    else:
                        _expect(f"{fqn}.g_down", getattr(mod, "g_down", None), False, "gdn2.g_down")
                    _expect(
                        f"{fqn}.b_proj",
                        getattr(mod, "b_proj", None),
                        policies["gdn2_bw"] == "fp8",
                        "gdn2.bw",
                    )
                    _expect(
                        f"{fqn}.w_proj",
                        getattr(mod, "w_proj", None),
                        policies["gdn2_bw"] == "fp8",
                        "gdn2.bw",
                    )
                else:
                    _expect(
                        f"{fqn}.bw_proj",
                        getattr(mod, "bw_proj", None),
                        policies["gdn2_bw"] == "fp8",
                        "gdn2.bw",
                    )
                _expect(
                    f"{fqn}.g_up",
                    getattr(mod, "g_up", None),
                    policies["gdn2_out_gate"] == "fp8",
                    "gdn2.out_gate",
                )
            else:
                for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                    _expect(f"{fqn}.{name}", getattr(mod, name, None), True, f"gdn2.{name}")
                bw_rank = int(getattr(mod, "bw_rank", 0) or 0)
                for name in ("b_proj", "w_proj"):
                    sub_mod = getattr(mod, name, None)
                    if bw_rank > 0 and isinstance(sub_mod, nn.Sequential):
                        for idx, sub in enumerate(sub_mod):
                            _expect(f"{fqn}.{name}.{idx}", sub, False, "gdn2.bw_lowrank")
                    else:
                        _expect(
                            f"{fqn}.{name}",
                            sub_mod,
                            policies["gdn2_bw"] == "fp8",
                            "gdn2.bw",
                        )
                f_proj = getattr(mod, "f_proj", None)
                if f_proj is not None:
                    for idx, sub in enumerate(f_proj):
                        _expect(
                            f"{fqn}.f_proj.{idx}",
                            sub,
                            policies["gdn2_decay"] == "fp8",
                            "gdn2.decay",
                        )
                g_proj = getattr(mod, "g_proj", None)
                if g_proj is not None:
                    for idx, sub in enumerate(g_proj):
                        _expect(
                            f"{fqn}.g_proj.{idx}",
                            sub,
                            policies["gdn2_out_gate"] == "fp8",
                            "gdn2.out_gate",
                        )
        elif kind == "native_mla" and scope in _MLA_IN_SCOPES:
            _expect(f"{fqn}.q_b_proj", getattr(mod, "q_b_proj", None), True, "mla.q_b_proj")
            _expect(f"{fqn}.kv_b_proj", getattr(mod, "kv_b_proj", None), True, "mla.kv_b_proj")
            _expect(f"{fqn}.kv_mem_b_proj", getattr(mod, "kv_mem_b_proj", None), True, "mla.kv_mem_b_proj")
            _expect(f"{fqn}.q_proj", getattr(mod, "q_proj", None), True, "mla.q_proj")
            if allow_fp8_mla_o:
                _expect(f"{fqn}.o_proj", getattr(mod, "o_proj", None), True, "mla.o_proj")
            _expect(
                f"{fqn}.qkv_a_proj",
                getattr(mod, "qkv_a_proj", None),
                policies["mla_qkv_a"] == "fp8",
                "mla.qkv_a_proj",
            )
            _expect(
                f"{fqn}.q_a_proj",
                getattr(mod, "q_a_proj", None),
                policies["mla_qkv_a"] == "fp8",
                "mla.q_a_proj",
            )
            _expect(
                f"{fqn}.kv_a_proj_with_mqa",
                getattr(mod, "kv_a_proj_with_mqa", None),
                policies["mla_qkv_a"] == "fp8",
                "mla.kv_a_proj_with_mqa",
            )
            _expect(
                f"{fqn}.kv_mem_a_proj",
                getattr(mod, "kv_mem_a_proj", None),
                policies["mla_qkv_a"] == "fp8",
                "mla.kv_mem_a_proj",
            )

    return coverage


def require_te_fp8_state_export(model: nn.Module, *, enabled: bool = True) -> None:
    """Fail closed if any active TE FP8 module cannot export its _extra_state."""
    if not (enabled and is_fp8_runtime_enabled()):
        return
    missing: list[str] = []
    for name, module in model.named_modules():
        if is_te_fp8_module(module):
            local = module.state_dict()
            has_extra = any(
                key == "_extra_state" or key.endswith("._extra_state")
                for key in local.keys()
            )
            if not has_extra:
                missing.append(name)
    if missing:
        raise RuntimeError(
            "long-train exact resume requires Transformer Engine _extra_state; "
            f"missing for {missing[:16]}"
        )


def install_fp8_optimizations(
    model: nn.Module,
    config: Any,
    *,
    compile_options: dict[str, Any] | None = None,
    compile_dynamic: bool = False,
) -> dict[str, Any]:
    """End-to-end TE FP8 installation: conversion and precision contract verification."""
    _ = (compile_options, compile_dynamic)
    apply_fp8_training_if_enabled(model, config)
    coverage = verify_fp8_precision_contract(model, config)
    return {
        "coverage": coverage,
        "compiled_attn": None,
        "compiled_mlp": None,
    }
