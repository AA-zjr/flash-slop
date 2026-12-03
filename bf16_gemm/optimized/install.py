from __future__ import annotations

import os
import sys

import torch
from torch import nn

from .fast_linear import FastBF16Linear, FastBF16RMSNormLinear
from .recompute_mlp import FastBF16RMSNormSiLUMLP
from .wgrad_runtime import (
    materialize_bf16_accumulated_grads,
    reset_bf16_accumulated_grads,
    restore_bf16_capture_state,
    snapshot_bf16_capture_state,
)

LINEAR_SCOPES = ("mlp", "mla_proj", "kda_qkv_o", "attn_proj", "all")
_GDN2_PROJ_NAMES = {"in_proj", "q_proj", "k_proj", "v_proj", "b_proj", "w_proj", "o_proj"}

__all__ = [
    "LINEAR_SCOPES",
    "FastBF16RMSNormSiLUMLP",
    "FastBF16Linear",
    "FastBF16RMSNormLinear",
    "build_bf16_trunk_mlp",
    "install_bf16_te_linears",
    "install_bf16_fast_linears",
    "verify_bf16_gemm_model",
    "materialize_bf16_accumulated_grads",
    "reset_bf16_accumulated_grads",
    "snapshot_bf16_capture_state",
    "restore_bf16_capture_state",
]


def _parent_module_for_fqn(root: nn.Module, fqn: str) -> nn.Module:
    cur = root
    for part in str(fqn).split(".")[:-1]:
        modules = getattr(cur, "_modules", {})
        cur = modules[part] if part in modules else getattr(cur, part)
    return cur


def _attn_kind_for_fqn(model: nn.Module, fqn: str) -> str:
    if ".attn." not in fqn:
        return ""
    try:
        return getattr(_parent_module_for_fqn(model, fqn), "attention_kind", "")
    except Exception:
        return ""


def _is_native_mla_linear_fqn(model: nn.Module, fqn: str) -> bool:
    return _attn_kind_for_fqn(model, fqn) == "native_mla"


def _is_kda_qkv_o_linear_fqn(model: nn.Module, fqn: str) -> bool:
    kind = _attn_kind_for_fqn(model, fqn)
    last = str(fqn).split(".")[-1]
    if kind == "kda":
        return last in {"qkv_proj", "o_proj"}
    if kind == "gdn2":
        return last in _GDN2_PROJ_NAMES
    return False


def build_bf16_trunk_mlp(*, config, layer_idx: int) -> nn.Module:
    layer_idx = int(layer_idx)
    n_layer = int(getattr(config, "n_layer", -1))
    hidden = int(getattr(config, "n_embd", -1))
    if hidden <= 0:
        raise RuntimeError(f"bf16_gemm requires a positive n_embd, got {hidden}")
    if not 0 <= layer_idx < n_layer:
        raise RuntimeError(
            f"bf16_gemm trunk MLP is for trunk layers only, got layer_idx={layer_idx} of n_layer={n_layer}"
        )

    raw_impl = getattr(config, "bf16_mlp_impl", None)
    if raw_impl is None:
        raw_impl = os.environ.get("BF16_MLP_IMPL", "recompute")
    impl = str(raw_impl).strip().lower() or "recompute"
    bias = bool(getattr(config, "bias", False))

    if impl == "recompute":
        return FastBF16RMSNormSiLUMLP(hidden, 4 * hidden, eps=1e-5, bias=bias)
    if impl == "te":
        from .fused_rmsnorm_silu_mlp import FusedRMSNormSiLUMLP
        from .te_backend import TE_IMPORT_ERROR, USE_TE

        if not USE_TE or FusedRMSNormSiLUMLP is None:
            raise RuntimeError(
                f"BF16_MLP_IMPL=te requires Transformer Engine LayerNormMLP: {TE_IMPORT_ERROR}"
            )
        return FusedRMSNormSiLUMLP(hidden, 4 * hidden, eps=1e-5, bias=bias)
    raise RuntimeError(f"BF16_MLP_IMPL must be one of: recompute, te; got {impl!r}")


def _scope_matches(model: nn.Module, fqn: str, scope: str) -> bool:
    if scope == "mlp":
        return ".mlp." in fqn
    if scope == "mla_proj":
        return _is_native_mla_linear_fqn(model, fqn)
    if scope == "kda_qkv_o":
        return _is_kda_qkv_o_linear_fqn(model, fqn)
    if scope == "attn_proj":
        return ".mlp." in fqn or ".attn." in fqn
    if scope == "all":
        return True
    raise RuntimeError(f"BF16_GEMM_LINEAR_SCOPE must be one of: {', '.join(LINEAR_SCOPES)}")


def _select_linear(
    model,
    fqn: str,
    module: nn.Module,
    scope: str,
    *,
    include_mtp: bool,
    skip_mla_o_proj: bool,
    require_div16: bool = True,
) -> bool:
    if not fqn or type(module) is not nn.Linear:
        return False
    if fqn == "lm_head" or fqn.startswith("transformer.wte"):
        return False
    if not include_mtp and fqn.startswith("mtp_modules."):
        return False
    if skip_mla_o_proj and fqn.endswith(".attn.o_proj") and _is_native_mla_linear_fqn(model, fqn):
        return False
    if require_div16 and (int(module.in_features) % 16 != 0 or int(module.out_features) % 16 != 0):
        return False
    return _scope_matches(model, fqn, scope)


def _copy_linear_state(dst: nn.Module, src: nn.Linear) -> None:
    dst.weight.copy_(src.weight)
    dst.weight.requires_grad_(src.weight.requires_grad)
    if src.bias is not None and dst.bias is not None:
        dst.bias.copy_(src.bias)
        dst.bias.requires_grad_(src.bias.requires_grad)
    dst.train(src.training)


@torch.no_grad()
def install_bf16_te_linears(
    model: nn.Module,
    config=None,
    *,
    scope: str = "mlp",
    include_mtp: bool = False,
    skip_mla_o_proj: bool = True,
) -> int:
    from .te_backend import TE_IMPORT_ERROR, TE_VERSION, USE_TE
    from .te_linear import TEManagedLinear

    if scope not in LINEAR_SCOPES:
        raise RuntimeError(f"BF16_GEMM_LINEAR_SCOPE must be one of: {', '.join(LINEAR_SCOPES)}")
    if not USE_TE or TEManagedLinear is None:
        raise RuntimeError(f"install_bf16_te_linears requires Transformer Engine: {TE_IMPORT_ERROR}")
    converted = []
    for fqn, old in list(model.named_modules()):
        if not _select_linear(
            model, fqn, old, scope,
            include_mtp=include_mtp, skip_mla_o_proj=skip_mla_o_proj, require_div16=True,
        ):
            continue
        parent = _parent_module_for_fqn(model, fqn)
        child_name = str(fqn).split(".")[-1]
        kwargs = {"bias": old.bias is not None, "params_dtype": old.weight.dtype, "device": old.weight.device}
        try:
            new = TEManagedLinear(old.in_features, old.out_features, **kwargs)
        except TypeError:
            kwargs.pop("params_dtype", None)
            new = TEManagedLinear(old.in_features, old.out_features, **kwargs).to(dtype=old.weight.dtype)
        _copy_linear_state(new, old)
        parent._modules[child_name] = new
        converted.append(fqn)

    already_fused_mlp = any(getattr(m, "is_fused_mlp", False) for m in model.modules())
    mlp_waives = already_fused_mlp and scope in ("mlp", "attn_proj", "all")
    if not converted and not mlp_waives:
        raise RuntimeError(f"bf16_gemm found no eligible Linear modules for scope={scope!r}")
    print(
        f"🧮 BF16 GEMM: TE={TE_VERSION} | scope={scope} | include_mtp={bool(include_mtp)} | "
        f"converted_linear={len(converted)} | fused_mlp={int(already_fused_mlp)}"
    )
    if converted:
        print("   sample modules: " + ", ".join(converted[:12]) + (" ..." if len(converted) > 12 else ""))
    return len(converted)


@torch.no_grad()
def install_bf16_fast_linears(
    model: nn.Module,
    config=None,
    *,
    scope: str = "attn_proj",
    include_mtp: bool = False,
    skip_mla_o_proj: bool = True,
    parallel_wgrad: bool | None = None,
    manual_grad_accumulation: bool | None = None,
    direct_wgrad_accum: bool | None = None,
    grad_accum_dtype: str | torch.dtype | None = None,
) -> int:
    if scope not in LINEAR_SCOPES:
        raise RuntimeError(f"BF16_GEMM_LINEAR_SCOPE must be one of: {', '.join(LINEAR_SCOPES)}")
    converted = []
    matched_fast = 0
    for fqn, old in list(model.named_modules()):
        if getattr(old, "is_fast_bf16_linear", False) and fqn:
            if _scope_matches(model, fqn, scope):
                matched_fast += 1
            continue
        if not _select_linear(
            model, fqn, old, scope,
            include_mtp=include_mtp, skip_mla_o_proj=skip_mla_o_proj, require_div16=False,
        ):
            continue
        parent = _parent_module_for_fqn(model, fqn)
        child_name = str(fqn).split(".")[-1]
        new = FastBF16Linear(
            old.in_features,
            old.out_features,
            bias=old.bias is not None,
            device=old.weight.device,
            dtype=old.weight.dtype,
            parallel_wgrad=parallel_wgrad,
            manual_grad_accumulation=manual_grad_accumulation,
            direct_wgrad_accum=direct_wgrad_accum,
            grad_accum_dtype=grad_accum_dtype,
        )
        new.copy_from(old)
        parent._modules[child_name] = new
        converted.append(fqn)

    already_fused_mlp = any(getattr(m, "is_fused_mlp", False) for m in model.modules())
    mlp_waives = already_fused_mlp and scope in ("mlp", "attn_proj", "all")
    if not converted and not matched_fast and not mlp_waives:
        raise RuntimeError(f"bf16_gemm found no eligible Linear modules for scope={scope!r}")
    print(
        f"🧮 BF16 FastLinear: scope={scope} | include_mtp={bool(include_mtp)} | "
        f"converted_linear={len(converted)} | fused_mlp={int(already_fused_mlp)}"
    )
    if converted:
        print("   sample modules: " + ", ".join(converted[:12]) + (" ..." if len(converted) > 12 else ""))
    return len(converted)


def verify_bf16_gemm_model(model: nn.Module, *, expect_fused_mlp: int | None = None) -> dict[str, int]:
    fused_mlp = sum(1 for m in model.modules() if getattr(m, "is_fused_mlp", False))
    fast_linear = sum(1 for m in model.modules() if getattr(m, "is_fast_bf16_linear", False))
    if "transformer_engine.pytorch" in sys.modules or f"{__package__}.te_backend" in sys.modules:
        from .module_utils import _looks_like_te_linear

        te_linear = sum(1 for m in model.modules() if _looks_like_te_linear(m))
    else:
        te_linear = 0
    plain_linear = sum(1 for m in model.modules() if type(m) is nn.Linear)
    if fused_mlp == 0 and fast_linear == 0 and te_linear == 0:
        raise RuntimeError("bf16_gemm verification found no fused MLP, fast BF16 linear, or TE linear")
    if expect_fused_mlp is not None and fused_mlp != int(expect_fused_mlp):
        raise RuntimeError(f"bf16_gemm expected {int(expect_fused_mlp)} fused MLPs, found {fused_mlp}")
    return {
        "fused_mlp": fused_mlp,
        "fast_linear": fast_linear,
        "te_linear": te_linear,
        "plain_linear": plain_linear,
    }
