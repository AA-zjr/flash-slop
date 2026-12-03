from __future__ import annotations

from .te_backend import USE_TE, te

_GDN2_PROJ_NAMES = {"in_proj", "q_proj", "k_proj", "v_proj", "b_proj", "w_proj", "o_proj"}


def _looks_like_te_linear(module):
    if not USE_TE:
        return False
    te_types = (te.Linear, te.LayerNormLinear) if hasattr(te, "LayerNormLinear") else (te.Linear,)
    return isinstance(module, te_types)


def _module_contains_te_linear(module):
    return any(_looks_like_te_linear(m) for m in module.modules())


def _parent_module_for_fqn(root, fqn):
    cur = root
    for part in str(fqn).split(".")[:-1]:
        modules = getattr(cur, "_modules", {})
        cur = modules[part] if part in modules else getattr(cur, part)
    return cur


def is_native_mla_linear_fqn(model, fqn):
    if ".attn." not in fqn:
        return False
    try:
        parent = _parent_module_for_fqn(model, fqn)
    except Exception:
        return False
    return getattr(parent, "attention_kind", "") == "native_mla"


def is_kda_qkv_o_linear_fqn(model, fqn):
    if ".attn." not in fqn:
        return False
    last = str(fqn).split(".")[-1]
    try:
        parent = _parent_module_for_fqn(model, fqn)
    except Exception:
        return False
    kind = getattr(parent, "attention_kind", "")
    if kind == "kda":
        return last in {"qkv_proj", "o_proj"}
    if kind == "gdn2":
        return last in _GDN2_PROJ_NAMES
    return False
