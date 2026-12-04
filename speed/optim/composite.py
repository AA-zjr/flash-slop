"""Composite Muon + bitsandbytes Lion8bit optimizer builder and LR schedule."""

from __future__ import annotations

import math
from typing import Any

from .muon_offload import R17PinnedHostMuon
from .newton_schulz import (
    MUON_COMPILE_COORDINATE_DESCENT,
    MUON_COMPILE_FULLGRAPH,
    MUON_COMPILE_MAX_AUTOTUNE,
    MUON_NS_DTYPE,
    _zeropower_via_newtonschulz5_compiled,
    zeropower_via_newtonschulz5,
)

USE_BNB = False
BNB_IMPORT_ERROR: str | None = None
bnb: Any = None
try:
    import bitsandbytes as bnb  # type: ignore[no-redef]

    USE_BNB = True
    print("✅ bitsandbytes detected. Lion8bit optimizer is available.")
except Exception as exc:
    BNB_IMPORT_ERROR = repr(exc)
    print(f"⚠️ bitsandbytes unavailable: {BNB_IMPORT_ERROR}")


class CompositeOptimizer:
    """Small wrapper around multiple optimizers with one optimizer-like API."""

    def __init__(self, named_optimizers):
        self.named_optimizers = list(named_optimizers)
        self.optimizers = [opt for _, opt in self.named_optimizers]
        self.param_groups = []
        for name, opt in self.named_optimizers:
            for group in opt.param_groups:
                group.setdefault("optimizer_name", name)
                group.setdefault("base_lr", group.get("lr", 0.0))
                self.param_groups.append(group)

    def zero_grad(self, set_to_none=True):
        for opt in self.optimizers:
            opt.zero_grad(set_to_none=set_to_none)

    def step(self):
        for opt in self.optimizers:
            opt.step()

    def set_lr_from_schedule(self, scheduled_lr, base_aux_lr):
        scale = float(scheduled_lr) / max(float(base_aux_lr), 1e-20)
        for group in self.param_groups:
            group["lr"] = float(group.get("base_lr", group.get("lr", scheduled_lr))) * scale

    def state_dict(self):
        return {name: opt.state_dict() for name, opt in self.named_optimizers}

    def load_state_dict(self, state_dict):
        if not isinstance(state_dict, dict):
            raise RuntimeError("CompositeOptimizer expected a dict state_dict")
        for name, opt in self.named_optimizers:
            if name not in state_dict:
                raise RuntimeError(f"CompositeOptimizer state missing sub-optimizer {name!r}")
            opt.load_state_dict(state_dict[name])


def _param_count(params) -> int:
    return sum(p.numel() for p in params)


def split_muon_aux_params(model):
    """Split params into Muon hidden 2D matrices and auxiliary params.

    Muon excludes embeddings/tied head and all non-2D parameters.
    """
    muon_params = []
    aux_params = []
    muon_names = []
    aux_names = []
    seen = set()
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        pid = id(p)
        if pid in seen:
            continue
        seen.add(pid)
        is_embedding_or_head = name.startswith("transformer.wte") or name.startswith("lm_head")
        use_muon = (p.ndim == 2) and (not is_embedding_or_head)
        if use_muon:
            muon_params.append(p)
            muon_names.append(name)
        else:
            aux_params.append(p)
            aux_names.append(name)
    return muon_params, aux_params, muon_names, aux_names


def get_lr(it, max_steps, learning_rate=1e-4, min_lr=1e-5, warmup_steps=50):
    """Simple warmup + cosine decay schedule for the fixed MLA recipe."""
    if max_steps <= 0:
        return learning_rate

    warmup_steps = max(1, min(warmup_steps, max_steps))

    if it < warmup_steps:
        return learning_rate * (it + 1) / warmup_steps

    if it >= max_steps:
        return min_lr

    decay_steps = max(1, max_steps - warmup_steps)
    decay_ratio = min(1.0, (it - warmup_steps) / decay_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (learning_rate - min_lr)


def build_optimizer(
    model,
    config,
    learning_rate,
    weight_decay=0.0,
    *,
    allow_dynamic_inventory: bool | None = None,
):
    """Fixed optimizer: Muon for hidden 2D matrices + Lion8bit for aux params."""
    _ = weight_decay
    betas = (0.9, 0.99)
    muon_params, aux_params, muon_names, aux_names = split_muon_aux_params(model)
    if not muon_params:
        raise RuntimeError(
            "Fixed Muon recipe requested but no Muon-eligible 2D hidden params were found"
        )

    use_gdn2 = str(getattr(config, "kda_mixer", "kda")).lower() == "gdn2"
    if allow_dynamic_inventory is None:
        allow_dynamic_inventory = use_gdn2 or not bool(getattr(config, "use_sm120_fp4", True))

    muon_opt = R17PinnedHostMuon(
        muon_params,
        param_names=muon_names,
        ns_callable=zeropower_via_newtonschulz5,
        lr=config.muon_lr,
        momentum=config.muon_momentum,
        weight_decay=config.muon_weight_decay,
        ns_steps=config.muon_ns_steps,
        nesterov=config.muon_nesterov,
        allow_dynamic_inventory=bool(allow_dynamic_inventory),
    )
    for group in muon_opt.param_groups:
        group["base_lr"] = config.muon_lr
        group["role"] = "muon"

    if not aux_params:
        named_opts = [("muon", muon_opt)]
    else:
        if not USE_BNB:
            raise RuntimeError(
                f"Fixed Muon+Lion8bit recipe requires bitsandbytes Lion8bit, "
                f"but import failed: {BNB_IMPORT_ERROR}."
            )
        if not hasattr(bnb.optim, "Lion8bit"):
            raise RuntimeError("bitsandbytes is installed, but bnb.optim.Lion8bit is unavailable.")
        aux_opt = bnb.optim.Lion8bit(
            aux_params,
            lr=learning_rate,
            betas=betas,
            weight_decay=config.muon_aux_weight_decay,
            min_8bit_size=config.bnb_min_8bit_size,
        )
        for group in aux_opt.param_groups:
            group["base_lr"] = learning_rate
            group["role"] = "aux_lion8bit"
        named_opts = [("muon", muon_opt), ("aux_lion8bit", aux_opt)]

    print(
        f"🧲 Optimizer fixed: Muon + Lion8bit aux | "
        f"muon_lr={config.muon_lr} | momentum={config.muon_momentum} | ns_steps={config.muon_ns_steps} | "
        f"muon_wd={config.muon_weight_decay} | aux_wd={config.muon_aux_weight_decay} | "
        f"bnb_min_8bit_size={config.bnb_min_8bit_size} | "
        f"muon_compile={_zeropower_via_newtonschulz5_compiled is not None} | "
        f"muon_ns_dtype={MUON_NS_DTYPE} | "
        f"fullgraph={MUON_COMPILE_FULLGRAPH} | max_autotune={MUON_COMPILE_MAX_AUTOTUNE} | "
        f"coordinate_descent={MUON_COMPILE_COORDINATE_DESCENT}"
    )
    print(
        f"   Muon params: {_param_count(muon_params)/1e6:.2f}M across {len(muon_params)} tensors | "
        f"Aux params: {_param_count(aux_params)/1e6:.2f}M across {len(aux_params)} tensors"
    )
    print(
        "   Muon sample params: "
        + ", ".join(muon_names[:8])
        + (" ..." if len(muon_names) > 8 else "")
    )
    return CompositeOptimizer(named_opts)
