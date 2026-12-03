"""Optimizer factory: Muon (+ pinned-host variant) for matrices, Lion8bit for the rest.

This is the production recipe, so it wires the *optimized* halves by default:
``R17PinnedHostMuon`` for the Muon step and the ``torch.compile``d Newton-Schulz
dispatcher. For a pure-reference build, pass
``train.optimizer.native.zeropower_via_newtonschulz5`` as ``ns_callable`` and
construct ``train.optimizer.native.Muon`` instead.
"""

from __future__ import annotations

from .lion8bit import (
    BNB_IMPORT_ERROR,
    USE_BNB,
    bnb,
)
from .native import CompositeOptimizer, _param_count, split_muon_aux_params
from .optimized.compiled_newton_schulz import (
    MUON_COMPILE_COORDINATE_DESCENT,
    MUON_COMPILE_FULLGRAPH,
    MUON_COMPILE_MAX_AUTOTUNE,
    MUON_NS_DTYPE,
    _zeropower_via_newtonschulz5_compiled,
    zeropower_via_newtonschulz5,
)
from .optimized.pinned_host_muon import R17PinnedHostMuon

def build_optimizer(model, config, learning_rate, weight_decay):
    """Fixed optimizer: Muon for hidden 2D matrices + Lion8bit for aux params."""
    betas = (0.9, 0.99)
    muon_params, aux_params, muon_names, aux_names = split_muon_aux_params(model)
    if not muon_params:
        raise RuntimeError("Fixed Muon recipe requested but no Muon-eligible 2D hidden params were found")

    muon_opt = R17PinnedHostMuon(
        muon_params,
        param_names=muon_names,
        ns_callable=zeropower_via_newtonschulz5,
        lr=config.muon_lr,
        momentum=config.muon_momentum,
        weight_decay=config.muon_weight_decay,
        ns_steps=config.muon_ns_steps,
        nesterov=config.muon_nesterov,
    )
    for group in muon_opt.param_groups:
        group["base_lr"] = config.muon_lr
        group["role"] = "muon"

    if not aux_params:
        named_opts = [("muon", muon_opt)]
    else:
        if not USE_BNB:
            raise RuntimeError(
                f"Fixed Muon+Lion8bit recipe requires bitsandbytes Lion8bit, but import failed: {BNB_IMPORT_ERROR}."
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
    print("   Muon sample params: " + ", ".join(muon_names[:8]) + (" ..." if len(muon_names) > 8 else ""))
    return CompositeOptimizer(named_opts)
