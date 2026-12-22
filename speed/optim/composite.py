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

    def state_vram_bytes(self) -> int:
        import torch

        total = 0
        for _, opt in self.named_optimizers:
            if hasattr(opt, "state_vram_bytes"):
                total += int(opt.state_vram_bytes())
                continue
            st_map = getattr(opt, "state", None)
            if isinstance(st_map, dict):
                for st in st_map.values():
                    if isinstance(st, dict):
                        for v in st.values():
                            if torch.is_tensor(v) and v.is_cuda:
                                total += int(v.numel() * v.element_size())
        return total

    def get_stats(self) -> dict[str, Any]:
        for name, opt in self.named_optimizers:
            if name == "muon" and hasattr(opt, "diagnostics"):
                return dict(opt.diagnostics())
        return {}

    def state_dict(self):
        return {name: opt.state_dict() for name, opt in self.named_optimizers}

    def load_state_dict(
        self,
        state_dict,
        *,
        allow_new_aux_params: bool = False,
        allow_umolt_adaptation: bool = False,
    ):
        if not isinstance(state_dict, dict):
            raise RuntimeError("CompositeOptimizer expected a dict state_dict")
        for name, opt in self.named_optimizers:
            if name not in state_dict:
                raise RuntimeError(f"CompositeOptimizer state missing sub-optimizer {name!r}")
            sub_sd = state_dict[name]
            if name == "muon" and isinstance(opt, R17PinnedHostMuon):
                opt.load_state_dict(sub_sd, allow_partial_name_match=bool(allow_umolt_adaptation))
                continue
            if (allow_new_aux_params or allow_umolt_adaptation) and name == "aux_lion8bit" and isinstance(sub_sd, dict):
                saved_groups = sub_sd.get("param_groups")
                if (
                    isinstance(saved_groups, list)
                    and len(saved_groups) == len(opt.param_groups)
                    and len(saved_groups) > 0
                ):
                    cur_last_n = len(opt.param_groups[-1]["params"])
                    saved_last_params = list(saved_groups[-1].get("params", ()))
                    if cur_last_n != len(saved_last_params):
                        import copy as _copy

                        sub_sd = _copy.deepcopy(sub_sd)
                        if allow_umolt_adaptation:
                            # U-MoLT inserts 1D QK-norms and loop_output_norm into the no-decay group.
                            # Preserve group 0 (2D embeddings/lm_head) states and reset only no-decay states.
                            saved_state = sub_sd.get("state", {})
                            for pid in saved_last_params:
                                saved_state.pop(pid, None)
                            next_id = 0
                            for grp in sub_sd["param_groups"][:-1]:
                                for pid in grp.get("params", ()):
                                    if isinstance(pid, int) and pid >= next_id:
                                        next_id = pid + 1
                            sub_sd["param_groups"][-1]["params"] = list(
                                range(next_id, next_id + cur_last_n)
                            )
                            print(
                                f"🔄 CompositeOptimizer ({name}): preserved 2D decay aux states and "
                                f"re-initialized {cur_last_n} 1D no-decay aux params for U-MoLT adaptation."
                            )
                        elif cur_last_n > len(saved_last_params):
                            max_id = -1
                            for grp in sub_sd["param_groups"]:
                                for pid in grp.get("params", ()):
                                    if isinstance(pid, int) and pid > max_id:
                                        max_id = pid
                            extra_n = cur_last_n - len(saved_last_params)
                            for offset in range(1, extra_n + 1):
                                sub_sd["param_groups"][-1]["params"].append(max_id + offset)
                            print(
                                f"🔄 CompositeOptimizer ({name}): preserved all existing states and "
                                f"initialized {extra_n} new trailing no-decay aux param(s) fresh."
                            )
            opt.load_state_dict(sub_sd)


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


def split_aux_decay_params(aux_params, aux_names):
    """Split auxiliary params into 2D decay-eligible (embeddings/lm_head) and no-decay (1D norms/gates/conv1d).

    Protects 1D RMSNorm weights, GDN-2 A_log / dt_bias decay gates, biases, landmark
    embeddings, and depthwise 3D Conv1d kernels from weight decay under Lion8bit.
    """
    decay_params = []
    decay_names = []
    no_decay_params = []
    no_decay_names = []
    for p, name in zip(aux_params, aux_names):
        if p.ndim == 2:
            decay_params.append(p)
            decay_names.append(name)
        else:
            no_decay_params.append(p)
            no_decay_names.append(name)
    return decay_params, no_decay_params, decay_names, no_decay_names


def get_lr(
    it,
    max_steps,
    learning_rate=1e-4,
    min_lr=1e-5,
    warmup_steps=50,
    *,
    schedule: str = "cosine",
    decay_steps: int | None = None,
    decay_frac: float = 0.20,
    decay_shape: str = "cosine",
    rewarmup_start_step: int = -1,
    rewarmup_steps: int = 0,
):
    """Learning rate schedule supporting ``cosine``, ``wsd`` (Warmup-Stable-Decay), and ``constant``,
    plus optional mid-training LR re-warmup for Stage-1->Stage-2 loop expansion."""
    sched = str(schedule or "cosine").strip().lower()
    if sched not in ("cosine", "wsd", "constant"):
        raise ValueError(f"Unsupported LR schedule {schedule!r}; expected 'cosine', 'wsd', or 'constant'")
    shape = str(decay_shape or "cosine").strip().lower()
    if shape not in ("cosine", "linear", "rsqrt"):
        raise ValueError(f"Unsupported LR decay_shape {decay_shape!r}; expected 'cosine', 'linear', or 'rsqrt'")

    lr_max = float(learning_rate)
    lr_min = float(min_lr)
    if max_steps <= 0:
        return lr_max

    eff_warmup = max(0, min(int(warmup_steps), int(max_steps)))
    if eff_warmup > 0 and it < eff_warmup:
        return lr_max * (it + 1) / eff_warmup

    if sched == "constant":
        base_lr = lr_max
    elif it >= max_steps:
        base_lr = lr_min
    elif sched == "cosine":
        eff_decay = max(1, int(max_steps) - eff_warmup)
        decay_ratio = min(1.0, max(0.0, (it - eff_warmup) / eff_decay))
        coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
        base_lr = lr_min + coeff * (lr_max - lr_min)
    else:
        # WSD: Warmup -> Stable plateau -> Tail decay (cosine / linear / 1 - sqrt(progress))
        post_warmup = max(0, int(max_steps) - eff_warmup)
        if decay_steps is not None and int(decay_steps) > 0:
            eff_decay = min(post_warmup, int(decay_steps))
        else:
            frac = float(decay_frac)
            if not (0.0 <= frac <= 1.0):
                raise ValueError(f"decay_frac must be in [0, 1], got {decay_frac!r}")
            eff_decay = int(round(post_warmup * frac))

        if eff_decay <= 0:
            base_lr = lr_max
        else:
            stable_end = int(max_steps) - eff_decay
            if it < stable_end:
                base_lr = lr_max
            else:
                progress = min(1.0, max(0.0, (it - stable_end) / max(1, eff_decay)))
                if shape == "cosine":
                    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
                elif shape == "linear":
                    coeff = 1.0 - progress
                else:
                    coeff = max(0.0, 1.0 - math.sqrt(progress))
                base_lr = lr_min + coeff * (lr_max - lr_min)

    rw_start = int(rewarmup_start_step)
    rw_steps = int(rewarmup_steps)
    if rw_steps > 0 and rw_start >= 0 and rw_start <= int(it) < rw_start + rw_steps:
        frac = float(int(it) - rw_start + 1) / float(rw_steps)
        floor_lr = min(base_lr, max(lr_min, 0.1 * base_lr))
        return floor_lr + frac * (base_lr - floor_lr)
    return base_lr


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
    beta1 = float(getattr(config, "lion_beta1", 0.9))
    beta2 = float(getattr(config, "lion_beta2", 0.99))
    betas = (beta1, beta2)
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
        offload_to_cpu=bool(getattr(config, "muon_offload_cpu", True)),
    )
    for group in muon_opt.param_groups:
        group["base_lr"] = config.muon_lr
        group["role"] = "muon"

    aux_decay_params, aux_no_decay_params, aux_decay_names, aux_no_decay_names = (
        split_aux_decay_params(aux_params, aux_names)
    )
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
        aux_param_groups = []
        if aux_decay_params:
            aux_param_groups.append(
                {
                    "params": aux_decay_params,
                    "lr": learning_rate,
                    "base_lr": learning_rate,
                    "betas": betas,
                    "weight_decay": float(config.muon_aux_weight_decay),
                    "role": "aux_lion8bit_decay",
                }
            )
        if aux_no_decay_params:
            aux_param_groups.append(
                {
                    "params": aux_no_decay_params,
                    "lr": learning_rate,
                    "base_lr": learning_rate,
                    "betas": betas,
                    "weight_decay": 0.0,
                    "role": "aux_lion8bit_no_decay",
                }
            )
        aux_opt = bnb.optim.Lion8bit(
            aux_param_groups,
            lr=learning_rate,
            betas=betas,
            weight_decay=0.0,
            min_8bit_size=config.bnb_min_8bit_size,
        )
        named_opts = [("muon", muon_opt), ("aux_lion8bit", aux_opt)]

    print(
        f"🧲 Optimizer: Muon + Lion8bit aux | "
        f"muon_lr={config.muon_lr} | aux_lr={learning_rate} | "
        f"momentum={config.muon_momentum} | ns_steps={config.muon_ns_steps} | "
        f"muon_wd={config.muon_weight_decay} | aux_wd={config.muon_aux_weight_decay} (2D only, 1D/conv=0) | "
        f"lion_betas={betas} | bnb_min_8bit_size={config.bnb_min_8bit_size} | "
        f"muon_compile={_zeropower_via_newtonschulz5_compiled is not None} | "
        f"muon_ns_dtype={MUON_NS_DTYPE} | "
        f"fullgraph={MUON_COMPILE_FULLGRAPH} | max_autotune={MUON_COMPILE_MAX_AUTOTUNE} | "
        f"coordinate_descent={MUON_COMPILE_COORDINATE_DESCENT}"
    )
    print(
        f"   Muon params: {_param_count(muon_params)/1e6:.2f}M across {len(muon_params)} tensors | "
        f"Aux decay (2D): {_param_count(aux_decay_params)/1e6:.2f}M ({len(aux_decay_params)}) | "
        f"Aux no-decay (1D/conv): {_param_count(aux_no_decay_params)/1e6:.2f}M ({len(aux_no_decay_params)})"
    )
    print(
        "   Muon sample params: "
        + ", ".join(muon_names[:8])
        + (" ..." if len(muon_names) > 8 else "")
    )
    return CompositeOptimizer(named_opts)
