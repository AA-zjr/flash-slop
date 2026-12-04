"""R20 model-wide topology, whitelisted TE RMSNorm, MLP observers, and light memory audit."""

from __future__ import annotations

import types
from typing import Any, Callable, Literal

import torch

from speed.fp8 import in_te_fp8_recompute_phase, is_fp8_runtime_enabled
from speed.kda import (
    R20_KDA_LAYERS,
    R20_MLA_MLP_CHECKPOINT_LAYERS,
    _R26_KDA_MEMO_RECOMPUTE_LAYERS,
    _R26_NATIVE_CHECKPOINT_REPLAY,
    _TRACKER,
)
from speed.nvfp4 import (
    _R26_RECOMPUTE_KDA_O_INPUT,
    _R28_KDA_O_WGRAD_ONLY,
    _R28_MLA_MLP_OUTER_CHECKPOINT,
    _use_sm120_fp4,
)

_WHITELISTED_TE_RMSNORMS: tuple[torch.nn.Module, ...] = ()
_REPORTS: list[dict[str, Any]] = []
_AUDIT_CALL_COUNT = 0
_MEMORY_STABILITY_BASELINE: dict[str, float | int] | None = None


def reset_r20_runtime_audit(step: int) -> None:
    """Reset light memory audit counters on resume."""
    global _AUDIT_CALL_COUNT, _MEMORY_STABILITY_BASELINE
    _REPORTS.clear()
    _AUDIT_CALL_COUNT = int(step)
    _MEMORY_STABILITY_BASELINE = None


def _contains_tensor(value: Any) -> bool:
    if isinstance(value, torch.Tensor):
        return True
    if isinstance(value, dict):
        return any(_contains_tensor(key) or _contains_tensor(item) for key, item in value.items())
    if isinstance(value, (tuple, list)):
        return any(_contains_tensor(item) for item in value)
    return False


def _require_inert_te_rmsnorm(
    norm: torch.nn.Module, layer_idx: int, *, require_reset: bool = False
) -> None:
    if int(norm.num_quantizers("forward")) != 0 or int(norm.num_quantizers("backward")) != 0:
        raise RuntimeError(f"R17 TE RMSNorm exposes quantizers at layer {layer_idx}")
    if norm.get_input_quantizer() is not None or norm.get_grad_output_quantizer() is not None:
        raise RuntimeError(f"R17 standalone TE RMSNorm is connected to a fuser at layer {layer_idx}")
    if (
        int(getattr(norm, "dim", -1)) != 1280
        or tuple(norm.weight.shape) != (1280,)
        or float(getattr(norm, "eps", -1.0)) != 1e-5
        or bool(getattr(norm, "zero_centered_gamma", False))
    ):
        raise RuntimeError(f"R17 TE RMSNorm shape/epsilon/gamma drifted at layer {layer_idx}")
    fp8_metas = getattr(norm, "_fp8_metas", None)
    quantizers = getattr(norm, "_quantizers", None)
    allowed_metas = (None, {"forward": None, "backward": None})
    allowed_quantizers = (None, {"forward": [], "backward": []})
    if fp8_metas not in allowed_metas or quantizers not in allowed_quantizers:
        raise RuntimeError(
            "R17 whitelisted TE RMSNorm acquired active FP8 state: "
            f"layer={layer_idx} metas={fp8_metas!r} quantizers={quantizers!r}"
        )
    if _contains_tensor(fp8_metas) or _contains_tensor(quantizers):
        raise RuntimeError(f"R17 TE RMSNorm owns FP8 tensor/scale/amax state at layer {layer_idx}")
    if require_reset and (fp8_metas is not None or quantizers is not None):
        raise RuntimeError(
            f"R17 TE RMSNorm FP8 containers were not reset after step at layer {layer_idx}"
        )


def _audit_whitelisted_norms() -> None:
    if len(_WHITELISTED_TE_RMSNORMS) != 24:
        raise RuntimeError("R17 TE RMSNorm whitelist is incomplete")
    for layer_idx, norm in enumerate(_WHITELISTED_TE_RMSNORMS):
        _require_inert_te_rmsnorm(norm, layer_idx, require_reset=True)


def _install_forward_counter(module: torch.nn.Module, field: str) -> None:
    marker = getattr(module, "_r17_exact_forward_counter", None)
    if marker is not None:
        if marker != field:
            raise RuntimeError("R17 module forward counter marker was corrupted")
        return
    original = module.forward

    def counted(_self: torch.nn.Module, *args: Any, **kwargs: Any):
        counters = _TRACKER.counters
        setattr(counters, field, int(getattr(counters, field)) + 1)
        return original(*args, **kwargs)

    module.forward = types.MethodType(counted, module)
    module._r17_exact_forward_counter = field  # type: ignore[attr-defined]


def _install_mlp_observers(module: torch.nn.Module, *, kind: Literal["kda", "mla"]) -> None:
    """Observe native/TE checkpoint replay and custom-FP4 backward exactly once."""
    marker = getattr(module, "_r20_mlp_observer_kind", None)
    if marker is not None:
        if marker != kind:
            raise RuntimeError("R20 MLP observer marker was corrupted")
        return
    original = module.forward

    def counted(_self: torch.nn.Module, *args: Any, **kwargs: Any):
        counters = _TRACKER.counters
        replay = bool(_R26_NATIVE_CHECKPOINT_REPLAY.get())
        if is_fp8_runtime_enabled():
            replay = replay or in_te_fp8_recompute_phase()
        if kind == "mla":
            counters.mla_mlp_compute += 1
            if replay:
                counters.mla_mlp_replay += 1
            else:
                counters.mla_mlp_original += 1
        else:
            if replay:
                raise RuntimeError("R20 KDA MLP entered checkpoint-recompute phase")
            counters.kda_mlp_compute += 1
        return original(*args, **kwargs)

    def backward_observer() -> None:
        counters = _TRACKER.counters
        if kind == "mla":
            counters.mla_mlp_backward += 1
        else:
            counters.kda_mlp_backward += 1

    module.forward = types.MethodType(counted, module)
    module._r20_mlp_backward_observer = backward_observer  # type: ignore[attr-defined]
    module._r20_mlp_observer_kind = kind  # type: ignore[attr-defined]


def configure_r20_exact_mla8_model(model: torch.nn.Module, config: Any) -> tuple[int, ...]:
    """Bind the exact tracker and verify the fixed 24-KDA/8-MLA topology."""
    if not _use_sm120_fp4(config):
        return ()
    global _WHITELISTED_TE_RMSNORMS
    if int(getattr(config, "n_layer", -1)) != 32:
        raise RuntimeError("R17 exact full candidate requires exactly 32 trunk layers")
    if bool(getattr(config, "kda_disable_internal_recompute", True)):
        raise RuntimeError("R17 exact full candidate requires FLA internal replay enabled")
    if str(getattr(config, "kda_checkpoint_scope", "")).lower() != "attention":
        raise RuntimeError("R17 exact full candidate requires KDA attention-only checkpointing")
    blocks = tuple(model.transformer.h)
    if len(blocks) != 32:
        raise RuntimeError(f"R17 expected 32 trunk blocks, found {len(blocks)}")
    mtp_modules = tuple(model.mtp_modules)
    if (
        not bool(getattr(config, "mtp_enabled", False))
        or int(getattr(config, "mtp_depth", -1)) != 1
        or bool(getattr(config, "mtp_checkpoint_block", True))
        or len(mtp_modules) != 1
        or not bool(getattr(mtp_modules[0].block, "is_kda_layer", False))
    ):
        raise RuntimeError(
            "R17 requires exactly one uncheckpointed KDA MTP block so the "
            "unscoped original route is exactly one call per microbatch"
        )
    kda_layers: list[int] = []
    whitelisted_norms: list[torch.nn.Module] = []
    for block in blocks:
        layer_idx = int(block.layer_idx)
        is_kda = bool(getattr(block, "is_kda_layer", False))
        expected_kda = layer_idx in R20_KDA_LAYERS
        if is_kda != expected_kda:
            raise RuntimeError(
                f"R20 trunk mixer schedule drifted at layer={layer_idx}: "
                f"is_kda={is_kda} expected={expected_kda}"
            )
        mlp = block.mlp
        if is_kda:
            if bool(getattr(mlp, "checkpoint_recomputed_fc2_input", True)):
                raise RuntimeError(f"R20 KDA MLP fc2 input must remain private at layer {layer_idx}")
            if not bool(getattr(mlp, "recompute_fc1_for_backward", False)):
                raise RuntimeError(f"R20 KDA MLP must recompute FC1 at layer {layer_idx}")
            _install_mlp_observers(mlp, kind="kda")
        else:
            if layer_idx not in R20_MLA_MLP_CHECKPOINT_LAYERS:
                raise RuntimeError(f"R28 found an unexpected MLA layer {layer_idx}")
            if _R28_MLA_MLP_OUTER_CHECKPOINT:
                if not bool(getattr(mlp, "checkpoint_recomputed_fc2_input", False)):
                    raise RuntimeError(
                        f"R28 legacy MLA outer checkpoint requires replay fc2 input at layer {layer_idx}"
                    )
                if bool(getattr(mlp, "recompute_fc1_for_backward", True)):
                    raise RuntimeError(
                        f"R28 legacy MLA outer checkpoint forbids nested FC1 recompute at layer {layer_idx}"
                    )
            else:
                if bool(getattr(mlp, "checkpoint_recomputed_fc2_input", True)):
                    raise RuntimeError(
                        f"R28 MLA MLP must not depend on outer replay at layer {layer_idx}"
                    )
                if not bool(getattr(mlp, "recompute_fc1_for_backward", False)):
                    raise RuntimeError(
                        f"R28 MLA MLP must use internal FC1 recompute at layer {layer_idx}"
                    )
            _install_mlp_observers(mlp, kind="mla")
            continue
        kda_layers.append(layer_idx)
        qkv = block.attn.qkv_proj
        o_proj = block.attn.o_proj
        norm = block.ln_1
        norm_mro = tuple(norm.__class__.__mro__)
        norm_te_bases = [
            base
            for base in norm_mro
            if str(base.__module__).startswith("transformer_engine")
        ]
        norm_te_mro = tuple(
            f"{base.__module__}.{base.__name__}" for base in norm_te_bases
        )
        expected_norm_te_mro = (
            "transformer_engine.pytorch.module.rmsnorm.RMSNorm",
            "transformer_engine.pytorch.ops.basic.rmsnorm.RMSNorm",
            "transformer_engine.pytorch.ops.op.BasicOperation",
            "transformer_engine.pytorch.ops.op.FusibleOperation",
        )
        if (
            norm.__class__.__name__ != "RMSNorm"
            or norm_te_mro != expected_norm_te_mro
            or norm.weight.dtype != torch.bfloat16
            or not norm.weight.is_cuda
        ):
            raise RuntimeError(
                "R17 exact checkpoint requires the one formal CUDA BF16 TE RMSNorm "
                f"at layer={layer_idx}; mro="
                f"{[base.__module__ + '.' + base.__name__ for base in norm_mro]} "
                f"dtype={norm.weight.dtype} device={norm.weight.device}"
            )
        _require_inert_te_rmsnorm(norm, layer_idx)
        whitelisted_norms.append(norm)
        for child_name, child in block.attn.named_modules():
            mro = tuple(child.__class__.__mro__)
            te_bases = [
                base
                for base in mro
                if str(base.__module__).startswith("transformer_engine")
            ]
            if (
                te_bases
                or child.__class__.__name__.startswith("TEManaged")
                or bool(getattr(child, "is_fused_mlp", False))
            ):
                raise RuntimeError(
                    "R17 KDA attention contains a non-whitelisted TE module: "
                    f"layer={layer_idx} child={child_name} "
                    f"mro={[base.__module__ + '.' + base.__name__ for base in mro]}"
                )
        qkv_is_nvfp4 = getattr(config, "kda_qkv_precision_resolved", "nvfp4") == "nvfp4"
        o_is_nvfp4 = getattr(config, "kda_o_precision_resolved", "nvfp4") == "nvfp4"
        if qkv_is_nvfp4 and not bool(getattr(qkv, "checkpoint_recomputed_input", False)):
            raise RuntimeError(f"R17 QKV must retain shared replay input at layer {layer_idx}")
        if o_is_nvfp4 and bool(getattr(o_proj, "checkpoint_recomputed_input", False)) != _R26_RECOMPUTE_KDA_O_INPUT:
            raise RuntimeError(
                f"R26 O replay-input policy drifted at layer {layer_idx}: "
                f"got={getattr(o_proj, 'checkpoint_recomputed_input', None)} "
                f"expected={_R26_RECOMPUTE_KDA_O_INPUT}"
            )
        _install_forward_counter(qkv, "qkv_compute")
        _install_forward_counter(o_proj, "o_compute")
    observed_norms = tuple(whitelisted_norms)
    if _WHITELISTED_TE_RMSNORMS and tuple(map(id, _WHITELISTED_TE_RMSNORMS)) != tuple(
        map(id, observed_norms)
    ):
        raise RuntimeError("R17 TE RMSNorm whitelist cannot be rebound")
    _WHITELISTED_TE_RMSNORMS = observed_norms
    _o_is_nvfp4 = getattr(config, "kda_o_precision_resolved", "nvfp4") == "nvfp4"
    _TRACKER.set_audit_policy(
        o_recompute=(_R26_RECOMPUTE_KDA_O_INPUT if _o_is_nvfp4 else True),
        mla_mlp_outer_checkpoint=_R28_MLA_MLP_OUTER_CHECKPOINT,
        norm_audit_fn=_audit_whitelisted_norms,
    )
    _TRACKER.configure(kda_layers)
    print(
        "R17 exact KDA model configured | trunk_layers=32 | kda_layers="
        + ",".join(str(value) for value in kda_layers)
        + f" | O={('shared-replay' if _R26_RECOMPUTE_KDA_O_INPUT else ('wgrad-column-retained' if _R28_KDA_O_WGRAD_ONLY else 'private-packed'))} | QKV=shared-replay"
        + f" | MLA_MLP_outer_ckpt={int(_R28_MLA_MLP_OUTER_CHECKPOINT)}"
        + " | memo=tri-packed-24/24"
        + " | memo_recompute=" + ",".join(str(v) for v in sorted(_R26_KDA_MEMO_RECOMPUTE_LAYERS))
    )
    return tuple(kda_layers)


def r20_mla_mlp_checkpoint(
    checkpoint_fn: Callable[..., torch.Tensor],
    fn: Callable[[torch.Tensor], torch.Tensor],
    x: torch.Tensor,
    *,
    layer_idx: int,
) -> torch.Tensor:
    """Legacy MLA outer-checkpoint path; disabled in R28 production."""
    if not _R28_MLA_MLP_OUTER_CHECKPOINT:
        raise RuntimeError("R28 production forbids whole-MLA-MLP checkpoint replay")
    if int(layer_idx) not in R20_MLA_MLP_CHECKPOINT_LAYERS:
        raise RuntimeError(f"R20 rejected MLA MLP checkpoint layer {layer_idx}")
    if getattr(fn, "__name__", "") != "_mlp_residual":
        raise RuntimeError("R20 MLA checkpoint target must be Block._mlp_residual")
    if getattr(checkpoint_fn, "__name__", "") != "activation_checkpoint":
        raise RuntimeError("R20 MLA checkpoint must use the frozen TE helper")
    _TRACKER.note_mla_mlp_checkpoint(int(layer_idx))
    return checkpoint_fn(fn, x)


def sample_r20_memory_budget_light() -> dict[str, Any]:
    """Allocator-only sample without a driver mem_get_info call or console output."""
    if not torch.cuda.is_available():
        raise RuntimeError("R22 light memory sample requires CUDA")
    device = torch.device("cuda:0")
    current_allocated_gib = torch.cuda.memory_allocated(device) / 1024**3
    current_reserved_gib = torch.cuda.memory_reserved(device) / 1024**3
    peak_allocated_gib = torch.cuda.max_memory_allocated(device) / 1024**3
    peak_reserved_gib = torch.cuda.max_memory_reserved(device) / 1024**3
    last = _REPORTS[-1] if _REPORTS else {}
    return {
        "call_index": int(_AUDIT_CALL_COUNT),
        "physical_gib": float(last.get("physical_gib", torch.cuda.get_device_properties(device).total_memory / 1024**3)),
        "driver_total_gib": float(last.get("driver_total_gib", 0.0)),
        "driver_free_gib": float(last.get("driver_free_gib", 0.0)),
        "current_allocated_gib": current_allocated_gib,
        "current_reserved_gib": current_reserved_gib,
        "peak_allocated_gib": peak_allocated_gib,
        "peak_reserved_gib": peak_reserved_gib,
        "light_sample": True,
    }
