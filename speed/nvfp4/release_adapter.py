"""Fail-closed adapter from the frozen FP8 model to the SM120 NVFP4 operators.

Only the 32 production trunk blocks are eligible.  Provides model installation,
verification, workspace topology auditing, weight-cache management, manual
gradient accumulation lifecycle, and R20 MLP checkpoint state auditing.
"""

from __future__ import annotations

import os
from typing import Any

import torch
from torch import nn

from .kda_o import (
    SM120KDAOFP4Linear,
    _R26_RECOMPUTE_KDA_O_INPUT,
    _R28_KDA_O_WGRAD_ONLY,
)
from .kda_qkv import SM120KDAQKVFP4Linear
from .loop_hooks import _loop_bank_view
from .mlp import SM120TrunkFP4MLP
from .policy import (
    SM120FP4Policy,
    _R22_FP4_WEIGHT_PREFETCH,
    _R26_EPHEMERAL_MLP_FC2_INPUT,
    _r22_fp4_prefetch_stream,
)


_EXPECTED_TRUNK_LAYERS = 32
_EXPECTED_KDA_QKV_LAYERS = 24
_EXPECTED_KDA_O_LAYERS = 24


def _model_uses_gdn2(model: nn.Module) -> bool:
    cfg = getattr(model, "config", None)
    return str(getattr(cfg, "kda_mixer", "kda")).lower() == "gdn2"


def _use_sm120_fp4(config: Any) -> bool:
    return bool(getattr(config, "sm120_fp4_enabled", True)) and not bool(
        getattr(config, "fp8_enabled", False)
    )


def _kda_qkv_nvfp4_enabled(config: Any) -> bool:
    if not _use_sm120_fp4(config):
        return False
    if str(getattr(config, "kda_mixer", "kda")).lower() == "gdn2":
        return False
    resolved = getattr(config, "kda_qkv_precision_resolved", None)
    if resolved is not None:
        return str(resolved).strip().lower() == "nvfp4"
    return os.environ.get("SM120_FP4_KDA_QKV", "1") == "1"


def _kda_o_nvfp4_enabled(config: Any) -> bool:
    if not _use_sm120_fp4(config):
        return False
    if str(getattr(config, "kda_mixer", "kda")).lower() == "gdn2":
        return False
    resolved = getattr(config, "kda_o_precision_resolved", None)
    if resolved is not None:
        return str(resolved).strip().lower() == "nvfp4"
    return os.environ.get("SM120_FP4_KDA_O", "1") == "1"


def _model_uses_sm120_fp4(model: nn.Module) -> bool:
    cfg = getattr(model, "config", None)
    if cfg is not None:
        return _use_sm120_fp4(cfg)
    return any(
        isinstance(
            m,
            (
                SM120ReleaseTrunkFP4MLP,
                SM120ReleaseKDAQKVFP4Linear,
                SM120ReleaseKDAOFP4Linear,
            ),
        )
        for m in model.modules()
    )
_EXPECTED_HIDDEN = 1280
_EXPECTED_KDA_O_IN = 2560
_EXPECTED_INTERMEDIATE = 5120
_EXPECTED_QKV_OUT = 7680
_R20_MLA_MLP_CHECKPOINT_LAYERS = (3, 7, 11, 15, 19, 23, 27, 31)
_R28_MLA_MLP_OUTER_CHECKPOINT = os.environ.get("R28_MLA_MLP_OUTER_CHECKPOINT", "0") == "1"
_WORKSPACE_TOPOLOGY_VERIFIED = False
_R20_MLP_AUDIT_STEP = 0
_R22_MLP_SR_DEVICE_AUDIT_STEP = 0


class SM120ReleaseTrunkFP4MLP(SM120TrunkFP4MLP):
    """State-compatible replacement for the formal TE LayerNormMLP."""

    is_fused_mlp = True
    _is_release_trunk_fp4_mlp = True
    _fp4_expected_slots = frozenset({"fc2_input", "fc2_grad", "fc1_grad"})

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        *,
        eps: float = 1e-5,
        bias: bool = False,
        checkpoint_recomputed_fc2_input: bool = False,
        recompute_fc1_for_backward: bool = False,
    ) -> None:
        if bias:
            raise RuntimeError("The formal trunk MLP is bias-free")
        super().__init__(
            hidden_size,
            intermediate_size,
            eps=eps,
            device="cpu",
            params_dtype=torch.float32,
            manual_grad_accumulation=(
                os.environ.get("SM120_FP4_MANUAL_GRAD_ACCUMULATION", "1") == "1"
            ),
            checkpoint_recomputed_fc2_input=checkpoint_recomputed_fc2_input,
            recompute_fc1_for_backward=recompute_fc1_for_backward,
            policy=SM120FP4Policy(
                with_rht=True,
                with_2d_weight_quantization=True,
                gradient_stochastic_rounding=True,
                row_scaled_activation=False,
                delayed_activation_scaling=True,
                parallel_wgrad=(
                    os.environ.get("SM120_FP4_PARALLEL_WGRAD", "1") == "1"
                ),
            ),
        )
        self._sm120_last_audited_weight_cache_builds = 0

    def norm_weight_parameter(self) -> nn.Parameter:
        return self.layer_norm_weight

    def fc1_weight_parameter(self) -> nn.Parameter:
        return self.fc1_weight

    def fc2_weight_parameter(self) -> nn.Parameter:
        return self.fc2_weight

    @torch.no_grad()
    def reset_fused_parameters(self, std: float) -> None:
        self.layer_norm_weight.fill_(1.0)
        torch.nn.init.normal_(self.fc1_weight, mean=0.0, std=float(std))
        torch.nn.init.normal_(self.fc2_weight, mean=0.0, std=float(std))
        self.invalidate_weight_cache()

    @torch.no_grad()
    def copy_from_reference(
        self,
        norm: nn.Module,
        fc1: nn.Module,
        fc2: nn.Module,
    ) -> None:
        self.layer_norm_weight.copy_(norm.weight)
        self.fc1_weight.copy_(fc1.weight)
        self.fc2_weight.copy_(fc2.weight)
        self.invalidate_weight_cache()


class SM120ReleaseKDAQKVFP4Linear(SM120KDAQKVFP4Linear):
    """State-compatible replacement for one trunk KDA qkv_proj."""

    _fp4_expected_slots = frozenset({"input", "output_grad"})

    def __init__(self, *, device: torch.device, params_dtype: torch.dtype) -> None:
        super().__init__(
            _EXPECTED_HIDDEN,
            _EXPECTED_QKV_OUT,
            bias=False,
            device=device,
            params_dtype=params_dtype,
            manual_grad_accumulation=(
                os.environ.get("SM120_FP4_MANUAL_GRAD_ACCUMULATION", "1") == "1"
            ),
            # QKV is replayed and continues to use the shared packed input.
            checkpoint_recomputed_input=True,
            policy=SM120FP4Policy(
                with_rht=True,
                with_2d_weight_quantization=True,
                gradient_stochastic_rounding=True,
                row_scaled_activation=False,
                delayed_activation_scaling=True,
                parallel_wgrad=(
                    os.environ.get("SM120_FP4_PARALLEL_WGRAD", "1") == "1"
                ),
            ),
        )
        self._sm120_last_audited_weight_cache_builds = 0
        self._sm120_workspace_verified = False


class SM120ReleaseKDAOFP4Linear(SM120KDAOFP4Linear):
    """State-compatible replacement for one trunk KDA o_proj."""

    _fp4_expected_slots = frozenset({"input", "output_grad"})

    def __init__(self, *, device: torch.device, params_dtype: torch.dtype) -> None:
        super().__init__(
            _EXPECTED_KDA_O_IN,
            _EXPECTED_HIDDEN,
            bias=False,
            device=device,
            params_dtype=params_dtype,
            manual_grad_accumulation=(
                os.environ.get("SM120_FP4_MANUAL_GRAD_ACCUMULATION", "1") == "1"
            ),
            # R28 keeps O outside checkpoint replay.  Its rowwise fprop payload
            # is shared globally and only the columnwise Wgrad payload persists.
            checkpoint_recomputed_input=_R26_RECOMPUTE_KDA_O_INPUT,
            policy=SM120FP4Policy(
                with_rht=True,
                with_2d_weight_quantization=True,
                gradient_stochastic_rounding=True,
                row_scaled_activation=False,
                delayed_activation_scaling=True,
                parallel_wgrad=(
                    os.environ.get("SM120_FP4_PARALLEL_WGRAD", "1") == "1"
                ),
            ),
        )
        self._sm120_last_audited_weight_cache_builds = 0
        self._sm120_workspace_verified = False


def _is_production_kda_layer(config: Any, layer_idx: int) -> bool:
    ratio = max(1, int(getattr(config, "kda_to_mla_ratio", 3)))
    layer_no = int(layer_idx) + 1
    n_layer = int(getattr(config, "n_layer", -1))
    if layer_no == n_layer:
        return False
    return (layer_no % (ratio + 1)) != 0


def _r20_mlp_is_checkpoint_recomputed(config: Any, layer_idx: int) -> bool:
    """Return whether the legacy eight-MLA outer MLP replay is active."""

    if int(getattr(config, "n_layer", -1)) != _EXPECTED_TRUNK_LAYERS:
        raise RuntimeError("R28 MLA MLP topology requires exactly 32 trunk layers")
    layer_idx = int(layer_idx)
    expected_mla = not _is_production_kda_layer(config, layer_idx)
    selected = layer_idx in _R20_MLA_MLP_CHECKPOINT_LAYERS
    if selected != expected_mla:
        raise RuntimeError(
            f"R28 MLA MLP selection drifted at layer={layer_idx}: "
            f"selected={selected} expected_mla={expected_mla}"
        )
    return bool(selected and _R28_MLA_MLP_OUTER_CHECKPOINT)


def _validate_checkpoint_workspace_contract(config: Any) -> None:
    """Fail closed outside the two workspace topologies validated by this A/B."""

    observed = {
        "activation_checkpoint_mode": str(getattr(config, "activation_checkpoint_mode", "")).lower(),
        "kda_block_checkpoint": bool(getattr(config, "kda_block_checkpoint", False)),
        "kda_checkpoint_scope": str(getattr(config, "kda_checkpoint_scope", "")).lower(),
        "kda_block_checkpoint_stride": int(getattr(config, "kda_block_checkpoint_stride", -1)),
        "kda_block_checkpoint_offset": int(getattr(config, "kda_block_checkpoint_offset", -1)),
        "mla_block_checkpoint": bool(getattr(config, "mla_block_checkpoint", True)),
    }
    expected_common = {
        "activation_checkpoint_mode": "block",
        "kda_block_checkpoint": True,
        "kda_block_checkpoint_stride": 1,
        "kda_block_checkpoint_offset": 0,
        "mla_block_checkpoint": False,
    }
    observed_common = dict(observed)
    checkpoint_scope = observed_common.pop("kda_checkpoint_scope")
    if observed_common != expected_common or checkpoint_scope not in ("block", "attention"):
        raise RuntimeError(
            "SM120 FP4 A/B supports only full-block or attention-only KDA "
            f"checkpointing; observed={observed}, expected_common={expected_common}"
        )
    if os.environ.get("CHECKPOINT_USE_REENTRANT", "0") == "1":
        raise RuntimeError(
            "SM120 FP4 shared fc2-input workspace is validated only for "
            "non-reentrant checkpointing"
        )


def build_sm120_trunk_fp4_mlp(
    *,
    config: Any,
    layer_idx: int,
    fallback_cls: type[nn.Module],
) -> nn.Module:
    """Build one exact-shape trunk replacement and reject every other scope."""

    hidden = int(getattr(config, "n_embd", -1))
    if not _use_sm120_fp4(config):
        return fallback_cls(hidden, 4 * hidden, eps=1e-5, bias=False)
    layer_idx = int(layer_idx)
    n_layer = int(getattr(config, "n_layer", -1))
    if n_layer != _EXPECTED_TRUNK_LAYERS:
        raise RuntimeError(f"SM120 FP4 requires exactly 32 trunk layers, got {n_layer}")
    if not 0 <= layer_idx < n_layer:
        raise RuntimeError(f"SM120 FP4 must not replace MTP/non-trunk layer {layer_idx}")
    if hidden != _EXPECTED_HIDDEN:
        raise RuntimeError(f"SM120 FP4 requires hidden=1280, got {hidden}")
    _validate_checkpoint_workspace_contract(config)
    checkpoint_recomputed = _r20_mlp_is_checkpoint_recomputed(config, layer_idx)
    # R28 uses one custom-backward topology for all 32 trunk MLPs.  When the
    # obsolete MLA outer checkpoint is disabled, every layer reconstructs FC1
    # internally and never replays the second FC2 GEMM.
    recompute_fc1_for_backward = not checkpoint_recomputed
    return SM120ReleaseTrunkFP4MLP(
        hidden,
        4 * hidden,
        eps=1e-5,
        bias=False,
        checkpoint_recomputed_fc2_input=checkpoint_recomputed,
        recompute_fc1_for_backward=recompute_fc1_for_backward,
    )


@torch.no_grad()
def install_sm120_kda_qkv_fp4(model: nn.Module, config: Any) -> int:
    """Replace exactly the 24 trunk KDA qkv_proj modules before FP8 conversion."""

    if not _kda_qkv_nvfp4_enabled(config):
        return 0
    if os.environ.get("SM120_FP4_KDA_QKV", "0") != "1":
        raise RuntimeError("R11 requires SM120_FP4_KDA_QKV=1")
    if int(getattr(config, "n_layer", -1)) != _EXPECTED_TRUNK_LAYERS:
        raise RuntimeError("R11 qkv overlay requires exactly 32 trunk layers")
    if int(getattr(config, "n_embd", -1)) != _EXPECTED_HIDDEN:
        raise RuntimeError("R11 qkv overlay requires hidden=1280")
    if int(getattr(config, "n_head", -1)) != 20:
        raise RuntimeError("R11 qkv overlay requires 20 KDA heads")
    if int(getattr(config, "kda_head_dim", -1)) != 128:
        raise RuntimeError("R11 qkv overlay requires KDA head_dim=128")
    _validate_checkpoint_workspace_contract(config)

    blocks = list(model.transformer.h)
    expected_indices = [
        index
        for index in range(_EXPECTED_TRUNK_LAYERS)
        if _is_production_kda_layer(config, index)
    ]
    if len(expected_indices) != _EXPECTED_KDA_QKV_LAYERS:
        raise RuntimeError(f"Expected 24 KDA indices, got {expected_indices}")

    installed = []
    for index, block in enumerate(blocks):
        attention_kind = getattr(block.attn, "attention_kind", "")
        should_replace = index in expected_indices
        if should_replace and attention_kind != "kda":
            raise RuntimeError(f"Layer {index} is expected KDA, got {attention_kind!r}")
        if not should_replace:
            if attention_kind == "kda":
                raise RuntimeError(f"Unexpected extra KDA layer at {index}")
            continue
        old = block.attn.qkv_proj
        if isinstance(old, SM120KDAQKVFP4Linear):
            raise RuntimeError(f"qkv_proj was already replaced at layer {index}")
        if tuple(old.weight.shape) != (_EXPECTED_QKV_OUT, _EXPECTED_HIDDEN):
            raise RuntimeError(
                f"Unexpected qkv_proj weight at layer {index}: {tuple(old.weight.shape)}"
            )
        old_bias = getattr(old, "bias", None)
        if old_bias is not None and int(old_bias.numel()) != 0:
            raise RuntimeError(f"KDA qkv_proj unexpectedly has bias at layer {index}")
        new = SM120ReleaseKDAQKVFP4Linear(
            device=old.weight.device,
            params_dtype=old.weight.dtype,
        )
        new.copy_from(old)
        block.attn.qkv_proj = new
        installed.append(f"transformer.h.{index}.attn.qkv_proj")

    if len(installed) != _EXPECTED_KDA_QKV_LAYERS:
        raise RuntimeError(f"Installed {len(installed)} FP4 qkv_proj modules, expected 24")
    print(
        "SM120 KDA qkv FP4 installed before TE conversion | layers=24 | "
        "shape=1280->7680 | MTP/MLA=unchanged"
    )
    return len(installed)


def verify_sm120_kda_qkv_fp4_model(model: nn.Module, config: Any) -> int:
    """Reject any scope drift after the remaining linears are converted to FP8."""

    if not _kda_qkv_nvfp4_enabled(config):
        stray = [
            name
            for name, module in model.named_modules()
            if isinstance(module, SM120KDAQKVFP4Linear)
        ]
        if stray:
            raise RuntimeError(
                f"KDA qkv_proj NVFP4 is disabled, but found stray FP4 modules: {stray[:8]}"
            )
        return 0
    expected_names = [
        f"transformer.h.{index}.attn.qkv_proj"
        for index in range(_EXPECTED_TRUNK_LAYERS)
        if _is_production_kda_layer(config, index)
    ]
    found = [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, SM120ReleaseKDAQKVFP4Linear)
    ]
    actual_names = [name for name, _ in found]
    if actual_names != expected_names:
        raise RuntimeError(
            f"R11 qkv FP4 scope mismatch: expected={expected_names}, actual={actual_names}"
        )
    if len(found) != _EXPECTED_KDA_QKV_LAYERS:
        raise RuntimeError(f"Expected 24 FP4 qkv_proj modules, got {len(found)}")
    for name, module in found:
        if (module.in_features, module.out_features) != (
            _EXPECTED_HIDDEN,
            _EXPECTED_QKV_OUT,
        ):
            raise RuntimeError(f"Unexpected FP4 qkv shape at {name}")
        if not module.checkpoint_recomputed_input:
            raise RuntimeError(f"qkv checkpoint-recompute contract is disabled at {name}")
        if not module.policy.parallel_wgrad:
            raise RuntimeError(f"parallel Wgrad is required at {name}")
        if module.policy.row_scaled_activation:
            raise RuntimeError(f"row-scaled activation must remain disabled at {name}")
        if not module.manual_grad_accumulation:
            raise RuntimeError(f"manual qkv gradient accumulation is required at {name}")
    for name, module in model.named_modules():
        if name.startswith("mtp_modules") and isinstance(module, SM120KDAQKVFP4Linear):
            raise RuntimeError(f"MTP qkv was incorrectly converted to FP4: {name}")
    print(
        "SM120 KDA qkv FP4 verified after TE conversion | layers=24 | "
        "checkpoint_recompute=1 | parallel_wgrad=1 | MTP/MLA=unchanged"
    )
    return len(found)


@torch.no_grad()
def install_sm120_kda_o_fp4(model: nn.Module, config: Any) -> int:
    """Replace exactly 24 trunk KDA o_proj modules before FP8 conversion."""

    if not _kda_o_nvfp4_enabled(config):
        return 0
    if os.environ.get("SM120_FP4_KDA_O", "0") != "1":
        raise RuntimeError("R12 requires SM120_FP4_KDA_O=1")
    if int(getattr(config, "n_layer", -1)) != _EXPECTED_TRUNK_LAYERS:
        raise RuntimeError("R12 KDA o_proj overlay requires exactly 32 trunk layers")
    if int(getattr(config, "n_embd", -1)) != _EXPECTED_HIDDEN:
        raise RuntimeError("R12 KDA o_proj overlay requires hidden=1280")
    if int(getattr(config, "n_head", -1)) != 20:
        raise RuntimeError("R12 KDA o_proj overlay requires 20 KDA heads")
    if int(getattr(config, "kda_head_dim", -1)) != 128:
        raise RuntimeError("R12 KDA o_proj overlay requires KDA head_dim=128")
    _validate_checkpoint_workspace_contract(config)

    blocks = list(model.transformer.h)
    if len(blocks) != _EXPECTED_TRUNK_LAYERS:
        raise RuntimeError(
            f"R12 KDA o_proj installer found {len(blocks)} trunk blocks, expected 32"
        )
    expected_indices = [
        index
        for index in range(_EXPECTED_TRUNK_LAYERS)
        if _is_production_kda_layer(config, index)
    ]
    if len(expected_indices) != _EXPECTED_KDA_O_LAYERS:
        raise RuntimeError(f"Expected 24 KDA o_proj indices, got {expected_indices}")
    expected_names = [
        f"transformer.h.{index}.attn.o_proj" for index in expected_indices
    ]

    installed = []
    for index, block in enumerate(blocks):
        attention_kind = getattr(block.attn, "attention_kind", "")
        should_replace = index in expected_indices
        if should_replace and attention_kind != "kda":
            raise RuntimeError(f"Layer {index} is expected KDA, got {attention_kind!r}")
        if not should_replace:
            if attention_kind == "kda":
                raise RuntimeError(f"Unexpected extra KDA layer at {index}")
            continue

        old = block.attn.o_proj
        if isinstance(old, SM120KDAOFP4Linear):
            raise RuntimeError(f"KDA o_proj was already replaced at layer {index}")
        if tuple(old.weight.shape) != (_EXPECTED_HIDDEN, _EXPECTED_KDA_O_IN):
            raise RuntimeError(
                f"Unexpected KDA o_proj weight at layer {index}: "
                f"{tuple(old.weight.shape)}"
            )
        old_bias = getattr(old, "bias", None)
        if old_bias is not None and int(old_bias.numel()) != 0:
            raise RuntimeError(f"KDA o_proj unexpectedly has bias at layer {index}")
        new = SM120ReleaseKDAOFP4Linear(
            device=old.weight.device,
            params_dtype=old.weight.dtype,
        )
        new.copy_from(old)
        block.attn.o_proj = new
        installed.append(f"transformer.h.{index}.attn.o_proj")

    if installed != expected_names:
        raise RuntimeError(
            f"R12 KDA o_proj install scope mismatch: "
            f"expected={expected_names}, actual={installed}"
        )
    base_found_names = [
        name
        for name, module in model.named_modules()
        if isinstance(module, SM120KDAOFP4Linear)
    ]
    if base_found_names != expected_names:
        raise RuntimeError(
            "R12 KDA o_proj installer touched MLA/MTP or missed a trunk KDA module: "
            f"expected={expected_names}, actual={base_found_names}"
        )
    print(
        "SM120 KDA o_proj FP4 installed before TE conversion | layers=24 | "
        "shape=2560->1280 | MTP/MLA=unchanged"
    )
    return len(installed)


def verify_sm120_kda_o_fp4_model(model: nn.Module, config: Any) -> int:
    """Reject KDA o_proj scope drift before or after TE FP8 conversion."""

    if not _kda_o_nvfp4_enabled(config):
        stray = [
            name
            for name, module in model.named_modules()
            if isinstance(module, SM120KDAOFP4Linear)
        ]
        if stray:
            raise RuntimeError(
                f"KDA o_proj NVFP4 is disabled, but found stray FP4 modules: {stray[:8]}"
            )
        return 0
    expected_names = [
        f"transformer.h.{index}.attn.o_proj"
        for index in range(_EXPECTED_TRUNK_LAYERS)
        if _is_production_kda_layer(config, index)
    ]
    found = [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, SM120KDAOFP4Linear)
    ]
    actual_names = [name for name, _ in found]
    if actual_names != expected_names:
        raise RuntimeError(
            f"R12 KDA o_proj FP4 scope mismatch: "
            f"expected={expected_names}, actual={actual_names}"
        )
    if len(found) != _EXPECTED_KDA_O_LAYERS:
        raise RuntimeError(f"Expected 24 FP4 KDA o_proj modules, got {len(found)}")
    for name, module in found:
        if not isinstance(module, SM120ReleaseKDAOFP4Linear):
            raise RuntimeError(f"Unexpected non-release KDA o_proj module at {name}")
        if (module.in_features, module.out_features) != (
            _EXPECTED_KDA_O_IN,
            _EXPECTED_HIDDEN,
        ):
            raise RuntimeError(f"Unexpected FP4 KDA o_proj shape at {name}")
        if tuple(module.weight.shape) != (_EXPECTED_HIDDEN, _EXPECTED_KDA_O_IN):
            raise RuntimeError(f"Unexpected FP4 KDA o_proj weight shape at {name}")
        if module.bias is not None:
            raise RuntimeError(f"FP4 KDA o_proj unexpectedly has bias at {name}")
        if module.checkpoint_recomputed_input != _R26_RECOMPUTE_KDA_O_INPUT:
            raise RuntimeError(
                f"R26 KDA o_proj replay-input policy drifted at {name}: "
                f"got={module.checkpoint_recomputed_input} expected={_R26_RECOMPUTE_KDA_O_INPUT}"
            )
        if not module.policy.parallel_wgrad:
            raise RuntimeError(f"parallel Wgrad is required at {name}")
        if module.policy.row_scaled_activation:
            raise RuntimeError(f"row-scaled activation must remain disabled at {name}")
        if not module.manual_grad_accumulation:
            raise RuntimeError(f"manual KDA o_proj gradient accumulation is required at {name}")
        parent = model
        for part in name.split(".")[:-1]:
            parent = parent._modules[part]
        if getattr(parent, "attention_kind", "") != "kda":
            raise RuntimeError(f"FP4 KDA o_proj parent is not KDA at {name}")
        if name.startswith("mtp_modules"):
            raise RuntimeError(f"MTP o_proj was incorrectly converted to FP4: {name}")
    o_mode = (
        "shared-replay" if _R26_RECOMPUTE_KDA_O_INPUT
        else ("wgrad-column-retained" if _R28_KDA_O_WGRAD_ONLY else "private-packed")
    )
    print(
        "SM120 KDA o_proj FP4 verified after TE conversion | layers=24 | "
        f"checkpoint_recompute={int(_R26_RECOMPUTE_KDA_O_INPUT)}/{o_mode} | "
        "parallel_wgrad=1 | MTP/MLA=unchanged"
    )
    return len(found)


def verify_sm120_trunk_fp4_model(model: nn.Module, config: Any) -> int:
    """Verify the overlay changed exactly transformer.h.[0:32].mlp."""

    if not _use_sm120_fp4(config):
        return 0
    found = [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, SM120ReleaseTrunkFP4MLP)
    ]
    expected_names = [f"transformer.h.{i}.mlp" for i in range(_EXPECTED_TRUNK_LAYERS)]
    actual_names = [name for name, _ in found]
    if actual_names != expected_names:
        raise RuntimeError(
            "SM120 FP4 scope mismatch: "
            f"expected={expected_names}, actual={actual_names}"
        )
    if int(getattr(config, "n_layer", -1)) != _EXPECTED_TRUNK_LAYERS:
        raise RuntimeError("Formal trunk layer count changed under the FP4 overlay")
    checkpointed_names = []
    private_names = []
    fc1_recompute_names = []
    for name, module in found:
        if (module.hidden_size, module.intermediate_size) != (
            _EXPECTED_HIDDEN,
            _EXPECTED_INTERMEDIATE,
        ):
            raise RuntimeError(f"Unexpected FP4 shape at {name}")
        if not module.policy.delayed_activation_scaling:
            raise RuntimeError(f"Delayed activation scaling is required at {name}")
        if module.policy.row_scaled_activation:
            raise RuntimeError(f"row_scaled_activation must remain disabled at {name}")
        layer_idx = int(name.split(".")[2])
        expected_recompute = _r20_mlp_is_checkpoint_recomputed(config, layer_idx)
        if module.checkpoint_recomputed_fc2_input != expected_recompute:
            raise RuntimeError(
                f"Checkpoint-aware fc2-input scope mismatch at {name}: "
                f"got={module.checkpoint_recomputed_fc2_input}, expected={expected_recompute}"
            )
        expected_fc1_recompute = not expected_recompute
        if module.recompute_fc1_for_backward != expected_fc1_recompute:
            raise RuntimeError(
                f"Retained-MLP FC1 recompute mismatch at {name}: "
                f"got={module.recompute_fc1_for_backward}, expected={expected_fc1_recompute}"
            )
        if expected_fc1_recompute:
            fc1_recompute_names.append(name)
        (checkpointed_names if expected_recompute else private_names).append(name)
    expected_checkpointed_names = (
        [f"transformer.h.{index}.mlp" for index in _R20_MLA_MLP_CHECKPOINT_LAYERS]
        if _R28_MLA_MLP_OUTER_CHECKPOINT else []
    )
    expected_checkpointed = len(expected_checkpointed_names)
    expected_private = _EXPECTED_TRUNK_LAYERS - expected_checkpointed
    expected_private_names = [
        f"transformer.h.{index}.mlp"
        for index in range(_EXPECTED_TRUNK_LAYERS)
        if f"transformer.h.{index}.mlp" not in set(expected_checkpointed_names)
    ]
    if checkpointed_names != expected_checkpointed_names:
        raise RuntimeError(
            "R28 MLA outer-checkpoint scope drifted: "
            f"expected={expected_checkpointed_names}, actual={checkpointed_names}"
        )
    if private_names != expected_private_names:
        raise RuntimeError(
            "R28 private MLP scope drifted: "
            f"expected={expected_private_names}, actual={private_names}"
        )
    if len(checkpointed_names) != expected_checkpointed or len(private_names) != expected_private:
        raise RuntimeError(
            "Unexpected checkpoint-aware fc2-input topology: "
            f"got {len(checkpointed_names)} + {len(private_names)}"
        )
    for name, module in model.named_modules():
        if name.startswith("mtp_modules") and isinstance(module, SM120TrunkFP4MLP):
            raise RuntimeError(f"MTP was incorrectly converted to FP4: {name}")
    print(
        "SM120 trunk FP4 overlay verified | layers=32 | shape=1280<->5120 | "
        "MTP=unchanged | delayed_amax=1 | row_scaled_activation=0 | "
        f"fc2_input={'global-ephemeral' if _R26_EPHEMERAL_MLP_FC2_INPUT else 'mla-shared/kda-private'}:"
        f"{len(checkpointed_names)}/{len(private_names)} | "
        f"retained_fc1_recompute={len(fc1_recompute_names)} | "
        f"manual_grad_accum={int(found[0][1].manual_grad_accumulation)}"
    )
    return len(found)


@torch.no_grad()
def _verify_sm120_kda_qkv_workspace(model: nn.Module) -> int:
    model = _loop_bank_view(model)
    found = [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, SM120ReleaseKDAQKVFP4Linear)
    ]
    if len(found) != _EXPECTED_KDA_QKV_LAYERS:
        raise RuntimeError(f"Expected 24 qkv workspace owners, found {len(found)}")
    if all(module._sm120_workspace_verified for _, module in found):
        return len(found)

    def packed_ptrs(buffers):
        return (
            int(buffers.row_data.data_ptr()),
            int(buffers.row_scale.data_ptr()),
            int(buffers.column_data.data_ptr()),
            int(buffers.column_scale.data_ptr()),
        )

    for slot in ("input", "output_grad"):
        packed = []
        amax = set()
        for name, module in found:
            buffers = module._quant_buffers.get(slot)
            if buffers is None:
                raise RuntimeError(f"{name} has not allocated qkv {slot}")
            packed.append(packed_ptrs(buffers))
            amax.add(int(buffers.row_amax.data_ptr()))
            amax.add(int(buffers.column_amax.data_ptr()))
        if len(set(packed)) != 1:
            raise RuntimeError(f"qkv {slot} packed scratch is not shared across KDA layers")
        if len(amax) != 2 * _EXPECTED_KDA_QKV_LAYERS:
            raise RuntimeError(f"qkv {slot} delayed-amax metadata is unexpectedly shared")
    if any(
        module.manual_grad_accumulation and module._weight_grad_accumulator is None
        for _, module in found
    ):
        raise RuntimeError("qkv manual gradient accumulator was not allocated")
    for _, module in found:
        module._sm120_workspace_verified = True
    print(
        "SM120 KDA qkv FP4 workspace verified | input/grad packed=shared | "
        "delayed_amax=per-layer | manual_grad=per-layer"
    )
    return len(found)


@torch.no_grad()
def _verify_sm120_kda_o_workspace(model: nn.Module) -> int:
    """Audit R28 O-input rowwise-scratch / columnwise-retained topology."""
    model = _loop_bank_view(model)

    found = [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, SM120ReleaseKDAOFP4Linear)
    ]
    if len(found) != _EXPECTED_KDA_O_LAYERS:
        raise RuntimeError(f"Expected 24 KDA o_proj workspace owners, found {len(found)}")
    if all(module._sm120_workspace_verified for _, module in found):
        return len(found)

    def row_ptrs(buffers):
        return (int(buffers.row_data.data_ptr()), int(buffers.row_scale.data_ptr()))

    def col_ptrs(buffers):
        return (int(buffers.column_data.data_ptr()), int(buffers.column_scale.data_ptr()))

    o_rows: dict[str, tuple[tuple[int, int], ...]] = {}
    o_cols: dict[str, tuple[tuple[int, int], ...]] = {}
    for slot in ("input", "output_grad"):
        rows = []
        cols = []
        amax = set()
        for name, module in found:
            buffers = module._quant_buffers.get(slot)
            if buffers is None:
                raise RuntimeError(f"{name} has not allocated KDA o_proj {slot}")
            rp = row_ptrs(buffers)
            cp = col_ptrs(buffers)
            if len(set(rp + cp)) != 4:
                raise RuntimeError(f"{name} KDA o_proj {slot} aliases within a packed group")
            rows.append(rp)
            cols.append(cp)
            amax.add(int(buffers.row_amax.data_ptr()))
            amax.add(int(buffers.column_amax.data_ptr()))
        if slot == "output_grad":
            expected_row_groups = expected_col_groups = 1
        elif _R26_RECOMPUTE_KDA_O_INPUT:
            expected_row_groups = expected_col_groups = 1
        elif _R28_KDA_O_WGRAD_ONLY:
            expected_row_groups = 1
            expected_col_groups = _EXPECTED_KDA_O_LAYERS
        else:
            expected_row_groups = expected_col_groups = _EXPECTED_KDA_O_LAYERS
        if len(set(rows)) != expected_row_groups or len(set(cols)) != expected_col_groups:
            raise RuntimeError(
                f"KDA o_proj {slot} orientation groups row/col="
                f"{len(set(rows))}/{len(set(cols))}, expected="
                f"{expected_row_groups}/{expected_col_groups}"
            )
        if len(amax) != 2 * _EXPECTED_KDA_O_LAYERS:
            raise RuntimeError(
                f"KDA o_proj {slot} delayed-amax metadata is unexpectedly shared"
            )
        o_rows[slot] = tuple(rows)
        o_cols[slot] = tuple(cols)

    qkv_found = [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, SM120ReleaseKDAQKVFP4Linear)
    ]
    if len(qkv_found) != _EXPECTED_KDA_QKV_LAYERS:
        raise RuntimeError(
            f"Expected 24 QKV owners for O/QKV alias audit, found {len(qkv_found)}"
        )

    def qkv_storage(slot: str) -> set[int]:
        rows = []
        cols = []
        for name, module in qkv_found:
            buffers = module._quant_buffers.get(slot)
            if buffers is None:
                raise RuntimeError(f"{name} has not allocated QKV {slot}")
            rows.append(row_ptrs(buffers))
            cols.append(col_ptrs(buffers))
        if len(set(rows)) != 1 or len(set(cols)) != 1:
            raise RuntimeError(f"QKV {slot} packed scratch is not shared")
        return set(rows[0] + cols[0])

    qkv_input_storage = qkv_storage("input")
    qkv_dy_storage = qkv_storage("output_grad")
    o_dy_storage = set(o_rows["output_grad"][0] + o_cols["output_grad"][0])
    o_input_storage = set()
    for rp, cp in zip(o_rows["input"], o_cols["input"]):
        o_input_storage.update(rp)
        o_input_storage.update(cp)
    pairs = {
        "o_input_vs_o_dy": (o_input_storage, o_dy_storage),
        "o_input_vs_qkv_input": (o_input_storage, qkv_input_storage),
        "o_input_vs_qkv_dy": (o_input_storage, qkv_dy_storage),
        "o_dy_vs_qkv_input": (o_dy_storage, qkv_input_storage),
        "o_dy_vs_qkv_dy": (o_dy_storage, qkv_dy_storage),
        "qkv_input_vs_qkv_dy": (qkv_input_storage, qkv_dy_storage),
    }
    for label, (left, right) in pairs.items():
        if left & right:
            raise RuntimeError(f"KDA packed workspace aliases at {label}")

    if any(
        module.manual_grad_accumulation and module._weight_grad_accumulator is None
        for _, module in found
    ):
        raise RuntimeError("KDA o_proj manual gradient accumulator was not allocated")
    for _, module in found:
        module._sm120_workspace_verified = True
    if _R26_RECOMPUTE_KDA_O_INPUT:
        input_desc = "shared-replay row/col=1/1"
    elif _R28_KDA_O_WGRAD_ONLY:
        input_desc = "no-replay row/col=1/24"
    else:
        input_desc = "private row/col=24/24"
    print(
        "SM120 KDA o_proj FP4 workspace verified | "
        f"input={input_desc} | grad=row/col=1/1 | "
        "O/QKV packed groups disjoint | delayed_amax=per-layer | manual_grad=per-layer"
    )
    return len(found)


@torch.no_grad()
def prefetch_sm120_fp4_weight_caches(model: nn.Module) -> int:
    """Enqueue next-step FP4 weight quantization on one background stream."""
    if not _model_uses_sm120_fp4(model):
        return 0
    model = _loop_bank_view(model)
    if not _R22_FP4_WEIGHT_PREFETCH:
        return 0
    found = [
        module for module in model.modules()
        if isinstance(module, (
            SM120ReleaseTrunkFP4MLP,
            SM120ReleaseKDAQKVFP4Linear,
            SM120ReleaseKDAOFP4Linear,
        ))
    ]
    use_gdn2 = _model_uses_gdn2(model)
    expected = (
        _EXPECTED_TRUNK_LAYERS
        if use_gdn2
        else (_EXPECTED_TRUNK_LAYERS + _EXPECTED_KDA_QKV_LAYERS + _EXPECTED_KDA_O_LAYERS)
    )
    if len(found) != expected:
        raise RuntimeError(
            f"R22 FP4 prefetch expected {expected} cache owners, found {len(found)}"
        )
    device = found[0].weight.device if hasattr(found[0], "weight") else found[0].fc1_weight.device
    device_index = int(device.index or 0)
    stream = _r22_fp4_prefetch_stream(device_index)
    stream.wait_stream(torch.cuda.current_stream(device))
    for module in found:
        module.prefetch_weight_cache(stream)
    return len(found)


@torch.no_grad()
def audit_and_invalidate_sm120_fp4_weight_caches(model: nn.Module) -> int:
    """Invalidate FP4 weight caches; strict build-count checks are opt-in."""
    if not _model_uses_sm120_fp4(model):
        return 0
    model = _loop_bank_view(model)

    if os.environ.get("KDA_STRICT_AUDIT", "0") != "1":
        count = 0
        for module in model.modules():
            if isinstance(
                module,
                (SM120ReleaseTrunkFP4MLP, SM120ReleaseKDAQKVFP4Linear, SM120ReleaseKDAOFP4Linear),
            ):
                module._sm120_last_audited_weight_cache_builds = int(module.weight_cache_builds)
                module.invalidate_weight_cache()
                count += 1
        return count

    mlp_found = [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, SM120ReleaseTrunkFP4MLP)
    ]
    qkv_found = [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, SM120ReleaseKDAQKVFP4Linear)
    ]
    o_found = [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, SM120ReleaseKDAOFP4Linear)
    ]
    use_gdn2 = _model_uses_gdn2(model)
    expected_qkv = 0 if use_gdn2 else _EXPECTED_KDA_QKV_LAYERS
    expected_o = 0 if use_gdn2 else _EXPECTED_KDA_O_LAYERS
    if len(mlp_found) != _EXPECTED_TRUNK_LAYERS:
        raise RuntimeError(
            f"Expected 32 MLP FP4 cache owners, found {len(mlp_found)}"
        )
    if len(qkv_found) != expected_qkv:
        raise RuntimeError(f"Expected {expected_qkv} qkv FP4 cache owners, found {len(qkv_found)}")
    if len(o_found) != expected_o:
        raise RuntimeError(f"Expected {expected_o} KDA o_proj FP4 cache owners, found {len(o_found)}")
    failures = []
    for name, module in mlp_found + qkv_found + o_found:
        previous = int(module._sm120_last_audited_weight_cache_builds)
        current = int(module.weight_cache_builds)
        delta = current - previous
        if delta != 1:
            failures.append(f"{name}: builds {previous}->{current} (delta={delta})")
        module._sm120_last_audited_weight_cache_builds = current
        module.invalidate_weight_cache()
    if failures:
        raise RuntimeError(
            "FP4 weights must be generated exactly once per optimizer step; "
            + "; ".join(failures)
        )
    if not use_gdn2:
        _verify_sm120_kda_qkv_workspace(model)
        _verify_sm120_kda_o_workspace(model)
    return len(mlp_found) + len(qkv_found) + len(o_found)


@torch.no_grad()
def materialize_sm120_fp4_accumulated_grads(model: nn.Module) -> int:
    """Expose persistent MLP, QKV, and KDA-O grads to the formal optimizer."""
    if not _model_uses_sm120_fp4(model):
        return 0
    model = _loop_bank_view(model)

    mlp_found = [
        module
        for module in model.modules()
        if isinstance(module, SM120ReleaseTrunkFP4MLP)
    ]
    qkv_found = [
        module
        for module in model.modules()
        if isinstance(module, SM120ReleaseKDAQKVFP4Linear)
    ]
    o_found = [
        module
        for module in model.modules()
        if isinstance(module, SM120ReleaseKDAOFP4Linear)
    ]
    use_gdn2 = _model_uses_gdn2(model)
    expected_qkv = 0 if use_gdn2 else _EXPECTED_KDA_QKV_LAYERS
    expected_o = 0 if use_gdn2 else _EXPECTED_KDA_O_LAYERS
    if len(mlp_found) != _EXPECTED_TRUNK_LAYERS:
        raise RuntimeError(f"Expected 32 MLP FP4 grad owners, found {len(mlp_found)}")
    if len(qkv_found) != expected_qkv:
        raise RuntimeError(f"Expected {expected_qkv} qkv FP4 grad owners, found {len(qkv_found)}")
    if len(o_found) != expected_o:
        raise RuntimeError(f"Expected {expected_o} KDA o_proj FP4 grad owners, found {len(o_found)}")
    for module in mlp_found:
        module.materialize_accumulated_parameter_grads()
    for module in qkv_found:
        module.materialize_accumulated_weight_grad()
    for module in o_found:
        module.materialize_accumulated_weight_grad()
    return len(mlp_found) + len(qkv_found) + len(o_found)


@torch.no_grad()
def reset_sm120_fp4_accumulated_grads(model: nn.Module) -> int:
    """Reset persistent MLP, QKV, and KDA-O grads after an optimizer update."""
    if not _model_uses_sm120_fp4(model):
        return 0
    model = _loop_bank_view(model)

    mlp_found = [
        module
        for module in model.modules()
        if isinstance(module, SM120ReleaseTrunkFP4MLP)
    ]
    qkv_found = [
        module
        for module in model.modules()
        if isinstance(module, SM120ReleaseKDAQKVFP4Linear)
    ]
    o_found = [
        module
        for module in model.modules()
        if isinstance(module, SM120ReleaseKDAOFP4Linear)
    ]
    if len(mlp_found) not in (0, _EXPECTED_TRUNK_LAYERS):
        raise RuntimeError(f"Unexpected MLP FP4 grad owner count: {len(mlp_found)}")
    if len(qkv_found) not in (0, _EXPECTED_KDA_QKV_LAYERS):
        raise RuntimeError(f"Unexpected qkv FP4 grad owner count: {len(qkv_found)}")
    if len(o_found) not in (0, _EXPECTED_KDA_O_LAYERS):
        raise RuntimeError(f"Unexpected KDA o_proj FP4 grad owner count: {len(o_found)}")
    for module in mlp_found:
        module.reset_accumulated_parameter_grads()
    for module in qkv_found:
        module.reset_accumulated_weight_grad()
    for module in o_found:
        module.reset_accumulated_weight_grad()
    return len(mlp_found) + len(qkv_found) + len(o_found)


@torch.no_grad()
def snapshot_sm120_fp4_capture_state(model: nn.Module) -> dict[str, Any]:
    """Snapshot FP4 mutable state immediately before TE CUDA Graph capture."""
    if not _model_uses_sm120_fp4(model):
        return {}
    model = _loop_bank_view(model)

    found = [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, SM120ReleaseTrunkFP4MLP)
    ]
    if len(found) != _EXPECTED_TRUNK_LAYERS:
        raise RuntimeError(f"Expected 32 SM120 FP4 capture owners, found {len(found)}")
    return {name: module.snapshot_capture_state() for name, module in found}


@torch.no_grad()
def restore_sm120_fp4_capture_state(model: nn.Module, state: dict[str, Any]) -> int:
    """Rollback graph-builder warmup/capture mutations before real replay."""
    if not _model_uses_sm120_fp4(model):
        return 0
    model = _loop_bank_view(model)

    found = [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, SM120ReleaseTrunkFP4MLP)
    ]
    if len(found) != _EXPECTED_TRUNK_LAYERS:
        raise RuntimeError(f"Expected 32 SM120 FP4 capture owners, found {len(found)}")
    expected = {name for name, _ in found}
    if set(state) != expected:
        raise RuntimeError(
            "SM120 FP4 capture snapshot scope mismatch: "
            f"expected={sorted(expected)}, got={sorted(state)}"
        )
    for name, module in found:
        module.restore_capture_state(state[name])
    return len(found)


@torch.no_grad()


@torch.no_grad()
def verify_sm120_fp4_workspace_topology(model: nn.Module) -> dict[str, Any]:
    """Validate production packed-workspace aliasing after the first full backward."""
    if not _model_uses_sm120_fp4(model):
        return {}
    model = _loop_bank_view(model)

    found = [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, SM120ReleaseTrunkFP4MLP)
    ]
    if len(found) != _EXPECTED_TRUNK_LAYERS:
        raise RuntimeError(f"Expected 32 SM120 FP4 workspace owners, found {len(found)}")

    checkpointed = [(n, m) for n, m in found if m.checkpoint_recomputed_fc2_input]
    private = [(n, m) for n, m in found if not m.checkpoint_recomputed_fc2_input]
    expected_checkpointed = 8 if _R28_MLA_MLP_OUTER_CHECKPOINT else 0
    expected_private = _EXPECTED_TRUNK_LAYERS - expected_checkpointed
    if (len(checkpointed), len(private)) != (expected_checkpointed, expected_private):
        raise RuntimeError(
            f"Expected R28 MLP workspace topology {expected_checkpointed}+{expected_private}, got "
            f"{len(checkpointed)} + {len(private)}"
        )

    def packed_ptrs(buffers):
        return (
            int(buffers.row_data.data_ptr()),
            int(buffers.row_scale.data_ptr()),
            int(buffers.column_data.data_ptr()),
            int(buffers.column_scale.data_ptr()),
        )

    def delayed_amax_ptrs(buffers):
        return (
            int(buffers.row_amax.data_ptr()),
            int(buffers.column_amax.data_ptr()),
            int(buffers.row_amax_next.data_ptr()),
            int(buffers.column_amax_next.data_ptr()),
        )

    fc2_ptrs = []
    fc2_amax = set()
    for name, module in found:
        buffers = module._quant_buffers.get("fc2_input")
        if buffers is None:
            raise RuntimeError(f"{name} has not allocated fc2_input")
        group = packed_ptrs(buffers)
        if len(set(group)) != 4:
            raise RuntimeError(f"{name} fc2_input aliases within its packed group")
        fc2_ptrs.append(group)
        fc2_amax.update(delayed_amax_ptrs(buffers))
    expected_fc2_groups = 1 if _R26_EPHEMERAL_MLP_FC2_INPUT else (1 + len(private))
    if len(set(fc2_ptrs)) != expected_fc2_groups:
        raise RuntimeError(
            f"R26 fc2_input packed groups={len(set(fc2_ptrs))}, "
            f"expected={expected_fc2_groups}"
        )
    if len(fc2_amax) != 4 * _EXPECTED_TRUNK_LAYERS:
        raise RuntimeError(
            "R26 fc2_input current/next delayed-amax pointers are not all per-layer"
        )
    checkpoint_storage = set(fc2_ptrs[0])
    private_flat = tuple(ptr for group in fc2_ptrs[len(checkpointed):] for ptr in group)

    # The two backward slots remain globally shared across all 32 trunk MLPs.
    grad_groups = {}
    for slot in ("fc1_grad", "fc2_grad"):
        ptrs = []
        delayed_amax = set()
        for name, module in found:
            buffers = module._quant_buffers.get(slot)
            if buffers is None:
                raise RuntimeError(f"{name} has not allocated {slot}")
            group = packed_ptrs(buffers)
            if len(set(group)) != 4:
                raise RuntimeError(f"{name} {slot} aliases within packed group")
            ptrs.append(group)
            delayed_amax.update(delayed_amax_ptrs(buffers))
        if len(set(ptrs)) != 1:
            raise RuntimeError(f"{slot} packed scratch is not globally shared")
        if len(delayed_amax) != 4 * _EXPECTED_TRUNK_LAYERS:
            raise RuntimeError(
                f"R20 {slot} current/next delayed-amax pointers are not all per-layer"
            )
        grad_groups[slot] = set(ptrs[0])
    retained_groups = set().union(*(set(group) for group in fc2_ptrs))
    if grad_groups["fc1_grad"] & grad_groups["fc2_grad"]:
        raise RuntimeError("R20 fc1_grad/fc2_grad shared groups alias")
    for slot, storage in grad_groups.items():
        if storage & retained_groups:
            raise RuntimeError(f"R20 {slot} aliases retained/shared fc2_input")

    unique_packed: dict[int, int] = {}
    grad_accumulator_bytes = 0
    for _, module in found:
        for buffers in module._quant_buffers.values():
            for tensor in (
                buffers.row_data, buffers.row_scale,
                buffers.column_data, buffers.column_scale,
            ):
                unique_packed.setdefault(int(tensor.data_ptr()), int(tensor.numel() * tensor.element_size()))
        for tensor in module._parameter_grad_accumulators.values():
            grad_accumulator_bytes += int(tensor.numel() * tensor.element_size())

    projection_modules = [
        module
        for module in model.modules()
        if isinstance(
            module,
            (SM120ReleaseKDAQKVFP4Linear, SM120ReleaseKDAOFP4Linear),
        )
    ]
    expected_proj = 0 if _model_uses_gdn2(model) else (_EXPECTED_KDA_QKV_LAYERS + _EXPECTED_KDA_O_LAYERS)
    if len(projection_modules) != expected_proj:
        raise RuntimeError(
            f"Expected {expected_proj} KDA FP4 projection workspace owners, "
            f"found {len(projection_modules)}"
        )
    for module in projection_modules:
        for buffers in module._quant_buffers.values():
            for tensor in (
                buffers.row_data, buffers.row_scale,
                buffers.column_data, buffers.column_scale,
            ):
                unique_packed.setdefault(
                    int(tensor.data_ptr()),
                    int(tensor.numel() * tensor.element_size()),
                )
        accumulator = module._weight_grad_accumulator
        if accumulator is not None:
            grad_accumulator_bytes += int(
                accumulator.numel() * accumulator.element_size()
            )

    report = {
        "checkpointed_fc2_input_layers": len(checkpointed),
        "private_fc2_input_layers": len(private),
        "unique_fc2_input_packed_groups": len(set(fc2_ptrs)),
        "shared_grad_slots": 2,
        "manual_grad_accumulation": bool(found[0][1].manual_grad_accumulation),
        "kda_fp4_projection_owners": len(projection_modules),
        "unique_quant_packed_gib": sum(unique_packed.values()) / 1024**3,
        "manual_grad_accumulator_gib": grad_accumulator_bytes / 1024**3,
    }
    print(
        "SM120 FP4 workspace topology verified | "
        f"fc2_input_groups={report['unique_fc2_input_packed_groups']} "
        f"({len(checkpointed)} outer-replay + {len(private)} internal-recompute; "
        f"ephemeral={int(_R26_EPHEMERAL_MLP_FC2_INPUT)}) | "
        "grad_scratch=shared | "
        f"unique_packed={report['unique_quant_packed_gib']:.2f}GiB | "
        f"manual_grad={report['manual_grad_accumulator_gib']:.2f}GiB"
    )
    return report


@torch.no_grad()
def audit_r20_mlp_checkpoint_state(model: nn.Module) -> dict[str, int]:
    """Require one-step quant/commit/SR deltas for all 32 custom FP4 MLPs."""
    model = _loop_bank_view(model)

    global _R20_MLP_AUDIT_STEP, _R22_MLP_SR_DEVICE_AUDIT_STEP
    long_train = os.environ.get("LONG_TRAIN", "0") == "1"
    expected_audits = int(os.environ.get("MAX_STEPS", "0"))
    if os.environ.get("KDA_STRICT_AUDIT", "0") != "1":
        # Keep only the checkpoint-visible step counter.  Do not traverse 32 MLPs
        # or transfer stochastic-rounding counters to the host in production.
        _R20_MLP_AUDIT_STEP += 1
        _R22_MLP_SR_DEVICE_AUDIT_STEP = _R20_MLP_AUDIT_STEP
        return {}
    if expected_audits <= 0:
        raise RuntimeError("MLP audit requires MAX_STEPS > 0")
    if _R20_MLP_AUDIT_STEP >= expected_audits:
        raise RuntimeError(
            f"R20 MLP state audit was called more than {expected_audits} times"
        )

    found = [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, SM120ReleaseTrunkFP4MLP)
    ]
    if len(found) != _EXPECTED_TRUNK_LAYERS:
        raise RuntimeError(f"R20 expected 32 MLP audit owners, found {len(found)}")
    totals = {
        "fc2_input_quant": 0,
        "fc2_grad_quant": 0,
        "fc1_grad_quant": 0,
        "fc2_input_commit": 0,
        "fc2_grad_commit": 0,
        "fc1_grad_commit": 0,
    }
    expected_sr = {
        "fc2_grad": 1_342_177_280,
        "fc1_grad": 5_368_709_120,
    }
    next_audit_step = _R20_MLP_AUDIT_STEP + 1
    sr_device_interval = max(1, int(os.environ.get(
        "R22_DEVICE_STATE_AUDIT_INTERVAL", "16" if long_train else "1"
    )))
    check_sr_device = (
        not long_train
        or next_audit_step == 1
        or next_audit_step % sr_device_interval == 0
        or next_audit_step == expected_audits
    )
    sr_steps_since_device_check = next_audit_step - _R22_MLP_SR_DEVICE_AUDIT_STEP
    if check_sr_device and sr_steps_since_device_check <= 0:
        raise RuntimeError("R22 SR device-audit step accounting drifted")
    # Collect all CUDA stochastic-rounding counters only on the periodic device
    # audit. Host-side quantize/commit call counts are still checked every step.
    # synchronization.  The R20 audit used offset.item() 64 times per optimizer
    # step; that preserved correctness but inserted repeated driver round-trips.
    sr_audit_rows: list[tuple[str, SM120ReleaseTrunkFP4MLP, str, int, int]] = []
    sr_device_scalars: list[torch.Tensor] = []
    for name, module in found:
        layer_idx = int(name.split(".")[2])
        selected = layer_idx in _R20_MLA_MLP_CHECKPOINT_LAYERS
        expected_quant = {
            "fc2_input": 128 if (_R26_EPHEMERAL_MLP_FC2_INPUT or selected) else 64,
            "fc2_grad": 64,
            "fc1_grad": 64,
        }
        for slot, wanted in expected_quant.items():
            current = int(module._r20_quantize_counts.get(slot, 0))
            previous = int(module._r20_last_audited_quantize_counts.get(slot, 0))
            delta = current - previous
            if delta != wanted:
                raise RuntimeError(
                    f"R20 quant count drift at {name}/{slot}: {previous}->{current}, "
                    f"delta={delta}, expected={wanted}"
                )
            module._r20_last_audited_quantize_counts[slot] = current
            totals[f"{slot}_quant"] += delta
        for slot in ("fc2_input", "fc2_grad", "fc1_grad"):
            current = int(module._r20_commit_counts.get(slot, 0))
            previous = int(module._r20_last_audited_commit_counts.get(slot, 0))
            delta = current - previous
            if delta != 64:
                raise RuntimeError(
                    f"R20 delayed-amax commit drift at {name}/{slot}: "
                    f"{previous}->{current}, delta={delta}, expected=64"
                )
            module._r20_last_audited_commit_counts[slot] = current
            totals[f"{slot}_commit"] += delta
        if check_sr_device:
            for slot, wanted_per_step in expected_sr.items():
                offset = module._sr_offset_tensors.get(slot)
                if offset is None or offset.numel() != 1 or offset.dtype != torch.int64:
                    raise RuntimeError(f"R20 missing device SR counter at {name}/{slot}")
                previous = int(module._r20_last_audited_sr_offsets.get(slot, 0))
                wanted = int(wanted_per_step) * int(sr_steps_since_device_check)
                sr_audit_rows.append((name, module, slot, previous, wanted))
                sr_device_scalars.append(offset.reshape(1))
    if check_sr_device:
        if not sr_device_scalars:
            raise RuntimeError("R22 SR device audit found no counters")
        current_values = torch.cat(sr_device_scalars, dim=0).cpu().tolist()
        if len(current_values) != len(sr_audit_rows):
            raise RuntimeError("R22 SR audit scalar transfer count mismatch")
        for (name, module, slot, previous, wanted), current_raw in zip(
            sr_audit_rows, current_values
        ):
            current = int(current_raw)
            if current - previous != wanted:
                raise RuntimeError(
                    f"R20 SR delta drift at {name}/{slot}: {previous}->{current}, "
                    f"expected_delta={wanted}"
                )
            module._r20_last_audited_sr_offsets[slot] = current
        _R22_MLP_SR_DEVICE_AUDIT_STEP = next_audit_step
    expected_totals = {
        "fc2_input_quant": 4_096 if _R26_EPHEMERAL_MLP_FC2_INPUT else 2_560,
        "fc2_grad_quant": 2_048,
        "fc1_grad_quant": 2_048,
        "fc2_input_commit": 2_048,
        "fc2_grad_commit": 2_048,
        "fc1_grad_commit": 2_048,
    }
    if totals != expected_totals:
        raise RuntimeError(f"R20 MLP aggregate audit drifted: {totals} != {expected_totals}")
    _R20_MLP_AUDIT_STEP += 1
    audit_log_interval = max(1, int(os.environ.get(
        "R22_AUDIT_LOG_INTERVAL", "16" if long_train else "1"
    )))
    if (
        not long_train
        or _R20_MLP_AUDIT_STEP == 1
        or _R20_MLP_AUDIT_STEP % audit_log_interval == 0
        or _R20_MLP_AUDIT_STEP == expected_audits
    ):
        print(
            "R20 MLA-MLP quant/state audit passed | "
            f"step={_R20_MLP_AUDIT_STEP}/{expected_audits} "
            f"fc2_input_quant={expected_totals['fc2_input_quant']} "
            "grad_quant=2048/2048 commits=2048/2048/2048 "
            "sr_delta=1342177280/5368709120"
        )
    return totals


@torch.no_grad()
def verify_sm120_fp4_workspace_topology_once(model: nn.Module) -> dict[str, Any] | None:
    """Audit retained/shared FP4 lifetimes after the first complete backward."""

    global _WORKSPACE_TOPOLOGY_VERIFIED
    if _WORKSPACE_TOPOLOGY_VERIFIED or not _model_uses_sm120_fp4(model):
        return None
    report = verify_sm120_fp4_workspace_topology(model)
    cfg = getattr(model, "config", None)
    if not _model_uses_gdn2(model):
        if cfg is None or _kda_qkv_nvfp4_enabled(cfg):
            _verify_sm120_kda_qkv_workspace(model)
        if cfg is None or _kda_o_nvfp4_enabled(cfg):
            _verify_sm120_kda_o_workspace(model)
    _WORKSPACE_TOPOLOGY_VERIFIED = True
    return report



def get_mlp_audit_step() -> int:
    """Return the current R20 MLP audit step counter."""
    return int(_R20_MLP_AUDIT_STEP)


def reset_nvfp4_audit_state(step: int) -> None:
    """Reset module-local NVFP4 audit and workspace-verification state on resume."""
    global _R20_MLP_AUDIT_STEP, _R22_MLP_SR_DEVICE_AUDIT_STEP, _WORKSPACE_TOPOLOGY_VERIFIED
    step = int(step)
    _R20_MLP_AUDIT_STEP = step
    _R22_MLP_SR_DEVICE_AUDIT_STEP = step
    _WORKSPACE_TOPOLOGY_VERIFIED = False
