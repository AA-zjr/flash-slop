"""Extensible BF16-by-default precision configuration and external adapter API for KDA.

``speed.kda`` never imports ``speed.nvfp4`` or ``transformer_engine``.  By default,
every KDA projection remains canonical PyTorch BF16 ``nn.Linear`` and internal
math follows ``KDAPrecisionConfig``.  Upgrading KDA projections to NVFP4, FP8,
or any future quantization format requires explicitly registering or passing an
external :class:`KDAPrecisionAdapter`.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Any, Callable, Mapping

import torch
from torch import nn

CANONICAL_KDA_PRECISION = "bf16"
SUPPORTED_COMPUTE_DTYPES: tuple[str, ...] = ("bf16", "fp32")
SUPPORTED_GATE_DTYPES: tuple[str, ...] = ("fp32", "bf16")
SUPPORTED_STATE_DTYPES: tuple[str, ...] = ("fp32", "bf16")
SUPPORTED_NORM_DTYPES: tuple[str, ...] = ("fp32",)

_DTYPE_ALIASES: dict[str, tuple[str, torch.dtype]] = {
    "bf16": ("bf16", torch.bfloat16),
    "bfloat16": ("bf16", torch.bfloat16),
    "fp32": ("fp32", torch.float32),
    "float32": ("fp32", torch.float32),
}
_FP8_KDA_SCOPES = frozenset(
    {"kda_qkv_o", "mlp_kda_qkv_o", "mlp_mla_kda_qkv_o", "attn_proj", "all_linear"}
)
_PRECISION_NAME_RE = re.compile(r"^[a-z][a-z0-9_]*$")
_GATE_PROJ_NAMES = ("fgb_proj", "f_b_proj", "g_b_proj")


def _normalize_dtype_label(raw: Any, *, field_name: str, supported: tuple[str, ...]) -> str:
    key = str(raw).strip().lower()
    if key not in _DTYPE_ALIASES:
        raise RuntimeError(
            f"{field_name} must be one of {supported}, got {raw!r}"
        )
    canonical, _ = _DTYPE_ALIASES[key]
    if canonical not in supported:
        raise RuntimeError(
            f"{field_name} must be one of {supported}, got {raw!r}"
        )
    return canonical


def _normalize_precision_name(raw: Any, *, field_name: str, allow_auto: bool = False) -> str:
    value = str(raw).strip().lower()
    if not value or not _PRECISION_NAME_RE.match(value):
        raise RuntimeError(
            f"{field_name} must be a lowercase identifier (e.g. 'bf16', 'nvfp4', 'fp8'), got {raw!r}"
        )
    if value == "auto" and not allow_auto:
        raise RuntimeError(f"{field_name} cannot be 'auto' after resolution")
    return value


@dataclass(frozen=True)
class KDAPrecisionConfig:
    """Immutable precision contract for KDA projections and internal math.

    Standalone defaults are strictly canonical BF16 projections with FP32
    gate/state/norm accumulation.  ``adapter_options`` provides an extensible
    key-value bag for future backend-specific precision controls.
    """

    precision: str = CANONICAL_KDA_PRECISION
    qkv_precision: str = CANONICAL_KDA_PRECISION
    o_precision: str = CANONICAL_KDA_PRECISION
    gate_proj_precision: str = CANONICAL_KDA_PRECISION
    compute_dtype: str = "bf16"
    gate_dtype: str = "fp32"
    state_dtype: str = "fp32"
    norm_dtype: str = "fp32"
    adapter_options: tuple[tuple[str, Any], ...] = ()

    def __post_init__(self) -> None:
        _normalize_precision_name(self.precision, field_name="KDA_PRECISION", allow_auto=True)
        _normalize_precision_name(self.qkv_precision, field_name="KDA_QKV_PRECISION")
        _normalize_precision_name(self.o_precision, field_name="KDA_O_PRECISION")
        _normalize_precision_name(self.gate_proj_precision, field_name="KDA_GATE_PROJ_PRECISION")
        _normalize_dtype_label(
            self.compute_dtype, field_name="KDA_COMPUTE_DTYPE", supported=SUPPORTED_COMPUTE_DTYPES
        )
        _normalize_dtype_label(
            self.gate_dtype, field_name="KDA_GATE_DTYPE", supported=SUPPORTED_GATE_DTYPES
        )
        _normalize_dtype_label(
            self.state_dtype, field_name="KDA_STATE_DTYPE", supported=SUPPORTED_STATE_DTYPES
        )
        _normalize_dtype_label(
            self.norm_dtype, field_name="KDA_NORM_DTYPE", supported=SUPPORTED_NORM_DTYPES
        )
        if self.gate_proj_precision == "nvfp4":
            raise RuntimeError(
                "KDA_GATE_PROJ_PRECISION='nvfp4' is unsupported; gate projections "
                "support 'bf16', 'fp8', or a custom registered adapter"
            )

    @property
    def torch_compute_dtype(self) -> torch.dtype:
        return _DTYPE_ALIASES[self.compute_dtype][1]

    @property
    def torch_gate_dtype(self) -> torch.dtype:
        return _DTYPE_ALIASES[self.gate_dtype][1]

    @property
    def torch_state_dtype(self) -> torch.dtype:
        return _DTYPE_ALIASES[self.state_dtype][1]

    @property
    def torch_norm_dtype(self) -> torch.dtype:
        return _DTYPE_ALIASES[self.norm_dtype][1]

    @property
    def uses_external_projection_adapter(self) -> bool:
        return any(
            p != CANONICAL_KDA_PRECISION
            for p in (self.qkv_precision, self.o_precision, self.gate_proj_precision)
        )

    def projection_precision(self, slot: str) -> str:
        if slot == "qkv":
            return self.qkv_precision
        if slot == "o":
            return self.o_precision
        if slot == "gate_proj":
            return self.gate_proj_precision
        raise ValueError(f"Unknown KDA projection slot: {slot!r}")

    def adapter_options_dict(self) -> dict[str, Any]:
        return dict(self.adapter_options)

    def to_dict(self) -> dict[str, Any]:
        return {
            "precision": self.precision,
            "qkv_precision": self.qkv_precision,
            "o_precision": self.o_precision,
            "gate_proj_precision": self.gate_proj_precision,
            "compute_dtype": self.compute_dtype,
            "gate_dtype": self.gate_dtype,
            "state_dtype": self.state_dtype,
            "norm_dtype": self.norm_dtype,
            "adapter_options": self.adapter_options_dict(),
        }

    @classmethod
    def from_env_and_config(
        cls,
        config: Any = None,
        *,
        env: Mapping[str, str] | None = None,
    ) -> KDAPrecisionConfig:
        environ = os.environ if env is None else env

        def _get(attr: str, env_key: str, default: str) -> str:
            if config is not None and hasattr(config, attr):
                val = getattr(config, attr)
                if val is not None:
                    return str(val).strip()
            return str(environ.get(env_key, default)).strip()

        raw_precision = _normalize_precision_name(
            _get("kda_precision", "KDA_PRECISION", CANONICAL_KDA_PRECISION)
            or CANONICAL_KDA_PRECISION,
            field_name="KDA_PRECISION",
            allow_auto=True,
        )

        fp8_enabled = bool(getattr(config, "fp8_enabled", False)) if config is not None else (
            environ.get("FP8_ENABLED", "0") == "1"
        )
        sm120_fp4_enabled = (
            bool(getattr(config, "sm120_fp4_enabled", False)) and not fp8_enabled
            if config is not None
            else (not fp8_enabled and environ.get("SM120_FP4_ENABLED", "0") == "1")
        )

        if raw_precision == "auto":
            if sm120_fp4_enabled:
                base_qkv = "nvfp4" if environ.get("SM120_FP4_KDA_QKV", "1") == "1" else "bf16"
                base_o = "nvfp4" if environ.get("SM120_FP4_KDA_O", "1") == "1" else "bf16"
            elif fp8_enabled:
                scope = str(
                    getattr(config, "fp8_scope", environ.get("FP8_SCOPE", "mlp_mla_kda_qkv_o"))
                ).strip().lower()
                base_qkv = "fp8" if scope in _FP8_KDA_SCOPES else "bf16"
                base_o = "fp8" if scope in _FP8_KDA_SCOPES else "bf16"
            else:
                base_qkv = CANONICAL_KDA_PRECISION
                base_o = CANONICAL_KDA_PRECISION
        else:
            base_qkv = raw_precision
            base_o = raw_precision

        qkv_override = _get("kda_qkv_precision", "KDA_QKV_PRECISION", "")
        o_override = _get("kda_o_precision", "KDA_O_PRECISION", "")
        gate_override = _get("kda_gate_proj_precision", "KDA_GATE_PROJ_PRECISION", CANONICAL_KDA_PRECISION)

        qkv_precision = _normalize_precision_name(
            qkv_override or base_qkv, field_name="KDA_QKV_PRECISION"
        )
        o_precision = _normalize_precision_name(
            o_override or base_o, field_name="KDA_O_PRECISION"
        )
        gate_proj_precision = _normalize_precision_name(
            gate_override or CANONICAL_KDA_PRECISION, field_name="KDA_GATE_PROJ_PRECISION"
        )

        if fp8_enabled and ("nvfp4" in (qkv_precision, o_precision, gate_proj_precision)):
            raise RuntimeError(
                "KDA NVFP4 projection precision conflicts with FP8_ENABLED=1"
            )

        compute_dtype = _normalize_dtype_label(
            _get("kda_compute_dtype", "KDA_COMPUTE_DTYPE", "bf16") or "bf16",
            field_name="KDA_COMPUTE_DTYPE",
            supported=SUPPORTED_COMPUTE_DTYPES,
        )
        gate_dtype = _normalize_dtype_label(
            _get("kda_gate_dtype", "KDA_GATE_DTYPE", "fp32") or "fp32",
            field_name="KDA_GATE_DTYPE",
            supported=SUPPORTED_GATE_DTYPES,
        )
        state_dtype = _normalize_dtype_label(
            _get("kda_state_dtype", "KDA_STATE_DTYPE", "fp32") or "fp32",
            field_name="KDA_STATE_DTYPE",
            supported=SUPPORTED_STATE_DTYPES,
        )
        norm_dtype = _normalize_dtype_label(
            _get("kda_norm_dtype", "KDA_NORM_DTYPE", "fp32") or "fp32",
            field_name="KDA_NORM_DTYPE",
            supported=SUPPORTED_NORM_DTYPES,
        )

        raw_opts = getattr(config, "kda_precision_adapter_options", None) if config is not None else None
        adapter_options = (
            tuple(sorted((str(k), v) for k, v in raw_opts.items()))
            if isinstance(raw_opts, Mapping)
            else ()
        )

        return cls(
            precision=raw_precision,
            qkv_precision=qkv_precision,
            o_precision=o_precision,
            gate_proj_precision=gate_proj_precision,
            compute_dtype=compute_dtype,
            gate_dtype=gate_dtype,
            state_dtype=state_dtype,
            norm_dtype=norm_dtype,
            adapter_options=adapter_options,
        )


@dataclass(frozen=True)
class KDAPrecisionAdapter:
    """Pluggable external precision adapter for KDA linear projections.

    External packages (e.g. ``speed.nvfp4``, TE FP8, or future quantization
    backends) supply install/verify callables without coupling ``speed.kda``
    to their implementation.
    """

    name: str
    install_qkv: Callable[[nn.Module, Any], int] | None = None
    install_o: Callable[[nn.Module, Any], int] | None = None
    install_gate_proj: Callable[[nn.Module, Any], int] | None = None
    verify_qkv: Callable[[nn.Module, Any], int] | None = None
    verify_o: Callable[[nn.Module, Any], int] | None = None
    verify_gate_proj: Callable[[nn.Module, Any], int] | None = None
    deferred_to_model_pass: bool = False

    def __post_init__(self) -> None:
        _normalize_precision_name(self.name, field_name="KDAPrecisionAdapter.name")


_PRECISION_ADAPTER_REGISTRY: dict[str, KDAPrecisionAdapter] = {}


def register_kda_precision_adapter(
    adapter: KDAPrecisionAdapter, *, overwrite: bool = False
) -> None:
    if not isinstance(adapter, KDAPrecisionAdapter):
        raise TypeError(f"Expected KDAPrecisionAdapter, got {type(adapter)!r}")
    if adapter.name == CANONICAL_KDA_PRECISION:
        raise ValueError("'bf16' is the built-in canonical KDA precision and cannot be overridden")
    if not overwrite and adapter.name in _PRECISION_ADAPTER_REGISTRY:
        raise RuntimeError(f"KDA precision adapter {adapter.name!r} is already registered")
    _PRECISION_ADAPTER_REGISTRY[adapter.name] = adapter


def unregister_kda_precision_adapter(name: str) -> None:
    _PRECISION_ADAPTER_REGISTRY.pop(str(name).strip().lower(), None)


def get_kda_precision_adapter(name: str) -> KDAPrecisionAdapter | None:
    return _PRECISION_ADAPTER_REGISTRY.get(str(name).strip().lower())


def list_kda_precision_adapters() -> tuple[str, ...]:
    return tuple(sorted(_PRECISION_ADAPTER_REGISTRY))


def attach_kda_precision_to_config(
    config: Any, pcfg: KDAPrecisionConfig
) -> KDAPrecisionConfig:
    """Publish resolved KDA precision fields on ``config`` for decoupled peer packages."""
    config.kda_precision_config = pcfg
    config.kda_qkv_precision_resolved = pcfg.qkv_precision
    config.kda_o_precision_resolved = pcfg.o_precision
    config.kda_gate_proj_precision_resolved = pcfg.gate_proj_precision
    return pcfg


def _iter_trunk_kda_modules(model: nn.Module) -> list[tuple[int, nn.Module]]:
    transformer = getattr(model, "transformer", None)
    blocks = getattr(transformer, "h", None) if transformer is not None else None
    if blocks is None:
        found = []
        for idx, module in enumerate(model.modules()):
            if getattr(module, "attention_kind", "") == "kda":
                found.append((int(getattr(module, "layer_idx", idx)), module))
        return found
    found = []
    for idx, block in enumerate(blocks):
        attn = getattr(block, "attn", None)
        if attn is not None and getattr(attn, "attention_kind", "") == "kda":
            found.append((int(getattr(block, "layer_idx", idx)), attn))
    return found


def _lookup_adapter(
    name: str, adapters: Mapping[str, KDAPrecisionAdapter] | None
) -> KDAPrecisionAdapter | None:
    if adapters is not None and name in adapters:
        return adapters[name]
    return _PRECISION_ADAPTER_REGISTRY.get(name)


def _is_canonical_linear(module: Any) -> bool:
    return type(module) is nn.Linear


def _mark_all_kda(
    kda_modules: list[tuple[int, nn.Module]],
    slot: str,
    precision: str,
    *,
    adapter_name: str,
) -> None:
    for _, attn in kda_modules:
        if hasattr(attn, "mark_projection_precision"):
            attn.mark_projection_precision(slot, precision, adapter_name=adapter_name)


def apply_kda_precision_adapter(
    model: nn.Module,
    precision_config: KDAPrecisionConfig,
    *,
    config: Any = None,
    adapters: Mapping[str, KDAPrecisionAdapter] | None = None,
) -> dict[str, Any]:
    """Apply external precision adapters to KDA projections (fail-closed).

    Projections configured as ``'bf16'`` remain untouched canonical ``nn.Linear``.
    Any non-``'bf16'`` projection MUST have a matching ``KDAPrecisionAdapter``
    provided via ``adapters`` or the global registry; otherwise ``RuntimeError``
    is raised immediately.
    """
    kda_modules = _iter_trunk_kda_modules(model)
    installed_counts: dict[str, int] = {"qkv": 0, "o": 0, "gate_proj": 0}
    deferred_slots: list[str] = []

    slot_specs = (
        ("qkv", precision_config.qkv_precision, "install_qkv"),
        ("o", precision_config.o_precision, "install_o"),
        ("gate_proj", precision_config.gate_proj_precision, "install_gate_proj"),
    )

    for slot, target, installer_attr in slot_specs:
        if target == CANONICAL_KDA_PRECISION:
            for layer_idx, attn in kda_modules:
                targets = (
                    [getattr(attn, n) for n in _GATE_PROJ_NAMES]
                    if slot == "gate_proj"
                    else [getattr(attn, f"{slot}_proj")]
                )
                for proj in targets:
                    if not _is_canonical_linear(proj):
                        raise RuntimeError(
                            f"KDA {slot} precision is 'bf16' at layer {layer_idx}, "
                            f"but projection was unexpectedly replaced by {type(proj).__name__}"
                        )
            _mark_all_kda(kda_modules, slot, CANONICAL_KDA_PRECISION, adapter_name="native_bf16")
            continue

        adapter = _lookup_adapter(target, adapters)
        if adapter is None:
            raise RuntimeError(
                f"KDA {slot} precision={target!r} requires an external KDAPrecisionAdapter "
                "to be registered or passed explicitly; speed.kda defaults to BF16 only"
            )
        if adapter.deferred_to_model_pass:
            deferred_slots.append(slot)
            _mark_all_kda(kda_modules, slot, target, adapter_name=f"{adapter.name}:pending")
            continue
        installer = getattr(adapter, installer_attr, None)
        if not callable(installer):
            raise RuntimeError(
                f"KDA precision adapter {adapter.name!r} does not provide {installer_attr!r} "
                f"required for slot {slot!r}"
            )
        count = int(installer(model, config))
        if kda_modules and count <= 0:
            raise RuntimeError(
                f"KDA precision adapter {adapter.name!r}.{installer_attr} installed 0 modules "
                f"across {len(kda_modules)} trunk KDA layers"
            )
        installed_counts[slot] = count
        _mark_all_kda(kda_modules, slot, target, adapter_name=adapter.name)

    return {
        "kda_layers": len(kda_modules),
        "installed": installed_counts,
        "deferred": tuple(deferred_slots),
        "precision": precision_config.to_dict(),
    }


def verify_kda_precision(
    model: nn.Module,
    precision_config: KDAPrecisionConfig,
    *,
    config: Any = None,
    adapters: Mapping[str, KDAPrecisionAdapter] | None = None,
) -> dict[str, Any]:
    """Verify post-install / post-FP8 runtime precision matches ``precision_config``."""
    kda_modules = _iter_trunk_kda_modules(model)
    slot_specs = (
        ("qkv", precision_config.qkv_precision, "verify_qkv"),
        ("o", precision_config.o_precision, "verify_o"),
        ("gate_proj", precision_config.gate_proj_precision, "verify_gate_proj"),
    )

    for slot, target, verifier_attr in slot_specs:
        if target == CANONICAL_KDA_PRECISION:
            for layer_idx, attn in kda_modules:
                targets = (
                    [getattr(attn, n) for n in _GATE_PROJ_NAMES]
                    if slot == "gate_proj"
                    else [getattr(attn, f"{slot}_proj")]
                )
                for proj in targets:
                    if not _is_canonical_linear(proj):
                        raise RuntimeError(
                            f"KDA {slot} precision='bf16' violated at layer {layer_idx}: "
                            f"found {type(proj).__name__} instead of nn.Linear"
                        )
            continue

        adapter = _lookup_adapter(target, adapters)
        if adapter is None:
            raise RuntimeError(
                f"KDA {slot} precision={target!r} has no external KDAPrecisionAdapter to verify"
            )
        verifier = getattr(adapter, verifier_attr, None)
        if callable(verifier):
            verifier(model, config)
        elif adapter.deferred_to_model_pass:
            for layer_idx, attn in kda_modules:
                targets = (
                    [getattr(attn, n) for n in _GATE_PROJ_NAMES]
                    if slot == "gate_proj"
                    else [getattr(attn, f"{slot}_proj")]
                )
                for proj in targets:
                    if _is_canonical_linear(proj):
                        raise RuntimeError(
                            f"KDA {slot} precision={target!r} (adapter={adapter.name!r}) "
                            f"was not applied at layer {layer_idx}: still plain nn.Linear"
                        )

    return summarize_kda_precision(model)


def summarize_kda_precision(model: nn.Module) -> dict[str, Any]:
    """Return observed runtime projection classes and active precision across KDA layers."""
    kda_modules = _iter_trunk_kda_modules(model)
    qkv_classes: dict[str, int] = {}
    o_classes: dict[str, int] = {}
    gate_classes: dict[str, int] = {}
    active_modes: dict[str, set[str]] = {
        "qkv": set(),
        "o": set(),
        "gate_proj": set(),
        "compute": set(),
        "gate": set(),
        "state": set(),
        "norm": set(),
    }
    for _, attn in kda_modules:
        qn = type(attn.qkv_proj).__name__
        on = type(attn.o_proj).__name__
        qkv_classes[qn] = qkv_classes.get(qn, 0) + 1
        o_classes[on] = o_classes.get(on, 0) + 1
        for gname in _GATE_PROJ_NAMES:
            gn = type(getattr(attn, gname)).__name__
            gate_classes[gn] = gate_classes.get(gn, 0) + 1
        active = getattr(attn, "active_precision", None)
        if isinstance(active, Mapping):
            for key in active_modes:
                if key in active:
                    active_modes[key].add(str(active[key]))
    return {
        "kda_layers": len(kda_modules),
        "qkv_classes": qkv_classes,
        "o_classes": o_classes,
        "gate_proj_classes": gate_classes,
        "active": {k: sorted(v) for k, v in active_modes.items()},
    }
