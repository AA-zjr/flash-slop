"""Dynamic SM120 FP8/FP16acc Precision Recovery & Gradient Underflow Compensation.

Protects RTX 5090 (``sm_120a``) FP8-FP16acc training (``p8_k256`` + ``TE_FP8_FORMAT=e4m3``
+ ``TE_FP8_MARGIN=5``) against silent gradient underflow and FP16 accumulation swamping
without sacrificing 2x FP8-F16 Tensor Core throughput during healthy steady-state training.

Precision Ladder (zero CUDA recompilation; hot-switched at optimizer-step boundaries):
  - ``L0 (fast_p8)``:     User base modes (default ``TN/NN/NT = p8_k256``, ``margin = 5``).
  - ``L1 (wgrad_f32)``:   ``TN = base``, ``NN = min(p4_k128, base)``, ``NT = f32_ctrl``, ``margin = 5``.
  - ``L2 (bwd_f32)``:     ``TN = base``, ``NN = f32_ctrl``, ``NT = f32_ctrl``, ``margin = 5``.
  - ``L3 (full_f32_m0)``: ``TN = f32_ctrl``, ``NN = f32_ctrl``, ``NT = f32_ctrl``, ``margin = 0``
                          (unlocks full 32x E4M3 dynamic range for severe recovery & WSD annealing).

Safety Invariant for ``margin 5 <-> 0`` Transitions:
  - Promoting to ``L3``: MUST install ``MODE_F32_CTRL`` for all layouts BEFORE lowering ``margin`` to 0.
  - Demoting from ``L3``: MUST raise ``margin`` back to ``base_margin`` WHILE keeping ``MODE_F32_CTRL``
    AND setting ``margin_settling=True`` for ``margin_settle_steps`` (>= 1, default 2) full optimizer
    steps so TE ``DelayedScaling`` recomputes all forward/backward scales under ``margin=5`` before
    any FP16-acc kernel is re-enabled.
"""

from __future__ import annotations

import contextlib
import math
import os
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, Callable

import torch

from .modules import is_te_fp8_module
from .runtime import (
    get_fp8_recipe_margin,
    is_fp8_runtime_enabled,
    set_fp8_recipe_margin,
    set_te_first_microbatch,
)
from .sm120_gemm import (
    MODE_F32_CTRL,
    MODE_NAMES,
    MODE_P4_K128,
    parse_sm120_fp8_gemm_env,
    required_fp8_margin_for_mode,
    reset_sm120_fp8_runtime_precision,
    set_sm120_fp8_runtime_precision,
)


class PrecisionLevel(IntEnum):
    L0_FAST_P8 = 0
    L1_WGRAD_F32 = 1
    L2_BWD_F32 = 2
    L3_FULL_F32_M0 = 3


LEVEL_NAMES: dict[int, str] = {
    int(PrecisionLevel.L0_FAST_P8): "L0_fast_p8",
    int(PrecisionLevel.L1_WGRAD_F32): "L1_wgrad_f32",
    int(PrecisionLevel.L2_BWD_F32): "L2_bwd_f32",
    int(PrecisionLevel.L3_FULL_F32_M0): "L3_full_f32_m0",
}


# Global fail-closed telemetry counters (per fail-closed-contract Rule 3).
_FP8_PRECISION_RECOVERY_STATS: dict[str, Any] = {
    "enabled": False,
    "active_level": 0,
    "active_margin": -1,
    "margin_settling": False,
    "anneal_locked": False,
    "isolated_layer_count": 0,
    "steps_observed": 0,
    "steps_by_level": {0: 0, 1: 0, 2: 0, 3: 0},
    "promotions": 0,
    "demotions": 0,
    "margin_settle_cycles": 0,
    "nonfinite_rescues": 0,
    "underflow_scans": 0,
    "shadow_probes": 0,
    "last_transition_reason": None,
}


def reset_fp8_precision_recovery_stats() -> None:
    _FP8_PRECISION_RECOVERY_STATS["enabled"] = False
    _FP8_PRECISION_RECOVERY_STATS["active_level"] = 0
    _FP8_PRECISION_RECOVERY_STATS["active_margin"] = -1
    _FP8_PRECISION_RECOVERY_STATS["margin_settling"] = False
    _FP8_PRECISION_RECOVERY_STATS["anneal_locked"] = False
    _FP8_PRECISION_RECOVERY_STATS["isolated_layer_count"] = 0
    _FP8_PRECISION_RECOVERY_STATS["steps_observed"] = 0
    _FP8_PRECISION_RECOVERY_STATS["steps_by_level"] = {0: 0, 1: 0, 2: 0, 3: 0}
    _FP8_PRECISION_RECOVERY_STATS["promotions"] = 0
    _FP8_PRECISION_RECOVERY_STATS["demotions"] = 0
    _FP8_PRECISION_RECOVERY_STATS["margin_settle_cycles"] = 0
    _FP8_PRECISION_RECOVERY_STATS["nonfinite_rescues"] = 0
    _FP8_PRECISION_RECOVERY_STATS["underflow_scans"] = 0
    _FP8_PRECISION_RECOVERY_STATS["shadow_probes"] = 0
    _FP8_PRECISION_RECOVERY_STATS["last_transition_reason"] = None


def get_fp8_precision_recovery_stats(reset: bool = False) -> dict[str, Any]:
    """Return runtime telemetry snapshot for Dynamic FP8/FP16acc Precision Recovery."""
    out = {
        "enabled": bool(_FP8_PRECISION_RECOVERY_STATS["enabled"]),
        "active_level": int(_FP8_PRECISION_RECOVERY_STATS["active_level"]),
        "active_level_name": LEVEL_NAMES.get(int(_FP8_PRECISION_RECOVERY_STATS["active_level"]), "unknown"),
        "active_margin": int(_FP8_PRECISION_RECOVERY_STATS["active_margin"]),
        "margin_settling": bool(_FP8_PRECISION_RECOVERY_STATS["margin_settling"]),
        "anneal_locked": bool(_FP8_PRECISION_RECOVERY_STATS["anneal_locked"]),
        "isolated_layer_count": int(_FP8_PRECISION_RECOVERY_STATS["isolated_layer_count"]),
        "steps_observed": int(_FP8_PRECISION_RECOVERY_STATS["steps_observed"]),
        "steps_by_level": dict(_FP8_PRECISION_RECOVERY_STATS["steps_by_level"]),
        "promotions": int(_FP8_PRECISION_RECOVERY_STATS["promotions"]),
        "demotions": int(_FP8_PRECISION_RECOVERY_STATS["demotions"]),
        "margin_settle_cycles": int(_FP8_PRECISION_RECOVERY_STATS["margin_settle_cycles"]),
        "nonfinite_rescues": int(_FP8_PRECISION_RECOVERY_STATS["nonfinite_rescues"]),
        "underflow_scans": int(_FP8_PRECISION_RECOVERY_STATS["underflow_scans"]),
        "shadow_probes": int(_FP8_PRECISION_RECOVERY_STATS["shadow_probes"]),
        "last_transition_reason": _FP8_PRECISION_RECOVERY_STATS["last_transition_reason"],
    }
    if reset:
        reset_fp8_precision_recovery_stats()
    return out


def _parse_01_env(name: str, default: str) -> bool:
    raw = os.environ.get(name, default).strip()
    if raw not in ("0", "1"):
        raise ValueError(f"Invalid {name}={raw!r}; expected '0' or '1'")
    return raw == "1"


def _parse_int_env(name: str, default: str, *, min_val: int) -> int:
    raw = os.environ.get(name, default).strip()
    try:
        val = int(raw)
    except ValueError as exc:
        raise ValueError(f"Invalid {name}={raw!r}; expected int >= {min_val}") from exc
    if val < min_val:
        raise ValueError(f"Invalid {name}={val}; expected >= {min_val}")
    return val


def _parse_float_env(
    name: str,
    default: str,
    *,
    min_val: float,
    max_val: float | None = None,
) -> float:
    raw = os.environ.get(name, default).strip()
    try:
        val = float(raw)
    except ValueError as exc:
        raise ValueError(f"Invalid {name}={raw!r}; expected finite float") from exc
    if not math.isfinite(val) or val < min_val or (max_val is not None and val > max_val):
        bound = f"[{min_val}, {max_val}]" if max_val is not None else f">= {min_val}"
        raise ValueError(f"Invalid {name}={val}; expected finite float in {bound}")
    return val


@dataclass(frozen=True)
class Fp8PrecisionRecoveryConfig:
    mode: str  # "auto" | "0" | "1"
    enabled: bool
    require: bool
    cooldown_steps: int
    margin_settle_steps: int
    anneal_frac: float
    grad_spike_ratio: float
    underflow_thresh: float
    check_interval: int
    skip_nonfinite: bool
    probe_interval: int
    base_fprop_mode: int
    base_dgrad_mode: int
    base_wgrad_mode: int
    base_margin: int
    anneal_min_steps: int = 20
    max_nonfinite_skips: int = 3
    loss_spike_delta: float = 1.0
    severe_loss_spike_delta: float = 2.0
    ema_warmup_steps: int = 5
    underflow_eps: float = 1e-7
    amax_spike_ratio_thresh: float = 64.0
    layer_flag_streak: int = 2


def parse_fp8_precision_recovery_env(
    *,
    base_margin: int | None = None,
) -> Fp8PrecisionRecoveryConfig:
    """Parse canonical Dynamic FP8 Precision Recovery env controls (fail-closed)."""
    raw_mode = os.environ.get("SM120_FP8_PRECISION_RECOVERY", "auto").strip().lower()
    if raw_mode not in ("auto", "0", "1"):
        raise ValueError(
            f"Invalid SM120_FP8_PRECISION_RECOVERY={raw_mode!r}; expected 'auto', '0', or '1'"
        )
    require = _parse_01_env("SM120_FP8_RECOVERY_REQUIRE", "0")
    if require and raw_mode == "0":
        raise RuntimeError(
            "SM120_FP8_RECOVERY_REQUIRE=1 conflicts with SM120_FP8_PRECISION_RECOVERY=0"
        )

    cooldown_steps = _parse_int_env("SM120_FP8_RECOVERY_COOLDOWN_STEPS", "50", min_val=1)
    margin_settle_steps = _parse_int_env("SM120_FP8_RECOVERY_MARGIN_SETTLE_STEPS", "2", min_val=1)
    anneal_frac = _parse_float_env("SM120_FP8_RECOVERY_ANNEAL_FRAC", "0.15", min_val=0.0, max_val=1.0)
    grad_spike_ratio = _parse_float_env("SM120_FP8_RECOVERY_GRAD_SPIKE_RATIO", "3.0", min_val=1.1)
    underflow_thresh = _parse_float_env("SM120_FP8_RECOVERY_UNDERFLOW_THRESH", "0.35", min_val=0.01, max_val=1.0)
    check_interval = _parse_int_env("SM120_FP8_RECOVERY_CHECK_INTERVAL", "8", min_val=0)
    skip_nonfinite = _parse_01_env("SM120_FP8_RECOVERY_SKIP_NONFINITE", "1")
    probe_interval = _parse_int_env("SM120_FP8_RECOVERY_PROBE_INTERVAL", "0", min_val=0)

    gemm_cfg = parse_sm120_fp8_gemm_env()
    fprop_mode = gemm_cfg.mode_for_layout("TN")
    dgrad_mode = gemm_cfg.mode_for_layout("NN")
    wgrad_mode = gemm_cfg.mode_for_layout("NT")
    active_modes = [gemm_cfg.mode_for_layout(lay) for lay in gemm_cfg.allowed_layouts]
    has_fp16_acc = bool(gemm_cfg.enabled and any(m != MODE_F32_CTRL for m in active_modes))

    if raw_mode == "auto":
        enabled = has_fp16_acc
    else:
        enabled = (raw_mode == "1")

    if require and not gemm_cfg.enabled:
        raise RuntimeError(
            "SM120_FP8_RECOVERY_REQUIRE=1 requires SM120_FP8_GEMM != '0' "
            f"(got SM120_FP8_GEMM={gemm_cfg.scope!r})"
        )

    req_margin = max((required_fp8_margin_for_mode(m) for m in active_modes), default=0)
    if base_margin is None:
        obs = get_fp8_recipe_margin()
        if obs is not None:
            resolved_margin = max(int(obs), int(req_margin))
        else:
            raw_m = os.environ.get("TE_FP8_MARGIN", "").strip()
            env_m = int(raw_m) if raw_m else 0
            resolved_margin = max(env_m, int(req_margin))
    else:
        resolved_margin = max(int(base_margin), int(req_margin))

    return Fp8PrecisionRecoveryConfig(
        mode=raw_mode,
        enabled=enabled,
        require=require,
        cooldown_steps=cooldown_steps,
        margin_settle_steps=margin_settle_steps,
        anneal_frac=anneal_frac,
        grad_spike_ratio=grad_spike_ratio,
        underflow_thresh=underflow_thresh,
        check_interval=check_interval,
        skip_nonfinite=skip_nonfinite,
        probe_interval=probe_interval,
        base_fprop_mode=fprop_mode,
        base_dgrad_mode=dgrad_mode,
        base_wgrad_mode=wgrad_mode,
        base_margin=resolved_margin,
    )


@dataclass
class _TrackedFP8Module:
    name: str
    module: Any
    weight_params: tuple[torch.nn.Parameter, ...]


@dataclass
class ShadowProbeResult:
    global_cos_sim: float
    global_rel_l2: float
    worst_module: str | None
    worst_cos_sim: float
    layer_cos_sims: dict[str, float] = field(default_factory=dict)
    triggered_action: str | None = None


def _extract_module_bwd_quantizers(mod: Any) -> list[Any]:
    """Return backward grad-output quantizer objects for a TE FP8 or compatible module."""
    out: list[Any] = []
    seen: set[int] = set()

    def _add(q: Any) -> None:
        if q is not None and id(q) not in seen:
            seen.add(id(q))
            out.append(q)

    # 1. Explicit test/custom hook
    custom_bwd = getattr(mod, "_fp8_bwd_quantizers", None)
    if custom_bwd is not None:
        for q in custom_bwd:
            _add(q)
        return out

    # 2. TE 2.x module quantizers dict
    qdict = getattr(mod, "quantizers", None)
    if isinstance(qdict, dict):
        bwd_qs = qdict.get("scaling_bwd")
        if isinstance(bwd_qs, (list, tuple)):
            for q in bwd_qs:
                _add(q)
        elif bwd_qs is not None:
            _add(bwd_qs)
        if out:
            return out

    # 3. TE 2.10 _get_quantizers fallback (only if initialized)
    if getattr(mod, "fp8_initialized", False) and hasattr(mod, "_get_quantizers"):
        try:
            if getattr(mod, "is_fused_mlp", False) or hasattr(mod, "fc1_weight"):
                qs = mod._get_quantizers(False, True)
                if len(qs) >= 12:
                    _add(qs[5])
                    _add(qs[11])
            else:
                qs = mod._get_quantizers(False, False, True)
                if len(qs) >= 6:
                    _add(qs[5])
        except Exception:
            pass
    return out


def _extract_module_bwd_amax_history(mod: Any) -> torch.Tensor | None:
    """Return TE DelayedScaling backward amax_history tensor if available."""
    fp8_meta = getattr(mod, "fp8_meta", None)
    if isinstance(fp8_meta, dict):
        bwd_meta = fp8_meta.get("scaling_bwd")
        ah = getattr(bwd_meta, "amax_history", None)
        if isinstance(ah, torch.Tensor) and ah.numel() > 0:
            return ah
    custom_ah = getattr(mod, "_fp8_bwd_amax_history", None)
    if isinstance(custom_ah, torch.Tensor) and custom_ah.numel() > 0:
        return custom_ah
    return None


def _discover_fp8_modules(model: Any) -> list[_TrackedFP8Module]:
    """Discover FP8-quantized linear/MLP modules on ``model`` without duplicates."""
    if model is None or not hasattr(model, "named_modules"):
        return []
    raw = model._orig_mod if hasattr(model, "_orig_mod") else model
    tracked: list[_TrackedFP8Module] = []
    for name, mod in raw.named_modules():
        is_fp8 = is_te_fp8_module(mod) or bool(getattr(mod, "_is_fp8_precision_tracked", False))
        if not is_fp8:
            continue
        weights: list[torch.nn.Parameter] = []
        for attr in ("weight", "fc1_weight", "fc2_weight"):
            p = getattr(mod, attr, None)
            if isinstance(p, torch.nn.Parameter) and p.requires_grad and p.ndim >= 2:
                weights.append(p)
        if not weights:
            continue
        tracked.append(_TrackedFP8Module(name=name, module=mod, weight_params=tuple(weights)))
    return tracked


class DynamicFP8PrecisionController:
    """State-machine controller for dynamic SM120 FP8/FP16acc precision recovery."""

    def __init__(
        self,
        model: Any | None = None,
        cfg: Fp8PrecisionRecoveryConfig | None = None,
        *,
        set_margin_fn: Callable[[int], int] | None = None,
        get_margin_fn: Callable[[], int | None] | None = None,
        invalidate_weight_cache_fn: Callable[[bool], None] | None = None,
    ) -> None:
        self.cfg = parse_fp8_precision_recovery_env() if cfg is None else cfg
        self._set_margin_fn = set_fp8_recipe_margin if set_margin_fn is None else set_margin_fn
        self._get_margin_fn = get_fp8_recipe_margin if get_margin_fn is None else get_margin_fn
        self._invalidate_cache_fn = (
            (lambda first: set_te_first_microbatch(first))
            if invalidate_weight_cache_fn is None
            else invalidate_weight_cache_fn
        )

        self.model = model
        self._tracked: list[_TrackedFP8Module] = _discover_fp8_modules(model)
        self._tracked_by_name: dict[str, _TrackedFP8Module] = {t.name: t for t in self._tracked}
        self._max_isolated_layers: int = min(8, max(1, len(self._tracked) // 4)) if self._tracked else 4

        self.level: PrecisionLevel = PrecisionLevel.L0_FAST_P8
        self.settling_remaining: int = 0
        self.healthy_streak: int = 0
        self.consecutive_nonfinite: int = 0
        self.anneal_locked: bool = False

        self.ema_grad_norm: float | None = None
        self.ema_loss: float | None = None
        self.ema_steps: int = 0

        self._layer_flag_streaks: dict[str, int] = {}
        self._layer_healthy_checks: dict[str, int] = {}
        self._isolated_modules: set[str] = set()

        self.transitions: list[dict[str, Any]] = []
        self.last_underflow_summary: dict[str, Any] = {}
        self._last_margin: int = int(self.cfg.base_margin)

        reset_fp8_precision_recovery_stats()
        if self.cfg.enabled:
            if self.cfg.require and is_fp8_runtime_enabled():
                cur_m = self._get_margin_fn()
                if cur_m is None:
                    raise RuntimeError(
                        "SM120_FP8_RECOVERY_REQUIRE=1 requires TE DelayedScaling FP8 recipe"
                    )
            self._apply_runtime_state(margin_target=self.cfg.base_margin, reason="init")
        else:
            reset_sm120_fp8_runtime_precision()
        self._sync_global_stats()

    @property
    def enabled(self) -> bool:
        return bool(self.cfg.enabled)

    @property
    def is_margin_settling(self) -> bool:
        return self.settling_remaining > 0

    @property
    def isolated_module_names(self) -> tuple[str, ...]:
        return tuple(sorted(self._isolated_modules))

    def _layout_modes_for_level(self, level: PrecisionLevel) -> tuple[int, int, int]:
        """Return ``(fprop_TN, dgrad_NN, wgrad_NT)`` modes for ``level`` (never downgrading base)."""
        bf = self.cfg.base_fprop_mode
        bd = self.cfg.base_dgrad_mode
        bw = self.cfg.base_wgrad_mode
        if level == PrecisionLevel.L0_FAST_P8:
            return (bf, bd, bw)
        if level == PrecisionLevel.L1_WGRAD_F32:
            return (bf, min(MODE_P4_K128, bd), MODE_F32_CTRL)
        if level == PrecisionLevel.L2_BWD_F32:
            return (bf, MODE_F32_CTRL, MODE_F32_CTRL)
        return (MODE_F32_CTRL, MODE_F32_CTRL, MODE_F32_CTRL)

    def _collect_isolated_quantizer_ids(self) -> frozenset[int]:
        if not self._isolated_modules:
            return frozenset()
        qids: list[int] = []
        for name in sorted(self._isolated_modules):
            tm = self._tracked_by_name.get(name)
            if tm is None:
                continue
            for q in _extract_module_bwd_quantizers(tm.module):
                qids.append(id(q))
        return frozenset(qids)

    def _apply_runtime_state(
        self,
        *,
        margin_target: int,
        reason: str,
        step: int | None = None,
    ) -> None:
        """Apply level modes and recipe margin in STRICT safe transition order.

        Invariant:
          - If lowering margin (e.g. 5 -> 0) OR entering settling: set ``MODE_F32_CTRL`` FIRST,
            THEN mutate recipe margin.
          - If leaving settling (margin already settled at target): clear ``margin_settling``
            and enable target level modes.
        """
        settling = self.settling_remaining > 0
        if settling:
            fprop_m = dgrad_m = wgrad_m = MODE_F32_CTRL
        else:
            fprop_m, dgrad_m, wgrad_m = self._layout_modes_for_level(self.level)

        iso_qids = self._collect_isolated_quantizer_ids()

        # Step 1: When lowering margin OR settling, lock GEMM to F32_CTRL BEFORE touching margin.
        if settling or margin_target < self._last_margin or self.level == PrecisionLevel.L3_FULL_F32_M0:
            set_sm120_fp8_runtime_precision(
                active=True,
                level=int(self.level),
                fprop_mode=fprop_m,
                dgrad_mode=dgrad_m,
                wgrad_mode=wgrad_m,
                margin_settling=settling,
                isolated_quantizer_ids=iso_qids,
            )
            prev_m = self._set_margin_fn(int(margin_target))
            if prev_m >= 0 and prev_m != int(margin_target):
                self._invalidate_cache_fn(True)
            self._last_margin = int(margin_target)
        else:
            # Ensuring margin is >= required before enabling any FP16-acc mode.
            req_m = max(
                required_fp8_margin_for_mode(fprop_m),
                required_fp8_margin_for_mode(dgrad_m),
                required_fp8_margin_for_mode(wgrad_m),
            )
            safe_margin = max(int(margin_target), int(req_m))
            prev_m = self._set_margin_fn(safe_margin)
            if prev_m >= 0 and prev_m != safe_margin:
                self._invalidate_cache_fn(True)
            self._last_margin = safe_margin
            set_sm120_fp8_runtime_precision(
                active=True,
                level=int(self.level),
                fprop_mode=fprop_m,
                dgrad_mode=dgrad_m,
                wgrad_mode=wgrad_m,
                margin_settling=False,
                isolated_quantizer_ids=iso_qids,
            )

        if reason != "init":
            _FP8_PRECISION_RECOVERY_STATS["last_transition_reason"] = reason
            self.transitions.append({
                "step": int(step) if step is not None else -1,
                "level": int(self.level),
                "level_name": LEVEL_NAMES[int(self.level)],
                "margin": int(self._last_margin),
                "margin_settling": bool(settling),
                "isolated_layers": len(self._isolated_modules),
                "reason": str(reason),
            })
        self._sync_global_stats()

    def _sync_global_stats(self) -> None:
        _FP8_PRECISION_RECOVERY_STATS["enabled"] = bool(self.cfg.enabled)
        _FP8_PRECISION_RECOVERY_STATS["active_level"] = int(self.level)
        _FP8_PRECISION_RECOVERY_STATS["active_margin"] = int(self._last_margin)
        _FP8_PRECISION_RECOVERY_STATS["margin_settling"] = bool(self.settling_remaining > 0)
        _FP8_PRECISION_RECOVERY_STATS["anneal_locked"] = bool(self.anneal_locked)
        _FP8_PRECISION_RECOVERY_STATS["isolated_layer_count"] = len(self._isolated_modules)

    def refresh_tracked_quantizers(self) -> None:
        """Re-bind isolated module quantizer IDs after TE lazy first-forward initialization."""
        if not self.cfg.enabled or not self._isolated_modules:
            return
        iso_qids = self._collect_isolated_quantizer_ids()
        settling = self.settling_remaining > 0
        fprop_m, dgrad_m, wgrad_m = (
            (MODE_F32_CTRL, MODE_F32_CTRL, MODE_F32_CTRL)
            if settling
            else self._layout_modes_for_level(self.level)
        )
        set_sm120_fp8_runtime_precision(
            active=True,
            level=int(self.level),
            fprop_mode=fprop_m,
            dgrad_mode=dgrad_m,
            wgrad_mode=wgrad_m,
            margin_settling=settling,
            isolated_quantizer_ids=iso_qids,
        )

    def should_scan_underflow(self, *, step: int, force: bool = False) -> bool:
        if not self.cfg.enabled or not self._tracked:
            return False
        if force:
            return True
        if self.cfg.check_interval <= 0:
            return False
        return ((int(step) + 1) % self.cfg.check_interval) == 0

    @torch.no_grad()
    def sample_grad_underflow_metrics(
        self,
        *,
        step: int,
        force: bool = False,
    ) -> dict[str, Any] | None:
        """Sample batched FP8 weight-grad near-zero fraction and TE bwd amax volatility.

        Must be called BEFORE ``optimizer.zero_grad()``. Performs ZERO GPU operations and
        ZERO syncs on non-check steps; packs all metrics into ONE single D2H transfer on check steps.
        """
        if not self.should_scan_underflow(step=step, force=force):
            return None

        eps = float(self.cfg.underflow_eps)
        mod_names: list[str] = []
        nz_tensors: list[torch.Tensor] = []
        amax_ratio_tensors: list[torch.Tensor] = []
        dev: torch.device | None = None

        for tm in self._tracked:
            grads = [p.grad.detach() for p in tm.weight_params if p.grad is not None and p.grad.numel() > 0]
            if not grads:
                continue
            if dev is None:
                dev = grads[0].device
            if len(grads) == 1:
                g0 = grads[0]
                nz = (g0.abs() <= eps).to(torch.float32).mean()
            else:
                tot_n = float(sum(g.numel() for g in grads))
                nz = sum((g.abs() <= eps).to(torch.float32).sum() for g in grads) / max(tot_n, 1.0)
            nz_tensors.append(nz.reshape(()))

            ah = _extract_module_bwd_amax_history(tm.module)
            if ah is not None and ah.device == dev and ah.shape[0] >= 2:
                # ah shape: [history_len, num_bwd_tensors]; row 0 is most recent.
                ah_f = ah.detach().float()
                amax_max = ah_f.amax()
                amax_recent = ah_f[0].amax().clamp_min(1e-12)
                ratio = torch.where(amax_max > 1e-12, amax_max / amax_recent, amax_max.new_ones(()))
                amax_ratio_tensors.append(ratio.reshape(()))
            else:
                amax_ratio_tensors.append(torch.ones((), device=dev, dtype=torch.float32))
            mod_names.append(tm.name)

        if not mod_names:
            return None

        # Single packed D2H transfer for all FP8 modules.
        packed = torch.stack(nz_tensors + amax_ratio_tensors).cpu().tolist()
        n = len(mod_names)
        nz_vals = packed[:n]
        ratio_vals = packed[n:]

        per_module: dict[str, dict[str, float]] = {}
        max_nz = 0.0
        max_ratio = 1.0
        for name, nz_v, r_v in zip(mod_names, nz_vals, ratio_vals):
            nz_f = float(nz_v)
            r_f = float(r_v)
            per_module[name] = {"near_zero_frac": nz_f, "amax_spike_ratio": r_f}
            if nz_f > max_nz:
                max_nz = nz_f
            if r_f > max_ratio:
                max_ratio = r_f

        _FP8_PRECISION_RECOVERY_STATS["underflow_scans"] += 1
        report = {
            "step": int(step),
            "modules_scanned": n,
            "max_near_zero_frac": max_nz,
            "max_amax_spike_ratio": max_ratio,
            "per_module": per_module,
        }
        self.last_underflow_summary = {
            "step": int(step),
            "modules_scanned": n,
            "max_near_zero_frac": max_nz,
            "max_amax_spike_ratio": max_ratio,
        }
        return report

    def can_rescue_nonfinite(self) -> bool:
        """Return True iff the controller may skip an optimizer step and rescue via L3 promotion."""
        if not self.cfg.enabled or not self.cfg.skip_nonfinite:
            return False
        if self.consecutive_nonfinite >= self.cfg.max_nonfinite_skips:
            return False
        # Allow rescue if we are not yet at full L3 (f32_ctrl + margin=0), OR on the very first
        # non-finite right after entering L3 (before TE scales have flushed 1 microbatch).
        if self.level < PrecisionLevel.L3_FULL_F32_M0 or self._last_margin > 0 or self.settling_remaining > 0:
            return True
        return self.consecutive_nonfinite == 0

    def handle_nonfinite_step(
        self,
        *,
        step: int,
        train_loss: float,
        grad_norm: float,
    ) -> bool:
        """Handle a non-finite loss/grad_norm BEFORE ``optimizer.step()``.

        Returns True iff the caller should skip ``optimizer.step()``, zero grads, and continue
        at ``L3_full_f32_m0``; returns False to fail closed and raise ``RuntimeError``.
        """
        if not self.can_rescue_nonfinite():
            return False
        self.consecutive_nonfinite += 1
        self.healthy_streak = 0
        self.settling_remaining = 0
        prev_level = self.level
        self.level = PrecisionLevel.L3_FULL_F32_M0
        if self.level > prev_level:
            _FP8_PRECISION_RECOVERY_STATS["promotions"] += 1
        _FP8_PRECISION_RECOVERY_STATS["nonfinite_rescues"] += 1
        reason = (
            f"nonfinite_rescue(loss={train_loss!r},grad_norm={grad_norm!r},"
            f"retry={self.consecutive_nonfinite}/{self.cfg.max_nonfinite_skips})"
        )
        self._apply_runtime_state(margin_target=0, reason=reason, step=step)
        return True

    def _should_lock_anneal(self, *, next_step: int, max_steps: int) -> bool:
        frac = float(self.cfg.anneal_frac)
        if frac <= 0.0 or max_steps <= 0:
            return False
        if frac >= 1.0:
            return True
        if max_steps < int(self.cfg.anneal_min_steps):
            return False
        anneal_start = int(round(float(max_steps) * (1.0 - frac)))
        return int(next_step) >= max(1, anneal_start)

    def sync_for_step(self, *, step: int, max_steps: int) -> dict[str, Any]:
        """Synchronize anneal-lock state before running ``step + 1`` (e.g. after checkpoint resume)."""
        if not self.cfg.enabled:
            return {"enabled": False, "transitioned": False, "level": 0}
        if self._should_lock_anneal(next_step=step, max_steps=max_steps):
            self.anneal_locked = True
            if self.level < PrecisionLevel.L3_FULL_F32_M0 or self.is_margin_settling or self._last_margin > 0:
                reason = f"wsd_anneal_precision_completion(step={step}/{max_steps},frac={self.cfg.anneal_frac:.2f})"
                transitioned = self._promote(PrecisionLevel.L3_FULL_F32_M0, step=step, reason=reason)
                return self._event_payload(step=step, transitioned=transitioned, reason=reason)
            self._sync_global_stats()
        return self._event_payload(step=step, transitioned=False, reason=None)

    def _promote(self, target_level: PrecisionLevel, *, step: int, reason: str) -> bool:
        target = PrecisionLevel(min(int(PrecisionLevel.L3_FULL_F32_M0), int(target_level)))
        was_settling = self.settling_remaining > 0
        self.settling_remaining = 0
        self.healthy_streak = 0
        if target > self.level or was_settling or (
            target == PrecisionLevel.L3_FULL_F32_M0 and self._last_margin > 0
        ):
            if target > self.level:
                _FP8_PRECISION_RECOVERY_STATS["promotions"] += 1
            self.level = target
            margin_t = 0 if self.level == PrecisionLevel.L3_FULL_F32_M0 else self.cfg.base_margin
            self._apply_runtime_state(margin_target=margin_t, reason=reason, step=step)
            return True
        return False

    def _update_layer_isolation(
        self,
        underflow_report: dict[str, Any],
        *,
        step: int,
    ) -> tuple[bool, str | None]:
        """Update per-layer isolation or signal systemic underflow promotion."""
        per_mod = underflow_report.get("per_module") or {}
        thresh = float(self.cfg.underflow_thresh)
        amax_thresh = float(self.cfg.amax_spike_ratio_thresh)
        req_streak = max(1, int(self.cfg.layer_flag_streak))
        flagged_now: list[str] = []

        for name, metrics in per_mod.items():
            nz = float(metrics.get("near_zero_frac", 0.0))
            ar = float(metrics.get("amax_spike_ratio", 1.0))
            is_bad = (nz >= thresh) or (
                self._last_margin > 0 and ar >= amax_thresh and nz >= (0.45 * thresh)
            )
            if is_bad:
                self._layer_flag_streaks[name] = self._layer_flag_streaks.get(name, 0) + 1
                self._layer_healthy_checks[name] = 0
                if self._layer_flag_streaks[name] >= req_streak:
                    flagged_now.append(name)
            else:
                self._layer_flag_streaks[name] = 0
                if name in self._isolated_modules:
                    self._layer_healthy_checks[name] = self._layer_healthy_checks.get(name, 0) + 1

        # Release chronically healed isolated modules after sustained health
        release_checks = max(4, (2 * self.cfg.cooldown_steps) // max(1, self.cfg.check_interval))
        released = [
            name
            for name in list(self._isolated_modules)
            if self._layer_healthy_checks.get(name, 0) >= release_checks
        ]
        changed = False
        for name in released:
            self._isolated_modules.discard(name)
            self._layer_healthy_checks.pop(name, None)
            changed = True

        if not flagged_now:
            if changed:
                self._apply_runtime_state(
                    margin_target=(0 if (self.level == PrecisionLevel.L3_FULL_F32_M0 and not self.is_margin_settling) else self.cfg.base_margin),
                    reason=f"layer_isolation_released(n={len(released)})",
                    step=step,
                )
            return False, None

        candidate_isolated = set(self._isolated_modules) | set(flagged_now)
        if len(candidate_isolated) > self._max_isolated_layers:
            # Systemic underflow across too many layers -> promote global precision level.
            max_nz = float(underflow_report.get("max_near_zero_frac", 0.0))
            return True, (
                f"systemic_underflow(flagged={len(candidate_isolated)}/{len(per_mod)},"
                f"max_near_zero={max_nz:.3f})"
            )

        newly_added = candidate_isolated - self._isolated_modules
        if newly_added or changed:
            self._isolated_modules = candidate_isolated
            self._apply_runtime_state(
                margin_target=(0 if (self.level == PrecisionLevel.L3_FULL_F32_M0 and not self.is_margin_settling) else self.cfg.base_margin),
                reason=f"layer_isolated(added={sorted(newly_added)[:4]},total={len(self._isolated_modules)})",
                step=step,
            )
        return False, None

    def on_step_end(
        self,
        *,
        step: int,
        max_steps: int,
        train_loss: float,
        grad_norm: float,
        underflow_report: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Advance precision recovery state machine after a completed optimizer step."""
        if not self.cfg.enabled:
            return {"enabled": False, "transitioned": False, "level": 0}

        _FP8_PRECISION_RECOVERY_STATS["steps_observed"] += 1
        lvl_counts = _FP8_PRECISION_RECOVERY_STATS["steps_by_level"]
        lvl_counts[int(self.level)] = int(lvl_counts.get(int(self.level), 0)) + 1

        # Refresh quantizer bindings in case TE lazily initialized quantizers on step 1
        if self._isolated_modules and step <= 2:
            self.refresh_tracked_quantizers()

        transitioned = False
        reason: str | None = None

        # 1. Finite check (defensive; train.py normally intercepts via handle_nonfinite_step)
        if not (math.isfinite(train_loss) and math.isfinite(grad_norm)):
            transitioned = self._promote(
                PrecisionLevel.L3_FULL_F32_M0,
                step=step,
                reason=f"nonfinite_metric(loss={train_loss!r},grad_norm={grad_norm!r})",
            )
            return self._event_payload(step=step, transitioned=transitioned, reason="nonfinite_metric")

        self.consecutive_nonfinite = 0

        # 2. WSD / annealing phase precision completion lock
        if self._should_lock_anneal(next_step=step, max_steps=max_steps):
            self.anneal_locked = True
            if self.level < PrecisionLevel.L3_FULL_F32_M0 or self.is_margin_settling or self._last_margin > 0:
                reason = f"wsd_anneal_precision_completion(step={step}/{max_steps},frac={self.cfg.anneal_frac:.2f})"
                transitioned = self._promote(PrecisionLevel.L3_FULL_F32_M0, step=step, reason=reason)
            self._sync_global_stats()
            return self._event_payload(step=step, transitioned=transitioned, reason=reason)

        # 3. Spike detection against healthy EMA (after warmup)
        anomaly_jump = 0
        if self.ema_steps >= int(self.cfg.ema_warmup_steps) and self.ema_grad_norm is not None and self.ema_loss is not None:
            grad_ratio = grad_norm / max(self.ema_grad_norm, 1e-8)
            loss_delta = train_loss - self.ema_loss
            if grad_ratio >= (2.0 * self.cfg.grad_spike_ratio) or loss_delta >= self.cfg.severe_loss_spike_delta:
                anomaly_jump = 3
                reason = f"severe_spike(grad_ratio={grad_ratio:.2f}x,loss_delta={loss_delta:+.3f})"
            elif grad_ratio >= self.cfg.grad_spike_ratio or loss_delta >= self.cfg.loss_spike_delta:
                anomaly_jump = 1
                reason = f"spike(grad_ratio={grad_ratio:.2f}x,loss_delta={loss_delta:+.3f})"

        # 4. Underflow report evaluation
        if anomaly_jump == 0 and underflow_report is not None:
            systemic_uf, uf_reason = self._update_layer_isolation(underflow_report, step=step)
            if systemic_uf:
                anomaly_jump = 1
                reason = uf_reason

        if anomaly_jump > 0:
            target = PrecisionLevel(min(int(PrecisionLevel.L3_FULL_F32_M0), int(self.level) + anomaly_jump))
            transitioned = self._promote(target, step=step, reason=str(reason))
            return self._event_payload(step=step, transitioned=transitioned, reason=reason)

        # 5. Healthy step -> update EMA and advance settling / hysteresis demotion
        ema_beta = 0.90
        if self.ema_grad_norm is None:
            self.ema_grad_norm = float(grad_norm)
            self.ema_loss = float(train_loss)
        else:
            self.ema_grad_norm = ema_beta * self.ema_grad_norm + (1.0 - ema_beta) * float(grad_norm)
            self.ema_loss = ema_beta * self.ema_loss + (1.0 - ema_beta) * float(train_loss)
        self.ema_steps += 1
        self.healthy_streak += 1

        # 5a. Active safe two-phase margin settling (margin already raised to base_margin,
        # GEMM locked to f32_ctrl until settling_remaining reaches 0).
        if self.settling_remaining > 0:
            self.settling_remaining -= 1
            if self.settling_remaining == 0:
                self.level = PrecisionLevel.L2_BWD_F32
                self.healthy_streak = 0
                _FP8_PRECISION_RECOVERY_STATS["demotions"] += 1
                reason = f"margin_settled_demote_to_{LEVEL_NAMES[int(self.level)]}"
                self._apply_runtime_state(margin_target=self.cfg.base_margin, reason=reason, step=step)
                transitioned = True
            else:
                self._sync_global_stats()
            return self._event_payload(step=step, transitioned=transitioned, reason=reason)

        # 5b. Hysteresis demotion after cooldown_steps consecutive healthy steps
        if self.level > PrecisionLevel.L0_FAST_P8 and self.healthy_streak >= int(self.cfg.cooldown_steps):
            if self.level == PrecisionLevel.L3_FULL_F32_M0 and self.cfg.base_margin > 0:
                # Two-phase demotion: raise margin FIRST while staying in f32_ctrl + margin_settling=True!
                self.settling_remaining = int(self.cfg.margin_settle_steps)
                self.healthy_streak = 0
                _FP8_PRECISION_RECOVERY_STATS["margin_settle_cycles"] += 1
                reason = (
                    f"begin_margin_settle(0->{self.cfg.base_margin},"
                    f"settle_steps={self.settling_remaining})"
                )
                self._apply_runtime_state(margin_target=self.cfg.base_margin, reason=reason, step=step)
                transitioned = True
            else:
                self.level = PrecisionLevel(int(self.level) - 1)
                self.healthy_streak = 0
                _FP8_PRECISION_RECOVERY_STATS["demotions"] += 1
                reason = f"healthy_cooldown_demote_to_{LEVEL_NAMES[int(self.level)]}"
                self._apply_runtime_state(margin_target=self.cfg.base_margin, reason=reason, step=step)
                transitioned = True

        self._sync_global_stats()
        return self._event_payload(step=step, transitioned=transitioned, reason=reason)

    def _event_payload(self, *, step: int, transitioned: bool, reason: str | None) -> dict[str, Any]:
        return {
            "enabled": True,
            "step": int(step),
            "transitioned": bool(transitioned),
            "reason": reason,
            "level": int(self.level),
            "level_name": LEVEL_NAMES[int(self.level)],
            "margin": int(self._last_margin),
            "margin_settling": bool(self.settling_remaining > 0),
            "settling_remaining": int(self.settling_remaining),
            "anneal_locked": bool(self.anneal_locked),
            "isolated_layers": len(self._isolated_modules),
        }

    def run_shadow_f32_probe(
        self,
        forward_backward_fn: Callable[[], Any],
        *,
        step: int = 0,
        min_cos: float = 0.995,
        max_rel_l2: float = 0.10,
        auto_promote: bool = True,
    ) -> ShadowProbeResult:
        """Run a non-destructive FP64 shadow probe comparing active mode vs ``L3 (f32_ctrl)``.

        Saves and restores any existing parameter ``.grad`` tensors and restores runtime
        precision state cleanly before applying optional auto-promotion.
        """
        raw = self.model._orig_mod if hasattr(self.model, "_orig_mod") else self.model
        tracked = self._tracked or _discover_fp8_modules(raw)
        all_params = [p for p in raw.parameters() if p.requires_grad] if raw is not None else []

        saved_grads: list[torch.Tensor | None] = [
            (p.grad.detach().clone() if p.grad is not None else None) for p in all_params
        ]
        prev_level = self.level
        prev_settling = self.settling_remaining
        prev_margin = self._last_margin

        def _zero_all() -> None:
            for p in all_params:
                p.grad = None

        def _capture_fp64() -> dict[str, torch.Tensor]:
            out: dict[str, torch.Tensor] = {}
            for tm in tracked:
                parts = [p.grad.detach().double().reshape(-1) for p in tm.weight_params if p.grad is not None]
                if parts:
                    out[tm.name] = torch.cat(parts) if len(parts) > 1 else parts[0]
            return out

        try:
            # 1. Measure active mode grads
            _zero_all()
            forward_backward_fn()
            active_grads = _capture_fp64()

            # 2. Measure F32-ctrl reference grads (temporary override without modifying controller history)
            set_sm120_fp8_runtime_precision(
                active=True,
                level=int(PrecisionLevel.L3_FULL_F32_M0),
                fprop_mode=MODE_F32_CTRL,
                dgrad_mode=MODE_F32_CTRL,
                wgrad_mode=MODE_F32_CTRL,
                margin_settling=False,
                isolated_quantizer_ids=frozenset(),
            )
            _zero_all()
            forward_backward_fn()
            ref_grads = _capture_fp64()
        finally:
            # Restore original grads and prior precision state
            for p, g in zip(all_params, saved_grads):
                p.grad = g
            self.level = prev_level
            self.settling_remaining = prev_settling
            self._apply_runtime_state(margin_target=prev_margin, reason="init")

        layer_cos: dict[str, float] = {}
        worst_name: str | None = None
        worst_cos = 1.0
        dot_sum = 0.0
        a_sq = 0.0
        r_sq = 0.0
        diff_sq = 0.0
        for name, ref_v in ref_grads.items():
            act_v = active_grads.get(name)
            if act_v is None or act_v.shape != ref_v.shape:
                continue
            r_norm = float(ref_v.norm().item())
            a_norm = float(act_v.norm().item())
            if r_norm <= 1e-12 and a_norm <= 1e-12:
                c = 1.0
            elif r_norm <= 1e-12 or a_norm <= 1e-12:
                c = 0.0
            else:
                c = float(torch.dot(act_v, ref_v).item() / (a_norm * r_norm))
            layer_cos[name] = c
            if c < worst_cos:
                worst_cos = c
                worst_name = name
            dot_sum += float(torch.dot(act_v, ref_v).item())
            a_sq += a_norm * a_norm
            r_sq += r_norm * r_norm
            diff_sq += float((act_v - ref_v).norm().item() ** 2)

        if r_sq <= 1e-24 and a_sq <= 1e-24:
            global_cos = 1.0
            global_rel_l2 = 0.0
        elif r_sq <= 1e-24 or a_sq <= 1e-24:
            global_cos = 0.0
            global_rel_l2 = float("inf")
        else:
            global_cos = dot_sum / (math.sqrt(a_sq) * math.sqrt(r_sq))
            global_rel_l2 = math.sqrt(diff_sq) / math.sqrt(r_sq)

        _FP8_PRECISION_RECOVERY_STATS["shadow_probes"] += 1
        action: str | None = None
        if auto_promote and self.cfg.enabled and (global_cos < float(min_cos) or global_rel_l2 > float(max_rel_l2)):
            target = PrecisionLevel(min(int(PrecisionLevel.L3_FULL_F32_M0), int(self.level) + 1))
            action = f"shadow_probe_promote(cos={global_cos:.5f},rel_l2={global_rel_l2:.4f},worst={worst_name})"
            self._promote(target, step=step, reason=action)

        return ShadowProbeResult(
            global_cos_sim=global_cos,
            global_rel_l2=global_rel_l2,
            worst_module=worst_name,
            worst_cos_sim=worst_cos,
            layer_cos_sims=layer_cos,
            triggered_action=action,
        )

    def swanlab_metrics(self) -> dict[str, float]:
        """Return compact scalar metrics for SwanLab / long-train JSONL logging."""
        if not self.cfg.enabled:
            return {}
        out: dict[str, float] = {
            "fp8/precision_level": float(int(self.level)),
            "fp8/recipe_margin": float(self._last_margin),
            "fp8/margin_settling": 1.0 if self.settling_remaining > 0 else 0.0,
            "fp8/isolated_layers": float(len(self._isolated_modules)),
            "fp8/anneal_locked": 1.0 if self.anneal_locked else 0.0,
        }
        if "max_near_zero_frac" in self.last_underflow_summary:
            out["fp8/underflow_max_zero_frac"] = float(self.last_underflow_summary["max_near_zero_frac"])
        if "max_amax_spike_ratio" in self.last_underflow_summary:
            out["fp8/bwd_amax_spike_ratio"] = float(self.last_underflow_summary["max_amax_spike_ratio"])
        return out

    def summary_str(self) -> str:
        fprop_m, dgrad_m, wgrad_m = (
            (MODE_F32_CTRL, MODE_F32_CTRL, MODE_F32_CTRL)
            if self.is_margin_settling
            else self._layout_modes_for_level(self.level)
        )
        return (
            f"enabled={int(self.cfg.enabled)} level={LEVEL_NAMES[int(self.level)]} "
            f"modes=(TN={MODE_NAMES[fprop_m]},NN={MODE_NAMES[dgrad_m]},NT={MODE_NAMES[wgrad_m]}) "
            f"margin={self._last_margin} settling={self.settling_remaining} "
            f"anneal_frac={self.cfg.anneal_frac:.2f} cooldown={self.cfg.cooldown_steps} "
            f"check_interval={self.cfg.check_interval} tracked_fp8={len(self._tracked)} "
            f"isolated={len(self._isolated_modules)}"
        )

    def state_dict(self) -> dict[str, Any]:
        return {
            "schema": 1,
            "level": int(self.level),
            "settling_remaining": int(self.settling_remaining),
            "healthy_streak": int(self.healthy_streak),
            "consecutive_nonfinite": int(self.consecutive_nonfinite),
            "anneal_locked": bool(self.anneal_locked),
            "ema_grad_norm": self.ema_grad_norm,
            "ema_loss": self.ema_loss,
            "ema_steps": int(self.ema_steps),
            "last_margin": int(self._last_margin),
            "isolated_modules": sorted(self._isolated_modules),
            "layer_flag_streaks": dict(self._layer_flag_streaks),
            "layer_healthy_checks": dict(self._layer_healthy_checks),
            "stats": get_fp8_precision_recovery_stats(reset=False),
        }

    def load_state_dict(self, state: dict[str, Any] | None) -> None:
        if not state or not isinstance(state, dict):
            return
        self.level = PrecisionLevel(int(state.get("level", 0)))
        self.settling_remaining = max(0, int(state.get("settling_remaining", 0)))
        self.healthy_streak = max(0, int(state.get("healthy_streak", 0)))
        self.consecutive_nonfinite = max(0, int(state.get("consecutive_nonfinite", 0)))
        self.anneal_locked = bool(state.get("anneal_locked", False))
        self.ema_grad_norm = state.get("ema_grad_norm", None)
        self.ema_loss = state.get("ema_loss", None)
        self.ema_steps = max(0, int(state.get("ema_steps", 0)))
        self._isolated_modules = {
            str(n) for n in (state.get("isolated_modules") or ()) if str(n) in self._tracked_by_name
        }
        self._layer_flag_streaks = {
            str(k): int(v) for k, v in (state.get("layer_flag_streaks") or {}).items()
        }
        self._layer_healthy_checks = {
            str(k): int(v) for k, v in (state.get("layer_healthy_checks") or {}).items()
        }
        if self.cfg.enabled:
            target_margin = (
                0
                if (self.level == PrecisionLevel.L3_FULL_F32_M0 and self.settling_remaining == 0)
                else self.cfg.base_margin
            )
            self._apply_runtime_state(margin_target=target_margin, reason="checkpoint_restore")


@contextlib.contextmanager
def temporary_fp8_precision_level(level: PrecisionLevel | int, *, margin: int | None = None):
    """Context manager to temporarily force a specific SM120 FP8 precision level in diagnostics/tests."""
    from .sm120_gemm import _SM120_FP8_RUNTIME_PRECISION

    prev_state = dict(_SM120_FP8_RUNTIME_PRECISION)
    prev_margin = get_fp8_recipe_margin()
    lvl = PrecisionLevel(int(level))
    try:
        if lvl == PrecisionLevel.L3_FULL_F32_M0:
            set_sm120_fp8_runtime_precision(
                active=True,
                level=int(lvl),
                fprop_mode=MODE_F32_CTRL,
                dgrad_mode=MODE_F32_CTRL,
                wgrad_mode=MODE_F32_CTRL,
                margin_settling=False,
            )
            if margin is not None:
                set_fp8_recipe_margin(int(margin))
        elif lvl == PrecisionLevel.L2_BWD_F32:
            set_sm120_fp8_runtime_precision(
                active=True,
                level=int(lvl),
                dgrad_mode=MODE_F32_CTRL,
                wgrad_mode=MODE_F32_CTRL,
                margin_settling=False,
            )
        elif lvl == PrecisionLevel.L1_WGRAD_F32:
            set_sm120_fp8_runtime_precision(
                active=True,
                level=int(lvl),
                dgrad_mode=MODE_P4_K128,
                wgrad_mode=MODE_F32_CTRL,
                margin_settling=False,
            )
        else:
            reset_sm120_fp8_runtime_precision()
        yield
    finally:
        if prev_margin is not None and margin is not None and prev_margin != margin:
            set_fp8_recipe_margin(int(prev_margin))
        _SM120_FP8_RUNTIME_PRECISION.clear()
        _SM120_FP8_RUNTIME_PRECISION.update(prev_state)


__all__ = [
    "DynamicFP8PrecisionController",
    "Fp8PrecisionRecoveryConfig",
    "LEVEL_NAMES",
    "PrecisionLevel",
    "ShadowProbeResult",
    "get_fp8_precision_recovery_stats",
    "parse_fp8_precision_recovery_env",
    "reset_fp8_precision_recovery_stats",
    "temporary_fp8_precision_level",
]
