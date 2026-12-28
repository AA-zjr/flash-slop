"""Optional, fail-closed SwanLab experiment tracker for training & Optuna sweeps.

Design invariants:
- Disabled by default (``SWANLAB_ENABLED=0``): never imports ``swanlab`` and adds
  zero overhead to the GPU training hot path.
- Fail-closed when enabled (``SWANLAB_ENABLED=1``): validates ``SWANLAB_MODE``
  and ``SWANLAB_LOG_INTERVAL`` eagerly and raises ``RuntimeError`` immediately if
  the ``swanlab`` package is not installed.
- Never logs or persists API keys or credentials in experiment configs.
"""

from __future__ import annotations

import atexit
import importlib
import importlib.util
import inspect
import math
import os
from dataclasses import dataclass
from typing import Any

VALID_SWANLAB_MODES: tuple[str, ...] = ("cloud", "online", "local", "offline", "disabled")
# Non-credential wrapper env vars that can collide with SwanLab >=0.10 pydantic-settings
# (e.g. SWANLAB_PROJECT colliding with nested Settings.project: ProjectSettings).
_WRAPPER_SWANLAB_ENV_KEYS: tuple[str, ...] = (
    "SWANLAB_ENABLED",
    "SWANLAB_PROJECT",
    "SWANLAB_EXPERIMENT_NAME",
    "SWANLAB_MODE",
    "SWANLAB_LOGDIR",
    "SWANLAB_GROUP",
    "SWANLAB_TAGS",
    "SWANLAB_WORKSPACE",
    "SWANLAB_LOG_INTERVAL",
)


@dataclass(frozen=True)
class SwanLabSettings:
    enabled: bool
    project: str
    experiment_name: str
    mode: str
    logdir: str
    group: str
    tags: tuple[str, ...]
    workspace: str
    log_interval: int


def _parse_bool_env(name: str, default: str = "0") -> bool:
    from speed.runtime.env import env_bool

    raw = os.environ.get(name, default).strip()
    if not raw:
        return False
    return env_bool(name, default, raw=raw, allow_yes_no=True)


def _fmt_compact_float(value: float) -> str:
    return f"{float(value):.3g}"


def default_experiment_name(config: Any, opts: Any) -> str:
    n_layer = int(getattr(config, "n_layer", 0))
    loop_steps = int(getattr(config, "loop_steps", 1))
    muon_lr = _fmt_compact_float(float(getattr(config, "muon_lr", 0.0)))
    aux_lr = _fmt_compact_float(float(getattr(opts, "learning_rate", 0.0)))
    muon_wd = _fmt_compact_float(float(getattr(config, "muon_weight_decay", 0.0)))
    sched = str(getattr(opts, "lr_schedule", "cosine"))
    ga = int(getattr(opts, "gradient_accumulation_steps", 1))
    seed = os.environ.get("SEED", "1234").strip()
    return f"L{n_layer}x{loop_steps}_muon{muon_lr}_aux{aux_lr}_wd{muon_wd}_{sched}_ga{ga}_s{seed}"


def resolve_swanlab_settings(
    config: Any | None = None,
    opts: Any | None = None,
) -> SwanLabSettings:
    enabled = _parse_bool_env("SWANLAB_ENABLED", "0")
    mode = os.environ.get("SWANLAB_MODE", "cloud").strip().lower() or "cloud"
    if mode not in VALID_SWANLAB_MODES:
        raise RuntimeError(
            f"SWANLAB_MODE must be one of {VALID_SWANLAB_MODES}, got {mode!r}"
        )
    raw_interval = os.environ.get("SWANLAB_LOG_INTERVAL", "1").strip() or "1"
    try:
        log_interval = int(raw_interval)
    except ValueError as exc:
        raise RuntimeError(
            f"SWANLAB_LOG_INTERVAL must be a positive integer, got {raw_interval!r}"
        ) from exc
    if log_interval < 1:
        raise RuntimeError(
            f"SWANLAB_LOG_INTERVAL must be >= 1, got {log_interval!r}"
        )
    project = os.environ.get("SWANLAB_PROJECT", "llm-pretrain-gdn2").strip() or "llm-pretrain-gdn2"
    exp_name = os.environ.get("SWANLAB_EXPERIMENT_NAME", "").strip()
    if not exp_name and config is not None and opts is not None:
        exp_name = default_experiment_name(config, opts)
    logdir = os.environ.get("SWANLAB_LOGDIR", "").strip()
    group = os.environ.get("SWANLAB_GROUP", "").strip()
    raw_tags = os.environ.get("SWANLAB_TAGS", "").strip()
    tags = tuple(tag.strip() for tag in raw_tags.split(",") if tag.strip())
    workspace = os.environ.get("SWANLAB_WORKSPACE", "").strip()
    return SwanLabSettings(
        enabled=enabled,
        project=project,
        experiment_name=exp_name,
        mode=mode,
        logdir=logdir,
        group=group,
        tags=tags,
        workspace=workspace,
        log_interval=log_interval,
    )


def validate_swanlab_prerequisites(
    config: Any | None = None,
    opts: Any | None = None,
) -> SwanLabSettings:
    """Validate SwanLab env settings and package availability fail-closed before model init."""
    settings = resolve_swanlab_settings(config=config, opts=opts)
    if settings.enabled and settings.mode != "disabled":
        if importlib.util.find_spec("swanlab") is None:
            raise RuntimeError(
                "SWANLAB_ENABLED=1 requires the 'swanlab' package, which is not installed. "
                "Install via `pip install swanlab` (or set SWANLAB_ENABLED=0)."
            )
    return settings


def build_swanlab_run_config(
    config: Any,
    opts: Any,
    *,
    extra_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a flat, JSON-safe hyperparameter summary dictionary for SwanLab."""
    payload: dict[str, Any] = {
        "model/n_layer": int(getattr(config, "n_layer", 0)),
        "model/loop_steps": int(getattr(config, "loop_steps", 1)),
        "model/n_embd": int(getattr(config, "n_embd", 0)),
        "model/n_head": int(getattr(config, "n_head", 0)),
        "model/vocab_size": int(getattr(config, "vocab_size", 0)),
        "model/mixer": str(getattr(config, "kda_mixer", "gdn2")),
        "model/fp8_enabled": bool(getattr(config, "fp8_enabled", False)),
        "model/fp8_scope": str(getattr(config, "fp8_scope", "")),
        "model/te_fp8_format": str(getattr(config, "fp8_format", "hybrid")),
        "model/te_fp8_margin": int(getattr(config, "fp8_margin", 0)),
        "model/sm120_fp8_gemm": os.environ.get("SM120_FP8_GEMM", "0").strip().lower(),
        "model/mla_qkv_a_precision": str(getattr(config, "mla_qkv_a_precision", "bf16")),
        "model/gdn2_fgbw_down_precision": str(getattr(config, "gdn2_fgbw_down_precision", "bf16")),
        "model/init_std": float(getattr(config, "init_std", 0.02)),
        "model/mtp_loss_weight": float(getattr(config, "mtp_loss_weight", 0.1)),
        "optim/muon_lr": float(getattr(config, "muon_lr", 0.01)),
        "optim/muon_momentum": float(getattr(config, "muon_momentum", 0.95)),
        "optim/muon_weight_decay": float(getattr(config, "muon_weight_decay", 0.0)),
        "optim/muon_ns_steps": int(getattr(config, "muon_ns_steps", 5)),
        "optim/muon_nesterov": bool(getattr(config, "muon_nesterov", True)),
        "optim/aux_lr": float(getattr(opts, "learning_rate", 1e-4)),
        "optim/min_lr": float(getattr(opts, "min_lr", 1e-5)),
        "optim/aux_weight_decay": float(getattr(config, "muon_aux_weight_decay", 0.0)),
        "optim/lion_beta1": float(getattr(config, "lion_beta1", 0.9)),
        "optim/lion_beta2": float(getattr(config, "lion_beta2", 0.99)),
        "optim/bnb_min_8bit_size": int(getattr(config, "bnb_min_8bit_size", 4096)),
        "schedule/type": str(getattr(opts, "lr_schedule", "cosine")),
        "schedule/warmup_steps": int(getattr(opts, "warmup_steps", 0)),
        "schedule/max_steps": int(getattr(opts, "max_steps", 0)),
        "schedule/decay_frac": float(getattr(opts, "lr_decay_frac", 0.20)),
        "schedule/decay_steps": int(getattr(opts, "lr_decay_steps", 0)),
        "schedule/decay_shape": str(getattr(opts, "lr_decay_shape", "cosine")),
        "curriculum/source_sampling": str(getattr(config, "curriculum_source_sampling", "weighted")),
        "curriculum/boundary_fracs": str(getattr(config, "curriculum_boundary_fracs", "0.75")),
        "curriculum/transition_frac": float(getattr(config, "curriculum_transition_frac", 0.05)),
        "curriculum/phase0_weights": str(getattr(config, "curriculum_phase0_weights", "38,40,22")),
        "curriculum/phase1_weights": str(getattr(config, "curriculum_phase1_weights", "41,26,33")),
        "curriculum/phase2_weights": str(getattr(config, "curriculum_phase2_weights", "41,26,33")),
        "curriculum/phase3_weights": str(getattr(config, "curriculum_phase3_weights", "41,26,33")),
        "train/grad_clip_norm": float(getattr(opts, "grad_clip_norm", 1.0)),
        "train/micro_batch_size": int(getattr(opts, "micro_batch_size", 1)),
        "train/grad_accum_steps": int(getattr(opts, "gradient_accumulation_steps", 1)),
        "train/tokens_per_step": int(getattr(opts, "tokens_per_step", 0)),
        "train/block_size": int(getattr(config, "block_size", 0)),
        "train/logical_context_size": int(getattr(config, "logical_context_size", 0)),
        "train/seed": int(os.environ.get("SEED", "1234")),
    }
    if extra_config:
        for key, value in extra_config.items():
            if key in ("api_key", "SWANLAB_API_KEY"):
                continue
            if isinstance(value, (str, int, float, bool)):
                payload[f"meta/{key}"] = value
    return payload


def format_step_metrics(
    *,
    step: int,
    train_loss: float,
    train_main_loss: float,
    train_mtp_loss: float,
    ema_loss: float,
    lr: float,
    optimizer: Any | None = None,
    step_grad_norm: float | None = None,
    step_attn_grad: float | None = None,
    loss_token_ratio: float | None = None,
    tokens_per_step: int | None = None,
    step_chunks: list[dict[str, Any]] | None = None,
    interval_metrics: dict[str, Any] | None = None,
    memory_report: dict[str, Any] | None = None,
    extra_metrics: dict[str, Any] | None = None,
) -> dict[str, float]:
    """Assemble finite scalar step metrics under clean SwanLab metric groups."""
    metrics: dict[str, float] = {}

    def _put(key: str, val: Any) -> None:
        if val is None:
            return
        try:
            fval = float(val)
        except (TypeError, ValueError):
            return
        if math.isfinite(fval):
            metrics[key] = fval

    _put("train/loss", train_loss)
    _put("train/main_loss", train_main_loss)
    _put("train/mtp_loss", train_mtp_loss)
    _put("train/ema_loss", ema_loss)
    _put("train/grad_norm", step_grad_norm)
    _put("train/attn_grad", step_attn_grad)
    _put("train/loss_token_ratio", loss_token_ratio)
    if tokens_per_step is not None and tokens_per_step > 0:
        _put("train/cumulative_tokens_m", (int(step) * int(tokens_per_step)) / 1e6)

    _put("optim/aux_lr", lr)
    named_opts = getattr(optimizer, "named_optimizers", None) if optimizer is not None else None
    if isinstance(named_opts, list):
        for name, opt in named_opts:
            groups = getattr(opt, "param_groups", None)
            if isinstance(groups, list) and groups:
                _put(f"optim/{name}_lr", groups[0].get("lr"))

    if step_chunks:
        for chunk in step_chunks:
            idx = chunk.get("index")
            if idx is None:
                continue
            _put(f"chunk/chunk{idx}_main_loss", chunk.get("main_loss"))
            _put(f"chunk/chunk{idx}_mtp_loss", chunk.get("mtp_loss"))

    if isinstance(interval_metrics, dict):
        # Canonical keys from speed.runtime.step_ops.log_step_interval with legacy aliases.
        _put(
            "perf/tokens_per_sec",
            interval_metrics.get("raw_tokens_per_second", interval_metrics.get("tokens_per_sec")),
        )
        _put(
            "perf/loss_tokens_per_sec",
            interval_metrics.get(
                "valid_loss_tokens_per_second",
                interval_metrics.get("loss_tokens_per_sec"),
            ),
        )
        _put(
            "perf/sec_per_step",
            interval_metrics.get("seconds_per_step", interval_metrics.get("sec_per_step")),
        )
        _put("mem/driver_used_gib", interval_metrics.get("driver_used_gib"))
        _put("mem/driver_free_gib", interval_metrics.get("driver_free_gib"))

    if isinstance(memory_report, dict):
        _put("mem/peak_allocated_gib", memory_report.get("peak_allocated_gib"))
        _put("mem/peak_reserved_gib", memory_report.get("peak_reserved_gib"))

    if isinstance(extra_metrics, dict):
        for ek, ev in extra_metrics.items():
            _put(str(ek), ev)

    return metrics


def format_validation_metrics(
    result: dict[str, Any], *, prefix: str = "val"
) -> dict[str, float]:
    metrics: dict[str, float] = {}

    def _put_scalar(key: str, val: Any) -> None:
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            fval = float(val)
            if math.isfinite(fval):
                metrics[key] = fval

    for key, val in result.items():
        if key == "axes" and isinstance(val, dict):
            for axis_name, axis_res in val.items():
                if not isinstance(axis_res, dict):
                    continue
                for a_key, a_val in axis_res.items():
                    if a_key == "chunk_losses" and isinstance(a_val, list):
                        for c_idx, c_loss in enumerate(a_val):
                            _put_scalar(f"{prefix}/{axis_name}_chunk{c_idx}_loss", c_loss)
                    else:
                        _put_scalar(f"{prefix}/{axis_name}_{a_key}", a_val)
            continue
        _put_scalar(f"{prefix}/{key}", val)
    return metrics


class SwanLabTracker:
    """Thin, fail-closed wrapper around SwanLab with a zero-overhead disabled mode."""

    def __init__(
        self,
        settings: SwanLabSettings,
        *,
        run_config: dict[str, Any] | None = None,
        swanlab_module: Any | None = None,
    ) -> None:
        self.settings = settings
        self.enabled = bool(settings.enabled and settings.mode != "disabled")
        self._swanlab: Any = None
        self._run: Any = None
        self._finished = False
        self.logged_steps = 0

        if not self.enabled:
            return

        if swanlab_module is not None:
            sdk = swanlab_module
        else:
            try:
                sdk = importlib.import_module("swanlab")
            except Exception as exc:
                raise RuntimeError(
                    "SWANLAB_ENABLED=1 requires the 'swanlab' package, but import failed: "
                    f"{exc!r}. Install via `pip install swanlab` (or set SWANLAB_ENABLED=0)."
                ) from exc

        init_fn = getattr(sdk, "init", None)
        if not callable(init_fn):
            raise RuntimeError("Imported swanlab module has no callable init()")

        # Detect exact parameter names supported by installed SwanLab SDK (v0.4..v0.10+):
        # v0.10+ uses `name`, `log_dir`, and `mode='online'` (instead of `experiment_name`, `logdir`, `mode='cloud'`).
        accepted_params: set[str] | None = None
        has_varkw = True
        try:
            sig = inspect.signature(init_fn)
            accepted_params = set(sig.parameters.keys())
            has_varkw = any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
        except (TypeError, ValueError):
            pass

        sdk_mode = "online" if settings.mode == "cloud" else settings.mode
        name_key = (
            "name"
            if (accepted_params is not None and "name" in accepted_params and "experiment_name" not in accepted_params)
            else "experiment_name"
        )
        logdir_key = (
            "log_dir"
            if (accepted_params is not None and "log_dir" in accepted_params and "logdir" not in accepted_params)
            else "logdir"
        )

        init_kwargs: dict[str, Any] = {
            "project": settings.project,
            name_key: settings.experiment_name or None,
            "config": dict(run_config or {}),
            "mode": sdk_mode,
        }
        if settings.logdir:
            init_kwargs[logdir_key] = settings.logdir
        if settings.group:
            init_kwargs["group"] = settings.group
        if settings.tags:
            init_kwargs["tags"] = list(settings.tags)
        if settings.workspace:
            init_kwargs["workspace"] = settings.workspace

        if accepted_params is not None and not has_varkw:
            init_kwargs = {k: v for k, v in init_kwargs.items() if k in accepted_params}

        # Scrub wrapper SWANLAB_* vars during init() so SwanLab>=0.10 pydantic-settings
        # never tries to JSON-decode SWANLAB_PROJECT into ProjectSettings; keep SWANLAB_API_KEY/HOST.
        saved_env: dict[str, str] = {}
        for key in _WRAPPER_SWANLAB_ENV_KEYS:
            if key in os.environ:
                saved_env[key] = os.environ.pop(key)
        try:
            self._swanlab = sdk
            self._run = init_fn(**init_kwargs)
        finally:
            os.environ.update(saved_env)
        if swanlab_module is None:
            atexit.register(self.finish)
        print(
            "🦢 SwanLab tracking active | "
            f"project={settings.project} | experiment={settings.experiment_name or 'auto'} | "
            f"mode={sdk_mode} | group={settings.group or '-'} | "
            f"log_interval={settings.log_interval}"
        )

    def log_step(
        self,
        *,
        step: int,
        train_loss: float,
        train_main_loss: float,
        train_mtp_loss: float,
        ema_loss: float,
        lr: float,
        optimizer: Any | None = None,
        step_grad_norm: float | None = None,
        step_attn_grad: float | None = None,
        loss_token_ratio: float | None = None,
        tokens_per_step: int | None = None,
        step_chunks: list[dict[str, Any]] | None = None,
        interval_metrics: dict[str, Any] | None = None,
        memory_report: dict[str, Any] | None = None,
        extra_metrics: dict[str, Any] | None = None,
        force: bool = False,
    ) -> None:
        if not self.enabled or self._finished:
            return
        if not force and (int(step) % self.settings.log_interval != 0):
            return
        payload = format_step_metrics(
            step=step,
            train_loss=train_loss,
            train_main_loss=train_main_loss,
            train_mtp_loss=train_mtp_loss,
            ema_loss=ema_loss,
            lr=lr,
            optimizer=optimizer,
            step_grad_norm=step_grad_norm,
            step_attn_grad=step_attn_grad,
            loss_token_ratio=loss_token_ratio,
            tokens_per_step=tokens_per_step,
            step_chunks=step_chunks,
            interval_metrics=interval_metrics,
            memory_report=memory_report,
            extra_metrics=extra_metrics,
        )
        if not payload:
            return
        self._swanlab.log(payload, step=int(step))
        self.logged_steps += 1

    def log_validation(
        self,
        *,
        step: int,
        result: dict[str, Any] | None,
        prefix: str = "val",
    ) -> None:
        if not self.enabled or self._finished or not result:
            return
        payload = format_validation_metrics(result, prefix=prefix)
        if payload:
            self._swanlab.log(payload, step=int(step))

    def finish(self) -> None:
        if not self.enabled or self._finished:
            return
        self._finished = True
        finish_fn = getattr(self._swanlab, "finish", None)
        if callable(finish_fn):
            finish_fn()


def create_experiment_tracker(
    config: Any,
    opts: Any,
    *,
    extra_config: dict[str, Any] | None = None,
    swanlab_module: Any | None = None,
) -> SwanLabTracker:
    settings = resolve_swanlab_settings(config=config, opts=opts)
    run_config = build_swanlab_run_config(config, opts, extra_config=extra_config)
    return SwanLabTracker(settings, run_config=run_config, swanlab_module=swanlab_module)
