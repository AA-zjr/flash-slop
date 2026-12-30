"""Stdlib-only JSON loader & fail-closed validator for separated model/stage and curriculum configs.

Design contract:
- Strictly Python-stdlib-only at import time (safe to call before importing ``torch``).
- Model/optimizer/stage plans live under ``configs/models/*.json``.
- Curriculum schedules (domain mix, cosine ramp window, FIM ratios, structural margin)
  live in separate files under ``configs/curriculum/*.json`` and are referenced by path
  or overridden via ``--curriculum-config`` / ``CURRICULUM_CONFIG``.
- Fails closed on unknown keys, invalid shapes, or any structural/context stage switch
  that overlaps a curriculum data-mix transition ramp window.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
from typing import Any, Mapping, MutableMapping

from speed.data.curriculum import (
    _normalize_phase_weights,
    compute_curriculum_transition_windows,
    validate_structural_data_switch_separation,
)

_CURRICULUM_ALLOWED_KEYS: frozenset[str] = frozenset(
    {
        "schema_version",
        "name",
        "description",
        "source_sampling",
        "boundary_fracs",
        "transition_frac",
        "structural_margin_frac",
        "phases",
    }
)
_PHASE_ALLOWED_KEYS: frozenset[str] = frozenset({"name", "weights", "fim_ratios"})

_PLAN_ALLOWED_KEYS: frozenset[str] = frozenset(
    {
        "schema_version",
        "name",
        "description",
        "curriculum_config",
        "curriculum_total_steps",
        "model",
        "optimizer",
        "runtime",
        "stages",
    }
)
_MODEL_ALLOWED_KEYS: frozenset[str] = frozenset(
    {
        "n_layer",
        "n_embd",
        "n_head",
        "loop_steps",
        "umolt_encoder_layers",
        "umolt_num_loops",
        "umolt_loop_loss_weights",
        "umolt_detach_loop_feedback",
        "umolt_qk_norm",
        "umolt_depth_sources",
        "umolt_decoder_gdn2_mode",
    }
)
_OPTIMIZER_ALLOWED_KEYS: frozenset[str] = frozenset(
    {
        "muon_lr",
        "learning_rate",
        "min_lr",
        "muon_weight_decay",
        "muon_aux_weight_decay",
        "grad_clip_norm",
        "warmup_steps",
        "lr_schedule",
        "lr_decay_shape",
    }
)
_RUNTIME_ALLOWED_KEYS: frozenset[str] = frozenset(
    {
        "fp32_grad_flush_interval",
        "fp32_grad_accum_storage",
        "ddp_bucket_mb",
        "eval_interval",
        "checkpoint_interval",
        "log_interval",
    }
)
_STAGE_ALLOWED_KEYS: frozenset[str] = frozenset(
    {
        "name",
        "end_step",
        "block_size",
        "logical_context_size",
        "mtp_pad_to_multiple",
        "hisa_enabled",
        "umolt_enabled",
        "umolt_num_loops",
        "micro_batch_size",
        "grad_accum_steps",
        "lr_rewarmup_start_step",
        "lr_rewarmup_steps",
        "lr_decay_frac",
        "lr_decay_steps",
        "sm120_fp8_recovery_anneal_frac",
        "allow_context_extension",
        "allow_umolt_adaptation",
        "eval_dir",
    }
)


def _bool_env(val: Any) -> str:
    return "1" if bool(val) else "0"


def _csv_nums(values: list[float] | tuple[float, ...]) -> str:
    parts = []
    for v in values:
        fv = float(v)
        if fv.is_integer():
            parts.append(str(int(fv)))
        else:
            parts.append(f"{fv:g}")
    return ",".join(parts)


def _csv_floats(values: list[float] | tuple[float, ...]) -> str:
    return ",".join(f"{float(v):.2f}" for v in values)


def _check_keys(obj: Mapping[str, Any], allowed: frozenset[str], ctx: str) -> None:
    if not isinstance(obj, Mapping):
        raise RuntimeError(f"{ctx} must be a JSON object, got {type(obj).__name__}")
    unknown = sorted(set(obj.keys()) - allowed)
    if unknown:
        raise RuntimeError(f"Unknown key(s) in {ctx}: {unknown}")


def _resolve_config_path(
    raw_path: str | Path,
    *,
    repo_root: Path | None = None,
    relative_to: Path | None = None,
) -> Path:
    p = Path(raw_path).expanduser()
    if p.is_absolute():
        if not p.is_file():
            raise FileNotFoundError(f"Config file does not exist: {p}")
        return p.resolve()
    candidates: list[Path] = []
    if relative_to is not None:
        candidates.append((relative_to / p).resolve())
    if repo_root is not None:
        candidates.append((repo_root / p).resolve())
    candidates.append(p.resolve())
    for cand in candidates:
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        f"Config file {str(raw_path)!r} not found (searched: {[str(c) for c in candidates]})"
    )


@dataclass(frozen=True)
class LoadedCurriculumConfig:
    path: Path
    name: str
    source_sampling: str
    boundary_fracs: tuple[float, ...]
    transition_frac: float
    structural_margin_frac: float
    phase_weights: tuple[tuple[float, float, float], ...]
    phase_fim_ratios: tuple[tuple[float, float, float], ...]
    phase_names: tuple[str, ...]

    def to_env(self) -> dict[str, str]:
        env: dict[str, str] = {
            "CURRICULUM_SOURCE_SAMPLING": self.source_sampling,
            "CURRICULUM_BOUNDARY_FRACS": _csv_nums(self.boundary_fracs),
            "CURRICULUM_TRANSITION_FRAC": f"{self.transition_frac:g}",
            "CURRICULUM_STRUCTURAL_MARGIN_FRAC": f"{self.structural_margin_frac:g}",
        }
        # Fill all 4 phase slots cleanly (trailing slots repeat final phase for compatibility).
        last_w = self.phase_weights[-1]
        last_f = self.phase_fim_ratios[-1]
        for idx in range(4):
            w = self.phase_weights[idx] if idx < len(self.phase_weights) else last_w
            f = self.phase_fim_ratios[idx] if idx < len(self.phase_fim_ratios) else last_f
            env[f"CURRICULUM_PHASE{idx}_WEIGHTS"] = _csv_nums(w)
            env[f"CURRICULUM_PHASE{idx}_FIM"] = _csv_floats(f)
        return env


@dataclass(frozen=True)
class LoadedRunPlan:
    path: Path
    name: str
    curriculum: LoadedCurriculumConfig
    curriculum_total_steps: int
    model: dict[str, Any]
    optimizer: dict[str, Any]
    runtime: dict[str, Any]
    stages: tuple[dict[str, Any], ...]


def load_curriculum_config(
    path: str | Path,
    *,
    repo_root: Path | None = None,
    relative_to: Path | None = None,
) -> LoadedCurriculumConfig:
    """Load and validate a standalone curriculum JSON file."""
    resolved = _resolve_config_path(path, repo_root=repo_root, relative_to=relative_to)
    raw = json.loads(resolved.read_text(encoding="utf-8"))
    _check_keys(raw, _CURRICULUM_ALLOWED_KEYS, f"curriculum config {resolved.name}")
    if int(raw.get("schema_version", -1)) != 1:
        raise RuntimeError(
            f"Unsupported curriculum config schema_version={raw.get('schema_version')!r} in {resolved}"
        )
    sampling = str(raw.get("source_sampling", "weighted")).strip().lower()
    if sampling not in ("weighted", "fixed"):
        raise RuntimeError(f"Invalid source_sampling={sampling!r} in {resolved}")

    raw_bounds = raw.get("boundary_fracs")
    if not isinstance(raw_bounds, list) or not (1 <= len(raw_bounds) <= 3):
        raise RuntimeError(
            f"boundary_fracs must be a list of 1..3 floats in {resolved}, got {raw_bounds!r}"
        )
    boundary_fracs = tuple(float(x) for x in raw_bounds)
    transition_frac = float(raw.get("transition_frac", 0.05))
    margin_frac = float(raw.get("structural_margin_frac", 0.02))
    try:
        compute_curriculum_transition_windows(boundary_fracs, transition_frac)
    except ValueError as exc:
        raise RuntimeError(f"Invalid transition window in {resolved}: {exc}") from exc
    if not (math.isfinite(margin_frac) and 0.0 <= margin_frac < 0.5):
        raise RuntimeError(
            f"structural_margin_frac must be in [0, 0.5) in {resolved}, got {margin_frac!r}"
        )

    phases = raw.get("phases")
    n_phases = len(boundary_fracs) + 1
    if not isinstance(phases, list) or len(phases) != n_phases:
        raise RuntimeError(
            f"phases in {resolved} must have {n_phases} entries matching boundary_fracs, "
            f"got {len(phases) if isinstance(phases, list) else type(phases).__name__}"
        )
    raw_weights: list[tuple[float, float, float]] = []
    raw_fims: list[tuple[float, float, float]] = []
    phase_names: list[str] = []
    for idx, ph in enumerate(phases):
        _check_keys(ph, _PHASE_ALLOWED_KEYS, f"curriculum phase[{idx}] in {resolved.name}")
        w = ph.get("weights")
        f = ph.get("fim_ratios")
        if not isinstance(w, list) or len(w) != 3:
            raise RuntimeError(f"phase[{idx}].weights must have 3 entries in {resolved}")
        if not isinstance(f, list) or len(f) != 3:
            raise RuntimeError(f"phase[{idx}].fim_ratios must have 3 entries in {resolved}")
        w_t = (float(w[0]), float(w[1]), float(w[2]))
        f_t = (float(f[0]), float(f[1]), float(f[2]))
        if any((not math.isfinite(v)) or not (0.0 <= v <= 1.0) for v in f_t):
            raise RuntimeError(f"phase[{idx}].fim_ratios out of [0, 1] in {resolved}: {f_t!r}")
        raw_weights.append(w_t)
        raw_fims.append(f_t)
        phase_names.append(str(ph.get("name", f"phase_{idx}")))

    # Validate weight positivity & finiteness (keep raw scale for human-readable env formatting).
    try:
        _normalize_phase_weights(raw_weights, n_phases)
    except ValueError as exc:
        raise RuntimeError(f"Invalid weights in {resolved}: {exc}") from exc

    return LoadedCurriculumConfig(
        path=resolved,
        name=str(raw.get("name") or resolved.stem),
        source_sampling=sampling,
        boundary_fracs=boundary_fracs,
        transition_frac=transition_frac,
        structural_margin_frac=margin_frac,
        phase_weights=tuple(raw_weights),
        phase_fim_ratios=tuple(raw_fims),
        phase_names=tuple(phase_names),
    )


def load_model_plan_config(
    path: str | Path,
    *,
    curriculum_override_path: str | Path | None = None,
    repo_root: Path | None = None,
) -> LoadedRunPlan:
    """Load and validate a model+stages JSON plan and its separated curriculum JSON file."""
    resolved = _resolve_config_path(path, repo_root=repo_root)
    raw = json.loads(resolved.read_text(encoding="utf-8"))
    _check_keys(raw, _PLAN_ALLOWED_KEYS, f"model plan {resolved.name}")
    if int(raw.get("schema_version", -1)) != 1:
        raise RuntimeError(
            f"Unsupported model plan schema_version={raw.get('schema_version')!r} in {resolved}"
        )

    cur_ref = curriculum_override_path if curriculum_override_path else raw.get("curriculum_config")
    if not cur_ref:
        raise RuntimeError(
            f"Model plan {resolved} must specify 'curriculum_config' or pass --curriculum-config"
        )
    curriculum = load_curriculum_config(
        cur_ref,
        repo_root=repo_root,
        relative_to=resolved.parent,
    )

    model = dict(raw.get("model") or {})
    optimizer = dict(raw.get("optimizer") or {})
    runtime = dict(raw.get("runtime") or {})
    _check_keys(model, _MODEL_ALLOWED_KEYS, f"model section in {resolved.name}")
    _check_keys(optimizer, _OPTIMIZER_ALLOWED_KEYS, f"optimizer section in {resolved.name}")
    _check_keys(runtime, _RUNTIME_ALLOWED_KEYS, f"runtime section in {resolved.name}")

    raw_stages = raw.get("stages")
    if not isinstance(raw_stages, list) or not raw_stages:
        raise RuntimeError(f"stages must be a non-empty list in {resolved}")

    stages: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    prev_end = 0
    for idx, st in enumerate(raw_stages):
        _check_keys(st, _STAGE_ALLOWED_KEYS, f"stages[{idx}] in {resolved.name}")
        sname = str(st.get("name") or "").strip()
        if not sname or sname == "auto":
            raise RuntimeError(f"stages[{idx}].name must be a non-empty name (not 'auto') in {resolved}")
        if sname in seen_names:
            raise RuntimeError(f"Duplicate stage name {sname!r} in {resolved}")
        seen_names.add(sname)

        end_step = int(st.get("end_step", 0))
        if end_step <= prev_end:
            raise RuntimeError(
                f"stages[{idx}] ({sname}) end_step={end_step} must be > previous end_step={prev_end}"
            )
        block_size = int(st.get("block_size", 4096))
        logical_ctx = int(st.get("logical_context_size", block_size))
        if block_size <= 0 or logical_ctx < block_size or (logical_ctx % block_size) != 0:
            raise RuntimeError(
                f"stages[{idx}] ({sname}) invalid geometry: block_size={block_size}, "
                f"logical_context_size={logical_ctx}"
            )
        chunks = logical_ctx // block_size
        mb = int(st.get("micro_batch_size", 1))
        ga = int(st.get("grad_accum_steps", 1))
        if mb < 1 or ga < 1:
            raise RuntimeError(f"stages[{idx}] ({sname}) requires micro_batch_size >= 1 and grad_accum_steps >= 1")
        if chunks > 1 and (ga % chunks) != 0:
            raise RuntimeError(
                f"stages[{idx}] ({sname}) grad_accum_steps={ga} must be divisible by logical_chunks={chunks}"
            )
        st_clean = dict(st)
        st_clean["name"] = sname
        st_clean["end_step"] = end_step
        st_clean["block_size"] = block_size
        st_clean["logical_context_size"] = logical_ctx
        st_clean["micro_batch_size"] = mb
        st_clean["grad_accum_steps"] = ga
        st_clean.setdefault("mtp_pad_to_multiple", min(16384, max(16, block_size)))
        st_clean.setdefault("hisa_enabled", chunks > 1)
        st_clean.setdefault("umolt_enabled", False)
        st_clean.setdefault("allow_context_extension", False)
        st_clean.setdefault("allow_umolt_adaptation", False)
        stages.append(st_clean)
        prev_end = end_step

    curr_total = int(raw.get("curriculum_total_steps") or prev_end)
    if curr_total < prev_end:
        raise RuntimeError(
            f"curriculum_total_steps={curr_total} cannot be less than final stage end_step={prev_end}"
        )

    # Validate structural/context switch flags & strict isolation from curriculum data-mix ramps.
    default_loops = int(model.get("umolt_num_loops", 2))
    for idx in range(1, len(stages)):
        prev_st = stages[idx - 1]
        cur_st = stages[idx]
        sw_step = int(prev_st["end_step"])
        ctx_changed = (
            int(prev_st["block_size"]) != int(cur_st["block_size"])
            or int(prev_st["logical_context_size"]) != int(cur_st["logical_context_size"])
        )
        prev_umolt = bool(prev_st["umolt_enabled"])
        cur_umolt = bool(cur_st["umolt_enabled"])
        prev_loops = int(prev_st.get("umolt_num_loops", default_loops)) if prev_umolt else 1
        cur_loops = int(cur_st.get("umolt_num_loops", default_loops)) if cur_umolt else 1
        umolt_changed = (prev_umolt != cur_umolt) or (prev_loops != cur_loops)

        if ctx_changed and not bool(cur_st["allow_context_extension"]):
            raise RuntimeError(
                f"Stage transition {prev_st['name']}->{cur_st['name']} changes context "
                f"({prev_st['logical_context_size']}->{cur_st['logical_context_size']}) "
                "but allow_context_extension is false"
            )
        if umolt_changed and not bool(cur_st["allow_umolt_adaptation"]):
            raise RuntimeError(
                f"Stage transition {prev_st['name']}->{cur_st['name']} changes U-MoLT architecture "
                f"(umolt={prev_umolt}->{cur_umolt}, loops={prev_loops}->{cur_loops}) "
                "but allow_umolt_adaptation is false"
            )
        if ctx_changed or umolt_changed:
            reasons = []
            if umolt_changed:
                reasons.append("umolt_architecture_switch")
            if ctx_changed:
                reasons.append("context_extension")
            rw_start = int(cur_st.get("lr_rewarmup_start_step", -1))
            rw_steps = int(cur_st.get("lr_rewarmup_steps", 0))
            span = rw_steps if rw_start == sw_step and rw_steps > 0 else 0
            validate_structural_data_switch_separation(
                switch_step=sw_step,
                curriculum_total_steps=curr_total,
                boundary_fracs=curriculum.boundary_fracs,
                transition_frac=curriculum.transition_frac,
                switch_span_steps=span,
                margin_frac=curriculum.structural_margin_frac,
                reason=f"{prev_st['name']}->{cur_st['name']}({'+'.join(reasons)})",
            )

    return LoadedRunPlan(
        path=resolved,
        name=str(raw.get("name") or resolved.stem),
        curriculum=curriculum,
        curriculum_total_steps=curr_total,
        model=model,
        optimizer=optimizer,
        runtime=runtime,
        stages=tuple(stages),
    )


def select_stage(
    plan: LoadedRunPlan,
    stage_selector: str | None = None,
    *,
    checkpoint_step: int | None = None,
) -> dict[str, Any]:
    """Resolve a stage by explicit name or automatically from ``checkpoint_step``."""
    sel = str(stage_selector or "").strip()
    if not sel or sel.lower() == "auto":
        if checkpoint_step is None:
            return dict(plan.stages[0])
        step_i = int(checkpoint_step)
        for st in plan.stages:
            if step_i < int(st["end_step"]):
                return dict(st)
        raise RuntimeError(
            f"Checkpoint step {step_i} has already reached/exceeded final stage "
            f"{plan.stages[-1]['name']} (end_step={plan.stages[-1]['end_step']})"
        )
    for st in plan.stages:
        if st["name"] == sel:
            return dict(st)
    valid = [st["name"] for st in plan.stages]
    raise RuntimeError(f"Unknown stage {sel!r} in plan {plan.name!r}; expected one of {valid}")


def stage_to_env_overrides(
    plan: LoadedRunPlan,
    stage: Mapping[str, Any],
) -> dict[str, str]:
    """Convert a validated ``(LoadedRunPlan, stage)`` pair into canonical runtime env vars."""
    env: dict[str, str] = {}
    env.update(plan.curriculum.to_env())
    env["CURRICULUM_TOTAL_STEPS"] = str(int(plan.curriculum_total_steps))

    model_map = {
        "n_layer": ("N_LAYER", str),
        "n_embd": ("N_EMBD", str),
        "n_head": ("N_HEAD", str),
        "loop_steps": ("LOOP_STEPS", str),
        "umolt_encoder_layers": ("UMOLT_ENCODER_LAYERS", str),
        "umolt_num_loops": ("UMOLT_NUM_LOOPS", str),
        "umolt_loop_loss_weights": ("UMOLT_LOOP_LOSS_WEIGHTS", str),
        "umolt_detach_loop_feedback": ("UMOLT_DETACH_LOOP_FEEDBACK", _bool_env),
        "umolt_qk_norm": ("UMOLT_QK_NORM", _bool_env),
        "umolt_depth_sources": ("UMOLT_DEPTH_SOURCES", str),
        "umolt_decoder_gdn2_mode": ("UMOLT_DECODER_GDN2_MODE", str),
    }
    for key, (env_k, conv) in model_map.items():
        if key in plan.model:
            env[env_k] = conv(plan.model[key])

    opt_map = {
        "muon_lr": ("MUON_LR", str),
        "learning_rate": ("LEARNING_RATE", str),
        "min_lr": ("MIN_LR", str),
        "muon_weight_decay": ("MUON_WEIGHT_DECAY", str),
        "muon_aux_weight_decay": ("MUON_AUX_WEIGHT_DECAY", str),
        "grad_clip_norm": ("GRAD_CLIP_NORM", str),
        "warmup_steps": ("WARMUP_STEPS", str),
        "lr_schedule": ("LR_SCHEDULE", str),
        "lr_decay_shape": ("LR_DECAY_SHAPE", str),
    }
    for key, (env_k, conv) in opt_map.items():
        if key in plan.optimizer:
            env[env_k] = conv(plan.optimizer[key])

    rt_map = {
        "fp32_grad_flush_interval": ("FP32_GRAD_FLUSH_INTERVAL", str),
        "fp32_grad_accum_storage": ("FP32_GRAD_ACCUM_STORAGE", str),
        "ddp_bucket_mb": ("DDP_BUCKET_MB", str),
        "eval_interval": ("EVAL_INTERVAL", str),
        "checkpoint_interval": ("CHECKPOINT_INTERVAL", str),
        "log_interval": ("LOG_INTERVAL", str),
    }
    for key, (env_k, conv) in rt_map.items():
        if key in plan.runtime:
            env[env_k] = conv(plan.runtime[key])
            if key == "checkpoint_interval":
                env["LONG_TRAIN_CHECKPOINT_INTERVAL"] = conv(plan.runtime[key])

    end_step_s = str(int(stage["end_step"]))
    env["MAX_STEPS"] = end_step_s
    env["LONG_TRAIN_TOTAL_STEPS"] = end_step_s
    env["BLOCK_SIZE"] = str(int(stage["block_size"]))
    env["LOGICAL_CONTEXT_SIZE"] = str(int(stage["logical_context_size"]))
    env["MTP_PAD_TO_MULTIPLE"] = str(int(stage["mtp_pad_to_multiple"]))
    env["HISA_ENABLED"] = _bool_env(stage["hisa_enabled"])
    env["UMOLT_ENABLED"] = _bool_env(stage["umolt_enabled"])
    if "umolt_num_loops" in stage:
        env["UMOLT_NUM_LOOPS"] = str(int(stage["umolt_num_loops"]))
    env["MICRO_BATCH_SIZE"] = str(int(stage["micro_batch_size"]))
    env["GRAD_ACCUM_STEPS"] = str(int(stage["grad_accum_steps"]))
    env["LONG_TRAIN_ALLOW_CONTEXT_EXTENSION"] = _bool_env(stage["allow_context_extension"])
    env["LONG_TRAIN_ALLOW_UMOLT_ADAPTATION"] = _bool_env(stage["allow_umolt_adaptation"])

    if "lr_rewarmup_start_step" in stage:
        env["LR_REWARMUP_START_STEP"] = str(int(stage["lr_rewarmup_start_step"]))
    if "lr_rewarmup_steps" in stage:
        env["LR_REWARMUP_STEPS"] = str(int(stage["lr_rewarmup_steps"]))
    if "lr_decay_frac" in stage:
        env["LR_DECAY_FRAC"] = str(stage["lr_decay_frac"])
    if "lr_decay_steps" in stage:
        env["LR_DECAY_STEPS"] = str(int(stage["lr_decay_steps"]))
    if "sm120_fp8_recovery_anneal_frac" in stage:
        env["SM120_FP8_RECOVERY_ANNEAL_FRAC"] = str(stage["sm120_fp8_recovery_anneal_frac"])
    if "eval_dir" in stage and stage["eval_dir"]:
        env["EXTERNAL_VAL_DIR"] = str(stage["eval_dir"])
    return env


def apply_config_files_to_env(
    environ: MutableMapping[str, str] | None = None,
    *,
    repo_root: Path | None = None,
    checkpoint_step: int | None = None,
) -> dict[str, str]:
    """Apply ``TRAIN_CONFIG`` and/or ``CURRICULUM_CONFIG`` into ``environ`` via ``setdefault``.

    Precedence: explicit caller env vars & CLI flags > JSON config files > bootstrap defaults.
    """
    env = os.environ if environ is None else environ
    train_cfg_path = str(env.get("TRAIN_CONFIG", "")).strip()
    cur_cfg_path = str(env.get("CURRICULUM_CONFIG", "")).strip()
    stage_sel = str(env.get("TRAIN_STAGE", "")).strip()

    if not train_cfg_path and not cur_cfg_path:
        return {}

    if train_cfg_path:
        plan = load_model_plan_config(
            train_cfg_path,
            curriculum_override_path=cur_cfg_path or None,
            repo_root=repo_root,
        )
        stage = select_stage(plan, stage_sel or "auto", checkpoint_step=checkpoint_step)
        resolved = stage_to_env_overrides(plan, stage)
        env["TRAIN_STAGE"] = stage["name"]
    else:
        cur = load_curriculum_config(cur_cfg_path, repo_root=repo_root)
        resolved = cur.to_env()

    applied: dict[str, str] = {}
    for k, v in resolved.items():
        if k not in env or env[k] == "":
            env[k] = v
            applied[k] = v
    return applied


__all__ = [
    "LoadedCurriculumConfig",
    "LoadedRunPlan",
    "apply_config_files_to_env",
    "load_curriculum_config",
    "load_model_plan_config",
    "select_stage",
    "stage_to_env_overrides",
]
