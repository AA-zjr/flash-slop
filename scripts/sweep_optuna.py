#!/usr/bin/env python3
"""Optuna + SwanLab hyperparameter sweep runner for train.py.

Features:
- Persistent SQLite Optuna study storage (survives OpenBayes container restarts).
- Repo-tailored presets:
    * ``stage1_lr``: coupled (MUON_LR, aux_lr_ratio) search on WSD stable plateau.
    * ``stage2_wd``: tight LR refinement + Muon/Aux WD + WSD decay shape/min_lr.
    * ``full``: multi-dimensional search (LR, WD, momentum, grad_clip, init_std).
- Real-time JSONL metric tailing of ``train.py`` subprocesses with:
    * Immediate fail-fast divergence/grad-spike guard (kills diverging runs early).
    * Optuna ``HyperbandPruner`` / ``MedianPruner`` multi-fidelity pruning.
    * Instant zero-checkpoint pruning via ``LONG_TRAIN_SAVE_ON_STOP=0``.
- Automatic SwanLab experiment grouping (``SWANLAB_GROUP=<study_name>``) so every
  trial streams loss/grad/chunk/LR/val curves into one comparable dashboard.
- Local Markdown + JSON leaderboard updated after every trial.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import math
import os
import shlex
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from speed.runtime.tracking import VALID_SWANLAB_MODES

VALID_PRESETS: tuple[str, ...] = ("stage1_lr", "stage2_wd", "full")
VALID_OBJECTIVES: tuple[str, ...] = ("auto", "val_main_loss", "main_loss", "ema_loss")
VALID_PRUNERS: tuple[str, ...] = ("hyperband", "median", "none")


def _fmt_float(value: float) -> str:
    return f"{float(value):.3g}"


def baseline_trial_params(
    *,
    preset: str,
    base_muon_lr: float,
    base_aux_lr: float,
    base_muon_wd: float,
    base_aux_wd: float,
) -> dict[str, Any]:
    """Return the Optuna-space baseline anchor params to enqueue as Trial 0."""
    ratio = max(50.0, min(150.0, float(base_muon_lr) / max(float(base_aux_lr), 1e-12)))
    if preset == "stage1_lr":
        return {
            "muon_lr": float(base_muon_lr),
            "aux_lr_ratio": float(ratio),
        }
    if preset == "stage2_wd":
        return {
            "muon_lr_mult": 1.0,
            "muon_weight_decay": float(base_muon_wd),
            "muon_aux_weight_decay": float(base_aux_wd),
            "lr_decay_shape": "rsqrt",
            "min_lr_frac": 0.0,
        }
    if preset == "full":
        return {
            "muon_lr": float(base_muon_lr),
            "aux_lr_ratio": float(ratio),
            "muon_weight_decay": float(base_muon_wd),
            "muon_aux_weight_decay": float(base_aux_wd),
            "muon_momentum": 0.95,
            "grad_clip_norm": 1.0,
            "init_std": 0.02,
            "lr_decay_shape": "rsqrt",
        }
    raise ValueError(f"Unsupported preset {preset!r}; expected one of {VALID_PRESETS}")


def suggest_trial_params(
    trial: Any,
    *,
    preset: str,
    base_muon_lr: float,
    base_aux_lr: float,
    base_muon_wd: float,
    base_aux_wd: float,
    muon_lr_min: float = 6.0e-3,
    muon_lr_max: float = 4.5e-2,
    aux_ratio_min: float = 35.0,
    aux_ratio_max: float = 150.0,
) -> dict[str, Any]:
    """Sample trial hyperparameters and expand derived fields for train.py."""
    if preset == "stage1_lr":
        muon_lr = float(trial.suggest_float("muon_lr", float(muon_lr_min), float(muon_lr_max), log=True))
        aux_lr_ratio = float(trial.suggest_float("aux_lr_ratio", float(aux_ratio_min), float(aux_ratio_max), log=True))
        aux_lr = muon_lr / aux_lr_ratio
        return {
            "muon_lr": muon_lr,
            "learning_rate": aux_lr,
            "min_lr": 0.0,
            "muon_weight_decay": float(base_muon_wd),
            "muon_aux_weight_decay": float(base_aux_wd),
            "muon_momentum": 0.95,
            "grad_clip_norm": 1.0,
            "init_std": 0.02,
            "lr_schedule": "wsd",
            "lr_decay_frac": 0.0,
            "lr_decay_shape": "rsqrt",
        }

    if preset == "stage2_wd":
        muon_lr_mult = float(trial.suggest_float("muon_lr_mult", 0.75, 1.35, log=True))
        muon_lr = float(base_muon_lr) * muon_lr_mult
        aux_lr = float(base_aux_lr) * muon_lr_mult
        muon_wd = float(trial.suggest_float("muon_weight_decay", 0.0, 0.05))
        aux_wd = float(trial.suggest_float("muon_aux_weight_decay", 0.0, 0.05))
        decay_shape = str(trial.suggest_categorical("lr_decay_shape", ["rsqrt", "cosine"]))
        min_lr_frac = float(trial.suggest_categorical("min_lr_frac", [0.0, 0.1]))
        return {
            "muon_lr": muon_lr,
            "learning_rate": aux_lr,
            "min_lr": aux_lr * min_lr_frac,
            "muon_weight_decay": muon_wd,
            "muon_aux_weight_decay": aux_wd,
            "muon_momentum": 0.95,
            "grad_clip_norm": 1.0,
            "init_std": 0.02,
            "lr_schedule": "wsd",
            "lr_decay_frac": 0.20,
            "lr_decay_shape": decay_shape,
        }

    if preset == "full":
        muon_lr = float(trial.suggest_float("muon_lr", float(muon_lr_min), float(muon_lr_max), log=True))
        aux_lr_ratio = float(trial.suggest_float("aux_lr_ratio", float(aux_ratio_min), float(aux_ratio_max), log=True))
        aux_lr = muon_lr / aux_lr_ratio
        muon_wd = float(trial.suggest_float("muon_weight_decay", 0.0, 0.05))
        aux_wd = float(trial.suggest_float("muon_aux_weight_decay", 0.0, 0.05))
        muon_mom = float(trial.suggest_float("muon_momentum", 0.90, 0.96))
        grad_clip = float(trial.suggest_categorical("grad_clip_norm", [0.5, 1.0, 1.5]))
        init_std = float(trial.suggest_float("init_std", 0.012, 0.025, log=True))
        decay_shape = str(trial.suggest_categorical("lr_decay_shape", ["rsqrt", "cosine"]))
        return {
            "muon_lr": muon_lr,
            "learning_rate": aux_lr,
            "min_lr": 0.0,
            "muon_weight_decay": muon_wd,
            "muon_aux_weight_decay": aux_wd,
            "muon_momentum": muon_mom,
            "grad_clip_norm": grad_clip,
            "init_std": init_std,
            "lr_schedule": "wsd",
            "lr_decay_frac": 0.15,
            "lr_decay_shape": decay_shape,
        }

    raise ValueError(f"Unsupported preset {preset!r}; expected one of {VALID_PRESETS}")


def parse_extra_env(items: list[str]) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"--extra-env entry must be KEY=VALUE, got {item!r}")
        key, value = item.split("=", 1)
        key = key.strip()
        if not key:
            raise ValueError(f"--extra-env key cannot be empty in {item!r}")
        parsed[key] = value
    return parsed


def build_trial_env(
    *,
    trial_number: int,
    params: dict[str, Any],
    args: argparse.Namespace,
    trial_dir: Path,
    base_env: dict[str, str] | None = None,
) -> dict[str, str]:
    """Build isolated subprocess environment variables for one Optuna trial."""
    env = dict(os.environ if base_env is None else base_env)
    ckpt_path = trial_dir / "checkpoint.pt"
    metrics_path = trial_dir / "metrics.jsonl"

    exp_name = (
        f"t{trial_number:03d}_muon{_fmt_float(params['muon_lr'])}"
        f"_aux{_fmt_float(params['learning_rate'])}"
        f"_wd{_fmt_float(params['muon_weight_decay'])}"
    )

    trial_overrides: dict[str, str] = {
        "LONG_TRAIN": "1",
        "LONG_TRAIN_TOTAL_STEPS": str(int(args.max_steps)),
        "LONG_TRAIN_CHECKPOINT_INTERVAL": str(max(int(args.max_steps) + 1000, 999999)),
        "LONG_TRAIN_CHECKPOINT_PATH": str(ckpt_path),
        "LONG_TRAIN_METRICS_PATH": str(metrics_path),
        "LONG_TRAIN_METRICS_FSYNC_INTERVAL": "1",
        "LONG_TRAIN_SAVE_FINAL_CHECKPOINT": "0",
        "LONG_TRAIN_SAVE_ON_STOP": "0",
        "LOG_INTERVAL": str(max(1, int(args.log_interval))),
        "N_LAYER": str(int(args.n_layer)),
        "LOOP_STEPS": str(int(args.loop_steps)),
        "LOGICAL_CONTEXT_SIZE": str(int(args.logical_context_size)),
        "GRAD_ACCUM_STEPS": str(int(args.grad_accum_steps)),
        "WARMUP_STEPS": str(int(args.warmup_steps)),
        "SEED": str(int(args.seed)),
        "MUON_LR": f"{float(params['muon_lr']):.8g}",
        "LEARNING_RATE": f"{float(params['learning_rate']):.8g}",
        "MIN_LR": f"{float(params['min_lr']):.8g}",
        "MUON_WEIGHT_DECAY": f"{float(params['muon_weight_decay']):.8g}",
        "MUON_AUX_WEIGHT_DECAY": f"{float(params['muon_aux_weight_decay']):.8g}",
        "MUON_MOMENTUM": f"{float(params['muon_momentum']):.8g}",
        "GRAD_CLIP_NORM": f"{float(params['grad_clip_norm']):.8g}",
        "INIT_STD": f"{float(params['init_std']):.8g}",
        "LR_SCHEDULE": str(params["lr_schedule"]),
        "LR_DECAY_FRAC": f"{float(params['lr_decay_frac']):.8g}",
        "LR_DECAY_STEPS": "0",
        "LR_DECAY_SHAPE": str(params["lr_decay_shape"]),
    }

    if args.structured_data_path:
        trial_overrides["STRUCTURED_DATA_PATH"] = str(args.structured_data_path)
    if args.validation_path:
        trial_overrides["LONG_TRAIN_VALIDATION_PATH"] = str(args.validation_path)
        trial_overrides["LONG_TRAIN_VALIDATION_GROUPS"] = str(int(args.validation_groups))

    if args.swanlab:
        tags = ["optuna", str(args.preset), str(args.study_name)]
        if args.swanlab_tags:
            tags.extend(t.strip() for t in str(args.swanlab_tags).split(",") if t.strip())
        swanlog_dir = args.swanlab_logdir or str(Path(args.work_dir).resolve() / "swanlog")
        trial_overrides.update({
            "SWANLAB_ENABLED": "1",
            "SWANLAB_PROJECT": str(args.swanlab_project),
            "SWANLAB_EXPERIMENT_NAME": exp_name,
            "SWANLAB_MODE": str(args.swanlab_mode),
            "SWANLAB_LOGDIR": swanlog_dir,
            "SWANLAB_GROUP": str(args.study_name),
            "SWANLAB_TAGS": ",".join(dict.fromkeys(tags)),
            "SWANLAB_LOG_INTERVAL": "1",
        })
        if args.swanlab_workspace:
            trial_overrides["SWANLAB_WORKSPACE"] = str(args.swanlab_workspace)
    else:
        trial_overrides["SWANLAB_ENABLED"] = "0"

    env.update(trial_overrides)
    if getattr(args, "extra_env_dict", None):
        env.update(args.extra_env_dict)
    return env


def tail_jsonl_records(path: Path, offset: int) -> tuple[list[dict[str, Any]], int]:
    """Read newly appended complete JSONL lines from ``path`` starting at byte ``offset``."""
    if not path.exists():
        return [], offset
    records: list[dict[str, Any]] = []
    with path.open("rb") as handle:
        handle.seek(offset)
        while True:
            line = handle.readline()
            if not line:
                break
            if not line.endswith(b"\n"):
                # Incomplete write in progress; retry on next poll.
                break
            offset = handle.tell()
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped.decode("utf-8"))
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                records.append(obj)
    return records, offset


@dataclass
class DivergenceMonitor:
    """Real-time stability & divergence tracker for a single training trial."""

    warmup_steps: int = 15
    diverge_loss: float = 15.0
    diverge_ratio: float = 1.20
    grad_spike_limit: float = 20.0
    grad_spike_patience: int = 5
    regression_patience: int = 3

    initial_loss: float | None = None
    best_main_loss: float | None = None
    last_step: int = 0
    peak_grad_norm: float = 0.0
    consecutive_grad_spikes: int = 0
    consecutive_regressions: int = 0
    main_losses: list[tuple[int, float]] = field(default_factory=list)
    ema_losses: list[tuple[int, float]] = field(default_factory=list)
    val_main_loss: float | None = None
    saw_run_end: bool = False

    def observe(self, record: dict[str, Any]) -> str | None:
        """Ingest one JSONL record; return a non-None reason string on divergence."""
        event = record.get("event")
        if event == "validation":
            val = record.get("val_main_loss")
            if val is not None:
                fval = float(val)
                if not math.isfinite(fval):
                    return f"non-finite val_main_loss={val!r}"
                self.val_main_loss = fval
            return None
        if event == "run_end":
            self.saw_run_end = True
            return None
        if event != "optimizer_step":
            return None

        step = int(record.get("step", self.last_step + 1))
        self.last_step = step
        raw_main = record.get("main_loss", record.get("train_loss"))
        raw_ema = record.get("ema_loss", raw_main)
        raw_grad = record.get("grad_norm", 0.0)

        try:
            main_loss = float(raw_main)
            ema_loss = float(raw_ema)
            grad_norm = float(raw_grad) if raw_grad is not None else 0.0
        except (TypeError, ValueError):
            return f"unparseable step={step} metrics: main={raw_main!r} grad={raw_grad!r}"

        if not (math.isfinite(main_loss) and math.isfinite(ema_loss)):
            return f"non-finite loss at step={step} (main={main_loss}, ema={ema_loss})"
        if not math.isfinite(grad_norm):
            return f"non-finite grad_norm at step={step}"

        self.main_losses.append((step, main_loss))
        self.ema_losses.append((step, ema_loss))
        self.peak_grad_norm = max(self.peak_grad_norm, grad_norm)
        if self.initial_loss is None:
            self.initial_loss = main_loss
        if self.best_main_loss is None or main_loss < self.best_main_loss:
            self.best_main_loss = main_loss

        if main_loss > self.diverge_loss:
            return f"main_loss={main_loss:.4f} exceeded diverge_loss={self.diverge_loss:.2f} at step={step}"

        if self.grad_spike_limit > 0.0 and grad_norm > self.grad_spike_limit:
            self.consecutive_grad_spikes += 1
            if self.consecutive_grad_spikes >= self.grad_spike_patience:
                return (
                    f"grad_norm>{self.grad_spike_limit:.2f} for {self.consecutive_grad_spikes} "
                    f"consecutive steps (latest={grad_norm:.3f} at step={step})"
                )
        else:
            self.consecutive_grad_spikes = 0

        if step > self.warmup_steps and self.best_main_loss is not None:
            ceiling = min(
                self.best_main_loss * self.diverge_ratio,
                (self.initial_loss * self.diverge_ratio) if self.initial_loss is not None else float("inf"),
            )
            if main_loss > ceiling:
                self.consecutive_regressions += 1
                if self.consecutive_regressions >= self.regression_patience:
                    return (
                        f"main_loss={main_loss:.4f} diverged above ceiling={ceiling:.4f} "
                        f"for {self.consecutive_regressions} steps at step={step}"
                    )
            else:
                self.consecutive_regressions = 0

        return None

    def latest_intermediate(self, objective_metric: str) -> tuple[int, float] | None:
        series = self.ema_losses if objective_metric == "ema_loss" else self.main_losses
        if not series:
            return None
        return series[-1]

    def final_objective(self, objective_metric: str, tail_window: int = 5) -> tuple[float, str]:
        if objective_metric in ("auto", "val_main_loss") and self.val_main_loss is not None:
            return float(self.val_main_loss), "val_main_loss"
        if objective_metric == "val_main_loss":
            raise RuntimeError(
                "Requested objective_metric='val_main_loss' but trial produced no validation event "
                "(pass --validation-path or use --objective-metric auto/main_loss/ema_loss)."
            )
        window = max(1, int(tail_window))
        if objective_metric == "ema_loss":
            if not self.ema_losses:
                raise RuntimeError("Trial produced zero optimizer_step records")
            tail = [v for _, v in self.ema_losses[-window:]]
            return float(sum(tail) / len(tail)), f"ema_loss_tail{len(tail)}"
        if not self.main_losses:
            raise RuntimeError("Trial produced zero optimizer_step records")
        tail = [v for _, v in self.main_losses[-window:]]
        return float(sum(tail) / len(tail)), f"main_loss_tail{len(tail)}"


def _terminate_process(proc: subprocess.Popen[Any], grace_seconds: float = 15.0) -> None:
    if proc.poll() is not None:
        return
    pgid: int | None = None
    try:
        pgid = os.getpgid(proc.pid)
    except OSError:
        pgid = None
    try:
        if pgid is not None and pgid == proc.pid:
            os.killpg(pgid, signal.SIGTERM)
        else:
            proc.terminate()
    except OSError:
        return
    deadline = time.monotonic() + max(0.5, float(grace_seconds))
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return
        time.sleep(0.2)
    try:
        if pgid is not None and pgid == proc.pid:
            os.killpg(pgid, signal.SIGKILL)
        else:
            proc.kill()
    except OSError:
        pass
    try:
        proc.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        pass


def supervise_trial_process(
    *,
    cmd: list[str],
    env: dict[str, str],
    trial: Any,
    trial_dir: Path,
    monitor: DivergenceMonitor,
    objective_metric: str,
    tail_window: int,
    prune_warmup_steps: int,
    poll_interval: float,
    timeout_seconds: float,
    prune_exc_cls: type[Exception],
    cwd: Path = REPO_ROOT,
) -> tuple[float, str, dict[str, Any]]:
    """Run one trial subprocess, stream JSONL metrics to Optuna, prune on divergence/pruner."""
    trial_dir.mkdir(parents=True, exist_ok=True)
    log_path = trial_dir / "train.log"
    metrics_path = Path(env["LONG_TRAIN_METRICS_PATH"])
    if metrics_path.exists():
        metrics_path.unlink()

    start_time = time.monotonic()
    offset = 0
    reported_step = -1
    prune_reason: str | None = None

    with log_path.open("wb") as log_handle:
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            env=env,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            while True:
                records, offset = tail_jsonl_records(metrics_path, offset)
                for rec in records:
                    div_reason = monitor.observe(rec)
                    if div_reason is not None:
                        prune_reason = f"divergence: {div_reason}"
                        break
                    latest = monitor.latest_intermediate(objective_metric)
                    if latest is not None:
                        step, val = latest
                        if step > reported_step:
                            reported_step = step
                            trial.report(val, step=step)
                            if step >= prune_warmup_steps and trial.should_prune():
                                prune_reason = (
                                    f"optuna_pruner at step={step} (value={val:.4f})"
                                )
                                break
                if prune_reason is not None:
                    _terminate_process(proc)
                    break

                if timeout_seconds > 0.0 and (time.monotonic() - start_time) > timeout_seconds:
                    prune_reason = f"timeout after {timeout_seconds:.1f}s at step={monitor.last_step}"
                    _terminate_process(proc)
                    break

                if proc.poll() is not None:
                    # Drain any trailing JSONL lines flushed right before exit.
                    tail_records, offset = tail_jsonl_records(metrics_path, offset)
                    for rec in tail_records:
                        div_reason = monitor.observe(rec)
                        if div_reason is not None:
                            prune_reason = f"divergence: {div_reason}"
                            break
                    break

                time.sleep(max(0.05, float(poll_interval)))
        except KeyboardInterrupt:
            _terminate_process(proc)
            raise

    wall_seconds = time.monotonic() - start_time
    trial.set_user_attr("wall_seconds", round(wall_seconds, 2))
    trial.set_user_attr("last_step", int(monitor.last_step))
    trial.set_user_attr("peak_grad_norm", round(float(monitor.peak_grad_norm), 4))
    trial.set_user_attr("log_path", str(log_path))
    trial.set_user_attr("metrics_path", str(metrics_path))

    if prune_reason is not None:
        trial.set_user_attr("prune_reason", prune_reason)
        raise prune_exc_cls(prune_reason)

    rc = proc.returncode
    if rc != 0:
        tail_msg = ""
        try:
            tail_bytes = log_path.read_bytes()[-1200:]
            tail_msg = tail_bytes.decode("utf-8", errors="replace").strip()
        except OSError:
            pass
        trial.set_user_attr("returncode", int(rc))
        exc_cls: type[Exception] = SystemError if monitor.last_step == 0 else RuntimeError
        raise exc_cls(
            f"Trial {trial.number} exited with rc={rc} at step={monitor.last_step} (log={log_path}). Tail:\n{tail_msg}"
        )

    obj_value, used_metric = monitor.final_objective(objective_metric, tail_window=tail_window)
    trial.set_user_attr("objective_metric", used_metric)
    if monitor.val_main_loss is not None:
        trial.set_user_attr("val_main_loss", float(monitor.val_main_loss))
    stats = {
        "wall_seconds": round(wall_seconds, 2),
        "last_step": int(monitor.last_step),
        "peak_grad_norm": round(float(monitor.peak_grad_norm), 4),
        "objective_metric": used_metric,
        "objective_value": float(obj_value),
    }
    return float(obj_value), used_metric, stats


def write_study_summary(study: Any, work_dir: Path, study_name: str) -> tuple[Path, Path]:
    """Export sorted Markdown + JSON summary of all trials in ``study``."""
    work_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for t in study.trials:
        state_name = getattr(t.state, "name", str(t.state))
        rows.append({
            "trial": int(t.number),
            "state": state_name,
            "value": None if t.value is None else float(t.value),
            "params": dict(t.params),
            "resolved": dict(t.user_attrs.get("resolved_params", {})),
            "last_step": t.user_attrs.get("last_step"),
            "peak_grad_norm": t.user_attrs.get("peak_grad_norm"),
            "wall_seconds": t.user_attrs.get("wall_seconds"),
            "objective_metric": t.user_attrs.get("objective_metric"),
            "prune_reason": t.user_attrs.get("prune_reason"),
        })

    rows.sort(
        key=lambda r: (
            0 if r["state"] == "COMPLETE" else 1,
            float("inf") if r["value"] is None else r["value"],
            r["trial"],
        )
    )

    json_path = work_dir / f"{study_name}_summary.json"
    md_path = work_dir / f"{study_name}_summary.md"
    json_path.write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    lines = [
        f"# Optuna Sweep Summary: `{study_name}`",
        "",
        "| Trial | State | Objective | Metric | MUON_LR | AUX_LR | MUON_WD | AUX_WD | Steps | Peak Grad | Wall(s) | Note |",
        "|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        res = r["resolved"]
        obj_str = f"{r['value']:.5f}" if r["value"] is not None else "-"
        muon_lr = _fmt_float(res["muon_lr"]) if "muon_lr" in res else "-"
        aux_lr = _fmt_float(res["learning_rate"]) if "learning_rate" in res else "-"
        muon_wd = _fmt_float(res["muon_weight_decay"]) if "muon_weight_decay" in res else "-"
        aux_wd = _fmt_float(res["muon_aux_weight_decay"]) if "muon_aux_weight_decay" in res else "-"
        note = r["prune_reason"] or ""
        lines.append(
            f"| {r['trial']} | {r['state']} | {obj_str} | {r['objective_metric'] or '-'} | "
            f"{muon_lr} | {aux_lr} | {muon_wd} | {aux_wd} | "
            f"{r['last_step'] if r['last_step'] is not None else '-'} | "
            f"{r['peak_grad_norm'] if r['peak_grad_norm'] is not None else '-'} | "
            f"{r['wall_seconds'] if r['wall_seconds'] is not None else '-'} | {note} |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return md_path, json_path


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Optuna + SwanLab hyperparameter sweep runner for train.py",
    )
    parser.add_argument("--study-name", default="gdn2_32lx2_stage1")
    parser.add_argument("--storage", default="", help="Optuna storage URL (default: sqlite:///<work-dir>/<study-name>.db)")
    parser.add_argument("--work-dir", default="sweeps")
    parser.add_argument("--preset", choices=VALID_PRESETS, default="stage1_lr")
    parser.add_argument("--n-trials", type=int, default=8)
    parser.add_argument("--max-steps", type=int, default=60)
    parser.add_argument("--warmup-steps", type=int, default=15)
    parser.add_argument("--grad-accum-steps", type=int, default=32)
    parser.add_argument("--logical-context-size", type=int, default=32768)
    parser.add_argument("--n-layer", type=int, default=32)
    parser.add_argument("--loop-steps", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--log-interval", type=int, default=5)
    parser.add_argument("--objective-metric", choices=VALID_OBJECTIVES, default="auto")
    parser.add_argument("--tail-window", type=int, default=5)
    parser.add_argument("--pruner", choices=VALID_PRUNERS, default="hyperband")
    parser.add_argument("--prune-warmup-steps", type=int, default=20)
    parser.add_argument("--diverge-loss", type=float, default=15.0)
    parser.add_argument("--diverge-ratio", type=float, default=1.20)
    parser.add_argument("--grad-spike-limit", type=float, default=20.0)
    parser.add_argument("--grad-spike-patience", type=int, default=5)
    parser.add_argument("--poll-interval", type=float, default=2.0)
    parser.add_argument("--trial-timeout-seconds", type=float, default=0.0)
    parser.add_argument("--base-muon-lr", type=float, default=0.015)
    parser.add_argument("--base-aux-lr", type=float, default=1.5e-4)
    parser.add_argument("--base-muon-wd", type=float, default=0.02)
    parser.add_argument("--base-aux-wd", type=float, default=0.02)
    parser.add_argument("--muon-lr-min", type=float, default=6.0e-3)
    parser.add_argument("--muon-lr-max", type=float, default=4.5e-2)
    parser.add_argument("--aux-ratio-min", type=float, default=35.0)
    parser.add_argument("--aux-ratio-max", type=float, default=150.0)
    parser.add_argument("--lr-decay-frac", type=float, default=-1.0, help="Override preset WSD lr_decay_frac when >= 0")
    parser.add_argument("--tpe-startup-trials", type=int, default=4)
    parser.add_argument("--enqueue-params", action="append", default=[], help="JSON dict of Optuna params to enqueue (repeatable)")
    parser.add_argument("--enqueue-baseline", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--swanlab", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--swanlab-project", default="llm-pretrain-gdn2")
    parser.add_argument("--swanlab-mode", choices=VALID_SWANLAB_MODES, default="cloud")
    parser.add_argument("--swanlab-logdir", default="")
    parser.add_argument("--swanlab-workspace", default="")
    parser.add_argument("--swanlab-tags", default="")
    parser.add_argument("--structured-data-path", default="")
    parser.add_argument("--validation-path", default="")
    parser.add_argument("--validation-groups", type=int, default=4)
    parser.add_argument("--extra-env", action="append", default=[], help="Extra KEY=VALUE env var for train.py (repeatable)")
    parser.add_argument("--train-cmd", default="", help="Custom command overriding `python train.py` (useful for testing)")
    parser.add_argument("--print-plan", action="store_true", help="Print resolved sweep plan and exit without running trials")
    return parser


def _build_pruner(optuna_mod: Any, args: argparse.Namespace) -> Any:
    if args.pruner == "none":
        return optuna_mod.pruners.NopPruner()
    if args.pruner == "median":
        return optuna_mod.pruners.MedianPruner(
            n_startup_trials=2,
            n_warmup_steps=int(args.prune_warmup_steps),
        )
    return optuna_mod.pruners.HyperbandPruner(
        min_resource=max(1, int(args.prune_warmup_steps)),
        max_resource=max(2, int(args.max_steps)),
        reduction_factor=2,
    )


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    args.extra_env_dict = parse_extra_env(args.extra_env)

    work_dir = Path(args.work_dir).expanduser().resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    storage_url = args.storage.strip() or f"sqlite:///{work_dir / (args.study_name + '.db')}"
    cmd = shlex.split(args.train_cmd) if args.train_cmd.strip() else [sys.executable, str(REPO_ROOT / "train.py")]

    baseline_anchor = baseline_trial_params(
        preset=args.preset,
        base_muon_lr=args.base_muon_lr,
        base_aux_lr=args.base_aux_lr,
        base_muon_wd=args.base_muon_wd,
        base_aux_wd=args.base_aux_wd,
    )
    if args.print_plan:
        plan = {
            "study_name": args.study_name,
            "storage": storage_url,
            "work_dir": str(work_dir),
            "preset": args.preset,
            "n_trials": args.n_trials,
            "max_steps": args.max_steps,
            "warmup_steps": args.warmup_steps,
            "grad_accum_steps": args.grad_accum_steps,
            "approx_real_tokens_per_step": int(args.grad_accum_steps) * 16128,
            "logical_context_size": args.logical_context_size,
            "n_layer": args.n_layer,
            "loop_steps": args.loop_steps,
            "pruner": args.pruner,
            "prune_warmup_steps": args.prune_warmup_steps,
            "objective_metric": args.objective_metric,
            "swanlab_enabled": bool(args.swanlab),
            "swanlab_project": args.swanlab_project,
            "swanlab_mode": args.swanlab_mode,
            "baseline_anchor": baseline_anchor,
            "train_cmd": cmd,
        }
        print(json.dumps(plan, indent=2, ensure_ascii=False))
        return 0

    try:
        optuna = importlib.import_module("optuna")
    except Exception as exc:
        raise RuntimeError(
            "scripts/sweep_optuna.py requires 'optuna'. Install via `pip install optuna swanlab`."
        ) from exc

    if args.swanlab and args.swanlab_mode != "disabled":
        if importlib.util.find_spec("swanlab") is None:
            raise RuntimeError(
                "--swanlab is enabled but 'swanlab' is not installed. "
                "Install via `pip install swanlab` or pass --no-swanlab."
            )

    sampler = optuna.samplers.TPESampler(
        seed=int(args.seed),
        n_startup_trials=max(1, int(args.tpe_startup_trials)),
        multivariate=True,
    )
    pruner = _build_pruner(optuna, args)
    study = optuna.create_study(
        study_name=args.study_name,
        storage=storage_url,
        direction="minimize",
        sampler=sampler,
        pruner=pruner,
        load_if_exists=True,
    )
    if args.enqueue_baseline and len(study.trials) == 0:
        study.enqueue_trial(baseline_anchor, user_attrs={"is_baseline_anchor": True})
    for raw_enq in args.enqueue_params:
        parsed_enq = json.loads(raw_enq)
        if not isinstance(parsed_enq, dict):
            raise ValueError(f"--enqueue-params must decode to a JSON object, got {raw_enq!r}")
        study.enqueue_trial(parsed_enq, user_attrs={"is_manual_probe": True})

    def _objective(trial: Any) -> float:
        params = suggest_trial_params(
            trial,
            preset=args.preset,
            base_muon_lr=args.base_muon_lr,
            base_aux_lr=args.base_aux_lr,
            base_muon_wd=args.base_muon_wd,
            base_aux_wd=args.base_aux_wd,
            muon_lr_min=args.muon_lr_min,
            muon_lr_max=args.muon_lr_max,
            aux_ratio_min=args.aux_ratio_min,
            aux_ratio_max=args.aux_ratio_max,
        )
        if float(args.lr_decay_frac) >= 0.0:
            params["lr_decay_frac"] = float(args.lr_decay_frac)
        trial.set_user_attr("resolved_params", params)
        trial_dir = work_dir / args.study_name / f"trial_{trial.number:04d}"
        env = build_trial_env(
            trial_number=trial.number,
            params=params,
            args=args,
            trial_dir=trial_dir,
        )
        monitor = DivergenceMonitor(
            warmup_steps=int(args.warmup_steps),
            diverge_loss=float(args.diverge_loss),
            diverge_ratio=float(args.diverge_ratio),
            grad_spike_limit=float(args.grad_spike_limit),
            grad_spike_patience=int(args.grad_spike_patience),
        )
        print(
            f"\n🚀 [Trial {trial.number}] preset={args.preset} | "
            f"MUON_LR={params['muon_lr']:.5g} | AUX_LR={params['learning_rate']:.5g} | "
            f"MUON_WD={params['muon_weight_decay']:.4g} | AUX_WD={params['muon_aux_weight_decay']:.4g} | "
            f"dir={trial_dir}"
        )
        obj_value, used_metric, stats = supervise_trial_process(
            cmd=cmd,
            env=env,
            trial=trial,
            trial_dir=trial_dir,
            monitor=monitor,
            objective_metric=args.objective_metric,
            tail_window=int(args.tail_window),
            prune_warmup_steps=int(args.prune_warmup_steps),
            poll_interval=float(args.poll_interval),
            timeout_seconds=float(args.trial_timeout_seconds),
            prune_exc_cls=optuna.TrialPruned,
        )
        print(
            f"✅ [Trial {trial.number}] {used_metric}={obj_value:.5f} | "
            f"steps={stats['last_step']} | peak_grad={stats['peak_grad_norm']:.3f} | "
            f"wall={stats['wall_seconds']:.1f}s"
        )
        return obj_value

    def _on_trial_complete(study_ref: Any, _trial_ref: Any) -> None:
        write_study_summary(study_ref, work_dir, args.study_name)

    study.optimize(
        _objective,
        n_trials=int(args.n_trials),
        callbacks=[_on_trial_complete],
        catch=(RuntimeError,),
    )
    md_path, json_path = write_study_summary(study, work_dir, args.study_name)
    print(f"\n📊 Sweep summary saved: {md_path} ({json_path})")
    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if completed:
        best = study.best_trial
        print(
            f"🏆 Best trial #{best.number}: value={best.value:.5f} | "
            f"resolved={json.dumps(best.user_attrs.get('resolved_params', {}), sort_keys=True)}"
        )
    else:
        print("⚠️ No completed trials in study (all pruned or failed).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
