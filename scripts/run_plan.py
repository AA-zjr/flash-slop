#!/usr/bin/env python3
"""Automatic multi-stage trainer orchestrator driven by separated model & curriculum JSON configs.

Example (dry-run validation, zero GPU):
    python3 scripts/run_plan.py --config configs/models/1b_1bval_128k.json --nproc 4 --dry-run

Example (4x RTX 5090 DDP full 3-stage 4K -> U-MoLT -> 128K run):
    python3 scripts/run_plan.py \
      --config configs/models/1b_1bval_128k.json \
      --curriculum-config configs/curriculum/wsd_smooth.json \
      --nproc 4 --checkpoint runs/1b_128k/ckpt.pt \
      --checkpoint-interval 100 --eval-dir data/external_val_1b --eval-interval 100
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys
from typing import Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from speed.data.curriculum import compute_curriculum_transition_windows
from speed.runtime.config_loader import LoadedRunPlan, load_model_plan_config


def _detect_checkpoint_step(checkpoint_path: str | None) -> int | None:
    if not checkpoint_path:
        return None
    p = Path(checkpoint_path)
    target = p if p.is_file() else (Path(f"{checkpoint_path}.prev") if Path(f"{checkpoint_path}.prev").is_file() else None)
    if target is None:
        return None
    import torch

    ckpt = torch.load(str(target), map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict) or "step" not in ckpt:
        raise RuntimeError(f"Checkpoint {target} missing integer 'step' key")
    return int(ckpt["step"])


def build_stage_command(
    plan: LoadedRunPlan,
    stage_name: str,
    *,
    nproc: int,
    checkpoint: str | None = None,
    checkpoint_interval: int | None = None,
    log_interval: int | None = None,
    eval_dir: str | None = None,
    eval_interval: int | None = None,
    eval_max_groups: int | None = None,
    workers: int | None = None,
    seed: int | None = None,
    swanlab: bool = False,
    curriculum_override: str | None = None,
    extra_train_args: Sequence[str] = (),
) -> list[str]:
    """Construct the exact single-GPU or torchrun DDP command for one plan stage."""
    if nproc > 1:
        cmd = ["torchrun", "--standalone", f"--nproc_per_node={int(nproc)}", "train.py"]
    else:
        cmd = [sys.executable, "train.py"]

    cmd.extend(["--config", str(plan.path), "--stage", stage_name, "--long-train"])
    cur_path = curriculum_override if curriculum_override else str(plan.curriculum.path)
    cmd.extend(["--curriculum-config", cur_path])
    if checkpoint:
        cmd.extend(["--checkpoint", str(checkpoint)])
    if checkpoint_interval is not None:
        cmd.extend(["--checkpoint-interval", str(int(checkpoint_interval))])
    if log_interval is not None:
        cmd.extend(["--log-interval", str(int(log_interval))])
    if eval_dir:
        cmd.extend(["--eval-dir", str(eval_dir)])
    if eval_interval is not None:
        cmd.extend(["--eval-interval", str(int(eval_interval))])
    if eval_max_groups is not None:
        cmd.extend(["--eval-max-groups", str(int(eval_max_groups))])
    if workers is not None:
        cmd.extend(["--workers", str(int(workers))])
    if seed is not None:
        cmd.extend(["--seed", str(int(seed))])
    if swanlab:
        cmd.append("--swanlab")
    cmd.extend(extra_train_args)
    return cmd


def filter_plan_stages(
    plan: LoadedRunPlan,
    *,
    from_stage: str | None = None,
    to_stage: str | None = None,
    checkpoint_step: int | None = None,
) -> list[dict]:
    """Return the ordered subset of stages still needing execution."""
    names = [st["name"] for st in plan.stages]
    start_idx = 0
    end_idx = len(plan.stages) - 1
    if from_stage:
        if from_stage not in names:
            raise RuntimeError(f"--from-stage {from_stage!r} not in {names}")
        start_idx = names.index(from_stage)
    if to_stage:
        if to_stage not in names:
            raise RuntimeError(f"--to-stage {to_stage!r} not in {names}")
        end_idx = names.index(to_stage)
    if start_idx > end_idx:
        raise RuntimeError(f"--from-stage ({from_stage}) occurs after --to-stage ({to_stage})")

    selected = [dict(st) for st in plan.stages[start_idx : end_idx + 1]]
    if checkpoint_step is not None:
        selected = [st for st in selected if int(st["end_step"]) > int(checkpoint_step)]
    return selected


def parse_stage_eval_dirs(
    raw_items: Sequence[str] | None,
    plan: LoadedRunPlan,
) -> dict[str, str]:
    """Parse repeatable ``STAGE=PATH`` overrides and fail closed on unknown stages."""
    valid_stages = {st["name"] for st in plan.stages}
    overrides: dict[str, str] = {}
    for item in raw_items or ():
        if "=" not in item:
            raise RuntimeError(f"--stage-eval-dir must use STAGE=PATH format, got {item!r}")
        sname, path = item.split("=", 1)
        sname = sname.strip()
        path = path.strip()
        if sname not in valid_stages:
            raise RuntimeError(
                f"--stage-eval-dir stage {sname!r} not in plan stages {sorted(valid_stages)}"
            )
        if not path:
            raise RuntimeError(f"--stage-eval-dir path for stage {sname!r} cannot be empty")
        overrides[sname] = path
    return overrides


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="run_plan.py",
        description="Execute or dry-run a validated multi-stage Flash Slop training plan.",
    )
    parser.add_argument("--config", type=str, required=True, help="Model+stages plan JSON path")
    parser.add_argument(
        "--curriculum-config",
        type=str,
        default=None,
        help="Optional override curriculum JSON path (overrides curriculum_config inside --config)",
    )
    parser.add_argument("--nproc", type=int, default=1, help="Number of GPUs per node (>1 uses torchrun)")
    parser.add_argument("--checkpoint", type=str, default=None, help="Shared long-train checkpoint path")
    parser.add_argument("--checkpoint-interval", type=int, default=None, help="Checkpoint interval (steps)")
    parser.add_argument("--log-interval", type=int, default=None, help="Log interval (steps)")
    parser.add_argument("--eval-dir", type=str, default=None, help="External EXTVAL1 directory")
    parser.add_argument(
        "--stage-eval-dir",
        action="append",
        default=None,
        metavar="STAGE=PATH",
        help="Optional per-stage EXTVAL1 override (repeatable, e.g. s3_128k_umolt=data/extval_128k)",
    )
    parser.add_argument("--eval-interval", type=int, default=None, help="External eval interval (steps)")
    parser.add_argument("--eval-max-groups", type=int, default=None, help="Cap eval groups per axis")
    parser.add_argument("--workers", type=int, default=None, help="SBSTRUCT1 worker processes")
    parser.add_argument("--seed", type=int, default=None, help="Random seed")
    parser.add_argument("--swanlab", action="store_true", default=False, help="Enable SwanLab tracking")
    parser.add_argument("--from-stage", type=str, default=None, help="Start at this stage name")
    parser.add_argument("--to-stage", type=str, default=None, help="Stop after this stage name")
    parser.add_argument(
        "--checkpoint-step",
        type=int,
        default=None,
        help="Override detected checkpoint step (useful for dry-run resume simulation)",
    )
    parser.add_argument("--dry-run", action="store_true", default=False, help="Validate plan and print commands only")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.nproc < 1:
        raise RuntimeError(f"--nproc must be >= 1, got {args.nproc!r}")

    plan = load_model_plan_config(
        args.config,
        curriculum_override_path=args.curriculum_config,
        repo_root=REPO_ROOT,
    )
    stage_eval_dirs = parse_stage_eval_dirs(args.stage_eval_dir, plan)
    ckpt_step = (
        int(args.checkpoint_step)
        if args.checkpoint_step is not None
        else _detect_checkpoint_step(args.checkpoint)
    )
    stages = filter_plan_stages(
        plan,
        from_stage=args.from_stage,
        to_stage=args.to_stage,
        checkpoint_step=ckpt_step,
    )

    wins = compute_curriculum_transition_windows(
        plan.curriculum.boundary_fracs, plan.curriculum.transition_frac
    )
    win_str = ", ".join(
        f"[{int(round(lo * plan.curriculum_total_steps))}..{int(round(hi * plan.curriculum_total_steps))}]"
        for lo, hi in wins
    )
    print(
        f"Plan: {plan.name} | model={plan.model.get('n_layer')}L d={plan.model.get('n_embd')} H={plan.model.get('n_head')} | "
        f"total_steps={plan.curriculum_total_steps} | nproc={args.nproc}"
    )
    print(
        f"Curriculum: {plan.curriculum.name} ({plan.curriculum.path.name}) | "
        f"ramp_windows={win_str or 'none'} | margin={plan.curriculum.structural_margin_frac:.2f}"
    )
    if ckpt_step is not None:
        print(f"Resume state: detected checkpoint step={ckpt_step}")

    if not stages:
        print("All selected stages are already complete. Nothing to run.")
        return 0

    for st in stages:
        ga = int(st["grad_accum_steps"])
        if ga % args.nproc != 0:
            raise RuntimeError(
                f"Stage {st['name']} grad_accum_steps={ga} must be divisible by --nproc={args.nproc}"
            )
        chunks = int(st["logical_context_size"]) // int(st["block_size"])
        local_ga = ga // args.nproc
        if chunks > 1 and (local_ga % chunks) != 0:
            raise RuntimeError(
                f"Stage {st['name']} per-rank grad_accum={local_ga} (global={ga}/nproc={args.nproc}) "
                f"must be divisible by logical_chunks={chunks}"
            )

    prev_end = 0
    for st in plan.stages:
        if st["name"] == stages[0]["name"]:
            break
        prev_end = int(st["end_step"])

    for st in stages:
        eff_eval_dir = stage_eval_dirs.get(st["name"], st.get("eval_dir") or args.eval_dir)
        cmd = build_stage_command(
            plan,
            st["name"],
            nproc=args.nproc,
            checkpoint=args.checkpoint,
            checkpoint_interval=args.checkpoint_interval,
            log_interval=args.log_interval,
            eval_dir=eff_eval_dir,
            eval_interval=args.eval_interval,
            eval_max_groups=args.eval_max_groups,
            workers=args.workers,
            seed=args.seed,
            swanlab=args.swanlab,
            curriculum_override=args.curriculum_config,
        )
        mode_tag = "U-MoLT-2L" if st["umolt_enabled"] else "Linear-1L"
        eval_tag = f" | eval={eff_eval_dir}" if eff_eval_dir else ""
        print(
            f"  Stage {st['name']}: steps {prev_end}->{st['end_step']} | "
            f"ctx={st['logical_context_size'] // 1024}K (chunk={st['block_size'] // 1024}K) | "
            f"{mode_tag} | B={st['micro_batch_size']} GA={st['grad_accum_steps']}{eval_tag}"
        )
        print("    CMD:", " ".join(shlex.quote(x) for x in cmd))
        prev_end = int(st["end_step"])
        if not args.dry_run:
            env = dict(os.environ)
            res = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env)
            if res.returncode != 0:
                return int(res.returncode)

    if args.dry_run:
        print("Dry-run validation PASS (all stages & structural/data isolation checks green).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
