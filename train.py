#!/usr/bin/env python3
"""Main training entrypoint (GDN-2 + MLA Landmark + U-MoLT + TE FP8 SM120).

Runs stdlib-only runtime bootstrap before importing torch or GPU extensions.
"""

from __future__ import annotations

import argparse
import os as _os
from pathlib import Path


def _apply_cli_overrides() -> None:
    """Parse optional turnkey CLI flags into env vars before bootstrap/torch import."""
    parser = argparse.ArgumentParser(
        prog="train.py",
        description="GDN-2 + MLA Landmark + U-MoLT + TE FP8 SM120 trainer.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to model+stages JSON config file (e.g. configs/models/1b_1bval_128k.json; sets TRAIN_CONFIG)",
    )
    parser.add_argument(
        "--curriculum-config",
        type=str,
        default=None,
        help="Path to standalone curriculum JSON file (e.g. configs/curriculum/wsd_smooth.json; sets CURRICULUM_CONFIG)",
    )
    parser.add_argument(
        "--stage",
        type=str,
        default=None,
        help="Stage name from --config (or 'auto' for first stage; sets TRAIN_STAGE)",
    )
    parser.add_argument(
        "--preset",
        type=str,
        default=None,
        choices=(
            "250b_2m",
            "250b_4m",
            "250b_2m_s1_4k",
            "250b_2m_s2_64k",
            "250b_4m_s1_4k",
            "250b_4m_s2_64k",
            "2b_s1_4k_loop1",
            "1b_4k_umolt_scratch",
            "2b_s2_4k_umolt",
            "2b_s3_64k_umolt",
        ),
        help="Apply verified long-train preset (250B, 2B Stage-1, or U-MoLT-CT1; sets TRAIN_PRESET)",
    )
    parser.add_argument("--n-layer", type=int, default=None, help="Physical transformer blocks (sets N_LAYER)")
    parser.add_argument("--n-embd", type=int, default=None, help="Model width d_model (sets N_EMBD, e.g. 1280 or 2048)")
    parser.add_argument("--n-head", type=int, default=None, help="Attention heads (sets N_HEAD, head_dim=64)")
    parser.add_argument("--umolt", action="store_true", default=False, help="Enable U-MoLT-CT1 (arXiv:2611.34923) Loop Forcing architecture (sets UMOLT_ENABLED=1)")
    parser.add_argument("--umolt-loops", type=int, default=None, help="Number of U-MoLT training loops (sets UMOLT_NUM_LOOPS, default 2)")
    parser.add_argument("--umolt-weights", type=str, default=None, help="Comma-separated per-loop loss weights (sets UMOLT_LOOP_LOSS_WEIGHTS, default '1,2')")
    parser.add_argument("--umolt-no-detach", action="store_true", default=False, help="Backprop across loops through z^{r-1} instead of detaching feedback (sets UMOLT_DETACH_LOOP_FEEDBACK=0)")
    parser.add_argument("--block-size", type=int, default=None, help="Physical chunk model positions (sets BLOCK_SIZE, e.g. 4096 or 16384)")
    parser.add_argument("--logical-ctx", type=int, default=None, help="Total logical context model positions (sets LOGICAL_CONTEXT_SIZE, e.g. 4096 or 65536)")
    parser.add_argument("--steps", type=int, default=None, help="Optimizer steps (sets MAX_STEPS / LONG_TRAIN_TOTAL_STEPS)")
    parser.add_argument("--curriculum-total-steps", type=int, default=None, help="Anchor total steps for curriculum phase fractions across multi-stage runs (sets CURRICULUM_TOTAL_STEPS)")
    parser.add_argument("--micro-batch", type=int, default=None, help="Micro-batch size per forward pass (sets MICRO_BATCH_SIZE)")
    parser.add_argument("--grad-accum", type=int, default=None, help="Gradient accumulation micro-steps (multiple of 4 for 64K logical ctx)")
    parser.add_argument("--workers", type=int, default=None, help="DataLoader online-FIM worker processes (sets DATALOADER_NUM_WORKERS)")
    parser.add_argument("--warmup-steps", type=int, default=None, help="LR warmup steps (sets WARMUP_STEPS)")
    parser.add_argument("--fp32-grad-flush", type=str, default=None, help="Hierarchical FP32 grad flush interval ('auto', '0', or int)")
    parser.add_argument("--log-interval", type=int, default=None, help="Console log interval in optimizer steps")
    parser.add_argument("--checkpoint-interval", type=int, default=None, help="Checkpoint interval in optimizer steps")
    parser.add_argument("--checkpoint", type=str, default=None, help="Checkpoint path")
    parser.add_argument("--eval-dir", type=str, default=None, help="External EXTVAL1 directory (sets EXTERNAL_VAL_DIR)")
    parser.add_argument("--eval-interval", type=int, default=None, help="Periodic external eval interval in optimizer steps")
    parser.add_argument("--eval-max-groups", type=int, default=None, help="Optional cap on groups per axis during external eval")
    parser.add_argument("--long-train", action="store_true", default=False, help="Enable LONG_TRAIN=1 exact-resume production mode")
    parser.add_argument("--swanlab", action="store_true", default=False, help="Enable SwanLab experiment tracking")
    parser.add_argument("--seed", type=int, default=None, help="Fix random seed")
    parser.add_argument("--lr", type=float, default=None, help="Aux (Lion8bit) learning rate")
    parser.add_argument("--muon-lr", type=float, default=None, help="Muon 2D matrix learning rate")
    parser.add_argument("--muon-wd", type=float, default=None, help="Muon decoupled weight decay")
    parser.add_argument("--aux-wd", type=float, default=None, help="Aux Lion8bit 2D weight decay")
    args = parser.parse_args()

    if args.config is not None:
        _os.environ["TRAIN_CONFIG"] = args.config
    if args.curriculum_config is not None:
        _os.environ["CURRICULUM_CONFIG"] = args.curriculum_config
    if args.stage is not None:
        _os.environ["TRAIN_STAGE"] = args.stage
    if args.preset is not None:
        _os.environ["TRAIN_PRESET"] = args.preset
    if args.n_layer is not None:
        _os.environ["N_LAYER"] = str(args.n_layer)
    if args.n_embd is not None:
        _os.environ["N_EMBD"] = str(args.n_embd)
    if args.n_head is not None:
        _os.environ["N_HEAD"] = str(args.n_head)
    if args.umolt:
        _os.environ["UMOLT_ENABLED"] = "1"
        _os.environ["LOOP_STEPS"] = "1"
    if args.umolt_loops is not None:
        _os.environ["UMOLT_NUM_LOOPS"] = str(args.umolt_loops)
    if args.umolt_weights is not None:
        _os.environ["UMOLT_LOOP_LOSS_WEIGHTS"] = str(args.umolt_weights)
    if args.umolt_no_detach:
        _os.environ["UMOLT_DETACH_LOOP_FEEDBACK"] = "0"
    if args.block_size is not None:
        _os.environ["BLOCK_SIZE"] = str(args.block_size)
    if args.logical_ctx is not None:
        _os.environ["LOGICAL_CONTEXT_SIZE"] = str(args.logical_ctx)
    if args.long_train:
        _os.environ["LONG_TRAIN"] = "1"
    is_lt = _os.environ.get("LONG_TRAIN", "0") == "1"
    if args.steps is not None:
        _os.environ["LONG_TRAIN_TOTAL_STEPS" if is_lt else "MAX_STEPS"] = str(args.steps)
    if args.curriculum_total_steps is not None:
        _os.environ["CURRICULUM_TOTAL_STEPS"] = str(args.curriculum_total_steps)
    if args.micro_batch is not None:
        _os.environ["MICRO_BATCH_SIZE"] = str(args.micro_batch)
    if args.grad_accum is not None:
        _os.environ["GRAD_ACCUM_STEPS"] = str(args.grad_accum)
    if args.workers is not None:
        _os.environ["DATALOADER_NUM_WORKERS"] = str(args.workers)
    if args.warmup_steps is not None:
        _os.environ["WARMUP_STEPS"] = str(args.warmup_steps)
    if args.fp32_grad_flush is not None:
        _os.environ["FP32_GRAD_FLUSH_INTERVAL"] = str(args.fp32_grad_flush)
    if args.log_interval is not None:
        _os.environ["LOG_INTERVAL"] = str(args.log_interval)
    if args.checkpoint_interval is not None:
        _os.environ["LONG_TRAIN_CHECKPOINT_INTERVAL" if is_lt else "CHECKPOINT_INTERVAL"] = str(args.checkpoint_interval)
    if args.checkpoint is not None:
        _os.environ["LONG_TRAIN_CHECKPOINT_PATH" if is_lt else "CHECKPOINT_PATH"] = args.checkpoint
    if args.eval_dir is not None:
        _os.environ["EXTERNAL_VAL_DIR"] = args.eval_dir
    if args.eval_interval is not None:
        _os.environ["EVAL_INTERVAL"] = str(args.eval_interval)
    if args.eval_max_groups is not None:
        _os.environ["EVAL_MAX_GROUPS"] = str(args.eval_max_groups)
    if args.swanlab:
        _os.environ["SWANLAB_ENABLED"] = "1"
    if args.seed is not None:
        _os.environ["SEED"] = str(args.seed)
    if args.lr is not None:
        _os.environ["LEARNING_RATE"] = str(args.lr)
    if args.muon_lr is not None:
        _os.environ["MUON_LR"] = str(args.muon_lr)
    if args.muon_wd is not None:
        _os.environ["MUON_WEIGHT_DECAY"] = str(args.muon_wd)
    if args.aux_wd is not None:
        _os.environ["MUON_AUX_WEIGHT_DECAY"] = str(args.aux_wd)


if __name__ == "__main__":
    _apply_cli_overrides()

from speed.runtime.bootstrap import (
    is_long_train,
    prepare_runtime,
    resolve_default_tokenizer_path,
)

REPO_ROOT = prepare_runtime(Path(__file__).resolve())

import gc
import math
import os
import random
import time

import numpy as np
import torch

from speed.checkpoint import restore_rng_state
from speed.common import nvtx_range
from speed.data import load_tokenizer, open_train_stream
from speed.fp8 import (
    DynamicFP8PrecisionController,
    set_te_first_microbatch,
    set_te_is_first_fp8_module,
    te_fp8_autocast_context,
)
from speed.loss import (
    CUTCE_FUSE_MAIN_MTP,
    compute_lm_loss_eager,
    compute_main_mtp_cutce_eager,
)
from speed.model import Block, GPT, GPTConfig
from speed.optim import build_optimizer, get_lr, verify_r17_optimizer_topology
from speed.optimize import install_model_optimizations
from speed.runtime.distributed import (
    DistContext,
    allreduce_model_grads,
    allreduce_step_scalars,
    broadcast_model_params,
    cleanup_distributed,
    dist_barrier,
    extract_rank_dataset_state,
    gather_dataset_states,
    init_distributed,
)
from speed.runtime.grad_accum import HierarchicalFP32GradAccumulator
from speed.runtime.longtrain import (
    append_longtrain_metric,
    build_full_checkpoint_config,
    get_stop_signal,
    install_longtrain_signal_handlers,
    is_stop_requested,
    load_external_val_if_configured,
    log_longtrain_run_start,
    resolve_data_and_holdout,
    resume_or_warmstart,
    run_external_validation,
    run_holdout_validation,
    save_training_checkpoint,
    validate_resume_if_needed,
)
from speed.runtime.profiling import StepProfiler, StepTimingTracker
from speed.runtime.step_ops import (
    StepBoundaryGC,
    clip_and_scale_gradients,
    diagnose_nonfinite_model_state,
    log_longtrain_optimizer_step,
    log_step_interval,
    sample_memory_budget_light,
    sync_step_metric_packet,
)
from speed.runtime.tracking import (
    create_experiment_tracker,
    validate_swanlab_prerequisites,
)
from speed.runtime.validation import (
    log_post_optimization_summary,
    print_startup_summary,
    print_training_start_banner,
    select_loss_backend,
    validate_training_config,
    verify_and_log_model_stats,
    verify_model_layout_and_contract,
    verify_post_load_embedding_stats,
)
from speed.training_metrics import chunk_loss_metrics, dataset_counters


def save_checkpoint(
    model,
    optimizer,
    step,
    path="checkpoint.pt",
    dataset=None,
    checkpoint_config=None,
    *,
    dist_ctx: DistContext | None = None,
    fp8_precision_recovery_state=None,
):
    """Save a training checkpoint with repo-level code hash and runtime state."""
    ds_state = gather_dataset_states(dataset, dist_ctx) if (dist_ctx is not None and dist_ctx.enabled) else None
    if dist_ctx is None or dist_ctx.is_main:
        save_training_checkpoint(
            model,
            optimizer,
            step,
            path=path,
            dataset=(None if ds_state is not None else dataset),
            dataset_state=ds_state,
            checkpoint_config=checkpoint_config,
            repo_root=REPO_ROOT,
            fp8_precision_recovery_state=fp8_precision_recovery_state,
        )
    if dist_ctx is not None and dist_ctx.enabled:
        dist_barrier(dist_ctx)


def main():
    long_train = is_long_train()
    install_longtrain_signal_handlers()
    dist_ctx = init_distributed(device=os.environ.get("DEVICE", "cuda"))
    torch.set_float32_matmul_precision("high")
    seed_env = os.environ.get("SEED", "").strip()
    if seed_env:
        seed = int(seed_env)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if dist_ctx.is_main:
            print(f"🎲 Seed fixed: {seed}")

    # 1. Config validation & startup summary
    config = GPTConfig()
    opts = validate_training_config(config, long_train=long_train)
    if dist_ctx.is_main:
        validate_swanlab_prerequisites(config, opts)
        print_startup_summary(config, opts)

    # 2. Pure-native model construction + unified cross-package optimization install
    model = GPT(config).to(device=opts.device, dtype=opts.model_dtype)
    verify_model_layout_and_contract(model, config, opts)
    opt_summary = install_model_optimizations(
        model,
        config,
    )
    if dist_ctx.is_main:
        log_post_optimization_summary(model, config, opts, opt_summary)
    if os.environ.get("SM120_FP4_MODEL_CONSTRUCTION_ONLY", "0") == "1":
        if dist_ctx.is_main:
            print("SM120 FP4 R17 exact-full post-FP8 model-construction smoke passed")
        return

    # 3. Loss backend, optimizer, checkpoint resume / warmstart, compile & graph setup
    liger_flce_loss = select_loss_backend(config, opts.device)
    optimizer = build_optimizer(
        model,
        config,
        learning_rate=opts.learning_rate,
        weight_decay=0.0,
        allow_dynamic_inventory=True,
    )
    verify_r17_optimizer_topology(optimizer)
    if dist_ctx.is_main:
        verify_and_log_model_stats(model, config, opts)

    start_step, resume_ckpt = resume_or_warmstart(model, optimizer, config, opts.checkpoint_path)
    broadcast_model_params(model, dist_ctx)
    if dist_ctx.is_main:
        verify_post_load_embedding_stats(model)

    # 4. Tokenizer, data sources, checkpoint metadata & streaming dataloader
    tok_info = load_tokenizer(
        resolve_default_tokenizer_path(REPO_ROOT),
        vocab_size=int(config.vocab_size),
        fim_tokens={
            "prefix": config.fim_prefix_token,
            "suffix": config.fim_suffix_token,
            "middle": config.fim_middle_token,
        },
        require_fast=os.environ.get("TOKENIZER_USE_FAST", "1") == "1",
    )
    tokenizer = tok_info.tokenizer
    tokenizer_sha256 = tok_info.sha256
    data_spec = resolve_data_and_holdout(config, opts)
    external_val_suite = (
        load_external_val_if_configured(config, opts, tokenizer_sha256=tokenizer_sha256)
        if dist_ctx.is_main
        else None
    )
    checkpoint_config, data_pipeline_seed, run_data_manifest_sha256 = build_full_checkpoint_config(
        config, opts, tok_info, data_spec, repo_root=REPO_ROOT
    )
    validate_resume_if_needed(
        resume_ckpt,
        checkpoint_config,
        repo_root=REPO_ROOT,
        start_step=start_step,
        opts=opts,
        data_spec=data_spec,
    )

    use_stateless_data_pipeline = True
    data_block_size = int(getattr(config, "training_real_context_size", config.block_size))
    rank_resume_ds = (
        extract_rank_dataset_state(resume_ckpt.get("dataset"), dist_ctx)
        if resume_ckpt is not None
        else None
    )
    stream = open_train_stream(
        tokenizer,
        data_block_size,
        data_spec.sources if data_spec.raw_mode else data_spec.structured_data_path,
        raw_mode=data_spec.raw_mode,
        raw_weights=data_spec.raw_source_weights if data_spec.raw_mode else None,
        micro_batch_size=opts.micro_batch_size,
        num_workers=opts.dataloader_num_workers,
        prefetch_factor=opts.dataloader_prefetch_factor,
        pin_memory=opts.pin_memory,
        start_step=start_step,
        data_seed=data_pipeline_seed,
        tokenizer_sha256=tokenizer_sha256,
        fim_token_ids=tok_info.fim_token_ids,
        fim_loss_mode=config.fim_loss_mode,
        fim_score_eos=config.fim_score_eos,
        fim_debug_samples=config.fim_debug_samples,
        curriculum_max_steps=opts.curriculum_total_steps,
        curriculum_boundary_fracs=data_spec.curriculum_boundary_fracs,
        curriculum_phase_weights=data_spec.curriculum_phase_weights,
        curriculum_fim_ratios=data_spec.curriculum_fim_ratios,
        curriculum_transition_frac=data_spec.curriculum_transition_frac,
        curriculum_source_sampling=data_spec.curriculum_source_sampling,
        logical_continuation=opts.logical_context_enabled,
        logical_chunks=opts.logical_geometry.chunks,
        resume_state=rank_resume_ds,
        require_resume_state=bool(resume_ckpt is not None and use_stateless_data_pipeline),
        register_atexit=use_stateless_data_pipeline,
        rank=dist_ctx.rank,
        world_size=dist_ctx.world_size,
    )
    dataset = stream.dataset
    dataloader = stream.dataloader

    fp8_precision_ctrl = DynamicFP8PrecisionController(model)
    if resume_ckpt is not None:
        fp8_precision_ctrl.load_state_dict(resume_ckpt.get("fp8_precision_recovery"))
        restore_rng_state(resume_ckpt.get("rng"))
        resume_ckpt = None
        gc.collect()
    fp8_precision_ctrl.sync_for_step(step=start_step, max_steps=opts.max_steps)
    if dist_ctx.is_main:
        print(f"🛡️ SM120 FP8 Precision Recovery | {fp8_precision_ctrl.summary_str()}")
    dist_barrier(dist_ctx)

    previous_data_counters = dataset_counters(dataset) if (long_train and dist_ctx.is_main) else None
    hisa_stats = None
    if dist_ctx.is_main:
        log_longtrain_run_start(
            start_step,
            config,
            opts,
            data_spec,
            tokenizer_sha256=tokenizer_sha256,
            data_pipeline_seed=data_pipeline_seed,
            dataset=dataset,
            run_data_manifest_sha256=run_data_manifest_sha256,
            previous_data_counters=previous_data_counters,
            repo_root=REPO_ROOT,
        )

    from speed.mla.ncu_debug import is_train_ncu_mla_debug_enabled, run_train_mla_ncu_debug

    if is_train_ncu_mla_debug_enabled():
        run_train_mla_ncu_debug(
            model=model,
            dataloader=dataloader,
            config=config,
            opts=opts,
        )
        return

    # 5. Training loop state, profiling, and upfront slot-graph capture
    logical_geometry = opts.logical_geometry
    step = start_step
    micro_step = 0
    logical_train_state = None
    ema_beta = 0.95
    ema_loss = None
    train_loss_accum = None
    main_loss_accum = None
    mtp_loss_accum = None
    mtp_valid_tokens_accum = None
    valid_loss_tokens_accum = 0
    fim_valid_tokens_accum = 0
    normal_valid_tokens_accum = 0
    chunk_main_loss_accum = [None] * logical_geometry.chunks if long_train else []
    chunk_mtp_loss_accum = [None] * logical_geometry.chunks if long_train else []
    chunk_valid_tokens_accum = [0] * logical_geometry.chunks if long_train else []
    chunk_fim_tokens_accum = [0] * logical_geometry.chunks if long_train else []
    chunk_normal_tokens_accum = [0] * logical_geometry.chunks if long_train else []
    opt_steps_since_log = 0
    loss_tokens_since_log = 0
    last_log_time = time.time()
    r20_step_wall_start = last_log_time

    use_cuda = str(opts.device).startswith("cuda")
    if use_cuda:
        torch.cuda.reset_peak_memory_stats()

    optimizer.zero_grad(set_to_none=True)
    _recomp_sum = getattr(config, "recompute_plan_summary", None) or {}
    _est_peak_gib = _recomp_sum.get("est_peak_gib") if isinstance(_recomp_sum, dict) else None
    fp32_grad_accum = HierarchicalFP32GradAccumulator(
        model,
        flush_interval=opts.fp32_grad_flush_interval,
        device=opts.device,
        storage=opts.fp32_grad_accum_storage,
        est_peak_gib=_est_peak_gib,
    )
    if fp32_grad_accum.enabled and dist_ctx.is_main:
        _ga_st = fp32_grad_accum.stats()
        print(
            f"🧮 Hierarchical FP32 grad flush enabled | interval={fp32_grad_accum.flush_interval} "
            f"| storage={_ga_st['storage']} | buckets={_ga_st['bucket_count']}x{_ga_st['bucket_mb']:.0f}MiB "
            f"| pinned_host={_ga_st['pinned_host']} "
            f"| host_ram={_ga_st['host_gib']:.2f}GiB | extra_gpu_vram={_ga_st['gpu_gib']:.2f}GiB"
        )
    timing = StepTimingTracker(enabled=(os.environ.get("STEP_TIMING", "0") == "1"), device=opts.device)
    profiler = StepProfiler(opts.gradient_accumulation_steps)
    if dist_ctx.is_main:
        print_training_start_banner(config, opts, use_mtp_compile=False)
    tracker = (
        create_experiment_tracker(
            config,
            opts,
            extra_config={
                "data_pipeline_seed": data_pipeline_seed,
                "long_train": long_train,
                "world_size": dist_ctx.world_size,
            },
        )
        if dist_ctx.is_main
        else None
    )

    # 6. Main training loop (guarded by try/finally so worker pool & tracker always close cleanly)
    best_val_score = float("inf")
    last_ext_val_step = -1
    dataset_closed = False

    def _close_dataset_once() -> None:
        nonlocal dataset_closed
        if use_stateless_data_pipeline and not dataset_closed:
            dataset_closed = True
            dataset.close()

    def _maybe_save_best_external_val(ext_res: dict | None, eval_step: int) -> None:
        nonlocal best_val_score
        should_save = False
        prev_s = "inf"
        score_f = float("inf")
        metric_name = "val_macro_bpb"
        if dist_ctx.is_main and ext_res is not None and opts.save_best_checkpoint:
            score = ext_res.get("val_macro_bpb")
            if score is None or not math.isfinite(float(score)):
                score = ext_res.get("val_macro_loss")
                metric_name = "val_macro_loss"
            if score is not None and math.isfinite(float(score)):
                score_f = float(score)
                if score_f < best_val_score:
                    prev_s = f"{best_val_score:.4f}" if math.isfinite(best_val_score) else "inf"
                    best_val_score = score_f
                    should_save = True
        if dist_ctx.enabled:
            flag = torch.tensor([1 if should_save else 0], device=opts.device, dtype=torch.int32)
            torch.distributed.broadcast(flag, src=0)
            should_save = bool(flag.item())
        if should_save:
            save_checkpoint(
                model,
                optimizer,
                eval_step,
                opts.best_checkpoint_path,
                dataset=dataset,
                checkpoint_config=checkpoint_config,
                dist_ctx=dist_ctx,
                fp8_precision_recovery_state=fp8_precision_ctrl.state_dict(),
            )
            if dist_ctx.is_main:
                print(
                    f"🏆 New best external val ({metric_name}: {prev_s} -> {score_f:.4f}) "
                    f"saved -> {opts.best_checkpoint_path}"
                )

    umolt_enabled = bool(getattr(config, "umolt_enabled", False))
    umolt_num_loops = int(getattr(config, "umolt_num_loops", 2)) if umolt_enabled else 1
    umolt_detach_fb = bool(getattr(config, "umolt_detach_loop_feedback", True))
    if umolt_enabled:
        _raw_uw = tuple(float(w) for w in getattr(config, "umolt_loop_loss_weights", (1.0, 2.0)))
        _uw_sum = sum(_raw_uw)
        umolt_norm_weights = tuple(w / _uw_sum for w in _raw_uw)
    else:
        umolt_norm_weights = (1.0,)
    umolt_logical_states: list[list[object] | None] = [None] * umolt_num_loops
    umolt_loop_loss_accum: list[torch.Tensor | None] = [None] * umolt_num_loops

    step_gc = StepBoundaryGC.from_env()
    try:
        step_gc.__enter__()
        for batch in dataloader:
            if step >= opts.max_steps:
                break
            if timing.enabled and use_stateless_data_pipeline:
                timing.add("data", float(dataset.last_batch_build_seconds))

            accum_slot = micro_step % opts.gradient_accumulation_steps
            target_opt_step = step + 1
            profiler.on_microbatch_start(target_opt_step, accum_slot)
            timing_t0 = timing.now()

            if len(batch) == 2:
                X, Y = batch
                valid_count = (Y != -1).sum(dim=1)
                fim_valid_count = torch.zeros_like(valid_count)
                normal_valid_count = valid_count.clone()
            else:
                X, Y, valid_count, fim_valid_count, normal_valid_count = batch

            batch_valid_tokens = int(valid_count.sum().item())
            batch_fim_valid_tokens = int(fim_valid_count.sum().item())
            batch_normal_valid_tokens = int(normal_valid_count.sum().item())
            if batch_valid_tokens <= 0:
                if opts.logical_context_enabled and (
                    logical_train_state is not None or any(s is not None for s in umolt_logical_states)
                ):
                    print(
                        f"⚠️ Empty valid-token microbatch at step={step} slot={accum_slot}; "
                        "resetting logical_train_state to prevent cross-gap state stitching."
                    )
                    logical_train_state = None
                    umolt_logical_states = [None] * umolt_num_loops
                continue

            with nvtx_range("DATA/H2D_TRANSFER"):
                X = X.to(opts.device, non_blocking=opts.non_blocking_transfer)
                Y = Y.to(opts.device, non_blocking=opts.non_blocking_transfer)
            timing_t1 = timing.now()
            timing.add("transfer", timing_t1 - timing_t0)

            loss_weight = float(batch_valid_tokens)
            logical_chunk_slot = accum_slot % logical_geometry.chunks
            mtp_active = (
                bool(getattr(config, "mtp_enabled", False))
                and float(getattr(config, "mtp_loss_weight", 0.0)) > 0.0
            )
            mtp_w = float(getattr(config, "mtp_loss_weight", 0.0))

            set_te_first_microbatch(accum_slot == 0)

            if umolt_enabled:
                # U-MoLT-CT1 Loop Forcing (Eq. 8):
                # Keep a SINGLE microbatch-wide te_fp8_autocast_context() so DelayedScaling
                # executes exactly 1 forward and 1 backward amax reduction per microbatch (no
                # halved amax history, no 0.0 dummy entries for kv_mem_*, no 2x DDP AllReduce,
                # and no mid-backward scale mutation when UMOLT_DETACH_LOOP_FEEDBACK=0).
                if logical_chunk_slot == 0:
                    umolt_logical_states = [None] * umolt_num_loops
                prev_z = None
                joint_loss_tensor = None
                deferred_final_bwd_loss = None
                loss_detached = None
                main_loss_detached = None
                mtp_loss_detached = None
                mtp_valid_tokens = torch.zeros((), device=X.device, dtype=torch.long)

                loop_run_dec = [
                    (umolt_norm_weights[r] > 0.0) or ((r == umolt_num_loops - 1) and mtp_active)
                    for r in range(umolt_num_loops)
                ]
                first_dec_loop = next((r for r, run_d in enumerate(loop_run_dec) if run_d), -1)
                last_bwd_loop = max((r for r, run_d in enumerate(loop_run_dec) if run_d), default=-1)

                with te_fp8_autocast_context():
                    for loop_r in range(umolt_num_loops):
                        is_final_loop = (loop_r == umolt_num_loops - 1)
                        w_r = umolt_norm_weights[loop_r]
                        run_dec_r = loop_run_dec[loop_r]
                        if umolt_detach_fb:
                            # Only arm backward amax reduction on the final backward-executing loop.
                            set_te_is_first_fp8_module(loop_r == last_bwd_loop)

                        skip_bwd_detached = umolt_detach_fb and (not run_dec_r)
                        grad_ctx = torch.no_grad() if skip_bwd_detached else torch.enable_grad()
                        with grad_ctx:
                            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_cuda):
                                timing_t2 = timing.now()
                                with nvtx_range(f"TRAIN/UMOLT_LOOP_{loop_r + 1}_FORWARD"):
                                    hidden_r, z_curr, next_ls = model.forward_umolt_loop(
                                        X,
                                        loop_idx=loop_r,
                                        prev_z=prev_z,
                                        loop_state=(
                                            umolt_logical_states[loop_r]
                                            if opts.logical_context_enabled
                                            else None
                                        ),
                                        chunks_seen=(
                                            logical_chunk_slot if opts.logical_context_enabled else 0
                                        ),
                                        total_chunks=(
                                            logical_geometry.chunks if opts.logical_context_enabled else 1
                                        ),
                                        is_first_microbatch=(accum_slot == 0),
                                        run_decoder=run_dec_r,
                                        is_first_decoder_pass=(loop_r == first_dec_loop),
                                        cache_tok_emb_for_mtp=(is_final_loop and mtp_active),
                                    )
                                umolt_logical_states[loop_r] = (
                                    next_ls if opts.logical_context_enabled else None
                                )
                                timing_t3 = timing.now()
                                timing.add("forward", timing_t3 - timing_t2)

                                if not run_dec_r:
                                    # True zero-skip when w_r == 0.0 (and no MTP on this loop).
                                    model._mtp_cached_tok_emb = None
                                    loop_loss = None
                                    loop_main_loss = None
                                    loop_mtp_loss = None
                                else:
                                    assert hidden_r is not None
                                    loop_mtp_loss = hidden_r.new_zeros(())
                                    if not (mtp_active and is_final_loop):
                                        model._mtp_cached_tok_emb = None

                                    if is_final_loop and CUTCE_FUSE_MAIN_MTP and w_r > 0.0:
                                        if not mtp_active:
                                            raise RuntimeError(
                                                "CUTCE_FUSE_MAIN_MTP=1 requires enabled MTP with positive loss weight"
                                            )
                                        with nvtx_range("MTP/FORWARD"):
                                            mtp_hidden, mtp_targets, mtp_valid_tokens = model.compute_mtp_dense_targets(
                                                X, hidden_r, Y, ignore_index=-1, bos_token_id=tokenizer.bos_token_id
                                            )
                                        timing_mtp_done = timing.now()
                                        if mtp_targets.numel() == 0:
                                            raise RuntimeError("CUTCE_FUSE_MAIN_MTP=1 produced empty MTP targets")
                                        with nvtx_range("LOSS/MAIN_MTP_CUTCE"):
                                            # combined_loss = loop_main_loss + (mtp_w / w_r) * loop_mtp_loss carries the
                                            # shared-dw autograd graph; scaling by w_r gives exact w_r * main + mtp_w * mtp.
                                            combined_loss, loop_main_loss, loop_mtp_loss = compute_main_mtp_cutce_eager(
                                                model,
                                                hidden_r,
                                                Y,
                                                mtp_hidden,
                                                mtp_targets,
                                                loss_backend=config.loss_backend,
                                                liger_flce_loss=liger_flce_loss,
                                                ignore_index=-1,
                                                sanity_max=config.loss_sanity_max,
                                                mtp_loss_weight=(mtp_w / w_r),
                                            )
                                        loop_loss = w_r * combined_loss
                                        timing_t5 = timing.now()
                                        timing.add("mtp", timing_mtp_done - timing_t3)
                                        timing.add("main_loss", timing_t5 - timing_mtp_done)
                                    else:
                                        if w_r > 0.0:
                                            with nvtx_range(f"LOSS/UMOLT_LOOP_{loop_r + 1}_CE"):
                                                loop_main_loss = compute_lm_loss_eager(
                                                    model,
                                                    hidden_r,
                                                    Y,
                                                    loss_backend=config.loss_backend,
                                                    liger_flce_loss=liger_flce_loss,
                                                    ignore_index=-1,
                                                    sanity_max=config.loss_sanity_max,
                                                )
                                            timing_t4 = timing.now()
                                            timing.add("main_loss", timing_t4 - timing_t3)
                                        else:
                                            loop_main_loss = hidden_r.new_zeros(())
                                            timing_t4 = timing_t3
                                        if is_final_loop and mtp_active:
                                            with nvtx_range("MTP/FORWARD"):
                                                mtp_hidden, mtp_targets, mtp_valid_tokens = model.compute_mtp_dense_targets(
                                                    X, hidden_r, Y, ignore_index=-1, bos_token_id=tokenizer.bos_token_id
                                                )
                                            if mtp_targets.numel() > 0:
                                                with nvtx_range("MTP/CUTCE"):
                                                    mtp_loss_sum = compute_lm_loss_eager(
                                                        model,
                                                        mtp_hidden,
                                                        mtp_targets,
                                                        loss_backend=config.loss_backend,
                                                        liger_flce_loss=liger_flce_loss,
                                                        ignore_index=-1,
                                                        sanity_max=config.loss_sanity_max,
                                                        reduction="sum",
                                                    )
                                                loop_mtp_loss = mtp_loss_sum / mtp_valid_tokens.clamp_min(1).to(mtp_loss_sum.dtype)
                                        timing_t5 = timing.now()
                                        timing.add("mtp", timing_t5 - timing_t4)
                                        loop_loss = (
                                            (w_r * loop_main_loss if w_r > 0.0 else hidden_r.new_zeros(()))
                                            + ((mtp_w * loop_mtp_loss) if is_final_loop else 0.0)
                                        )

                        if loop_loss is not None and loop_main_loss is not None:
                            ld_r = loop_loss.detach().float() * loss_weight
                            md_r = (w_r * loop_main_loss.detach().float()) * loss_weight
                            raw_r = loop_main_loss.detach().float() * loss_weight
                            umolt_loop_loss_accum[loop_r] = (
                                raw_r
                                if umolt_loop_loss_accum[loop_r] is None
                                else (umolt_loop_loss_accum[loop_r] + raw_r)
                            )
                            loss_detached = ld_r if loss_detached is None else (loss_detached + ld_r)
                            main_loss_detached = md_r if main_loss_detached is None else (main_loss_detached + md_r)
                            if is_final_loop and loop_mtp_loss is not None:
                                mtp_loss_detached = loop_mtp_loss.detach().float() * loss_weight

                        if umolt_detach_fb:
                            prev_z = z_curr.detach()
                            del hidden_r, z_curr
                            if loop_loss is not None:
                                if loop_r == last_bwd_loop:
                                    # Defer final-loop backward until right after te_fp8_autocast_context()
                                    # exits so forward amax reduction runs cleanly before final backward.
                                    deferred_final_bwd_loss = loop_loss * loss_weight
                                else:
                                    timing_b0 = timing.now()
                                    with nvtx_range(f"TRAIN/UMOLT_LOOP_{loop_r + 1}_BACKWARD"):
                                        (loop_loss * loss_weight).backward()
                                    timing.add("backward", timing.now() - timing_b0)
                                del loop_loss
                        else:
                            prev_z = z_curr
                            if loop_loss is not None:
                                joint_loss_tensor = (
                                    loop_loss if joint_loss_tensor is None else (joint_loss_tensor + loop_loss)
                                )

                assert loss_detached is not None and main_loss_detached is not None
                if mtp_loss_detached is None:
                    mtp_loss_detached = torch.zeros((), device=X.device, dtype=torch.float32)

                if long_train:
                    chunk_main_loss_accum[logical_chunk_slot] = (
                        main_loss_detached
                        if chunk_main_loss_accum[logical_chunk_slot] is None
                        else chunk_main_loss_accum[logical_chunk_slot] + main_loss_detached
                    )
                    chunk_mtp_loss_accum[logical_chunk_slot] = (
                        mtp_loss_detached
                        if chunk_mtp_loss_accum[logical_chunk_slot] is None
                        else chunk_mtp_loss_accum[logical_chunk_slot] + mtp_loss_detached
                    )
                    chunk_valid_tokens_accum[logical_chunk_slot] += batch_valid_tokens
                    chunk_fim_tokens_accum[logical_chunk_slot] += batch_fim_valid_tokens
                    chunk_normal_tokens_accum[logical_chunk_slot] += batch_normal_valid_tokens

                train_loss_accum = loss_detached if train_loss_accum is None else train_loss_accum + loss_detached
                main_loss_accum = main_loss_detached if main_loss_accum is None else main_loss_accum + main_loss_detached
                mtp_loss_accum = mtp_loss_detached if mtp_loss_accum is None else mtp_loss_accum + mtp_loss_detached
                mtp_valid_detached = mtp_valid_tokens.detach()
                mtp_valid_tokens_accum = (
                    mtp_valid_detached
                    if mtp_valid_tokens_accum is None
                    else mtp_valid_tokens_accum + mtp_valid_detached
                )
                valid_loss_tokens_accum += batch_valid_tokens
                fim_valid_tokens_accum += batch_fim_valid_tokens
                normal_valid_tokens_accum += batch_normal_valid_tokens

                if umolt_detach_fb:
                    if deferred_final_bwd_loss is not None:
                        timing_b0 = timing.now()
                        with nvtx_range(f"TRAIN/UMOLT_LOOP_{last_bwd_loop + 1}_BACKWARD"):
                            deferred_final_bwd_loss.backward()
                        del deferred_final_bwd_loss
                        timing.add("backward", timing.now() - timing_b0)
                else:
                    assert joint_loss_tensor is not None
                    timing_b0 = timing.now()
                    with nvtx_range("TRAIN/UMOLT_JOINT_BACKWARD"):
                        (joint_loss_tensor * loss_weight).backward()
                    timing.add("backward", timing.now() - timing_b0)
                if opts.logical_context_enabled and logical_chunk_slot == logical_geometry.chunks - 1:
                    umolt_logical_states = [None] * umolt_num_loops
            else:
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_cuda):
                    with te_fp8_autocast_context():
                        timing_t2 = timing.now()
                        with nvtx_range("TRAIN/MODEL_FORWARD"):
                            if opts.logical_context_enabled:
                                if logical_chunk_slot == 0:
                                    logical_train_state = None
                                with nvtx_range(
                                    f"LOGICAL/CHUNK_{logical_chunk_slot + 1:02d}_OF_{logical_geometry.chunks:02d}"
                                ):
                                    hidden, logical_train_state = model.forward_logical_chunk(
                                        X,
                                        state=logical_train_state,
                                        is_first_microbatch=(accum_slot == 0),
                                    )
                            else:
                                hidden = model(X)
                        timing_t3 = timing.now()
                        timing.add("forward", timing_t3 - timing_t2)

                        mtp_loss = hidden.new_zeros(())
                        mtp_valid_tokens = torch.zeros((), device=hidden.device, dtype=torch.long)
                        if not mtp_active:
                            model._mtp_cached_tok_emb = None

                        if CUTCE_FUSE_MAIN_MTP:
                            if not mtp_active:
                                raise RuntimeError(
                                    "CUTCE_FUSE_MAIN_MTP=1 requires enabled MTP with positive loss weight"
                                )
                            with nvtx_range("MTP/FORWARD"):
                                mtp_hidden, mtp_targets, mtp_valid_tokens = model.compute_mtp_dense_targets(
                                    X, hidden, Y, ignore_index=-1, bos_token_id=tokenizer.bos_token_id
                                )
                            timing_mtp_done = timing.now()
                            if mtp_targets.numel() == 0:
                                raise RuntimeError("CUTCE_FUSE_MAIN_MTP=1 produced empty MTP targets")
                            with nvtx_range("LOSS/MAIN_MTP_CUTCE"):
                                loss, main_loss, mtp_loss = compute_main_mtp_cutce_eager(
                                    model,
                                    hidden,
                                    Y,
                                    mtp_hidden,
                                    mtp_targets,
                                    loss_backend=config.loss_backend,
                                    liger_flce_loss=liger_flce_loss,
                                    ignore_index=-1,
                                    sanity_max=config.loss_sanity_max,
                                    mtp_loss_weight=mtp_w,
                                )
                            timing_t5 = timing.now()
                            timing.add("mtp", timing_mtp_done - timing_t3)
                            timing.add("main_loss", timing_t5 - timing_mtp_done)
                        else:
                            with nvtx_range("LOSS/MAIN_CUTCE"):
                                main_loss = compute_lm_loss_eager(
                                    model,
                                    hidden,
                                    Y,
                                    loss_backend=config.loss_backend,
                                    liger_flce_loss=liger_flce_loss,
                                    ignore_index=-1,
                                    sanity_max=config.loss_sanity_max,
                                )
                            timing_t4 = timing.now()
                            timing.add("main_loss", timing_t4 - timing_t3)
                            if mtp_active:
                                with nvtx_range("MTP/FORWARD"):
                                    mtp_hidden, mtp_targets, mtp_valid_tokens = model.compute_mtp_dense_targets(
                                        X, hidden, Y, ignore_index=-1, bos_token_id=tokenizer.bos_token_id
                                    )
                                if mtp_targets.numel() > 0:
                                    with nvtx_range("MTP/CUTCE"):
                                        mtp_loss_sum = compute_lm_loss_eager(
                                            model,
                                            mtp_hidden,
                                            mtp_targets,
                                            loss_backend=config.loss_backend,
                                            liger_flce_loss=liger_flce_loss,
                                            ignore_index=-1,
                                            sanity_max=config.loss_sanity_max,
                                            reduction="sum",
                                        )
                                    mtp_loss = mtp_loss_sum / mtp_valid_tokens.clamp_min(1).to(mtp_loss_sum.dtype)
                            timing_t5 = timing.now()
                            timing.add("mtp", timing_t5 - timing_t4)
                            loss = main_loss + mtp_w * mtp_loss

                loss_detached = loss.detach().float() * loss_weight
                main_loss_detached = main_loss.detach().float() * loss_weight
                mtp_loss_detached = mtp_loss.detach().float() * loss_weight
                if long_train:
                    chunk_main_loss_accum[logical_chunk_slot] = (
                        main_loss_detached
                        if chunk_main_loss_accum[logical_chunk_slot] is None
                        else chunk_main_loss_accum[logical_chunk_slot] + main_loss_detached
                    )
                    chunk_mtp_loss_accum[logical_chunk_slot] = (
                        mtp_loss_detached
                        if chunk_mtp_loss_accum[logical_chunk_slot] is None
                        else chunk_mtp_loss_accum[logical_chunk_slot] + mtp_loss_detached
                    )
                    chunk_valid_tokens_accum[logical_chunk_slot] += batch_valid_tokens
                    chunk_fim_tokens_accum[logical_chunk_slot] += batch_fim_valid_tokens
                    chunk_normal_tokens_accum[logical_chunk_slot] += batch_normal_valid_tokens

                train_loss_accum = loss_detached if train_loss_accum is None else train_loss_accum + loss_detached
                main_loss_accum = main_loss_detached if main_loss_accum is None else main_loss_accum + main_loss_detached
                mtp_loss_accum = mtp_loss_detached if mtp_loss_accum is None else mtp_loss_accum + mtp_loss_detached
                timing_t6 = timing.now()
                timing.add("stats", timing_t6 - timing_t5)

                mtp_valid_detached = mtp_valid_tokens.detach()
                mtp_valid_tokens_accum = (
                    mtp_valid_detached
                    if mtp_valid_tokens_accum is None
                    else mtp_valid_tokens_accum + mtp_valid_detached
                )
                valid_loss_tokens_accum += batch_valid_tokens
                fim_valid_tokens_accum += batch_fim_valid_tokens
                normal_valid_tokens_accum += batch_normal_valid_tokens

                loss = loss * loss_weight
                with nvtx_range("TRAIN/BACKWARD"):
                    loss.backward()
                if opts.logical_context_enabled and logical_chunk_slot == logical_geometry.chunks - 1:
                    logical_train_state = None
                timing_t7 = timing.now()
                timing.add("backward", timing_t7 - timing_t6)

            micro_step += 1
            is_opt_boundary = (micro_step % opts.gradient_accumulation_steps == 0)
            fp32_grad_accum.on_microbatch_end(is_optimizer_boundary=is_opt_boundary)

            if is_opt_boundary:
                timing_t8 = timing.now()

                will_log_this_step = ((step + 1) % opts.log_interval == 0)
                local_valid_loss_tokens = valid_loss_tokens_accum
                if dist_ctx.enabled:
                    # Flush local accumulated FP32 grads un-normalized, SUM-reduce across ranks,
                    # then divide by the exact global valid token count (mathematically identical
                    # to single-GPU large batch even under variable FIM masking).
                    fp32_grad_accum.finalize_to_model_grads(grad_denom=1)
                    with nvtx_range("TRAIN/DDP_ALLREDUCE"):
                        allreduce_model_grads(model, dist_ctx, bucket_mb=opts.ddp_bucket_mb)
                        synced = allreduce_step_scalars(
                            dist_ctx,
                            device=opts.device,
                            train_loss_accum=train_loss_accum,
                            main_loss_accum=main_loss_accum,
                            mtp_loss_accum=mtp_loss_accum,
                            mtp_valid_tokens_accum=mtp_valid_tokens_accum,
                            valid_tokens=valid_loss_tokens_accum,
                            fim_valid_tokens=fim_valid_tokens_accum,
                            normal_valid_tokens=normal_valid_tokens_accum,
                            chunk_valid_tokens=chunk_valid_tokens_accum,
                            chunk_fim_tokens=chunk_fim_tokens_accum,
                            chunk_normal_tokens=chunk_normal_tokens_accum,
                            chunk_main_loss=chunk_main_loss_accum,
                            chunk_mtp_loss=chunk_mtp_loss_accum,
                        )
                    train_loss_accum = synced["train_loss_accum"]
                    main_loss_accum = synced["main_loss_accum"]
                    mtp_loss_accum = synced["mtp_loss_accum"]
                    mtp_valid_tokens_accum = synced["mtp_valid_tokens_accum"]
                    valid_loss_tokens_accum = synced["valid_tokens"]
                    fim_valid_tokens_accum = synced["fim_valid_tokens"]
                    normal_valid_tokens_accum = synced["normal_valid_tokens"]
                    if long_train:
                        chunk_valid_tokens_accum = synced["chunk_valid_tokens"]
                        chunk_fim_tokens_accum = synced["chunk_fim_tokens"]
                        chunk_normal_tokens_accum = synced["chunk_normal_tokens"]
                        chunk_main_loss_accum = synced["chunk_main_loss"]
                        chunk_mtp_loss_accum = synced["chunk_mtp_loss"]
                    grad_denom = max(1, valid_loss_tokens_accum)
                    pre_scaled_fp32 = False
                else:
                    grad_denom = max(1, valid_loss_tokens_accum)
                    pre_scaled_fp32 = fp32_grad_accum.finalize_to_model_grads(grad_denom=grad_denom)
                grad_norm, native_mla_grad_norm = clip_and_scale_gradients(
                    model,
                    grad_denom=(1 if pre_scaled_fp32 else grad_denom),
                    device=opts.device,
                    will_log_this_step=will_log_this_step,
                    max_grad_norm=opts.grad_clip_norm,
                )
                step_metrics = sync_step_metric_packet(
                    train_loss_accum=train_loss_accum,
                    main_loss_accum=main_loss_accum,
                    mtp_loss_accum=mtp_loss_accum,
                    mtp_valid_tokens_accum=mtp_valid_tokens_accum,
                    grad_norm=grad_norm,
                    native_mla_grad_norm=native_mla_grad_norm,
                    grad_denom=grad_denom,
                    chunk_valid_tokens_accum=chunk_valid_tokens_accum,
                    chunk_main_loss_accum=chunk_main_loss_accum,
                    chunk_mtp_loss_accum=chunk_mtp_loss_accum,
                    logical_chunks=logical_geometry.chunks,
                    optimizer=optimizer,
                    device=opts.device,
                    model=model,
                    raise_on_nonfinite=(not fp8_precision_ctrl.can_rescue_nonfinite()),
                )
                if step_metrics.get("bad_state", False):
                    rescued = fp8_precision_ctrl.handle_nonfinite_step(
                        step=step + 1,
                        train_loss=step_metrics["train_loss"],
                        grad_norm=step_metrics["grad_norm"],
                    )
                    if not rescued:
                        diag = diagnose_nonfinite_model_state(model)
                        raise RuntimeError(
                            "Non-finite training state before optimizer step: "
                            f"loss={step_metrics['train_loss']!r} grad_norm={step_metrics['grad_norm']!r}. "
                            f"Optimizer update was not applied. ({diag})"
                        )
                    if dist_ctx.is_main:
                        diag = diagnose_nonfinite_model_state(model)
                        print(
                            f"⚠️ [FP8 Recovery] Non-finite step={step + 1} skipped optimizer.step() "
                            f"and promoted -> {fp8_precision_ctrl.summary_str()} | {diag}"
                        )
                    optimizer.zero_grad(set_to_none=True)
                    fp32_grad_accum.reset()
                    train_loss_accum = main_loss_accum = mtp_loss_accum = mtp_valid_tokens_accum = None
                    valid_loss_tokens_accum = fim_valid_tokens_accum = normal_valid_tokens_accum = 0
                    if long_train:
                        chunk_main_loss_accum = [None] * logical_geometry.chunks
                        chunk_mtp_loss_accum = [None] * logical_geometry.chunks
                        chunk_valid_tokens_accum = [0] * logical_geometry.chunks
                        chunk_fim_tokens_accum = [0] * logical_geometry.chunks
                        chunk_normal_tokens_accum = [0] * logical_geometry.chunks
                    if umolt_enabled:
                        umolt_loop_loss_accum = [None] * umolt_num_loops
                    if use_cuda:
                        from speed.runtime.act_offload import get_activation_offloader

                        get_activation_offloader(opts.device).reset_pending_groups()
                    if long_train and dist_ctx.is_main:
                        previous_data_counters = dataset_counters(dataset)
                    profiler.on_microbatch_end()
                    continue

                underflow_report = fp8_precision_ctrl.sample_grad_underflow_metrics(step=step)
                timing_t9 = timing.now()
                timing.add("grad", timing_t9 - timing_t8)

                lr = get_lr(
                    step,
                    opts.max_steps,
                    learning_rate=opts.learning_rate,
                    min_lr=opts.min_lr,
                    warmup_steps=opts.warmup_steps,
                    schedule=opts.lr_schedule,
                    decay_steps=(opts.lr_decay_steps if opts.lr_decay_steps > 0 else None),
                    decay_frac=opts.lr_decay_frac,
                    decay_shape=opts.lr_decay_shape,
                    rewarmup_start_step=opts.lr_rewarmup_start_step,
                    rewarmup_steps=opts.lr_rewarmup_steps,
                )
                optimizer.set_lr_from_schedule(lr, opts.learning_rate)

                with nvtx_range("TRAIN/OPTIMIZER_MUON_LION8BIT"):
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    memory_report = sample_memory_budget_light()
                timing_t10 = timing.now()
                timing.add("optim", timing_t10 - timing_t9)

                profiler.on_optimizer_step_end(step + 1)

                step += 1
                step_gc.on_step_end(step)
                if long_train:
                    _, fim_ratios_used, curriculum_phase_used = dataset.current_weights_and_fim_ratios()
                dataset.set_train_step(step)
                opt_steps_since_log += 1

                train_loss = step_metrics["train_loss"]
                train_main_loss = step_metrics["main_loss"]
                train_mtp_loss = step_metrics["mtp_loss"]
                step_grad_norm = step_metrics["grad_norm"]
                step_mtp_valid_tokens = step_metrics["mtp_valid_tokens"]
                step_attn_grad = step_metrics["attn_grad"]
                if not math.isfinite(train_loss):
                    raise RuntimeError(f"Non-finite loss before log: {train_loss!r}")

                step_valid_loss_tokens = valid_loss_tokens_accum
                step_fim_valid_tokens = fim_valid_tokens_accum
                step_normal_valid_tokens = normal_valid_tokens_accum
                step_chunks = (
                    chunk_loss_metrics(
                        chunk_valid_tokens_accum,
                        chunk_fim_tokens_accum,
                        chunk_normal_tokens_accum,
                        step_metrics["chunk_main_losses"],
                        step_metrics["chunk_mtp_losses"],
                        step_valid_tokens=step_valid_loss_tokens,
                    )
                    if long_train
                    else None
                )

                train_loss_accum = main_loss_accum = mtp_loss_accum = mtp_valid_tokens_accum = None
                valid_loss_tokens_accum = fim_valid_tokens_accum = normal_valid_tokens_accum = 0
                if long_train:
                    chunk_main_loss_accum = [None] * logical_geometry.chunks
                    chunk_mtp_loss_accum = [None] * logical_geometry.chunks
                    chunk_valid_tokens_accum = [0] * logical_geometry.chunks
                    chunk_fim_tokens_accum = [0] * logical_geometry.chunks
                    chunk_normal_tokens_accum = [0] * logical_geometry.chunks

                loss_token_ratio = step_valid_loss_tokens / max(1, opts.tokens_per_step)
                loss_tokens_since_log += step_valid_loss_tokens
                ema_loss = train_loss if ema_loss is None else ema_beta * ema_loss + (1.0 - ema_beta) * train_loss

                prec_event = fp8_precision_ctrl.on_step_end(
                    step=step,
                    max_steps=opts.max_steps,
                    train_loss=train_loss,
                    grad_norm=step_grad_norm,
                    underflow_report=underflow_report,
                )
                if prec_event.get("transitioned") and dist_ctx.is_main:
                    print(
                        f"🛡️ [FP8 Recovery] step={step}/{opts.max_steps} "
                        f"reason={prec_event.get('reason')} | {fp8_precision_ctrl.summary_str()}"
                    )
                if (
                    fp8_precision_ctrl.enabled
                    and fp8_precision_ctrl.cfg.probe_interval > 0
                    and (step % fp8_precision_ctrl.cfg.probe_interval == 0)
                    and not fp8_precision_ctrl.anneal_locked
                ):
                    def _shadow_probe_fwd_bwd():
                        set_te_first_microbatch(True)
                        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_cuda):
                            with te_fp8_autocast_context():
                                h_p = model(X)
                                loss_p = compute_lm_loss_eager(
                                    model,
                                    h_p,
                                    Y,
                                    loss_backend=config.loss_backend,
                                    liger_flce_loss=liger_flce_loss,
                                    ignore_index=-1,
                                    sanity_max=config.loss_sanity_max,
                                )
                        loss_p.backward()

                    probe_res = fp8_precision_ctrl.run_shadow_f32_probe(
                        _shadow_probe_fwd_bwd,
                        step=step,
                    )
                    if dist_ctx.is_main:
                        print(
                            f"🔬 [FP8 Shadow Probe] step={step}/{opts.max_steps} "
                            f"cos={probe_res.global_cos_sim:.6f} rel_l2={probe_res.global_rel_l2:.4f} "
                            f"worst={probe_res.worst_module}({probe_res.worst_cos_sim:.6f}) "
                            f"action={probe_res.triggered_action or 'healthy'}"
                        )

                step_umolt_loop_losses: tuple[float, ...] | None = None
                if umolt_enabled and any(v is not None for v in umolt_loop_loss_accum):
                    if (step % opts.log_interval == 0) and dist_ctx.is_main:
                        vals_l: list[float] = []
                        denom_l = float(max(1, local_valid_loss_tokens))
                        for v in umolt_loop_loss_accum:
                            vals_l.append(float(v.item()) / denom_l if v is not None else 0.0)
                        step_umolt_loop_losses = tuple(vals_l)
                    umolt_loop_loss_accum = [None] * umolt_num_loops

                just_logged = False
                interval_metrics = None
                if step % opts.log_interval == 0:
                    if dist_ctx.is_main:
                        interval_metrics, last_log_time = log_step_interval(
                            step=step,
                            max_steps=opts.max_steps,
                            train_loss=train_loss,
                            train_main_loss=train_main_loss,
                            train_mtp_loss=train_mtp_loss,
                            ema_loss=ema_loss,
                            lr=lr,
                            step_grad_norm=step_grad_norm,
                            step_attn_grad=step_attn_grad,
                            step_valid_loss_tokens=step_valid_loss_tokens,
                            loss_token_ratio=loss_token_ratio,
                            step_mtp_valid_tokens=step_mtp_valid_tokens,
                            step_fim_valid_tokens=step_fim_valid_tokens,
                            step_normal_valid_tokens=step_normal_valid_tokens,
                            opt_steps_since_log=opt_steps_since_log,
                            loss_tokens_since_log=loss_tokens_since_log,
                            last_log_time=last_log_time,
                            tokens_per_step=opts.tokens_per_step,
                            device=opts.device,
                            dataset=dataset,
                            use_stateless_data_pipeline=use_stateless_data_pipeline,
                            dataloader_num_workers=opts.dataloader_num_workers,
                            timing_tracker=timing,
                            umolt_loop_losses=step_umolt_loop_losses,
                        )
                    else:
                        last_log_time = time.time()
                        if use_cuda:
                            torch.cuda.reset_peak_memory_stats()
                    opt_steps_since_log = 0
                    loss_tokens_since_log = 0
                    just_logged = True

                if long_train and dist_ctx.is_main:
                    previous_data_counters = log_longtrain_optimizer_step(
                        step=step,
                        max_steps=opts.max_steps,
                        config=config,
                        optimizer=optimizer,
                        lr=lr,
                        train_loss=train_loss,
                        train_main_loss=train_main_loss,
                        train_mtp_loss=train_mtp_loss,
                        ema_loss=ema_loss,
                        step_grad_norm=step_grad_norm,
                        step_attn_grad=step_attn_grad,
                        just_logged=just_logged,
                        tokens_per_step=opts.tokens_per_step,
                        step_valid_loss_tokens=step_valid_loss_tokens,
                        step_mtp_valid_tokens=step_mtp_valid_tokens,
                        step_fim_valid_tokens=step_fim_valid_tokens,
                        step_normal_valid_tokens=step_normal_valid_tokens,
                        loss_token_ratio=loss_token_ratio,
                        curriculum_phase_used=curriculum_phase_used,
                        fim_ratios_used=fim_ratios_used,
                        step_chunks=step_chunks,
                        dataset=dataset,
                        previous_data_counters=previous_data_counters,
                        hisa_stats=hisa_stats,
                        memory_report=memory_report,
                        interval_metrics=interval_metrics,
                        local_valid_loss_tokens=local_valid_loss_tokens,
                        umolt_loop_losses=step_umolt_loop_losses,
                        fp8_precision_state=fp8_precision_ctrl.swanlab_metrics(),
                        fp32_grad_flush_seconds=(
                            fp32_grad_accum.last_step_flush_seconds + fp32_grad_accum.last_step_finalize_seconds
                            if fp32_grad_accum.enabled
                            else 0.0
                        ),
                    )

                if tracker is not None:
                    tracker.log_step(
                        step=step,
                        train_loss=train_loss,
                        train_main_loss=train_main_loss,
                        train_mtp_loss=train_mtp_loss,
                        ema_loss=ema_loss,
                        lr=lr,
                        optimizer=optimizer,
                        step_grad_norm=step_grad_norm,
                        step_attn_grad=(step_attn_grad if just_logged else None),
                        loss_token_ratio=loss_token_ratio,
                        tokens_per_step=opts.tokens_per_step,
                        step_chunks=step_chunks,
                        interval_metrics=interval_metrics,
                        memory_report=memory_report,
                        extra_metrics=fp8_precision_ctrl.swanlab_metrics(),
                        force=(step == opts.max_steps),
                    )

                checkpointed_this_step = False
                should_save_ckpt = step > 0 and (
                    step % opts.checkpoint_interval == 0
                    or (long_train and opts.save_final_checkpoint and step == opts.max_steps)
                )
                if should_save_ckpt:
                    save_checkpoint(
                        model, optimizer, step, opts.checkpoint_path,
                        dataset=dataset, checkpoint_config=checkpoint_config,
                        dist_ctx=dist_ctx,
                        fp8_precision_recovery_state=fp8_precision_ctrl.state_dict(),
                    )
                    checkpointed_this_step = True
                    if just_logged and use_cuda:
                        torch.cuda.synchronize()
                        last_log_time = time.time()
                        torch.cuda.reset_peak_memory_stats()

                if (
                    bool(opts.external_val_dir)
                    and opts.eval_interval > 0
                    and step > 0
                    and step % opts.eval_interval == 0
                ):
                    ext_val = None
                    if dist_ctx.is_main and external_val_suite is not None:
                        ext_val = run_external_validation(
                            model,
                            config,
                            opts,
                            external_val_suite,
                            step=step,
                            loss_fn=compute_lm_loss_eager,
                        )
                        if tracker is not None:
                            tracker.log_validation(step=step, result=ext_val, prefix="val_ext")
                    last_ext_val_step = step
                    dist_barrier(dist_ctx)
                    _maybe_save_best_external_val(ext_val, step)
                    if use_cuda:
                        torch.cuda.synchronize()
                        torch.cuda.reset_peak_memory_stats()
                    last_log_time = time.time()
                    r20_step_wall_start = last_log_time

                stop_now = is_stop_requested()
                if dist_ctx.enabled:
                    stop_t = torch.tensor([1 if stop_now else 0], device=opts.device, dtype=torch.int32)
                    torch.distributed.all_reduce(stop_t, op=torch.distributed.ReduceOp.MAX)
                    stop_now = bool(stop_t.item())
                if stop_now:
                    save_on_stop = (
                        os.environ.get("LONG_TRAIN_SAVE_ON_STOP", "1") == "1"
                        if long_train
                        else os.environ.get("SAVE_ON_STOP", "0") == "1"
                    )
                    if save_on_stop and not checkpointed_this_step:
                        save_checkpoint(
                            model, optimizer, step, opts.checkpoint_path,
                            dataset=dataset, checkpoint_config=checkpoint_config,
                            dist_ctx=dist_ctx,
                            fp8_precision_recovery_state=fp8_precision_ctrl.state_dict(),
                        )
                    stop_sig = get_stop_signal()
                    if dist_ctx.is_main:
                        append_longtrain_metric({"event": "graceful_stop", "step": int(step), "signal": stop_sig})
                        print(
                            f"graceful stop committed at optimizer step {step}; "
                            f"signal={stop_sig} | saved_checkpoint={bool(save_on_stop)}"
                        )
                    return

                step_wall_sync = (not long_train) or os.environ.get("R22_STEP_WALL_SYNC", "0") == "1"
                if step_wall_sync:
                    if use_cuda:
                        torch.cuda.synchronize()
                    r20_step_wall_end = time.time()
                    if dist_ctx.is_main:
                        print(
                            f"R20 step wall | step={step}/{opts.max_steps} "
                            f"seconds={r20_step_wall_end - r20_step_wall_start:.6f}"
                        )
                    r20_step_wall_start = time.time()

            profiler.on_microbatch_end()

        # 7. Finalization: final checkpoint, holdout & external eval, run_end metric
        if long_train and step != opts.max_steps:
            raise RuntimeError(f"long-train data stream ended at step {step} before target {opts.max_steps}")
        if opts.save_final_checkpoint:
            save_checkpoint(
                model, optimizer, step, opts.final_checkpoint_path,
                dataset=dataset, checkpoint_config=checkpoint_config,
                dist_ctx=dist_ctx,
                fp8_precision_recovery_state=fp8_precision_ctrl.state_dict(),
            )
        elif dist_ctx.is_main:
            print("Final checkpoint skipped by SAVE_FINAL_CHECKPOINT=0 (benchmark-only mode).")

        if dist_ctx.is_main:
            val_result = run_holdout_validation(
                model,
                config,
                opts,
                data_spec,
                tokenizer=tokenizer,
                tokenizer_sha256=tokenizer_sha256,
                step=step,
                loss_fn=compute_lm_loss_eager,
            )
            if tracker is not None:
                tracker.log_validation(step=step, result=val_result)

        ext_val_final = None
        if bool(opts.external_val_dir) and last_ext_val_step != step:
            if dist_ctx.is_main and external_val_suite is not None:
                ext_val_final = run_external_validation(
                    model,
                    config,
                    opts,
                    external_val_suite,
                    step=step,
                    loss_fn=compute_lm_loss_eager,
                )
                if tracker is not None:
                    tracker.log_validation(step=step, result=ext_val_final, prefix="val_ext")
            dist_barrier(dist_ctx)
            _maybe_save_best_external_val(ext_val_final, step)

        _close_dataset_once()

        if dist_ctx.is_main:
            append_longtrain_metric({
                "event": "run_end",
                "step": int(step),
                "max_steps": int(opts.max_steps),
                "checkpoint": os.path.abspath(opts.final_checkpoint_path) if opts.save_final_checkpoint else None,
            })
        dist_barrier(dist_ctx)
    finally:
        if use_cuda:
            from speed.runtime.act_offload import get_activation_offloader

            get_activation_offloader(opts.device).reset_pending_groups()
        step_gc.__exit__(None, None, None)
        _close_dataset_once()
        if tracker is not None:
            tracker.finish()
        cleanup_distributed()


if __name__ == "__main__":
    main()
