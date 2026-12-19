#!/usr/bin/env python3
"""Main training entrypoint for Loop2-Score v1 (R29 + Sparse64K + KDA/GDN2/MLA).

Bootstrap runs first (stdlib-only) to populate fixed production defaults and
package overlays before importing torch or any GPU/operator package.
"""

from __future__ import annotations

from pathlib import Path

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
from speed.fp8 import set_te_first_microbatch, te_fp8_autocast_context
from speed.kda import (
    _install_production_kda_intra,
    assert_fla_tilelang_dispatch_once,
    audit_r20_exact_mla8_optimizer_step,
)
from speed.loop2 import (
    _loop_audit_optimizer_boundary,
    _loop_validate_fp4_cuda_once,
    activation_checkpoint,
    print_loop_graph_probe_verdict,
    record_loop_graph_probe_step,
)
from speed.loss import (
    CUTCE_FUSE_MAIN_MTP,
    compute_lm_loss_eager,
    compute_main_mtp_cutce_eager,
)
from speed.model import Block, GPT, GPTConfig
from speed.nvfp4 import (
    _use_sm120_fp4,
    audit_and_invalidate_sm120_fp4_weight_caches,
    audit_r20_mlp_checkpoint_state,
    materialize_sm120_fp4_accumulated_grads,
    prefetch_sm120_fp4_weight_caches,
    reset_sm120_fp4_accumulated_grads,
    verify_sm120_fp4_workspace_topology_once,
)
from speed.optim import build_optimizer, get_lr, verify_r17_optimizer_topology
from speed.optimize import install_model_optimizations
from speed.runtime.compile_graph import (
    capture_slot_graphs_if_enabled,
    capture_te_cuda_graph,
    replay_slot_graph,
    setup_compilation_and_graphs,
)
from speed.runtime.longtrain import (
    append_longtrain_metric,
    build_full_checkpoint_config,
    get_stop_signal,
    install_longtrain_signal_handlers,
    is_stop_requested,
    log_longtrain_run_start,
    resolve_data_and_holdout,
    resume_or_warmstart,
    run_holdout_validation,
    save_training_checkpoint,
    validate_resume_if_needed,
)
from speed.runtime.profiling import StepProfiler, StepTimingTracker
from speed.runtime.r20_audit import (
    configure_r20_exact_mla8_model,
    sample_r20_memory_budget_light,
)
from speed.runtime.step_ops import (
    clip_and_scale_gradients,
    log_longtrain_optimizer_step,
    log_step_interval,
    sync_step_metric_packet,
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


def save_checkpoint(model, optimizer, step, path="checkpoint.pt", dataset=None, checkpoint_config=None):
    """Save a training checkpoint with repo-level code hash and runtime state."""
    return save_training_checkpoint(
        model,
        optimizer,
        step,
        path=path,
        dataset=dataset,
        checkpoint_config=checkpoint_config,
        repo_root=REPO_ROOT,
    )


def main():
    long_train = is_long_train()
    install_longtrain_signal_handlers()
    torch.set_float32_matmul_precision("high")
    seed_env = os.environ.get("SEED", "").strip()
    if seed_env:
        seed = int(seed_env)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        print(f"🎲 Seed fixed: {seed}")

    # 1. Config validation & startup summary
    config = GPTConfig()
    opts = validate_training_config(config, long_train=long_train)
    print_startup_summary(config, opts)

    if int(config.loop_steps) > 1:
        _loop_validate_fp4_cuda_once(config, activation_checkpoint_fn=activation_checkpoint)
        if os.environ.get("LOOP_SELFTEST_ONLY", "0") == "1":
            print("Loop2 self-test-only run finished; no dataset or training checkpoint touched.")
            return

    # 2. Pure-native model construction + unified cross-package optimization install
    model = GPT(config).to(device=opts.device, dtype=opts.model_dtype)
    verify_model_layout_and_contract(model, config, opts)
    opt_summary = install_model_optimizations(
        model,
        config,
        post_kda_hook=configure_r20_exact_mla8_model,
    )
    log_post_optimization_summary(model, config, opts, opt_summary)
    if os.environ.get("SM120_FP4_MODEL_CONSTRUCTION_ONLY", "0") == "1":
        print("SM120 FP4 R17 exact-full post-FP8 model-construction smoke passed")
        return

    # 3. Loss backend, optimizer, checkpoint resume / warmstart, compile & graph setup
    liger_flce_loss = select_loss_backend(config, opts.device)
    optimizer = build_optimizer(
        model,
        config,
        learning_rate=opts.learning_rate,
        weight_decay=0.0,
        allow_dynamic_inventory=(opts.use_gdn2 or not _use_sm120_fp4(config)),
    )
    verify_r17_optimizer_topology(optimizer)
    verify_and_log_model_stats(model, config, opts)

    start_step, resume_ckpt = resume_or_warmstart(model, optimizer, config, opts.checkpoint_path)
    verify_post_load_embedding_stats(model)
    compiled = setup_compilation_and_graphs(model, config, opts)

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
    checkpoint_config, data_pipeline_seed, run_data_manifest_sha256 = build_full_checkpoint_config(
        config, opts, tok_info, data_spec, repo_root=REPO_ROOT
    )
    validate_resume_if_needed(resume_ckpt, checkpoint_config, repo_root=REPO_ROOT)

    use_stateless_data_pipeline = True
    data_block_size = int(getattr(config, "training_real_context_size", config.block_size))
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
        curriculum_max_steps=opts.max_steps,
        curriculum_boundary_fracs=(config.curriculum_boundary1_frac, config.curriculum_boundary2_frac),
        curriculum_fim_ratios=data_spec.curriculum_fim_ratios,
        logical_continuation=opts.logical_context_enabled,
        resume_state=resume_ckpt.get("dataset") if resume_ckpt is not None else None,
        require_resume_state=bool(resume_ckpt is not None and use_stateless_data_pipeline),
        register_atexit=use_stateless_data_pipeline,
    )
    dataset = stream.dataset
    dataloader = stream.dataloader

    if resume_ckpt is not None:
        restore_rng_state(resume_ckpt.get("rng"))
        resume_ckpt = None
        gc.collect()

    previous_data_counters = dataset_counters(dataset) if long_train else None
    hisa_stats = None
    if long_train and opts.hisa_prune_active:
        from speed.landmark.hisa_training import get_hisa_runtime_stats

        hisa_stats = get_hisa_runtime_stats
        hisa_stats(reset=True)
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

    if opts.device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    optimizer.zero_grad(set_to_none=True)
    prefetch_sm120_fp4_weight_caches(model)
    timing = StepTimingTracker(enabled=(os.environ.get("STEP_TIMING", "0") == "1"), device=opts.device)
    profiler = StepProfiler(opts.gradient_accumulation_steps)
    print_training_start_banner(config, opts, use_mtp_compile=compiled.use_mtp_compile)
    capture_slot_graphs_if_enabled(compiled, model, optimizer, config, opts)

    # 6. Main training loop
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
            continue

        with nvtx_range("DATA/H2D_TRANSFER"):
            X = X.to(opts.device, non_blocking=opts.non_blocking_transfer)
            Y = Y.to(opts.device, non_blocking=opts.non_blocking_transfer)
        timing_t1 = timing.now()
        timing.add("transfer", timing_t1 - timing_t0)

        if (
            opts.use_cuda_graph_model
            and (not compiled.cuda_graph_captured)
            and step >= 1
            and accum_slot == 0
        ):
            # Clear graph-bearing locals in main()'s frame before TE captures on its private stream.
            hidden = main_loss = mtp_loss = mtp_loss_sum = None
            mtp_hidden = loss = None
            loss_detached = main_loss_detached = mtp_loss_detached = None
            last_log_time += capture_te_cuda_graph(
                compiled, model, optimizer, config, opts, x=X, y=Y, tokenizer=tokenizer
            )

        if (
            opts.use_torch_compile
            and opts.use_compile_cudagraphs
            and hasattr(torch.compiler, "cudagraph_mark_step_begin")
        ):
            torch.compiler.cudagraph_mark_step_begin()

        set_te_first_microbatch(accum_slot == 0)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(opts.device == "cuda")):
            with te_fp8_autocast_context():
                timing_t2 = timing.now()
                with nvtx_range("TRAIN/MODEL_FORWARD"):
                    logical_chunk_slot = accum_slot % logical_geometry.chunks
                    if opts.logical_context_enabled:
                        if logical_chunk_slot == 0:
                            logical_train_state = None
                        with nvtx_range(
                            f"LOGICAL/CHUNK_{logical_chunk_slot + 1:02d}_OF_{logical_geometry.chunks:02d}"
                        ):
                            if opts.kda_slot_graph and compiled.slot_captured and accum_slot != 0:
                                hidden, logical_train_state = replay_slot_graph(
                                    compiled, logical_chunk_slot, X, logical_train_state
                                )
                            else:
                                hidden, logical_train_state = model.forward_logical_chunk(
                                    X,
                                    state=logical_train_state,
                                    is_first_microbatch=(accum_slot == 0),
                                )
                    elif (
                        opts.use_cuda_graph_model
                        and compiled.cuda_graph_captured
                        and opts.cuda_graph_cache_quantized_params
                    ):
                        hidden = compiled.model_compiled(X, is_first_microbatch=(accum_slot == 0))
                    elif opts.use_cuda_graph_model and compiled.cuda_graph_captured and accum_slot == 0:
                        hidden = compiled.model_eager_forward(X, is_first_microbatch=True)
                    else:
                        hidden = compiled.model_compiled(X)
                timing_t3 = timing.now()
                timing.add("forward", timing_t3 - timing_t2)

                mtp_loss = hidden.new_zeros(())
                mtp_valid_tokens = torch.zeros((), device=hidden.device, dtype=torch.long)
                mtp_active = (
                    bool(getattr(config, "mtp_enabled", False))
                    and float(getattr(config, "mtp_loss_weight", 0.0)) > 0.0
                )
                if not mtp_active:
                    model._mtp_cached_tok_emb = None

                replay_mtp_cutce_graph = (
                    opts.use_cuda_graph_mtp_cutce
                    and compiled.cuda_graph_captured
                    and accum_slot != 0
                )
                if replay_mtp_cutce_graph:
                    if compiled.mtp_cutce_graphed is None:
                        raise RuntimeError("MTP/CutCE CUDA graph was enabled but not captured")
                    with nvtx_range("MTP_CUTCE_GRAPH/FORWARD"):
                        loss, main_loss, mtp_loss, mtp_valid_tokens = compiled.mtp_cutce_graphed(X, hidden, Y)
                    timing_t5 = timing.now()
                    timing.add("main_loss", timing_t5 - timing_t3)
                else:
                    if CUTCE_FUSE_MAIN_MTP:
                        if not mtp_active:
                            raise RuntimeError(
                                "CUTCE_FUSE_MAIN_MTP=1 requires enabled MTP with positive loss weight"
                            )
                        with nvtx_range("MTP/FORWARD"):
                            mtp_hidden, mtp_targets, mtp_valid_tokens = compiled.mtp_forward(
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
                                mtp_loss_weight=float(getattr(config, "mtp_loss_weight", 0.0)),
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
                                mtp_hidden, mtp_targets, mtp_valid_tokens = compiled.mtp_forward(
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
                        loss = main_loss + float(getattr(config, "mtp_loss_weight", 0.0)) * mtp_loss

        loss_weight = float(batch_valid_tokens)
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
        if not opts.use_gdn2:
            assert_fla_tilelang_dispatch_once()
        timing_t7 = timing.now()
        timing.add("backward", timing_t7 - timing_t6)

        micro_step += 1

        if micro_step % opts.gradient_accumulation_steps == 0:
            timing_t8 = timing.now()
            _loop_audit_optimizer_boundary(model, opts.gradient_accumulation_steps)
            materialize_sm120_fp4_accumulated_grads(model)
            verify_sm120_fp4_workspace_topology_once(model)
            audit_r20_mlp_checkpoint_state(model)
            if not opts.use_gdn2:
                audit_r20_exact_mla8_optimizer_step()

            grad_denom = max(1, valid_loss_tokens_accum)
            will_log_this_step = ((step + 1) % opts.log_interval == 0)
            grad_norm, native_mla_grad_norm = clip_and_scale_gradients(
                model,
                grad_denom=grad_denom,
                device=opts.device,
                will_log_this_step=will_log_this_step,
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
            )
            timing_t9 = timing.now()
            timing.add("grad", timing_t9 - timing_t8)

            lr = get_lr(
                step,
                opts.max_steps,
                learning_rate=opts.learning_rate,
                min_lr=opts.min_lr,
                warmup_steps=opts.warmup_steps,
            )
            optimizer.set_lr_from_schedule(lr, opts.learning_rate)

            with nvtx_range("TRAIN/OPTIMIZER_MUON_LION8BIT"):
                optimizer.step()
                audit_and_invalidate_sm120_fp4_weight_caches(model)
                optimizer.zero_grad(set_to_none=True)
                reset_sm120_fp4_accumulated_grads(model)
                prefetch_sm120_fp4_weight_caches(model)
                record_loop_graph_probe_step(model)
                memory_report = sample_r20_memory_budget_light()
            timing_t10 = timing.now()
            timing.add("optim", timing_t10 - timing_t9)

            profiler.on_optimizer_step_end(step + 1)

            step += 1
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

            just_logged = False
            interval_metrics = None
            if step % opts.log_interval == 0:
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
                )
                opt_steps_since_log = 0
                loss_tokens_since_log = 0
                just_logged = True

            if long_train:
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
                )

            checkpointed_this_step = False
            if step > 0 and step % opts.checkpoint_interval == 0:
                save_checkpoint(
                    model, optimizer, step, opts.checkpoint_path,
                    dataset=dataset, checkpoint_config=checkpoint_config,
                )
                checkpointed_this_step = True
                if just_logged and opts.device == "cuda":
                    torch.cuda.synchronize()
                    last_log_time = time.time()
                    torch.cuda.reset_peak_memory_stats()

            if long_train and is_stop_requested():
                if not checkpointed_this_step:
                    save_checkpoint(
                        model, optimizer, step, opts.checkpoint_path,
                        dataset=dataset, checkpoint_config=checkpoint_config,
                    )
                stop_sig = get_stop_signal()
                append_longtrain_metric({"event": "graceful_stop", "step": int(step), "signal": stop_sig})
                print(
                    f"long-train graceful stop committed at optimizer step {step}; "
                    f"signal={stop_sig}"
                )
                if use_stateless_data_pipeline:
                    dataset.close()
                return

            step_wall_sync = (not long_train) or os.environ.get("R22_STEP_WALL_SYNC", "0") == "1"
            if step_wall_sync:
                if opts.device == "cuda":
                    torch.cuda.synchronize()
                r20_step_wall_end = time.time()
                print(
                    f"R20 step wall | step={step}/{opts.max_steps} "
                    f"seconds={r20_step_wall_end - r20_step_wall_start:.6f}"
                )
                r20_step_wall_start = time.time()

        profiler.on_microbatch_end()

    # 7. Finalization: probe verdict, final checkpoint, holdout eval, run_end metric
    print_loop_graph_probe_verdict()
    if long_train and step != opts.max_steps:
        raise RuntimeError(f"long-train data stream ended at step {step} before target {opts.max_steps}")
    if opts.save_final_checkpoint:
        save_checkpoint(
            model, optimizer, step, opts.final_checkpoint_path,
            dataset=dataset, checkpoint_config=checkpoint_config,
        )
    else:
        print("Final checkpoint skipped by SAVE_FINAL_CHECKPOINT=0 (benchmark-only mode).")
    if use_stateless_data_pipeline:
        dataset.close()

    run_holdout_validation(
        model,
        config,
        opts,
        data_spec,
        tokenizer=tokenizer,
        tokenizer_sha256=tokenizer_sha256,
        step=step,
        loss_fn=compute_lm_loss_eager,
    )
    append_longtrain_metric({
        "event": "run_end",
        "step": int(step),
        "max_steps": int(opts.max_steps),
        "checkpoint": os.path.abspath(opts.final_checkpoint_path) if opts.save_final_checkpoint else None,
    })


if __name__ == "__main__":
    if os.environ.get("KDA_MIXER", "gdn2").strip().lower() != "gdn2":
        print("KDA intra installed | " + repr(_install_production_kda_intra()), flush=True)
    main()
