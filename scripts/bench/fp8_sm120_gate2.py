#!/usr/bin/env python3
"""Gate 2 real-data BF16-referenced differential parity & cuobjdump check for SM120 FP8 GEMM.

Replicates exact ``train.py`` loss scaling (``(loss * valid_tokens).backward()`` followed by
``clip_and_scale_gradients(..., grad_denom=valid_tokens_accum)``) on real SBSTRUCT1 tokens so
Step-0 upstream gradients match production O(1) scale instead of underflowing E4M3.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _check_cuobjdump(so_path: str, label: str) -> dict[str, Any]:
    proc = subprocess.run(
        ["cuobjdump", "-res-usage", so_path],
        check=True,
        capture_output=True,
        text=True,
    )
    kernels: list[dict[str, Any]] = []
    cur_name: str | None = None
    for line in proc.stdout.splitlines():
        m_fn = re.search(r"Function\s+(\S+)\s*:", line)
        if m_fn:
            cur_name = m_fn.group(1)
            continue
        m_res = re.search(
            r"REG:(\d+)\s+STACK:(\d+)\s+SHARED:(\d+)\s+LOCAL:(\d+)",
            line,
        )
        if m_res and cur_name is not None:
            kernels.append(
                {
                    "name": cur_name,
                    "reg": int(m_res.group(1)),
                    "stack": int(m_res.group(2)),
                    "shared": int(m_res.group(3)),
                    "local": int(m_res.group(4)),
                }
            )
            cur_name = None
    max_stack = max((k["stack"] for k in kernels), default=-1)
    max_local = max((k["local"] for k in kernels), default=-1)
    max_reg = max((k["reg"] for k in kernels), default=-1)
    if not kernels or max_stack != 0 or max_local != 0:
        raise RuntimeError(
            f"[{label}] cuobjdump spill check FAILED: num_kernels={len(kernels)}, "
            f"max_stack={max_stack}, max_local={max_local}"
        )
    return {
        "label": label,
        "so_path": so_path,
        "num_kernels": len(kernels),
        "max_reg": max_reg,
        "max_stack": max_stack,
        "max_local": max_local,
    }


def _load_real_batches(
    *,
    steps: int,
    real_T: int,
    vocab_size: int,
    fim_loss_mode: str,
    fim_score_eos: bool,
) -> tuple[list[list[tuple[Any, Any, int]]], int | None]:
    import torch
    from speed.data import load_tokenizer, open_train_stream
    from speed.runtime.bootstrap import (
        resolve_default_structured_data_path,
        resolve_default_tokenizer_path,
    )

    tok_path = Path(resolve_default_tokenizer_path(REPO_ROOT))
    data_path = Path(resolve_default_structured_data_path(REPO_ROOT))
    tok_bundle = load_tokenizer(tok_path, vocab_size=int(vocab_size), require_fast=True)
    bos_token_id = int(tok_bundle.tokenizer.bos_token_id)
    stream = open_train_stream(
        tok_bundle.tokenizer,
        real_T,
        str(data_path),
        raw_mode=False,
        micro_batch_size=1,
        num_workers=2,
        prefetch_factor=2,
        pin_memory=False,
        start_step=0,
        data_seed=42,
        tokenizer_sha256=tok_bundle.sha256,
        fim_token_ids=tok_bundle.fim_token_ids,
        fim_loss_mode=fim_loss_mode,
        fim_score_eos=fim_score_eos,
        logical_continuation=True,
        register_atexit=False,
    )
    batches: list[list[tuple[torch.Tensor, torch.Tensor, int]]] = []
    try:
        it = iter(stream)
        for _ in range(steps):
            step_chunks: list[tuple[torch.Tensor, torch.Tensor, int]] = []
            for _c in range(2):
                bx, by, bvalid, _, _ = next(it)
                n_val = max(1, int(bvalid.sum().item()))
                step_chunks.append((bx.clone().contiguous(), by.clone().contiguous(), n_val))
            batches.append(step_chunks)
    finally:
        stream.close()
    return batches, bos_token_id


def _run_mini_train(
    *,
    label: str,
    precision: str,
    env_overrides: dict[str, str],
    steps: int,
    n_layer: int,
    seq_len: int,
    seed: int,
    batches: list[list[tuple[Any, Any, int]]],
    bos_token_id: int | None,
) -> dict[str, Any]:
    import contextlib
    import torch
    from scripts.bench.e2e import _build_e2e_config
    from scripts.bench.hardware import _lookup_gpu_spec
    from speed.fp8 import (
        get_sm120_fp8_gemm_stats,
        get_wave23_fp8_stats,
        reset_fp8_runtime_state,
        te_fp8_autocast_context,
    )
    from speed.gdn2.cuda_kernels import get_gdn2_cuda_stats
    from speed.loss.linear_ce import (
        compute_lm_loss_eager,
        compute_main_mtp_cutce_eager,
        reset_loss_backend_state,
    )
    from speed.mla.fused_pipeline import get_wave24_mla_stats
    from speed.model.gpt import GPT
    from speed.optimize import install_model_optimizations
    from speed.runtime.step_ops import clip_and_scale_gradients

    saved_env: dict[str, str | None] = {}
    for k, v in env_overrides.items():
        saved_env[k] = os.environ.get(k)
        os.environ[k] = v

    try:
        reset_fp8_runtime_state()
        reset_loss_backend_state()
        get_sm120_fp8_gemm_stats(reset=True)
        get_gdn2_cuda_stats(reset=True)
        get_wave23_fp8_stats(reset=True)
        get_wave24_mla_stats(reset=True)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

        props = torch.cuda.get_device_properties(0)
        gpu_spec = _lookup_gpu_spec(
            props.name,
            int(props.major),
            int(props.minor),
            int(props.multi_processor_count),
            float(props.total_memory) / (1024.0 ** 3),
        )
        cfg, _meta = _build_e2e_config(
            gpu=gpu_spec,
            mixer="gdn2",
            n_layer=n_layer,
            n_embd=1280,
            n_head=20,
            batch_size=1,
            seq_len=seq_len,
            logical_chunks=2,
            loop_steps=2,
            checkpoint_mode="block",
            precision=precision,
            mtp_enabled=True,
            block_size=64,
            block_top_m=32,
            hisa_top_k=0,
            route_tile=64,
            gdn2_fuse_in_norm=False,
            use_te=True,
            use_flash=True,
            use_cutce=False,
            use_liger=False,
            muon_offload_cpu=False,
        )

        model = GPT(cfg).to(device="cuda", dtype=torch.bfloat16)
        for m in model.modules():
            if hasattr(m, "A_log") and torch.is_tensor(m.A_log):
                m.A_log.data = m.A_log.data.float()
            if hasattr(m, "dt_bias") and torch.is_tensor(m.dt_bias):
                m.dt_bias.data = m.dt_bias.data.float()

        install_summary = install_model_optimizations(model, cfg)
        model.train()
        opt = torch.optim.AdamW(
            model.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.01, fused=True
        )
        fp8_ctx_factory = te_fp8_autocast_context if cfg.fp8_enabled else contextlib.nullcontext

        losses: list[float] = []
        grad_norms: list[float] = []
        nonfinite_grads = 0
        t0 = time.perf_counter()

        for step in range(steps):
            opt.zero_grad(set_to_none=True)
            logical_state = None
            loss_num = 0.0
            valid_accum = 0
            for c_idx in range(2):
                bx, by, n_val = batches[step][c_idx]
                x = bx.to("cuda", non_blocking=True)
                y = by.to("cuda", non_blocking=True)
                with fp8_ctx_factory():
                    hidden, logical_state = model.forward_logical_chunk(
                        x, state=logical_state, is_first_microbatch=(c_idx == 0)
                    )
                    mtp_hidden, mtp_targets, _mtp_valid = (None, None, None)
                    if cfg.mtp_enabled and getattr(model, "mtp_modules", None):
                        mtp_hidden, mtp_targets, _mtp_valid = model.compute_mtp_dense_targets(
                            x, hidden, y, ignore_index=-1, bos_token_id=bos_token_id
                        )
                if mtp_hidden is not None and mtp_targets is not None and mtp_targets.numel() > 0:
                    loss, _main_l, _mtp_l = compute_main_mtp_cutce_eager(
                        model,
                        hidden,
                        y,
                        mtp_hidden,
                        mtp_targets,
                        loss_backend=cfg.loss_backend,
                        ignore_index=-1,
                        sanity_max=cfg.loss_sanity_max,
                        mtp_loss_weight=float(cfg.mtp_loss_weight),
                    )
                else:
                    loss = compute_lm_loss_eager(
                        model,
                        hidden,
                        y,
                        loss_backend=cfg.loss_backend,
                        liger_flce_loss=None,
                        ignore_index=-1,
                        sanity_max=cfg.loss_sanity_max,
                    )
                if not torch.isfinite(loss):
                    raise RuntimeError(f"[{label}] step {step} chunk {c_idx}: non-finite loss={loss.item()}")
                # Exact train.py scaling: sum-scale before backward, divide by valid_accum after!
                loss_num += float(loss.detach().float().item()) * float(n_val)
                valid_accum += int(n_val)
                (loss * float(n_val)).backward()
            logical_state = None

            for p in model.parameters():
                if p.grad is not None and not torch.isfinite(p.grad).all():
                    nonfinite_grads += 1
            gnorm_t, _ = clip_and_scale_gradients(
                model,
                grad_denom=max(1, valid_accum),
                device="cuda",
                will_log_this_step=True,
                max_grad_norm=1.0,
            )
            gnorm = float(gnorm_t.item()) if torch.is_tensor(gnorm_t) else float(gnorm_t)
            opt.step()
            losses.append(loss_num / float(max(1, valid_accum)))
            grad_norms.append(gnorm)

        torch.cuda.synchronize()
        elapsed_s = time.perf_counter() - t0
        fp8_cov = (install_summary.get("fp8") or {}).get("coverage") or {}
        return {
            "label": label,
            "precision": precision,
            "env": env_overrides,
            "elapsed_s": round(elapsed_s, 3),
            "losses": [round(v, 6) for v in losses],
            "grad_norms": [round(v, 4) for v in grad_norms],
            "nonfinite_grads": nonfinite_grads,
            "fp8_hidden_2d_pct": round(float(fp8_cov.get("active_fp8_hidden_2d_pct", 0.0)), 2),
            "sm120_fp8_gemm_stats": get_sm120_fp8_gemm_stats(reset=False),
            "gdn2_cuda_conv_bwd_fp8_hits": int(get_gdn2_cuda_stats(reset=False).get("conv_bwd_e5m2_hits", 0)),
            "wave23_dqkv_fp8_hits": int(get_wave23_fp8_stats(reset=False).get("gdn2_dqkv_fp8_e5m2_hits", 0)),
            "wave24_padded_qkv_a_hits": int(get_wave24_mla_stats(reset=False).get("padded_qkv_a_hits", 0)),
        }
    finally:
        for k, prev in saved_env.items():
            if prev is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = prev
        reset_fp8_runtime_state()
        gc.collect()
        torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description="Gate 2 real-data BF16-referenced TE v2.10 FP8 parity")
    parser.add_argument("--steps", type=int, default=15)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rebuild", action="store_true", default=False)
    parser.add_argument("--batches-pt", type=str, default="")
    parser.add_argument("--dump-batches-pt", type=str, default="")
    parser.add_argument("--out", type=str, default="")
    args = parser.parse_args()

    from speed.runtime.bootstrap import apply_production_defaults

    apply_production_defaults()

    import torch
    from scripts.bench.e2e import _build_e2e_config
    from scripts.bench.hardware import _lookup_gpu_spec

    if args.dump_batches_pt:
        gpu_spec = _lookup_gpu_spec("RTX 5090", 12, 0, 170, 32.0)
        probe_cfg, _ = _build_e2e_config(
            gpu=gpu_spec, mixer="gdn2", n_layer=args.layers, n_embd=1280, n_head=20,
            batch_size=1, seq_len=args.seq_len, logical_chunks=2, loop_steps=2,
            checkpoint_mode="block", precision="bf16", mtp_enabled=True,
            block_size=64, block_top_m=32, hisa_top_k=0, route_tile=64,
            gdn2_fuse_in_norm=False, use_te=True, use_flash=True, use_cutce=False,
            use_liger=False, muon_offload_cpu=False,
        )
        batches, bos_token_id = _load_real_batches(
            steps=args.steps,
            real_T=int(probe_cfg.training_real_context_size),
            vocab_size=int(probe_cfg.vocab_size),
            fim_loss_mode=str(probe_cfg.fim_loss_mode),
            fim_score_eos=bool(probe_cfg.fim_score_eos),
        )
        dump_p = Path(args.dump_batches_pt)
        dump_p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "source": "real_sbstruct1",
                "steps": int(args.steps),
                "real_T": int(probe_cfg.training_real_context_size),
                "bos_token_id": bos_token_id,
                "batches": batches,
            },
            dump_p,
        )
        print(
            f"[Gate2] Dumped {len(batches)} real SBSTRUCT1 steps "
            f"(2 chunks x real_T={probe_cfg.training_real_context_size}, bos={bos_token_id}) -> {dump_p}"
        )
        return

    if not args.out:
        raise SystemExit("--out is required unless --dump-batches-pt is specified")

    from speed.fp8.sm120_gemm import get_fp8_sm120_lib_path, load_fp8_sm120_ext
    from speed.gdn2.cuda_kernels import _EXT_LOADER as _GDN2_EXT_LOADER, load_gdn2_cuda_ext

    t_b0 = time.perf_counter()
    load_fp8_sm120_ext(force_rebuild=args.rebuild)
    gdn2_ext = load_gdn2_cuda_ext(force_rebuild=args.rebuild)
    build_s = time.perf_counter() - t_b0

    fp8_so = get_fp8_sm120_lib_path()
    gdn2_so = getattr(gdn2_ext, "__file__", None) or _GDN2_EXT_LOADER.lib_path
    assert fp8_so is not None and gdn2_so is not None
    cuobj_fp8 = _check_cuobjdump(fp8_so, "fp8_sm120_gemm")
    cuobj_gdn2 = _check_cuobjdump(gdn2_so, "gdn2_cuda")
    print(
        f"[Gate2] Build={build_s:.2f}s | fp8_sm120_gemm: {cuobj_fp8['num_kernels']}k "
        f"max_reg={cuobj_fp8['max_reg']} STACK={cuobj_fp8['max_stack']} LOCAL={cuobj_fp8['max_local']} | "
        f"gdn2_cuda: {cuobj_gdn2['num_kernels']}k max_reg={cuobj_gdn2['max_reg']} "
        f"STACK={cuobj_gdn2['max_stack']} LOCAL={cuobj_gdn2['max_local']}"
    )

    if args.batches_pt:
        payload = torch.load(args.batches_pt, map_location="cpu", weights_only=False)
        batches = payload["batches"][: args.steps]
        bos_token_id = payload.get("bos_token_id", None)
        data_source = str(payload.get("source", "pt_fixture"))
        real_T = int(payload.get("real_T", args.seq_len))
        print(
            f"[Gate2] Loaded {len(batches)} pre-extracted {data_source} steps "
            f"(2 chunks x real_T={real_T}, bos={bos_token_id}) from {args.batches_pt}."
        )
    else:
        # Probe exact real_T and load real SBSTRUCT1 stream batches once for all runs
        props = torch.cuda.get_device_properties(0)
        gpu_spec = _lookup_gpu_spec(
            props.name, int(props.major), int(props.minor),
            int(props.multi_processor_count), float(props.total_memory) / (1024.0 ** 3),
        )
        probe_cfg, _ = _build_e2e_config(
            gpu=gpu_spec, mixer="gdn2", n_layer=args.layers, n_embd=1280, n_head=20,
            batch_size=1, seq_len=args.seq_len, logical_chunks=2, loop_steps=2,
            checkpoint_mode="block", precision="bf16", mtp_enabled=True,
            block_size=64, block_top_m=32, hisa_top_k=0, route_tile=64,
            gdn2_fuse_in_norm=False, use_te=True, use_flash=True, use_cutce=False,
            use_liger=False, muon_offload_cpu=False,
        )
        batches, bos_token_id = _load_real_batches(
            steps=args.steps,
            real_T=int(probe_cfg.training_real_context_size),
            vocab_size=int(probe_cfg.vocab_size),
            fim_loss_mode=str(probe_cfg.fim_loss_mode),
            fim_score_eos=bool(probe_cfg.fim_score_eos),
        )
        data_source = "real_sbstruct1"
        print(
            f"[Gate2] Loaded {len(batches)} real SBSTRUCT1 steps "
            f"(2 chunks x real_T={probe_cfg.training_real_context_size})."
        )

    configs: list[tuple[str, str, dict[str, str]]] = [
        (
            "bf16_ground_truth",
            "bf16",
            {
                "SM120_FP8_GEMM": "0",
                "SM120_REQUIRE_FP8_GEMM": "0",
                "MLA_QKV_A_PRECISION": "bf16",
                "GDN2_FGBW_DOWN_PRECISION": "bf16",
            },
        ),
        (
            "cublas_hybrid_m0",
            "fp8",
            {
                "SM120_FP8_GEMM": "0",
                "TE_FP8_FORMAT": "hybrid",
                "TE_FP8_MARGIN": "0",
                "SM120_REQUIRE_FP8_GEMM": "0",
                "MLA_QKV_A_PRECISION": "bf16",
                "GDN2_FGBW_DOWN_PRECISION": "bf16",
            },
        ),
        (
            "sm120_fprop_hybrid_m5",
            "fp8",
            {
                "SM120_FP8_GEMM": "fprop",
                "TE_FP8_FORMAT": "hybrid",
                "TE_FP8_MARGIN": "5",
                "SM120_FP8_GEMM_MODE": "p8_k256",
                "SM120_FP8_GEMM_TILE": "auto",
                "SM120_REQUIRE_FP8_GEMM": "1",
                "MLA_QKV_A_PRECISION": "bf16",
                "GDN2_FGBW_DOWN_PRECISION": "bf16",
            },
        ),
        (
            "sm120_all_e4m3_m5",
            "fp8",
            {
                "SM120_FP8_GEMM": "all",
                "TE_FP8_FORMAT": "e4m3",
                "TE_FP8_MARGIN": "5",
                "SM120_FP8_GEMM_MODE": "p8_k256",
                "SM120_FP8_GEMM_TILE": "auto",
                "SM120_REQUIRE_FP8_GEMM": "1",
                "MLA_QKV_A_PRECISION": "bf16",
                "GDN2_FGBW_DOWN_PRECISION": "bf16",
            },
        ),
        (
            "sm120_mla_fp8",
            "fp8",
            {
                "SM120_FP8_GEMM": "all",
                "TE_FP8_FORMAT": "e4m3",
                "TE_FP8_MARGIN": "5",
                "SM120_FP8_GEMM_MODE": "p8_k256",
                "SM120_FP8_GEMM_TILE": "auto",
                "SM120_REQUIRE_FP8_GEMM": "1",
                "MLA_QKV_A_PRECISION": "fp8",
                "GDN2_FGBW_DOWN_PRECISION": "bf16",
            },
        ),
        (
            "sm120_mla_gdn2_fp8",
            "fp8",
            {
                "SM120_FP8_GEMM": "all",
                "TE_FP8_FORMAT": "e4m3",
                "TE_FP8_MARGIN": "5",
                "SM120_FP8_GEMM_MODE": "p8_k256",
                "SM120_FP8_GEMM_TILE": "auto",
                "SM120_REQUIRE_FP8_GEMM": "1",
                "MLA_QKV_A_PRECISION": "fp8",
                "GDN2_FGBW_DOWN_PRECISION": "fp8",
            },
        ),
    ]

    results: dict[str, Any] = {}
    for label, prec, env_ov in configs:
        print(f"[Gate2] Running {label} (prec={prec}, {args.layers}L x loop=2, {args.steps} real-data steps)...")
        r = _run_mini_train(
            label=label,
            precision=prec,
            env_overrides=env_ov,
            steps=args.steps,
            n_layer=args.layers,
            seq_len=args.seq_len,
            seed=args.seed,
            batches=batches,
            bos_token_id=bos_token_id,
        )
        results[label] = r
        st = r["sm120_fp8_gemm_stats"]
        print(
            f"  -> {label:22s}: {r['elapsed_s']:5.2f}s | fp8={r['fp8_hidden_2d_pct']:5.2f}% | "
            f"loss {r['losses'][0]:.4f}->{r['losses'][1]:.4f}->{r['losses'][-1]:.4f} | "
            f"gnorm[0]={r['grad_norms'][0]:.3f} gnorm[-1]={r['grad_norms'][-1]:.3f} | "
            f"sm120={st['fast_path_hits']}(sk={st['splitk_hits']},fb={st['fallback_hits']}) | "
            f"conv_fp8={r['gdn2_cuda_conv_bwd_fp8_hits']} mla_pad={r['wave24_padded_qkv_a_hits']}"
        )

    bf16_l = results["bf16_ground_truth"]["losses"]
    hyb_l = results["cublas_hybrid_m0"]["losses"]
    parity: dict[str, Any] = {}
    failures: list[str] = []

    for label in ("cublas_hybrid_m0", "sm120_fprop_hybrid_m5", "sm120_all_e4m3_m5", "sm120_mla_fp8", "sm120_mla_gdn2_fp8"):
        r = results[label]
        ls = r["losses"]
        rel_bf16 = [abs(a - b) / max(abs(b), 1e-6) for a, b in zip(ls, bf16_l)]
        rel_hyb = [abs(a - b) / max(abs(b), 1e-6) for a, b in zip(ls, hyb_l)]
        parity[label] = {
            "mean_rel_vs_bf16": round(sum(rel_bf16) / len(rel_bf16), 6),
            "max_rel_vs_bf16": round(max(rel_bf16), 6),
            "step1_delta_vs_bf16": round(ls[1] - bf16_l[1], 6),
            "final_delta_vs_bf16": round(ls[-1] - bf16_l[-1], 6),
            "mean_rel_vs_hybrid_m0": round(sum(rel_hyb) / len(rel_hyb), 6),
            "max_rel_vs_hybrid_m0": round(max(rel_hyb), 6),
            "final_delta_vs_hybrid_m0": round(ls[-1] - hyb_l[-1], 6),
        }
        if r["nonfinite_grads"] != 0:
            failures.append(f"{label}: nonfinite_grads={r['nonfinite_grads']}")
        if label.startswith("sm120_"):
            st = r["sm120_fp8_gemm_stats"]
            if st["fast_path_hits"] <= 0 or st["fallback_hits"] != 0:
                failures.append(f"{label}: bad sm120 stats {st}")
            if label != "sm120_fprop_hybrid_m5" and r["gdn2_cuda_conv_bwd_fp8_hits"] <= 0:
                failures.append(f"{label}: gdn2_cuda_conv_bwd_fp8_hits == 0 under E4M3!")
            if label in ("sm120_mla_fp8", "sm120_mla_gdn2_fp8") and r["wave24_padded_qkv_a_hits"] <= 0:
                failures.append(f"{label}: MLA padded_qkv_a_hits == 0!")
        if parity[label]["mean_rel_vs_bf16"] > 0.02:
            failures.append(f"{label}: mean_rel_vs_bf16={parity[label]['mean_rel_vs_bf16']} > 0.02")

    report = {
        "gpu": torch.cuda.get_device_name(0),
        "cc": list(torch.cuda.get_device_capability(0)),
        "data_source": data_source,
        "build_s": round(build_s, 3),
        "cuobjdump": {"fp8_sm120_gemm": cuobj_fp8, "gdn2_cuda": cuobj_gdn2},
        "runs": results,
        "parity": parity,
        "failures": failures,
        "passed": len(failures) == 0,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("[Gate2] Parity summary vs BF16 ground truth & cuBLASLt hybrid_m0:")
    print(json.dumps(parity, indent=2))
    print(f"[Gate2] Saved report -> {out_path} | passed={report['passed']}")
    if failures:
        raise SystemExit("Gate 2 FAILED:\n  - " + "\n  - ".join(failures))


if __name__ == "__main__":
    main()
