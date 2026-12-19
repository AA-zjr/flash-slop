"""Built-in ``train.py`` MLA NCU debug mode (``TRAIN_NCU_MLA_DEBUG=1``).

Runs inside the real ``train.py`` startup stack (real ``GPTConfig``, real
``install_model_optimizations``, real ``SBSTRUCT1`` dataloader, real Chunk 0 ->
Chunk 1 16K prefix state handoff), then isolates ONLY one target MLA layer for
NVTX + ``torch.cuda.profiler.start/stop`` Nsight Compute capture and exits
early without modifying checkpoints or running optimizer steps.
"""

from __future__ import annotations

import json
import math
import os
from typing import Any

import torch


def is_train_ncu_mla_debug_enabled() -> bool:
    raw = os.environ.get("TRAIN_NCU_MLA_DEBUG", "0").strip().lower()
    if raw not in ("0", "1"):
        raise RuntimeError(f"TRAIN_NCU_MLA_DEBUG must be 0|1, got {raw!r}")
    return raw == "1"


def _resolve_target_mla_layer_index(model: Any) -> int:
    blocks = model.transformer.h
    raw = os.environ.get("TRAIN_NCU_MLA_LAYER", "auto").strip().lower()
    if raw == "auto":
        for idx, block in enumerate(blocks):
            if not getattr(block, "is_kda_layer", False):
                return idx
        raise RuntimeError("TRAIN_NCU_MLA_DEBUG=1 found no MLA layer in model.transformer.h")
    try:
        idx = int(raw)
    except ValueError as exc:
        raise RuntimeError(f"TRAIN_NCU_MLA_LAYER must be 'auto' or integer index, got {raw!r}") from exc
    if idx < 0 or idx >= len(blocks):
        raise RuntimeError(f"TRAIN_NCU_MLA_LAYER={idx} out of range [0, {len(blocks)})")
    if getattr(blocks[idx], "is_kda_layer", False):
        raise RuntimeError(f"TRAIN_NCU_MLA_LAYER={idx} is not an MLA layer (is_kda_layer=True)")
    return idx


def _parse_positive_int_env(name: str, default: int, *, min_val: int = 0) -> int:
    raw = os.environ.get(name, str(default)).strip()
    try:
        val = int(raw)
    except ValueError as exc:
        raise RuntimeError(f"{name} must be an integer >= {min_val}, got {raw!r}") from exc
    if val < min_val:
        raise RuntimeError(f"{name} must be >= {min_val}, got {val}")
    return val


def _next_nonempty_chunks(dataloader: Any, device: str, count: int = 2) -> list[torch.Tensor]:
    chunks: list[torch.Tensor] = []
    for batch in dataloader:
        if len(batch) == 2:
            x, y = batch
            valid = int((y != -1).sum().item())
        else:
            x, _y, valid_count, _fim, _norm = batch
            valid = int(valid_count.sum().item())
        if valid <= 0:
            continue
        chunks.append(x.to(device, non_blocking=True))
        if len(chunks) >= count:
            break
    if len(chunks) < count:
        raise RuntimeError(
            f"TRAIN_NCU_MLA_DEBUG=1 needed {count} non-empty SBSTRUCT1 chunks, got {len(chunks)}"
        )
    return chunks


def _run_mla_layer_once(
    target_block: Any,
    x_base: torch.Tensor,
    dy: torch.Tensor,
    *,
    memory: Any,
    max_history_tokens: int,
    device: str,
    nvtx_prefix: str | None = None,
) -> tuple[float, float, Any]:
    use_cuda = device == "cuda" and torch.cuda.is_available()
    x_in = x_base.detach().clone().requires_grad_(True)
    e0 = torch.cuda.Event(enable_timing=True) if use_cuda else None
    e1 = torch.cuda.Event(enable_timing=True) if use_cuda else None
    e2 = torch.cuda.Event(enable_timing=True) if use_cuda else None

    if nvtx_prefix and use_cuda:
        torch.cuda.nvtx.range_push(nvtx_prefix)
    try:
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_cuda):
            if nvtx_prefix and use_cuda:
                torch.cuda.nvtx.range_push(f"{nvtx_prefix}_FWD")
            if e0 is not None:
                e0.record()
            inp = x_in if getattr(target_block, "attn_fuses_norm", False) else target_block.ln_1(x_in)
            y_out, new_mem = target_block.attn.forward_logical_chunk(
                inp,
                memory=memory,
                max_history_tokens=int(max_history_tokens),
            )
            if e1 is not None:
                e1.record()
            if nvtx_prefix and use_cuda:
                torch.cuda.nvtx.range_pop()

            if nvtx_prefix and use_cuda:
                torch.cuda.nvtx.range_push(f"{nvtx_prefix}_BWD")
            y_out.backward(dy)
            if e2 is not None:
                e2.record()
            if nvtx_prefix and use_cuda:
                torch.cuda.nvtx.range_pop()
    finally:
        if nvtx_prefix and use_cuda:
            torch.cuda.nvtx.range_pop()

    if use_cuda:
        torch.cuda.synchronize()
        fwd_ms = float(e0.elapsed_time(e1))
        bwd_ms = float(e1.elapsed_time(e2))
    else:
        fwd_ms = 0.0
        bwd_ms = 0.0
    return fwd_ms, bwd_ms, new_mem


def run_train_mla_ncu_debug(
    *,
    model: Any,
    dataloader: Any,
    config: Any,
    opts: Any,
) -> dict[str, Any]:
    """Run isolated real-data single-layer MLA debug capture inside ``train.py``."""
    from speed.landmark import augment_training_sequence
    from speed.mla.fused_pipeline import get_mla_pipeline_stats, get_wave24_mla_stats
    from speed.mla.remote_router_triton import get_mla_remote_router_stats

    target_idx = _resolve_target_mla_layer_index(model)
    warmup_iters = _parse_positive_int_env("TRAIN_NCU_MLA_WARMUP", 2, min_val=0)
    capture_iters = _parse_positive_int_env("TRAIN_NCU_MLA_CAPTURE_ITERS", 1, min_val=1)
    device = str(opts.device)
    use_cuda = device == "cuda" and torch.cuda.is_available()

    blocks = model.transformer.h
    target_block = blocks[target_idx]
    max_hist_c0 = int(getattr(config, "logical_history_model_positions", config.block_size))
    if max_hist_c0 <= 0:
        max_hist_c0 = int(config.block_size)

    model.train()
    model.zero_grad(set_to_none=True)

    # Phase A: Pull 2 consecutive real SBSTRUCT1 chunks & propagate ONLY layers [:target_idx]
    # outside cudaProfilerStart so upstream setup has zero NCU replay overhead.
    x_tok_c0, x_tok_c1 = _next_nonempty_chunks(dataloader, device=device, count=2)
    upstream_mems: list[Any] = [None] * target_idx

    with torch.no_grad():
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_cuda):
            def _prep_chunk_input(idx_t: torch.Tensor, *, carry_state: bool) -> torch.Tensor:
                tok_emb = model.transformer.wte(idx_t)
                if bool(getattr(config, "landmark_enabled", False)):
                    h = augment_training_sequence(
                        tok_emb,
                        model.landmark_embedding,
                        block_size=int(config.landmark_block_size),
                    )
                else:
                    h = tok_emb
                for bi in range(target_idx):
                    h, mem_out = blocks[bi].forward_logical_chunk(
                        h,
                        memory=upstream_mems[bi],
                        max_history_tokens=max_hist_c0 if carry_state else 0,
                        output_final_state=carry_state,
                    )
                    upstream_mems[bi] = mem_out if carry_state else None
                return h.detach()

            x_mla_c0 = _prep_chunk_input(x_tok_c0, carry_state=True)
            inp_c0 = x_mla_c0 if getattr(target_block, "attn_fuses_norm", False) else target_block.ln_1(x_mla_c0)
            y_probe_c0, mla_mem_c0 = target_block.attn.forward_logical_chunk(
                inp_c0,
                memory=None,
                max_history_tokens=max_hist_c0,
            )
            x_mla_c1 = _prep_chunk_input(x_tok_c1, carry_state=False)

    del upstream_mems, x_tok_c0, x_tok_c1
    g_gen = torch.Generator(device=x_mla_c0.device)
    g_gen.manual_seed(20261219)
    grad_scale = 1.0 / math.sqrt(float(x_mla_c0.size(-1)))
    dy_c0 = (torch.randn(y_probe_c0.shape, generator=g_gen, device=x_mla_c0.device, dtype=torch.float32) * grad_scale).to(y_probe_c0.dtype)
    dy_c1 = (torch.randn(y_probe_c0.shape, generator=g_gen, device=x_mla_c0.device, dtype=torch.float32) * grad_scale).to(y_probe_c0.dtype)
    del y_probe_c0
    if use_cuda:
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

    prefix_len = 0
    if isinstance(mla_mem_c0, dict):
        for k_mem in ("compressed_kv", "k", "kv"):
            t_mem = mla_mem_c0.get(k_mem)
            if torch.is_tensor(t_mem):
                prefix_len = int(t_mem.size(1) if t_mem.ndim == 3 else t_mem.size(2))
                break

    # Phase B: Warmup outside cudaProfilerStart (hits persistent Triton cache & stabilizes clocks).
    warmup_timings: list[dict[str, float]] = []
    for _ in range(warmup_iters):
        target_block.zero_grad(set_to_none=True)
        c0_fwd, c0_bwd, _ = _run_mla_layer_once(
            target_block, x_mla_c0, dy_c0, memory=None, max_history_tokens=max_hist_c0, device=device
        )
        target_block.zero_grad(set_to_none=True)
        c1_fwd, c1_bwd, _ = _run_mla_layer_once(
            target_block, x_mla_c1, dy_c1, memory=mla_mem_c0, max_history_tokens=0, device=device
        )
        warmup_timings.append(
            {"c0_fwd_ms": c0_fwd, "c0_bwd_ms": c0_bwd, "c1_fwd_ms": c1_fwd, "c1_bwd_ms": c1_bwd}
        )

    # Phase C: Precision NVTX + cudaProfilerStart/Stop capture window (ONLY target MLA layer!).
    get_mla_pipeline_stats(reset=True)
    get_wave24_mla_stats(reset=True)
    get_mla_remote_router_stats(reset=True)
    target_block.zero_grad(set_to_none=True)
    if use_cuda:
        torch.cuda.synchronize()
        torch.cuda.profiler.start()

    capture_timings: list[dict[str, float]] = []
    try:
        for _ in range(capture_iters):
            c0_fwd, c0_bwd, _ = _run_mla_layer_once(
                target_block,
                x_mla_c0,
                dy_c0,
                memory=None,
                max_history_tokens=max_hist_c0,
                device=device,
                nvtx_prefix="NCU_MLA_CHUNK0_LOCAL",
            )
            target_block.zero_grad(set_to_none=True)
            c1_fwd, c1_bwd, _ = _run_mla_layer_once(
                target_block,
                x_mla_c1,
                dy_c1,
                memory=mla_mem_c0,
                max_history_tokens=0,
                device=device,
                nvtx_prefix="NCU_MLA_CHUNK1_REMOTE",
            )
            target_block.zero_grad(set_to_none=True)
            capture_timings.append(
                {"c0_fwd_ms": c0_fwd, "c0_bwd_ms": c0_bwd, "c1_fwd_ms": c1_fwd, "c1_bwd_ms": c1_bwd}
            )
    finally:
        if use_cuda:
            torch.cuda.profiler.stop()
            torch.cuda.synchronize()

    kernel_breakdown: dict[str, list[dict[str, Any]]] | None = None
    if use_cuda and os.environ.get("TRAIN_NCU_MLA_TORCH_PROFILE", "0").strip() == "1":
        def _profile_phase(
            x_base: torch.Tensor,
            dy: torch.Tensor,
            *,
            memory: Any,
            max_history_tokens: int,
        ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
            target_block.zero_grad(set_to_none=True)
            x_in = x_base.detach().clone().requires_grad_(True)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=True):
                with torch.profiler.profile(
                    activities=[torch.profiler.ProfilerActivity.CUDA],
                ) as prof_fwd:
                    inp = x_in if getattr(target_block, "attn_fuses_norm", False) else target_block.ln_1(x_in)
                    y_out, _ = target_block.attn.forward_logical_chunk(
                        inp,
                        memory=memory,
                        max_history_tokens=int(max_history_tokens),
                    )
                    torch.cuda.synchronize()
                with torch.profiler.profile(
                    activities=[torch.profiler.ProfilerActivity.CUDA],
                ) as prof_bwd:
                    y_out.backward(dy)
                    torch.cuda.synchronize()
            target_block.zero_grad(set_to_none=True)

            def _extract(prof: Any) -> list[dict[str, Any]]:
                rows: list[dict[str, Any]] = []
                for evt in prof.key_averages():
                    dev_us = float(getattr(evt, "self_device_time_total", 0.0) or getattr(evt, "self_cuda_time_total", 0.0))
                    if dev_us <= 0.0:
                        continue
                    rows.append(
                        {
                            "name": str(evt.key),
                            "count": int(evt.count),
                            "self_device_ms": round(dev_us / 1000.0, 4),
                            "avg_device_ms": round((dev_us / max(1, int(evt.count))) / 1000.0, 4),
                        }
                    )
                rows.sort(key=lambda r: r["self_device_ms"], reverse=True)
                return rows

            return _extract(prof_fwd), _extract(prof_bwd)

        c0_fwd_k, c0_bwd_k = _profile_phase(x_mla_c0, dy_c0, memory=None, max_history_tokens=max_hist_c0)
        c1_fwd_k, c1_bwd_k = _profile_phase(x_mla_c1, dy_c1, memory=mla_mem_c0, max_history_tokens=0)
        kernel_breakdown = {
            "chunk0_local_fwd": c0_fwd_k,
            "chunk0_local_bwd": c0_bwd_k,
            "chunk1_remote_fwd": c1_fwd_k,
            "chunk1_remote_bwd": c1_bwd_k,
        }

    summary: dict[str, Any] = {
        "target_layer_idx": int(target_idx),
        "n_layer": int(len(blocks)),
        "shape_x": list(x_mla_c0.shape),
        "dtype": str(x_mla_c0.dtype),
        "prefix_len": int(prefix_len),
        "max_history_tokens_c0": int(max_hist_c0),
        "attn_fuses_norm": bool(getattr(target_block, "attn_fuses_norm", False)),
        "warmup_iters": int(warmup_iters),
        "capture_iters": int(capture_iters),
        "warmup_timings_ms": warmup_timings,
        "capture_timings_ms": capture_timings,
        "mla_pipeline_stats": get_mla_pipeline_stats(),
        "wave24_mla_stats": get_wave24_mla_stats(),
        "mla_remote_router_stats": get_mla_remote_router_stats(),
        "kernel_breakdown": kernel_breakdown,
    }
    print(f"[NCU_MLA_DEBUG_JSON] {json.dumps(summary, ensure_ascii=False)}", flush=True)
    return summary
