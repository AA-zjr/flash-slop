"""Optimizer-boundary gradient clipping, single-D2H metric packet, and step logging."""

from __future__ import annotations

import gc
import math
import os
import time
from typing import Any

import torch

from speed.common import nvtx_range
from speed.optim import prefetch_r17_muon_h2d
from speed.runtime.env import env_bool, env_int
from speed.runtime.logging import is_verbose_logging, log_rank0
from speed.runtime.profiling import StepTimingTracker

_ATTN_GRAD_NAME_PATTERNS = (
    # MLA projections (including U-MoLT Encoder Memory KV and Decoder Cross-Attn)
    "attn.qkv_a_proj",
    "attn.q_a_proj",
    "attn.kv_a_proj_with_mqa",
    "attn.kv_mem_a_proj",
    "attn.q_b_proj",
    "attn.kv_b_proj",
    "attn.kv_mem_b_proj",
    "attn.o_proj",
    # GDN-2 frontend, conv, low-rank gate/beta/w projections
    "attn.in_proj",
    "attn.fgbw_down",
    "attn.fg_down",
    "attn.f_down",
    "attn.g_down",
    "attn.b_proj",
    "attn.w_proj",
    "attn.f_up",
    "attn.g_up",
    "attn.b_up",
    "attn.w_up",
    "attn.conv1d",
    # Legacy KDA names kept for backward compatibility
    "attn.qkv_proj",
    "attn.qkv_conv1d",
    "attn.fgb_proj",
    "attn.f_b_proj",
    "attn.g_b_proj",
)


def diagnose_nonfinite_model_state(model: Any, *, max_items: int = 8) -> str:
    """Inspect model params/grads on crash path (zero hot-path overhead) to pinpoint NaN/Inf sources."""
    if model is None or not hasattr(model, "named_parameters"):
        return "model_diagnostics=unavailable"
    bad_grads: list[str] = []
    bad_params: list[str] = []
    top_grad_norms: list[tuple[float, str]] = []
    for name, p in model.named_parameters():
        if p is not None and not torch.isfinite(p.detach()).all().item():
            if len(bad_params) < max_items:
                bad_params.append(name)
        g = getattr(p, "grad", None)
        if g is None:
            continue
        gd = g.detach()
        if not torch.isfinite(gd).all().item():
            if len(bad_grads) < max_items:
                nan_n = int(torch.isnan(gd).sum().item())
                inf_n = int(torch.isinf(gd).sum().item())
                bad_grads.append(f"{name}(nan={nan_n},inf={inf_n})")
        else:
            gn = float(torch.linalg.vector_norm(gd.float()).item())
            if len(top_grad_norms) < 5 or gn > top_grad_norms[-1][0]:
                top_grad_norms.append((gn, name))
                top_grad_norms.sort(key=lambda x: x[0], reverse=True)
                del top_grad_norms[5:]
    parts = [
        f"nonfinite_params={bad_params or 'none'}",
        f"nonfinite_grads={bad_grads or 'none'}",
    ]
    if top_grad_norms:
        top_s = ", ".join(f"{n}:{v:.3e}" for v, n in top_grad_norms)
        parts.append(f"top_finite_grad_norms=[{top_s}]")
    return " | ".join(parts)


def clip_and_scale_gradients(
    model: Any,
    *,
    grad_denom: int,
    device: str,
    will_log_this_step: bool,
    max_grad_norm: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Compute global/attention L2 grad norms and apply fused clip+scale in-place."""
    clip_norm = float(max_grad_norm)
    if not (math.isfinite(clip_norm) and clip_norm >= 0.0):
        raise ValueError(f"max_grad_norm must be finite and >= 0, got {max_grad_norm!r}")
    inv_grad_denom = 1.0 / float(grad_denom)
    grad_groups: dict[tuple[torch.device, torch.dtype], list[torch.Tensor]] = {}
    grad_group_names: dict[tuple[torch.device, torch.dtype], list[str]] = {}
    for name, p in model.named_parameters():
        if p.grad is not None:
            key = (p.grad.device, p.grad.dtype)
            grad_groups.setdefault(key, []).append(p.grad)
            grad_group_names.setdefault(key, []).append(name)

    with nvtx_range("TRAIN/GRAD_CLIP_PREP"):
        group_l2_norms: list[torch.Tensor] = []
        attn_norm_slices: list[torch.Tensor] = []
        for key, grads_for_foreach in grad_groups.items():
            group_norms = torch._foreach_norm(grads_for_foreach, 2)
            stacked_f32 = torch.stack(group_norms).detach().float()
            group_l2_norms.append(torch.linalg.vector_norm(stacked_f32))
            if will_log_this_step:
                attn_idxs = [
                    i
                    for i, p_name in enumerate(grad_group_names[key])
                    if any(pat in p_name for pat in _ATTN_GRAD_NAME_PATTERNS)
                ]
                if attn_idxs:
                    idx_t = torch.tensor(attn_idxs, device=stacked_f32.device, dtype=torch.long)
                    attn_norm_slices.append(stacked_f32.index_select(0, idx_t))
        if group_l2_norms:
            grad_norm = (
                group_l2_norms[0]
                if len(group_l2_norms) == 1
                else torch.linalg.vector_norm(torch.stack(group_l2_norms))
            ) * inv_grad_denom
        else:
            grad_norm = torch.zeros((), device=device, dtype=torch.float32)
        native_mla_grad_norm = (
            torch.linalg.vector_norm(torch.cat(attn_norm_slices, dim=0)) * inv_grad_denom
            if (will_log_this_step and attn_norm_slices)
            else None
        )
        if clip_norm > 0.0:
            clip_coef = torch.clamp(clip_norm / (grad_norm + 1e-6), max=1.0)
            combined_scale = clip_coef * inv_grad_denom
        else:
            combined_scale = torch.tensor(inv_grad_denom, device=grad_norm.device, dtype=torch.float32)
        for key, grads_for_foreach in grad_groups.items():
            scale_for_group = combined_scale.to(device=key[0], dtype=key[1])
            torch._foreach_mul_(grads_for_foreach, scale_for_group)
    return grad_norm, native_mla_grad_norm


def sync_step_metric_packet(
    *,
    train_loss_accum: torch.Tensor | None,
    main_loss_accum: torch.Tensor | None,
    mtp_loss_accum: torch.Tensor | None,
    mtp_valid_tokens_accum: torch.Tensor | None,
    grad_norm: torch.Tensor,
    native_mla_grad_norm: torch.Tensor | None,
    grad_denom: int,
    chunk_valid_tokens_accum: list[int],
    chunk_main_loss_accum: list[torch.Tensor | None],
    chunk_mtp_loss_accum: list[torch.Tensor | None],
    logical_chunks: int,
    optimizer: Any,
    device: str,
    model: Any = None,
    raise_on_nonfinite: bool = True,
) -> dict[str, Any]:
    """Pack all per-step scalars into one D2H transfer, prefetch Muon H2D, and verify finiteness."""
    if train_loss_accum is None or main_loss_accum is None or mtp_loss_accum is None:
        raise RuntimeError("R22 optimizer boundary reached without complete loss accumulators")
    mean_train_loss_device = train_loss_accum.detach().float() / float(grad_denom)
    bad_training_state = (~torch.isfinite(mean_train_loss_device)) | (~torch.isfinite(grad_norm))
    zero_metric = grad_norm.detach().new_zeros((), dtype=torch.float32)
    attn_metric = (
        native_mla_grad_norm.detach().float()
        if native_mla_grad_norm is not None
        else zero_metric
    )
    mtp_valid_metric = (
        mtp_valid_tokens_accum.detach().float()
        if mtp_valid_tokens_accum is not None
        else zero_metric
    )
    chunk_main_metrics = []
    chunk_mtp_metrics = []
    for valid, chunk_main, chunk_mtp in zip(
        chunk_valid_tokens_accum, chunk_main_loss_accum, chunk_mtp_loss_accum
    ):
        if valid and (chunk_main is None or chunk_mtp is None):
            raise RuntimeError("logical chunk has valid tokens but no loss accumulator")
        chunk_main_metrics.append(
            (chunk_main / float(valid)).detach().float() if valid else zero_metric
        )
        chunk_mtp_metrics.append(
            (chunk_mtp / float(valid)).detach().float() if valid else zero_metric
        )

    metric_packet = torch.stack((
        bad_training_state.to(torch.float32),
        mean_train_loss_device,
        (main_loss_accum / float(grad_denom)).detach().float(),
        (mtp_loss_accum / float(grad_denom)).detach().float(),
        grad_norm.detach().float(),
        mtp_valid_metric,
        attn_metric,
        *chunk_main_metrics,
        *chunk_mtp_metrics,
    ))
    if str(device).startswith("cuda"):
        prefetch_r17_muon_h2d(optimizer)
    metric_host = metric_packet.cpu()
    step_bad_state = bool(metric_host[0].item())
    step_train_loss = float(metric_host[1].item())
    step_main_loss = float(metric_host[2].item())
    step_mtp_loss = float(metric_host[3].item())
    step_grad_norm = float(metric_host[4].item())
    step_mtp_valid_tokens = int(metric_host[5].item())
    step_attn_grad = float(metric_host[6].item())
    step_chunk_main_losses = [
        float(metric_host[7 + i].item()) if valid else None
        for i, valid in enumerate(chunk_valid_tokens_accum)
    ]
    step_chunk_mtp_losses = [
        float(metric_host[7 + logical_chunks + i].item()) if valid else None
        for i, valid in enumerate(chunk_valid_tokens_accum)
    ]
    if step_bad_state and raise_on_nonfinite:
        diag = diagnose_nonfinite_model_state(model)
        raise RuntimeError(
            "Non-finite training state before optimizer step: "
            f"loss={step_train_loss!r} grad_norm={step_grad_norm!r}. "
            f"Optimizer update was not applied. ({diag})"
        )
    return {
        "bad_state": step_bad_state,
        "train_loss": step_train_loss,
        "main_loss": step_main_loss,
        "mtp_loss": step_mtp_loss,
        "grad_norm": step_grad_norm,
        "mtp_valid_tokens": step_mtp_valid_tokens,
        "attn_grad": step_attn_grad,
        "chunk_main_losses": step_chunk_main_losses,
        "chunk_mtp_losses": step_chunk_mtp_losses,
    }


def _format_compact_curriculum_phase(dataset: Any) -> str:
    """Extract compact curriculum phase tag (e.g. 'P3') without breaking lightweight mocks."""
    fn = getattr(dataset, "_curriculum_phase", None)
    if callable(fn):
        return f"P{int(fn())}"
    wf_fn = getattr(dataset, "current_weights_and_fim_ratios", None)
    if callable(wf_fn):
        _, _, phase = wf_fn()
        return f"P{int(phase)}"
    status_fn = getattr(dataset, "curriculum_status_string", None)
    if callable(status_fn):
        raw = str(status_fn()).strip()
        for tok in raw.split():
            if len(tok) >= 2 and tok[0] == "P" and tok[1].isdigit():
                return tok.split("(", 1)[0]
        return raw
    return ""


def log_step_interval(
    *,
    step: int,
    max_steps: int,
    train_loss: float,
    train_main_loss: float,
    train_mtp_loss: float,
    ema_loss: float,
    lr: float,
    step_grad_norm: float,
    step_attn_grad: float,
    step_valid_loss_tokens: int,
    loss_token_ratio: float,
    step_mtp_valid_tokens: int,
    step_fim_valid_tokens: int,
    step_normal_valid_tokens: int,
    opt_steps_since_log: int,
    loss_tokens_since_log: int,
    last_log_time: float,
    tokens_per_step: int,
    device: str,
    dataset: Any,
    use_stateless_data_pipeline: bool,
    dataloader_num_workers: int,
    timing_tracker: StepTimingTracker,
    umolt_loop_losses: tuple[float, ...] | None = None,
) -> tuple[dict[str, Any], float]:
    """Print periodic console status line, reset CUDA peak stats/timing, return (interval_metrics, new_last_log_time)."""
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()
    now = time.time()
    dt = now - last_log_time
    tokens_processed = tokens_per_step * opt_steps_since_log
    tps = tokens_processed / (dt + 1e-6)
    loss_tps = loss_tokens_since_log / (dt + 1e-6)
    sec_per_step = dt / max(1, opt_steps_since_log)

    driver_free_gib = None
    driver_used_gib = None
    if str(device).startswith("cuda"):
        mem_alloc = torch.cuda.memory_allocated() / 1024**3
        mem_reserved = torch.cuda.memory_reserved() / 1024**3
        max_mem_alloc = torch.cuda.max_memory_allocated() / 1024**3
        max_mem_reserved = torch.cuda.max_memory_reserved() / 1024**3
        driver_free_b, driver_total_b = torch.cuda.mem_get_info()
        driver_free_gib = driver_free_b / 1024**3
        driver_total_gib = driver_total_b / 1024**3
        driver_used_gib = driver_total_gib - driver_free_gib
        mem_s = (
            f"Mem {mem_alloc:.1f}/{mem_reserved:.1f}GB | "
            f"Peak {max_mem_alloc:.1f}GB | PeakRes {max_mem_reserved:.1f}GB | "
            f"GPUUsed {driver_used_gib:.1f}/{driver_total_gib:.1f}GB | "
            f"GPUFree {driver_free_gib:.1f}GB"
        )
        mem_compact = f"Peak {max_mem_alloc:.1f}G (Drv {driver_used_gib:.1f}/{driver_total_gib:.1f}G)"
    else:
        mem_s = "Mem n/a"
        mem_compact = "Mem n/a"

    timing_stats, timing_breakdown = timing_tracker.format_and_reset(opt_steps_since_log)

    if is_verbose_logging():
        if use_stateless_data_pipeline or dataloader_num_workers == 0:
            fim_stats = f" | FIM {dataset.fim_docs}/{dataset.fim_docs + dataset.normal_docs}"
            token_mix_stats = " | " + dataset.source_token_mix_string()
        else:
            fim_stats = " | FIM worker-local"
            token_mix_stats = " | TokMix worker-local"
        curriculum_stats = " | " + dataset.curriculum_status_string()
        umolt_loop_s = (
            " | LoopL " + "/".join(f"{v:.4f}" for v in umolt_loop_losses)
            if umolt_loop_losses
            else ""
        )
        log_rank0(
            f"Step {step}/{max_steps} | "
            f"TrainLoss {train_loss:.4f} | "
            f"MainLoss {train_main_loss:.4f}"
            f"{umolt_loop_s} | "
            f"MTPLoss {train_mtp_loss:.4f} | "
            f"EMA {ema_loss:.4f} | "
            f"LR {lr:.2e} | "
            f"GradNorm {step_grad_norm:.2f} | "
            f"AttnGrad {step_attn_grad:.3e} | "
            f"ValidTok {step_valid_loss_tokens:,} | "
            f"LossTokRatio {loss_token_ratio:.2%} | "
            f"MTPValid {step_mtp_valid_tokens:,} | "
            f"FIMValid {step_fim_valid_tokens:,} | "
            f"NormalValid {step_normal_valid_tokens:,} | "
            f"{tps:,.0f} raw tok/s | "
            f"{loss_tps:,.0f} loss tok/s | "
            f"{sec_per_step:.2f}s/step | "
            f"{mem_s}"
            f"{timing_stats}"
            f"{fim_stats}"
            f"{curriculum_stats}"
            f"{token_mix_stats}"
        )
    else:
        loop_part = (
            ", Loop " + "/".join(f"{v:.4f}" for v in umolt_loop_losses)
            if umolt_loop_losses
            else ""
        )
        phase_tag = _format_compact_curriculum_phase(dataset)
        phase_part = f" | {phase_tag}" if phase_tag else ""
        log_rank0(
            f"Step {step}/{max_steps} | "
            f"Loss {train_loss:.4f} (Main {train_main_loss:.4f}{loop_part}, MTP {train_mtp_loss:.4f}) | "
            f"LR {lr:.2e} | GN {step_grad_norm:.2f} | "
            f"{tps:,.0f} tok/s ({sec_per_step:.1f}s) | "
            f"{mem_compact}{phase_part}{timing_stats}"
        )

    interval_metrics: dict[str, Any] = {
        "steps": int(opt_steps_since_log),
        "elapsed_seconds": float(dt),
        "seconds_per_step": float(sec_per_step),
        "raw_tokens_per_second": float(tps),
        "valid_loss_tokens_per_second": float(loss_tps),
        "driver_free_gib": float(driver_free_gib) if driver_free_gib is not None else None,
        "driver_used_gib": float(driver_used_gib) if driver_used_gib is not None else None,
    }
    if timing_breakdown is not None:
        interval_metrics["timing_seconds_per_step"] = timing_breakdown

    new_last_log_time = time.time()
    if str(device).startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    return interval_metrics, new_last_log_time


def log_longtrain_optimizer_step(
    *,
    step: int,
    max_steps: int,
    config: Any,
    optimizer: Any,
    lr: float,
    train_loss: float,
    train_main_loss: float,
    train_mtp_loss: float,
    ema_loss: float,
    step_grad_norm: float,
    step_attn_grad: float,
    just_logged: bool,
    tokens_per_step: int,
    step_valid_loss_tokens: int,
    step_mtp_valid_tokens: int,
    step_fim_valid_tokens: int,
    step_normal_valid_tokens: int,
    loss_token_ratio: float,
    curriculum_phase_used: int,
    fim_ratios_used: Any,
    step_chunks: Any,
    dataset: Any,
    previous_data_counters: dict[str, Any] | None,
    hisa_stats: Any,
    memory_report: dict[str, Any],
    interval_metrics: dict[str, Any] | None,
    local_valid_loss_tokens: int | None = None,
    umolt_loop_losses: tuple[float, ...] | None = None,
    fp8_precision_state: dict[str, Any] | None = None,
    fp32_grad_flush_seconds: float | None = None,
) -> dict[str, Any]:
    """Verify dataset step token count and append optimizer_step JSONL metric record."""
    from speed.runtime.longtrain import append_longtrain_metric
    from speed.training_metrics import dataset_counters, dataset_step_counts

    assert previous_data_counters is not None
    current_data_counters = dataset_counters(dataset)
    data_counts = dataset_step_counts(previous_data_counters, current_data_counters)
    expected_rank_valid = (
        int(step_valid_loss_tokens)
        if local_valid_loss_tokens is None
        else int(local_valid_loss_tokens)
    )
    if data_counts["valid_loss_tokens"] != expected_rank_valid:
        raise RuntimeError(
            "logged dataset valid tokens disagree with optimizer step: "
            f"dataset={data_counts['valid_loss_tokens']} expected={expected_rank_valid}"
        )
    append_longtrain_metric({
        "event": "optimizer_step",
        "step": int(step),
        "max_steps": int(max_steps),
        "train_loss": float(train_loss),
        "main_loss": float(train_main_loss),
        "mtp_loss": float(train_mtp_loss),
        "weighted_mtp_loss": float(config.mtp_loss_weight * train_mtp_loss),
        "ema_loss": float(ema_loss),
        "lr": float(lr),
        "optimizer_group_lrs": {
            name: [float(group["lr"]) for group in opt.param_groups]
            for name, opt in optimizer.named_optimizers
        },
        "grad_norm": float(step_grad_norm),
        "attn_grad": float(step_attn_grad) if just_logged else None,
        "raw_tokens": int(tokens_per_step),
        "valid_loss_tokens": int(step_valid_loss_tokens),
        "local_valid_loss_tokens": int(expected_rank_valid),
        "mtp_valid_tokens": int(step_mtp_valid_tokens),
        "fim_valid_tokens": int(step_fim_valid_tokens),
        "normal_valid_tokens": int(step_normal_valid_tokens),
        "loss_token_ratio": float(loss_token_ratio),
        "cumulative_raw_tokens": int(step * tokens_per_step),
        "cumulative_valid_loss_tokens": int(current_data_counters["valid_loss_tokens"]),
        "curriculum_phase_used": int(curriculum_phase_used),
        "fim_ratios_used": {
            name: float(value)
            for name, value in zip(("code", "web", "math"), fim_ratios_used)
        },
        "umolt_loop_losses": [float(v) for v in umolt_loop_losses] if umolt_loop_losses else None,
        "fp8_precision_state": fp8_precision_state,
        "fp32_grad_flush_seconds": (
            round(float(fp32_grad_flush_seconds), 4)
            if fp32_grad_flush_seconds is not None
            else None
        ),
        "logical_chunks": step_chunks,
        "data_step": data_counts,
        "data_total": current_data_counters,
        "hisa_calls": hisa_stats(reset=True) if hisa_stats is not None else None,
        "current_allocated_gib": float(memory_report["current_allocated_gib"]),
        "current_reserved_gib": float(memory_report["current_reserved_gib"]),
        "peak_allocated_gib": float(memory_report["peak_allocated_gib"]),
        "peak_reserved_gib": float(memory_report["peak_reserved_gib"]),
        "interval": interval_metrics,
    })
    return current_data_counters


def sample_memory_budget_light() -> dict[str, Any]:
    """Allocator-only CUDA memory sample without a driver mem_get_info call."""
    if not torch.cuda.is_available():
        return {
            "current_allocated_gib": 0.0,
            "current_reserved_gib": 0.0,
            "peak_allocated_gib": 0.0,
            "peak_reserved_gib": 0.0,
            "light_sample": True,
        }
    device = torch.device("cuda", torch.cuda.current_device())
    return {
        "current_allocated_gib": torch.cuda.memory_allocated(device) / 1024**3,
        "current_reserved_gib": torch.cuda.memory_reserved(device) / 1024**3,
        "peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 1024**3,
        "peak_reserved_gib": torch.cuda.max_memory_reserved(device) / 1024**3,
        "light_sample": True,
    }


def parse_step_boundary_gc_env(
    enabled_raw: str | None = None,
    interval_raw: str | None = None,
) -> tuple[bool, int]:
    """Parse ``STEP_BOUNDARY_GC`` and ``STEP_BOUNDARY_GC_INTERVAL``."""
    enabled = env_bool("STEP_BOUNDARY_GC", "1", raw=enabled_raw)
    interval = env_int("STEP_BOUNDARY_GC_INTERVAL", 50, raw=interval_raw, min_val=0)
    return enabled, interval


class StepBoundaryGC:
    """Disable automatic cyclic GC during steps and collect synchronously every ``interval`` steps."""

    def __init__(self, *, enabled: bool = True, interval: int = 50) -> None:
        if interval < 0:
            raise ValueError(f"interval must be a non-negative int, got {interval!r}")
        self.enabled: bool = bool(enabled)
        self.interval: int = int(interval)
        self._entered: bool = False
        self._active: bool = False
        self._prev_enabled: bool = True
        self.steps_seen: int = 0
        self.gc_suppressed_steps: int = 0
        self.disabled_noop_steps: int = 0
        self.boundary_collections: int = 0
        self.total_collected_objects: int = 0
        self.total_collect_ms: float = 0.0

    @classmethod
    def from_env(cls) -> "StepBoundaryGC":
        enabled, interval = parse_step_boundary_gc_env()
        return cls(enabled=enabled, interval=interval)

    def __enter__(self) -> "StepBoundaryGC":
        self._prev_enabled = bool(gc.isenabled())
        self._entered = True
        if self.enabled:
            gc.collect()
            gc.disable()
            self._active = True
        return self

    def on_step_end(self, step: int) -> bool:
        """Called at synchronized optimizer step boundaries; returns True if GC ran."""
        self.steps_seen += 1
        if not self.enabled:
            self.disabled_noop_steps += 1
            return False
        if self.interval > 0 and step > 0 and (int(step) % self.interval == 0):
            t0 = time.perf_counter()
            collected = gc.collect()
            self.total_collect_ms += max(0.0, (time.perf_counter() - t0) * 1000.0)
            self.boundary_collections += 1
            self.total_collected_objects += int(collected)
            return True
        self.gc_suppressed_steps += 1
        return False

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if not self._entered:
            return
        try:
            if self.enabled and self._prev_enabled:
                gc.enable()
        finally:
            self._active = False
            self._entered = False

    def get_stats(self) -> dict[str, Any]:
        return {
            "enabled": bool(self.enabled),
            "interval": int(self.interval),
            "active": bool(self._active),
            "steps_seen": int(self.steps_seen),
            "gc_suppressed_steps": int(self.gc_suppressed_steps),
            "disabled_noop_steps": int(self.disabled_noop_steps),
            "boundary_collections": int(self.boundary_collections),
            "total_collected_objects": int(self.total_collected_objects),
            "total_collect_ms": round(float(self.total_collect_ms), 3),
        }
