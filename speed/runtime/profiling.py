"""Nsight/Torch profiling, checkpoint env flags, and per-phase step timing."""

from __future__ import annotations

import os
import time
from typing import Any

import torch

CHECKPOINT_DETERMINISM_CHECK = os.environ.get(
    "CHECKPOINT_DETERMINISM_CHECK",
    "none" if os.environ.get("USE_TORCH_COMPILE", "1") == "1" else "default",
).lower()
CHECKPOINT_PRESERVE_RNG_STATE = os.environ.get("CHECKPOINT_PRESERVE_RNG_STATE", "0") == "1"
CHECKPOINT_USE_REENTRANT = os.environ.get("CHECKPOINT_USE_REENTRANT", "0") == "1"

NSYS_NVTX = os.environ.get("NSYS_NVTX", "0") == "1"
NSYS_CAPTURE = os.environ.get("NSYS_CAPTURE", "0") == "1"
NSYS_PROFILE_OPT_STEP = max(1, int(os.environ.get("NSYS_PROFILE_OPT_STEP", "1")))
NSYS_CAPTURE_MICROBATCHES = max(1, int(os.environ.get("NSYS_CAPTURE_MICROBATCHES", "4")))
TORCH_PROFILE = os.environ.get("TORCH_PROFILE", "0") == "1"
TORCH_PROFILE_OPT_STEP = max(1, int(os.environ.get("TORCH_PROFILE_OPT_STEP", "2")))
TORCH_PROFILE_MICROBATCHES = max(1, int(os.environ.get("TORCH_PROFILE_MICROBATCHES", "4")))
TORCH_PROFILE_OUTPUT = os.environ.get("TORCH_PROFILE_OUTPUT", "/tmp/kda-torch-profile")
_PERF_ANALYSIS_RUN = os.environ.get("PERF_ANALYSIS_RUN", "0") == "1"

if (
    not _PERF_ANALYSIS_RUN
    and (
        NSYS_NVTX,
        NSYS_CAPTURE,
        NSYS_PROFILE_OPT_STEP,
        NSYS_CAPTURE_MICROBATCHES,
        TORCH_PROFILE,
        TORCH_PROFILE_OPT_STEP,
        TORCH_PROFILE_MICROBATCHES,
        TORCH_PROFILE_OUTPUT,
    )
    != (False, False, 1, 4, False, 2, 4, "/tmp/kda-torch-profile")
):
    raise RuntimeError("R17 profiling environment must remain disabled/default")


def nsys_profiler_start() -> None:
    if NSYS_CAPTURE and torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.profiler.start()


def nsys_profiler_stop() -> None:
    if NSYS_CAPTURE and torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.profiler.stop()


class StepTimingTracker:
    """Optional CUDA-synchronized per-phase timing accumulator (STEP_TIMING=1)."""

    _KEYS = ("data", "transfer", "forward", "main_loss", "mtp", "stats", "backward", "grad", "optim")

    def __init__(self, *, enabled: bool, device: str) -> None:
        self.enabled = bool(enabled)
        self.device = str(device)
        self.accum: dict[str, float] = {k: 0.0 for k in self._KEYS}

    def now(self) -> float:
        if self.enabled and str(self.device).startswith("cuda"):
            torch.cuda.synchronize()
        return time.perf_counter()

    def add(self, key: str, seconds: float) -> None:
        if self.enabled:
            self.accum[key] += float(seconds)

    def format_and_reset(self, opt_steps_since_log: int) -> tuple[str, dict[str, float] | None]:
        if not self.enabled:
            return "", None
        timing_denom = max(1, int(opt_steps_since_log))
        timing_breakdown = {
            name: seconds / timing_denom
            for name, seconds in self.accum.items()
        }
        timing_stats = (
            " | Time "
            f"data={self.accum['data'] / timing_denom:.2f}s "
            f"xfer={self.accum['transfer'] / timing_denom:.2f}s "
            f"fwd={self.accum['forward'] / timing_denom:.2f}s "
            f"mainCE={self.accum['main_loss'] / timing_denom:.2f}s "
            f"mtp={self.accum['mtp'] / timing_denom:.2f}s "
            f"stats={self.accum['stats'] / timing_denom:.2f}s "
            f"bwd={self.accum['backward'] / timing_denom:.2f}s "
            f"grad={self.accum['grad'] / timing_denom:.2f}s "
            f"opt={self.accum['optim'] / timing_denom:.2f}s"
        )
        for key in self.accum:
            self.accum[key] = 0.0
        return timing_stats, timing_breakdown


class StepProfiler:
    """Manage bounded Nsight and PyTorch Profiler capture windows."""

    def __init__(self, gradient_accumulation_steps: int) -> None:
        self.gradient_accumulation_steps = int(gradient_accumulation_steps)
        self.nsys_capture_active = False
        self.nsys_micro_range_active = False
        self.nsys_capture_n = min(NSYS_CAPTURE_MICROBATCHES, self.gradient_accumulation_steps)
        self.nsys_capture_start_slot = self.gradient_accumulation_steps - self.nsys_capture_n
        if NSYS_CAPTURE:
            print(
                f"Nsight capture armed: optimizer_step={NSYS_PROFILE_OPT_STEP} | "
                f"final_microbatches={self.nsys_capture_n}/{self.gradient_accumulation_steps} | "
                f"NVTX={NSYS_NVTX}"
            )

        self.torch_profile_active = False
        self.torch_profile_done = False
        self.torch_profiler: Any = None
        self.torch_profile_n = min(TORCH_PROFILE_MICROBATCHES, self.gradient_accumulation_steps)
        self.torch_profile_start_slot = self.gradient_accumulation_steps - self.torch_profile_n
        if TORCH_PROFILE:
            print(
                f"Torch profiler armed: optimizer_step={TORCH_PROFILE_OPT_STEP} | "
                f"final_microbatches={self.torch_profile_n}/{self.gradient_accumulation_steps} | "
                f"output={TORCH_PROFILE_OUTPUT}"
            )

    def on_microbatch_start(self, target_opt_step: int, accum_slot: int) -> None:
        if (
            TORCH_PROFILE
            and (not self.torch_profile_active)
            and (not self.torch_profile_done)
            and target_opt_step == TORCH_PROFILE_OPT_STEP
            and accum_slot == self.torch_profile_start_slot
        ):
            print(
                f"Torch profiler START: optimizer_step={target_opt_step} | "
                f"micro_slot={accum_slot + 1}/{self.gradient_accumulation_steps}"
            )
            self.torch_profiler = torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ],
                record_shapes=False,
                profile_memory=False,
                with_stack=False,
            )
            self.torch_profiler.start()
            self.torch_profile_active = True

        if (
            NSYS_CAPTURE
            and (not self.nsys_capture_active)
            and target_opt_step == NSYS_PROFILE_OPT_STEP
            and accum_slot == self.nsys_capture_start_slot
        ):
            print(
                f"Nsight capture START: optimizer_step={target_opt_step} | "
                f"micro_slot={accum_slot + 1}/{self.gradient_accumulation_steps}"
            )
            nsys_profiler_start()
            self.nsys_capture_active = True

        if NSYS_NVTX and self.nsys_capture_active:
            torch.cuda.nvtx.range_push(
                f"OPT{target_opt_step:04d}/MICRO{accum_slot + 1:03d}_OF_{self.gradient_accumulation_steps:03d}"
            )
            self.nsys_micro_range_active = True

    def on_optimizer_step_end(self, completed_opt_step: int) -> None:
        if self.nsys_micro_range_active:
            torch.cuda.nvtx.range_pop()
            self.nsys_micro_range_active = False
        if NSYS_CAPTURE and self.nsys_capture_active and completed_opt_step == NSYS_PROFILE_OPT_STEP:
            nsys_profiler_stop()
            self.nsys_capture_active = False
            print(
                f"Nsight capture STOP: optimizer_step={completed_opt_step} | "
                f"captured_final_microbatches={self.nsys_capture_n}"
            )
        if (
            TORCH_PROFILE
            and self.torch_profile_active
            and completed_opt_step == TORCH_PROFILE_OPT_STEP
        ):
            assert self.torch_profiler is not None
            self.torch_profiler.stop()
            output_prefix = os.path.abspath(TORCH_PROFILE_OUTPUT)
            os.makedirs(os.path.dirname(output_prefix), exist_ok=True)
            self.torch_profiler.export_chrome_trace(output_prefix + ".json")
            with open(output_prefix + "-table.txt", "w", encoding="utf-8") as profile_file:
                profile_file.write(
                    self.torch_profiler.key_averages().table(
                        sort_by="self_cuda_time_total",
                        row_limit=250,
                    )
                )
            self.torch_profile_active = False
            self.torch_profile_done = True
            print(
                f"Torch profiler STOP: optimizer_step={completed_opt_step} | "
                f"captured_final_microbatches={self.torch_profile_n} | output={output_prefix}"
            )

    def on_microbatch_end(self) -> None:
        if self.nsys_micro_range_active:
            torch.cuda.nvtx.range_pop()
            self.nsys_micro_range_active = False
