"""Zero-GPU-VRAM-overhead hierarchical FP32 gradient accumulator for large grad_accum.

When ``MODEL_DTYPE=bf16`` and ``GRAD_ACCUM_STEPS >= 32`` (especially ``2M`` = 128 or
``4M`` = 256 microbatches under ``LOOP_STEPS=2``, which performs 256 or 512 in-place
BF16 additions into ``param.grad``), 7-bit BF16 mantissa rounding swamps coherent
gradient coordinates once ``|S_k| > 128 * |g|``.

This accumulator periodically flushes BF16 ``param.grad`` every ``flush_interval``
microbatches (default 16 -> at most 32 BF16 adds under Loop2) into a single flat
contiguous CPU FP32 buffer via a single reusable pinned staging slab (0 GiB extra
GPU VRAM), performs exact FP32 division by ``grad_denom`` at the optimizer boundary,
and writes the scaled gradient back into ``param.grad`` so R17 Muon and Lion8bit
keep their exact existing contracts untouched.
"""

from __future__ import annotations

import time
from typing import Any

import torch


def resolve_fp32_grad_flush_interval(
    raw: str | int,
    *,
    grad_accum_steps: int,
    model_dtype_label: str,
) -> int:
    """Resolve ``FP32_GRAD_FLUSH_INTERVAL`` (``auto`` | ``0`` | positive int)."""
    if isinstance(raw, int):
        val = raw
    else:
        s = str(raw).strip().lower()
        if s in ("", "auto"):
            if str(model_dtype_label).lower() in ("bf16", "bfloat16") and int(grad_accum_steps) >= 32:
                return 16
            return 0
        try:
            val = int(s)
        except ValueError as exc:
            raise RuntimeError(
                f"FP32_GRAD_FLUSH_INTERVAL must be 'auto' or a non-negative int, got {raw!r}"
            ) from exc
    if val < 0:
        raise RuntimeError(f"FP32_GRAD_FLUSH_INTERVAL must be >= 0, got {val!r}")
    if val > 0 and int(grad_accum_steps) <= val:
        # No intermediate flush would ever occur; disable cleanly.
        return 0
    return int(val)


class HierarchicalFP32GradAccumulator:
    """Two-level BF16 -> host FP32 gradient accumulator (0 extra GPU VRAM)."""

    def __init__(
        self,
        model: Any,
        *,
        flush_interval: int,
        device: str = "cuda",
    ) -> None:
        self.flush_interval = max(0, int(flush_interval))
        self.enabled = self.flush_interval > 0
        self.device = str(device)
        self._use_cuda = self.device.startswith("cuda") and torch.cuda.is_available()

        self._params: list[torch.nn.Parameter] = []
        self._slices: list[torch.Tensor] = []
        self._has_grad: list[bool] = []
        self._flat_fp32: torch.Tensor | None = None
        self._bf16_stage: torch.Tensor | None = None
        self._micro_since_flush = 0
        self.flush_count = 0
        self.step_finalize_count = 0
        self.total_flush_seconds = 0.0
        self.total_finalize_seconds = 0.0

        if not self.enabled:
            return

        seen: set[int] = set()
        params: list[torch.nn.Parameter] = []
        total_elems = 0
        max_elems = 0
        for p in model.parameters():
            if not p.requires_grad:
                continue
            pid = id(p)
            if pid in seen:
                continue
            seen.add(pid)
            n = int(p.numel())
            if n <= 0:
                continue
            params.append(p)
            total_elems += n
            if n > max_elems:
                max_elems = n

        if not params or total_elems == 0:
            self.enabled = False
            return

        self._params = params
        self._flat_fp32 = torch.zeros(total_elems, dtype=torch.float32, device="cpu")
        self._has_grad = [False] * len(params)
        offset = 0
        for p in params:
            n = int(p.numel())
            self._slices.append(self._flat_fp32.narrow(0, offset, n))
            offset += n

        # Single reusable pinned staging buffer sized to the largest parameter (~160 MiB max).
        self._bf16_stage = torch.empty(
            max_elems,
            dtype=torch.bfloat16,
            device="cpu",
            pin_memory=self._use_cuda,
        )

    @property
    def host_bytes(self) -> int:
        if not self.enabled:
            return 0
        b = 0
        if self._flat_fp32 is not None:
            b += self._flat_fp32.numel() * self._flat_fp32.element_size()
        if self._bf16_stage is not None:
            b += self._bf16_stage.numel() * self._bf16_stage.element_size()
        return b

    @torch.no_grad()
    def flush(self, *, zero_model_grads: bool = True) -> None:
        """Accumulate current GPU ``param.grad`` into the host FP32 buffer and optionally zero."""
        if not self.enabled:
            return
        t0 = time.perf_counter()
        assert self._bf16_stage is not None
        stage = self._bf16_stage
        for idx, (p, fp32_view) in enumerate(zip(self._params, self._slices)):
            g = p.grad
            if g is None:
                continue
            self._has_grad[idx] = True
            n = int(g.numel())
            if g.dtype == torch.bfloat16:
                st_view = stage.narrow(0, 0, n)
                g_flat = g.detach().reshape(-1) if g.is_contiguous() else g.detach().contiguous().view(-1)
                st_view.copy_(g_flat, non_blocking=False)
                fp32_view.add_(st_view)
            else:
                g_cpu = g.detach().to(device="cpu", dtype=torch.float32, non_blocking=False).reshape(-1)
                fp32_view.add_(g_cpu)
            if zero_model_grads:
                g.zero_()
        self._micro_since_flush = 0
        self.flush_count += 1
        self.total_flush_seconds += time.perf_counter() - t0

    def on_microbatch_end(self, *, is_optimizer_boundary: bool) -> bool:
        """Call after ``loss.backward()``; flushes intermediate BF16 grads every ``flush_interval``."""
        if not self.enabled:
            return False
        self._micro_since_flush += 1
        if not is_optimizer_boundary and self._micro_since_flush >= self.flush_interval:
            self.flush(zero_model_grads=True)
            return True
        return False

    @torch.no_grad()
    def finalize_to_model_grads(self, *, grad_denom: int) -> bool:
        """Flush remaining grads, divide by ``grad_denom`` in FP32, and write back to ``p.grad``."""
        if not self.enabled:
            return False
        t0 = time.perf_counter()
        assert self._flat_fp32 is not None and self._bf16_stage is not None
        if self._micro_since_flush > 0:
            self.flush(zero_model_grads=False)

        inv_denom = 1.0 / float(max(1, int(grad_denom)))
        self._flat_fp32.mul_(inv_denom)

        stage = self._bf16_stage
        for idx, (p, fp32_view) in enumerate(zip(self._params, self._slices)):
            if not self._has_grad[idx]:
                continue
            self._has_grad[idx] = False
            g = p.grad
            if g is None:
                g = torch.empty_like(p)
                p.grad = g
            n = int(g.numel())
            if g.dtype == torch.bfloat16:
                st_view = stage.narrow(0, 0, n)
                st_view.copy_(fp32_view)
                g.copy_(st_view.view_as(g), non_blocking=False)
            else:
                g.copy_(fp32_view.view_as(g).to(dtype=g.dtype), non_blocking=False)

        self._flat_fp32.zero_()
        self._micro_since_flush = 0
        self.step_finalize_count += 1
        self.total_finalize_seconds += time.perf_counter() - t0
        return True

    def stats(self) -> dict[str, Any]:
        return {
            "enabled": bool(self.enabled),
            "flush_interval": int(self.flush_interval),
            "flush_count": int(self.flush_count),
            "step_finalize_count": int(self.step_finalize_count),
            "total_flush_seconds": round(float(self.total_flush_seconds), 4),
            "total_finalize_seconds": round(float(self.total_finalize_seconds), 4),
            "host_gib": round(self.host_bytes / (1024.0 ** 3), 3),
        }
