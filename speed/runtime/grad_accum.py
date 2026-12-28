"""Zero-extra-peak-VRAM hierarchical FP32 gradient accumulator for large grad_accum.

When ``MODEL_DTYPE=bf16`` and ``GRAD_ACCUM_STEPS >= 32`` (especially ``2M``/``4M``
microbatches under U-MoLT ``num_loops=2``), 7-bit BF16 mantissa rounding swamps
coherent gradient coordinates once ``|S_k| > 128 * |g|``.

This accumulator periodically flushes BF16 ``param.grad`` into a flat host FP32
buffer using **double-buffered GPU-side bucketed FP32 accumulation overlapped with
asynchronous pinned-host PCIe H2D/D2H streams**:
  - 0 CPU BF16->FP32 arithmetic on CUDA (all casts, additions, and scaling run on GPU).
  - 0 synchronous per-parameter ``non_blocking=False`` PCIe barriers.
  - 0 H2D on the first flush of each step (direct overwrite), 0 D2H at finalize, and
    0 host ``zero_()`` between steps.
  - Transient ``<= 96 MiB`` GPU staging slabs allocated only at microbatch boundaries
    (after backward activations are freed), adding 0.00 GiB to peak training VRAM.
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any

import torch

DEFAULT_GRAD_ACCUM_BUCKET_MIB: float = 32.0
_TARGET_MAX_BF16_ADDS_PER_FLUSH: int = 32
_GPU_RESIDENT_SAFETY_MARGIN_BYTES: int = 4 << 30


def resolve_fp32_grad_accum_storage(
    raw: str | None,
    *,
    device: str = "cuda",
    buffer_bytes: int = 0,
    total_vram_bytes: int | None = None,
    est_peak_gib: float | None = None,
    prefer_gpu: bool | None = None,
) -> str:
    """Resolve FP32 grad accumulator storage (``'host'`` | ``'gpu'``).

    Under ``auto``, enables zero-PCIe GPU-resident FP32 storage ONLY on high-VRAM tiers
    (e.g. RTX PRO 6000 Blackwell 96 GiB, H100/A100 80 GiB+) with >= ``buffer_bytes + 4 GiB``
    spare VRAM headroom; otherwise keeps 0-extra-peak-VRAM pinned host storage.
    """
    mode = str("auto" if raw is None else raw).strip().lower()
    if mode == "":
        mode = "auto"
    if mode not in ("auto", "host", "gpu"):
        raise RuntimeError(
            f"FP32_GRAD_ACCUM_STORAGE must be one of auto|host|gpu, got {raw!r}"
        )
    use_cuda = str(device).startswith("cuda")
    if mode == "host" or not use_cuda:
        return "host"
    if mode == "gpu":
        return "gpu"

    if prefer_gpu is None or total_vram_bytes is None:
        from speed.runtime.gpu_tier import detect_active_gpu_tier

        detected = detect_active_gpu_tier(device)
        if detected is not None:
            prof, info = detected
            if prefer_gpu is None:
                prefer_gpu = prof.prefer_gpu_fp32_grad_accum
            if total_vram_bytes is None:
                total_vram_bytes = int(info["total_vram_bytes"])  # type: ignore[arg-type]

    if not prefer_gpu or total_vram_bytes is None or int(total_vram_bytes) <= 0:
        return "host"

    need_bytes = int(buffer_bytes) + _GPU_RESIDENT_SAFETY_MARGIN_BYTES
    if est_peak_gib is not None and float(est_peak_gib) > 0.0:
        headroom = int(total_vram_bytes) - int(float(est_peak_gib) * float(1 << 30))
        return "gpu" if headroom >= need_bytes else "host"
    # Conservative fallback when planner peak estimate is unavailable
    return "gpu" if (int(total_vram_bytes) >= (80 << 30) and int(buffer_bytes) <= int(0.15 * int(total_vram_bytes))) else "host"


def resolve_fp32_grad_flush_interval(
    raw: str | int,
    *,
    grad_accum_steps: int,
    model_dtype_label: str,
    bwd_passes_per_microbatch: int = 2,
) -> int:
    """Resolve ``FP32_GRAD_FLUSH_INTERVAL`` (``auto`` | ``0`` | positive int).

    Under ``auto``, chooses an interval that bounds coherent in-place BF16 gradient
    additions between flushes to ``<= 32`` (well below BF16's 128-add swamping knee):
    ``32`` for 1-loop training and ``16`` for 2-loop U-MoLT training.
    """
    bwd_passes = max(1, int(bwd_passes_per_microbatch))
    if isinstance(raw, int):
        val = raw
    else:
        s = str(raw).strip().lower()
        if s in ("", "auto"):
            if str(model_dtype_label).lower() in ("bf16", "bfloat16"):
                target_interval = max(1, _TARGET_MAX_BF16_ADDS_PER_FLUSH // bwd_passes)
                if int(grad_accum_steps) > target_interval and int(grad_accum_steps) >= 32:
                    return target_interval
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


@dataclass(frozen=True)
class _BucketSlice:
    param_idx: int
    param_offset: int
    bucket_offset: int
    length: int


@dataclass(frozen=True)
class _GradBucket:
    host_offset: int
    length: int
    slices: tuple[_BucketSlice, ...]


def _build_grad_buckets(
    params: list[torch.nn.Parameter],
    *,
    bucket_elems: int,
) -> tuple[list[_GradBucket], int]:
    """Partition deduplicated parameters into uniform ``<= bucket_elems`` FP32 buckets.

    Large tensors (e.g. ``wte.weight``) are split cleanly across consecutive buckets so
    transient GPU staging VRAM remains strictly bounded by ``bucket_elems``.
    """
    max_elems = max(1, int(bucket_elems))
    buckets: list[_GradBucket] = []
    cur_slices: list[_BucketSlice] = []
    cur_bucket_offset = 0
    cur_host_start = 0
    global_offset = 0

    def _emit_current() -> None:
        nonlocal cur_slices, cur_bucket_offset, cur_host_start
        if cur_slices:
            buckets.append(
                _GradBucket(
                    host_offset=cur_host_start,
                    length=cur_bucket_offset,
                    slices=tuple(cur_slices),
                )
            )
            cur_slices = []
            cur_bucket_offset = 0
            cur_host_start = global_offset

    for p_idx, p in enumerate(params):
        n = int(p.numel())
        p_off = 0
        while p_off < n:
            if cur_bucket_offset >= max_elems:
                _emit_current()
            take = min(n - p_off, max_elems - cur_bucket_offset)
            cur_slices.append(
                _BucketSlice(
                    param_idx=p_idx,
                    param_offset=p_off,
                    bucket_offset=cur_bucket_offset,
                    length=take,
                )
            )
            cur_bucket_offset += take
            global_offset += take
            p_off += take
            if cur_bucket_offset >= max_elems:
                _emit_current()

    _emit_current()
    return buckets, global_offset


class HierarchicalFP32GradAccumulator:
    """Two-level BF16 -> host FP32 gradient accumulator (GPU-bucketed async PCIe on CUDA)."""

    def __init__(
        self,
        model: Any,
        *,
        flush_interval: int,
        device: str = "cuda",
        bucket_mb: float = DEFAULT_GRAD_ACCUM_BUCKET_MIB,
        storage: str = "auto",
        est_peak_gib: float | None = None,
    ) -> None:
        self.flush_interval = max(0, int(flush_interval))
        self.enabled = self.flush_interval > 0
        self.device = str(device)
        self._use_cuda = self.device.startswith("cuda") and torch.cuda.is_available()
        self.bucket_mb = float(bucket_mb)
        if not (self.bucket_mb > 0.0):
            raise ValueError(f"bucket_mb must be > 0, got {bucket_mb!r}")

        self._params: list[torch.nn.Parameter] = []
        self._buckets: list[_GradBucket] = []
        self._host_bucket_views: list[torch.Tensor] = []
        self._bucket_written: list[bool] = []
        self._has_grad: list[bool] = []
        self._flat_fp32: torch.Tensor | None = None
        self._pinned_host: bool = False
        self._gpu_resident: bool = False
        self._max_bucket_len: int = 0

        self._h2d_stream: Any = None
        self._d2h_stream: Any = None
        self._cuda_device: torch.device | None = None

        self._micro_since_flush = 0
        self.flush_count = 0
        self.step_finalize_count = 0
        self.total_flush_seconds = 0.0
        self.total_finalize_seconds = 0.0
        self.last_step_flush_seconds = 0.0
        self.last_step_finalize_seconds = 0.0
        self._step_flush_seconds_accum = 0.0
        self.fast_path_hits = 0
        self.fallback_hits = 0
        self.last_fallback_reason: str | None = None

        if not self.enabled:
            return

        seen: set[int] = set()
        params: list[torch.nn.Parameter] = []
        for p in model.parameters():
            if not p.requires_grad:
                continue
            pid = id(p)
            if pid in seen:
                continue
            seen.add(pid)
            if int(p.numel()) <= 0:
                continue
            params.append(p)

        if not params:
            self.enabled = False
            return

        bucket_elems = max(1, int((self.bucket_mb * (1 << 20)) // 4))
        buckets, total_elems = _build_grad_buckets(params, bucket_elems=bucket_elems)
        if total_elems == 0 or not buckets:
            self.enabled = False
            return

        self._params = params
        self._buckets = buckets
        self._max_bucket_len = max(b.length for b in buckets)
        self._bucket_written = [False] * len(buckets)
        self._has_grad = [False] * len(params)

        if self._use_cuda:
            self._cuda_device = (
                params[0].device if params[0].is_cuda else torch.device(self.device)
            )
            resolved_storage = resolve_fp32_grad_accum_storage(
                storage,
                device=str(self._cuda_device),
                buffer_bytes=total_elems * 4,
                est_peak_gib=est_peak_gib,
            )
            if resolved_storage == "gpu":
                self._flat_fp32 = torch.empty(
                    total_elems, dtype=torch.float32, device=self._cuda_device
                )
                self._gpu_resident = True
                self._pinned_host = False
            else:
                try:
                    self._flat_fp32 = torch.empty(
                        total_elems, dtype=torch.float32, device="cpu", pin_memory=True
                    )
                    self._pinned_host = True
                except RuntimeError as exc:
                    self._flat_fp32 = torch.empty(total_elems, dtype=torch.float32, device="cpu")
                    self._pinned_host = False
                    self.fallback_hits += 1
                    self.last_fallback_reason = f"pinned_host_alloc_failed:{exc}"
                self._h2d_stream = torch.cuda.Stream(device=self._cuda_device)
                self._d2h_stream = torch.cuda.Stream(device=self._cuda_device)
        else:
            self._flat_fp32 = torch.empty(total_elems, dtype=torch.float32, device="cpu")
            self._pinned_host = False
            self._gpu_resident = False

        self._host_bucket_views = [
            self._flat_fp32.narrow(0, b.host_offset, b.length) for b in buckets
        ]

    @property
    def host_bytes(self) -> int:
        if not self.enabled or self._flat_fp32 is None or self._gpu_resident:
            return 0
        return int(self._flat_fp32.numel() * self._flat_fp32.element_size())

    @property
    def gpu_bytes(self) -> int:
        if not self.enabled or self._flat_fp32 is None or not self._gpu_resident:
            return 0
        return int(self._flat_fp32.numel() * self._flat_fp32.element_size())

    def reset(self) -> None:
        """Clear pending step accumulation state (e.g. after a skipped non-finite step)."""
        if not self.enabled:
            return
        self._micro_since_flush = 0
        self._step_flush_seconds_accum = 0.0
        for i in range(len(self._has_grad)):
            self._has_grad[i] = False
        for b_idx in range(len(self._bucket_written)):
            self._bucket_written[b_idx] = False

    def _prepare_flat_grad_views(self) -> list[torch.Tensor | None]:
        """Return contiguous 1D grad views (normalizing rare non-contiguous grads in place)."""
        views: list[torch.Tensor | None] = []
        for idx, p in enumerate(self._params):
            g = p.grad
            if g is None:
                views.append(None)
                continue
            self._has_grad[idx] = True
            if not g.is_contiguous():
                g = g.contiguous()
                p.grad = g
            views.append(g.detach().view(-1))
        return views

    @staticmethod
    def _pack_bucket_to_fp32(
        bucket: _GradBucket,
        grad_views: list[torch.Tensor | None],
        dst_fp32: torch.Tensor,
    ) -> None:
        """Pack a bucket's heterogeneous param grads into contiguous FP32 ``dst_fp32``."""
        if len(bucket.slices) == 1:
            sl = bucket.slices[0]
            gv = grad_views[sl.param_idx]
            if gv is None:
                dst_fp32.zero_()
            else:
                dst_fp32.copy_(gv.narrow(0, sl.param_offset, sl.length))
            return

        by_dtype: dict[torch.dtype, tuple[list[torch.Tensor], list[torch.Tensor]]] = {}
        zero_dsts: list[torch.Tensor] = []
        for sl in bucket.slices:
            dst_slice = dst_fp32.narrow(0, sl.bucket_offset, sl.length)
            gv = grad_views[sl.param_idx]
            if gv is None:
                zero_dsts.append(dst_slice)
            else:
                src_slice = gv.narrow(0, sl.param_offset, sl.length)
                pair = by_dtype.get(src_slice.dtype)
                if pair is None:
                    by_dtype[src_slice.dtype] = ([dst_slice], [src_slice])
                else:
                    pair[0].append(dst_slice)
                    pair[1].append(src_slice)

        if zero_dsts:
            torch._foreach_zero_(zero_dsts)
        for dst_list, src_list in by_dtype.values():
            torch._foreach_copy_(dst_list, src_list)

    def _unpack_fp32_to_grads(
        self,
        bucket: _GradBucket,
        grad_views: list[torch.Tensor | None],
        src_fp32: torch.Tensor,
    ) -> None:
        """Unpack contiguous FP32 ``src_fp32`` back into active ``p.grad`` tensors."""
        if len(bucket.slices) == 1:
            sl = bucket.slices[0]
            if self._has_grad[sl.param_idx]:
                gv = grad_views[sl.param_idx]
                assert gv is not None
                gv.narrow(0, sl.param_offset, sl.length).copy_(src_fp32)
            return

        by_dtype: dict[torch.dtype, tuple[list[torch.Tensor], list[torch.Tensor]]] = {}
        for sl in bucket.slices:
            if not self._has_grad[sl.param_idx]:
                continue
            gv = grad_views[sl.param_idx]
            assert gv is not None
            dst_slice = gv.narrow(0, sl.param_offset, sl.length)
            src_slice = src_fp32.narrow(0, sl.bucket_offset, sl.length)
            pair = by_dtype.get(dst_slice.dtype)
            if pair is None:
                by_dtype[dst_slice.dtype] = ([dst_slice], [src_slice])
            else:
                pair[0].append(dst_slice)
                pair[1].append(src_slice)

        for dst_list, src_list in by_dtype.values():
            torch._foreach_copy_(dst_list, src_list)

    @staticmethod
    def _zero_grad_views(grad_views: list[torch.Tensor | None]) -> None:
        by_dtype: dict[torch.dtype, list[torch.Tensor]] = {}
        for gv in grad_views:
            if gv is not None:
                by_dtype.setdefault(gv.dtype, []).append(gv)
        for tensors in by_dtype.values():
            torch._foreach_zero_(tensors)

    @staticmethod
    def _scale_grad_views(grad_views: list[torch.Tensor | None], scale: float) -> None:
        by_dtype: dict[torch.dtype, list[torch.Tensor]] = {}
        for gv in grad_views:
            if gv is not None:
                by_dtype.setdefault(gv.dtype, []).append(gv)
        for tensors in by_dtype.values():
            torch._foreach_mul_(tensors, scale)

    def _flush_cuda(self, grad_views: list[torch.Tensor | None], *, zero_model_grads: bool) -> None:
        assert self._cuda_device is not None
        assert self._h2d_stream is not None and self._d2h_stream is not None
        dev = self._cuda_device
        compute_stream = torch.cuda.current_stream(dev)
        h2d_stream = self._h2d_stream
        d2h_stream = self._d2h_stream

        n_buckets = len(self._buckets)
        need_any_h2d = any(self._bucket_written)

        # Transient GPU staging slabs allocated only between microbatches (0 extra peak VRAM).
        fp32_slabs = (
            torch.empty(self._max_bucket_len, dtype=torch.float32, device=dev),
            torch.empty(self._max_bucket_len, dtype=torch.float32, device=dev),
        )
        pack_slab = (
            torch.empty(self._max_bucket_len, dtype=torch.float32, device=dev)
            if need_any_h2d
            else None
        )

        # Ensure previous step's / flush's DMA finished before reusing host buffer.
        h2d_stream.wait_stream(d2h_stream)
        h2d_stream.wait_stream(compute_stream)
        d2h_stream.wait_stream(compute_stream)

        h2d_done = [torch.cuda.Event(), torch.cuda.Event()]
        comp_done = [torch.cuda.Event(), torch.cuda.Event()]
        d2h_done = [torch.cuda.Event(), torch.cuda.Event()]
        d2h_in_flight = [False, False]

        if need_any_h2d and self._bucket_written[0]:
            b0 = self._buckets[0]
            with torch.cuda.stream(h2d_stream):
                fp32_slabs[0].narrow(0, 0, b0.length).copy_(
                    self._host_bucket_views[0], non_blocking=self._pinned_host
                )
                h2d_done[0].record(h2d_stream)

        for b_idx, bucket in enumerate(self._buckets):
            slot = b_idx & 1
            next_idx = b_idx + 1
            next_slot = next_idx & 1
            length = bucket.length
            slab_view = fp32_slabs[slot].narrow(0, 0, length)

            if next_idx < n_buckets and self._bucket_written[next_idx]:
                b_next = self._buckets[next_idx]
                with torch.cuda.stream(h2d_stream):
                    if d2h_in_flight[next_slot]:
                        h2d_stream.wait_event(d2h_done[next_slot])
                    fp32_slabs[next_slot].narrow(0, 0, b_next.length).copy_(
                        self._host_bucket_views[next_idx], non_blocking=self._pinned_host
                    )
                    h2d_done[next_slot].record(h2d_stream)

            if self._bucket_written[b_idx]:
                assert pack_slab is not None
                pack_view = pack_slab.narrow(0, 0, length)
                self._pack_bucket_to_fp32(bucket, grad_views, pack_view)
                compute_stream.wait_event(h2d_done[slot])
                slab_view.add_(pack_view)
            else:
                if d2h_in_flight[slot]:
                    compute_stream.wait_event(d2h_done[slot])
                self._pack_bucket_to_fp32(bucket, grad_views, slab_view)
                self._bucket_written[b_idx] = True

            comp_done[slot].record(compute_stream)
            with torch.cuda.stream(d2h_stream):
                d2h_stream.wait_event(comp_done[slot])
                self._host_bucket_views[b_idx].copy_(slab_view, non_blocking=self._pinned_host)
                d2h_done[slot].record(d2h_stream)
                d2h_in_flight[slot] = True

        if zero_model_grads:
            self._zero_grad_views(grad_views)

        # Keep transient slabs alive across async streams without stalling CPU.
        for s in fp32_slabs:
            s.record_stream(h2d_stream)
            s.record_stream(d2h_stream)
        compute_stream.wait_stream(d2h_stream)
        compute_stream.wait_stream(h2d_stream)
        self.fast_path_hits += 1

    def _flush_on_device(self, grad_views: list[torch.Tensor | None], *, zero_model_grads: bool) -> None:
        assert self._flat_fp32 is not None
        dev = self._flat_fp32.device
        stage = torch.empty(self._max_bucket_len, dtype=torch.float32, device=dev)
        for b_idx, bucket in enumerate(self._buckets):
            buf_view = self._host_bucket_views[b_idx]
            if self._bucket_written[b_idx]:
                stage_view = stage.narrow(0, 0, bucket.length)
                self._pack_bucket_to_fp32(bucket, grad_views, stage_view)
                buf_view.add_(stage_view)
            else:
                self._pack_bucket_to_fp32(bucket, grad_views, buf_view)
                self._bucket_written[b_idx] = True
        if zero_model_grads:
            self._zero_grad_views(grad_views)
        self.fast_path_hits += 1

    @torch.no_grad()
    def flush(self, *, zero_model_grads: bool = True) -> None:
        """Accumulate current ``param.grad`` into host/GPU FP32 buffer and optionally zero."""
        if not self.enabled:
            return
        t0 = time.perf_counter()
        grad_views = self._prepare_flat_grad_views()
        if any(gv is not None for gv in grad_views):
            if self._use_cuda and not self._gpu_resident:
                self._flush_cuda(grad_views, zero_model_grads=zero_model_grads)
            else:
                self._flush_on_device(grad_views, zero_model_grads=zero_model_grads)
        self._micro_since_flush = 0
        self.flush_count += 1
        dt = time.perf_counter() - t0
        self.total_flush_seconds += dt
        self._step_flush_seconds_accum += dt

    def on_microbatch_end(self, *, is_optimizer_boundary: bool) -> bool:
        """Call after ``loss.backward()``; flushes intermediate BF16 grads every ``flush_interval``."""
        if not self.enabled:
            return False
        self._micro_since_flush += 1
        if not is_optimizer_boundary and self._micro_since_flush >= self.flush_interval:
            self.flush(zero_model_grads=True)
            return True
        return False

    def _finalize_cuda(
        self,
        pack_grad_views: list[torch.Tensor | None],
        unpack_grad_views: list[torch.Tensor | None],
        *,
        add_current_grads: bool,
        inv_denom: float,
    ) -> None:
        assert self._cuda_device is not None
        assert self._h2d_stream is not None and self._d2h_stream is not None
        dev = self._cuda_device
        compute_stream = torch.cuda.current_stream(dev)
        h2d_stream = self._h2d_stream
        d2h_stream = self._d2h_stream

        n_buckets = len(self._buckets)
        fp32_slabs = (
            torch.empty(self._max_bucket_len, dtype=torch.float32, device=dev),
            torch.empty(self._max_bucket_len, dtype=torch.float32, device=dev),
        )
        pack_slab = (
            torch.empty(self._max_bucket_len, dtype=torch.float32, device=dev)
            if add_current_grads
            else None
        )

        # Wait for the last mid-step flush's D2H to land in host memory before reading.
        h2d_stream.wait_stream(d2h_stream)
        h2d_stream.wait_stream(compute_stream)

        h2d_done = [torch.cuda.Event(), torch.cuda.Event()]
        comp_done = [torch.cuda.Event(), torch.cuda.Event()]
        comp_in_flight = [False, False]

        if self._bucket_written[0]:
            b0 = self._buckets[0]
            with torch.cuda.stream(h2d_stream):
                fp32_slabs[0].narrow(0, 0, b0.length).copy_(
                    self._host_bucket_views[0], non_blocking=self._pinned_host
                )
                h2d_done[0].record(h2d_stream)

        need_scale = inv_denom != 1.0
        for b_idx, bucket in enumerate(self._buckets):
            slot = b_idx & 1
            next_idx = b_idx + 1
            next_slot = next_idx & 1
            length = bucket.length
            slab_view = fp32_slabs[slot].narrow(0, 0, length)

            if next_idx < n_buckets and self._bucket_written[next_idx]:
                b_next = self._buckets[next_idx]
                with torch.cuda.stream(h2d_stream):
                    if comp_in_flight[next_slot]:
                        h2d_stream.wait_event(comp_done[next_slot])
                    fp32_slabs[next_slot].narrow(0, 0, b_next.length).copy_(
                        self._host_bucket_views[next_idx], non_blocking=self._pinned_host
                    )
                    h2d_done[next_slot].record(h2d_stream)

            if self._bucket_written[b_idx]:
                if add_current_grads:
                    assert pack_slab is not None
                    pack_view = pack_slab.narrow(0, 0, length)
                    self._pack_bucket_to_fp32(bucket, pack_grad_views, pack_view)
                    compute_stream.wait_event(h2d_done[slot])
                    slab_view.add_(pack_view)
                else:
                    compute_stream.wait_event(h2d_done[slot])
                if need_scale:
                    slab_view.mul_(inv_denom)
                self._unpack_fp32_to_grads(bucket, unpack_grad_views, slab_view)
                comp_done[slot].record(compute_stream)
                comp_in_flight[slot] = True
            elif add_current_grads and need_scale:
                assert pack_slab is not None
                pack_view = pack_slab.narrow(0, 0, length)
                self._pack_bucket_to_fp32(bucket, pack_grad_views, pack_view)
                pack_view.mul_(inv_denom)
                self._unpack_fp32_to_grads(bucket, unpack_grad_views, pack_view)

        for s in fp32_slabs:
            s.record_stream(h2d_stream)
        compute_stream.wait_stream(h2d_stream)
        self.fast_path_hits += 1

    def _finalize_on_device(
        self,
        pack_grad_views: list[torch.Tensor | None],
        unpack_grad_views: list[torch.Tensor | None],
        *,
        add_current_grads: bool,
        inv_denom: float,
    ) -> None:
        assert self._flat_fp32 is not None
        dev = self._flat_fp32.device
        stage = torch.empty(self._max_bucket_len, dtype=torch.float32, device=dev)
        need_scale = inv_denom != 1.0
        for b_idx, bucket in enumerate(self._buckets):
            buf_view = self._host_bucket_views[b_idx]
            if self._bucket_written[b_idx]:
                if add_current_grads:
                    stage_view = stage.narrow(0, 0, bucket.length)
                    self._pack_bucket_to_fp32(bucket, pack_grad_views, stage_view)
                    buf_view.add_(stage_view)
                if need_scale:
                    buf_view.mul_(inv_denom)
                self._unpack_fp32_to_grads(bucket, unpack_grad_views, buf_view)
            elif add_current_grads and need_scale:
                stage_view = stage.narrow(0, 0, bucket.length)
                self._pack_bucket_to_fp32(bucket, pack_grad_views, stage_view)
                stage_view.mul_(inv_denom)
                self._unpack_fp32_to_grads(bucket, unpack_grad_views, stage_view)
        self.fast_path_hits += 1

    @torch.no_grad()
    def finalize_to_model_grads(self, *, grad_denom: int) -> bool:
        """Fold remaining grads with FP32 buffer, divide by ``grad_denom``, write back to ``p.grad``."""
        if not self.enabled:
            return False
        t0 = time.perf_counter()
        add_current = self._micro_since_flush > 0
        inv_denom = 1.0 / float(max(1, int(grad_denom)))

        # Prepare current grad views first (records _has_grad for any newly populated params).
        grad_views = self._prepare_flat_grad_views()
        any_written = any(self._bucket_written)

        if not any_written:
            # Zero mid-step flushes occurred -> pure in-place GPU/CPU path, 0 PCIe traffic.
            if add_current and inv_denom != 1.0:
                self._scale_grad_views(grad_views, inv_denom)
            if add_current:
                self.flush_count += 1
        else:
            # Keep pack_views=None for params without a current-tail grad so _pack_bucket_to_fp32
            # zeros their slice instead of adding uninitialized empty_like memory into FP32 accum.
            pack_views = grad_views
            unpack_views = list(grad_views)
            for idx, p in enumerate(self._params):
                if self._has_grad[idx] and unpack_views[idx] is None:
                    g = torch.empty_like(p)
                    p.grad = g
                    unpack_views[idx] = g.detach().view(-1)
            if self._use_cuda and not self._gpu_resident:
                self._finalize_cuda(
                    pack_views, unpack_views, add_current_grads=add_current, inv_denom=inv_denom
                )
            else:
                self._finalize_on_device(
                    pack_views, unpack_views, add_current_grads=add_current, inv_denom=inv_denom
                )
            if add_current:
                self.flush_count += 1

        # Reset per-step flags without touching host memory (next step's first flush overwrites).
        for idx in range(len(self._has_grad)):
            self._has_grad[idx] = False
        for b_idx in range(len(self._bucket_written)):
            self._bucket_written[b_idx] = False
        self._micro_since_flush = 0
        self.step_finalize_count += 1

        dt = time.perf_counter() - t0
        self.total_finalize_seconds += dt
        self.last_step_finalize_seconds = dt
        self.last_step_flush_seconds = self._step_flush_seconds_accum
        self._step_flush_seconds_accum = 0.0
        return True

    def stats(self) -> dict[str, Any]:
        return {
            "enabled": bool(self.enabled),
            "flush_interval": int(self.flush_interval),
            "bucket_mb": float(self.bucket_mb),
            "bucket_count": len(self._buckets),
            "storage": "gpu" if self._gpu_resident else "host",
            "pinned_host": bool(self._pinned_host),
            "flush_count": int(self.flush_count),
            "step_finalize_count": int(self.step_finalize_count),
            "fast_path_hits": int(self.fast_path_hits),
            "fallback_hits": int(self.fallback_hits),
            "last_fallback_reason": self.last_fallback_reason,
            "total_flush_seconds": round(float(self.total_flush_seconds), 4),
            "total_finalize_seconds": round(float(self.total_finalize_seconds), 4),
            "last_step_flush_seconds": round(float(self.last_step_flush_seconds), 4),
            "last_step_finalize_seconds": round(float(self.last_step_finalize_seconds), 4),
            "host_gib": round(self.host_bytes / (1024.0 ** 3), 3),
            "gpu_gib": round(self.gpu_bytes / (1024.0 ** 3), 3),
        }
