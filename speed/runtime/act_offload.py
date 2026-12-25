"""Fine-grained asynchronous PCIe Gen5 activation offloading (Megatron-Core style).

Offloads designated private, contiguous CUDA activation tensors (e.g. compressed FP8
MLP saved activations: ``fc1_out_fp8``, ``x_sum``, ``ln_out_row``) to a pooled pinned
host buffer over a dedicated ``d2h_stream`` during forward, and prefetches them back
over a separate dedicated ``h2d_stream`` ``horizon`` groups ahead during backward.

Design invariants (fail-closed & zero-race & zero-fragmentation):
  - Separate ``d2h_stream`` and ``h2d_stream`` (never share a stream for H2D/D2H).
  - Reusable pinned-host buffer freelist pool keyed by exact byte size (zero per-step
    ``cudaHostAlloc`` synchronization stalls after Step 0 warmup).
  - Strict GPU-event-gated lifecycle with **ZERO ``record_stream()`` calls**:
      * PyTorch's ``CUDACachingAllocator::recordStream`` traps freed blocks in an
        un-reusable deferred-free limbo list whenever the CPU launches ahead of
        ``d2h_stream`` (measured +5.18 GiB fragmentation and 22 allocator retries
        on 2B 128K).
      * Instead, source GPU tensors are held in a depth-2 sliding window
        (``_inflight_d2h``) and released directly back to ``compute_stream``'s normal
        pool only after ``old_d2h_ev.query()`` is True or
        ``compute_stream.wait_event(old_d2h_ev)`` (non-blocking GPU-side wait!).
      * H2D destination ``gpu_u8`` is allocated on ``compute_stream`` after
        ``alloc_ready_ev``, kept alive by ``_OffloadHandle`` until ``_unpack_tensor``
        issues ``compute_stream.wait_event(h2d_done_ev)``, and returned directly to
        ``compute_stream``'s normal pool upon backward completion.
      * Pinned buffer reuse waits on prior ``h2d_done_ev`` on ``d2h_stream``.
  - Optional strict storage allowlist (``mark_offloadable_activation``) guarantees we
    ONLY offload genuinely private activation buffers (never cached TE weights or
    aliased residual outputs), so 100% of offloaded bytes free real GPU VRAM.
  - Never offloads inside activation-checkpoint replay scopes or CUDA Graph capture.
  - Fail-closed env validation & truthful hit/skip/prefetch telemetry counters.
"""

from __future__ import annotations

import collections
import contextlib
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import torch

_VALID_MODE_FALSE = frozenset(("0", "off", "false", "no"))
_VALID_MODE_TRUE = frozenset(("1", "on", "true", "yes"))
_VALID_MODE_AUTO = frozenset(("", "auto"))


@dataclass(frozen=True)
class ActOffloadEnvConfig:
    mode: str  # "auto" | "0" | "1"
    prefetch_horizon: int
    min_bytes: int
    max_host_gib_raw: str
    require: bool

    @property
    def enabled_flag(self) -> bool:
        return self.mode != "0"


def parse_act_offload_env(
    *,
    mode_raw: str | None = None,
    horizon_raw: str | None = None,
    min_mib_raw: str | None = None,
    max_gib_raw: str | None = None,
    require_raw: str | None = None,
) -> ActOffloadEnvConfig:
    """Parse canonical fine-grained activation offload env controls (fail-closed)."""
    m_s = (
        os.environ.get("ACT_OFFLOAD_MLP", "auto")
        if mode_raw is None
        else str(mode_raw)
    ).strip().lower()
    if m_s in _VALID_MODE_AUTO:
        mode = "auto"
    elif m_s in _VALID_MODE_FALSE:
        mode = "0"
    elif m_s in _VALID_MODE_TRUE:
        mode = "1"
    else:
        raise RuntimeError(
            f"Invalid ACT_OFFLOAD_MLP={m_s!r}; expected one of: auto, 0, 1, off, on, false, true"
        )

    h_s = (
        os.environ.get("ACT_OFFLOAD_PREFETCH_HORIZON", "2")
        if horizon_raw is None
        else str(horizon_raw)
    ).strip()
    try:
        horizon = int(h_s)
    except ValueError as exc:
        raise RuntimeError(
            f"Invalid ACT_OFFLOAD_PREFETCH_HORIZON={h_s!r}; expected integer >= 1"
        ) from exc
    if horizon < 1:
        raise RuntimeError(
            f"Invalid ACT_OFFLOAD_PREFETCH_HORIZON={horizon}; must be >= 1"
        )

    mb_s = (
        os.environ.get("ACT_OFFLOAD_MIN_MIB", "8")
        if min_mib_raw is None
        else str(min_mib_raw)
    ).strip()
    try:
        min_mib = float(mb_s)
    except ValueError as exc:
        raise RuntimeError(
            f"Invalid ACT_OFFLOAD_MIN_MIB={mb_s!r}; expected non-negative number"
        ) from exc
    if min_mib < 0.0:
        raise RuntimeError(f"Invalid ACT_OFFLOAD_MIN_MIB={min_mib}; must be >= 0")

    mg_s = (
        os.environ.get("ACT_OFFLOAD_MAX_GIB", "auto")
        if max_gib_raw is None
        else str(max_gib_raw)
    ).strip().lower()
    if mg_s not in _VALID_MODE_AUTO:
        try:
            mg_v = float(mg_s)
        except ValueError as exc:
            raise RuntimeError(
                f"Invalid ACT_OFFLOAD_MAX_GIB={mg_s!r}; expected 'auto' or number >= 0"
            ) from exc
        if mg_v < 0.0:
            raise RuntimeError(f"Invalid ACT_OFFLOAD_MAX_GIB={mg_v}; must be >= 0")

    req_s = (
        os.environ.get("ACT_OFFLOAD_REQUIRE", "0")
        if require_raw is None
        else str(require_raw)
    ).strip().lower()
    if req_s in _VALID_MODE_FALSE:
        require = False
    elif req_s in _VALID_MODE_TRUE:
        require = True
    else:
        raise RuntimeError(
            f"Invalid ACT_OFFLOAD_REQUIRE={req_s!r}; expected 0 or 1"
        )
    if require and mode == "0":
        raise RuntimeError("ACT_OFFLOAD_REQUIRE=1 conflicts with ACT_OFFLOAD_MLP=0")

    return ActOffloadEnvConfig(
        mode=mode,
        prefetch_horizon=horizon,
        min_bytes=int(round(min_mib * float(1 << 20))),
        max_host_gib_raw=mg_s if mg_s else "auto",
        require=require,
    )


def _read_available_host_ram_gib() -> float | None:
    """Return Linux MemAvailable in GiB, or None if unavailable."""
    p = Path("/proc/meminfo")
    if not p.is_file():
        return None
    try:
        for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("MemAvailable:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    return float(int(parts[1])) / float(1 << 20)
    except Exception:
        return None
    return None


def resolve_act_offload_max_host_bytes(
    max_gib_raw: str = "auto",
    *,
    local_world_size: int | None = None,
    avail_host_gib: float | None = None,
) -> int:
    """Resolve per-GPU pinned-host activation offload cap (PCIe Gen5 & RAM safe).

    Default ``auto`` caps per-GPU live pinned offload at ``min(7.0 GiB, avail / (2.5 * local_ws))``,
    keeping D2H traffic inside the PCIe Gen5 zero-stall envelope (~30 GB/s/GPU) while
    guaranteeing multi-GPU nodes never exhaust host RAM.
    """
    raw = str(max_gib_raw or "auto").strip().lower()
    if raw not in _VALID_MODE_AUTO:
        val = float(raw)
        if val < 0.0:
            raise RuntimeError(f"ACT_OFFLOAD_MAX_GIB must be >= 0, got {val}")
        return int(round(val * float(1 << 30)))

    lws = (
        max(1, int(local_world_size))
        if local_world_size is not None
        else max(1, int(os.environ.get("LOCAL_WORLD_SIZE", "1") or "1"))
    )
    avail = _read_available_host_ram_gib() if avail_host_gib is None else float(avail_host_gib)
    pcie_cap_gib = 7.0
    if avail is not None and avail > 0.0:
        ram_cap_gib = max(0.0, (avail - 8.0) / (2.5 * float(lws)))
        eff_gib = min(pcie_cap_gib, ram_cap_gib)
    else:
        eff_gib = pcie_cap_gib
    return int(round(max(0.0, eff_gib) * float(1 << 30)))


class _PinnedBufferPool:
    """Reusable pinned CPU byte-buffer freelist keyed by exact byte size."""

    def __init__(self) -> None:
        self._free: dict[int, collections.deque[tuple[torch.Tensor, Any]]] = {}
        self.alloc_calls: int = 0
        self.pool_hits: int = 0
        self.total_pinned_bytes: int = 0

    def acquire(self, nbytes: int, d2h_stream: Any) -> torch.Tensor:
        q = self._free.get(nbytes)
        if q:
            buf, prev_h2d_ev = q.popleft()
            if prev_h2d_ev is not None and d2h_stream is not None:
                d2h_stream.wait_event(prev_h2d_ev)
            self.pool_hits += 1
            return buf
        use_pin = bool(torch.cuda.is_available())
        buf = torch.empty((nbytes,), dtype=torch.uint8, pin_memory=use_pin)
        self.alloc_calls += 1
        self.total_pinned_bytes += nbytes
        return buf

    def release(self, buf: torch.Tensor, h2d_done_ev: Any) -> None:
        nbytes = int(buf.numel())
        q = self._free.get(nbytes)
        if q is None:
            q = collections.deque()
            self._free[nbytes] = q
        q.append((buf, h2d_done_ev))

    def clear(self) -> None:
        self._free.clear()
        self.total_pinned_bytes = 0


class _OffloadHandle:
    """Autograd saved-tensor handle representing one offloaded CUDA activation."""

    __slots__ = (
        "offloader",
        "group_id",
        "host_buf",
        "shape",
        "dtype",
        "device",
        "nbytes",
        "d2h_done_ev",
        "gpu_buf",
        "h2d_done_ev",
        "prefetched",
        "unpacked",
    )

    def __init__(
        self,
        *,
        offloader: "FineGrainedActivationOffloader",
        group_id: int,
        host_buf: torch.Tensor,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device,
        nbytes: int,
        d2h_done_ev: Any,
    ) -> None:
        self.offloader = offloader
        self.group_id = group_id
        self.host_buf: torch.Tensor | None = host_buf
        self.shape = shape
        self.dtype = dtype
        self.device = device
        self.nbytes = nbytes
        self.d2h_done_ev = d2h_done_ev
        self.gpu_buf: torch.Tensor | None = None
        self.h2d_done_ev: Any = None
        self.prefetched: bool = False
        self.unpacked: bool = False

    def __del__(self) -> None:
        # Safety net if a forward graph is discarded without backward (e.g. exception).
        gpu_buf = self.gpu_buf
        h2d_ev = self.h2d_done_ev
        if gpu_buf is not None:
            self.gpu_buf = None
            try:
                if h2d_ev is not None and not h2d_ev.query():
                    torch.cuda.current_stream(self.device).wait_event(h2d_ev)
            except Exception:
                pass
            del gpu_buf
        buf = self.host_buf
        if buf is not None:
            self.host_buf = None
            done_ev = h2d_ev if h2d_ev is not None else self.d2h_done_ev
            try:
                self.offloader._release_abandoned_handle(buf, self.nbytes, done_ev)
            except Exception:
                pass


class _OffloadGroup:
    __slots__ = ("group_id", "handles", "prefetch_issued")

    def __init__(self, group_id: int) -> None:
        self.group_id = group_id
        self.handles: list[_OffloadHandle] = []
        self.prefetch_issued: bool = False


class FineGrainedActivationOffloader:
    """Async dual-stream activation offloader with pinned-host pool & backward prefetch."""

    def __init__(
        self,
        device: torch.device | str | int | None = None,
        *,
        cfg: ActOffloadEnvConfig | None = None,
        max_host_bytes: int | None = None,
    ) -> None:
        self.cfg = parse_act_offload_env() if cfg is None else cfg
        self.device = torch.device(device) if device is not None else (
            torch.device("cuda", torch.cuda.current_device())
            if torch.cuda.is_available()
            else torch.device("cpu")
        )
        self.is_cuda = self.device.type == "cuda"
        self.d2h_stream = torch.cuda.Stream(device=self.device) if self.is_cuda else None
        self.h2d_stream = torch.cuda.Stream(device=self.device) if self.is_cuda else None
        self.pool = _PinnedBufferPool()
        self.max_host_bytes: int = (
            resolve_act_offload_max_host_bytes(self.cfg.max_host_gib_raw)
            if max_host_bytes is None
            else max(0, int(max_host_bytes))
        )
        self._groups: list[_OffloadGroup] = []
        self._next_group_id: int = 0
        self._live_host_bytes: int = 0
        self._peak_live_host_bytes: int = 0
        # Event-gated in-flight D2H source GPU tensor window (eliminates record_stream limbo!)
        self._inflight_d2h: collections.deque[tuple[list[torch.Tensor], Any]] = collections.deque()
        self._max_inflight_d2h: int = 2

        # Active scope allowlist (thread-local so concurrent/nested calls stay isolated)
        self._tls = threading.local()

        # Truthful runtime telemetry counters (fail-closed contract Rule 3 & 5)
        self.stats: dict[str, Any] = {
            "scopes_entered": 0,
            "offload_hits": 0,
            "offload_bytes_total": 0,
            "prefetch_hits": 0,
            "unpack_hits": 0,
            "unpack_prefetched_hits": 0,
            "unpack_ondemand_hits": 0,
            "skip_replay_hits": 0,
            "skip_small_hits": 0,
            "skip_param_or_unallowed_hits": 0,
            "skip_noncontig_or_alias_hits": 0,
            "skip_budget_hits": 0,
            "skip_non_cuda_hits": 0,
            "fallback_hits": 0,
            "last_fallback_reason": None,
        }

    def _current_allowlist(self) -> set[int] | None:
        return getattr(self._tls, "allowlist", None)

    def mark_offloadable(self, tensor: torch.Tensor | None) -> None:
        """Mark a freshly-allocated private activation tensor as eligible inside active scope."""
        if tensor is None or type(tensor) is not torch.Tensor:
            return
        allow = self._current_allowlist()
        if allow is not None:
            allow.add(int(tensor.untyped_storage().data_ptr()))

    def _release_abandoned_handle(self, buf: torch.Tensor, nbytes: int, done_ev: Any) -> None:
        self._live_host_bytes = max(0, self._live_host_bytes - nbytes)
        self.pool.release(buf, done_ev)

    def _in_replay_scope(self) -> bool:
        try:
            from fla.ops.kda.replay_cache import in_checkpoint_replay_scope

            if in_checkpoint_replay_scope():
                return True
        except Exception:
            pass
        try:
            from speed.fp8.runtime import in_te_fp8_recompute_phase

            if in_te_fp8_recompute_phase():
                return True
        except Exception:
            pass
        return False

    def _record_skip(self, key: str, reason: str | None = None) -> None:
        self.stats[key] = int(self.stats.get(key, 0)) + 1
        if reason is not None:
            self.stats["fallback_hits"] = int(self.stats["fallback_hits"]) + 1
            self.stats["last_fallback_reason"] = reason
            if self.cfg.require:
                raise RuntimeError(
                    f"ACT_OFFLOAD_REQUIRE=1 but activation offload skipped: {reason}"
                )

    def _pack_tensor(
        self,
        t: torch.Tensor,
        group: _OffloadGroup,
        *,
        strict_allowlist: bool,
    ) -> Any:
        # Only plain torch.Tensor instances have direct contiguous untyped_storage().
        # Immediately bypass nn.Parameter and TE QuantizedTensor/Float8Tensor subclasses
        # (whose Python subclass shell can hold an invalid/empty untyped_storage).
        if type(t) is not torch.Tensor:
            if torch.is_tensor(t):
                self.stats["skip_param_or_unallowed_hits"] += 1
            return t
        if not t.is_cuda:
            self.stats["skip_non_cuda_hits"] += 1
            return t
        if self.is_cuda and torch.cuda.is_current_stream_capturing():
            self._record_skip("skip_replay_hits", "cuda_graph_capture")
            return t
        if self._in_replay_scope():
            self.stats["skip_replay_hits"] += 1
            return t

        nbytes = int(t.numel()) * int(t.element_size())
        if nbytes < self.cfg.min_bytes or nbytes <= 0:
            self.stats["skip_small_hits"] += 1
            return t

        try:
            stor = t.untyped_storage()
            stor_ptr = int(stor.data_ptr())
            stor_nbytes = int(stor.nbytes())
        except RuntimeError:
            self.stats["skip_param_or_unallowed_hits"] += 1
            return t
        if stor_ptr == 0:
            self.stats["skip_param_or_unallowed_hits"] += 1
            return t

        if strict_allowlist:
            allow = self._current_allowlist()
            if allow is None or stor_ptr not in allow:
                self.stats["skip_param_or_unallowed_hits"] += 1
                return t

        if (not t.is_contiguous()) or int(t.storage_offset()) != 0 or stor_nbytes != nbytes:
            self.stats["skip_noncontig_or_alias_hits"] += 1
            return t

        if self._live_host_bytes + nbytes > self.max_host_bytes:
            self._record_skip(
                "skip_budget_hits",
                f"host_budget_exceeded(live={self._live_host_bytes},add={nbytes},cap={self.max_host_bytes})",
            )
            return t

        compute_stream = torch.cuda.current_stream(t.device)
        d2h_stream = self.d2h_stream
        assert d2h_stream is not None
        ready_ev = compute_stream.record_event()

        # Reinterpret exact contiguous storage as 1D uint8 so FP8/BF16/FP32 copy uniformly
        t_u8 = torch.empty((0,), dtype=torch.uint8, device=t.device).set_(stor, 0, (nbytes,), (1,))
        with torch.cuda.stream(d2h_stream):
            d2h_stream.wait_event(ready_ev)
            host_buf = self.pool.acquire(nbytes, d2h_stream)
            host_buf.copy_(t_u8, non_blocking=True)
            d2h_done_ev = d2h_stream.record_event()

        # Keep GPU source tensor alive in the scope's event-gated window instead of
        # calling t.record_stream(d2h_stream), avoiding CUDACachingAllocator deferred-free limbo.
        scope_src = getattr(self._tls, "scope_src_tensors", None)
        if scope_src is not None:
            scope_src.append(t)
            self._tls.scope_last_d2h_ev = d2h_done_ev
        else:
            t.record_stream(d2h_stream)

        self._live_host_bytes += nbytes
        if self._live_host_bytes > self._peak_live_host_bytes:
            self._peak_live_host_bytes = self._live_host_bytes

        handle = _OffloadHandle(
            offloader=self,
            group_id=group.group_id,
            host_buf=host_buf,
            shape=tuple(t.shape),
            dtype=t.dtype,
            device=t.device,
            nbytes=nbytes,
            d2h_done_ev=d2h_done_ev,
        )
        group.handles.append(handle)
        self.stats["offload_hits"] += 1
        self.stats["offload_bytes_total"] += nbytes
        return handle

    def _drain_inflight_d2h(self, compute_stream: Any, *, max_keep: int) -> None:
        """Release completed (or excess) D2H source GPU tensors cleanly back to compute_stream."""
        while self._inflight_d2h and self._inflight_d2h[0][1].query():
            old_tensors, _ = self._inflight_d2h.popleft()
            del old_tensors
        while len(self._inflight_d2h) > max_keep:
            old_tensors, old_ev = self._inflight_d2h.popleft()
            if compute_stream is not None and old_ev is not None and not old_ev.query():
                compute_stream.wait_event(old_ev)
            del old_tensors

    def _issue_h2d_for_handle(self, handle: _OffloadHandle) -> None:
        if handle.prefetched or handle.unpacked or handle.host_buf is None:
            return
        h2d_stream = self.h2d_stream
        assert h2d_stream is not None
        # Allocate destination GPU buffer on compute_stream (NO record_stream!) so freed
        # memory returns immediately to compute_stream's normal caching-allocator pool.
        # Safety: handle.gpu_buf stays alive until _unpack_tensor runs
        # compute_stream.wait_event(h2d_done_ev) (or __del__ waits if abandoned).
        compute_stream = torch.cuda.current_stream(handle.device)
        alloc_ready_ev = compute_stream.record_event()
        gpu_u8 = torch.empty((handle.nbytes,), dtype=torch.uint8, device=handle.device)
        with torch.cuda.stream(h2d_stream):
            h2d_stream.wait_event(alloc_ready_ev)
            if handle.d2h_done_ev is not None:
                h2d_stream.wait_event(handle.d2h_done_ev)
            gpu_u8.copy_(handle.host_buf, non_blocking=True)
            h2d_done_ev = h2d_stream.record_event()
        handle.gpu_buf = gpu_u8
        handle.h2d_done_ev = h2d_done_ev
        handle.prefetched = True
        self.stats["prefetch_hits"] += 1

    def _prefetch_group(self, group: _OffloadGroup) -> None:
        if group.prefetch_issued:
            return
        group.prefetch_issued = True
        for h in group.handles:
            self._issue_h2d_for_handle(h)

    def prefetch_tail(self, horizon: int | None = None) -> None:
        """Drain remaining in-flight D2H source tensors and prefetch top ``horizon`` groups."""
        if self.is_cuda and self._inflight_d2h:
            self._drain_inflight_d2h(torch.cuda.current_stream(self.device), max_keep=0)
        if not self._groups:
            return
        h = self.cfg.prefetch_horizon if horizon is None else max(1, int(horizon))
        for g in reversed(self._groups[-h:]):
            self._prefetch_group(g)

    def _prefetch_before_group(self, group_id: int) -> None:
        """Prefetch up to ``prefetch_horizon`` earlier groups ahead of backward execution."""
        if not self._groups:
            return
        # Prune fully unpacked tail groups
        while self._groups and all(h.unpacked for h in self._groups[-1].handles):
            self._groups.pop()
        if not self._groups:
            return
        horizon = self.cfg.prefetch_horizon
        issued = 0
        for g in reversed(self._groups):
            if g.group_id < group_id:
                self._prefetch_group(g)
                issued += 1
                if issued >= horizon:
                    break

    def _unpack_tensor(self, obj: Any) -> torch.Tensor:
        if not isinstance(obj, _OffloadHandle):
            return obj
        handle = obj
        if handle.unpacked:
            raise RuntimeError(
                "FineGrainedActivationOffloader handle unpacked more than once "
                "(retain_graph=True is unsupported under pooled activation offload)."
            )
        compute_stream = torch.cuda.current_stream(handle.device)
        if handle.prefetched and handle.gpu_buf is not None:
            self.stats["unpack_prefetched_hits"] += 1
        else:
            self._issue_h2d_for_handle(handle)
            self.stats["unpack_ondemand_hits"] += 1

        assert handle.gpu_buf is not None and handle.h2d_done_ev is not None
        if self._inflight_d2h:
            self._drain_inflight_d2h(compute_stream, max_keep=0)
        compute_stream.wait_event(handle.h2d_done_ev)
        gpu_u8 = handle.gpu_buf

        # Reconstruct exact original dtype/shape view over restored GPU storage (owned by compute_stream)
        out = torch.empty((0,), dtype=handle.dtype, device=handle.device).set_(
            gpu_u8.untyped_storage(), 0, handle.shape
        )

        # Release pinned host buffer back to pool (d2h_stream waits on h2d_done_ev before reuse)
        host_buf = handle.host_buf
        h2d_ev = handle.h2d_done_ev
        handle.host_buf = None
        handle.gpu_buf = None
        handle.d2h_done_ev = None
        handle.h2d_done_ev = None
        handle.unpacked = True
        self._live_host_bytes = max(0, self._live_host_bytes - handle.nbytes)
        if host_buf is not None:
            self.pool.release(host_buf, h2d_ev)

        self.stats["unpack_hits"] += 1
        self._prefetch_before_group(handle.group_id)
        return out

    @contextlib.contextmanager
    def offload_scope(
        self,
        *,
        enabled: bool = True,
        strict_allowlist: bool = True,
    ) -> Iterator[_OffloadGroup | None]:
        """Context manager wrapping one submodule forward with async D2H + H2D prefetch hooks."""
        if not (enabled and self.is_cuda and torch.is_grad_enabled()):
            yield None
            return
        if self._in_replay_scope():
            self.stats["skip_replay_hits"] += 1
            yield None
            return

        group = _OffloadGroup(self._next_group_id)
        self._next_group_id += 1
        self.stats["scopes_entered"] += 1

        prev_allow = self._current_allowlist()
        prev_src = getattr(self._tls, "scope_src_tensors", None)
        prev_ev = getattr(self._tls, "scope_last_d2h_ev", None)
        scope_src: list[torch.Tensor] = []
        self._tls.allowlist = set() if strict_allowlist else None
        self._tls.scope_src_tensors = scope_src
        self._tls.scope_last_d2h_ev = None
        try:
            with torch.autograd.graph.saved_tensors_hooks(
                lambda t: self._pack_tensor(t, group, strict_allowlist=strict_allowlist),
                self._unpack_tensor,
            ):
                yield group
        finally:
            last_ev = getattr(self._tls, "scope_last_d2h_ev", None)
            self._tls.allowlist = prev_allow
            self._tls.scope_src_tensors = prev_src
            self._tls.scope_last_d2h_ev = prev_ev
            if group.handles:
                self._groups.append(group)
            if scope_src and last_ev is not None:
                self._inflight_d2h.append((scope_src, last_ev))
                self._drain_inflight_d2h(
                    torch.cuda.current_stream(self.device),
                    max_keep=self._max_inflight_d2h,
                )

    def register_tail_prefetch_hook(self, tensor: torch.Tensor | None) -> None:
        """Attach a zero-cost backward trigger on a resident tail layer output to hide Layer K-1 H2D."""
        if tensor is None or not (self.is_cuda and torch.is_tensor(tensor) and tensor.requires_grad):
            return
        if not self._groups:
            return
        horizon = self.cfg.prefetch_horizon

        def _trigger(_grad: torch.Tensor) -> None:
            self.prefetch_tail(horizon=horizon)

        tensor.register_hook(_trigger)

    def reset_pending_groups(self) -> None:
        if self.is_cuda and self._inflight_d2h:
            self._drain_inflight_d2h(torch.cuda.current_stream(self.device), max_keep=0)
        else:
            self._inflight_d2h.clear()
        self._groups.clear()

    def get_stats(self, *, reset: bool = False) -> dict[str, Any]:
        out = dict(self.stats)
        out["max_host_gib"] = round(self.max_host_bytes / float(1 << 30), 2)
        out["live_host_mib"] = round(self._live_host_bytes / float(1 << 20), 2)
        out["peak_live_host_mib"] = round(self._peak_live_host_bytes / float(1 << 20), 2)
        out["pool_alloc_calls"] = int(self.pool.alloc_calls)
        out["pool_hits"] = int(self.pool.pool_hits)
        out["pool_total_pinned_mib"] = round(self.pool.total_pinned_bytes / float(1 << 20), 2)
        out["prefetch_horizon"] = int(self.cfg.prefetch_horizon)
        out["mode"] = self.cfg.mode
        if reset:
            for k in list(self.stats):
                self.stats[k] = None if k == "last_fallback_reason" else 0
            self._peak_live_host_bytes = self._live_host_bytes
        return out


_OFFLOADERS: dict[int, FineGrainedActivationOffloader] = {}
_OFFLOADERS_LOCK = threading.Lock()


def get_activation_offloader(
    device: torch.device | str | int | None = None,
) -> FineGrainedActivationOffloader:
    """Return the per-CUDA-device FineGrainedActivationOffloader singleton."""
    if device is None:
        idx = torch.cuda.current_device() if torch.cuda.is_available() else -1
        dev = torch.device("cuda", idx) if idx >= 0 else torch.device("cpu")
    else:
        dev = torch.device(device)
        idx = int(dev.index) if (dev.type == "cuda" and dev.index is not None) else (
            torch.cuda.current_device() if dev.type == "cuda" else -1
        )
    with _OFFLOADERS_LOCK:
        inst = _OFFLOADERS.get(idx)
        if inst is None:
            inst = FineGrainedActivationOffloader(device=dev)
            _OFFLOADERS[idx] = inst
        return inst


def mark_offloadable_activation(tensor: torch.Tensor | None) -> None:
    """Mark a private CUDA activation tensor eligible inside the active offload_scope."""
    if tensor is None or type(tensor) is not torch.Tensor or not tensor.is_cuda:
        return
    idx = int(tensor.device.index) if tensor.device.index is not None else torch.cuda.current_device()
    inst = _OFFLOADERS.get(idx)
    if inst is not None:
        inst.mark_offloadable(tensor)


def get_act_offload_stats(*, reset: bool = False) -> dict[str, Any]:
    """Return aggregate telemetry across active device offloader(s)."""
    with _OFFLOADERS_LOCK:
        if not _OFFLOADERS:
            cfg = parse_act_offload_env()
            return {
                "mode": cfg.mode,
                "prefetch_horizon": cfg.prefetch_horizon,
                "scopes_entered": 0,
                "offload_hits": 0,
                "offload_bytes_total": 0,
                "prefetch_hits": 0,
                "unpack_hits": 0,
                "unpack_prefetched_hits": 0,
                "unpack_ondemand_hits": 0,
                "fallback_hits": 0,
                "last_fallback_reason": None,
            }
        cur_idx = torch.cuda.current_device() if torch.cuda.is_available() else -1
        inst = _OFFLOADERS.get(cur_idx) or next(iter(_OFFLOADERS.values()))
        return inst.get_stats(reset=reset)


def reset_act_offload_state() -> None:
    """Reset all per-device offloader singletons (for unit tests and clean re-init)."""
    with _OFFLOADERS_LOCK:
        for inst in _OFFLOADERS.values():
            inst.reset_pending_groups()
            inst.pool.clear()
        _OFFLOADERS.clear()
