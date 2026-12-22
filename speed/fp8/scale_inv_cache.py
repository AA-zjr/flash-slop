"""Autograd-safe batched cache for Transformer Engine DelayedScaling FP8 ``scale_inv``.

Under TE ``DelayedScaling``, each FP8 quantizer's 1-element float32 ``scale`` tensor is
updated **only** during ``FP8GlobalStateManager.reduce_and_update_fp8_tensors(forward=...)``
(once per microbatch at the end of forward, and once per microbatch at the end of backward).
Without batching, our custom FP8 fusion sites call ``torch.reciprocal(q.scale)`` (and
``q.scale.detach().clone()``) ~1,800+ times per step, generating ~1,800 tiny 1-element
``aten::empty`` + ``reciprocal_kernel`` micro-launches.

This module replaces those ~1,800 per-site calls with a single batched refresh per phase
(``"fwd"`` / ``"bwd"``) hooked onto ``FP8GlobalStateManager.reduce_and_update_fp8_tensors``:

1. Allocate **one** fresh contiguous ``pair_buf = torch.empty((2, N), float32)`` per refresh.
2. Batch-copy all ``N`` live quantizer ``scale`` tensors into ``pair_buf[0]`` via a single
   ``torch._foreach_copy_`` multi-tensor kernel.
3. Compute ``torch.reciprocal(pair_buf[0], out=pair_buf[1])`` in a single CUDA kernel.
4. Publish immutable 1-element views ``(scale_snap, scale_inv)`` into the lookup table.

Because every refresh allocates a fresh ``pair_buf`` and **never** mutates a previously
published buffer in-place, slices saved by autograd (``ctx.save_for_backward``) stay 100%
immutable and bit-exact across future ``reduce_and_update_fp8_tensors`` updates. In addition,
every lookup verifies object identity (via weakref), ``data_ptr()``, and PyTorch tensor
``_version`` so external in-place mutations (e.g. ``load_state_dict`` or manual ``fill_``)
are detected immediately in O(1) without returning stale values.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Any
import weakref

import torch
from torch import Tensor

_VALID_PHASES = ("fwd", "bwd")


@dataclass(frozen=True)
class Fp8BatchScaleInvConfig:
    enabled: bool
    require: bool


def parse_fp8_batch_scale_inv_env() -> Fp8BatchScaleInvConfig:
    """Parse ``FP8_BATCH_SCALE_INV`` and ``FP8_REQUIRE_BATCH_SCALE_INV`` fail-closed."""
    raw_en = os.environ.get("FP8_BATCH_SCALE_INV", "1").strip()
    if raw_en not in ("0", "1"):
        raise RuntimeError(f"FP8_BATCH_SCALE_INV must be 0|1, got {raw_en!r}")
    raw_req = os.environ.get("FP8_REQUIRE_BATCH_SCALE_INV", "0").strip()
    if raw_req not in ("0", "1"):
        raise RuntimeError(f"FP8_REQUIRE_BATCH_SCALE_INV must be 0|1, got {raw_req!r}")
    enabled = raw_en == "1"
    require = raw_req == "1"
    if require and not enabled:
        raise RuntimeError(
            "FP8_REQUIRE_BATCH_SCALE_INV=1 is incompatible with FP8_BATCH_SCALE_INV=0"
        )
    return Fp8BatchScaleInvConfig(enabled=enabled, require=require)


@dataclass
class _RegisteredScale:
    ref: weakref.ReferenceType[Tensor]
    orig_shape: tuple[int, ...]
    phase: str


@dataclass
class _CacheEntry:
    ref: weakref.ReferenceType[Tensor]
    data_ptr: int
    version: int
    phase: str
    scale_snap: Tensor
    scale_inv: Tensor


def _is_non_delayed_active_recipe() -> bool:
    """Return True iff an active TE FP8 recipe is present and is NOT DelayedScaling."""
    from .runtime import USE_TE, get_fp8_recipe

    recipe = get_fp8_recipe()
    if recipe is None and USE_TE:
        try:
            from .te_compat import _te_FP8GlobalStateManager

            if _te_FP8GlobalStateManager is not None:
                recipe = getattr(_te_FP8GlobalStateManager, "FP8_RECIPE", None)
        except Exception:
            recipe = None
    if recipe is None:
        return False
    delayed_fn = getattr(recipe, "delayed", None)
    if callable(delayed_fn):
        return not bool(delayed_fn())
    # Unknown custom recipe without .delayed() method -> do not assume delayed semantics.
    return True


def _is_compiling() -> bool:
    compiler_mod = getattr(torch, "compiler", None)
    if compiler_mod is not None and callable(getattr(compiler_mod, "is_compiling", None)):
        return bool(compiler_mod.is_compiling())
    return False


def _is_graph_capturing(tensor: Tensor) -> bool:
    if not tensor.is_cuda:
        return False
    try:
        return bool(torch.cuda.is_current_stream_capturing())
    except Exception:
        return False


class FP8ScaleInvBatchCache:
    """Autograd-safe batched cache of ``(scale_snapshot, reciprocal(scale))`` views."""

    def __init__(self, *, check_global_recipe: bool = True) -> None:
        self._check_global_recipe = bool(check_global_recipe)
        self._registry: dict[str, dict[int, _RegisteredScale]] = {
            "fwd": {},
            "bwd": {},
        }
        self._entries: dict[int, _CacheEntry] = {}
        self._te_hook_installed: bool = False
        self._stats: dict[str, Any] = self._empty_stats()

    @staticmethod
    def _empty_stats() -> dict[str, Any]:
        return {
            "cache_hits": 0,
            "cold_misses": 0,
            "version_misses": 0,
            "refresh_calls": 0,
            "refresh_fwd_calls": 0,
            "refresh_bwd_calls": 0,
            "refreshed_tensors": 0,
            "invalidations": 0,
            "disabled_calls": 0,
            "fallback_hits": 0,
            "last_fallback_reason": None,
        }

    def set_te_hook_installed(self, installed: bool) -> None:
        self._te_hook_installed = bool(installed)

    @property
    def te_hook_installed(self) -> bool:
        return bool(self._te_hook_installed)

    def _fallback(self, scale: Tensor, reason: str, *, require: bool, count_fallback: bool = True) -> tuple[Tensor, Tensor]:
        if count_fallback:
            self._stats["fallback_hits"] += 1
            self._stats["last_fallback_reason"] = str(reason)
        if require:
            raise RuntimeError(
                f"FP8_REQUIRE_BATCH_SCALE_INV=1 failed: {reason} "
                f"(dtype={getattr(scale, 'dtype', None)}, shape={getattr(scale, 'shape', None)}, "
                f"device={getattr(scale, 'device', None)})"
            )
        with torch.no_grad():
            snap = scale.detach().clone()
            inv = torch.reciprocal(snap)
        return snap, inv

    def get_scale_and_inv(self, scale: Tensor, *, phase: str = "fwd") -> tuple[Tensor, Tensor]:
        """Return immutable ``(scale_snapshot, reciprocal(scale))`` views for ``scale``."""
        if phase not in _VALID_PHASES:
            raise ValueError(f"phase must be one of {_VALID_PHASES}, got {phase!r}")

        cfg = parse_fp8_batch_scale_inv_env()
        if not cfg.enabled:
            self._stats["disabled_calls"] += 1
            with torch.no_grad():
                snap = scale.detach().clone()
                inv = torch.reciprocal(snap)
            return snap, inv

        if _is_compiling():
            return self._fallback(scale, "torch_compiler_is_compiling", require=False, count_fallback=False)

        if not isinstance(scale, Tensor):
            return self._fallback(scale, f"not_tensor:{type(scale).__name__}", require=cfg.require)

        if _is_graph_capturing(scale):
            return self._fallback(scale, "cuda_graph_capturing", require=False, count_fallback=False)

        if (
            scale.dtype != torch.float32
            or scale.numel() != 1
            or not scale.is_contiguous()
            or scale.ndim > 1
        ):
            return self._fallback(
                scale,
                f"unsupported_scale_layout(dtype={scale.dtype},shape={tuple(scale.shape)},contig={scale.is_contiguous()})",
                require=cfg.require,
            )

        if self._check_global_recipe:
            from .runtime import USE_TE

            if USE_TE and not self._te_hook_installed:
                try:
                    from .te_compat import _install_te_scale_inv_cache_hooks

                    _install_te_scale_inv_cache_hooks()
                except Exception:
                    pass
            if USE_TE and not self._te_hook_installed:
                return self._fallback(scale, "te_hook_not_installed", require=cfg.require)
            if _is_non_delayed_active_recipe():
                return self._fallback(scale, "non_delayed_fp8_recipe", require=cfg.require)

        key = id(scale)
        cur_ptr = int(scale.data_ptr())
        cur_ver = int(scale._version)

        entry = self._entries.get(key)
        if entry is not None:
            live_obj = entry.ref()
            if live_obj is scale and entry.data_ptr == cur_ptr and entry.version == cur_ver:
                if entry.phase != phase:
                    raise RuntimeError(
                        f"FP8ScaleInvBatchCache phase mismatch for scale ptr={cur_ptr}: "
                        f"registered as {entry.phase!r}, requested as {phase!r}"
                    )
                self._stats["cache_hits"] += 1
                return entry.scale_snap, entry.scale_inv
            if live_obj is scale:
                self._stats["version_misses"] += 1

        # Fail-closed check if the same live tensor object was registered in the opposite phase.
        other_phase = "bwd" if phase == "fwd" else "fwd"
        other_reg = self._registry[other_phase].get(key)
        if other_reg is not None:
            if other_reg.ref() is scale:
                raise RuntimeError(
                    f"FP8ScaleInvBatchCache phase mismatch for scale ptr={cur_ptr}: "
                    f"registered in {other_phase!r}, requested in {phase!r}"
                )
            self._registry[other_phase].pop(key, None)

        was_registered = False
        existing_reg = self._registry[phase].get(key)
        if existing_reg is not None and existing_reg.ref() is scale:
            was_registered = True

        ref = weakref.ref(scale)
        self._registry[phase][key] = _RegisteredScale(
            ref=ref,
            orig_shape=tuple(scale.shape),
            phase=phase,
        )
        with torch.no_grad():
            snap = scale.detach().clone()
            inv = torch.reciprocal(snap)
        self._entries[key] = _CacheEntry(
            ref=ref,
            data_ptr=cur_ptr,
            version=cur_ver,
            phase=phase,
            scale_snap=snap,
            scale_inv=inv,
        )
        if not was_registered:
            self._stats["cold_misses"] += 1
        return snap, inv

    def get_scale_inv(self, scale: Tensor, *, phase: str = "fwd") -> Tensor:
        """Return an immutable ``reciprocal(scale)`` tensor view for ``scale``."""
        return self.get_scale_and_inv(scale, phase=phase)[1]

    def refresh(self, phase: str = "fwd") -> int:
        """Batch-refresh all registered scales for ``phase`` in 1 alloc + 2 kernels per device.

        Always allocates a brand-new contiguous ``(2, N)`` buffer so previously published
        ``(scale_snap, scale_inv)`` views retained by autograd stay 100% immutable.
        """
        if phase not in _VALID_PHASES:
            raise ValueError(f"phase must be one of {_VALID_PHASES}, got {phase!r}")
        if _is_compiling():
            return 0
        bucket = self._registry[phase]
        if not bucket:
            return 0

        by_device: dict[torch.device, list[tuple[int, Tensor, tuple[int, ...], weakref.ReferenceType[Tensor]]]] = {}
        dead_keys: list[int] = []
        for key, reg in list(bucket.items()):
            tensor = reg.ref()
            if tensor is None:
                dead_keys.append(key)
                continue
            if (
                tensor.dtype != torch.float32
                or tensor.numel() != 1
                or not tensor.is_contiguous()
                or tensor.ndim > 1
            ):
                dead_keys.append(key)
                continue
            by_device.setdefault(tensor.device, []).append((key, tensor, tuple(tensor.shape), reg.ref))

        for k in dead_keys:
            bucket.pop(k, None)
            self._entries.pop(k, None)

        if not by_device:
            return 0

        refreshed = 0
        with torch.no_grad():
            for device, items in by_device.items():
                if device.type == "cuda":
                    try:
                        if torch.cuda.is_current_stream_capturing():
                            continue
                    except Exception:
                        pass
                n_items = len(items)
                if n_items <= 0:
                    continue
                pair_buf = torch.empty((2, n_items), device=device, dtype=torch.float32)
                src_1d = [t.reshape(1) if t.ndim != 1 else t for _, t, _, _ in items]
                dst_scale_views = pair_buf[0].split(1)
                if hasattr(torch, "_foreach_copy_"):
                    torch._foreach_copy_(dst_scale_views, src_1d)
                else:
                    for dst_v, src_t in zip(dst_scale_views, src_1d):
                        dst_v.copy_(src_t)
                torch.reciprocal(pair_buf[0], out=pair_buf[1])
                dst_inv_views = pair_buf[1].split(1)

                for idx, (key, tensor, orig_shape, ref) in enumerate(items):
                    s_view = dst_scale_views[idx] if orig_shape == (1,) else dst_scale_views[idx].reshape(orig_shape)
                    inv_view = dst_inv_views[idx] if orig_shape == (1,) else dst_inv_views[idx].reshape(orig_shape)
                    self._entries[key] = _CacheEntry(
                        ref=ref,
                        data_ptr=int(tensor.data_ptr()),
                        version=int(tensor._version),
                        phase=phase,
                        scale_snap=s_view,
                        scale_inv=inv_view,
                    )
                refreshed += n_items

        if refreshed > 0:
            self._stats["refresh_calls"] += 1
            if phase == "fwd":
                self._stats["refresh_fwd_calls"] += 1
            else:
                self._stats["refresh_bwd_calls"] += 1
            self._stats["refreshed_tensors"] += refreshed
        return refreshed

    def invalidate(self, phase: str | None = None) -> None:
        """Drop cached entries (keeping previously handed-out views immutable)."""
        if phase is None:
            self._entries.clear()
        else:
            if phase not in _VALID_PHASES:
                raise ValueError(f"phase must be None or one of {_VALID_PHASES}, got {phase!r}")
            for k in [k for k, e in self._entries.items() if e.phase == phase]:
                self._entries.pop(k, None)
        self._stats["invalidations"] += 1

    def reset(self) -> None:
        """Clear all registered scales, cached entries, and telemetry counters."""
        self._registry["fwd"].clear()
        self._registry["bwd"].clear()
        self._entries.clear()
        self._stats = self._empty_stats()

    def get_stats(self, reset: bool = False) -> dict[str, Any]:
        out = dict(self._stats)
        out["te_hook_installed"] = bool(self._te_hook_installed)
        out["registered_fwd"] = len(self._registry["fwd"])
        out["registered_bwd"] = len(self._registry["bwd"])
        out["cached_entries"] = len(self._entries)
        if reset:
            self._stats = self._empty_stats()
        return out


_GLOBAL_FP8_SCALE_INV_CACHE = FP8ScaleInvBatchCache(check_global_recipe=True)


def set_fp8_scale_inv_te_hook_installed(installed: bool) -> None:
    _GLOBAL_FP8_SCALE_INV_CACHE.set_te_hook_installed(installed)


def get_cached_fp8_scale_inv(scale: Tensor, *, phase: str = "fwd") -> Tensor:
    return _GLOBAL_FP8_SCALE_INV_CACHE.get_scale_inv(scale, phase=phase)


def get_cached_fp8_scale_and_inv(scale: Tensor, *, phase: str = "fwd") -> tuple[Tensor, Tensor]:
    return _GLOBAL_FP8_SCALE_INV_CACHE.get_scale_and_inv(scale, phase=phase)


def refresh_fp8_scale_inv_cache(phase: str = "fwd") -> int:
    return _GLOBAL_FP8_SCALE_INV_CACHE.refresh(phase=phase)


def invalidate_fp8_scale_inv_cache(phase: str | None = None) -> None:
    _GLOBAL_FP8_SCALE_INV_CACHE.invalidate(phase=phase)


def reset_fp8_scale_inv_cache() -> None:
    _GLOBAL_FP8_SCALE_INV_CACHE.reset()


def get_fp8_scale_inv_cache_stats(reset: bool = False) -> dict[str, Any]:
    return _GLOBAL_FP8_SCALE_INV_CACHE.get_stats(reset=reset)


__all__ = [
    "FP8ScaleInvBatchCache",
    "Fp8BatchScaleInvConfig",
    "get_cached_fp8_scale_and_inv",
    "get_cached_fp8_scale_inv",
    "get_fp8_scale_inv_cache_stats",
    "invalidate_fp8_scale_inv_cache",
    "parse_fp8_batch_scale_inv_env",
    "refresh_fp8_scale_inv_cache",
    "reset_fp8_scale_inv_cache",
    "set_fp8_scale_inv_te_hook_installed",
]
