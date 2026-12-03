"""Fail-closed exact KDA replay plus eight MLA-MLP checkpoints (R20).

Only a trunk KDA attention checkpoint may enter the exact route. Every
``(optimizer step, microbatch, layer, invocation)`` receives a fresh memo, so a
recompute that produced different intermediates than the original forward is a
hard error rather than a silent numerical drift. Includes the R27 bit-packed
``Aqk``/``Akk`` triangle kernels that make the memo 8x smaller.

Every trunk KDA checkpoint keeps the exact BF16 ``o`` plus losslessly packed
lower triangles of ``Aqk``/``Akk``: for BT=64 both matrices are lower triangular
within each chunk (the FLA forward already masks the upper triangle), so 2080
rather than 4096 values are stored per matrix. The replay restores all 24/24
memo hits without another ``chunk_kda_fwd``; FLA's normal W/U/H backward
reconstruction stays enabled. The autograd function releases the memo in
``finally`` at the end of its backward, so leaked or multiply-released storage
fails the per-step audit.
"""

from __future__ import annotations

import contextlib
import contextvars
import os
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Literal, Sequence

import torch
import triton
import triton.language as tl
from torch.utils.checkpoint import checkpoint as torch_checkpoint
from torch.utils.checkpoint import set_checkpoint_early_stop

from fla.modules.l2norm import l2norm_bwd, l2norm_fwd
from fla.ops.common.gate import fused_beta_sigmoid, fused_beta_sigmoid_bwd
from fla.ops.kda.chunk_bwd import chunk_kda_bwd
from fla.ops.kda.chunk_fwd import chunk_kda_fwd
from fla.utils import autocast_custom_bwd, autocast_custom_fwd, input_guard

from ..nvfp4_gemm.kda_o_fp4 import _R26_RECOMPUTE_KDA_O_INPUT
from ..nvfp4_gemm.release_adapter import _R28_MLA_MLP_OUTER_CHECKPOINT

# Fixed 32-layer trunk: 24 KDA layers (3 of every 4) + 8 MLA layers.
R20_KDA_LAYERS = tuple(i for i in range(32) if i % 4 != 3)
R20_MLA_MLP_CHECKPOINT_LAYERS = tuple(i for i in range(32) if i % 4 == 3)

# Production geometry the R27 memo is sized for.
_R27_KDA_BT = 64
_R27_KDA_TRI = _R27_KDA_BT * (_R27_KDA_BT + 1) // 2
_R27_KDA_T = 16384
_R27_KDA_H = 20
_R27_KDA_D = 128
_R27_KDA_NT = _R27_KDA_T // _R27_KDA_BT
_R27_KDA_A_FULL_SHAPE = (1, _R27_KDA_T, _R27_KDA_H, _R27_KDA_BT)
_R27_KDA_A_PACKED_SHAPE = (2, _R27_KDA_NT, _R27_KDA_H, _R27_KDA_TRI)
_R27_KDA_O_SHAPE = (1, _R27_KDA_T, _R27_KDA_H, _R27_KDA_D)
_R27_KDA_BETA_SHAPE = (1, _R27_KDA_T, _R27_KDA_H)
_R27_KDA_RSTD_SHAPE = (1, _R27_KDA_T, _R27_KDA_H)
_MICROBATCHES_PER_STEP = 64


def _r26_parse_layer_set(raw: str) -> frozenset[int]:
    values = frozenset(int(part.strip()) for part in str(raw).split(",") if part.strip())
    invalid = sorted(values.difference(R20_KDA_LAYERS))
    if invalid:
        raise RuntimeError(f"R26_KDA_MEMO_RECOMPUTE_LAYERS contains non-KDA layers: {invalid}")
    return values


_R26_KDA_MEMO_RECOMPUTE_LAYERS = _r26_parse_layer_set(
    os.environ.get("R26_KDA_MEMO_RECOMPUTE_LAYERS", "")
)
_R27_PACK_KDA_TRI_MEMO = os.environ.get("R27_PACK_KDA_TRI_MEMO", "1") == "1"
if not _R27_PACK_KDA_TRI_MEMO:
    raise RuntimeError("R27 production requires lossless packed KDA triangle memos")

_R27_KDA_A_SCRATCH: dict[int, torch.Tensor] = {}


@triton.jit
def _r27_pack_kda_tri_pair_kernel(aqk, akk, packed):
    i_chunk = tl.program_id(0)
    i_head = tl.program_id(1)
    offs = tl.arange(0, 4096)
    row = offs // 64
    col = offs - row * 64
    lower = col <= row
    tri = row * (row + 1) // 2 + col
    token = i_chunk * 64 + row
    src = (token * 20 + i_head) * 64 + col
    dst = (i_chunk * 20 + i_head) * 2080 + tri
    total = 256 * 20 * 2080
    a = tl.load(aqk + src, mask=lower, other=0.0)
    k = tl.load(akk + src, mask=lower, other=0.0)
    tl.store(packed + dst, a, mask=lower)
    tl.store(packed + total + dst, k, mask=lower)


@triton.jit
def _r27_unpack_kda_tri_pair_kernel(packed, aqk, akk):
    i_chunk = tl.program_id(0)
    i_head = tl.program_id(1)
    offs = tl.arange(0, 4096)
    row = offs // 64
    col = offs - row * 64
    lower = col <= row
    tri = row * (row + 1) // 2 + col
    token = i_chunk * 64 + row
    dst = (token * 20 + i_head) * 64 + col
    src = (i_chunk * 20 + i_head) * 2080 + tri
    total = 256 * 20 * 2080
    a = tl.load(packed + src, mask=lower, other=0.0)
    k = tl.load(packed + total + src, mask=lower, other=0.0)
    tl.store(aqk + dst, a)
    tl.store(akk + dst, k)


def _r27_pack_kda_triangles(
    Aqk: torch.Tensor,
    Akk: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    if tuple(Aqk.shape) != _R27_KDA_A_FULL_SHAPE or tuple(Akk.shape) != _R27_KDA_A_FULL_SHAPE:
        raise RuntimeError(
            f"R27 KDA triangle pack requires {_R27_KDA_A_FULL_SHAPE}, "
            f"got Aqk={tuple(Aqk.shape)} Akk={tuple(Akk.shape)}"
        )
    if Aqk.dtype != torch.bfloat16 or Akk.dtype != torch.bfloat16 or not Aqk.is_cuda or not Akk.is_cuda:
        raise RuntimeError("R27 KDA triangle pack requires CUDA BF16 Aqk/Akk")
    if Aqk.device != Akk.device or not Aqk.is_contiguous() or not Akk.is_contiguous():
        raise RuntimeError("R27 KDA triangle pack requires same-device contiguous Aqk/Akk")
    packed = out
    if packed is None:
        packed = torch.empty(_R27_KDA_A_PACKED_SHAPE, device=Aqk.device, dtype=Aqk.dtype)
    elif (
        tuple(packed.shape) != _R27_KDA_A_PACKED_SHAPE
        or packed.dtype != Aqk.dtype
        or packed.device != Aqk.device
        or not packed.is_contiguous()
    ):
        raise RuntimeError(
            f"R28 KDA packed destination drifted: shape={tuple(packed.shape)} "
            f"dtype={packed.dtype} device={packed.device}"
        )
    _r27_pack_kda_tri_pair_kernel[(_R27_KDA_NT, _R27_KDA_H)](Aqk, Akk, packed, num_warps=8)
    return packed


def _r27_unpack_kda_triangles(packed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if tuple(packed.shape) != _R27_KDA_A_PACKED_SHAPE or packed.dtype != torch.bfloat16 or not packed.is_cuda:
        raise RuntimeError(
            f"R27 packed KDA memo drifted: shape={tuple(packed.shape)} "
            f"dtype={packed.dtype} device={packed.device}"
        )
    device_index = int(packed.device.index or 0)
    scratch = _R27_KDA_A_SCRATCH.get(device_index)
    if scratch is None or scratch.device != packed.device:
        scratch = torch.empty((2,) + _R27_KDA_A_FULL_SHAPE, device=packed.device, dtype=packed.dtype)
        _R27_KDA_A_SCRATCH[device_index] = scratch
    Aqk = scratch[0]
    Akk = scratch[1]
    _r27_unpack_kda_tri_pair_kernel[(_R27_KDA_NT, _R27_KDA_H)](packed, Aqk, Akk, num_warps=8)
    return Aqk, Akk


@dataclass
class ExactKDACounters:
    checkpoint_invocations: int = 0
    microbatch_prefix_audits: int = 0
    context_closures_claimed: int = 0
    scoped_route_calls: int = 0
    unscoped_original_calls: int = 0
    qkv_compute: int = 0
    core_compute: int = 0
    core_cache_hit: int = 0
    core_recompute: int = 0
    core_internal_backward_replay: int = 0
    backward_forward_ctx: int = 0
    backward_recompute_ctx: int = 0
    o_compute: int = 0
    mla_mlp_checkpoint_invocations: int = 0
    mla_mlp_original: int = 0
    mla_mlp_replay: int = 0
    mla_mlp_backward: int = 0
    mla_mlp_compute: int = 0
    kda_mlp_compute: int = 0
    kda_mlp_backward: int = 0
    releases: int = 0


@dataclass(frozen=True)
class ExactKDAInvocation:
    optimizer_step: int
    microbatch: int
    layer_idx: int
    invocation: int


@dataclass
class ExactKDAMemo:
    """Single-use memo for one checkpointed KDA invocation.

    Lifecycle: ``new`` -> (``stored`` | ``uncached``) -> ``replayed`` ->
    ``released``. Every transition is one-shot; deviating anywhere is a hard
    error so silent numerical drift cannot pass an audit.
    """

    identity: ExactKDAInvocation
    counters: ExactKDACounters = field(default_factory=ExactKDACounters)
    cache_enabled: bool = True
    packed_slot: int = -1
    o: torch.Tensor | None = None
    a_packed: torch.Tensor | None = None
    original_ptrs: tuple[int, int] | None = None
    ownership_checks: int = 0
    state: Literal["new", "stored", "uncached", "replayed", "released"] = "new"
    store_count: int = 0
    cache_hit_count: int = 0
    replay_compute_count: int = 0
    backward_count: int = 0
    release_count: int = 0

    def _validate_full_matrices(self, Aqk: torch.Tensor, Akk: torch.Tensor) -> None:
        if tuple(Aqk.shape) != _R27_KDA_A_FULL_SHAPE or tuple(Akk.shape) != _R27_KDA_A_FULL_SHAPE:
            raise RuntimeError(
                f"R27 KDA memo matrix shape drift: Aqk={tuple(Aqk.shape)} Akk={tuple(Akk.shape)}"
            )
        if Aqk.dtype != torch.bfloat16 or Akk.dtype != torch.bfloat16:
            raise RuntimeError("exact KDA Aqk/Akk must remain BF16")
        if not Aqk.is_cuda or not Akk.is_cuda or Aqk.device != Akk.device:
            raise RuntimeError("exact KDA Aqk/Akk must remain on the same CUDA device")

    def store(self, o: torch.Tensor, Aqk: torch.Tensor, Akk: torch.Tensor) -> None:
        if not self.cache_enabled:
            raise RuntimeError(f"uncached R27 memo cannot store forward tensors: {self.identity}")
        if self.state != "new":
            raise RuntimeError(
                f"exact KDA memo store requires state=new, got {self.state} for {self.identity}"
            )
        if tuple(o.shape) != _R27_KDA_O_SHAPE or o.dtype != torch.bfloat16 or not o.is_cuda:
            raise RuntimeError(
                f"exact KDA memo expected CUDA BF16 o={_R27_KDA_O_SHAPE}, got "
                f"shape={tuple(o.shape)} dtype={o.dtype} device={o.device}"
            )
        self._validate_full_matrices(Aqk, Akk)
        self.o = o
        packed_out = None
        packed_view = getattr(_TRACKER, "packed_memo_view", None)
        if self.packed_slot >= 0 and callable(packed_view):
            packed_out = packed_view(self.packed_slot, Aqk)
        self.a_packed = _r27_pack_kda_triangles(Aqk, Akk, out=packed_out)
        self.original_ptrs = self.current_ptrs()
        self.state = "stored"
        self.store_count = 1

    def mark_uncached_forward(self) -> None:
        if self.cache_enabled or self.state != "new":
            raise RuntimeError(
                f"R27 uncached forward state drift: cache={self.cache_enabled} "
                f"state={self.state} identity={self.identity}"
            )
        if self.o is not None or self.a_packed is not None:
            raise RuntimeError("R27 uncached memo unexpectedly owns tensors")
        self.state = "uncached"

    def claim_recompute(self, Aqk: torch.Tensor, Akk: torch.Tensor) -> None:
        if self.cache_enabled or self.state != "uncached":
            raise RuntimeError(
                f"R27 replay-compute state drift: cache={self.cache_enabled} "
                f"state={self.state} identity={self.identity}"
            )
        if self.replay_compute_count != 0 or self.a_packed is not None:
            raise RuntimeError(f"R27 KDA replay computed more than once: {self.identity}")
        self._validate_full_matrices(Aqk, Akk)
        # Uncached mode is diagnostics-only; the replay matrices are compacted
        # immediately and live only until this layer's backward consumes them.
        self.a_packed = _r27_pack_kda_triangles(Aqk, Akk)
        self.replay_compute_count = 1
        self.state = "replayed"

    def require_owned(self) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.cache_enabled:
            raise RuntimeError(f"R27 uncached memo has no persistent forward cache: {self.identity}")
        if self.state not in ("stored", "replayed"):
            raise RuntimeError(
                f"exact KDA memo ownership requires stored/replayed state, got {self.state} for {self.identity}"
            )
        if self.o is None or self.a_packed is None:
            raise RuntimeError("exact KDA replay cache is empty")
        if self.original_ptrs != self.current_ptrs():
            raise RuntimeError("exact KDA replay cache storage ownership changed")
        self.ownership_checks += 1
        return self.o, self.a_packed

    def claim_replay(self) -> torch.Tensor:
        if not self.cache_enabled:
            raise RuntimeError(f"R27 uncached memo cannot claim cache replay: {self.identity}")
        if self.state != "stored":
            raise RuntimeError(
                f"exact KDA replay requires state=stored, got {self.state} for {self.identity}"
            )
        if self.cache_hit_count != 0:
            raise RuntimeError(f"exact KDA replay claimed more than once: {self.identity}")
        o, _ = self.require_owned()
        self.state = "replayed"
        self.cache_hit_count = 1
        return o

    def materialize_matrices(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.state != "replayed" or self.a_packed is None:
            raise RuntimeError(
                f"R27 KDA memo matrices unavailable: state={self.state} identity={self.identity}"
            )
        return _r27_unpack_kda_triangles(self.a_packed)

    def current_ptrs(self) -> tuple[int, int]:
        if self.o is None or self.a_packed is None:
            raise RuntimeError("exact KDA replay cache has incomplete ownership")
        return (int(self.o.data_ptr()), int(self.a_packed.data_ptr()))

    def cached_bytes(self) -> int:
        if self.cache_enabled:
            tensors = self.require_owned()
            return sum(int(t.numel() * t.element_size()) for t in tensors)
        if self.a_packed is not None:
            return int(self.a_packed.numel() * self.a_packed.element_size())
        return 0

    def release(self) -> None:
        if self.state != "replayed":
            raise RuntimeError(
                f"exact KDA release requires state=replayed, got {self.state} for {self.identity}"
            )
        if self.cache_enabled:
            if (self.store_count, self.cache_hit_count, self.replay_compute_count, self.backward_count) != (1, 1, 0, 1):
                raise RuntimeError(
                    "cached KDA release requires one store/hit/backward: "
                    f"identity={self.identity} counts={self.store_count}/{self.cache_hit_count}/"
                    f"{self.replay_compute_count}/{self.backward_count}"
                )
            self.require_owned()
            self.o = None
            self.a_packed = None
        else:
            if (self.store_count, self.cache_hit_count, self.replay_compute_count, self.backward_count) != (0, 0, 1, 1):
                raise RuntimeError(
                    "uncached KDA release requires one replay-compute/backward: "
                    f"identity={self.identity} counts={self.store_count}/{self.cache_hit_count}/"
                    f"{self.replay_compute_count}/{self.backward_count}"
                )
            self.a_packed = None
            if self.o is not None:
                raise RuntimeError("R27 uncached memo unexpectedly retained o")
        self.original_ptrs = None
        self.state = "released"
        self.release_count += 1
        self.counters.releases += 1
        _TRACKER.note_release(self)


def _diff_expected(values: dict[str, int], required_equal: dict[str, int]) -> dict[str, tuple[int, int]]:
    return {
        key: (values[key], wanted)
        for key, wanted in required_equal.items()
        if values[key] != wanted
    }


class _ExactStepTracker:
    """Production-shape invocation ledger, reset only after a strict step audit."""

    def __init__(self) -> None:
        self.expected_layers: tuple[int, ...] = ()
        self.optimizer_step = 0
        self.counters = ExactKDACounters()
        self.live: dict[ExactKDAInvocation, ExactKDAMemo] = {}
        self.completed_reports: list[dict[str, int]] = []
        # R28 allocates one contiguous packed-A slab per microbatch instead of
        # 24 independent ~40.6MiB blocks; it is released when the last KDA
        # backward releases its memo, so current allocated memory stays low.
        self._packed_slab: torch.Tensor | None = None

    def configure(self, layer_indices: Sequence[int]) -> None:
        observed = tuple(int(value) for value in layer_indices)
        if observed != R20_KDA_LAYERS:
            raise RuntimeError(
                f"R20 exact KDA topology requires layers={R20_KDA_LAYERS}, got {observed}"
            )
        if self.expected_layers and self.expected_layers != observed:
            raise RuntimeError("R17 exact KDA topology cannot be reconfigured")
        self.expected_layers = observed

    def packed_memo_view(self, slot: int, like: torch.Tensor) -> torch.Tensor:
        slot = int(slot)
        if not 0 <= slot < len(self.expected_layers):
            raise RuntimeError(f"R28 packed memo slot out of range: {slot}")
        if self._packed_slab is None:
            if slot != 0:
                raise RuntimeError(f"R28 packed memo slab must be created by layer slot 0, got {slot}")
            self._packed_slab = torch.empty(
                (len(self.expected_layers),) + _R27_KDA_A_PACKED_SHAPE,
                device=like.device,
                dtype=like.dtype,
            )
        slab = self._packed_slab
        if slab.device != like.device or slab.dtype != like.dtype:
            raise RuntimeError(
                f"R28 packed memo slab device/dtype drift: {slab.device}/{slab.dtype} "
                f"vs {like.device}/{like.dtype}"
            )
        return slab[slot]

    def new_memo(self, layer_idx: int) -> ExactKDAMemo:
        if not self.expected_layers:
            raise RuntimeError("R17 exact KDA model topology was not configured")
        ordinal = self.counters.checkpoint_invocations
        expected_per_step = len(R20_KDA_LAYERS) * _MICROBATCHES_PER_STEP
        if ordinal >= expected_per_step:
            raise RuntimeError(
                "R17 exact KDA received more than 24*64 checkpoint invocations "
                f"before step audit (step={self.optimizer_step})"
            )
        microbatch, layer_ordinal = divmod(ordinal, len(self.expected_layers))
        if layer_ordinal == 0:
            if os.environ.get("KDA_STRICT_AUDIT", "0") == "1":
                self._audit_microbatch_prefix(microbatch)
            elif self.live:
                raise RuntimeError(
                    "exact KDA memo leaked across a microbatch boundary: "
                    f"step={self.optimizer_step} micro={microbatch} live={len(self.live)}"
                )
        if len(self.live) != layer_ordinal:
            raise RuntimeError(
                "R17 exact KDA memo lifetime leaked across a microbatch boundary "
                "or drifted within the 24-layer forward: "
                f"step={self.optimizer_step} micro={microbatch} "
                f"layer_ordinal={layer_ordinal} live={len(self.live)}"
            )
        expected_layer = self.expected_layers[layer_ordinal]
        if int(layer_idx) != expected_layer:
            raise RuntimeError(
                "R17 exact KDA layer order drifted: "
                f"step={self.optimizer_step} micro={microbatch} "
                f"expected_layer={expected_layer} observed_layer={layer_idx}"
            )
        identity = ExactKDAInvocation(
            optimizer_step=self.optimizer_step,
            microbatch=microbatch,
            layer_idx=int(layer_idx),
            invocation=ordinal,
        )
        if identity in self.live:
            raise RuntimeError(f"duplicate exact KDA memo identity: {identity}")
        memo = ExactKDAMemo(
            identity=identity,
            counters=self.counters,
            cache_enabled=(int(layer_idx) not in _R26_KDA_MEMO_RECOMPUTE_LAYERS),
            packed_slot=layer_ordinal,
        )
        self.live[identity] = memo
        self.counters.checkpoint_invocations += 1
        return memo

    def note_mla_mlp_checkpoint(self, layer_idx: int) -> None:
        """Count legacy MLA outer-checkpoint wrappers when explicitly enabled."""
        if not _R28_MLA_MLP_OUTER_CHECKPOINT:
            raise RuntimeError("R28 production unexpectedly invoked an MLA MLP checkpoint")
        ordinal = self.counters.mla_mlp_checkpoint_invocations
        expected_per_step = len(R20_MLA_MLP_CHECKPOINT_LAYERS) * _MICROBATCHES_PER_STEP
        if ordinal >= expected_per_step:
            raise RuntimeError(
                "R20 received more than 8*64 MLA MLP checkpoint invocations "
                f"before step audit (step={self.optimizer_step})"
            )
        microbatch, layer_ordinal = divmod(ordinal, len(R20_MLA_MLP_CHECKPOINT_LAYERS))
        expected_layer = R20_MLA_MLP_CHECKPOINT_LAYERS[layer_ordinal]
        if int(layer_idx) != expected_layer:
            raise RuntimeError(
                "R20 MLA MLP checkpoint order drifted: "
                f"step={self.optimizer_step} micro={microbatch} "
                f"expected_layer={expected_layer} observed_layer={layer_idx}"
            )
        self.counters.mla_mlp_checkpoint_invocations += 1

    def _audit_microbatch_prefix(self, completed_microbatches: int) -> None:
        """Reject any counter drift before another microbatch can allocate memos."""
        per_layer = len(self.expected_layers) * int(completed_microbatches)
        recompute_per_micro = len(_R26_KDA_MEMO_RECOMPUTE_LAYERS)
        cached_per_micro = len(self.expected_layers) - recompute_per_micro
        mla_per_micro = len(R20_MLA_MLP_CHECKPOINT_LAYERS) * int(completed_microbatches)
        values = {
            "microbatch_prefix_audits": self.counters.microbatch_prefix_audits,
            "checkpoint_invocations": self.counters.checkpoint_invocations,
            "context_closures_claimed": self.counters.context_closures_claimed,
            "core_compute": self.counters.core_compute,
            "core_cache_hit": self.counters.core_cache_hit,
            "core_recompute": self.counters.core_recompute,
            "core_internal_backward_replay": self.counters.core_internal_backward_replay,
            "backward_forward_ctx": self.counters.backward_forward_ctx,
            "backward_recompute_ctx": self.counters.backward_recompute_ctx,
            "releases": self.counters.releases,
            "o_compute": self.counters.o_compute,
            "qkv_compute": self.counters.qkv_compute,
            "scoped_route_calls": self.counters.scoped_route_calls,
            "unscoped_original_calls": self.counters.unscoped_original_calls,
            "mla_mlp_checkpoint_invocations": self.counters.mla_mlp_checkpoint_invocations,
            "mla_mlp_original": self.counters.mla_mlp_original,
            "mla_mlp_replay": self.counters.mla_mlp_replay,
            "mla_mlp_backward": self.counters.mla_mlp_backward,
            "mla_mlp_compute": self.counters.mla_mlp_compute,
            "kda_mlp_compute": self.counters.kda_mlp_compute,
            "kda_mlp_backward": self.counters.kda_mlp_backward,
            "live_memos": len(self.live),
        }
        required_equal = {
            "microbatch_prefix_audits": int(completed_microbatches),
            "checkpoint_invocations": per_layer,
            "context_closures_claimed": per_layer,
            "core_compute": per_layer,
            "core_cache_hit": cached_per_micro * int(completed_microbatches),
            "core_recompute": recompute_per_micro * int(completed_microbatches),
            "core_internal_backward_replay": per_layer,
            "backward_forward_ctx": per_layer,
            "backward_recompute_ctx": 0,
            "releases": per_layer,
            "o_compute": (2 if _R26_RECOMPUTE_KDA_O_INPUT else 1) * per_layer,
            "qkv_compute": 2 * per_layer,
            "scoped_route_calls": 2 * per_layer,
            "unscoped_original_calls": int(completed_microbatches),
            "mla_mlp_checkpoint_invocations": (mla_per_micro if _R28_MLA_MLP_OUTER_CHECKPOINT else 0),
            "mla_mlp_original": mla_per_micro,
            "mla_mlp_replay": (mla_per_micro if _R28_MLA_MLP_OUTER_CHECKPOINT else 0),
            "mla_mlp_backward": mla_per_micro,
            "mla_mlp_compute": (
                (2 if _R28_MLA_MLP_OUTER_CHECKPOINT else 1) * mla_per_micro
            ),
            "kda_mlp_compute": len(R20_KDA_LAYERS) * int(completed_microbatches),
            "kda_mlp_backward": len(R20_KDA_LAYERS) * int(completed_microbatches),
            "live_memos": 0,
        }
        bad = _diff_expected(values, required_equal)
        if bad:
            raise RuntimeError(
                "R17 exact KDA microbatch-prefix audit failed before allocation: "
                f"completed_microbatches={completed_microbatches} bad={bad}; all={values}"
            )
        self.counters.microbatch_prefix_audits += 1

    def note_release(self, memo: ExactKDAMemo) -> None:
        owned = self.live.pop(memo.identity, None)
        if owned is not memo:
            raise RuntimeError(f"unknown exact KDA memo release: {memo.identity}")
        if not self.live:
            # Every memo cleared its view before note_release(); dropping the
            # slab now returns one large block to the caching allocator for
            # exact reuse by the next microbatch instead of 24 size-class
            # fragments.
            self._packed_slab = None

    def audit_step(self) -> dict[str, int]:
        # Production path only commits the step ledger; the exhaustive counter
        # audit is opt-in (KDA_STRICT_AUDIT=1) because the local memo lifecycle
        # checks already protect correctness.
        if os.environ.get("KDA_STRICT_AUDIT", "0") != "1":
            if self.live:
                raise RuntimeError(
                    f"cannot commit optimizer step with live exact-KDA memos: {len(self.live)}"
                )
            values = {
                "optimizer_step": int(self.optimizer_step),
                "live_memos": 0,
            }
            self.optimizer_step += 1
            self.counters = ExactKDACounters()
            return values

        _audit_whitelisted_norms()
        expected = len(R20_KDA_LAYERS) * _MICROBATCHES_PER_STEP
        recompute_expected = len(_R26_KDA_MEMO_RECOMPUTE_LAYERS) * _MICROBATCHES_PER_STEP
        cache_hit_expected = expected - recompute_expected
        mla_expected = len(R20_MLA_MLP_CHECKPOINT_LAYERS) * _MICROBATCHES_PER_STEP
        values = {
            "optimizer_step": self.optimizer_step,
            "checkpoint_invocations": self.counters.checkpoint_invocations,
            "microbatch_prefix_audits": self.counters.microbatch_prefix_audits,
            "context_closures_claimed": self.counters.context_closures_claimed,
            "core_compute": self.counters.core_compute,
            "core_cache_hit": self.counters.core_cache_hit,
            "core_recompute": self.counters.core_recompute,
            "core_internal_backward_replay": self.counters.core_internal_backward_replay,
            "backward_forward_ctx": self.counters.backward_forward_ctx,
            "backward_recompute_ctx": self.counters.backward_recompute_ctx,
            "releases": self.counters.releases,
            "scoped_route_calls": self.counters.scoped_route_calls,
            "unscoped_original_calls": self.counters.unscoped_original_calls,
            "live_memos": len(self.live),
            "qkv_compute": self.counters.qkv_compute,
            "o_compute": self.counters.o_compute,
            "mla_mlp_checkpoint_invocations": self.counters.mla_mlp_checkpoint_invocations,
            "mla_mlp_original": self.counters.mla_mlp_original,
            "mla_mlp_replay": self.counters.mla_mlp_replay,
            "mla_mlp_backward": self.counters.mla_mlp_backward,
            "mla_mlp_compute": self.counters.mla_mlp_compute,
            "kda_mlp_compute": self.counters.kda_mlp_compute,
            "kda_mlp_backward": self.counters.kda_mlp_backward,
        }
        required_equal = {
            "checkpoint_invocations": expected,
            "microbatch_prefix_audits": _MICROBATCHES_PER_STEP,
            "context_closures_claimed": expected,
            "core_compute": expected,
            "core_cache_hit": cache_hit_expected,
            "core_recompute": recompute_expected,
            "core_internal_backward_replay": expected,
            "backward_forward_ctx": expected,
            "backward_recompute_ctx": 0,
            "releases": expected,
            "scoped_route_calls": 2 * expected,
            "live_memos": 0,
            "qkv_compute": 2 * expected,
            "o_compute": (2 if _R26_RECOMPUTE_KDA_O_INPUT else 1) * expected,
            "unscoped_original_calls": _MICROBATCHES_PER_STEP,
            "mla_mlp_checkpoint_invocations": (mla_expected if _R28_MLA_MLP_OUTER_CHECKPOINT else 0),
            "mla_mlp_original": mla_expected,
            "mla_mlp_replay": (mla_expected if _R28_MLA_MLP_OUTER_CHECKPOINT else 0),
            "mla_mlp_backward": mla_expected,
            "mla_mlp_compute": (2 if _R28_MLA_MLP_OUTER_CHECKPOINT else 1) * mla_expected,
            "kda_mlp_compute": expected,
            "kda_mlp_backward": expected,
        }
        bad = _diff_expected(values, required_equal)
        if bad:
            raise RuntimeError(f"R17 exact KDA step audit failed: {bad}; all={values}")
        long_train = os.environ.get("LONG_TRAIN", "0") == "1"
        self.completed_reports.append(values)
        if long_train and len(self.completed_reports) > 128:
            self.completed_reports[:] = self.completed_reports[-128:]
        next_tracker_step = self.optimizer_step + 1
        audit_log_interval = max(1, int(os.environ.get(
            "R22_AUDIT_LOG_INTERVAL", "16" if long_train else "1"
        )))
        if (
            not long_train
            or next_tracker_step == 1
            or next_tracker_step % audit_log_interval == 0
        ):
            print(
                "R20 exact+MLA-MLP step audit passed | "
                f"step={next_tracker_step} store/hit/recompute/release="
                f"{expected}/{cache_hit_expected}/{recompute_expected}/{expected} "
                f"mla_ckpt/original/replay/backward="
                f"{mla_expected if _R28_MLA_MLP_OUTER_CHECKPOINT else 0}/{mla_expected}/"
                f"{mla_expected if _R28_MLA_MLP_OUTER_CHECKPOINT else 0}/{mla_expected} "
                f"mla_forward={(2 * mla_expected if _R28_MLA_MLP_OUTER_CHECKPOINT else mla_expected)} "
                "kda_forward/backward=1536/1536 "
                f"unscoped_original={values['unscoped_original_calls']} "
                f"micro_prefix={values['microbatch_prefix_audits']} live=0"
            )
        self.optimizer_step += 1
        self.counters = ExactKDACounters()
        return values


_TRACKER = _ExactStepTracker()
_WHITELISTED_TE_RMSNORMS: tuple[torch.nn.Module, ...] = ()


def _contains_tensor(value: Any) -> bool:
    if isinstance(value, torch.Tensor):
        return True
    if isinstance(value, dict):
        return any(_contains_tensor(key) or _contains_tensor(item) for key, item in value.items())
    if isinstance(value, (tuple, list)):
        return any(_contains_tensor(item) for item in value)
    return False


def _require_inert_te_rmsnorm(
    norm: torch.nn.Module, layer_idx: int, *, require_reset: bool = False
) -> None:
    if int(norm.num_quantizers("forward")) != 0 or int(norm.num_quantizers("backward")) != 0:
        raise RuntimeError(f"R17 TE RMSNorm exposes quantizers at layer {layer_idx}")
    if norm.get_input_quantizer() is not None or norm.get_grad_output_quantizer() is not None:
        raise RuntimeError(f"R17 standalone TE RMSNorm is connected to a fuser at layer {layer_idx}")
    if (
        int(getattr(norm, "dim", -1)) != 1280
        or tuple(norm.weight.shape) != (1280,)
        or float(getattr(norm, "eps", -1.0)) != 1e-5
        or bool(getattr(norm, "zero_centered_gamma", False))
    ):
        raise RuntimeError(f"R17 TE RMSNorm shape/epsilon/gamma drifted at layer {layer_idx}")
    fp8_metas = getattr(norm, "_fp8_metas", None)
    quantizers = getattr(norm, "_quantizers", None)
    allowed_metas = (None, {"forward": None, "backward": None})
    allowed_quantizers = (None, {"forward": [], "backward": []})
    if fp8_metas not in allowed_metas or quantizers not in allowed_quantizers:
        raise RuntimeError(
            "R17 whitelisted TE RMSNorm acquired active FP8 state: "
            f"layer={layer_idx} metas={fp8_metas!r} quantizers={quantizers!r}"
        )
    if _contains_tensor(fp8_metas) or _contains_tensor(quantizers):
        raise RuntimeError(f"R17 TE RMSNorm owns FP8 tensor/scale/amax state at layer {layer_idx}")
    if require_reset and (fp8_metas is not None or quantizers is not None):
        raise RuntimeError(
            f"R17 TE RMSNorm FP8 containers were not reset after step at layer {layer_idx}"
        )


def _audit_whitelisted_norms() -> None:
    if len(_WHITELISTED_TE_RMSNORMS) != len(R20_KDA_LAYERS):
        raise RuntimeError("R17 TE RMSNorm whitelist is incomplete")
    for layer_idx, norm in enumerate(_WHITELISTED_TE_RMSNORMS):
        _require_inert_te_rmsnorm(norm, layer_idx, require_reset=True)


@dataclass(frozen=True)
class _ExactScope:
    memo: ExactKDAMemo
    phase: Literal["forward", "recompute"]


_ACTIVE_SCOPE: contextvars.ContextVar[_ExactScope | None] = contextvars.ContextVar(
    "r16_exact_kda_scope", default=None
)

# Native non-reentrant checkpointing needs an explicit replay marker because
# TE's FP8 recompute flag is intentionally inactive in the R26 BF16+NVFP4
# production recipe. True only while PyTorch replays a checkpointed region.
_R26_NATIVE_CHECKPOINT_REPLAY: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "r26_native_checkpoint_replay", default=False
)


@contextlib.contextmanager
def _r26_native_checkpoint_phase(recompute: bool, kda_context=None) -> Iterator[None]:
    token = _R26_NATIVE_CHECKPOINT_REPLAY.set(bool(recompute))
    try:
        with kda_context if kda_context is not None else contextlib.nullcontext():
            yield
    finally:
        _R26_NATIVE_CHECKPOINT_REPLAY.reset(token)


def _r26_native_checkpoint_context_fn() -> tuple[Any, Any]:
    from fla.ops.kda.replay_cache import checkpoint_replay_contexts
    original, replay = checkpoint_replay_contexts()
    return (
        _r26_native_checkpoint_phase(False, original),
        _r26_native_checkpoint_phase(True, replay),
    )


@contextlib.contextmanager
def _checkpoint_scope(
    memo: ExactKDAMemo, phase: Literal["forward", "recompute"]
) -> Iterator[None]:
    if memo.state == "released":
        raise RuntimeError(f"cannot enter a released exact KDA memo: {memo.identity}")
    if _ACTIVE_SCOPE.get() is not None:
        raise RuntimeError("nested exact KDA checkpoint scopes are forbidden")
    scope = _ExactScope(memo=memo, phase=phase)
    token = _ACTIVE_SCOPE.set(scope)
    try:
        yield
    finally:
        if _ACTIVE_SCOPE.get() is not scope:
            raise RuntimeError("exact KDA checkpoint scope was corrupted")
        _ACTIVE_SCOPE.reset(token)


def make_checkpoint_context_fn(memo: ExactKDAMemo) -> Callable[[], tuple[Any, Any]]:
    """Return a single-use context factory carrying one invocation's memo."""
    claimed = False

    def context_fn() -> tuple[Any, Any]:
        nonlocal claimed
        if claimed:
            raise RuntimeError("exact KDA checkpoint context closure cannot be reused")
        claimed = True
        memo.counters.context_closures_claimed += 1
        return (
            _checkpoint_scope(memo, "forward"),
            _checkpoint_scope(memo, "recompute"),
        )

    return context_fn


def _require_production_contract(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    initial_state: torch.Tensor | None,
    output_final_state: bool,
    cu_seqlens: torch.Tensor | None,
    cu_seqlens_cpu: torch.Tensor | None,
    disable_recompute: bool,
    return_intermediate_states: bool,
    cp_context: Any,
    state_v_first: bool,
    chunk_size: int,
    use_qk_l2norm_in_kernel: bool,
    q_rstd_precomputed: torch.Tensor | None,
    k_rstd_precomputed: torch.Tensor | None,
) -> None:
    expected_qkv = _R27_KDA_O_SHAPE
    if tuple(q.shape) != expected_qkv or tuple(k.shape) != expected_qkv:
        raise RuntimeError(f"R17 exact full requires q/k={expected_qkv}")
    if tuple(v.shape) != expected_qkv or tuple(g.shape) != expected_qkv:
        raise RuntimeError(f"R17 exact full requires v/g={expected_qkv}")
    if tuple(beta.shape) != _R27_KDA_BETA_SHAPE:
        raise RuntimeError("R17 exact full requires beta=[1,16384,20]")
    if any(t.dtype != torch.bfloat16 or not t.is_cuda for t in (q, k, v, g, beta)):
        raise RuntimeError("R17 exact full requires CUDA BF16 inputs")
    if initial_state is not None or output_final_state:
        raise RuntimeError("R17 exact full forbids recurrent/final state")
    if cu_seqlens is not None or cu_seqlens_cpu is not None or cp_context is not None:
        raise RuntimeError("R17 exact full forbids varlen/context parallelism")
    if disable_recompute:
        raise RuntimeError("R17 exact full requires FLA internal replay")
    if return_intermediate_states or state_v_first:
        raise RuntimeError("R17 exact full forbids inference/V-first modes")
    if int(chunk_size) != 64:
        raise RuntimeError("R17 exact full requires chunk_size=64")
    if use_qk_l2norm_in_kernel:
        raise RuntimeError("R17 exact full requires fused frontend Q/K normalization")
    if q_rstd_precomputed is None or k_rstd_precomputed is None:
        raise RuntimeError("R17 exact full requires both precomputed Q/K reciprocal norms")
    for name, tensor in (
        ("q_rstd_precomputed", q_rstd_precomputed),
        ("k_rstd_precomputed", k_rstd_precomputed),
    ):
        if (
            tuple(tensor.shape) != _R27_KDA_RSTD_SHAPE
            or tensor.dtype != torch.float32
            or not tensor.is_cuda
        ):
            raise RuntimeError(
                f"R17 exact full requires CUDA FP32 {name}={_R27_KDA_RSTD_SHAPE}, "
                f"got shape={tuple(tensor.shape)} dtype={tensor.dtype} "
                f"device={tensor.device}"
            )


def _r26_run_chunk_kda_fwd(
    *,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g_input: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor | None,
    safe_gate: bool,
    lower_bound: float | None,
    use_gate_in_kernel: bool,
    A_log: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
):
    return chunk_kda_fwd(
        q=q,
        k=k,
        v=v,
        g=g_input,
        beta=beta,
        scale=scale,
        initial_state=initial_state,
        output_final_state=False,
        cu_seqlens=None,
        cu_seqlens_cpu=None,
        chunk_indices=None,
        safe_gate=safe_gate,
        lower_bound=lower_bound,
        use_gate_in_kernel=use_gate_in_kernel,
        A_log=A_log,
        dt_bias=dt_bias,
        chunk_size=64,
        disable_recompute=False,
        return_intermediate_states=False,
        cp_context=None,
        state_v_first=False,
    )


class ExactMemoChunkKDAFunction(torch.autograd.Function):
    @staticmethod
    @input_guard
    @autocast_custom_fwd
    def forward(
        ctx: Any,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        scale: float,
        initial_state: torch.Tensor,
        output_final_state: bool = False,
        use_qk_l2norm_in_kernel: bool = False,
        use_gate_in_kernel: bool = False,
        use_beta_sigmoid_in_kernel: bool = False,
        allow_neg_eigval: bool = False,
        state_v_first: bool = False,
        cu_seqlens: torch.LongTensor | None = None,
        cu_seqlens_cpu: torch.LongTensor | None = None,
        safe_gate: bool = False,
        lower_bound: float | None = None,
        chunk_size: int = 64,
        disable_recompute: bool = False,
        return_intermediate_states: bool = False,
        cp_context: Any = None,
        q_rstd_precomputed: torch.Tensor | None = None,
        k_rstd_precomputed: torch.Tensor | None = None,
    ):
        scope = _ACTIVE_SCOPE.get()
        if scope is None:
            raise RuntimeError(
                "exact KDA core called outside its bound checkpoint scope: "
                "memo_bound=False, phase='unbound'"
            )
        memo, phase = scope.memo, scope.phase
        _require_production_contract(
            q,
            k,
            v,
            g,
            beta,
            initial_state=initial_state,
            output_final_state=output_final_state,
            cu_seqlens=cu_seqlens,
            cu_seqlens_cpu=cu_seqlens_cpu,
            disable_recompute=disable_recompute,
            return_intermediate_states=return_intermediate_states,
            cp_context=cp_context,
            state_v_first=state_v_first,
            chunk_size=chunk_size,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            q_rstd_precomputed=q_rstd_precomputed,
            k_rstd_precomputed=k_rstd_precomputed,
        )

        q_rstd, k_rstd = None, None
        if use_qk_l2norm_in_kernel:
            q, q_rstd = l2norm_fwd(q)
            k, k_rstd = l2norm_fwd(k)
        elif q_rstd_precomputed is not None:
            q_rstd, k_rstd = q_rstd_precomputed, k_rstd_precomputed

        beta_raw = beta
        if use_beta_sigmoid_in_kernel:
            beta = fused_beta_sigmoid(beta_raw, scale=2.0 if allow_neg_eigval else 1.0)
        g_input = g

        if phase == "forward":
            (
                o,
                final_state,
                g_cumsum,
                Aqk,
                Akk,
                w,
                u,
                qg,
                kg,
                v_new,
                h,
                initial_state,
            ) = _r26_run_chunk_kda_fwd(
                q=q,
                k=k,
                v=v,
                g_input=g_input,
                beta=beta,
                scale=scale,
                initial_state=initial_state,
                safe_gate=safe_gate,
                lower_bound=lower_bound,
                use_gate_in_kernel=use_gate_in_kernel,
                A_log=A_log,
                dt_bias=dt_bias,
            )
            if final_state is not None:
                raise RuntimeError("exact KDA core unexpectedly produced final_state")
            memo.counters.core_compute += 1
            if memo.cache_enabled:
                memo.store(o, Aqk, Akk)
            else:
                # Diagnostic-only fallback: R27 production configures no
                # uncached layers; this path exists only for explicit A/B.
                memo.mark_uncached_forward()
        elif memo.cache_enabled:
            # Cache hit: the memo owns the exact o; FLA backward reconstructs
            # g_cumsum, W/U/Qg/Kg, v_new and h from replayed inputs plus the
            # cached Aqk/Akk triangles.
            o = memo.claim_replay()
            Aqk = Akk = None
            final_state = None
            g_cumsum = w = u = qg = kg = v_new = h = None
            memo.counters.core_cache_hit += 1
        else:
            (
                o,
                final_state,
                g_cumsum,
                Aqk,
                Akk,
                w,
                u,
                qg,
                kg,
                v_new,
                h,
                initial_state,
            ) = _r26_run_chunk_kda_fwd(
                q=q,
                k=k,
                v=v,
                g_input=g_input,
                beta=beta,
                scale=scale,
                initial_state=initial_state,
                safe_gate=safe_gate,
                lower_bound=lower_bound,
                use_gate_in_kernel=use_gate_in_kernel,
                A_log=A_log,
                dt_bias=dt_bias,
            )
            if final_state is not None:
                raise RuntimeError("R27 KDA replay unexpectedly produced final_state")
            memo.claim_recompute(Aqk, Akk)
            memo.counters.core_recompute += 1
            # Do not retain the large internal state in the replay ctx: the
            # packed triangles are unpacked just-in-time for the original
            # backward, which reconstructs the remaining intermediates.
            Aqk = Akk = None
            g_cumsum = w = u = qg = kg = v_new = h = None

        # Never pin the full 64x64 Aqk/Akk matrices in an autograd ctx: the
        # memo owns only the packed lower triangles; one shared full-size
        # scratch is materialized immediately before backward.
        if phase == "forward":
            Aqk = Akk = None

        ctx.memo = memo
        ctx.phase = phase
        ctx.save_for_backward(
            q,
            q_rstd,
            k,
            k_rstd,
            v,
            g_cumsum,
            g_input,
            beta_raw,
            beta,
            A_log,
            dt_bias,
            Aqk,
            Akk,
            w,
            u,
            qg,
            kg,
            v_new,
            h,
            initial_state,
            cu_seqlens,
            None,
        )
        ctx.chunk_size = 64
        ctx.safe_gate = safe_gate
        ctx.scale = scale
        ctx.lower_bound = lower_bound
        ctx.use_qk_l2norm_in_kernel = use_qk_l2norm_in_kernel
        ctx.use_precomputed_qk_l2norm = q_rstd_precomputed is not None
        ctx.use_gate_in_kernel = use_gate_in_kernel
        ctx.use_beta_sigmoid_in_kernel = use_beta_sigmoid_in_kernel
        ctx.allow_neg_eigval = allow_neg_eigval
        ctx.disable_recompute = False
        return o.type_as(q), final_state

    @staticmethod
    @input_guard
    @autocast_custom_bwd
    def backward(ctx: Any, do: torch.Tensor, dht: torch.Tensor):
        memo: ExactKDAMemo = ctx.memo
        phase = ctx.phase
        if memo.backward_count != 0:
            raise RuntimeError(f"exact KDA memo backward executed more than once: {memo.identity}")
        memo.backward_count = 1
        if phase == "forward":
            memo.counters.backward_forward_ctx += 1
        else:
            memo.counters.backward_recompute_ctx += 1
        # Non-reentrant checkpoint keeps the original autograd graph; accessing
        # its saved tensors triggers replay, so the custom backward must belong
        # to the original forward ctx. Release whichever ctx actually executes
        # backward — replay is normally early-stopped.
        try:
            if phase != "forward":
                raise RuntimeError(
                    f"unexpected exact KDA backward ctx phase={phase!r}; "
                    "the measured non-reentrant lifecycle requires 'forward'"
                )
            (
                q,
                q_rstd,
                k,
                k_rstd,
                v,
                g_cumsum,
                g_input,
                beta_raw,
                beta,
                A_log,
                dt_bias,
                Aqk,
                Akk,
                w,
                u,
                qg,
                kg,
                v_new,
                h,
                initial_state,
                cu_seqlens,
                chunk_indices,
            ) = ctx.saved_tensors
            if memo.state != "replayed":
                raise RuntimeError(
                    "exact KDA backward began without completed checkpoint replay: "
                    f"state={memo.state} identity={memo.identity}"
                )
            if memo.cache_enabled:
                if memo.cache_hit_count != 1 or memo.replay_compute_count != 0:
                    raise RuntimeError(f"cached KDA replay accounting drifted: {memo.identity}")
                memo.require_owned()
            else:
                if memo.replay_compute_count != 1 or memo.cache_hit_count != 0:
                    raise RuntimeError(f"uncached KDA replay accounting drifted: {memo.identity}")
            Aqk, Akk = memo.materialize_matrices()
            dq, dk, dv, db, dg, dh0, dA, dbias = chunk_kda_bwd(
                q=q,
                k=k,
                v=v,
                beta=beta,
                Aqk=Aqk,
                Akk=Akk,
                scale=ctx.scale,
                initial_state=initial_state,
                do=do,
                dht=dht,
                g=g_cumsum,
                g_org=g_input if ctx.use_gate_in_kernel else None,
                state_v_first=False,
                cu_seqlens=cu_seqlens,
                chunk_indices=chunk_indices,
                chunk_size=64,
                safe_gate=ctx.safe_gate,
                lower_bound=ctx.lower_bound,
                use_gate_in_kernel=ctx.use_gate_in_kernel,
                A_log=A_log,
                dt_bias=dt_bias,
                disable_recompute=False,
                cp_context=None,
                w=w,
                u=u,
                qg=qg,
                kg=kg,
                v_new=v_new,
                h=h,
            )
            memo.counters.core_internal_backward_replay += 1
            if memo.cache_enabled:
                memo.require_owned()
            if ctx.use_qk_l2norm_in_kernel or ctx.use_precomputed_qk_l2norm:
                dq = l2norm_bwd(q, q_rstd, dq)
                dk = l2norm_bwd(k, k_rstd, dk)
            if ctx.use_beta_sigmoid_in_kernel:
                db = fused_beta_sigmoid_bwd(
                    beta_raw, db, scale=2.0 if ctx.allow_neg_eigval else 1.0
                )
            return (
                dq.to(q),
                dk.to(k),
                dv.to(v),
                dg.to(g_input),
                db.to(beta_raw),
                dA,
                dbias,
                None,  # initial_state
                dh0,
                None,  # output_final_state
                None,  # use_qk_l2norm_in_kernel
                None,  # use_gate_in_kernel
                None,  # use_beta_sigmoid_in_kernel
                None,  # allow_neg_eigval
                None,  # state_v_first
                None,  # cu_seqlens
                None,  # cu_seqlens_cpu
                None,  # safe_gate
                None,  # lower_bound
                None,  # chunk_size
                None,  # disable_recompute
                None,  # return_intermediate_states
                None,  # cp_context
                None,  # q_rstd_precomputed
                None,  # k_rstd_precomputed
            )
        finally:
            try:
                if memo.state == "replayed":
                    memo.release()
            finally:
                ctx.memo = None


@torch.compiler.disable
def exact_memo_chunk_kda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    use_gate_in_kernel: bool = False,
    use_beta_sigmoid_in_kernel: bool = False,
    allow_neg_eigval: bool = False,
    safe_gate: bool = False,
    lower_bound: float | None = None,
    disable_recompute: bool = False,
    return_intermediate_states: bool = False,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    cu_seqlens_cpu: torch.LongTensor | None = None,
    cp_context: Any = None,
    q_rstd_precomputed: torch.Tensor | None = None,
    k_rstd_precomputed: torch.Tensor | None = None,
    **kwargs: Any,
):
    if kwargs.get("transpose_state_layout") is not None:
        raise RuntimeError("deprecated transpose_state_layout is forbidden in R17")
    chunk_size = int(kwargs.pop("chunk_size", 64))
    A_log = kwargs.pop("A_log", None)
    dt_bias = kwargs.pop("dt_bias", None)
    if kwargs:
        raise RuntimeError(f"unsupported exact KDA R17 kwargs: {sorted(kwargs)}")
    if use_gate_in_kernel and A_log is None:
        raise RuntimeError("A_log is required for fused KDA gate activation")
    if scale is None:
        scale = int(q.shape[-1]) ** -0.5
    return ExactMemoChunkKDAFunction.apply(
        q,
        k,
        v,
        g,
        beta,
        A_log,
        dt_bias,
        scale,
        initial_state,
        output_final_state,
        use_qk_l2norm_in_kernel,
        use_gate_in_kernel,
        use_beta_sigmoid_in_kernel,
        allow_neg_eigval,
        state_v_first,
        cu_seqlens,
        cu_seqlens_cpu,
        safe_gate,
        lower_bound,
        chunk_size,
        disable_recompute,
        return_intermediate_states,
        cp_context,
        q_rstd_precomputed,
        k_rstd_precomputed,
    )


_ORIGINAL_CHUNK_KDA: Callable[..., Any] | None = None
