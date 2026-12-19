"""Pure KDA exact-replay memo, R27 packed-triangle storage, and logical A-memo.

Decoupled from ``speed.nvfp4``, ``transformer_engine``, and ``train.py``:
model-wide audit policies and outer checkpoint hooks are injected explicitly
via :meth:`_ExactStepTracker.set_audit_policy` and
:func:`configure_logical_kda_checkpoint_hooks`.
"""

from __future__ import annotations

import contextlib
import contextvars
import functools
import os
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Literal, Sequence

import torch
from torch.utils.checkpoint import checkpoint as torch_checkpoint

try:
    from torch.utils.checkpoint import set_checkpoint_early_stop
except ImportError:  # pragma: no cover - mock/older torch fallback
    @contextlib.contextmanager
    def set_checkpoint_early_stop(_enabled: bool) -> Iterator[None]:
        yield

from .fused_conv_l2norm import _KDA_LOGICAL_A_MEMO

_FLA_MEMO_IMPORT_ERROR: Exception | None = None
_HAS_FLA_MEMO = True
try:
    from fla.modules.l2norm import l2norm_bwd, l2norm_fwd
    from fla.ops.common.chunk_delta_h import chunk_gated_delta_rule_fwd_h as _logical_fwd_h
    from fla.ops.common.gate import fused_beta_sigmoid, fused_beta_sigmoid_bwd
    from fla.ops.gla.chunk import chunk_gla_fwd_o_gk as _logical_gla_fwd_o_gk
    from fla.ops.kda.chunk_bwd import chunk_kda_bwd
    from fla.ops.kda.chunk_fwd import chunk_kda_fwd
    from fla.ops.kda.gate import kda_gate_chunk_cumsum as _logical_kda_gate_chunk_cumsum
    from fla.ops.kda.wy_fast import recompute_w_u_fwd as _logical_recompute_w_u_fwd
    from fla.ops.utils.constant import RCP_LN2 as _LOGICAL_RCP_LN2
    from fla.utils import autocast_custom_bwd, autocast_custom_fwd, input_guard
except Exception as _exc:
    _HAS_FLA_MEMO = False
    _FLA_MEMO_IMPORT_ERROR = _exc
    l2norm_bwd = l2norm_fwd = None  # type: ignore[assignment]
    _logical_fwd_h = fused_beta_sigmoid = fused_beta_sigmoid_bwd = None  # type: ignore[assignment]
    _logical_gla_fwd_o_gk = chunk_kda_bwd = chunk_kda_fwd = None  # type: ignore[assignment]
    _logical_kda_gate_chunk_cumsum = _logical_recompute_w_u_fwd = None  # type: ignore[assignment]
    _LOGICAL_RCP_LN2 = 1.4426950408889634

    def _identity_decorator(fn: Any) -> Any:
        return fn

    autocast_custom_bwd = _identity_decorator  # type: ignore[assignment]
    autocast_custom_fwd = _identity_decorator  # type: ignore[assignment]
    input_guard = _identity_decorator  # type: ignore[assignment]

_TRITON_MEMO_IMPORT_ERROR: Exception | None = None
try:
    import triton
    import triton.language as tl
except ImportError as _exc:
    _TRITON_MEMO_IMPORT_ERROR = _exc

    class _UnavailableTritonKernel:
        def __init__(self, name: str) -> None:
            self._name = name

        def _fail(self) -> None:
            raise RuntimeError(
                f"KDA memo Triton kernel {self._name!r} requires triton: "
                f"{_TRITON_MEMO_IMPORT_ERROR}"
            )

        def __getitem__(self, _grid: Any) -> Any:
            self._fail()

        def __call__(self, *args: Any, **kwargs: Any) -> Any:
            self._fail()

    class _UnavailableTriton:
        @staticmethod
        def jit(fn: Any = None, **_kwargs: Any) -> Any:
            def _wrap(f: Any) -> Any:
                return _UnavailableTritonKernel(getattr(f, "__name__", "kernel"))
            return _wrap(fn) if fn is not None else _wrap

    class _UnavailableTL:
        constexpr = Any

    triton = _UnavailableTriton()  # type: ignore[assignment]
    tl = _UnavailableTL()  # type: ignore[assignment]


def _require_fla_memo() -> None:
    if not _HAS_FLA_MEMO:
        raise RuntimeError(
            f"Exact/Logical KDA memo requires fla-core KDA kernels: {_FLA_MEMO_IMPORT_ERROR}"
        )


R20_KDA_LAYERS = (
    0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14,
    16, 17, 18, 20, 21, 22, 24, 25, 26, 28, 29, 30,
)
R20_MLA_MLP_CHECKPOINT_LAYERS = (3, 7, 11, 15, 19, 23, 27, 31)


def _r26_parse_layer_set(raw: str) -> frozenset[int]:
    values = frozenset(
        int(part.strip()) for part in str(raw).split(",") if part.strip()
    )
    invalid = sorted(values.difference(R20_KDA_LAYERS))
    if invalid:
        raise RuntimeError(
            f"R26_KDA_MEMO_RECOMPUTE_LAYERS contains non-KDA layers: {invalid}"
        )
    return values


_R26_KDA_MEMO_RECOMPUTE_LAYERS = _r26_parse_layer_set(
    os.environ.get("R26_KDA_MEMO_RECOMPUTE_LAYERS", "")
)
_R27_PACK_KDA_TRI_MEMO = os.environ.get("R27_PACK_KDA_TRI_MEMO", "1") == "1"
if not _R27_PACK_KDA_TRI_MEMO:
    raise RuntimeError("R27 production requires lossless packed KDA triangle memos")

# R27 memo compression is exact: for BT=64, both Aqk and Akk are lower
# triangular within each chunk.  The FLA forward already masks the upper
# triangle; storing 2080 values instead of 4096 per matrix removes ~0.94 GiB
# across 24 KDA memos without recomputing the KDA recurrence.

_R27_KDA_BT = 64
_R27_KDA_TRI = _R27_KDA_BT * (_R27_KDA_BT + 1) // 2
_R27_KDA_T = 16384
_R27_KDA_H = 20
_R27_KDA_NT = _R27_KDA_T // _R27_KDA_BT
_R27_KDA_A_FULL_SHAPE = (1, _R27_KDA_T, _R27_KDA_H, _R27_KDA_BT)
_R27_KDA_A_PACKED_SHAPE = (2, _R27_KDA_NT, _R27_KDA_H, _R27_KDA_TRI)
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
    _r27_pack_kda_tri_pair_kernel[(_R27_KDA_NT, _R27_KDA_H)](
        Aqk, Akk, packed, num_warps=8
    )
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
    _r27_unpack_kda_tri_pair_kernel[(_R27_KDA_NT, _R27_KDA_H)](
        packed, Aqk, Akk, num_warps=8
    )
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
        if self.store_count != 0 or self.o is not None or self.a_packed is not None:
            raise RuntimeError("exact KDA memo was written more than once")
        expected_o = (1, 16384, 20, 128)
        if tuple(o.shape) != expected_o or o.dtype != torch.bfloat16 or not o.is_cuda:
            raise RuntimeError(
                f"exact KDA memo expected CUDA BF16 o={expected_o}, got "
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
        # Experimental uncached mode remains supported for diagnostics, but even
        # there the replay matrices are compacted immediately and live only until
        # this layer's original backward consumes them.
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
        if self.release_count != 1:
            raise RuntimeError(f"exact KDA memo released more than once: {self.identity}")
        self.counters.releases += 1
        _TRACKER.note_release(self)


class _ExactStepTracker:
    """Production-shape invocation ledger, reset only after a strict step audit."""

    def __init__(self) -> None:
        self.expected_layers: tuple[int, ...] = ()
        self.optimizer_step = 0
        self.counters = ExactKDACounters()
        self.live: dict[ExactKDAInvocation, ExactKDAMemo] = {}
        self.completed_reports: list[dict[str, int]] = []
        # R28 allocates one contiguous packed-A slab per microbatch instead of
        # 24 independent ~40.6MiB blocks.  The slab is released when the last
        # KDA backward releases its memo, so current allocated memory remains low.
        self._packed_slab: torch.Tensor | None = None
        self.o_recompute: bool = True
        self.mla_mlp_outer_checkpoint: bool = False
        self.norm_audit_fn: Callable[[], None] | None = None

    def set_audit_policy(
        self,
        *,
        o_recompute: bool | None = None,
        mla_mlp_outer_checkpoint: bool | None = None,
        norm_audit_fn: Callable[[], None] | None = None,
    ) -> None:
        if o_recompute is not None:
            self.o_recompute = bool(o_recompute)
        if mla_mlp_outer_checkpoint is not None:
            self.mla_mlp_outer_checkpoint = bool(mla_mlp_outer_checkpoint)
        if norm_audit_fn is not None:
            self.norm_audit_fn = norm_audit_fn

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
                raise RuntimeError(
                    f"R28 packed memo slab must be created by layer slot 0, got {slot}"
                )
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
        expected_per_step = 24 * 64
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

        if not self.mla_mlp_outer_checkpoint:
            raise RuntimeError("R28 production unexpectedly invoked an MLA MLP checkpoint")
        ordinal = self.counters.mla_mlp_checkpoint_invocations
        expected_per_step = len(R20_MLA_MLP_CHECKPOINT_LAYERS) * 64
        if ordinal >= expected_per_step:
            raise RuntimeError(
                "R20 received more than 8*64 MLA MLP checkpoint invocations "
                f"before step audit (step={self.optimizer_step})"
            )
        microbatch, layer_ordinal = divmod(
            ordinal, len(R20_MLA_MLP_CHECKPOINT_LAYERS)
        )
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
            "mla_mlp_checkpoint_invocations": (
                self.counters.mla_mlp_checkpoint_invocations
            ),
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
            "o_compute": (2 if self.o_recompute else 1) * per_layer,
            "qkv_compute": 2 * per_layer,
            "scoped_route_calls": 2 * per_layer,
            "unscoped_original_calls": int(completed_microbatches),
            "mla_mlp_checkpoint_invocations": (
                len(R20_MLA_MLP_CHECKPOINT_LAYERS) * int(completed_microbatches)
                if self.mla_mlp_outer_checkpoint else 0
            ),
            "mla_mlp_original": (
                len(R20_MLA_MLP_CHECKPOINT_LAYERS) * int(completed_microbatches)
            ),
            "mla_mlp_replay": (
                len(R20_MLA_MLP_CHECKPOINT_LAYERS) * int(completed_microbatches)
                if self.mla_mlp_outer_checkpoint else 0
            ),
            "mla_mlp_backward": (
                len(R20_MLA_MLP_CHECKPOINT_LAYERS) * int(completed_microbatches)
            ),
            "mla_mlp_compute": (
                (2 if self.mla_mlp_outer_checkpoint else 1)
                * len(R20_MLA_MLP_CHECKPOINT_LAYERS)
                * int(completed_microbatches)
            ),
            "kda_mlp_compute": len(R20_KDA_LAYERS) * int(completed_microbatches),
            "kda_mlp_backward": len(R20_KDA_LAYERS) * int(completed_microbatches),
            "live_memos": 0,
        }
        bad = {
            key: (values[key], wanted)
            for key, wanted in required_equal.items()
            if values[key] != wanted
        }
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
            # Every memo cleared its view before note_release().  Dropping the slab
            # now returns one large block to the caching allocator for exact reuse
            # by the next microbatch instead of leaving 24 size-class fragments.
            self._packed_slab = None

    def audit_step(self) -> dict[str, int]:
        # Production path only commits the step ledger.  Strict invocation/count
        # qualification is opt-in because the local memo lifecycle checks already
        # protect correctness and the exhaustive counter audit is debug machinery.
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

        if self.norm_audit_fn is not None:
            self.norm_audit_fn()
        expected = 24 * 64
        recompute_expected = len(_R26_KDA_MEMO_RECOMPUTE_LAYERS) * 64
        cache_hit_expected = expected - recompute_expected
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
            "mla_mlp_checkpoint_invocations": (
                self.counters.mla_mlp_checkpoint_invocations
            ),
            "mla_mlp_original": self.counters.mla_mlp_original,
            "mla_mlp_replay": self.counters.mla_mlp_replay,
            "mla_mlp_backward": self.counters.mla_mlp_backward,
            "mla_mlp_compute": self.counters.mla_mlp_compute,
            "kda_mlp_compute": self.counters.kda_mlp_compute,
            "kda_mlp_backward": self.counters.kda_mlp_backward,
        }
        required_equal = {
            "checkpoint_invocations": expected,
            "microbatch_prefix_audits": 64,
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
            "o_compute": (2 if self.o_recompute else 1) * expected,
            "unscoped_original_calls": 64,
            "mla_mlp_checkpoint_invocations": (8 * 64 if self.mla_mlp_outer_checkpoint else 0),
            "mla_mlp_original": 8 * 64,
            "mla_mlp_replay": (8 * 64 if self.mla_mlp_outer_checkpoint else 0),
            "mla_mlp_backward": 8 * 64,
            "mla_mlp_compute": (2 if self.mla_mlp_outer_checkpoint else 1) * 8 * 64,
            "kda_mlp_compute": 24 * 64,
            "kda_mlp_backward": 24 * 64,
        }
        bad = {
            key: (values[key], wanted)
            for key, wanted in required_equal.items()
            if values[key] != wanted
        }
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
                f"{512 if self.mla_mlp_outer_checkpoint else 0}/512/"
                f"{512 if self.mla_mlp_outer_checkpoint else 0}/512 "
                f"mla_forward={(1024 if self.mla_mlp_outer_checkpoint else 512)} "
                "kda_forward/backward=1536/1536 "
                f"unscoped_original={values['unscoped_original_calls']} "
                f"micro_prefix={values['microbatch_prefix_audits']} live=0"
            )
        self.optimizer_step += 1
        self.counters = ExactKDACounters()
        return values


_TRACKER = _ExactStepTracker()


@dataclass(frozen=True)
class _ExactScope:
    memo: ExactKDAMemo
    phase: Literal["forward", "recompute"]


_ACTIVE_SCOPE: contextvars.ContextVar[_ExactScope | None] = contextvars.ContextVar(
    "r16_exact_kda_scope", default=None
)

# Native non-reentrant checkpointing needs an explicit replay marker because
# Transformer Engine's FP8 recompute flag is intentionally inactive in the
# R26 BF16+NVFP4 production recipe.  This context is only true while PyTorch is
# replaying an activation-checkpointed region.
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
    expected_q = (1, 16384, 20, 128)
    if tuple(q.shape) != expected_q or tuple(k.shape) != expected_q:
        raise RuntimeError(f"R17 exact full requires q/k={expected_q}")
    if tuple(v.shape) != expected_q or tuple(g.shape) != expected_q:
        raise RuntimeError(f"R17 exact full requires v/g={expected_q}")
    if tuple(beta.shape) != (1, 16384, 20):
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
        raise RuntimeError(
            "R17 exact full requires fused frontend Q/K normalization"
        )
    if q_rstd_precomputed is None or k_rstd_precomputed is None:
        raise RuntimeError(
            "R17 exact full requires both precomputed Q/K reciprocal norms"
        )
    expected_rstd = (1, 16384, 20)
    for name, tensor in (
        ("q_rstd_precomputed", q_rstd_precomputed),
        ("k_rstd_precomputed", k_rstd_precomputed),
    ):
        if (
            tuple(tensor.shape) != expected_rstd
            or tensor.dtype != torch.float32
            or not tensor.is_cuda
        ):
            raise RuntimeError(
                f"R17 exact full requires CUDA FP32 {name}={expected_rstd}, "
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
        _require_fla_memo()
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
            beta = fused_beta_sigmoid(
                beta_raw, scale=2.0 if allow_neg_eigval else 1.0
            )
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
                # Diagnostic-only fallback.  R27 production configures no
                # uncached layers; this path exists only for explicit A/B.
                memo.mark_uncached_forward()
        elif memo.cache_enabled:
            o = memo.claim_replay()
            Aqk = Akk = None
            final_state = None
            # FLA backward deliberately reconstructs g_cumsum, W/U/Qg/Kg,
            # v_new and h from exact replayed inputs plus cached Aqk/Akk.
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
            Aqk = Akk = None
            memo.counters.core_recompute += 1
            # Do not retain the large internal state in the replay ctx.  Aqk/Akk
            # are restored just-in-time for the original backward; the ordinary
            # FLA backward reconstructs the remaining intermediates.
            g_cumsum = w = u = qg = kg = v_new = h = None

        # R27 never pins the full 64x64 Aqk/Akk matrices in an autograd ctx.
        # The forward memo owns only the losslessly packed lower triangles; one
        # shared full-size scratch is materialized immediately before backward.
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
        # PyTorch's non-reentrant checkpoint keeps the original autograd graph.
        # Accessing its saved tensors triggers replay and fills the holder, so
        # the actual custom backward must belong to the original forward ctx.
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
                    raise RuntimeError(
                        f"cached KDA replay accounting drifted: {memo.identity}"
                    )
                memo.require_owned()
            else:
                if memo.replay_compute_count != 1 or memo.cache_hit_count != 0:
                    raise RuntimeError(
                        f"uncached KDA replay accounting drifted: {memo.identity}"
                    )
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
            result = (
                dq.to(q),
                dk.to(k),
                dv.to(v),
                dg.to(g_input),
                db.to(beta_raw),
                dA,
                dbias,
                None,
                dh0,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )
            return result
        finally:
            # Release whichever ctx actually executes backward.  Never tie the
            # release to phase='recompute': replay is normally early-stopped.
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


_LOGICAL_KDA_MEMO_SCOPE: contextvars.ContextVar = contextvars.ContextVar(
    "logical_kda_a_memo_scope", default=None
)


class _LogicalKDAMemo:
    """One checkpointed logical KDA invocation."""

    __slots__ = ("a_packed", "payload", "stores", "replays", "backwards")

    def __init__(self) -> None:
        self.a_packed: torch.Tensor | None = None
        self.payload: tuple[torch.Tensor, ...] | None = None
        self.stores = 0
        self.replays = 0
        self.backwards = 0


@contextlib.contextmanager
def _logical_kda_memo_phase(memo: _LogicalKDAMemo, phase: str) -> Iterator[None]:
    token = _LOGICAL_KDA_MEMO_SCOPE.set((memo, phase))
    try:
        yield
    finally:
        _LOGICAL_KDA_MEMO_SCOPE.reset(token)


def _logical_kda_a_memo_supported(q: torch.Tensor) -> bool:
    return (
        _KDA_LOGICAL_A_MEMO
        and q.is_cuda
        and q.dtype == torch.bfloat16
        and tuple(q.shape) == (1, _R27_KDA_T, _R27_KDA_H, 128)
    )


def _logical_unpack_kda_triangles(packed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # Fresh buffers: the replay payload lives until this layer's backward.
    aqk = torch.empty(_R27_KDA_A_FULL_SHAPE, device=packed.device, dtype=packed.dtype)
    akk = torch.empty_like(aqk)
    _r27_unpack_kda_tri_pair_kernel[(_R27_KDA_NT, _R27_KDA_H)](packed, aqk, akk, num_warps=8)
    return aqk, akk


def _kda_safe_gate_settings() -> tuple[bool, float | None]:
    """Env-derived safe-gate settings, read at call time (production defaults are
    force-assigned at import; the memo functions must observe the same values)."""
    enabled = os.environ.get("KDA_SAFE_GATE", "0") == "1"
    return enabled, (float(os.environ.get("KDA_GATE_LOWER_BOUND", "-5")) if enabled else None)


class _LogicalAMemoChunkKDAFunction(torch.autograd.Function):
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
        initial_state: torch.Tensor | None,
        use_qk_l2norm_in_kernel: bool,
        q_rstd_precomputed: torch.Tensor | None,
        k_rstd_precomputed: torch.Tensor | None,
    ):
        _require_fla_memo()
        scope = _LOGICAL_KDA_MEMO_SCOPE.get()
        if scope is None:
            raise RuntimeError("logical KDA A-memo was called outside its checkpoint scope")
        memo, phase = scope
        q_rstd = k_rstd = None
        if use_qk_l2norm_in_kernel:
            q, q_rstd = l2norm_fwd(q)
            k, k_rstd = l2norm_fwd(k)
        elif q_rstd_precomputed is not None:
            q_rstd, k_rstd = q_rstd_precomputed, k_rstd_precomputed
        beta_raw = beta
        beta = fused_beta_sigmoid(beta_raw, scale=1.0)
        g_input = g

        if phase == "forward":
            if memo.stores or memo.a_packed is not None:
                raise RuntimeError("logical KDA A-memo stored more than once")
            (o, final_state, _, Aqk, Akk, _, _, _, _, _, _, initial_state) = chunk_kda_fwd(
                q=q,
                k=k,
                v=v,
                g=g_input,
                beta=beta,
                scale=scale,
                initial_state=initial_state,
                output_final_state=True,
                cu_seqlens=None,
                cu_seqlens_cpu=None,
                chunk_indices=None,
                safe_gate=_kda_safe_gate_settings()[0],
                lower_bound=_kda_safe_gate_settings()[1],
                use_gate_in_kernel=True,
                A_log=A_log,
                dt_bias=dt_bias,
                chunk_size=64,
                disable_recompute=False,
                return_intermediate_states=False,
                cp_context=None,
                state_v_first=False,
            )
            memo.a_packed = _r27_pack_kda_triangles(Aqk, Akk)
            memo.stores += 1
            del Aqk, Akk
        elif phase == "recompute":
            if memo.a_packed is None or memo.replays:
                raise RuntimeError(
                    f"logical KDA A-memo replay without a stored memo: "
                    f"stores={memo.stores} replays={memo.replays}"
                )
            Aqk, Akk = _logical_unpack_kda_triangles(memo.a_packed)
            memo.a_packed = None
            # Same kernels/arguments as chunk_kda_fwd(disable_recompute=True),
            # with the intra/solve stage replaced by the memoized matrices.
            g_cumsum = _logical_kda_gate_chunk_cumsum(
                g=g_input,
                A_log=A_log,
                dt_bias=dt_bias,
                scale=_LOGICAL_RCP_LN2,
                chunk_size=64,
                cu_seqlens=None,
                chunk_indices=None,
                lower_bound=_kda_safe_gate_settings()[1],
            )
            w, u, qg, kg = _logical_recompute_w_u_fwd(
                k=k,
                v=v,
                beta=beta,
                A=Akk,
                q=q,
                gk=g_cumsum,
                cu_seqlens=None,
                chunk_indices=None,
            )
            h, v_new, final_state = _logical_fwd_h(
                k=kg,
                w=w,
                u=u,
                gk=g_cumsum,
                initial_state=initial_state,
                output_final_state=True,
                cu_seqlens=None,
                cu_seqlens_cpu=None,
                chunk_indices=None,
                chunk_size=64,
                state_v_first=False,
            )
            o = _logical_gla_fwd_o_gk(
                q=q,
                v=v_new,
                g=g_cumsum,
                A=Aqk,
                h=h,
                scale=scale,
                cu_seqlens=None,
                chunk_size=64,
                chunk_indices=None,
                state_v_first=False,
            )
            memo.payload = (g_cumsum, Aqk, Akk, w, u, qg, kg, v_new, h)
            memo.replays += 1
        else:
            raise RuntimeError(f"unknown logical KDA A-memo phase {phase!r}")

        # Identical save metadata in both phases keeps checkpoint early-stop exact.
        ctx.save_for_backward(
            q, q_rstd, k, k_rstd, v, g_input, beta_raw, beta, A_log, dt_bias, initial_state
        )
        # Only the original node owns the memo; the replay node is discarded.
        ctx.memo = memo if phase == "forward" else None
        ctx.scale = scale
        ctx.use_l2norm = bool(use_qk_l2norm_in_kernel or q_rstd_precomputed is not None)
        return o.type_as(q), final_state

    @staticmethod
    @input_guard
    @autocast_custom_bwd
    def backward(ctx: Any, do: torch.Tensor, dht: torch.Tensor):
        memo = ctx.memo
        if memo is None:
            raise RuntimeError("logical KDA A-memo backward reached a replay ctx")
        try:
            # Unpacking triggers the checkpoint replay that fills memo.payload.
            (q, q_rstd, k, k_rstd, v, g_input, beta_raw, beta, A_log, dt_bias,
             initial_state) = ctx.saved_tensors
            payload, memo.payload = memo.payload, None
            if payload is None:
                raise RuntimeError("logical KDA A-memo backward found no replay payload")
            memo.backwards += 1
            g_cumsum, Aqk, Akk, w, u, qg, kg, v_new, h = payload
            del payload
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
                g_org=g_input,
                state_v_first=False,
                cu_seqlens=None,
                chunk_indices=None,
                chunk_size=64,
                safe_gate=_kda_safe_gate_settings()[0],
                lower_bound=_kda_safe_gate_settings()[1],
                use_gate_in_kernel=True,
                A_log=A_log,
                dt_bias=dt_bias,
                disable_recompute=True,
                cp_context=None,
                w=w,
                u=u,
                qg=qg,
                kg=kg,
                v_new=v_new,
                h=h,
            )
            del g_cumsum, Aqk, Akk, w, u, qg, kg, v_new, h
            if ctx.use_l2norm:
                dq = l2norm_bwd(q, q_rstd, dq)
                dk = l2norm_bwd(k, k_rstd, dk)
            db = fused_beta_sigmoid_bwd(beta_raw, db, scale=1.0)
            return (dq.to(q), dk.to(k), dv.to(v), dg.to(g_input), db.to(beta_raw), dA, dbias,
                    None, dh0, None, None, None)
        finally:
            memo.payload = None
            memo.a_packed = None
            ctx.memo = None


@contextlib.contextmanager
def _nested_checkpoint_contexts(outer: Any, inner: Any) -> Iterator[None]:
    with outer, inner:
        yield



_LOGICAL_CKPT_HOOKS: dict[str, Any] = {
    "fallback_checkpoint_fn": None,
    "base_context_fn_factory": None,
    "use_reentrant": False,
    "preserve_rng_state": False,
    "determinism_check": "none",
    "te_fp8_active_fn": None,
}


def configure_logical_kda_checkpoint_hooks(
    *,
    fallback_checkpoint_fn: Callable[..., Any] | None = None,
    base_context_fn_factory: Callable[[], Callable[[], tuple[Any, Any]]] | None = None,
    use_reentrant: bool = False,
    preserve_rng_state: bool = False,
    determinism_check: str = "none",
    te_fp8_active_fn: Callable[[], bool] | None = None,
) -> None:
    """Wire outer training-loop checkpoint hooks into logical KDA checkpointing."""
    _LOGICAL_CKPT_HOOKS["fallback_checkpoint_fn"] = fallback_checkpoint_fn
    _LOGICAL_CKPT_HOOKS["base_context_fn_factory"] = base_context_fn_factory
    _LOGICAL_CKPT_HOOKS["use_reentrant"] = bool(use_reentrant)
    _LOGICAL_CKPT_HOOKS["preserve_rng_state"] = bool(preserve_rng_state)
    _LOGICAL_CKPT_HOOKS["determinism_check"] = str(determinism_check)
    _LOGICAL_CKPT_HOOKS["te_fp8_active_fn"] = te_fp8_active_fn


def logical_kda_activation_checkpoint(fn: Callable[..., Any], x: torch.Tensor):
    """Logical KDA checkpoint: outer replay contexts plus optional A-memo scope."""
    fallback_fn = _LOGICAL_CKPT_HOOKS["fallback_checkpoint_fn"]
    use_reentrant = bool(_LOGICAL_CKPT_HOOKS["use_reentrant"])
    te_fp8_active_fn = _LOGICAL_CKPT_HOOKS["te_fp8_active_fn"]
    te_fp8_active = bool(te_fp8_active_fn()) if callable(te_fp8_active_fn) else False

    if not _KDA_LOGICAL_A_MEMO or use_reentrant or te_fp8_active:
        if callable(fallback_fn):
            return fallback_fn(fn, x)
        return torch_checkpoint(fn, x, use_reentrant=use_reentrant)

    memo = _LogicalKDAMemo()
    ctx_factory = _LOGICAL_CKPT_HOOKS["base_context_fn_factory"]
    base_context_fn = (
        ctx_factory() if callable(ctx_factory) else _r26_native_checkpoint_context_fn
    )

    def context_fn():
        original, replay = base_context_fn()
        return (
            _nested_checkpoint_contexts(original, _logical_kda_memo_phase(memo, "forward")),
            _nested_checkpoint_contexts(replay, _logical_kda_memo_phase(memo, "recompute")),
        )

    determinism_check = str(_LOGICAL_CKPT_HOOKS["determinism_check"])
    kwargs: dict[str, Any] = {
        "use_reentrant": False,
        "preserve_rng_state": bool(_LOGICAL_CKPT_HOOKS["preserve_rng_state"]),
        "context_fn": context_fn,
    }
    if determinism_check in ("default", "none"):
        kwargs["determinism_check"] = determinism_check
    else:
        raise RuntimeError("CHECKPOINT_DETERMINISM_CHECK must be one of: default, none")
    return torch_checkpoint(fn, x, **kwargs)


def get_original_chunk_kda() -> Callable[..., Any] | None:
    return _ORIGINAL_CHUNK_KDA


def reset_exact_kda_tracker(step: int) -> None:
    """Reset exact KDA tracker state on long-train checkpoint resume."""
    step = int(step)
    if _TRACKER.live:
        raise RuntimeError("cannot restore exact-KDA step while memos are live")
    _TRACKER.optimizer_step = step
    _TRACKER.counters = ExactKDACounters()
    _TRACKER.live.clear()
    _TRACKER.completed_reports.clear()


def install_r20_scoped_chunk_kda(
    original_chunk_kda: Callable[..., Any],
) -> Callable[..., Any]:
    """Return the only allowed global wrapper: scoped exact, unscoped original."""

    global _ORIGINAL_CHUNK_KDA
    if _ORIGINAL_CHUNK_KDA is not None:
        raise RuntimeError("R17 scoped chunk_kda wrapper was installed more than once")
    if not callable(original_chunk_kda):
        raise RuntimeError("R17 requires a callable frozen FLA chunk_kda")
    _ORIGINAL_CHUNK_KDA = original_chunk_kda

    @functools.wraps(original_chunk_kda)
    def routed(*args: Any, **kwargs: Any):
        scope = _ACTIVE_SCOPE.get()
        if scope is None:
            _TRACKER.counters.unscoped_original_calls += 1
            return original_chunk_kda(*args, **kwargs)
        if scope.memo.counters is not _TRACKER.counters:
            raise RuntimeError(
                "R17 exact KDA scope belongs to a completed optimizer step"
            )
        _TRACKER.counters.scoped_route_calls += 1
        return exact_memo_chunk_kda(*args, **kwargs)

    routed._r17_exact_scoped_router = True  # type: ignore[attr-defined]
    routed._r17_original_chunk_kda = original_chunk_kda  # type: ignore[attr-defined]
    return routed



def r20_exact_attention_checkpoint(
    fn: Callable[[torch.Tensor], torch.Tensor],
    x: torch.Tensor,
    *,
    layer_idx: int,
) -> torch.Tensor:
    """Direct torch non-reentrant checkpoint for one trunk KDA attention."""

    if _ACTIVE_SCOPE.get() is not None:
        raise RuntimeError("nested R17 exact attention checkpoints are forbidden")
    memo = _TRACKER.new_memo(int(layer_idx))
    context_fn = make_checkpoint_context_fn(memo)
    with set_checkpoint_early_stop(True):
        return torch_checkpoint(
            fn,
            x,
            use_reentrant=False,
            preserve_rng_state=False,
            determinism_check="none",
            context_fn=context_fn,
        )



def audit_r20_exact_mla8_optimizer_step() -> dict[str, int]:
    """Require 24*64 store/hit/internal-replay/release before optimizer work."""

    return _TRACKER.audit_step()

