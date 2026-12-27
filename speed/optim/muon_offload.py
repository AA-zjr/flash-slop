"""Production-order raw-FP32 pinned-host Muon with CUDA staging slabs.

This module deliberately bypasses ``Optimizer.state_dict/load_state_dict`` for
Muon momentum.  Between optimizer steps all 225 momentum tensors live as raw
FP32 pinned CPU tensors.  Copy streams and persistent GPU slabs execute
H2D -> frozen NS5/update -> D2H in production parameter order.  The final D2H
may remain asynchronous across the next model step; same-stream ordering plus
an explicit prior-step event dependency protects the next H2D.  Checkpointing
always synchronizes every pending D2H before exposing raw state tensors.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import os
from typing import Any, Callable, Iterable, Sequence

import torch
from torch.optim.optimizer import Optimizer

from speed.runtime.logging import log_rank0

from .newton_schulz import (
    batched_zeropower_via_newtonschulz5,
    fused_muon_step_2d,
    zeropower_via_newtonschulz5,
)


@dataclass(frozen=True)
class MuonTensorSpec:
    ordinal: int
    name: str
    shape: tuple[int, int]

    @property
    def numel(self) -> int:
        return self.shape[0] * self.shape[1]


def inventory_payload(specs: Iterable[MuonTensorSpec]) -> bytes:
    return "".join(
        f"{spec.ordinal}\t{spec.name}\t{spec.shape[0]}\t{spec.shape[1]}\n"
        for spec in specs
    ).encode("utf-8")


def inventory_sha256(specs: Iterable[MuonTensorSpec]) -> str:
    return hashlib.sha256(inventory_payload(specs)).hexdigest()

RAW_CHECKPOINT_SCHEMA = "r17_raw_muon_fp32_pinned_v1"
PRODUCTION_MUON_LR = 0.01
PRODUCTION_MUON_MOMENTUM = 0.95
PRODUCTION_MUON_WEIGHT_DECAY = 0.0
PRODUCTION_MUON_NS_STEPS = 5
PRODUCTION_MUON_NESTEROV = True
PRODUCTION_AUX_LR = 1.0e-4
PRODUCTION_AUX_WEIGHT_DECAY = 0.0
PRODUCTION_BNB_MIN_8BIT_SIZE = 4096

# R22 operator-scheduling candidate: batch same-shape Newton-Schulz matrices so
# Blackwell sees fewer, larger strided-batched GEMMs instead of thousands of
# independent small launches.  group_size=1 is the exact R20/R21 fallback.
R22_MUON_GROUP_SIZE = int(os.environ.get("R22_MUON_GROUP_SIZE", "4"))
R22_MUON_GROUP_MAX_MIN_DIM = int(os.environ.get("R22_MUON_GROUP_MAX_MIN_DIM", "640"))
if R22_MUON_GROUP_SIZE not in (1, 2, 4, 8):
    raise RuntimeError("R22_MUON_GROUP_SIZE must be one of 1,2,4,8")
if R22_MUON_GROUP_MAX_MIN_DIM < 1:
    raise RuntimeError("R22_MUON_GROUP_MAX_MIN_DIM must be >= 1")


def muon_group_size_for_shape(
    shape: Sequence[int],
    *,
    group_size: int | None = None,
    max_min_dim: int | None = None,
) -> int:
    """Single source of truth for Muon batched-NS5 grouping threshold.

    Batched `baddbmm` accelerates skinny matrices (`min(shape) <= 640`, up to
    6.2x on 256x1280 and 1.25x on 548x1280) where launch/occupancy overhead
    dominates, but regresses -30%..-37% on large `1280`-wide matrices due to
    strided-batched GEMM fallback and mandatory `baddbmm` DtoD copies.
    """
    eff_group = int(R22_MUON_GROUP_SIZE if group_size is None else group_size)
    eff_max_min_dim = int(R22_MUON_GROUP_MAX_MIN_DIM if max_min_dim is None else max_min_dim)
    if eff_group <= 1 or len(shape) < 2:
        return 1
    return eff_group if min(int(shape[0]), int(shape[1])) <= eff_max_min_dim else 1


class R17PinnedHostMuon(Optimizer):
    """Fail-closed production Muon with FP32 momentum (pinned-CPU offload or GPU-resident)."""

    _batched_zeropower_via_newtonschulz5 = staticmethod(batched_zeropower_via_newtonschulz5)

    def __init__(
        self,
        params: Iterable[torch.Tensor],
        *,
        param_names: Sequence[str],
        ns_callable: Callable[..., torch.Tensor],
        lr: float = 1e-2,
        momentum: float = 0.95,
        weight_decay: float = 0.0,
        ns_steps: int = 5,
        nesterov: bool = True,
        allow_dynamic_inventory: bool = True,
        offload_to_cpu: bool = True,
    ) -> None:
        _ = allow_dynamic_inventory
        lr_f = float(lr)
        mom_f = float(momentum)
        wd_f = float(weight_decay)
        ns_i = int(ns_steps)
        nes_b = bool(nesterov)
        if not (math.isfinite(lr_f) and lr_f > 0.0):
            raise RuntimeError(f"R17 Muon requires finite lr > 0, got {lr!r}")
        if not (math.isfinite(mom_f) and 0.0 <= mom_f < 1.0):
            raise RuntimeError(f"R17 Muon requires finite momentum in [0, 1), got {momentum!r}")
        if not (math.isfinite(wd_f) and wd_f >= 0.0):
            raise RuntimeError(f"R17 Muon requires finite weight_decay >= 0, got {weight_decay!r}")
        if ns_i < 1:
            raise RuntimeError(f"R17 Muon requires ns_steps >= 1, got {ns_steps!r}")
        self._initial_recipe = (mom_f, wd_f, ns_i, nes_b, lr_f)
        parameters = list(params)
        names = tuple(str(name) for name in param_names)
        defaults = dict(
            lr=lr_f,
            momentum=mom_f,
            weight_decay=wd_f,
            ns_steps=ns_i,
            nesterov=nes_b,
        )
        super().__init__(parameters, defaults)
        if len(self.param_groups) != 1:
            raise RuntimeError("R17 Muon requires one production parameter group")
        if (
            not callable(ns_callable)
            or getattr(ns_callable, "__name__", None) != "zeropower_via_newtonschulz5"
        ):
            raise RuntimeError("R17 Muon requires the frozen NS5 callable")
        self._parameters = tuple(parameters)
        self._param_names = names
        self._allow_dynamic_inventory = True
        if not self._parameters:
            raise RuntimeError("R17 Muon inventory requires at least one parameter")
        if len(self._parameters) != len(self._param_names):
            raise RuntimeError("R17 Muon name count does not match parameters")
        if len(set(self._param_names)) != len(self._param_names):
            raise RuntimeError("R17 Muon parameter names are not unique")
        specs: list[MuonTensorSpec] = []
        for idx, (name, parameter) in enumerate(zip(self._param_names, self._parameters)):
            if parameter.ndim != 2:
                raise RuntimeError(
                    f"R17 Muon inventory requires 2D parameter {name}, "
                    f"got shape={tuple(parameter.shape)}"
                )
            specs.append(
                MuonTensorSpec(
                    ordinal=idx,
                    name=name,
                    shape=(int(parameter.shape[0]), int(parameter.shape[1])),
                )
            )
        self._specs = tuple(specs)
        self._expected_tensor_count = len(self._specs)
        self._expected_parameter_numel = sum(spec.numel for spec in self._specs)
        self._inventory_sha256 = inventory_sha256(self._specs)
        self._schedule_mode = os.environ.get("MUON_MATRIX_SCHEDULE", "ns_cost_desc").strip().lower()
        if self._schedule_mode == "production":
            self._schedule = tuple(range(len(self._specs)))
        elif self._schedule_mode == "ns_cost_desc":
            # Muon's NS5 cost grows roughly with numel * min(rows, cols).
            # Put long-running matrices first so their compute hides H2D/D2H
            # for the next long-running matrix; keep ordinal as a stable tie-break.
            self._schedule = tuple(
                sorted(
                    range(len(self._specs)),
                    key=lambda i: (
                        -(self._specs[i].numel * min(self._specs[i].shape)),
                        -self._specs[i].numel,
                        self._specs[i].ordinal,
                    ),
                )
            )
        else:
            raise RuntimeError("MUON_MATRIX_SCHEDULE must be production or ns_cost_desc")
        if sorted(self._schedule) != list(range(len(self._specs))):
            raise RuntimeError("R21 Muon matrix schedule is not a full permutation")
        self._group_size = int(R22_MUON_GROUP_SIZE)
        self._groups = self._build_group_schedule()
        self._ns_callable = ns_callable
        self._offload_to_cpu = bool(offload_to_cpu)
        self._host_states: list[torch.Tensor] | None = None
        self._gpu_states: list[torch.Tensor] | None = None
        self._slabs: tuple[torch.Tensor, ...] | None = None
        self._views: tuple[torch.Tensor, ...] = ()
        self._group_mom_slab: torch.Tensor | None = None
        self._group_grad_slab: torch.Tensor | None = None
        self._grad_scratch: torch.Tensor | None = None
        self._h2d_stream: torch.cuda.Stream | None = None
        self._d2h_stream: torch.cuda.Stream | None = None
        self._copy_stream: torch.cuda.Stream | None = None
        self._h2d_ready: tuple[torch.cuda.Event, ...] = ()
        self._compute_done: tuple[torch.cuda.Event, ...] = ()
        self._d2h_done: tuple[torch.cuda.Event, ...] = ()
        self._slab_free: tuple[torch.cuda.Event, ...] = ()
        self._slab_busy: list[bool] = [False, False, False]
        self._h2d_prefetched_step = -1
        self._pending_d2h = False
        self._steps = 0
        self._checkpoint_prepares = 0
        self._checkpoint_prepared_step = -1
        self._validate_parameter_inventory()

    def _build_group_schedule(self) -> tuple[tuple[int, ...], ...]:
        """Group identical matrix shapes while preserving cost-desc shape order."""
        if self._group_size <= 1:
            return tuple((index,) for index in self._schedule)
        by_shape: dict[tuple[int, int], list[int]] = {}
        for index in self._schedule:
            by_shape.setdefault(self._specs[index].shape, []).append(index)
        shape_order = sorted(
            by_shape,
            key=lambda shape: (
                -(shape[0] * shape[1] * min(shape)),
                -(shape[0] * shape[1]),
                shape[0],
                shape[1],
            ),
        )
        groups: list[tuple[int, ...]] = []
        for shape in shape_order:
            indices = by_shape[shape]
            # Large 1280-wide NS5 GEMMs already saturate SMs and avoid batched
            # `baddbmm` DtoD copy overhead; batch only skinny/medium shapes.
            shape_group_size = muon_group_size_for_shape(
                shape,
                group_size=self._group_size,
                max_min_dim=R22_MUON_GROUP_MAX_MIN_DIM,
            )
            for start in range(0, len(indices), shape_group_size):
                group = tuple(indices[start : start + shape_group_size])
                if not group:
                    continue
                if any(self._specs[index].shape != shape for index in group):
                    raise RuntimeError("R22 Muon grouped schedule mixed matrix shapes")
                groups.append(group)
        flattened = [index for group in groups for index in group]
        if sorted(flattened) != list(range(len(self._specs))):
            raise RuntimeError("R22 Muon grouped schedule is not a full permutation")
        return tuple(groups)

    def _group_view(self, slab_index: int, group: tuple[int, ...]) -> torch.Tensor:
        assert self._slabs is not None
        spec = self._specs[group[0]]
        count = len(group)
        numel = spec.numel
        return self._slabs[slab_index][: count * numel].view(count, *spec.shape)

    def _group_grad_view(self, group: tuple[int, ...]) -> torch.Tensor:
        assert self._group_grad_slab is not None
        spec = self._specs[group[0]]
        count = len(group)
        numel = spec.numel
        return self._group_grad_slab[: count * numel].view(count, *spec.shape)

    @torch.no_grad()
    def _update_group(
        self,
        group_indices: tuple[int, ...],
        momentum_batch: torch.Tensor,
        grads: tuple[torch.Tensor, ...],
        group: dict[str, Any],
    ) -> None:
        if len(group_indices) == 1:
            index = group_indices[0]
            self._update_one(
                self._parameters[index],
                grads[index],
                momentum_batch[0],
                group,
            )
            return
        g_batch = self._group_grad_view(group_indices)
        for lane, index in enumerate(group_indices):
            g_batch[lane].copy_(grads[index], non_blocking=False)
        lr = float(group["lr"])
        momentum = float(group["momentum"])
        weight_decay = float(group["weight_decay"])
        if weight_decay != 0.0:
            for index in group_indices:
                self._parameters[index].mul_(1.0 - lr * weight_decay)
        momentum_batch.mul_(momentum).add_(g_batch)
        if bool(group["nesterov"]):
            g_batch.add_(momentum_batch, alpha=momentum)
            update_input = g_batch
        else:
            update_input = momentum_batch
        update = self._batched_zeropower_via_newtonschulz5(
            update_input,
            steps=int(group["ns_steps"]),
            out_dtype=self._parameters[group_indices[0]].dtype,
        )
        rows, cols = self._specs[group_indices[0]].shape
        aspect = max(1.0, rows / max(1, cols)) ** 0.5
        step_alpha = -lr * aspect
        for lane, index in enumerate(group_indices):
            parameter = self._parameters[index]
            u_lane = update[lane]
            if u_lane.dtype != parameter.dtype:
                u_lane = u_lane.to(dtype=parameter.dtype)
            parameter.add_(u_lane, alpha=step_alpha)

    def _require_runtime_recipe(self) -> dict[str, Any]:
        if len(self.param_groups) != 1:
            raise RuntimeError("R17 Muon runtime recipe requires one parameter group")
        group = self.param_groups[0]
        base_lr = float(group.get("base_lr", float("nan")))
        observed_fixed = (
            float(group.get("momentum", float("nan"))),
            float(group.get("weight_decay", float("nan"))),
            int(group.get("ns_steps", -1)),
            bool(group.get("nesterov", False)),
            base_lr,
            group.get("role"),
        )
        expected_fixed = (*self._initial_recipe, "muon")
        lr = float(group.get("lr", float("nan")))
        max_allowed_lr = max(base_lr, 0.0) * (1.0 + 1e-6)
        if observed_fixed != expected_fixed or not (
            math.isfinite(lr) and 0.0 <= lr <= max_allowed_lr
        ):
            raise RuntimeError(
                "R17 Muon runtime recipe drifted: "
                f"fixed={observed_fixed} expected={expected_fixed} lr={lr}"
            )
        return group

    def _validate_parameter_inventory(self) -> None:
        if len(self._parameters) != self._expected_tensor_count:
            raise RuntimeError(
                f"R17 Muon parameter count={len(self._parameters)}, "
                f"expected={self._expected_tensor_count}"
            )
        if len(self._param_names) != self._expected_tensor_count:
            raise RuntimeError("R17 Muon name count does not match parameters")
        total = 0
        for index, (parameter, name, spec) in enumerate(
            zip(self._parameters, self._param_names, self._specs)
        ):
            if spec.ordinal != index or name != spec.name:
                raise RuntimeError(
                    "R17 Muon production order drifted: "
                    f"ordinal={index} expected={spec.name!r} observed={name!r}"
                )
            if tuple(parameter.shape) != spec.shape or parameter.ndim != 2:
                raise RuntimeError(
                    f"R17 Muon shape drift at {name}: "
                    f"expected={spec.shape} observed={tuple(parameter.shape)}"
                )
            if parameter.dtype != torch.bfloat16 or not parameter.is_cuda:
                raise RuntimeError(
                    f"R17 Muon requires CUDA BF16 parameter {name}, got "
                    f"{parameter.dtype} on {parameter.device}"
                )
            total += int(parameter.numel())
        if total != self._expected_parameter_numel:
            raise RuntimeError(
                f"R17 Muon parameter numel={total}, expected={self._expected_parameter_numel}"
            )
        devices = {parameter.device for parameter in self._parameters}
        if len(devices) != 1:
            raise RuntimeError(f"R17 Muon parameters span devices: {devices}")

    def _ensure_storage(self) -> None:
        if not self._offload_to_cpu:
            if self._gpu_states is not None:
                return
            device = self._parameters[0].device
            cap = torch.cuda.get_device_capability(device)
            if not self._allow_dynamic_inventory and cap != (12, 0):
                raise RuntimeError("R17 Muon is restricted to SM120")
            if cap[0] < 8:
                raise RuntimeError(f"R17 Muon requires SM80+, got {cap}")
            gpu_states: list[torch.Tensor] = []
            for spec in self._specs:
                state = torch.zeros(spec.shape, dtype=torch.float32, device=device)
                if state.dtype != torch.float32 or not state.is_cuda:
                    raise RuntimeError("R17 Muon failed to allocate GPU FP32 state")
                gpu_states.append(state)
            self._gpu_states = gpu_states
            if self._group_size <= 1:
                max_numel = max(spec.numel for spec in self._specs)
                self._grad_scratch = torch.empty(max_numel, dtype=torch.float32, device=device)
            else:
                batched_slab_numel = max(
                    (len(group) * self._specs[group[0]].numel for group in self._groups if len(group) > 1),
                    default=0,
                )
                if batched_slab_numel > 0:
                    self._group_mom_slab = torch.empty(
                        batched_slab_numel, dtype=torch.float32, device=device
                    )
                    self._group_grad_slab = torch.empty(
                        batched_slab_numel, dtype=torch.float32, device=device
                    )
            return
        if self._host_states is not None:
            return
        device = self._parameters[0].device
        cap = torch.cuda.get_device_capability(device)
        if not self._allow_dynamic_inventory and cap != (12, 0):
            raise RuntimeError("R17 Muon offload is restricted to SM120")
        if cap[0] < 8:
            raise RuntimeError(f"R17 Muon offload requires SM80+, got {cap}")
        host_states: list[torch.Tensor] = []
        for spec in self._specs:
            state = torch.zeros(spec.shape, dtype=torch.float32, pin_memory=True)
            if state.dtype != torch.float32 or not state.is_pinned() or state.is_cuda:
                raise RuntimeError("R17 Muon failed to allocate pinned CPU FP32 state")
            host_states.append(state)
        max_numel = max(spec.numel for spec in self._specs)
        if self._group_size <= 1:
            slab_numel = max_numel
        else:
            slab_numel = max(
                len(group) * self._specs[group[0]].numel for group in self._groups
            )
        slabs = tuple(
            torch.empty(slab_numel, dtype=torch.float32, device=device) for _ in range(3)
        )
        if len({int(slab.data_ptr()) for slab in slabs}) != 3:
            raise RuntimeError("R17 Muon staging slabs alias")
        self._host_states = host_states
        self._slabs = slabs
        if self._group_size <= 1:
            views: list[torch.Tensor | None] = [None] * len(self._specs)
            for schedule_pos, index in enumerate(self._schedule):
                spec = self._specs[index]
                views[index] = self._slabs[schedule_pos % 3][: spec.numel].view(spec.shape)
            if any(view is None for view in views):
                raise RuntimeError("R21 Muon matrix schedule left an unassigned staging view")
            self._views = tuple(view for view in views if view is not None)
            self._grad_scratch = torch.empty(max_numel, dtype=torch.float32, device=device)
        else:
            # One reusable FP32 gradient slab feeds all same-shape NS5 batches.
            self._group_grad_slab = torch.empty(slab_numel, dtype=torch.float32, device=device)
            self._views = ()
        self._h2d_stream = torch.cuda.Stream(device=device)
        self._d2h_stream = torch.cuda.Stream(device=device)
        self._copy_stream = self._d2h_stream
        event_count = len(self._schedule) if self._group_size <= 1 else len(self._groups)
        self._h2d_ready = tuple(torch.cuda.Event() for _ in range(event_count))
        self._compute_done = tuple(torch.cuda.Event() for _ in range(event_count))
        self._d2h_done = tuple(torch.cuda.Event() for _ in range(event_count))
        self._slab_free = tuple(torch.cuda.Event() for _ in range(3))
        self._slab_busy = [False, False, False]
        self._h2d_prefetched_step = -1

    def _require_step_grads(self) -> tuple[torch.Tensor, ...]:
        grads: list[torch.Tensor] = []
        for parameter, spec in zip(self._parameters, self._specs):
            grad = parameter.grad
            if grad is None:
                raise RuntimeError(f"R17 Muon missing production gradient: {spec.name}")
            if (
                tuple(grad.shape) != spec.shape
                or grad.dtype != torch.bfloat16
                or not grad.is_cuda
                or grad.device != parameter.device
            ):
                raise RuntimeError(
                    f"R17 Muon gradient drift at {spec.name}: "
                    f"shape={tuple(grad.shape)} dtype={grad.dtype} device={grad.device}"
                )
            grads.append(grad)
        if len(grads) != self._expected_tensor_count:
            raise RuntimeError(
                f"R17 Muon did not observe all {self._expected_tensor_count} production gradients"
            )
        return tuple(grads)

    @torch.no_grad()
    def _update_one(
        self,
        parameter: torch.Tensor,
        grad: torch.Tensor,
        momentum_buffer: torch.Tensor,
        group: dict[str, Any],
    ) -> None:
        weight_decay = float(group["weight_decay"])
        lr = float(group["lr"])
        momentum = float(group["momentum"])
        if self._ns_callable is zeropower_via_newtonschulz5 and fused_muon_step_2d(
            parameter,
            grad,
            momentum_buffer,
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            nesterov=bool(group["nesterov"]),
            steps=int(group["ns_steps"]),
        ):
            return
        if self._grad_scratch is not None:
            g = self._grad_scratch[: grad.numel()].view_as(grad)
            g.copy_(grad)
        else:
            g = grad.float()
        if weight_decay != 0.0:
            parameter.mul_(1.0 - lr * weight_decay)
        momentum_buffer.mul_(momentum).add_(g)
        if bool(group["nesterov"]):
            g.add_(momentum_buffer, alpha=momentum)
            update_input = g
        else:
            update_input = momentum_buffer
        try:
            update = self._ns_callable(
                update_input,
                steps=int(group["ns_steps"]),
                out_dtype=parameter.dtype,
            )
        except TypeError:
            update = self._ns_callable(update_input, steps=int(group["ns_steps"]))
        aspect = max(1.0, parameter.shape[0] / max(1, parameter.shape[1])) ** 0.5
        if update.dtype != parameter.dtype:
            update = update.to(dtype=parameter.dtype)
        parameter.add_(update, alpha=-lr * aspect)

    @torch.no_grad()
    def prefetch_next_step_h2d(self) -> None:
        """Enqueue the first 3 slabs' H2D transfers on _h2d_stream ahead of step()."""
        self._ensure_storage()
        if not self._offload_to_cpu:
            return
        if self._h2d_prefetched_step == self._steps:
            return
        assert self._host_states is not None
        assert self._h2d_stream is not None
        assert self._slabs is not None
        if self._group_size > 1:
            groups = self._groups
            for group_pos in range(min(3, len(groups))):
                slab_index = group_pos % 3
                group_indices = groups[group_pos]
                momentum_batch = self._group_view(slab_index, group_indices)
                with torch.cuda.stream(self._h2d_stream):
                    if self._slab_busy[slab_index]:
                        self._h2d_stream.wait_event(self._slab_free[slab_index])
                    if self._pending_d2h:
                        self._h2d_stream.wait_event(self._d2h_done[group_pos])
                    for lane, index in enumerate(group_indices):
                        momentum_batch[lane].copy_(
                            self._host_states[index], non_blocking=True
                        )
                    self._h2d_ready[group_pos].record(self._h2d_stream)
                self._slab_busy[slab_index] = True
        else:
            schedule = self._schedule
            for schedule_pos in range(min(3, len(schedule))):
                slab_index = schedule_pos % 3
                index = schedule[schedule_pos]
                with torch.cuda.stream(self._h2d_stream):
                    if self._slab_busy[slab_index]:
                        self._h2d_stream.wait_event(self._slab_free[slab_index])
                    if self._pending_d2h:
                        self._h2d_stream.wait_event(self._d2h_done[index])
                    self._views[index].copy_(
                        self._host_states[index], non_blocking=True
                    )
                    self._h2d_ready[index].record(self._h2d_stream)
                self._slab_busy[slab_index] = True
        self._h2d_prefetched_step = self._steps

    @torch.no_grad()
    def _step_grouped(
        self, grads: tuple[torch.Tensor, ...], group: dict[str, Any]
    ) -> None:
        assert self._host_states is not None
        assert self._h2d_stream is not None
        assert self._d2h_stream is not None
        assert self._slabs is not None
        compute_stream = torch.cuda.current_stream(self._parameters[0].device)
        groups = self._groups
        if not groups:
            raise RuntimeError("R22 Muon grouped schedule is empty")

        self.prefetch_next_step_h2d()

        for group_pos, group_indices in enumerate(groups):
            slab_index = group_pos % 3
            momentum_batch = self._group_view(slab_index, group_indices)
            compute_stream.wait_event(self._h2d_ready[group_pos])
            self._update_group(group_indices, momentum_batch, grads, group)
            self._compute_done[group_pos].record(compute_stream)
            with torch.cuda.stream(self._d2h_stream):
                self._d2h_stream.wait_event(self._compute_done[group_pos])
                for lane, index in enumerate(group_indices):
                    self._host_states[index].copy_(
                        momentum_batch[lane], non_blocking=True
                    )
                self._d2h_done[group_pos].record(self._d2h_stream)
                self._slab_free[slab_index].record(self._d2h_stream)
            next_pos = group_pos + 3
            if next_pos < len(groups):
                next_indices = groups[next_pos]
                next_batch = self._group_view(slab_index, next_indices)
                with torch.cuda.stream(self._h2d_stream):
                    self._h2d_stream.wait_event(self._slab_free[slab_index])
                    if self._pending_d2h:
                        self._h2d_stream.wait_event(self._d2h_done[next_pos])
                    for lane, index in enumerate(next_indices):
                        next_batch[lane].copy_(
                            self._host_states[index], non_blocking=True
                        )
                    self._h2d_ready[next_pos].record(self._h2d_stream)

    @torch.no_grad()
    def _step_gpu_resident(
        self, grads: tuple[torch.Tensor, ...], group: dict[str, Any]
    ) -> None:
        """Execute Muon directly against GPU-resident FP32 momentum buffers (zero PCIe traffic)."""
        assert self._gpu_states is not None
        if self._group_size > 1:
            for group_indices in self._groups:
                if len(group_indices) == 1:
                    index = group_indices[0]
                    self._update_one(
                        self._parameters[index],
                        grads[index],
                        self._gpu_states[index],
                        group,
                    )
                else:
                    assert self._group_mom_slab is not None
                    spec = self._specs[group_indices[0]]
                    count = len(group_indices)
                    numel = spec.numel
                    momentum_batch = self._group_mom_slab[: count * numel].view(count, *spec.shape)
                    for lane, index in enumerate(group_indices):
                        momentum_batch[lane].copy_(self._gpu_states[index])
                    self._update_group(group_indices, momentum_batch, grads, group)
                    for lane, index in enumerate(group_indices):
                        self._gpu_states[index].copy_(momentum_batch[lane])
            return
        for index in self._schedule:
            self._update_one(
                self._parameters[index],
                grads[index],
                self._gpu_states[index],
                group,
            )

    @torch.no_grad()
    def step(self, closure: Callable[[], Any] | None = None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        group = self._require_runtime_recipe()
        self._ensure_storage()
        grads = self._require_step_grads()
        if not self._offload_to_cpu:
            self._step_gpu_resident(grads, group)
            self._steps += 1
            return loss
        assert self._host_states is not None
        assert self._h2d_stream is not None
        assert self._d2h_stream is not None
        if self._group_size > 1:
            self._step_grouped(grads, group)
            self._pending_d2h = True
            self._steps += 1
            return loss
        compute_stream = torch.cuda.current_stream(self._parameters[0].device)
        count = len(self._specs)
        schedule = self._schedule

        self.prefetch_next_step_h2d()

        for schedule_pos, index in enumerate(schedule):
            slab_index = schedule_pos % 3
            compute_stream.wait_event(self._h2d_ready[index])
            self._update_one(
                self._parameters[index],
                grads[index],
                self._views[index],
                group,
            )
            self._compute_done[index].record(compute_stream)
            with torch.cuda.stream(self._d2h_stream):
                self._d2h_stream.wait_event(self._compute_done[index])
                self._host_states[index].copy_(
                    self._views[index], non_blocking=True
                )
                self._d2h_done[index].record(self._d2h_stream)
                self._slab_free[slab_index].record(self._d2h_stream)
            next_pos = schedule_pos + 3
            if next_pos < count:
                next_index = schedule[next_pos]
                with torch.cuda.stream(self._h2d_stream):
                    self._h2d_stream.wait_event(self._slab_free[slab_index])
                    if self._pending_d2h:
                        self._h2d_stream.wait_event(self._d2h_done[next_index])
                    self._views[next_index].copy_(
                        self._host_states[next_index], non_blocking=True
                    )
                    self._h2d_ready[next_index].record(self._h2d_stream)

        self._pending_d2h = True
        self._steps += 1
        return loss

    def synchronize_all_d2h(self) -> None:
        self._ensure_storage()
        if not self._offload_to_cpu:
            return
        if not self._pending_d2h:
            return
        final_event = (
            self._d2h_done[len(self._groups) - 1]
            if self._group_size > 1
            else self._d2h_done[self._schedule[-1]]
        )
        final_event.synchronize()
        if not all(event.query() for event in self._d2h_done):
            raise RuntimeError("R17 Muon checkpoint wait left a pending D2H event")
        self._pending_d2h = False

    def prepare_checkpoint(self) -> None:
        if not self._offload_to_cpu:
            self._ensure_storage()
            assert self._gpu_states is not None
            if not all(state.dtype == torch.float32 and state.is_cuda for state in self._gpu_states):
                raise RuntimeError("R17 Muon pre-save GPU state is not raw CUDA FP32")
            if self._parameters and self._parameters[0].is_cuda:
                torch.cuda.current_stream(self._parameters[0].device).synchronize()
            self._checkpoint_prepares += 1
            self._checkpoint_prepared_step = self._steps
            return
        if self._checkpoint_prepared_step == self._steps and not self._pending_d2h:
            return
        self.synchronize_all_d2h()
        assert self._host_states is not None
        if not all(
            state.dtype == torch.float32 and state.is_pinned() and not state.is_cuda
            for state in self._host_states
        ):
            raise RuntimeError("R17 Muon pre-save state is not raw pinned CPU FP32")
        self._checkpoint_prepares += 1
        self._checkpoint_prepared_step = self._steps

    def state_dict(self) -> dict[str, Any]:
        # Intentionally bypass the generic Optimizer serializer, which may
        # cast/move state according to parameter dtype/device.
        self.prepare_checkpoint()
        states_src = self._host_states if self._offload_to_cpu else self._gpu_states
        assert states_src is not None
        group = self.param_groups[0]
        return {
            "schema": RAW_CHECKPOINT_SCHEMA,
            "inventory_sha256": self._inventory_sha256,
            "matrix_schedule": self._schedule_mode,
            "runtime_group_size": self._group_size,
            "tensor_count": self._expected_tensor_count,
            "parameter_numel": self._expected_parameter_numel,
            "steps": self._steps,
            "hyperparameters": {
                key: group[key]
                for key in (
                    "lr",
                    "momentum",
                    "weight_decay",
                    "ns_steps",
                    "nesterov",
                    "base_lr",
                    "role",
                )
                if key in group
            },
            "states": [
                {
                    "ordinal": spec.ordinal,
                    "name": spec.name,
                    "shape": list(spec.shape),
                    # Always serialize raw CPU FP32 so GPU-resident and CPU-offloaded
                    # checkpoints are 100% bit-exact interchangeable.
                    "momentum_buffer_fp32": (
                        state.detach()
                        if self._offload_to_cpu
                        else state.detach().to(device="cpu", dtype=torch.float32)
                    ),
                }
                for spec, state in zip(self._specs, states_src)
            ],
        }

    def load_state_dict(
        self,
        state_dict: dict[str, Any],
        *,
        allow_partial_name_match: bool = False,
    ) -> None:
        # Intentionally bypass the generic Optimizer loader and every cast.
        if not isinstance(state_dict, dict):
            raise RuntimeError("R17 Muon raw state must be a dict")
        if state_dict.get("schema") != RAW_CHECKPOINT_SCHEMA:
            raise RuntimeError(
                "R17 Muon refuses legacy/generic optimizer state; "
                f"expected schema={RAW_CHECKPOINT_SCHEMA!r}"
            )
        rows = state_dict.get("states")
        if not isinstance(rows, list):
            raise RuntimeError("R17 Muon raw checkpoint state list missing")
        if not allow_partial_name_match:
            if state_dict.get("inventory_sha256") != self._inventory_sha256:
                raise RuntimeError("R17 Muon raw checkpoint inventory digest mismatch")
            if len(rows) != self._expected_tensor_count:
                raise RuntimeError("R17 Muon raw checkpoint state count mismatch")
            self._ensure_storage()
            states_dst = self._host_states if self._offload_to_cpu else self._gpu_states
            assert states_dst is not None
            for expected, target, row in zip(self._specs, states_dst, rows):
                if not isinstance(row, dict):
                    raise RuntimeError(
                        f"R17 Muon raw checkpoint row is not a dict at {expected.ordinal}"
                    )
                raw = row.get("momentum_buffer_fp32")
                if (
                    row.get("ordinal") != expected.ordinal
                    or row.get("name") != expected.name
                    or tuple(row.get("shape", ())) != expected.shape
                ):
                    raise RuntimeError(
                        f"R17 Muon raw checkpoint identity drift at {expected.ordinal}"
                    )
                if (
                    not isinstance(raw, torch.Tensor)
                    or raw.dtype != torch.float32
                    or raw.is_cuda
                    or tuple(raw.shape) != expected.shape
                ):
                    raise RuntimeError(
                        f"R17 Muon raw checkpoint tensor drift at {expected.name}"
                    )
                target.copy_(raw)
        else:
            # Explicit stage adaptation (e.g. Stage-1 -> U-MoLT-CT1): match all unchanged
            # 2D matrices by exact (name, shape) and zero-init newly added/split projections.
            self._ensure_storage()
            states_dst = self._host_states if self._offload_to_cpu else self._gpu_states
            assert states_dst is not None
            by_name: dict[str, dict[str, Any]] = {}
            for row in rows:
                if isinstance(row, dict) and isinstance(row.get("name"), str):
                    by_name[row["name"]] = row
            matched = 0
            fresh = 0
            for expected, target in zip(self._specs, states_dst):
                row = by_name.get(expected.name)
                raw = row.get("momentum_buffer_fp32") if isinstance(row, dict) else None
                if (
                    isinstance(raw, torch.Tensor)
                    and raw.dtype == torch.float32
                    and not raw.is_cuda
                    and tuple(raw.shape) == expected.shape
                ):
                    target.copy_(raw)
                    matched += 1
                else:
                    target.zero_()
                    fresh += 1
            log_rank0(
                f"🔄 R17 Muon partial-name adaptation: restored {matched}/{len(self._specs)} "
                f"momentum buffers, zero-initialized {fresh} newly added/split 2D matrices."
            )
        hyperparameters = state_dict.get("hyperparameters", {})
        if not isinstance(hyperparameters, dict):
            raise RuntimeError("R17 Muon raw hyperparameters must be a dict")
        for key in ("lr", "momentum", "weight_decay", "ns_steps", "nesterov", "base_lr", "role"):
            if key in hyperparameters:
                self.param_groups[0][key] = hyperparameters[key]
        self._require_runtime_recipe()
        self._steps = int(state_dict.get("steps", 0))
        self._pending_d2h = False
        self._slab_busy = [False, False, False]
        self._h2d_prefetched_step = -1
        self._checkpoint_prepared_step = -1

    def state_vram_bytes(self) -> int:
        if self._offload_to_cpu or self._gpu_states is None:
            return 0
        total = sum(int(s.numel() * s.element_size()) for s in self._gpu_states)
        if self._group_mom_slab is not None:
            total += int(self._group_mom_slab.numel() * self._group_mom_slab.element_size())
        if self._group_grad_slab is not None:
            total += int(self._group_grad_slab.numel() * self._group_grad_slab.element_size())
        if self._grad_scratch is not None:
            total += int(self._grad_scratch.numel() * self._grad_scratch.element_size())
        return total

    def diagnostics(self) -> dict[str, Any]:
        self._require_runtime_recipe()
        self._ensure_storage()
        batched_min_dims = [
            min(self._specs[group[0]].shape)
            for group in self._groups
            if len(group) > 1
        ]
        if self._offload_to_cpu:
            assert self._host_states is not None and self._slabs is not None
            host_pinned_gib = (
                sum(int(value.numel() * value.element_size()) for value in self._host_states)
                / 1024**3
            )
            gpu_resident_gib = 0.0
            slab_count = len(self._slabs)
            slab_mib_each = (
                self._slabs[0].numel() * self._slabs[0].element_size() / 1024**2
            )
        else:
            assert self._gpu_states is not None
            host_pinned_gib = 0.0
            gpu_resident_gib = (
                sum(int(value.numel() * value.element_size()) for value in self._gpu_states)
                / 1024**3
            )
            slab_count = 0
            slab_mib_each = 0.0
        return {
            "schema": RAW_CHECKPOINT_SCHEMA,
            "offload_to_cpu": self._offload_to_cpu,
            "tensor_count": len(self._parameters),
            "parameter_numel": sum(int(value.numel()) for value in self._parameters),
            "host_pinned_gib": host_pinned_gib,
            "gpu_resident_gib": gpu_resident_gib,
            "slab_count": slab_count,
            "slab_mib_each": slab_mib_each,
            "group_size": self._group_size,
            "group_max_min_dim": int(R22_MUON_GROUP_MAX_MIN_DIM),
            "group_count": len(self._groups),
            "batched_group_count": len(batched_min_dims),
            "single_group_count": len(self._groups) - len(batched_min_dims),
            "max_batched_min_dim": max(batched_min_dims, default=0),
            "pending_d2h": self._pending_d2h,
            "steps": self._steps,
            "checkpoint_prepares": self._checkpoint_prepares,
            "generic_state_dict_used": False,
            "generic_load_state_dict_used": False,
        }


def _named_optimizer_map(composite_optimizer: Any) -> dict[str, Any]:
    rows = getattr(composite_optimizer, "named_optimizers", None)
    if not isinstance(rows, list):
        raise RuntimeError("R17 expected the frozen CompositeOptimizer")
    mapping = dict(rows)
    if list(mapping) != ["muon", "aux_lion8bit"]:
        raise RuntimeError(
            "R17 CompositeOptimizer keys/order drifted: "
            f"observed={list(mapping)} expected=['muon', 'aux_lion8bit']"
        )
    if not isinstance(mapping["muon"], R17PinnedHostMuon):
        raise RuntimeError("R17 CompositeOptimizer did not install pinned-host Muon")
    return mapping


def verify_r17_optimizer_topology(composite_optimizer: Any) -> dict[str, Any]:
    mapping = _named_optimizer_map(composite_optimizer)
    aux_args = getattr(mapping["aux_lion8bit"], "args", None)
    min_8bit = int(getattr(aux_args, "min_8bit_size", -1))
    if min_8bit <= 0:
        raise RuntimeError(f"R17 Lion8bit min_8bit_size must be > 0, got {min_8bit}")
    aux_groups = getattr(mapping["aux_lion8bit"], "param_groups", None)
    if not isinstance(aux_groups, list) or len(aux_groups) not in (1, 2):
        raise RuntimeError(
            "R17 Lion8bit auxiliary recipe requires 1 or 2 parameter groups "
            f"(decay / no_decay), got {0 if not isinstance(aux_groups, list) else len(aux_groups)}"
        )
    valid_roles = {"aux_lion8bit", "aux_lion8bit_decay", "aux_lion8bit_no_decay"}
    for aux_group in aux_groups:
        betas = tuple(float(value) for value in aux_group.get("betas", ()))
        wd = float(aux_group.get("weight_decay", float("nan")))
        base_lr = float(aux_group.get("base_lr", float("nan")))
        aux_lr = float(aux_group.get("lr", float("nan")))
        role = aux_group.get("role")
        if (
            len(betas) != 2
            or not (0.0 < betas[0] < 1.0 and 0.0 < betas[1] < 1.0)
            or not (math.isfinite(wd) and wd >= 0.0)
            or not (math.isfinite(base_lr) and base_lr > 0.0)
            or not (math.isfinite(aux_lr) and 0.0 <= aux_lr <= base_lr * (1.0 + 1e-6))
            or role not in valid_roles
        ):
            raise RuntimeError(
                "R17 Lion8bit auxiliary recipe invalid: "
                f"role={role!r} betas={betas} wd={wd} base_lr={base_lr} lr={aux_lr}"
            )
        if role == "aux_lion8bit_no_decay" and wd != 0.0:
            raise RuntimeError(
                f"R17 Lion8bit aux_lion8bit_no_decay must have weight_decay=0.0, got {wd}"
            )
    diagnostics = mapping["muon"].diagnostics()
    mode_tag = "cpu_pinned" if diagnostics.get("offload_to_cpu", True) else "gpu_fp32"
    log_rank0(
        f"R17 optimizer verified | mode={mode_tag} | keys=muon,aux_lion8bit | "
        f"aux_groups={len(aux_groups)} | "
        f"raw_host_fp32={diagnostics['host_pinned_gib']:.3f}GiB | "
        f"gpu_fp32={diagnostics.get('gpu_resident_gib', 0.0):.3f}GiB | "
        f"slabs={diagnostics['slab_count']}x{diagnostics['slab_mib_each']:.3f}MiB | "
        f"ns_group={diagnostics['group_size']} max_min_dim={diagnostics['group_max_min_dim']} "
        f"groups={diagnostics['group_count']}"
    )
    return diagnostics


def prepare_r17_muon_checkpoint(composite_optimizer: Any) -> None:
    mapping = _named_optimizer_map(composite_optimizer)
    mapping["muon"].prepare_checkpoint()


def prefetch_r17_muon_h2d(composite_optimizer: Any) -> None:
    mapping = _named_optimizer_map(composite_optimizer)
    mapping["muon"].prefetch_next_step_h2d()


def r17_muon_diagnostics(composite_optimizer: Any) -> dict[str, Any]:
    return _named_optimizer_map(composite_optimizer)["muon"].diagnostics()
