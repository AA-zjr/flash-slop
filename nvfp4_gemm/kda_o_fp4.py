"""RTX 5090 / SM120 training-only NVFP4 KDA output projection.

Drop-in ``nn.Linear`` replacement for the KDA output projection. Retains the
quantized input activation so the wgrad GEMM can run without recomputing it.

Original module documentation, preserved verbatim from ``train.py``:

RTX 5090 / SM120 training-only NVFP4 KDA output projection.

This operator is deliberately isolated from the already-qualified QKV class.
It accepts only the production bias-free ``2560 -> 1280`` KDA ``o_proj`` and
owns separate packed scratch for checkpoint-recomputed inputs and output
gradients.  In particular, its ``[16384, 1280]`` output-gradient scratch must
never alias the same-shaped QKV recomputed-input scratch.
"""


from __future__ import annotations

from ..loop.optimized import (
    parameter_bank as _loop_parameter_bank,
    record_backward as _loop_record_fp4_backward,
    resolve_runtime_owner as _loop_resolve_fp4_owner,
)
from .policy import (
    SM120FP4Policy,
    _R22_FP4_WEIGHT_PREFETCH,
    _R22_FP4_WGRAD_GEMM_ACCUM,
    _activation_quantizer,
    _gemm,
    _gradient_quantizer,
    _is_nvfp4,
    _nvfp4_columnwise_only_alias,
    _weight_quantizer,
    _wgrad_stream,
)
from .quant import (
    allocate_sm120_nvfp4_buffers,
    quantize_sm120_nvfp4,
    swap_sm120_nvfp4_delayed_amax,
)
from .slot_resume import _longtrain_restore_fp4_slot_if_pending


import os
from typing import Any, Dict, Optional, Tuple

import torch
from torch import nn



_O_EXPECTED_IN_FEATURES = 2560
_O_EXPECTED_OUT_FEATURES = 1280

# These tables intentionally do not reuse either shared table from
# sm120_kda_qkv_fp4.  O backward executes before QKV backward, so sharing the
# equal-shaped O output-gradient and QKV input buffers would corrupt QKV Wgrad.
_SHARED_RECOMPUTE_INPUT_O: Dict[
    Tuple[int, int, int], SM120NVFP4Buffers
] = {}
_SHARED_OUTPUT_GRAD_O: Dict[Tuple[int, int, int], SM120NVFP4Buffers] = {}
# R28 forward-only rowwise scratch for KDA O.  Each layer owns its columnwise
# payload until Wgrad; the rowwise payload is consumed immediately by fprop and
# can therefore be overwritten by the next layer on the same stream.
_SHARED_FPROP_ROWWISE_INPUT_O: Dict[Tuple[int, int, int], SM120NVFP4Buffers] = {}
_R26_RECOMPUTE_KDA_O_INPUT = os.environ.get("R26_RECOMPUTE_KDA_O_INPUT", "0") == "1"
_R28_KDA_O_WGRAD_ONLY = os.environ.get("R28_KDA_O_WGRAD_ONLY", "1") == "1"
if _R26_RECOMPUTE_KDA_O_INPUT and _R28_KDA_O_WGRAD_ONLY:
    raise RuntimeError("R28 KDA O cannot enable replay-input and Wgrad-only retention together")


def _allocate_shared_o(
    table: Dict[Tuple[int, int, int], SM120NVFP4Buffers],
    tensor: torch.Tensor,
) -> SM120NVFP4Buffers:
    key = (
        int(tensor.device.index or 0),
        int(tensor.shape[0]),
        int(tensor.shape[1]),
    )
    shared = table.get(key)
    if shared is None:
        shared = allocate_sm120_nvfp4_buffers(tensor)
        table[key] = shared
        return shared
    return allocate_sm120_nvfp4_buffers(tensor, shared_storage=shared)


def _allocate_o_wgrad_retained(tensor: torch.Tensor) -> SM120NVFP4Buffers:
    """Share only O-input rowwise storage; retain columnwise data per layer."""
    key = (
        int(tensor.device.index or 0),
        int(tensor.shape[0]),
        int(tensor.shape[1]),
    )
    shared = _SHARED_FPROP_ROWWISE_INPUT_O.get(key)
    if shared is None:
        # First layer becomes both the rowwise scratch owner and one ordinary
        # private columnwise owner.  Later layers alias only its rowwise pair.
        shared = allocate_sm120_nvfp4_buffers(tensor)
        _SHARED_FPROP_ROWWISE_INPUT_O[key] = shared
        return shared
    return allocate_sm120_nvfp4_buffers(
        tensor, shared_rowwise_storage=shared
    )


class _SM120KDAOFP4Function(torch.autograd.Function):
    """Three real NVFP4 GEMMs: Fprop, Dgrad, and Wgrad."""

    @staticmethod
    def forward(
        ctx: Any,
        inp: torch.Tensor,
        weight: torch.Tensor,
        owner: "SM120KDAOFP4Linear",
    ) -> torch.Tensor:
        if inp.device.type != "cuda" or inp.dtype != torch.bfloat16:
            raise RuntimeError("SM120 FP4 KDA o_proj requires CUDA BF16 activations")
        if int(inp.shape[-1]) != owner.in_features:
            raise RuntimeError(
                f"SM120 FP4 KDA o_proj expected K={owner.in_features}, "
                f"got {inp.shape[-1]}"
            )
        input_shape = tuple(inp.shape)
        x = inp.reshape(-1, owner.in_features).contiguous()
        if int(x.shape[0]) != 16384:
            raise RuntimeError(
                "SM120 FP4 KDA o_proj is restricted to the production 16K token rows"
            )

        q_weight = owner._get_quantized_weight(weight)
        q_input = owner._quantize_activation(
            "input",
            x,
            quantizer=owner._q_input,
            stochastic_rounding=False,
            seed=owner._sr_seed + 3,
            defer_delayed_commit=True,
        )
        if not _is_nvfp4(q_input):
            raise RuntimeError("KDA o_proj input quantization did not produce NVFP4")
        out = _gemm(q_weight, q_input, out_dtype=torch.bfloat16)

        ctx.owner = owner
        ctx.input_shape = input_shape
        ctx.q_weight = q_weight
        if owner.checkpoint_recomputed_input:
            ctx.q_input = None
        elif _R28_KDA_O_WGRAD_ONLY:
            # Fprop has already consumed the rowwise payload on the current stream.
            # O Wgrad needs only the columnwise NVFP4 orientation; keep that private
            # per layer and do not retain the shared rowwise fprop scratch in ctx.
            ctx.q_input = _nvfp4_columnwise_only_alias(q_input)
        else:
            ctx.q_input = q_input
        if owner.checkpoint_recomputed_input:
            # Unpacking x is the ordering point that triggers ordinary R12
            # non-reentrant replay before this backward consumes it.
            ctx.save_for_backward(x)
        else:
            # R17 owns the original packed O input.  Saving the BF16 ordering
            # tensor would force checkpoint replay through O fprop and destroy
            # the qualified O=1 early-stop contract.
            ctx.save_for_backward()
        return out.reshape(*input_shape[:-1], owner.out_features)

    @staticmethod
    def backward(
        ctx: Any,
        grad_output: torch.Tensor,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], None]:
        owner: SM120KDAOFP4Linear = ctx.owner
        _loop_record_fp4_backward(owner)
        if owner.checkpoint_recomputed_input:
            (x,) = ctx.saved_tensors
            buffers = owner._quant_buffers.get("input")
            if buffers is None:
                raise RuntimeError("KDA checkpoint recompute did not rebuild o_proj input")
            q_input = buffers.storage
        else:
            q_input = ctx.q_input
            if q_input is None:
                raise RuntimeError("Non-checkpointed KDA o_proj lost its private input")

        dy = grad_output.reshape(-1, owner.out_features).contiguous().to(torch.bfloat16)
        q_dy = owner._quantize_activation(
            "output_grad",
            dy,
            quantizer=owner._q_output_grad,
            stochastic_rounding=owner.policy.gradient_stochastic_rounding,
            seed=owner._sr_seed + 11,
            defer_delayed_commit=True,
        )
        if not _is_nvfp4(q_dy):
            raise RuntimeError(
                "KDA o_proj output-gradient quantization did not produce NVFP4"
            )

        main_stream = torch.cuda.current_stream(dy.device)
        _pw = bool(owner.policy.parallel_wgrad) and not torch.cuda.is_current_stream_capturing()
        wgrad_stream = None
        direct_wgrad_accum = bool(
            owner.manual_grad_accumulation and _R22_FP4_WGRAD_GEMM_ACCUM
        )
        wgrad_overwrite = bool(_loop_parameter_bank(owner)._weight_grad_accumulator_need_overwrite)
        wgrad_out = owner._get_weight_grad_accumulator() if direct_wgrad_accum else None
        wgrad_dtype = owner.weight.dtype if direct_wgrad_accum else torch.float32
        if _pw:
            wgrad_stream = _wgrad_stream(int(dy.device.index or 0))
            wgrad_stream.wait_stream(main_stream)
            with torch.cuda.stream(wgrad_stream):
                d_weight = _gemm(
                    q_input,
                    q_dy,
                    layout="NT",
                    out_dtype=wgrad_dtype,
                    grad=True,
                    auxiliary_workspace=True,
                    out=wgrad_out,
                    accumulate=direct_wgrad_accum and not wgrad_overwrite,
                )

        d_input = _gemm(
            ctx.q_weight,
            q_dy,
            layout="NN",
            out_dtype=torch.bfloat16,
            grad=True,
        )
        if not _pw:
            d_weight = _gemm(
                q_input,
                q_dy,
                layout="NT",
                out_dtype=wgrad_dtype,
                grad=True,
                out=wgrad_out,
                accumulate=direct_wgrad_accum and not wgrad_overwrite,
            )
        else:
            assert wgrad_stream is not None
            main_stream.wait_stream(wgrad_stream)
            # d_weight was allocated on the private Wgrad stream but is
            # consumed below on the main stream.  Keep its caching-allocator
            # storage alive until that main-stream add/cast has completed.
            d_weight.record_stream(main_stream)

        # Both streams have consumed packed data and scale metadata.
        owner._commit_delayed_activation("input")
        owner._commit_delayed_activation("output_grad")

        if owner.manual_grad_accumulation:
            if direct_wgrad_accum:
                _loop_parameter_bank(owner)._weight_grad_accumulator_need_overwrite = False
            else:
                owner._accumulate_weight_grad(d_weight)
            d_weight_result: Optional[torch.Tensor] = None
        else:
            d_weight_result = d_weight.to(dtype=_weight_dtype(owner.weight))
        return d_input.reshape(ctx.input_shape), d_weight_result, None


def _weight_dtype(weight: torch.Tensor) -> torch.dtype:
    """Keep the autograd boundary explicit without coupling to the QKV file."""

    return weight.dtype


class SM120KDAOFP4Linear(nn.Module):
    """Exact production KDA output projection with cached NVFP4 weights."""

    _instance_counter = 0

    def __init__(
        self,
        in_features: int = _O_EXPECTED_IN_FEATURES,
        out_features: int = _O_EXPECTED_OUT_FEATURES,
        *,
        bias: bool = False,
        device: str | torch.device = "cuda",
        params_dtype: torch.dtype = torch.bfloat16,
        policy: Optional[SM120FP4Policy] = None,
        manual_grad_accumulation: bool = False,
        checkpoint_recomputed_input: bool = False,
    ) -> None:
        super().__init__()
        if (int(in_features), int(out_features)) != (
            _O_EXPECTED_IN_FEATURES,
            _O_EXPECTED_OUT_FEATURES,
        ):
            raise RuntimeError("SM120 FP4 KDA o_proj is restricted to 2560 -> 1280")
        if bias:
            raise RuntimeError("Production KDA o_proj is bias-free")
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
            raise RuntimeError("SM120 FP4 KDA o_proj requires RTX 5090 / SM120")

        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.bias = None
        self.policy = policy or SM120FP4Policy()
        self.manual_grad_accumulation = bool(manual_grad_accumulation)
        self.checkpoint_recomputed_input = bool(checkpoint_recomputed_input)
        # R28 may retain only the columnwise Wgrad payload while sharing rowwise
        # fprop storage across all 24 KDA layers.

        instance_index = SM120KDAOFP4Linear._instance_counter
        SM120KDAOFP4Linear._instance_counter += 1
        self._sr_seed = int(20260810 + 19_000_033 + instance_index * 1_000_003)

        self.weight = nn.Parameter(
            torch.empty(
                self.out_features,
                self.in_features,
                device=device,
                dtype=params_dtype,
            )
        )
        nn.init.normal_(self.weight, mean=0.0, std=0.02)

        self._q_weight = _weight_quantizer(self.policy)
        self._q_input = _activation_quantizer(self.policy)
        self._q_output_grad = _gradient_quantizer(self.policy)
        self._cached_weight: Any = None
        self._cached_version: Optional[Tuple[int, int]] = None
        self._quant_buffers: Dict[str, SM120NVFP4Buffers] = {}
        self._quant_shapes: Dict[str, Tuple[int, int, torch.device]] = {}
        self._delayed_initialized: Dict[str, bool] = {}
        self._sr_offset_tensors: Dict[str, torch.Tensor] = {}
        self._weight_grad_accumulator: Optional[torch.Tensor] = None
        self._weight_grad_accumulator_need_overwrite = True
        self.weight_cache_builds = 0
        self._r22_cache_ready_event: Optional[torch.cuda.Event] = None

    @torch.no_grad()
    def copy_from(self, module: nn.Module) -> None:
        source_bias = getattr(module, "bias", None)
        if source_bias is not None and int(source_bias.numel()) != 0:
            raise RuntimeError("Cannot copy a biased module into KDA o_proj")
        if tuple(module.weight.shape) != (self.out_features, self.in_features):
            raise RuntimeError(
                f"Unexpected KDA o_proj weight shape: {tuple(module.weight.shape)}"
            )
        self.weight.copy_(module.weight)
        self.weight.requires_grad_(module.weight.requires_grad)
        self.train(module.training)
        self.invalidate_weight_cache()

    @torch.no_grad()
    def _get_quantized_weight(self, weight: torch.Tensor) -> Any:
        bank = _loop_parameter_bank(self)
        if bank is not self:
            return bank._get_quantized_weight(weight)
        version = (int(weight.data_ptr()), int(weight._version))
        if self._cached_version != version:
            if self._cached_weight is None:
                self._cached_weight = self._q_weight(weight)
            else:
                staged = self._q_weight(weight)
                self._cached_weight.copy_from_storage(staged)
            if not _is_nvfp4(self._cached_weight):
                raise RuntimeError("KDA o_proj weight quantization did not produce NVFP4")
            self._cached_version = version
            self.weight_cache_builds += 1
        ready = self._r22_cache_ready_event
        if ready is not None:
            torch.cuda.current_stream(weight.device).wait_event(ready)
            self._r22_cache_ready_event = None
        return self._cached_weight

    @torch.no_grad()
    def prefetch_weight_cache(self, stream: torch.cuda.Stream) -> None:
        if not _R22_FP4_WEIGHT_PREFETCH:
            return
        with torch.cuda.stream(stream):
            self._get_quantized_weight(self.weight)
            event = torch.cuda.Event()
            event.record(stream)
        self._r22_cache_ready_event = event

    def invalidate_weight_cache(self) -> None:
        self._cached_version = None
        self._r22_cache_ready_event = None

    def _sr_offset_tensor(self, slot: str, device: torch.device) -> torch.Tensor:
        value = self._sr_offset_tensors.get(slot)
        if value is None or value.device != device:
            value = torch.zeros((1,), device=device, dtype=torch.int64)
            self._sr_offset_tensors[slot] = value
        return value

    def _quantize_activation(
        self,
        slot: str,
        tensor: torch.Tensor,
        **kwargs: Any,
    ) -> Any:
        shape_key = (int(tensor.shape[0]), int(tensor.shape[1]), tensor.device)
        if self._quant_shapes.get(slot) != shape_key:
            if slot == "input" and self.checkpoint_recomputed_input:
                buffers = _allocate_shared_o(_SHARED_RECOMPUTE_INPUT_O, tensor)
            elif slot == "input" and _R28_KDA_O_WGRAD_ONLY:
                buffers = _allocate_o_wgrad_retained(tensor)
            elif slot == "output_grad":
                buffers = _allocate_shared_o(_SHARED_OUTPUT_GRAD_O, tensor)
            else:
                buffers = allocate_sm120_nvfp4_buffers(tensor)
            self._quant_buffers[slot] = buffers
            self._quant_shapes[slot] = shape_key
            self._delayed_initialized[slot] = False
            _longtrain_restore_fp4_slot_if_pending(self, slot)

        defer_delayed_commit = bool(kwargs.pop("defer_delayed_commit", False))
        stochastic_rounding = bool(kwargs.get("stochastic_rounding", False))
        rng_offset_tensor = None
        if stochastic_rounding:
            rng_offset_tensor = self._sr_offset_tensor(slot, tensor.device)
        result = quantize_sm120_nvfp4(
            tensor,
            buffers=self._quant_buffers[slot],
            delayed=self.policy.delayed_activation_scaling,
            initialize_delayed=not self._delayed_initialized.get(slot, False),
            rng_offset_tensor=rng_offset_tensor,
            **kwargs,
        )
        if rng_offset_tensor is not None:
            rng_offset_tensor.add_(int(tensor.numel()))
        if self.policy.delayed_activation_scaling:
            self._delayed_initialized[slot] = True
            if not defer_delayed_commit:
                self._commit_delayed_activation(slot)
        return result

    def _commit_delayed_activation(self, slot: str) -> None:
        if not self.policy.delayed_activation_scaling:
            return
        if not self._delayed_initialized.get(slot, False):
            raise RuntimeError(f"Delayed KDA o_proj slot was not initialized: {slot}")
        swap_sm120_nvfp4_delayed_amax(self._quant_buffers[slot])

    def _get_weight_grad_accumulator(self) -> torch.Tensor:
        bank = _loop_parameter_bank(self)
        if bank is not self:
            return bank._get_weight_grad_accumulator()
        if self._weight_grad_accumulator is None:
            self._weight_grad_accumulator = torch.empty_like(self.weight)
        return self._weight_grad_accumulator

    def _accumulate_weight_grad(self, d_weight: torch.Tensor) -> None:
        bank = _loop_parameter_bank(self)
        if bank is not self:
            return bank._accumulate_weight_grad(d_weight)
        if self._weight_grad_accumulator is None:
            self._weight_grad_accumulator = torch.empty_like(self.weight)
        if self._weight_grad_accumulator_need_overwrite:
            self._weight_grad_accumulator.copy_(d_weight)
            self._weight_grad_accumulator_need_overwrite = False
        else:
            self._weight_grad_accumulator.add_(d_weight)

    def materialize_accumulated_weight_grad(self) -> None:
        if not self.manual_grad_accumulation:
            return
        if self._weight_grad_accumulator is None:
            raise RuntimeError("KDA o_proj accumulated weight gradient is missing")
        if self._weight_grad_accumulator_need_overwrite:
            raise RuntimeError("KDA o_proj accumulated weight gradient is stale")
        self.weight.grad = self._weight_grad_accumulator

    @torch.no_grad()
    def reset_accumulated_weight_grad(self) -> None:
        self._weight_grad_accumulator_need_overwrite = True

    def cache_diagnostics(self) -> Dict[str, Any]:
        return {
            "builds": int(self.weight_cache_builds),
            "valid": self._cached_version is not None,
            "weight_type": type(self._cached_weight).__name__
            if self._cached_weight is not None
            else None,
            "quant_workspaces": sorted(self._quant_buffers),
            "manual_grad_accumulation": self.manual_grad_accumulation,
            "checkpoint_recomputed_input": self.checkpoint_recomputed_input,
            "parallel_wgrad": self.policy.parallel_wgrad,
        }

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        self = _loop_resolve_fp4_owner(self)
        grad_enabled = torch.is_grad_enabled()
        out = _SM120KDAOFP4Function.apply(inp, self.weight, self)
        if not grad_enabled:
            self._commit_delayed_activation("input")
        return out

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            "bias=False, fp4=nvfp4, sm=120"
        )
