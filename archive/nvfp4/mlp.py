"""RTX 5090 / SM120 low-level NVFP4 trunk MLP operator and R29 FC1 producer kernel.

This module deliberately does not enter Transformer Engine autocast or recipe
contexts.  It owns the exact quantizers needed by the 1280 <-> 5120 trunk MLP
and calls the low-level TE normalization, activation, quantization, and GEMM
interfaces directly.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch
from torch import nn

from .loop_hooks import (
    _loop_parameter_bank,
    _loop_record_fp4_backward,
    _loop_resolve_fp4_owner,
)
from .policy import (
    SM120FP4Policy,
    TE_DType,
    _R22_FP4_WEIGHT_PREFETCH,
    _R22_FP4_WGRAD_GEMM_ACCUM,
    _R26_EPHEMERAL_MLP_FC2_INPUT,
    _R26_EPHEMERAL_MLP_Q_LN,
    _R29_FUSED_FC1_SILU_FP4,
    _SHARED_GRAD_SCRATCH_ENABLED,
    _SHARED_RECOMPUTE_FC2_ENABLED,
    _activation_quantizer,
    _allocate_shared_grad_buffers,
    _allocate_shared_recompute_fc2_buffers,
    _gemm,
    _gradient_quantizer,
    _is_nvfp4,
    _longtrain_restore_fp4_slot_if_pending,
    _mlp_wgrad_lanes,
    _nvfp4_columnwise_only_alias,
    _nvfp4_rowwise_only_alias,
    _r22_fp4_prefetch_stream,
    _weight_quantizer,
    _wgrad_stream,
    tex,
)
from .quant import (
    DType,
    NVFP4TensorStorage,
    SM120NVFP4Buffers,
    allocate_sm120_nvfp4_buffers,
    is_sm120_fp4_env_enabled,
    quantize_sm120_nvfp4,
    swap_sm120_nvfp4_delayed_amax,
)

_TRITON_IMPORT_ERROR: Optional[Exception] = None
if is_sm120_fp4_env_enabled():
    import triton
    import triton.language as tl
else:
    try:
        import triton
        import triton.language as tl
    except ImportError as _exc:
        _TRITON_IMPORT_ERROR = _exc

        class _UnavailableTritonKernel:
            def __init__(self, name: str) -> None:
                self._name = name

            def _fail(self) -> None:
                raise RuntimeError(
                    f"SM120 R29 FC1 Triton kernel {self._name!r} requires triton: "
                    f"{_TRITON_IMPORT_ERROR}"
                )

            def __getitem__(self, _grid: Any) -> Any:
                self._fail()

            def __call__(self, *args: Any, **kwargs: Any) -> Any:
                self._fail()

        class _UnavailableTriton:
            @staticmethod
            def jit(fn: Any) -> Any:
                return _UnavailableTritonKernel(getattr(fn, "__name__", "kernel"))

        class _UnavailableTL:
            constexpr = Any

        triton = _UnavailableTriton()  # type: ignore[assignment]
        tl = _UnavailableTL()  # type: ignore[assignment]


# R29 fixed-shape FC1 producer fusion. The Tensor-Core dot consumes the same
# NVFP4 rowwise data/scales as cuBLASLt, preserves the old BF16 FC1 boundary,
# applies SiLU in-register, and emits only the rowwise NVFP4 payload required by
# FC2 fprop. Backward still rebuilds its own columnwise Wgrad representation.
_R29_FC1_M = 16384
_R29_FC1_K = 1280
_R29_FC1_N = 5120
_R29_FC1_BM = 128
_R29_FC1_BN = 128
_R29_FC1_BK = 256
_R29_FC1_VEC = 16
_R29_FC1_GLOBAL_DENOM = 448.0 * 6.0


@triton.jit
def _r29_load_nvfp4_scale_block(
    scale_ptr,
    nonk_block,
    k_iter,
    SCALE_GROUPS_TOTAL: tl.constexpr,
    SWIZZLED: tl.constexpr,
):
    """Return logical [128,16] E4M3 scales for one [128,256] tile."""
    if SWIZZLED:
        offs = tl.arange(0, 2048)
        base = (nonk_block * SCALE_GROUPS_TOTAL + k_iter * 4) * 512
        raw = tl.load(scale_ptr + base + offs)
        return raw.reshape(4, 32, 4, 4).trans(2, 1, 0, 3).reshape(128, 16)
    row = tl.arange(0, 128)[:, None]
    sk = tl.arange(0, 16)[None, :]
    return tl.load(
        scale_ptr
        + (nonk_block * 128 + row) * (SCALE_GROUPS_TOTAL * 4)
        + k_iter * 16
        + sk
    )


@triton.jit
def _r29_pack_e2m1x2_rn_satfinite(values):
    pairs = values.reshape(values.shape[0], values.shape[1] // 2, 2)
    lo_f, hi_f = tl.split(pairs)
    lo_f32 = lo_f.to(tl.float32)
    hi_f32 = hi_f.to(tl.float32)
    return tl.inline_asm_elementwise(
        """
        {
            .reg .b8 r;
            cvt.rn.satfinite.e2m1x2.f32 r, $1, $2;
            mov.b32 $0, {r, r, r, r};
        }
        """,
        constraints="=r,f,f",
        args=[hi_f32, lo_f32],
        dtype=tl.uint8,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _r29_fc1_producer_kernel(
    x_data, x_scale, x_amax,
    w_data, w_scale, w_amax,
    out_data, out_scale, out_active_amax, bf16_out,
    X_SWIZZLED: tl.constexpr,
    W_SWIZZLED: tl.constexpr,
    EMIT_FP4: tl.constexpr,
    STORE_BF16: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    VEC: tl.constexpr,
    GLOBAL_DENOM: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k_bytes = tl.arange(0, BK // 2)

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for kk in range(K // BK):
        x_tile = tl.load(
            x_data
            + offs_m[:, None] * (K // 2)
            + kk * (BK // 2)
            + offs_k_bytes[None, :]
        )
        w_tile = tl.load(
            w_data
            + offs_n[:, None] * (K // 2)
            + kk * (BK // 2)
            + offs_k_bytes[None, :]
        )
        sx = _r29_load_nvfp4_scale_block(
            x_scale, pid_m, kk, K // VEC // 4, X_SWIZZLED
        )
        sw = _r29_load_nvfp4_scale_block(
            w_scale, pid_n, kk, K // VEC // 4, W_SWIZZLED
        )
        acc = tl.dot_scaled(x_tile, sx, "e2m1", w_tile.T, sw, "e2m1", acc)

    gx = tl.load(x_amax).to(tl.float32) / GLOBAL_DENOM
    gw = tl.load(w_amax).to(tl.float32) / GLOBAL_DENOM
    fc1_bf16 = (acc * gx * gw).to(tl.bfloat16)
    fc1 = fc1_bf16.to(tl.float32)
    if STORE_BF16:
        tl.store(
            bf16_out
            + offs_m[:, None] * N
            + offs_n[None, :],
            fc1_bf16,
        )

    if EMIT_FP4:
        silu = fc1 * (1.0 / (1.0 + tl.exp(-fc1)))
        active_amax = tl.load(out_active_amax).to(tl.float32)
        silu3 = silu.reshape(BM, BN // VEC, VEC)
        vec_max = tl.max(tl.abs(silu3), axis=2, keep_dims=True)
        global_encode = GLOBAL_DENOM / active_amax
        decode = vec_max * (global_encode / 6.0)
        decode = tl.minimum(decode, 448.0).to(tl.float8e4nv)
        decode_f32 = decode.to(tl.float32)
        global_decode = active_amax / GLOBAL_DENOM
        denom = decode_f32 * global_decode
        encode = tl.where(denom == 0.0, 0.0, 1.0 / denom)
        scaled = silu3 * encode
        scaled = tl.maximum(tl.minimum(scaled, 6.0), -6.0)
        packed = _r29_pack_e2m1x2_rn_satfinite(scaled.reshape(BM, BN))

        packed_cols = tl.arange(0, BN // 2)
        tl.store(
            out_data
            + offs_m[:, None] * (N // 2)
            + pid_n * (BN // 2)
            + packed_cols[None, :],
            packed,
        )
        scale_cols = tl.arange(0, BN // VEC)
        tl.store(
            out_scale
            + offs_m[:, None] * (N // VEC)
            + pid_n * (BN // VEC)
            + scale_cols[None, :],
            decode.reshape(BM, BN // VEC),
        )


def _r29_ensure_fc2_input_buffers(
    owner: "SM120TrunkFP4MLP", x: torch.Tensor
) -> SM120NVFP4Buffers:
    slot = "fc2_input"
    shape_key = (_R29_FC1_M, _R29_FC1_N, x.device)
    if owner._quant_buffer_shapes.get(slot) != shape_key:
        shape_only = torch.empty((), device=x.device, dtype=x.dtype).expand(
            _R29_FC1_M, _R29_FC1_N
        )
        owner._quant_buffers[slot] = _allocate_shared_recompute_fc2_buffers(shape_only)
        owner._quant_buffer_shapes[slot] = shape_key
        owner._delayed_initialized[slot] = False
        _longtrain_restore_fp4_slot_if_pending(owner, slot)
    return owner._quant_buffers[slot]


def _r29_fc1_custom_nvfp4_view(
    value: Any, nonk: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Expose TE NVFP4 raw buffers only when the R29 producer can consume them."""
    if not _is_nvfp4(value):
        return None
    row = getattr(value, "_rowwise_data", None)
    scale = getattr(value, "_rowwise_scale_inv", None)
    amax = getattr(value, "_amax_rowwise", None)
    if row is None or scale is None or amax is None:
        return None
    if row.device != device or scale.device != device or amax.device != device:
        return None
    if row.dtype != torch.uint8 or not row.is_contiguous():
        return None
    if int(row.numel()) != int(nonk) * (_R29_FC1_K // 2):
        return None
    if not scale.is_contiguous():
        return None
    if int(scale.numel()) != int(nonk) * (_R29_FC1_K // _R29_FC1_VEC):
        return None
    if scale.dtype == torch.uint8:
        scale = scale.view(torch.float8_e4m3fn)
    elif scale.dtype != torch.float8_e4m3fn:
        return None
    if amax.dtype != torch.float32 or int(amax.numel()) != 1:
        return None
    return row, scale, amax


def _r29_fc1_silu_fp4_forward(
    owner: "SM120TrunkFP4MLP", q_w1: Any, q_ln: Any, x: torch.Tensor
) -> Any | None:
    if not _R29_FUSED_FC1_SILU_FP4 or not owner.training:
        # Evaluation/no-grad keeps the qualified legacy quantizer so delayed-amax
        # next-state is produced before SM120TrunkFP4MLP.forward() commits it.
        return None
    if tuple(x.shape) != (_R29_FC1_M, _R29_FC1_K):
        raise RuntimeError(
            f"R29 fused FC1 requires x={(_R29_FC1_M, _R29_FC1_K)}, got {tuple(x.shape)}"
        )
    buffers = _r29_ensure_fc2_input_buffers(owner, x)
    if not owner._delayed_initialized.get("fc2_input", False):
        return None

    x_raw = _r29_fc1_custom_nvfp4_view(q_ln, _R29_FC1_M, x.device)
    w_raw = _r29_fc1_custom_nvfp4_view(q_w1, _R29_FC1_N, x.device)
    if x_raw is None or w_raw is None:
        # Keep the original qualified FC1 path for a TE storage representation
        # that cannot be consumed directly by this optimization.
        return None
    x_data, x_scale, x_amax = x_raw
    w_data, w_scale, w_amax = w_raw

    if buffers.row_scale.shape != (
        _R29_FC1_M,
        _R29_FC1_N // _R29_FC1_VEC,
    ):
        raise RuntimeError(
            f"R29 FC2 row-scale shape drift: {tuple(buffers.row_scale.shape)}"
        )
    if buffers.row_data.shape != (_R29_FC1_M, _R29_FC1_N // 2):
        raise RuntimeError(
            f"R29 FC2 row-data shape drift: {tuple(buffers.row_data.shape)}"
        )

    x_swizzled = bool(getattr(q_ln, "_with_gemm_swizzled_scales", False))
    w_swizzled = bool(getattr(q_w1, "_with_gemm_swizzled_scales", False))
    grid = (_R29_FC1_M // _R29_FC1_BM, _R29_FC1_N // _R29_FC1_BN)
    _r29_fc1_producer_kernel[grid](
        x_data,
        x_scale,
        x_amax,
        w_data,
        w_scale,
        w_amax,
        buffers.row_data,
        buffers.row_scale.view(torch.float8_e4m3fn),
        buffers.row_amax,
        x,  # ignored when STORE_BF16=False; valid CUDA pointer keeps ABI simple.
        X_SWIZZLED=x_swizzled,
        W_SWIZZLED=w_swizzled,
        EMIT_FP4=True,
        STORE_BF16=False,
        BM=_R29_FC1_BM,
        BN=_R29_FC1_BN,
        BK=_R29_FC1_BK,
        K=_R29_FC1_K,
        N=_R29_FC1_N,
        VEC=_R29_FC1_VEC,
        GLOBAL_DENOM=_R29_FC1_GLOBAL_DENOM,
        num_warps=8,
        num_stages=3,
    )
    owner._r20_quantize_counts["fc2_input"] = (
        owner._r20_quantize_counts.get("fc2_input", 0) + 1
    )
    return _nvfp4_rowwise_only_alias(buffers.storage)


def _r29_fc1_bf16_recompute(q_w1: Any, q_ln: Any, x: torch.Tensor) -> torch.Tensor:
    """Run the same R29 FC1 dot as forward, but materialize BF16 for backward."""
    if not _R29_FUSED_FC1_SILU_FP4:
        return _gemm(q_w1, q_ln, out_dtype=torch.bfloat16)
    if tuple(x.shape) != (_R29_FC1_M, _R29_FC1_K) or x.dtype != torch.bfloat16 or not x.is_cuda:
        raise RuntimeError(
            f"R29 FC1 BF16 recompute requires CUDA BF16 {(_R29_FC1_M, _R29_FC1_K)}, "
            f"got shape={tuple(x.shape)} dtype={x.dtype} device={x.device}"
        )
    x_raw = _r29_fc1_custom_nvfp4_view(q_ln, _R29_FC1_M, x.device)
    w_raw = _r29_fc1_custom_nvfp4_view(q_w1, _R29_FC1_N, x.device)
    if x_raw is None or w_raw is None:
        return _gemm(q_w1, q_ln, out_dtype=torch.bfloat16)
    x_data, x_scale, x_amax = x_raw
    w_data, w_scale, w_amax = w_raw
    out = torch.empty((_R29_FC1_M, _R29_FC1_N), device=x.device, dtype=torch.bfloat16)
    x_swizzled = bool(getattr(q_ln, "_with_gemm_swizzled_scales", False))
    w_swizzled = bool(getattr(q_w1, "_with_gemm_swizzled_scales", False))
    grid = (_R29_FC1_M // _R29_FC1_BM, _R29_FC1_N // _R29_FC1_BN)
    _r29_fc1_producer_kernel[grid](
        x_data,
        x_scale,
        x_amax,
        w_data,
        w_scale,
        w_amax,
        x_data,  # ignored when EMIT_FP4=False
        x_scale,  # ignored when EMIT_FP4=False
        x_amax,  # ignored output amax
        out,
        X_SWIZZLED=x_swizzled,
        W_SWIZZLED=w_swizzled,
        EMIT_FP4=False,
        STORE_BF16=True,
        BM=_R29_FC1_BM,
        BN=_R29_FC1_BN,
        BK=_R29_FC1_BK,
        K=_R29_FC1_K,
        N=_R29_FC1_N,
        VEC=_R29_FC1_VEC,
        GLOBAL_DENOM=_R29_FC1_GLOBAL_DENOM,
        num_warps=8,
        num_stages=3,
    )
    return out


class _SM120TrunkMLPFunction(torch.autograd.Function):
    """Autograd glue for six real NVFP4 GEMMs (Fprop/Dgrad/Wgrad)."""

    @staticmethod
    def forward(
        ctx: Any,
        inp: torch.Tensor,
        norm_weight: torch.Tensor,
        fc1_weight: torch.Tensor,
        fc2_weight: torch.Tensor,
        owner: "SM120TrunkFP4MLP",
    ) -> torch.Tensor:
        if inp.device.type != "cuda" or inp.dtype != torch.bfloat16:
            raise RuntimeError("SM120 FP4 MLP requires a CUDA BF16 activation tensor")
        if inp.shape[-1] != owner.hidden_size:
            raise RuntimeError(
                f"Expected hidden size {owner.hidden_size}, got {inp.shape[-1]}"
            )

        input_shape = tuple(inp.shape)
        x = inp.reshape(-1, owner.hidden_size).contiguous()
        if x.shape[0] % 32:
            raise RuntimeError("Flattened token rows must be divisible by 32 for NVFP4")

        gamma_bf16 = norm_weight.to(dtype=torch.bfloat16)
        q_w1, q_w2 = owner._get_quantized_weights(fc1_weight, fc2_weight)

        # TE's RMSNorm CUDA entry point writes the normalized output directly
        # into NVFP4 rowwise+columnwise storage. No BF16 norm output is emitted.
        q_ln, _, rsigma = tex.rmsnorm_fwd(
            x,
            gamma_bf16,
            owner.eps,
            None,
            owner._q_norm_input,
            TE_DType[torch.bfloat16],
            0,
            False,
        )
        if owner.policy.require_fused_norm_quant and not _is_nvfp4(q_ln):
            raise RuntimeError("RMSNorm did not emit an NVFP4 tensor")

        # R29: after delayed scaling has been initialized once, FC1 no longer
        # materializes the 160MiB BF16 [16384,5120] output in forward.
        q_fc2_in = _r29_fc1_silu_fp4_forward(owner, q_w1, q_ln, x)
        fc1_out = None
        if q_fc2_in is None:
            fc1_out = _gemm(q_w1, q_ln, out_dtype=torch.bfloat16)
            q_fc2_in = owner._quantize_activation(
                "fc2_input",
                fc1_out,
                quantizer=owner._q_fc2_input,
                mode="silu",
                stochastic_rounding=False,
                defer_delayed_commit=True,
            )
        if owner.policy.require_fused_silu_quant and not _is_nvfp4(q_fc2_in):
            raise RuntimeError("SiLU did not emit an NVFP4 tensor")

        out = _gemm(q_w2, q_fc2_in, out_dtype=torch.bfloat16)

        ctx.owner = owner
        ctx.input_shape = input_shape
        # R26: q_ln is a compute representation, not training state.  Rebuild it
        # from x/gamma in backward so 32 packed copies do not survive the forward.
        ctx.q_ln = None if _R26_EPHEMERAL_MLP_Q_LN else q_ln
        ctx.recompute_fc1_for_backward = owner.recompute_fc1_for_backward
        # An R20-checkpointed MLA MLP intentionally does not retain a direct
        # reference to the shared packed fc2-input buffer. During backward,
        # unpacking ctx.saved_tensors triggers the MLP residual replay first;
        # replay refreshes the shared buffer immediately before Wgrad consumes
        # it. R26 uses one packed payload group across both MLA and KDA layers;
        # per-layer descriptors/amax history remain private.
        ctx.q_fc2_in = (
            None
            if (_R26_EPHEMERAL_MLP_FC2_INPUT or owner.checkpoint_recomputed_fc2_input)
            else q_fc2_in
        )
        ctx.q_w1 = q_w1
        ctx.q_w2 = q_w2
        if owner.recompute_fc1_for_backward:
            ctx.save_for_backward(x, norm_weight, gamma_bf16, rsigma)
        else:
            ctx.save_for_backward(x, norm_weight, gamma_bf16, fc1_out, rsigma)
        return out.reshape(*input_shape[:-1], owner.hidden_size)

    @staticmethod
    def backward(
        ctx: Any,
        grad_output: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, None]:
        owner: SM120TrunkFP4MLP = ctx.owner
        _loop_record_fp4_backward(owner)
        backward_observer = getattr(owner, "_r20_mlp_backward_observer", None)
        if not callable(backward_observer):
            raise RuntimeError("R20 MLP backward observer was not installed")
        backward_observer()
        # For checkpointed MLA MLPs, this unpack is the ordering point that
        # forces the MLP replay.  The replay rewrites the
        # shared fc2-input packed storage before any Wgrad below can read it.
        if ctx.recompute_fc1_for_backward:
            x, norm_weight, gamma_bf16, rsigma = ctx.saved_tensors
            fc1_out = None
        else:
            x, norm_weight, gamma_bf16, fc1_out, rsigma = ctx.saved_tensors
        # Rebuild q_ln on demand.  The TE RMSNorm+NVFP4 entry point is
        # deterministic for this activation path and avoids keeping one packed
        # [16384,1280] tensor per trunk layer alive across the forward.
        q_ln = ctx.q_ln
        if q_ln is None:
            q_ln, _, _ = tex.rmsnorm_fwd(
                x,
                gamma_bf16,
                owner.eps,
                None,
                owner._q_norm_input,
                TE_DType[torch.bfloat16],
                0,
                False,
            )
            if owner.policy.require_fused_norm_quant and not _is_nvfp4(q_ln):
                raise RuntimeError("R26 RMSNorm recompute did not emit NVFP4")

        if owner.checkpoint_recomputed_fc2_input:
            # MLA residual checkpoint replay has just regenerated this shared
            # scratch before the original custom backward resumes.
            buffers = owner._quant_buffers.get("fc2_input")
            if buffers is None:
                raise RuntimeError("Checkpoint recompute did not materialize fc2_input storage")
            q_fc2_in = buffers.storage
        elif _R26_EPHEMERAL_MLP_FC2_INPUT:
            q_fc2_in = None
        else:
            q_fc2_in = ctx.q_fc2_in
            if q_fc2_in is None:
                raise RuntimeError("Non-checkpointed FP4 MLP lost its private fc2_input")
        if q_fc2_in is None:
            # KDA path: regenerate the deterministic FC2 input before its Wgrad.
            # FC1 was already a backward recompute in R25, so the new cost is the
            # q_ln rebuild plus one SiLU->NVFP4 conversion, not another retained
            # 160MiB activation.
            if fc1_out is None:
                fc1_out = _r29_fc1_bf16_recompute(ctx.q_w1, q_ln, x)
            q_fc2_in = owner._quantize_activation(
                "fc2_input",
                fc1_out,
                quantizer=owner._q_fc2_input,
                mode="silu",
                stochastic_rounding=False,
                defer_delayed_commit=True,
            )
            if owner.policy.require_fused_silu_quant and not _is_nvfp4(q_fc2_in):
                raise RuntimeError("R26 SiLU recompute did not emit NVFP4")

        dy2 = grad_output.reshape(-1, owner.hidden_size).contiguous().to(torch.bfloat16)

        # Gradients use the default NVFP4 training policy: RHT plus stochastic
        # rounding. The wheel must provide a real SM120-capable conversion path.
        q_dy2 = owner._quantize_activation(
            "fc2_grad",
            dy2,
            quantizer=owner._q_fc2_grad,
            mode="identity",
            stochastic_rounding=owner.policy.gradient_stochastic_rounding,
            seed=owner._sr_seed + 17,
            defer_delayed_commit=True,
        )

        # FC2 Dgrad and Wgrad are independent once q_dy2 is ready.  In the
        # eager-only candidate, enqueue Wgrad on a private stream/workspace so
        # its tensor-core work can overlap the Dgrad -> dSiLU/quant path.
        main_stream = torch.cuda.current_stream(dy2.device)
        # Parallel wgrad forks side streams; CUDA graph capture requires every
        # forked stream to rejoin before capture_end and TE's backward capture
        # cannot guarantee it.  Serialize wgrad onto the capturing stream there.
        _pw = bool(owner.policy.parallel_wgrad) and not torch.cuda.is_current_stream_capturing()
        wgrad_stream_fc2 = None
        wgrad_stream_fc1 = None
        wgrad_lane_fc2, wgrad_lane_fc1 = _mlp_wgrad_lanes()
        direct_wgrad_accum = bool(
            owner.manual_grad_accumulation and _R22_FP4_WGRAD_GEMM_ACCUM
        )
        wgrad_overwrite = bool(_loop_parameter_bank(owner)._grad_accumulators_need_overwrite)
        wgrad_out2 = (
            owner._get_parameter_grad_accumulator("fc2_weight", owner.fc2_weight)
            if direct_wgrad_accum else None
        )
        wgrad_out1 = (
            owner._get_parameter_grad_accumulator("fc1_weight", owner.fc1_weight)
            if direct_wgrad_accum else None
        )
        wgrad_dtype = owner.fc1_weight.dtype if direct_wgrad_accum else torch.float32
        side_accum_w = bool(_pw and owner.manual_grad_accumulation and not direct_wgrad_accum)
        if _pw:
            wgrad_stream_fc2 = _wgrad_stream(
                int(dy2.device.index or 0), wgrad_lane_fc2
            )
            wgrad_stream_fc2.wait_stream(main_stream)
            with torch.cuda.stream(wgrad_stream_fc2):
                d_w2 = _gemm(
                    q_fc2_in,
                    q_dy2,
                    layout="NT",
                    out_dtype=wgrad_dtype,
                    grad=True,
                    auxiliary_workspace=True,
                    auxiliary_workspace_lane=wgrad_lane_fc2,
                    out=wgrad_out2,
                    accumulate=direct_wgrad_accum and not wgrad_overwrite,
                )
                if side_accum_w:
                    acc_w2 = owner._get_parameter_grad_accumulator("fc2_weight", owner.fc2_weight)
                    if wgrad_overwrite:
                        acc_w2.copy_(d_w2)
                    else:
                        acc_w2.add_(d_w2)

        d_fc1_out = _gemm(
            ctx.q_w2,
            q_dy2,
            layout="NN",
            out_dtype=torch.bfloat16,
            grad=True,
        )
        if not _pw:
            d_w2 = _gemm(
                q_fc2_in,
                q_dy2,
                layout="NT",
                out_dtype=wgrad_dtype,
                grad=True,
                out=wgrad_out2,
                accumulate=direct_wgrad_accum and not wgrad_overwrite,
            )

        if fc1_out is None:
            # KDA MLPs already recompute FC1 instead of retaining 160MiB BF16
            # outputs.  R26 also rebuilds q_ln, so neither packed input survives
            # the forward.
            fc1_out = _r29_fc1_bf16_recompute(ctx.q_w1, q_ln, x)

        # Fuse dSiLU and quantization of the FC1 gradient consumed by both the
        # FC1 Dgrad and Wgrad GEMMs.
        q_d_fc1 = owner._quantize_activation(
            "fc1_grad",
            d_fc1_out,
            quantizer=owner._q_fc1_grad,
            mode="dsilu",
            auxiliary=fc1_out,
            stochastic_rounding=owner.policy.gradient_stochastic_rounding,
            seed=owner._sr_seed + 31,
            defer_delayed_commit=True,
        )
        if owner.policy.require_fused_dsilu_quant and not _is_nvfp4(q_d_fc1):
            raise RuntimeError("dSiLU did not emit an NVFP4 tensor")

        if _pw:
            wgrad_stream_fc1 = _wgrad_stream(
                int(dy2.device.index or 0), wgrad_lane_fc1
            )
            # The FC1 Wgrad only depends on q_ln/q_d_fc1.  A second lane lets
            # it overlap the tail of FC2 Wgrad while the main stream proceeds
            # through Dgrad and RMSNorm backward.
            wgrad_stream_fc1.wait_stream(main_stream)
            with torch.cuda.stream(wgrad_stream_fc1):
                d_w1 = _gemm(
                    q_ln,
                    q_d_fc1,
                    layout="NT",
                    out_dtype=wgrad_dtype,
                    grad=True,
                    auxiliary_workspace=True,
                    auxiliary_workspace_lane=wgrad_lane_fc1,
                    out=wgrad_out1,
                    accumulate=direct_wgrad_accum and not wgrad_overwrite,
                )
                if side_accum_w:
                    acc_w1 = owner._get_parameter_grad_accumulator("fc1_weight", owner.fc1_weight)
                    if wgrad_overwrite:
                        acc_w1.copy_(d_w1)
                    else:
                        acc_w1.add_(d_w1)

        d_ln = _gemm(
            ctx.q_w1,
            q_d_fc1,
            layout="NN",
            out_dtype=torch.bfloat16,
            grad=True,
        )
        if not _pw:
            d_w1 = _gemm(
                q_ln,
                q_d_fc1,
                layout="NT",
                out_dtype=wgrad_dtype,
                grad=True,
                out=wgrad_out1,
                accumulate=direct_wgrad_accum and not wgrad_overwrite,
            )

        d_x, d_gamma = tex.rmsnorm_bwd(
            d_ln,
            x,
            rsigma,
            gamma_bf16,
            0,
            False,
        )

        if _pw:
            assert wgrad_stream_fc2 is not None and wgrad_stream_fc1 is not None
            # Join both matrix lanes only at the autograd boundary.  In one-lane
            # mode these are the same stream and this reduces to the R20 order.
            main_stream.wait_stream(wgrad_stream_fc2)
            if wgrad_stream_fc1 is not wgrad_stream_fc2:
                main_stream.wait_stream(wgrad_stream_fc1)
            d_w1.record_stream(main_stream)
            d_w2.record_stream(main_stream)

        # Commit only after both streams have consumed the scale metadata.
        # R9+ advances the exact delayed-amax values by eager pointer exchange.
        owner._commit_delayed_activation("fc2_input")
        owner._commit_delayed_activation("fc2_grad")
        owner._commit_delayed_activation("fc1_grad")

        d_gamma = d_gamma.to(dtype=norm_weight.dtype)
        if owner.manual_grad_accumulation:
            if direct_wgrad_accum or side_accum_w:
                # Wgrad GEMMs (and side-stream accumulation) already updated the
                # persistent BF16 buffers. Only RMSNorm grad accumulates here.
                owner._accumulate_parameter_grads(
                    d_gamma, None, None, overwrite=wgrad_overwrite
                )
            else:
                owner._accumulate_parameter_grads(d_gamma, d_w1, d_w2)
            return d_x.reshape(ctx.input_shape), None, None, None, None
        # Native autograd accumulation requires gradient dtype to match the BF16
        # formal parameters.  The GEMM itself still accumulates Wgrad in FP32;
        # cast only at the autograd boundary, matching the manual path.
        return (
            d_x.reshape(ctx.input_shape),
            d_gamma,
            d_w1.to(dtype=owner.fc1_weight.dtype),
            d_w2.to(dtype=owner.fc2_weight.dtype),
            None,
        )


class SM120TrunkFP4MLP(nn.Module):
    """Exact 1280 -> 5120 -> 1280 bias-free RMSNorm-SiLU MLP."""

    _instance_counter = 0

    def __init__(
        self,
        hidden_size: int = 1280,
        intermediate_size: int = 5120,
        *,
        eps: float = 1e-5,
        device: str | torch.device = "cuda",
        params_dtype: torch.dtype = torch.float32,
        policy: Optional[SM120FP4Policy] = None,
        manual_grad_accumulation: bool = False,
        checkpoint_recomputed_fc2_input: bool = False,
        recompute_fc1_for_backward: bool = False,
    ) -> None:
        super().__init__()
        if int(hidden_size) != 1280 or int(intermediate_size) != 5120:
            raise RuntimeError(
                "This research operator is intentionally restricted to 1280 <-> 5120"
            )
        if torch.cuda.get_device_capability() != (12, 0):
            raise RuntimeError("SM120TrunkFP4MLP is restricted to RTX 5090 / SM120")

        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.eps = float(eps)
        self.policy = policy or SM120FP4Policy()
        self.manual_grad_accumulation = bool(manual_grad_accumulation)
        self.checkpoint_recomputed_fc2_input = bool(checkpoint_recomputed_fc2_input)
        self.recompute_fc1_for_backward = bool(recompute_fc1_for_backward)
        if self.checkpoint_recomputed_fc2_input and self.recompute_fc1_for_backward:
            raise RuntimeError(
                "Full-block checkpointing already recomputes FC1; nested FC1 recompute is invalid"
            )
        instance_index = SM120TrunkFP4MLP._instance_counter
        SM120TrunkFP4MLP._instance_counter += 1
        self._sr_seed = int(20260809 + instance_index * 1_000_003)

        # Keep the formal TE LayerNormMLP state-dict key exactly unchanged.
        self.layer_norm_weight = nn.Parameter(
            torch.ones(self.hidden_size, device=device, dtype=params_dtype)
        )
        self.fc1_weight = nn.Parameter(
            torch.empty(
                self.intermediate_size,
                self.hidden_size,
                device=device,
                dtype=params_dtype,
            )
        )
        self.fc2_weight = nn.Parameter(
            torch.empty(
                self.hidden_size,
                self.intermediate_size,
                device=device,
                dtype=params_dtype,
            )
        )
        nn.init.normal_(self.fc1_weight, mean=0.0, std=0.02)
        nn.init.normal_(self.fc2_weight, mean=0.0, std=0.02)

        self._q_w1 = _weight_quantizer(self.policy)
        self._q_w2 = _weight_quantizer(self.policy)
        self._q_norm_input = _activation_quantizer(self.policy)
        self._q_fc2_input = _activation_quantizer(self.policy)
        self._q_fc2_grad = _gradient_quantizer(self.policy)
        self._q_fc1_grad = _gradient_quantizer(self.policy)

        self._cached_w1: Any = None
        self._cached_w2: Any = None
        self._cached_versions: Optional[Tuple[int, int, int, int]] = None
        self._quant_buffers: Dict[str, SM120NVFP4Buffers] = {}
        self._quant_buffer_shapes: Dict[str, Tuple[int, int, torch.device]] = {}
        self._delayed_initialized: Dict[str, bool] = {}
        self._sr_offset_tensors: Dict[str, torch.Tensor] = {}
        self._parameter_grad_accumulators: Dict[str, torch.Tensor] = {}
        # R22: avoid zeroing ~all FP4 parameter-gradient buffers at every step.
        # The first microbatch after reset overwrites each accumulator; later
        # microbatches add normally.  This is exactly equivalent to 0 + grad.
        self._grad_accumulators_need_overwrite = True
        self._r20_quantize_counts: Dict[str, int] = {}
        self._r20_commit_counts: Dict[str, int] = {}
        self._r20_last_audited_quantize_counts: Dict[str, int] = {}
        self._r20_last_audited_commit_counts: Dict[str, int] = {}
        self._r20_last_audited_sr_offsets: Dict[str, int] = {}
        self.weight_cache_builds = 0
        self._r22_cache_ready_event: Optional[torch.cuda.Event] = None

    @torch.no_grad()
    def copy_from_te(self, module: nn.Module) -> None:
        self.layer_norm_weight.copy_(module.layer_norm_weight)
        self.fc1_weight.copy_(module.fc1_weight)
        self.fc2_weight.copy_(module.fc2_weight)
        self.invalidate_weight_cache()

    @property
    def norm_weight(self) -> nn.Parameter:
        """Compatibility alias without registering a duplicate parameter."""

        return self.layer_norm_weight

    @torch.no_grad()
    def _get_quantized_weights(
        self,
        fc1_weight: torch.Tensor,
        fc2_weight: torch.Tensor,
    ) -> Tuple[Any, Any]:
        bank = _loop_parameter_bank(self)
        if bank is not self:
            return bank._get_quantized_weights(fc1_weight, fc2_weight)
        versions = (
            int(fc1_weight.data_ptr()),
            int(fc1_weight._version),
            int(fc2_weight.data_ptr()),
            int(fc2_weight._version),
        )
        if self._cached_versions != versions:
            if self._cached_w1 is None or self._cached_w2 is None:
                self._cached_w1 = self._q_w1(fc1_weight)
                self._cached_w2 = self._q_w2(fc2_weight)
            else:
                # TE's NVFP4Tensor.quantize_ keeps packed data in place but
                # replaces its GEMM-swizzled scale tensors. CUDA Graph would
                # therefore retain stale scale addresses after optimizer.step.
                # Quantize once into staging storage, then copy every GEMM
                # descriptor buffer into the graph-owned fixed addresses.
                staged_w1 = self._q_w1(fc1_weight)
                staged_w2 = self._q_w2(fc2_weight)
                self._cached_w1.copy_from_storage(staged_w1)
                self._cached_w2.copy_from_storage(staged_w2)
            if not _is_nvfp4(self._cached_w1) or not _is_nvfp4(self._cached_w2):
                raise RuntimeError("Weight quantization did not produce NVFP4 storage")
            self._cached_versions = versions
            self.weight_cache_builds += 1
        ready = self._r22_cache_ready_event
        if ready is not None:
            torch.cuda.current_stream(fc1_weight.device).wait_event(ready)
            self._r22_cache_ready_event = None
        return self._cached_w1, self._cached_w2

    @torch.no_grad()
    def prefetch_weight_cache(self, stream: torch.cuda.Stream) -> None:
        if not _R22_FP4_WEIGHT_PREFETCH:
            return
        with torch.cuda.stream(stream):
            self._get_quantized_weights(self.fc1_weight, self.fc2_weight)
            event = torch.cuda.Event()
            event.record(stream)
        self._r22_cache_ready_event = event

    def invalidate_weight_cache(self) -> None:
        """Call immediately after optimizer.step()."""

        # Retain allocated NVFP4 storage so a captured graph never observes a
        # different pointer.  Clearing the version forces one in-place refresh.
        self._cached_versions = None
        self._r22_cache_ready_event = None

    def _sr_offset_tensor(self, slot: str, device: torch.device) -> torch.Tensor:
        """Return a graph-stable device RNG counter for one quantization slot."""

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
        """Quantize into a call-site workspace reused on the current stream."""

        shape_key = (int(tensor.shape[0]), int(tensor.shape[1]), tensor.device)
        if self._quant_buffer_shapes.get(slot) != shape_key:
            if slot in ("fc1_grad", "fc2_grad"):
                self._quant_buffers[slot] = _allocate_shared_grad_buffers(tensor)
            elif slot == "fc2_input" and (
                _R26_EPHEMERAL_MLP_FC2_INPUT or self.checkpoint_recomputed_fc2_input
            ):
                # R26 makes FC2 input a single global packed scratch.  Every
                # layer still owns private delayed-amax metadata; KDA backward
                # regenerates the packed payload from its already-required FC1
                # recompute, while MLA checkpoint replay refreshes it normally.
                self._quant_buffers[slot] = _allocate_shared_recompute_fc2_buffers(tensor)
            else:
                self._quant_buffers[slot] = allocate_sm120_nvfp4_buffers(tensor)
            self._quant_buffer_shapes[slot] = shape_key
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
        self._r20_quantize_counts[slot] = self._r20_quantize_counts.get(slot, 0) + 1
        if rng_offset_tensor is not None:
            # Enqueued after quantization on the same stream.  CUDA Graph records
            # this increment, so stochastic-rounding samples do not freeze.
            rng_offset_tensor.add_(int(tensor.numel()))
        if self.policy.delayed_activation_scaling:
            self._delayed_initialized[slot] = True
            if not defer_delayed_commit:
                self._commit_delayed_activation(slot)
        return result

    def _commit_delayed_activation(self, slot: str) -> None:
        """Advance a deferred delayed-amax slot once its tensor is consumed."""

        if not self.policy.delayed_activation_scaling:
            return
        if not self._delayed_initialized.get(slot, False):
            raise RuntimeError(f"Delayed activation slot was not initialized: {slot}")
        buffers = self._quant_buffers[slot]
        swap_sm120_nvfp4_delayed_amax(buffers)
        self._r20_commit_counts[slot] = self._r20_commit_counts.get(slot, 0) + 1

    def _get_parameter_grad_accumulator(
        self, name: str, parameter: torch.Tensor
    ) -> torch.Tensor:
        bank = _loop_parameter_bank(self)
        if bank is not self:
            return bank._get_parameter_grad_accumulator(name, parameter)
        accumulator = self._parameter_grad_accumulators.get(name)
        if accumulator is None:
            accumulator = torch.empty_like(parameter)
            self._parameter_grad_accumulators[name] = accumulator
        return accumulator

    def _accumulate_parameter_grads(
        self,
        d_gamma: torch.Tensor,
        d_w1: torch.Tensor | None,
        d_w2: torch.Tensor | None,
        *,
        overwrite: bool | None = None,
    ) -> None:
        """Accumulate graph-replayed parameter grads in persistent BF16 storage."""
        bank = _loop_parameter_bank(self)
        if bank is not self:
            return bank._accumulate_parameter_grads(d_gamma, d_w1, d_w2, overwrite=overwrite)

        values = [
            ("layer_norm_weight", self.layer_norm_weight, d_gamma),
            ("fc1_weight", self.fc1_weight, d_w1),
            ("fc2_weight", self.fc2_weight, d_w2),
        ]
        overwrite_now = (
            bool(self._grad_accumulators_need_overwrite)
            if overwrite is None else bool(overwrite)
        )
        for name, parameter, grad in values:
            if grad is None:
                continue
            accumulator = self._get_parameter_grad_accumulator(name, parameter)
            if overwrite_now:
                accumulator.copy_(grad)
            else:
                accumulator.add_(grad)
        self._grad_accumulators_need_overwrite = False

    def materialize_accumulated_parameter_grads(self) -> None:
        """Bind persistent accumulators to Parameter.grad before clipping/update."""

        if not self.manual_grad_accumulation:
            return
        parameters = {
            "layer_norm_weight": self.layer_norm_weight,
            "fc1_weight": self.fc1_weight,
            "fc2_weight": self.fc2_weight,
        }
        missing = [
            name for name in parameters if name not in self._parameter_grad_accumulators
        ]
        if missing:
            raise RuntimeError(f"Missing SM120 FP4 accumulated gradients: {missing}")
        if self._grad_accumulators_need_overwrite:
            raise RuntimeError("SM120 FP4 gradient accumulators contain no current-step gradients")
        for name, parameter in parameters.items():
            parameter.grad = self._parameter_grad_accumulators[name]

    @torch.no_grad()
    def reset_accumulated_parameter_grads(self) -> None:
        """Logically clear accumulators without launching full-buffer zero kernels."""

        self._grad_accumulators_need_overwrite = True

    @torch.no_grad()
    def snapshot_capture_state(self) -> Dict[str, Any]:
        """Snapshot mutable non-parameter state before CUDA Graph warmup/capture.

        TE's graph builder executes real forward/backward warmups.  Without an
        explicit rollback those warmups would advance delayed amax, stochastic
        rounding counters and the manual parameter-grad accumulators before the
        first real replay.  Weight-cache storage is intentionally *not* rolled
        back: capture is allowed to populate its fixed-address FP4 descriptors.
        """

        quant_state: Dict[str, Dict[str, torch.Tensor]] = {}
        for slot, buffers in self._quant_buffers.items():
            quant_state[slot] = {
                "row_amax": buffers.row_amax.clone(),
                "column_amax": buffers.column_amax.clone(),
                "row_amax_next": buffers.row_amax_next.clone(),
                "column_amax_next": buffers.column_amax_next.clone(),
            }
        return {
            "delayed_initialized": dict(self._delayed_initialized),
            "quant_state": quant_state,
            "sr_offsets": {name: value.clone() for name, value in self._sr_offset_tensors.items()},
            "grad_accumulators": {
                name: value.clone() for name, value in self._parameter_grad_accumulators.items()
            },
            "grad_accumulators_need_overwrite": bool(self._grad_accumulators_need_overwrite),
        }

    @torch.no_grad()
    def restore_capture_state(self, state: Dict[str, Any]) -> None:
        """Restore the state saved by :meth:`snapshot_capture_state`."""

        saved_quant = state.get("quant_state", {})
        for slot, buffers in self._quant_buffers.items():
            saved = saved_quant.get(slot)
            if saved is None:
                # A buffer first created during capture has no pre-capture
                # history.  Reset it to an uninitialized delayed-scale state.
                buffers.row_amax.zero_()
                buffers.column_amax.zero_()
                buffers.row_amax_next.zero_()
                buffers.column_amax_next.zero_()
                self._delayed_initialized[slot] = False
                continue
            buffers.row_amax.copy_(saved["row_amax"])
            buffers.column_amax.copy_(saved["column_amax"])
            buffers.row_amax_next.copy_(saved["row_amax_next"])
            buffers.column_amax_next.copy_(saved["column_amax_next"])

        self._delayed_initialized = dict(state.get("delayed_initialized", {}))

        saved_offsets = state.get("sr_offsets", {})
        for slot, value in self._sr_offset_tensors.items():
            saved = saved_offsets.get(slot)
            if saved is None:
                value.zero_()
            else:
                value.copy_(saved)

        saved_grads = state.get("grad_accumulators", {})
        for name, value in self._parameter_grad_accumulators.items():
            saved = saved_grads.get(name)
            if saved is not None:
                value.copy_(saved)
        self._grad_accumulators_need_overwrite = bool(
            state.get("grad_accumulators_need_overwrite", not bool(saved_grads))
        )

    def shared_grad_scratch_diagnostics(self) -> Dict[str, Any]:
        details: Dict[str, Any] = {
            "enabled": bool(_SHARED_GRAD_SCRATCH_ENABLED),
            "slots": {},
        }
        for slot in ("fc1_grad", "fc2_grad"):
            buffers = self._quant_buffers.get(slot)
            if buffers is None:
                continue
            details["slots"][slot] = {
                "row_data_ptr": int(buffers.row_data.data_ptr()),
                "row_scale_ptr": int(buffers.row_scale.data_ptr()),
                "column_data_ptr": int(buffers.column_data.data_ptr()),
                "column_scale_ptr": int(buffers.column_scale.data_ptr()),
                "row_amax_ptr": int(buffers.row_amax.data_ptr()),
                "column_amax_ptr": int(buffers.column_amax.data_ptr()),
            }
        return details

    def cache_diagnostics(self) -> Dict[str, Any]:
        return {
            "builds": int(self.weight_cache_builds),
            "valid": self._cached_versions is not None,
            "w1_type": type(self._cached_w1).__name__ if self._cached_w1 is not None else None,
            "w2_type": type(self._cached_w2).__name__ if self._cached_w2 is not None else None,
            "quant_workspaces": sorted(self._quant_buffers),
            "device_sr_counters": sorted(self._sr_offset_tensors),
            "manual_grad_accumulation": self.manual_grad_accumulation,
            "checkpoint_recomputed_fc2_input": self.checkpoint_recomputed_fc2_input,
            "shared_recompute_fc2_enabled": bool(_SHARED_RECOMPUTE_FC2_ENABLED),
            "grad_accumulators": sorted(self._parameter_grad_accumulators),
            "shared_grad_scratch": self.shared_grad_scratch_diagnostics(),
            "policy": self.policy.__dict__.copy(),
        }

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        self = _loop_resolve_fp4_owner(self)
        grad_enabled = torch.is_grad_enabled()
        out = _SM120TrunkMLPFunction.apply(
            inp,
            self.norm_weight,
            self.fc1_weight,
            self.fc2_weight,
            self,
        )
        # Evaluation/no-grad has no backward at which to commit the scale.
        if not grad_enabled:
            self._commit_delayed_activation("fc2_input")
        return out

