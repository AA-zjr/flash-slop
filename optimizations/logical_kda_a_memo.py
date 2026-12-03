"""Logical-context KDA A-memo.

Logical chunks run KDA with a carried recurrent state, so they bypass the
fixed-contract R20 memo. This memo keeps the lossless packed ``Aqk``/``Akk``
triangles from the original forward; checkpoint replay rebuilds only
``g_cumsum``/``W``/``U``/``h``/``o`` from them (skipping the intra token-parallel
and fused inter+solve kernels) and hands that payload to the original backward,
so the backward itself still performs no internal reconstruction.
"""

from __future__ import annotations

import contextlib
import contextvars
import functools
import os
import types
from typing import Any, Callable, Iterator, Literal

import torch
import torch.utils.checkpoint as checkpoint
from torch.utils.checkpoint import checkpoint as torch_checkpoint
from torch.utils.checkpoint import set_checkpoint_early_stop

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

from ..bf16_gemm.optimized import te_backend as _te_backend
from ..bf16_gemm.optimized.te_backend import USE_TE
from ..kda.triton.fused_conv_l2norm_d128 import _KDA_LOGICAL_A_MEMO
from ..loop import DEPTH_CONTEXT as _LOOP_DEPTH_CONTEXT
from ..loop import combined_checkpoint_scope as _loop_combined_checkpoint_scope
from ..model.checkpointing import (
    CHECKPOINT_DETERMINISM_CHECK,
    CHECKPOINT_PRESERVE_RNG_STATE,
    CHECKPOINT_USE_REENTRANT,
    activation_checkpoint,
)
from ..nvfp4_gemm.kda_o_fp4 import (
    _R26_RECOMPUTE_KDA_O_INPUT,
    _R28_KDA_O_WGRAD_ONLY,
)
from ..nvfp4_gemm.release_adapter import _R28_MLA_MLP_OUTER_CHECKPOINT
from .exact_memo_chunk_kda import (
    _ACTIVE_SCOPE,
    _R26_KDA_MEMO_RECOMPUTE_LAYERS,
    _R26_NATIVE_CHECKPOINT_REPLAY,
    _R27_KDA_A_FULL_SHAPE,
    _R27_KDA_H,
    _R27_KDA_NT,
    _R27_KDA_T,
    _TRACKER,
    _r27_pack_kda_triangles,
    _r27_unpack_kda_tri_pair_kernel,
    _require_inert_te_rmsnorm,
    exact_memo_chunk_kda,
    make_checkpoint_context_fn,
)
from .exact_memo_chunk_kda import (
    R20_KDA_LAYERS,
    R20_MLA_MLP_CHECKPOINT_LAYERS,
    _r26_native_checkpoint_context_fn,
)

_LOGICAL_KDA_MEMO_SCOPE: contextvars.ContextVar = contextvars.ContextVar(
    "logical_kda_a_memo_scope", default=None
)

# Definitions lost when this module was split out of the monolithic train.py;
# restored so the `global` reads below resolve. The frozen FLA callable is
# stashed here by install_r20_scoped_chunk_kda.
_WHITELISTED_TE_RMSNORMS: tuple[torch.nn.Module, ...] = ()
_ORIGINAL_CHUNK_KDA: Callable[..., Any] | None = None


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
    """Env-derived safe-gate settings, read at call time (production defaults
    are force-assigned at import; the memo functions must observe the same
    values)."""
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
        safe_gate, lower_bound = _kda_safe_gate_settings()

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
                safe_gate=safe_gate,
                lower_bound=lower_bound,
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
                lower_bound=lower_bound,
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
            safe_gate, lower_bound = _kda_safe_gate_settings()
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
                safe_gate=safe_gate,
                lower_bound=lower_bound,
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


def logical_kda_activation_checkpoint(fn: Callable[..., Any], x: torch.Tensor):
    """Production logical KDA checkpoint: Loop2/R26 replay contexts plus A-memo scope."""
    if (
        not _KDA_LOGICAL_A_MEMO
        or CHECKPOINT_USE_REENTRANT
        or (USE_TE and _te_backend.TE_FP8_RUNTIME_ENABLED)
    ):
        return activation_checkpoint(fn, x)
    memo = _LogicalKDAMemo()
    base_context_fn = _loop_checkpoint_context_fn()

    def context_fn():
        original, replay = base_context_fn()
        return (
            _nested_checkpoint_contexts(original, _logical_kda_memo_phase(memo, "forward")),
            _nested_checkpoint_contexts(replay, _logical_kda_memo_phase(memo, "recompute")),
        )

    kwargs = {
        "use_reentrant": False,
        "preserve_rng_state": CHECKPOINT_PRESERVE_RNG_STATE,
        "context_fn": context_fn,
    }
    if CHECKPOINT_DETERMINISM_CHECK in ("default", "none"):
        kwargs["determinism_check"] = CHECKPOINT_DETERMINISM_CHECK
    else:
        raise RuntimeError("CHECKPOINT_DETERMINISM_CHECK must be one of: default, none")
    return checkpoint.checkpoint(fn, x, **kwargs)


def _install_forward_counter(module: torch.nn.Module, field: str) -> None:
    marker = getattr(module, "_r17_exact_forward_counter", None)
    if marker is not None:
        if marker != field:
            raise RuntimeError("R17 module forward counter marker was corrupted")
        return
    original = module.forward

    def counted(_self: torch.nn.Module, *args: Any, **kwargs: Any):
        counters = _TRACKER.counters
        setattr(counters, field, int(getattr(counters, field)) + 1)
        return original(*args, **kwargs)

    module.forward = types.MethodType(counted, module)
    module._r17_exact_forward_counter = field  # type: ignore[attr-defined]


def _install_mlp_observers(module: torch.nn.Module, *, kind: Literal["kda", "mla"]) -> None:
    """Observe native/TE checkpoint replay and custom-FP4 backward exactly once."""
    marker = getattr(module, "_r20_mlp_observer_kind", None)
    if marker is not None:
        if marker != kind:
            raise RuntimeError("R20 MLP observer marker was corrupted")
        return
    from transformer_engine.pytorch.distributed import (
        in_fp8_activation_recompute_phase,
    )

    original = module.forward

    def counted(_self: torch.nn.Module, *args: Any, **kwargs: Any):
        counters = _TRACKER.counters
        # R26 normally runs BF16+NVFP4 with TE FP8 disabled, so the eight MLA
        # MLP residuals replay through native torch non-reentrant checkpointing;
        # the TE phase detector stays only for explicit FP8 A/B runs.
        replay = bool(_R26_NATIVE_CHECKPOINT_REPLAY.get())
        if USE_TE and _te_backend.TE_FP8_RUNTIME_ENABLED:
            replay = replay or bool(in_fp8_activation_recompute_phase())
        if kind == "mla":
            counters.mla_mlp_compute += 1
            if replay:
                counters.mla_mlp_replay += 1
            else:
                counters.mla_mlp_original += 1
        else:
            if replay:
                raise RuntimeError("R20 KDA MLP entered checkpoint-recompute phase")
            counters.kda_mlp_compute += 1
        return original(*args, **kwargs)

    def backward_observer() -> None:
        counters = _TRACKER.counters
        if kind == "mla":
            counters.mla_mlp_backward += 1
        else:
            counters.kda_mlp_backward += 1

    module.forward = types.MethodType(counted, module)
    module._r20_mlp_backward_observer = backward_observer  # type: ignore[attr-defined]
    module._r20_mlp_observer_kind = kind  # type: ignore[attr-defined]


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
            raise RuntimeError("R17 exact KDA scope belongs to a completed optimizer step")
        _TRACKER.counters.scoped_route_calls += 1
        return exact_memo_chunk_kda(*args, **kwargs)

    routed._r17_exact_scoped_router = True  # type: ignore[attr-defined]
    routed._r17_original_chunk_kda = original_chunk_kda  # type: ignore[attr-defined]
    return routed


def configure_r20_exact_mla8_model(model: torch.nn.Module, config: Any) -> tuple[int, ...]:
    """Bind the exact tracker and verify the fixed 24-KDA/8-MLA topology."""
    global _WHITELISTED_TE_RMSNORMS
    if int(getattr(config, "n_layer", -1)) != 32:
        raise RuntimeError("R17 exact full candidate requires exactly 32 trunk layers")
    if bool(getattr(config, "kda_disable_internal_recompute", True)):
        raise RuntimeError("R17 exact full candidate requires FLA internal replay enabled")
    if str(getattr(config, "kda_checkpoint_scope", "")).lower() != "attention":
        raise RuntimeError("R17 exact full candidate requires KDA attention-only checkpointing")
    blocks = tuple(model.transformer.h)
    if len(blocks) != 32:
        raise RuntimeError(f"R17 expected 32 trunk blocks, found {len(blocks)}")
    mtp_modules = tuple(model.mtp_modules)
    if (
        not bool(getattr(config, "mtp_enabled", False))
        or int(getattr(config, "mtp_depth", -1)) != 1
        or bool(getattr(config, "mtp_checkpoint_block", True))
        or len(mtp_modules) != 1
        or not bool(getattr(mtp_modules[0].block, "is_kda_layer", False))
    ):
        raise RuntimeError(
            "R17 requires exactly one uncheckpointed KDA MTP block so the "
            "unscoped original route is exactly one call per microbatch"
        )
    kda_layers: list[int] = []
    whitelisted_norms: list[torch.nn.Module] = []
    for block in blocks:
        layer_idx = int(block.layer_idx)
        is_kda = bool(getattr(block, "is_kda_layer", False))
        expected_kda = layer_idx in R20_KDA_LAYERS
        if is_kda != expected_kda:
            raise RuntimeError(
                f"R20 trunk mixer schedule drifted at layer={layer_idx}: "
                f"is_kda={is_kda} expected={expected_kda}"
            )
        mlp = block.mlp
        if is_kda:
            if bool(getattr(mlp, "checkpoint_recomputed_fc2_input", True)):
                raise RuntimeError(f"R20 KDA MLP fc2 input must remain private at layer {layer_idx}")
            if not bool(getattr(mlp, "recompute_fc1_for_backward", False)):
                raise RuntimeError(f"R20 KDA MLP must recompute FC1 at layer {layer_idx}")
            _install_mlp_observers(mlp, kind="kda")
        else:
            if layer_idx not in R20_MLA_MLP_CHECKPOINT_LAYERS:
                raise RuntimeError(f"R28 found an unexpected MLA layer {layer_idx}")
            if _R28_MLA_MLP_OUTER_CHECKPOINT:
                if not bool(getattr(mlp, "checkpoint_recomputed_fc2_input", False)):
                    raise RuntimeError(
                        f"R28 legacy MLA outer checkpoint requires replay fc2 input at layer {layer_idx}"
                    )
                if bool(getattr(mlp, "recompute_fc1_for_backward", True)):
                    raise RuntimeError(
                        f"R28 legacy MLA outer checkpoint forbids nested FC1 recompute at layer {layer_idx}"
                    )
            else:
                if bool(getattr(mlp, "checkpoint_recomputed_fc2_input", True)):
                    raise RuntimeError(
                        f"R28 MLA MLP must not depend on outer replay at layer {layer_idx}"
                    )
                if not bool(getattr(mlp, "recompute_fc1_for_backward", False)):
                    raise RuntimeError(
                        f"R28 MLA MLP must use internal FC1 recompute at layer {layer_idx}"
                    )
            _install_mlp_observers(mlp, kind="mla")
            continue
        kda_layers.append(layer_idx)
        qkv = block.attn.qkv_proj
        o_proj = block.attn.o_proj
        # This local checkpoint intentionally bypasses te.checkpoint: the only
        # allowed TE object in _attn_residual is the formal BF16 RMSNorm with
        # no FP8 metadata/state, and KDA attention itself must remain custom
        # FP4 or ordinary BF16. Re-check after FP8 conversion as well.
        norm = block.ln_1
        norm_mro = tuple(norm.__class__.__mro__)
        norm_te_mro = tuple(
            f"{base.__module__}.{base.__name__}"
            for base in norm_mro
            if str(base.__module__).startswith("transformer_engine")
        )
        expected_norm_te_mro = (
            "transformer_engine.pytorch.module.rmsnorm.RMSNorm",
            "transformer_engine.pytorch.ops.basic.rmsnorm.RMSNorm",
            "transformer_engine.pytorch.ops.op.BasicOperation",
            "transformer_engine.pytorch.ops.op.FusibleOperation",
        )
        if (
            norm.__class__.__name__ != "RMSNorm"
            or norm_te_mro != expected_norm_te_mro
            or norm.weight.dtype != torch.bfloat16
            or not norm.weight.is_cuda
        ):
            raise RuntimeError(
                "R17 exact checkpoint requires the one formal CUDA BF16 TE RMSNorm "
                f"at layer={layer_idx}; mro="
                f"{[base.__module__ + '.' + base.__name__ for base in norm_mro]} "
                f"dtype={norm.weight.dtype} device={norm.weight.device}"
            )
        _require_inert_te_rmsnorm(norm, layer_idx)
        whitelisted_norms.append(norm)
        for child_name, child in block.attn.named_modules():
            mro = tuple(child.__class__.__mro__)
            te_mro = [
                base
                for base in mro
                if str(base.__module__).startswith("transformer_engine")
            ]
            if (
                te_mro
                or child.__class__.__name__.startswith("TEManaged")
                or bool(getattr(child, "is_fused_mlp", False))
            ):
                raise RuntimeError(
                    "R17 KDA attention contains a non-whitelisted TE module: "
                    f"layer={layer_idx} child={child_name} "
                    f"mro={[base.__module__ + '.' + base.__name__ for base in mro]}"
                )
        if not bool(getattr(qkv, "checkpoint_recomputed_input", False)):
            raise RuntimeError(f"R17 QKV must retain shared replay input at layer {layer_idx}")
        if bool(getattr(o_proj, "checkpoint_recomputed_input", False)) != _R26_RECOMPUTE_KDA_O_INPUT:
            raise RuntimeError(
                f"R26 O replay-input policy drifted at layer {layer_idx}: "
                f"got={getattr(o_proj, 'checkpoint_recomputed_input', None)} "
                f"expected={_R26_RECOMPUTE_KDA_O_INPUT}"
            )
        _install_forward_counter(qkv, "qkv_compute")
        _install_forward_counter(o_proj, "o_compute")
    observed_norms = tuple(whitelisted_norms)
    if _WHITELISTED_TE_RMSNORMS and tuple(map(id, _WHITELISTED_TE_RMSNORMS)) != tuple(
        map(id, observed_norms)
    ):
        raise RuntimeError("R17 TE RMSNorm whitelist cannot be rebound")
    _WHITELISTED_TE_RMSNORMS = observed_norms
    _TRACKER.configure(kda_layers)
    print(
        "R17 exact KDA model configured | trunk_layers=32 | kda_layers="
        + ",".join(str(value) for value in kda_layers)
        + f" | O={('shared-replay' if _R26_RECOMPUTE_KDA_O_INPUT else ('wgrad-column-retained' if _R28_KDA_O_WGRAD_ONLY else 'private-packed'))} | QKV=shared-replay"
        + f" | MLA_MLP_outer_ckpt={int(_R28_MLA_MLP_OUTER_CHECKPOINT)}"
        + " | memo=tri-packed-24/24"
        + " | memo_recompute=" + ",".join(str(v) for v in sorted(_R26_KDA_MEMO_RECOMPUTE_LAYERS))
    )
    return tuple(kda_layers)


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


def r20_mla_mlp_checkpoint(
    checkpoint_fn: Callable[..., torch.Tensor],
    fn: Callable[[torch.Tensor], torch.Tensor],
    x: torch.Tensor,
    *,
    layer_idx: int,
) -> torch.Tensor:
    """Legacy MLA outer-checkpoint path; disabled in R28 production."""
    if not _R28_MLA_MLP_OUTER_CHECKPOINT:
        raise RuntimeError("R28 production forbids whole-MLA-MLP checkpoint replay")
    if int(layer_idx) not in R20_MLA_MLP_CHECKPOINT_LAYERS:
        raise RuntimeError(f"R20 rejected MLA MLP checkpoint layer {layer_idx}")
    if getattr(fn, "__name__", "") != "_mlp_residual":
        raise RuntimeError("R20 MLA checkpoint target must be Block._mlp_residual")
    if getattr(checkpoint_fn, "__name__", "") != "activation_checkpoint":
        raise RuntimeError("R20 MLA checkpoint must use the frozen TE helper")
    _TRACKER.note_mla_mlp_checkpoint(int(layer_idx))
    return checkpoint_fn(fn, x)


def audit_r20_exact_mla8_optimizer_step() -> dict[str, int]:
    """Require 24*64 store/hit/internal-replay/release before optimizer work."""
    return _TRACKER.audit_step()


def _loop_checkpoint_context_fn():
    # A backward worker does not inherit the forward thread's ContextVars;
    # capture the slot now, not when checkpoint later invokes the recomputation.
    slot = _LOOP_DEPTH_CONTEXT.get()
    if slot is None:
        return _r26_native_checkpoint_context_fn

    def contexts():
        original, replay = _r26_native_checkpoint_context_fn()
        return (
            _loop_combined_checkpoint_scope(original, slot),
            _loop_combined_checkpoint_scope(replay, slot),
        )

    return contexts
