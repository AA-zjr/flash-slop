"""Zero-copy BSHD/hybrid fused NoPE-Landmark MLA dispatch and public facade.

Core implementations live in:
  - ``speed.mla.kernels_bshd``: Triton BSHD kernels, launchers, and telemetry
  - ``speed.mla.pipeline_bf16``: BF16 autograd Function (``_FusedNoPEMLAFunc``)
  - ``speed.mla.pipeline_fp8``: TE DelayedScaling FP8 autograd Function (``_FusedNoPEMLAFP8Func``)
"""

from __future__ import annotations

import contextlib
import os
from typing import Any

import torch
import torch.nn as nn

from speed.fp8.modules import is_te_linear, is_te_padded_linear
from speed.fp8.runtime import (
    USE_TE as _USE_TE,
    get_te_first_microbatch as _get_te_first_microbatch,
    is_fp8_runtime_enabled as _is_fp8_runtime_enabled,
)
from speed.fp8.te_compat import (
    TE_HELPERS_OK as _TE_MLA_HELPERS_OK,
    _te_FP8GlobalStateManager,
    _te_QuantizedTensor,
    _te_is_cpu_offload_enabled,
    _te_is_custom,
    _te_is_graph_capturing,
    _te_tex,
)

from .config import (
    _effective_remote_top_m,
    _hisa_token_prune_active,
    _retain_detached_compressed_mla_tail,
)
from .gating import _gate_kind
from .kernels_bshd import (
    _HAS_TRITON,
    _MLA_PIPELINE_STATS,
    _WAVE24_MLA_STATS,
    _build_remote_routes_and_active_mask_bshd,
    _check_ok,
    _get_in_norm_from_holder,
    _get_remote_router_api,
    _record_fallback,
    _resolve_mla_fp8_fused_pipeline,
    _resolve_mla_fuse_in_norm_policy,
    _resolve_mla_require_fp8_fused_pipeline,
    _resolve_mla_slim_saved_act,
    _run_mla_attention_bwd,
    _run_mla_attention_fwd,
    _run_mla_dual_norm_krope_bwd,
    _run_mla_rmsnorm_bf16_fwd,
    _transpose_e4m3_2d,
    get_mla_pipeline_stats,
    get_wave24_mla_stats,
)
from .native import NativeMLASelfAttention
from .pipeline_bf16 import _FusedNoPEMLAFunc
from .pipeline_fp8 import _FusedNoPEMLAFP8Func

if _HAS_TRITON:
    from .kernels_bshd import (  # noqa: F401
        _mla_dual_dw_reduce_kernel,
        _mla_dual_rmsnorm_fp8_fwd_kernel,
        _mla_dual_rmsnorm_fwd_kernel,
        _mla_dual_rmsnorm_krope_bwd_kernel,
        _mla_landmark_bshd_dkdv_kernel,
        _mla_landmark_bshd_dq_kernel,
        _mla_landmark_bshd_fwd_kernel,
        _mla_pack_k_bhtd_fwd_kernel,
        _mla_remote_score_bshd_kernel,
        _mla_rmsnorm_bf16_fwd_kernel,
    )


def _check_te_mla_linear(mod: Any, name: str, *, allow_padded: bool) -> str | None:
    if is_te_padded_linear(mod) and not allow_padded:
        return f"padded_linear_unsupported:{name}"
    raw_bias = getattr(mod, "bias", None)
    has_bias = bool(getattr(mod, "use_bias", False)) or (
        isinstance(raw_bias, torch.Tensor) and raw_bias.numel() > 0
    )
    if has_bias or bool(getattr(mod, "return_bias", False)):
        return f"bias_unsupported:{name}"
    if bool(getattr(mod, "gemm_bias_unfused_add", False)):
        return f"unfused_bias_add_unsupported:{name}"
    if int(getattr(mod, "tp_size", 1)) != 1 or bool(getattr(mod, "sequence_parallel", False)):
        return f"tp_unsupported:{name}"
    if bool(getattr(mod, "fuse_wgrad_accumulation", False)):
        return f"fuse_wgrad_accum_unsupported:{name}"
    wgrad_store = getattr(mod, "wgrad_store", None)
    if wgrad_store is not None and wgrad_store.delay_wgrad_compute():
        return f"delay_wgrad_unsupported:{name}"
    w = getattr(mod, "weight", None)
    if w is None or (_te_QuantizedTensor is not None and isinstance(w, _te_QuantizedTensor)):
        return f"fp8_primary_weight_unsupported:{name}"
    if w.dtype != torch.bfloat16:
        return f"non_bf16_weight:{name}"
    in_f = int(getattr(mod, "in_features", 0))
    out_f = int(getattr(mod, "out_features", 0))
    if in_f <= 0 or (in_f % 16) != 0 or out_f <= 0 or (out_f % 16) != 0:
        return f"unaligned_te_linear_dims:{name}:{in_f}x{out_f}"
    return None


def can_use_fused_mla_pipeline(
    attn: NativeMLASelfAttention,
    x: torch.Tensor,
    *,
    memory: dict[str, Any] | None = None,
    max_history_tokens: int = 0,
) -> tuple[bool, str | None]:
    if os.environ.get("MLA_FUSED_PIPELINE", "1") != "1":
        return False, "env_disabled:MLA_FUSED_PIPELINE=0"
    fp8_policy = _resolve_mla_fp8_fused_pipeline()
    req_fp8 = _resolve_mla_require_fp8_fused_pipeline()
    fuse_in_norm_policy = _resolve_mla_fuse_in_norm_policy()
    _resolve_mla_slim_saved_act()

    if not _HAS_TRITON:
        return False, "triton_unavailable"
    if not x.is_cuda or x.dtype != torch.bfloat16:
        return False, f"unsupported_input:{x.device.type}:{x.dtype}"
    if not (attn.landmark_enabled and attn.landmark_backend == "triton" and attn.landmark_block_size == 64):
        return False, "requires_triton_landmark_block64"
    if not attn.use_nope:
        return False, "requires_nope"
    if attn.q_rank <= 0 or attn.q_rank != attn.kv_rank or attn.q_rank not in (32, 64, 128, 256, 512):
        return False, f"unsupported_ranks:q={attn.q_rank},kv={attn.kv_rank}"
    if (attn.qk_nope_head_dim, attn.qk_rope_head_dim, attn.v_head_dim) != (48, 16, 64):
        return False, "requires_48_16_64_dims"
    if not (attn.gated_attention_enabled and attn.gated_attention_position == "sdpa"):
        return False, "requires_sdpa_gate"
    if os.environ.get("LANDMARK_BWD_IMPL", "split") != "split":
        return False, "requires_split_bwd"
    B, T, C = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
    if T <= 0 or (T % 64) != 0:
        return False, f"unaligned_T:{T}"

    has_te_linear = False
    for nm, mod, allow_pad in (
        ("qkv_a_proj", attn.qkv_a_proj, True),
        ("q_b_proj", attn.q_b_proj, False),
        ("kv_b_proj", attn.kv_b_proj, False),
        ("o_proj", attn.o_proj, False),
    ):
        if is_te_linear(mod):
            has_te_linear = True
            err = _check_te_mla_linear(mod, nm, allow_padded=allow_pad)
            if err is not None:
                return False, err
        elif type(mod) is nn.Linear:
            if mod.bias is not None or mod.weight.dtype != torch.bfloat16:
                return False, f"non_standard_linear:{nm}"
        else:
            return False, f"non_standard_linear:{nm}"

    if has_te_linear:
        if fp8_policy == "0":
            return False, "env_disabled:MLA_FP8_FUSED_PIPELINE=0"
        if not (_USE_TE and _TE_MLA_HELPERS_OK):
            return False, "te_helpers_unavailable"
        if not _is_fp8_runtime_enabled():
            return False, "fp8_runtime_disabled"
        if _te_FP8GlobalStateManager is None or not _te_FP8GlobalStateManager.is_fp8_enabled():
            return False, "fp8_autocast_inactive"
        if _te_FP8GlobalStateManager.is_fp8_calibration():
            return False, "fp8_calibration_active"
        if _te_is_graph_capturing() or _te_FP8GlobalStateManager.fp8_graph_capturing():
            return False, "graph_capturing_unsupported"
        if _te_is_cpu_offload_enabled():
            return False, "cpu_offload_unsupported"
        recipe = _te_FP8GlobalStateManager.get_fp8_recipe()
        if recipe is None or not recipe.delayed():
            return False, f"requires_delayed_scaling_recipe:{type(recipe).__name__}"
        cc = torch.cuda.get_device_capability(x.device)
        if cc < (8, 9):
            return False, f"cc_below_sm89:{cc}"
        expected_log = 2 * int(attn.q_rank) + 16 + int(attn.sdpa_output_gate_dim)
        actual_log = int(getattr(attn.qkv_a_proj, "logical_out_features", attn.qkv_a_proj.out_features))
        if actual_log != expected_log:
            return False, f"qkv_a_logical_out_mismatch:{actual_log}!={expected_log}"
    elif req_fp8:
        return False, "no_te_fp8_linears_present"

    in_norm = _get_in_norm_from_holder(attn)
    if in_norm is not None and fuse_in_norm_policy != "0":
        if getattr(in_norm, "zero_centered_gamma", False):
            return False, "in_norm_zero_centered_gamma"
        if not hasattr(in_norm, "weight") or in_norm.weight.dtype not in (torch.bfloat16, torch.float32):
            return False, "unsupported_in_norm_weight_dtype"
        if C > 4096:
            return False, f"in_norm_C_gt_4096:{C}"

    qn, kvn = attn.q_a_layernorm, attn.kv_a_layernorm
    if qn is None or kvn is None:
        return False, "missing_norms"
    if getattr(qn, "zero_centered_gamma", False) or getattr(kvn, "zero_centered_gamma", False):
        return False, "zero_centered_gamma"
    if float(qn.eps) != float(kvn.eps):
        return False, "mismatched_norm_eps"
    if qn.weight.dtype != torch.bfloat16 or kvn.weight.dtype != torch.bfloat16:
        return False, "non_bf16_norm_weight"
    if attn.remote_top_m <= 0 and (memory is not None or int(max_history_tokens) > 0):
        return False, "exact_remote_mode"
    if memory is not None:
        if attn.remote_route_tile != 64:
            return False, f"remote_route_tile_not_64:{attn.remote_route_tile}"
        if _hisa_token_prune_active(
            attn.hisa_enabled, attn.hisa_block_top_m, attn.hisa_token_top_k, attn.landmark_block_size
        ):
            return False, "hisa_token_prune_active"
        pc = memory.get("compressed_kv")
        pr = memory.get("k_rope")
        if pc is None or pr is None:
            return False, "missing_compressed_memory"
        if pc.ndim != 3 or pr.ndim != 4 or pc.size(0) != B or pr.size(0) != B:
            return False, "bad_memory_shape"
        if pc.size(1) != pr.size(1) or pc.size(1) % 64 != 0:
            return False, "bad_memory_len"
        if pc.dtype != torch.bfloat16 or pr.dtype != torch.bfloat16:
            return False, "non_bf16_memory"
    return True, None


def run_fused_mla_forward(attn: NativeMLASelfAttention, x: torch.Tensor) -> torch.Tensor:
    ok, reason = can_use_fused_mla_pipeline(attn, x, memory=None)
    if not ok:
        _record_fallback(reason or "unknown")
        in_norm = _get_in_norm_from_holder(attn)
        if in_norm is not None:
            x = in_norm(x)
        return NativeMLASelfAttention.forward(attn, x)
    y, _ = run_fused_mla_logical_chunk(attn, x, memory=None, max_history_tokens=0)
    return y


def run_fused_mla_logical_chunk(
    attn: NativeMLASelfAttention,
    x: torch.Tensor,
    memory: dict[str, Any] | None = None,
    max_history_tokens: int = 0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    from .optimize import resolve_mla_recompute_prefix

    ok, reason = can_use_fused_mla_pipeline(
        attn, x, memory=memory, max_history_tokens=max_history_tokens
    )
    in_norm = _get_in_norm_from_holder(attn)
    if not ok:
        _record_fallback(reason or "unknown")
        if in_norm is not None:
            x = in_norm(x)
        return NativeMLASelfAttention.forward_logical_chunk(
            attn, x, memory=memory, max_history_tokens=max_history_tokens
        )

    # If block.attn_fuses_norm was installed but MLA_FUSE_IN_NORM=0 at runtime, apply ln_1 eagerly!
    if in_norm is not None and _resolve_mla_fuse_in_norm_policy() == "0":
        x = in_norm(x)
        in_norm = None

    prefix_c = None
    prefix_r = None
    top_m = 0
    recompute_prefix = True
    if memory is not None:
        pc = memory["compressed_kv"]
        pr = memory["k_rope"]
        if pc.size(1) > 0:
            prefix_c = pc.contiguous()
            prefix_r = pr.contiguous()
            top_m = _effective_remote_top_m(attn.hisa_enabled, attn.hisa_block_top_m, attn.remote_top_m)
            num_remote_blocks = prefix_c.size(1) // 64
            if top_m > num_remote_blocks:
                raise RuntimeError(
                    f"effective remote top_m={top_m} exceeds available remote blocks={num_remote_blocks}"
                )
            prefix_bytes = 2 * x.size(0) * attn.n_head * prefix_c.size(1) * 64 * 2
            n_mla_layers = int(getattr(attn, "_total_mla_layers", 1))
            recompute_prefix = resolve_mla_recompute_prefix(
                getattr(attn, "recompute_prefix_policy", "auto"),
                device=x.device,
                prefix_bytes=prefix_bytes,
                n_mla_layers=n_mla_layers,
            )

    kind = _gate_kind(attn.gated_attention_granularity, attn.gated_attention_head_specific)
    slim_act = _resolve_mla_slim_saved_act()
    need_kv_out = int(max_history_tokens) > 0
    has_te_linear = any(
        is_te_linear(m) for m in (attn.qkv_a_proj, attn.q_b_proj, attn.kv_b_proj, attn.o_proj)
    )
    res_req = None
    if in_norm is not None and torch.is_grad_enabled() and x.requires_grad:
        from speed.model.residual_passthrough import claim_residual_passthrough

        res_req = claim_residual_passthrough(x, "mla_fp8" if has_te_linear else "mla_bf16")

    if has_te_linear:
        if _te_FP8GlobalStateManager.fp8_graph_capturing():
            skip_fp8_weight_update = _te_FP8GlobalStateManager.get_skip_fp8_weight_update_tensor()
        else:
            skip_fp8_weight_update = None
        is_first_microbatch = _get_te_first_microbatch() if attn.training else None
        if skip_fp8_weight_update is not None:
            is_first_microbatch = False
        is_grad_enabled = torch.is_grad_enabled()
        recipe = _te_FP8GlobalStateManager.get_fp8_recipe()

        with contextlib.ExitStack() as stack:
            x_in = x
            activation_dtype = x.dtype
            q_map: dict[str, tuple[Any, Any, Any] | None] = {}
            for name, mod in (
                ("qkv_a", attn.qkv_a_proj),
                ("q_b", attn.q_b_proj),
                ("kv_b", attn.kv_b_proj),
                ("o", attn.o_proj),
            ):
                if is_te_linear(mod):
                    x_in = stack.enter_context(mod.prepare_forward(x_in, allow_non_contiguous=True))
                    activation_dtype = mod.activation_dtype
                    in_q, w_q, _, _, _, go_q = mod._get_quantizers(False, False, is_grad_enabled)
                    if (
                        in_q is None
                        or w_q is None
                        or (is_grad_enabled and go_q is None)
                        or _te_is_custom(in_q)
                        or _te_is_custom(w_q)
                        or (go_q is not None and _te_is_custom(go_q))
                        or not (hasattr(in_q, "scale") and hasattr(in_q, "amax"))
                        or getattr(in_q, "dtype", None) != _te_tex.DType.kFloat8E4M3
                    ):
                        raise RuntimeError(
                            f"Unsupported or missing TE DelayedScaling E4M3 quantizer for MLA.{name}"
                        )
                    q_map[name] = (in_q, w_q, go_q)
                else:
                    q_map[name] = None

            w_in_norm = in_norm.weight if in_norm is not None else None
            in_norm_eps = float(in_norm.eps) if in_norm is not None else 1e-5
            non_tensor_args = (
                attn.qkv_a_proj,
                attn.q_b_proj,
                attn.kv_b_proj,
                attn.o_proj,
                q_map["qkv_a"],
                q_map["q_b"],
                q_map["kv_b"],
                q_map["o"],
                recipe,
                is_first_microbatch,
                skip_fp8_weight_update,
                is_grad_enabled,
                activation_dtype,
                attn.n_head,
                float(attn.q_a_layernorm.eps),
                in_norm_eps,
                kind,
                attn.gated_attention_activation,
                top_m,
                attn.remote_route_tile,
                attn.remote_route_query_chunk,
                recompute_prefix,
                slim_act,
                need_kv_out,
                (
                    w_in_norm,
                    attn.qkv_a_proj.weight,
                    attn.q_a_layernorm.weight,
                    attn.kv_a_layernorm.weight,
                    attn.q_b_proj.weight,
                    attn.kv_b_proj.weight,
                    attn.o_proj.weight,
                ),
                res_req is not None,
            )
            if is_grad_enabled:
                mla_out = _FusedNoPEMLAFP8Func.apply(
                    x_in,
                    w_in_norm,
                    attn.qkv_a_proj.weight,
                    attn.q_a_layernorm.weight,
                    attn.kv_a_layernorm.weight,
                    attn.q_b_proj.weight,
                    attn.kv_b_proj.weight,
                    attn.o_proj.weight,
                    prefix_c,
                    prefix_r,
                    non_tensor_args,
                )
                if res_req is not None:
                    y_out, current_kv_norm, current_k_rope, x_res = mla_out
                    res_req.publish(x_res)
                else:
                    y_out, current_kv_norm, current_k_rope = mla_out
            else:
                y_out, current_kv_norm, current_k_rope = _FusedNoPEMLAFP8Func.forward(
                    None,
                    x_in,
                    w_in_norm,
                    attn.qkv_a_proj.weight,
                    attn.q_a_layernorm.weight,
                    attn.kv_a_layernorm.weight,
                    attn.q_b_proj.weight,
                    attn.kv_b_proj.weight,
                    attn.o_proj.weight,
                    prefix_c,
                    prefix_r,
                    non_tensor_args,
                )
    else:
        w_in_norm = in_norm.weight if in_norm is not None else None
        in_norm_eps = float(in_norm.eps) if in_norm is not None else 1e-5
        mla_out = _FusedNoPEMLAFunc.apply(
            x,
            attn.qkv_a_proj.weight,
            attn.q_a_layernorm.weight,
            attn.kv_a_layernorm.weight,
            attn.q_b_proj.weight,
            attn.kv_b_proj.weight,
            attn.o_proj.weight,
            prefix_c,
            prefix_r,
            attn.n_head,
            float(attn.q_a_layernorm.eps),
            kind,
            attn.gated_attention_activation,
            top_m,
            attn.remote_route_tile,
            attn.remote_route_query_chunk,
            recompute_prefix,
            (
                attn.qkv_a_proj.weight,
                attn.q_a_layernorm.weight,
                attn.kv_a_layernorm.weight,
                attn.q_b_proj.weight,
                attn.kv_b_proj.weight,
                attn.o_proj.weight,
            ),
            w_in_norm,
            in_norm_eps,
            slim_act,
            need_kv_out,
            w_in_norm,
            res_req is not None,
        )
        if res_req is not None:
            y_out, current_kv_norm, current_k_rope, x_res = mla_out
            res_req.publish(x_res)
        else:
            y_out, current_kv_norm, current_k_rope = mla_out

    new_memory = _retain_detached_compressed_mla_tail(
        prefix_c,
        prefix_r,
        current_kv_norm,
        current_k_rope,
        max_history_tokens=int(max_history_tokens),
    )
    return y_out, new_memory
