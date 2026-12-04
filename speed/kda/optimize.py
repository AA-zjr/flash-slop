"""KDA optimization installer: imports native parameters/functions and installs FLA/Triton/NVFP4."""

from __future__ import annotations

import types
from typing import Any, Mapping

import torch
import torch.nn as nn

from .backends import (
    FLA_KDA_SUPPORTS_DISABLE_RECOMPUTE,
    FLA_KDA_SUPPORTS_GATE_BETA_FUSION,
    USE_FLA_KDA,
    fla_chunk_kda,
)
from .fused_conv_l2norm import (
    _KDA_LOGICAL_FUSED_CONV,
    _logical_fused_conv_prefix,
    fused_causal_conv_qkv_l2norm_d128,
)
from .memo import (
    _LOGICAL_KDA_MEMO_SCOPE,
    _LogicalAMemoChunkKDAFunction,
    _logical_kda_a_memo_supported,
    get_original_chunk_kda,
)
from .native import KimiDeltaAttention, kda_recurrent_reference
from .norm_gate import upgrade_norm_gate_to_fused
from .precision import (
    KDAPrecisionAdapter,
    KDAPrecisionConfig,
    apply_kda_precision_adapter,
    verify_kda_precision,
)
from .short_conv import upgrade_short_conv_to_accelerated


def default_kda_precision_adapters() -> dict[str, KDAPrecisionAdapter]:
    """Return built-in NVFP4 + FP8 precision adapters by directly wiring speed.nvfp4."""
    from speed.nvfp4 import (
        install_sm120_kda_o_fp4,
        install_sm120_kda_qkv_fp4,
        verify_sm120_kda_o_fp4_model,
        verify_sm120_kda_qkv_fp4_model,
    )

    return {
        "nvfp4": KDAPrecisionAdapter(
            name="nvfp4",
            install_qkv=install_sm120_kda_qkv_fp4,
            install_o=install_sm120_kda_o_fp4,
            verify_qkv=verify_sm120_kda_qkv_fp4_model,
            verify_o=verify_sm120_kda_o_fp4_model,
        ),
        "fp8": KDAPrecisionAdapter(
            name="fp8",
            deferred_to_model_pass=True,
        ),
    }


def _opt_project_qkv_g_beta(self: KimiDeltaAttention, x, conv_cache=None, output_final_state=False):
    if (
        self.compute_dtype != x.dtype
        and not self.precision_config.uses_external_projection_adapter
    ):
        x = x.to(dtype=self.compute_dtype)
    qkv_projected = self.qkv_proj(x)
    qk_pre_normalized = False
    qk_precomputed_norm_stats = None
    if conv_cache is None and self.fused_conv_l2norm_d128:
        weight, bias = self.qkv_conv1d._conv_weight_bias(qkv_projected.dtype)
        if bias is None:
            raise RuntimeError("fused KDA conv+L2Norm requires the short-conv bias")
        q, k, v, q_rstd, k_rstd = fused_causal_conv_qkv_l2norm_d128(
            qkv_projected, weight, bias
        )
        qk_pre_normalized = True
        qk_precomputed_norm_stats = (q_rstd, k_rstd)
        new_conv_cache = None
    elif conv_cache is None:
        qkv = self.qkv_conv1d(qkv_projected, activation="silu")
        q, k, v = torch.chunk(qkv, 3, dim=-1)
        q = self._shape_heads(q)
        k = self._shape_heads(k)
        v = self._shape_heads(v)
        new_conv_cache = None
    elif self.fused_conv_l2norm_d128 and _KDA_LOGICAL_FUSED_CONV:
        if any(key in conv_cache for key in ("q", "k", "v")):
            raise RuntimeError("Old split q/k/v KDA conv cache is incompatible with fused qkv_conv1d")
        weight, bias = self.qkv_conv1d._conv_weight_bias(qkv_projected.dtype)
        if bias is None:
            raise RuntimeError("fused KDA conv+L2Norm requires the short-conv bias")
        width = self.qkv_conv1d.kernel_size
        prefix = _logical_fused_conv_prefix(conv_cache.get("qkv"), qkv_projected, width)
        q, k, v, q_rstd, k_rstd = fused_causal_conv_qkv_l2norm_d128(
            qkv_projected, weight, bias, prefix
        )
        qk_pre_normalized = True
        qk_precomputed_norm_stats = (q_rstd, k_rstd)
        new_conv_cache = None
        if output_final_state:
            tail = qkv_projected[:, -(width - 1) :, :].detach().clone()
            new_conv_cache = {"qkv": tail.transpose(1, 2)}
    else:
        if any(key in conv_cache for key in ("q", "k", "v")):
            raise RuntimeError("Old split q/k/v KDA conv cache is incompatible with fused qkv_conv1d")
        qkv, qkv_cache = self.qkv_conv1d.forward_with_state(
            qkv_projected,
            conv_cache.get("qkv"),
            output_final_state=True,
            activation="silu",
        )
        q, k, v = torch.chunk(qkv, 3, dim=-1)
        q = self._shape_heads(q)
        k = self._shape_heads(k)
        v = self._shape_heads(v)
        new_conv_cache = {"qkv": qkv_cache} if output_final_state else None

    f_latent, beta_logits, g_latent = self.fgb_proj(x).split(
        [self.head_dim, self.num_heads, self.head_dim],
        dim=-1,
    )
    raw_g = self._shape_heads(self.f_b_proj(f_latent))
    gate = self._shape_heads(self.g_b_proj(g_latent))
    return (
        q, k, v, raw_g, beta_logits, gate, new_conv_cache, qk_pre_normalized, qk_precomputed_norm_stats
    )


@torch._dynamo.disable
def _opt_kda_core(
    self: KimiDeltaAttention,
    q,
    k,
    v,
    raw_g,
    beta_logits,
    initial_state=None,
    output_final_state=False,
    qk_pre_normalized=False,
    qk_precomputed_norm_stats=None,
):
    extra_fla_kwargs: dict[str, Any] = {}
    if self.disable_internal_recompute:
        extra_fla_kwargs["disable_recompute"] = True
    if qk_pre_normalized:
        if qk_precomputed_norm_stats is None:
            raise RuntimeError("pre-normalized KDA q/k require explicit reciprocal-norm metadata")
        extra_fla_kwargs["q_rstd_precomputed"] = qk_precomputed_norm_stats[0]
        extra_fla_kwargs["k_rstd_precomputed"] = qk_precomputed_norm_stats[1]
    if self.fuse_gate_beta and q.is_cuda:
        return fla_chunk_kda(
            q=q,
            k=k,
            v=v,
            g=raw_g,
            beta=beta_logits,
            A_log=self.A_log,
            dt_bias=self.dt_bias,
            initial_state=initial_state,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=not qk_pre_normalized,
            use_gate_in_kernel=True,
            use_beta_sigmoid_in_kernel=True,
            safe_gate=self.safe_gate,
            lower_bound=self.lower_bound,
            chunk_size=self.chunk_size,
            **extra_fla_kwargs,
        )

    g, beta = self._activate_gate_beta(raw_g, beta_logits, q.dtype)
    if self.use_fla and q.is_cuda:
        return fla_chunk_kda(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            initial_state=initial_state,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=not qk_pre_normalized,
            safe_gate=self.safe_gate,
            lower_bound=self.lower_bound,
            chunk_size=self.chunk_size,
            **extra_fla_kwargs,
        )
    return kda_recurrent_reference(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state=initial_state,
        output_final_state=output_final_state,
        scale=self.head_dim ** -0.5,
    )


@torch._dynamo.disable
def _opt_kda_core_logical(
    self: KimiDeltaAttention,
    q,
    k,
    v,
    raw_g,
    beta_logits,
    *,
    initial_state,
    qk_pre_normalized=False,
    qk_precomputed_norm_stats=None,
):
    extra_fla_kwargs: dict[str, Any] = {}
    if self.disable_internal_recompute:
        extra_fla_kwargs["disable_recompute"] = True
    if qk_pre_normalized:
        if qk_precomputed_norm_stats is None:
            raise RuntimeError("pre-normalized logical KDA q/k require reciprocal-norm metadata")
        extra_fla_kwargs["q_rstd_precomputed"] = qk_precomputed_norm_stats[0]
        extra_fla_kwargs["k_rstd_precomputed"] = qk_precomputed_norm_stats[1]

    _orig_kda = get_original_chunk_kda()
    logical_fla = _orig_kda if _orig_kda is not None else fla_chunk_kda
    if self.fuse_gate_beta and q.is_cuda:
        if (
            _LOGICAL_KDA_MEMO_SCOPE.get() is not None
            and not self.disable_internal_recompute
            and self.chunk_size == 64
            and _logical_kda_a_memo_supported(q)
        ):
            return _LogicalAMemoChunkKDAFunction.apply(
                q,
                k,
                v,
                raw_g,
                beta_logits,
                self.A_log,
                self.dt_bias,
                self.head_dim ** -0.5,
                initial_state,
                not qk_pre_normalized,
                extra_fla_kwargs.get("q_rstd_precomputed"),
                extra_fla_kwargs.get("k_rstd_precomputed"),
            )
        return logical_fla(
            q=q,
            k=k,
            v=v,
            g=raw_g,
            beta=beta_logits,
            A_log=self.A_log,
            dt_bias=self.dt_bias,
            initial_state=initial_state,
            output_final_state=True,
            use_qk_l2norm_in_kernel=not qk_pre_normalized,
            use_gate_in_kernel=True,
            use_beta_sigmoid_in_kernel=True,
            safe_gate=self.safe_gate,
            lower_bound=self.lower_bound,
            chunk_size=self.chunk_size,
            **extra_fla_kwargs,
        )

    g, beta = self._activate_gate_beta(raw_g, beta_logits, q.dtype)
    if self.use_fla and q.is_cuda:
        return logical_fla(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            initial_state=initial_state,
            output_final_state=True,
            use_qk_l2norm_in_kernel=not qk_pre_normalized,
            safe_gate=self.safe_gate,
            lower_bound=self.lower_bound,
            chunk_size=self.chunk_size,
            **extra_fla_kwargs,
        )
    return kda_recurrent_reference(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state=initial_state,
        output_final_state=True,
        scale=self.head_dim ** -0.5,
    )


def install_kda_optimizations(
    root: nn.Module,
    config: Any,
    *,
    apply_precision: bool = True,
    adapters: Mapping[str, KDAPrecisionAdapter] | None = None,
) -> dict[str, Any]:
    """Install Dao/FLA conv, fused conv+L2Norm, FLA chunk_kda, Triton norm-gate, and NVFP4/FP8 adapters."""
    modules = (
        [root]
        if isinstance(root, KimiDeltaAttention)
        else [m for _, m in root.named_modules() if isinstance(m, KimiDeltaAttention)]
    )
    if not modules:
        return {"kda_layers": 0, "precision": None}

    conv_backend = getattr(config, "kda_conv_backend", "fla")
    use_causal_conv1d = bool(getattr(config, "kda_use_causal_conv1d", True))
    fuse_norm_gate = bool(getattr(config, "kda_fuse_norm_gate", True))
    n_layer = int(getattr(config, "n_layer", 0))

    for attn in modules:
        attn.use_fla = bool(getattr(config, "kda_use_fla", True)) and USE_FLA_KDA
        attn.fuse_gate_beta = (
            attn.use_fla
            and bool(getattr(config, "kda_fuse_gate_beta", True))
            and FLA_KDA_SUPPORTS_GATE_BETA_FUSION
        )
        attn.safe_gate = attn.use_fla and bool(getattr(config, "kda_safe_gate", False))
        attn.lower_bound = (
            float(getattr(config, "kda_gate_lower_bound", -5.0)) if attn.safe_gate else None
        )
        is_uncheckpointed_mtp = (
            attn.layer_idx >= n_layer
            and not bool(getattr(config, "mtp_checkpoint_block", False))
        )
        attn.disable_internal_recompute = (
            attn.use_fla
            and FLA_KDA_SUPPORTS_DISABLE_RECOMPUTE
            and (
                bool(getattr(config, "kda_disable_internal_recompute", False))
                or is_uncheckpointed_mtp
            )
        )
        attn.fused_conv_l2norm_d128 = bool(
            getattr(config, "kda_fused_conv_l2norm_d128", False)
        )
        if attn.precision_config.gate_dtype != "fp32":
            if bool(getattr(config, "kda_require_gate_beta_fusion", False)):
                raise RuntimeError(
                    f"KDA_GATE_DTYPE={attn.precision_config.gate_dtype!r} conflicts with "
                    "KDA_REQUIRE_GATE_BETA_FUSION=1 (FLA fused gate kernel uses FP32)"
                )
            attn.fuse_gate_beta = False
        if attn.compute_dtype != torch.bfloat16 and attn.fused_conv_l2norm_d128:
            if bool(getattr(config, "kda_require_fused_conv_l2norm_d128", False)):
                raise RuntimeError(
                    f"KDA_COMPUTE_DTYPE={attn.precision_config.compute_dtype!r} conflicts with "
                    "KDA_REQUIRE_FUSED_CONV_L2NORM_D128=1 (fused D128 conv requires BF16)"
                )
            attn.fused_conv_l2norm_d128 = False
        if attn.use_fla and attn.head_dim > 256:
            raise RuntimeError("fla-core chunk_kda currently requires KDA_HEAD_DIM <= 256")

        attn.qkv_conv1d = upgrade_short_conv_to_accelerated(
            attn.qkv_conv1d,
            backend=conv_backend,
            use_fused=use_causal_conv1d,
        )
        attn.o_norm = upgrade_norm_gate_to_fused(
            attn.o_norm,
            fuse_norm_gate=fuse_norm_gate,
        )
        attn._project_qkv_g_beta = types.MethodType(_opt_project_qkv_g_beta, attn)
        attn._kda_core = types.MethodType(_opt_kda_core, attn)
        attn._kda_core_logical = types.MethodType(_opt_kda_core_logical, attn)

    precision_summary = None
    if apply_precision:
        pcfg = getattr(config, "kda_precision_config", None) or KDAPrecisionConfig.from_env_and_config(config)
        resolved_adapters = adapters if adapters is not None else default_kda_precision_adapters()
        precision_summary = apply_kda_precision_adapter(
            root,
            pcfg,
            config=config,
            adapters=resolved_adapters,
        )
    return {
        "kda_layers": len(modules),
        "precision": precision_summary,
    }


def verify_kda_optimizations(
    root: nn.Module,
    config: Any,
    *,
    adapters: Mapping[str, KDAPrecisionAdapter] | None = None,
) -> dict[str, Any]:
    """Verify installed KDA precision contract using default NVFP4/FP8 adapters."""
    pcfg = getattr(config, "kda_precision_config", None) or KDAPrecisionConfig.from_env_and_config(config)
    resolved_adapters = adapters if adapters is not None else default_kda_precision_adapters()
    return verify_kda_precision(root, pcfg, config=config, adapters=resolved_adapters)
