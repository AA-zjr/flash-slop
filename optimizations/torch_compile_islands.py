"""Local ``torch.compile`` islands — parked, unwired.

Whole-block compile and the FP8 attention-projection compile. The dense BF16 MLP
island lives in ``train.bf16_gemm.optimized.dense_mlp_compile`` and the TE module
predicates in ``train.bf16_gemm.optimized.module_utils``.
"""

from __future__ import annotations

import torch

from ..bf16_gemm.optimized.module_utils import (
    _looks_like_te_linear,
    _parent_module_for_fqn,
)

def build_compile_options(use_compile_max_autotune, use_compile_cudagraphs, use_compile_coordinate_descent):
    return {
        "max_autotune": use_compile_max_autotune,
        "triton.cudagraphs": use_compile_cudagraphs,
        "shape_padding": True,
        "coordinate_descent_tuning": use_compile_coordinate_descent,
        "epilogue_fusion": True,
    }


def maybe_disable_torch_compile_lru_cache():
    try:
        torch._C._dynamo.eval_frame._set_lru_cache(False)
        return True
    except Exception as e:
        print(f"⚠️ Could not disable torch.compile LRU cache: {e!r}")
        return False


def compile_transformer_blocks_inplace(model, compile_options, compile_dynamic=False):
    compiled = 0
    for block in model.transformer.h:
        block.forward = torch.compile(
            block.forward,
            backend="inductor",
            dynamic=compile_dynamic,
            options=compile_options,
        )
        compiled += 1
    return compiled


def compile_fp8_attention_linears_inplace(model, compile_options, compile_dynamic=False, scope="mla"):
    """Compile TE FP8 attention projection Linears as independent graphs.

    Only projection GEMMs are compiled; FlashAttention, RoPE, KDA kernels, cache
    logic, and whole-block checkpoint recompute stay outside fullgraph capture.
    """
    scope = str(scope).lower()
    if scope not in ("mla", "kda_qkv_o", "mla_kda_qkv_o", "all_attn"):
        raise RuntimeError("COMPILE_FP8_ATTENTION_SCOPE must be one of: mla, kda_qkv_o, mla_kda_qkv_o, all_attn")

    compiled = 0
    samples = []
    for name, module in model.named_modules():
        if not _looks_like_te_linear(module) or ".attn." not in name:
            continue
        try:
            parent = _parent_module_for_fqn(model, name)
        except Exception:
            continue
        kind = getattr(parent, "attention_kind", "")
        last = name.split(".")[-1]
        is_kda_qkv_o = kind == "kda" and last in {"qkv_proj", "o_proj"}
        is_mla = kind == "native_mla"
        if scope == "mla" and not is_mla:
            continue
        if scope == "kda_qkv_o" and not is_kda_qkv_o:
            continue
        if scope == "mla_kda_qkv_o" and not (is_mla or is_kda_qkv_o):
            continue
        if scope == "all_attn" and kind not in ("native_mla", "kda"):
            continue
        module.forward = torch.compile(
            module.forward,
            backend="inductor",
            dynamic=compile_dynamic,
            fullgraph=True,
            options=compile_options,
        )
        compiled += 1
        if len(samples) < 16:
            samples.append(name)
    return compiled, samples
