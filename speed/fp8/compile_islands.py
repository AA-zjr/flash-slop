from __future__ import annotations

from typing import Any

import torch

from .modules import is_te_linear, parent_module_for_fqn


def module_contains_te_linear(module: Any) -> bool:
    """Return True if `module` or any descendant is a Transformer Engine Linear."""
    return any(is_te_linear(m) for m in module.modules())


def compile_fp8_attention_linears_inplace(
    model,
    compile_options,
    compile_dynamic: bool = False,
    scope: str = "mla",
):
    """Compile Transformer Engine FP8 attention projection Linear modules as independent graphs.

    This is intended for MLA FP8 experiments. It compiles only projection GEMMs,
    while leaving FlashAttention, RoPE, KDA kernels, cache logic, and whole-block
    checkpoint recompute outside AOTAutograd full-block capture.
    """
    if not hasattr(torch, "compile"):
        raise RuntimeError(
            "COMPILE_FP8_ATTENTION_LINEARS=1 requested, but torch.compile is unavailable"
        )
    scope = str(scope).lower()
    if scope not in ("mla", "kda_qkv_o", "gdn2", "mla_kda_qkv_o", "mla_gdn2", "all_attn"):
        raise RuntimeError(
            "COMPILE_FP8_ATTENTION_SCOPE must be one of: mla, kda_qkv_o, gdn2, mla_kda_qkv_o, mla_gdn2, all_attn"
        )

    compiled = 0
    samples: list[str] = []
    for name, module in model.named_modules():
        if not is_te_linear(module):
            continue
        if ".attn." not in name:
            continue
        try:
            parent = parent_module_for_fqn(model, name)
        except Exception:
            continue
        kind = getattr(parent, "attention_kind", "")
        last = str(name).split(".")[-1]
        is_kda_qkv_o = kind == "kda" and last in {"qkv_proj", "o_proj"}
        is_gdn2 = kind == "gdn2"
        is_mla = kind == "native_mla"
        if scope == "mla" and not is_mla:
            continue
        if scope == "kda_qkv_o" and not is_kda_qkv_o:
            continue
        if scope == "gdn2" and not is_gdn2:
            continue
        if scope == "mla_kda_qkv_o" and not (is_mla or is_kda_qkv_o):
            continue
        if scope == "mla_gdn2" and not (is_mla or is_gdn2):
            continue
        if scope == "all_attn" and kind not in ("native_mla", "kda", "gdn2"):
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


def compile_dense_mlp_inplace(
    model,
    compile_options,
    compile_dynamic: bool = False,
    fullgraph: bool = True,
    include_mtp: bool = False,
    fp8_policy: str = "linears",
    static_tokens: int = 0,
):
    """Compile Dense MLP modules while handling Transformer Engine FP8 safely.

    Important: Transformer Engine Linear + AOTAutograd/Inductor can mis-handle a graph
    that contains multiple low-precision Linear modules with different weight shapes, e.g.
    the two MLP projections [4C, C] and [C, 4C].  Instead of skipping FP8, the
    default `linears` policy compiles each TE Linear as its own graph.  This
    preserves compiled FP8 Linear training while preventing cross-linear fake/meta
    tensor mixups in the MLP Sequential graph.

    Policies:
      static_split: explicitly flatten [B,T,C] -> [B*T,C], compile fc1+SiLU and fc2 as separate static 2D graphs
      linears:      compile each Transformer Engine Linear forward separately; keep SiLU/eager
      skip:         keep FP8 MLP eager
      error:        fail fast if FP8 MLP compile would be requested
      allow:        compile whole MLP Sequential; only for testing newer torch/Transformer Engine
    """
    if not hasattr(torch, "compile"):
        raise RuntimeError(
            "COMPILE_DENSE_MLP=1 requested, but torch.compile is unavailable"
        )
    fp8_policy = str(fp8_policy).lower()
    if fp8_policy in ("static", "static-2d", "static_2d", "split", "split_static"):
        fp8_policy = "static_split"
    if fp8_policy not in ("static_split", "linears", "skip", "error", "allow"):
        raise RuntimeError(
            "COMPILE_DENSE_MLP_FP8_POLICY must be one of: static_split, linears, skip, error, allow"
        )
    static_tokens = int(static_tokens or 0)
    if static_tokens < 0:
        raise RuntimeError("COMPILE_DENSE_MLP_STATIC_TOKENS must be >= 0")

    compiled = 0
    compiled_fp8_linears: list[str] = []
    sample_names: list[str] = []
    skipped_fp8: list[str] = []

    def _compile_one_float8_linear(linear, name):
        nonlocal compiled, sample_names, compiled_fp8_linears
        linear.forward = torch.compile(
            linear.forward,
            backend="inductor",
            dynamic=compile_dynamic,
            fullgraph=True,
            options=compile_options,
        )
        compiled += 1
        compiled_fp8_linears.append(name)
        if len(sample_names) < 8:
            sample_names.append(name)

    def _compile_fp8_linears_in_module(module, name):
        count = 0
        for child_name, child in module.named_modules():
            if is_te_linear(child):
                fq_name = f"{name}.{child_name}" if child_name else name
                _compile_one_float8_linear(child, fq_name)
                count += 1
        return count

    def _compile_static_split_mlp(mlp, name):
        """Compile a Transformer Engine FP8 MLP with a hard 2D activation boundary."""
        nonlocal compiled, sample_names, compiled_fp8_linears, skipped_fp8
        try:
            fc1, act, fc2 = mlp[0], mlp[1], mlp[2]
        except Exception:
            n = _compile_fp8_linears_in_module(mlp, name)
            if n == 0:
                skipped_fp8.append(name)
            return
        if not (is_te_linear(fc1) and is_te_linear(fc2)):
            n = _compile_fp8_linears_in_module(mlp, name)
            if n == 0:
                skipped_fp8.append(name)
            return

        @torch.compile(
            backend="inductor",
            dynamic=compile_dynamic,
            fullgraph=True,
            options=compile_options,
        )
        def _stage1(x2):
            return act(fc1(x2))

        @torch.compile(
            backend="inductor",
            dynamic=compile_dynamic,
            fullgraph=True,
            options=compile_options,
        )
        def _stage2(h2):
            return fc2(h2)

        def _static_forward(x):
            orig_shape = tuple(x.shape)
            if len(orig_shape) < 2:
                raise RuntimeError(
                    f"{name} static_split MLP expected at least 2D input, got {orig_shape}"
                )
            hidden = int(orig_shape[-1])
            tokens = int(x.numel() // max(1, hidden))
            if static_tokens and tokens != static_tokens:
                raise RuntimeError(
                    f"{name} static_split expected flattened tokens={static_tokens}, "
                    f"got {tokens} from shape={orig_shape}. Set COMPILE_DENSE_MLP_STATIC_TOKENS=0 "
                    "or to MICRO_BATCH_SIZE*BLOCK_SIZE for this run."
                )
            x2 = x.reshape(tokens, hidden).contiguous()
            h2 = _stage1(x2)
            y2 = _stage2(h2.contiguous())
            return y2.reshape(*orig_shape[:-1], y2.size(-1))

        mlp.forward = _static_forward
        compiled += 2
        compiled_fp8_linears.extend(
            [f"{name}.0(static2d+silu)", f"{name}.2(static2d)"]
        )
        if len(sample_names) < 8:
            sample_names.append(f"{name}.static_split")

    def _compile_mlp_module(mlp, name):
        nonlocal compiled, sample_names, skipped_fp8
        has_fp8 = module_contains_te_linear(mlp)
        if has_fp8 and fp8_policy == "error":
            raise RuntimeError(
                f"{name} contains Transformer Engine Linear. Use COMPILE_DENSE_MLP_FP8_POLICY=linears "
                "to compile each FP8 Linear separately, skip to keep FP8 eager, or allow to force whole-MLP compile."
            )
        if has_fp8 and fp8_policy == "skip":
            skipped_fp8.append(name)
            return
        if has_fp8 and fp8_policy == "static_split":
            _compile_static_split_mlp(mlp, name)
            return
        if has_fp8 and fp8_policy == "linears":
            n = _compile_fp8_linears_in_module(mlp, name)
            if n == 0:
                skipped_fp8.append(name)
            return
        mlp.forward = torch.compile(
            mlp.forward,
            backend="inductor",
            dynamic=compile_dynamic,
            fullgraph=bool(fullgraph),
            options=compile_options,
        )
        compiled += 1
        if len(sample_names) < 8:
            sample_names.append(name)

    for i, block in enumerate(model.transformer.h):
        if hasattr(block, "mlp"):
            _compile_mlp_module(block.mlp, f"transformer.h.{i}.mlp")

    if include_mtp and hasattr(model, "mtp_modules"):
        for i, module in enumerate(model.mtp_modules):
            block = getattr(module, "block", None)
            if block is not None and hasattr(block, "mlp"):
                _compile_mlp_module(block.mlp, f"mtp_modules.{i}.block.mlp")

    return compiled, sample_names, skipped_fp8, compiled_fp8_linears
