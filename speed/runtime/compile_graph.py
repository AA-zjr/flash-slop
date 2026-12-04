"""torch.compile, TE CUDA graph, and logical KDA slot-graph capture/replay."""

from __future__ import annotations

import gc
import time
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

from speed.common import (
    flatten_state_tensors as _flatten_state_tensors,
    rebuild_state_tree as _rebuild_state_tree,
    state_tree_template as _state_tree_template,
)
from speed.fp8 import (
    compile_dense_mlp_inplace,
    compile_fp8_attention_linears_inplace,
    get_fp8_recipe,
    set_te_first_microbatch,
    te,
)
from speed.kda import _LOGICAL_KDA_MEMO_SCOPE
from speed.loss import compute_main_mtp_cutce_eager
from speed.mtp import GraphedMTPAndCutCELoss, compile_mtp_forward
from speed.nvfp4 import (
    reset_sm120_fp4_accumulated_grads,
    restore_sm120_fp4_capture_state,
    snapshot_sm120_fp4_capture_state,
    verify_sm120_fp4_workspace_topology,
)
from speed.runtime.validation import TrainOptions


class GraphedSlotChunk(nn.Module):
    """One logical chunk slot as a graphable callable (KDA_SLOT_GRAPH=1).

    ``make_graphed_callables`` requires tensor-only args, so the incoming
    state tree is flattened to tensors and rebuilt from a structure template
    recorded during an eager warm pass.  The produced next-state tree is
    stashed once during capture: its tensors live in the shared CUDA-graph
    pool and are refreshed in place on every replay.
    """

    def __init__(self, model: nn.Module, slot_idx: int, input_template: Any) -> None:
        super().__init__()
        self.model = model
        self.slot_idx = int(slot_idx)
        self._input_template = input_template
        self.output_tree: Any = None

    def forward(self, idx: torch.Tensor, *state_flat: torch.Tensor):
        if self._input_template is None:
            state = None
        else:
            state = _rebuild_state_tree(self._input_template, list(state_flat), [0])
        hidden, new_state = self.model.forward_logical_chunk(
            idx, state=state, is_first_microbatch=False
        )
        if torch.cuda.is_current_stream_capturing() and self.output_tree is None:
            self.output_tree = new_state
        flat_out: list[torch.Tensor] = []
        _flatten_state_tensors(new_state, flat_out)
        return tuple([hidden] + flat_out)


def build_compile_options(
    use_compile_max_autotune: bool,
    use_compile_cudagraphs: bool,
    use_compile_coordinate_descent: bool,
) -> dict[str, Any]:
    return {
        "max_autotune": use_compile_max_autotune,
        "triton.cudagraphs": use_compile_cudagraphs,
        "shape_padding": True,
        "coordinate_descent_tuning": use_compile_coordinate_descent,
        "epilogue_fusion": True,
    }


def maybe_disable_torch_compile_lru_cache() -> bool:
    try:
        torch._C._dynamo.eval_frame._set_lru_cache(False)
        return True
    except Exception as e:
        print(f"⚠️ Could not disable torch.compile LRU cache: {e!r}")
        return False


def compile_transformer_blocks_inplace(
    model: nn.Module, compile_options: dict[str, Any], compile_dynamic: bool = False
) -> int:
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


@dataclass
class CompiledRuntime:
    model_compiled: Any
    model_eager_forward: Any
    mtp_forward: Any
    use_mtp_compile: bool
    cuda_graph_captured: bool = False
    mtp_cutce_graph_module: Any = None
    mtp_cutce_graphed: Any = None
    slot_modules: list[GraphedSlotChunk] | None = None
    slot_graphed: Any = None
    slot_captured: bool = False


def setup_compilation_and_graphs(model: nn.Module, config: Any, opts: TrainOptions) -> CompiledRuntime:
    """Apply configured torch.compile islands and arm TE CUDA graph wrappers."""
    compile_options = build_compile_options(
        opts.use_compile_max_autotune,
        opts.use_compile_cudagraphs,
        opts.use_compile_coordinate_descent,
    )
    compile_lru_cache_disabled = False
    if (
        opts.use_torch_compile or opts.compile_dense_mlp or opts.compile_fp8_attention_linears
    ) and opts.disable_compile_lru_cache:
        compile_lru_cache_disabled = maybe_disable_torch_compile_lru_cache()

    if opts.compile_fp8_attention_linears:
        local_attn_compile_options = dict(compile_options)
        local_attn_compile_options["triton.cudagraphs"] = False
        compiled_fp8_attention_count, compiled_fp8_attention_samples = compile_fp8_attention_linears_inplace(
            model,
            local_attn_compile_options,
            compile_dynamic=opts.use_compile_dynamic,
            scope=opts.compile_fp8_attention_scope,
        )
        print(
            "🧱 FP8 attention Linear compile: enabled | "
            f"scope={opts.compile_fp8_attention_scope} | compiled_linears={compiled_fp8_attention_count} | "
            f"dynamic={opts.use_compile_dynamic} | cuda_graphs=False | "
            f"max_autotune={opts.use_compile_max_autotune} | coordinate_descent={opts.use_compile_coordinate_descent}"
        )
        if compiled_fp8_attention_samples:
            print(
                "   FP8 attention compiled sample modules: "
                + ", ".join(compiled_fp8_attention_samples[:16])
                + (" ..." if len(compiled_fp8_attention_samples) > 16 else "")
            )
        if compiled_fp8_attention_count == 0:
            print("   ⚠️ FP8 attention Linear compile requested but no matching Transformer Engine Linear attention modules were found.")
    else:
        print("🧱 FP8 attention Linear compile: disabled")

    if opts.compile_dense_mlp:
        local_mlp_compile_options = dict(compile_options)
        local_mlp_compile_options["triton.cudagraphs"] = False
        (
            compiled_dense_mlp_count,
            compiled_dense_mlp_samples,
            skipped_fp8_mlp_samples,
            compiled_fp8_linear_samples,
        ) = compile_dense_mlp_inplace(
            model,
            local_mlp_compile_options,
            compile_dynamic=opts.use_compile_dynamic,
            fullgraph=opts.compile_dense_mlp_fullgraph,
            include_mtp=opts.compile_dense_mlp_include_mtp,
            fp8_policy=opts.compile_dense_mlp_fp8_policy,
            static_tokens=opts.compile_dense_mlp_static_tokens,
        )
        print(
            "🧱 DenseMLP compile: enabled | "
            f"compiled_units={compiled_dense_mlp_count} | "
            f"compiled_fp8_linears={len(compiled_fp8_linear_samples)} | "
            f"skipped_fp8_mlp={len(skipped_fp8_mlp_samples)} | "
            f"fp8_policy={opts.compile_dense_mlp_fp8_policy} | "
            f"static_tokens={opts.compile_dense_mlp_static_tokens} | "
            f"include_mtp={opts.compile_dense_mlp_include_mtp} | "
            f"fullgraph={opts.compile_dense_mlp_fullgraph} | "
            f"dynamic={opts.use_compile_dynamic} | "
            f"cuda_graphs=False | max_autotune={opts.use_compile_max_autotune} | "
            f"coordinate_descent={opts.use_compile_coordinate_descent}"
        )
        if compiled_dense_mlp_samples:
            print("   DenseMLP compile sample units: " + ", ".join(compiled_dense_mlp_samples))
        if compiled_fp8_linear_samples:
            print(
                "   DenseMLP compiled Transformer Engine Linear units: "
                + ", ".join(compiled_fp8_linear_samples[:8])
                + (" ..." if len(compiled_fp8_linear_samples) > 8 else "")
            )
        if skipped_fp8_mlp_samples:
            print(
                "   DenseMLP compile skipped Transformer Engine modules: "
                + ", ".join(skipped_fp8_mlp_samples[:8])
                + (" ..." if len(skipped_fp8_mlp_samples) > 8 else "")
            )
    else:
        print("🧱 DenseMLP compile: disabled")

    if opts.use_torch_compile and opts.torch_compile_granularity == "model":
        model_compiled = torch.compile(
            model,
            backend="inductor",
            dynamic=opts.use_compile_dynamic,
            options=compile_options,
        )
        print(
            "🧱 torch.compile: enabled | granularity=model | "
            f"dynamic={opts.use_compile_dynamic} | lru_cache_disabled={compile_lru_cache_disabled} | "
            f"cuda_graphs={opts.use_compile_cudagraphs} | "
            f"max_autotune={opts.use_compile_max_autotune} | "
            f"coordinate_descent={opts.use_compile_coordinate_descent}"
        )
    elif opts.use_torch_compile and opts.torch_compile_granularity == "block":
        n_compiled_blocks = compile_transformer_blocks_inplace(
            model,
            compile_options,
            compile_dynamic=opts.use_compile_dynamic,
        )
        model_compiled = model
        print(
            "🧱 torch.compile: enabled | granularity=block | "
            f"compiled_blocks={n_compiled_blocks} | "
            f"dynamic={opts.use_compile_dynamic} | lru_cache_disabled={compile_lru_cache_disabled} | "
            f"cuda_graphs={opts.use_compile_cudagraphs} | "
            f"max_autotune={opts.use_compile_max_autotune} | "
            f"coordinate_descent={opts.use_compile_coordinate_descent}"
        )
    else:
        model_compiled = model
        print("🧱 torch.compile: disabled; eager transformer body.")

    mtp_forward, use_mtp_compile = compile_mtp_forward(
        model,
        config,
        compile_options,
        compile_dynamic=opts.use_compile_dynamic,
    )
    print(
        "🧱 MTP forward: "
        f"{'compiled' if use_mtp_compile else 'eager'} | "
        f"enabled={config.mtp_enabled} | "
        f"compile={getattr(config, 'mtp_compile', True)} | "
        f"debug_validate_idx={getattr(config, 'mtp_debug_validate_idx', False)}"
    )

    model_eager_forward = None
    if opts.use_cuda_graph_model:
        if not hasattr(te, "make_graphed_callables"):
            raise RuntimeError("CUDA_GRAPH_MODEL=1 requested, but this Transformer Engine lacks make_graphed_callables")
        model_eager_forward = model_compiled.forward
        planned_graph_microbatches = (
            opts.gradient_accumulation_steps
            if opts.cuda_graph_cache_quantized_params
            else max(0, opts.gradient_accumulation_steps - 1)
        )
        print(
            "TE CUDA graph: armed after optimizer step 1 | "
            f"warmup_iters={opts.cuda_graph_warmup_iters} | "
            f"planned_coverage={planned_graph_microbatches}/{opts.gradient_accumulation_steps} | "
            f"cache_quantized_params={opts.cuda_graph_cache_quantized_params} | "
            f"mtp_cutce={opts.use_cuda_graph_mtp_cutce}"
        )
    else:
        print("TE CUDA graph: disabled")

    return CompiledRuntime(
        model_compiled=model_compiled,
        model_eager_forward=model_eager_forward,
        mtp_forward=mtp_forward,
        use_mtp_compile=use_mtp_compile,
    )


def capture_slot_graphs_if_enabled(
    runtime: CompiledRuntime, model: nn.Module, optimizer: Any, config: Any, opts: TrainOptions
) -> None:
    """Capture the logical chunk slots upfront when KDA_SLOT_GRAPH=1."""
    if not (opts.kda_slot_graph and opts.logical_context_enabled and not runtime.slot_captured):
        return
    logical_geometry = opts.logical_geometry
    slot_dummy_x = torch.zeros(
        (1, int(getattr(config, "training_real_context_size", config.block_size))),
        dtype=torch.long,
        device=opts.device,
    )
    optimizer.zero_grad(set_to_none=True)
    gc.collect()
    set_te_first_microbatch(False)
    torch.cuda.synchronize()
    slot_capture_started = time.time()

    slot_state = None
    slot_input_templates: list[Any] = [None] * logical_geometry.chunks
    slot_flat_inputs: list[Any] = [None] * logical_geometry.chunks
    memo_scope_reset = _LOGICAL_KDA_MEMO_SCOPE.set(None)
    try:
        with torch.no_grad():
            for slot_i in range(logical_geometry.chunks):
                slot_hidden, slot_state = model.forward_logical_chunk(
                    slot_dummy_x, state=slot_state, is_first_microbatch=False
                )
                if slot_i + 1 < logical_geometry.chunks:
                    slot_input_templates[slot_i + 1] = _state_tree_template(slot_state)
                    flat_next: list[torch.Tensor] = []
                    _flatten_state_tensors(slot_state, flat_next)
                    slot_flat_inputs[slot_i + 1] = flat_next
    finally:
        _LOGICAL_KDA_MEMO_SCOPE.reset(memo_scope_reset)
    del slot_hidden, slot_state

    runtime.slot_modules = [
        GraphedSlotChunk(model, slot_i, slot_input_templates[slot_i])
        for slot_i in range(logical_geometry.chunks)
    ]
    slot_sample_args = []
    for slot_i in range(logical_geometry.chunks):
        args = [slot_dummy_x]
        if slot_i > 0:
            args += slot_flat_inputs[slot_i]
        slot_sample_args.append(tuple(args))
    del slot_flat_inputs
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=True, cache_enabled=False):
        runtime.slot_graphed = te.make_graphed_callables(
            tuple(runtime.slot_modules),
            tuple(slot_sample_args),
            num_warmup_iters=opts.cuda_graph_warmup_iters,
            allow_unused_input=False,
            enabled=True,
            recipe=get_fp8_recipe(),
            cache_quantized_params=False,
        )
    optimizer.zero_grad(set_to_none=True)
    reset_sm120_fp4_accumulated_grads(model)
    torch.cuda.synchronize()
    runtime.slot_captured = True
    print(
        f"Slot graph: captured {logical_geometry.chunks} chunk slots fwd+bwd (shared pool) "
        f"| warmup={opts.cuda_graph_warmup_iters} | capture_s={time.time() - slot_capture_started:.2f}"
    )


def _count_template_tensors(template: Any) -> int:
    if template is None:
        return 1
    if isinstance(template, dict):
        return sum(_count_template_tensors(v) for v in template.values())
    if isinstance(template, (list, tuple)):
        return sum(_count_template_tensors(v) for v in template)
    return 0


def replay_slot_graph(
    runtime: CompiledRuntime,
    logical_chunk_slot: int,
    x: torch.Tensor,
    logical_train_state: Any,
) -> tuple[torch.Tensor, Any]:
    """Replay a captured logical chunk slot graph."""
    assert runtime.slot_modules is not None and runtime.slot_graphed is not None
    replay_args = [x]
    if logical_chunk_slot > 0:
        flat_state: list[torch.Tensor] = []
        _flatten_state_tensors(logical_train_state, flat_state)
        tmpl = runtime.slot_modules[logical_chunk_slot]._input_template
        need = _count_template_tensors(tmpl)
        if len(flat_state) != need:
            raise RuntimeError(
                f"Slot graph state mismatch at slot {logical_chunk_slot}: "
                f"template wants {need} tensors, got {len(flat_state)}"
            )
        replay_args += flat_state
    replay_outs = runtime.slot_graphed[logical_chunk_slot](*replay_args)
    hidden = replay_outs[0]
    new_state = runtime.slot_modules[logical_chunk_slot].output_tree
    return hidden, new_state


def capture_te_cuda_graph(
    runtime: CompiledRuntime,
    model: nn.Module,
    optimizer: Any,
    config: Any,
    opts: TrainOptions,
    *,
    x: torch.Tensor,
    y: torch.Tensor,
    tokenizer: Any,
) -> float:
    """Capture TE CUDA graph(s) after the first eager optimizer step; return elapsed seconds."""
    optimizer.zero_grad(set_to_none=True)
    model._mtp_cached_tok_emb = None
    gc.collect()
    set_te_first_microbatch(False)
    torch.cuda.synchronize()
    verify_sm120_fp4_workspace_topology(model)
    sm120_fp4_capture_state = snapshot_sm120_fp4_capture_state(model)
    graph_capture_started = time.time()
    with torch.amp.autocast(
        device_type="cuda",
        dtype=torch.bfloat16,
        enabled=True,
        cache_enabled=False,
    ):
        runtime.model_compiled = te.make_graphed_callables(
            runtime.model_compiled,
            (x,),
            num_warmup_iters=opts.cuda_graph_warmup_iters,
            allow_unused_input=False,
            enabled=True,
            recipe=get_fp8_recipe(),
            cache_quantized_params=opts.cuda_graph_cache_quantized_params,
        )
        if opts.use_cuda_graph_mtp_cutce:
            sample_hidden = torch.zeros(
                (x.size(0), x.size(1), config.n_embd),
                device=x.device,
                dtype=torch.bfloat16,
                requires_grad=True,
            )
            runtime.mtp_cutce_graph_module = GraphedMTPAndCutCELoss(
                model,
                bos_token_id=tokenizer.bos_token_id,
                ignore_index=-1,
                sanity_max=config.loss_sanity_max,
                fused_loss_fn=compute_main_mtp_cutce_eager,
            )
            runtime.mtp_cutce_graphed = te.make_graphed_callables(
                runtime.mtp_cutce_graph_module,
                (x, sample_hidden, y),
                num_warmup_iters=opts.cuda_graph_warmup_iters,
                allow_unused_input=False,
                enabled=True,
                recipe=get_fp8_recipe(),
                cache_quantized_params=False,
            )
            sample_hidden = None
    optimizer.zero_grad(set_to_none=True)
    restore_sm120_fp4_capture_state(model, sm120_fp4_capture_state)
    reset_sm120_fp4_accumulated_grads(model)
    torch.cuda.synchronize()
    graph_capture_elapsed = time.time() - graph_capture_started
    runtime.cuda_graph_captured = True
    captured_graph_microbatches = (
        opts.gradient_accumulation_steps
        if opts.cuda_graph_cache_quantized_params
        else max(0, opts.gradient_accumulation_steps - 1)
    )
    print(
        "TE CUDA graph: captured model forward/backward"
        f"{' + MTP/CutCE forward/backward' if opts.use_cuda_graph_mtp_cutce else ''} | "
        f"warmup_iters={opts.cuda_graph_warmup_iters} | "
        f"coverage={captured_graph_microbatches}/{opts.gradient_accumulation_steps} | "
        f"cache_quantized_params={opts.cuda_graph_cache_quantized_params} | "
        f"capture_s={graph_capture_elapsed:.2f}"
    )
    return graph_capture_elapsed
