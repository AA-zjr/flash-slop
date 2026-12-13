"""Loop2 logical-chunk execution driver and architecture banner helpers."""

from __future__ import annotations

from typing import Any, Callable, Sequence

from speed.common import detach_state_tree, nvtx_range

from .checkpoint import _loop_check_temporal_slots
from .context import LOOP_RUNTIME_SCHEMA, _loop_depth_scope


def validate_loop_logical_state(
    model: Any,
    state: dict[str, Any] | None,
    *,
    plan: Sequence[tuple[int, int, int]],
    loops: int,
) -> tuple[list[Any], int]:
    """Validate Loop2 installation and incoming logical-chunk state."""
    if loops > 1 and not getattr(model, "_loop_runtime_installed", False):
        raise RuntimeError("Loop2 FP4 runtime must be installed before model forward")
    if state is None:
        return [None] * len(plan), 0
    if loops > 1 and (
        state.get("loop_runtime_schema") != LOOP_RUNTIME_SCHEMA
        or state.get("loop_steps") != loops
    ):
        raise RuntimeError(
            "Logical memory belongs to a different depth-loop architecture"
        )
    layer_memories = state.get("layers")
    chunks_seen = int(state.get("chunks_seen", 0))
    if not isinstance(layer_memories, list) or len(layer_memories) != len(plan):
        raise RuntimeError("logical-context state has incompatible layer memory")
    return layer_memories, chunks_seen


def run_loop_logical_blocks(
    blocks: Sequence[Any],
    x: Any,
    layer_memories: list[Any],
    *,
    plan: Sequence[tuple[int, int, int]],
    loops: int,
    max_history_tokens: int,
    output_final_state: bool = True,
    set_te_first_microbatch_fn: Callable[..., None] | None = None,
    get_te_root_first_microbatch_fn: Callable[[], bool | None] | None = None,
) -> tuple[Any, list[Any]]:
    """Execute one physical chunk across baseline or Loop2 superblock depth passes."""
    new_memories: list[Any] = []
    if loops == 1:
        for layer_idx, (block, memory) in enumerate(zip(blocks, layer_memories)):
            x, new_memory = block.forward_logical_chunk(
                x,
                memory=memory,
                max_history_tokens=max_history_tokens,
                output_final_state=output_final_state,
            )
            new_memories.append(detach_state_tree(new_memory))
            layer_memories[layer_idx] = None
        return x, new_memories

    if set_te_first_microbatch_fn is None or get_te_root_first_microbatch_fn is None:
        from speed.fp8 import get_te_root_first_microbatch, set_te_first_microbatch

        if set_te_first_microbatch_fn is None:
            set_te_first_microbatch_fn = set_te_first_microbatch
        if get_te_root_first_microbatch_fn is None:
            get_te_root_first_microbatch_fn = get_te_root_first_microbatch

    try:
        for bank_index, pass_index, effective_index in plan:
            if set_te_first_microbatch_fn is not None:
                root_first = (
                    bool(get_te_root_first_microbatch_fn())
                    if get_te_root_first_microbatch_fn is not None
                    else False
                )
                set_te_first_microbatch_fn(
                    root_first and (pass_index == 0),
                    update_root=False,
                )
            block = blocks[bank_index]
            memory = layer_memories[effective_index]
            slot = (bank_index, pass_index, effective_index)
            with _loop_depth_scope(slot):
                with nvtx_range(
                    f"LOOP/B{bank_index:02d}/R{pass_index}/E{effective_index:02d}"
                ):
                    # Do not detach x here: both depth passes belong to one graph.
                    x, new_memory = block.forward_logical_chunk(
                        x,
                        memory=memory,
                        max_history_tokens=max_history_tokens,
                        output_final_state=output_final_state,
                    )
            new_memories.append(detach_state_tree(new_memory))
            # Release each old MLA prefix immediately after its layer consumes it
            # to avoid doubling logical peak memory on later chunks.
            layer_memories[effective_index] = None
    finally:
        if set_te_first_microbatch_fn is not None:
            root_first = (
                get_te_root_first_microbatch_fn()
                if get_te_root_first_microbatch_fn is not None
                else None
            )
            set_te_first_microbatch_fn(root_first, update_root=False)
    return x, new_memories


def finalize_loop_logical_state(
    model: Any,
    new_memories: list[Any],
    *,
    chunks_seen: int,
    chunks: int,
    loops: int,
) -> dict[str, Any]:
    """Audit temporal slot isolation on first span and build outgoing state dict."""
    if loops > 1:
        if model._loop_forward_chunks < chunks:
            _loop_check_temporal_slots(new_memories)
        model._loop_forward_chunks += 1
    return {
        "layers": new_memories,
        "chunks_seen": chunks_seen + 1,
        "loop_steps": loops,
        "loop_runtime_schema": LOOP_RUNTIME_SCHEMA,
    }


def format_loop_architecture_summary(
    config: Any,
    *,
    kda_layers: int,
    mla_layers: int,
) -> str:
    """Format the startup Loop architecture summary banner."""
    loops = int(getattr(config, "loop_steps", 1))
    n_layer = int(getattr(config, "n_layer", 0))
    return (
        f"Loop architecture | stored_layers={n_layer} | loop_steps={loops} | "
        f"effective_layers={n_layer * loops} | KDA={kda_layers * loops} | "
        f"MLA={mla_layers * loops} | MTP_calls=1 | depth_gradient=full | time_gradient=chunk_TBPTT"
    )
