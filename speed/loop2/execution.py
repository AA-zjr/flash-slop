"""Loop2 logical-chunk execution driver and architecture banner helpers."""

from __future__ import annotations

from typing import Any, Callable, Sequence

import torch

from speed.common import detach_state_tree, nvtx_range

from .checkpoint import _loop_check_temporal_slots
from .context import (
    LOOP_RUNTIME_SCHEMA,
    _loop_depth_scope,
    is_sandwich_loop,
    resolve_loop_core_bounds,
)

_LOOP_GATE_STATS: dict[str, int] = {"gate_hits": 0}


def reset_loop_gate_stats() -> None:
    _LOOP_GATE_STATS["gate_hits"] = 0


def get_loop_gate_stats() -> dict[str, int]:
    return {"gate_hits": int(_LOOP_GATE_STATS["gate_hits"])}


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
    core_start: int = 0,
    core_end: int | None = None,
    loop_residual_gate: torch.Tensor | None = None,
    set_te_first_microbatch_fn: Callable[..., None] | None = None,
    get_te_root_first_microbatch_fn: Callable[[], bool | None] | None = None,
) -> tuple[Any, list[Any]]:
    """Execute one physical chunk across baseline, full-stack Loop2, or Sandwich Core Loop2."""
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

    _, resolved_core_end = resolve_loop_core_bounds(len(blocks), core_start, core_end)
    gate_active = loop_residual_gate is not None
    core_prev_x: Any = None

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
            if gate_active and bank_index == resolved_core_end - 1:
                if pass_index == 0:
                    core_prev_x = x
                else:
                    if core_prev_x is None:
                        raise RuntimeError(
                            "Sandwich Loop2 residual gate reached pass>=1 without pass 0 anchor"
                        )
                    alpha = torch.tanh(loop_residual_gate).to(device=x.device, dtype=x.dtype)
                    x = core_prev_x + alpha * (x - core_prev_x)
                    core_prev_x = x
                    _LOOP_GATE_STATS["gate_hits"] += 1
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
    """Format the startup Loop / U-MoLT architecture summary banner."""
    if bool(getattr(config, "umolt_enabled", False)):
        n_layer = int(getattr(config, "n_layer", 0))
        enc_l = int(getattr(config, "umolt_encoder_layers", n_layer // 2))
        dec_l = n_layer - enc_l
        n_loops = int(getattr(config, "umolt_num_loops", 2))
        weights = getattr(config, "umolt_loop_loss_weights", (1.0, 2.0))
        detach_fb = bool(getattr(config, "umolt_detach_loop_feedback", True))
        qk_norm = bool(getattr(config, "umolt_qk_norm", True))
        depth_src = str(getattr(config, "umolt_depth_sources", "all"))
        dec_gdn2 = str(getattr(config, "umolt_decoder_gdn2_mode", "ct1"))
        return (
            f"U-MoLT architecture | mode=U-MoLT-{dec_gdn2.upper()} | stored_layers={n_layer} "
            f"(Enc={enc_l}, Dec={dec_l}) | umolt_loops={n_loops} | "
            f"effective_layers={n_layer * n_loops} (peak_vram={'1x' if detach_fb else f'{n_loops}x'}) | "
            f"loop_weights={list(weights)} | detach_feedback={detach_fb} | "
            f"qk_norm={qk_norm} | depth_sources={depth_src} | "
            f"decode_modes=fixed_loop,mol(1x),mol_hybrid(1x)"
        )
    loops = int(getattr(config, "loop_steps", 1))
    n_layer = int(getattr(config, "n_layer", 0))
    core_start, core_end = resolve_loop_core_bounds(
        n_layer,
        getattr(config, "loop_core_start", 0),
        getattr(config, "loop_core_end", None),
    )
    core_len = core_end - core_start
    eff_layers = n_layer + (loops - 1) * core_len
    ratio = int(getattr(config, "kda_to_mla_ratio", 3))
    core_mla = sum(1 for i in range(core_start, core_end) if ((i + 1) % (ratio + 1) == 0))
    core_kda = core_len - core_mla
    eff_kda = kda_layers + (loops - 1) * core_kda
    eff_mla = mla_layers + (loops - 1) * core_mla
    sandwich = loops > 1 and is_sandwich_loop(n_layer, core_start, core_end)
    gate_on = bool(getattr(config, "loop_residual_gate", False)) and loops > 1
    topo = (
        f"sandwich[{core_start}:{core_end}]"
        if sandwich
        else ("full_stack" if loops > 1 else "linear")
    )
    return (
        f"Loop architecture | mode={topo} | stored_layers={n_layer} | loop_steps={loops} | "
        f"effective_layers={eff_layers} | KDA={eff_kda} | MLA={eff_mla} | "
        f"residual_gate={'on' if gate_on else 'off'} | "
        f"MTP_calls=1 | depth_gradient=full | time_gradient=chunk_TBPTT"
    )
