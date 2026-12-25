"""Single-node multi-GPU DDP runtime helpers (coalesced bucketed AllReduce + scalar/dataset sync).

Designed specifically to compose cleanly with:
- direct ``GPT.forward_logical_chunk()`` / ``compute_mtp_dense_targets()`` calls
- NVIDIA Transformer Engine FP8 delayed scaling
- ``HierarchicalFP32GradAccumulator`` (local accumulation, single sync at optimizer boundary)
- ``R17PinnedHostMuon`` + ``bitsandbytes`` Lion8bit (100% single-file interchangeable checkpoints)

When ``WORLD_SIZE == 1`` (default), every helper is a zero-overhead pass-through.
"""

from __future__ import annotations

import atexit
from dataclasses import dataclass
import os
from typing import Any, Sequence

import torch
import torch.distributed as dist

_DDP_STATS: dict[str, int] = {
    "allreduce_steps": 0,
    "buckets_reduced": 0,
    "bytes_reduced": 0,
    "scalar_syncs": 0,
}


def reset_ddp_stats() -> None:
    for k in _DDP_STATS:
        _DDP_STATS[k] = 0


def get_ddp_stats() -> dict[str, int]:
    return {k: int(v) for k, v in _DDP_STATS.items()}


@dataclass(frozen=True)
class DistContext:
    """Immutable distributed execution context for the current process."""

    rank: int = 0
    local_rank: int = 0
    world_size: int = 1
    enabled: bool = False
    backend: str = "none"

    @property
    def is_main(self) -> bool:
        return self.rank == 0


def init_distributed(device: str = "cuda") -> DistContext:
    """Initialize torch.distributed when launched under torchrun (WORLD_SIZE > 1)."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    if world_size <= 1:
        return DistContext(rank=0, local_rank=0, world_size=1, enabled=False, backend="none")
    if not (0 <= rank < world_size):
        raise RuntimeError(f"Invalid distributed RANK={rank} for WORLD_SIZE={world_size}")

    use_cuda = str(device).startswith("cuda") and torch.cuda.is_available()
    if use_cuda:
        n_dev = torch.cuda.device_count()
        if not (0 <= local_rank < n_dev):
            raise RuntimeError(
                f"LOCAL_RANK={local_rank} out of range for visible CUDA devices ({n_dev}). "
                "Ensure CUDA_VISIBLE_DEVICES exposes all local GPUs under torchrun."
            )
        torch.cuda.set_device(local_rank)
        backend = "nccl"
        # Work around NCCL 2.27.x + CUDA 12.9 container cuMem host-IPC SHM failure
        # ("Error while attaching to shared memory segment /dev/shm/nccl-... (size 0)"),
        # preserving fast POSIX /dev/shm AllReduce (~13.5 GB/s busbw on 4x RTX 5090).
        os.environ.setdefault("NCCL_CUMEM_HOST_ENABLE", "0")
    else:
        backend = "gloo"

    if not dist.is_initialized():
        dist.init_process_group(backend=backend, rank=rank, world_size=world_size)
        atexit.register(cleanup_distributed)

    ctx = DistContext(
        rank=rank,
        local_rank=local_rank,
        world_size=world_size,
        enabled=True,
        backend=backend,
    )
    if ctx.is_main:
        print(
            f"🌐 Distributed DDP initialized | world_size={ctx.world_size} | "
            f"backend={ctx.backend} | bucket_mb={float(os.environ.get('DDP_BUCKET_MB', '64')):.0f}MiB"
        )
    return ctx


def cleanup_distributed() -> None:
    if dist.is_available() and dist.is_initialized():
        try:
            dist.destroy_process_group()
        except Exception:
            pass


def dist_barrier(ctx: DistContext) -> None:
    if ctx.enabled and dist.is_initialized():
        dist.barrier()


def broadcast_model_params(model: Any, ctx: DistContext, *, src: int = 0) -> None:
    """Ensure all ranks begin from bitwise-identical parameters and buffers."""
    if not ctx.enabled:
        return
    seen: set[int] = set()
    for tensor in list(model.parameters()) + list(model.buffers()):
        tid = id(tensor)
        if tid in seen or tensor.numel() == 0:
            continue
        seen.add(tid)
        dist.broadcast(tensor.data, src=src)


def allreduce_model_grads(
    model: Any,
    ctx: DistContext,
    *,
    bucket_mb: float = 64.0,
    max_in_flight: int = 2,
) -> dict[str, int]:
    """SUM-reduce all unique parameter gradients across ranks using bounded pipelined flat buckets.

    Deduplicates tied weights (e.g. ``lm_head.weight`` == ``wte.weight``) via ``id(p)`` so
    no gradient is ever reduced twice. Keeps at most ``max_in_flight`` flat bucket buffers
    resident simultaneously (default 2 -> <= 128 MiB transient VRAM for 64 MiB buckets)
    and unpacks via ``torch._foreach_copy_`` to avoid per-parameter copy storms.
    Gradients remain summed across all ranks and are subsequently normalized by the global
    valid token count ``global_grad_denom``.
    """
    if not ctx.enabled:
        return {"buckets": 0, "bytes": 0}

    bucket_bytes = max(1 << 20, int(float(bucket_mb) * (1 << 20)))
    in_flight_limit = max(1, int(max_in_flight))
    seen: set[int] = set()
    by_key: dict[tuple[torch.device, torch.dtype], list[torch.Tensor]] = {}
    for _, param in model.named_parameters():
        pid = id(param)
        if pid in seen or not param.requires_grad:
            continue
        seen.add(pid)
        grad = param.grad
        if grad is None:
            continue
        key = (grad.device, grad.dtype)
        by_key.setdefault(key, []).append(grad)

    # Launch bounded pipelined async flat-buffer AllReduce buckets
    pending: list[tuple[list[torch.Tensor], torch.Tensor, Any]] = []
    total_bytes = 0
    total_buckets = 0

    def _finish_oldest_bucket() -> None:
        grads, flat, work = pending.pop(0)
        work.wait()
        if len(grads) == 1 and grads[0].data_ptr() == flat.data_ptr():
            return
        slices: list[torch.Tensor] = []
        offset = 0
        for g in grads:
            n = g.numel()
            slices.append(flat[offset : offset + n].view_as(g))
            offset += n
        torch._foreach_copy_(grads, slices)

    def _launch_bucket(grads: list[torch.Tensor]) -> None:
        nonlocal total_bytes, total_buckets
        if not grads:
            return
        while len(pending) >= in_flight_limit:
            _finish_oldest_bucket()
        if len(grads) == 1 and grads[0].is_contiguous():
            flat = grads[0]
            work = dist.all_reduce(flat, op=dist.ReduceOp.SUM, async_op=True)
            pending.append((grads, flat, work))
            total_bytes += flat.numel() * flat.element_size()
            total_buckets += 1
            return
        flat = torch.cat([g.reshape(-1) for g in grads])
        work = dist.all_reduce(flat, op=dist.ReduceOp.SUM, async_op=True)
        pending.append((grads, flat, work))
        total_bytes += flat.numel() * flat.element_size()
        total_buckets += 1

    for (_, _), grads in by_key.items():
        cur_bucket: list[torch.Tensor] = []
        cur_bytes = 0
        for g in grads:
            g_bytes = g.numel() * g.element_size()
            if cur_bucket and cur_bytes + g_bytes > bucket_bytes:
                _launch_bucket(cur_bucket)
                cur_bucket = []
                cur_bytes = 0
            cur_bucket.append(g)
            cur_bytes += g_bytes
        if cur_bucket:
            _launch_bucket(cur_bucket)

    while pending:
        _finish_oldest_bucket()

    _DDP_STATS["allreduce_steps"] += 1
    _DDP_STATS["buckets_reduced"] += total_buckets
    _DDP_STATS["bytes_reduced"] += total_bytes
    return {"buckets": total_buckets, "bytes": total_bytes}


def allreduce_step_scalars(
    ctx: DistContext,
    *,
    device: str | torch.device,
    train_loss_accum: torch.Tensor,
    main_loss_accum: torch.Tensor,
    mtp_loss_accum: torch.Tensor,
    mtp_valid_tokens_accum: torch.Tensor,
    valid_tokens: int,
    fim_valid_tokens: int,
    normal_valid_tokens: int,
    chunk_valid_tokens: Sequence[int] = (),
    chunk_fim_tokens: Sequence[int] = (),
    chunk_normal_tokens: Sequence[int] = (),
    chunk_main_loss: Sequence[torch.Tensor | None] = (),
    chunk_mtp_loss: Sequence[torch.Tensor | None] = (),
) -> dict[str, Any]:
    """Single-collective SUM reduction of all per-step loss and token accumulators across ranks."""
    if not ctx.enabled:
        return {
            "train_loss_accum": train_loss_accum,
            "main_loss_accum": main_loss_accum,
            "mtp_loss_accum": mtp_loss_accum,
            "mtp_valid_tokens_accum": mtp_valid_tokens_accum,
            "valid_tokens": int(valid_tokens),
            "fim_valid_tokens": int(fim_valid_tokens),
            "normal_valid_tokens": int(normal_valid_tokens),
            "chunk_valid_tokens": list(chunk_valid_tokens),
            "chunk_fim_tokens": list(chunk_fim_tokens),
            "chunk_normal_tokens": list(chunk_normal_tokens),
            "chunk_main_loss": list(chunk_main_loss),
            "chunk_mtp_loss": list(chunk_mtp_loss),
        }

    n_chunks = len(chunk_valid_tokens)
    z = torch.zeros((), device=device, dtype=torch.float64)
    entries: list[torch.Tensor] = [
        train_loss_accum.detach().to(device=device, dtype=torch.float64),
        main_loss_accum.detach().to(device=device, dtype=torch.float64),
        mtp_loss_accum.detach().to(device=device, dtype=torch.float64),
        mtp_valid_tokens_accum.detach().to(device=device, dtype=torch.float64),
        torch.tensor(float(valid_tokens), device=device, dtype=torch.float64),
        torch.tensor(float(fim_valid_tokens), device=device, dtype=torch.float64),
        torch.tensor(float(normal_valid_tokens), device=device, dtype=torch.float64),
    ]
    for i in range(n_chunks):
        entries.append(torch.tensor(float(chunk_valid_tokens[i]), device=device, dtype=torch.float64))
        entries.append(torch.tensor(float(chunk_fim_tokens[i]), device=device, dtype=torch.float64))
        entries.append(torch.tensor(float(chunk_normal_tokens[i]), device=device, dtype=torch.float64))
        cm = chunk_main_loss[i]
        cp = chunk_mtp_loss[i]
        entries.append(z if cm is None else cm.detach().to(device=device, dtype=torch.float64))
        entries.append(z if cp is None else cp.detach().to(device=device, dtype=torch.float64))

    packed = torch.stack(entries)
    dist.all_reduce(packed, op=dist.ReduceOp.SUM)
    _DDP_STATS["scalar_syncs"] += 1

    host_ints = packed[4:7].to(dtype=torch.long).cpu().tolist()
    out_c_valid: list[int] = []
    out_c_fim: list[int] = []
    out_c_norm: list[int] = []
    out_c_main: list[torch.Tensor | None] = []
    out_c_mtp: list[torch.Tensor | None] = []
    if n_chunks > 0:
        c_slice = packed[7:].view(n_chunks, 5)
        c_counts = c_slice[:, :3].to(dtype=torch.long).cpu().tolist()
        for i in range(n_chunks):
            cv, cf, cn = int(c_counts[i][0]), int(c_counts[i][1]), int(c_counts[i][2])
            out_c_valid.append(cv)
            out_c_fim.append(cf)
            out_c_norm.append(cn)
            out_c_main.append(c_slice[i, 3].to(torch.float32) if cv > 0 else None)
            out_c_mtp.append(c_slice[i, 4].to(torch.float32) if cv > 0 else None)

    return {
        "train_loss_accum": packed[0].to(torch.float32),
        "main_loss_accum": packed[1].to(torch.float32),
        "mtp_loss_accum": packed[2].to(torch.float32),
        "mtp_valid_tokens_accum": packed[3].to(torch.long),
        "valid_tokens": int(host_ints[0]),
        "fim_valid_tokens": int(host_ints[1]),
        "normal_valid_tokens": int(host_ints[2]),
        "chunk_valid_tokens": out_c_valid,
        "chunk_fim_tokens": out_c_fim,
        "chunk_normal_tokens": out_c_norm,
        "chunk_main_loss": out_c_main,
        "chunk_mtp_loss": out_c_mtp,
    }


def gather_dataset_states(dataset: Any, ctx: DistContext) -> dict[str, Any] | None:
    """Gather SBSTRUCT1 dataset state dicts from all ranks to rank 0 for checkpointing."""
    if dataset is None or not hasattr(dataset, "state_dict"):
        return None
    local_state = dataset.state_dict()
    if not ctx.enabled:
        return local_state
    gathered: list[Any] | None = [None] * ctx.world_size if ctx.is_main else None
    dist.gather_object(local_state, gathered, dst=0)
    if not ctx.is_main:
        return None
    return {
        "ddp_multi_rank_dataset": True,
        "world_size": int(ctx.world_size),
        "ranks": gathered,
    }


def extract_rank_dataset_state(
    saved_dataset_state: dict[str, Any] | None,
    ctx: DistContext,
) -> dict[str, Any] | None:
    """Resolve the current rank's SBSTRUCT1 state dict (exact match or world-size migration)."""
    if saved_dataset_state is None:
        return None
    if not isinstance(saved_dataset_state, dict):
        raise RuntimeError("Invalid checkpoint dataset state")

    if saved_dataset_state.get("ddp_multi_rank_dataset"):
        saved_ws = int(saved_dataset_state.get("world_size", 1))
        ranks = saved_dataset_state.get("ranks")
        if not isinstance(ranks, list) or len(ranks) != saved_ws or saved_ws < 1:
            raise RuntimeError("Corrupted multi-rank dataset state in checkpoint")
        if saved_ws == ctx.world_size:
            return dict(ranks[ctx.rank])
        # World-size changed across resume (e.g. 1->4 or 4->8): synthesize a conservative
        # non-overlapping cursor state starting strictly past every saved rank's consumed documents.
        allow_migrate = (
            os.environ.get("LONG_TRAIN_ALLOW_CONTEXT_EXTENSION", "0") == "1"
            or os.environ.get("LONG_TRAIN_ALLOW_UMOLT_ADAPTATION", "0") == "1"
        )
        if not allow_migrate:
            raise RuntimeError(
                f"Cannot resume world_size={saved_ws} SBSTRUCT1 dataset state on world_size={ctx.world_size} "
                "without LONG_TRAIN_ALLOW_CONTEXT_EXTENSION=1 or LONG_TRAIN_ALLOW_UMOLT_ADAPTATION=1."
            )
        base = dict(ranks[0])
        max_global_doc = max(
            int(r.get("documents_consumed", 0)) * saved_ws + idx
            for idx, r in enumerate(ranks)
        )
        new_doc = (max_global_doc + ctx.world_size) // ctx.world_size
        base["documents_consumed"] = int(new_doc)
        if isinstance(base.get("committed_group_cursors"), list) and len(base["committed_group_cursors"]) == 3:
            new_cursors = []
            for g in range(3):
                max_g = max(
                    int(r.get("committed_group_cursors", [0, 0, 0])[g]) * saved_ws + idx
                    for idx, r in enumerate(ranks)
                )
                new_cursors.append((max_g + ctx.world_size) // ctx.world_size)
            base["committed_group_cursors"] = new_cursors
        base["token_buffer"] = []
        base["label_buffer"] = []
        base["task_buffer"] = []
        base["rank"] = int(ctx.rank)
        base["world_size"] = int(ctx.world_size)
        return base

    # Single-rank checkpoint payload
    if ctx.world_size == 1:
        return dict(saved_dataset_state)

    allow_migrate = (
        os.environ.get("LONG_TRAIN_ALLOW_CONTEXT_EXTENSION", "0") == "1"
        or os.environ.get("LONG_TRAIN_ALLOW_UMOLT_ADAPTATION", "0") == "1"
    )
    if not allow_migrate:
        raise RuntimeError(
            f"Cannot resume single-GPU SBSTRUCT1 checkpoint on world_size={ctx.world_size} "
            "without LONG_TRAIN_ALLOW_CONTEXT_EXTENSION=1 or LONG_TRAIN_ALLOW_UMOLT_ADAPTATION=1."
        )
    base = dict(saved_dataset_state)
    old_docs = int(base.get("documents_consumed", 0))
    base["documents_consumed"] = (old_docs + ctx.world_size) // ctx.world_size
    if isinstance(base.get("committed_group_cursors"), list) and len(base["committed_group_cursors"]) == 3:
        base["committed_group_cursors"] = [
            (int(c) + ctx.world_size) // ctx.world_size
            for c in base["committed_group_cursors"]
        ]
    base["token_buffer"] = []
    base["label_buffer"] = []
    base["task_buffer"] = []
    base["rank"] = int(ctx.rank)
    base["world_size"] = int(ctx.world_size)
    return base
