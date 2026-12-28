"""Unified training data stream factory and logical holdout evaluator."""

from __future__ import annotations

import atexit
import contextlib
from dataclasses import dataclass
import math
import time
from typing import Any, Mapping, Sequence
import weakref

import torch

from .sbstruct import (
    DEFAULT_WSD_BOUNDARIES,
    DEFAULT_WSD_FIM,
    DEFAULT_WSD_TRANSITION_FRAC,
    DEFAULT_WSD_WEIGHTS,
    StructuredOnlinePacker,
)


@dataclass
class TrainStream:
    """Opened training dataset + iterable dataloader handle."""

    dataset: StructuredOnlinePacker
    dataloader: Any
    pipeline_id: str
    raw_mode: bool
    manifest_sha256: str | None

    def __iter__(self):
        return iter(self.dataloader)

    def close(self) -> None:
        self.dataset.close()


def open_train_stream(
    tokenizer,
    block_size: int,
    data_path,
    *,
    raw_mode: bool = False,
    raw_weights: Sequence[float] | None = None,
    micro_batch_size: int = 1,
    num_workers: int = 4,
    prefetch_factor: int = 2,
    pin_memory: bool = True,
    start_step: int = 0,
    data_seed: int = 42,
    tokenizer_sha256: str | None = None,
    fim_token_ids: Mapping[str, int] | None = None,
    fim_loss_mode: str = "middle_only",
    fim_score_eos: bool = True,
    fim_debug_samples: int = 0,
    curriculum_max_steps: int = 500,
    curriculum_boundary_fracs: Sequence[float] = DEFAULT_WSD_BOUNDARIES,
    curriculum_phase_weights: Sequence[Sequence[float]] | None = DEFAULT_WSD_WEIGHTS,
    curriculum_fim_ratios: Sequence[Sequence[float]] = DEFAULT_WSD_FIM,
    curriculum_transition_frac: float = DEFAULT_WSD_TRANSITION_FRAC,
    curriculum_source_sampling: str = "weighted",
    logical_continuation: bool = False,
    logical_chunks: int = 1,
    resume_state: Mapping[str, Any] | None = None,
    require_resume_state: bool = False,
    register_atexit: bool = True,
    rank: int = 0,
    world_size: int = 1,
) -> TrainStream:
    """Open the SBSTRUCT1 online-FIM training stream."""
    _ = raw_weights
    if raw_mode:
        raise RuntimeError(
            "RAW_DATA_SOURCES=1 legacy raw multi-source dataset is archived under "
            "archive/data_legacy/raw.py; use SBSTRUCT1 (RAW_DATA_SOURCES=0)."
        )
    dataset = StructuredOnlinePacker(
        tokenizer,
        block_size,
        data_path,
        micro_batch_size=micro_batch_size,
        num_workers=num_workers,
        prefetch_factor=prefetch_factor,
        pin_memory=pin_memory,
        start_step=start_step,
        data_seed=data_seed,
        tokenizer_sha256=tokenizer_sha256,
        fim_loss_mode=fim_loss_mode,
        fim_score_eos=fim_score_eos,
        curriculum_max_steps=curriculum_max_steps,
        curriculum_boundary_fracs=curriculum_boundary_fracs,
        curriculum_phase_weights=curriculum_phase_weights,
        curriculum_fim_ratios=curriculum_fim_ratios,
        curriculum_transition_frac=curriculum_transition_frac,
        curriculum_source_sampling=curriculum_source_sampling,
        fim_debug_samples=fim_debug_samples,
        logical_continuation=logical_continuation,
        logical_chunks=logical_chunks,
        rank=rank,
        world_size=world_size,
    )
    dataloader: Any = dataset
    manifest_sha256: str | None = dataset.index.manifest_sha256

    try:
        if resume_state is not None:
            dataset.load_state_dict(dict(resume_state))
        elif require_resume_state:
            raise RuntimeError("exact stateless data resume requires checkpoint dataset state")
        else:
            dataset.set_train_step(start_step)
    except BaseException:
        dataset.close()
        raise

    if register_atexit:
        ds_ref = weakref.ref(dataset)

        def _cleanup(ref=ds_ref) -> None:
            ds = ref()
            if ds is not None:
                try:
                    ds.close()
                except Exception:
                    pass

        atexit.register(_cleanup)

    return TrainStream(
        dataset=dataset,
        dataloader=dataloader,
        pipeline_id=dataset.PIPELINE_ID,
        raw_mode=bool(raw_mode),
        manifest_sha256=manifest_sha256,
    )


def evaluate_holdout(
    model,
    config,
    tokenizer,
    data_root,
    tokenizer_sha256,
    *,
    logical_geometry,
    groups: int,
    seed: int,
    max_steps: int,
    curriculum_fim_ratios,
    curriculum_boundary_fracs: Sequence[float] | None = None,
    curriculum_phase_weights: Sequence[Sequence[float]] | None = None,
    curriculum_transition_frac: float = DEFAULT_WSD_TRANSITION_FRAC,
    loss_fn=None,
    device: str = "cuda",
) -> dict[str, Any]:
    """Score a fixed, disjoint SBSTRUCT1 holdout over full logical groups."""
    if loss_fn is None:
        from speed.loss import compute_lm_loss_eager as loss_fn

    use_cuda = str(device).startswith("cuda")
    if curriculum_boundary_fracs is None:
        raw_b = str(getattr(config, "curriculum_boundary_fracs", "")).strip()
        if raw_b:
            boundaries = tuple(float(x.strip()) for x in raw_b.split(",") if x.strip())
        else:
            boundaries = (
                float(config.curriculum_boundary1_frac),
                float(config.curriculum_boundary2_frac),
                float(getattr(config, "curriculum_boundary3_frac", 0.85)),
            )
    else:
        boundaries = tuple(float(x) for x in curriculum_boundary_fracs)
    holdout = StructuredOnlinePacker(
        tokenizer,
        int(logical_geometry.chunk_real_tokens),
        data_root,
        micro_batch_size=1,
        num_workers=2,
        prefetch_factor=2,
        pin_memory=use_cuda,
        start_step=0,
        data_seed=seed,
        tokenizer_sha256=tokenizer_sha256,
        fim_loss_mode=config.fim_loss_mode,
        fim_score_eos=config.fim_score_eos,
        curriculum_max_steps=max_steps,
        curriculum_boundary_fracs=boundaries,
        curriculum_phase_weights=curriculum_phase_weights,
        curriculum_fim_ratios=curriculum_fim_ratios,
        curriculum_transition_frac=curriculum_transition_frac,
        curriculum_source_sampling="fixed",
        logical_continuation=logical_geometry.enabled,
    )
    was_training = model.training
    total_loss = None
    total_tokens = 0
    started = time.perf_counter()
    try:
        model.eval()
        with torch.no_grad():
            for _ in range(groups):
                state = None
                for _ in range(logical_geometry.chunks):
                    x, targets, valid, _, _ = next(holdout)
                    count = int(valid.sum().item())
                    if count <= 0:
                        raise RuntimeError("validation chunk has no supervised tokens")
                    x = x.to(device, non_blocking=use_cuda)
                    targets = targets.to(device, non_blocking=use_cuda)
                    amp_ctx = (
                        torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
                        if use_cuda
                        else contextlib.nullcontext()
                    )
                    with amp_ctx:
                        hidden, state = model.forward_logical_chunk(
                            x,
                            state=state,
                            is_first_microbatch=False,
                        )
                        chunk_loss = (
                            loss_fn(
                                model,
                                hidden,
                                targets,
                                loss_backend=config.loss_backend,
                                ignore_index=-1,
                                sanity_max=config.loss_sanity_max,
                                reduction="sum",
                            )
                            .detach()
                            .float()
                        )
                    total_loss = chunk_loss if total_loss is None else total_loss + chunk_loss
                    total_tokens += count
                    del hidden, chunk_loss, x, targets
                state = None

        if total_loss is None or total_tokens <= 0:
            raise RuntimeError("validation emitted no loss-bearing tokens")
        score = float(total_loss.item()) / total_tokens
        if not math.isfinite(score):
            raise RuntimeError(f"non-finite validation main loss: {score!r}")
        return {
            "val_main_loss": score,
            "valid_loss_tokens": total_tokens,
            "logical_groups": groups,
            "elapsed_seconds": time.perf_counter() - started,
        }
    finally:
        holdout.close()
        model.train(was_training)
