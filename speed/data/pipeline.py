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

from .raw import LegacyMultiSourceDataset
from .sbstruct import StructuredOnlinePacker


@dataclass
class TrainStream:
    """Opened training dataset + iterable dataloader handle."""

    dataset: StructuredOnlinePacker | LegacyMultiSourceDataset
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
    curriculum_boundary_fracs: tuple[float, float] = (0.20, 0.50),
    curriculum_fim_ratios: Sequence[Sequence[float]] = (
        (0.50, 0.0, 0.25),
        (0.75, 0.0, 0.50),
        (1.00, 0.0, 1.00),
    ),
    logical_continuation: bool = False,
    resume_state: Mapping[str, Any] | None = None,
    require_resume_state: bool = False,
    register_atexit: bool = True,
) -> TrainStream:
    """Open either the SBSTRUCT1 packer (default) or legacy raw multi-source DataLoader."""
    if raw_mode:
        sources = [str(p) for p in data_path]
        if raw_weights is None or len(raw_weights) != len(sources):
            raise ValueError(
                f"raw_weights must be provided with length matching sources ({len(sources)})"
            )
        dataset: StructuredOnlinePacker | LegacyMultiSourceDataset = LegacyMultiSourceDataset(
            tokenizer,
            block_size,
            sources,
            raw_weights,
            start_step=start_step,
            fim_enabled=True,
            fim_ratios=curriculum_fim_ratios[0],
            fim_token_ids=fim_token_ids,
            fim_debug_samples=fim_debug_samples,
            fim_loss_mode=fim_loss_mode,
            fim_score_eos=fim_score_eos,
            curriculum_enabled=True,
            curriculum_max_steps=curriculum_max_steps,
            curriculum_boundary_fracs=curriculum_boundary_fracs,
            curriculum_weights=[list(raw_weights) for _ in range(3)],
            curriculum_fim_ratios=curriculum_fim_ratios,
        )
        # Main-process counters must stay exact for long-train logging; multi-worker
        # DataLoader would move them into worker processes.
        dataloader: Any = torch.utils.data.DataLoader(
            dataset,
            batch_size=int(micro_batch_size),
            num_workers=0,
            pin_memory=bool(pin_memory),
        )
        print(
            f"🧱 Raw-source dataset: block={int(block_size)} | micro_batch={int(micro_batch_size)} | "
            f"workers=0 (exact counters) | logical_continuation unsupported in raw mode"
        )
        manifest_sha256: str | None = None
    else:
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
            curriculum_fim_ratios=curriculum_fim_ratios,
            fim_debug_samples=fim_debug_samples,
            logical_continuation=logical_continuation,
        )
        dataloader = dataset
        manifest_sha256 = dataset.index.manifest_sha256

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
    loss_fn=None,
    device: str = "cuda",
) -> dict[str, Any]:
    """Score a fixed, disjoint SBSTRUCT1 holdout over full logical groups."""
    if loss_fn is None:
        from speed.loss import compute_lm_loss_eager as loss_fn

    use_cuda = str(device).startswith("cuda")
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
        curriculum_boundary_fracs=(
            config.curriculum_boundary1_frac,
            config.curriculum_boundary2_frac,
        ),
        curriculum_fim_ratios=curriculum_fim_ratios,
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
