"""Training-time fixed geometry for virtual Landmark Attention tokens.

The production model keeps its CUDA-hot sequence length at 16,384 positions.
For a 64-position Landmark block, 63 positions are real language tokens and
one position is a differentiable virtual landmark.  This preserves all
sequence-length-specialized KDA/MLP kernels while keeping landmarks outside the
tokenizer and LM targets.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Any

import torch
from torch import Tensor

_LOCAL_COMPILE_GLUE_STATS: dict[str, Any] = {
    "augment_compiled_hits": 0,
    "gather_compiled_hits": 0,
    "mtp_mask_compiled_hits": 0,
    "fallback_hits": 0,
    "last_fallback_reason": None,
}
_COMPILED_AUGMENT_FN: Any = None
_COMPILED_GATHER_FN: Any = None


def parse_local_compile_glue_env() -> tuple[bool, bool]:
    """Parse ``LOCAL_COMPILE_GLUE`` and ``LOCAL_COMPILE_REQUIRE`` fail-closed."""
    raw_en = os.environ.get("LOCAL_COMPILE_GLUE", "0").strip()
    if raw_en not in ("0", "1"):
        raise RuntimeError(f"LOCAL_COMPILE_GLUE must be 0|1, got {raw_en!r}")
    raw_req = os.environ.get("LOCAL_COMPILE_REQUIRE", "0").strip()
    if raw_req not in ("0", "1"):
        raise RuntimeError(f"LOCAL_COMPILE_REQUIRE must be 0|1, got {raw_req!r}")
    enabled = raw_en == "1"
    require = raw_req == "1"
    if require and not enabled:
        raise RuntimeError("LOCAL_COMPILE_REQUIRE=1 is incompatible with LOCAL_COMPILE_GLUE=0")
    return enabled, require


def get_local_compile_glue_stats(reset: bool = False) -> dict[str, Any]:
    out = dict(_LOCAL_COMPILE_GLUE_STATS)
    if reset:
        for k in list(_LOCAL_COMPILE_GLUE_STATS):
            _LOCAL_COMPILE_GLUE_STATS[k] = None if k == "last_fallback_reason" else 0
    return out


def record_local_compile_glue_hit(counter_key: str) -> None:
    _LOCAL_COMPILE_GLUE_STATS[counter_key] = int(_LOCAL_COMPILE_GLUE_STATS.get(counter_key, 0)) + 1


def record_local_compile_glue_fallback(site: str, exc: BaseException, *, require: bool) -> None:
    _LOCAL_COMPILE_GLUE_STATS["fallback_hits"] += 1
    _LOCAL_COMPILE_GLUE_STATS["last_fallback_reason"] = f"{site}:{exc!r}"
    if require:
        raise RuntimeError(f"LOCAL_COMPILE_REQUIRE=1 failed at {site}: {exc!r}") from exc


def _is_torch_compiling() -> bool:
    compiler_mod = getattr(torch, "compiler", None)
    if compiler_mod is not None and callable(getattr(compiler_mod, "is_compiling", None)):
        return bool(compiler_mod.is_compiling())
    return False


def _augment_core(real_states: Tensor, landmark_state: Tensor, block_size: int) -> Tensor:
    bsz, real_length, hidden = real_states.shape
    real_per_block = block_size - 1
    num_blocks = real_length // real_per_block
    grouped = real_states.reshape(bsz, num_blocks, real_per_block, hidden)
    landmark = landmark_state.to(device=real_states.device, dtype=real_states.dtype)
    landmark = landmark.view(1, 1, 1, hidden).expand(bsz, num_blocks, 1, hidden)
    return torch.cat((grouped, landmark), dim=2).reshape(
        bsz, num_blocks * block_size, hidden
    )


def _gather_core(augmented: Tensor, block_size: int) -> Tensor:
    bsz, model_length, hidden = augmented.shape
    return (
        augmented.reshape(bsz, model_length // block_size, block_size, hidden)
        [:, :, :-1, :]
        .reshape(bsz, (model_length // block_size) * (block_size - 1), hidden)
    )


def local_compile_glue_should_run(tensor: Tensor, *, site: str) -> tuple[bool, bool]:
    """Return ``(should_compile, require_flag)`` for pure-PyTorch local compile glue."""
    enabled, require = parse_local_compile_glue_env()
    if not enabled:
        return False, False
    if _is_torch_compiling():
        return False, False
    if not hasattr(torch, "compile"):
        if require:
            raise RuntimeError(f"LOCAL_COMPILE_REQUIRE=1 failed at {site}: torch.compile unavailable")
        return False, False
    if not tensor.is_cuda:
        if require:
            raise RuntimeError(
                f"LOCAL_COMPILE_REQUIRE=1 failed at {site}: requires CUDA tensor, got {tensor.device}"
            )
        return False, False
    try:
        if torch.cuda.is_current_stream_capturing():
            return False, False
    except Exception:
        pass
    return True, require


def _use_local_compile_glue(tensor: Tensor) -> bool:
    should_run, _ = local_compile_glue_should_run(tensor, site="landmark")
    return should_run


@dataclass(frozen=True)
class LandmarkTrainingGeometry:
    model_length: int
    block_size: int
    num_blocks: int
    real_per_block: int
    real_length: int

    @classmethod
    def from_model_length(cls, *, model_length: int, block_size: int = 64):
        model_length = int(model_length)
        block_size = int(block_size)
        if block_size < 2:
            raise ValueError("block_size must be at least 2")
        if model_length <= 0:
            raise ValueError("model_length must be positive")
        if model_length % block_size:
            raise ValueError("model_length must be divisible by landmark block_size")
        num_blocks = model_length // block_size
        real_per_block = block_size - 1
        return cls(
            model_length=model_length,
            block_size=block_size,
            num_blocks=num_blocks,
            real_per_block=real_per_block,
            real_length=num_blocks * real_per_block,
        )


def augment_training_sequence(real_states: Tensor, landmark_state: Tensor, *, block_size: int = 64) -> Tensor:
    """Insert one virtual landmark after each group of real token states.

    Args:
        real_states: [B, real_length, C]
        landmark_state: [C], a shared differentiable initial landmark vector.
    Returns:
        [B, model_length, C] with layout ``real...real, landmark`` per block.
    """
    global _COMPILED_AUGMENT_FN
    if real_states.ndim != 3:
        raise ValueError("real_states must have shape [batch, sequence, hidden]")
    if landmark_state.ndim != 1 or landmark_state.numel() != real_states.shape[-1]:
        raise ValueError("landmark_state must have shape [hidden]")
    block_size = int(block_size)
    real_per_block = block_size - 1
    if real_per_block <= 0:
        raise ValueError("block_size must be at least 2")
    if real_states.shape[1] % real_per_block:
        raise ValueError("real sequence length must be divisible by block_size - 1")

    use_compile, require = local_compile_glue_should_run(real_states, site="augment")
    if use_compile:
        try:
            if _COMPILED_AUGMENT_FN is None:
                _COMPILED_AUGMENT_FN = torch.compile(_augment_core, fullgraph=True, dynamic=False)
            out = _COMPILED_AUGMENT_FN(real_states, landmark_state, block_size)
            record_local_compile_glue_hit("augment_compiled_hits")
            return out
        except Exception as exc:
            record_local_compile_glue_fallback("augment", exc, require=require)
    return _augment_core(real_states, landmark_state, block_size)


def gather_training_real_states(augmented: Tensor, *, block_size: int = 64) -> Tensor:
    """Drop virtual landmark positions without an index-select allocation."""
    global _COMPILED_GATHER_FN
    if augmented.ndim != 3:
        raise ValueError("augmented must have shape [batch, sequence, hidden]")
    block_size = int(block_size)
    if block_size < 2 or augmented.shape[1] % block_size:
        raise ValueError("augmented sequence length must be divisible by block_size")
    use_compile, require = local_compile_glue_should_run(augmented, site="gather")
    if use_compile:
        try:
            if _COMPILED_GATHER_FN is None:
                _COMPILED_GATHER_FN = torch.compile(_gather_core, fullgraph=True, dynamic=False)
            out = _COMPILED_GATHER_FN(augmented, block_size)
            record_local_compile_glue_hit("gather_compiled_hits")
            return out
        except Exception as exc:
            record_local_compile_glue_fallback("gather", exc, require=require)
    return _gather_core(augmented, block_size)
