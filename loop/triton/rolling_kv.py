"""Triton kernel for the Loop2 cross-chunk K/V rolling window.

Optimization layer for ``train.loop.native``. The depth loop carries one
detached K/V memory per *effective* slot (``slot_plan`` yields
``stored_layers * loop_steps`` of them), and every MLA slot rebuilds its
history window once per physical chunk::

    all_k = torch.cat((prefix_k, current_k), dim=-2).contiguous()   # attention input
    new_memory = retain_detached_kv_tail(all_k, all_v, H)           # next chunk's prefix

That second call is a *view* over the concatenation, so the whole
``prefix + current`` buffer stays alive until the next chunk consumes it —
exactly the waste ``train.loop.native.run_depth_loop`` warns about: "Keeping
all prefixes until the end of the model forward needlessly doubles the logical
memory peak."

This layer fuses both steps into one pass over the sources and writes the
retained tail into its own buffer:

  * one read of ``prefix`` + ``current`` instead of a read for the concat and
    (were the tail materialized eagerly) a second read for the tail;
  * the retained window no longer pins the concatenation, so the ``current``
    rows of the attention input can be released right after attention instead
    of surviving to the next chunk;
  * one kernel launch per tensor instead of a cat plus a view.

Values are bit-identical to the eager path: the kernel is a pure gather-copy,
and the tail selection matches ``retain_detached_kv_tail`` exactly
(``start = max(0, total - max_history_tokens)``).

Gradients flow to ``current`` only, mirroring ``torch.cat`` with a detached
prefix; the retained tail is non-differentiable by construction.

``train.loop.native`` never imports this module. It is reached through the
``memory_ops`` hook that ``train.model.gpt`` injects into ``run_depth_loop``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Callable, Optional

import torch

_ENABLED = os.environ.get("LOOP_TRITON", "0") == "1"

try:  # pragma: no cover - depends on the host having triton installed
    import triton
    import triton.language as tl
except Exception:  # pragma: no cover - the eager path stays available
    triton = None
    tl = None

USE_LOOP_TRITON = bool(_ENABLED and triton is not None)


def _next_power_of_2(n: int) -> int:
    n = max(1, int(n))
    return 1 << (n - 1).bit_length()


def _cdiv(a: int, b: int) -> int:
    return (int(a) + int(b) - 1) // int(b)


if tl is not None:

    @triton.jit
    def _loop_rolling_kv_kernel(
        PRE,
        CUR,
        OUT,
        RET,
        P_LEN,
        C_LEN,
        DROP,
        RET_LEN,
        HAS_PREFIX: tl.constexpr,
        WRITE_RET: tl.constexpr,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ):
        """Gather ``prefix[drop:] ++ current`` into OUT and copy its tail into RET.

        ``OUT`` holds all ``P_LEN + C_LEN`` rows because attention must see the
        full window; ``RET`` holds only the ``RET_LEN`` rows the next chunk
        keeps. Both stores read the same registers, so the sources are loaded
        once.
        """
        pid_g = tl.program_id(0)
        pid_r = tl.program_id(1)
        total = P_LEN + C_LEN

        rows = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
        mask_r = rows < total
        from_prefix = rows < P_LEN
        src_row = tl.where(from_prefix, rows, rows - P_LEN)

        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D

        # Every offset is widened to int64 before the group stride is applied:
        # ``groups * total * D`` comfortably exceeds int32 for wide MLA K/V.
        g = pid_g.to(tl.int64)
        row = src_row.to(tl.int64)
        col = offs_d.to(tl.int64)
        row_mask = mask_r[:, None] & mask_d[None, :]

        if HAS_PREFIX:
            pre_off = PRE + g * (P_LEN.to(tl.int64) * D) + row[:, None] * D + col[None, :]
            cur_off = CUR + g * (C_LEN.to(tl.int64) * D) + row[:, None] * D + col[None, :]
            # The two row masks are disjoint, so adding the masked loads is a
            # select without the extra instruction.
            value = tl.load(pre_off, mask=row_mask & from_prefix[:, None], other=0.0)
            value = value + tl.load(cur_off, mask=row_mask & (rows >= P_LEN)[:, None], other=0.0)
        else:
            cur_off = CUR + g * (C_LEN.to(tl.int64) * D) + row[:, None] * D + col[None, :]
            value = tl.load(cur_off, mask=row_mask, other=0.0)

        out_off = OUT + g * (total.to(tl.int64) * D) + rows.to(tl.int64)[:, None] * D + col[None, :]
        tl.store(out_off, value, mask=row_mask)

        if WRITE_RET:
            # ``DROP`` is ``total - RET_LEN``; rows before it age out of the window.
            ret_row = rows - DROP
            keep = mask_r & (ret_row >= 0) & (ret_row < RET_LEN)
            ret_off = RET + g * (RET_LEN.to(tl.int64) * D) + ret_row.to(tl.int64)[:, None] * D + col[None, :]
            tl.store(ret_off, value, mask=keep[:, None] & mask_d[None, :])


def _flatten_window(tensor: torch.Tensor, rows: int, width: int):
    """Return a contiguous ``[G, rows, width]`` view over ``[..., rows, width]``."""
    if not tensor.is_contiguous():
        tensor = tensor.contiguous()
    return tensor.reshape(-1, int(rows), int(width))


class _RollingKVConcat(torch.autograd.Function):
    """Fused ``prefix ++ current`` with a detached tail for the next chunk."""

    @staticmethod
    def forward(ctx, prefix, current, max_history_tokens):
        max_history_tokens = int(max_history_tokens)
        if current.ndim < 2:
            raise ValueError("current K/V must contain sequence and feature axes")
        if max_history_tokens < 0:
            raise ValueError("max_history_tokens must be non-negative")

        p_len = 0 if prefix is None else int(prefix.shape[-2])
        c_len = int(current.shape[-2])
        width = int(current.shape[-1])
        lead = tuple(int(v) for v in current.shape[:-2])
        if prefix is not None:
            if tuple(int(v) for v in prefix.shape[:-2]) != lead:
                raise ValueError("logical K/V memory batch/head geometry changed")
            if int(prefix.shape[-1]) != width:
                raise ValueError("logical K/V memory feature dimensions changed")

        total = p_len + c_len
        if total <= 0:
            raise ValueError("logical K/V window is empty")

        if max_history_tokens == 0:
            # Guarded at the ops layer: with no history to carry the eager path
            # is already a no-op trim, and returning ``current`` itself out of
            # an autograd Function would risk double-counting its gradient.
            raise ValueError("max_history_tokens == 0 has no fused path")

        ret_len = min(total, max_history_tokens)
        drop = total - ret_len
        groups = 1
        for value in lead:
            groups *= value

        combined = torch.empty(
            (groups, total, width), device=current.device, dtype=current.dtype
        ).view(*lead, total, width)
        write_ret = drop > 0
        retained = (
            torch.empty(
                (groups, ret_len, width), device=current.device, dtype=current.dtype
            ).view(*lead, ret_len, width)
            if write_ret
            else combined
        )

        block_d = _next_power_of_2(width)
        # Hold the tile near 2K elements. The reference MLA K/V width is 576,
        # i.e. ``BLOCK_D == 1024``, so a fixed row count would either waste the
        # padded lanes or push far too many elements onto four warps.
        block_r = max(1, min(16, 2048 // block_d))
        grid = (groups, _cdiv(total, block_r))

        prefix_flat = current if prefix is None else _flatten_window(prefix, p_len, width)
        _loop_rolling_kv_kernel[grid](
            prefix_flat,
            _flatten_window(current, c_len, width),
            combined.view(groups, total, width),
            retained.view(groups, ret_len, width),
            p_len,
            c_len,
            drop,
            ret_len,
            HAS_PREFIX=(prefix is not None),
            WRITE_RET=write_ret,
            D=width,
            BLOCK_D=block_d,
            BLOCK_R=block_r,
            num_warps=4,
        )
        ctx.p_len = p_len
        return combined, retained.detach()

    @staticmethod
    def backward(ctx, grad_combined, grad_retained):
        if grad_combined is None:
            return (None, None, None)
        # Only ``current`` is differentiable; the prefix is history and the
        # retained tail is detached, exactly like the eager ``torch.cat`` path.
        return (None, grad_combined[..., ctx.p_len :, :].contiguous(), None)


def _eager_retain(combined, other, max_history_tokens: int) -> dict:
    """Verbatim semantics of ``speed.logical_context.retain_detached_kv_tail``."""
    max_history_tokens = int(max_history_tokens)
    if max_history_tokens == 0:
        return {"k": combined[..., :0, :].detach(), "v": other[..., :0, :].detach()}
    start = max(0, int(combined.shape[-2]) - max_history_tokens)
    return {
        "k": combined[..., start:, :].detach(),
        "v": other[..., start:, :].detach(),
    }


def _eager_concat_and_retain(prefix_k, prefix_v, current_k, current_v, *, max_history_tokens):
    if current_k.shape[:-1] != current_v.shape[:-1]:
        raise ValueError("current_k/current_v must share all axes except feature dim")
    if prefix_k is None:
        all_k, all_v = current_k, current_v
    else:
        # Compare the batch/head prefix only: the sequence axis is expected to
        # differ, that is the whole point of a rolling window.
        if prefix_k.shape[:-2] != current_k.shape[:-2]:
            raise ValueError("logical K/V memory batch/head geometry changed")
        if prefix_v.shape[:-2] != current_v.shape[:-2]:
            raise ValueError("logical K/V memory batch/head geometry changed")
        if prefix_k.shape[-1] != current_k.shape[-1]:
            raise ValueError("logical K/V memory feature dimensions changed")
        if prefix_v.shape[-1] != current_v.shape[-1]:
            raise ValueError("logical K/V memory feature dimensions changed")
        all_k = torch.cat((prefix_k, current_k), dim=-2).contiguous()
        all_v = torch.cat((prefix_v, current_v), dim=-2).contiguous()
    return all_k, all_v, _eager_retain(all_k, all_v, max_history_tokens)


def _fused_concat_and_retain(prefix_k, prefix_v, current_k, current_v, *, max_history_tokens):
    if current_k.shape[:-1] != current_v.shape[:-1]:
        raise ValueError("current_k/current_v must share all axes except feature dim")
    if int(max_history_tokens) == 0:
        # Nothing to carry: ``combined`` is just the current chunk and the
        # retained tail is empty. A launch would add nothing, and keeping this
        # on the eager path avoids handing an input tensor straight back out of
        # the autograd Function.
        return _eager_concat_and_retain(
            prefix_k, prefix_v, current_k, current_v, max_history_tokens=0
        )
    all_k, retained_k = _RollingKVConcat.apply(prefix_k, current_k, int(max_history_tokens))
    all_v, retained_v = _RollingKVConcat.apply(prefix_v, current_v, int(max_history_tokens))
    return all_k, all_v, {"k": retained_k, "v": retained_v}


@dataclass(frozen=True)
class LogicalMemoryOps:
    """Cross-chunk memory primitives the depth loop threads into each block.

    ``concat_and_retain(prefix_k, prefix_v, current_k, current_v, *,
    max_history_tokens)`` returns ``(all_k, all_v, {"k": ..., "v": ...})``.
    """

    concat_and_retain: Callable[..., Any]
    fused: bool

    def __call__(self, prefix_k, prefix_v, current_k, current_v, *, max_history_tokens):
        return self.concat_and_retain(
            prefix_k,
            prefix_v,
            current_k,
            current_v,
            max_history_tokens=max_history_tokens,
        )


def build_logical_memory_ops(enabled: Optional[bool] = None) -> LogicalMemoryOps:
    """Return the fused ops when Triton is available and enabled, else eager.

    Both implementations are numerically identical, so selecting one is purely
    a performance decision — the reference path stays pure PyTorch.
    """
    use = USE_LOOP_TRITON if enabled is None else (bool(enabled) and triton is not None)
    if use:
        return LogicalMemoryOps(concat_and_retain=_fused_concat_and_retain, fused=True)
    return LogicalMemoryOps(concat_and_retain=_eager_concat_and_retain, fused=False)
