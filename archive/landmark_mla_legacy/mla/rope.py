from __future__ import annotations

from typing import Any

import torch

_HAS_TRITON = True
_TRITON_IMPORT_ERROR: Exception | None = None
try:
    import triton
    import triton.language as tl
except ImportError as _exc:
    _HAS_TRITON = False
    _TRITON_IMPORT_ERROR = _exc

    class _UnavailableTritonKernel:
        def __init__(self, name: str) -> None:
            self._name = name

        def _fail(self) -> None:
            raise RuntimeError(
                f"MLA RoPE Triton kernel {self._name!r} requires triton: "
                f"{_TRITON_IMPORT_ERROR}"
            )

        def __getitem__(self, _grid: Any) -> Any:
            self._fail()

        def __call__(self, *args: Any, **kwargs: Any) -> Any:
            self._fail()

    class _UnavailableTriton:
        @staticmethod
        def jit(fn: Any = None, **_kwargs: Any) -> Any:
            def _wrap(f: Any) -> Any:
                return _UnavailableTritonKernel(getattr(f, "__name__", "kernel"))

            return _wrap(fn) if fn is not None else _wrap

        @staticmethod
        def next_power_of_2(x: int) -> int:
            return 1 << (max(1, int(x)) - 1).bit_length()

        @staticmethod
        def cdiv(a: int, b: int) -> int:
            return (a + b - 1) // b

    class _UnavailableTL:
        constexpr = Any

    triton = _UnavailableTriton()  # type: ignore[assignment]
    tl = _UnavailableTL()  # type: ignore[assignment]


_ROPE_STATS: dict[str, int] = {
    "packed_hits": 0,
    "per_head_hits": 0,
}


def get_rope_stats(reset: bool = False) -> dict[str, int]:
    stats = dict(_ROPE_STATS)
    if reset:
        for k in _ROPE_STATS:
            _ROPE_STATS[k] = 0
    return stats


@triton.jit
def _rope_packed_kernel(
    q_ptr,
    cos_ptr,
    sin_ptr,
    out_ptr,
    stride_batch,
    stride_head,
    stride_dim,
    stride_out_batch,
    stride_out_head,
    stride_out_dim,
    stride_cs_s,
    total_bs,
    seq_len,
    n_heads,
    half_dim: tl.constexpr,
    BACKWARD_FLAG: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
):
    """Multi-token / multi-head packed RoPE kernel for small head dims (D <= 32).

    Avoids warp lane underfill (e.g. D=16 -> 8/32 active lanes per head) and shares
    cos/sin loads across all heads of each token (~20x fewer cos/sin loads for H=20).
    """
    pid_s = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)

    offs_bs = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    offs_d = tl.arange(0, BLOCK_HALF)

    mask_bs = offs_bs < total_bs
    mask_h = offs_h < n_heads
    mask_d = offs_d < half_dim

    token_pos = offs_bs % seq_len
    cs_offs = token_pos[:, None] * stride_cs_s + offs_d[None, :]
    cs_mask = mask_bs[:, None] & mask_d[None, :]
    c = tl.load(cos_ptr + cs_offs, mask=cs_mask, other=1.0).to(tl.float32)[:, None, :]
    s = tl.load(sin_ptr + cs_offs, mask=cs_mask, other=0.0).to(tl.float32)[:, None, :]

    base_in = (
        offs_bs[:, None, None] * stride_batch
        + offs_h[None, :, None] * stride_head
    )
    mask_3d = mask_bs[:, None, None] & mask_h[None, :, None] & mask_d[None, None, :]
    idx1 = offs_d[None, None, :] * stride_dim
    idx2 = (offs_d[None, None, :] + half_dim) * stride_dim
    q1 = tl.load(q_ptr + base_in + idx1, mask=mask_3d, other=0.0).to(tl.float32)
    q2 = tl.load(q_ptr + base_in + idx2, mask=mask_3d, other=0.0).to(tl.float32)

    if BACKWARD_FLAG:
        out1 = q1 * c + q2 * s
        out2 = q2 * c - q1 * s
    else:
        out1 = q1 * c - q2 * s
        out2 = q1 * s + q2 * c

    base_out = (
        offs_bs[:, None, None] * stride_out_batch
        + offs_h[None, :, None] * stride_out_head
    )
    out_idx1 = offs_d[None, None, :] * stride_out_dim
    out_idx2 = (offs_d[None, None, :] + half_dim) * stride_out_dim
    tl.store(out_ptr + base_out + out_idx1, out1, mask=mask_3d)
    tl.store(out_ptr + base_out + out_idx2, out2, mask=mask_3d)


def _launch_rope(
    x_3d: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    out: torch.Tensor,
    seq_len: int,
    *,
    backward_flag: bool,
) -> None:
    total_bs, H, D = x_3d.shape
    half_dim = D // 2
    block_half = triton.next_power_of_2(half_dim)
    if block_half <= 16:
        cos_2d = cos if cos.stride(-1) == 1 else cos.contiguous()
        sin_2d = sin if sin.stride(-1) == 1 else sin.contiguous()
        block_h = min(32, triton.next_power_of_2(H))
        # Target ~1024 half-elements (2048 elements = 4 KiB BF16) per 4-warp CTA.
        block_s = max(1, min(64, 1024 // max(1, block_h * block_half)))
        grid = (triton.cdiv(total_bs, block_s), triton.cdiv(H, block_h))
        _rope_packed_kernel[grid](
            x_3d,
            cos_2d,
            sin_2d,
            out,
            x_3d.stride(0),
            x_3d.stride(1),
            x_3d.stride(2),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            cos_2d.stride(0),
            total_bs,
            seq_len,
            H,
            half_dim=half_dim,
            BACKWARD_FLAG=backward_flag,
            BLOCK_S=block_s,
            BLOCK_H=block_h,
            BLOCK_HALF=block_half,
            num_warps=4,
        )
        _ROPE_STATS["packed_hits"] += 1
    else:
        _rope_kernel[(total_bs, H)](
            x_3d,
            cos,
            sin,
            out,
            x_3d.stride(0),
            x_3d.stride(1),
            x_3d.stride(2),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            seq_len,
            D,
            BACKWARD_FLAG=backward_flag,
            BLOCK_SIZE=block_half,
            num_warps=1 if block_half <= 32 else 4,
        )
        _ROPE_STATS["per_head_hits"] += 1


@triton.jit
def _rope_kernel(
    q_ptr,
    cos_ptr,
    sin_ptr,
    out_ptr,
    stride_batch,
    stride_head,
    stride_dim,
    stride_out_batch,
    stride_out_head,
    stride_out_dim,
    seq_len,
    head_dim,
    BACKWARD_FLAG: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid_batch = tl.program_id(0).to(tl.int64)
    pid_head = tl.program_id(1).to(tl.int64)
    row_idx = pid_batch * stride_batch + pid_head * stride_head
    out_row_idx = pid_batch * stride_out_batch + pid_head * stride_out_head
    token_pos = pid_batch % seq_len
    off_half = tl.arange(0, BLOCK_SIZE)
    mask = off_half < (head_dim // 2)
    idx_half1, idx_half2 = off_half, off_half + (head_dim // 2)

    q1 = tl.load(q_ptr + row_idx + idx_half1 * stride_dim, mask=mask, other=0.0).to(tl.float32)
    q2 = tl.load(q_ptr + row_idx + idx_half2 * stride_dim, mask=mask, other=0.0).to(tl.float32)

    cos_ptr_base = cos_ptr + token_pos * (head_dim // 2)
    sin_ptr_base = sin_ptr + token_pos * (head_dim // 2)
    c = tl.load(cos_ptr_base + off_half, mask=mask, other=1.0).to(tl.float32)
    s = tl.load(sin_ptr_base + off_half, mask=mask, other=0.0).to(tl.float32)

    if BACKWARD_FLAG:
        out1, out2 = q1 * c + q2 * s, q2 * c - q1 * s
    else:
        out1, out2 = q1 * c - q2 * s, q1 * s + q2 * c

    tl.store(out_ptr + out_row_idx + idx_half1 * stride_out_dim, out1, mask=mask)
    tl.store(out_ptr + out_row_idx + idx_half2 * stride_out_dim, out2, mask=mask)


def _merge_bs(x: torch.Tensor) -> torch.Tensor:
    B, S, H, D = x.shape
    if B == 1:
        return x[0]
    return x.reshape(B * S, H, D)


class TritonRoPEFunc(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, cos, sin):
        ctx.save_for_backward(cos, sin)
        B, S, H, D = x.shape
        x_3d = _merge_bs(x)
        out = torch.empty((B * S, H, D), device=x.device, dtype=x.dtype)
        _launch_rope(x_3d, cos, sin, out, S, backward_flag=False)
        return out.view(B, S, H, D)

    @staticmethod
    def backward(ctx, grad_output):
        cos, sin = ctx.saved_tensors
        B, S, H, D = grad_output.shape
        grad_3d = _merge_bs(grad_output)
        grad_input = torch.empty(
            (B * S, H, D), device=grad_output.device, dtype=grad_output.dtype
        )
        _launch_rope(grad_3d, cos, sin, grad_input, S, backward_flag=True)
        return grad_input.view(B, S, H, D), None, None


def apply_rope_triton(x, cos, sin):
    return TritonRoPEFunc.apply(x, cos, sin)
