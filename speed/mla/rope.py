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

    class _UnavailableTL:
        constexpr = Any

    triton = _UnavailableTriton()  # type: ignore[assignment]
    tl = _UnavailableTL()  # type: ignore[assignment]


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
        block_size = triton.next_power_of_2(D // 2)
        _rope_kernel[(B * S, H)](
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
            S,
            D,
            BACKWARD_FLAG=False,
            BLOCK_SIZE=block_size,
            num_warps=1 if block_size <= 32 else 4,
        )
        return out.view(B, S, H, D)

    @staticmethod
    def backward(ctx, grad_output):
        cos, sin = ctx.saved_tensors
        B, S, H, D = grad_output.shape
        grad_3d = _merge_bs(grad_output)
        grad_input = torch.empty(
            (B * S, H, D), device=grad_output.device, dtype=grad_output.dtype
        )
        block_size = triton.next_power_of_2(D // 2)
        _rope_kernel[(B * S, H)](
            grad_3d,
            cos,
            sin,
            grad_input,
            grad_3d.stride(0),
            grad_3d.stride(1),
            grad_3d.stride(2),
            grad_input.stride(0),
            grad_input.stride(1),
            grad_input.stride(2),
            S,
            D,
            BACKWARD_FLAG=True,
            BLOCK_SIZE=block_size,
            num_warps=1 if block_size <= 32 else 4,
        )
        return grad_input.view(B, S, H, D), None, None


def apply_rope_triton(x, cos, sin):
    return TritonRoPEFunc.apply(x, cos, sin)
