"""L2-cache-tiled Fused SiLU MLP (FC1 -> SiLU -> FC2, zero bias).

Keeps exact nn.Sequential(Linear, SiLU, Linear) state_dict keys (mlp.0.weight,
mlp.2.weight) while:
  1. Cutting MLP autograd saved activations in half (saves only h_pre, drops
     activated `a`, saving 80 MiB/layer at T=8192 D=1280 => -640 MiB on 8L,
     -2.56 GiB on 32L).
  2. Tiling token chunks so intermediate h_c / a_c / da_c (~20 MiB) stay hot
     in L2 cache (48 MiB L4 / 50 MiB H100 / 96 MiB RTX 5090), avoiding full
     HBM round-trips for `a`, `da`, and `dh` without adding any GEMM FLOPs.
  3. Fusing backward SiLU derivative + forward `a` recomputation into a single
     in-place Triton kernel (`da_buf` overwritten in-place with `dh`).
"""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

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
                f"Fused SiLU MLP Triton kernel {self._name!r} requires triton: "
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
        def cdiv(a: int, b: int) -> int:
            return (a + b - 1) // b

    class _UnavailableTL:
        constexpr = Any

    triton = _UnavailableTriton()  # type: ignore[assignment]
    tl = _UnavailableTL()  # type: ignore[assignment]


_FUSED_MLP_STATS: dict[str, int] = {
    "fwd_hits": 0,
    "bwd_hits": 0,
    "triton_fwd_hits": 0,
    "triton_bwd_hits": 0,
    "fc1_recompute_hits": 0,
    "fallback_hits": 0,
}


def get_fused_mlp_stats(reset: bool = False) -> dict[str, int]:
    stats = dict(_FUSED_MLP_STATS)
    if reset:
        for k in _FUSED_MLP_STATS:
            _FUSED_MLP_STATS[k] = 0
    return stats


# Forward has only 2 active chunk buffers (h_c write-only + a_buf); 40 MiB gives
# 2x larger M-tiles (4096 at H_ff=5120) while keeping a_buf hot in L2 (48-96 MiB).
# Backward holds 3 buffers (h_c + da_buf + a_buf); 20 MiB (2048 rows) keeps
# (da_buf + a_buf) <= 40 MiB inside L2 cache on L4 (48 MiB), H100 (50 MiB), and
# RTX 5090 (96 MiB).
_TARGET_FWD_CHUNK_BYTES: int = 40 * 1024 * 1024
_TARGET_BWD_CHUNK_BYTES: int = 20 * 1024 * 1024
_BLOCK_SIZE: int = 1024


def _mlp_chunk_rows(
    n_rows: int,
    hidden_ff: int,
    elem_bytes: int,
    *,
    target_bytes: int = _TARGET_BWD_CHUNK_BYTES,
) -> int:
    row_bytes = max(1, int(hidden_ff) * int(elem_bytes))
    max_rows = int(target_bytes) // row_bytes
    # Align to 128 for Tensor Core M-tile efficiency.
    aligned = max(256, (max_rows // 128) * 128)
    return min(int(n_rows), aligned)


@triton.jit
def _silu_fwd_kernel(
    x_ptr,
    y_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    offs = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    y = x * tl.sigmoid(x)
    tl.store(y_ptr + offs, y, mask=mask)


@triton.jit
def _silu_bwd_recompute_a_kernel(
    h_ptr,
    da_io_ptr,
    a_out_ptr,
    n_elements,
    COMPUTE_A: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Single-pass SiLU backward + forward `a = silu(h)` recompute.

    Reads `h` and `da` once, overwrites `da_io_ptr` in-place with `dh`, and
    optionally emits `a` into `a_out_ptr` (both L2-resident inside the chunk).
    """
    offs = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    h = tl.load(h_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    da = tl.load(da_io_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    sig = tl.sigmoid(h)
    dh = da * (sig * (1.0 + h * (1.0 - sig)))
    tl.store(da_io_ptr + offs, dh, mask=mask)
    if COMPUTE_A:
        a = h * sig
        tl.store(a_out_ptr + offs, a, mask=mask)


def _run_silu_fwd(h_c: torch.Tensor, a_out: torch.Tensor) -> None:
    if _HAS_TRITON and h_c.is_cuda:
        n_elem = h_c.numel()
        _silu_fwd_kernel[(triton.cdiv(n_elem, _BLOCK_SIZE),)](
            h_c,
            a_out,
            n_elem,
            BLOCK_SIZE=_BLOCK_SIZE,
            num_warps=4,
        )
        _FUSED_MLP_STATS["triton_fwd_hits"] += 1
    else:
        a_out.copy_(F.silu(h_c.float()).to(a_out.dtype))


def _run_silu_bwd_recompute_a(
    h_c: torch.Tensor,
    da_io: torch.Tensor,
    a_out: torch.Tensor | None,
) -> None:
    compute_a = a_out is not None
    if _HAS_TRITON and h_c.is_cuda:
        n_elem = h_c.numel()
        _silu_bwd_recompute_a_kernel[(triton.cdiv(n_elem, _BLOCK_SIZE),)](
            h_c,
            da_io,
            a_out if compute_a else da_io,
            n_elem,
            COMPUTE_A=compute_a,
            BLOCK_SIZE=_BLOCK_SIZE,
            num_warps=4,
        )
        _FUSED_MLP_STATS["triton_bwd_hits"] += 1
    else:
        hf = h_c.float()
        sig = torch.sigmoid(hf)
        dh = da_io.float() * (sig * (1.0 + hf * (1.0 - sig)))
        da_io.copy_(dh.to(da_io.dtype))
        if compute_a and a_out is not None:
            a_out.copy_((hf * sig).to(a_out.dtype))


class FusedSiLUMLPFunc(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        recompute_fc1: bool = False,
    ) -> torch.Tensor:
        orig_shape = x.shape
        D = orig_shape[-1]
        H_ff = w1.shape[0]
        M = x.numel() // D

        run_dtype = x.dtype
        if x.is_cuda and torch.is_autocast_enabled("cuda"):
            run_dtype = torch.get_autocast_dtype("cuda")

        x_2d = x.reshape(M, D)
        if x_2d.dtype != run_dtype:
            x_2d = x_2d.to(run_dtype)
        w1_run = w1 if w1.dtype == run_dtype else w1.to(run_dtype)
        w2_run = w2 if w2.dtype == run_dtype else w2.to(run_dtype)

        need_any_grad = any(ctx.needs_input_grad)
        do_recompute_fc1 = bool(recompute_fc1) and need_any_grad
        fwd_chunk_t = _mlp_chunk_rows(
            M, H_ff, x_2d.element_size(), target_bytes=_TARGET_FWD_CHUNK_BYTES
        )
        bwd_chunk_t = _mlp_chunk_rows(
            M, H_ff, x_2d.element_size(), target_bytes=_TARGET_BWD_CHUNK_BYTES
        )

        save_h_pre = need_any_grad and not do_recompute_fc1
        h_pre = (
            torch.empty((M, H_ff), device=x_2d.device, dtype=run_dtype)
            if save_h_pre
            else None
        )
        h_scratch = (
            None
            if save_h_pre
            else torch.empty((fwd_chunk_t, H_ff), device=x_2d.device, dtype=run_dtype)
        )
        a_buf = torch.empty((fwd_chunk_t, H_ff), device=x_2d.device, dtype=run_dtype)
        out = torch.empty((M, D), device=x_2d.device, dtype=run_dtype)

        w1_t = w1_run.t()
        w2_t = w2_run.t()
        for start in range(0, M, fwd_chunk_t):
            end = min(start + fwd_chunk_t, M)
            m = end - start
            h_c = h_pre[start:end] if h_pre is not None else h_scratch[:m]
            a_c = a_buf[:m]
            torch.mm(x_2d[start:end], w1_t, out=h_c)
            _run_silu_fwd(h_c, a_c)
            torch.mm(a_c, w2_t, out=out[start:end])

        del a_buf, h_scratch

        if need_any_grad:
            ctx.save_for_backward(x_2d, h_pre, w1_run, w2_run)
        ctx.orig_shape = orig_shape
        ctx.chunk_t = bwd_chunk_t
        ctx.x_dtype = x.dtype
        ctx.w1_dtype = w1.dtype
        ctx.w2_dtype = w2.dtype
        _FUSED_MLP_STATS["fwd_hits"] += 1
        return out.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        need_dx, need_dw1, need_dw2 = ctx.needs_input_grad[:3]
        if not (need_dx or need_dw1 or need_dw2):
            return None, None, None, None

        x_2d, h_pre, w1_run, w2_run = ctx.saved_tensors
        M, D = x_2d.shape
        H_ff = w1_run.shape[0]
        run_dtype = w1_run.dtype
        chunk_t = int(ctx.chunk_t)
        n_chunks = (M + chunk_t - 1) // chunk_t

        dout_2d = grad_out.reshape(M, D)
        if dout_2d.dtype != run_dtype:
            dout_2d = dout_2d.to(run_dtype)

        # On FP16 multi-chunk accumulation, pre-scale addmm alpha by 1/n_chunks
        # so multi-chunk sums cannot overflow FP16 (max 65504), then unscale in FP32.
        dw_alpha = (1.0 / n_chunks) if (run_dtype == torch.float16 and n_chunks > 1) else 1.0

        dx = torch.empty((M, D), device=x_2d.device, dtype=run_dtype) if need_dx else None
        dw1 = torch.empty_like(w1_run) if need_dw1 else None
        dw2 = torch.empty_like(w2_run) if need_dw2 else None

        need_dh = need_dx or need_dw1
        da_buf = (
            torch.empty((chunk_t, H_ff), device=x_2d.device, dtype=run_dtype)
            if need_dh
            else None
        )
        a_buf = (
            torch.empty((chunk_t, H_ff), device=x_2d.device, dtype=run_dtype)
            if need_dw2
            else None
        )
        recompute_fc1 = h_pre is None
        h_buf = (
            torch.empty((chunk_t, H_ff), device=x_2d.device, dtype=run_dtype)
            if recompute_fc1
            else None
        )
        w1_t = w1_run.t() if recompute_fc1 else None
        if recompute_fc1:
            _FUSED_MLP_STATS["fc1_recompute_hits"] += 1

        for start in range(0, M, chunk_t):
            end = min(start + chunk_t, M)
            m = end - start
            is_first = start == 0
            dout_c = dout_2d[start:end]
            if recompute_fc1:
                assert h_buf is not None and w1_t is not None
                h_c = h_buf[:m]
                torch.mm(x_2d[start:end], w1_t, out=h_c)
            else:
                h_c = h_pre[start:end]
            a_c = a_buf[:m] if a_buf is not None else None

            if need_dh:
                assert da_buf is not None
                da_c = da_buf[:m]
                torch.mm(dout_c, w2_run, out=da_c)
                _run_silu_bwd_recompute_a(h_c, da_c, a_c)
            elif a_c is not None:
                _run_silu_fwd(h_c, a_c)

            if dw2 is not None and a_c is not None:
                if is_first:
                    if dw_alpha == 1.0:
                        torch.mm(dout_c.t(), a_c, out=dw2)
                    else:
                        dw2.zero_()
                        dw2.addmm_(dout_c.t(), a_c, beta=0.0, alpha=dw_alpha)
                else:
                    dw2.addmm_(dout_c.t(), a_c, beta=1.0, alpha=dw_alpha)

            if need_dh:
                assert da_buf is not None
                dh_c = da_buf[:m]
                if dx is not None:
                    torch.mm(dh_c, w1_run, out=dx[start:end])
                if dw1 is not None:
                    x_c = x_2d[start:end]
                    if is_first:
                        if dw_alpha == 1.0:
                            torch.mm(dh_c.t(), x_c, out=dw1)
                        else:
                            dw1.zero_()
                            dw1.addmm_(dh_c.t(), x_c, beta=0.0, alpha=dw_alpha)
                    else:
                        dw1.addmm_(dh_c.t(), x_c, beta=1.0, alpha=dw_alpha)

        del da_buf, a_buf, h_buf

        if dx is not None:
            dx = dx.view(ctx.orig_shape)
            if dx.dtype != ctx.x_dtype:
                dx = dx.to(ctx.x_dtype)
        if dw1 is not None:
            if dw_alpha != 1.0:
                dw1 = (dw1.float() * float(n_chunks)).to(ctx.w1_dtype)
            elif dw1.dtype != ctx.w1_dtype:
                dw1 = dw1.to(ctx.w1_dtype)
        if dw2 is not None:
            if dw_alpha != 1.0:
                dw2 = (dw2.float() * float(n_chunks)).to(ctx.w2_dtype)
            elif dw2.dtype != ctx.w2_dtype:
                dw2 = dw2.to(ctx.w2_dtype)

        _FUSED_MLP_STATS["bwd_hits"] += 1
        return dx, dw1, dw2, None


def can_fuse_silu_mlp(mlp: nn.Module) -> bool:
    return (
        isinstance(mlp, nn.Sequential)
        and len(mlp) == 3
        and type(mlp[0]) is nn.Linear
        and mlp[0].bias is None
        and isinstance(mlp[1], nn.SiLU)
        and type(mlp[2]) is nn.Linear
        and mlp[2].bias is None
    )


def fused_silu_mlp(
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    *,
    recompute_fc1: bool = False,
) -> torch.Tensor:
    return FusedSiLUMLPFunc.apply(x, w1, w2, bool(recompute_fc1))
