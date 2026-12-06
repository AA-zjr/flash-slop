"""Newton-Schulz quintic orthogonalization (single-matrix and batched) + fused Triton Muon kernels."""

from __future__ import annotations

import os
from typing import Any

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
    _TRITON_IMPORT_ERROR: str | None = None
except Exception as _exc:  # pragma: no cover - CPU-only hosts without Triton
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False
    _TRITON_IMPORT_ERROR = repr(_exc)

MUON_COMPILE = os.environ.get("MUON_COMPILE", "1") == "1"
MUON_COMPILE_FULLGRAPH = os.environ.get("MUON_COMPILE_FULLGRAPH", "1") == "1"
MUON_COMPILE_DYNAMIC = os.environ.get("MUON_COMPILE_DYNAMIC", "0") == "1"
MUON_COMPILE_MAX_AUTOTUNE = (
    os.environ.get(
        "MUON_COMPILE_MAX_AUTOTUNE",
        os.environ.get("TORCH_COMPILE_MAX_AUTOTUNE", "1"),
    )
    == "1"
)
MUON_COMPILE_COORDINATE_DESCENT = (
    os.environ.get(
        "MUON_COMPILE_COORDINATE_DESCENT",
        os.environ.get("TORCH_COMPILE_COORDINATE_DESCENT", "1"),
    )
    == "1"
)
MUON_COMPILE_RECOMPILE_LIMIT = int(os.environ.get("MUON_COMPILE_RECOMPILE_LIMIT", "256"))
MUON_NS_DTYPE = os.environ.get("MUON_NS_DTYPE", "bf16").lower()
if MUON_NS_DTYPE not in ("tf32", "bf16", "bfloat16", "fp16", "float16", "fp32", "float32"):
    raise RuntimeError("MUON_NS_DTYPE must be one of: tf32, bf16, fp16, fp32")
if MUON_NS_DTYPE == "tf32":
    torch.set_float32_matmul_precision("high")
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    except Exception:
        pass
if MUON_COMPILE and hasattr(torch, "_dynamo"):
    try:
        torch._dynamo.config.recompile_limit = max(
            int(torch._dynamo.config.recompile_limit),
            MUON_COMPILE_RECOMPILE_LIMIT,
        )
        if hasattr(torch._dynamo.config, "accumulated_recompile_limit"):
            torch._dynamo.config.accumulated_recompile_limit = max(
                int(torch._dynamo.config.accumulated_recompile_limit),
                MUON_COMPILE_RECOMPILE_LIMIT * 4,
            )
    except Exception:
        pass


_MUON_TRITON_STATS: dict[str, Any] = {
    "fused_step_2d_hits": 0,
    "fused_prep_hits": 0,
    "fused_update_hits": 0,
    "fallback_hits": 0,
    "last_fallback_reason": None,
}


def get_muon_triton_stats(reset: bool = False) -> dict[str, Any]:
    stats = dict(_MUON_TRITON_STATS)
    if reset:
        for k in list(_MUON_TRITON_STATS):
            _MUON_TRITON_STATS[k] = None if k == "last_fallback_reason" else 0
    return stats


def _record_muon_fallback(reason: str) -> None:
    _MUON_TRITON_STATS["fallback_hits"] += 1
    _MUON_TRITON_STATS["last_fallback_reason"] = reason
    if os.environ.get("MUON_REQUIRE_TRITON_FUSED", "0") == "1":
        raise RuntimeError(
            f"MUON_REQUIRE_TRITON_FUSED=1 but Triton Muon fast path bypassed: {reason}"
        )


def _muon_triton_enabled() -> bool:
    return os.environ.get("MUON_TRITON_FUSED", "1") == "1"


def _resolve_muon_ns_dtype() -> str:
    ns_dtype = os.environ.get("MUON_NS_DTYPE", MUON_NS_DTYPE).lower()
    if ns_dtype not in ("tf32", "bf16", "bfloat16", "fp16", "float16", "fp32", "float32"):
        raise RuntimeError(
            f"MUON_NS_DTYPE must be one of: tf32, bf16, fp16, fp32; got {ns_dtype!r}"
        )
    return ns_dtype


def _muon_ns_torch_dtype(device: torch.device) -> torch.dtype:
    if device.type != "cuda":
        return torch.float32
    ns_dtype = _resolve_muon_ns_dtype()
    if ns_dtype in ("bf16", "bfloat16"):
        return torch.bfloat16
    if ns_dtype in ("fp16", "float16"):
        return torch.float16
    return torch.float32


def _muon_ns_cast_input(G: torch.Tensor) -> torch.Tensor:
    target = _muon_ns_torch_dtype(G.device)
    return G if G.dtype == target else G.to(dtype=target)


if _HAS_TRITON:

    @triton.jit(do_not_specialize=["M", "N", "n_tiles_n", "momentum"])
    def _muon_momentum_nesterov_prep_2d_kernel(
        grad_ptr,
        buf_ptr,
        x_out_ptr,
        partial_sq_ptr,
        M,
        N,
        n_tiles_n,
        momentum,
        BM: tl.constexpr,
        BN: tl.constexpr,
        NESTEROV: tl.constexpr,
        TRANSPOSE: tl.constexpr,
    ):
        """Fused momentum update + optional Nesterov + cast + 2D coalesced transpose + CTA sqnorm."""
        pid = tl.program_id(0)
        tile_m = pid // n_tiles_n
        tile_n = pid % n_tiles_n
        offs_m = (tile_m * BM + tl.arange(0, BM)).to(tl.int64)
        offs_n = (tile_n * BN + tl.arange(0, BN)).to(tl.int64)
        mask_mn = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        idx_mn = offs_m[:, None] * N + offs_n[None, :]

        g = tl.load(grad_ptr + idx_mn, mask=mask_mn, other=0.0).to(tl.float32)
        b = tl.load(buf_ptr + idx_mn, mask=mask_mn, other=0.0).to(tl.float32)
        b_new = momentum * b + g
        tl.store(buf_ptr + idx_mn, b_new.to(buf_ptr.dtype.element_ty), mask=mask_mn)

        u = (g + momentum * b_new) if NESTEROV else b_new
        u_cast = u.to(x_out_ptr.dtype.element_ty)
        u_f = tl.where(mask_mn, u_cast.to(tl.float32), 0.0)
        sq = tl.sum(u_f * u_f)
        tl.store(partial_sq_ptr + pid, sq)

        if TRANSPOSE:
            # Coalesced write to [N, M] via register transpose
            idx_nm = offs_n[:, None] * M + offs_m[None, :]
            mask_nm = (offs_n[:, None] < N) & (offs_m[None, :] < M)
            tl.store(x_out_ptr + idx_nm, tl.trans(u_cast), mask=mask_nm)
        else:
            tl.store(x_out_ptr + idx_mn, u_cast, mask=mask_mn)

    @triton.jit(do_not_specialize=["M", "N", "n_tiles_n", "n_tiles_total"])
    def _muon_cast_transpose_sqnorm_3d_kernel(
        g_ptr,
        x_out_ptr,
        partial_sq_ptr,
        M,
        N,
        n_tiles_n,
        n_tiles_total,
        BM: tl.constexpr,
        BN: tl.constexpr,
        TRANSPOSE: tl.constexpr,
    ):
        """Fused cast + 2D coalesced transpose + CTA sqnorm for standalone [B, M, N] NS5."""
        pid = tl.program_id(0)
        b_idx = tl.program_id(1).to(tl.int64)
        tile_m = pid // n_tiles_n
        tile_n = pid % n_tiles_n
        offs_m = (tile_m * BM + tl.arange(0, BM)).to(tl.int64)
        offs_n = (tile_n * BN + tl.arange(0, BN)).to(tl.int64)
        mask_mn = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        mn = M.to(tl.int64) * N.to(tl.int64)
        base_b = b_idx * mn

        idx_mn = base_b + offs_m[:, None] * N + offs_n[None, :]
        g = tl.load(g_ptr + idx_mn, mask=mask_mn, other=0.0)
        u_cast = g.to(x_out_ptr.dtype.element_ty)
        u_f = tl.where(mask_mn, u_cast.to(tl.float32), 0.0)
        sq = tl.sum(u_f * u_f)
        tl.store(partial_sq_ptr + b_idx * n_tiles_total + pid, sq)

        if TRANSPOSE:
            idx_nm = base_b + offs_n[:, None] * M + offs_m[None, :]
            mask_nm = (offs_n[:, None] < N) & (offs_m[None, :] < M)
            tl.store(x_out_ptr + idx_nm, tl.trans(u_cast), mask=mask_nm)
        else:
            tl.store(x_out_ptr + idx_mn, u_cast, mask=mask_mn)

    @triton.jit(do_not_specialize=["n_partials", "eps"])
    def _muon_finalize_inv_norm_kernel(
        partial_sq_ptr,
        inv_norm_ptr,
        n_partials,
        eps,
        BLOCK: tl.constexpr,
    ):
        """1 CTA per batch item: sum partial sqnorms -> store 1 / (sqrt(sum) + eps)."""
        b_idx = tl.program_id(0).to(tl.int64)
        base = b_idx * n_partials
        acc = 0.0
        for off in range(0, n_partials, BLOCK):
            cols = off + tl.arange(0, BLOCK)
            vals = tl.load(partial_sq_ptr + base + cols, mask=cols < n_partials, other=0.0)
            acc += tl.sum(vals)
        inv = 1.0 / (tl.sqrt(acc) + eps)
        tl.store(inv_norm_ptr + b_idx, inv)

    @triton.jit(do_not_specialize=["numel"])
    def _muon_scale_inplace_3d_kernel(
        x_ptr,
        inv_norm_ptr,
        numel,
        BLOCK: tl.constexpr,
    ):
        """In-place vectorized X[b] *= inv_norm[b] (1 scalar load per CTA)."""
        pid = tl.program_id(0).to(tl.int64)
        b_idx = tl.program_id(1).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        mask = offs < numel
        inv = tl.load(inv_norm_ptr + b_idx).to(tl.float32)
        ptr = x_ptr + b_idx * numel + offs
        x = tl.load(ptr, mask=mask, other=0.0).to(tl.float32)
        tl.store(ptr, (x * inv).to(x_ptr.dtype.element_ty), mask=mask)

    @triton.jit(do_not_specialize=["M", "N", "n_tiles_n", "wd_mul", "step_alpha"])
    def _muon_param_update_2d_kernel(
        param_ptr,
        x_ns_ptr,
        M,
        N,
        n_tiles_n,
        wd_mul,
        step_alpha,
        BM: tl.constexpr,
        BN: tl.constexpr,
        TRANSPOSE: tl.constexpr,
        HAS_WD: tl.constexpr,
    ):
        """Coalesced 2D tiled parameter update: param = param * wd_mul + step_alpha * X_ns(^T)."""
        pid = tl.program_id(0)
        tile_m = pid // n_tiles_n
        tile_n = pid % n_tiles_n
        offs_m = (tile_m * BM + tl.arange(0, BM)).to(tl.int64)
        offs_n = (tile_n * BN + tl.arange(0, BN)).to(tl.int64)
        mask_mn = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        idx_mn = offs_m[:, None] * N + offs_n[None, :]

        if TRANSPOSE:
            # Read [BN, BM] from contiguous X_ns [N, M], transpose in registers to [BM, BN]
            idx_nm = offs_n[:, None] * M + offs_m[None, :]
            mask_nm = (offs_n[:, None] < N) & (offs_m[None, :] < M)
            u_t = tl.load(x_ns_ptr + idx_nm, mask=mask_nm, other=0.0).to(tl.float32)
            u = tl.trans(u_t)
        else:
            u = tl.load(x_ns_ptr + idx_mn, mask=mask_mn, other=0.0).to(tl.float32)

        p = tl.load(param_ptr + idx_mn, mask=mask_mn, other=0.0).to(tl.float32)
        if HAS_WD:
            p = p * wd_mul
        p_new = p + step_alpha * u
        tl.store(param_ptr + idx_mn, p_new.to(param_ptr.dtype.element_ty), mask=mask_mn)


def _triton_prepare_ns5_3d(
    G: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, bool] | None:
    """Fused cast + optional 2D coalesced transpose + Frobenius normalize for [B, M, N] on CUDA."""
    if not _muon_triton_enabled():
        _record_muon_fallback("env_disabled:MUON_TRITON_FUSED=0")
        return None
    if not (_HAS_TRITON and G.is_cuda and G.is_contiguous()):
        _record_muon_fallback(
            f"unsupported_tensor:triton={_HAS_TRITON},cuda={G.is_cuda},contig={G.is_contiguous()}"
        )
        return None
    B, M, N = G.shape
    if B <= 0 or M <= 0 or N <= 0:
        _record_muon_fallback(f"empty_shape:{tuple(G.shape)}")
        return None
    ns_dtype = _muon_ns_torch_dtype(G.device)
    transposed = M > N
    out_shape = (B, N, M) if transposed else (B, M, N)
    X = torch.empty(out_shape, device=G.device, dtype=ns_dtype)
    bm, bn = 64, 64
    nt_m = triton.cdiv(M, bm)
    nt_n = triton.cdiv(N, bn)
    n_tiles = nt_m * nt_n
    partial_sq = torch.empty((B, n_tiles), device=G.device, dtype=torch.float32)
    inv_norm = torch.empty((B,), device=G.device, dtype=torch.float32)
    with torch.cuda.device(G.device):
        _muon_cast_transpose_sqnorm_3d_kernel[(n_tiles, B)](
            G,
            X,
            partial_sq,
            M,
            N,
            nt_n,
            n_tiles,
            BM=bm,
            BN=bn,
            TRANSPOSE=transposed,
            num_warps=4,
        )
        _muon_finalize_inv_norm_kernel[(B,)](
            partial_sq,
            inv_norm,
            n_tiles,
            float(eps),
            BLOCK=1024,
            num_warps=4,
        )
        numel = M * N
        _muon_scale_inplace_3d_kernel[(triton.cdiv(numel, 1024), B)](
            X,
            inv_norm,
            numel,
            BLOCK=1024,
            num_warps=4,
        )
    _MUON_TRITON_STATS["fused_prep_hits"] += 1
    return X, transposed


def _run_ns5_iterations_2d(X: torch.Tensor, n_steps: int) -> torch.Tensor:
    """Run quintic Newton-Schulz iterations on a normalized 2D matrix X [r, c] (r <= c)."""
    a, b, c = 3.4445, -4.7750, 2.0315
    if n_steps > 0 and X.is_cuda:
        m = X.shape[0]
        A = torch.empty((m, m), device=X.device, dtype=X.dtype)
        B_mat = torch.empty((m, m), device=X.device, dtype=X.dtype)
        X_next = torch.empty_like(X)
        for _ in range(n_steps):
            torch.mm(X, X.T, out=A)
            torch.addmm(A, A, A, beta=b, alpha=c, out=B_mat)
            torch.addmm(X, B_mat, X, beta=a, alpha=1.0, out=X_next)
            X, X_next = X_next, X
    else:
        for _ in range(n_steps):
            A = X @ X.T
            B_mat = b * A + c * (A @ A)
            X = a * X + B_mat @ X
    return X


def _zeropower_via_newtonschulz5_impl(
    G: torch.Tensor, steps: int = 5, eps: float = 1e-7, out_dtype: torch.dtype | None = None
) -> torch.Tensor:
    """Approximate matrix orthogonalization used by Muon (2D input)."""
    target_dtype = G.dtype if out_dtype is None else out_dtype
    n_steps = int(steps)
    prepared = None
    if G.is_cuda and not (torch.compiler.is_compiling() if hasattr(torch, "compiler") else False):
        g_c = G if G.is_contiguous() else G.contiguous()
        prepared = _triton_prepare_ns5_3d(g_c.unsqueeze(0), eps)
    if prepared is not None:
        X_3d, transposed = prepared
        X = _run_ns5_iterations_2d(X_3d[0], n_steps)
    else:
        X = _muon_ns_cast_input(G)
        transposed = False
        if X.shape[0] > X.shape[1]:
            X = X.T
            transposed = True
        norm = X.float().norm()
        X = (X.float() / (norm + eps)).to(dtype=X.dtype).contiguous()
        X = _run_ns5_iterations_2d(X, n_steps)
    if transposed:
        X = X.T
    return X if X.dtype == target_dtype else X.to(dtype=target_dtype)


if MUON_COMPILE and hasattr(torch, "compile"):
    _zeropower_via_newtonschulz5_compiled = torch.compile(
        _zeropower_via_newtonschulz5_impl,
        backend="inductor",
        fullgraph=MUON_COMPILE_FULLGRAPH,
        dynamic=MUON_COMPILE_DYNAMIC,
        options={
            "max_autotune": MUON_COMPILE_MAX_AUTOTUNE,
            "shape_padding": True,
            "coordinate_descent_tuning": MUON_COMPILE_COORDINATE_DESCENT,
            "epilogue_fusion": True,
            # Optimizer.step is already outside the model CUDA graph. Capturing
            # per-parameter NS5 graphs here risks replay-lifetime surprises.
            "triton.cudagraphs": False,
        },
    )
else:
    _zeropower_via_newtonschulz5_compiled = None


def zeropower_via_newtonschulz5(
    G: torch.Tensor, steps: int = 5, eps: float = 1e-7, *, out_dtype: torch.dtype | None = None
) -> torch.Tensor:
    assert G.ndim == 2, f"Muon zeropower expects a 2D tensor, got {tuple(G.shape)}"
    if _zeropower_via_newtonschulz5_compiled is not None and G.is_cuda and not _muon_triton_enabled():
        return _zeropower_via_newtonschulz5_compiled(G, steps=steps, eps=eps, out_dtype=out_dtype)
    return _zeropower_via_newtonschulz5_impl(G, steps=steps, eps=eps, out_dtype=out_dtype)


def batched_zeropower_via_newtonschulz5(
    G: torch.Tensor,
    steps: int = 5,
    eps: float = 1e-7,
    *,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Batched equivalent of the frozen per-matrix NS5 implementation."""
    if G.ndim != 3:
        raise RuntimeError(f"R22 batched Muon expects [B,M,N], got {tuple(G.shape)}")
    if G.shape[0] == 1:
        return zeropower_via_newtonschulz5(G[0], steps=steps, eps=eps, out_dtype=out_dtype).unsqueeze(0)
    target_dtype = G.dtype if out_dtype is None else out_dtype
    n_steps = int(steps)
    prepared = None
    if G.is_cuda:
        g_c = G if G.is_contiguous() else G.contiguous()
        prepared = _triton_prepare_ns5_3d(g_c, eps)
    if prepared is not None:
        X, transposed = prepared
    else:
        X = _muon_ns_cast_input(G)
        transposed = False
        if X.shape[-2] > X.shape[-1]:
            X = X.transpose(-2, -1)
            transposed = True
        norm = torch.linalg.vector_norm(X.float(), dim=(-2, -1), keepdim=True)
        X = (X.float() / (norm + eps)).to(dtype=X.dtype).contiguous()
    a, b, c = 3.4445, -4.7750, 2.0315
    if n_steps > 0 and X.is_cuda:
        bsz, m, _ = X.shape
        A = torch.empty((bsz, m, m), device=X.device, dtype=X.dtype)
        B_mat = torch.empty((bsz, m, m), device=X.device, dtype=X.dtype)
        X_next = torch.empty_like(X)
        for _ in range(n_steps):
            torch.bmm(X, X.transpose(1, 2), out=A)
            torch.baddbmm(A, A, A, beta=b, alpha=c, out=B_mat)
            torch.baddbmm(X, B_mat, X, beta=a, alpha=1.0, out=X_next)
            X, X_next = X_next, X
    else:
        for _ in range(n_steps):
            A = torch.bmm(X, X.transpose(1, 2))
            B_mat = b * A + c * torch.bmm(A, A)
            X = a * X + torch.bmm(B_mat, X)
    if transposed:
        X = X.transpose(-2, -1)
    return X if X.dtype == target_dtype else X.to(dtype=target_dtype)


@torch.no_grad()
def fused_muon_step_2d(
    parameter: torch.Tensor,
    grad: torch.Tensor,
    momentum_buffer: torch.Tensor,
    *,
    lr: float,
    momentum: float,
    weight_decay: float = 0.0,
    nesterov: bool = True,
    steps: int = 5,
    eps: float = 1e-7,
) -> bool:
    """End-to-end fused 2D Muon update (Triton pre-NS5 + cuBLAS NS5 + Triton post-NS5 update).

    Replaces 7-8 pre-NS5 elementwise/copy/norm/transpose passes with 3 lightweight Triton
    launches and fuses optional weight decay + coalesced transposed parameter update after NS5.
    Updates ``momentum_buffer`` and ``parameter`` in-place. Returns True when Triton fast path ran.
    """
    if not _muon_triton_enabled():
        _record_muon_fallback("env_disabled:MUON_TRITON_FUSED=0")
        return False
    if not (
        _HAS_TRITON
        and parameter.is_cuda
        and grad.is_cuda
        and momentum_buffer.is_cuda
        and parameter.ndim == 2
        and grad.shape == parameter.shape
        and momentum_buffer.shape == parameter.shape
        and parameter.is_contiguous()
        and grad.is_contiguous()
        and momentum_buffer.is_contiguous()
    ):
        _record_muon_fallback(
            f"unsupported_step_2d:triton={_HAS_TRITON},cuda={parameter.is_cuda},"
            f"shape={tuple(parameter.shape)},contig=({parameter.is_contiguous()},{grad.is_contiguous()},{momentum_buffer.is_contiguous()})"
        )
        return False

    M, N = parameter.shape
    if M <= 0 or N <= 0:
        _record_muon_fallback(f"empty_shape:{tuple(parameter.shape)}")
        return False

    ns_dtype = _muon_ns_torch_dtype(parameter.device)
    transposed = M > N
    x_shape = (N, M) if transposed else (M, N)
    X = torch.empty(x_shape, device=parameter.device, dtype=ns_dtype)

    bm, bn = 64, 64
    nt_m = triton.cdiv(M, bm)
    nt_n = triton.cdiv(N, bn)
    n_tiles = nt_m * nt_n
    partial_sq = torch.empty((n_tiles,), device=parameter.device, dtype=torch.float32)
    inv_norm = torch.empty((1,), device=parameter.device, dtype=torch.float32)

    with torch.cuda.device(parameter.device):
        _muon_momentum_nesterov_prep_2d_kernel[(n_tiles,)](
            grad,
            momentum_buffer,
            X,
            partial_sq,
            M,
            N,
            nt_n,
            float(momentum),
            BM=bm,
            BN=bn,
            NESTEROV=bool(nesterov),
            TRANSPOSE=transposed,
            num_warps=4,
        )
        _muon_finalize_inv_norm_kernel[(1,)](
            partial_sq,
            inv_norm,
            n_tiles,
            float(eps),
            BLOCK=1024,
            num_warps=4,
        )
        numel = M * N
        _muon_scale_inplace_3d_kernel[(triton.cdiv(numel, 1024), 1)](
            X,
            inv_norm,
            numel,
            BLOCK=1024,
            num_warps=4,
        )

    X = _run_ns5_iterations_2d(X, int(steps))

    aspect = max(1.0, M / max(1, N)) ** 0.5
    step_alpha = -float(lr) * aspect
    has_wd = float(weight_decay) != 0.0
    wd_mul = 1.0 - float(lr) * float(weight_decay)

    with torch.cuda.device(parameter.device):
        _muon_param_update_2d_kernel[(n_tiles,)](
            parameter,
            X,
            M,
            N,
            nt_n,
            float(wd_mul),
            float(step_alpha),
            BM=bm,
            BN=bn,
            TRANSPOSE=transposed,
            HAS_WD=has_wd,
            num_warps=4,
        )

    _MUON_TRITON_STATS["fused_step_2d_hits"] += 1
    _MUON_TRITON_STATS["fused_prep_hits"] += 1
    _MUON_TRITON_STATS["fused_update_hits"] += 1
    return True
