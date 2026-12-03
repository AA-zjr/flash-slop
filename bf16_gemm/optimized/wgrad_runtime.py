from __future__ import annotations

import contextlib
import os
from typing import Any

import torch
from torch import nn

try:
    import triton
    import triton.language as tl
except Exception:
    triton = None
    tl = None

BF16_PARALLEL_WGRAD = os.environ.get("BF16_PARALLEL_WGRAD", "1") == "1"
BF16_WGRAD_LANES = int(os.environ.get("BF16_WGRAD_LANES", "2"))
if BF16_WGRAD_LANES not in (1, 2):
    raise RuntimeError(f"BF16_WGRAD_LANES must be 1 or 2, got {BF16_WGRAD_LANES}")
BF16_MANUAL_GRAD_ACCUM = os.environ.get("BF16_MANUAL_GRAD_ACCUM", "0") == "1"
BF16_DIRECT_WGRAD_ACCUM = os.environ.get("BF16_DIRECT_WGRAD_ACCUM", "1") == "1"
BF16_GRAD_ACCUM_DTYPE = os.environ.get("BF16_GRAD_ACCUM_DTYPE", "param").strip().lower()

_GRAD_ACCUM_DTYPE_MAP: dict[str, torch.dtype | None] = {
    "param": None,
    "fp32": torch.float32,
    "float32": torch.float32,
    "bf16": torch.bfloat16,
    "bfloat16": torch.bfloat16,
}

_TRITON_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_OOM_ERRORS: tuple[type[BaseException], ...] = tuple(
    dict.fromkeys(
        err
        for err in (
            getattr(torch, "OutOfMemoryError", None),
            getattr(torch.cuda, "OutOfMemoryError", None),
        )
        if isinstance(err, type) and issubclass(err, BaseException)
    )
)


def resolve_grad_accum_dtype(spec: str | torch.dtype | None = None) -> torch.dtype | None:
    if spec is None:
        spec = BF16_GRAD_ACCUM_DTYPE
    if isinstance(spec, torch.dtype):
        return spec
    if isinstance(spec, str):
        key = spec.strip().lower()
        if key in _GRAD_ACCUM_DTYPE_MAP:
            return _GRAD_ACCUM_DTYPE_MAP[key]
    raise RuntimeError(
        f"Invalid BF16_GRAD_ACCUM_DTYPE={spec!r}; expected 'param', 'fp32', or 'bf16'"
    )


resolve_grad_accum_dtype(BF16_GRAD_ACCUM_DTYPE)

_WGRAD_STREAMS: dict[tuple[int, int], torch.cuda.Stream] = {}
_TEX_PROBED = False
_TEX_MOD: Any = None
_TE_DTYPE: Any = None
_TEX_RMSNORM_OK = False


def resolve_gemm_dtype(x: torch.Tensor) -> torch.dtype:
    if not x.is_cuda:
        return x.dtype
    try:
        enabled = torch.is_autocast_enabled("cuda")
    except TypeError:
        enabled = torch.is_autocast_enabled()
    if not enabled:
        return x.dtype
    if hasattr(torch, "get_autocast_dtype"):
        return torch.get_autocast_dtype("cuda")
    return torch.get_autocast_gpu_dtype()


def bias_grad(dy: torch.Tensor) -> torch.Tensor:
    sum_dtype = torch.float32 if dy.dtype in (torch.bfloat16, torch.float16) else dy.dtype
    return dy.sum(dim=0, dtype=sum_dtype)


def autocast_disabled(device: torch.device):
    if device.type in ("cuda", "cpu"):
        return torch.amp.autocast(device.type, enabled=False)
    return contextlib.nullcontext()


def can_parallel_wgrad(device: torch.device, enabled: bool = True) -> bool:
    if not enabled or device.type != "cuda":
        return False
    with torch.cuda.device(device):
        return not torch.cuda.is_current_stream_capturing()


def wgrad_stream(device: torch.device, lane: int = 0) -> torch.cuda.Stream:
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (int(dev_idx), int(lane) % BF16_WGRAD_LANES)
    stream = _WGRAD_STREAMS.get(key)
    if stream is None:
        stream = torch.cuda.Stream(device=dev_idx)
        _WGRAD_STREAMS[key] = stream
    return stream


def mlp_wgrad_lanes() -> tuple[int, int]:
    return (0, 1 if BF16_WGRAD_LANES >= 2 else 0)


def wgrad_gemm(
    dy: torch.Tensor,
    x: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    accumulate: bool = False,
) -> torch.Tensor:
    with autocast_disabled(dy.device):
        if x.dtype != dy.dtype:
            x = x.to(dy.dtype)
        if out is not None and out.dtype == dy.dtype and out.is_contiguous():
            if accumulate:
                return out.addmm_(dy.T, x)
            return torch.mm(dy.T, x, out=out)
        dw = torch.mm(dy.T, x)
        if out is not None:
            if accumulate:
                out.add_(dw)
            else:
                out.copy_(dw)
            return out
        return dw


def _get_tex_rmsnorm():
    global _TEX_PROBED, _TEX_MOD, _TE_DTYPE, _TEX_RMSNORM_OK
    if not _TEX_PROBED:
        _TEX_PROBED = True
        try:
            from . import te_backend

            if te_backend.USE_TE:
                import transformer_engine_torch as tex
                from transformer_engine.pytorch.constants import TE_DType

                if hasattr(tex, "rmsnorm_fwd") and hasattr(tex, "rmsnorm_bwd"):
                    _TEX_MOD = tex
                    _TE_DTYPE = TE_DType
                    _TEX_RMSNORM_OK = True
        except Exception:
            _TEX_RMSNORM_OK = False
    return (_TEX_MOD, _TE_DTYPE) if _TEX_RMSNORM_OK else (None, None)


def rmsnorm_fwd_with_rsigma(
    x2d: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    global _TEX_RMSNORM_OK
    if (
        x2d.is_cuda
        and weight.device == x2d.device
        and x2d.numel() > 0
        and x2d.dtype in (torch.bfloat16, torch.float16)
    ):
        tex, te_dtype = _get_tex_rmsnorm()
        if tex is not None:
            try:
                with torch.cuda.device(x2d.device):
                    x_c = x2d.contiguous()
                    gamma = weight.to(x_c.dtype).contiguous()
                    out, _, rsigma = tex.rmsnorm_fwd(
                        x_c, gamma, float(eps), None, None, te_dtype[x_c.dtype], 0, False
                    )
                if isinstance(out, torch.Tensor) and isinstance(rsigma, torch.Tensor):
                    return out, rsigma.reshape(-1)
            except _OOM_ERRORS:
                raise
            except (TypeError, ValueError, AttributeError):
                _TEX_RMSNORM_OK = False
            except RuntimeError:
                pass
    acc_dtype = torch.float64 if x2d.dtype == torch.float64 else torch.float32
    x_f = x2d.to(acc_dtype)
    rsigma = torch.rsqrt(x_f.pow(2).mean(-1) + float(eps))
    normed = (x_f * rsigma[:, None] * weight.to(acc_dtype)).to(x2d.dtype)
    return normed, rsigma


if triton is not None:

    @triton.jit
    def _rmsnorm_recompute_kernel(x_ptr, w_ptr, r_ptr, out_ptr, D, BLOCK: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        col = tl.program_id(1).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        mask = col < D
        offs = row * D + col
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        w = tl.load(w_ptr + col, mask=mask, other=0.0)
        r = tl.load(r_ptr + row).to(tl.float32)
        y = (x.to(tl.float32) * r) * w.to(tl.float32)
        tl.store(out_ptr + offs, y.to(out_ptr.dtype.element_ty), mask=mask)

else:
    _rmsnorm_recompute_kernel = None


def rmsnorm_recompute_from_rsigma(
    x2d: torch.Tensor,
    weight: torch.Tensor,
    rsigma: torch.Tensor,
    *,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    target_dtype = out_dtype or x2d.dtype
    if x2d.numel() == 0:
        return torch.empty(x2d.shape, device=x2d.device, dtype=target_dtype)
    if (
        triton is not None
        and x2d.is_cuda
        and weight.device == x2d.device
        and rsigma.device == x2d.device
        and x2d.dtype in _TRITON_DTYPES
        and weight.dtype in _TRITON_DTYPES
        and rsigma.dtype in _TRITON_DTYPES
        and target_dtype in _TRITON_DTYPES
    ):
        x_c = x2d.contiguous()
        w_c = weight.contiguous()
        r_c = rsigma.reshape(-1).contiguous()
        m, d = x_c.shape
        out = torch.empty((m, d), device=x_c.device, dtype=target_dtype)
        block = min(1024, max(64, triton.next_power_of_2(d)))
        with torch.cuda.device(x_c.device):
            _rmsnorm_recompute_kernel[(m, triton.cdiv(d, block))](
                x_c, w_c, r_c, out, d, BLOCK=block, num_warps=4
            )
        return out
    acc_dtype = (
        torch.float64 if (x2d.dtype == torch.float64 or target_dtype == torch.float64) else torch.float32
    )
    return (
        (x2d.to(acc_dtype) * rsigma.to(acc_dtype).reshape(-1, 1)) * weight.to(acc_dtype)
    ).to(target_dtype)


def rmsnorm_bwd_with_rsigma(
    d_norm: torch.Tensor,
    x2d: torch.Tensor,
    weight: torch.Tensor,
    rsigma: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    global _TEX_RMSNORM_OK
    if (
        x2d.is_cuda
        and d_norm.device == x2d.device
        and weight.device == x2d.device
        and rsigma.device == x2d.device
        and x2d.numel() > 0
        and x2d.dtype in (torch.bfloat16, torch.float16)
    ):
        tex, _ = _get_tex_rmsnorm()
        if tex is not None:
            try:
                with torch.cuda.device(x2d.device):
                    dx, dw = tex.rmsnorm_bwd(
                        d_norm.to(x2d.dtype).contiguous(),
                        x2d.contiguous(),
                        rsigma.float().reshape(-1).contiguous(),
                        weight.to(x2d.dtype).contiguous(),
                        0,
                        False,
                    )
                return dx, dw.to(weight.dtype)
            except _OOM_ERRORS:
                raise
            except (TypeError, ValueError, AttributeError):
                _TEX_RMSNORM_OK = False
            except RuntimeError:
                pass
    acc_dtype = torch.float64 if x2d.dtype == torch.float64 else torch.float32
    x_f = x2d.to(acc_dtype)
    d_f = d_norm.to(acc_dtype)
    r = rsigma.to(acc_dtype).reshape(-1, 1)
    gn = d_f * weight.to(acc_dtype)
    dot = (gn * x_f).sum(-1, keepdim=True)
    dx = (r * gn - x_f * (r * r * r) * (dot / x2d.shape[-1])).to(x2d.dtype)
    dw = (d_f * x_f * r).sum(0).to(weight.dtype)
    return dx, dw


class ManualGradMixin:
    def _init_manual_grad(
        self,
        *,
        manual_grad_accumulation: bool | None = None,
        direct_wgrad_accum: bool | None = None,
        grad_accum_dtype: str | torch.dtype | None = None,
    ) -> None:
        self.manual_grad_accumulation = (
            BF16_MANUAL_GRAD_ACCUM
            if manual_grad_accumulation is None
            else bool(manual_grad_accumulation)
        )
        self.direct_wgrad_accum = (
            BF16_DIRECT_WGRAD_ACCUM
            if direct_wgrad_accum is None
            else bool(direct_wgrad_accum)
        )
        self.grad_accum_dtype = resolve_grad_accum_dtype(grad_accum_dtype)
        self._grad_accum: dict[str, torch.Tensor] = {}
        self._grad_written: set[str] = set()

    def _manual_grad_params(self) -> dict[str, nn.Parameter]:
        return {}

    def needs_overwrite(self, name: str) -> bool:
        return name not in self._grad_written

    def mark_grad_written(self, name: str) -> None:
        self._grad_written.add(name)

    def get_grad_accumulator(self, name: str, param: torch.nn.Parameter) -> torch.Tensor:
        dtype = self.grad_accum_dtype or param.dtype
        acc = self._grad_accum.get(name)
        if acc is None or acc.shape != param.shape or acc.device != param.device or acc.dtype != dtype:
            acc = torch.empty(param.shape, device=param.device, dtype=dtype)
            self._grad_accum[name] = acc
            self._grad_written.discard(name)
        return acc

    @torch.no_grad()
    def accumulate_grad(
        self,
        name: str,
        param: torch.nn.Parameter,
        grad: torch.Tensor,
        *,
        overwrite: bool | None = None,
    ) -> None:
        acc = self.get_grad_accumulator(name, param)
        use_overwrite = self.needs_overwrite(name) if overwrite is None else bool(overwrite)
        if use_overwrite:
            acc.copy_(grad)
        else:
            acc.add_(grad)
        self.mark_grad_written(name)

    @torch.no_grad()
    def materialize_accumulated_grads(self) -> None:
        if not self.manual_grad_accumulation:
            return
        params = {
            name: param
            for name, param in self._manual_grad_params().items()
            if param.requires_grad
        }
        if not params:
            return
        missing = [
            name
            for name in params
            if name not in self._grad_written or self._grad_accum.get(name) is None
        ]
        if missing:
            raise RuntimeError(
                f"Missing BF16 accumulated gradients for {type(self).__name__}: {missing}"
            )
        for name, param in params.items():
            acc = self._grad_accum[name]
            param.grad = acc if acc.dtype == param.dtype else acc.to(param.dtype)

    @torch.no_grad()
    def reset_accumulated_grads(self) -> None:
        self._grad_written.clear()

    @torch.no_grad()
    def snapshot_capture_state(self) -> dict[str, Any]:
        return {
            "grad_accum": {k: v.detach().clone() for k, v in self._grad_accum.items()},
            "grad_written": sorted(self._grad_written),
        }

    @torch.no_grad()
    def restore_capture_state(self, state: dict[str, Any]) -> None:
        saved = state.get("grad_accum", {})
        # Mutate buffers in-place so captured CUDA Graph addresses stay valid.
        for name, buf in list(self._grad_accum.items()):
            if name in saved:
                src = saved[name]
                if buf.shape == src.shape and buf.device == src.device and buf.dtype == src.dtype:
                    buf.copy_(src)
                else:
                    self._grad_accum[name] = src.detach().clone()
            else:
                buf.zero_()
        for name, src in saved.items():
            if name not in self._grad_accum:
                self._grad_accum[name] = src.detach().clone()
        self._grad_written = set(state["grad_written"])


def materialize_bf16_accumulated_grads(model: nn.Module) -> int:
    count = 0
    for module in model.modules():
        if isinstance(module, ManualGradMixin) and module.manual_grad_accumulation:
            module.materialize_accumulated_grads()
            count += 1
    return count


def reset_bf16_accumulated_grads(model: nn.Module) -> int:
    count = 0
    for module in model.modules():
        if isinstance(module, ManualGradMixin) and module.manual_grad_accumulation:
            module.reset_accumulated_grads()
            count += 1
    return count


def snapshot_bf16_capture_state(model: nn.Module) -> dict[str, dict[str, Any]]:
    return {
        name: module.snapshot_capture_state()
        for name, module in model.named_modules()
        if isinstance(module, ManualGradMixin)
    }


def restore_bf16_capture_state(model: nn.Module, state: dict[str, dict[str, Any]]) -> None:
    for name, module in model.named_modules():
        if isinstance(module, ManualGradMixin) and name in state:
            module.restore_capture_state(state[name])
