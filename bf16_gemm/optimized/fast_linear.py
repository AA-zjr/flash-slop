from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd.function import once_differentiable

from .wgrad_runtime import (
    BF16_PARALLEL_WGRAD,
    ManualGradMixin,
    autocast_disabled,
    bias_grad,
    can_parallel_wgrad,
    resolve_gemm_dtype,
    rmsnorm_bwd_with_rsigma,
    rmsnorm_fwd_with_rsigma,
    rmsnorm_recompute_from_rsigma,
    wgrad_gemm,
    wgrad_stream,
)


class _FastBF16LinearFunc(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        inp: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        owner: FastBF16Linear,
    ) -> torch.Tensor:
        if inp.ndim == 0 or inp.shape[-1] != owner.in_features:
            raise RuntimeError(
                f"Expected input with last dim {owner.in_features}, got shape {tuple(inp.shape)}"
            )
        input_shape = inp.shape
        gemm_dtype = resolve_gemm_dtype(inp)
        x = inp.reshape(-1, owner.in_features).to(gemm_dtype).contiguous()
        w = weight if weight.dtype == gemm_dtype else weight.to(gemm_dtype)
        b = None if bias is None else (bias if bias.dtype == gemm_dtype else bias.to(gemm_dtype))
        out = F.linear(x, w, b)
        ctx.owner = owner
        ctx.input_shape = input_shape
        ctx.gemm_dtype = gemm_dtype
        ctx.input_dtype = inp.dtype
        ctx.save_for_backward(x if ctx.needs_input_grad[1] else None, weight, bias)
        return out.reshape(*input_shape[:-1], owner.out_features)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: torch.Tensor):
        owner: FastBF16Linear = ctx.owner
        x, weight, bias = ctx.saved_tensors
        need_dx = ctx.needs_input_grad[0]
        need_dw = ctx.needs_input_grad[1]
        need_db = (bias is not None) and ctx.needs_input_grad[2]
        need_wgrad = need_dw or need_db
        if not (need_dx or need_wgrad):
            return None, None, None, None

        with autocast_disabled(grad_output.device):
            gemm_dtype = ctx.gemm_dtype
            dy = grad_output.reshape(-1, owner.out_features).to(gemm_dtype).contiguous()
            manual = owner.manual_grad_accumulation
            direct_accum = manual and owner.direct_wgrad_accum
            wgrad_out = (
                owner.get_grad_accumulator("weight", weight)
                if (direct_accum and need_dw)
                else None
            )
            overwrite_w = owner.needs_overwrite("weight") if (direct_accum and need_dw) else True

            use_pw = need_dx and need_wgrad and can_parallel_wgrad(dy.device, owner.parallel_wgrad)
            dw = None
            db = None
            dx_2d = None
            if use_pw:
                main_stream = torch.cuda.current_stream(dy.device)
                wg_stream = wgrad_stream(dy.device, 0)
                wg_stream.wait_stream(main_stream)
                dy.record_stream(wg_stream)
                if x is not None:
                    x.record_stream(wg_stream)
                if wgrad_out is not None:
                    wgrad_out.record_stream(wg_stream)
                try:
                    with torch.cuda.stream(wg_stream):
                        if need_dw:
                            dw = wgrad_gemm(
                                dy, x, out=wgrad_out, accumulate=direct_accum and not overwrite_w
                            )
                        if need_db:
                            db = bias_grad(dy)
                    w_mat = weight if weight.dtype == gemm_dtype else weight.to(gemm_dtype)
                    dx_2d = torch.mm(dy, w_mat)
                finally:
                    main_stream.wait_stream(wg_stream)
                    if dw is not None and not direct_accum:
                        dw.record_stream(main_stream)
                    if db is not None:
                        db.record_stream(main_stream)
            else:
                if need_dx:
                    w_mat = weight if weight.dtype == gemm_dtype else weight.to(gemm_dtype)
                    dx_2d = torch.mm(dy, w_mat)
                if need_dw:
                    dw = wgrad_gemm(
                        dy, x, out=wgrad_out, accumulate=direct_accum and not overwrite_w
                    )
                if need_db:
                    db = bias_grad(dy)

            dx_out = (
                dx_2d.reshape(ctx.input_shape).to(ctx.input_dtype)
                if dx_2d is not None
                else None
            )
            if manual:
                if need_dw:
                    if direct_accum:
                        owner.mark_grad_written("weight")
                    else:
                        owner.accumulate_grad("weight", weight, dw)
                if need_db:
                    owner.accumulate_grad("bias", bias, db)
                return dx_out, None, None, None

            dw_out = dw.to(weight.dtype) if dw is not None else None
            db_out = db.to(bias.dtype) if db is not None else None
            return dx_out, dw_out, db_out, None


class FastBF16Linear(nn.Module, ManualGradMixin):
    is_fast_bf16_linear = True

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        device=None,
        dtype=None,
        *,
        parallel_wgrad: bool | None = None,
        manual_grad_accumulation: bool | None = None,
        direct_wgrad_accum: bool | None = None,
        grad_accum_dtype: str | torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.parallel_wgrad = BF16_PARALLEL_WGRAD if parallel_wgrad is None else bool(parallel_wgrad)
        self._init_manual_grad(
            manual_grad_accumulation=manual_grad_accumulation,
            direct_wgrad_accum=direct_wgrad_accum,
            grad_accum_dtype=grad_accum_dtype,
        )
        factory = {"device": device, "dtype": dtype}
        self.weight = nn.Parameter(torch.empty((self.out_features, self.in_features), **factory))
        if bias:
            self.bias = nn.Parameter(torch.empty(self.out_features, **factory))
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1.0 / math.sqrt(fan_in) if fan_in > 0 else 0.0
            nn.init.uniform_(self.bias, -bound, bound)

    def _manual_grad_params(self) -> dict[str, nn.Parameter]:
        params: dict[str, nn.Parameter] = {}
        if self.weight.requires_grad:
            params["weight"] = self.weight
        if self.bias is not None and self.bias.requires_grad:
            params["bias"] = self.bias
        return params

    @torch.no_grad()
    def copy_from(self, linear: nn.Linear) -> None:
        if tuple(linear.weight.shape) != (self.out_features, self.in_features):
            raise RuntimeError(
                f"FastBF16Linear shape mismatch: expected {(self.out_features, self.in_features)}, "
                f"got {tuple(linear.weight.shape)}"
            )
        if (linear.bias is None) != (self.bias is None):
            raise RuntimeError("FastBF16Linear bias presence mismatch in copy_from")
        self.weight.copy_(linear.weight)
        self.weight.requires_grad_(linear.weight.requires_grad)
        if self.bias is not None and linear.bias is not None:
            self.bias.copy_(linear.bias)
            self.bias.requires_grad_(linear.bias.requires_grad)
        self.train(linear.training)

    @torch._dynamo.disable
    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        return _FastBF16LinearFunc.apply(inp, self.weight, self.bias, self)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, parallel_wgrad={self.parallel_wgrad}, "
            f"manual_grad_accum={self.manual_grad_accumulation}"
        )


class _FastBF16RMSNormLinearFunc(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        inp: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        gamma: torch.Tensor,
        owner: FastBF16RMSNormLinear,
    ) -> torch.Tensor:
        if inp.ndim == 0 or inp.shape[-1] != owner.in_features:
            raise RuntimeError(
                f"Expected input with last dim {owner.in_features}, got shape {tuple(inp.shape)}"
            )
        input_shape = inp.shape
        x = inp.reshape(-1, owner.in_features).contiguous()
        gemm_dtype = resolve_gemm_dtype(x)
        normed, rsigma = rmsnorm_fwd_with_rsigma(x, gamma, owner.eps)
        normed_g = normed if normed.dtype == gemm_dtype else normed.to(gemm_dtype)
        w = weight if weight.dtype == gemm_dtype else weight.to(gemm_dtype)
        b = None if bias is None else (bias if bias.dtype == gemm_dtype else bias.to(gemm_dtype))
        out = F.linear(normed_g, w, b)
        ctx.owner = owner
        ctx.input_shape = input_shape
        ctx.gemm_dtype = gemm_dtype
        # Omit normed from saved_tensors; backward recomputes it from rsigma.
        ctx.save_for_backward(x, weight, bias, gamma, rsigma)
        return out.reshape(*input_shape[:-1], owner.out_features)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: torch.Tensor):
        owner: FastBF16RMSNormLinear = ctx.owner
        x, weight, bias, gamma, rsigma = ctx.saved_tensors
        need_dx = ctx.needs_input_grad[0]
        need_dw = ctx.needs_input_grad[1]
        need_db = (bias is not None) and ctx.needs_input_grad[2]
        need_dg = ctx.needs_input_grad[3]
        need_norm_bwd = need_dx or need_dg
        need_wgrad = need_dw or need_db
        if not (need_norm_bwd or need_wgrad):
            return None, None, None, None, None

        with autocast_disabled(grad_output.device):
            gemm_dtype = ctx.gemm_dtype
            dy = grad_output.reshape(-1, owner.out_features).to(gemm_dtype).contiguous()
            normed_g = (
                rmsnorm_recompute_from_rsigma(x, gamma, rsigma, out_dtype=gemm_dtype)
                if need_dw
                else None
            )

            manual = owner.manual_grad_accumulation
            direct_accum = manual and owner.direct_wgrad_accum
            wgrad_out = (
                owner.get_grad_accumulator("weight", weight)
                if (direct_accum and need_dw)
                else None
            )
            overwrite_w = owner.needs_overwrite("weight") if (direct_accum and need_dw) else True

            use_pw = need_norm_bwd and need_wgrad and can_parallel_wgrad(dy.device, owner.parallel_wgrad)
            dw = None
            db = None
            dx_2d = None
            d_gamma = None
            if use_pw:
                main_stream = torch.cuda.current_stream(dy.device)
                wg_stream = wgrad_stream(dy.device, 0)
                wg_stream.wait_stream(main_stream)
                dy.record_stream(wg_stream)
                if normed_g is not None:
                    normed_g.record_stream(wg_stream)
                if wgrad_out is not None:
                    wgrad_out.record_stream(wg_stream)
                try:
                    with torch.cuda.stream(wg_stream):
                        if need_dw:
                            dw = wgrad_gemm(
                                dy,
                                normed_g,
                                out=wgrad_out,
                                accumulate=direct_accum and not overwrite_w,
                            )
                        if need_db:
                            db = bias_grad(dy)
                    w_mat = weight if weight.dtype == gemm_dtype else weight.to(gemm_dtype)
                    d_norm = torch.mm(dy, w_mat)
                    dx_2d, d_gamma = rmsnorm_bwd_with_rsigma(d_norm.to(x.dtype), x, gamma, rsigma)
                finally:
                    main_stream.wait_stream(wg_stream)
                    if dw is not None and not direct_accum:
                        dw.record_stream(main_stream)
                    if db is not None:
                        db.record_stream(main_stream)
            else:
                if need_norm_bwd:
                    w_mat = weight if weight.dtype == gemm_dtype else weight.to(gemm_dtype)
                    d_norm = torch.mm(dy, w_mat)
                    dx_2d, d_gamma = rmsnorm_bwd_with_rsigma(d_norm.to(x.dtype), x, gamma, rsigma)
                if need_dw:
                    dw = wgrad_gemm(
                        dy, normed_g, out=wgrad_out, accumulate=direct_accum and not overwrite_w
                    )
                if need_db:
                    db = bias_grad(dy)

            dx_out = dx_2d.reshape(ctx.input_shape) if (need_dx and dx_2d is not None) else None
            if manual:
                if need_dg and d_gamma is not None:
                    owner.accumulate_grad("layer_norm_weight", gamma, d_gamma)
                if need_dw:
                    if direct_accum:
                        owner.mark_grad_written("weight")
                    else:
                        owner.accumulate_grad("weight", weight, dw)
                if need_db:
                    owner.accumulate_grad("bias", bias, db)
                return dx_out, None, None, None, None

            dw_out = dw.to(weight.dtype) if dw is not None else None
            db_out = db.to(bias.dtype) if db is not None else None
            dg_out = d_gamma.to(gamma.dtype) if (need_dg and d_gamma is not None) else None
            return dx_out, dw_out, db_out, dg_out, None


class FastBF16RMSNormLinear(nn.Module, ManualGradMixin):
    is_fused_norm_linear = True
    is_fast_bf16_linear = True

    def __init__(
        self,
        in_features: int,
        out_features: int,
        eps: float = 1e-5,
        bias: bool = False,
        device=None,
        dtype=None,
        *,
        parallel_wgrad: bool | None = None,
        manual_grad_accumulation: bool | None = None,
        direct_wgrad_accum: bool | None = None,
        grad_accum_dtype: str | torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.eps = float(eps)
        self.parallel_wgrad = BF16_PARALLEL_WGRAD if parallel_wgrad is None else bool(parallel_wgrad)
        self._init_manual_grad(
            manual_grad_accumulation=manual_grad_accumulation,
            direct_wgrad_accum=direct_wgrad_accum,
            grad_accum_dtype=grad_accum_dtype,
        )
        factory = {"device": device, "dtype": dtype}
        self.layer_norm_weight = nn.Parameter(torch.empty(self.in_features, **factory))
        self.weight = nn.Parameter(torch.empty((self.out_features, self.in_features), **factory))
        if bias:
            self.bias = nn.Parameter(torch.empty(self.out_features, **factory))
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.ones_(self.layer_norm_weight)
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1.0 / math.sqrt(fan_in) if fan_in > 0 else 0.0
            nn.init.uniform_(self.bias, -bound, bound)

    @torch.no_grad()
    def reset_fused_parameters(self, std: float) -> None:
        self.layer_norm_weight.fill_(1.0)
        nn.init.normal_(self.weight, mean=0.0, std=float(std))
        if self.bias is not None:
            self.bias.zero_()

    @torch.no_grad()
    def copy_from_reference(self, norm: nn.Module, linear: nn.Linear) -> None:
        if tuple(norm.weight.shape) != (self.in_features,):
            raise RuntimeError(
                f"FastBF16RMSNormLinear norm weight shape mismatch: expected {(self.in_features,)}, "
                f"got {tuple(norm.weight.shape)}"
            )
        if tuple(linear.weight.shape) != (self.out_features, self.in_features):
            raise RuntimeError(
                f"FastBF16RMSNormLinear weight shape mismatch: expected {(self.out_features, self.in_features)}, "
                f"got {tuple(linear.weight.shape)}"
            )
        if (self.bias is None) != (linear.bias is None):
            raise RuntimeError("FastBF16RMSNormLinear bias presence mismatch in copy_from_reference")
        self.layer_norm_weight.copy_(norm.weight)
        self.layer_norm_weight.requires_grad_(norm.weight.requires_grad)
        self.weight.copy_(linear.weight)
        self.weight.requires_grad_(linear.weight.requires_grad)
        if self.bias is not None and linear.bias is not None:
            self.bias.copy_(linear.bias)
            self.bias.requires_grad_(linear.bias.requires_grad)
        self.train(linear.training)

    def _manual_grad_params(self) -> dict[str, nn.Parameter]:
        params: dict[str, nn.Parameter] = {}
        if self.layer_norm_weight.requires_grad:
            params["layer_norm_weight"] = self.layer_norm_weight
        if self.weight.requires_grad:
            params["weight"] = self.weight
        if self.bias is not None and self.bias.requires_grad:
            params["bias"] = self.bias
        return params

    @torch._dynamo.disable
    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        return _FastBF16RMSNormLinearFunc.apply(
            inp,
            self.weight,
            self.bias,
            self.layer_norm_weight,
            self,
        )

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"eps={self.eps}, bias={self.bias is not None}, "
            f"parallel_wgrad={self.parallel_wgrad}, manual_grad_accum={self.manual_grad_accumulation}"
        )
