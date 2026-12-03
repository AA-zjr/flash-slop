from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd.function import once_differentiable

from .triton_silu import fused_dsilu, fused_silu
from .wgrad_runtime import (
    BF16_PARALLEL_WGRAD,
    ManualGradMixin,
    autocast_disabled,
    bias_grad,
    can_parallel_wgrad,
    mlp_wgrad_lanes,
    resolve_gemm_dtype,
    rmsnorm_bwd_with_rsigma,
    rmsnorm_fwd_with_rsigma,
    rmsnorm_recompute_from_rsigma,
    wgrad_gemm,
    wgrad_stream,
)


def _flatten_mlp_input(inp: torch.Tensor, hidden_size: int) -> torch.Tensor:
    if inp.ndim == 0 or inp.shape[-1] != hidden_size:
        raise RuntimeError(f"Expected last dim {hidden_size}, got shape {tuple(inp.shape)}")
    return inp.reshape(-1, hidden_size).contiguous()


def _mlp_forward_2d(
    x2d: torch.Tensor,
    gamma: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor | None,
    w2: torch.Tensor,
    b2: torch.Tensor | None,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.dtype]:
    gemm_dtype = resolve_gemm_dtype(x2d)
    normed, rsigma = rmsnorm_fwd_with_rsigma(x2d, gamma, eps)
    normed_g = normed if normed.dtype == gemm_dtype else normed.to(gemm_dtype)
    w1_g = w1 if w1.dtype == gemm_dtype else w1.to(gemm_dtype)
    b1_g = None if b1 is None else (b1 if b1.dtype == gemm_dtype else b1.to(gemm_dtype))
    fc1 = F.linear(normed_g, w1_g, b1_g)
    act = fused_silu(fc1)
    w2_g = w2 if w2.dtype == gemm_dtype else w2.to(gemm_dtype)
    b2_g = None if b2 is None else (b2 if b2.dtype == gemm_dtype else b2.to(gemm_dtype))
    out = F.linear(act, w2_g, b2_g)
    return out, rsigma, gemm_dtype


class _FastBF16MLPFunc(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        inp: torch.Tensor,
        gamma: torch.Tensor,
        w1: torch.Tensor,
        b1: torch.Tensor | None,
        w2: torch.Tensor,
        b2: torch.Tensor | None,
        eps: float,
        owner: FastBF16RMSNormSiLUMLP | None,
        parallel_wgrad: bool,
    ) -> torch.Tensor:
        x = _flatten_mlp_input(inp, w1.shape[1])
        out, rsigma, gemm_dtype = _mlp_forward_2d(x, gamma, w1, b1, w2, b2, eps)
        # Retain only x, params, and rsigma; backward recomputes Norm + FC1 + SiLU.
        ctx.save_for_backward(x, gamma, w1, b1, w2, b2, rsigma)
        ctx.input_shape = tuple(inp.shape)
        ctx.gemm_dtype = gemm_dtype
        ctx.owner = owner
        ctx.parallel_wgrad = bool(parallel_wgrad)
        return out.reshape(*ctx.input_shape[:-1], out.shape[-1])

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x, gamma, w1, b1, w2, b2, rsigma = ctx.saved_tensors
        owner = ctx.owner
        gemm_dtype = ctx.gemm_dtype
        need_dx, need_dgamma, need_dw1, need_db1, need_dw2, need_db2 = ctx.needs_input_grad[:6]
        need_b1 = b1 is not None and need_db1
        need_b2 = b2 is not None and need_db2
        need_norm_bwd = need_dx or need_dgamma
        need_fc1_stage = need_dw1 or need_b1 or need_norm_bwd
        if not (need_dw2 or need_b2 or need_fc1_stage):
            return None, None, None, None, None, None, None, None, None

        with autocast_disabled(grad_out.device):
            dy2 = grad_out.reshape(-1, w2.shape[0]).to(gemm_dtype).contiguous()
            normed_g = w1_g = fc1 = act = None
            if need_dw2 or need_fc1_stage:
                normed_g = rmsnorm_recompute_from_rsigma(x, gamma, rsigma, out_dtype=gemm_dtype)
                w1_g = w1 if w1.dtype == gemm_dtype else w1.to(gemm_dtype)
                b1_g = None if b1 is None else (b1 if b1.dtype == gemm_dtype else b1.to(gemm_dtype))
                fc1 = F.linear(normed_g, w1_g, b1_g)
                if need_dw2:
                    act = fused_silu(fc1)

            manual = owner is not None and owner.manual_grad_accumulation
            direct_accum = bool(manual and owner.direct_wgrad_accum)

            dev = dy2.device
            pw = can_parallel_wgrad(dev, ctx.parallel_wgrad)
            main_stream = torch.cuda.current_stream(dev) if pw else None
            lane0, lane1 = mlp_wgrad_lanes() if pw else (0, 0)
            stream0 = None
            stream1 = None
            launched_streams: list[torch.cuda.Stream] = []

            dw2 = db2 = dw1 = db1 = dx = d_gamma = None
            try:
                out2 = owner.get_grad_accumulator("fc2_weight", w2) if (direct_accum and need_dw2) else None
                overwrite2 = owner.needs_overwrite("fc2_weight") if (direct_accum and need_dw2) else True
                pw0 = pw and need_fc1_stage and (need_dw2 or need_b2)
                if pw0:
                    stream0 = wgrad_stream(dev, lane0)
                    stream0.wait_stream(main_stream)
                    launched_streams.append(stream0)
                    dy2.record_stream(stream0)
                    if need_dw2:
                        act.record_stream(stream0)
                        if out2 is not None:
                            out2.record_stream(stream0)
                    with torch.cuda.stream(stream0):
                        if need_dw2:
                            dw2 = wgrad_gemm(
                                dy2, act, out=out2, accumulate=direct_accum and not overwrite2
                            )
                        if need_b2:
                            db2 = bias_grad(dy2)

                d_fc1 = None
                if need_fc1_stage:
                    w2_g = w2 if w2.dtype == gemm_dtype else w2.to(gemm_dtype)
                    d_act = torch.mm(dy2, w2_g)
                    d_fc1 = fused_dsilu(d_act, fc1)
                    d_act = fc1 = None

                if not pw0:
                    if need_dw2:
                        dw2 = wgrad_gemm(
                            dy2, act, out=out2, accumulate=direct_accum and not overwrite2
                        )
                    if need_b2:
                        db2 = bias_grad(dy2)
                act = None

                out1 = owner.get_grad_accumulator("fc1_weight", w1) if (direct_accum and need_dw1) else None
                overwrite1 = owner.needs_overwrite("fc1_weight") if (direct_accum and need_dw1) else True
                pw1 = (
                    pw
                    and d_fc1 is not None
                    and (need_dw1 or need_b1)
                    and (need_norm_bwd or stream0 is not None)
                )
                if pw1:
                    stream1 = wgrad_stream(dev, lane1)
                    stream1.wait_stream(main_stream)
                    if stream1 is not stream0:
                        launched_streams.append(stream1)
                    d_fc1.record_stream(stream1)
                    if need_dw1:
                        normed_g.record_stream(stream1)
                        if out1 is not None:
                            out1.record_stream(stream1)
                    with torch.cuda.stream(stream1):
                        if need_dw1:
                            dw1 = wgrad_gemm(
                                d_fc1, normed_g, out=out1, accumulate=direct_accum and not overwrite1
                            )
                        if need_b1:
                            db1 = bias_grad(d_fc1)

                if d_fc1 is not None and need_norm_bwd:
                    d_norm = torch.mm(d_fc1, w1_g)
                    dx_2d, d_gamma = rmsnorm_bwd_with_rsigma(d_norm.to(x.dtype), x, gamma, rsigma)
                    if need_dx:
                        dx = dx_2d.reshape(ctx.input_shape)

                if not pw1 and d_fc1 is not None:
                    if need_dw1:
                        dw1 = wgrad_gemm(
                            d_fc1, normed_g, out=out1, accumulate=direct_accum and not overwrite1
                        )
                    if need_b1:
                        db1 = bias_grad(d_fc1)
            finally:
                for s in launched_streams:
                    main_stream.wait_stream(s)
                if stream0 is not None:
                    if dw2 is not None and not direct_accum:
                        dw2.record_stream(main_stream)
                    if db2 is not None:
                        db2.record_stream(main_stream)
                if stream1 is not None:
                    if dw1 is not None and not direct_accum:
                        dw1.record_stream(main_stream)
                    if db1 is not None:
                        db1.record_stream(main_stream)

            if manual:
                if need_dgamma and d_gamma is not None:
                    owner.accumulate_grad("layer_norm_weight", gamma, d_gamma)
                if need_dw1:
                    if direct_accum:
                        owner.mark_grad_written("fc1_weight")
                    elif dw1 is not None:
                        owner.accumulate_grad("fc1_weight", w1, dw1)
                if need_b1 and db1 is not None:
                    owner.accumulate_grad("fc1_bias", b1, db1)
                if need_dw2:
                    if direct_accum:
                        owner.mark_grad_written("fc2_weight")
                    elif dw2 is not None:
                        owner.accumulate_grad("fc2_weight", w2, dw2)
                if need_b2 and db2 is not None:
                    owner.accumulate_grad("fc2_bias", b2, db2)
                return dx, None, None, None, None, None, None, None, None

            return (
                dx,
                d_gamma.to(gamma.dtype) if (need_dgamma and d_gamma is not None) else None,
                dw1.to(w1.dtype) if (need_dw1 and dw1 is not None) else None,
                db1.to(b1.dtype) if (need_b1 and db1 is not None) else None,
                dw2.to(w2.dtype) if (need_dw2 and dw2 is not None) else None,
                db2.to(b2.dtype) if (need_b2 and db2 is not None) else None,
                None,
                None,
                None,
            )


@torch._dynamo.disable
def _run_recompute_mlp(
    inp: torch.Tensor,
    gamma: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor | None,
    w2: torch.Tensor,
    b2: torch.Tensor | None,
    eps: float,
    *,
    owner: FastBF16RMSNormSiLUMLP | None = None,
    parallel_wgrad: bool | None = None,
) -> torch.Tensor:
    if not torch.is_grad_enabled():
        x = _flatten_mlp_input(inp, w1.shape[1])
        out, _, _ = _mlp_forward_2d(x, gamma, w1, b1, w2, b2, eps)
        return out.reshape(*inp.shape[:-1], out.shape[-1])
    pw = BF16_PARALLEL_WGRAD if parallel_wgrad is None else bool(parallel_wgrad)
    return _FastBF16MLPFunc.apply(inp, gamma, w1, b1, w2, b2, float(eps), owner, pw)


class FastBF16RMSNormSiLUMLP(nn.Module, ManualGradMixin):
    is_fused_mlp = True
    is_recompute_mlp = True

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        eps: float = 1e-5,
        bias: bool = False,
        *,
        parallel_wgrad: bool | None = None,
        manual_grad_accumulation: bool | None = None,
        direct_wgrad_accum: bool | None = None,
        grad_accum_dtype: str | torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.eps = float(eps)
        self.parallel_wgrad = BF16_PARALLEL_WGRAD if parallel_wgrad is None else bool(parallel_wgrad)

        self.layer_norm_weight = nn.Parameter(torch.ones(self.hidden_size))
        self.fc1_weight = nn.Parameter(torch.empty(self.intermediate_size, self.hidden_size))
        self.fc2_weight = nn.Parameter(torch.empty(self.hidden_size, self.intermediate_size))
        if bias:
            self.fc1_bias = nn.Parameter(torch.zeros(self.intermediate_size))
            self.fc2_bias = nn.Parameter(torch.zeros(self.hidden_size))
        else:
            self.register_parameter("fc1_bias", None)
            self.register_parameter("fc2_bias", None)
        self.reset_parameters()
        self._init_manual_grad(
            manual_grad_accumulation=manual_grad_accumulation,
            direct_wgrad_accum=direct_wgrad_accum,
            grad_accum_dtype=grad_accum_dtype,
        )

    def reset_parameters(self) -> None:
        nn.init.ones_(self.layer_norm_weight)
        for weight, fan_in in ((self.fc1_weight, self.hidden_size), (self.fc2_weight, self.intermediate_size)):
            bound = 1.0 / (fan_in ** 0.5)
            nn.init.uniform_(weight, -bound, bound)
        if self.fc1_bias is not None:
            nn.init.zeros_(self.fc1_bias)
        if self.fc2_bias is not None:
            nn.init.zeros_(self.fc2_bias)

    def _manual_grad_params(self) -> dict[str, nn.Parameter]:
        params: dict[str, nn.Parameter] = {}
        if self.layer_norm_weight.requires_grad:
            params["layer_norm_weight"] = self.layer_norm_weight
        if self.fc1_weight.requires_grad:
            params["fc1_weight"] = self.fc1_weight
        if self.fc1_bias is not None and self.fc1_bias.requires_grad:
            params["fc1_bias"] = self.fc1_bias
        if self.fc2_weight.requires_grad:
            params["fc2_weight"] = self.fc2_weight
        if self.fc2_bias is not None and self.fc2_bias.requires_grad:
            params["fc2_bias"] = self.fc2_bias
        return params

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        return _run_recompute_mlp(
            inp,
            self.layer_norm_weight,
            self.fc1_weight,
            self.fc1_bias,
            self.fc2_weight,
            self.fc2_bias,
            self.eps,
            owner=self,
            parallel_wgrad=self.parallel_wgrad,
        )

    def norm_weight_parameter(self) -> nn.Parameter:
        return self.layer_norm_weight

    def fc1_weight_parameter(self) -> nn.Parameter:
        return self.fc1_weight

    def fc2_weight_parameter(self) -> nn.Parameter:
        return self.fc2_weight

    @torch.no_grad()
    def reset_fused_parameters(self, std: float) -> None:
        self.layer_norm_weight.fill_(1.0)
        nn.init.normal_(self.fc1_weight, mean=0.0, std=float(std))
        nn.init.normal_(self.fc2_weight, mean=0.0, std=float(std))
        if self.fc1_bias is not None:
            self.fc1_bias.zero_()
        if self.fc2_bias is not None:
            self.fc2_bias.zero_()

    @torch.no_grad()
    def copy_from_reference(self, norm: nn.Module, fc1: nn.Module, fc2: nn.Module) -> None:
        fc1_bias = getattr(fc1, "bias", None)
        fc2_bias = getattr(fc2, "bias", None)
        if (self.fc1_bias is None) != (fc1_bias is None) or (self.fc2_bias is None) != (fc2_bias is None):
            raise RuntimeError("FastBF16RMSNormSiLUMLP bias presence mismatch in copy_from_reference")
        self.layer_norm_weight.copy_(norm.weight)
        self.layer_norm_weight.requires_grad_(norm.weight.requires_grad)
        self.fc1_weight.copy_(fc1.weight)
        self.fc1_weight.requires_grad_(fc1.weight.requires_grad)
        self.fc2_weight.copy_(fc2.weight)
        self.fc2_weight.requires_grad_(fc2.weight.requires_grad)
        if self.fc1_bias is not None:
            self.fc1_bias.copy_(fc1_bias)
            self.fc1_bias.requires_grad_(fc1_bias.requires_grad)
        if self.fc2_bias is not None:
            self.fc2_bias.copy_(fc2_bias)
            self.fc2_bias.requires_grad_(fc2_bias.requires_grad)
        self.train(fc1.training)

    def extra_repr(self) -> str:
        return (
            f"hidden_size={self.hidden_size}, intermediate_size={self.intermediate_size}, "
            f"eps={self.eps}, bias={self.fc1_bias is not None}, "
            f"parallel_wgrad={self.parallel_wgrad}, manual_grad_accum={self.manual_grad_accumulation}"
        )
