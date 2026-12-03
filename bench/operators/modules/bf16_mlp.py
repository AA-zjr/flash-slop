from __future__ import annotations

import torch
import torch.nn.functional as F

from ..harness import ModulePlan, Stage
from ..spec import Geometry, linear_model, norm_model


def availability() -> str | None:
    try:
        from ....bf16_gemm import TorchRMSNormSiLUMLP  # noqa: F401
    except Exception as exc:
        return repr(exc)
    return None


def build(geometry: Geometry, device: torch.device, dtype: torch.dtype, impl: str = "reference") -> ModulePlan:
    g = geometry
    assert impl in ("reference", "optimized"), impl
    is_opt = impl == "optimized"
    if is_opt:
        if device.type != "cuda":
            raise RuntimeError(f"optimized bf16_mlp impl requires CUDA device, got {device}")
        from ....bf16_gemm import FastBF16RMSNormSiLUMLP
        from ....bf16_gemm.optimized.triton_silu import USE_TRITON_SILU, fused_silu
        from ....bf16_gemm.optimized.wgrad_runtime import rmsnorm_fwd_with_rsigma

        if not USE_TRITON_SILU:
            from ....bf16_gemm.optimized.te_backend import USE_TE

            if not USE_TE:
                raise RuntimeError(
                    "optimized bf16_mlp impl requires Triton SiLU or Transformer Engine on CUDA"
                )
        cls = FastBF16RMSNormSiLUMLP
    else:
        from ....bf16_gemm import TorchRMSNormSiLUMLP
        from ....rmsnorm import rmsnorm

        cls = TorchRMSNormSiLUMLP

    B, T, H = g.batch, g.seq_len, g.hidden
    inter = 4 * H
    torch.manual_seed(0)
    module = cls(H, inter, bias=False).to(device=device, dtype=dtype).eval()
    x = torch.randn(B, T, H, device=device, dtype=dtype)
    st: dict = {}

    if is_opt:
        def s_rmsnorm():
            x2d = x.reshape(-1, H).contiguous()
            st["normed"], _ = rmsnorm_fwd_with_rsigma(x2d, module.layer_norm_weight, module.eps)

        def s_fc1_silu():
            normed = st["normed"]
            w1 = module.fc1_weight.to(normed.dtype)
            b1 = module.fc1_bias.to(normed.dtype) if module.fc1_bias is not None else None
            st["act"] = fused_silu(F.linear(normed, w1, b1))

        def s_fc2():
            act = st["act"]
            w2 = module.fc2_weight.to(act.dtype)
            b2 = module.fc2_bias.to(act.dtype) if module.fc2_bias is not None else None
            st["y"] = F.linear(act, w2, b2).reshape(B, T, H)
    else:
        def s_rmsnorm():
            st["normed"] = rmsnorm(x, module.layer_norm_weight, module.eps)

        def s_fc1_silu():
            st["act"] = F.silu(F.linear(st["normed"], module.fc1_weight, module.fc1_bias))

        def s_fc2():
            st["y"] = F.linear(st["act"], module.fc2_weight, module.fc2_bias)

    with torch.no_grad():
        s_rmsnorm()
        s_fc1_silu()
        s_fc2()
        ref = module(x)
    err = (st["y"] - ref).abs().max().item()
    if not err < 1e-4:
        raise RuntimeError(f"staged bf16_mlp decomposition diverged from forward (max err {err:.3e})")

    norm_flops, norm_bytes = norm_model(g, H)
    fc1_lin_flops, fc1_lin_bytes = linear_model(g, H, inter)
    silu_elems = B * T * inter
    fc1_flops = fc1_lin_flops + 4 * silu_elems
    fc1_bytes = fc1_lin_bytes + 2 * g.dtype_bytes * silu_elems
    fc2_flops, fc2_bytes = linear_model(g, inter, H)

    stages = [
        Stage("rmsnorm", norm_flops, norm_bytes, s_rmsnorm, "bench:bf16_mlp:rmsnorm"),
        Stage("fc1_silu", fc1_flops, fc1_bytes, s_fc1_silu, "bench:bf16_mlp:fc1_silu"),
        Stage("fc2", fc2_flops, fc2_bytes, s_fc2, "bench:bf16_mlp:fc2"),
    ]
    return ModulePlan(case="bf16_mlp", impl=impl, geometry_name=g.name, device=device, stages=stages)
