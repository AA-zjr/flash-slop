from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..common import detach_state_tree, resolve_inference_dtype
from .short_conv import CausalDepthwiseShortConv1d

_BRANCHES = ("q", "k", "v")
_FUSED_OPS_CACHE: dict | None = None


def _get_fused_ops() -> dict:
    global _FUSED_OPS_CACHE
    if _FUSED_OPS_CACHE is not None:
        return _FUSED_OPS_CACHE
    ops: dict = {
        "use_fla": False,
        "core": None,
        "conv_norm": None,
        "can_conv_norm": None,
        "bw_sigmoid": None,
        "can_bw_sigmoid": None,
        "out_norm": None,
    }
    try:
        from .triton.chunk_gdn2 import USE_FLA_GDN2
        from .triton.gdn2_core import chunk_gdn2_core
        ops["use_fla"] = bool(USE_FLA_GDN2)
        ops["core"] = chunk_gdn2_core
    except Exception:
        pass
    try:
        from .triton.fused_conv_norm import can_fuse_qkv_conv_silu_l2norm, fused_qkv_conv_silu_l2norm
        ops["conv_norm"] = fused_qkv_conv_silu_l2norm
        ops["can_conv_norm"] = can_fuse_qkv_conv_silu_l2norm
    except Exception:
        pass
    try:
        from .triton.fused_gates import can_fuse_bw_sigmoid, fused_bw_sigmoid
        ops["bw_sigmoid"] = fused_bw_sigmoid
        ops["can_bw_sigmoid"] = can_fuse_bw_sigmoid
    except Exception:
        pass
    try:
        from .triton.output_fusion import apply_fused_headwise_rmsnorm_gated
        ops["out_norm"] = apply_fused_headwise_rmsnorm_gated
    except Exception:
        pass
    _FUSED_OPS_CACHE = ops
    return ops


_TE_FUSED_NORM_LINEAR_CLS: type[nn.Module] | None = None
_TE_FUSED_NORM_LINEAR_PROBED = False


def _get_te_fused_norm_linear_cls() -> type[nn.Module] | None:
    global _TE_FUSED_NORM_LINEAR_CLS, _TE_FUSED_NORM_LINEAR_PROBED
    if _TE_FUSED_NORM_LINEAR_PROBED:
        return _TE_FUSED_NORM_LINEAR_CLS
    _TE_FUSED_NORM_LINEAR_PROBED = True
    try:
        import transformer_engine.pytorch as te
    except Exception:
        return None
    if not hasattr(te, "LayerNormLinear"):
        return None

    class _FusedRMSNormLinear(te.LayerNormLinear):
        is_fused_norm_linear = True

        def __init__(self, in_features: int, out_features: int, eps: float = 1e-5, bias: bool = False):
            super().__init__(
                int(in_features),
                int(out_features),
                eps=float(eps),
                bias=bool(bias),
                normalization="RMSNorm",
                return_bias=False,
                return_layernorm_output=False,
                device="cpu",
                params_dtype=torch.float32,
            )
            self.eps = float(eps)

        def _norm_weight_parameter(self) -> nn.Parameter:
            for name in ("layer_norm_weight", "layernorm_weight", "norm_weight"):
                p = getattr(self, name, None)
                if isinstance(p, nn.Parameter):
                    return p
            names = [name for name, _ in self.named_parameters(recurse=False)]
            raise RuntimeError(
                f"Transformer Engine LayerNormLinear norm parameter not found; direct parameters={names}"
            )

        def forward(self, inp: torch.Tensor) -> torch.Tensor:
            if not inp.is_cuda:
                x_f = inp.float()
                w_norm = self._norm_weight_parameter()
                normed = (
                    x_f * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
                ).to(dtype=inp.dtype) * w_norm.to(dtype=inp.dtype)
                w = self.weight if self.weight.dtype == normed.dtype else self.weight.to(normed.dtype)
                raw_bias = getattr(self, "bias", None)
                b = raw_bias if isinstance(raw_bias, torch.Tensor) and raw_bias.numel() > 0 else None
                if b is not None and b.dtype != normed.dtype:
                    b = b.to(normed.dtype)
                return F.linear(normed, w, b)
            out = super().forward(inp)
            return out[0] if isinstance(out, (tuple, list)) else out

        @torch.no_grad()
        def reset_fused_parameters(self, std: float) -> None:
            self._norm_weight_parameter().fill_(1.0)
            nn.init.normal_(self.weight, mean=0.0, std=float(std))
            b = getattr(self, "bias", None)
            if isinstance(b, torch.Tensor) and b.numel() > 0:
                b.zero_()

    _TE_FUSED_NORM_LINEAR_CLS = _FusedRMSNormLinear
    return _TE_FUSED_NORM_LINEAR_CLS


def _maybe_build_fused_norm_linear(
    hidden_size: int, out_features: int, eps: float = 1e-5
) -> nn.Module | None:
    if hidden_size % 16 != 0 or out_features % 16 != 0:
        return None
    cls = _get_te_fused_norm_linear_cls()
    if cls is None:
        return None
    return cls(hidden_size, out_features, eps=eps, bias=False)


def gdn2_log_gate(raw_g, A_log, dt_bias=None, lower_bound=None):
    H, K = raw_g.shape[-2:]
    g = raw_g.float()
    if dt_bias is not None:
        g = g + dt_bias.view(H, K).float()
    a = A_log.view(H, 1).float().exp()
    out = lower_bound * torch.sigmoid(a * g) if lower_bound is not None else -a * F.softplus(g)
    return out.to(raw_g.dtype)


@torch._dynamo.disable
def gdn2_recurrent_reference(
    q, k, v, g, b, w,
    initial_state=None,
    output_final_state=False,
    scale=None,
    qk_l2normed=False,
):
    dtype = v.dtype
    B, T, H, K = q.shape
    V = v.shape[-1]
    scale = K ** -0.5 if scale is None else float(scale)

    q = q.float()
    k = k.float()
    if not qk_l2normed:
        q = q * torch.rsqrt((q * q).sum(dim=-1, keepdim=True) + 1e-6)
        k = k * torch.rsqrt((k * k).sum(dim=-1, keepdim=True) + 1e-6)
    q = q * scale
    v, g, b, w = v.float(), g.float(), b.float(), w.float()
    state = q.new_zeros(B, H, K, V) if initial_state is None else initial_state.float()

    out = []
    for t in range(T):
        q_t, k_t, v_t = q[:, t], k[:, t], v[:, t]
        g_t, b_t, w_t = g[:, t], b[:, t], w[:, t]
        state = state * g_t.exp()[..., None]
        erase = torch.einsum("bhk,bhkv->bhv", b_t * k_t, state)
        state = state + k_t[..., None] * (w_t * v_t - erase)[..., None, :]
        out.append(torch.einsum("bhk,bhkv->bhv", q_t, state))
    return torch.stack(out, dim=1).to(dtype), (state if output_final_state else None)


class HeadwiseRMSNormGated(nn.Module):
    def __init__(self, head_dim: int, eps: float = 1e-5):
        super().__init__()
        self.head_dim = int(head_dim)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(self.head_dim))

    def forward(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        if x.shape != gate.shape or x.size(-1) != self.head_dim:
            raise RuntimeError(f"Expected matching [..., {self.head_dim}], got {tuple(x.shape)} vs {tuple(gate.shape)}")
        x_f = x.float()
        y = (x_f * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)).to(x.dtype)
        return y * self.weight.to(x.dtype) * torch.sigmoid(gate).to(x.dtype)


class GDN2Attention(nn.Module):
    attention_kind = "gdn2"

    def __init__(self, config, layer_idx):
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.hidden_size = int(config.n_embd)
        self.num_heads = int(config.n_head)
        self.head_k_dim = int(getattr(config, "gdn2_head_dim", 128))
        self.expand_v = float(getattr(config, "gdn2_expand_v", 1.0))
        self.head_v_dim = int(self.head_k_dim * self.expand_v)
        self.num_v_heads = int(getattr(config, "gdn2_num_v_heads", 0) or self.num_heads)
        self.short_conv_kernel_size = int(getattr(config, "gdn2_short_conv_kernel_size", 4))
        self.use_short_conv = bool(getattr(config, "gdn2_use_short_conv", True))
        self.allow_neg_eigval = bool(getattr(config, "gdn2_allow_neg_eigval", False))
        self.safe_gate = bool(getattr(config, "gdn2_safe_gate", False))
        self.lower_bound = float(getattr(config, "gdn2_gate_lower_bound", -5.0)) if self.safe_gate else None
        self.fused = bool(getattr(config, "gdn2_fused", False))
        self.fuses_in_norm = False

        if self.head_k_dim <= 0:
            raise RuntimeError("GDN2_HEAD_DIM must be positive")
        if not math.isclose(self.head_k_dim * self.expand_v, self.head_v_dim, rel_tol=1e-5):
            raise RuntimeError(f"gdn2_expand_v={self.expand_v} must yield integer head_v_dim")
        if self.num_v_heads < self.num_heads or self.num_v_heads % self.num_heads:
            raise RuntimeError(f"gdn2_num_v_heads={self.num_v_heads} must be a multiple of num_heads={self.num_heads}")
        if self.safe_gate and not (-5.0 <= self.lower_bound < 0.0):
            raise RuntimeError(f"GDN2_SAFE_GATE=1 requires GDN2_GATE_LOWER_BOUND in [-5, 0), got {self.lower_bound}")

        self.key_dim = self.num_heads * self.head_k_dim
        self.value_dim = self.num_v_heads * self.head_v_dim
        self._build_projections(config)

        self.A_log = nn.Parameter(torch.log(torch.empty(self.num_heads, dtype=torch.float32).uniform_(1, 16)))
        self.A_log._no_weight_decay = True
        dt = torch.exp(
            torch.rand(self.key_dim, dtype=torch.float32) * (math.log(0.1) - math.log(0.001)) + math.log(0.001)
        ).clamp(min=1e-4)
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))
        self.dt_bias._no_weight_decay = True

        self.o_norm = HeadwiseRMSNormGated(self.head_v_dim)
        self.o_proj = nn.Linear(self.value_dim, self.hidden_size, bias=False)

    def _build_projections(self, config) -> None:
        kd, vd, hv = self.key_dim, self.value_dim, self.head_v_dim
        if self.fused:
            in_out = 3 * kd + 2 * vd + 2 * hv
            is_mtp = self.layer_idx >= int(getattr(config, "n_layer", self.layer_idx + 1))
            fused_norm_linear = (
                _maybe_build_fused_norm_linear(self.hidden_size, in_out, eps=1e-5)
                if bool(getattr(config, "gdn2_fuse_in_norm", False)) and not is_mtp
                else None
            )
            if fused_norm_linear is not None:
                self.in_proj = fused_norm_linear
                self.fuses_in_norm = True
            else:
                self.in_proj = nn.Linear(self.hidden_size, in_out, bias=False)
            self.f_up = nn.Linear(hv, kd, bias=False)
            self.g_up = nn.Linear(hv, vd, bias=True)
            if self.use_short_conv:
                self.qkv_conv1d = CausalDepthwiseShortConv1d(2 * kd + vd, self.short_conv_kernel_size)
            return

        self.q_proj = nn.Linear(self.hidden_size, kd, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, kd, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, vd, bias=False)
        if self.use_short_conv:
            self.q_conv1d = CausalDepthwiseShortConv1d(kd, self.short_conv_kernel_size)
            self.k_conv1d = CausalDepthwiseShortConv1d(kd, self.short_conv_kernel_size)
            self.v_conv1d = CausalDepthwiseShortConv1d(vd, self.short_conv_kernel_size)
        self.f_proj = nn.Sequential(nn.Linear(self.hidden_size, hv, bias=False), nn.Linear(hv, kd, bias=False))
        self.b_proj = nn.Linear(self.hidden_size, kd, bias=False)
        self.w_proj = nn.Linear(self.hidden_size, vd, bias=False)
        self.g_proj = nn.Sequential(nn.Linear(self.hidden_size, hv, bias=False), nn.Linear(hv, vd, bias=True))

    def _conv_prefix(self, conv_cache: dict | None, x_qkv: torch.Tensor) -> torch.Tensor | None:
        w = self.short_conv_kernel_size - 1
        if not conv_cache or w <= 0 or any(conv_cache.get(n) is None for n in _BRANCHES):
            return None
        parts = []
        for n, ch in zip(_BRANCHES, (self.key_dim, self.key_dim, self.value_dim)):
            c = conv_cache[n]
            if c.ndim != 3 or c.shape[0] != x_qkv.shape[0] or c.shape[1] != ch or c.shape[-1] < w:
                raise RuntimeError(
                    f"GDN-2 conv cache {n!r} expects [B={x_qkv.shape[0]}, C={ch}, >={w}], got {tuple(c.shape)}"
                )
            parts.append(c[..., -w:].to(device=x_qkv.device, dtype=x_qkv.dtype))
        return torch.cat(parts, dim=1).transpose(1, 2).contiguous()

    def _conv_tail_cache(self, x_qkv: torch.Tensor, prefix: torch.Tensor | None) -> dict[str, torch.Tensor]:
        B, T, C = x_qkv.shape
        kd, vd = self.key_dim, self.value_dim
        w = self.short_conv_kernel_size - 1
        if w == 0:
            return {n: x_qkv.new_empty(B, ch, 0) for n, ch in zip(_BRANCHES, (kd, kd, vd))}
        if T >= w:
            tail = x_qkv[:, -w:, :].detach()
        else:
            prev = x_qkv.new_zeros(B, w, C) if prefix is None else prefix
            tail = torch.cat([prev[:, T:, :], x_qkv.detach()], dim=1)
        pieces = torch.split(tail, [kd, kd, vd], dim=-1)
        return {n: p.clone(memory_format=torch.contiguous_format).transpose(1, 2) for n, p in zip(_BRANCHES, pieces)}

    def _project_unfused(self, x, conv_cache=None, output_final_state=False):
        B, T, _ = x.shape
        qp, kp, vp = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        new_cache = None
        if not self.use_short_conv:
            q, k, v = F.silu(qp), F.silu(kp), F.silu(vp)
        elif conv_cache is None:
            q = self.q_conv1d(qp, activation="silu")
            k = self.k_conv1d(kp, activation="silu")
            v = self.v_conv1d(vp, activation="silu")
        else:
            q, qc = self.q_conv1d.forward_with_state(qp, conv_cache.get("q"), output_final_state, "silu")
            k, kc = self.k_conv1d.forward_with_state(kp, conv_cache.get("k"), output_final_state, "silu")
            v, vc = self.v_conv1d.forward_with_state(vp, conv_cache.get("v"), output_final_state, "silu")
            if output_final_state:
                new_cache = {"q": qc, "k": kc, "v": vc}

        return (
            q.view(B, T, self.num_heads, self.head_k_dim),
            k.view(B, T, self.num_heads, self.head_k_dim),
            v.view(B, T, self.num_v_heads, self.head_v_dim),
            self.f_proj(x).view(B, T, self.num_heads, self.head_k_dim),
            self.b_proj(x).view(B, T, self.num_heads, self.head_k_dim),
            self.w_proj(x).view(B, T, self.num_v_heads, self.head_v_dim),
            self.g_proj(x).view(B, T, self.num_v_heads, self.head_v_dim),
            new_cache,
            False,
            False,
        )

    def _project_fused(self, x, conv_cache=None, output_final_state=False):
        B, T, _ = x.shape
        kd, vd, hv = self.key_dim, self.value_dim, self.head_v_dim
        ops = _get_fused_ops()

        proj = self.in_proj(x)
        qkv_raw, f0, b_flat, w_flat, g0 = proj.split([2 * kd + vd, hv, kd, vd, hv], dim=-1)
        if torch.is_grad_enabled():
            f0, g0 = f0.contiguous(), g0.contiguous()

        raw_g = self.f_up(f0).view(B, T, self.num_heads, self.head_k_dim)
        gate = self.g_up(g0).view(B, T, self.num_v_heads, self.head_v_dim)

        new_cache = None
        qk_l2normed = False
        if not self.use_short_conv:
            q, k, v = F.silu(qkv_raw).split([kd, kd, vd], dim=-1)
            q = q.view(B, T, self.num_heads, self.head_k_dim)
            k = k.view(B, T, self.num_heads, self.head_k_dim)
            v = v.view(B, T, self.num_v_heads, self.head_v_dim)
        else:
            prefix = self._conv_prefix(conv_cache, qkv_raw)
            if conv_cache is not None and output_final_state:
                new_cache = self._conv_tail_cache(qkv_raw, prefix)
            can_conv = ops["can_conv_norm"]
            if ops["conv_norm"] is not None and can_conv(
                qkv_raw, self.head_k_dim, self.head_v_dim, self.short_conv_kernel_size
            ):
                weight, bias = self.qkv_conv1d.conv_weight_bias()
                q, k, v = ops["conv_norm"](
                    qkv_raw, weight, bias,
                    num_heads=self.num_heads, num_v_heads=self.num_v_heads,
                    head_k_dim=self.head_k_dim, head_v_dim=self.head_v_dim,
                    prefix=prefix,
                )
                qk_l2normed = True
            else:
                if conv_cache is None:
                    qkv = self.qkv_conv1d(qkv_raw, activation="silu")
                else:
                    cache_cat = None if prefix is None else prefix.transpose(1, 2)
                    qkv, _ = self.qkv_conv1d.forward_with_state(qkv_raw, cache_cat, False, "silu")
                q, k, v = qkv.split([kd, kd, vd], dim=-1)
                q = q.view(B, T, self.num_heads, self.head_k_dim)
                k = k.view(B, T, self.num_heads, self.head_k_dim)
                v = v.view(B, T, self.num_v_heads, self.head_v_dim)

        bw_activated = False
        if ops["bw_sigmoid"] is not None and ops["can_bw_sigmoid"](b_flat, w_flat):
            b_scale = 2.0 if self.allow_neg_eigval else 1.0
            b_act, w_act = ops["bw_sigmoid"](b_flat, w_flat, b_scale=b_scale, out_dtype=q.dtype)
            b_in = b_act.view(B, T, self.num_heads, self.head_k_dim)
            w_in = w_act.view(B, T, self.num_v_heads, self.head_v_dim)
            bw_activated = True
        else:
            b_in = b_flat.view(B, T, self.num_heads, self.head_k_dim)
            w_in = w_flat.view(B, T, self.num_v_heads, self.head_v_dim)

        return q, k, v, raw_g, b_in, w_in, gate, new_cache, qk_l2normed, bw_activated

    def _project_qkv_gates(self, x, conv_cache=None, output_final_state=False):
        if self.fused:
            return self._project_fused(x, conv_cache, output_final_state)
        return self._project_unfused(x, conv_cache, output_final_state)

    def _activate_gates(self, raw_g, b_logits, w_logits, dtype):
        g = gdn2_log_gate(raw_g, self.A_log, self.dt_bias, lower_bound=self.lower_bound)
        b = torch.sigmoid(b_logits.float()).to(dtype=dtype)
        w = torch.sigmoid(w_logits.float()).to(dtype=dtype)
        return g, (b * 2.0 if self.allow_neg_eigval else b), w

    def _gdn2_core(
        self, q, k, v, raw_g, b_in, w_in,
        initial_state=None, output_final_state=False,
        *, qk_l2normed=False, bw_activated=False,
    ):
        if self.fused and q.is_cuda and not getattr(self, "_force_eager_core", False):
            ops = _get_fused_ops()
            if ops["use_fla"] and ops["core"] is not None:
                return ops["core"](
                    self, q, k, v, raw_g, b_in, w_in,
                    initial_state=initial_state, output_final_state=output_final_state,
                    qk_l2normed=qk_l2normed, bw_activated=bw_activated,
                )
        if bw_activated:
            g = gdn2_log_gate(raw_g, self.A_log, self.dt_bias, lower_bound=self.lower_bound)
            b, w = b_in, w_in
        else:
            g, b, w = self._activate_gates(raw_g, b_in, w_in, q.dtype)
        if self.num_v_heads > self.num_heads:
            groups = self.num_v_heads // self.num_heads
            q, k, g, b = (t.repeat_interleave(groups, dim=2) for t in (q, k, g, b))
        return gdn2_recurrent_reference(
            q=q, k=k, v=v, g=g, b=b, w=w,
            initial_state=initial_state, output_final_state=output_final_state,
            scale=self.head_k_dim ** -0.5, qk_l2normed=qk_l2normed,
        )

    def _finish(self, o, gate, x_size):
        if self.fused and o.is_cuda and not getattr(self, "_force_eager_out_norm", False):
            out_norm = _get_fused_ops()["out_norm"]
            o = out_norm(self.o_norm, o, gate) if out_norm is not None else self.o_norm(o, gate)
        else:
            o = self.o_norm(o, gate)
        return self.o_proj(o.reshape(x_size[0], x_size[1], self.value_dim))

    def forward(self, x):
        q, k, v, raw_g, b_in, w_in, gate, _, qk_normed, bw_act = self._project_qkv_gates(x)
        o, _ = self._gdn2_core(
            q, k, v, raw_g, b_in, w_in,
            output_final_state=False, qk_l2normed=qk_normed, bw_activated=bw_act,
        )
        return self._finish(o, gate, x.shape)

    def forward_logical_chunk(self, x, memory=None):
        conv_cache = {} if memory is None else (memory.get("conv") or {})
        state = None if memory is None else memory.get("recurrent_state")
        if state is not None:
            state = state.detach()
        q, k, v, raw_g, b_in, w_in, gate, new_conv, qk_normed, bw_act = self._project_qkv_gates(
            x, conv_cache=conv_cache, output_final_state=True
        )
        o, state = self._gdn2_core(
            q, k, v, raw_g, b_in, w_in,
            initial_state=state, output_final_state=True,
            qk_l2normed=qk_normed, bw_activated=bw_act,
        )
        if state is None:
            raise RuntimeError("logical GDN-2 path did not return a recurrent_state")
        return self._finish(o, gate, x.shape), {
            "conv": detach_state_tree(new_conv),
            "recurrent_state": state.detach(),
        }

    def forward_prefill(self, x, max_cache_len=None, cache_dtype=None):
        q, k, v, raw_g, b_in, w_in, gate, conv_cache, qk_normed, bw_act = self._project_qkv_gates(
            x, conv_cache={}, output_final_state=True
        )
        o, state = self._gdn2_core(
            q, k, v, raw_g, b_in, w_in,
            output_final_state=True, qk_l2normed=qk_normed, bw_activated=bw_act,
        )
        if cache_dtype is not None:
            state = state.to(dtype=resolve_inference_dtype(cache_dtype))
        return self._finish(o, gate, x.shape), {
            "kind": "gdn2",
            "conv": conv_cache,
            "recurrent_state": state,
            "seq_len": int(x.size(1)),
            "max_seq_len": int(x.size(1) if max_cache_len is None else max_cache_len),
            "preallocated": False,
        }

    def allocate_decode_cache(self, batch, max_seq_len, device=None, dtype=None):
        device = torch.device(device) if device is not None else self.o_proj.weight.device
        dtype = resolve_inference_dtype(dtype) or self.o_proj.weight.dtype
        conv = None
        if self.use_short_conv:
            w = self.short_conv_kernel_size - 1
            conv = {
                n: torch.zeros(batch, w, ch, dtype=dtype, device=device).transpose(1, 2)
                for n, ch in zip(_BRANCHES, (self.key_dim, self.key_dim, self.value_dim))
            }
        return {
            "kind": "gdn2",
            "conv": conv,
            "recurrent_state": torch.zeros(
                batch, self.num_v_heads, self.head_k_dim, self.head_v_dim,
                dtype=torch.float32, device=device,
            ),
            "seq_len": 0,
            "max_seq_len": int(max_seq_len),
            "preallocated": True,
        }

    def decode_step(self, x, cache=None):
        if x.size(1) != 1:
            raise RuntimeError(f"GDN-2 decode_step expects T=1, got T={x.size(1)}")
        conv_cache = {} if cache is None else (cache.get("conv") or {})
        state = None if cache is None else cache.get("recurrent_state")
        seq_len = 0 if cache is None else int(cache.get("seq_len", 0))

        q, k, v, raw_g, b_in, w_in, gate, new_conv, qk_normed, bw_act = self._project_qkv_gates(
            x, conv_cache=conv_cache, output_final_state=True
        )
        o, state = self._gdn2_core(
            q, k, v, raw_g, b_in, w_in,
            initial_state=state, output_final_state=True,
            qk_l2normed=qk_normed, bw_activated=bw_act,
        )
        y = self._finish(o, gate, (x.size(0), 1))

        if cache is not None and cache.get("preallocated", False):
            max_seq_len = int(cache.get("max_seq_len", 0))
            if seq_len >= max_seq_len:
                raise RuntimeError(f"GDN-2 cache capacity exceeded: {seq_len}/{max_seq_len}")
            cache["recurrent_state"].copy_(state)
            if self.use_short_conv and new_conv is not None:
                for n in _BRANCHES:
                    cache["conv"][n].copy_(new_conv[n])
            cache["seq_len"] = seq_len + 1
            return y, cache

        return y, {
            "kind": "gdn2",
            "conv": new_conv,
            "recurrent_state": state,
            "seq_len": seq_len + 1,
            "max_seq_len": int(cache.get("max_seq_len", seq_len + 1)) if cache is not None else seq_len + 1,
            "preallocated": False,
        }
