"""Pure PyTorch GDN-2 canonical parameter schema and reference function pool.

Zero dependency on Triton, FLA, Transformer Engine, FP8, or any external
accelerator. Optimizations import this module's parameters and functions from
``speed.gdn2.optimize`` and ``speed.gdn2.triton.*`` and install themselves on
top of :class:`GDN2Attention`.
"""

from __future__ import annotations

import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..common import detach_state_tree, resolve_inference_dtype
from .short_conv import CausalDepthwiseShortConv1d

GDN2_BRANCHES: tuple[str, ...] = ("q", "k", "v")
_BRANCHES = GDN2_BRANCHES


def gdn2_log_gate(raw_g, A_log, dt_bias=None, lower_bound=None):
    H, K = raw_g.shape[-2:]
    g = raw_g.float()
    if dt_bias is not None:
        g = g + dt_bias.view(H, K).float()
    a = A_log.view(H, 1).float().exp()
    out = lower_bound * torch.sigmoid(a * g) if lower_bound is not None else -a * F.softplus(g)
    return out.to(raw_g.dtype)


def gdn2_activate_gates(
    raw_g,
    b_logits,
    w_logits,
    A_log,
    dt_bias,
    lower_bound,
    allow_neg_eigval: bool,
    dtype: torch.dtype,
):
    g = gdn2_log_gate(raw_g, A_log, dt_bias, lower_bound=lower_bound)
    b = torch.sigmoid(b_logits.float()).to(dtype=dtype)
    w = torch.sigmoid(w_logits.float()).to(dtype=dtype)
    return g, (b * 2.0 if allow_neg_eigval else b), w


def gdn2_apply_beta_guard(
    b: torch.Tensor,
    k: torch.Tensor,
    g: torch.Tensor,
    *,
    qk_l2normed: bool = False,
    margin: float = 1.0,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Apply β-Guard shrinkage to erase gate ``b`` for non-expansive GDN-2 transitions.

    Enforces ``||A_t(b_tilde) D_t||_2 <= ||A_t(b_tilde)||_2 * max_i exp(g_{t,i}) <= 1``
    by shrinking channel-wise deviations ``b - mu`` around the key-weighted mean
    ``mu = sum_i b_i k_i^2`` while preserving ``mu``, decay ``D_t``, and write gate ``w_t``.
    """
    margin_f = float(margin)
    if not (0.0 < margin_f <= 1.0):
        raise ValueError(f"gdn2_beta_guard margin must be in (0, 1], got {margin_f}")
    eps_f = float(eps)
    if eps_f <= 0.0:
        raise ValueError(f"gdn2_beta_guard eps must be positive, got {eps_f}")

    work_dtype = torch.float64 if b.dtype == torch.float64 else torch.float32
    b_w = b.to(work_dtype)
    k_w = k.to(work_dtype)
    g_w = g.to(work_dtype)

    if not qk_l2normed:
        k_w = k_w * torch.rsqrt((k_w * k_w).sum(dim=-1, keepdim=True) + 1e-6)
    k2 = k_w * k_w

    mu = (b_w * k2).sum(dim=-1, keepdim=True)
    diff = b_w - mu
    gamma_sq = (diff * diff * k2).sum(dim=-1, keepdim=True)
    gamma = torch.sqrt(gamma_sq + (eps_f * eps_f))

    # Exact closed-form inversion of Theorem 3.1 for ||A_t||_2 <= 1 / d_max:
    # gamma_max^2 = (1 - d_max^2) * (d_max^-2 - (1 - mu)^2), computed via expm1
    # to avoid cancellation as g_max -> 0-.
    g_max = g_w.amax(dim=-1, keepdim=True).clamp(min=-20.0, max=0.0)
    one_minus_d2 = -torch.expm1(2.0 * g_max)
    r2_minus_1 = torch.expm1(-2.0 * g_max)
    gamma_max_sq = one_minus_d2 * (r2_minus_1 + mu * (2.0 - mu))

    pos_mask = gamma_max_sq > 0.0
    safe_sq = torch.where(pos_mask, gamma_max_sq, torch.ones_like(gamma_max_sq))
    gamma_max = torch.where(pos_mask, torch.sqrt(safe_sq), torch.zeros_like(gamma_max_sq))

    alpha = torch.clamp((margin_f * gamma_max) / gamma, max=1.0)
    b_guarded = mu + alpha * diff
    return b_guarded.to(dtype=b.dtype)


def gdn2_conv_prefix(
    conv_cache: dict | None,
    x_qkv: torch.Tensor,
    key_dim: int,
    value_dim: int,
    kernel_size: int,
) -> torch.Tensor | None:
    w = int(kernel_size) - 1
    if not conv_cache or w <= 0:
        return None
    packed = conv_cache.get("qkv")
    if packed is not None:
        total_ch = int(key_dim) * 2 + int(value_dim)
        if packed.ndim != 3 or packed.shape[0] != x_qkv.shape[0] or packed.shape[2] != total_ch or packed.shape[1] < w:
            raise RuntimeError(
                f"GDN-2 packed conv cache 'qkv' expects [B={x_qkv.shape[0]}, >={w}, C={total_ch}], got {tuple(packed.shape)}"
            )
        pref = packed if packed.shape[1] == w else packed[:, -w:, :]
        if pref.device != x_qkv.device or pref.dtype != x_qkv.dtype:
            pref = pref.to(device=x_qkv.device, dtype=x_qkv.dtype)
        return pref if pref.is_contiguous() else pref.contiguous()
    if any(conv_cache.get(n) is None for n in GDN2_BRANCHES):
        return None
    parts = []
    for n, ch in zip(GDN2_BRANCHES, (int(key_dim), int(key_dim), int(value_dim))):
        c = conv_cache[n]
        if c.ndim != 3 or c.shape[0] != x_qkv.shape[0] or c.shape[1] != ch or c.shape[-1] < w:
            raise RuntimeError(
                f"GDN-2 conv cache {n!r} expects [B={x_qkv.shape[0]}, C={ch}, >={w}], got {tuple(c.shape)}"
            )
        parts.append(c[..., -w:].to(device=x_qkv.device, dtype=x_qkv.dtype))
    return torch.cat(parts, dim=1).transpose(1, 2).contiguous()


def gdn2_conv_tail_cache(
    x_qkv: torch.Tensor,
    prefix: torch.Tensor | None,
    key_dim: int,
    value_dim: int,
    kernel_size: int,
    *,
    packed: bool = False,
    zero_copy_view: bool = False,
) -> dict[str, torch.Tensor]:
    B, T, C = x_qkv.shape
    kd, vd = int(key_dim), int(value_dim)
    w = int(kernel_size) - 1
    if w == 0:
        if packed:
            return {"qkv": x_qkv.new_empty(B, 0, kd * 2 + vd)}
        return {n: x_qkv.new_empty(B, ch, 0) for n, ch in zip(GDN2_BRANCHES, (kd, kd, vd))}
    if T >= w:
        tail = x_qkv[:, -w:, :].detach()
    else:
        prev = x_qkv.new_zeros(B, w, C) if prefix is None else prefix
        tail = torch.cat([prev[:, T:, :], x_qkv.detach()], dim=1)
    if packed:
        if zero_copy_view:
            return {"qkv": tail}
        return {"qkv": tail.clone(memory_format=torch.contiguous_format)}
    tail_t = tail.transpose(1, 2).contiguous()
    pieces = torch.split(tail_t, [kd, kd, vd], dim=1)
    return {n: p for n, p in zip(GDN2_BRANCHES, pieces)}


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
            raise RuntimeError(
                f"Expected matching [..., {self.head_dim}], got {tuple(x.shape)} vs {tuple(gate.shape)}"
            )
        x_f = x.float()
        y = (x_f * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)).to(x.dtype)
        return y * self.weight.to(x.dtype) * torch.sigmoid(gate).to(x.dtype)


class _DummyShapeBridge(torch.autograd.Function):
    """Zero-byte forward reshape bridge for fused-FP8 dummy tensors that preserves autograd."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, target_shape: tuple[int, ...]) -> torch.Tensor:
        ctx.orig_shape = x.shape
        return x.new_empty((1,), dtype=x.dtype).expand(target_shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        return grad_out.reshape(ctx.orig_shape), None


class GDN2Attention(nn.Module):
    """Canonical pure-PyTorch GDN-2 attention module.

    Always constructs unfused standard PyTorch linear/conv submodules. External
    optimizations (frontend fusion, TE LayerNormLinear, Triton conv/gates/norm,
    FLA chunk_gdn2 core, FP8) are installed explicitly via
    ``speed.gdn2.install_gdn2_optimizations``.
    """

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
        self.beta_guard = bool(getattr(config, "gdn2_beta_guard", False))
        self.beta_guard_margin = float(getattr(config, "gdn2_beta_guard_margin", 1.0))
        if self.beta_guard and not (0.0 < self.beta_guard_margin <= 1.0):
            raise RuntimeError(
                f"GDN2_BETA_GUARD_MARGIN must be in (0, 1], got {self.beta_guard_margin}"
            )
        if self.beta_guard and self.allow_neg_eigval:
            raise RuntimeError(
                "GDN2_BETA_GUARD=1 is incompatible with GDN2_ALLOW_NEG_EIGVAL=1"
            )

        # Optimization state flags (populated only by external installers).
        self.fused = False
        self.fuses_in_norm = False
        self.disable_internal_recompute = False
        self._split_decay_from_in_proj = False
        self._split_bw_from_in_proj = False
        self._split_te_outputs = False
        self.bw_rank = int(getattr(config, "gdn2_bw_rank", 0) or 0)
        if self.bw_rank < 0:
            raise RuntimeError(f"GDN2_BW_RANK must be >= 0, got {self.bw_rank}")
        self.f_down = None
        self.g_down = None
        self.fg_down = None
        self.fgbw_down = None
        self.b_down = None
        self.w_down = None
        self.b_up = None
        self.w_up = None
        self.bw_proj = None

        if self.head_k_dim <= 0:
            raise RuntimeError("GDN2_HEAD_DIM must be positive")
        if not math.isclose(self.head_k_dim * self.expand_v, self.head_v_dim, rel_tol=1e-5):
            raise RuntimeError(f"gdn2_expand_v={self.expand_v} must yield integer head_v_dim")
        if self.num_v_heads < self.num_heads or self.num_v_heads % self.num_heads:
            raise RuntimeError(
                f"gdn2_num_v_heads={self.num_v_heads} must be a multiple of num_heads={self.num_heads}"
            )
        if self.safe_gate and not (-5.0 <= self.lower_bound < 0.0):
            raise RuntimeError(
                f"GDN2_SAFE_GATE=1 requires GDN2_GATE_LOWER_BOUND in [-5, 0), got {self.lower_bound}"
            )

        self.key_dim = self.num_heads * self.head_k_dim
        self.value_dim = self.num_v_heads * self.head_v_dim
        self._build_native_projections()

        self.A_log = nn.Parameter(
            torch.log(torch.empty(self.num_heads, dtype=torch.float32).uniform_(1, 16))
        )
        self.A_log._no_weight_decay = True
        dt = torch.exp(
            torch.rand(self.key_dim, dtype=torch.float32) * (math.log(0.1) - math.log(0.001))
            + math.log(0.001)
        ).clamp(min=1e-4)
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))
        self.dt_bias._no_weight_decay = True

        self.o_norm = HeadwiseRMSNormGated(self.head_v_dim)
        self.o_proj = nn.Linear(self.value_dim, self.hidden_size, bias=False)

    def _build_native_projections(self) -> None:
        kd, vd, hv = self.key_dim, self.value_dim, self.head_v_dim
        self.q_proj = nn.Linear(self.hidden_size, kd, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, kd, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, vd, bias=False)
        if self.use_short_conv:
            self.q_conv1d = CausalDepthwiseShortConv1d(kd, self.short_conv_kernel_size)
            self.k_conv1d = CausalDepthwiseShortConv1d(kd, self.short_conv_kernel_size)
            self.v_conv1d = CausalDepthwiseShortConv1d(vd, self.short_conv_kernel_size)
        self.f_proj = nn.Sequential(
            nn.Linear(self.hidden_size, hv, bias=False),
            nn.Linear(hv, kd, bias=False),
        )
        if self.bw_rank > 0:
            self.b_proj = nn.Sequential(
                nn.Linear(self.hidden_size, self.bw_rank, bias=False),
                nn.Linear(self.bw_rank, kd, bias=False),
            )
            self.w_proj = nn.Sequential(
                nn.Linear(self.hidden_size, self.bw_rank, bias=False),
                nn.Linear(self.bw_rank, vd, bias=False),
            )
        else:
            self.b_proj = nn.Linear(self.hidden_size, kd, bias=False)
            self.w_proj = nn.Linear(self.hidden_size, vd, bias=False)
        self.g_proj = nn.Sequential(
            nn.Linear(self.hidden_size, hv, bias=False),
            nn.Linear(hv, vd, bias=True),
        )

    def _conv_prefix(self, conv_cache: dict | None, x_qkv: torch.Tensor) -> torch.Tensor | None:
        return gdn2_conv_prefix(
            conv_cache, x_qkv, self.key_dim, self.value_dim, self.short_conv_kernel_size
        )

    def _conv_tail_cache(
        self, x_qkv: torch.Tensor, prefix: torch.Tensor | None
    ) -> dict[str, torch.Tensor]:
        return gdn2_conv_tail_cache(
            x_qkv, prefix, self.key_dim, self.value_dim, self.short_conv_kernel_size
        )

    def _project_unfused(
        self,
        x,
        conv_cache=None,
        output_final_state=False,
        *,
        packed_conv_cache: bool = False,
    ):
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
            packed_in = conv_cache.get("qkv") if isinstance(conv_cache, dict) else None
            if packed_in is not None:
                c_q, c_k, c_v = torch.split(
                    packed_in.transpose(1, 2),
                    [self.key_dim, self.key_dim, self.value_dim],
                    dim=1,
                )
            else:
                c_q, c_k, c_v = conv_cache.get("q"), conv_cache.get("k"), conv_cache.get("v")
            q, qc = self.q_conv1d.forward_with_state(qp, c_q, output_final_state, "silu")
            k, kc = self.k_conv1d.forward_with_state(kp, c_k, output_final_state, "silu")
            v, vc = self.v_conv1d.forward_with_state(vp, c_v, output_final_state, "silu")
            if output_final_state:
                if packed_conv_cache:
                    new_cache = {"qkv": torch.cat([qc, kc, vc], dim=1).transpose(1, 2).contiguous()}
                else:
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

    def _project_qkv_gates(
        self,
        x,
        conv_cache=None,
        output_final_state=False,
        *,
        packed_conv_cache: bool = False,
        skip_g_up: bool = False,
        allow_raw_conv_bundle: bool = False,
    ):
        return self._project_unfused(
            x,
            conv_cache,
            output_final_state,
            packed_conv_cache=packed_conv_cache,
        )

    def _activate_gates(self, raw_g, b_logits, w_logits, dtype):
        return gdn2_activate_gates(
            raw_g,
            b_logits,
            w_logits,
            self.A_log,
            self.dt_bias,
            self.lower_bound,
            self.allow_neg_eigval,
            dtype,
        )

    def _gdn2_core(
        self,
        q,
        k,
        v,
        raw_g,
        b_in,
        w_in,
        initial_state=None,
        output_final_state=False,
        *,
        qk_l2normed=False,
        bw_activated=False,
        out_gate=None,
        outer_ckpt_exclude_o=False,
        save_o_for_replay=False,
        lowrank_gate_recompute=False,
        fuse_o_proj_fp8=False,
    ):
        if lowrank_gate_recompute:
            raw_g = self.f_up(raw_g).view(q.shape[0], q.shape[1], self.num_heads, self.head_k_dim)
            b_in = self.b_up(b_in).unflatten(-1, (self.num_heads, self.head_k_dim))
            w_in = self.w_up(w_in).unflatten(-1, (self.num_v_heads, self.head_v_dim))
            out_gate = self._eval_out_gate(out_gate, q.shape) if out_gate is not None else None
        if bw_activated:
            g = gdn2_log_gate(raw_g, self.A_log, self.dt_bias, lower_bound=self.lower_bound)
            b, w = b_in, w_in
        else:
            g, b, w = self._activate_gates(raw_g, b_in, w_in, q.dtype)
        if self.beta_guard:
            b = gdn2_apply_beta_guard(
                b, k, g, qk_l2normed=qk_l2normed, margin=self.beta_guard_margin
            )
        if self.num_v_heads > self.num_heads:
            groups = self.num_v_heads // self.num_heads
            q, k, g, b = (t.repeat_interleave(groups, dim=2) for t in (q, k, g, b))
        o, st = gdn2_recurrent_reference(
            q=q,
            k=k,
            v=v,
            g=g,
            b=b,
            w=w,
            initial_state=initial_state,
            output_final_state=output_final_state,
            scale=self.head_k_dim ** -0.5,
            qk_l2normed=qk_l2normed,
        )
        if out_gate is not None:
            o = self.o_norm(o, out_gate)
        return o, st

    def _eval_out_gate(self, gate, x_size):
        if self.fused and gate.ndim == 3:
            g_up = self.g_up
            if type(g_up) is nn.Linear and g_up.bias is not None:
                # 2D F.linear dispatches to aten::addmm (cuBLASLt fused bias epilogue),
                # avoiding a separate 3D broadcast aten::add_ pass (~10.3 ms / 8L).
                from .triton.frontend_fusion import _GDN2_FRONTEND_STATS

                _GDN2_FRONTEND_STATS["g_up_2d_addmm_hits"] += 1
                gate_2d = gate.reshape(-1, gate.shape[-1])
                return F.linear(gate_2d, g_up.weight, g_up.bias).view(
                    x_size[0], x_size[1], self.num_v_heads, self.head_v_dim
                )
            return g_up(gate).view(x_size[0], x_size[1], self.num_v_heads, self.head_v_dim)
        return gate

    def _can_fuse_o_norm_in_core(self, q) -> bool:
        q_t = q["qkv_raw"] if isinstance(q, dict) else q
        return (
            os.environ.get("GDN2_FUSED_FWD_O_NORM", "1") == "1"
            and bool(getattr(self, "_gdn2_core_supports_o_norm_fusion", False))
            and not bool(getattr(self, "_force_eager_out_norm", False))
            and bool(getattr(self.o_norm, "_gdn2_fused", False))
            and torch.is_grad_enabled()
            and q_t.is_cuda
            and self.head_v_dim <= 256
        )

    def _can_defer_conv_lowrank_to_core(self, x) -> bool:
        br = int(getattr(self, "bw_rank", 0) or 0)
        if (
            not bool(getattr(self, "fused", False))
            or not bool(getattr(self, "use_short_conv", True))
            or int(getattr(self, "short_conv_kernel_size", 4)) != 4
            or br <= 0
            or br > 256
        ):
            return False
        if not torch.is_grad_enabled() or not x.is_cuda or x.dtype != torch.bfloat16:
            return False
        if (
            self.num_v_heads != self.num_heads
            or self.head_k_dim > 64
            or (self.head_k_dim % 8) != 0
            or (self.head_v_dim % 8) != 0
            or not bool(getattr(self, "fuse_gate", True))
        ):
            return False
        if bool(getattr(self, "_force_eager_core", False)) or (
            bool(getattr(self, "_gdn2_core_inference_only", False)) and self.training
        ):
            return False
        if not self._can_fuse_o_norm_in_core(x):
            return False
        if (
            os.environ.get("GDN2_FUSED_BW_IN_KERNEL", "1") != "1"
            or os.environ.get("GDN2_BWD_FACTORED_WY", "1") != "1"
            or os.environ.get("GDN2_FUSED_BWD_INTRA_GATE", "1") != "1"
            or os.environ.get("KDA_REPLAY_REUSE", "1") != "1"
        ):
            return False
        f_up = getattr(self, "f_up", None)
        b_up = getattr(self, "b_up", None)
        w_up = getattr(self, "w_up", None)
        return (
            type(f_up) is nn.Linear
            and f_up.bias is None
            and type(b_up) is nn.Linear
            and b_up.bias is None
            and type(w_up) is nn.Linear
            and w_up.bias is None
        )

    def _can_fuse_lowrank_out_gate_in_core(self, x) -> bool:
        if os.environ.get("GDN2_FUSED_LOWRANK_OUT_GATE", "1") != "1":
            return False
        if not bool(getattr(self, "fused", False)):
            return False
        if not self._can_fuse_o_norm_in_core(x):
            return False
        g_up = getattr(self, "g_up", None)
        return type(g_up) is nn.Linear

    def _can_recompute_lowrank_gates(self, x) -> bool:
        if not bool(getattr(self, "recompute_lowrank_gates", False)):
            return False
        if not bool(getattr(self, "fused", False)) or int(getattr(self, "bw_rank", 0) or 0) <= 0:
            return False
        if not torch.is_grad_enabled() or not x.is_cuda:
            return False
        if self.num_v_heads != self.num_heads or not bool(getattr(self, "fuse_gate", True)):
            return False
        if not self._can_fuse_o_norm_in_core(x):
            return False
        if (
            os.environ.get("GDN2_FUSED_BW_IN_KERNEL", "1") != "1"
            or os.environ.get("GDN2_BWD_FACTORED_WY", "1") != "1"
            or os.environ.get("GDN2_FUSED_BWD_INTRA_GATE", "1") != "1"
            or os.environ.get("KDA_REPLAY_REUSE", "1") != "1"
        ):
            return False
        try:
            from fla.ops.kda import replay_cache

            active = getattr(replay_cache, "_ACTIVE_REPLAY", None)
            if active is not None and active.get() is not None:
                return False
        except Exception:
            pass
        f_up = getattr(self, "f_up", None)
        b_up = getattr(self, "b_up", None)
        w_up = getattr(self, "w_up", None)
        g_up = getattr(self, "g_up", None)
        return (
            type(f_up) is nn.Linear
            and f_up.bias is None
            and type(b_up) is nn.Linear
            and b_up.bias is None
            and type(w_up) is nn.Linear
            and w_up.bias is None
            and type(g_up) is nn.Linear
        )

    def _finish_pre_o(self, o, gate, x_size, *, o_normed: bool = False):
        if not o_normed:
            gate = self._eval_out_gate(gate, x_size)
            o = self.o_norm(o, gate)
        target_shape = (x_size[0], x_size[1], self.value_dim)
        if o.numel() > 1 and o.untyped_storage().size() <= o.element_size():
            if o.requires_grad:
                return _DummyShapeBridge.apply(o, target_shape)
            return o.new_empty((1,), dtype=o.dtype).expand(target_shape)
        return o.reshape(target_shape)

    def _finish(self, o, gate, x_size, *, o_normed: bool = False):
        try:
            return self.o_proj(self._finish_pre_o(o, gate, x_size, o_normed=o_normed))
        finally:
            if getattr(self.o_proj, "_pending_fused_fp8_inp", None) is not None:
                self.o_proj._pending_fused_fp8_inp = None

    def forward(self, x):
        _defer_m3a = self._can_defer_conv_lowrank_to_core(x)
        _m3a_kw = {"allow_raw_conv_bundle": True} if _defer_m3a else {}
        if self._can_recompute_lowrank_gates(x):
            q, k, v, f0, b0, w0, g0, _, qk_normed, bw_act = self._project_qkv_gates(
                x, return_lowrank_gates=True, **_m3a_kw
            )
            o, _ = self._gdn2_core(
                q, k, v, f0, b0, w0,
                output_final_state=False, qk_l2normed=qk_normed, bw_activated=bw_act,
                out_gate=g0, lowrank_gate_recompute=True, fuse_o_proj_fp8=True,
            )
            return self._finish(o, g0, x.shape, o_normed=True)
        _skip_g_up = self._can_fuse_lowrank_out_gate_in_core(x)
        q, k, v, raw_g, b_in, w_in, gate, _, qk_normed, bw_act = self._project_qkv_gates(
            x, skip_g_up=_skip_g_up, **_m3a_kw
        )
        if self._can_fuse_o_norm_in_core(q):
            gate_in = gate if (_skip_g_up and gate.ndim == 3) else self._eval_out_gate(gate, x.shape)
            o, _ = self._gdn2_core(
                q, k, v, raw_g, b_in, w_in,
                output_final_state=False, qk_l2normed=qk_normed, bw_activated=bw_act,
                out_gate=gate_in, fuse_o_proj_fp8=True,
            )
            return self._finish(o, gate_in, x.shape, o_normed=True)
        o, _ = self._gdn2_core(
            q, k, v, raw_g, b_in, w_in,
            output_final_state=False, qk_l2normed=qk_normed, bw_activated=bw_act,
        )
        return self._finish(o, gate, x.shape)

    def forward_pre_o_logical_chunk(
        self,
        x,
        memory=None,
        *,
        outer_ckpt_exclude_o: bool = False,
        save_o_for_replay: bool = False,
        output_final_state: bool = True,
        packed_conv_cache: bool = False,
        fuse_o_proj_fp8: bool = False,
    ):
        """Run logical-chunk GDN-2 up through gated output norm, before `o_proj`."""
        conv_cache = {} if memory is None else (memory.get("conv") or {})
        state = None if memory is None else memory.get("recurrent_state")
        if state is not None:
            state = state.detach()
        need_state = bool(output_final_state)
        _defer_m3a = self._can_defer_conv_lowrank_to_core(x)
        _m3a_kw = {"allow_raw_conv_bundle": True} if _defer_m3a else {}
        if self._can_recompute_lowrank_gates(x):
            q, k, v, f0, b0, w0, g0, new_conv, qk_normed, bw_act = self._project_qkv_gates(
                x,
                conv_cache=conv_cache,
                output_final_state=need_state,
                return_lowrank_gates=True,
                packed_conv_cache=packed_conv_cache,
                **_m3a_kw,
            )
            o, state = self._gdn2_core(
                q, k, v, f0, b0, w0,
                initial_state=state, output_final_state=need_state,
                qk_l2normed=qk_normed, bw_activated=bw_act,
                out_gate=g0, lowrank_gate_recompute=True,
                fuse_o_proj_fp8=fuse_o_proj_fp8,
            )
            if need_state and state is None:
                raise RuntimeError("logical GDN-2 path did not return a recurrent_state")
            return self._finish_pre_o(o, g0, x.shape, o_normed=True), (
                {
                    "conv": detach_state_tree(new_conv),
                    "recurrent_state": state.detach(),
                }
                if need_state
                else {"conv": None, "recurrent_state": None}
            )
        _skip_g_up = self._can_fuse_lowrank_out_gate_in_core(x)
        q, k, v, raw_g, b_in, w_in, gate, new_conv, qk_normed, bw_act = self._project_qkv_gates(
            x,
            conv_cache=conv_cache,
            output_final_state=need_state,
            packed_conv_cache=packed_conv_cache,
            skip_g_up=_skip_g_up,
            **_m3a_kw,
        )
        if self._can_fuse_o_norm_in_core(q):
            gate_in = gate if (_skip_g_up and gate.ndim == 3) else self._eval_out_gate(gate, x.shape)
            o, state = self._gdn2_core(
                q, k, v, raw_g, b_in, w_in,
                initial_state=state, output_final_state=need_state,
                qk_l2normed=qk_normed, bw_activated=bw_act,
                out_gate=gate_in,
                outer_ckpt_exclude_o=outer_ckpt_exclude_o,
                save_o_for_replay=save_o_for_replay,
                fuse_o_proj_fp8=fuse_o_proj_fp8,
            )
            if need_state and state is None:
                raise RuntimeError("logical GDN-2 path did not return a recurrent_state")
            return self._finish_pre_o(o, gate_in, x.shape, o_normed=True), (
                {
                    "conv": detach_state_tree(new_conv),
                    "recurrent_state": state.detach(),
                }
                if need_state
                else {"conv": None, "recurrent_state": None}
            )
        o, state = self._gdn2_core(
            q, k, v, raw_g, b_in, w_in,
            initial_state=state, output_final_state=need_state,
            qk_l2normed=qk_normed, bw_activated=bw_act,
            outer_ckpt_exclude_o=outer_ckpt_exclude_o,
            save_o_for_replay=save_o_for_replay,
        )
        if need_state and state is None:
            raise RuntimeError("logical GDN-2 path did not return a recurrent_state")
        return self._finish_pre_o(o, gate, x.shape), (
            {
                "conv": detach_state_tree(new_conv),
                "recurrent_state": state.detach(),
            }
            if need_state
            else {"conv": None, "recurrent_state": None}
        )

    def forward_logical_chunk(
        self,
        x,
        memory=None,
        *,
        output_final_state: bool = True,
        packed_conv_cache: bool = False,
    ):
        o_flat, new_memory = self.forward_pre_o_logical_chunk(
            x,
            memory=memory,
            output_final_state=output_final_state,
            packed_conv_cache=packed_conv_cache,
            fuse_o_proj_fp8=True,
        )
        try:
            return self.o_proj(o_flat), new_memory
        finally:
            if getattr(self.o_proj, "_pending_fused_fp8_inp", None) is not None:
                self.o_proj._pending_fused_fp8_inp = None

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
                for n, ch in zip(GDN2_BRANCHES, (self.key_dim, self.key_dim, self.value_dim))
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
                for n in GDN2_BRANCHES:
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
