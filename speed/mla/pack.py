from __future__ import annotations

from typing import Any

import torch

_dynamo_disable = getattr(getattr(torch, "_dynamo", None), "disable", lambda fn: fn)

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
                f"MLA pack Triton kernel {self._name!r} requires triton: "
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


# ===========================================================================
# Fusion island A: MLA K / QK+RoPE / QKV-heads packing Triton kernels
# ===========================================================================


@triton.jit
def _mla_pack_k_fwd_kernel(
    k_nope_ptr,
    k_rope_ptr,
    k_out_ptr,
    stride_kn_token,
    stride_kn_head,
    stride_kn_dim,
    stride_kr_token,
    stride_kr_dim,
    n_tokens: tl.constexpr,
    n_heads: tl.constexpr,
    nope_dim: tl.constexpr,
    rope_dim: tl.constexpr,
    qk_dim: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    token = pid // n_heads
    head = pid - token * n_heads
    offs = tl.arange(0, BLOCK)
    valid = offs < qk_dim
    is_nope = offs < nope_dim
    nope_off = token * stride_kn_token + head * stride_kn_head + offs * stride_kn_dim
    rope_off = token * stride_kr_token + (offs - nope_dim) * stride_kr_dim
    nope = tl.load(k_nope_ptr + nope_off, mask=valid & is_nope, other=0.0)
    rope = tl.load(k_rope_ptr + rope_off, mask=valid & (~is_nope), other=0.0)
    out = tl.where(is_nope, nope, rope)
    out_off = token * n_heads * qk_dim + head * qk_dim + offs
    tl.store(k_out_ptr + out_off, out, mask=valid)


@triton.jit
def _mla_pack_k_bwd_kernel(
    grad_out_ptr,
    grad_nope_ptr,
    grad_rope_ptr,
    n_tokens: tl.constexpr,
    n_heads: tl.constexpr,
    nope_dim: tl.constexpr,
    rope_dim: tl.constexpr,
    qk_dim: tl.constexpr,
    BLOCK: tl.constexpr,
):
    token = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    valid = offs < qk_dim
    is_nope = offs < nope_dim
    rope_mask = valid & (~is_nope)
    rope_acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for head in range(n_heads):
        grad_off = (token * n_heads + head) * qk_dim + offs
        grad = tl.load(grad_out_ptr + grad_off, mask=valid, other=0.0).to(tl.float32)
        nope_off = (token * n_heads + head) * nope_dim + offs
        tl.store(grad_nope_ptr + nope_off, grad, mask=valid & is_nope)
        rope_acc += tl.where(rope_mask, grad, 0.0)
    rope_idx = offs - nope_dim
    tl.store(grad_rope_ptr + token * rope_dim + rope_idx, rope_acc, mask=rope_mask)


class FusedMLAPackKFunc(torch.autograd.Function):
    @staticmethod
    def forward(ctx, k_nope, k_rope):
        B, T, H, Dn = k_nope.shape
        Dr = k_rope.size(-1)
        Dq = Dn + Dr
        out = torch.empty((B, T, H, Dq), device=k_nope.device, dtype=k_nope.dtype)
        block = triton.next_power_of_2(Dq)
        _mla_pack_k_fwd_kernel[(B * T * H,)](
            k_nope,
            k_rope,
            out,
            k_nope.stride(1),
            k_nope.stride(2),
            k_nope.stride(3),
            k_rope.stride(1),
            k_rope.stride(3),
            B * T,
            H,
            Dn,
            Dr,
            Dq,
            BLOCK=block,
            num_warps=2 if block <= 64 else 4,
        )
        ctx.shape = (B, T, H, Dn, Dr)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        B, T, H, Dn, Dr = ctx.shape
        Dq = Dn + Dr
        grad_out = grad_out.contiguous()
        grad_nope = torch.empty((B, T, H, Dn), device=grad_out.device, dtype=grad_out.dtype)
        grad_rope = torch.empty((B, T, 1, Dr), device=grad_out.device, dtype=grad_out.dtype)
        block = triton.next_power_of_2(Dq)
        _mla_pack_k_bwd_kernel[(B * T,)](
            grad_out,
            grad_nope,
            grad_rope,
            B * T,
            H,
            Dn,
            Dr,
            Dq,
            BLOCK=block,
            num_warps=2 if block <= 64 else 4,
        )
        return grad_nope, grad_rope


@_dynamo_disable
def fused_mla_pack_k(k_nope, k_rope):
    return FusedMLAPackKFunc.apply(k_nope, k_rope)


@triton.jit
def _mla_pack_qk_rope_fwd_kernel(
    q_ptr,
    k_nope_ptr,
    k_rope_ptr,
    cos_ptr,
    sin_ptr,
    q_out_ptr,
    k_out_ptr,
    k_rope_rot_ptr,
    stride_q_token,
    stride_q_head,
    stride_q_dim,
    stride_kn_token,
    stride_kn_head,
    stride_kn_dim,
    stride_kr_token,
    stride_kr_dim,
    n_tokens: tl.constexpr,
    n_heads: tl.constexpr,
    nope_dim: tl.constexpr,
    rope_dim: tl.constexpr,
    qk_dim: tl.constexpr,
    seq_len: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    token = pid // n_heads
    head = pid - token * n_heads
    pos = token % seq_len
    offs = tl.arange(0, BLOCK)
    valid = offs < qk_dim
    is_nope = offs < nope_dim
    rope_idx = offs - nope_dim
    half = rope_dim // 2
    pair = rope_idx % half
    first_half = rope_idx < half

    q_base = token * stride_q_token + head * stride_q_head
    q_nope = tl.load(q_ptr + q_base + offs * stride_q_dim, mask=valid & is_nope, other=0.0).to(
        tl.float32
    )
    q1 = tl.load(
        q_ptr + q_base + (nope_dim + pair) * stride_q_dim,
        mask=valid & (~is_nope),
        other=0.0,
    ).to(tl.float32)
    q2 = tl.load(
        q_ptr + q_base + (nope_dim + pair + half) * stride_q_dim,
        mask=valid & (~is_nope),
        other=0.0,
    ).to(tl.float32)

    k_nope_base = token * stride_kn_token + head * stride_kn_head
    kn = tl.load(
        k_nope_ptr + k_nope_base + offs * stride_kn_dim,
        mask=valid & is_nope,
        other=0.0,
    ).to(tl.float32)
    kr_base = token * stride_kr_token
    k1 = tl.load(
        k_rope_ptr + kr_base + pair * stride_kr_dim,
        mask=valid & (~is_nope),
        other=0.0,
    ).to(tl.float32)
    k2 = tl.load(
        k_rope_ptr + kr_base + (pair + half) * stride_kr_dim,
        mask=valid & (~is_nope),
        other=0.0,
    ).to(tl.float32)

    trig_off = pos * half + pair
    c = tl.load(cos_ptr + trig_off, mask=valid & (~is_nope), other=1.0).to(tl.float32)
    sn = tl.load(sin_ptr + trig_off, mask=valid & (~is_nope), other=0.0).to(tl.float32)
    qrot = tl.where(first_half, q1 * c - q2 * sn, q1 * sn + q2 * c)
    krot = tl.where(first_half, k1 * c - k2 * sn, k1 * sn + k2 * c)
    qv = tl.where(is_nope, q_nope, qrot)
    kv = tl.where(is_nope, kn, krot)
    out_base = token * n_heads * qk_dim + head * qk_dim
    tl.store(q_out_ptr + out_base + offs, qv, mask=valid)
    tl.store(k_out_ptr + out_base + offs, kv, mask=valid)
    tl.store(
        k_rope_rot_ptr + token * rope_dim + rope_idx,
        krot,
        mask=(head == 0) & valid & (~is_nope),
    )


@triton.jit
def _mla_pack_qk_rope_bwd_kernel(
    grad_q_ptr,
    grad_k_ptr,
    cos_ptr,
    sin_ptr,
    grad_q_in_ptr,
    grad_k_nope_ptr,
    grad_k_rope_ptr,
    n_tokens: tl.constexpr,
    n_heads: tl.constexpr,
    nope_dim: tl.constexpr,
    rope_dim: tl.constexpr,
    qk_dim: tl.constexpr,
    seq_len: tl.constexpr,
    BLOCK: tl.constexpr,
):
    token = tl.program_id(0)
    pos = token % seq_len
    offs = tl.arange(0, BLOCK)
    valid = offs < qk_dim
    is_nope = offs < nope_dim
    rope_mask = valid & (~is_nope)
    rope_idx = offs - nope_dim
    half = rope_dim // 2
    pair = rope_idx % half
    first_half = rope_idx < half
    trig_off = pos * half + pair
    c = tl.load(cos_ptr + trig_off, mask=rope_mask, other=1.0).to(tl.float32)
    sn = tl.load(sin_ptr + trig_off, mask=rope_mask, other=0.0).to(tl.float32)
    kr_acc = tl.zeros((BLOCK,), dtype=tl.float32)

    for head in range(n_heads):
        base = (token * n_heads + head) * qk_dim
        gqn = tl.load(grad_q_ptr + base + offs, mask=valid & is_nope, other=0.0).to(tl.float32)
        gq1 = tl.load(grad_q_ptr + base + nope_dim + pair, mask=rope_mask, other=0.0).to(tl.float32)
        gq2 = tl.load(grad_q_ptr + base + nope_dim + pair + half, mask=rope_mask, other=0.0).to(
            tl.float32
        )
        gkn = tl.load(grad_k_ptr + base + offs, mask=valid & is_nope, other=0.0).to(tl.float32)
        gk1 = tl.load(grad_k_ptr + base + nope_dim + pair, mask=rope_mask, other=0.0).to(tl.float32)
        gk2 = tl.load(grad_k_ptr + base + nope_dim + pair + half, mask=rope_mask, other=0.0).to(
            tl.float32
        )
        gqr = tl.where(first_half, gq1 * c + gq2 * sn, gq2 * c - gq1 * sn)
        gkr = tl.where(first_half, gk1 * c + gk2 * sn, gk2 * c - gk1 * sn)
        gq = tl.where(is_nope, gqn, gqr)
        tl.store(grad_q_in_ptr + base + offs, gq, mask=valid)
        kn_base = (token * n_heads + head) * nope_dim
        tl.store(grad_k_nope_ptr + kn_base + offs, gkn, mask=valid & is_nope)
        kr_acc += tl.where(rope_mask, gkr, 0.0)

    tl.store(grad_k_rope_ptr + token * rope_dim + rope_idx, kr_acc, mask=rope_mask)


class FusedMLAPackQKRoPEFunc(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k_nope, k_rope, cos, sin):
        cos = cos.contiguous()
        sin = sin.contiguous()
        B, T, H, Dq = q.shape
        Dn = k_nope.size(-1)
        Dr = k_rope.size(-1)
        if Dn + Dr != Dq:
            raise RuntimeError(f"MLA fused pack shape mismatch: {Dn}+{Dr}!={Dq}")
        q_out = torch.empty_like(q)
        k_out = torch.empty_like(q)
        k_rot = torch.empty((B, T, Dr), device=q.device, dtype=q.dtype)
        block = triton.next_power_of_2(Dq)
        _mla_pack_qk_rope_fwd_kernel[(B * T * H,)](
            q,
            k_nope,
            k_rope,
            cos,
            sin,
            q_out,
            k_out,
            k_rot,
            q.stride(1),
            q.stride(2),
            q.stride(3),
            k_nope.stride(1),
            k_nope.stride(2),
            k_nope.stride(3),
            k_rope.stride(1),
            k_rope.stride(3),
            B * T,
            H,
            Dn,
            Dr,
            Dq,
            T,
            BLOCK=block,
            num_warps=2 if block <= 64 else 4,
        )
        ctx.save_for_backward(cos, sin)
        ctx.shape = (B, T, H, Dn, Dr, Dq)
        return q_out, k_out, k_rot.unsqueeze(2)

    @staticmethod
    def backward(ctx, grad_q, grad_k, grad_k_rot_unused):
        cos, sin = ctx.saved_tensors
        B, T, H, Dn, Dr, Dq = ctx.shape
        grad_q = grad_q.contiguous()
        grad_k = grad_k.contiguous()
        gq = torch.empty_like(grad_q)
        gkn = torch.empty((B, T, H, Dn), device=grad_k.device, dtype=grad_k.dtype)
        gkr = torch.empty((B, T, Dr), device=grad_k.device, dtype=grad_k.dtype)
        block = triton.next_power_of_2(Dq)
        _mla_pack_qk_rope_bwd_kernel[(B * T,)](
            grad_q,
            grad_k,
            cos,
            sin,
            gq,
            gkn,
            gkr,
            B * T,
            H,
            Dn,
            Dr,
            Dq,
            T,
            BLOCK=block,
            num_warps=2 if block <= 64 else 4,
        )
        if grad_k_rot_unused is not None:
            cache_grad = grad_k_rot_unused.squeeze(2)
            half = Dr // 2
            c = cos.view(1, T, half).to(cache_grad.dtype)
            sn = sin.view(1, T, half).to(cache_grad.dtype)
            g1, g2 = cache_grad[..., :half], cache_grad[..., half:]
            inv = torch.cat((g1 * c + g2 * sn, g2 * c - g1 * sn), dim=-1)
            gkr = (gkr.float() + inv.float()).to(dtype=grad_k.dtype)
        return gq, gkn, gkr.unsqueeze(2), None, None


@_dynamo_disable
def fused_mla_pack_qk_rope(q, k_nope, k_rope, cos, sin):
    return FusedMLAPackQKRoPEFunc.apply(q, k_nope, k_rope, cos, sin)


@triton.jit
def _mla_pack_qkv_heads_fwd_kernel(
    q_ptr,
    kv_ptr,
    kr_ptr,
    q_out_ptr,
    k_out_ptr,
    v_out_ptr,
    stride_q_bt,
    stride_q_h,
    stride_q_d,
    stride_kv_bt,
    stride_kr_bt,
    stride_kr_d,
    seq_len: tl.constexpr,
    n_heads: tl.constexpr,
    nope_dim: tl.constexpr,
    rope_dim: tl.constexpr,
    d_head: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    bt = pid // n_heads
    head = pid - bt * n_heads
    b = bt // seq_len
    t = bt - b * seq_len
    offs = tl.arange(0, BLOCK)
    valid = offs < d_head
    is_nope = offs < nope_dim
    kv_head_stride = nope_dim + d_head

    q_val = tl.load(
        q_ptr + bt * stride_q_bt + head * stride_q_h + offs * stride_q_d,
        mask=valid,
        other=0.0,
    )
    kv_base = bt * stride_kv_bt + head * kv_head_stride
    kn = tl.load(kv_ptr + kv_base + offs, mask=valid & is_nope, other=0.0)
    kr = tl.load(
        kr_ptr + bt * stride_kr_bt + (offs - nope_dim) * stride_kr_d,
        mask=valid & (~is_nope),
        other=0.0,
    )
    v_val = tl.load(kv_ptr + kv_base + nope_dim + offs, mask=valid, other=0.0)

    dst = ((b * n_heads + head) * seq_len + t) * d_head + offs
    tl.store(q_out_ptr + dst, q_val, mask=valid)
    tl.store(k_out_ptr + dst, tl.where(is_nope, kn, kr), mask=valid)
    tl.store(v_out_ptr + dst, v_val, mask=valid)


@triton.jit
def _mla_pack_qkv_heads_bwd_kernel(
    grad_q_out_ptr,
    grad_k_out_ptr,
    grad_v_out_ptr,
    grad_q_in_ptr,
    grad_kv_in_ptr,
    grad_kr_in_ptr,
    seq_len: tl.constexpr,
    n_heads: tl.constexpr,
    nope_dim: tl.constexpr,
    rope_dim: tl.constexpr,
    d_head: tl.constexpr,
    BLOCK: tl.constexpr,
):
    bt = tl.program_id(0)
    b = bt // seq_len
    t = bt - b * seq_len
    offs = tl.arange(0, BLOCK)
    valid = offs < d_head
    is_nope = offs < nope_dim
    rope_mask = valid & (~is_nope)
    kv_head_stride = nope_dim + d_head
    rope_acc = tl.zeros((BLOCK,), dtype=tl.float32)

    for head in range(n_heads):
        src = ((b * n_heads + head) * seq_len + t) * d_head + offs
        gq = tl.load(grad_q_out_ptr + src, mask=valid, other=0.0)
        gk = tl.load(grad_k_out_ptr + src, mask=valid, other=0.0).to(tl.float32)
        gv = tl.load(grad_v_out_ptr + src, mask=valid, other=0.0)
        tl.store(grad_q_in_ptr + (bt * n_heads + head) * d_head + offs, gq, mask=valid)
        kv_base = (bt * n_heads + head) * kv_head_stride
        tl.store(grad_kv_in_ptr + kv_base + offs, gk, mask=valid & is_nope)
        tl.store(grad_kv_in_ptr + kv_base + nope_dim + offs, gv, mask=valid)
        rope_acc += tl.where(rope_mask, gk, 0.0)

    tl.store(grad_kr_in_ptr + bt * rope_dim + (offs - nope_dim), rope_acc, mask=rope_mask)


class FusedMLAPackQKVHeadsFunc(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, kv, k_rope, n_head, nope_dim, v_dim):
        B, T, H, D = q.shape
        Dr = k_rope.size(-1)
        if H != int(n_head) or int(nope_dim) + Dr != D or int(v_dim) != D:
            raise RuntimeError(
                f"MLA fused QKV heads pack mismatch: H={H}/{n_head}, D={D}, "
                f"nope={nope_dim}, rope={Dr}, v={v_dim}"
            )
        q_c = q.contiguous()
        kv_c = kv.contiguous()
        kr_c = k_rope.contiguous()
        q_out = torch.empty((B, H, T, D), device=q.device, dtype=q.dtype)
        k_out = torch.empty_like(q_out)
        v_out = torch.empty_like(q_out)
        block = triton.next_power_of_2(D)
        kv_2d = kv_c.view(B * T, H * (int(nope_dim) + D))
        q_3d = q_c.view(B * T, H, D)
        kr_2d = kr_c.view(B * T, Dr)
        _mla_pack_qkv_heads_fwd_kernel[(B * T * H,)](
            q_3d,
            kv_2d,
            kr_2d,
            q_out,
            k_out,
            v_out,
            q_3d.stride(0),
            q_3d.stride(1),
            q_3d.stride(2),
            kv_2d.stride(0),
            kr_2d.stride(0),
            kr_2d.stride(1),
            T,
            H,
            int(nope_dim),
            Dr,
            D,
            BLOCK=block,
            num_warps=2 if block <= 64 else 4,
        )
        ctx.meta = (B, T, H, int(nope_dim), Dr, D, kv.shape)
        return q_out, k_out, v_out

    @staticmethod
    def backward(ctx, grad_q, grad_k, grad_v):
        B, T, H, Dn, Dr, D, kv_shape = ctx.meta
        gq_out = grad_q.contiguous()
        gk_out = grad_k.contiguous()
        gv_out = grad_v.contiguous()
        gq_in = torch.empty((B, T, H, D), device=gq_out.device, dtype=gq_out.dtype)
        gkv_in = torch.empty(
            (B, T, H * (Dn + D)), device=gq_out.device, dtype=gq_out.dtype
        )
        gkr_in = torch.empty((B, T, 1, Dr), device=gq_out.device, dtype=gq_out.dtype)
        block = triton.next_power_of_2(D)
        _mla_pack_qkv_heads_bwd_kernel[(B * T,)](
            gq_out,
            gk_out,
            gv_out,
            gq_in,
            gkv_in,
            gkr_in,
            T,
            H,
            Dn,
            Dr,
            D,
            BLOCK=block,
            num_warps=2 if block <= 64 else 4,
        )
        return gq_in, gkv_in.view(kv_shape), gkr_in, None, None, None


@_dynamo_disable
def fused_mla_pack_qkv_heads(q, kv, k_rope, n_head, nope_dim, v_dim):
    return FusedMLAPackQKVHeadsFunc.apply(q, kv, k_rope, n_head, nope_dim, v_dim)
