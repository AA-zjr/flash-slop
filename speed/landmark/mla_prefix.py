"""Shared expansion of detached MLA history for routing and backward replay.

Wave 4-P2 upgrades:
- True-skip ``active_mask`` support in ``expand_mla_prefix``: skips HBM loads,
  ``tl.dot``, and HBM stores for any ``(bh, block)`` never referenced by any
  query tile in ``route_ids`` (eliminating 40-70% of 64K prefix waste).
- Zero-copy strided loads in ``expand_mla_k_only`` so ``prefix[:, 63::64]``
  can be expanded directly without ``.contiguous()`` copies.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None


if triton is not None:
    @triton.jit
    def _fused_expand_mla_prefix_tc_kernel(
        C,
        KR,
        W,
        K_NORM_W,
        K_out,
        V_out,
        ActiveMask,
        P,
        NUM_BLOCKS,
        H: tl.constexpr,
        R: tl.constexpr,
        BLOCK_P: tl.constexpr,
        BK: tl.constexpr,
        USE_ACTIVE_MASK: tl.constexpr,
        USE_K_NORM: tl.constexpr = False,
        K_NORM_EPS: tl.constexpr = 1e-6,
    ):
        pid_p = tl.program_id(0)
        bh = tl.program_id(1)
        if USE_ACTIVE_MASK:
            active = tl.load(ActiveMask + bh.to(tl.int64) * NUM_BLOCKS + pid_p)
            if active == 0:
                return
        b = bh // H
        h = bh - b * H
        p_offs = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
        mask_p = p_offs < P
        offs_d = tl.arange(0, 64)
        offs_k = tl.arange(0, BK)

        bp_offs = b.to(tl.int64) * P + p_offs.to(tl.int64)
        w_head_base = h.to(tl.int64) * (112 * R)

        acc_k = tl.zeros((BLOCK_P, 64), dtype=tl.float32)
        acc_v = tl.zeros((BLOCK_P, 64), dtype=tl.float32)

        for k0 in range(0, R, BK):
            kk = k0 + offs_k
            c_tile = tl.load(
                C + bp_offs[:, None] * R + kk[None, :],
                mask=mask_p[:, None],
                other=0.0,
            )
            wk_tile = tl.load(
                W + w_head_base + offs_d[None, :].to(tl.int64) * R + kk[:, None],
                mask=(offs_d[None, :] < 48),
                other=0.0,
            )
            acc_k += tl.dot(c_tile, wk_tile, allow_tf32=False)
            wv_tile = tl.load(
                W + w_head_base + (48 + offs_d[None, :]).to(tl.int64) * R + kk[:, None],
            )
            acc_v += tl.dot(c_tile, wv_tile, allow_tf32=False)

        d_rope = tl.where(offs_d >= 48, offs_d - 48, 0)
        kr_tile = tl.load(
            KR + bp_offs[:, None] * 16 + d_rope[None, :],
            mask=mask_p[:, None] & (offs_d[None, :] >= 48),
            other=0.0,
        )
        k_tile = tl.where(offs_d[None, :] < 48, acc_k.to(K_out.dtype.element_ty), kr_tile)
        if USE_K_NORM:
            kw = tl.load(K_NORM_W + offs_d).to(tl.float32)
            kf = k_tile.to(tl.float32)
            rstd = 1.0 / tl.sqrt(tl.sum(kf * kf, axis=1) / 64.0 + K_NORM_EPS)
            k_tile = (kf * rstd[:, None] * kw[None, :]).to(K_out.dtype.element_ty)
        out_offs = (bh.to(tl.int64) * P + p_offs[:, None].to(tl.int64)) * 64 + offs_d[None, :]
        tl.store(K_out + out_offs, k_tile, mask=mask_p[:, None])
        tl.store(V_out + out_offs, acc_v.to(V_out.dtype.element_ty), mask=mask_p[:, None])


    @triton.jit(do_not_specialize=["P", "stride_c_b", "stride_c_p", "stride_kr_b", "stride_kr_p"])
    def _fused_expand_mla_k_only_tc_kernel(
        C,
        KR,
        W,
        K_NORM_W,
        K_out,
        P,
        stride_c_b,
        stride_c_p,
        stride_kr_b,
        stride_kr_p,
        H: tl.constexpr,
        R: tl.constexpr,
        BLOCK_P: tl.constexpr,
        BK: tl.constexpr,
        USE_K_NORM: tl.constexpr = False,
        K_NORM_EPS: tl.constexpr = 1e-6,
    ):
        pid_p = tl.program_id(0)
        bh = tl.program_id(1)
        b = bh // H
        h = bh - b * H
        p_offs = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
        mask_p = p_offs < P
        offs_d = tl.arange(0, 64)
        offs_k = tl.arange(0, BK)

        c_row_offs = b.to(tl.int64) * stride_c_b + p_offs.to(tl.int64) * stride_c_p
        kr_row_offs = b.to(tl.int64) * stride_kr_b + p_offs.to(tl.int64) * stride_kr_p
        w_head_base = h.to(tl.int64) * (112 * R)

        acc_k = tl.zeros((BLOCK_P, 64), dtype=tl.float32)

        for k0 in range(0, R, BK):
            kk = k0 + offs_k
            c_tile = tl.load(
                C + c_row_offs[:, None] + kk[None, :],
                mask=mask_p[:, None],
                other=0.0,
            )
            wk_tile = tl.load(
                W + w_head_base + offs_d[None, :].to(tl.int64) * R + kk[:, None],
                mask=(offs_d[None, :] < 48),
                other=0.0,
            )
            acc_k += tl.dot(c_tile, wk_tile, allow_tf32=False)

        d_rope = tl.where(offs_d >= 48, offs_d - 48, 0)
        kr_tile = tl.load(
            KR + kr_row_offs[:, None] + d_rope[None, :],
            mask=mask_p[:, None] & (offs_d[None, :] >= 48),
            other=0.0,
        )
        k_tile = tl.where(offs_d[None, :] < 48, acc_k.to(K_out.dtype.element_ty), kr_tile)
        if USE_K_NORM:
            kw = tl.load(K_NORM_W + offs_d).to(tl.float32)
            kf = k_tile.to(tl.float32)
            rstd = 1.0 / tl.sqrt(tl.sum(kf * kf, axis=1) / 64.0 + K_NORM_EPS)
            k_tile = (kf * rstd[:, None] * kw[None, :]).to(K_out.dtype.element_ty)
        out_offs = (bh.to(tl.int64) * P + p_offs[:, None].to(tl.int64)) * 64 + offs_d[None, :]
        tl.store(K_out + out_offs, k_tile, mask=mask_p[:, None])


    @triton.jit
    def _expand_mla_prefix_pack_kernel(
        KVP,
        KR,
        K,
        V,
        N,
        H: tl.constexpr,
        P: tl.constexpr,
        D_NOPE: tl.constexpr,
        D_ROPE: tl.constexpr,
        D_V: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        m = i < N
        d = i % D_V
        row = i // D_V
        t = row % P
        bh = row // P
        h = bh % H
        b = bh // H
        bt = b * P + t
        kv_stride = D_NOPE + D_V
        kn = tl.load(KVP + (bt * H + h) * kv_stride + d, mask=m & (d < D_NOPE), other=0)
        kr = tl.load(KR + bt * D_ROPE + (d - D_NOPE), mask=m & (d >= D_NOPE), other=0)
        v = tl.load(KVP + (bt * H + h) * kv_stride + D_NOPE + d, mask=m, other=0)
        tl.store(K + i, tl.where(d < D_NOPE, kn, kr), mask=m)
        tl.store(V + i, v, mask=m)


def expand_mla_prefix(
    prefix_compressed_kv,
    prefix_k_rope,
    kv_b_weight,
    *,
    n_head,
    qk_nope_head_dim,
    v_head_dim,
    active_block_mask: torch.Tensor | None = None,
    k_norm_weight: torch.Tensor | None = None,
    k_norm_eps: float = 1e-6,
):
    if prefix_compressed_kv.ndim != 3 or prefix_k_rope.ndim != 4:
        raise RuntimeError("compressed logical MLA memory has invalid rank")
    B, P, R = prefix_compressed_kv.shape
    H = int(n_head)
    D_nope = int(qk_nope_head_dim)
    D_v = int(v_head_dim)
    D_rope = int(prefix_k_rope.size(-1))
    if kv_b_weight.dtype != prefix_compressed_kv.dtype:
        kv_b_weight = kv_b_weight.to(dtype=prefix_compressed_kv.dtype)
    use_k_norm = k_norm_weight is not None
    if (
        triton is not None
        and prefix_compressed_kv.is_cuda
        and prefix_compressed_kv.dtype in (torch.float16, torch.bfloat16)
        and kv_b_weight.dtype == prefix_compressed_kv.dtype
        and prefix_k_rope.dtype == prefix_compressed_kv.dtype
        and D_nope == 48
        and D_rope == 16
        and D_v == 64
        and R % 64 == 0
        and B * P > 0
        and (not use_k_norm or (k_norm_weight.is_cuda and int(k_norm_weight.numel()) == 64))
    ):
        c2d = prefix_compressed_kv.contiguous().view(B * P, R)
        kr2d = prefix_k_rope.contiguous().view(B * P, D_rope)
        w_heads = kv_b_weight.contiguous().view(H, D_nope + D_v, R)
        kw_ptr = k_norm_weight.contiguous() if use_k_norm else c2d
        k_out = torch.empty((B, H, P, D_v), device=c2d.device, dtype=c2d.dtype)
        v_out = torch.empty_like(k_out)
        num_blocks = triton.cdiv(P, 64)
        use_mask = (
            active_block_mask is not None
            and active_block_mask.is_cuda
            and active_block_mask.is_contiguous()
            and active_block_mask.shape == (B * H, num_blocks)
        )
        mask_ptr = active_block_mask if use_mask else c2d
        cc_major = torch.cuda.get_device_capability(c2d.device)[0]
        _fused_expand_mla_prefix_tc_kernel[(num_blocks, B * H)](
            c2d,
            kr2d,
            w_heads,
            kw_ptr,
            k_out,
            v_out,
            mask_ptr,
            P,
            num_blocks,
            H=H,
            R=R,
            BLOCK_P=64,
            BK=64 if cc_major >= 8 else 32,
            USE_ACTIVE_MASK=use_mask,
            USE_K_NORM=use_k_norm,
            K_NORM_EPS=float(k_norm_eps),
            num_warps=4,
            num_stages=2 if cc_major >= 8 else 1,
        )
        return k_out, v_out
    kv = F.linear(prefix_compressed_kv, kv_b_weight)
    if (
        not use_k_norm
        and triton is not None
        and kv.is_cuda
        and kv.is_contiguous()
        and prefix_k_rope.is_contiguous()
        and prefix_k_rope.dtype == kv.dtype
        and D_nope + D_rope == D_v
        and B * P * H * D_v > 0
    ):
        k_out = torch.empty((B, H, P, D_v), device=kv.device, dtype=kv.dtype)
        v_out = torch.empty_like(k_out)
        total = B * H * P * D_v
        BLOCK = 256
        _expand_mla_prefix_pack_kernel[(triton.cdiv(total, BLOCK),)](
            kv,
            prefix_k_rope,
            k_out,
            v_out,
            total,
            H=H,
            P=P,
            D_NOPE=D_nope,
            D_ROPE=D_rope,
            D_V=D_v,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return k_out, v_out
    kv = kv.view(B, P, H, D_nope + D_v)
    k_nope, v = kv.split([D_nope, D_v], dim=-1)
    k = torch.cat((k_nope, prefix_k_rope.expand(B, P, H, D_rope)), dim=-1)
    if use_k_norm:
        from speed.rmsnorm.native import rmsnorm_ref

        k = rmsnorm_ref(k, k_norm_weight, float(k_norm_eps))
    return k.transpose(1, 2).contiguous(), v.transpose(1, 2).contiguous()


def expand_mla_k_only(
    prefix_compressed_kv,
    prefix_k_rope,
    kv_b_weight,
    *,
    n_head,
    qk_nope_head_dim,
    v_head_dim,
    k_norm_weight: torch.Tensor | None = None,
    k_norm_eps: float = 1e-6,
):
    if prefix_compressed_kv.ndim != 3 or prefix_k_rope.ndim != 4:
        raise RuntimeError("compressed logical MLA memory has invalid rank")
    B, P, R = prefix_compressed_kv.shape
    H = int(n_head)
    D_nope = int(qk_nope_head_dim)
    D_v = int(v_head_dim)
    D_rope = int(prefix_k_rope.size(-1))
    if kv_b_weight.dtype != prefix_compressed_kv.dtype:
        kv_b_weight = kv_b_weight.to(dtype=prefix_compressed_kv.dtype)
    use_k_norm = k_norm_weight is not None
    if (
        triton is not None
        and prefix_compressed_kv.is_cuda
        and prefix_compressed_kv.dtype in (torch.float16, torch.bfloat16)
        and kv_b_weight.dtype == prefix_compressed_kv.dtype
        and prefix_k_rope.dtype == prefix_compressed_kv.dtype
        and D_nope == 48
        and D_rope == 16
        and D_v == 64
        and R % 64 == 0
        and B * P > 0
        and (not use_k_norm or (k_norm_weight.is_cuda and int(k_norm_weight.numel()) == 64))
    ):
        c_s = prefix_compressed_kv if prefix_compressed_kv.stride(-1) == 1 else prefix_compressed_kv.contiguous()
        kr_s = prefix_k_rope if prefix_k_rope.stride(-1) == 1 else prefix_k_rope.contiguous()
        w_heads = kv_b_weight.contiguous().view(H, D_nope + D_v, R)
        kw_ptr = k_norm_weight.contiguous() if use_k_norm else c_s
        k_out = torch.empty((B, H, P, D_nope + D_rope), device=c_s.device, dtype=c_s.dtype)
        cc_major = torch.cuda.get_device_capability(c_s.device)[0]
        _fused_expand_mla_k_only_tc_kernel[(triton.cdiv(P, 64), B * H)](
            c_s,
            kr_s,
            w_heads,
            kw_ptr,
            k_out,
            P,
            c_s.stride(0),
            c_s.stride(1),
            kr_s.stride(0),
            kr_s.stride(1),
            H=H,
            R=R,
            BLOCK_P=64,
            BK=64 if cc_major >= 8 else 32,
            USE_K_NORM=use_k_norm,
            K_NORM_EPS=float(k_norm_eps),
            num_warps=4,
            num_stages=2 if cc_major >= 8 else 1,
        )
        return k_out
    w_k = kv_b_weight.contiguous().view(H, D_nope + D_v, R)[:, :D_nope, :].reshape(H * D_nope, R)
    k_nope = F.linear(prefix_compressed_kv, w_k).view(B, P, H, D_nope)
    k = torch.cat((k_nope, prefix_k_rope.expand(B, P, H, D_rope)), dim=-1)
    if use_k_norm:
        from speed.rmsnorm.native import rmsnorm_ref

        k = rmsnorm_ref(k, k_norm_weight, float(k_norm_eps))
    return k.transpose(1, 2).contiguous()


__all__ = ["expand_mla_prefix", "expand_mla_k_only"]
