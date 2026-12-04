"""Shared expansion of detached MLA history for routing and backward replay."""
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
        K_out,
        V_out,
        P,
        H: tl.constexpr,
        R: tl.constexpr,
        BLOCK_P: tl.constexpr,
        BK: tl.constexpr,
    ):
        pid_p = tl.program_id(0)
        bh = tl.program_id(1)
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

        kr_tile = tl.load(
            KR + bp_offs[:, None] * 16 + (offs_d[None, :] - 48),
            mask=mask_p[:, None] & (offs_d[None, :] >= 48),
            other=0.0,
        )
        k_tile = tl.where(offs_d[None, :] < 48, acc_k.to(K_out.dtype.element_ty), kr_tile)
        out_offs = (bh.to(tl.int64) * P + p_offs[:, None].to(tl.int64)) * 64 + offs_d[None, :]
        tl.store(K_out + out_offs, k_tile, mask=mask_p[:, None])
        tl.store(V_out + out_offs, acc_v.to(V_out.dtype.element_ty), mask=mask_p[:, None])


    @triton.jit
    def _fused_expand_mla_k_only_tc_kernel(
        C,
        KR,
        W,
        K_out,
        P,
        H: tl.constexpr,
        R: tl.constexpr,
        BLOCK_P: tl.constexpr,
        BK: tl.constexpr,
    ):
        pid_p = tl.program_id(0)
        bh = tl.program_id(1)
        b = bh // H
        h = bh - b * H
        p_offs = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
        mask_p = p_offs < P
        offs_d = tl.arange(0, 64)
        offs_k = tl.arange(0, BK)

        bp_offs = b.to(tl.int64) * P + p_offs.to(tl.int64)
        w_head_base = h.to(tl.int64) * (112 * R)

        acc_k = tl.zeros((BLOCK_P, 64), dtype=tl.float32)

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

        kr_tile = tl.load(
            KR + bp_offs[:, None] * 16 + (offs_d[None, :] - 48),
            mask=mask_p[:, None] & (offs_d[None, :] >= 48),
            other=0.0,
        )
        k_tile = tl.where(offs_d[None, :] < 48, acc_k.to(K_out.dtype.element_ty), kr_tile)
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


def expand_mla_prefix(prefix_compressed_kv, prefix_k_rope, kv_b_weight, *,
                      n_head, qk_nope_head_dim, v_head_dim):
    if prefix_compressed_kv.ndim != 3 or prefix_k_rope.ndim != 4:
        raise RuntimeError("compressed logical MLA memory has invalid rank")
    B, P, R = prefix_compressed_kv.shape
    H = int(n_head)
    D_nope = int(qk_nope_head_dim)
    D_v = int(v_head_dim)
    D_rope = int(prefix_k_rope.size(-1))
    if kv_b_weight.dtype != prefix_compressed_kv.dtype:
        kv_b_weight = kv_b_weight.to(dtype=prefix_compressed_kv.dtype)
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
    ):
        c2d = prefix_compressed_kv.contiguous().view(B * P, R)
        kr2d = prefix_k_rope.contiguous().view(B * P, D_rope)
        w_heads = kv_b_weight.contiguous().view(H, D_nope + D_v, R)
        k_out = torch.empty((B, H, P, D_v), device=c2d.device, dtype=c2d.dtype)
        v_out = torch.empty_like(k_out)
        cc_major = torch.cuda.get_device_capability(c2d.device)[0]
        _fused_expand_mla_prefix_tc_kernel[(triton.cdiv(P, 64), B * H)](
            c2d,
            kr2d,
            w_heads,
            k_out,
            v_out,
            P,
            H=H,
            R=R,
            BLOCK_P=64,
            BK=64 if cc_major >= 8 else 32,
            num_warps=4,
            num_stages=2 if cc_major >= 8 else 1,
        )
        return k_out, v_out
    kv = F.linear(prefix_compressed_kv, kv_b_weight)
    if (
        triton is not None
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
    return k.transpose(1, 2).contiguous(), v.transpose(1, 2).contiguous()


def expand_mla_k_only(prefix_compressed_kv, prefix_k_rope, kv_b_weight, *,
                      n_head, qk_nope_head_dim, v_head_dim):
    if prefix_compressed_kv.ndim != 3 or prefix_k_rope.ndim != 4:
        raise RuntimeError("compressed logical MLA memory has invalid rank")
    B, P, R = prefix_compressed_kv.shape
    H = int(n_head)
    D_nope = int(qk_nope_head_dim)
    D_v = int(v_head_dim)
    D_rope = int(prefix_k_rope.size(-1))
    if kv_b_weight.dtype != prefix_compressed_kv.dtype:
        kv_b_weight = kv_b_weight.to(dtype=prefix_compressed_kv.dtype)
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
    ):
        c2d = prefix_compressed_kv.contiguous().view(B * P, R)
        kr2d = prefix_k_rope.contiguous().view(B * P, D_rope)
        w_heads = kv_b_weight.contiguous().view(H, D_nope + D_v, R)
        k_out = torch.empty((B, H, P, D_nope + D_rope), device=c2d.device, dtype=c2d.dtype)
        cc_major = torch.cuda.get_device_capability(c2d.device)[0]
        _fused_expand_mla_k_only_tc_kernel[(triton.cdiv(P, 64), B * H)](
            c2d,
            kr2d,
            w_heads,
            k_out,
            P,
            H=H,
            R=R,
            BLOCK_P=64,
            BK=64 if cc_major >= 8 else 32,
            num_warps=4,
            num_stages=2 if cc_major >= 8 else 1,
        )
        return k_out
    w_k = kv_b_weight.contiguous().view(H, D_nope + D_v, R)[:, :D_nope, :].reshape(H * D_nope, R)
    k_nope = F.linear(prefix_compressed_kv, w_k).view(B, P, H, D_nope)
    k = torch.cat((k_nope, prefix_k_rope.expand(B, P, H, D_rope)), dim=-1)
    return k.transpose(1, 2).contiguous()


__all__ = ["expand_mla_prefix", "expand_mla_k_only"]
