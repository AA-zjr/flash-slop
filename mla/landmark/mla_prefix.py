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
    B, P, _ = prefix_compressed_kv.shape
    H = int(n_head)
    D_nope = int(qk_nope_head_dim)
    D_v = int(v_head_dim)
    D_rope = int(prefix_k_rope.size(-1))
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
