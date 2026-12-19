"""HISA-selected remote grouped-softmax; exact local path, detached history."""
import os
import torch
import triton
import triton.language as tl

@triton.jit
def _hisa_merge_fwd_kernel(
    Q,
    PrefixK,
    PrefixV,
    Routes,
    Selected,
    Out,
    L,
    M,
    NQ: tl.constexpr,
    NP: tl.constexpr,
    D: tl.constexpr,
    BLK: tl.constexpr,
    ROUTE_TILE: tl.constexpr,
    TOPM: tl.constexpr,
    SCALE: tl.constexpr,
):
    LOG2E: tl.constexpr = 1.4426950408889634
    LN2: tl.constexpr = 0.6931471805599453
    SCALE_LOG2: tl.constexpr = SCALE * LOG2E
    tile = tl.program_id(0)
    bh = tl.program_id(1)
    rows = tile * ROUTE_TILE + tl.arange(0, ROUTE_TILE)
    dims = tl.arange(0, D)
    cols = tl.arange(0, BLK)
    qoff = (bh * NQ + rows[:, None]) * D + dims[None, :]
    q = tl.load(Q + qoff)
    l_prev = tl.load(L + bh * NQ + rows).to(tl.float32)
    m_prev = tl.load(M + bh * NQ + rows).to(tl.float32) * LOG2E
    acc = tl.load(Out + qoff).to(tl.float32) * l_prev[:, None]
    num_tiles: tl.constexpr = NQ // ROUTE_TILE

    is_landmark = cols == BLK - 1
    packed_base = (bh * num_tiles + tile) * (TOPM * BLK // 8)

    for rank in range(0, TOPM):
        # Bit-packed selection: one byte holds 8 candidates of the route tile.
        if BLK == 64:
            mask_u64 = tl.load(
                Selected.to(tl.pointer_type(tl.uint64))
                + (bh * num_tiles + tile) * TOPM
                + rank
            )
            mask_real = mask_u64 & 0x7FFFFFFFFFFFFFFF
            active = mask_real != 0
            selected = ((mask_real >> cols.to(tl.uint64)) & 1) != 0
        else:
            byte = tl.load(Selected + packed_base + (rank * BLK + cols) // 8)
            selected = ((byte >> ((rank * BLK + cols) % 8)) & 1) != 0
            selected = selected & ~is_landmark
            active = tl.sum(selected.to(tl.int32), axis=0) > 0
        if active:
            block_id = tl.load(Routes + (bh * num_tiles + tile) * TOPM + rank)
            koff = (bh * NP + block_id * BLK + cols[:, None]) * D + dims[None, :]
            keep_k = selected | is_landmark
            k = tl.load(PrefixK + koff, mask=keep_k[:, None], other=0.0)
            qk = tl.dot(q, tl.trans(k), allow_tf32=False) * SCALE_LOG2
            landmark_qk = tl.max(tl.where(is_landmark[None, :], qk, -float("inf")), axis=1)
            normal_qk = tl.where(selected[None, :], qk, -float("inf"))
            normal_m = tl.max(normal_qk, axis=1)
            normal_p = tl.math.exp2(normal_qk - normal_m[:, None])
            inv_denom = 1.0 / tl.maximum(tl.sum(normal_p, axis=1), 1.0e-20)
            v = tl.load(PrefixV + koff, mask=selected[:, None], other=0.0)

            m_curr = tl.maximum(m_prev, landmark_qk)
            alpha = tl.math.exp2(m_prev - m_curr)
            remote_mass = tl.math.exp2(landmark_qk - m_curr)
            l_prev = l_prev * alpha + remote_mass
            acc = acc * alpha[:, None]
            row_scale = remote_mass * inv_denom
            acc += tl.dot((normal_p * row_scale[:, None]).to(q.dtype), v, allow_tf32=False)
            m_prev = m_curr

    tl.store(Out + qoff, acc * (1.0 / l_prev)[:, None])
    tl.store(L + bh * NQ + rows, l_prev)
    tl.store(M + bh * NQ + rows, m_prev * LN2)

@triton.jit
def _hisa_dq_kernel(
    Q,
    PrefixK,
    PrefixV,
    Routes,
    Selected,
    Delta,
    DO,
    L,
    M,
    DQ,
    NQ: tl.constexpr,
    NP: tl.constexpr,
    D: tl.constexpr,
    BLK: tl.constexpr,
    ROUTE_TILE: tl.constexpr,
    TOPM: tl.constexpr,
    SCALE: tl.constexpr,
):
    LOG2E: tl.constexpr = 1.4426950408889634
    SCALE_LOG2: tl.constexpr = SCALE * LOG2E
    tile = tl.program_id(0)
    bh = tl.program_id(1)
    rows = tile * ROUTE_TILE + tl.arange(0, ROUTE_TILE)
    dims = tl.arange(0, D)
    cols = tl.arange(0, BLK)
    qoff = (bh * NQ + rows[:, None]) * D + dims[None, :]
    q = tl.load(Q + qoff)
    do = tl.load(DO + qoff)
    delta = tl.load(Delta + bh * NQ + rows).to(tl.float32)
    m_log2 = tl.load(M + bh * NQ + rows).to(tl.float32) * LOG2E
    inv_l = 1.0 / tl.load(L + bh * NQ + rows).to(tl.float32)
    dq = tl.zeros((ROUTE_TILE, D), dtype=tl.float32)
    num_tiles: tl.constexpr = NQ // ROUTE_TILE
    is_landmark = cols == BLK - 1
    packed_base = (bh * num_tiles + tile) * (TOPM * BLK // 8)

    for rank in range(0, TOPM):
        # Bit-packed selection: one byte holds 8 candidates of the route tile.
        if BLK == 64:
            mask_u64 = tl.load(
                Selected.to(tl.pointer_type(tl.uint64))
                + (bh * num_tiles + tile) * TOPM
                + rank
            )
            mask_real = mask_u64 & 0x7FFFFFFFFFFFFFFF
            active = mask_real != 0
            selected = ((mask_real >> cols.to(tl.uint64)) & 1) != 0
        else:
            byte = tl.load(Selected + packed_base + (rank * BLK + cols) // 8)
            selected = ((byte >> ((rank * BLK + cols) % 8)) & 1) != 0
            selected = selected & ~is_landmark
            active = tl.sum(selected.to(tl.int32), axis=0) > 0
        if active:
            block_id = tl.load(Routes + (bh * num_tiles + tile) * TOPM + rank)
            koff = (bh * NP + block_id * BLK + cols[:, None]) * D + dims[None, :]
            keep_k = selected | is_landmark
            k = tl.load(PrefixK + koff, mask=keep_k[:, None], other=0.0)
            v = tl.load(PrefixV + koff, mask=selected[:, None], other=0.0)
            qk = tl.dot(q, tl.trans(k), allow_tf32=False) * SCALE_LOG2
            landmark_qk = tl.max(tl.where(is_landmark[None, :], qk, -float("inf")), axis=1)
            normal_qk = tl.where(selected[None, :], qk, -float("inf"))
            normal_m = tl.max(normal_qk, axis=1)
            cond = tl.math.exp2(normal_qk - normal_m[:, None])
            cond = cond * (1.0 / tl.maximum(tl.sum(cond, axis=1), 1.0e-20))[:, None]
            gate = tl.math.exp2(landmark_qk - m_log2) * inv_l
            dp = tl.dot(do, tl.trans(v), allow_tf32=False)
            avg = tl.sum(cond * dp, axis=1)
            p = gate[:, None] * cond
            ds = tl.where(
                is_landmark[None, :],
                gate[:, None] * (avg - delta)[:, None],
                p * (dp - avg[:, None]),
            )
            dq += tl.dot(ds.to(q.dtype), k, allow_tf32=False)

    dq_existing = tl.load(DQ + qoff).to(tl.float32)
    tl.store(DQ + qoff, dq_existing + dq * SCALE)

_STATS = dict(route_calls=0, forward_calls=0, backward_calls=0, block_top_m=0, token_top_k=0, route_tile=0)
def get_hisa_runtime_stats(reset=False):
    result = dict(_STATS)
    if reset:
        for name in ("route_calls", "forward_calls", "backward_calls"): _STATS[name] = 0
    return result

def validate_hisa_config(config):
    if not bool(getattr(config, "hisa_enabled", False)): return
    if not config.landmark_enabled or config.landmark_backend != "triton" or not config.mla_use_nope:
        raise RuntimeError("HISA requires Triton NoPE Landmark attention")
    if config.logical_context_size <= config.block_size or config.landmark_remote_top_m <= 0:
        raise RuntimeError("HISA requires detached logical history and sparse remote mode")
    if config.landmark_block_size != 64 or config.mla_qk_nope_head_dim + config.mla_qk_rope_head_dim != 64 or config.mla_v_head_dim != 64:
        raise RuntimeError("HISA supports block64 and Q/K/V head dimension64")
    if config.landmark_remote_route_tile not in (16,32,64) or config.block_size % config.landmark_remote_route_tile:
        raise RuntimeError("HISA route tile must be 16,32,64 and divide physical length")
    if config.hisa_block_top_m not in (16,32,64) or config.hisa_block_top_m > config.block_size // 64:
        raise RuntimeError("HISA coarse block budget must be 16,32,64 and fit first prefix")
    if not 0 <= config.hisa_token_top_k <= config.hisa_block_top_m * 63:
        raise RuntimeError("HISA selected real-token budget must be in [0, block_top_m * 63]")
    if os.environ.get("LANDMARK_BWD_IMPL", "split").lower() != "split":
        raise RuntimeError("HISA requires split backward")
    if os.environ.get("USE_TORCH_COMPILE","0") == "1" or os.environ.get("CUDA_GRAPH_MODEL","0") == "1":
        raise RuntimeError("HISA logical state requires eager execution")

@torch.no_grad()
def build_hisa_routes(
    q,
    prefix_k=None,
    *,
    block_size=64,
    block_top_m=32,
    token_top_k=1024,
    route_tile=64,
    query_chunk=128,
    prefix_compressed_kv=None,
    prefix_k_rope=None,
    kv_b_weight=None,
    qk_nope_head_dim=None,
    v_head_dim=None,
):
    from .mla_unified.router import build_routes
    if route_tile not in (16,32,64) or q.size(2) % route_tile:
        raise ValueError("HISA route tile must divide queries")
    if query_chunk <= 0: raise ValueError("HISA query chunk must be positive")
    if not 0 < token_top_k <= block_top_m * (block_size - 1):
        raise ValueError("HISA budget must count real tokens only")
    result = build_routes(
        q,
        prefix_k,
        block_size=block_size,
        block_top_m=block_top_m,
        token_top_k=token_top_k,
        route_tile=route_tile,
        query_chunk=query_chunk,
        prefix_compressed_kv=prefix_compressed_kv,
        prefix_k_rope=prefix_k_rope,
        kv_b_weight=kv_b_weight,
        qk_nope_head_dim=qk_nope_head_dim,
        v_head_dim=v_head_dim,
    )
    _STATS.update(route_calls=_STATS["route_calls"]+1,block_top_m=block_top_m,token_top_k=token_top_k,route_tile=route_tile)
    return result

class _HISARemoteAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx,q,k,v,pk,pv,routes,selected,route_tile,block_size,scale,prefix_latent,prefix_rope,prefix_weight):
        from . import triton_exact as exact
        q,k,v,pk,pv,routes,selected=[x.contiguous() for x in (q,k,v,pk.detach(),pv.detach(),routes,selected)]
        B,H,T,D=q.shape
        if D not in (16,32,64,128) or block_size not in (32,64,128) or T%block_size \
                or route_tile not in (16,32,64) or T%route_tile:
            raise ValueError("HISA attention requires supported D/block sizes, block-aligned queries and valid route tile")
        if not q.is_cuda or q.dtype not in (torch.float16,torch.bfloat16):
            raise ValueError("HISA attention requires CUDA FP16/BF16")
        if k.shape!=q.shape or v.shape!=q.shape or pk.shape!=pv.shape or pk.shape[:2]!=(B,H) or pk.shape[-1]!=D or pk.shape[2]%block_size:
            raise ValueError("HISA attention tensor geometry mismatch")
        if any(x.device!=q.device or x.dtype!=q.dtype for x in (k,v,pk,pv)):
            raise ValueError("HISA attention tensor dtype/device mismatch")
        topm=routes.shape[-1]
        if routes.shape!=(B,H,T//route_tile,topm) or selected.shape!=(*routes.shape[:-1],topm*block_size//8):
            raise ValueError("HISA routes/selected mask geometry mismatch")
        if routes.dtype!=torch.int32 or selected.dtype!=torch.uint8:
            raise ValueError("HISA routes must be int32 and selected mask uint8")
        out=torch.empty_like(q)
        l=torch.empty((B*H,T),device=q.device,dtype=torch.float32); m=torch.empty_like(l)
        exact._fwd_kernel[(T//block_size,B*H,1)](q,k,v,float(scale),out,
            *q.stride(),*k.stride(),*v.stride(),*out.stride(),l,m,B,H,T,T,
            BLOCK=block_size,BLOCK_DMODEL=D,N_PREFIX_Q=0,
            num_warps=4 if D<=64 else 8,
            num_stages=2 if torch.cuda.get_device_capability(q.device)[0]>=8 else 1)
        _hisa_merge_fwd_kernel[(T//route_tile,B*H)](q,pk,pv,routes,selected,out,l,m,
            NQ=T,NP=pk.size(2),D=D,BLK=block_size,ROUTE_TILE=route_tile,TOPM=topm,SCALE=float(scale),
            num_warps=4,num_stages=3 if route_tile==16 else 2)
        ctx.recompute_prefix = prefix_latent is not None
        if ctx.recompute_prefix:
            history = (prefix_latent.detach(), prefix_rope.detach(), prefix_weight.detach())
        else:
            history = (pk, pv, None)
        ctx.save_for_backward(q,k,v,*history,routes,selected,out,l,m)
        ctx.autocast_enabled = torch.is_autocast_enabled("cuda")
        ctx.autocast_dtype = torch.get_autocast_dtype("cuda")
        ctx.route_tile=route_tile; ctx.block_size=block_size; ctx.scale=float(scale)
        _STATS["forward_calls"]+=1
        return out
    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx,do):
        from .triton_split import split_backward
        q,k,v,hist_a,hist_b,hist_weight,routes,selected,out,l,m=ctx.saved_tensors
        do=do.contiguous()
        dq,dk,dv,delta=split_backward(q,k,v,out,do,l,m,block_size=ctx.block_size,scale=ctx.scale,return_delta=True)
        if ctx.recompute_prefix:
            from .mla_prefix import expand_mla_prefix
            with torch.autocast("cuda", enabled=ctx.autocast_enabled, dtype=ctx.autocast_dtype):
                pk,pv=expand_mla_prefix(hist_a,hist_b,hist_weight,
                    n_head=q.size(1),qk_nope_head_dim=q.size(-1)-hist_b.size(-1),v_head_dim=q.size(-1))
        else:
            pk,pv=hist_a,hist_b
        _hisa_dq_kernel[(q.size(2)//ctx.route_tile,q.size(0)*q.size(1))](
            q,pk,pv,routes,selected,delta,do,l,m,dq,NQ=q.size(2),NP=pk.size(2),D=q.size(-1),
            BLK=ctx.block_size,ROUTE_TILE=ctx.route_tile,TOPM=routes.size(-1),SCALE=ctx.scale,
            num_warps=4,num_stages=2)
        _STATS["backward_calls"]+=1
        return dq,dk,dv,None,None,None,None,None,None,None,None,None,None

def hisa_remote_attention(q,k,v,prefix_k,prefix_v,routes,selected,*,route_tile=64,block_size=64,scale=None,
                          prefix_compressed_kv=None,prefix_k_rope=None,prefix_weight=None):
    inputs=(prefix_compressed_kv,prefix_k_rope,prefix_weight)
    if any(x is not None for x in inputs) and not all(x is not None for x in inputs):
        raise ValueError("compressed history, RoPE and weight must be supplied together")
    if prefix_compressed_kv is not None:
        B,H,NP,D=prefix_k.shape
        if (prefix_compressed_kv.ndim!=3 or prefix_compressed_kv.shape[:2]!=(B,NP)
            or prefix_k_rope.ndim!=4 or prefix_k_rope.shape[:3]!=(B,NP,1)
            or prefix_weight.shape!=(H*(2*D-prefix_k_rope.size(-1)),prefix_compressed_kv.size(-1))):
            raise ValueError("compressed history geometry mismatch")
        if any(x.device!=q.device for x in inputs):
            raise ValueError("compressed history must share query device")
    return _HISARemoteAttention.apply(q,k,v,prefix_k,prefix_v,routes,selected,route_tile,
        block_size, scale or (q.size(-1)**-0.5),*inputs)
