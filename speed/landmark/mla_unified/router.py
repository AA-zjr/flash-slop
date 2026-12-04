"""Exact HISA routes: one pooled history, direct candidate offsets.

Generic over power-of-two head dims and block sizes; the fused candidate
kernel scores the M selected blocks in-register and writes the bit-packed
token mask directly (LSB-first, M*BLK//8 bytes per route tile).
"""
import torch
import triton
from ..triton_hisa import (
    _candidate_block_score_tiled_kernel, _candidate_scores_topk_pack_kernel,
    _fused_candidate_topk_packed,
    _mean_pool_blocks_kernel, _block_score_kernel, _block_score_tc_kernel,
    _validate_inputs)

_HISA_ROUTER_STATS: dict[str, int] = {
    "fused_cand_hits": 0,
    "tiled_2stage_cand_hits": 0,
}


def get_hisa_router_stats(reset: bool = False) -> dict[str, int]:
    stats = dict(_HISA_ROUTER_STATS)
    if reset:
        for k in _HISA_ROUTER_STATS:
            _HISA_ROUTER_STATS[k] = 0
    return stats

@torch.no_grad()
def build_routes(q,prefix_k=None,*,block_size=64,block_top_m=32,token_top_k=1024,route_tile=64,query_chunk=128,
                 prefix_compressed_kv=None,prefix_k_rope=None,kv_b_weight=None,
                 qk_nope_head_dim=None,v_head_dim=None):
    latent_args=(prefix_compressed_kv,prefix_k_rope,kv_b_weight,qk_nope_head_dim,v_head_dim)
    has_latent=all(x is not None for x in latent_args)
    if any(x is not None for x in latent_args) and not has_latent:
        raise ValueError("latent HISA routing requires prefix_compressed_kv, prefix_k_rope, "
                         "kv_b_weight, qk_nope_head_dim and v_head_dim together")
    if prefix_k is None:
        if not has_latent:
            raise ValueError("router requires either prefix_k or latent prefix arguments")
        from ..mla_prefix import expand_mla_k_only
        prefix_k=expand_mla_k_only(
            prefix_compressed_kv.detach(),prefix_k_rope.detach(),kv_b_weight.detach(),
            n_head=q.size(1),qk_nope_head_dim=qk_nope_head_dim,v_head_dim=v_head_dim)
    b,h,t,d,nb=_validate_inputs(q,prefix_k,block_size=block_size,
        block_top_m=block_top_m,token_top_k=token_top_k)
    if d not in (16,32,64,128) or block_size%8 or block_size&(block_size-1) \
            or block_top_m&(block_top_m-1):
        raise ValueError("router requires power-of-two D in (16,32,64,128), "
                         "power-of-two block_top_m and byte-multiple pow2 block_size")
    if t<=0 or route_tile not in (16,32,64) or t%route_tile:
        raise ValueError("router requires D64 and positive tile-aligned queries")
    if query_chunk<=0 or token_top_k>block_top_m*(block_size-1):
        raise ValueError("invalid HISA query chunk/token budget")
    if max(b*h*prefix_k.size(2)*d,b*h*(t//route_tile)*block_top_m*block_size)>=2**31:
        raise ValueError("HISA router exceeds int32 indexing")
    bh=b*h; nr=t//route_tile; chunk=min(int(query_chunk),nr)
    scale=d**-0.5; block_d=triton.next_power_of_2(d)
    routers=q[:,:,::route_tile,:].detach()
    kv=prefix_k.detach().contiguous().view(bh,-1,d)
    if has_latent:
        from ..mla_prefix import expand_mla_k_only
        r=prefix_compressed_kv.size(-1); d_rope=prefix_k_rope.size(-1)
        pooled_c=prefix_compressed_kv.detach().reshape(b,nb,block_size,r).float().mean(dim=2).to(q.dtype)
        pooled_r=prefix_k_rope.detach().reshape(b,nb,block_size,1,d_rope).float().mean(dim=2).to(q.dtype)
        pooled=expand_mla_k_only(
            pooled_c,pooled_r,kv_b_weight.detach(),
            n_head=h,qk_nope_head_dim=qk_nope_head_dim,v_head_dim=v_head_dim,
        ).contiguous().view(bh,nb,d)
    else:
        pooled=torch.empty((bh,nb,d),device=q.device,dtype=q.dtype)
        _mean_pool_blocks_kernel[(bh*nb,)](kv,pooled,*kv.stride(),*pooled.stride(),
            NUM_BLOCKS=nb,BLOCK_SIZE=block_size,D_HEAD=d,BLOCK_D=block_d,num_warps=4)
    route_parts=[]; mask_parts=[]
    for start in range(0,nr,chunk):
        nq=min(chunk,nr-start)
        qv=routers[:,:,start:start+nq,:].contiguous().view(bh,nq,d)
        bs=torch.empty((bh,nq,nb),device=q.device,dtype=torch.float32)
        bm=32 if nb<=32 else 64
        if d in (16,32,64,128) and nq>=16:
            bq=16 if nq<=16 else (32 if nq<=32 else 64)
            _block_score_tc_kernel[(bh*triton.cdiv(nq,bq),triton.cdiv(nb,bm))](
                qv,pooled,bs,scale,
                *qv.stride(),*pooled.stride(),*bs.stride(),
                NUM_QUERIES=nq,NUM_BLOCKS=nb,D_HEAD=d,
                BLOCK_Q=bq,BLOCK_D=block_d,BLOCK_M=bm,num_warps=4)
        else:
            _block_score_kernel[(bh*nq,triton.cdiv(nb,bm))](qv,pooled,bs,scale,
                *qv.stride(),*pooled.stride(),*bs.stride(),
                NUM_QUERIES=nq,NUM_BLOCKS=nb,D_HEAD=d,BLOCK_D=block_d,BLOCK_M=bm,num_warps=4)
        ids=torch.topk(bs,block_top_m,dim=-1,largest=True,sorted=True).indices
        mask=torch.empty((bh,nq,block_top_m*block_size//8),device=q.device,dtype=torch.uint8)
        if block_top_m * block_size <= 2048:
            # In-register fused score + bisect + bit-pack (56 regs, 0 spills, 75% occ,
            # ~2.2x faster than 2-stage and avoids cand_scores HBM allocation).
            _fused_candidate_topk_packed[(bh*nq,)](
                qv,kv,ids,mask,
                qv.stride(0),qv.stride(1),kv.stride(0),kv.stride(1),
                ids.stride(0),ids.stride(1),mask.stride(0),mask.stride(1),
                NQ=nq,TOPK=token_top_k,M=block_top_m,BLK=block_size,D=d,
                SCALE=scale,BISECT=25,num_warps=4)
            _HISA_ROUTER_STATS["fused_cand_hits"] += 1
        else:
            sub_chunk=min(nq,256)
            blocks_per_cta=min(4,block_top_m)
            cand_scores=torch.empty((bh,sub_chunk,block_top_m*block_size),device=q.device,dtype=torch.float32)
            for sub_start in range(0,nq,sub_chunk):
                sub_nq=min(sub_chunk,nq-sub_start)
                qv_sub=qv[:,sub_start:sub_start+sub_nq,:]
                ids_sub=ids[:,sub_start:sub_start+sub_nq,:]
                mask_sub=mask[:,sub_start:sub_start+sub_nq,:]
                cs_sub=cand_scores[:,:sub_nq,:]
                _candidate_block_score_tiled_kernel[(bh*sub_nq,triton.cdiv(block_top_m,blocks_per_cta))](
                    qv_sub,kv,ids_sub,cs_sub,
                    qv_sub.stride(0),qv_sub.stride(1),kv.stride(0),kv.stride(1),
                    ids_sub.stride(0),ids_sub.stride(1),cs_sub.stride(0),cs_sub.stride(1),
                    NQ=sub_nq,M=block_top_m,BLK=block_size,D=d,
                    BLOCKS_PER_CTA=blocks_per_cta,SCALE=scale,num_warps=2)
                _candidate_scores_topk_pack_kernel[(bh*sub_nq,)](
                    cs_sub,mask_sub,
                    cs_sub.stride(0),cs_sub.stride(1),mask_sub.stride(0),mask_sub.stride(1),
                    NQ=sub_nq,TOPK=token_top_k,M=block_top_m,BLK=block_size,
                    BISECT=25,num_warps=4)
            _HISA_ROUTER_STATS["tiled_2stage_cand_hits"] += 1
        route_parts.append(ids.view(b,h,nq,block_top_m).to(torch.int32))
        mask_parts.append(mask.view(b,h,nq,block_top_m*block_size//8))
    if len(route_parts)==1:
        return route_parts[0].contiguous(),mask_parts[0].contiguous()
    return torch.cat(route_parts,2).contiguous(),torch.cat(mask_parts,2).contiguous()
