"""Exact HISA routes: one pooled history, direct candidate offsets.

Generic over power-of-two head dims and block sizes; the fused candidate
kernel scores the M selected blocks in-register and writes the bit-packed
token mask directly (LSB-first, M*BLK//8 bytes per route tile).
"""
import torch
import triton
from ..triton_hisa import (
    _fused_candidate_topk_packed, _mean_pool_blocks_kernel,
    _block_score_kernel, _block_score_tc_kernel, _validate_inputs)

@torch.no_grad()
def build_routes(q,prefix_k,*,block_size=64,block_top_m=32,token_top_k=1024,route_tile=16,query_chunk=128):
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
        _fused_candidate_topk_packed[(bh*nq,)](qv,kv,ids,mask,
            qv.stride(0),qv.stride(1),kv.stride(0),kv.stride(1),
            ids.stride(0),ids.stride(1),mask.stride(0),mask.stride(1),
            NQ=nq,TOPK=token_top_k,M=block_top_m,BLK=block_size,D=d,
            SCALE=scale,BISECT=28,num_warps=4)
        route_parts.append(ids.view(b,h,nq,block_top_m).to(torch.int32))
        mask_parts.append(mask.view(b,h,nq,block_top_m*block_size//8))
    if len(route_parts)==1:
        return route_parts[0].contiguous(),mask_parts[0].contiguous()
    return torch.cat(route_parts,2).contiguous(),torch.cat(mask_parts,2).contiguous()
