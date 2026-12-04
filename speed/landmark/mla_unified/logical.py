"""Full logical-chunk MLA operator, including detached expansion and HISA routing."""
import torch
from torch import Tensor
from .operator import _forward,_forward_fake,_validate,_backward
from .core import forward_impl,QK_DIM
from .memory import _retain_detached_compressed_mla_tail

def _history_check(x,pc,pr,rank,heads,tile,topm,tokenk,query_chunk,alignment=False):
    b,t,_=x.shape
    if pc.ndim!=3 or pc.size(0)!=b or pc.size(2)!=rank or pc.size(1)<=0 or pc.size(1)%64:
        raise ValueError("compressed prefix requires [B,P,rank], positive P multiple64")
    if pr.shape!=(b,pc.size(1),1,16):raise ValueError("invalid prefix extra-key shape")
    if any(z.device!=x.device or z.dtype!=x.dtype or not z.is_contiguous() for z in (pc,pr)):
        raise ValueError("prefix must be contiguous same-device BF16")
    if tile not in (16,32,64) or t%tile or not 0<topm<=pc.size(1)//QK_DIM or not 0<tokenk<=topm*(QK_DIM-1) or query_chunk<=0:
        raise ValueError("invalid HISA routing budgets")
    if max(b*heads*pc.size(1)*112,b*pc.size(1)*rank,b*heads*(t//tile)*topm*QK_DIM)>=2**31:raise ValueError("prefix exceeds int32 indexing")
    if alignment and (pc.data_ptr()%16 or pr.data_ptr()%16):raise ValueError("prefix requires 16-byte alignment")

@torch.library.custom_op("landmark_mla::logical",mutates_args=(),device_types="cuda")
def _logical(x:Tensor,wa:Tensor,wq:Tensor,wkv:Tensor,wo:Tensor,nq:Tensor,nkv:Tensor,
             pc:Tensor,pr:Tensor,heads:int,route_tile:int,topm:int,tokenk:int,query_chunk:int,eps:float,splits:int)->list[Tensor]:
    _validate(x,wa,wq,wkv,wo,nq,nkv,None,None,None,None,heads,route_tile,eps,splits,True)
    _history_check(x,pc,pr,nq.numel(),heads,route_tile,topm,tokenk,query_chunk,True)
    with torch.cuda.device(x.device), torch.autocast("cuda",enabled=False):
        return forward_impl(x,wa,wq,wkv,wo,nq,nkv,None,None,None,None,heads,route_tile,eps,splits,
            history=(pc,pr,topm,tokenk,query_chunk))

@_logical.register_fake
def _logical_fake(x,wa,wq,wkv,wo,nq,nkv,pc,pr,heads,route_tile,topm,tokenk,query_chunk,eps,splits):
    _history_check(x,pc,pr,nq.numel(),heads,route_tile,topm,tokenk,query_chunk)
    base=_forward_fake(x,wa,wq,wkv,wo,nq,nkv,None,None,None,None,heads,route_tile,eps,splits)
    b,t,_=x.shape
    return base+[
        torch.empty((b,heads,t//route_tile,topm),device=x.device,dtype=torch.int32),
        torch.empty((b,heads,t//route_tile,topm*QK_DIM//8),device=x.device,dtype=torch.uint8)]

def _setup(ctx,inputs,output):
    ctx.save_for_backward(*inputs[:7],*output[1:],inputs[7].detach(),inputs[8].detach())
    ctx.meta=inputs[9:]
    ctx.mark_non_differentiable(*output[1:])
    ctx.set_materialize_grads(False)

def _bwd(ctx,grad_outputs):
    if grad_outputs[0] is None:return (None,)*16
    h,tile,topm,tokenk,query_chunk,eps,splits=ctx.meta
    s=ctx.saved_tensors
    routes,selected,pc,pr=s[19],s[20],s[21],s[22]
    from ..mla_prefix import expand_mla_prefix
    pk,pv=expand_mla_prefix(pc,pr,s[3],n_head=h,qk_nope_head_dim=QK_DIM-pr.size(-1),v_head_dim=QK_DIM)
    grads=_backward(grad_outputs[0],list(s[:19]),pk,pv,routes,selected,h,tile,splits)
    return (*grads,*([None]*9))

_logical.register_autograd(_bwd,setup_context=_setup)

def mla_logical(x,wa,wq,wkv,wo,nq,nkv,*,heads,memory=None,max_history_tokens=49152,
                block_top_m=32,token_top_k=1024,route_tile=16,query_chunk=128,eps=1e-5,splits=1):
    if max_history_tokens<0 or max_history_tokens%64:raise ValueError("history retention must be nonnegative multiple64")
    pc=pr=None
    if memory is not None:
        pc=memory.get("compressed_kv");pr=memory.get("k_rope")
        if pc is None or pr is None:raise ValueError("memory requires compressed_kv and k_rope")
        if pc.ndim==3 and pc.size(1)==0:
            if pc.shape!=(x.size(0),0,nq.numel()) or pr.shape!=(x.size(0),0,1,16):
                raise ValueError("invalid empty history geometry")
            if any(z.device!=x.device or z.dtype!=x.dtype or not z.is_contiguous() for z in (pc,pr)):
                raise ValueError("invalid empty history dtype/device/strides")
            pc=pr=None
    if pc is None:
        outs=_forward(x,wa,wq,wkv,wo,nq,nkv,None,None,None,None,heads,route_tile,eps,splits)
    else:
        outs=_logical(x,wa,wq,wkv,wo,nq,nkv,pc,pr,heads,route_tile,block_top_m,token_top_k,query_chunk,eps,splits)
    b,t,_=x.shape;r=nq.numel()
    current_c=outs[3].view(b,t,r)
    current_r=outs[1][:,2*r:2*r+16].view(b,t,1,16)
    new_memory=_retain_detached_compressed_mla_tail(pc,pr,current_c,current_r,max_history_tokens=max_history_tokens)
    return outs[0],new_memory
