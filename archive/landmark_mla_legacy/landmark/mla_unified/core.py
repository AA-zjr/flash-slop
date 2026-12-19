"""One full MLA forward/backward pipeline; all temporaries belong to the call."""
import torch,triton
from . import pointwise as pw
from .splitq import dkdv
from .. import triton_exact as ex,triton_split as sp

# NoPE MLA packed qk head dim (48 nope + 16 rope); locked by the pointwise
# packing kernels and the weight-geometry validation in operator._validate.
QK_DIM=64

def forward_impl(x,wa,wq,wkv,wo,nq,nkv,pk,pv,routes,selected,heads,route_tile,eps,splits,history=None):
    b,t,c=x.shape;h=heads;m=b*t;r=nq.numel();length=2*r+16+h
    a=torch.mm(x.view(m,c),wa.t())
    qn=torch.empty((m,r),device=x.device,dtype=x.dtype);kn=torch.empty_like(qn)
    rs=torch.empty((2,m),device=x.device,dtype=torch.float32)
    pw.norm_fwd[(triton.cdiv(m,4),2)](a,nq,nkv,qn,kn,rs,m,r,length,eps,4,num_warps=4)
    qp=torch.mm(qn,wq.t());kvp=torch.mm(kn,wkv.t())
    q=torch.empty((b,h,t,QK_DIM),device=x.device,dtype=x.dtype);k=torch.empty_like(q);v=torch.empty_like(q)
    pw.pack_fwd[(triton.cdiv(q.numel(),1024),)](qp,kvp,a,q,k,v,q.numel(),h,t,r,length,1024)
    del qp,kvp
    if history is not None:
        pc,pr,topm,tokenk,query_chunk=history
        plen=pc.size(1)
        expanded=torch.mm(pc.view(b*plen,r),wkv.t())
        pk=torch.empty((b,h,plen,QK_DIM),device=x.device,dtype=x.dtype);pv=torch.empty_like(pk)
        pw.prefix_pack[(triton.cdiv(pk.numel(),1024),)](expanded,pr,pk,pv,pk.numel(),h,plen,1024)
        del expanded
        from .router import build_routes as build_hisa_routes
        routes,selected=build_hisa_routes(q,pk,block_top_m=topm,token_top_k=tokenk,
            route_tile=route_tile,query_chunk=query_chunk,
            prefix_compressed_kv=pc,prefix_k_rope=pr,kv_b_weight=wkv,
            qk_nope_head_dim=QK_DIM-pr.size(-1),v_head_dim=QK_DIM)
    o=torch.empty_like(q);l=torch.empty((b*h,t),device=x.device,dtype=torch.float32);maxima=torch.empty_like(l)
    ex._fwd_kernel[(t//QK_DIM,b*h,1)](q,k,v,QK_DIM**-0.5,o,*q.stride(),*k.stride(),*v.stride(),*o.stride(),
        l,maxima,b,h,t,t,BLOCK=QK_DIM,BLOCK_DMODEL=QK_DIM,N_PREFIX_Q=0,
        num_warps=4 if QK_DIM<=64 else 8,
        num_stages=2 if torch.cuda.get_device_capability(q.device)[0]>=8 else 1)
    if pk is not None:
        from ..hisa_training import _hisa_merge_fwd_kernel
        _hisa_merge_fwd_kernel[(t//route_tile,b*h)](q,pk,pv,routes,selected,o,l,maxima,
            NQ=t,NP=pk.size(2),D=QK_DIM,BLK=QK_DIM,ROUTE_TILE=route_tile,TOPM=routes.size(-1),SCALE=QK_DIM**-0.5,
            num_warps=4 if route_tile<=32 else 8,num_stages=2)
    gated=torch.empty((m,h*QK_DIM),device=x.device,dtype=x.dtype)
    sig=torch.empty((m,h),device=x.device,dtype=x.dtype)
    pw.gate_fwd[(triton.cdiv(q.numel(),1024),)](o,a,gated,sig,q.numel(),h,t,r,length,1024)
    y=torch.mm(gated,wo.t()).view(b,t,c)
    outputs=[y,a,qn,kn,rs,q,k,v,o,l,maxima,gated,sig]
    return outputs if history is None else outputs+[routes,selected]

def backward_impl(dy,saved,pk,pv,routes,selected,heads,route_tile,splits):
    x,wa,wq,wkv,wo,nq,nkv,a,qn,kn,rs,q,k,v,o,l,maxima,gated,sig=saved
    b,t,c=x.shape;h=heads;m=b*t;r=nq.numel();length=2*r+16+h;d=q.size(-1)
    gy=dy.contiguous().view(m,c)
    gg=torch.mm(gy,wo);dwo=torch.mm(gy.t(),gated)
    do=torch.empty_like(q);delta=torch.empty_like(l)
    ga=torch.empty_like(a)
    pw.gate_bwd[(triton.cdiv(m*h,16),)](o,gg,sig,do,delta,ga,m,h,t,r,length,16,num_warps=4)
    dq=torch.empty_like(q)
    sp._dq_kernel[(t//QK_DIM,b*h)](q,k,v,do,l,maxima,delta,dq,NQ=t,NK=t,D=d,PREFIX=0,
        BLK=QK_DIM,QT=QK_DIM,SCALE=d**-0.5,num_warps=4,num_stages=3)
    dk,dv=dkdv((q,k,v,do,l,maxima,delta),splits=splits)
    if pk is not None:
        from ..hisa_training import _hisa_dq_kernel
        _hisa_dq_kernel[(t//route_tile,b*h)](q,pk,pv,routes,selected,delta,do,l,maxima,dq,
            NQ=t,NP=pk.size(2),D=d,BLK=QK_DIM,ROUTE_TILE=route_tile,TOPM=routes.size(-1),SCALE=d**-0.5,
            num_warps=4 if route_tile<=32 else 8,num_stages=2)
    del gg,do,delta
    gq=torch.empty((m,h*QK_DIM),device=x.device,dtype=x.dtype)
    gkv=torch.empty((m,h*112),device=x.device,dtype=x.dtype)
    pw.pack_bwd[(triton.cdiv(q.numel(),1024),)](dq,dk,dv,gq,gkv,q.numel(),h,t,1024)
    pw.extra_bwd[(triton.cdiv(m*16,32),)](dk,ga,m,h,t,r,length,triton.next_power_of_2(h),32,num_warps=4)
    del dq,dk,dv
    dqn=torch.mm(gq,wq);dwq=torch.mm(gq.t(),qn)
    dkn=torch.mm(gkv,wkv);dwkv=torch.mm(gkv.t(),kn)
    partial=torch.empty((2,triton.cdiv(m,16),r),device=x.device,dtype=torch.float32)
    pw.norm_bwd[(triton.cdiv(m,16),2)](a,nq,nkv,dqn,dkn,rs,ga,partial,m,r,length,16,num_warps=4)
    dnq=partial[0].sum(0).to(nq.dtype);dnkv=partial[1].sum(0).to(nkv.dtype)
    del gq,gkv,dqn,dkn,partial
    dx=torch.mm(ga,wa).view_as(x);dwa=torch.mm(ga.t(),x.view(m,c))
    return [dx,dwa,dwq,dwkv,dwo,dnq,dnkv]
