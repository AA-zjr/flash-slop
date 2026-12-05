import torch,triton
import triton.language as tl
from ..triton_split import _historical_terms,_local_terms,_dkdv_kernel

@triton.jit
def _dkdv_splitq_kernel(Q,K,V,DO,L,M,Delta,DK,DV,
                 NQ:tl.constexpr,NK:tl.constexpr,D:tl.constexpr,
                 PREFIX:tl.constexpr,BLK:tl.constexpr,QT:tl.constexpr,SCALE:tl.constexpr,SPLITS:tl.constexpr,REVERSE:tl.constexpr):
    tl.static_assert(BLK % QT == 0)
    kb=NK//BLK-1-tl.program_id(0) if REVERSE else tl.program_id(0)
    sid=tl.program_id(2)
    bh=tl.program_id(1)
    cols=tl.arange(0,BLK)
    dims=tl.arange(0,D)
    qr=tl.arange(0,QT)
    koff=(bh*NK+kb*BLK+cols[:,None])*D+dims[None,:]
    k=tl.load(K+koff)
    v=tl.load(V+koff)
    dk=tl.zeros((BLK,D),tl.float32)
    dv=tl.zeros((BLK,D),tl.float32)
    if kb>=PREFIX and sid==0:
        # The query block corresponding to this KV block is local/causal.
        for part in range(0,BLK,QT):
            rows=(kb-PREFIX)*BLK+part+qr
            qoff=(bh*NQ+rows[:,None])*D+dims[None,:]
            q=tl.load(Q+qoff)
            do=tl.load(DO+qoff)
            m=tl.load(M+bh*NQ+rows)
            inv_l=1.0/tl.load(L+bh*NQ+rows)
            delta=tl.load(Delta+bh*NQ+rows)
            ds,p=_local_terms(q,k,v,do,m,inv_l,delta,part+qr,SCALE,BLK)
            dk+=tl.dot(tl.trans(ds.to(q.dtype)),q,allow_tf32=False)
            dv+=tl.dot(tl.trans(p.to(q.dtype)),do,allow_tf32=False)
    # Every strictly later query block treats this block as historical.
    start=tl.maximum(0,(kb-PREFIX+1)*BLK)
    count=(NQ-start)//QT
    lo=start+(count*sid//SPLITS)*QT
    hi=start+(count*(sid+1)//SPLITS)*QT
    for row_start in range(lo,hi,QT):
        rows=row_start+qr
        qoff=(bh*NQ+rows[:,None])*D+dims[None,:]
        q=tl.load(Q+qoff)
        do=tl.load(DO+qoff)
        m=tl.load(M+bh*NQ+rows)
        inv_l=1.0/tl.load(L+bh*NQ+rows)
        delta=tl.load(Delta+bh*NQ+rows)
        ds,p=_historical_terms(q,k,v,do,m,inv_l,delta,SCALE,BLK)
        dk+=tl.dot(tl.trans(ds.to(q.dtype)),q,allow_tf32=False)
        dv+=tl.dot(tl.trans(p.to(q.dtype)),do,allow_tf32=False)
    span=tl.num_programs(1)*NK*D
    tl.store(DK+sid*span+koff,dk)
    tl.store(DV+sid*span+koff,dv)

@triton.jit
def _reduce_splitq(PK,PV,DK,DV,N:tl.constexpr,SPLITS:tl.constexpr,SCALE:tl.constexpr,BLOCK:tl.constexpr):
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    k=tl.load(PK+i,i<N,other=0);v=tl.load(PV+i,i<N,other=0)
    for s in tl.static_range(1,SPLITS):
        k+=tl.load(PK+s*N+i,i<N,other=0);v+=tl.load(PV+s*N+i,i<N,other=0)
    tl.store(DK+i,k*SCALE,i<N);tl.store(DV+i,v,i<N)

def dkdv(c,*,splits=2,qt=64,block=64,warps=8,stages=2,reverse=False,outputs=None,partial=None,scale=None):
    q,k,v,do,l,m,delta=c;b,h,nq,d=q.shape;nk=k.size(2)
    if splits not in (1,2,4) or qt not in (32,64) or block not in (32,64,128) or block%qt:
        raise ValueError("unsupported split/tile")
    if scale is None:scale=d**-0.5
    out=outputs if outputs is not None else (torch.empty_like(k),torch.empty_like(v))
    meta=dict(NQ=nq,NK=nk,D=d,PREFIX=(nk-nq)//block,BLK=block,QT=qt,SCALE=scale,num_warps=warps,num_stages=stages)
    if splits==1:
        _dkdv_kernel[(nk//block,b*h)](*c,*out,HAS_PREFIX=(nk > nq),**meta)
    else:
        partial=torch.empty((2,splits,*k.shape),device=k.device,dtype=torch.float32) if partial is None else partial
        _dkdv_splitq_kernel[(nk//block,b*h,splits)](*c,partial[0],partial[1],SPLITS=splits,REVERSE=reverse,**meta)
        _reduce_splitq[(triton.cdiv(k.numel(),1024),)](partial[0],partial[1],*out,k.numel(),splits,scale,1024)
    return out
