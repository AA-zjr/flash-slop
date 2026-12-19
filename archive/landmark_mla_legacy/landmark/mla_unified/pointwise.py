"""Fused layout and pointwise stages for NoPE, headwise-gated MLA."""
import triton
import triton.language as tl

@triton.jit
def norm_fwd(A,WQ,WK,Q,K,RS,M:tl.constexpr,R:tl.constexpr,L:tl.constexpr,EPS:tl.constexpr,BM:tl.constexpr):
    rows=tl.program_id(0)*BM+tl.arange(0,BM)
    cols=tl.arange(0,R);which=tl.program_id(1)
    x=tl.load(A+rows[:,None]*L+which*R+cols[None,:],rows[:,None]<M,other=0).to(tl.float32)
    if which==0:
        w=tl.load(WQ+cols).to(tl.float32);out=Q
    else:
        w=tl.load(WK+cols).to(tl.float32);out=K
    rs=tl.rsqrt(tl.sum(x*x,1)/R+EPS)
    y=x*rs[:,None]*w[None,:]
    tl.store(out+rows[:,None]*R+cols[None,:],y,rows[:,None]<M)
    tl.store(RS+which*M+rows,rs,rows<M)

@triton.jit
def pack_fwd(QP,KVP,A,Q,K,V,N:tl.constexpr,H:tl.constexpr,T:tl.constexpr,R:tl.constexpr,L:tl.constexpr,BLOCK:tl.constexpr):
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK);dim=i%64
    row=i//64;token=row%T;bh=row//T;head=bh%H;batch=bh//H
    bt=batch*T+token
    q=tl.load(QP+(bt*H+head)*64+dim,i<N,other=0)
    kn=tl.load(KVP+(bt*H+head)*112+dim,(i<N)&(dim<48),other=0)
    kr=tl.load(A+bt*L+2*R+dim-48,(i<N)&(dim>=48),other=0)
    v=tl.load(KVP+(bt*H+head)*112+48+dim,i<N,other=0)
    tl.store(Q+i,q,i<N);tl.store(K+i,tl.where(dim<48,kn,kr),i<N);tl.store(V+i,v,i<N)

@triton.jit
def gate_fwd(O,A,G,S,N:tl.constexpr,H:tl.constexpr,T:tl.constexpr,R:tl.constexpr,L:tl.constexpr,BLOCK:tl.constexpr):
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK);dim=i%64
    row=i//64;head=row%H;bt=row//H;token=bt%T;batch=bt//T
    y=tl.load(O+((batch*H+head)*T+token)*64+dim,i<N,other=0).to(tl.float32)
    raw=tl.load(A+bt*L+2*R+16+head,i<N,other=0).to(tl.float32)
    sig=(1./(1.+tl.exp(-raw))).to(S.dtype.element_ty)
    tl.store(G+i,y*sig.to(tl.float32),i<N)
    tl.store(S+row,sig,(i<N)&(dim==0))

@triton.jit
def gate_bwd(O,GG,S,DO,Delta,GA,M:tl.constexpr,H:tl.constexpr,T:tl.constexpr,R:tl.constexpr,L:tl.constexpr,BM:tl.constexpr):
    row=tl.program_id(0)*BM+tl.arange(0,BM);d=tl.arange(0,64)
    head=row%H;bt=row//H;token=bt%T;batch=bt//T
    oi=((batch*H+head)*T+token)[:,None]*64+d[None,:]
    mask=row[:,None]<M*H
    y=tl.load(O+oi,mask,other=0).to(tl.float32)
    gg=tl.load(GG+row[:,None]*64+d[None,:],mask,other=0).to(tl.float32)
    sig=tl.load(S+row,row<M*H,other=0).to(tl.float32)
    do=(gg*sig[:,None]).to(DO.dtype.element_ty)
    tl.store(DO+oi,do,mask)
    delta=tl.sum(y*do.to(tl.float32),1)
    tl.store(Delta+(batch*H+head)*T+token,delta,row<M*H)
    # Preserve the original BF16 multiply -> sum -> sigmoid-backward boundaries.
    dg=tl.sum((gg*y).to(GA.dtype.element_ty).to(tl.float32),1).to(GA.dtype.element_ty).to(tl.float32)
    rawgrad=dg*sig*(1.-sig)
    tl.store(GA+bt*L+2*R+16+head,rawgrad,row<M*H)

@triton.jit
def pack_bwd(DQ,DK,DV,GQ,GKV,N:tl.constexpr,H:tl.constexpr,T:tl.constexpr,BLOCK:tl.constexpr):
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK);d=i%64
    row=i//64;t=row%T;bh=row//T;h=bh%H;b=bh//H;bt=b*T+t
    q=tl.load(DQ+i,i<N,other=0);k=tl.load(DK+i,(i<N)&(d<48),other=0);v=tl.load(DV+i,i<N,other=0)
    tl.store(GQ+(bt*H+h)*64+d,q,i<N)
    tl.store(GKV+(bt*H+h)*112+d,k,(i<N)&(d<48))
    tl.store(GKV+(bt*H+h)*112+48+d,v,i<N)

@triton.jit
def extra_bwd(DK,GA,M:tl.constexpr,H:tl.constexpr,T:tl.constexpr,R:tl.constexpr,L:tl.constexpr,PH:tl.constexpr,BM:tl.constexpr):
    i=tl.program_id(0)*BM+tl.arange(0,BM);h=tl.arange(0,PH)
    bt=i//16;d=i%16;t=bt%T;b=bt//T
    offsets=((b[:,None]*H+h[None,:])*T+t[:,None])*64+48+d[:,None]
    v=tl.load(DK+offsets,(bt[:,None]<M)&(h[None,:]<H),other=0).to(tl.float32)
    tl.store(GA+bt*L+2*R+d,tl.sum(v,1),bt<M)

@triton.jit
def norm_bwd(A,WQ,WK,GQ,GK,RS,GA,PW,M:tl.constexpr,R:tl.constexpr,L:tl.constexpr,BM:tl.constexpr):
    p=tl.program_id(0);which=tl.program_id(1)
    rows=p*BM+tl.arange(0,BM);cols=tl.arange(0,R);mask=rows[:,None]<M
    x=tl.load(A+rows[:,None]*L+which*R+cols[None,:],mask,other=0).to(tl.float32)
    if which==0:
        w=tl.load(WQ+cols).to(tl.float32);gp=GQ
    else:
        w=tl.load(WK+cols).to(tl.float32);gp=GK
    g=tl.load(gp+rows[:,None]*R+cols[None,:],mask,other=0).to(tl.float32)
    rs=tl.load(RS+which*M+rows,rows<M,other=0)
    gn=g*w[None,:];dot=tl.sum(gn*x,1)
    dx=rs[:,None]*gn-x*(rs*rs*rs*dot/R)[:,None]
    tl.store(GA+rows[:,None]*L+which*R+cols[None,:],dx,mask)
    dw=tl.sum(g*x*rs[:,None],0)
    tl.store(PW+(which*tl.cdiv(M,BM)+p)*R+cols,dw)

@triton.jit
def prefix_pack(KVP,KR,K,V,N:tl.constexpr,H:tl.constexpr,P:tl.constexpr,BLOCK:tl.constexpr):
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK);d=i%64
    row=i//64;t=row%P;bh=row//P;h=bh%H;b=bh//H;bt=b*P+t
    kn=tl.load(KVP+(bt*H+h)*112+d,(i<N)&(d<48),other=0)
    kr=tl.load(KR+bt*16+d-48,(i<N)&(d>=48),other=0)
    v=tl.load(KVP+(bt*H+h)*112+48+d,i<N,other=0)
    tl.store(K+i,tl.where(d<48,kn,kr),i<N);tl.store(V+i,v,i<N)
