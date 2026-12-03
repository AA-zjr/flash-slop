"""Registered full NoPE MLA operator with explicit saved-state backward."""
import math
from typing import Optional
import torch
from torch import Tensor
from .core import forward_impl,backward_impl,QK_DIM

def _validate(x,wa,wq,wkv,wo,nq,nkv,pk,pv,routes,selected,h,tile,eps,splits,alignment=False):
    if x.ndim!=3 or min(x.shape)<=0 or x.size(1)%64 or h<1:
        raise ValueError("MLA requires nonempty contiguous [B,T,C], T multiple64, positive heads")
    b,t,c=x.shape;r=nq.numel()
    if r not in (32,64,128,256,512) or nq.shape!=(r,) or nkv.shape!=(r,):
        raise ValueError("equal Q/KV norm ranks must be a supported power of two")
    if (wa.shape!=(2*r+16+h,c) or wq.shape!=(h*64,r) or wkv.shape!=(h*112,r) or wo.shape!=(c,h*64)):
        raise ValueError("unsupported MLA weight geometry (NoPE D64, K48+16, headwise gate)")
    if not math.isfinite(eps) or eps<=0 or splits not in (1,2,4):raise ValueError("invalid epsilon/splits")
    ts=(x,wa,wq,wkv,wo,nq,nkv)
    if any(z.dtype!=torch.bfloat16 or z.device!=x.device or not z.is_cuda or not z.is_contiguous() for z in ts):
        raise ValueError("MLA inputs/weights require same-device contiguous CUDA BF16")
    spans=(b*h*t*64*splits,b*t*(2*r+16+h),b*t*h*112,b*t*r,2*b*t)
    if max(spans)>=2**31:raise ValueError("MLA shape exceeds int32 indexing")
    remote=(pk,pv,routes,selected)
    if any(z is not None for z in remote):
        if any(z is None for z in remote):raise ValueError("remote history requires K,V,routes,selected")
        if tile not in (16,32,64) or t%tile:raise ValueError("invalid route tile")
        if pk.ndim!=4 or pk.shape[:2]!=(b,h) or pk.shape[-1]!=64 or pk.size(2)%64 or pk.size(2)<=0 or pv.shape!=pk.shape:
            raise ValueError("invalid prefix geometry")
        if routes.ndim!=4 or routes.shape[:3]!=(b,h,t//tile) or not 0<routes.size(-1)<=pk.size(2)//QK_DIM or selected.shape!=(*routes.shape[:-1],routes.shape[-1]*QK_DIM//8):
            raise ValueError("invalid HISA routing geometry")
        if pk.dtype!=x.dtype or pv.dtype!=x.dtype or routes.dtype!=torch.int32 or selected.dtype!=torch.uint8:
            raise ValueError("invalid history/routing dtype")
        if any(z.device!=x.device or not z.is_contiguous() for z in remote):raise ValueError("invalid history device/strides")
        if max(pk.numel(),selected.numel(),routes.numel())>=2**31:
            raise ValueError("HISA history exceeds int32 indexing")
        ts+=remote
    if alignment and any(z.data_ptr()%16 for z in ts):raise ValueError("MLA input buffers require 16-byte alignment")

@torch.library.custom_op("landmark_mla::forward",mutates_args=(),device_types="cuda")
def _forward(x:Tensor,wa:Tensor,wq:Tensor,wkv:Tensor,wo:Tensor,nq:Tensor,nkv:Tensor,
             pk:Optional[Tensor],pv:Optional[Tensor],routes:Optional[Tensor],selected:Optional[Tensor],
             heads:int,route_tile:int,eps:float,splits:int)->list[Tensor]:
    _validate(x,wa,wq,wkv,wo,nq,nkv,pk,pv,routes,selected,heads,route_tile,eps,splits,True)
    with torch.cuda.device(x.device), torch.autocast("cuda",enabled=False):
        return forward_impl(x,wa,wq,wkv,wo,nq,nkv,pk,pv,routes,selected,heads,route_tile,eps,splits)

@_forward.register_fake
def _forward_fake(x,wa,wq,wkv,wo,nq,nkv,pk,pv,routes,selected,heads,route_tile,eps,splits):
    _validate(x,wa,wq,wkv,wo,nq,nkv,pk,pv,routes,selected,heads,route_tile,eps,splits)
    b,t,c=x.shape;m=b*t;r=nq.numel();h=heads
    new=lambda shape,dtype=x.dtype:torch.empty(shape,device=x.device,dtype=dtype)
    return [new((b,t,c)),new((m,2*r+16+h)),new((m,r)),new((m,r)),new((2,m),torch.float32),
        *[new((b,h,t,64)) for _ in range(4)],new((b*h,t),torch.float32),new((b*h,t),torch.float32),
        new((m,h*64)),new((m,h))]

@torch.library.custom_op("landmark_mla::backward",mutates_args=(),device_types="cuda")
def _backward(dy:Tensor,saved:list[Tensor],pk:Optional[Tensor],pv:Optional[Tensor],
              routes:Optional[Tensor],selected:Optional[Tensor],heads:int,route_tile:int,splits:int)->list[Tensor]:
    with torch.cuda.device(dy.device), torch.autocast("cuda",enabled=False):
        return backward_impl(dy,saved,pk,pv,routes,selected,heads,route_tile,splits)

@_backward.register_fake
def _backward_fake(dy,saved,pk,pv,routes,selected,heads,route_tile,splits):
    return [torch.empty_like(x) for x in saved[:7]]

def _setup(ctx,inputs,output):
    ctx.save_for_backward(*inputs[:11],*output[1:])
    ctx.meta=inputs[11:]
    ctx.mark_non_differentiable(*output[1:])
    ctx.set_materialize_grads(False)

def _autograd_backward(ctx,grad_outputs):
    saved=ctx.saved_tensors;h,tile,eps,splits=ctx.meta
    dy=grad_outputs[0]
    if dy is None:return (None,)*15
    grads=_backward(dy,list(saved[:7])+list(saved[11:]),*saved[7:11],h,tile,splits)
    return (*grads,None,None,None,None,None,None,None,None)

_forward.register_autograd(_autograd_backward,setup_context=_setup)

def mla(x,wa,wq,wkv,wo,nq,nkv,*,heads,remote=None,eps=1e-5,splits=1):
    """x -> projected MLA output. Remote HISA tensors are detached history.
    remote=(prefix_k,prefix_v,routes,selected,route_tile); route IDs must come
    from the validated HISA router and lie inside prefix blocks.
    """
    pk,pv,routes,selected,tile=(None,None,None,None,16) if remote is None else remote
    return _forward(x,wa,wq,wkv,wo,nq,nkv,pk,pv,routes,selected,heads,tile,eps,splits)[0]
