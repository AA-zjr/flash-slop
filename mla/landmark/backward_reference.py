"""Blockwise analytic VJP for audits only (FP64-capable, not a runtime backend).

This re-derives grouped-softmax gradients independently of the Triton program.
It never calls autograd and is compared to the original explicit oracle in tests.
"""
from __future__ import annotations
import math
import torch
from torch import Tensor


@torch.no_grad()
def landmark_vjp(q: Tensor, k: Tensor, v: Tensor, do: Tensor, *,
                 block_size: int = 64, scale: float | None = None):
    if q.ndim != 4 or k.shape != v.shape or q.shape[:2] != k.shape[:2]:
        raise ValueError('Expected matching [B,H,T,D] tensors')
    if do.shape != q.shape or q.shape[-1] != k.shape[-1]:
        raise ValueError('Mismatched gradient or head dimension')
    b = block_size
    nq, nk = q.shape[-2], k.shape[-2]
    if b < 2 or nq == 0 or nq % b or nk % b or nk < nq:
        raise ValueError('Complete query and KV blocks are required')
    scale = 1/math.sqrt(q.shape[-1]) if scale is None else scale
    prefix = (nk-nq)//b
    dq,dk,dv = torch.zeros_like(q),torch.zeros_like(k),torch.zeros_like(v)
    for qb in range(nq//b):
        r=slice(qb*b,(qb+1)*b)
        ab=qb+prefix
        qc,g=q[...,r,:],do[...,r,:]
        # Outer normalization includes historical LANDMARK logits and local real tokens.
        local=slice(ab*b,(ab+1)*b)
        local_s=(qc @ k[...,local,:].transpose(-1,-2))*scale
        rows=torch.arange(b,device=q.device)
        effective=rows-(rows==b-1).to(rows.dtype)
        mask=rows[None,:] <= effective[:,None]
        local_s=local_s.masked_fill(~mask,-torch.inf)
        gates=(qc @ k[...,b-1:ab*b:b,:].transpose(-1,-2))*scale
        outer=torch.softmax(torch.cat((gates,local_s),-1),-1)
        p_local=outer[...,ab:]
        output=p_local @ v[...,local,:]
        conditional=[]
        for kb in range(ab):
            ordinary=slice(kb*b,kb*b+b-1)
            c=torch.softmax((qc @ k[...,ordinary,:].transpose(-1,-2))*scale,-1)
            conditional.append(c)
            output+=outer[...,kb,None]*(c @ v[...,ordinary,:])
        delta=(g*output).sum(-1,keepdim=True)
        dp=g @ v[...,local,:].transpose(-1,-2)
        ds=p_local*(dp-delta)
        dq[...,r,:]+=scale*(ds @ k[...,local,:])
        dk[...,local,:]+=scale*(ds.transpose(-1,-2) @ qc)
        dv[...,local,:]+=p_local.transpose(-1,-2) @ g
        for kb,c in enumerate(conditional):
            ordinary=slice(kb*b,kb*b+b-1)
            lm=kb*b+b-1
            gate=outer[...,kb,None]
            dp=g @ v[...,ordinary,:].transpose(-1,-2)
            avg=(c*dp).sum(-1,keepdim=True)
            ds=gate*c*(dp-avg)
            ds_lm=gate*(avg-delta)
            dq[...,r,:]+=scale*(ds @ k[...,ordinary,:]+ds_lm*k[...,lm,None,:])
            dk[...,ordinary,:]+=scale*(ds.transpose(-1,-2) @ qc)
            dk[...,lm,:]+=scale*(ds_lm*qc).sum(-2)
            dv[...,ordinary,:]+=(gate*c).transpose(-1,-2) @ g
    return dq,dk,dv
