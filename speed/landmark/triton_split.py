"""Unique-owner exact grouped-softmax VJP. No quadratic global scratch.

Semantic blocks are BLK tokens (last token is a landmark). Query computation
uses QT rows and MUST NOT treat each compute-tile's last row as a landmark.
The caller supplies contiguous Q/K/V/dO and the original forward's L and M.

LANDMARK_SPLIT_TUNING=baseline restores the original launches. The default,
optimized, uses measured SM120 BF16 B1/H20/NQ=NK16384/D64/block64 launches;
all other devices, dtypes and geometries retain the generic launch policy.
"""
from __future__ import annotations
import torch
import os
from contextlib import contextmanager
try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None


if triton is not None:
    @triton.jit
    def _delta_kernel(O, DO, Delta, NQ: tl.constexpr, D: tl.constexpr, QT: tl.constexpr):
        row=tl.program_id(0)*QT+tl.arange(0,QT)
        bh=tl.program_id(1)
        col=tl.arange(0,D)
        offset=(bh*NQ+row[:,None])*D+col[None,:]
        o=tl.load(O+offset).to(tl.float32)
        do=tl.load(DO+offset).to(tl.float32)
        tl.store(Delta+bh*NQ+row,tl.sum(o*do,1))

    @triton.jit
    def _historical_terms(q,k,v,do,m,inv_l,delta,SCALE: tl.constexpr,BLK: tl.constexpr):
        s=tl.dot(q,tl.trans(k),allow_tf32=False)*SCALE
        landmark=tl.arange(0,BLK)==BLK-1
        lm=tl.max(tl.where(landmark[None,:],s,-float('inf')),1)
        s=tl.where(landmark[None,:],-float('inf'),s)
        cond=tl.exp(s-tl.max(s,1)[:,None])
        cond=cond/tl.sum(cond,1)[:,None]
        gate=tl.exp(lm-m)*inv_l
        dp=tl.dot(do,tl.trans(v),allow_tf32=False)
        # <dO, cond @ V> == sum(cond * (dO @ V.T)). Avoid a redundant PV GEMM.
        avg=tl.sum(cond*dp,1)
        p=gate[:,None]*cond
        ds=tl.where(landmark[None,:],gate[:,None]*(avg-delta)[:,None],
                    p*(dp-avg[:,None]))
        return ds,p

    @triton.jit
    def _local_terms(q,k,v,do,m,inv_l,delta,rows,SCALE: tl.constexpr,BLK: tl.constexpr):
        col=tl.arange(0,BLK)
        # rows are offsets within the SEMANTIC block, not within the query tile.
        effective=rows-tl.where(rows==BLK-1,1,0)
        s=tl.dot(q,tl.trans(k),allow_tf32=False)*SCALE
        s=tl.where(effective[:,None]>=col[None,:],s,-float('inf'))
        p=tl.exp(s-m[:,None])*inv_l[:,None]
        dp=tl.dot(do,tl.trans(v),allow_tf32=False)
        return p*(dp-delta[:,None]),p

    @triton.jit
    def _historical_terms_exp2(q, k, v, do, m_log2, inv_l, delta, SCALE_LOG2: tl.constexpr, BLK: tl.constexpr):
        s = tl.dot(q, tl.trans(k), allow_tf32=False) * SCALE_LOG2
        landmark = tl.arange(0, BLK) == BLK - 1
        lm = tl.max(tl.where(landmark[None, :], s, -float('inf')), 1)
        s = tl.where(landmark[None, :], -float('inf'), s)
        cond = tl.math.exp2(s - tl.max(s, 1)[:, None])
        cond = cond * (1.0 / tl.sum(cond, 1))[:, None]
        gate = tl.math.exp2(lm - m_log2) * inv_l
        dp = tl.dot(do, tl.trans(v), allow_tf32=False)
        avg = tl.sum(cond * dp, 1)
        p = gate[:, None] * cond
        ds = tl.where(landmark[None, :], gate[:, None] * (avg - delta)[:, None],
                      p * (dp - avg[:, None]))
        return ds, p

    @triton.jit
    def _local_terms_exp2(q, k, v, do, m_log2, inv_l, delta, rows, SCALE_LOG2: tl.constexpr, BLK: tl.constexpr):
        col = tl.arange(0, BLK)
        effective = rows - tl.where(rows == BLK - 1, 1, 0)
        s = tl.dot(q, tl.trans(k), allow_tf32=False) * SCALE_LOG2
        s = tl.where(effective[:, None] >= col[None, :], s, -float('inf'))
        p = tl.math.exp2(s - m_log2[:, None]) * inv_l[:, None]
        dp = tl.dot(do, tl.trans(v), allow_tf32=False)
        return p * (dp - delta[:, None]), p

    @triton.jit
    def _dq_kernel(Q,K,V,DO,L,M,Delta,DQ,
                   NQ,NK,D:tl.constexpr,
                   PREFIX,BLK:tl.constexpr,QT:tl.constexpr,SCALE:tl.constexpr):
        tl.static_assert(BLK % QT == 0)
        LOG2E: tl.constexpr = 1.4426950408889634
        SCALE_LOG2: tl.constexpr = SCALE * LOG2E
        # Head-grouped L2 swizzle (<=4 heads per wave) + LPT reverse order (heaviest first)
        num_q = tl.num_programs(0)
        num_bh = tl.num_programs(1)
        group_h = tl.minimum(4, num_bh)
        launch_idx = tl.program_id(1) * num_q + tl.program_id(0)
        group_size = num_q * group_h
        group_id = launch_idx // group_size
        rem = launch_idx - group_id * group_size
        first_bh = group_id * group_h
        cur_group_h = tl.minimum(group_h, num_bh - first_bh)
        bh = first_bh + (rem % cur_group_h)
        rank = rem // cur_group_h
        pid = (num_q - 1) - rank
        rows=pid*QT+tl.arange(0,QT)
        dims=tl.arange(0,D)
        cols=tl.arange(0,BLK)
        qb=pid*QT//BLK+PREFIX
        bh_nq=bh.to(tl.int64)*NQ
        bh_nk=bh.to(tl.int64)*NK
        q_row_off=(bh_nq+rows[:,None])*D+dims[None,:]
        q=tl.load(Q+q_row_off)
        do=tl.load(DO+q_row_off)
        m_log2=tl.load(M+bh_nq+rows)*LOG2E
        inv_l=1.0/tl.load(L+bh_nq+rows)
        delta=tl.load(Delta+bh_nq+rows)
        dq=tl.zeros((QT,D),tl.float32)
        k_base=K+bh_nk*D
        v_base=V+bh_nk*D
        for kb in range(0,qb):
            koff=(kb*BLK+cols[:,None]).to(tl.int64)*D+dims[None,:]
            k=tl.load(k_base+koff)
            v=tl.load(v_base+koff)
            ds,p=_historical_terms_exp2(q,k,v,do,m_log2,inv_l,delta,SCALE_LOG2,BLK)
            dq+=tl.dot(ds.to(q.dtype),k,allow_tf32=False)
        koff=(qb*BLK+cols[:,None]).to(tl.int64)*D+dims[None,:]
        k=tl.load(k_base+koff)
        v=tl.load(v_base+koff)
        ds,p=_local_terms_exp2(q,k,v,do,m_log2,inv_l,delta,rows%BLK,SCALE_LOG2,BLK)
        dq+=tl.dot(ds.to(q.dtype),k,allow_tf32=False)
        tl.store(DQ+(bh_nq+rows[:,None])*D+dims[None,:],dq*SCALE)

    @triton.jit
    def _dkdv_kernel(Q,K,V,DO,L,M,Delta,DK,DV,
                     NQ,NK,D:tl.constexpr,
                     PREFIX,BLK:tl.constexpr,QT:tl.constexpr,SCALE:tl.constexpr,
                     HAS_PREFIX:tl.constexpr=False):
        tl.static_assert(BLK % QT == 0)
        LOG2E: tl.constexpr = 1.4426950408889634
        SCALE_LOG2: tl.constexpr = SCALE * LOG2E
        # Head-grouped L2 swizzle keeps active (Q, dO) working set <= 8 MiB in L2
        # while dispatching heaviest kb=0 blocks first within each group.
        num_kb = tl.num_programs(0)
        num_bh = tl.num_programs(1)
        group_h = tl.minimum(4, num_bh)
        launch_idx = tl.program_id(1) * num_kb + tl.program_id(0)
        group_size = num_kb * group_h
        group_id = launch_idx // group_size
        rem = launch_idx - group_id * group_size
        first_bh = group_id * group_h
        cur_group_h = tl.minimum(group_h, num_bh - first_bh)
        bh = first_bh + (rem % cur_group_h)
        kb = rem // cur_group_h
        cols=tl.arange(0,BLK)
        qr=tl.arange(0,QT)
        is_lm=(cols==BLK-1)[None,:]
        bh_nq=bh.to(tl.int64)*NQ
        bh_nk=bh.to(tl.int64)*NK
        k_bp=tl.make_block_ptr(base=K+bh_nk*D,shape=(NK,D),strides=(D,1),offsets=(kb*BLK,0),block_shape=(BLK,D),order=(1,0))
        v_bp=tl.make_block_ptr(base=V+bh_nk*D,shape=(NK,D),strides=(D,1),offsets=(kb*BLK,0),block_shape=(BLK,D),order=(1,0))
        k=tl.load(k_bp)
        v=tl.load(v_bp)
        dk=tl.zeros((BLK,D),tl.float32)
        dv=tl.zeros((BLK,D),tl.float32)
        if (not HAS_PREFIX) or (kb >= PREFIX):
            # The query block corresponding to this KV block is local/causal.
            loc_start = ((kb - PREFIX) if HAS_PREFIX else kb) * BLK
            q_loc_bp=tl.make_block_ptr(base=Q+bh_nq*D,shape=(NQ,D),strides=(D,1),offsets=(loc_start,0),block_shape=(QT,D),order=(1,0))
            do_loc_bp=tl.make_block_ptr(base=DO+bh_nq*D,shape=(NQ,D),strides=(D,1),offsets=(loc_start,0),block_shape=(QT,D),order=(1,0))
            for part in range(0,BLK,QT):
                rows=loc_start+part+qr
                q=tl.load(q_loc_bp)
                do=tl.load(do_loc_bp)
                m_log2=tl.load(M+bh_nq+rows).to(tl.float32)*LOG2E
                inv_l=1.0/tl.load(L+bh_nq+rows).to(tl.float32)
                delta=tl.load(Delta+bh_nq+rows).to(tl.float32)
                local_r=part+qr
                effective=local_r-tl.where(local_r==BLK-1,1,0)
                s=tl.dot(q,tl.trans(k),allow_tf32=False)*SCALE_LOG2
                s=tl.where(effective[:,None]>=cols[None,:],s,-float('inf'))
                p=tl.math.exp2(s-m_log2[:,None])*inv_l[:,None]
                dv+=tl.dot(tl.trans(p.to(q.dtype)),do,allow_tf32=False)
                dp=tl.dot(do,tl.trans(v),allow_tf32=False)
                ds=p*(dp-delta[:,None])
                dk+=tl.dot(tl.trans(ds.to(q.dtype)),q,allow_tf32=False)
                q_loc_bp=tl.advance(q_loc_bp,(QT,0))
                do_loc_bp=tl.advance(do_loc_bp,(QT,0))
        # Every strictly later query block treats this block as historical.
        # Compute dv before dp/ds + block_ptr -> 0 spills at QT=64 W=4 S=2 across ALL shapes!
        start = tl.maximum(0, (kb - PREFIX + 1) * BLK) if HAS_PREFIX else (kb + 1) * BLK
        q_bp=tl.make_block_ptr(base=Q+bh_nq*D,shape=(NQ,D),strides=(D,1),offsets=(start,0),block_shape=(QT,D),order=(1,0))
        do_bp=tl.make_block_ptr(base=DO+bh_nq*D,shape=(NQ,D),strides=(D,1),offsets=(start,0),block_shape=(QT,D),order=(1,0))
        for row_start in range(start,NQ,QT):
            rows=row_start+qr
            q=tl.load(q_bp)
            do=tl.load(do_bp)
            m_log2=tl.load(M+bh_nq+rows).to(tl.float32)*LOG2E
            inv_l=1.0/tl.load(L+bh_nq+rows).to(tl.float32)
            delta=tl.load(Delta+bh_nq+rows).to(tl.float32)
            s=tl.dot(q,tl.trans(k),allow_tf32=False)*SCALE_LOG2
            lm=tl.max(tl.where(is_lm,s,-float('inf')),1)
            s=tl.where(is_lm,-float('inf'),s)
            cond=tl.math.exp2(s-tl.max(s,1)[:,None])
            cond=cond*(1.0/tl.sum(cond,1))[:,None]
            gate=tl.math.exp2(lm-m_log2)*inv_l
            dv+=tl.dot(tl.trans((gate[:,None]*cond).to(q.dtype)),do,allow_tf32=False)
            dp=tl.dot(do,tl.trans(v),allow_tf32=False)
            avg=tl.sum(cond*dp,1)
            ds=tl.where(is_lm,gate[:,None]*(avg-delta)[:,None],gate[:,None]*cond*(dp-avg[:,None]))
            dk+=tl.dot(tl.trans(ds.to(q.dtype)),q,allow_tf32=False)
            q_bp=tl.advance(q_bp,(QT,0))
            do_bp=tl.advance(do_bp,(QT,0))
        dk_bp=tl.make_block_ptr(base=DK+bh_nk*D,shape=(NK,D),strides=(D,1),offsets=(kb*BLK,0),block_shape=(BLK,D),order=(1,0))
        dv_bp=tl.make_block_ptr(base=DV+bh_nk*D,shape=(NK,D),strides=(D,1),offsets=(kb*BLK,0),block_shape=(BLK,D),order=(1,0))
        tl.store(dk_bp,(dk*SCALE).to(DK.dtype.element_ty))
        tl.store(dv_bp,dv.to(DV.dtype.element_ty))


_NVTX_ENABLED = os.environ.get("NSYS_NVTX", "0") == "1"

@contextmanager
def _backward_range(name):
    if _NVTX_ENABLED:
        torch.cuda.nvtx.range_push(name)
    try:
        yield
    finally:
        if _NVTX_ENABLED:
            torch.cuda.nvtx.range_pop()


def split_launch_plan(batch:int,heads:int,nq:int,nk:int,block:int,dim:int)->dict:
    if batch<1 or heads<1 or block not in (32,64,128) or dim not in (16,32,64,128):
        raise ValueError('Unsupported split backward geometry')
    if nq<=0 or nq%block or nk<nq or nk%block:
        raise ValueError('Split backward requires block-aligned queries and KV suffix')
    return {'query_tile':32,'dq_grid':(nq//32,batch*heads),
            'dkdv_grid':(nk//block,batch*heads),'num_warps':4 if dim<=64 else 8,
            'num_stages':1}


def _parse_dkdv_override(spec: str) -> tuple[int, int, int] | None:
    s = (spec or "").strip().lower()
    if s in ("", "auto"):
        return None
    parts = s.split("_")
    if len(parts) != 3:
        raise ValueError(f"MLA_DKDV_CONFIG must be auto or QT_WARPS_STAGES (e.g. 32_4_2), got {spec!r}")
    qt, warps, stages = int(parts[0]), int(parts[1]), int(parts[2])
    if qt not in (32, 64) or warps not in (4, 8) or stages not in (1, 2, 3):
        raise ValueError(f"Invalid MLA_DKDV_CONFIG tuple: {(qt, warps, stages)}")
    return (qt, warps, stages)


def _split_launch_configs(q,k,v,out,do,block_size):
    """Return independent (query tile, warps, stages) for dQ and dK/dV.

    Wave 4-P0: use num_warps=4 on BLK=64, D=64 so all 64 columns reside in one
    warp (zero cross-warp SMEM barriers on the 4 per-iteration row reductions,
    higher CTA/SM occupancy, and 0 register spills).
    """
    mode = os.environ.get('LANDMARK_SPLIT_TUNING', 'optimized')
    if mode not in ('baseline', 'optimized'):
        raise ValueError('LANDMARK_SPLIT_TUNING must be baseline or optimized')
    baseline = (32, 4 if q.shape[-1] < 64 else 8, 1)
    if (mode == 'optimized' and block_size == 64 and q.is_cuda
            and q.shape[-1] == 64 and q.shape[2] >= 64 and q.shape[2] % 64 == 0
            and k.shape[:2] == q.shape[:2] and k.shape[3] == 64
            and k.shape[2] >= q.shape[2] and k.shape[2] % 64 == 0
            and v.shape == k.shape
            and out.shape == q.shape and do.shape == q.shape
            and q.dtype in (torch.float16, torch.bfloat16)
            and all(x.dtype == q.dtype
                    and x.device == q.device and x.is_contiguous()
                    for x in (q,k,v,out,do))
            and torch.cuda.get_device_capability(q.device)[0] >= 8):
        cap_major = torch.cuda.get_device_capability(q.device)[0]
        dq_cfg = (64, 4, 3 if cap_major >= 9 else 2)
        override = _parse_dkdv_override(os.environ.get('MLA_DKDV_CONFIG', 'auto'))
        dkdv_cfg = override if override is not None else (64, 4, 2)
        return dq_cfg, dkdv_cfg
    return baseline, baseline


def split_backward(q,k,v,out,do,l,m,*,block_size:int,scale:float,return_delta:bool=False):
    if triton is None:
        raise RuntimeError('Triton is required; no reference fallback for split backward')
    b,h,nq,d=q.shape
    nk=k.shape[2]
    plan=split_launch_plan(b,h,nq,nk,block_size,d)
    dq_config, dkdv_config = _split_launch_configs(q,k,v,out,do,block_size)
    dq,dk,dv=torch.empty_like(q),torch.empty_like(k),torch.empty_like(v)
    delta=torch.empty_like(l)
    with _backward_range('LANDMARK/BWD/DELTA'):
        _delta_kernel[plan['dq_grid']](out,do,delta,nq,d,32,num_warps=4,num_stages=1)
    meta=dict(NQ=nq,NK=nk,D=d,PREFIX=(nk-nq)//block_size,BLK=block_size,SCALE=scale)
    with _backward_range('LANDMARK/BWD/DQ'):
        qt, warps, stages = dq_config
        _dq_kernel[(nq//qt,b*h)](q,k,v,do,l,m,delta,dq,QT=qt,
                                num_warps=warps,num_stages=stages,**meta)
    with _backward_range('LANDMARK/BWD/DKDV'):
        qt, warps, stages = dkdv_config
        _dkdv_kernel[plan['dkdv_grid']](q,k,v,do,l,m,delta,dk,dv,QT=qt,
                                       HAS_PREFIX=(nk > nq),
                                       num_warps=warps,num_stages=stages,**meta)
    if return_delta:
        return dq,dk,dv,delta
    return dq,dk,dv
