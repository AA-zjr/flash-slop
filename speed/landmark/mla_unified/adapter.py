"""Opt-in integration with the unchanged NativeMLASelfAttention parameters."""
import os
import torch
try:
    from transformer_engine.pytorch import RMSNorm as TERMSNorm
except ImportError:
    TERMSNorm = None
from .operator import mla
from .logical import mla_logical

def _arguments(module,x):
    m=module
    supported=(m.landmark_enabled and m.landmark_backend=="triton" and m.landmark_block_size==64
        and m.use_nope and m.q_rank==m.kv_rank and m.q_rank in (32,64,128,256,512)
        and (m.qk_nope_head_dim,m.qk_rope_head_dim,m.v_head_dim)==(48,16,64)
        and m.gated_attention_enabled and m.gated_attention_position=="sdpa"
        and m.gated_attention_granularity=="headwise" and m.gated_attention_head_specific
        and m.gated_attention_activation=="sigmoid" and not m.fuse_gate_o_proj)
    if not supported:
        raise ValueError("unified MLA requires Landmark block64, NoPE 48+16/64, equal ranks, headwise sigmoid and MLA_FUSE_GATE_O_PROJ=0")
    linears=(m.qkv_a_proj,m.q_b_proj,m.kv_b_proj,m.o_proj)
    if any(type(z) is not torch.nn.Linear or z.bias is not None for z in linears):
        raise ValueError("unified MLA requires ordinary bias-free BF16 Linear projections")
    norms=(m.q_a_layernorm,m.kv_a_layernorm)
    if any(TERMSNorm is None or not isinstance(z,TERMSNorm) or not bool(getattr(z,"fuse_rmsnorm",False))
        or getattr(z.forward,"__globals__",{}).get("TE_RMSNORM_BACKEND") not in ("te","auto") for z in norms):
        raise ValueError("unified adapter is qualified for fused TE RMSNorm only")
    if any(bool(getattr(z,"zero_centered_gamma",False)) for z in norms):
        raise ValueError("zero-centered RMSNorm is not supported")
    if float(norms[0].eps)!=float(norms[1].eps):
        raise ValueError("unified MLA requires equal Q/KV RMSNorm epsilon")
    if os.environ.get("LANDMARK_BWD_IMPL","split")!="split":
        raise ValueError("unified MLA requires LANDMARK_BWD_IMPL=split")
    splits=int(os.environ.get("LANDMARK_MLA_SPLITS","1"))
    args=(x,*[z.weight for z in linears],*[z.weight for z in norms])
    return args,dict(heads=m.n_head,eps=float(norms[0].eps),splits=splits)

def unified_forward(module,x):
    args,kw=_arguments(module,x)
    return mla(*args,**kw)

def unified_logical(module,x,memory=None,max_history_tokens=0):
    args,kw=_arguments(module,x)
    if not module.hisa_enabled or module.remote_top_m<=0:
        raise ValueError("unified logical MLA requires HISA and positive remote_top_m")
    return mla_logical(*args,**kw,memory=memory,max_history_tokens=max_history_tokens,
        block_top_m=module.hisa_block_top_m,token_top_k=module.hisa_token_top_k,
        route_tile=module.remote_route_tile,query_chunk=module.remote_route_query_chunk)

