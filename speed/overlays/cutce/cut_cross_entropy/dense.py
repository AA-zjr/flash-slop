# Copyright (C) 2024 Apple Inc. All Rights Reserved.
"""Sync-free dense-ignore adapter over the bundled CCE kernel implementation.

Unlike cce_linear_cross_entropy, this never builds a dynamic-length valids
array. All N rows remain fixed-shape; ignored labels and hidden rows are made
safe, and torch.where sends exactly zero dOut for ignored rows. The underlying
filter_eps approximation is preserved, NOT relabeled as exact. Use None for
exact-gradient reference tests. Does not materialize N x V logits.
"""
from __future__ import annotations
import torch
from cut_cross_entropy.cce import CCEParams, linear_cross_entropy_apply
from cut_cross_entropy.utils import _handle_eps
from speed.losses.dense_mask import prepare_dense_inputs, reduce_dense_losses


def dense_ignore_linear_cross_entropy(e, c, targets, *, ignore_index=-1,
                                      reduction='none', filter_eps='high',
                                      softcap=None, shift=False):
    if shift:
        raise ValueError('Dense adapter expects pre-shifted targets (shift=False)')
    if e.ndim<2 or e.shape[:-1]!=targets.shape or c.ndim!=2 or e.shape[-1]!=c.shape[1]:
        raise ValueError('Incompatible embedding/classifier/target shapes')
    if not e.is_cuda or c.device!=e.device or targets.device!=e.device:
        raise ValueError('Dense CutCE requires same-device CUDA tensors')
    if e.dtype not in (torch.float16,torch.bfloat16) or c.dtype!=e.dtype:
        raise ValueError('Dense CutCE requires matching FP16/BF16 embeddings and classifier')
    if targets.dtype not in (torch.int32,torch.int64):
        raise ValueError('Targets must be int32/int64')
    if targets.numel()==0 or c.shape[0]==0:
        raise ValueError('Dense CutCE requires non-empty input dimensions')
    if reduction not in ('none','sum','mean'):
        raise ValueError(f'Unknown reduction: {reduction}')
    shape=targets.shape
    safe_e,safe_t,valid=prepare_dense_inputs(e.reshape(-1,e.shape[-1]),targets.reshape(-1),ignore_index)
    params=CCEParams(targets=safe_t,valids=None,softcap=softcap,reduction='none',
                     filter_eps=_handle_eps(filter_eps,e.dtype),shift=False,batch_shape=safe_t.shape)
    losses=linear_cross_entropy_apply(safe_e.contiguous(),c,params)
    result=reduce_dense_losses(losses.reshape(-1),valid,reduction)
    return result.reshape(shape) if reduction=='none' else result
