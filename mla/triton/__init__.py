"""MLA Triton optimization layer. Import explicitly to opt in.

One module per optimization, named after it:

``pack_k``          fuse the noPE ++ rope key pack (fwd + bwd scatter)
``pack_qk_rope``    fuse split-half RoPE with the Q/K pack
``gate_o_proj``     fuse the SDPA-output context gate into the O-projection GEMM
``sparse_logical``  MLA-side caller for compressed remote Landmark / HISA routing

The capabilities these call into are **not** re-exported here. Landmark and HISA
live in the MLA-private ``train.mla.landmark``; the context gate lives in the
MLA-private ``train.mla.gated_attention``. ``sparse_logical`` and
``gate_o_proj`` are the only sanctioned ways to reach them, and they are
themselves MLA-internal.
"""

from .gate_o_proj import can_fuse_gate_o_proj, fused_gate_o_proj
from .pack_k import FusedMLAPackKFunc, fused_mla_pack_k
from .pack_qk_rope import FusedMLAPackQKRoPEFunc, fused_mla_pack_qk_rope
from .sparse_logical import (
    sparse_remote_logical_chunk,
    validate_sparse_remote_geometry,
)

__all__ = [
    "fused_mla_pack_k",
    "FusedMLAPackKFunc",
    "fused_mla_pack_qk_rope",
    "FusedMLAPackQKRoPEFunc",
    "fused_gate_o_proj",
    "can_fuse_gate_o_proj",
    "sparse_remote_logical_chunk",
    "validate_sparse_remote_geometry",
]
