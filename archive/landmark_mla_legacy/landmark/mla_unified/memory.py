import torch
def _retain_detached_compressed_mla_tail(
    prefix_compressed_kv,
    prefix_k_rope,
    current_compressed_kv,
    current_k_rope,
    *,
    max_history_tokens: int,
):
    """Retain compressed detached MLA history for the next logical chunk."""
    max_history_tokens = int(max_history_tokens)
    if max_history_tokens < 0:
        raise ValueError("max_history_tokens must be non-negative")
    current_compressed_kv = current_compressed_kv.detach()
    current_k_rope = current_k_rope.detach()
    if prefix_compressed_kv is not None:
        if prefix_k_rope is None:
            raise ValueError("compressed MLA history requires k_rope")
        if prefix_compressed_kv.shape[:1] != current_compressed_kv.shape[:1]:
            raise ValueError("compressed MLA history batch geometry changed")
        if prefix_compressed_kv.shape[-1] != current_compressed_kv.shape[-1]:
            raise ValueError("compressed MLA latent rank changed")
        if prefix_k_rope.shape[0] != current_k_rope.shape[0] or prefix_k_rope.shape[-2:] != current_k_rope.shape[-2:]:
            raise ValueError("compressed MLA RoPE geometry changed")
    if max_history_tokens == 0:
        return {
            "compressed_kv": current_compressed_kv[:, :0].detach(),
            "k_rope": current_k_rope[:, :0].detach(),
        }
    cur_len = current_compressed_kv.size(1)
    if cur_len >= max_history_tokens:
        return {
            "compressed_kv": current_compressed_kv[:, -max_history_tokens:].contiguous().detach(),
            "k_rope": current_k_rope[:, -max_history_tokens:].contiguous().detach(),
        }
    if prefix_compressed_kv is None:
        combined_c = current_compressed_kv
        combined_r = current_k_rope
    else:
        keep_prefix = max_history_tokens - cur_len
        if prefix_compressed_kv.size(1) > keep_prefix:
            prefix_c = prefix_compressed_kv[:, -keep_prefix:].detach()
            prefix_r = prefix_k_rope[:, -keep_prefix:].detach()
        else:
            prefix_c = prefix_compressed_kv.detach()
            prefix_r = prefix_k_rope.detach()
        combined_c = torch.cat((prefix_c, current_compressed_kv), dim=1)
        combined_r = torch.cat((prefix_r, current_k_rope), dim=1)
    return {
        "compressed_kv": combined_c.contiguous().detach(),
        "k_rope": combined_r.contiguous().detach(),
    }
