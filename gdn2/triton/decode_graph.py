from __future__ import annotations

from typing import Any

import torch
from torch import nn

from ..native import GDN2Attention


class GraphedGDN2Decode(nn.Module):
    def __init__(
        self,
        attn: GDN2Attention,
        batch: int,
        max_seq_len: int,
        *,
        dtype: torch.dtype | None = None,
        warmup: int = 3,
    ):
        super().__init__()
        if not torch.cuda.is_available():
            raise RuntimeError("GraphedGDN2Decode requires CUDA")
        if attn.training:
            raise RuntimeError("GraphedGDN2Decode requires attn in eval mode")
        batch = int(batch)
        max_seq_len = int(max_seq_len)
        if batch < 1:
            raise ValueError(f"batch must be >= 1, got {batch}")
        if max_seq_len < 1:
            raise ValueError(f"max_seq_len must be >= 1, got {max_seq_len}")
        device = attn.o_proj.weight.device
        if device.type != "cuda":
            raise RuntimeError("GraphedGDN2Decode requires a CUDA module")

        self.attn = attn
        self._device = device
        self._max_seq_len = max_seq_len
        dtype = dtype or attn.o_proj.weight.dtype

        with torch.cuda.device(self._device):
            self._static_x = torch.zeros(batch, 1, attn.hidden_size, dtype=dtype, device=device)
            self._cache = attn.allocate_decode_cache(batch, max_seq_len, device=device, dtype=dtype)

            stream = torch.cuda.Stream(device=device)
            stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(stream), torch.no_grad():
                for _ in range(max(warmup, 1)):
                    self._cache["seq_len"] = 0
                    self._static_out, _ = attn.decode_step(self._static_x, self._cache)
            torch.cuda.current_stream(device).wait_stream(stream)

            self._cache["seq_len"] = 0
            self._graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._graph, stream=stream), torch.no_grad():
                self._static_out, _ = attn.decode_step(self._static_x, self._cache)

        self.reset()

    @torch.no_grad()
    def reset(self) -> None:
        with torch.cuda.device(self._device):
            self._cache["recurrent_state"].zero_()
            conv = self._cache.get("conv")
            if isinstance(conv, dict):
                for buf in conv.values():
                    if isinstance(buf, torch.Tensor):
                        buf.zero_()
        self._cache["seq_len"] = 0

    @torch.no_grad()
    def load_cache(self, cache: dict[str, Any]) -> None:
        seq_len = int(cache.get("seq_len", 0))
        if seq_len < 0 or seq_len > self._max_seq_len:
            raise RuntimeError(f"GDN-2 cache seq_len {seq_len} out of range [0, {self._max_seq_len}]")
        with torch.cuda.device(self._device):
            src_state = cache.get("recurrent_state")
            if src_state is None:
                self._cache["recurrent_state"].zero_()
            else:
                if src_state.shape != self._cache["recurrent_state"].shape:
                    raise ValueError(
                        f"recurrent_state shape mismatch: got {tuple(src_state.shape)}, "
                        f"expected {tuple(self._cache['recurrent_state'].shape)}"
                    )
                self._cache["recurrent_state"].copy_(src_state)
            dst_conv = self._cache.get("conv")
            if isinstance(dst_conv, dict):
                src_conv = cache.get("conv") or {}
                for name, buf in dst_conv.items():
                    if not isinstance(buf, torch.Tensor):
                        continue
                    src = src_conv.get(name)
                    if src is None:
                        buf.zero_()
                    else:
                        if src.shape != buf.shape:
                            raise ValueError(
                                f"conv[{name!r}] shape mismatch: got {tuple(src.shape)}, expected {tuple(buf.shape)}"
                            )
                        buf.copy_(src)
        self._cache["seq_len"] = seq_len

    @torch.no_grad()
    def step(self, x: torch.Tensor, clone_output: bool = True) -> torch.Tensor:
        if x.shape != self._static_x.shape:
            raise ValueError(f"Expected input shape {tuple(self._static_x.shape)}, got {tuple(x.shape)}")
        seq_len = int(self._cache["seq_len"])
        if seq_len >= self._max_seq_len:
            raise RuntimeError(f"GDN-2 cache capacity exceeded: {seq_len}/{self._max_seq_len}")
        with torch.cuda.device(self._device):
            self._static_x.copy_(x)
            self._graph.replay()
            out = self._static_out.clone() if clone_output else self._static_out
        self._cache["seq_len"] = seq_len + 1
        return out

    @property
    def cache(self) -> dict[str, Any]:
        return self._cache


def graph_gdn2_decode(attn: GDN2Attention, batch: int, max_seq_len: int, **kwargs) -> GraphedGDN2Decode:
    return GraphedGDN2Decode(attn, batch, max_seq_len, **kwargs)
