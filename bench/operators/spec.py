"""Geometry, hardware peaks, and analytical cost models.

FLOP/byte counts are *analytical models* of each stage at a given geometry —
they feed the roofline classifier, they are not measured counters.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Geometry:
    """One workload point for a module case."""

    name: str
    batch: int
    seq_len: int
    heads: int
    head_dim: int
    v_head_dim: int | None = None
    hidden: int = 2560
    dtype_bytes: int = 2  # bf16

    @property
    def kv_head_dim(self) -> int:
        return self.v_head_dim if self.v_head_dim is not None else self.head_dim


# Named geometries: production prefill, a mid size for quick runs, decode, and
# a tiny one for CPU smoke tests of the framework itself.
GEOMETRIES: dict[str, Geometry] = {
    "prefill_prod": Geometry("prefill_prod", 1, 16384, 20, 128, hidden=2560),
    "prefill_mid": Geometry("prefill_mid", 2, 4096, 20, 128, hidden=2560),
    "prefill_small": Geometry("prefill_small", 2, 1024, 8, 128, hidden=2048),
    "decode": Geometry("decode", 8, 1, 20, 128, hidden=2560),
    "tiny": Geometry("tiny", 2, 256, 4, 32, hidden=256, dtype_bytes=4),
}


def geometry_by_name(name: str) -> Geometry:
    if name not in GEOMETRIES:
        raise KeyError(f"unknown geometry {name!r}; available: {sorted(GEOMETRIES)}")
    return GEOMETRIES[name]


@dataclass(frozen=True)
class HardwarePeaks:
    """Machine balance used by the roofline classifier.

    Values are nameplate bf16-dense tensor-core FLOP/s and DRAM GB/s; override
    with ``BENCH_PEAKS_JSON`` ({"flops": ..., "mem_bw": ...}) when a rig has
    measured values or an unknown GPU.
    """

    flops: float
    mem_bw: float
    source: str = "nameplate"

    def ratios(self, flops_achieved: float, bytes_achieved: float, seconds: float):
        """Return (TFLOP/s, GB/s, compute-fraction-of-peak, memory-fraction-of-peak)."""
        tflops = flops_achieved / seconds / 1e12
        gbps = bytes_achieved / seconds / 1e9
        return tflops, gbps, tflops / (self.flops / 1e12), gbps / (self.mem_bw / 1e9)


# Nameplate table keyed by device-name substring (first match wins).
# Hopper entries matter: SM90 is the training target, and tilelang's
# TMA/warp-spec features are native there.
_PEAK_TABLE: dict[str, tuple[float, float]] = {
    "5090": (209.5e12, 1792e9),   # GB202: bf16 dense TC ~2x FP32, GDDR7 512-bit
    "sm120": (209.5e12, 1792e9),
    "h20": (148e12, 4000e9),      # Hopper China SKU: full 4TB/s HBM3, cut TC
    "h800": (989.0e12, 3350e9),   # H100-class compute, NVLink cut
    "h100": (989.0e12, 3350e9),   # SXM bf16 dense, HBM3
    "h200": (989.0e12, 4800e9),   # HBM3e 141GB
    "b200": (2250e12, 8000e9),    # Blackwell DC, FP4-heavy marketing; bf16 dense ~2.25P
    "a100": (312.0e12, 2039e9),   # 80GB SXM
    "4090": (165.2e12, 1008e9),
}
_FALLBACK_PEAKS = (100e12, 800e9)


def hardware_peaks(device_name: str = "", device_type: str = "cuda") -> HardwarePeaks:
    env = os.environ.get("BENCH_PEAKS_JSON", "").strip()
    if env:
        raw = json.loads(env)
        return HardwarePeaks(float(raw["flops"]), float(raw["mem_bw"]), source="BENCH_PEAKS_JSON")
    if device_type == "cpu":
        # CPU peak numbers are rough; the classifier marks CPU results as
        # approximate anyway (framework smoke runs, not tuning targets).
        return HardwarePeaks(0.5e12, 50e9, source="cpu-approx")
    lowered = device_name.lower()
    for key, (flops, bw) in _PEAK_TABLE.items():
        if key in lowered:
            return HardwarePeaks(flops, bw, source=f"table:{key}")
    return HardwarePeaks(*_FALLBACK_PEAKS, source="fallback-guess")


# ---------------------------------------------------------------------------
# Analytical stage models
# ---------------------------------------------------------------------------

def linear_model(g: Geometry, in_features: int, out_features: int):
    """FLOPs/bytes of one ``[B,T,Cin] @ [Cin,Cout]`` Linear call.

    Weights counted once per call (assumed L2-resident or streamed once);
    activations counted at the geometry's dtype width.
    """
    e = g.dtype_bytes
    elems = g.batch * g.seq_len
    flops = 2 * elems * in_features * out_features
    nbytes = e * (elems * in_features + elems * out_features + in_features * out_features)
    return flops, nbytes


def depthwise_conv_model(g: Geometry, channels: int, kernel_size: int):
    e = g.dtype_bytes
    elems = g.batch * g.seq_len
    flops = 2 * elems * channels * kernel_size
    nbytes = e * (2 * elems * channels + channels * kernel_size)
    return flops, nbytes


def norm_model(g: Geometry, features: int, per_head: bool = False):
    e = g.dtype_bytes
    n = g.batch * g.seq_len * g.heads if per_head else g.batch * g.seq_len
    dims = features if per_head else features
    flops = 5 * n * dims  # rsqrt + mean + mul chain
    nbytes = e * 2 * n * dims
    return flops, nbytes


def matrix_state_core_model(g: Geometry, gates: int = 0):
    """KDA / GDN-2 style delta-rule core on S in R^{H x K x V}, per token:
    decay (K*V mul), gated read (2*K*V FMA), rank-1 write (K*V FMA),
    output read (K*V FMA)  ~=  12*K*V FLOPs plus small vector terms.
    Bytes: fp32 state is read twice and written twice per step (dominant term).
    """
    elems = g.batch * g.seq_len * g.heads
    kv = g.head_dim * g.kv_head_dim
    vec = (g.head_dim + g.kv_head_dim) * 10 + 6 * gates * g.head_dim
    flops = elems * (12 * kv + vec)
    nbytes = elems * (4 * 4 * kv)  # 4 passes over the fp32 state
    return flops, nbytes


def causal_sdpa_model(g: Geometry, qk_dim: int, v_dim: int):
    """Causal attention: QK^T + softmax + PV, halved for causality."""
    e = g.dtype_bytes
    t, h = g.seq_len, g.heads
    elems = g.batch * h
    flops = elems * t * (t + 1) * (qk_dim + v_dim)
    nbytes = e * elems * t * (qk_dim + qk_dim + v_dim + v_dim)
    return flops, nbytes
