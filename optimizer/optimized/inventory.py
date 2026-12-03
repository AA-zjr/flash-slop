"""Frozen production-order Muon tensor inventory.

The names and shapes were read from the optimizer/model metadata in the baseline50
``final.pt`` under ``FakeTensorMode``; no tensor storage was loaded. Pinned-host
Muon replays in exactly this order, and the SHA-256 digest pins it.

Original module documentation, preserved verbatim from ``train.py``:

Frozen production-order Muon tensor inventory for the 1B KDA run.

The names and shapes were read from the optimizer/model metadata in the
baseline50 ``final.pt`` under ``FakeTensorMode``.  No tensor storage was loaded.
The generated sequence is deliberately self-contained so the CUDA latency gate
does not need a multi-gigabyte checkpoint in order to reproduce parameter-group
order.
"""


from __future__ import annotations


import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from typing import Iterable


EXPECTED_TENSOR_COUNT = 225
EXPECTED_PARAMETER_NUMEL = 814_638_080
EXPECTED_INVENTORY_SHA256 = (
    "41ed28788909cd6e281357963006269d8d3acb35638fe3f7ee69baecd2c00248"
)


@dataclass(frozen=True)
class MuonTensorSpec:
    ordinal: int
    name: str
    shape: tuple[int, int]

    @property
    def numel(self) -> int:
        return self.shape[0] * self.shape[1]


def _append(
    rows: list[tuple[str, tuple[int, int]]],
    prefix: str,
    entries: Iterable[tuple[str, tuple[int, int]]],
) -> None:
    rows.extend((prefix + suffix, shape) for suffix, shape in entries)


def _build_inventory() -> tuple[MuonTensorSpec, ...]:
    rows: list[tuple[str, tuple[int, int]]] = []
    kda_attention = (
        ("attn.qkv_proj.weight", (7680, 1280)),
        ("attn.fgb_proj.weight", (276, 1280)),
        ("attn.f_b_proj.weight", (2560, 128)),
        ("attn.g_b_proj.weight", (2560, 128)),
        ("attn.o_proj.weight", (1280, 2560)),
    )
    mla_attention = (
        ("attn.qkv_a_proj.weight", (548, 1280)),
        ("attn.q_b_proj.weight", (1280, 256)),
        ("attn.kv_b_proj.weight", (2240, 256)),
        ("attn.o_proj.weight", (1280, 1280)),
    )
    trunk_mlp = (
        ("mlp.fc1_weight", (5120, 1280)),
        ("mlp.fc2_weight", (1280, 5120)),
    )

    # Exact named_parameters()/Muon param-group order: 3 KDA then 1 MLA,
    # repeated through 32 trunk blocks.  Layer 31 is the final MLA block.
    for layer_index in range(32):
        prefix = f"transformer.h.{layer_index}."
        attention = mla_attention if (layer_index + 1) % 4 == 0 else kda_attention
        _append(rows, prefix, attention)
        _append(rows, prefix, trunk_mlp)

    # MTP depth 1 owns two input projections followed by one KDA block.  FP8 is
    # disabled for MTP in the production launcher, hence Sequential MLP names.
    rows.extend(
        (
            ("mtp_modules.0.h_proj.weight", (1280, 1280)),
            ("mtp_modules.0.e_proj.weight", (1280, 1280)),
        )
    )
    _append(rows, "mtp_modules.0.block.", kda_attention)
    _append(
        rows,
        "mtp_modules.0.block.",
        (
            ("mlp.0.weight", (5120, 1280)),
            ("mlp.2.weight", (1280, 5120)),
        ),
    )
    return tuple(
        MuonTensorSpec(ordinal=index, name=name, shape=shape)
        for index, (name, shape) in enumerate(rows)
    )


PRODUCTION_MUON_TENSORS = _build_inventory()


def inventory_payload(specs: Iterable[MuonTensorSpec] = PRODUCTION_MUON_TENSORS) -> bytes:
    return "".join(
        f"{spec.ordinal}\t{spec.name}\t{spec.shape[0]}\t{spec.shape[1]}\n"
        for spec in specs
    ).encode("utf-8")


def inventory_sha256(
    specs: Iterable[MuonTensorSpec] = PRODUCTION_MUON_TENSORS,
) -> str:
    return hashlib.sha256(inventory_payload(specs)).hexdigest()


def validate_inventory() -> None:
    specs = PRODUCTION_MUON_TENSORS
    if len(specs) != EXPECTED_TENSOR_COUNT:
        raise RuntimeError(f"Muon tensor count drifted: {len(specs)}")
    if tuple(spec.ordinal for spec in specs) != tuple(range(len(specs))):
        raise RuntimeError("Muon tensor ordinals are not contiguous and ordered")
    if len({spec.name for spec in specs}) != len(specs):
        raise RuntimeError("Muon tensor names are not unique")
    total = sum(spec.numel for spec in specs)
    if total != EXPECTED_PARAMETER_NUMEL:
        raise RuntimeError(f"Muon parameter count drifted: {total}")
    digest = inventory_sha256(specs)
    if digest != EXPECTED_INVENTORY_SHA256:
        raise RuntimeError(f"Muon inventory digest drifted: {digest}")
    if max(spec.numel for spec in specs) != 7680 * 1280:
        raise RuntimeError("largest Muon tensor is no longer [7680,1280]")
