"""Static, tokenizer-verified multi-axis external validation packs (EXTVAL1).

Evaluates disjoint external validation suites (NL, Code CLM, Code FIM, Math,
and True 64K Long-Context) with zero subprocess startup overhead, exact
UTF-8 Bits-Per-Byte (BPB), and per-chunk position breakdown (chunk0..chunkN)
to detect both cross-domain catastrophic forgetting and long-context decay.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

EXTVAL_SCHEMA = "EXTVAL1"
DEFAULT_EXTERNAL_VAL_AXES: tuple[str, ...] = (
    "nl",
    "code_clm",
    "code_fim",
    "math",
    "longctx",
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class ExternalValAxisPack:
    axis: str
    input_ids: torch.Tensor       # [G, C, T], int32
    targets: torch.Tensor         # [G, C, T], int32 (-1 = ignored)
    valid_utf8_bytes: torch.Tensor  # [G, C], int64
    sources: tuple[str, ...]
    description: str

    @property
    def num_groups(self) -> int:
        return int(self.input_ids.shape[0])

    @property
    def chunks_per_group(self) -> int:
        return int(self.input_ids.shape[1])

    @property
    def chunk_real_tokens(self) -> int:
        return int(self.input_ids.shape[2])


@dataclass(frozen=True)
class ExternalValSuite:
    root: Path
    manifest: dict[str, Any]
    axes: dict[str, ExternalValAxisPack]


def save_external_val_axis(
    out_dir: str | Path,
    *,
    axis: str,
    input_ids: torch.Tensor,
    targets: torch.Tensor,
    valid_utf8_bytes: torch.Tensor,
    sources: Sequence[str],
    description: str = "",
) -> dict[str, Any]:
    """Persist one axis tensor bundle as ``<axis>.pt`` and return its manifest entry."""
    if input_ids.ndim != 3 or targets.shape != input_ids.shape:
        raise ValueError(
            f"Axis {axis!r} expects matching 3D [G, C, T] tensors, got "
            f"input_ids={tuple(input_ids.shape)}, targets={tuple(targets.shape)}"
        )
    if valid_utf8_bytes.shape != input_ids.shape[:2]:
        raise ValueError(
            f"Axis {axis!r} expects valid_utf8_bytes shape {tuple(input_ids.shape[:2])}, "
            f"got {tuple(valid_utf8_bytes.shape)}"
        )
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    rel_file = f"{axis}.pt"
    out_path = root / rel_file
    in_i32 = input_ids.to(dtype=torch.int32, device="cpu").contiguous()
    tgt_i32 = targets.to(dtype=torch.int32, device="cpu").contiguous()
    bytes_i64 = valid_utf8_bytes.to(dtype=torch.int64, device="cpu").contiguous()

    payload = {
        "schema": EXTVAL_SCHEMA,
        "axis": str(axis),
        "input_ids": in_i32,
        "targets": tgt_i32,
        "valid_utf8_bytes": bytes_i64,
        "sources": [str(s) for s in sources],
        "description": str(description),
    }
    torch.save(payload, out_path)
    valid_tokens = int((tgt_i32 != -1).sum().item())
    total_bytes = int(bytes_i64.sum().item())
    return {
        "axis": str(axis),
        "file": rel_file,
        "sha256": _sha256_file(out_path),
        "num_groups": int(in_i32.shape[0]),
        "chunks_per_group": int(in_i32.shape[1]),
        "chunk_real_tokens": int(in_i32.shape[2]),
        "total_positions": int(in_i32.numel()),
        "total_valid_tokens": valid_tokens,
        "total_utf8_bytes": total_bytes,
        "sources": [str(s) for s in sources],
        "description": str(description),
    }


def write_external_val_manifest(
    out_dir: str | Path,
    *,
    tokenizer_sha256: str,
    vocab_size: int,
    chunk_real_tokens: int,
    chunks_per_group: int,
    axes_meta: Mapping[str, dict[str, Any]],
    seed: int = 20260401,
    extra: Mapping[str, Any] | None = None,
) -> Path:
    """Write ``manifest.json`` for an ``EXTVAL1`` validation directory."""
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "schema": EXTVAL_SCHEMA,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "tokenizer_sha256": str(tokenizer_sha256),
        "vocab_size": int(vocab_size),
        "chunk_real_tokens": int(chunk_real_tokens),
        "chunks_per_group": int(chunks_per_group),
        "seed": int(seed),
        "axes": dict(axes_meta),
    }
    if extra:
        manifest["extra"] = dict(extra)
    manifest_path = root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest_path


def load_external_val_pack(
    val_dir: str | Path,
    *,
    expected_tokenizer_sha256: str | None = None,
    expected_chunk_real_tokens: int | None = None,
    expected_chunks_per_group: int | None = None,
    verify_sha256: bool = True,
    axes_filter: Sequence[str] | None = None,
) -> ExternalValSuite:
    """Load and fail-closed verify an ``EXTVAL1`` static validation pack."""
    root = Path(val_dir).expanduser().resolve()
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"External val manifest not found: {manifest_path}. "
            "Build one via `python3 scripts/data/build_external_val.py --out <dir>`."
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != EXTVAL_SCHEMA:
        raise RuntimeError(
            f"Unsupported external val schema={manifest.get('schema')!r}; expected {EXTVAL_SCHEMA!r}"
        )
    if expected_tokenizer_sha256 and manifest.get("tokenizer_sha256") != expected_tokenizer_sha256:
        raise RuntimeError(
            "External val tokenizer_sha256 mismatch: "
            f"pack={manifest.get('tokenizer_sha256')!r} vs active={expected_tokenizer_sha256!r}. "
            "Rebuild the external val pack with the active tokenizer."
        )
    if (
        expected_chunk_real_tokens is not None
        and int(manifest.get("chunk_real_tokens", -1)) != int(expected_chunk_real_tokens)
    ):
        raise RuntimeError(
            "External val chunk_real_tokens mismatch: "
            f"pack={manifest.get('chunk_real_tokens')} vs active={expected_chunk_real_tokens}. "
            "Rebuild with `--chunk-real-tokens` matching model training_real_context_size."
        )
    if (
        expected_chunks_per_group is not None
        and int(manifest.get("chunks_per_group", -1)) != int(expected_chunks_per_group)
    ):
        raise RuntimeError(
            "External val chunks_per_group mismatch: "
            f"pack={manifest.get('chunks_per_group')} vs active={expected_chunks_per_group}."
        )

    axes_meta = manifest.get("axes")
    if not isinstance(axes_meta, dict) or not axes_meta:
        raise RuntimeError(f"External val manifest has no axes: {manifest_path}")

    wanted = list(axes_filter) if axes_filter else list(axes_meta.keys())
    loaded_axes: dict[str, ExternalValAxisPack] = {}
    for axis in wanted:
        if axis not in axes_meta:
            raise RuntimeError(f"Requested external val axis {axis!r} not in manifest {list(axes_meta)}")
        meta = axes_meta[axis]
        axis_path = root / str(meta["file"])
        if not axis_path.is_file():
            raise FileNotFoundError(f"Missing external val axis file: {axis_path}")
        if verify_sha256:
            actual_sha = _sha256_file(axis_path)
            if actual_sha != meta.get("sha256"):
                raise RuntimeError(
                    f"External val sha256 mismatch for {axis_path}: "
                    f"actual={actual_sha} expected={meta.get('sha256')}"
                )
        try:
            blob = torch.load(axis_path, map_location="cpu", weights_only=True)
        except TypeError:
            blob = torch.load(axis_path, map_location="cpu")
        if blob.get("schema") != EXTVAL_SCHEMA or blob.get("axis") != axis:
            raise RuntimeError(f"Corrupt external val axis header in {axis_path}")
        in_ids = blob["input_ids"]
        tgts = blob["targets"]
        b_cnt = blob["valid_utf8_bytes"]
        if (
            in_ids.ndim != 3
            or tgts.shape != in_ids.shape
            or b_cnt.shape != in_ids.shape[:2]
            or int(in_ids.shape[1]) != int(manifest["chunks_per_group"])
            or int(in_ids.shape[2]) != int(manifest["chunk_real_tokens"])
        ):
            raise RuntimeError(
                f"External val tensor shape mismatch in {axis_path}: "
                f"in={tuple(in_ids.shape)}, tgt={tuple(tgts.shape)}, bytes={tuple(b_cnt.shape)}"
            )
        loaded_axes[axis] = ExternalValAxisPack(
            axis=axis,
            input_ids=in_ids,
            targets=tgts,
            valid_utf8_bytes=b_cnt,
            sources=tuple(blob.get("sources") or meta.get("sources") or ()),
            description=str(blob.get("description") or meta.get("description") or ""),
        )

    return ExternalValSuite(root=root, manifest=manifest, axes=loaded_axes)


def evaluate_external_val(
    model: Any,
    config: Any,
    val_source: str | Path | ExternalValSuite,
    *,
    tokenizer_sha256: str | None = None,
    logical_geometry: Any = None,
    loss_fn: Any = None,
    device: str = "cuda",
    max_groups_per_axis: int = 0,
    axes_filter: Sequence[str] | None = None,
    use_fp8: bool = True,
) -> dict[str, Any]:
    """Run deterministic multi-axis evaluation over a static ``EXTVAL1`` pack."""
    if loss_fn is None:
        from speed.loss import compute_lm_loss_eager as loss_fn

    if isinstance(val_source, ExternalValSuite):
        suite = val_source
    else:
        exp_t = (
            int(logical_geometry.chunk_real_tokens)
            if logical_geometry is not None
            else int(getattr(config, "training_real_context_size", getattr(config, "block_size", 0)))
        )
        exp_c = (
            int(logical_geometry.chunks)
            if logical_geometry is not None
            else int(getattr(config, "logical_context_chunks", 1))
        )
        suite = load_external_val_pack(
            val_source,
            expected_tokenizer_sha256=tokenizer_sha256,
            expected_chunk_real_tokens=exp_t if exp_t > 0 else None,
            expected_chunks_per_group=exp_c if exp_c > 0 else None,
            verify_sha256=False,
            axes_filter=axes_filter,
        )

    use_cuda = str(device).startswith("cuda")
    fp8_active = bool(use_fp8 and use_cuda and getattr(config, "fp8_enabled", False))
    if fp8_active:
        from speed.fp8 import set_te_first_microbatch, te_fp8_autocast_context
        fp8_ctx_factory = lambda: te_fp8_autocast_context(local_only=True)
    else:
        set_te_first_microbatch = None
        fp8_ctx_factory = contextlib.nullcontext

    any_multichunk = any(p.chunks_per_group > 1 for p in suite.axes.values())
    use_logical = bool(
        (logical_geometry is not None and getattr(logical_geometry, "enabled", False))
        or any_multichunk
        or bool(getattr(config, "umolt_enabled", False))
    )
    loss_backend = str(getattr(config, "loss_backend", "fused_chunked"))
    sanity_max = float(getattr(config, "loss_sanity_max", 50.0))

    was_training = bool(model.training)
    started = time.perf_counter()
    axis_results: dict[str, dict[str, Any]] = {}
    macro_losses: list[float] = []
    macro_bpbs: list[float] = []
    total_valid_tokens_all = 0
    total_utf8_bytes_all = 0

    try:
        model.eval()
        with torch.no_grad():
            for axis_name, pack in suite.axes.items():
                if axes_filter and axis_name not in axes_filter:
                    continue
                n_groups = pack.num_groups
                if max_groups_per_axis and max_groups_per_axis > 0:
                    n_groups = min(n_groups, int(max_groups_per_axis))
                n_chunks = pack.chunks_per_group
                chunk_nll_sum = [0.0] * n_chunks
                chunk_tok_sum = [0] * n_chunks
                chunk_byte_sum = [0] * n_chunks
                axis_nll_sum = 0.0
                axis_tok_sum = 0
                axis_byte_sum = 0

                for g_idx in range(n_groups):
                    state = None
                    for c_idx in range(n_chunks):
                        x_cpu = pack.input_ids[g_idx, c_idx].unsqueeze(0).to(dtype=torch.long)
                        y_cpu = pack.targets[g_idx, c_idx].unsqueeze(0).to(dtype=torch.long)
                        valid_cnt = int((y_cpu != -1).sum().item())
                        if valid_cnt <= 0:
                            state = None
                            continue
                        utf8_b = int(pack.valid_utf8_bytes[g_idx, c_idx].item())
                        x = x_cpu.to(device=device, non_blocking=use_cuda)
                        y = y_cpu.to(device=device, non_blocking=use_cuda)
                        if set_te_first_microbatch is not None:
                            set_te_first_microbatch(g_idx == 0 and c_idx == 0)
                        with torch.amp.autocast(
                            device_type="cuda", dtype=torch.bfloat16, enabled=use_cuda
                        ):
                            with fp8_ctx_factory():
                                if use_logical and hasattr(model, "forward_logical_chunk"):
                                    hidden, state = model.forward_logical_chunk(
                                        x,
                                        state=state,
                                        is_first_microbatch=(g_idx == 0 and c_idx == 0),
                                    )
                                else:
                                    hidden = model(x)
                                chunk_mean_loss = loss_fn(
                                    model,
                                    hidden,
                                    y,
                                    loss_backend=loss_backend,
                                    ignore_index=-1,
                                    sanity_max=sanity_max,
                                )
                        loss_val = float(chunk_mean_loss.detach().float().item())
                        if not math.isfinite(loss_val):
                            raise RuntimeError(
                                f"External val non-finite loss on axis={axis_name} "
                                f"group={g_idx} chunk={c_idx}: {loss_val!r}"
                            )
                        nll_sum = loss_val * float(valid_cnt)
                        chunk_nll_sum[c_idx] += nll_sum
                        chunk_tok_sum[c_idx] += valid_cnt
                        chunk_byte_sum[c_idx] += utf8_b
                        axis_nll_sum += nll_sum
                        axis_tok_sum += valid_cnt
                        axis_byte_sum += utf8_b
                    state = None

                if axis_tok_sum <= 0:
                    raise RuntimeError(f"External val axis {axis_name!r} had 0 valid scored tokens")
                mean_loss = axis_nll_sum / float(axis_tok_sum)
                ppl = math.exp(min(mean_loss, 50.0))
                bpb = (
                    (axis_nll_sum / math.log(2.0)) / float(axis_byte_sum)
                    if axis_byte_sum > 0
                    else float("nan")
                )
                chunk_losses = [
                    (chunk_nll_sum[i] / float(chunk_tok_sum[i])) if chunk_tok_sum[i] > 0 else float("nan")
                    for i in range(n_chunks)
                ]
                entry: dict[str, Any] = {
                    "loss": round(mean_loss, 6),
                    "ppl": round(ppl, 4),
                    "bpb": round(bpb, 6) if math.isfinite(bpb) else None,
                    "valid_tokens": int(axis_tok_sum),
                    "utf8_bytes": int(axis_byte_sum),
                    "groups_evaluated": int(n_groups),
                    "chunk_losses": [round(v, 6) if math.isfinite(v) else None for v in chunk_losses],
                }
                if n_chunks >= 2 and math.isfinite(chunk_losses[0]) and math.isfinite(chunk_losses[-1]):
                    entry["gain_c0_to_last"] = round(chunk_losses[0] - chunk_losses[-1], 6)
                axis_results[axis_name] = entry
                macro_losses.append(mean_loss)
                if math.isfinite(bpb):
                    macro_bpbs.append(bpb)
                total_valid_tokens_all += axis_tok_sum
                total_utf8_bytes_all += axis_byte_sum
    finally:
        if was_training:
            model.train()

    elapsed_s = time.perf_counter() - started
    macro_loss = sum(macro_losses) / max(1, len(macro_losses))
    macro_bpb = (sum(macro_bpbs) / len(macro_bpbs)) if macro_bpbs else float("nan")
    macro_ppl = math.exp(min(macro_loss, 50.0))
    return {
        "schema": EXTVAL_SCHEMA,
        "val_dir": str(suite.root),
        "val_macro_loss": round(macro_loss, 6),
        "val_macro_ppl": round(macro_ppl, 4),
        "val_macro_bpb": round(macro_bpb, 6) if math.isfinite(macro_bpb) else None,
        "total_valid_tokens": int(total_valid_tokens_all),
        "total_utf8_bytes": int(total_utf8_bytes_all),
        "elapsed_seconds": round(elapsed_s, 3),
        "axes": axis_results,
    }
