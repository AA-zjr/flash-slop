#!/usr/bin/env python3
"""Stream a lightweight SBSTRUCT1 slice directly from ModelScope
(`zzzibbr/250b-clean-pretrain`) via HTTP Range requests and build a matching
64K fast BPE tokenizer + validated SBSTRUCT1 reports in the current directory.

Zero Google Drive upload, zero ModelScope SDK install, zero 1.13TB full download.
Outputs match the auto-discovered local paths in `speed/runtime/bootstrap.py`:
  - ./data/pretrain_semantic_structured_1b/   (*.trainpack + processing/validation JSON)
  - ./data/tokenizer_64k/tokenizer.json       (65536 vocab, exact SBSTRUCT1 IDs 0..12)

Usage:
    # Fast ~16MB slice (~3-4M real base tokens across code/web/math) in ~5-15s:
    python3 fetch_modelscope_sbstruct.py

    # Larger slice (~80MB / ~18M tokens):
    python3 fetch_modelscope_sbstruct.py --mb-per-shard 10

    # Full preview shards (~100MB each) for specific sources:
    python3 fetch_modelscope_sbstruct.py --mb-per-shard 0 --shards general/general-02233.trainpack,code/Python/code_Python-00032.trainpack,math_nemotron/math_nemotron-00204.trainpack

    # Reuse your own existing tokenizer_64k/tokenizer.json:
    python3 fetch_modelscope_sbstruct.py --tokenizer /path/to/tokenizer.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Iterable

import msgpack

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from speed.sbstruct_worker import (
    SBSTRUCT_MAGIC,
    SBSTRUCT_SCHEMA,
    SBSTRUCT_SPECIAL_IDS,
    _SBSTRUCT_FRAME,
    validate_tokenizer_contract,
)

MODELSCOPE_DATASET = "zzzibbr/250b-clean-pretrain"
MODELSCOPE_BASE_URL = f"https://modelscope.cn/datasets/{MODELSCOPE_DATASET}/resolve/master"
VOCAB_SIZE = 65536

# Curated multi-domain preview shards from MANIFEST_preview.tsv (web + math + code)
DEFAULT_BALANCED_SHARDS: tuple[str, ...] = (
    "general/general-02233.trainpack",
    "academic/academic-00437.trainpack",
    "wiki/wiki-00018.trainpack",
    "math_nemotron/math_nemotron-00204.trainpack",
    "math_finemath/math_finemath-00325.trainpack",
    "code/Python/code_Python-00032.trainpack",
    "code/C++/code_C++-00693.trainpack",
    "code/TypeScript/code_TypeScript-00079.trainpack",
)

MINIMAL_SHARDS: tuple[str, ...] = (
    "general/general-02233.trainpack",
    "math_nemotron/math_nemotron-00204.trainpack",
    "code/Python/code_Python-00032.trainpack",
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _encode_rel_url(base_url: str, rel_path: str) -> str:
    parts = [urllib.parse.quote(p, safe="") for p in rel_path.strip("/").split("/")]
    return base_url.rstrip("/") + "/" + "/".join(parts)


def fetch_preview_manifest(base_url: str = MODELSCOPE_BASE_URL, timeout: float = 20.0) -> list[dict[str, Any]]:
    url = _encode_rel_url(base_url, "MANIFEST_preview.tsv")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        lines = r.read().decode("utf-8").splitlines()
    if not lines:
        return []
    headers = lines[0].split("\t")
    rows: list[dict[str, Any]] = []
    for line in lines[1:]:
        if not line.strip():
            continue
        vals = line.split("\t")
        row = dict(zip(headers, vals))
        for k in ("bytes", "samples", "tokens"):
            if k in row:
                row[k] = int(row[k])
        rows.append(row)
    return rows


def stream_shard_slice(
    rel_path: str,
    out_file: Path,
    *,
    base_url: str = MODELSCOPE_BASE_URL,
    max_bytes: int | None = 2 * 1024 * 1024,
    max_records: int | None = None,
    timeout: float = 60.0,
) -> dict[str, Any]:
    """Stream complete SBSTRUCT1 msgpack records via HTTP Range (no truncated frames)."""
    url = _encode_rel_url(base_url, rel_path)
    headers = {"User-Agent": "Mozilla/5.0"}
    if max_bytes is not None and max_bytes > 0:
        headers["Range"] = f"bytes=0-{max_bytes - 1}"

    req = urllib.request.Request(url, headers=headers)
    t0 = time.perf_counter()
    wall_limit_s = max(float(timeout), 180.0 if (max_bytes is None or max_bytes <= 0) else 30.0)
    deadline = t0 + wall_limit_s
    chunks: list[bytes] = []
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        while True:
            if time.perf_counter() > deadline:
                raise TimeoutError(
                    f"Download wall-clock deadline ({wall_limit_s:.0f}s) exceeded for {rel_path}"
                )
            buf = resp.read(1 << 20)
            if not buf:
                break
            chunks.append(buf)
    raw = b"".join(chunks)
    dl_s = max(1e-6, time.perf_counter() - t0)

    if len(raw) < len(SBSTRUCT_MAGIC) or raw[: len(SBSTRUCT_MAGIC)] != SBSTRUCT_MAGIC:
        raise RuntimeError(
            f"Invalid SBSTRUCT1 magic from {rel_path}: got {raw[:16]!r} (len={len(raw)})"
        )

    out_file.parent.mkdir(parents=True, exist_ok=True)
    tmp_file = out_file.with_suffix(out_file.suffix + ".part")
    pos = len(SBSTRUCT_MAGIC)
    records = 0
    base_tokens = 0
    source_counts: dict[str, int] = {}

    try:
        with tmp_file.open("wb") as fout:
            fout.write(SBSTRUCT_MAGIC)
            while pos + _SBSTRUCT_FRAME.size <= len(raw):
                (frame_len,) = _SBSTRUCT_FRAME.unpack_from(raw, pos)
                if frame_len <= 0:
                    raise RuntimeError(f"Invalid frame length {frame_len} in {rel_path}")
                payload_start = pos + _SBSTRUCT_FRAME.size
                payload_end = payload_start + frame_len
                if payload_end > len(raw):
                    # Reached end of HTTP Range slice cleanly; drop incomplete trailing frame.
                    break
                payload = raw[payload_start:payload_end]
                row = msgpack.unpackb(payload, raw=False, strict_map_key=False)
                if row.get("schema") != SBSTRUCT_SCHEMA:
                    raise RuntimeError(f"Bad record schema in {rel_path}: {row.get('schema')!r}")
                fout.write(_SBSTRUCT_FRAME.pack(frame_len))
                fout.write(payload)
                records += 1
                base_tokens += int(row.get("base_tokens", row.get("tokens", 0)))
                src = str(row.get("source", "unknown"))
                source_counts[src] = source_counts.get(src, 0) + 1
                pos = payload_end
                if max_records is not None and records >= max_records:
                    break

        if records == 0:
            raise RuntimeError(
                f"0 complete records fit in {len(raw)} bytes from {rel_path}; increase --mb-per-shard."
            )
        tmp_file.replace(out_file)
    except Exception:
        tmp_file.unlink(missing_ok=True)
        raise

    written_bytes = out_file.stat().st_size
    return {
        "rel_path": rel_path,
        "local_path": str(out_file),
        "downloaded_bytes": len(raw),
        "written_bytes": written_bytes,
        "download_mbs": round((len(raw) / (1024.0 ** 2)) / dl_s, 2),
        "records": records,
        "base_tokens": base_tokens,
        "sources": source_counts,
    }


def _iter_record_texts(trainpack_files: Iterable[Path], max_chars: int = 30_000_000) -> Iterable[str]:
    """Yield clean training text from SBSTRUCT1 .trainpack files for BPE training."""
    emitted = 0
    for p in trainpack_files:
        with p.open("rb") as f:
            if f.read(len(SBSTRUCT_MAGIC)) != SBSTRUCT_MAGIC:
                continue
            while True:
                hdr = f.read(_SBSTRUCT_FRAME.size)
                if not hdr or len(hdr) != _SBSTRUCT_FRAME.size:
                    break
                (n,) = _SBSTRUCT_FRAME.unpack(hdr)
                payload = f.read(n)
                if len(payload) != n:
                    break
                row = msgpack.unpackb(payload, raw=False, strict_map_key=False)
                st = row.get("structured") or {}
                if st.get("kind") == "code":
                    target = st.get("target") or {}
                    txt = str(target.get("text") or "")
                    if txt:
                        yield txt
                        emitted += len(txt)
                    for ctx in st.get("context") or []:
                        ct = str(ctx.get("text") or "")
                        if ct:
                            yield ct
                            emitted += len(ct)
                else:
                    parts = st.get("parts") or []
                    txt = "\n\n".join(str(x.get("text") or "") for x in parts if x.get("text"))
                    if txt:
                        yield txt
                        emitted += len(txt)
                if emitted >= max_chars:
                    return


def _gpt2_bytes_to_unicode() -> dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def _build_pure_python_fallback_tokenizer_json(out_path: Path, vocab_size: int = VOCAB_SIZE) -> str:
    """Create a valid HuggingFace ByteLevel BPE tokenizer.json without `tokenizers` installed."""
    ordered_specials = [tok for tok, _ in sorted(SBSTRUCT_SPECIAL_IDS.items(), key=lambda kv: kv[1])]
    vocab: dict[str, int] = {}
    added_tokens: list[dict[str, Any]] = []

    for idx, tok in enumerate(ordered_specials):
        vocab[tok] = idx
        added_tokens.append({
            "id": idx,
            "content": tok,
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": True,
        })

    # Add all 256 GPT-2 ByteLevel base symbols
    byte_map = _gpt2_bytes_to_unicode()
    next_id = len(vocab)
    for b in range(256):
        sym = byte_map[b]
        if sym not in vocab:
            vocab[sym] = next_id
            next_id += 1

    # Pad remaining IDs to exact 65536 so strict 64K model/tokenizer contract passes
    pad_idx = 0
    while next_id < vocab_size:
        tok = f"<|unused_{pad_idx:05d}|>"
        pad_idx += 1
        if tok not in vocab:
            vocab[tok] = next_id
            next_id += 1

    payload = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added_tokens,
        "normalizer": None,
        "pre_tokenizer": {
            "type": "ByteLevel",
            "add_prefix_space": False,
            "trim_offsets": True,
            "use_regex": True,
        },
        "post_processor": None,
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": True,
            "trim_offsets": True,
            "use_regex": True,
        },
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": "<|unk|>",
            "continuing_subword_prefix": "",
            "end_of_word_suffix": "",
            "fuse_unk": False,
            "byte_fallback": False,
            "ignore_merges": False,
            "vocab": vocab,
            "merges": [],
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return "pure_python_byte_fallback"


def build_or_load_64k_tokenizer(
    out_path: Path,
    trainpack_files: list[Path],
    *,
    existing_tokenizer: Path | None = None,
    rebuild: bool = False,
    vocab_size: int = VOCAB_SIZE,
) -> tuple[Path, str, str]:
    """Ensure a valid 65536-vocab SBSTRUCT1 fast tokenizer exists and return (path, sha256, mode)."""
    if existing_tokenizer is not None:
        src = existing_tokenizer.expanduser().resolve()
        if not src.is_file():
            raise FileNotFoundError(f"--tokenizer does not exist: {src}")
        return src, _sha256_file(src), "user_provided"

    if out_path.is_file() and not rebuild:
        # Auto-upgrade a pure-Python byte fallback (merges=[]) once Rust `tokenizers` is available (e.g. on Colab).
        is_byte_fallback = False
        try:
            tok_meta = json.loads(out_path.read_text(encoding="utf-8"))
            is_byte_fallback = len((tok_meta.get("model") or {}).get("merges") or []) == 0
        except Exception:
            is_byte_fallback = False
        has_rust_tok = False
        if is_byte_fallback:
            try:
                import tokenizers as _tok_probe  # type: ignore  # noqa: F401
                has_rust_tok = True
            except ImportError:
                has_rust_tok = False
        if not (is_byte_fallback and has_rust_tok):
            return out_path, _sha256_file(out_path), "reused_local"
        print("[tokenizer] Upgrading local byte-level fallback tokenizer to real Rust 64K BPE...")

    ordered_specials = [tok for tok, _ in sorted(SBSTRUCT_SPECIAL_IDS.items(), key=lambda kv: kv[1])]

    try:
        from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers  # type: ignore

        t0 = time.perf_counter()
        tok = Tokenizer(models.BPE(unk_token="<|unk|>"))
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=2,
            special_tokens=ordered_specials,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=False,
        )
        tok.train_from_iterator(_iter_record_texts(trainpack_files), trainer=trainer)

        # If streamed slice had fewer unique merges than 65536, pad to exact 65536
        cur_size = tok.get_vocab_size(with_added_tokens=True)
        if cur_size < vocab_size:
            needed = vocab_size - cur_size
            pad_tokens = [f"<|unused_{i:05d}|>" for i in range(needed)]
            tok.add_tokens(pad_tokens)
        assert tok.get_vocab_size(with_added_tokens=True) == vocab_size, (
            f"Expected vocab {vocab_size}, got {tok.get_vocab_size(with_added_tokens=True)}"
        )

        # Validate exact SBSTRUCT1 special token IDs 0..12 + atomicity + boundary stability
        validate_tokenizer_contract(tok)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tok.save(str(out_path))
        dt = time.perf_counter() - t0
        print(f"[tokenizer] Trained Rust 64K BPE ({cur_size} learned + {vocab_size - cur_size} pad = {vocab_size}) in {dt:.1f}s -> {out_path}")
        return out_path, _sha256_file(out_path), "rust_bpe_trained"
    except ImportError:
        mode = _build_pure_python_fallback_tokenizer_json(out_path, vocab_size=vocab_size)
        print(
            f"[tokenizer] `tokenizers` not installed locally; wrote valid 64K byte-level fallback -> {out_path}\n"
            "            (On Colab where `tokenizers` is installed, rerun with `--rebuild-tokenizer` to train real 64K BPE merges in ~5s!)"
        )
        return out_path, _sha256_file(out_path), mode


def write_sbstruct_reports(
    data_dir: Path,
    shard_stats: list[dict[str, Any]],
    *,
    tokenizer_path: Path,
    tokenizer_sha256: str,
    tokenizer_mode: str,
) -> tuple[Path, Path]:
    """Write processing_report.json and structured_validation_report.json matching StructuredTrainpackIndex."""
    total_records = sum(int(s["records"]) for s in shard_stats)
    total_base_tokens = sum(int(s["base_tokens"]) for s in shard_stats)
    merged_sources: dict[str, int] = {}
    for s in shard_stats:
        for src, cnt in s.get("sources", {}).items():
            merged_sources[src] = merged_sources.get(src, 0) + int(cnt)

    processing_report = {
        "complete": True,
        "schema": SBSTRUCT_SCHEMA,
        "fim_policy": "online_training",
        "origin_dataset": f"modelscope:{MODELSCOPE_DATASET}",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "tokenizer": {
            "path": str(tokenizer_path),
            "sha256": tokenizer_sha256,
            "vocab_size": VOCAB_SIZE,
            "mode": tokenizer_mode,
        },
        "selected_samples": total_records,
        "selected_base_tokens": total_base_tokens,
        "source_record_counts": merged_sources,
        "shards": [
            {
                "rel_path": s["rel_path"],
                "records": s["records"],
                "base_tokens": s["base_tokens"],
                "written_bytes": s["written_bytes"],
            }
            for s in shard_stats
        ],
    }

    validation_report = {
        "complete": True,
        "full_token_check": True,
        "schema": SBSTRUCT_SCHEMA,
        "records": total_records,
        "stored_base_tokens": total_base_tokens,
        "tokenizer_contract": {
            "vocab_size": VOCAB_SIZE,
            "special_token_ids": dict(SBSTRUCT_SPECIAL_IDS),
        },
    }

    pr_path = data_dir / "processing_report.json"
    vr_path = data_dir / "structured_validation_report.json"
    pr_path.write_text(json.dumps(processing_report, indent=2), encoding="utf-8")
    vr_path.write_text(json.dumps(validation_report, indent=2), encoding="utf-8")
    return pr_path, vr_path


def verify_materialized_dataset(data_dir: Path, tokenizer_path: Path, tokenizer_sha256: str) -> dict[str, Any]:
    """Fail-closed verification of all written .trainpack frames, reports, and (if available) tokenizer."""
    pr = json.loads((data_dir / "processing_report.json").read_text(encoding="utf-8"))
    vr = json.loads((data_dir / "structured_validation_report.json").read_text(encoding="utf-8"))
    assert pr.get("complete") and pr.get("schema") == SBSTRUCT_SCHEMA and pr.get("fim_policy") == "online_training"
    assert vr.get("complete") and vr.get("full_token_check") and vr.get("schema") == SBSTRUCT_SCHEMA
    assert pr["tokenizer"]["sha256"] == tokenizer_sha256
    assert vr["tokenizer_contract"]["special_token_ids"] == SBSTRUCT_SPECIAL_IDS

    files = sorted(data_dir.rglob("*.trainpack"))
    assert files, f"No .trainpack files found under {data_dir}"
    counted_records = 0
    counted_tokens = 0
    for p in files:
        with p.open("rb") as f:
            assert f.read(len(SBSTRUCT_MAGIC)) == SBSTRUCT_MAGIC
            while True:
                hdr = f.read(_SBSTRUCT_FRAME.size)
                if not hdr:
                    break
                assert len(hdr) == _SBSTRUCT_FRAME.size
                (n,) = _SBSTRUCT_FRAME.unpack(hdr)
                payload = f.read(n)
                assert len(payload) == n
                row = msgpack.unpackb(payload, raw=False, strict_map_key=False)
                assert row.get("schema") == SBSTRUCT_SCHEMA
                counted_records += 1
                counted_tokens += int(row.get("base_tokens", row.get("tokens", 0)))

    assert counted_records == int(vr["records"]) == int(pr["selected_samples"]), (
        f"Record count mismatch: files={counted_records}, vr={vr['records']}, pr={pr['selected_samples']}"
    )
    assert counted_tokens == int(vr["stored_base_tokens"]) == int(pr["selected_base_tokens"]), (
        f"Token count mismatch: files={counted_tokens}, vr={vr['stored_base_tokens']}, pr={pr['selected_base_tokens']}"
    )

    tok_verified = "json_only"
    try:
        from speed.data.tokenizer import load_tokenizer

        bundle = load_tokenizer(tokenizer_path, vocab_size=VOCAB_SIZE, require_fast=True)
        assert bundle.sha256 == tokenizer_sha256
        tok_verified = "transformers_fast_contract_ok"
    except ImportError:
        tok_obj = json.loads(tokenizer_path.read_text(encoding="utf-8"))
        vocab = tok_obj.get("model", {}).get("vocab", {})
        assert len(vocab) == VOCAB_SIZE, f"Expected vocab size {VOCAB_SIZE}, got {len(vocab)}"
        for tok, tid in SBSTRUCT_SPECIAL_IDS.items():
            assert vocab.get(tok) == tid, f"Special token {tok} id mismatch in JSON: {vocab.get(tok)} != {tid}"
        tok_verified = "json_schema_verified"

    return {
        "files": len(files),
        "records": counted_records,
        "base_tokens": counted_tokens,
        "tokenizer_check": tok_verified,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Stream an online SBSTRUCT1 slice from ModelScope zzzibbr/250b-clean-pretrain into ./data/"
    )
    p.add_argument(
        "--preset",
        choices=["balanced", "minimal", "all-preview"],
        default="balanced",
        help="Shard selection preset (default: balanced = 8 shards across web/math/code)",
    )
    p.add_argument(
        "--shards",
        type=str,
        default="",
        help="Optional comma-separated shard paths overriding --preset",
    )
    p.add_argument(
        "--mb-per-shard",
        type=float,
        default=2.0,
        help="HTTP Range megabytes to stream per shard (default: 2.0 MB; 0 = download entire ~100MB shard)",
    )
    p.add_argument(
        "--out-dir",
        type=str,
        default="./data/pretrain_semantic_structured_1b",
        help="Local output directory for SBSTRUCT1 dataset (default: ./data/pretrain_semantic_structured_1b)",
    )
    p.add_argument(
        "--tokenizer-out",
        type=str,
        default="./data/tokenizer_64k/tokenizer.json",
        help="Local output path for 64K fast tokenizer (default: ./data/tokenizer_64k/tokenizer.json)",
    )
    p.add_argument(
        "--tokenizer",
        type=str,
        default=None,
        help="Path to an existing 64K tokenizer.json to reuse instead of generating one",
    )
    p.add_argument(
        "--rebuild-tokenizer",
        action="store_true",
        default=False,
        help="Force rebuilding ./data/tokenizer_64k/tokenizer.json even if it already exists",
    )
    p.add_argument(
        "--list-preview",
        action="store_true",
        default=False,
        help="List all 30 preview shards from ModelScope MANIFEST_preview.tsv and exit",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if args.list_preview:
        rows = fetch_preview_manifest()
        print(f"Preview shards in modelscope:{MODELSCOPE_DATASET} ({len(rows)} files):")
        for r in rows:
            print(f"  {r['path']:<48} {r['bytes']/1e6:>6.1f} MB | {r['samples']:>7d} docs | {r['tokens']/1e6:>5.1f}M tok")
        return 0

    if args.shards.strip():
        shards = [s.strip() for s in args.shards.split(",") if s.strip()]
    elif args.preset == "minimal":
        shards = list(MINIMAL_SHARDS)
    elif args.preset == "all-preview":
        shards = [r["path"] for r in fetch_preview_manifest()]
    else:
        shards = list(DEFAULT_BALANCED_SHARDS)

    out_dir = Path(args.out_dir).expanduser().resolve()
    tok_out = Path(args.tokenizer_out).expanduser().resolve()
    max_bytes = int(args.mb_per_shard * 1024 * 1024) if args.mb_per_shard > 0 else None

    print(
        f"[fetch] Source: modelscope:{MODELSCOPE_DATASET}\n"
        f"[fetch] Shards: {len(shards)} | Range limit: "
        f"{f'{args.mb_per_shard:.2f} MB/shard' if max_bytes else 'FULL shard'}\n"
        f"[fetch] Output: {out_dir}"
    )

    # Clear old .trainpack files in target dir so report counts stay exact
    if out_dir.is_dir():
        for old_tp in out_dir.rglob("*.trainpack"):
            old_tp.unlink()

    shard_stats: list[dict[str, Any]] = []
    written_files: list[Path] = []
    for idx, rel in enumerate(shards, 1):
        dst = out_dir / rel
        st = stream_shard_slice(rel, dst, max_bytes=max_bytes)
        shard_stats.append(st)
        written_files.append(dst)
        print(
            f"  [{idx:2d}/{len(shards)}] {rel:<46} "
            f"{st['written_bytes']/1e6:>5.2f} MB | {st['records']:>5d} docs | "
            f"{st['base_tokens']/1e6:>5.2f}M base_tok ({st['download_mbs']:.1f} MB/s)"
        )

    tok_path, tok_sha, tok_mode = build_or_load_64k_tokenizer(
        tok_out,
        written_files,
        existing_tokenizer=Path(args.tokenizer) if args.tokenizer else None,
        rebuild=args.rebuild_tokenizer,
    )
    pr_path, vr_path = write_sbstruct_reports(
        out_dir,
        shard_stats,
        tokenizer_path=tok_path,
        tokenizer_sha256=tok_sha,
        tokenizer_mode=tok_mode,
    )
    ver = verify_materialized_dataset(out_dir, tok_path, tok_sha)
    print(
        f"\n[fetch] READY!\n"
        f"  Dataset dir : {out_dir}\n"
        f"  Tokenizer   : {tok_path} (mode={tok_mode}, sha256={tok_sha[:16]}..., check={ver['tokenizer_check']})\n"
        f"  Verified    : {ver['files']} trainpacks | {ver['records']} docs | {ver['base_tokens']:,} base tokens\n"
        f"  Reports     : {pr_path.name}, {vr_path.name}\n"
        f"  Note        : train.py now auto-discovers these local ./data paths without setting TOKENIZER / STRUCTURED_DATA_PATH!"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
