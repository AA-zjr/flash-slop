#!/usr/bin/env python3
"""Download and pack an independent 4-axis (5 sub-axis) EXTVAL1 validation suite.

All default sources are strictly external to ``zzzibbr/250b-clean-pretrain``:
  - ``nl``       : AllenAI Paloma (c4_en / wikitext_103 / dolma_100_subreddits)
                   [fallback: Salesforce/wikitext wikitext-103-raw-v1 test]
  - ``code_clm`` : AllenAI Paloma (dolma_100_programing_languages) and/or fresh local repos
                   [fallback: codeparrot/codeparrot-clean-valid]
  - ``code_fim`` : Deterministic online-FIM infilling over disjoint code documents using
                   exact tokenizer ``<|fim_prefix|> / <|fim_middle|> / <|fim_suffix|>``
                   (scores middle tokens by default for sharp FIM tracking)
  - ``math``     : EleutherAI/proof-pile-2 (open-web-math / algebraic-stack / arxiv) +
                   openai/gsm8k test (solution-only conditional NLL mask!)
                   [fallback: HuggingFaceH4/MATH-500 test + paloma arxiv]
  - ``longctx``  : emozilla/pg19 test (true >=64K-token books, 1 unbroken doc per 64K group
                   so chunk0 -> chunk3 PPL decay directly tests GDN-2 + MLA Landmark)

Usage examples:
  # 1) Stream minimal ~2-5 MB/axis from HuggingFace (or HF mirror in China):
  python3 scripts/data/build_external_val.py \\
    --out data/external_val_64k \\
    --hf-endpoint https://hf-mirror.com \\
    --groups 8

  # 2) Mix in your own fresh 2025-2026 MIT/Apache repos for guaranteed 0-contamination code:
  python3 scripts/data/build_external_val.py \\
    --out data/external_val_64k \\
    --hf-endpoint https://hf-mirror.com \\
    --extra-code-dir /path/to/fresh_repos

  # 3) Fully offline build from local folders (<dir>/{nl,code,math,longctx}/*.{txt,md,py,jsonl}):
  python3 scripts/data/build_external_val.py \\
    --out data/external_val_offline \\
    --local-dir /path/to/local_val_texts \\
    --groups 4

  # 4) Verify an existing pack (sha256, tokenizer match, shapes, UTF-8 byte counts):
  python3 scripts/data/build_external_val.py --verify data/external_val_64k
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path
from typing import Any, Iterator, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


# ---------------------------------------------------------------------------
# Lightweight document record: (text_or_prompt, answer_text_or_None, source_tag)
# When answer_text is not None, prompt tokens are masked (-1) and only answer
# tokens are scored (ideal for GSM8K / MATH solution-only conditional NLL!).
# ---------------------------------------------------------------------------
DocSample = tuple[str, str | None, str]


def _utf8_bytes_of_ids(tokenizer: Any, token_ids: Sequence[int]) -> int:
    if not token_ids:
        return 0
    text = tokenizer.decode(list(token_ids), skip_special_tokens=False)
    return len(text.encode("utf-8", errors="ignore"))


def _pack_stream_groups(
    docs: Iterator[DocSample],
    tokenizer: Any,
    *,
    num_groups: int,
    chunks_per_group: int,
    chunk_real_tokens: int,
    bos_id: int,
    eos_id: int,
    doc_start_id: int | None = None,
    doc_end_id: int | None = None,
) -> tuple[Any, Any, Any, list[str]]:
    """Pack streamed documents into [num_groups, chunks_per_group, chunk_real_tokens]."""
    import torch

    group_len = int(chunks_per_group) * int(chunk_real_tokens)
    need_tokens = int(num_groups) * group_len + int(num_groups)
    buf_x: list[int] = []
    buf_y: list[int] = []
    used_sources: set[str] = set()

    for prompt_or_doc, answer_opt, src in docs:
        if answer_opt is not None:
            p_ids = tokenizer.encode(prompt_or_doc, add_special_tokens=False)
            a_ids = tokenizer.encode(answer_opt, add_special_tokens=False)
            if not a_ids:
                continue
            seq_ids = [bos_id, *p_ids, *a_ids, eos_id]
            # Next-token targets: mask prompt tokens (-1), score answer + eos tokens!
            # For position i predicting seq_ids[i+1], answer starts at target index len(p_ids)
            # (seq_ids[1+len(p_ids)] is a_ids[0]).
            mask_prefix = len(p_ids)
            for i in range(len(seq_ids) - 1):
                buf_x.append(int(seq_ids[i]))
                buf_y.append(-1 if i < mask_prefix else int(seq_ids[i + 1]))
            used_sources.add(src)
        else:
            ids = tokenizer.encode(prompt_or_doc, add_special_tokens=False)
            if len(ids) < 32:
                continue
            prefix = [bos_id] if doc_start_id is None else [bos_id, doc_start_id]
            suffix = [eos_id] if doc_end_id is None else [doc_end_id, eos_id]
            seq_ids = [*prefix, *ids, *suffix]
            for i in range(len(seq_ids) - 1):
                buf_x.append(int(seq_ids[i]))
                buf_y.append(int(seq_ids[i + 1]))
            used_sources.add(src)
        if len(buf_x) >= need_tokens:
            break

    total_needed = int(num_groups) * group_len
    if len(buf_x) < total_needed:
        raise RuntimeError(
            f"Not enough external tokens collected: got {len(buf_x):,}, need {total_needed:,} "
            f"({num_groups} groups x {chunks_per_group} chunks x {chunk_real_tokens}). "
            "Reduce --groups or supply additional local/HF sources."
        )

    input_ids = torch.tensor(buf_x[:total_needed], dtype=torch.int32).view(
        num_groups, chunks_per_group, chunk_real_tokens
    )
    targets = torch.tensor(buf_y[:total_needed], dtype=torch.int32).view(
        num_groups, chunks_per_group, chunk_real_tokens
    )
    valid_bytes = torch.zeros((num_groups, chunks_per_group), dtype=torch.int64)
    for g in range(num_groups):
        for c in range(chunks_per_group):
            t_slice = targets[g, c]
            scored = t_slice[t_slice != -1].tolist()
            valid_bytes[g, c] = _utf8_bytes_of_ids(tokenizer, scored)
    return input_ids, targets, valid_bytes, sorted(used_sources)


def _pack_code_fim_groups(
    docs: Iterator[DocSample],
    tokenizer: Any,
    *,
    num_groups: int,
    chunks_per_group: int,
    chunk_real_tokens: int,
    bos_id: int,
    eos_id: int,
    fim_prefix_id: int,
    fim_middle_id: int,
    fim_suffix_id: int,
    fim_loss_mode: str = "middle_only",
    seed: int = 20260401,
) -> tuple[Any, Any, Any, list[str]]:
    """Construct deterministic PSM FIM samples (<prefix> P <suffix> S <middle> M <eos>)."""
    import torch

    rng = random.Random(seed)
    group_len = int(chunks_per_group) * int(chunk_real_tokens)
    total_needed = int(num_groups) * group_len
    buf_x: list[int] = []
    buf_y: list[int] = []
    used_sources: set[str] = set()

    max_doc_tokens = min(4096, max(48, int(chunk_real_tokens) // 2))
    min_doc_tokens = min(256, max(24, max_doc_tokens // 2))
    for text, _, src in docs:
        ids = tokenizer.encode(text, add_special_tokens=False)
        if len(ids) < min_doc_tokens:
            continue
        # Cap individual FIM doc <= chunk_real_tokens // 2 (and <= 4096) so every chunk
        # contains multiple complete PSM samples and always has scored <middle> tokens.
        if len(ids) > max_doc_tokens:
            ids = ids[:max_doc_tokens]
        n = len(ids)
        mid_len = max(8, int(n * rng.uniform(0.15, 0.35)))
        margin = max(4, int(n * 0.10))
        lo = margin
        hi = n - mid_len - margin
        if hi <= lo:
            continue
        start = rng.randint(lo, hi)
        end = start + mid_len
        p_ids = ids[:start]
        m_ids = ids[start:end]
        s_ids = ids[end:]
        # PSM layout: <|bos|> <|fim_prefix|> P <|fim_suffix|> S <|fim_middle|> M <|eos|>
        seq = [bos_id, fim_prefix_id, *p_ids, fim_suffix_id, *s_ids, fim_middle_id, *m_ids, eos_id]
        # Target index where middle prediction starts: position of <|fim_middle|> predicting m_ids[0]
        middle_tok_pos = 1 + 1 + len(p_ids) + 1 + len(s_ids)
        for i in range(len(seq) - 1):
            buf_x.append(int(seq[i]))
            if fim_loss_mode == "middle_only" and i < middle_tok_pos:
                buf_y.append(-1)
            else:
                buf_y.append(int(seq[i + 1]))
        used_sources.add(src)
        if len(buf_x) >= total_needed:
            break

    if len(buf_x) < total_needed:
        raise RuntimeError(
            f"Not enough code_fim tokens: got {len(buf_x):,}, need {total_needed:,}."
        )
    input_ids = torch.tensor(buf_x[:total_needed], dtype=torch.int32).view(
        num_groups, chunks_per_group, chunk_real_tokens
    )
    targets = torch.tensor(buf_y[:total_needed], dtype=torch.int32).view(
        num_groups, chunks_per_group, chunk_real_tokens
    )
    valid_bytes = torch.zeros((num_groups, chunks_per_group), dtype=torch.int64)
    for g in range(num_groups):
        for c in range(chunks_per_group):
            scored = targets[g, c][targets[g, c] != -1].tolist()
            valid_bytes[g, c] = _utf8_bytes_of_ids(tokenizer, scored)
    return input_ids, targets, valid_bytes, sorted(used_sources)


def _pack_longctx_groups(
    docs: Iterator[DocSample],
    tokenizer: Any,
    *,
    num_groups: int,
    chunks_per_group: int,
    chunk_real_tokens: int,
    bos_id: int,
    eos_id: int,
) -> tuple[Any, Any, Any, list[str]]:
    """Pack 1 UNBROKEN >=group_len document per logical group to test true 64K context gain."""
    import torch

    group_len = int(chunks_per_group) * int(chunk_real_tokens)
    min_doc_tokens = group_len + 1
    groups_x: list[list[int]] = []
    groups_y: list[list[int]] = []
    used_sources: set[str] = set()
    # Fallback concatenation buffer only if source lacks single >=64K docs
    fallback_docs: list[tuple[list[int], str]] = []

    for text, _, src in docs:
        ids = tokenizer.encode(text, add_special_tokens=False)
        if len(ids) >= min_doc_tokens - 1:
            seq = [bos_id, *ids[: group_len]]
            groups_x.append([int(v) for v in seq[:group_len]])
            groups_y.append([int(v) for v in seq[1 : group_len + 1]])
            used_sources.add(src)
            if len(groups_x) >= num_groups:
                break
        elif len(ids) >= chunk_real_tokens:
            fallback_docs.append((ids, src))

    if len(groups_x) < num_groups and fallback_docs:
        print(
            f"[extval:longctx] Only {len(groups_x)}/{num_groups} single docs >= {group_len} tokens; "
            "stitching remaining long documents (>1 chunk each)."
        )
        cur_x: list[int] = []
        cur_y: list[int] = []
        for ids, src in fallback_docs:
            seq = [bos_id, *ids, eos_id]
            for i in range(len(seq) - 1):
                cur_x.append(int(seq[i]))
                cur_y.append(int(seq[i + 1]))
            used_sources.add(src)
            while len(cur_x) >= group_len and len(groups_x) < num_groups:
                groups_x.append(cur_x[:group_len])
                groups_y.append(cur_y[:group_len])
                cur_x = cur_x[group_len:]
                cur_y = cur_y[group_len:]
            if len(groups_x) >= num_groups:
                break

    if len(groups_x) < num_groups:
        raise RuntimeError(
            f"Not enough longctx groups: got {len(groups_x)}, need {num_groups} "
            f"(group_len={group_len:,} tokens)."
        )

    input_ids = torch.tensor(groups_x[:num_groups], dtype=torch.int32).view(
        num_groups, chunks_per_group, chunk_real_tokens
    )
    targets = torch.tensor(groups_y[:num_groups], dtype=torch.int32).view(
        num_groups, chunks_per_group, chunk_real_tokens
    )
    valid_bytes = torch.zeros((num_groups, chunks_per_group), dtype=torch.int64)
    for g in range(num_groups):
        for c in range(chunks_per_group):
            scored = targets[g, c][targets[g, c] != -1].tolist()
            valid_bytes[g, c] = _utf8_bytes_of_ids(tokenizer, scored)
    return input_ids, targets, valid_bytes, sorted(used_sources)


# ---------------------------------------------------------------------------
# Local & HuggingFace streaming source readers
# ---------------------------------------------------------------------------
def _iter_local_dir(dir_path: Path, *, source_tag: str, repo_format: bool = False) -> Iterator[DocSample]:
    """Read local .txt/.md/.py/.c/.cu/.rs/.ts/.js/.jsonl files deterministically."""
    if not dir_path.exists():
        return
    files = sorted(p for p in dir_path.rglob("*") if p.is_file() and not p.name.startswith("."))
    if repo_format:
        # Group non-JSONL files by top-level directory into repo-formatted documents,
        # and parse .jsonl records cleanly into synthetic repo chunks (never raw JSON text).
        repos: dict[str, list[Path]] = {}
        jsonl_files: list[Path] = []
        for p in files:
            if p.suffix == ".jsonl":
                jsonl_files.append(p)
                continue
            rel = p.relative_to(dir_path)
            repo_name = rel.parts[0] if len(rel.parts) > 1 else dir_path.name
            repos.setdefault(repo_name, []).append(p)
        for repo_name, repo_files in sorted(repos.items()):
            chunks: list[str] = [f"<|repo_start|>{repo_name}\n"]
            for f in repo_files:
                try:
                    content = f.read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    continue
                if len(content.strip()) < 40:
                    continue
                rel_f = f.relative_to(dir_path)
                chunks.append(f"<|file_start|>{rel_f}\n{content}\n<|file_end|>\n")
            chunks.append("<|repo_end|>\n")
            text = "".join(chunks)
            if len(text) >= 200:
                yield (text, None, f"{source_tag}:{repo_name}")
        for jf in jsonl_files:
            group_idx = 0
            rec_chunks: list[str] = []
            with jf.open("r", encoding="utf-8", errors="ignore") as handle:
                for line_idx, line in enumerate(handle):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(obj, dict):
                        continue
                    txt = obj.get("text") or obj.get("content") or ""
                    if not isinstance(txt, str) or len(txt.strip()) < 40:
                        continue
                    rec_chunks.append(f"<|file_start|>doc_{line_idx:05d}\n{txt}\n<|file_end|>\n")
                    if len(rec_chunks) >= 20:
                        repo_name = f"{jf.stem}_{group_idx:03d}"
                        yield (
                            f"<|repo_start|>{repo_name}\n" + "".join(rec_chunks) + "<|repo_end|>\n",
                            None,
                            f"{source_tag}:{jf.name}",
                        )
                        rec_chunks = []
                        group_idx += 1
            if rec_chunks:
                repo_name = f"{jf.stem}_{group_idx:03d}"
                text = f"<|repo_start|>{repo_name}\n" + "".join(rec_chunks) + "<|repo_end|>\n"
                if len(text) >= 200:
                    yield (text, None, f"{source_tag}:{jf.name}")
        return

    for f in files:
        if f.suffix == ".jsonl":
            with f.open("r", encoding="utf-8", errors="ignore") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(obj, dict):
                        if "question" in obj and "answer" in obj:
                            yield (
                                f"Question:\n{obj['question']}\n\nSolution:\n",
                                str(obj["answer"]),
                                f"{source_tag}:{f.name}",
                            )
                        else:
                            txt = obj.get("text") or obj.get("content") or ""
                            if isinstance(txt, str) and len(txt.strip()) >= 80:
                                yield (txt, None, f"{source_tag}:{f.name}")
        else:
            try:
                txt = f.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            if len(txt.strip()) >= 80:
                yield (txt, None, f"{source_tag}:{f.name}")


def _iter_hf_stream(
    dataset_name: str,
    config_name: str | None,
    split: str,
    *,
    text_fields: Sequence[str] = ("text", "content"),
    qa_fields: tuple[str, str] | None = None,
    max_docs: int = 5000,
    min_chars: int = 120,
    skip_docs: int = 0,
) -> Iterator[DocSample]:
    """Stream ONLY the required prefix of a HuggingFace dataset without downloading full shards."""
    from datasets import load_dataset  # type: ignore[import-not-found]

    tag = f"hf:{dataset_name}/{config_name or 'default'}:{split}"
    kwargs: dict[str, Any] = {"split": split, "streaming": True}
    if config_name:
        ds = load_dataset(dataset_name, config_name, **kwargs)
    else:
        ds = load_dataset(dataset_name, **kwargs)
    yielded = 0
    for idx, row in enumerate(ds):
        if idx < skip_docs:
            continue
        if qa_fields is not None:
            q = str(row.get(qa_fields[0], "")).strip()
            a = str(row.get(qa_fields[1], "")).strip()
            if q and a:
                yield (f"Problem:\n{q}\n\nSolution:\n", a, tag)
                yielded += 1
        else:
            txt = ""
            for field in text_fields:
                v = row.get(field)
                if isinstance(v, str) and v.strip():
                    txt = v
                    break
            if len(txt) >= min_chars:
                yield (txt, None, tag)
                yielded += 1
        if yielded >= max_docs:
            break


def _iter_with_fallbacks(specs: Sequence[tuple[str, Any]]) -> Iterator[DocSample]:
    """Yield samples from ordered (label, factory_fn) sources, logging clean fallback transitions."""
    for label, fn in specs:
        try:
            count = 0
            for sample in fn():
                count += 1
                yield sample
            if count > 0:
                print(f"  [source ok] {label}: yielded {count} docs")
        except Exception as exc:
            print(f"  [source skip] {label}: {type(exc).__name__}: {exc}")


def _build_axis_sources(
    axis: str,
    *,
    local_dir: Path | None,
    extra_code_dir: Path | None,
) -> Sequence[tuple[str, Any]]:
    """Return ordered external source factories for a given validation axis."""
    if local_dir is not None:
        sub_map = {
            "nl": "nl",
            "code_clm": "code",
            "code_fim": "code",
            "math": "math",
            "longctx": "longctx",
        }
        sub = local_dir / sub_map[axis]
        specs: list[tuple[str, Any]] = [
            (
                f"local:{sub}",
                lambda p=sub, rf=(axis == "code_clm"): _iter_local_dir(
                    p, source_tag=f"local:{p.name}", repo_format=rf
                ),
            )
        ]
        if extra_code_dir is not None and axis in ("code_clm", "code_fim"):
            specs.insert(
                0,
                (
                    f"extra_code:{extra_code_dir}",
                    lambda p=extra_code_dir, rf=(axis == "code_clm"): _iter_local_dir(
                        p, source_tag="extra_code", repo_format=rf
                    ),
                ),
            )
        return specs

    if axis == "nl":
        return (
            ("paloma/c4_en", lambda: _iter_hf_stream("allenai/paloma", "c4_en", "val", max_docs=800)),
            ("paloma/wikitext_103", lambda: _iter_hf_stream("allenai/paloma", "wikitext_103", "val", max_docs=800)),
            ("paloma/dolma_100_subreddits", lambda: _iter_hf_stream("allenai/paloma", "dolma_100_subreddits", "val", max_docs=800)),
            ("wikitext-103-raw-v1:test", lambda: _iter_hf_stream("Salesforce/wikitext", "wikitext-103-raw-v1", "test", min_chars=60, max_docs=4000)),
            ("lambada_openai:test", lambda: _iter_hf_stream("EleutherAI/lambada_openai", "en", "test", min_chars=40, max_docs=2000)),
        )
    if axis == "code_clm":
        specs_clm: list[tuple[str, Any]] = []
        if extra_code_dir is not None:
            specs_clm.append((
                f"extra_code:{extra_code_dir}",
                lambda p=extra_code_dir: _iter_local_dir(p, source_tag="extra_code", repo_format=True),
            ))
        specs_clm.extend([
            ("paloma/dolma_100_programing_languages", lambda: _iter_hf_stream("allenai/paloma", "dolma_100_programing_languages", "val", max_docs=1200)),
            ("codeparrot-clean-valid", lambda: _iter_hf_stream("codeparrot/codeparrot-clean-valid", None, "train", text_fields=("content", "text"), max_docs=1200)),
        ])
        return specs_clm
    if axis == "code_fim":
        specs_fim: list[tuple[str, Any]] = []
        if extra_code_dir is not None:
            specs_fim.append((
                f"extra_code:{extra_code_dir}",
                lambda p=extra_code_dir: _iter_local_dir(p, source_tag="extra_code", repo_format=False),
            ))
        # Use disjoint skip_docs offset from code_clm so CLM and FIM evaluate disjoint files
        specs_fim.extend([
            ("paloma/dolma_100_programing_languages[offset]", lambda: _iter_hf_stream("allenai/paloma", "dolma_100_programing_languages", "val", skip_docs=1500, max_docs=1500)),
            ("codeparrot-clean-valid[offset]", lambda: _iter_hf_stream("codeparrot/codeparrot-clean-valid", None, "train", text_fields=("content", "text"), skip_docs=1500, max_docs=1500)),
        ])
        return specs_fim
    if axis == "math":
        return (
            ("gsm8k:test(solution-only)", lambda: _iter_hf_stream("openai/gsm8k", "main", "test", qa_fields=("question", "answer"), max_docs=1319)),
            ("MATH-500:test(solution-only)", lambda: _iter_hf_stream("HuggingFaceH4/MATH-500", None, "test", qa_fields=("problem", "solution"), max_docs=500)),
            ("proof-pile-2/open-web-math", lambda: _iter_hf_stream("EleutherAI/proof-pile-2", "open-web-math", "test", max_docs=1200)),
            ("proof-pile-2/algebraic-stack", lambda: _iter_hf_stream("EleutherAI/proof-pile-2", "algebraic-stack", "test", max_docs=1200)),
            ("paloma/arxiv", lambda: _iter_hf_stream("allenai/paloma", "arxiv", "val", max_docs=800)),
        )
    if axis == "longctx":
        return (
            ("pg19:test", lambda: _iter_hf_stream("emozilla/pg19", None, "test", min_chars=80000, max_docs=100)),
            ("paloma/arxiv[long]", lambda: _iter_hf_stream("allenai/paloma", "arxiv", "val", min_chars=40000, max_docs=400)),
            ("paloma/c4_en[long]", lambda: _iter_hf_stream("allenai/paloma", "c4_en", "val", min_chars=20000, max_docs=400)),
        )
    raise ValueError(f"Unknown axis: {axis!r}")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Download/pack an independent multi-axis EXTVAL1 validation suite."
    )
    parser.add_argument("--out", type=str, default="", help="Output directory for EXTVAL1 pack")
    parser.add_argument("--verify", type=str, default="", help="Verify an existing EXTVAL1 pack dir")
    parser.add_argument(
        "--axes",
        type=str,
        default="nl,code_clm,code_fim,math,longctx",
        help="Comma-separated axes to pack (default: nl,code_clm,code_fim,math,longctx)",
    )
    parser.add_argument(
        "--groups",
        type=int,
        default=8,
        help="Logical groups per axis (default: 8 -> 8 x 64K = ~512K tokens/axis)",
    )
    parser.add_argument(
        "--chunks-per-group",
        type=int,
        default=4,
        help="Chunks per logical group (default: 4 for 64K logical context)",
    )
    parser.add_argument(
        "--chunk-real-tokens",
        type=int,
        default=16128,
        help="Real tokens per chunk (default: 16128 matching Landmark 16K physical chunk)",
    )
    parser.add_argument(
        "--fim-loss-mode",
        type=str,
        default="middle_only",
        choices=("middle_only", "full"),
        help="Target scoring mode for code_fim axis (default: middle_only)",
    )
    parser.add_argument(
        "--tokenizer",
        type=str,
        default="",
        help="Path to tokenizer.json (default: auto-resolved via speed.runtime.bootstrap)",
    )
    parser.add_argument(
        "--hf-endpoint",
        type=str,
        default="",
        help="Optional HuggingFace mirror endpoint (e.g. https://hf-mirror.com)",
    )
    parser.add_argument(
        "--local-dir",
        type=str,
        default="",
        help="Build offline from local folder containing nl/, code/, math/, longctx/ subdirs",
    )
    parser.add_argument(
        "--extra-code-dir",
        type=str,
        default="",
        help="Optional directory of fresh MIT/Apache repos prepended to code_clm & code_fim",
    )
    parser.add_argument("--seed", type=int, default=20260401, help="Deterministic packing seed")
    args = parser.parse_args(argv)

    if args.hf_endpoint:
        os.environ["HF_ENDPOINT"] = args.hf_endpoint.strip()
        print(f"🌐 Using HF_ENDPOINT={os.environ['HF_ENDPOINT']}")

    from speed.data.external_val import (
        DEFAULT_EXTERNAL_VAL_AXES,
        load_external_val_pack,
        save_external_val_axis,
        write_external_val_manifest,
    )
    from speed.data.tokenizer import load_tokenizer
    from speed.runtime.bootstrap import resolve_default_tokenizer_path

    tok_path = args.tokenizer.strip() or resolve_default_tokenizer_path(REPO_ROOT)
    tok_info = load_tokenizer(tok_path, vocab_size=65536, require_fast=True)

    if args.verify:
        suite = load_external_val_pack(
            args.verify,
            expected_tokenizer_sha256=tok_info.sha256,
            verify_sha256=True,
        )
        print(
            f"✅ Verified EXTVAL1 pack at {suite.root} | "
            f"tokenizer={tok_info.sha256[:12]}... | "
            f"geom={suite.manifest['chunks_per_group']}x{suite.manifest['chunk_real_tokens']}"
        )
        for name, pack in suite.axes.items():
            vt = int((pack.targets != -1).sum().item())
            vb = int(pack.valid_utf8_bytes.sum().item())
            print(
                f"  - {name:10s}: groups={pack.num_groups} valid_toks={vt:,} "
                f"utf8_bytes={vb:,} sources={list(pack.sources)}"
            )
        return

    if not args.out:
        raise SystemExit("--out is required unless --verify is specified")

    axes = [a.strip() for a in args.axes.split(",") if a.strip()]
    bad = [a for a in axes if a not in DEFAULT_EXTERNAL_VAL_AXES]
    if bad:
        raise SystemExit(f"Unsupported axes {bad}; allowed={DEFAULT_EXTERNAL_VAL_AXES}")

    local_dir = Path(args.local_dir).expanduser().resolve() if args.local_dir else None
    extra_code_dir = Path(args.extra_code_dir).expanduser().resolve() if args.extra_code_dir else None
    out_dir = Path(args.out).expanduser().resolve()

    tok = tok_info.tokenizer
    bos_id = int(tok.bos_token_id)
    eos_id = int(tok.eos_token_id)
    doc_start_id = tok_info.special_ids.get("<|document_start|>")
    doc_end_id = tok_info.special_ids.get("<|document_end|>")
    fim_ids = tok_info.fim_token_ids

    axes_meta: dict[str, dict[str, Any]] = {}
    print(
        f"📦 Building EXTVAL1 pack -> {out_dir} | axes={axes} | "
        f"groups={args.groups} x {args.chunks_per_group} chunks x {args.chunk_real_tokens} tok"
    )
    for axis in axes:
        print(f"\n--- Axis: {axis} ---")
        source_specs = _build_axis_sources(
            axis, local_dir=local_dir, extra_code_dir=extra_code_dir
        )
        doc_iter = _iter_with_fallbacks(source_specs)
        if axis == "code_fim":
            in_ids, tgts, b_cnt, srcs = _pack_code_fim_groups(
                doc_iter,
                tok,
                num_groups=args.groups,
                chunks_per_group=args.chunks_per_group,
                chunk_real_tokens=args.chunk_real_tokens,
                bos_id=bos_id,
                eos_id=eos_id,
                fim_prefix_id=int(fim_ids["prefix"]),
                fim_middle_id=int(fim_ids["middle"]),
                fim_suffix_id=int(fim_ids["suffix"]),
                fim_loss_mode=args.fim_loss_mode,
                seed=args.seed,
            )
            desc = f"Deterministic PSM code FIM ({args.fim_loss_mode})"
        elif axis == "longctx":
            in_ids, tgts, b_cnt, srcs = _pack_longctx_groups(
                doc_iter,
                tok,
                num_groups=args.groups,
                chunks_per_group=args.chunks_per_group,
                chunk_real_tokens=args.chunk_real_tokens,
                bos_id=bos_id,
                eos_id=eos_id,
            )
            desc = "Unbroken long-document 64K context evaluation (chunk0 -> chunkN)"
        else:
            in_ids, tgts, b_cnt, srcs = _pack_stream_groups(
                doc_iter,
                tok,
                num_groups=args.groups,
                chunks_per_group=args.chunks_per_group,
                chunk_real_tokens=args.chunk_real_tokens,
                bos_id=bos_id,
                eos_id=eos_id,
                doc_start_id=doc_start_id if axis == "nl" else None,
                doc_end_id=doc_end_id if axis == "nl" else None,
            )
            desc = {
                "nl": "External natural language validation (disjoint from training crawl)",
                "code_clm": "External code causal LM validation",
                "math": "External math/STEM + solution-only conditional NLL validation",
            }[axis]

        meta = save_external_val_axis(
            out_dir,
            axis=axis,
            input_ids=in_ids,
            targets=tgts,
            valid_utf8_bytes=b_cnt,
            sources=srcs,
            description=desc,
        )
        axes_meta[axis] = meta
        print(
            f"  ✅ Saved {meta['file']} | valid_toks={meta['total_valid_tokens']:,} | "
            f"utf8_bytes={meta['total_utf8_bytes']:,} | sources={meta['sources']}"
        )

    manifest_path = write_external_val_manifest(
        out_dir,
        tokenizer_sha256=tok_info.sha256,
        vocab_size=int(len(tok)),
        chunk_real_tokens=int(args.chunk_real_tokens),
        chunks_per_group=int(args.chunks_per_group),
        axes_meta=axes_meta,
        seed=int(args.seed),
        extra={"fim_loss_mode": args.fim_loss_mode},
    )
    total_mb = sum(p.stat().st_size for p in out_dir.glob("*.pt")) / (1024.0 ** 2)
    print(f"\n🎉 Done! Manifest written -> {manifest_path} (total tensor size = {total_mb:.2f} MiB)")


if __name__ == "__main__":
    main()
