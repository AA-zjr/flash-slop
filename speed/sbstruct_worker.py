"""CUDA-free SBSTRUCT1 online-FIM transformer and isolated subprocess worker pool.

Kept strictly free of ``torch``, ``triton``, ``transformers``, and CUDA imports.
Worker processes are launched via ``python -m speed.sbstruct_worker`` with
``close_fds=True`` so they never re-execute ``train.py`` (avoiding ``__mp_main__``
GPU-lock collisions and heavy CUDA/torch imports), eliminating Python GIL
contention with the main GPU kernel-launching thread.
"""

from __future__ import annotations

import atexit
from concurrent.futures import Future
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import queue
import struct
import subprocess
import sys
import threading
import traceback
from typing import Any, Mapping, Sequence
import weakref

import msgpack

SBSTRUCT_MAGIC = b"SBSTRUCT1\n"
SBSTRUCT_SCHEMA = "SBSTRUCT1"
_SBSTRUCT_FRAME = struct.Struct("<I")
_IPC_FRAME = struct.Struct("<I")
SBSTRUCT_SPECIAL_IDS = {
    "<|pad|>": 0, "<|bos|>": 1, "<|eos|>": 2, "<|unk|>": 3,
    "<|fim_prefix|>": 4, "<|fim_middle|>": 5, "<|fim_suffix|>": 6,
    "<|repo_start|>": 7, "<|repo_end|>": 8, "<|file_start|>": 9, "<|file_end|>": 10,
    "<|document_start|>": 11, "<|document_end|>": 12,
}


def _stable_u64(*parts: Any) -> int:
    h = hashlib.blake2b(digest_size=8)
    for p in parts:
        h.update(str(p).encode("utf-8", "surrogatepass"))
        h.update(b"\0")
    return int.from_bytes(h.digest(), "little")


def _enc(tokenizer, text: str) -> list[int]:
    backend = getattr(tokenizer, "_tokenizer", None)
    if backend is not None and hasattr(backend, "encode"):
        return backend.encode(text, add_special_tokens=False).ids
    out = tokenizer.encode(text, add_special_tokens=False)
    ids = getattr(out, "ids", out)
    if isinstance(ids, list) and (not ids or type(ids[0]) is int):
        return ids
    return [int(x) for x in ids]


def _enc_batch(tokenizer, texts: Sequence[str]) -> list[list[int]]:
    if not texts:
        return []
    backend = getattr(tokenizer, "_tokenizer", None)
    if backend is not None and hasattr(backend, "encode_batch"):
        return [enc.ids for enc in backend.encode_batch(list(texts), add_special_tokens=False)]
    return [_enc(tokenizer, t) for t in texts]


def _token_id(tokenizer, token: str) -> int:
    if hasattr(tokenizer, "token_to_id"):
        v = tokenizer.token_to_id(token)
    else:
        v = tokenizer.convert_tokens_to_ids(token)
    if v is None or int(v) < 0:
        raise RuntimeError(f"missing special token {token!r}")
    return int(v)


def validate_tokenizer_contract(tokenizer) -> dict[str, int]:
    got = {}
    for token, expected in SBSTRUCT_SPECIAL_IDS.items():
        tid = _token_id(tokenizer, token)
        if tid != expected:
            raise RuntimeError(f"structured tokenizer mismatch {token}: expected {expected}, got {tid}")
        if _enc(tokenizer, token) != [tid]:
            raise RuntimeError(f"structured special token is not atomic: {token}")
        if _enc(tokenizer, "A" + token + "B") != _enc(tokenizer, "A") + [tid] + _enc(tokenizer, "B"):
            raise RuntimeError(f"structured special token is not boundary stable: {token}")
        got[token] = tid
    if int(getattr(tokenizer, "bos_token_id", got["<|bos|>"])) != got["<|bos|>"]:
        raise RuntimeError("bos_token_id does not match <|bos|>")
    if int(getattr(tokenizer, "eos_token_id", got["<|eos|>"])) != got["<|eos|>"]:
        raise RuntimeError("eos_token_id does not match <|eos|>")
    if int(getattr(tokenizer, "pad_token_id", got["<|pad|>"])) != got["<|pad|>"]:
        raise RuntimeError("pad_token_id does not match <|pad|>")
    return got


@dataclass
class TransformOutput:
    ids: list[int]
    labels: list[int]
    mode: str
    source_group: int
    context_roles: list[str]


class StructuredOnlineTransformer:
    """SBSTRUCT1 -> r24 token/label sequence.

    Source groups: 0=code, 1=web/academic/wiki/general, 2=math.
    FIM gating follows r24 phase ratios; within code FIM the semantic modes are
    capability-aware. FIM labels preserve the existing r24 full|middle_only objective.
    """

    def __init__(
        self,
        tokenizer,
        *,
        block_size: int,
        seed: int,
        fim_loss_mode: str,
        fim_score_eos: bool,
        phase_fim_ratios: Sequence[Sequence[float]],
        max_tree_paths: int = 200,
        max_contexts: int = 8,
    ):
        self.tokenizer = tokenizer
        self.block_size = int(block_size)
        self.seed = int(seed)
        self.fim_loss_mode = str(fim_loss_mode).lower()
        self.fim_score_eos = bool(fim_score_eos)
        if self.fim_loss_mode not in ("full", "middle_only"):
            raise RuntimeError("FIM_LOSS_MODE must be full|middle_only")
        self.phase_fim_ratios = [tuple(float(x) for x in row) for row in phase_fim_ratios]
        if len(self.phase_fim_ratios) < 1 or any(len(x) != 3 for x in self.phase_fim_ratios):
            raise RuntimeError("structured FIM curriculum requires >=1 phases x 3 source groups")
        self.max_tree_paths = int(max_tree_paths)
        self.max_contexts = int(max_contexts)
        self.sid = validate_tokenizer_contract(tokenizer)
        self.bos = int(getattr(tokenizer, "bos_token_id", self.sid["<|bos|>"]))
        self.eos = int(getattr(tokenizer, "eos_token_id", self.sid["<|eos|>"]))

    @staticmethod
    def source_group(record: Mapping[str, Any]) -> int:
        source = str(record.get("source") or "")
        if source == "code":
            return 0
        if source.startswith("math_"):
            return 2
        return 1

    def _gate(
        self,
        record,
        data_epoch: int,
        phase: int,
        fim_ratios: Sequence[float] | None = None,
    ) -> bool:
        group = self.source_group(record)
        if fim_ratios is not None:
            p = float(fim_ratios[group])
            if p <= 0.0:
                return False
            x = _stable_u64(self.seed, data_epoch, int(record["sample_id"]), "fim-gate") / 2**64
            return x < p
        if not (0 <= int(phase) < len(self.phase_fim_ratios)):
            raise RuntimeError(f"curriculum phase {phase} out of range [0, {len(self.phase_fim_ratios)})")
        p = self.phase_fim_ratios[phase][group]
        if p <= 0:
            return False
        x = _stable_u64(self.seed, data_epoch, int(record["sample_id"]), phase, "fim-gate") / 2**64
        return x < p

    def _choose_code_mode(
        self,
        record,
        data_epoch: int,
        phase: int,
        fim_ratios: Sequence[float] | None = None,
    ) -> str:
        if not self._gate(record, data_epoch, phase, fim_ratios=fim_ratios):
            return "causal"
        caps = set(record.get("capabilities") or [])
        weights = []
        for name, w in [("ast_fim", 0.20), ("semantic_fim", 0.64), ("test_aware_fim", 0.16)]:
            if name in caps:
                weights.append((name, w))
        if not weights:
            return "ordinary_fim" if "ordinary_fim" in caps else "causal"
        total = sum(w for _, w in weights)
        mode_seed_parts = (
            (self.seed, data_epoch, int(record["sample_id"]), "code-mode")
            if fim_ratios is not None
            else (self.seed, data_epoch, int(record["sample_id"]), phase, "code-mode")
        )
        r = (_stable_u64(*mode_seed_parts) / 2**64) * total
        acc = 0.0
        for name, w in weights:
            acc += w
            if r < acc:
                return name
        return weights[-1][0]

    def _finish_labels(self, prompt: list[int], target: list[int], *, fim: bool) -> tuple[list[int], list[int]]:
        if fim:
            seq = [self.bos] + prompt + target + [self.eos]
            if self.fim_loss_mode == "middle_only":
                labels = [-1] * (1 + len(prompt)) + list(target) + [self.eos if self.fim_score_eos else -1]
            else:
                labels = list(seq)
                labels[0] = -1
                if not self.fim_score_eos:
                    labels[-1] = -1
        else:
            seq = [self.bos] + prompt + [self.eos]
            labels = [-1] + list(prompt) + [self.eos]
        if len(seq) != len(labels):
            raise RuntimeError("structured seq/label alignment drift")
        return seq, labels

    def _ctx_priority(self, ctx: Mapping[str, Any], mode: str) -> tuple:
        role = str(ctx.get("role") or "related")
        if mode == "test_aware_fim":
            role_rank = 0 if role in ("test", "tested_by") else 1
        else:
            role_rank = {"tested_by": 0, "test": 0, "called_by": 1, "calls": 2, "imports": 3, "imported_by": 3, "companion": 4}.get(role, 5)
        return (role_rank, -float(ctx.get("score", 0.0)), str(ctx.get("path", "")), str(ctx.get("symbol", "")))

    def _contexts(self, record, mode: str) -> list[Mapping[str, Any]]:
        ctx = list(record["structured"].get("context") or [])
        ctx.sort(key=lambda x: self._ctx_priority(x, mode))
        return ctx[: self.max_contexts]

    def _code_prefix_ids(self, record, contexts: Sequence[Mapping[str, Any]]) -> tuple[list[int], list[str]]:
        s = record["structured"]
        repo = s.get("repo") or {}
        out = []
        roles = []
        if contexts:
            out.append(self.sid["<|repo_start|>"])
            out += _enc(self.tokenizer, f"\nrepo={repo.get('repo_path', '')}\n")
            tree = list(repo.get("tree") or [])[: self.max_tree_paths]
            if tree:
                out += _enc(self.tokenizer, "tree:\n" + "\n".join(str(x) for x in tree) + "\n")
            for ctx in contexts:
                role = str(ctx.get("role") or "related")
                roles.append(role)
                out.append(self.sid["<|file_start|>"])
                out += _enc(self.tokenizer, f"\nrole={role}\npath={ctx.get('path', '')}\nsymbol={ctx.get('symbol', '')}\n")
                out += _enc(self.tokenizer, str(ctx.get("text") or ""))
                out.append(self.sid["<|file_end|>"])
        return out, roles

    def _target_header(self, target):
        return [self.sid["<|file_start|>"]] + _enc(
            self.tokenizer, f"\npath={target.get('path', '')}\nsymbol={target.get('symbol', '')}\n"
        )

    def _code_causal(self, record, contexts):
        target = record["structured"]["target"]
        prefix, roles = self._code_prefix_ids(record, contexts)
        header = self._target_header(target)
        target_ids = _enc(self.tokenizer, str(target["text"]))
        tail = [self.sid["<|file_end|>"]] + ([self.sid["<|repo_end|>"]] if contexts else [])
        payload_budget = (self.block_size + 1) - 2 - len(prefix) - len(header) - len(tail)
        if payload_budget < 0:
            payload_budget = 0
        if len(target_ids) > payload_budget:
            target_ids = target_ids[:payload_budget]
        body = prefix + header + target_ids + tail
        seq, lab = self._finish_labels(body, [], fim=False)
        return TransformOutput(seq, lab, "causal", 0, roles)

    def _choose_span(self, record, data_epoch):
        spans = list(record["structured"]["target"].get("fim_candidates") or [])
        if not spans:
            raise ValueError("structured FIM requested without span")
        preferred = {"body", "statement", "return_statement", "assignment", "expression_statement", "block", "compound_statement"}
        spans.sort(
            key=lambda x: (
                0 if str(x.get("kind")) in preferred else 1,
                abs((int(x["end"]) - int(x["start"])) - 512),
                int(x["start"]),
                int(x["end"]),
            )
        )
        top = spans[: min(8, len(spans))]
        return top[_stable_u64(self.seed, data_epoch, int(record["sample_id"]), "span") % len(top)]

    def _code_span_fim(self, record, mode, contexts, span):
        target = record["structured"]["target"]
        text = str(target["text"])
        a = int(span["start"])
        b = int(span["end"])
        prefix_text = text[:a]
        middle_text = text[a:b]
        suffix_text = text[b:]
        ctx, roles = self._code_prefix_ids(record, contexts)
        header = self._target_header(target)
        p = [self.sid["<|fim_prefix|>"]] + ctx + header + _enc(self.tokenizer, prefix_text)
        s = [self.sid["<|fim_suffix|>"]] + _enc(self.tokenizer, suffix_text) + [self.sid["<|file_end|>"]]
        if contexts:
            s.append(self.sid["<|repo_end|>"])
        prompt = p + s + [self.sid["<|fim_middle|>"]]
        target_ids = _enc(self.tokenizer, middle_text)
        seq, lab = self._finish_labels(prompt, target_ids, fim=True)
        return TransformOutput(seq, lab, mode, 0, roles)

    def _ordinary_fim(self, record, data_epoch):
        target = record["structured"]["target"]
        ids = _enc(self.tokenizer, str(target["text"]))
        n = len(ids)
        if n < 16:
            return self._code_causal(record, [])
        min_mid = 4
        max_mid = max(min_mid, min(n - 2, int(n * 0.5)))
        m = min_mid + _stable_u64(self.seed, data_epoch, int(record["sample_id"]), "ordinary-len") % max(1, max_mid - min_mid + 1)
        start = _stable_u64(self.seed, data_epoch, int(record["sample_id"]), "ordinary-start") % max(1, n - m + 1)
        end = start + m
        prompt = [self.sid["<|fim_prefix|>"]] + self._target_header(target) + ids[:start] + [self.sid["<|fim_suffix|>"]] + ids[end:] + [self.sid["<|file_end|>"], self.sid["<|fim_middle|>"]]
        seq, lab = self._finish_labels(prompt, ids[start:end], fim=True)
        return TransformOutput(seq, lab, "ordinary_fim", 0, [])

    def _encode_code_parts(self, record, contexts: Sequence[Mapping[str, Any]], extra_texts: Sequence[str]):
        """Batch-tokenize all code record segments in one Rust call."""
        s = record["structured"]
        repo = s.get("repo") or {}
        target = s["target"]
        texts: list[str] = []
        has_tree = False
        if contexts:
            texts.append(f"\nrepo={repo.get('repo_path', '')}\n")
            tree = list(repo.get("tree") or [])[: self.max_tree_paths]
            if tree:
                has_tree = True
                texts.append("tree:\n" + "\n".join(str(x) for x in tree) + "\n")
            for ctx in contexts:
                role = str(ctx.get("role") or "related")
                texts.append(f"\nrole={role}\npath={ctx.get('path', '')}\nsymbol={ctx.get('symbol', '')}\n")
                texts.append(str(ctx.get("text") or ""))
        texts.append(f"\npath={target.get('path', '')}\nsymbol={target.get('symbol', '')}\n")
        texts.extend(extra_texts)

        encoded = _enc_batch(self.tokenizer, texts)
        cursor = 0
        repo_header_ids: list[int] = []
        ctx_blocks: list[list[int]] = []
        ctx_roles: list[str] = []
        if contexts:
            repo_header_ids = [self.sid["<|repo_start|>"]] + encoded[cursor]
            cursor += 1
            if has_tree:
                repo_header_ids = repo_header_ids + encoded[cursor]
                cursor += 1
            f_start = self.sid["<|file_start|>"]
            f_end = self.sid["<|file_end|>"]
            for ctx in contexts:
                ctx_roles.append(str(ctx.get("role") or "related"))
                hdr_ids = encoded[cursor]
                body_ids = encoded[cursor + 1]
                cursor += 2
                ctx_blocks.append([f_start] + hdr_ids + body_ids + [f_end])
        target_header_ids = [self.sid["<|file_start|>"]] + encoded[cursor]
        cursor += 1
        extra_ids = encoded[cursor:]
        return repo_header_ids, ctx_blocks, ctx_roles, target_header_ids, extra_ids

    def _code_causal_compacted(self, record, contexts: Sequence[Mapping[str, Any]]) -> TransformOutput:
        target = record["structured"]["target"]
        repo_hdr, ctx_blocks, ctx_roles, header, (target_ids,) = self._encode_code_parts(
            record, contexts, (str(target["text"]),)
        )
        f_end = self.sid["<|file_end|>"]
        r_end = self.sid["<|repo_end|>"]
        prefix_len = (len(repo_hdr) + sum(len(b) for b in ctx_blocks)) if ctx_blocks else 0
        while ctx_blocks and (2 + prefix_len + len(header) + 2) > self.block_size + 1:
            removed = ctx_blocks.pop()
            ctx_roles.pop()
            prefix_len = (prefix_len - len(removed)) if ctx_blocks else 0
        prefix: list[int] = []
        if ctx_blocks:
            prefix.extend(repo_hdr)
            for blk in ctx_blocks:
                prefix.extend(blk)
            tail = [f_end, r_end]
        else:
            tail = [f_end]
        payload_budget = max(0, (self.block_size + 1) - 2 - len(prefix) - len(header) - len(tail))
        if len(target_ids) > payload_budget:
            target_ids = target_ids[:payload_budget]
        body = prefix + header + target_ids + tail
        seq, lab = self._finish_labels(body, [], fim=False)
        return TransformOutput(seq, lab, "causal", 0, ctx_roles)

    def _code_span_fim_compacted(self, record, mode: str, contexts: Sequence[Mapping[str, Any]], span) -> TransformOutput:
        target = record["structured"]["target"]
        text = str(target["text"])
        a = int(span["start"])
        b = int(span["end"])
        repo_hdr, ctx_blocks, ctx_roles, header, (pre_ids, mid_ids, suf_ids) = self._encode_code_parts(
            record, contexts, (text[:a], text[a:b], text[b:])
        )
        base_len = 6 + len(header) + len(pre_ids) + len(suf_ids) + len(mid_ids)
        ctx_sum = sum(len(blk) for blk in ctx_blocks)
        while ctx_blocks and (base_len + len(repo_hdr) + ctx_sum + 1) > self.block_size + 1:
            removed = ctx_blocks.pop()
            ctx_roles.pop()
            ctx_sum -= len(removed)
        ctx_ids: list[int] = []
        if ctx_blocks:
            ctx_ids.extend(repo_hdr)
            for blk in ctx_blocks:
                ctx_ids.extend(blk)
        p = [self.sid["<|fim_prefix|>"]] + ctx_ids + header + pre_ids
        s = [self.sid["<|fim_suffix|>"]] + suf_ids + [self.sid["<|file_end|>"]]
        if ctx_blocks:
            s.append(self.sid["<|repo_end|>"])
        prompt = p + s + [self.sid["<|fim_middle|>"]]
        seq, lab = self._finish_labels(prompt, mid_ids, fim=True)
        return TransformOutput(seq, lab, mode, 0, ctx_roles)

    def _document(
        self,
        record,
        data_epoch,
        phase,
        mode_override,
        fim_ratios: Sequence[float] | None = None,
    ):
        parts = list(record["structured"]["parts"])
        texts = [str(x["text"]) for x in parts]
        source = str(record["source"])
        mode = mode_override
        if mode is None:
            mode = (
                "math_fim"
                if source.startswith("math_")
                and self._gate(record, data_epoch, phase, fim_ratios=fim_ratios)
                and "math_fim" in set(record.get("capabilities") or [])
                else "causal"
            )
        if mode == "math_fim":
            choices = [int(x) for x in record["structured"].get("fim_candidate_indices") or []]
            if not choices:
                mode = "causal"
            else:
                idx = choices[_stable_u64(self.seed, data_epoch, int(record["sample_id"]), "math-span") % len(choices)]
                pre = "\n\n".join(texts[:idx])
                mid = texts[idx]
                suf = "\n\n".join(texts[idx + 1 :])
                pre_ids, suf_ids, mid_ids = _enc_batch(self.tokenizer, (pre, suf, mid))
                prompt = (
                    [self.sid["<|fim_prefix|>"], self.sid["<|document_start|>"]]
                    + pre_ids
                    + [self.sid["<|fim_suffix|>"]]
                    + suf_ids
                    + [self.sid["<|document_end|>"], self.sid["<|fim_middle|>"]]
                )
                seq, lab = self._finish_labels(prompt, mid_ids, fim=True)
                return TransformOutput(seq, lab, "math_fim", 2, [])
        doc_ids = _enc(self.tokenizer, "\n\n".join(texts))
        payload_budget = max(0, (self.block_size + 1) - 4)
        if len(doc_ids) > payload_budget:
            doc_ids = doc_ids[:payload_budget]
        body = [self.sid["<|document_start|>"]] + doc_ids + [self.sid["<|document_end|>"]]
        seq, lab = self._finish_labels(body, [], fim=False)
        return TransformOutput(seq, lab, "causal", self.source_group(record), [])

    def transform(
        self,
        record: Mapping[str, Any],
        *,
        data_epoch: int,
        phase: int,
        mode_override: str | None = None,
        fim_ratios: Sequence[float] | None = None,
    ) -> TransformOutput:
        if record.get("schema") != SBSTRUCT_SCHEMA or int(record.get("sample_id", -1)) < 0:
            raise ValueError("invalid SBSTRUCT1 record")
        if str(record.get("source")) != "code":
            out = self._document(record, data_epoch, phase, mode_override, fim_ratios=fim_ratios)
        else:
            mode = mode_override or self._choose_code_mode(record, data_epoch, phase, fim_ratios=fim_ratios)
            if mode == "causal":
                contexts = self._contexts(record, mode)
                out = self._code_causal_compacted(record, contexts)
            elif mode == "ordinary_fim":
                out = self._ordinary_fim(record, data_epoch)
            else:
                span = self._choose_span(record, data_epoch)
                contexts = self._contexts(record, mode)
                out = self._code_span_fim_compacted(record, mode, contexts, span)
        if len(out.ids) > self.block_size + 1:
            if out.mode != "causal":
                fallback = self.transform(record, data_epoch=data_epoch, phase=phase, mode_override="causal")
                if len(fallback.ids) <= self.block_size + 1:
                    return fallback
            raise RuntimeError(
                f"structured sample {record.get('sample_id')} exceeds block_size after context compaction: "
                f"{len(out.ids)}>{self.block_size + 1}"
            )
        return out


# ---------------------------------------------------------------------------
# Minimal HuggingFace-free Rust tokenizer wrapper & per-process worker state
# ---------------------------------------------------------------------------


class _FastRustTokenizerWrapper:
    """Minimal wrapper around ``tokenizers.Tokenizer`` without importing ``transformers``.

    Exposes the exact interface consumed by ``validate_tokenizer_contract``,
    ``_enc``, ``_enc_batch``, and ``StructuredOnlineTransformer`` while keeping
    the worker completely free of ``transformers``, ``torch``, and CUDA.
    """

    is_fast = True

    def __init__(self, rust_tokenizer) -> None:
        self._tokenizer = rust_tokenizer
        self.pad_token_id = self._require_id("<|pad|>")
        self.bos_token_id = self._require_id("<|bos|>")
        self.eos_token_id = self._require_id("<|eos|>")
        self.unk_token_id = self._require_id("<|unk|>")

    def _require_id(self, token: str) -> int:
        tid = self._tokenizer.token_to_id(token)
        if tid is None or int(tid) < 0:
            raise RuntimeError(f"missing special token {token!r}")
        return int(tid)

    def token_to_id(self, token: str) -> int | None:
        return self._tokenizer.token_to_id(token)

    def encode(self, text: str, add_special_tokens: bool = False):
        return self._tokenizer.encode(text, add_special_tokens=add_special_tokens)


_WORKER_FDS: list[int] = []
_WORKER_TRANSFORMER: StructuredOnlineTransformer | None = None


def _close_worker_fds() -> None:
    global _WORKER_FDS
    for fd in _WORKER_FDS:
        try:
            os.close(fd)
        except OSError:
            pass
    _WORKER_FDS = []


def sbstruct_worker_init(
    file_paths: Sequence[str],
    tokenizer_json: str,
    block_size: int,
    data_seed: int,
    fim_loss_mode: str,
    fim_score_eos: bool,
    curriculum_fim_ratios: Sequence[Sequence[float]],
) -> None:
    """Initialize read-only trainpack FDs and Rust tokenizer inside an isolated worker."""
    global _WORKER_FDS, _WORKER_TRANSFORMER
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    _close_worker_fds()
    fds: list[int] = []
    try:
        for path in file_paths:
            fds.append(os.open(path, os.O_RDONLY))
    except BaseException:
        for fd in fds:
            try:
                os.close(fd)
            except OSError:
                pass
        raise
    _WORKER_FDS = fds
    atexit.register(_close_worker_fds)

    from tokenizers import Tokenizer as _RustTokenizer

    tokenizer = _FastRustTokenizerWrapper(_RustTokenizer.from_str(tokenizer_json))
    _WORKER_TRANSFORMER = StructuredOnlineTransformer(
        tokenizer,
        block_size=int(block_size),
        seed=int(data_seed),
        fim_loss_mode=str(fim_loss_mode),
        fim_score_eos=bool(fim_score_eos),
        phase_fim_ratios=curriculum_fim_ratios,
    )


def sbstruct_worker_task(
    doc_no: int,
    epoch: int,
    idx: int,
    fi: int,
    off: int,
    n: int,
    phase: int,
    fim_ratios: Sequence[float] | None = None,
) -> tuple[int, int, int, TransformOutput]:
    """Read, unpack, and transform one SBSTRUCT1 record outside the main-process GIL."""
    assert _WORKER_TRANSFORMER is not None, "SBSTRUCT1 worker was not initialized"
    payload = os.pread(_WORKER_FDS[fi], n, off)
    if len(payload) != n:
        raise RuntimeError(f"short pread for structured record index {idx}")
    row = msgpack.unpackb(payload, raw=False, strict_map_key=False)
    if row.get("schema") != SBSTRUCT_SCHEMA:
        raise RuntimeError(f"bad structured schema at index {idx}")
    out = _WORKER_TRANSFORMER.transform(row, data_epoch=epoch, phase=phase, fim_ratios=fim_ratios)
    return doc_no, epoch, idx, out


# ---------------------------------------------------------------------------
# Length-prefixed msgpack IPC over pipes + isolated subprocess worker pool
# ---------------------------------------------------------------------------


def _pack_frame(obj: Any) -> bytes:
    payload = msgpack.packb(obj, use_bin_type=True)
    if len(payload) > 0xFFFFFFFF:
        raise ValueError(f"IPC frame too large: {len(payload)} bytes")
    return _IPC_FRAME.pack(len(payload)) + payload


def _write_raw_frame(stream, data: bytes) -> None:
    view = memoryview(data)
    sent = 0
    total = len(data)
    while sent < total:
        written = stream.write(view[sent:])
        if written is None:
            sent = total
            break
        if written <= 0:
            raise BrokenPipeError("short write on SBSTRUCT1 IPC pipe")
        sent += written
    stream.flush()


def _write_frame(stream, obj: Any) -> None:
    _write_raw_frame(stream, _pack_frame(obj))


def _read_exact(stream, n: int) -> bytes | None:
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        chunk = stream.read(n - got)
        if not chunk:
            if got == 0:
                return None
            raise EOFError(f"truncated SBSTRUCT1 IPC frame: expected {n} bytes, got {got}")
        view[got : got + len(chunk)] = chunk
        got += len(chunk)
    return bytes(buf)


def _read_frame(stream) -> tuple[bool, Any]:
    hdr = _read_exact(stream, _IPC_FRAME.size)
    if hdr is None:
        return False, None
    (n,) = _IPC_FRAME.unpack(hdr)
    if n == 0:
        return True, None
    payload = _read_exact(stream, n)
    if payload is None:
        raise EOFError(f"truncated SBSTRUCT1 IPC payload: expected {n} bytes")
    return True, msgpack.unpackb(payload, raw=False)


class SBStructSubprocessPool:
    """Isolated ``subprocess.Popen`` worker pool for SBSTRUCT1 record transforms.

    Launches ``python -m speed.sbstruct_worker`` with ``close_fds=True`` so
    workers never re-execute ``train.py`` (unlike ``multiprocessing`` ``spawn``),
    never inherit the training GPU lock or parent FDs, and never import
    ``torch``, ``triton``, ``transformers``, or CUDA.

    Each worker has one dedicated lightweight pump thread with at most one
    in-flight request per pipe, guaranteeing deadlock-free framed IPC and
    automatic work-stealing load balance across workers.
    """

    def __init__(
        self,
        *,
        max_workers: int,
        file_paths: Sequence[str],
        tokenizer_json: str,
        block_size: int,
        data_seed: int,
        fim_loss_mode: str,
        fim_score_eos: bool,
        curriculum_fim_ratios: Sequence[Sequence[float]],
    ) -> None:
        self._max_workers = max(1, int(max_workers))
        self._lock = threading.Lock()
        self._shutdown = False
        self._broken_error: BaseException | None = None
        self._next_req_id = 0
        self._task_queue: queue.Queue = queue.Queue()
        self._procs: list[subprocess.Popen] = []
        self._threads: list[threading.Thread] = []
        self._atexit_cb = None

        repo_root = str(Path(__file__).resolve().parent.parent)
        env = os.environ.copy()
        prev_pypath = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{repo_root}{os.pathsep}{prev_pypath}" if prev_pypath else repo_root
        env["TOKENIZERS_PARALLELISM"] = "false"

        init_frame = _pack_frame(
            {
                "cmd": "init",
                "file_paths": [str(p) for p in file_paths],
                "tokenizer_json": str(tokenizer_json),
                "block_size": int(block_size),
                "data_seed": int(data_seed),
                "fim_loss_mode": str(fim_loss_mode),
                "fim_score_eos": bool(fim_score_eos),
                "curriculum_fim_ratios": [[float(x) for x in row] for row in curriculum_fim_ratios],
            }
        )

        try:
            for _ in range(self._max_workers):
                proc = subprocess.Popen(
                    [sys.executable, "-m", "speed.sbstruct_worker"],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=None,
                    close_fds=True,
                    env=env,
                )
                self._procs.append(proc)

            for i, proc in enumerate(self._procs):
                assert proc.stdin is not None
                try:
                    _write_raw_frame(proc.stdin, init_frame)
                except BaseException as exc:
                    rc = self._poll_or_wait(proc, timeout=2.0)
                    raise RuntimeError(
                        f"SBSTRUCT1 worker {i} failed during init send (exit={rc}): {exc}"
                    ) from exc

            for i, proc in enumerate(self._procs):
                assert proc.stdout is not None
                try:
                    has_ack, ack = _read_frame(proc.stdout)
                except BaseException as exc:
                    rc = self._poll_or_wait(proc, timeout=2.0)
                    raise RuntimeError(
                        f"SBSTRUCT1 worker {i} failed during init handshake (exit={rc}): {exc}"
                    ) from exc
                if not has_ack or not isinstance(ack, Mapping):
                    rc = self._poll_or_wait(proc, timeout=2.0)
                    raise RuntimeError(
                        f"SBSTRUCT1 worker {i} closed pipe during init handshake (exit={rc})"
                    )
                if not ack.get("ok"):
                    tb = str(ack.get("traceback") or "")
                    err_text = str(ack.get("error") or "unknown init error")
                    raise RuntimeError(
                        f"SBSTRUCT1 worker {i} init failed: {err_text}"
                        + (f"\n{tb}" if tb else "")
                    )

            for i, proc in enumerate(self._procs):
                t = threading.Thread(
                    target=self._pump_loop,
                    args=(i, proc),
                    name=f"sbstruct-ipc-{i}",
                    daemon=True,
                )
                self._threads.append(t)
                t.start()

            pool_ref = weakref.ref(self)

            def _atexit_cleanup(ref=pool_ref) -> None:
                pool = ref()
                if pool is not None:
                    try:
                        pool.shutdown(wait=True, cancel_futures=True)
                    except Exception:
                        pass

            self._atexit_cb = _atexit_cleanup
            atexit.register(_atexit_cleanup)
        except BaseException:
            self.shutdown(wait=True, cancel_futures=True)
            raise

    @staticmethod
    def _poll_or_wait(proc: subprocess.Popen, timeout: float = 1.0) -> int | None:
        rc = proc.poll()
        if rc is None:
            try:
                rc = proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                rc = None
        return rc

    def submit(self, fn, *args) -> Future:
        if fn is not sbstruct_worker_task:
            raise ValueError(
                f"SBStructSubprocessPool only supports sbstruct_worker_task, got {fn!r}"
            )
        with self._lock:
            if self._shutdown:
                raise RuntimeError("cannot schedule new futures after SBStructSubprocessPool shutdown")
            if self._broken_error is not None:
                raise self._broken_error
            req_id = self._next_req_id
            self._next_req_id += 1
            future: Future = Future()
            self._task_queue.put((req_id, future, args))
            return future

    def _fail_pool(self, err: BaseException, *, current_future: Future | None = None) -> None:
        with self._lock:
            if self._shutdown:
                if current_future is not None and not current_future.done():
                    current_future.set_exception(err)
                return
            if self._broken_error is None:
                self._broken_error = err
                first_breaker = True
            else:
                err = self._broken_error
                first_breaker = False
        if current_future is not None and not current_future.done():
            current_future.set_exception(err)
        if first_breaker:
            while True:
                try:
                    queued = self._task_queue.get_nowait()
                except queue.Empty:
                    break
                if queued is None:
                    continue
                _, q_future, _ = queued
                if not q_future.done():
                    q_future.set_exception(err)
            for _ in self._procs:
                self._task_queue.put(None)

    def _pump_loop(self, worker_idx: int, proc: subprocess.Popen) -> None:
        stdin = proc.stdin
        stdout = proc.stdout
        assert stdin is not None and stdout is not None
        try:
            while True:
                item = self._task_queue.get()
                if item is None:
                    break
                req_id, future, args = item
                broken = self._broken_error
                if broken is not None:
                    if not future.done():
                        future.set_exception(broken)
                    continue
                if not future.set_running_or_notify_cancel():
                    continue
                try:
                    _write_frame(stdin, (req_id, *args))
                    has_frame, reply = _read_frame(stdout)
                    if not has_frame:
                        raise EOFError("worker closed stdout unexpectedly")
                except BaseException as exc:
                    rc = self._poll_or_wait(proc, timeout=1.0)
                    err = RuntimeError(
                        f"SBSTRUCT1 worker {worker_idx} failed (exit={rc}): {exc}"
                    )
                    self._fail_pool(err, current_future=future)
                    break

                reply_id, ok, payload = reply
                if int(reply_id) != req_id:
                    err = RuntimeError(
                        f"SBSTRUCT1 worker {worker_idx} IPC desync: expected req_id={req_id}, got {reply_id}"
                    )
                    self._fail_pool(err, current_future=future)
                    break

                if ok:
                    doc_no, epoch, idx, ids, labels, mode, source_group, context_roles = payload
                    out = TransformOutput(
                        ids=ids,
                        labels=labels,
                        mode=mode,
                        source_group=source_group,
                        context_roles=context_roles,
                    )
                    future.set_result((doc_no, epoch, idx, out))
                else:
                    err_type, err_msg, tb_str = payload
                    future.set_exception(
                        RuntimeError(
                            f"SBSTRUCT1 worker {worker_idx} raised {err_type}: {err_msg}\n{tb_str}"
                        )
                    )
        finally:
            try:
                stdin.close()
            except OSError:
                pass

    def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
        with self._lock:
            already_shutdown = self._shutdown
            self._shutdown = True
        cb = self._atexit_cb
        if cb is not None:
            self._atexit_cb = None
            try:
                atexit.unregister(cb)
            except Exception:
                pass
        if not already_shutdown:
            if cancel_futures:
                while True:
                    try:
                        queued = self._task_queue.get_nowait()
                    except queue.Empty:
                        break
                    if queued is not None:
                        _, q_future, _ = queued
                        q_future.cancel()
            for _ in self._threads:
                self._task_queue.put(None)
        if wait:
            cur = threading.current_thread()
            for t in self._threads:
                if t.is_alive() and t is not cur:
                    t.join(timeout=5.0)
            for idx, proc in enumerate(self._procs):
                t = self._threads[idx] if idx < len(self._threads) else None
                if proc.stdin is not None:
                    try:
                        proc.stdin.close()
                    except OSError:
                        pass
                try:
                    if proc.poll() is None:
                        proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    try:
                        proc.terminate()
                        proc.wait(timeout=2.0)
                    except subprocess.TimeoutExpired:
                        try:
                            proc.kill()
                        except OSError:
                            pass
                        try:
                            proc.wait(timeout=2.0)
                        except subprocess.TimeoutExpired:
                            pass
                if t is not None and t.is_alive() and t is not cur:
                    t.join(timeout=1.0)
                if proc.stdout is not None:
                    try:
                        proc.stdout.close()
                    except OSError:
                        pass


def _worker_main() -> int:
    """Standalone ``python -m speed.sbstruct_worker`` binary-IPC worker loop."""
    in_stream = sys.stdin.buffer
    # Duplicate stdout FD for binary IPC, then redirect FD 1 -> stderr so any
    # stray print() or C/Rust stdout output can never corrupt the binary stream.
    ipc_fd = os.dup(1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    out_stream = os.fdopen(ipc_fd, "wb", buffering=65536)
    try:
        has_init, init_msg = _read_frame(in_stream)
        if not has_init or not isinstance(init_msg, Mapping) or init_msg.get("cmd") != "init":
            _write_frame(
                out_stream,
                {"ok": False, "error": "expected init frame", "traceback": ""},
            )
            return 2
        try:
            sbstruct_worker_init(
                file_paths=init_msg["file_paths"],
                tokenizer_json=init_msg["tokenizer_json"],
                block_size=init_msg["block_size"],
                data_seed=init_msg["data_seed"],
                fim_loss_mode=init_msg["fim_loss_mode"],
                fim_score_eos=init_msg["fim_score_eos"],
                curriculum_fim_ratios=init_msg["curriculum_fim_ratios"],
            )
        except BaseException as exc:
            _write_frame(
                out_stream,
                {
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                },
            )
            return 1
        _write_frame(out_stream, {"ok": True})

        while True:
            has_task, task = _read_frame(in_stream)
            if not has_task or task is None:
                break
            if len(task) == 9:
                req_id, doc_no, epoch, idx, fi, off, n, phase, fim_ratios = task
            else:
                req_id, doc_no, epoch, idx, fi, off, n, phase = task
                fim_ratios = None
            try:
                r_doc, r_epoch, r_idx, out = sbstruct_worker_task(
                    int(doc_no),
                    int(epoch),
                    int(idx),
                    int(fi),
                    int(off),
                    int(n),
                    int(phase),
                    fim_ratios=tuple(float(x) for x in fim_ratios) if fim_ratios is not None else None,
                )
                _write_frame(
                    out_stream,
                    (
                        int(req_id),
                        True,
                        (
                            r_doc,
                            r_epoch,
                            r_idx,
                            out.ids,
                            out.labels,
                            out.mode,
                            out.source_group,
                            out.context_roles,
                        ),
                    ),
                )
            except Exception as exc:
                _write_frame(
                    out_stream,
                    (
                        int(req_id),
                        False,
                        (type(exc).__name__, str(exc), traceback.format_exc()),
                    ),
                )
        return 0
    except KeyboardInterrupt:
        return 0
    finally:
        _close_worker_fds()
        try:
            out_stream.close()
        except OSError:
            pass


__all__ = [
    "SBSTRUCT_MAGIC",
    "SBSTRUCT_SCHEMA",
    "_SBSTRUCT_FRAME",
    "SBSTRUCT_SPECIAL_IDS",
    "_stable_u64",
    "_enc",
    "_enc_batch",
    "_token_id",
    "validate_tokenizer_contract",
    "TransformOutput",
    "StructuredOnlineTransformer",
    "SBStructSubprocessPool",
    "sbstruct_worker_init",
    "sbstruct_worker_task",
]


if __name__ == "__main__":
    raise SystemExit(_worker_main())
