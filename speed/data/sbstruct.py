"""SBSTRUCT1 trainpack indexing, manifest hashing, and deterministic online-FIM packer."""

from __future__ import annotations

import array
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Sequence

import msgpack
import numpy as np
import torch

from speed.sbstruct_worker import (
    SBSTRUCT_MAGIC,
    SBSTRUCT_SCHEMA,
    SBSTRUCT_SPECIAL_IDS,
    SBStructSubprocessPool,
    StructuredOnlineTransformer,
    _SBSTRUCT_FRAME,
    _stable_u64,
    sbstruct_worker_task,
)


def _sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _infer_file_source_group(rel_path: Path) -> int | None:
    """Infer SBSTRUCT1 source group (0=code, 1=web/NL, 2=math) from shard path."""
    parts = [part.lower() for part in rel_path.parts]
    top = parts[0] if len(parts) > 1 else rel_path.stem.lower()
    if top == "code" or top.startswith("code_") or top.startswith("code-"):
        return 0
    if top == "math" or top.startswith("math_") or top.startswith("math-"):
        return 2
    if top in ("general", "academic", "wiki", "web") or top.startswith(
        ("general-", "general_", "academic-", "academic_", "wiki-", "wiki_", "web-", "web_")
    ):
        return 1
    return None


from speed.data.curriculum import (
    DEFAULT_4PHASE_BOUNDARIES,
    DEFAULT_4PHASE_FIM,
    DEFAULT_4PHASE_WEIGHTS,
    DEFAULT_WSD_BOUNDARIES,
    DEFAULT_WSD_FIM,
    DEFAULT_WSD_STRUCTURAL_MARGIN_FRAC,
    DEFAULT_WSD_TRANSITION_FRAC,
    DEFAULT_WSD_WEIGHTS,
    _PHASE_LABELS,
    _PHASE_LABELS_WSD,
    _normalize_phase_weights,
    compute_curriculum_transition_windows,
    interpolate_curriculum_schedule,
    validate_structural_data_switch_separation,
)


def _packed_chunk_advance(chunk_tokens: int, *, continuous_history: bool) -> int:
    chunk_tokens = int(chunk_tokens)
    if chunk_tokens <= 0:
        raise ValueError("chunk_tokens must be positive")
    return chunk_tokens if bool(continuous_history) else chunk_tokens + 1


def dataset_manifest(path: str | Path) -> dict[str, Any]:
    """Compute a deterministic manifest signature for a dataset directory."""
    root = Path(path).expanduser().resolve()
    trainpacks = sorted(root.rglob("*.trainpack"))
    parquets = [] if trainpacks else sorted(root.glob("*.parquet"))
    zsts = [] if trainpacks else sorted(root.glob("*.zst"))
    files = trainpacks if trainpacks else parquets + zsts

    digest = hashlib.sha256()
    total_bytes = 0
    for file in files:
        st = file.stat()
        relative = str(file.relative_to(root))
        total_bytes += int(st.st_size)
        digest.update(relative.encode("utf-8", errors="surrogateescape"))
        digest.update(b"\0")
        digest.update(str(int(st.st_size)).encode("ascii"))
        digest.update(b"\0")
        digest.update(str(int(st.st_mtime_ns)).encode("ascii"))
        digest.update(b"\n")

    for report_name in ("processing_report.json", "structured_validation_report.json"):
        report = root / report_name
        if report.is_file():
            digest.update(report_name.encode("ascii"))
            digest.update(b"\0")
            digest.update(_sha256_file(report).encode("ascii"))
            digest.update(b"\n")

    if trainpacks:
        data_format = "SBSTRUCT1"
    elif zsts and not parquets:
        data_format = "jsonl-zst"
    elif zsts:
        data_format = "parquet+zst"
    else:
        data_format = "parquet"

    return {
        "root": str(root),
        "format": data_format,
        "trainpack_files": len(trainpacks),
        "parquet_files": len(parquets),
        "zst_files": len(zsts),
        "total_bytes": total_bytes,
        "manifest_sha256": digest.hexdigest(),
    }


class StructuredTrainpackIndex:
    """Validated random-access index over SBSTRUCT1 ``*.trainpack`` files."""

    def __init__(self, root: Path | str, *, expected_tokenizer_sha256: str | None = None):
        self.root = Path(root).expanduser().resolve()
        if not self.root.is_dir():
            raise RuntimeError(f"structured data dir not found: {self.root}")

        pr = self.root / "processing_report.json"
        vr = self.root / "structured_validation_report.json"
        if not pr.is_file() or not vr.is_file():
            raise RuntimeError(
                "structured data requires processing_report.json and structured_validation_report.json"
            )

        self.processing = json.loads(pr.read_text(encoding="utf-8"))
        self.validation = json.loads(vr.read_text(encoding="utf-8"))
        if (
            not self.processing.get("complete")
            or self.processing.get("schema") != SBSTRUCT_SCHEMA
            or self.processing.get("fim_policy") != "online_training"
        ):
            raise RuntimeError("processing report is not a complete SBSTRUCT1 online-FIM dataset")
        if (
            not self.validation.get("complete")
            or not self.validation.get("full_token_check")
            or self.validation.get("schema") != SBSTRUCT_SCHEMA
        ):
            raise RuntimeError(
                "structured_validation_report must be complete with full_token_check=true"
            )

        contract = (self.validation.get("tokenizer_contract") or {}).get("special_token_ids") or {}
        if {k: int(v) for k, v in contract.items()} != SBSTRUCT_SPECIAL_IDS:
            raise RuntimeError("structured validation tokenizer special-token contract mismatch")

        proc_sha = str((self.processing.get("tokenizer") or {}).get("sha256") or "")
        if expected_tokenizer_sha256 and proc_sha and proc_sha != str(expected_tokenizer_sha256):
            raise RuntimeError(
                f"structured dataset tokenizer SHA mismatch: "
                f"report={proc_sha}, runtime={expected_tokenizer_sha256}"
            )

        self.files = sorted(self.root.rglob("*.trainpack"))
        if not self.files:
            raise RuntimeError(f"no structured trainpack files under {self.root}")

        self.fds: list[int] = []
        self.ptrs: list[tuple[int, int, int]] = []
        self._file_record_ranges: list[tuple[int, int, Path]] = []
        digest = hashlib.sha256()
        total_bytes = 0
        try:
            for fi, p in enumerate(self.files):
                st = p.stat()
                total_bytes += int(st.st_size)
                rel_path = p.relative_to(self.root)
                rel = str(rel_path)
                digest.update(rel.encode("utf-8", "surrogateescape"))
                digest.update(b"\0")
                digest.update(str(st.st_size).encode())
                digest.update(b"\n")
                start_idx = len(self.ptrs)

                with open(p, "rb", buffering=0) as f:
                    magic = f.read(len(SBSTRUCT_MAGIC))
                    if magic != SBSTRUCT_MAGIC:
                        raise RuntimeError(f"invalid SBSTRUCT1 magic: {p}: {magic!r}")
                    while True:
                        hdr = f.read(_SBSTRUCT_FRAME.size)
                        if not hdr:
                            break
                        if len(hdr) != _SBSTRUCT_FRAME.size:
                            raise RuntimeError(f"truncated frame header: {p}")
                        (n,) = _SBSTRUCT_FRAME.unpack(hdr)
                        if n <= 0:
                            raise RuntimeError(f"invalid frame size {n}: {p}")
                        off = f.tell()
                        if off + n > st.st_size:
                            raise RuntimeError(f"truncated frame payload: {p}")
                        self.ptrs.append((fi, off, n))
                        f.seek(n, os.SEEK_CUR)
                self.fds.append(os.open(p, os.O_RDONLY))
                self._file_record_ranges.append((start_idx, len(self.ptrs), rel_path))

            expected_records = int(self.validation.get("records", -1))
            proc_records = int(self.processing.get("selected_samples", expected_records))
            if expected_records != len(self.ptrs) or proc_records != len(self.ptrs):
                raise RuntimeError(
                    f"structured record count mismatch: index={len(self.ptrs)}, "
                    f"validation={expected_records}, processing={proc_records}"
                )
            if int(self.validation.get("stored_base_tokens", -1)) != int(
                self.processing.get(
                    "selected_base_tokens",
                    self.validation.get("stored_base_tokens", -2),
                )
            ):
                raise RuntimeError("structured base-token accounting mismatch between reports")
            self.group_indices, self.group_mean_tokens = self._build_source_group_index()
        except BaseException:
            self.close()
            raise

        self.manifest_sha256 = digest.hexdigest()
        self.total_bytes = total_bytes

    def _build_source_group_index(
        self,
    ) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray], tuple[float, float, float]]:
        """Partition record indices into (0=code, 1=web/NL, 2=math) and estimate mean tokens/doc."""
        buckets: list[list[int]] = [[], [], []]
        for start_idx, end_idx, rel_path in self._file_record_ranges:
            if end_idx <= start_idx:
                continue
            inferred = _infer_file_source_group(rel_path)
            first_row = self.read(start_idx)
            first_group = StructuredOnlineTransformer.source_group(first_row)
            if inferred is not None and inferred == first_group:
                buckets[inferred].extend(range(start_idx, end_idx))
            else:
                buckets[first_group].append(start_idx)
                for idx in range(start_idx + 1, end_idx):
                    grp = StructuredOnlineTransformer.source_group(self.read(idx))
                    buckets[grp].append(idx)

        group_indices = (
            np.asarray(buckets[0], dtype=np.int64),
            np.asarray(buckets[1], dtype=np.int64),
            np.asarray(buckets[2], dtype=np.int64),
        )

        # Estimate deterministic per-group mean tokens/doc: prefer exact processing_report shards,
        # falling back to an evenly spaced 64-record sample per non-empty group.
        shard_tok = [0.0, 0.0, 0.0]
        shard_rec = [0, 0, 0]
        for shard in self.processing.get("shards") or []:
            rel_s = shard.get("rel_path")
            if not rel_s:
                continue
            grp = _infer_file_source_group(Path(str(rel_s)))
            if grp is None:
                continue
            recs = int(shard.get("records", 0))
            toks = int(shard.get("base_tokens", 0))
            if recs > 0 and toks > 0:
                shard_rec[grp] += recs
                shard_tok[grp] += float(toks)

        mean_tokens: list[float] = [1000.0, 1000.0, 1000.0]
        for grp in range(3):
            if shard_rec[grp] > 0:
                mean_tokens[grp] = max(1.0, shard_tok[grp] / float(shard_rec[grp]))
            elif len(group_indices[grp]) > 0:
                arr = group_indices[grp]
                sample_n = min(64, len(arr))
                sample_pos = np.linspace(0, len(arr) - 1, num=sample_n, dtype=np.int64)
                tok_sum = 0.0
                for pos in sample_pos:
                    idx = int(arr[int(pos)])
                    row = self.read(idx)
                    raw_tok = row.get("tokens", row.get("base_tokens"))
                    if raw_tok is not None and int(raw_tok) > 0:
                        tok_sum += float(int(raw_tok))
                    else:
                        tok_sum += max(64.0, float(self.ptrs[idx][2]) / 4.0)
                mean_tokens[grp] = max(1.0, tok_sum / float(sample_n))
        return group_indices, (mean_tokens[0], mean_tokens[1], mean_tokens[2])

    def __len__(self) -> int:
        return len(self.ptrs)

    def read(self, index: int) -> dict[str, Any]:
        fi, off, n = self.ptrs[int(index)]
        payload = os.pread(self.fds[fi], n, off)
        if len(payload) != n:
            raise RuntimeError(f"short pread for structured record index {index}")
        row = msgpack.unpackb(payload, raw=False, strict_map_key=False)
        if row.get("schema") != SBSTRUCT_SCHEMA:
            raise RuntimeError(f"bad structured schema at index {index}")
        return row

    def close(self) -> None:
        for fd in getattr(self, "fds", []):
            try:
                os.close(fd)
            except OSError:
                pass
        self.fds = []


class StructuredOnlinePacker:
    """Deterministic SBSTRUCT1 online-FIM document packer with exact checkpoint resume."""

    STATE_VERSION = 2
    PIPELINE_ID = "sbstruct1-online-fim-main-packer-v1"

    def __init__(
        self,
        tokenizer,
        block_size,
        data_root,
        *,
        micro_batch_size=1,
        num_workers=4,
        prefetch_factor=2,
        pin_memory=True,
        start_step=0,
        data_seed=42,
        tokenizer_sha256=None,
        fim_loss_mode="full",
        fim_score_eos=True,
        curriculum_max_steps=500,
        curriculum_boundary_fracs=DEFAULT_WSD_BOUNDARIES,
        curriculum_phase_weights=None,
        curriculum_fim_ratios=DEFAULT_WSD_FIM,
        curriculum_transition_frac=DEFAULT_WSD_TRANSITION_FRAC,
        curriculum_source_sampling="weighted",
        fim_debug_samples=0,
        logical_continuation=False,
        logical_chunks=1,
        rank=0,
        world_size=1,
    ):
        self._closed = False
        self._pending: deque = deque()
        self._logical_batch_queue: deque = deque()
        self._executor = None
        self.index = None
        self.documents_consumed = 0
        self._submit_doc = 0
        self._pending_phase = 0

        if not bool(getattr(tokenizer, "is_fast", False)):
            raise RuntimeError("structured online pipeline requires fast tokenizer")

        sampling_mode = str(curriculum_source_sampling or "weighted").strip().lower()
        if sampling_mode not in ("weighted", "fixed"):
            raise ValueError(
                f"curriculum_source_sampling must be 'weighted' or 'fixed', got {curriculum_source_sampling!r}"
            )
        self.curriculum_source_sampling = sampling_mode

        self.tokenizer = tokenizer
        self.block_size = int(block_size)
        self.micro_batch_size = int(micro_batch_size)
        self.pin_memory = bool(pin_memory)
        self.logical_continuation = bool(logical_continuation)
        self.logical_chunks = max(1, int(logical_chunks))
        self.rank = int(rank)
        self.world_size = int(world_size)
        if self.world_size < 1 or not (0 <= self.rank < self.world_size):
            raise ValueError(
                f"StructuredOnlinePacker requires 0 <= rank < world_size (>=1), "
                f"got rank={self.rank}, world_size={self.world_size}"
            )
        self.data_root = str(Path(data_root).expanduser().resolve())
        self.index = StructuredTrainpackIndex(
            self.data_root, expected_tokenizer_sha256=tokenizer_sha256
        )
        try:
            self.data_seed = int(data_seed)
            self.train_step = int(start_step)
            self.curriculum_max_steps = max(1, int(curriculum_max_steps))
            self._curriculum_phase_floor = 0
            self._curriculum_progress_floor = 0.0
            self.curriculum_boundary_fracs = tuple(float(x) for x in curriculum_boundary_fracs)
            self.curriculum_transition_frac = float(curriculum_transition_frac)
            self._curriculum_transition_windows = compute_curriculum_transition_windows(
                self.curriculum_boundary_fracs, self.curriculum_transition_frac
            )
            n_phases = len(self.curriculum_boundary_fracs) + 1
            self.curriculum_fim_ratios = [
                tuple(float(x) for x in r) for r in curriculum_fim_ratios
            ]
            if len(self.curriculum_fim_ratios) != n_phases or any(
                len(r) != 3 or any((not np.isfinite(v)) or not (0.0 <= v <= 1.0) for v in r)
                for r in self.curriculum_fim_ratios
            ):
                raise ValueError(
                    f"curriculum_fim_ratios must have {n_phases} phases x 3 values in [0, 1], "
                    f"got {self.curriculum_fim_ratios!r}"
                )
            if curriculum_phase_weights is None:
                if n_phases == len(DEFAULT_WSD_WEIGHTS):
                    raw_weights = DEFAULT_WSD_WEIGHTS
                elif n_phases == len(DEFAULT_4PHASE_WEIGHTS):
                    raw_weights = DEFAULT_4PHASE_WEIGHTS
                else:
                    raw_weights = tuple((38.0, 40.0, 22.0) for _ in range(n_phases))
            else:
                raw_weights = curriculum_phase_weights
            self.curriculum_phase_weights = _normalize_phase_weights(raw_weights, n_phases)
            self._ema_window_tokens = max(
                4096.0,
                float(self.block_size) * 4.0,
                16.0 * max(self.index.group_mean_tokens),
            )

            self.transformer = StructuredOnlineTransformer(
                tokenizer,
                block_size=self.block_size,
                seed=self.data_seed,
                fim_loss_mode=fim_loss_mode,
                fim_score_eos=fim_score_eos,
                phase_fim_ratios=self.curriculum_fim_ratios,
            )
            self.tokens = array.array("q")
            self.labels = array.array("q")
            self.tasks = array.array("q")
            self._perm_epoch: int | None = None
            self._perm = None
            self._group_perm_epoch: list[int | None] = [None, None, None]
            self._group_perms: list[np.ndarray | None] = [None, None, None]
            self._committed_group_cursors: list[int] = [0, 0, 0]
            self._committed_sched_phase: int = self._curriculum_phase()
            self._committed_sched_phase_tokens: list[float] = [0.0, 0.0, 0.0]
            self._submit_group_cursors: list[int] = [0, 0, 0]
            self._submit_sched_phase_tokens: list[float] = [0.0, 0.0, 0.0]
            self.worker_count = max(1, int(num_workers))
            self.prefetch_factor = max(1, int(prefetch_factor))

            use_mp = (
                os.environ.get("SBSTRUCT_MP_WORKERS", "1") != "0"
                and hasattr(tokenizer, "backend_tokenizer")
            )
            self._use_mp = bool(use_mp)
            if self._use_mp:
                tok_json = tokenizer.backend_tokenizer.to_str()
                file_paths = tuple(str(p) for p in self.index.files)
                self._executor = SBStructSubprocessPool(
                    max_workers=self.worker_count,
                    file_paths=file_paths,
                    tokenizer_json=tok_json,
                    block_size=self.block_size,
                    data_seed=self.data_seed,
                    fim_loss_mode=fim_loss_mode,
                    fim_score_eos=fim_score_eos,
                    curriculum_fim_ratios=tuple(self.curriculum_fim_ratios),
                )
                worker_backend = "subprocess"
            else:
                self._executor = ThreadPoolExecutor(
                    max_workers=self.worker_count,
                    thread_name_prefix="sbstruct",
                )
                worker_backend = "thread"

            self._submit_doc = self.documents_consumed
            self._pending_phase = self._curriculum_phase()
            self.last_batch_build_seconds = 0.0
            self.batches_emitted = 0
            self.fim_docs = 0
            self.normal_docs = 0
            self.short_docs = 0
            self.source_tokens_total = [0, 0, 0]
            self.fim_by_source = [0, 0, 0]
            self.normal_by_source = [0, 0, 0]
            self.valid_tokens_total = 0
            self.total_label_tokens = 0
            self.fim_valid_tokens_total = 0
            self.normal_valid_tokens_total = 0
            self.mode_docs: Counter = Counter()
            self.fim_debug_samples = int(fim_debug_samples)
        except BaseException:
            self.close()
            raise

        g_counts = tuple(len(arr) for arr in self.index.group_indices)
        g_means = tuple(round(x, 1) for x in self.index.group_mean_tokens)
        if self.rank == 0:
            ddp_tag = f" ddp={self.world_size}x" if self.world_size > 1 else ""
            print(
                f"📦 SBSTRUCT1 online-FIM pipeline | records={len(self.index):,} "
                f"(code={g_counts[0]:,}, nl={g_counts[1]:,}, math={g_counts[2]:,} | avg_tok={g_means}) | "
                f"sampling={self.curriculum_source_sampling} phases={len(self.curriculum_phase_weights)} | "
                f"files={len(self.index.files)} workers={self.worker_count} "
                f"backend={worker_backend} prefetch={self.prefetch_factor}{ddp_tag} exact_resume=1"
            )

    def __iter__(self):
        return self

    def current_train_step(self) -> int:
        return int(self.train_step)

    def _raw_curriculum_progress(self) -> float:
        return min(1.0, max(0.0, float(self.train_step) / float(max(1, self.curriculum_max_steps))))

    def _raw_curriculum_phase(self) -> int:
        for p, frac in enumerate(self.curriculum_boundary_fracs):
            if self.train_step < int(self.curriculum_max_steps * frac):
                return p
        return len(self.curriculum_boundary_fracs)

    def _eval_curriculum(
        self,
    ) -> tuple[tuple[float, float, float], tuple[float, float, float], int, bool, float]:
        t_frac = float(getattr(self, "curriculum_transition_frac", 0.0))
        if t_frac <= 0.0:
            phase = max(
                self._raw_curriculum_phase(),
                min(len(self.curriculum_boundary_fracs), max(0, int(getattr(self, "_curriculum_phase_floor", 0)))),
            )
            w_row = self.curriculum_phase_weights[phase]
            w_sum = float(sum(w_row))
            w_norm = (w_row[0] / w_sum, w_row[1] / w_sum, w_row[2] / w_sum)
            f_row = tuple(float(v) for v in self.curriculum_fim_ratios[phase])
            return w_norm, (f_row[0], f_row[1], f_row[2]), phase, False, max(
                self._raw_curriculum_progress(),
                float(getattr(self, "_curriculum_progress_floor", 0.0)),
            )
        return interpolate_curriculum_schedule(
            self._raw_curriculum_progress(),
            self.curriculum_boundary_fracs,
            self.curriculum_phase_weights,
            self.curriculum_fim_ratios,
            t_frac,
            progress_floor=float(getattr(self, "_curriculum_progress_floor", 0.0)),
            phase_floor=int(getattr(self, "_curriculum_phase_floor", 0)),
        )

    def _curriculum_phase(self) -> int:
        _, _, phase, _, _ = self._eval_curriculum()
        return phase

    def set_train_step(self, step: int) -> None:
        w_old, f_old, old, _, _ = self._eval_curriculum()
        self.train_step = int(step)
        w_new, f_new, new, _, eff_u = self._eval_curriculum()
        self._curriculum_progress_floor = max(
            float(getattr(self, "_curriculum_progress_floor", 0.0)),
            eff_u,
        )
        self._curriculum_phase_floor = max(int(getattr(self, "_curriculum_phase_floor", 0)), new)
        t_frac = float(getattr(self, "curriculum_transition_frac", 0.0))
        if t_frac <= 0.0:
            if new != old:
                self._reset_prefetch()
        else:
            self._committed_sched_phase = new
            # Refresh unconsumed prefetch only when interpolated weights/FIM actually moved
            # (inside a ramp window) without wiping EMA token balance -> preserves exact bit-for-bit resume.
            if w_new != w_old or f_new != f_old:
                self._reset_prefetch()

    def current_weights_and_fim_ratios(self):
        w, fim, phase, _, _ = self._eval_curriculum()
        return (
            np.array(w, dtype=np.float64),
            list(fim),
            phase,
        )

    def curriculum_status_string(self) -> str:
        w, r, p, in_ramp, _ = self._eval_curriculum()
        labels = _PHASE_LABELS_WSD if len(self.curriculum_phase_weights) == 2 else _PHASE_LABELS
        label = labels[p] if p < len(labels) else f"P{p}"
        tag = f"P{p}({label},RAMP)" if in_ramp else f"P{p}({label})"
        return (
            f"Curr[{self.curriculum_source_sampling}] {tag} "
            f"W(c/n/m)={w[0]:.2f}/{w[1]:.2f}/{w[2]:.2f} "
            f"FIM={r[0]:.2f}/{r[1]:.2f}/{r[2]:.2f}"
        )

    def source_token_mix_string(self) -> str:
        total = sum(self.source_tokens_total)
        if total <= 0:
            return "TokMix n/a"
        mix = "/".join(f"{x / total:.2f}" for x in self.source_tokens_total)
        counts = "/".join(str(int(x)) for x in self.source_tokens_total)
        return f"TokMix code/web/math {mix} | TokCnt {counts}"

    def _permutation(self, epoch: int):
        if self._perm_epoch != epoch:
            arr = np.arange(len(self.index), dtype=np.int64)
            rng = np.random.Generator(np.random.PCG64(_stable_u64(self.data_seed, epoch, "perm")))
            rng.shuffle(arr)
            self._perm = arr
            self._perm_epoch = epoch
        return self._perm

    def _group_permutation(self, group: int, epoch: int) -> np.ndarray:
        if self._group_perm_epoch[group] != epoch or self._group_perms[group] is None:
            arr = self.index.group_indices[group].copy()
            rng = np.random.Generator(
                np.random.PCG64(_stable_u64(self.data_seed, group, epoch, "group-perm"))
            )
            rng.shuffle(arr)
            self._group_perms[group] = arr
            self._group_perm_epoch[group] = epoch
        return self._group_perms[group]

    def _logical_ref(self, doc_no: int) -> tuple[int, int]:
        n = len(self.index)
        global_doc = int(doc_no) * self.world_size + self.rank
        epoch = int(global_doc // n)
        pos = int(global_doc % n)
        return epoch, int(self._permutation(epoch)[pos])

    def _group_logical_ref(self, group: int, cursor: int) -> tuple[int, int]:
        n = len(self.index.group_indices[group])
        if n <= 0:
            raise RuntimeError(f"SBSTRUCT1 source group {group} is empty")
        global_cursor = int(cursor) * self.world_size + self.rank
        epoch = int(global_cursor // n)
        pos = int(global_cursor % n)
        return epoch, int(self._group_permutation(group, epoch)[pos])

    def _select_next_group(
        self,
        weights: Sequence[float],
        phase_tokens: Sequence[float],
    ) -> int:
        eligible = [
            g for g in (0, 1, 2)
            if len(self.index.group_indices[g]) > 0 and weights[g] > 0.0
        ]
        if not eligible:
            eligible = [g for g in (0, 1, 2) if len(self.index.group_indices[g]) > 0]
            if not eligible:
                raise RuntimeError("SBSTRUCT1 index contains zero records across all source groups")
            w_eff = {g: 1.0 / len(eligible) for g in eligible}
        else:
            w_sum = sum(weights[g] for g in eligible)
            w_eff = {g: weights[g] / w_sum for g in eligible}

        total = sum(float(phase_tokens[g]) for g in eligible)
        if total <= 0.0:
            return max(eligible, key=lambda g: (w_eff[g], -g))
        return max(
            eligible,
            key=lambda g: (w_eff[g] * total - float(phase_tokens[g]), w_eff[g], -g),
        )

    def _advance_sched_tokens(self, sched_tokens: list[float], group: int, doc_tokens: float) -> None:
        if float(getattr(self, "curriculum_transition_frac", 0.0)) > 0.0:
            win = max(1.0, float(getattr(self, "_ema_window_tokens", 4096.0)))
            decay = math.exp(-float(doc_tokens) / win)
            sched_tokens[0] *= decay
            sched_tokens[1] *= decay
            sched_tokens[2] *= decay
        sched_tokens[group] += float(doc_tokens)

    def _task_by_ref(
        self,
        doc_no: int,
        epoch: int,
        idx: int,
        phase: int,
        fim_ratios: tuple[float, float, float] | None = None,
    ):
        row = self.index.read(idx)
        out = self.transformer.transform(row, data_epoch=epoch, phase=phase, fim_ratios=fim_ratios)
        return doc_no, epoch, idx, out

    def _reset_prefetch(self) -> None:
        for item in self._pending:
            item[-1].cancel()
        self._pending.clear()
        self._submit_doc = self.documents_consumed
        cur_phase = self._curriculum_phase()
        if cur_phase != self._committed_sched_phase:
            self._committed_sched_phase = cur_phase
            if float(getattr(self, "curriculum_transition_frac", 0.0)) <= 0.0:
                self._committed_sched_phase_tokens = [0.0, 0.0, 0.0]
        self._pending_phase = cur_phase
        self._submit_group_cursors = list(self._committed_group_cursors)
        self._submit_sched_phase_tokens = list(self._committed_sched_phase_tokens)

    def _fill_prefetch(self) -> None:
        weights, fim_ratios, phase, _, _ = self._eval_curriculum()
        t_frac = float(getattr(self, "curriculum_transition_frac", 0.0))
        if t_frac <= 0.0 and phase != self._pending_phase:
            self._reset_prefetch()
            self._pending_phase = phase
        elif t_frac > 0.0:
            self._pending_phase = phase
        fim_override = tuple(fim_ratios) if t_frac > 0.0 else None
        limit = self.worker_count * self.prefetch_factor
        while len(self._pending) < limit:
            doc = self._submit_doc
            if self.curriculum_source_sampling == "weighted":
                group = self._select_next_group(weights, self._submit_sched_phase_tokens)
                cursor = self._submit_group_cursors[group]
                self._submit_group_cursors[group] = cursor + 1
                self._advance_sched_tokens(
                    self._submit_sched_phase_tokens,
                    group,
                    self.index.group_mean_tokens[group],
                )
                epoch, idx = self._group_logical_ref(group, cursor)
            else:
                group = -1
                epoch, idx = self._logical_ref(doc)
            if self._use_mp:
                fi, off, n = self.index.ptrs[idx]
                if fim_override is not None:
                    f = self._executor.submit(
                        sbstruct_worker_task, doc, epoch, idx, fi, off, n, phase, fim_override
                    )
                else:
                    f = self._executor.submit(
                        sbstruct_worker_task, doc, epoch, idx, fi, off, n, phase
                    )
            else:
                f = self._executor.submit(self._task_by_ref, doc, epoch, idx, phase, fim_override)
            self._pending.append((doc, epoch, group, f))
            self._submit_doc += 1

    def _next_record(self):
        self._fill_prefetch()
        doc, _expected_epoch, group, f = self._pending.popleft()
        got_doc, epoch, idx, out = f.result()
        if got_doc != doc or doc != self.documents_consumed:
            raise RuntimeError("structured prefetch ordering drift")
        self.documents_consumed += 1
        if self.curriculum_source_sampling == "weighted" and group >= 0:
            self._committed_group_cursors[group] += 1
            self._advance_sched_tokens(
                self._committed_sched_phase_tokens,
                group,
                self.index.group_mean_tokens[group],
            )
        self._fill_prefetch()
        return idx, epoch, out

    def _append_record(self, idx: int, epoch: int, out) -> None:
        # Never split a FIM objective across a model block. If alignment would split it,
        # deterministically demote this record to causal rather than padding or corrupting FIM.
        if len(self.tokens) >= self.block_size + 1:
            raise RuntimeError(
                "structured packer append invariant violated: current physical window is already full"
            )
        room = (self.block_size + 1) - len(self.tokens)
        if out.mode != "causal" and len(out.ids) > room and len(self.tokens) != 0:
            row = self.index.read(idx)
            out = self.transformer.transform(
                row,
                data_epoch=epoch,
                phase=self._curriculum_phase(),
                mode_override="causal",
            )
        if out.labels:
            out.labels[0] = -1
        group = out.source_group
        self.source_tokens_total[group] += len(out.ids)
        self.mode_docs[out.mode] += 1
        if out.mode == "causal":
            self.normal_docs += 1
            self.normal_by_source[group] += 1
            task = 0
        else:
            self.fim_docs += 1
            self.fim_by_source[group] += 1
            task = 1
        self.tokens.extend(out.ids)
        self.labels.extend(out.labels)
        self.tasks.extend(array.array("q", [task]) * len(out.ids))
        if self.fim_debug_samples > 0 and out.mode != "causal":
            self.fim_debug_samples -= 1
            print(
                f"🔎 structured FIM sample mode={out.mode} tokens={len(out.ids)} "
                f"roles={out.context_roles[:4]}"
            )

    def _one_sample(self):
        while len(self.tokens) < self.block_size + 1:
            idx, epoch, out = self._next_record()
            self._append_record(idx, epoch, out)
        bs = self.block_size
        with memoryview(self.tokens) as mv_tok:
            x = torch.frombuffer(mv_tok[:bs], dtype=torch.long).clone()
        with memoryview(self.labels) as mv_lab:
            y = torch.frombuffer(mv_lab[1 : bs + 1], dtype=torch.long).clone()
        with memoryview(self.tasks) as mv_tsk:
            t_np = np.frombuffer(mv_tsk[1 : bs + 1], dtype=np.int64)
            y_np = y.numpy()
            valid_mask = y_np != -1
            valid = int(valid_mask.sum())
            fim = int((valid_mask & (t_np == 1)).sum())
            normal = valid - fim
            del t_np
        advance = _packed_chunk_advance(
            self.block_size, continuous_history=self.logical_continuation
        )
        del self.tokens[:advance]
        del self.labels[:advance]
        del self.tasks[:advance]
        self.valid_tokens_total += valid
        self.total_label_tokens += int(y.numel())
        self.fim_valid_tokens_total += fim
        self.normal_valid_tokens_total += normal
        return x, y, valid, fim, normal

    def __next__(self):
        t0 = time.perf_counter()
        if (
            self.logical_continuation
            and self.micro_batch_size > 1
            and self.logical_chunks > 1
        ):
            if not self._logical_batch_queue:
                # Build B independent logical-context lanes of C contiguous chunks each,
                # then transpose into C microbatches so lane b continues lane b across chunks.
                lanes = [
                    [self._one_sample() for _ in range(self.logical_chunks)]
                    for _ in range(self.micro_batch_size)
                ]
                for chunk_idx in range(self.logical_chunks):
                    self._logical_batch_queue.append(
                        [lanes[b][chunk_idx] for b in range(self.micro_batch_size)]
                    )
            rows = self._logical_batch_queue.popleft()
        else:
            rows = [self._one_sample() for _ in range(self.micro_batch_size)]
        x = torch.stack([r[0] for r in rows])
        y = torch.stack([r[1] for r in rows])
        valid = torch.tensor([r[2] for r in rows], dtype=torch.long)
        fim = torch.tensor([r[3] for r in rows], dtype=torch.long)
        normal = torch.tensor([r[4] for r in rows], dtype=torch.long)
        if self.pin_memory and torch.cuda.is_available():
            x = x.pin_memory()
            y = y.pin_memory()
        self.last_batch_build_seconds = time.perf_counter() - t0
        self.batches_emitted += 1
        return x, y, valid, fim, normal

    def state_dict(self) -> dict[str, Any]:
        if len(self._logical_batch_queue) != 0:
            raise RuntimeError(
                "cannot serialize SBSTRUCT1 dataset state mid-logical-group while "
                f"multi-lane queue has {len(self._logical_batch_queue)} pending chunk(s); "
                "checkpoint only at optimizer-step boundaries (grad_accum % logical_chunks == 0)"
            )
        return {
            "version": self.STATE_VERSION,
            "pipeline_id": self.PIPELINE_ID,
            "exact_stream_state": True,
            "data_root": self.data_root,
            "manifest_sha256": self.index.manifest_sha256,
            "block_size": self.block_size,
            "logical_continuation": self.logical_continuation,
            "logical_chunks": self.logical_chunks,
            "rank": self.rank,
            "world_size": self.world_size,
            "train_step": self.train_step,
            "data_seed": self.data_seed,
            "documents_consumed": self.documents_consumed,
            "curriculum_source_sampling": self.curriculum_source_sampling,
            "curriculum_phase_high_water": int(self._curriculum_phase()),
            "curriculum_progress_high_water": float(self._eval_curriculum()[4]),
            "committed_group_cursors": list(self._committed_group_cursors),
            "committed_sched_phase": int(self._committed_sched_phase),
            "committed_sched_phase_tokens": [float(x) for x in self._committed_sched_phase_tokens],
            "token_buffer": list(self.tokens),
            "label_buffer": list(self.labels),
            "task_buffer": list(self.tasks),
            "counters": {
                "fim_docs": self.fim_docs,
                "normal_docs": self.normal_docs,
                "short_docs": self.short_docs,
                "fim_by_source": list(self.fim_by_source),
                "normal_by_source": list(self.normal_by_source),
                "source_tokens_total": list(self.source_tokens_total),
                "valid_tokens_total": self.valid_tokens_total,
                "total_label_tokens": self.total_label_tokens,
                "fim_valid_tokens_total": self.fim_valid_tokens_total,
                "normal_valid_tokens_total": self.normal_valid_tokens_total,
                "mode_docs": dict(self.mode_docs),
            },
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        saved_ver = int(state.get("version", -1))
        if (
            saved_ver not in (1, self.STATE_VERSION)
            or state.get("pipeline_id") != self.PIPELINE_ID
        ):
            raise RuntimeError(
                "checkpoint data state is not compatible with SBSTRUCT1 online-FIM pipeline"
            )
        if (
            str(state.get("data_root")) != self.data_root
            or state.get("manifest_sha256") != self.index.manifest_sha256
        ):
            raise RuntimeError("structured dataset changed across resume")
        allow_ctx_ext = os.environ.get("LONG_TRAIN_ALLOW_CONTEXT_EXTENSION", "0") == "1"
        allow_umolt_adapt = os.environ.get("LONG_TRAIN_ALLOW_UMOLT_ADAPTATION", "0") == "1"
        saved_ws = int(state.get("world_size", 1))
        saved_rank = int(state.get("rank", 0))
        if (saved_ws != self.world_size or saved_rank != self.rank) and not (allow_ctx_ext or allow_umolt_adapt):
            raise RuntimeError(
                f"structured data DDP rank/world_size changed across resume: "
                f"saved=({saved_rank}/{saved_ws}) current=({self.rank}/{self.world_size})"
            )
        ctx_geometry_changed = (
            int(state.get("block_size", -1)) != self.block_size
            or bool(state.get("logical_continuation", False)) != self.logical_continuation
        )
        if int(state.get("block_size", -1)) != self.block_size and not allow_ctx_ext:
            raise RuntimeError("structured data block size changed across resume")
        if bool(state.get("logical_continuation", False)) != self.logical_continuation and not allow_ctx_ext:
            raise RuntimeError("structured data logical-continuation mode changed across resume")
        if ctx_geometry_changed and allow_ctx_ext and self.rank == 0:
            print(
                f"🔄 SBSTRUCT1 context extension resume: block_size={state.get('block_size')}->{self.block_size}, "
                f"logical_continuation={state.get('logical_continuation')}->{self.logical_continuation} "
                "(preserving exact group cursors & phase token counts)."
            )
        if int(state.get("data_seed", -1)) != self.data_seed:
            raise RuntimeError("structured data seed changed across resume")

        saved_sampling = str(state.get("curriculum_source_sampling", "fixed")).lower()
        if saved_sampling != self.curriculum_source_sampling:
            raise RuntimeError(
                f"structured curriculum_source_sampling changed across resume: "
                f"saved={saved_sampling!r} current={self.curriculum_source_sampling!r}"
            )

        self.train_step = int(state["train_step"])
        self.documents_consumed = int(state["documents_consumed"])
        max_phase = len(self.curriculum_boundary_fracs)
        saved_floor = max(
            int(state.get("curriculum_phase_high_water", 0)),
            int(state.get("committed_sched_phase", 0)),
        )
        saved_floor = min(max_phase, max(0, saved_floor))
        if "curriculum_progress_high_water" in state:
            saved_prog_floor = min(1.0, max(0.0, float(state["curriculum_progress_high_water"])))
        elif saved_floor > 0 and self.curriculum_boundary_fracs:
            wins = getattr(self, "_curriculum_transition_windows", None)
            if not wins:
                wins = compute_curriculum_transition_windows(
                    self.curriculum_boundary_fracs,
                    float(getattr(self, "curriculum_transition_frac", 0.0)),
                )
            saved_prog_floor = float(wins[min(saved_floor, len(wins)) - 1][1])
        else:
            saved_prog_floor = 0.0
        raw_phase = self._raw_curriculum_phase()
        raw_prog = self._raw_curriculum_progress()
        self._curriculum_phase_floor = max(saved_floor, raw_phase)
        self._curriculum_progress_floor = max(saved_prog_floor, raw_prog)
        if (raw_phase < saved_floor or raw_prog + 1e-9 < saved_prog_floor) and self.rank == 0:
            print(
                f"🔒 SBSTRUCT1 monotonic curriculum guard: preserved phase P{self._curriculum_phase()} "
                f"(progress={self._curriculum_progress_floor:.4f}, prevented rewind to "
                f"P{raw_phase}/{raw_prog:.4f} at step={self.train_step}/"
                f"curriculum_max_steps={self.curriculum_max_steps})."
            )
        if self.curriculum_source_sampling == "weighted":
            cursors = state.get("committed_group_cursors")
            phase_toks = state.get("committed_sched_phase_tokens")
            if not isinstance(cursors, list) or len(cursors) != 3:
                raise RuntimeError("weighted curriculum checkpoint missing committed_group_cursors")
            if not isinstance(phase_toks, list) or len(phase_toks) != 3:
                raise RuntimeError("weighted curriculum checkpoint missing committed_sched_phase_tokens")
            self._committed_group_cursors = [int(x) for x in cursors]
            self._committed_sched_phase = int(state.get("committed_sched_phase", self._curriculum_phase()))
            self._committed_sched_phase_tokens = [float(x) for x in phase_toks]
        else:
            self._committed_group_cursors = [0, 0, 0]
            self._committed_sched_phase = self._curriculum_phase()
            self._committed_sched_phase_tokens = [0.0, 0.0, 0.0]

        self.tokens = array.array("q", state.get("token_buffer", []))
        self.labels = array.array("q", state.get("label_buffer", []))
        self.tasks = array.array("q", state.get("task_buffer", []))
        if not (len(self.tokens) == len(self.labels) == len(self.tasks)):
            raise RuntimeError("structured pack buffers misaligned in checkpoint")

        c = state.get("counters", {})
        self.fim_docs = int(c.get("fim_docs", 0))
        self.normal_docs = int(c.get("normal_docs", 0))
        self.short_docs = int(c.get("short_docs", 0))
        self.fim_by_source = [int(x) for x in c.get("fim_by_source", [0, 0, 0])]
        self.normal_by_source = [int(x) for x in c.get("normal_by_source", [0, 0, 0])]
        self.source_tokens_total = [int(x) for x in c.get("source_tokens_total", [0, 0, 0])]
        self.valid_tokens_total = int(c.get("valid_tokens_total", 0))
        self.total_label_tokens = int(c.get("total_label_tokens", 0))
        self.fim_valid_tokens_total = int(c.get("fim_valid_tokens_total", 0))
        self.normal_valid_tokens_total = int(c.get("normal_valid_tokens_total", 0))
        self.mode_docs = Counter(c.get("mode_docs", {}))
        self._logical_batch_queue.clear()
        self._reset_prefetch()
        if self.rank == 0:
            print(
                f"✅ SBSTRUCT1 data state restored exactly | "
                f"docs={self.documents_consumed:,} sampling={self.curriculum_source_sampling} "
                f"cursors={self._committed_group_cursors} buffer={len(self.tokens):,}"
            )

    def close(self) -> None:
        if getattr(self, "_closed", True):
            return
        self._closed = True
        pending = getattr(self, "_pending", None)
        if pending is not None:
            for item in pending:
                try:
                    item[-1].cancel()
                except Exception:
                    pass
            pending.clear()
        executor = getattr(self, "_executor", None)
        index = getattr(self, "index", None)
        self._executor = None
        self.index = None
        try:
            if executor is not None:
                executor.shutdown(wait=True, cancel_futures=True)
        finally:
            if index is not None:
                index.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
