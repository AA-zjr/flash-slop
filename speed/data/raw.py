"""Legacy RAW_DATA_SOURCES=1 multi-source parquet/zst streaming dataset."""

from __future__ import annotations

import array
import glob as _glob
import io as _io
import json
import multiprocessing as mp
import os
import queue
import random as _random
import threading

import numpy as np
import torch
from torch.utils.data import IterableDataset

from speed.sbstruct_worker import _enc, _enc_batch

DEFAULT_RAW_SOURCES: tuple[str, ...] = (
    "/mnt/D/data/stack-v3",
    "/mnt/D/data/fineweb-edu-ms-200B/sample/350BT",
    "/mnt/D/data/raw/Nemotron-CC-Math-v1/4plus_MIND",
    "/mnt/D/data/raw/finemath/finemath-3plus",
    "/mnt/D/data/raw/pes2o/data/v3",
    "/mnt/D/data/raw/wikipedia/snapshots/master/20231101.en",
)
DEFAULT_RAW_WEIGHTS: tuple[float, ...] = (0.20, 0.45, 0.125, 0.125, 0.07, 0.03)


class LegacyMultiSourceDataset(IterableDataset):
    """Streaming parquet/jsonl.zst multi-source dataset with online FIM and 3-phase curriculum."""

    PIPELINE_ID = "RAW_MULTISOURCE_V1"

    def __init__(
        self,
        tokenizer,
        block_size,
        sources,
        weights,
        start_step=0,
        fim_enabled=False,
        fim_ratios=None,
        fim_token_ids=None,
        fim_min_tokens=512,
        fim_middle_min_frac=0.10,
        fim_middle_max_frac=0.40,
        fim_debug_samples=0,
        fim_loss_mode="middle_only",
        fim_score_eos=True,
        curriculum_enabled=False,
        curriculum_max_steps=500,
        curriculum_boundary_fracs=(0.20, 0.60),
        curriculum_weights=None,
        curriculum_fim_ratios=None,
    ):
        self.tokenizer = tokenizer
        self.block_size = int(block_size)
        self.base_weights = np.array(weights, dtype=np.float64) / sum(weights)
        self.weights = self.base_weights
        self.iterators = []
        self.source_paths = list(sources)
        self.source_epochs = [0 for _ in self.source_paths]
        self.source_items_consumed = [0 for _ in self.source_paths]
        self.shuffle_seed_offset = int(start_step)
        self.token_buffer = [array.array("q") for _ in self.source_paths]
        self.label_buffer = [array.array("q") for _ in self.source_paths]
        self.task_buffer = [array.array("q") for _ in self.source_paths]
        self._prefetch_stop: threading.Event | None = None
        self._prefetch_queues: list[queue.Queue] | None = None
        self._prefetch_threads: list[threading.Thread] = []

        self.fim_enabled = bool(fim_enabled)
        self.fim_ratios = list(fim_ratios or [0.0 for _ in sources])
        if len(self.fim_ratios) != len(sources):
            raise ValueError(
                f"fim_ratios length {len(self.fim_ratios)} must match sources length {len(sources)}"
            )
        self.fim_token_ids = fim_token_ids or {}
        self.fim_min_tokens = int(fim_min_tokens)
        self.fim_middle_min_frac = float(fim_middle_min_frac)
        self.fim_middle_max_frac = float(fim_middle_max_frac)
        self.fim_debug_samples = int(fim_debug_samples)
        self.fim_loss_mode = str(fim_loss_mode).lower()
        if self.fim_loss_mode not in ("full", "middle_only"):
            raise ValueError(f"FIM_LOSS_MODE must be full|middle_only, got {self.fim_loss_mode!r}")
        self.fim_score_eos = bool(fim_score_eos)
        self.last_batch_build_seconds = 0.0

        self.curriculum_enabled = bool(curriculum_enabled)
        self.curriculum_max_steps = max(1, int(curriculum_max_steps))
        self.curriculum_boundary_fracs = tuple(float(x) for x in curriculum_boundary_fracs)
        self.curriculum_weights = curriculum_weights
        self.curriculum_fim_ratios = curriculum_fim_ratios
        self.train_step = int(start_step)
        self._shared_train_step = mp.Value("q", int(start_step), lock=False)
        self._worker_id = 0
        self._num_workers = 1
        if self.curriculum_enabled:
            if self.curriculum_weights is None or self.curriculum_fim_ratios is None:
                raise ValueError("Curriculum enabled but weights/fim ratios were not provided")
            if len(self.curriculum_weights) != 3 or len(self.curriculum_fim_ratios) != 3:
                raise ValueError("Curriculum expects exactly 3 phases")
            self.curriculum_weights = [
                np.array(w, dtype=np.float64) / sum(w) for w in self.curriculum_weights
            ]
            self.curriculum_fim_ratios = [list(r) for r in self.curriculum_fim_ratios]
            print("📚 Curriculum enabled:")
            for pi in range(3):
                print(
                    f"   phase{pi}: weights="
                    + "/".join(f"{x:.2f}" for x in self.curriculum_weights[pi])
                    + " | fim="
                    + "/".join(f"{x:.2f}" for x in self.curriculum_fim_ratios[pi])
                )

        # Runtime counters. With multi-worker DataLoader these are worker-local;
        # optimizer-step logging uses returned valid-token counts for accurate totals.
        self.fim_docs = 0
        self.normal_docs = 0
        self.short_docs = 0
        self.fim_by_source = [0 for _ in sources]
        self.normal_by_source = [0 for _ in sources]
        self.source_tokens_total = [0 for _ in sources]
        self.valid_tokens_total = 0
        self.total_label_tokens = 0
        self.fim_valid_tokens_total = 0
        self.normal_valid_tokens_total = 0

        if self.fim_enabled:
            required = ["prefix", "suffix", "middle"]
            missing = [k for k in required if k not in self.fim_token_ids]
            if missing:
                raise ValueError(f"FIM enabled but token ids missing: {missing}")
            print(
                "🧩 FIM enabled | ratios="
                + ", ".join(f"src{i}:{r:.2f}" for i, r in enumerate(self.fim_ratios))
                + f" | min_tokens={self.fim_min_tokens} | middle_frac=[{self.fim_middle_min_frac:.2f}, {self.fim_middle_max_frac:.2f}]"
                + f" | loss_mode={self.fim_loss_mode} | score_eos={self.fim_score_eos}"
            )
        else:
            print("🧩 FIM disabled; dataset uses standard causal chunks.")

        print(
            f"📦 Data packing enabled: documents are BOS/EOS-delimited and packed into exact "
            f"{self.block_size}-token chunks; low LossTokRatio means label masking, not padding."
        )

        for source_idx, path in enumerate(self.source_paths):
            print(f"🔗 Connecting to source: {path}")
            try:
                self.iterators.append(self._make_source_iterator(source_idx))
            except Exception as e:
                print(f"❌ Failed to load {path}: {e}")
                raise e

    def _source_seed(self, source_idx, worker_id=0):
        return (
            42
            + int(self.shuffle_seed_offset)
            + int(source_idx) * 1009
            + int(worker_id) * 1000003
            + int(self.source_epochs[source_idx]) * max(1, int(getattr(self, "_num_workers", 1)))
        )

    def _make_source_iterator(
        self, source_idx, skip_items=0, worker_id=0, num_workers=1, seed_override=None
    ):
        path = self.source_paths[source_idx]
        zst_files = sorted(_glob.glob(os.path.join(path, "*.zst")))
        if zst_files:
            return self._make_zst_iterator(
                zst_files,
                source_idx,
                skip_items=skip_items,
                worker_id=worker_id,
                num_workers=num_workers,
                seed_override=seed_override,
            )

        from datasets import load_dataset

        ds = load_dataset(
            "parquet",
            data_files={"train": f"{path}/*.parquet"},
            split="train",
            streaming=True,
        )
        num_workers = max(1, int(num_workers))
        worker_id = int(worker_id)
        if num_workers > 1:
            ds = ds.shard(num_shards=num_workers, index=worker_id)
        seed = (
            self._source_seed(source_idx, worker_id=worker_id)
            if seed_override is None
            else int(seed_override)
        )
        ds = ds.shuffle(seed=seed, buffer_size=8192)
        skip_items = int(skip_items)
        if skip_items > 0:
            ds = ds.skip(skip_items)
        return iter(ds)

    def _make_zst_iterator(
        self, zst_files, source_idx, skip_items=0, worker_id=0, num_workers=1, seed_override=None
    ):
        import zstandard as _zstd

        num_workers = max(1, int(num_workers))
        worker_id = int(worker_id)
        files = list(zst_files)
        if num_workers > 1:
            files = files[worker_id::num_workers]
        seed = (
            self._source_seed(source_idx, worker_id=worker_id)
            if seed_override is None
            else int(seed_override)
        )
        _random.Random(seed).shuffle(files)
        skipped = 0
        for zst_path in files:
            with open(zst_path, "rb") as handle:
                text_stream = _io.TextIOWrapper(
                    _zstd.ZstdDecompressor().stream_reader(handle),
                    encoding="utf-8",
                    errors="replace",
                )
                for line in text_stream:
                    line = line.strip()
                    if not line:
                        continue
                    if skipped < skip_items:
                        skipped += 1
                        continue
                    try:
                        item = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(item, dict):
                        continue
                    yield item

    @property
    def documents_consumed(self):
        return int(self.fim_docs) + int(self.normal_docs)

    @property
    def mode_docs(self):
        return {0: int(self.normal_docs), 1: int(self.fim_docs)}

    def _stop_source_prefetchers(self):
        stop = getattr(self, "_prefetch_stop", None)
        if stop is not None:
            stop.set()
        queues = getattr(self, "_prefetch_queues", None)
        if queues:
            for q in queues:
                while True:
                    try:
                        q.get_nowait()
                    except queue.Empty:
                        break
        for thread in getattr(self, "_prefetch_threads", []):
            if thread.is_alive():
                thread.join(timeout=2.0)
        self._prefetch_stop = None
        self._prefetch_queues = None
        self._prefetch_threads = []

    def _start_source_prefetchers(self):
        self._stop_source_prefetchers()
        stop = threading.Event()
        queues: list[queue.Queue] = [queue.Queue(maxsize=32) for _ in self.source_paths]
        threads: list[threading.Thread] = []

        def _worker(src_idx: int, it_obj, start_epoch: int, out_q: queue.Queue):
            local_it = it_obj
            local_epoch = int(start_epoch)
            batch_texts: list[str] = []
            batch_slots: list[str] = []

            def _put_event(ev):
                while not stop.is_set():
                    try:
                        out_q.put(ev, timeout=0.1)
                        return True
                    except queue.Full:
                        continue
                return False

            def _flush():
                nonlocal batch_texts, batch_slots
                if not batch_slots:
                    return True
                enc_list = _enc_batch(self.tokenizer, batch_texts) if batch_texts else []
                enc_i = 0
                for kind in batch_slots:
                    if kind == "EMPTY":
                        if not _put_event(("EMPTY", None)):
                            return False
                    else:
                        if not _put_event(("ITEM", enc_list[enc_i])):
                            return False
                        enc_i += 1
                batch_texts = []
                batch_slots = []
                return True

            while not stop.is_set():
                try:
                    item = next(local_it)
                except StopIteration:
                    if not _flush():
                        return
                    if not _put_event(("EXHAUSTED", None)):
                        return
                    local_epoch += 1
                    # Build next-epoch iterator using deterministic epoch seed without
                    # mutating main-thread self.source_epochs ahead of consumption.
                    seed_override = (
                        42
                        + int(self.shuffle_seed_offset)
                        + int(src_idx) * 1009
                        + int(local_epoch)
                    )
                    local_it = self._make_source_iterator(
                        src_idx,
                        skip_items=0,
                        worker_id=0,
                        num_workers=1,
                        seed_override=seed_override,
                    )
                    continue
                except Exception as exc:
                    _put_event(("ERROR", exc))
                    return
                text = item.get("text", item.get("content", ""))
                if not text:
                    batch_slots.append("EMPTY")
                else:
                    batch_slots.append("ITEM")
                    batch_texts.append(text)
                if len(batch_slots) >= 8 or out_q.empty():
                    if not _flush():
                        return

        for src_idx in range(len(self.source_paths)):
            t = threading.Thread(
                target=_worker,
                args=(src_idx, self.iterators[src_idx], self.source_epochs[src_idx], queues[src_idx]),
                name=f"rawsrc-{src_idx}",
                daemon=True,
            )
            t.start()
            threads.append(t)
        self._prefetch_stop = stop
        self._prefetch_queues = queues
        self._prefetch_threads = threads

    def close(self):
        self._stop_source_prefetchers()
        self.iterators = []

    def __del__(self):
        try:
            self._stop_source_prefetchers()
        except Exception:
            pass

    def state_dict(self):
        return {
            "version": 1,
            "source_paths": list(self.source_paths),
            "train_step": int(self.current_train_step()),
            "dataloader_num_workers": int(getattr(self, "_main_dataloader_num_workers", 0)),
            "exact_stream_state": int(getattr(self, "_main_dataloader_num_workers", 0)) <= 0,
            "source_epochs": [int(x) for x in self.source_epochs],
            "source_items_consumed": [int(x) for x in self.source_items_consumed],
            "shuffle_seed_offset": int(self.shuffle_seed_offset),
            "token_buffer": [list(x) for x in self.token_buffer],
            "label_buffer": [list(x) for x in self.label_buffer],
            "task_buffer": [list(x) for x in self.task_buffer],
            "fim_debug_samples": int(self.fim_debug_samples),
            "counters": {
                "fim_docs": int(self.fim_docs),
                "normal_docs": int(self.normal_docs),
                "short_docs": int(self.short_docs),
                "fim_by_source": [int(x) for x in self.fim_by_source],
                "normal_by_source": [int(x) for x in self.normal_by_source],
                "source_tokens_total": [int(x) for x in self.source_tokens_total],
                "valid_tokens_total": int(self.valid_tokens_total),
                "total_label_tokens": int(self.total_label_tokens),
                "fim_valid_tokens_total": int(self.fim_valid_tokens_total),
                "normal_valid_tokens_total": int(self.normal_valid_tokens_total),
            },
        }

    def load_state_dict(self, state):
        if not isinstance(state, dict):
            raise RuntimeError("Dataset state must be a dict")
        saved_paths = state.get("source_paths")
        if saved_paths is not None and list(saved_paths) != self.source_paths:
            raise RuntimeError(
                "Checkpoint data sources do not match current data sources; exact resume would be invalid."
            )
        if not bool(state.get("exact_stream_state", True)):
            print(
                "⚠️ Dataset checkpoint was saved with multi-worker loading; "
                "model/optimizer resume is exact, but stream position is approximate."
            )

        n_sources = len(self.source_paths)

        def require_list(name, default):
            values = list(state.get(name, default))
            if len(values) != n_sources:
                raise RuntimeError(f"Dataset state {name} length {len(values)} != {n_sources}")
            return values

        self._stop_source_prefetchers()
        self.set_train_step(int(state.get("train_step", self.train_step)))
        self.shuffle_seed_offset = int(state.get("shuffle_seed_offset", self.shuffle_seed_offset))
        self.source_epochs = [int(x) for x in require_list("source_epochs", self.source_epochs)]
        self.source_items_consumed = [
            int(x) for x in require_list("source_items_consumed", self.source_items_consumed)
        ]
        self.token_buffer = [
            array.array("q", x) for x in require_list("token_buffer", self.token_buffer)
        ]
        self.label_buffer = [
            array.array("q", x) for x in require_list("label_buffer", self.label_buffer)
        ]
        self.task_buffer = [
            array.array("q", x) for x in require_list("task_buffer", self.task_buffer)
        ]
        self.fim_debug_samples = int(state.get("fim_debug_samples", self.fim_debug_samples))

        counters = state.get("counters", {})
        self.fim_docs = int(counters.get("fim_docs", self.fim_docs))
        self.normal_docs = int(counters.get("normal_docs", self.normal_docs))
        self.short_docs = int(counters.get("short_docs", self.short_docs))
        self.fim_by_source = [
            int(x)
            for x in require_list("fim_by_source", counters.get("fim_by_source", self.fim_by_source))
        ]
        self.normal_by_source = [
            int(x)
            for x in require_list(
                "normal_by_source", counters.get("normal_by_source", self.normal_by_source)
            )
        ]
        self.source_tokens_total = [
            int(x)
            for x in require_list(
                "source_tokens_total",
                counters.get("source_tokens_total", self.source_tokens_total),
            )
        ]
        self.valid_tokens_total = int(counters.get("valid_tokens_total", self.valid_tokens_total))
        self.total_label_tokens = int(counters.get("total_label_tokens", self.total_label_tokens))
        self.fim_valid_tokens_total = int(
            counters.get("fim_valid_tokens_total", self.fim_valid_tokens_total)
        )
        self.normal_valid_tokens_total = int(
            counters.get("normal_valid_tokens_total", self.normal_valid_tokens_total)
        )

        self.iterators = [
            self._make_source_iterator(source_idx, skip_items=self.source_items_consumed[source_idx])
            for source_idx in range(n_sources)
        ]
        print(
            "Dataset resume state restored | "
            + ", ".join(
                f"src{i}:epoch={self.source_epochs[i]},skip={self.source_items_consumed[i]},buf={len(self.token_buffer[i])}"
                for i in range(n_sources)
            )
        )

    def current_train_step(self):
        shared = getattr(self, "_shared_train_step", None)
        if shared is not None:
            try:
                return int(shared.value)
            except Exception:
                pass
        return int(self.train_step)

    def set_train_step(self, step):
        step = int(step)
        self.train_step = step
        shared = getattr(self, "_shared_train_step", None)
        if shared is not None:
            try:
                shared.value = step
            except Exception:
                pass

    def _curriculum_phase(self):
        if not self.curriculum_enabled:
            return -1
        b0 = int(self.curriculum_max_steps * self.curriculum_boundary_fracs[0])
        b1 = int(self.curriculum_max_steps * self.curriculum_boundary_fracs[1])
        step = self.current_train_step()
        if step < b0:
            return 0
        if step < b1:
            return 1
        return 2

    def current_weights_and_fim_ratios(self):
        phase = self._curriculum_phase()
        if phase < 0:
            return self.base_weights, self.fim_ratios, phase
        return self.curriculum_weights[phase], self.curriculum_fim_ratios[phase], phase

    def curriculum_status_string(self):
        weights, fim_ratios, phase = self.current_weights_and_fim_ratios()
        if phase < 0:
            return "CurrP off"
        w = "/".join(f"{x:.2f}" for x in weights)
        f = "/".join(f"{x:.2f}" for x in fim_ratios)
        return f"CurrP {phase} | W {w} | FIMR {f}"

    def source_token_mix_string(self):
        total = sum(self.source_tokens_total)
        if total <= 0:
            return "TokMix n/a"
        mix = "/".join(f"{x / total:.2f}" for x in self.source_tokens_total)
        counts = "/".join(str(int(x)) for x in self.source_tokens_total)
        return f"TokMix {mix} | TokCnt {counts}"

    def _normal_sequence_and_labels(self, enc):
        seq = [self.tokenizer.bos_token_id] + enc + [self.tokenizer.eos_token_id]
        # Mask BOS so packed documents do not supervise EOS_docA -> BOS_docB.
        labels = [-1] + list(enc) + [self.tokenizer.eos_token_id]
        self.normal_docs += 1
        return seq, labels, 0

    def _fallback_normal(self, source_idx, enc):
        self.normal_by_source[source_idx] += 1
        return self._normal_sequence_and_labels(enc)

    def _maybe_make_fim_sequence_and_labels(self, source_idx, enc):
        _, current_fim_ratios, _ = self.current_weights_and_fim_ratios()
        ratio = current_fim_ratios[source_idx] if self.fim_enabled else 0.0
        if ratio <= 0.0 or np.random.random() >= ratio:
            return self._fallback_normal(source_idx, enc)

        n_orig = len(enc)
        if n_orig < self.fim_min_tokens:
            self.short_docs += 1
            return self._fallback_normal(source_idx, enc)

        max_content_len = max(16, self.block_size - 4)
        if n_orig > max_content_len:
            start_win = np.random.randint(0, n_orig - max_content_len + 1)
            content = enc[start_win : start_win + max_content_len]
        else:
            content = enc

        n = len(content)
        if n < max(self.fim_min_tokens, 8):
            self.short_docs += 1
            return self._fallback_normal(source_idx, enc)

        max_mid = min(n - 2, max(8, int(n * self.fim_middle_max_frac)))
        min_mid = min(max_mid, max(8, int(n * self.fim_middle_min_frac)))
        if max_mid < 1 or n - min_mid <= 1:
            self.short_docs += 1
            return self._fallback_normal(source_idx, enc)

        middle_len = int(np.random.randint(min_mid, max_mid + 1))
        if n - middle_len <= 1:
            self.short_docs += 1
            return self._fallback_normal(source_idx, enc)

        start = int(np.random.randint(1, n - middle_len))
        prefix = content[:start]
        middle = content[start : start + middle_len]
        suffix = content[start + middle_len :]

        prompt = (
            [self.tokenizer.bos_token_id, self.fim_token_ids["prefix"]]
            + prefix
            + [self.fim_token_ids["suffix"]]
            + suffix
            + [self.fim_token_ids["middle"]]
        )
        target = middle + [self.tokenizer.eos_token_id]
        seq = prompt + target

        if self.fim_loss_mode == "middle_only":
            labels = [-1] * len(prompt) + list(target)
            if not self.fim_score_eos:
                labels[-1] = -1
        else:
            labels = list(seq)

        assert len(seq) == len(labels), "Internal FIM label alignment bug"

        self.fim_docs += 1
        self.fim_by_source[source_idx] += 1

        if self.fim_debug_samples > 0:
            self.fim_debug_samples -= 1
            valid = sum(1 for x in labels[1:] if x != -1)
            total = max(1, len(labels) - 1)
            print("\n🔎 FIM decoded sample preview:")
            print(
                f"   loss_mode={self.fim_loss_mode} | valid_labels={valid}/{total} ({valid/total:.1%}) "
                f"| prefix={len(prefix)} suffix={len(suffix)} middle={len(middle)}"
            )
            print(
                self.tokenizer.decode(seq[: min(len(seq), 768)], skip_special_tokens=False)[:2000]
            )
            print("🔎 End FIM sample preview\n")

        return seq, labels, 1

    def __iter__(self):
        worker_info = torch.utils.data.get_worker_info()
        if worker_info is not None:
            self._worker_id = int(worker_info.id)
            self._num_workers = int(worker_info.num_workers)
            worker_seed = (
                12345 + int(self.shuffle_seed_offset) * 9973 + self._worker_id * 1000003
            ) % (2**32)
            np.random.seed(worker_seed)
            self.source_epochs = [0 for _ in self.source_paths]
            self.source_items_consumed = [0 for _ in self.source_paths]
            self.token_buffer = [array.array("q") for _ in self.source_paths]
            self.label_buffer = [array.array("q") for _ in self.source_paths]
            self.task_buffer = [array.array("q") for _ in self.source_paths]
            self.iterators = [
                self._make_source_iterator(
                    source_idx,
                    worker_id=self._worker_id,
                    num_workers=self._num_workers,
                )
                for source_idx in range(len(self.source_paths))
            ]
            use_prefetch = False
        else:
            self._worker_id = 0
            self._num_workers = 1
            self._start_source_prefetchers()
            use_prefetch = True

        bs = self.block_size
        while True:
            current_weights, _, _ = self.current_weights_and_fim_ratios()
            idx = int(np.random.choice(len(self.source_paths), p=current_weights))
            if use_prefetch:
                assert self._prefetch_queues is not None
                ev_kind, ev_payload = self._prefetch_queues[idx].get()
                if ev_kind == "ERROR":
                    raise ev_payload
                if ev_kind == "EXHAUSTED":
                    print(f"⚠️ Source {self.source_paths[idx]} exhausted. Auto-reloading...")
                    self.source_epochs[idx] += 1
                    self.source_items_consumed[idx] = 0
                    continue
                self.source_items_consumed[idx] += 1
                if ev_kind == "EMPTY":
                    continue
                enc = ev_payload
            else:
                try:
                    item = next(self.iterators[idx])
                except StopIteration:
                    print(f"⚠️ Source {self.source_paths[idx]} exhausted. Auto-reloading...")
                    self.source_epochs[idx] += 1
                    self.source_items_consumed[idx] = 0
                    self.iterators[idx] = self._make_source_iterator(
                        idx,
                        worker_id=getattr(self, "_worker_id", 0),
                        num_workers=getattr(self, "_num_workers", 1),
                    )
                    continue
                self.source_items_consumed[idx] += 1
                text = item.get("text", item.get("content", ""))
                if not text:
                    continue
                enc = _enc(self.tokenizer, text)

            token_ids, label_ids, task_id = self._maybe_make_fim_sequence_and_labels(idx, enc)
            if label_ids:
                label_ids[0] = -1
            self.source_tokens_total[idx] += len(token_ids)

            self.token_buffer[idx].extend(token_ids)
            self.label_buffer[idx].extend(label_ids)
            self.task_buffer[idx].extend(array.array("q", [task_id]) * len(token_ids))

            while len(self.token_buffer[idx]) >= bs + 1:
                x = torch.frombuffer(memoryview(self.token_buffer[idx])[:bs], dtype=torch.long).clone()
                y = torch.frombuffer(
                    memoryview(self.label_buffer[idx])[1 : bs + 1], dtype=torch.long
                ).clone()
                t_np = np.frombuffer(memoryview(self.task_buffer[idx])[1 : bs + 1], dtype=np.int64)
                y_np = y.numpy()
                valid_mask = y_np != -1
                valid_n = int(valid_mask.sum())
                fim_n = int((valid_mask & (t_np == 1)).sum())
                normal_n = valid_n - fim_n
                del self.token_buffer[idx][: bs + 1]
                del self.label_buffer[idx][: bs + 1]
                del self.task_buffer[idx][: bs + 1]

                valid_count = torch.tensor(valid_n, dtype=torch.long)
                fim_valid_count = torch.tensor(fim_n, dtype=torch.long)
                normal_valid_count = torch.tensor(normal_n, dtype=torch.long)

                self.valid_tokens_total += valid_n
                self.total_label_tokens += int(y.numel())
                self.fim_valid_tokens_total += fim_n
                self.normal_valid_tokens_total += normal_n

                yield x, y, valid_count, fim_valid_count, normal_valid_count
