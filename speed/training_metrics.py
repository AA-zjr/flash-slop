"""CPU-only helpers for structured long-train diagnostics."""

from __future__ import annotations

import json
import hashlib
import math
import os
import time
from pathlib import Path
from typing import Any


SOURCES = ("code", "web", "math")
METRIC_SCHEMA_VERSION = 2


def paired_web_holdout(train_root: str, validation_root: str) -> dict[str, Any]:
    train = Path(train_root).expanduser().resolve()
    validation = Path(validation_root).expanduser().resolve()
    if train == validation or train.parent != validation.parent:
        raise RuntimeError("validation must be the paired, disjoint sibling of the training split")
    manifest = json.loads((train.parent / "split_manifest.json").read_text(encoding="utf-8"))
    if train.name != "train" or validation.name != "validation":
        raise RuntimeError("expected train/validation subdirectories from the holdout splitter")
    for name, root in (("train", train), ("validation", validation)):
        processing = json.loads((root / "processing_report.json").read_text(encoding="utf-8"))
        checked = json.loads((root / "structured_validation_report.json").read_text(encoding="utf-8"))
        selection = processing.get("selection", {})
        if not (processing.get("complete") and checked.get("complete")
                and checked.get("full_token_check")
                and selection == checked.get("selection")
                and selection.get("subset") == name
                and selection.get("split_id") == manifest.get("split_id")
                and selection.get("source_trainpack_sha256") == manifest.get("source_trainpack_sha256")):
            raise RuntimeError(f"{name} is not part of the verified web-only holdout split")
        files = list(root.glob("*.trainpack"))
        if len(files) != 1:
            raise RuntimeError(f"expected one {name} trainpack")
        digest = hashlib.sha256()
        with files[0].open("rb") as handle:
            for block in iter(lambda: handle.read(8 << 20), b""):
                digest.update(block)
        summary = manifest["subsets"][name]
        if (digest.hexdigest() != checked.get("trainpack_sha256")
                or digest.hexdigest() != summary["trainpack_sha256"]
                or processing.get("selected_samples") != summary["records"]
                or checked.get("stored_base_tokens") != summary["base_tokens"]):
            raise RuntimeError(f"{name} trainpack no longer matches its split manifest")
    return {
        "split_id": manifest["split_id"],
        "validation_trainpack_sha256": manifest["subsets"]["validation"]["trainpack_sha256"],
        "validation_base_tokens": int(manifest["subsets"]["validation"]["base_tokens"]),
        "validation_records": int(manifest["subsets"]["validation"]["records"]),
    }


def dataset_counters(dataset: Any) -> dict[str, Any]:
    def source_counts(name: str) -> dict[str, int]:
        values = getattr(dataset, name)
        if len(values) == len(SOURCES):
            names = SOURCES
        elif len(values) == len(getattr(dataset, "source_paths", [])):
            names = [f"src{i}" for i in range(len(values))]
        else:
            raise RuntimeError(f"expected {len(SOURCES)} {name} counters, got {len(values)}")
        return dict(zip(names, (int(value) for value in values)))

    return {
        "documents_consumed": int(dataset.documents_consumed),
        "fim_docs": int(dataset.fim_docs),
        "normal_docs": int(dataset.normal_docs),
        "mode_docs": {str(key): int(value) for key, value in dataset.mode_docs.items()},
        "source_document_tokens": source_counts("source_tokens_total"),
        "fim_docs_by_source": source_counts("fim_by_source"),
        "normal_docs_by_source": source_counts("normal_by_source"),
        "valid_loss_tokens": int(dataset.valid_tokens_total),
        "fim_valid_tokens": int(dataset.fim_valid_tokens_total),
        "normal_valid_tokens": int(dataset.normal_valid_tokens_total),
    }


def dataset_step_counts(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    def delta(old: int, new: int, name: str) -> int:
        result = new - old
        if result < 0:
            raise RuntimeError(f"data counter {name} decreased: {old} -> {new}")
        return result

    result: dict[str, Any] = {}
    for key, current in after.items():
        previous = before[key]
        if isinstance(current, dict):
            result[key] = {
                name: delta(previous.get(name, 0), value, f"{key}.{name}")
                for name, value in current.items()
            }
            for name in previous.keys() - current.keys():
                if previous[name]:
                    raise RuntimeError(f"data counter {key}.{name} disappeared")
        else:
            result[key] = delta(previous, current, key)
    return result


def chunk_loss_metrics(
    valid_tokens: list[int],
    fim_tokens: list[int],
    normal_tokens: list[int],
    main_losses: list[float | None],
    mtp_losses: list[float | None],
    *,
    step_valid_tokens: int,
) -> list[dict[str, Any]]:
    n = len(valid_tokens)
    if not all(len(values) == n for values in (fim_tokens, normal_tokens, main_losses, mtp_losses)):
        raise RuntimeError("logical-chunk metric arrays have different lengths")
    if sum(valid_tokens) != step_valid_tokens:
        raise RuntimeError("logical-chunk valid-token count disagrees with optimizer step")
    result = []
    for index, (valid, fim, normal, main, mtp) in enumerate(
        zip(valid_tokens, fim_tokens, normal_tokens, main_losses, mtp_losses)
    ):
        if valid < 0 or fim < 0 or normal < 0 or fim + normal != valid:
            raise RuntimeError(f"logical chunk {index} has inconsistent token counts")
        if valid == 0:
            if main is not None or mtp is not None:
                raise RuntimeError(f"logical chunk {index} has losses but no valid tokens")
        elif main is None or mtp is None or not (math.isfinite(main) and math.isfinite(mtp)):
            raise RuntimeError(f"logical chunk {index} has missing or non-finite losses")
        result.append({
            "index": index,
            "valid_loss_tokens": valid,
            "fim_valid_tokens": fim,
            "normal_valid_tokens": normal,
            "main_loss": main,
            "mtp_loss": mtp,
        })
    return result


def write_metric(path: str, record: dict[str, Any], *, fsync_interval: int = 10) -> None:
    if fsync_interval <= 0:
        raise ValueError("metric fsync interval must be positive")
    row = dict(record)
    row.setdefault("schema_version", METRIC_SCHEMA_VERSION)
    row.setdefault("unix_time", time.time())
    row.setdefault("pid", os.getpid())
    encoded = json.dumps(row, sort_keys=True, ensure_ascii=False, allow_nan=False)
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(encoded + "\n")
        handle.flush()
        step = int(row.get("step", 0))
        if step % fsync_interval == 0 or row.get("event") in {"run_start", "resume", "graceful_stop", "run_end"}:
            os.fsync(handle.fileno())
