"""Fast 64K tokenizer loading, contract validation, and checkpoint signature."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Any, Mapping

from speed.sbstruct_worker import validate_tokenizer_contract

_DEFAULT_FIM_TOKENS: dict[str, str] = {
    "prefix": "<|fim_prefix|>",
    "suffix": "<|fim_suffix|>",
    "middle": "<|fim_middle|>",
}
_EXPECTED_FIM_IDS: dict[str, int] = {
    "prefix": 4,
    "middle": 5,
    "suffix": 6,
}


@dataclass(frozen=True)
class TokenizerBundle:
    """Validated fast tokenizer and its checkpoint-facing metadata."""

    tokenizer: Any
    path: Path
    sha256: str
    special_ids: dict[str, int]
    fim_token_ids: dict[str, int]
    runtime_signature: dict[str, Any]


def _sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_single_token_id(tokenizer: Any, token_text: str, name: str) -> int:
    """Resolve a token string to exactly one tokenizer id without expanding vocab."""
    ids = tokenizer.encode(token_text, add_special_tokens=False)
    if len(ids) == 1:
        return int(ids[0])

    tid = tokenizer.convert_tokens_to_ids(token_text)
    unk = getattr(tokenizer, "unk_token_id", None)
    if isinstance(tid, int) and tid >= 0 and tid != unk:
        return tid

    raise ValueError(
        f"{name}={token_text!r} is not a single existing token. "
        "Do not add new tokens in this script; use existing reserved tokens or update vocab_size/checkpoints explicitly."
    )


def _runtime_signature(
    tokenizer: Any,
    special_ids: Mapping[str, int],
    fim_token_ids: Mapping[str, int],
) -> dict[str, Any]:
    backend_hash = "unavailable"
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is not None and hasattr(backend, "to_str"):
        try:
            backend_hash = hashlib.sha256(backend.to_str().encode("utf-8")).hexdigest()
        except Exception:
            pass
    return {
        "class": type(tokenizer).__name__,
        "name_or_path": str(getattr(tokenizer, "name_or_path", "")),
        "commit_hash": getattr(tokenizer, "init_kwargs", {}).get("_commit_hash"),
        "backend_sha256": backend_hash,
        "length": int(len(tokenizer)),
        "bos_token_id": int(tokenizer.bos_token_id),
        "eos_token_id": int(tokenizer.eos_token_id),
        "fim_token_ids": {key: int(value) for key, value in fim_token_ids.items()},
        "structured_special_token_ids": {k: int(v) for k, v in special_ids.items()},
    }


def load_tokenizer(
    path: str | Path,
    *,
    vocab_size: int = 65536,
    fim_tokens: Mapping[str, str] | None = None,
    require_fast: bool = True,
) -> TokenizerBundle:
    """Load a fast tokenizer, verify SBSTRUCT1 + FIM contracts, and compute its signature."""
    if not require_fast:
        raise RuntimeError("SBSTRUCT1 production requires TOKENIZER_USE_FAST=1")

    tokenizer_path = Path(path).expanduser().resolve()

    if tokenizer_path.is_file():
        # Import PreTrainedTokenizerFast directly so loading a local tokenizer.json
        # does not pull in transformers.generation -> sklearn -> pandas (avoiding
        # numpy 2.x ABI mismatches on container images with stale pandas/sklearn).
        from transformers.tokenization_utils_fast import PreTrainedTokenizerFast

        tokenizer = PreTrainedTokenizerFast(
            tokenizer_file=str(tokenizer_path),
            pad_token="<|pad|>",
            bos_token="<|bos|>",
            eos_token="<|eos|>",
            unk_token="<|unk|>",
        )
    elif tokenizer_path.is_dir():
        tok_json = tokenizer_path / "tokenizer.json"
        if tok_json.is_file():
            from transformers.tokenization_utils_fast import PreTrainedTokenizerFast

            tokenizer = PreTrainedTokenizerFast(
                tokenizer_file=str(tok_json),
                pad_token="<|pad|>",
                bos_token="<|bos|>",
                eos_token="<|eos|>",
                unk_token="<|unk|>",
            )
        else:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(
                str(tokenizer_path),
                use_fast=True,
                local_files_only=True,
            )
    else:
        raise RuntimeError(f"Structured tokenizer path does not exist: {tokenizer_path}")

    if not bool(getattr(tokenizer, "is_fast", False)):
        raise RuntimeError("SBSTRUCT1 training requires the fast tokenizer backend")

    tokenizer.model_max_length = int(1e30)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = "<|pad|>"
    if tokenizer.bos_token is None:
        tokenizer.bos_token = "<|bos|>"
    if tokenizer.eos_token is None:
        tokenizer.eos_token = "<|eos|>"
    if tokenizer.unk_token is None:
        tokenizer.unk_token = "<|unk|>"

    special_ids = validate_tokenizer_contract(tokenizer)
    expected_vocab = int(vocab_size)
    if len(tokenizer) != expected_vocab:
        if expected_vocab == 65536:
            raise RuntimeError(
                f"Strict 64K tokenizer/model contract failed: tokenizer={len(tokenizer)} "
                f"model_vocab={expected_vocab}; expected 65536"
            )
        raise RuntimeError(
            f"Tokenizer/model vocab contract failed: tokenizer={len(tokenizer)} "
            f"model_vocab={expected_vocab}"
        )

    if tokenizer_path.is_file():
        tokenizer_sha256 = _sha256_file(tokenizer_path)
    else:
        tokenizer_sha256 = hashlib.sha256(
            tokenizer.backend_tokenizer.to_str().encode("utf-8")
        ).hexdigest()

    print(
        f"🔤 Structured tokenizer vocab={len(tokenizer)} | model vocab={expected_vocab} | "
        f"sha256={tokenizer_sha256[:16]}..."
    )

    tokens_cfg = dict(_DEFAULT_FIM_TOKENS)
    if fim_tokens is not None:
        tokens_cfg.update(fim_tokens)

    fim_token_ids = {
        "prefix": _resolve_single_token_id(tokenizer, tokens_cfg["prefix"], "FIM_PREFIX_TOKEN"),
        "suffix": _resolve_single_token_id(tokenizer, tokens_cfg["suffix"], "FIM_SUFFIX_TOKEN"),
        "middle": _resolve_single_token_id(tokenizer, tokens_cfg["middle"], "FIM_MIDDLE_TOKEN"),
    }
    for key, expected in _EXPECTED_FIM_IDS.items():
        if int(fim_token_ids[key]) != expected:
            raise RuntimeError(
                f"FIM special id drift for {key}: expected {expected}, got {fim_token_ids[key]}"
            )

    print(
        "🧩 Online semantic FIM token ids | "
        f"prefix={fim_token_ids['prefix']} middle={fim_token_ids['middle']} suffix={fim_token_ids['suffix']}"
    )

    sig = _runtime_signature(tokenizer, special_ids, fim_token_ids)
    return TokenizerBundle(
        tokenizer=tokenizer,
        path=tokenizer_path,
        sha256=tokenizer_sha256,
        special_ids={k: int(v) for k, v in special_ids.items()},
        fim_token_ids={k: int(v) for k, v in fim_token_ids.items()},
        runtime_signature=sig,
    )
