"""Tokenize documents into flat binary shards on disk (Phase 2).

Output folder layout (everything the trainer needs, nothing else):

    train_0000.bin  train_0001.bin ...   flat arrays of uint16 token ids
    val_0000.bin                          held-out documents
    meta.json                             vocab size, counts, tokenizer fingerprint, stats

Design choices (docs/DECISIONS.md D-007):
  * **uint16**: vocab < 65,536, so 2 bytes/token instead of 8 (int64): 1B tokens = 2 GB, which
    fits on a free Kaggle disk and memory-maps with zero copying.
  * **<|eos|> after every document** so sequences packed back-to-back stay separable. The model
    learns "document ended" and, later, document-aware masking can use these boundaries.
  * **Train/val split by document hash**, not by position: deterministic, needs no global
    shuffle, and the same text can never land in both sets (exact duplicates were removed
    earlier, and a duplicate would hash to the same side anyway).
  * Parallel tokenization with a bounded queue: the main process reads/cleans documents and
    writes shards while workers encode, and memory stays flat for any corpus size.
"""

from __future__ import annotations

import hashlib
import json
from collections import deque
from collections.abc import Iterable, Iterator
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from tinygpt.data.clean import doc_hash
from tinygpt.tokenizer import BPETokenizer

SHARD_DTYPE = np.uint16
MAX_VOCAB = 1 << 16


def split_of(text: str, val_permille: int) -> str:
    """'val' for ~val_permille/1000 of documents, chosen by content hash (stable & reproducible)."""
    bucket = int.from_bytes(doc_hash(text)[:4], "little") % 1000
    return "val" if bucket < val_permille else "train"


def tokenizer_fingerprint(tok: BPETokenizer) -> str:
    """Short hash of the merge list, stored in meta.json so we never train on shards made by a
    different tokenizer (a silent and catastrophic mistake)."""
    return hashlib.sha256(json.dumps(tok.merges).encode()).hexdigest()[:16]


class ShardWriter:
    """Accumulates token arrays and writes a new ``<prefix>_NNNN.bin`` every ``shard_tokens``."""

    def __init__(self, out_dir: Path, prefix: str, shard_tokens: int) -> None:
        self.out_dir, self.prefix, self.shard_tokens = out_dir, prefix, shard_tokens
        self._parts: list[np.ndarray] = []
        self._buffered = 0
        self.files: list[dict] = []
        self.total_tokens = 0

    def add(self, arr: np.ndarray) -> None:
        self._parts.append(arr)
        self._buffered += len(arr)
        while self._buffered >= self.shard_tokens:
            self._flush(self.shard_tokens)

    def _flush(self, n: int) -> None:
        data = np.concatenate(self._parts).astype(SHARD_DTYPE, copy=False)
        shard, rest = data[:n], data[n:]
        name = f"{self.prefix}_{len(self.files):04d}.bin"
        shard.tofile(self.out_dir / name)
        self.files.append({"file": name, "tokens": len(shard)})
        self.total_tokens += len(shard)
        self._parts = [rest] if len(rest) else []
        self._buffered = len(rest)

    def close(self) -> None:
        if self._buffered:
            self._flush(self._buffered)


# ---- worker side -----------------------------------------------------------------------------

_TOK: BPETokenizer | None = None
_VAL_PERMILLE = 0


def _init_worker(state: dict, val_permille: int) -> None:
    global _TOK, _VAL_PERMILLE
    _TOK = BPETokenizer.from_state(state)
    _VAL_PERMILLE = val_permille


def _encode_docs(docs: list[str]) -> tuple[np.ndarray, np.ndarray, int]:
    """Encode a batch of documents → (train_tokens, val_tokens, n_bytes)."""
    assert _TOK is not None
    eos = _TOK.eos_id
    train: list[int] = []
    val: list[int] = []
    n_bytes = 0
    for d in docs:
        n_bytes += len(d.encode("utf-8"))
        dst = val if split_of(d, _VAL_PERMILLE) == "val" else train
        # allow_special=False: a document that happens to contain "<|user|>" as plain text
        # must not inject a real special token into the training stream.
        dst.extend(_TOK.encode(d, allow_special=False))
        dst.append(eos)
    return np.asarray(train, dtype=SHARD_DTYPE), np.asarray(val, dtype=SHARD_DTYPE), n_bytes


def _batched(items: Iterable[str], size: int) -> Iterator[list[str]]:
    batch: list[str] = []
    for x in items:
        batch.append(x)
        if len(batch) >= size:
            yield batch
            batch = []
    if batch:
        yield batch


# ---- driver ----------------------------------------------------------------------------------


def build_shards(
    docs: Iterable[str],
    tokenizer: BPETokenizer,
    out_dir: str | Path,
    shard_tokens: int = 100_000_000,
    val_permille: int = 5,
    num_workers: int = 1,
    batch_docs: int = 2000,
    extra_meta: dict | None = None,
) -> dict:
    """Tokenize ``docs`` into shards under ``out_dir``; returns (and saves) the meta dict."""
    if tokenizer.vocab_size > MAX_VOCAB:
        raise ValueError(f"vocab_size {tokenizer.vocab_size} does not fit in uint16")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    writers = {
        "train": ShardWriter(out, "train", shard_tokens),
        "val": ShardWriter(out, "val", shard_tokens),
    }
    n_docs = n_bytes = 0
    state = tokenizer._state()

    def consume(result: tuple[np.ndarray, np.ndarray, int]) -> None:
        nonlocal n_bytes
        tr, va, nb = result
        if len(tr):
            writers["train"].add(tr)
        if len(va):
            writers["val"].add(va)
        n_bytes += nb

    batches = _batched(docs, batch_docs)
    if num_workers <= 1:
        _init_worker(state, val_permille)
        for batch in batches:
            n_docs += len(batch)
            consume(_encode_docs(batch))
    else:
        with Pool(num_workers, initializer=_init_worker, initargs=(state, val_permille)) as pool:
            pending: deque = deque()
            for batch in batches:
                n_docs += len(batch)
                pending.append(pool.apply_async(_encode_docs, (batch,)))
                if len(pending) >= 2 * num_workers:  # bounded: keeps RAM flat on huge corpora
                    consume(pending.popleft().get())
            while pending:
                consume(pending.popleft().get())

    for w in writers.values():
        w.close()

    n_tokens = writers["train"].total_tokens + writers["val"].total_tokens
    meta = {
        "dtype": "uint16",
        "vocab_size": tokenizer.vocab_size,
        "eos_id": tokenizer.eos_id,
        "tokenizer_fingerprint": tokenizer_fingerprint(tokenizer),
        "num_docs": n_docs,
        "num_bytes": n_bytes,
        "bytes_per_token": n_bytes / max(n_tokens, 1),
        "val_permille": val_permille,
        "train": {"tokens": writers["train"].total_tokens, "shards": writers["train"].files},
        "val": {"tokens": writers["val"].total_tokens, "shards": writers["val"].files},
        **(extra_meta or {}),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta
