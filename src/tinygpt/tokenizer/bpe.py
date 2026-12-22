"""Byte-level BPE tokenizer, written from scratch (no tiktoken / sentencepiece / HF tokenizers).

Pipeline
--------
    text ──split on special tokens──▶ plain segments
         ──regex pre-tokenizer──────▶ "chunks" (words, numbers, punctuation, whitespace runs)
         ──UTF-8 bytes ─────────────▶ ids 0..255
         ──apply learned merges─────▶ ids 256..(256+n_merges-1)

Why byte-level (GPT-2, Radford et al. 2019): the base alphabet is the 256 byte values, so *any*
string is representable. There is no <unk> token, and emoji / rare scripts just cost more tokens.

Why a regex pre-tokenizer: merges never cross chunk boundaries, so "dog." and "dog!" share the
token for "dog", and merges cannot glue a word to the following space-then-word. The pattern is a
GPT-2/GPT-4-style one rewritten for Python's stdlib ``re`` (which lacks ``\\p{L}``):
letters ≈ ``[^\\W\\d_]``, digits ≈ ``\\d`` (grouped in threes, as in GPT-4, so numbers tokenize
consistently).

Id layout (this is what the model's embedding table indexes):
    0..255                      raw bytes
    256..256+n_merges-1         merged tokens, in the order they were learned
    256+n_merges..vocab_size-1  special tokens (<|bos|>, <|user|>, ...)
``vocab_size`` is chosen as a multiple of 64 so the embedding / LM-head matmuls have tensor-core
and GPU friendly shapes (see docs/DECISIONS.md D-006).

Speed
-----
Training (Sennrich et al. 2016 BPE, made fast):
  * count *unique* pre-token chunks once (natural text repeats words a lot); BPE then runs on the
    unique-word table with frequencies, never on the raw corpus;
  * keep pair counts incrementally: a merge only touches words that contain the merged pair
    (inverted index ``where``), and the best pair comes from a lazy max-heap.
Encoding: merge-rank lookup (apply the lowest-rank pair first) plus a per-chunk cache, since a
few thousand distinct chunks make up most of any text.
"""

from __future__ import annotations

import heapq
import itertools
import json
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from multiprocessing import Pool
from pathlib import Path

# GPT-4-style pre-tokenizer built on stdlib ``re``. Alternatives, in order of priority:
#   contractions | optional-space + letters | 1-3 digits | optional-space + symbols/underscore |
#   newlines (with preceding blanks) | trailing-whitespace-before-word | any whitespace.
PRETOKEN_PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"| ?[^\W\d_]+"
    r"|\d{1,3}"
    r"| ?(?:[^\s\w]|_)+"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)

# Chat roles + tool calling. Order = id order (after the merges).
SPECIAL_TOKENS: tuple[str, ...] = (
    "<|bos|>",
    "<|eos|>",
    "<|pad|>",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
    "<|tool_call|>",
    "<|tool_result|>",
    "<|end|>",
)

NUM_BYTES = 256
_CACHE_LIMIT = 500_000  # distinct chunks kept in the encode cache before it is reset


# --------------------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------------------


def _merge_pair(ids: Sequence[int], pair: tuple[int, int], new_id: int) -> list[int]:
    """Replace every non-overlapping, left-to-right occurrence of ``pair`` by ``new_id``."""
    a, b = pair
    out: list[int] = []
    i, n = 0, len(ids)
    while i < n:
        if i < n - 1 and ids[i] == a and ids[i + 1] == b:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


def train_bpe(word_counts: Mapping[bytes, int], num_merges: int) -> list[tuple[int, int]]:
    """Learn ``num_merges`` merges from a {chunk-bytes: frequency} table.

    Returns merges in learning order; merge k creates token id ``256 + k``.
    Ties are broken by the smallest (left, right) id pair, so training is deterministic.
    """
    words = [list(w) for w in word_counts]
    freqs = list(word_counts.values())

    pair_counts: dict[tuple[int, int], int] = defaultdict(int)
    where: dict[tuple[int, int], set[int]] = defaultdict(set)  # pair -> indices of words with it
    for i, w in enumerate(words):
        for p in itertools.pairwise(w):
            pair_counts[p] += freqs[i]
            where[p].add(i)

    # Lazy max-heap of (-count, pair). Entries go stale when counts change; instead of updating
    # them in place we push a fresh entry and skip stale ones when popped.
    heap = [(-c, p) for p, c in pair_counts.items()]
    heapq.heapify(heap)

    merges: list[tuple[int, int]] = []
    while len(merges) < num_merges and heap:
        neg_count, pair = heapq.heappop(heap)
        if pair_counts.get(pair, 0) != -neg_count:
            continue  # stale entry (the count changed or hit zero since it was pushed)

        new_id = NUM_BYTES + len(merges)
        merges.append(pair)
        changed: set[tuple[int, int]] = set()

        for i in where.pop(pair):  # only words that (may) contain the pair
            w = words[i]
            new_w = _merge_pair(w, pair, new_id)
            if len(new_w) == len(w):
                continue  # index entry was stale: this word no longer contains the pair
            f = freqs[i]
            for p in itertools.pairwise(w):  # remove this word's old pairs...
                pair_counts[p] -= f
                changed.add(p)
            for p in itertools.pairwise(new_w):  # ...and add its new pairs
                pair_counts[p] += f
                where[p].add(i)
                changed.add(p)
            words[i] = new_w

        for p in changed:
            c = pair_counts[p]
            if c > 0:
                heapq.heappush(heap, (-c, p))
            else:
                del pair_counts[p]  # keep the dict small
    return merges


def _split_special(text: str, specials_re: re.Pattern[str] | None) -> list[tuple[str, bool]]:
    """Split text into (segment, is_special) pieces."""
    if specials_re is None or not text:
        return [(text, False)] if text else []
    out: list[tuple[str, bool]] = []
    pos = 0
    for m in specials_re.finditer(text):
        if m.start() > pos:
            out.append((text[pos : m.start()], False))
        out.append((m.group(0), True))
        pos = m.end()
    if pos < len(text):
        out.append((text[pos:], False))
    return out


# --------------------------------------------------------------------------------------
# Tokenizer
# --------------------------------------------------------------------------------------


class BPETokenizer:
    """Encode/decode with a trained merge list. Create via :meth:`train` or :meth:`load`."""

    def __init__(
        self,
        merges: Sequence[tuple[int, int]],
        special_tokens: Sequence[str] = SPECIAL_TOKENS,
        pattern: str = PRETOKEN_PATTERN,
    ) -> None:
        self.merges = [tuple(m) for m in merges]
        self.special_tokens = tuple(special_tokens)
        self.pattern = pattern
        self._pat = re.compile(pattern)

        # id -> bytes, built by concatenating the two parts of every merge.
        self.vocab: list[bytes] = [bytes([i]) for i in range(NUM_BYTES)]
        for a, b in self.merges:
            self.vocab.append(self.vocab[a] + self.vocab[b])
        self.special_to_id = {tok: len(self.vocab) + i for i, tok in enumerate(self.special_tokens)}
        self.id_to_special = {i: t for t, i in self.special_to_id.items()}

        self._ranks = {pair: rank for rank, pair in enumerate(self.merges)}
        self._specials_re = (
            re.compile("(" + "|".join(re.escape(t) for t in self.special_tokens) + ")")
            if self.special_tokens
            else None
        )
        self._cache: dict[bytes, tuple[int, ...]] = {}

    # ---- sizes / special ids -------------------------------------------------------
    @property
    def vocab_size(self) -> int:
        return len(self.vocab) + len(self.special_tokens)

    def token_id(self, special: str) -> int:
        return self.special_to_id[special]

    @property
    def bos_id(self) -> int:
        return self.special_to_id["<|bos|>"]

    @property
    def eos_id(self) -> int:
        return self.special_to_id["<|eos|>"]

    @property
    def pad_id(self) -> int:
        return self.special_to_id["<|pad|>"]

    # ---- training ------------------------------------------------------------------
    @classmethod
    def train(
        cls,
        texts: Iterable[str],
        vocab_size: int,
        special_tokens: Sequence[str] = SPECIAL_TOKENS,
        pattern: str = PRETOKEN_PATTERN,
    ) -> BPETokenizer:
        num_merges = vocab_size - NUM_BYTES - len(special_tokens)
        if num_merges < 0:
            raise ValueError(
                f"vocab_size={vocab_size} is too small: need >= {NUM_BYTES + len(special_tokens)}"
            )
        pat = re.compile(pattern)
        specials_re = (
            re.compile("(" + "|".join(re.escape(t) for t in special_tokens) + ")")
            if special_tokens
            else None
        )
        chunk_counts: Counter[str] = Counter()
        for text in texts:
            for segment, is_special in _split_special(text, specials_re):
                if not is_special:  # special-token text must never be merged into other tokens
                    chunk_counts.update(pat.findall(segment))
        word_counts = {c.encode("utf-8"): n for c, n in chunk_counts.items()}
        merges = train_bpe(word_counts, num_merges)
        return cls(merges, special_tokens, pattern)

    # ---- encode / decode -----------------------------------------------------------
    def _encode_chunk(self, chunk: bytes) -> tuple[int, ...]:
        cached = self._cache.get(chunk)
        if cached is not None:
            return cached
        ids = list(chunk)
        ranks = self._ranks
        while len(ids) > 1:
            # Applying the lowest-rank (earliest-learned) mergeable pair first reproduces the
            # exact order merges were learned in, which is what makes encoding match training.
            best_rank = None
            best_pair = None
            for p in itertools.pairwise(ids):
                r = ranks.get(p)
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank, best_pair = r, p
            if best_pair is None:
                break
            ids = _merge_pair(ids, best_pair, NUM_BYTES + best_rank)
        result = tuple(ids)
        if len(self._cache) >= _CACHE_LIMIT:
            self._cache.clear()
        self._cache[chunk] = result
        return result

    def encode(self, text: str, allow_special: bool = True) -> list[int]:
        """Text -> ids. With ``allow_special`` the literal text ``<|user|>`` becomes the single
        special id; otherwise it is encoded like ordinary text (safe for untrusted input)."""
        out: list[int] = []
        specials_re = self._specials_re if allow_special else None
        for segment, is_special in _split_special(text, specials_re):
            if is_special:
                out.append(self.special_to_id[segment])
            else:
                for chunk in self._pat.findall(segment):
                    out.extend(self._encode_chunk(chunk.encode("utf-8")))
        return out

    def decode_bytes(self, ids: Iterable[int]) -> bytes:
        parts = []
        for i in ids:
            if i < len(self.vocab):
                parts.append(self.vocab[i])
            elif i in self.id_to_special:
                parts.append(self.id_to_special[i].encode("utf-8"))
            else:
                raise ValueError(f"token id {i} out of range (vocab_size={self.vocab_size})")
        return b"".join(parts)

    def decode(self, ids: Iterable[int]) -> str:
        # A prefix of a multi-byte character can end a generation; 'replace' keeps it printable.
        return self.decode_bytes(ids).decode("utf-8", errors="replace")

    def encode_batch(self, texts: Sequence[str], num_workers: int = 1) -> list[list[int]]:
        """Encode many texts, optionally in parallel processes (each has its own cache)."""
        if num_workers <= 1 or len(texts) < 2:
            return [self.encode(t) for t in texts]
        with Pool(num_workers, initializer=_init_worker, initargs=(self._state(),)) as pool:
            return pool.map(
                _encode_worker, texts, chunksize=max(1, len(texts) // (num_workers * 4))
            )

    # ---- persistence ---------------------------------------------------------------
    def _state(self) -> dict:
        return {
            "version": 1,
            "pattern": self.pattern,
            "special_tokens": list(self.special_tokens),
            "merges": [list(m) for m in self.merges],
        }

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self._state()), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> BPETokenizer:
        return cls.from_state(json.loads(Path(path).read_text(encoding="utf-8")))

    @classmethod
    def from_state(cls, state: dict) -> BPETokenizer:
        return cls([tuple(m) for m in state["merges"]], state["special_tokens"], state["pattern"])


# Worker-process plumbing for encode_batch (must be module-level so it can be pickled on Windows).
_WORKER_TOKENIZER: BPETokenizer | None = None


def _init_worker(state: dict) -> None:
    global _WORKER_TOKENIZER
    _WORKER_TOKENIZER = BPETokenizer.from_state(state)


def _encode_worker(text: str) -> list[int]:
    assert _WORKER_TOKENIZER is not None
    return _WORKER_TOKENIZER.encode(text)
