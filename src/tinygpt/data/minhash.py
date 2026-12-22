"""Near-duplicate detection with MinHash + LSH, written from scratch (Phase 2).

Idea (Broder, 1997): two documents are "near duplicates" if the Jaccard similarity of their
shingle sets (overlapping word n-grams) is high. Comparing all pairs is O(N²), so:

  1. **MinHash**: compress each document's shingle set into a short signature of ``num_perm``
     numbers. For a random hash function h, P[min h(A) == min h(B)] = Jaccard(A, B), so the
     fraction of agreeing signature slots estimates the similarity.
  2. **LSH banding**: split the signature into ``bands`` bands of ``rows`` slots. Two documents
     become candidates if they agree on ALL slots of at least one band. A pair with similarity s
     is caught with probability 1 - (1 - s^rows)^bands: an S-curve whose threshold is about
     (1/bands)^(1/rows). Defaults (16 bands × 8 rows) give a threshold near 0.71.

Streaming variant: documents are processed in order and a document is dropped if it collides
with an *earlier kept* one, so the first copy survives. Memory is ~``bands`` set entries per
kept document (≈ 1 KB/doc in Python), fine for ~1M documents on a laptop.

Stable hashing: Python's built-in ``hash`` changes between runs, so shingles are hashed with
CRC32, then mixed by ``num_perm`` universal hash functions h(x) = (a·x + b) mod p.
"""

from __future__ import annotations

import re
import zlib

import numpy as np

_PRIME = 4_294_967_311  # smallest prime > 2**32; a < 2**31 keeps a·x below 2**63 (no overflow)
_WORD = re.compile(r"\w+")


def shingles(text: str, n: int = 5) -> set[int]:
    """Hash of every overlapping word n-gram (a short document gives a single shingle)."""
    words = _WORD.findall(text.lower())
    if len(words) <= n:
        grams = [" ".join(words)]
    else:
        grams = [" ".join(words[i : i + n]) for i in range(len(words) - n + 1)]
    return {zlib.crc32(g.encode("utf-8")) for g in grams}


class MinHasher:
    def __init__(self, num_perm: int = 128, shingle_size: int = 5, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        self.num_perm = num_perm
        self.shingle_size = shingle_size
        self._a = rng.integers(1, 1 << 31, size=num_perm, dtype=np.uint64)
        self._b = rng.integers(0, 1 << 31, size=num_perm, dtype=np.uint64)

    def signature(self, text: str) -> np.ndarray:
        """uint64 array of length ``num_perm``: the minimum hash value per permutation."""
        x = np.fromiter(shingles(text, self.shingle_size), dtype=np.uint64)
        # (num_shingles, 1) × (num_perm,) → (num_shingles, num_perm), then min over shingles
        hashed = (x[:, None] * self._a[None, :] + self._b[None, :]) % np.uint64(_PRIME)
        return hashed.min(axis=0)

    @staticmethod
    def estimate_jaccard(sig_a: np.ndarray, sig_b: np.ndarray) -> float:
        return float((sig_a == sig_b).mean())


class NearDeduper:
    """Streaming near-duplicate filter: ``is_duplicate(text)`` also registers the text."""

    def __init__(
        self, num_perm: int = 128, bands: int = 16, shingle_size: int = 5, seed: int = 0
    ) -> None:
        if num_perm % bands:
            raise ValueError("num_perm must be divisible by bands")
        self.hasher = MinHasher(num_perm, shingle_size, seed)
        self.bands = bands
        self.rows = num_perm // bands
        self._tables: list[set[bytes]] = [set() for _ in range(bands)]

    def band_keys(self, sig: np.ndarray) -> list[bytes]:
        r = self.rows
        return [sig[i * r : (i + 1) * r].tobytes() for i in range(self.bands)]

    def is_duplicate(self, text: str) -> bool:
        keys = self.band_keys(self.hasher.signature(text))
        if any(k in table for k, table in zip(keys, self._tables, strict=True)):
            return True
        for k, table in zip(keys, self._tables, strict=True):
            table.add(k)
        return False
