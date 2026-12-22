"""Cleaning, quality filters and exact de-duplication (Phase 2).

Why clean at all? A tiny model has no spare capacity: every wasted token (mojibake, boilerplate,
the same page 50 times) is training budget not spent on useful text. Duplicates are especially
harmful: they inflate memorization and make validation loss look better than it is
(Lee et al., 2022, "Deduplicating Training Data Makes Language Models Better").
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field

_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")  # keep \t \n \r
_MULTI_NEWLINE = re.compile(r"\n{3,}")


def normalize(text: str) -> str:
    """NFC-normalize (so "é" is one code point, not "e"+accent), unify newlines, drop control
    characters and cap blank-line runs. Does NOT lowercase: case carries meaning."""
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _CONTROL.sub("", text)
    text = _MULTI_NEWLINE.sub("\n\n", text)
    return text.strip()


@dataclass
class FilterConfig:
    min_chars: int = 50
    max_chars: int = 100_000
    min_alpha_ratio: float = 0.6  # share of characters that are letters/spaces/punctuation
    max_dup_line_ratio: float = 0.3  # share of lines that repeat an earlier line (boilerplate)
    max_nonascii_ratio: float = 1.0  # set < 1 to restrict to mostly-English text


def quality_reason(text: str, cfg: FilterConfig) -> str | None:
    """Return why a (normalized) document should be dropped, or None to keep it."""
    n = len(text)
    if n < cfg.min_chars:
        return "too_short"
    if n > cfg.max_chars:
        return "too_long"
    alpha = sum(c.isalpha() or c.isspace() or c in ".,;:!?'\"-()" for c in text)
    if alpha / n < cfg.min_alpha_ratio:
        return "low_alpha_ratio"
    if (
        cfg.max_nonascii_ratio < 1.0
        and sum(ord(c) > 127 for c in text) / n > cfg.max_nonascii_ratio
    ):
        return "non_ascii"
    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    if len(lines) >= 5:
        dup = len(lines) - len(set(lines))
        if dup / len(lines) > cfg.max_dup_line_ratio:
            return "repeated_lines"
    return None


def doc_hash(text: str) -> bytes:
    """64-bit content hash (blake2b, stable across runs and machines)."""
    return hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest()


class ExactDeduper:
    """Drops documents whose exact text was already seen (8 bytes of RAM per kept document)."""

    def __init__(self) -> None:
        self._seen: set[bytes] = set()

    def is_duplicate(self, text: str) -> bool:
        h = doc_hash(text)
        if h in self._seen:
            return True
        self._seen.add(h)
        return False


@dataclass
class CleanStats:
    seen: int = 0
    kept: int = 0
    dropped: Counter = field(default_factory=Counter)

    def report(self) -> str:
        parts = ", ".join(f"{k}={v:,}" for k, v in sorted(self.dropped.items())) or "none"
        return f"docs seen={self.seen:,} kept={self.kept:,} dropped: {parts}"


def clean_documents(
    docs: Iterable[str],
    cfg: FilterConfig | None = None,
    near_deduper: object | None = None,
    stats: CleanStats | None = None,
) -> Iterator[str]:
    """normalize → quality filter → exact dedup → (optional) near dedup. Yields kept documents."""
    cfg = cfg or FilterConfig()
    stats = stats if stats is not None else CleanStats()
    exact = ExactDeduper()
    for raw in docs:
        stats.seen += 1
        text = normalize(raw)
        reason = quality_reason(text, cfg)
        if reason is None and exact.is_duplicate(text):
            reason = "exact_duplicate"
        if reason is None and near_deduper is not None and near_deduper.is_duplicate(text):
            reason = "near_duplicate"
        if reason is not None:
            stats.dropped[reason] += 1
            continue
        stats.kept += 1
        yield text
