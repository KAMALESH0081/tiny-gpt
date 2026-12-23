"""Read raw documents from text / JSONL / Parquet files (Phase 2).

Everything is a *generator* of ``str`` documents, so a 2 GB corpus never has to fit in RAM.
Formats:
  * ``.txt``     one big file, documents separated by a delimiter (TinyStories: ``<|endoftext|>``)
  * ``.jsonl``   one JSON object per line, text under ``text_key`` (default ``"text"``)
  * ``.parquet`` column ``text_key`` (FineWeb-Edu ships as parquet). Needs the optional
                 ``pyarrow`` package; it is only used to *read raw files* (rule D-005.3).
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from pathlib import Path

TINYSTORIES_SEP = "<|endoftext|>"


def iter_txt(
    path: str | Path, sep: str = TINYSTORIES_SEP, block_chars: int = 1 << 22
) -> Iterator[str]:
    """Stream a delimiter-separated text file in 4M-character blocks."""
    buf = ""
    with open(path, encoding="utf-8", errors="replace") as f:
        while block := f.read(block_chars):
            buf += block
            *docs, buf = buf.split(sep)
            for d in docs:
                if d.strip():
                    yield d.strip()
    if buf.strip():
        yield buf.strip()


def iter_jsonl(path: str | Path, text_key: str = "text") -> Iterator[str]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)[text_key]


def iter_parquet(path: str | Path, text_key: str = "text") -> Iterator[str]:
    try:
        import pyarrow.parquet as pq
    except ImportError as e:  # pragma: no cover
        raise ImportError("Reading .parquet needs `pip install pyarrow`") from e
    # pre_buffer=False: with pyarrow's default (True) every byte read is kept until the file is
    # closed, so streaming one FineWeb-Edu file (3.3 GB of text) grew the process to 2 GB+ and
    # stalled a 8 GB laptop; without it the reader stays at ~130 MB (measured, pyarrow 27).
    pf = pq.ParquetFile(path, pre_buffer=False)
    for batch in pf.iter_batches(columns=[text_key], batch_size=1024):
        yield from batch.column(0).to_pylist()


def iter_documents(paths: Iterable[str | Path], text_key: str = "text") -> Iterator[str]:
    """Chain documents from several files, choosing the reader by file extension."""
    for path in paths:
        suffix = Path(path).suffix.lower()
        if suffix == ".txt":
            yield from iter_txt(path)
        elif suffix in (".jsonl", ".json"):
            yield from iter_jsonl(path, text_key)
        elif suffix == ".parquet":
            yield from iter_parquet(path, text_key)
        else:
            raise ValueError(f"Unsupported file type: {path}")
