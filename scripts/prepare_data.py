"""Raw text → clean → (near-dedup) → tokenized uint16 shards + meta.json.

Usage:
    python scripts/prepare_data.py --input D:/tinygpt_data/raw_full/TinyStories-train.txt \
        --tokenizer D:/tinygpt_data/tokenizer/tok16k.json \
        --out D:/tinygpt_data/tinystories --workers 6

Add --near-dedup to run MinHash-LSH (slower, ~1 KB RAM per kept document).
"""

from __future__ import annotations

import argparse
import time

from tinygpt.data.clean import CleanStats, FilterConfig, clean_documents
from tinygpt.data.minhash import NearDeduper
from tinygpt.data.shards import build_shards
from tinygpt.data.sources import iter_documents
from tinygpt.tokenizer import BPETokenizer


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--input", nargs="+", required=True, help=".txt / .jsonl / .parquet files")
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument(
        "--batch-docs", type=int, default=2000, help="documents per worker task (less = less RAM)"
    )
    p.add_argument("--shard-tokens", type=int, default=100_000_000)
    p.add_argument("--val-permille", type=int, default=5, help="validation share in 1/1000 docs")
    p.add_argument("--near-dedup", action="store_true")
    p.add_argument("--min-chars", type=int, default=50)
    p.add_argument("--text-key", default="text")
    args = p.parse_args()

    tok = BPETokenizer.load(args.tokenizer)
    stats = CleanStats()
    docs = clean_documents(
        iter_documents(args.input, args.text_key),
        FilterConfig(min_chars=args.min_chars),
        NearDeduper() if args.near_dedup else None,
        stats,
    )
    t0 = time.perf_counter()
    meta = build_shards(
        docs,
        tok,
        args.out,
        shard_tokens=args.shard_tokens,
        val_permille=args.val_permille,
        num_workers=args.workers,
        batch_docs=args.batch_docs,
        extra_meta={
            "clean": {"seen": stats.seen, "kept": stats.kept, "dropped": dict(stats.dropped)}
        },
    )
    dt = time.perf_counter() - t0
    print(stats.report())
    tr, va = meta["train"]["tokens"], meta["val"]["tokens"]
    print(f"train tokens={tr:,} val tokens={va:,} shards={len(meta['train']['shards'])}")
    print(f"{meta['num_bytes'] / 1e6:.1f} MB text -> {meta['bytes_per_token']:.2f} bytes/token")
    print(f"{dt:.0f}s total, {meta['num_bytes'] / 1e6 / dt:.1f} MB/s end-to-end")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
