"""Train the byte-level BPE tokenizer on a text file and report compression stats.

Usage:
    python scripts/train_tokenizer.py --input D:/tinygpt_data/raw/TinyStories-train.txt \
        --vocab-size 16384 --out D:/tinygpt_data/tokenizer/tok16k.json
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Iterator
from pathlib import Path

from tinygpt.tokenizer import BPETokenizer

DOC_SEP = "<|endoftext|>"  # TinyStories' own document separator; not one of our tokens


def iter_documents(path: Path, max_bytes: int = 0) -> Iterator[str]:
    """Stream the file in blocks and yield documents (split on the separator)."""
    read = 0
    buf = ""
    with open(path, encoding="utf-8", errors="replace") as f:
        while block := f.read(1 << 22):
            read += len(block.encode("utf-8"))
            buf += block
            *docs, buf = buf.split(DOC_SEP)
            yield from (d for d in docs if d.strip())
            if max_bytes and read >= max_bytes:
                return
    if buf.strip():
        yield buf


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--input", required=True)
    p.add_argument("--vocab-size", type=int, default=16384)
    p.add_argument("--out", required=True)
    p.add_argument("--max-mb", type=int, default=0, help="stop after ~N MB of input (0 = all)")
    p.add_argument("--eval-input", help="held-out text file to measure compression on")
    args = p.parse_args()

    t0 = time.perf_counter()
    tok = BPETokenizer.train(
        iter_documents(Path(args.input), args.max_mb * 1024 * 1024), args.vocab_size
    )
    train_s = time.perf_counter() - t0
    tok.save(args.out)
    print(f"trained: vocab_size={tok.vocab_size} merges={len(tok.merges)} in {train_s:.1f}s")
    print(f"saved  : {args.out}")

    if args.eval_input:
        text = "".join(d + "\n" for d in iter_documents(Path(args.eval_input), 20 * 1024 * 1024))
        t0 = time.perf_counter()
        ids = tok.encode(text)
        enc_s = time.perf_counter() - t0
        n_bytes = len(text.encode("utf-8"))
        assert tok.decode(ids) == text, "round-trip failed!"
        print(f"held-out: {n_bytes / 1e6:.1f} MB -> {len(ids):,} tokens")
        print(f"  compression : {n_bytes / len(ids):.2f} bytes/token")
        print(f"  encode speed: {n_bytes / 1e6 / enc_s:.2f} MB/s (1 process, warm cache grows)")
        print("  round-trip  : OK")
    print("sample:", tok.encode("Once upon a time, a girl named Lily had 3 red balls.")[:20])


if __name__ == "__main__":
    main()
