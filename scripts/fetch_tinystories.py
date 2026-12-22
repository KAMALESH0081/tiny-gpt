"""Download (part of) the raw TinyStories text with plain HTTP: no extra libraries needed.

TinyStories (Eldan & Li, 2023) is ~2 GB of simple stories. The tokenizer needs only ~100 MB, so
``--max-mb`` uses an HTTP Range request to fetch just the first part of the file.

Usage:
    python scripts/fetch_tinystories.py --out D:/tinygpt_data/raw --split valid
    python scripts/fetch_tinystories.py --out D:/tinygpt_data/raw --split train --max-mb 100
"""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

URL = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-{split}.txt"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--out", required=True, help="folder to write into (use the D: drive)")
    p.add_argument("--split", choices=["train", "valid"], default="valid")
    p.add_argument("--max-mb", type=int, default=0, help="only fetch the first N MB (0 = all)")
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dest = out / f"TinyStories-{args.split}.txt"
    req = urllib.request.Request(URL.format(split=args.split))
    if args.max_mb:
        req.add_header("Range", f"bytes=0-{args.max_mb * 1024 * 1024 - 1}")

    done = 0
    with urllib.request.urlopen(req) as r, open(dest, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            print(f"\r{done / 1e6:8.1f} MB", end="", flush=True)
    print(f"\nsaved {dest}")


if __name__ == "__main__":
    main()
