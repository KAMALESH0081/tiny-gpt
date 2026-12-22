"""Download (part of) the raw TinyStories text with plain HTTP: no extra libraries needed.

TinyStories (Eldan & Li, 2023) is ~2 GB of simple stories. The tokenizer needs only ~100 MB, so
``--max-mb`` fetches just the first part. Downloads are **resumable**: if the connection stalls
or drops, re-running continues from the bytes already on disk (HTTP Range request), with a
socket timeout and automatic retries.

Usage:
    python scripts/fetch_tinystories.py --out D:/tinygpt_data/raw --split valid
    python scripts/fetch_tinystories.py --out D:/tinygpt_data/raw --split train --max-mb 100
    python scripts/fetch_tinystories.py --out D:/tinygpt_data/raw_full --split train   # all ~1.9 GB
"""

from __future__ import annotations

import argparse
import time
import urllib.request
from pathlib import Path

URL = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-{split}.txt"
TIMEOUT_S = 30


def total_size(url: str) -> int:
    req = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
    with urllib.request.urlopen(req, timeout=TIMEOUT_S) as r:
        return int(r.headers["Content-Range"].split("/")[1])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--out", required=True, help="folder to write into (use the D: drive)")
    p.add_argument("--split", choices=["train", "valid"], default="valid")
    p.add_argument("--max-mb", type=int, default=0, help="only fetch the first N MB (0 = all)")
    p.add_argument("--retries", type=int, default=50)
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dest = out / f"TinyStories-{args.split}.txt"
    url = URL.format(split=args.split)
    target = total_size(url)
    if args.max_mb:
        target = min(target, args.max_mb * 1024 * 1024)

    for attempt in range(args.retries):
        done = dest.stat().st_size if dest.exists() else 0
        if done >= target:
            break
        req = urllib.request.Request(url, headers={"Range": f"bytes={done}-{target - 1}"})
        try:
            with urllib.request.urlopen(req, timeout=TIMEOUT_S) as r, open(dest, "ab") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
                    done += len(chunk)
                    print(f"\r{done / 1e6:8.1f} / {target / 1e6:.1f} MB", end="", flush=True)
        except OSError as e:  # includes socket timeouts and dropped connections
            print(f"\n[attempt {attempt + 1}] {type(e).__name__}: {e}; resuming at {done:,} bytes")
            time.sleep(min(2 * (attempt + 1), 30))
    done = dest.stat().st_size
    if done < target:
        raise SystemExit(f"incomplete: {done:,} of {target:,} bytes")
    print(f"\nsaved {dest} ({done / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
