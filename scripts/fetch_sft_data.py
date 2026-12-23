"""Download the raw text of the two real SFT sources (Phase 9) with plain HTTP, resumable.

  TinyStoriesInstruct (Eldan & Li, 2023; CDLA-Sharing-1.0): stories with the instruction that
      produced them (summary, words, features). Only the first --train-mb of the 2.66 GB train file
      and the first --valid-mb of the validation file are needed: SFT uses ~10k stories.
  SmolTalk "everyday-conversations" (Allal et al., 2025; Apache-2.0): ~2.3k short chats, written by
      Llama-3.1-70B-Instruct. Two small parquet files (train, test).

Same resume logic as fetch_tinystories.py: re-running continues from the bytes already on disk.

Usage:
    python scripts/fetch_sft_data.py --out D:/tinygpt_data/raw_sft
"""

from __future__ import annotations

import argparse
import time
import urllib.request
from pathlib import Path

HUB = "https://huggingface.co/datasets/"
TSI = HUB + "roneneldan/TinyStoriesInstruct/resolve/main/TinyStories-Instruct-{}.txt"
EVERYDAY = (
    HUB
    + "HuggingFaceTB/smoltalk/resolve/main/data/everyday-conversations/{}-00000-of-00001.parquet"
)
TIMEOUT_S = 30


def fetch(url: str, dest: Path, max_bytes: int, retries: int = 50) -> None:
    """Download the first ``max_bytes`` bytes of ``url`` (0 = all) to ``dest``, resuming."""
    req = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
    with urllib.request.urlopen(req, timeout=TIMEOUT_S) as r:
        target = int(r.headers["Content-Range"].split("/")[1])
    if max_bytes:
        target = min(target, max_bytes)
    for attempt in range(retries):
        done = dest.stat().st_size if dest.exists() else 0
        if done >= target:
            break
        req = urllib.request.Request(url, headers={"Range": f"bytes={done}-{target - 1}"})
        try:
            with urllib.request.urlopen(req, timeout=TIMEOUT_S) as r, open(dest, "ab") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
                    done += len(chunk)
                    print(
                        f"\r{dest.name}: {done / 1e6:7.1f} / {target / 1e6:.1f} MB",
                        end="",
                        flush=True,
                    )
        except OSError as e:  # includes socket timeouts and dropped connections
            print(f"\n[attempt {attempt + 1}] {type(e).__name__}: {e}; resuming at {done:,} bytes")
            time.sleep(min(2 * (attempt + 1), 30))
    if dest.stat().st_size < target:
        raise SystemExit(f"incomplete: {dest.name} has {dest.stat().st_size:,} of {target:,} bytes")
    print(f"\r{dest.name}: {dest.stat().st_size / 1e6:7.1f} MB, done" + " " * 12)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--out", required=True, help="folder to write into (use the D: drive)")
    p.add_argument("--train-mb", type=int, default=12, help="MB of TinyStoriesInstruct train")
    p.add_argument("--valid-mb", type=int, default=4, help="MB of TinyStoriesInstruct valid")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    fetch(TSI.format("train"), out / "tsi_train_head.txt", args.train_mb * 1_000_000)
    fetch(TSI.format("valid"), out / "tsi_valid_head.txt", args.valid_mb * 1_000_000)
    for split in ("train", "test"):
        fetch(EVERYDAY.format(split), out / f"everyday_{split}.parquet", 0)


if __name__ == "__main__":
    main()
