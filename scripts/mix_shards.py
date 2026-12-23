"""Merge per-source shard folders (made by prepare_data.py, one tokenizer) into one mixed dataset.

Usage:
    python scripts/mix_shards.py --out D:/tinygpt_data/mix16k \
        --source tinystories=D:/tinygpt_data/mix_ts --source fineweb_edu=D:/tinygpt_data/mix_web

    # keep only whole shards of a source until about N training tokens (sets the mix):
    ... --max-train-tokens tinystories=300000000
"""

from __future__ import annotations

import argparse

from tinygpt.data.mix import mix_datasets


def _pairs(items: list[str], what: str) -> dict[str, str]:
    out = {}
    for item in items:
        if "=" not in item:
            raise SystemExit(f"--{what} must look like NAME=VALUE, got {item!r}")
        key, value = item.split("=", 1)
        out[key] = value
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--source", action="append", required=True, metavar="NAME=DIR")
    p.add_argument("--max-train-tokens", action="append", default=[], metavar="NAME=N")
    p.add_argument("--copy", action="store_true", help="copy the shards instead of hard-linking")
    args = p.parse_args()

    caps = {k: int(v) for k, v in _pairs(args.max_train_tokens, "max-train-tokens").items()}
    meta = mix_datasets(_pairs(args.source, "source"), args.out, caps, link=not args.copy)
    total = meta["train"]["tokens"]
    print(f"mixed dataset: {total:,} train tokens, {meta['val']['tokens']:,} validation tokens")
    for name, s in meta["sources"].items():
        share = 100 * s["train_tokens"] / total
        print(
            f"  {name:14s} train {s['train_tokens']:>13,} ({share:4.1f}%) "
            f"of {s['train_tokens_available']:>13,} available | val {s['val_tokens']:>10,} "
            f"| {s['bytes_per_token']:.3f} bytes/token"
        )
    print(f"{meta['bytes_per_token']:.3f} bytes/token overall; wrote {args.out}")


if __name__ == "__main__":
    main()
