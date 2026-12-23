"""Write a text sample drawn from several sources, to train a tokenizer on a data mix.

Usage:
    python scripts/sample_text.py --out D:/tinygpt_data/tokenizer/mix_sample.txt \
        --source D:/tinygpt_data/raw_full/TinyStories-train.txt:50 \
        --source D:/tinygpt_data/raw_fineweb/000_00000.parquet:100

``--source FILE:MB`` takes the first documents of FILE (.txt / .jsonl / .parquet) until about MB
megabytes of cleaned text. Documents are normalized and quality-filtered exactly as
prepare_data.py does, so the tokenizer sees the text it will later encode, and are written with
the ``<|endoftext|>`` separator that scripts/train_tokenizer.py splits on. Choose the megabytes in
the proportion of the training mix (by bytes).
"""

from __future__ import annotations

import argparse

from tinygpt.data.clean import FilterConfig, normalize, quality_reason
from tinygpt.data.sources import TINYSTORIES_SEP, iter_documents


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--source", action="append", required=True, metavar="FILE:MB")
    args = p.parse_args()

    cfg = FilterConfig()
    with open(args.out, "w", encoding="utf-8") as out:
        for spec in args.source:
            path, _, mb = spec.rpartition(":")
            if not path or not mb.isdigit():  # a Windows drive letter alone ("D:") is no source
                raise SystemExit(f"--source must look like FILE:MB, got {spec!r}")
            budget, written, n_docs = int(mb) * 1_000_000, 0, 0
            for raw in iter_documents([path]):
                text = normalize(raw)
                if quality_reason(text, cfg) is not None:
                    continue
                out.write(text + TINYSTORIES_SEP)
                written += len(text.encode("utf-8"))
                n_docs += 1
                if written >= budget:
                    break
            print(f"{path}: {n_docs:,} documents, {written / 1e6:.1f} MB")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
