"""Pack a checkpoint for publishing: weights and model config only, plus the tokenizer.

The training checkpoint also holds the optimizer moments (3x the size) and the run's local paths.

Usage:
    python scripts/export_release.py D:/tinygpt_data/runs/grpo/last.pt \
        D:/tinygpt_data/sft16k/tokenizer.json --out D:/tinygpt_data/release
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch

from tinygpt.training.checkpoint import load_checkpoint


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("tokenizer", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    ck = load_checkpoint(args.checkpoint)
    args.out.mkdir(parents=True, exist_ok=True)
    config = {"model": ck["config"]["model"]}
    torch.save({"model": ck["model"], "config": config}, args.out / "model.pt")
    (args.out / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    shutil.copyfile(args.tokenizer, args.out / "tokenizer.json")
    for f in sorted(args.out.iterdir()):
        print(f"{f.name}: {f.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
