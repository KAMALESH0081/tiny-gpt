"""Write the SFT conversations as readable JSONL, one file per source, for publishing (D-029).

The training set exists only as packed token ids. This rebuilds the same conversations with the
functions and seeds of prepare_sft.py, and copies the frozen evaluation sets. One file per source
because each source has its own licence.

Usage:
    python scripts/export_sft.py --raw D:/tinygpt_data/raw_sft --sft D:/tinygpt_data/sft16k \
        --out D:/tinygpt_data/sft_public
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from prepare_sft import TRAIN_SEED, key, save_jsonl
from tinygpt.posttrain.chat import Message
from tinygpt.posttrain.real_data import parse_stories, read_everyday, story_dialogue
from tinygpt.posttrain.synth import Dialogue, generate

EVAL_FILES = ("eval_tools", "eval_heldout", "eval_mixed", "eval_mixed_heldout")


def write(path: Path, dialogues: list[list[Message]]) -> None:
    save_jsonl(path, [Dialogue(messages, {}) for messages in dialogues])
    print(f"{path.name}: {len(dialogues):,} conversations")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--raw", type=Path, required=True, help="folder made by fetch_sft_data.py")
    p.add_argument("--sft", type=Path, required=True, help="folder made by prepare_sft.py")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    tools, seen = [], set()
    for d in generate(30_000, TRAIN_SEED):
        if key(d.messages) not in seen:
            seen.add(key(d.messages))
            tools.append(d)
    save_jsonl(args.out / "train_tools.jsonl", tools)  # keeps meta: what replays the tools
    print(f"train_tools.jsonl: {len(tools):,} conversations")

    def read(name: str) -> list[dict[str, str]]:
        return parse_stories((args.raw / name).read_bytes().decode("utf-8"))

    held_out = {r["Story"] for r in read("tsi_valid_head.txt")[:300]}
    records = [r for r in read("tsi_train_head.txt") if r["Story"] not in held_out]
    write(args.out / "train_stories.jsonl", [story_dialogue(r) for r in records[:8000]])
    write(args.out / "train_chat.jsonl", read_everyday(args.raw / "everyday_train.parquet")[0])

    for name in EVAL_FILES:
        shutil.copyfile(args.sft / f"{name}.jsonl", args.out / f"{name}.jsonl")
    counts = json.loads((args.sft / "meta.json").read_text(encoding="utf-8"))["sources"]
    print("trained on:", {k: v["conversations"] for k, v in counts.items()})


if __name__ == "__main__":
    main()
