"""Freeze the mixed-conversation evaluation sets of Phase 10 (the chat-UI failure: a story earlier
in the conversation, then a tool question).

Usage:
    python scripts/make_mixed_eval.py --tokenizer D:/tinygpt_data/sft16k/tokenizer.json

Takes the frozen, de-duplicated tool dialogues of Phase 9 (``eval_tools.jsonl`` and
``eval_heldout.jsonl``) and inserts one or two stories from the *validation* stories (never the
training ones) before some of their exchanges. Writes ``eval_mixed.jsonl`` (seen wordings) and
``eval_mixed_heldout.jsonl`` (unseen wordings) next to them; the stories' turns are marked
``unscored`` and only the tool turns are graded. Same format as the other eval files, so
``scripts/eval_sft.py`` reads them.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from tinygpt.eval.tool_eval import load_dialogues
from tinygpt.posttrain.chat import ChatFormat
from tinygpt.posttrain.rl_prompts import fits, insert_stories, read_story_exchanges
from tinygpt.tokenizer import BPETokenizer


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--data", default="D:/tinygpt_data/sft16k")
    p.add_argument("--stories", default="D:/tinygpt_data/raw_sft/tsi_valid_head.txt")
    p.add_argument("--tokenizer", default="D:/tinygpt_data/sft16k/tokenizer.json")
    p.add_argument("-n", type=int, default=300, help="dialogues per set")
    p.add_argument("--seed", type=int, default=7)
    args = p.parse_args()

    fmt = ChatFormat(BPETokenizer.load(args.tokenizer))
    stories = read_story_exchanges(args.stories)
    print(f"{len(stories)} validation stories")
    for src, dst in (("eval_tools", "eval_mixed"), ("eval_heldout", "eval_mixed_heldout")):
        rng = random.Random(args.seed)
        base = load_dialogues(Path(args.data) / f"{src}.jsonl")
        mixed = [insert_stories(d, stories, rng) for d in base]
        mixed = [d for d in mixed if fits(fmt, d, 1024)][: args.n]
        with open(Path(args.data) / f"{dst}.jsonl", "w", encoding="utf-8") as f:
            for d in mixed:
                msgs = [
                    {"role": m.role, "content": m.content, "is_call": m.is_call} for m in d.messages
                ]
                f.write(json.dumps({"messages": msgs, "meta": d.meta}, ensure_ascii=False) + "\n")
        print(f"{dst}.jsonl: {len(mixed)} dialogues")


if __name__ == "__main__":
    main()
