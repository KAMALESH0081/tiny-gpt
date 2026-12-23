"""Build the packed SFT dataset (Phase 9): tool dialogues + story requests + everyday chat.

Usage:
    python scripts/fetch_sft_data.py --out D:/tinygpt_data/raw_sft
    python scripts/prepare_sft.py --tokenizer D:/tinygpt_data/tokenizer/tok16k_mix.json \
        --raw D:/tinygpt_data/raw_sft --out D:/tinygpt_data/sft16k

Writes, into --out:
    train.*.npy                    packed rows of all three sources (see posttrain/sft_data.py)
    val_tools / val_heldout        generated tool dialogues: same distribution as training, and
                                   with phrasings, names and facts that training never uses
    val_stories / val_chat         story requests and chats the training set does not contain
    eval_tools.jsonl, eval_heldout.jsonl   the same dialogues with their tool state, frozen for the
                                   accuracy evaluation (scripts/eval_sft.py)
    meta.json                      what the trainer needs, plus the counts printed below
    tokenizer.json                 a copy of the tokenizer that made the ids
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from tinygpt.posttrain.chat import ChatFormat, Message, Rendered
from tinygpt.posttrain.packing import pack
from tinygpt.posttrain.real_data import parse_stories, read_everyday, story_dialogue
from tinygpt.posttrain.sft_data import write_split
from tinygpt.posttrain.synth import Dialogue, generate
from tinygpt.tokenizer import BPETokenizer

TRAIN_SEED, EVAL_SEED, HELD_SEED = 1, 2, 3  # the three generators never share a stream


def key(messages: list[Message]) -> tuple:
    return tuple((m.role, m.content) for m in messages)


def save_jsonl(path: Path, dialogues: list[Dialogue]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for d in dialogues:
            msgs = [
                {"role": m.role, "content": m.content, "is_call": m.is_call} for m in d.messages
            ]
            f.write(json.dumps({"messages": msgs, "meta": d.meta}, ensure_ascii=False) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--raw", required=True, help="folder made by fetch_sft_data.py")
    p.add_argument("--out", required=True)
    p.add_argument("--seq-len", type=int, default=1024, help="a row holds seq_len + 1 tokens")
    p.add_argument("--tools", type=int, default=30000, help="generated tool dialogues for training")
    p.add_argument("--stories", type=int, default=8000, help="story requests for training")
    p.add_argument(
        "--eval-tools", type=int, default=500, help="per evaluation set (in-dist, held-out)"
    )
    p.add_argument("--eval-stories", type=int, default=300)
    args = p.parse_args()
    raw, out = Path(args.raw), Path(args.out)

    tok = BPETokenizer.load(args.tokenizer)
    fmt, cap = ChatFormat(tok), args.seq_len + 1

    # ---- the dialogues of every source --------------------------------------------------
    def read(name: str) -> str:
        return (raw / name).read_bytes().decode("utf-8")

    tools, seen = [], set()
    for d in generate(args.tools, TRAIN_SEED):
        if key(d.messages) not in seen:  # an exact repeat teaches nothing
            seen.add(key(d.messages))
            tools.append(d)
    eval_tools = [d for d in generate(args.eval_tools, EVAL_SEED) if key(d.messages) not in seen]
    eval_held = generate(args.eval_tools, HELD_SEED, heldout=True)
    n_repeats = args.eval_tools - len(eval_tools)

    valid_recs = parse_stories(read("tsi_valid_head.txt"))[: args.eval_stories]
    held_out_stories = {r["Story"] for r in valid_recs}
    train_recs = [
        r for r in parse_stories(read("tsi_train_head.txt")) if r["Story"] not in held_out_stories
    ]
    chat_train, _ = read_everyday(raw / "everyday_train.parquet")
    chat_val, _ = read_everyday(raw / "everyday_test.parquet")

    train = {
        "tools": [d.messages for d in tools],
        "stories": [story_dialogue(r) for r in train_recs[: args.stories]],
        "chat": chat_train,
    }
    val = {
        "tools": [d.messages for d in eval_tools],
        "heldout": [d.messages for d in eval_held],
        "stories": [story_dialogue(r) for r in valid_recs],
        "chat": chat_val,
    }

    # ---- tokenize, pack, write ----------------------------------------------------------
    def render(dialogues: list[list[Message]]) -> list[Rendered]:
        return [fmt.render(msgs) for msgs in dialogues]

    rendered = {name: render(ds) for name, ds in train.items()}
    flat = [r for rs in rendered.values() for r in rs]
    owner = [name for name, rs in rendered.items() for _ in rs]
    packed = pack(flat, cap, tok.pad_id)
    meta = {"vocab_size": tok.vocab_size, "seq_len": args.seq_len, "val_sets": list(val)}
    meta["train"] = write_split(out, "train", packed, tok)
    meta["bytes_per_token"] = meta["train"]["bytes_per_token"]
    dropped = set(packed.dropped)
    meta["sources"] = {}
    for name, rs in rendered.items():
        kept = [r for i, r in enumerate(flat) if owner[i] == name and i not in dropped]
        meta["sources"][name] = {
            "conversations": len(kept),
            "dropped_too_long": len(rs) - len(kept),
            "tokens": sum(len(r.ids) for r in kept),
            "trained_tokens": sum(sum(r.mask) for r in kept),
            "longest": max(len(r.ids) for r in rs),
        }
    for name, ds in val.items():
        meta[f"val_{name}"] = write_split(
            out, f"val_{name}", pack(render(ds), cap, tok.pad_id), tok
        )
    meta["dedup"] = {"eval_tools_repeating_training": n_repeats}
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    shutil.copyfile(args.tokenizer, out / "tokenizer.json")  # the folder is self-contained
    save_jsonl(out / "eval_tools.jsonl", eval_tools)
    save_jsonl(out / "eval_heldout.jsonl", eval_held)

    # ---- report ---------------------------------------------------------------------------
    t = meta["train"]
    print(f"train: {t['rows']:,} rows of {cap} slots, {t['conversations']:,} conversations, "
          f"{t['real_tokens']:,} real tokens ({100 * t['fill']:.1f}% of the slots), "
          f"{t['tokens']:,} trained targets, {t['bytes_per_token']:.3f} bytes each")  # fmt: skip
    padded = t["real_tokens"] / (t["conversations"] * cap)
    print(f"  one conversation per row would fill {100 * padded:.1f}% of the slots")
    for name, s in meta["sources"].items():
        print(f"  {name:8s} {s['conversations']:>6,} conversations {s['tokens']:>10,} tokens "
              f"({s['trained_tokens']:>9,} trained) longest {s['longest']:>4} "
              f"too long {s['dropped_too_long']}")  # fmt: skip
    for name in val:
        v = meta[f"val_{name}"]
        print(f"val_{name:8s} {v['conversations']:>4} conversations, "
              f"{v['tokens']:>7,} trained targets, {v['dropped']} dropped")  # fmt: skip
    print(f"in-distribution evaluation dialogues that repeat a training one (removed): {n_repeats}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
