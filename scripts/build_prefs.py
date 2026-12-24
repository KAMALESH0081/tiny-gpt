"""Sample answers from the SFT model, score them, and write DPO preference pairs (Phase 10).

Usage:
    python scripts/build_prefs.py --init D:/tinygpt_data/runs/sft/last.pt --prompts 2000 \
        --out D:/tinygpt_data/prefs/prefs.jsonl
    # two workers (e.g. one per GPU): --shard 0/2 and --shard 1/2 with different --out files

For each prompt (the conversation up to an assistant turn, mostly with a story earlier in it) the
model samples ``--group`` answers; ``posttrain.rewards`` scores them; the best becomes "chosen" and
the worst "rejected" if their rewards differ by at least ``--min-gap``. A prompt whose answers all
score the same gives no pair: that is most of them, because the SFT model is already right there.
Stops after ``--max-minutes`` (a spending cap) and prints how many pairs it has.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch

from tinygpt.posttrain.chat import ChatFormat
from tinygpt.posttrain.rewards import turn_reward
from tinygpt.posttrain.rl import load_policy
from tinygpt.posttrain.rl_prompts import draw, read_story_exchanges, training_pools
from tinygpt.posttrain.rollout import sample_group
from tinygpt.tokenizer import BPETokenizer


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--init", default="D:/tinygpt_data/runs/sft/last.pt")
    p.add_argument("--tokenizer", default="D:/tinygpt_data/sft16k/tokenizer.json")
    p.add_argument("--stories", default="D:/tinygpt_data/raw_sft/tsi_train_head.txt")
    p.add_argument("--out", required=True)
    p.add_argument("--prompts", type=int, default=2000, help="prompts to sample (all shards)")
    p.add_argument("--group", type=int, default=8)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--mixed-frac", type=float, default=0.8)
    p.add_argument("--min-gap", type=float, default=0.3)
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--shard", default="0/1", help="k/n: this worker takes every n-th prompt")
    p.add_argument("--max-minutes", type=float, default=0.0)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()

    shard, n_shards = (int(x) for x in args.shard.split("/"))
    torch.manual_seed(args.seed + shard)
    device = torch.device(args.device)
    model, _ = load_policy(args.init, device)
    model.eval()
    fmt = ChatFormat(BPETokenizer.load(args.tokenizer))
    pools = training_pools(fmt, read_story_exchanges(args.stories, limit=3000))
    print(f"pools: {len(pools[0])} tool prompts, {len(pools[1])} mixed prompts", flush=True)

    rng = random.Random(args.seed)
    prompts = [draw(pools, args.mixed_frac, rng) for _ in range(args.prompts)][shard::n_shards]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    t0, pairs, spread, total_reward = time.perf_counter(), 0, 0, 0.0
    with open(out, "w", encoding="utf-8") as f:
        for i, case in enumerate(prompts, 1):
            samples = sample_group(model, fmt, case, args.group, args.temperature)
            rewards = [turn_reward(fmt, case, s) for s in samples]
            total_reward += sum(rewards) / len(rewards)
            best, worst = (
                max(range(len(rewards)), key=rewards.__getitem__),
                min(range(len(rewards)), key=rewards.__getitem__),
            )
            if rewards[best] - rewards[worst] > 1e-9:
                spread += 1
            if rewards[best] - rewards[worst] >= args.min_gap and samples[best] != samples[worst]:
                pairs += 1
                row = {"prefix": case.prefix, "chosen": samples[best], "rejected": samples[worst],
                       "rc": rewards[best], "rr": rewards[worst], "kind": case.kind,
                       "mixed": bool(case.meta.get("mixed"))}  # fmt: skip
                f.write(json.dumps(row) + "\n")
                f.flush()
            minutes = (time.perf_counter() - t0) / 60
            if i % 25 == 0 or i == len(prompts):
                print(
                    f"{i}/{len(prompts)} prompts  {pairs} pairs  spread {spread / i:.2f}"
                    f"  mean reward {total_reward / i:.3f}  {minutes:.1f} min",
                    flush=True,
                )
            if args.max_minutes and minutes >= args.max_minutes:
                print("stopping: --max-minutes reached", flush=True)
                break
    print(f"wrote {pairs} pairs to {out}")


if __name__ == "__main__":
    main()
