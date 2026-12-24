"""Whole-conversation evaluation of the agent on a checkpoint (Phase 11).

Usage:
    python scripts/eval_agent.py D:/tinygpt_data/runs/grpo/last.pt --sets mixed --limit 20 [--int8]

Each dialogue of the frozen sets is played through ``agent.loop.Agent``: the agent sees the user's
messages one at a time and its *own* earlier replies, runs its own tool calls, and every user turn
that needed a tool is scored (results equal the gold results and the answer reports the last one).
Decoding is greedy by default so that two checkpoints, or fp32 and int8 of one, are comparable.
See eval/agent_eval.py.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from tinygpt.agent.loop import Agent
from tinygpt.config import ModelConfig
from tinygpt.eval.agent_eval import evaluate_agent
from tinygpt.eval.tool_eval import load_dialogues
from tinygpt.inference import quantize_model
from tinygpt.model import GPT
from tinygpt.posttrain.chat import ChatFormat
from tinygpt.tokenizer import BPETokenizer
from tinygpt.training.checkpoint import load_checkpoint


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("checkpoint")
    p.add_argument("--data", default="D:/tinygpt_data/sft16k")
    p.add_argument("--tokenizer", default="D:/tinygpt_data/tokenizer/tok16k_mix.json")
    p.add_argument("--sets", default="tools,heldout,mixed,mixed_heldout")
    p.add_argument("--limit", type=int, default=0, help="dialogues per set (0 = all)")
    p.add_argument("--temperature", type=float, default=0.0, help="0 = greedy answers")
    p.add_argument("--int8", action="store_true")
    p.add_argument("--device", default="cpu")
    p.add_argument("--out")
    args = p.parse_args()

    device = torch.device(args.device)
    ck = load_checkpoint(Path(args.checkpoint))
    model = GPT(ModelConfig(**ck["config"]["model"]))
    model.load_state_dict(ck["model"])
    if args.int8:
        quantize_model(model)
    model.to(device).eval()
    fmt = ChatFormat(BPETokenizer.load(args.tokenizer))
    agent = Agent(model, fmt, temperature=args.temperature)
    result = {"checkpoint": args.checkpoint, "int8": args.int8}
    for key in args.sets.split(","):
        torch.manual_seed(0)
        d = load_dialogues(Path(args.data) / f"eval_{key}.jsonl")
        rep = evaluate_agent(agent, d, verbose=True, limit=args.limit)
        result[key] = rep
        print(f"{key}: {rep['dialogues']} dialogues, {rep['turns']} scored turns | conversations "
              f"{100 * rep['conversation_success']:.1f}%  turns {100 * rep['turn_success']:.1f}%  "
              f"(tool {100 * rep['tool']['success']:.1f}% of {rep['tool']['n']}, reply "
              f"{100 * rep['reply']['success']:.1f}% of {rep['reply']['n']})  "
              f"1st/2nd/3rd turn {100 * rep['turn_1']['success']:.0f}/"
              f"{100 * rep['turn_2']['success']:.0f}/{100 * rep['turn_3']['success']:.0f}%  "
              f"{rep['seconds']:.0f} s", flush=True)  # fmt: skip
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
