"""Chat with the model in the terminal, tokens streaming as they are written (Phase 11).

Usage:
    python scripts/chat.py                       # the GRPO checkpoint on the CPU
    python scripts/chat.py --int8                # the same with int8 weights (1/4 of the memory)
    python scripts/chat.py --checkpoint D:/tinygpt_data/runs/sft/last.pt --device cuda

It is the agent loop of the web demo (agent/loop.py) with a terminal on the front: you type, the
model's text streams in, and when it writes a tool call you see the call and the result before the
answer. The conversation is kept (the oldest exchanges drop out when the context fills up).
Commands: /reset starts a new conversation, /quit leaves (Ctrl-D too).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from tinygpt.agent.loop import Agent, PromptTooLong
from tinygpt.config import ModelConfig
from tinygpt.inference import quantize_model
from tinygpt.model import GPT
from tinygpt.posttrain.chat import ChatFormat, Message
from tinygpt.tokenizer import BPETokenizer
from tinygpt.training.checkpoint import load_checkpoint


def converse(agent: Agent, history: list[Message], user_text: str, out=print) -> None:
    """One user turn: stream the agent's events to ``out`` and append them to ``history``."""
    history.append(Message.user(user_text))
    text = ""
    calls: list[tuple[str, dict]] = []
    results: list[str] = []
    try:
        for ev in agent.run(history):
            if ev["type"] == "text":
                text += ev["delta"]
                out(ev["delta"], end="", flush=True)
            elif ev["type"] == "tool_call":
                calls.append((ev["name"], ev["args"]))
                out(f"[tool] {ev['name']}({json.dumps(ev['args'])})")
            elif ev["type"] == "tool_result":
                results.append(ev["result"])
                out(f"[result] {ev['result']}")
    except PromptTooLong as e:
        out(f"({e})")
    out("")
    for (name, args), res in zip(calls, results, strict=False):
        history += [Message.call(name, args), Message.result(res)]
    if text:
        history.append(Message.assistant(text))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--checkpoint", default="D:/tinygpt_data/runs/grpo/last.pt")
    p.add_argument("--tokenizer", default="D:/tinygpt_data/sft16k/tokenizer.json")
    p.add_argument("--device", default="cpu")
    p.add_argument("--int8", action="store_true", help="quantize the weights to int8")
    p.add_argument("--temperature", type=float, default=0.7)
    args = p.parse_args()

    ck = load_checkpoint(Path(args.checkpoint))
    model = GPT(ModelConfig(**ck["config"]["model"]))
    model.load_state_dict(ck["model"])
    del ck
    if args.int8:
        quantize_model(model)
    model.to(torch.device(args.device)).eval()
    agent = Agent(
        model, ChatFormat(BPETokenizer.load(args.tokenizer)), temperature=args.temperature
    )
    print(f"{args.checkpoint} ({'int8' if args.int8 else 'fp32'}, {args.device}). /reset, /quit.")
    history: list[Message] = []
    while True:
        try:
            line = input("you> ").strip()
        except EOFError:
            break
        if line == "/quit":
            break
        if line == "/reset":
            history.clear()
            continue
        if line:
            print("bot> ", end="")
            converse(agent, history, line)


if __name__ == "__main__":
    main()
