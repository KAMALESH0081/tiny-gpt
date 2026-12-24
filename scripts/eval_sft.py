"""Measure a checkpoint on the SFT data (Phase 9): loss per source and tool-use accuracy.

Usage:
    python scripts/eval_sft.py D:/tinygpt_data/runs/main/last.pt --out base.json     # before SFT
    python scripts/eval_sft.py D:/tinygpt_data/sft_runs/sft/last.pt --out sft.json    # after

* bits per byte of the assistant's text on each validation set (val_tools, val_heldout,
  val_stories, val_chat): the number the trainer logs, comparable between checkpoints;
* tool-use accuracy on the two frozen dialogue sets (eval_tools.jsonl: same distribution as
  training; eval_heldout.jsonl: phrasings, names and facts training never used). See
  eval/tool_eval.py for what each column means.
``--limit N`` uses only the first N dialogues of each set (a base model that writes nothing sensible
has to be decoded token by token, which is slow on a laptop).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from types import SimpleNamespace

import torch

from tinygpt.config import ModelConfig
from tinygpt.eval.tool_eval import evaluate_tools, format_report, load_dialogues
from tinygpt.inference import quantize_model
from tinygpt.model import GPT
from tinygpt.posttrain.chat import ChatFormat
from tinygpt.posttrain.sft_data import SFTData
from tinygpt.tokenizer import BPETokenizer
from tinygpt.training.checkpoint import load_checkpoint
from tinygpt.training.trainer import evaluate


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("checkpoint")
    p.add_argument("--data", default="D:/tinygpt_data/sft16k")
    p.add_argument("--tokenizer", default="D:/tinygpt_data/tokenizer/tok16k_mix.json")
    p.add_argument("--limit", type=int, default=0, help="dialogues per set (0 = all)")
    p.add_argument("--sets", default="tools,heldout,mixed,mixed_heldout", help="which tool sets")
    p.add_argument("--no-bpb", action="store_true", help="skip the bits-per-byte numbers")
    p.add_argument("--int8", action="store_true", help="quantize the weights to int8 first")
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", help="also write the numbers to this JSON file")
    args = p.parse_args()

    device = torch.device(args.device)
    ck = load_checkpoint(Path(args.checkpoint))
    cfg = ModelConfig(**ck["config"]["model"])
    model = GPT(cfg)
    model.load_state_dict(ck["model"])
    if args.int8:
        quantize_model(model)  # Phase 11: own per-channel int8 weights
    model.to(device).eval()
    print(f"{args.checkpoint}: step {ck['step']}, {model.num_parameters() / 1e6:.2f}M parameters")
    data = Path(args.data)
    meta = json.loads((data / "meta.json").read_text(encoding="utf-8"))
    result: dict = {"checkpoint": args.checkpoint, "step": ck["step"], "bpb": {}}

    # loss of the assistant's text, in bits per byte (nats per token / ln 2 / bytes per token)
    shape = SimpleNamespace(
        train=SimpleNamespace(micro_batch_size=8, eval_steps=0),
        model=SimpleNamespace(seq_len=cfg.seq_len),
    )
    for name in [] if args.no_bpb else meta["val_sets"]:
        nats = evaluate(model, SFTData(data, f"val_{name}"), shape, device, None)
        result["bpb"][name] = nats / math.log(2) / meta[f"val_{name}"]["bytes_per_token"]
    print("bits per byte of the assistant's text: "
          + "  ".join(f"{n} {v:.3f}" for n, v in result["bpb"].items()))  # fmt: skip

    fmt = ChatFormat(BPETokenizer.load(args.tokenizer))
    sets = [("tools", "in-distribution"), ("heldout", "held-out")]
    sets += [  # the mixed-conversation sets of Phase 10, if scripts/make_mixed_eval.py made them
        (k, t)
        for k, t in (("mixed", "mixed (story, then tools)"), ("mixed_heldout", "mixed, held-out"))
        if (data / f"eval_{k}.jsonl").exists()
    ]
    sets = [(k, t) for k, t in sets if k in args.sets.split(",")]
    for key, title in sets:
        dialogues = load_dialogues(data / f"eval_{key}.jsonl")
        dialogues = dialogues[: args.limit] if args.limit else dialogues
        t0 = time.perf_counter()
        result[key] = evaluate_tools(model, fmt, dialogues, device, verbose=True)
        print(format_report(title, result[key]) + f"\n  ({time.perf_counter() - t0:.0f} s)")

    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
