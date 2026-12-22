"""Sample text from a trained checkpoint (works on CPU).

Usage:
    python scripts/generate.py D:/tinygpt_data/runs/base-tinystories/last.pt
    python scripts/generate.py <ckpt> --prompt "Once upon a time" --n 3 --temperature 0.7
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from tinygpt.config import ModelConfig
from tinygpt.inference import generate
from tinygpt.model import GPT
from tinygpt.tokenizer.bpe import BPETokenizer
from tinygpt.training.checkpoint import load_checkpoint

# TinyStories-style openers; the model only ever saw this kind of text.
DEFAULT_PROMPTS = [
    "Once upon a time, there was a little girl named Lily.",
    "One day, a small dog found a big red ball in the park.",
    "Tom and his mom went to the store. Tom wanted",
    "The sun was shining and the birds were singing. Ben said,",
]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("checkpoint")
    p.add_argument("--tokenizer", default="D:/tinygpt_data/tokenizer/tok16k.json")
    p.add_argument("--prompt", action="append", help="repeatable; default: a few story openers")
    p.add_argument("--n", type=int, default=1, help="samples per prompt")
    p.add_argument("--max-new-tokens", type=int, default=200)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--top-k", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    ck = load_checkpoint(Path(args.checkpoint))
    cfg = ModelConfig(**ck["config"]["model"])
    model = GPT(cfg)
    model.load_state_dict(ck["model"])
    model.eval()
    tok = BPETokenizer.load(args.tokenizer)
    print(f"loaded step {ck['step']} | {model.num_parameters():,} params")
    print(f"sampling: temperature={args.temperature} top_p={args.top_p} top_k={args.top_k}")

    g = torch.Generator().manual_seed(args.seed)
    for prompt in args.prompt or DEFAULT_PROMPTS:
        ids = torch.tensor([tok.encode(prompt)] * args.n)
        t0 = time.time()
        out = generate(
            model,
            ids,
            args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            eos_id=tok.eos_id,
            generator=g,
        )
        dt = time.time() - t0
        for row in out.tolist():
            new = row[ids.size(1) :]
            if tok.eos_id in new:  # cut at end-of-document and pad-after-eos
                new = new[: new.index(tok.eos_id)]
            print("\n" + "-" * 70)
            print(f"[{prompt}]{tok.decode(new)}")
        print(f"({args.n * args.max_new_tokens / dt:.0f} tok/s max)")


if __name__ == "__main__":
    main()
