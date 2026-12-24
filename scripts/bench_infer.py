"""Decoding speed and memory of one checkpoint in every precision (Phase 11).

Usage:
    python scripts/bench_infer.py D:/tinygpt_data/runs/grpo/last.pt --device cuda --out bench.json

For every precision (fp32, fp16, int8 weights with fp32 or fp16 activations; int8 is our own,
inference/quant.py) and batch size: prefill a 128-token prompt once, then decode 128 tokens greedily
with the KV cache, timing the decode loop only (CUDA is synchronized around it). Also the same
decode *without* the cache (the whole sequence recomputed per token) at batch 1, to show what the
cache buys. Reports tokens per second (all rows together), milliseconds per step, the weights' and
the cache's size in MB, and the *teacher-forced* top-1 agreement with the fp32 model: both models
read the fp32 model's sequence and we count the positions where they predict the same next token.
(Comparing free-running greedy tokens would measure drift: after one different token the two
sequences share nothing.)
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import torch

from tinygpt.config import ModelConfig
from tinygpt.inference import GraphDecoder, generate, quantize_model, weight_bytes
from tinygpt.model import GPT
from tinygpt.training.checkpoint import load_checkpoint


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.no_grad()
def timed_decode(model: GPT, prompt: torch.Tensor, new: int, use_cache: bool, device) -> dict:
    cache = model.new_cache(prompt.size(0)) if use_cache else None
    sync(device)
    t0 = time.perf_counter()
    if use_cache:
        step, out = prompt, prompt
        logits, _ = model(step, cache=cache, last_only=True)  # prefill
        sync(device)
        t1 = time.perf_counter()
        for _ in range(new):
            nxt = logits[:, -1].argmax(-1, keepdim=True)
            out = torch.cat([out, nxt], dim=1)
            logits, _ = model(nxt, cache=cache, last_only=True)
    else:
        out = generate(model, prompt, new, temperature=0.0, use_cache=False)
        t1 = t0
    sync(device)
    t2 = time.perf_counter()
    return {"decode_s": t2 - t1, "prefill_s": t1 - t0, "tokens": out[:, prompt.size(1) :],
            "cache_mb": (cache.nbytes / 2**20) if cache else 0.0}  # fmt: skip


@torch.no_grad()
def timed_graph(dec: GraphDecoder, prompt: torch.Tensor, new: int, device) -> dict:
    """The same greedy decode with the CUDA-graph decoder (inference/static_decode.py); only the
    ``new`` decode steps are timed (the first call also records the graph, so call it once to warm
    up)."""
    logits = dec.prefill(prompt)
    out = []
    sync(device)
    t0 = time.perf_counter()
    for _ in range(new):
        nxt = logits.argmax(-1)
        out.append(nxt)
        logits = dec.step(nxt)
    sync(device)
    return {"decode_s": time.perf_counter() - t0, "tokens": torch.stack(out, dim=1)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("checkpoint")
    p.add_argument("--device", default="cpu")
    p.add_argument("--batches", default="1,8,32")
    p.add_argument("--prompt", type=int, default=128)
    p.add_argument("--new", type=int, default=128)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--out")
    args = p.parse_args()

    device = torch.device(args.device)
    ck = load_checkpoint(Path(args.checkpoint))
    base = GPT(ModelConfig(**ck["config"]["model"]))
    base.load_state_dict(ck["model"])
    base.eval()
    vocab = base.cfg.vocab_size
    g = torch.Generator().manual_seed(0)
    modes = {
        "fp32": lambda m: m,
        "fp16": lambda m: m.half(),
        "int8 + fp32 activations": lambda m: quantize_model(m),
        "int8 + fp16 activations": lambda m: quantize_model(m).half(),
    }
    if device.type == "cpu":
        modes.pop("fp16")  # fp16 matmuls on a CPU are emulated and say nothing
        modes.pop("int8 + fp16 activations")
    rows, reference = [], {}
    for name, make in modes.items():
        model = make(copy.deepcopy(base)).to(device).eval()
        for b in [int(x) for x in args.batches.split(",")]:
            prompt = torch.randint(0, vocab, (b, args.prompt), generator=g).to(device)
            timed_decode(model, prompt, 8, True, device)  # warm-up (kernels, allocator)
            runs = [
                timed_decode(model, prompt, args.new, True, device) for _ in range(args.repeats)
            ]
            best = min(r["decode_s"] for r in runs)
            tokens = runs[0]["tokens"]
            if name == "fp32":
                reference[b] = torch.cat([prompt, tokens], dim=1)
            with torch.no_grad():  # teacher forcing on the fp32 model's own sequence
                seq = reference[b].to(device)
                guess = model(seq[:, :-1])[0].argmax(-1)[:, args.prompt - 1 :]
                agree = (guess == seq[:, args.prompt :]).float().mean().item()
            row = {"mode": name, "batch": b, "tokens_per_s": b * args.new / best,
                   "ms_per_step": 1000 * best / args.new,
                   "weights_mb": weight_bytes(model) / 2**20, "cache_mb": runs[0]["cache_mb"],
                   "top1_agreement_with_fp32": agree}  # fmt: skip
            rows.append(row)
            print(f"{name:26s} batch {b:3d}: {row['tokens_per_s']:9.0f} tok/s  "
                  f"{row['ms_per_step']:6.2f} ms/step  weights {row['weights_mb']:6.1f} MB  "
                  f"cache {row['cache_mb']:6.1f} MB  agree {agree}", flush=True)  # fmt: skip
            if device.type == "cuda":  # the same decode, recorded as a CUDA graph
                try:
                    dec = GraphDecoder(model, b)
                    timed_graph(dec, prompt, 8, device)  # records the graph
                    g_runs = [
                        timed_graph(dec, prompt, args.new, device) for _ in range(args.repeats)
                    ]
                except Exception as e:  # report it and go on with the other rows
                    print(f"CUDA graph failed: {type(e).__name__}: {e}", flush=True)
                    rows.append({"mode": name + " + CUDA graph", "batch": b, "error": str(e)})
                    continue
                g_best = min(r["decode_s"] for r in g_runs)
                same = (g_runs[0]["tokens"] == tokens).float().mean().item()
                rows.append({"mode": name + " + CUDA graph", "batch": b,
                             "tokens_per_s": b * args.new / g_best,
                             "ms_per_step": 1000 * g_best / args.new,
                             "same_tokens_as_eager": same,
                             "speedup_vs_eager": best / g_best})  # fmt: skip
                print(f"{name + ' + CUDA graph':26s} batch {b:3d}: "
                      f"{rows[-1]['tokens_per_s']:9.0f} tok/s  {rows[-1]['ms_per_step']:6.2f} "
                      f"ms/step  {rows[-1]['speedup_vs_eager']:.1f}x eager, tokens equal "
                      f"{100 * same:.1f}%", flush=True)  # fmt: skip
                del dec
        if name == "fp32":  # what the cache buys, batch 1, fewer tokens (it is quadratic)
            prompt = torch.randint(0, vocab, (1, args.prompt), generator=g).to(device)
            n = min(args.new, 64)
            a = timed_decode(model, prompt, n, True, device)["decode_s"]
            b_ = timed_decode(model, prompt, n, False, device)["decode_s"]
            rows.append({"mode": "fp32 no cache vs cache", "batch": 1, "new": n,
                         "cache_s": a, "no_cache_s": b_, "speedup": b_ / a})  # fmt: skip
            print(f"cache vs no cache, batch 1, {n} tokens: {a:.3f} s vs {b_:.3f} s "
                  f"({b_ / a:.1f}x)", flush=True)  # fmt: skip
        del model
    if args.out:
        Path(args.out).write_text(json.dumps({"device": str(device), "rows": rows}, indent=2))


if __name__ == "__main__":
    main()
