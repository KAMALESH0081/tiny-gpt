"""DPO on the preference pairs of scripts/build_prefs.py (Phase 10).

Usage:
    python scripts/train_dpo.py --init D:/tinygpt_data/runs/sft/last.pt \
        --prefs D:/tinygpt_data/prefs/prefs.jsonl --out D:/tinygpt_data/runs/dpo

The frozen reference is the model at ``--init``; its log-probabilities of every pair are computed
once up front. Reports the loss, the share of pairs the policy ranks right (implicit-reward
accuracy: 0.5 at the start) and the margin, on the training batches and on a held-out slice
of pairs.
Evaluate the result with scripts/eval_sft.py like any other checkpoint.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import time
from pathlib import Path

import torch

from tinygpt.optim import AdamW, LossScaler
from tinygpt.optim.adamw import split_decay_groups
from tinygpt.posttrain.rl import completion_logprobs, dpo_loss, load_policy, save_policy


def pair_logps(model, pair: dict, grad: bool) -> torch.Tensor:
    """Summed log-probability of (chosen, rejected), shape (2,)."""
    lp, mask = completion_logprobs(model, pair["prefix"], [pair["chosen"], pair["rejected"]], grad)
    return (lp * mask).sum(1)


def anchor(logp_chosen: torch.Tensor, pair: dict) -> torch.Tensor:
    """Per-token negative log-likelihood of the chosen answer (the RPO term of Pang et al. 2024,
    arXiv:2404.19733). The first DPO run (no anchor, lr 1e-5, beta 0.1) pushed the margin to +12
    and ruined the model: the loss only cares about the *difference*, so it can lower the
    likelihood of both answers. This term keeps the chosen answer's likelihood from falling."""
    return -logp_chosen / len(pair["chosen"])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--init", default="D:/tinygpt_data/runs/sft/last.pt")
    p.add_argument("--prefs", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--beta", type=float, default=0.1)
    p.add_argument("--nll", type=float, default=0.0, help="weight of the chosen-answer NLL anchor")
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch", type=int, default=16, help="pairs per optimizer step")
    p.add_argument("--val-frac", type=float, default=0.05)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--max-minutes", type=float, default=0.0)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    pairs = [
        json.loads(line)
        for f in args.prefs
        for line in Path(f).read_text(encoding="utf-8").splitlines()
    ]
    random.Random(args.seed).shuffle(pairs)
    n_val = max(1, int(len(pairs) * args.val_frac))
    val, train = pairs[:n_val], pairs[n_val:]
    print(f"{len(train)} training pairs, {len(val)} held-out pairs", flush=True)

    model, meta = load_policy(args.init, device)
    ref = copy.deepcopy(model).eval()
    for q in ref.parameters():
        q.requires_grad_(False)
    ref_logps = {id(x): pair_logps(ref, x, False) for x in pairs}
    opt = AdamW(split_decay_groups(model, 0.0, args.lr), lr=args.lr)
    clipper = LossScaler(enabled=False)

    def evaluate() -> str:
        model.eval()
        rows = []
        with torch.no_grad():
            for x in val:
                s, r = pair_logps(model, x, False), ref_logps[id(x)]
                rows.append(dpo_loss(s[:1], s[1:], r[:1], r[1:], args.beta)[1])
        model.train()
        return f"held-out pairs: accuracy {sum(r['acc'] for r in rows) / len(rows):.3f}" \
               f"  margin {sum(r['margin'] for r in rows) / len(rows):+.3f}"  # fmt: skip

    print(evaluate(), "(before training)", flush=True)
    model.train()
    t0, step = time.perf_counter(), 0
    steps_per_epoch = max(1, len(train) // args.batch)
    for epoch in range(args.epochs):
        random.Random(args.seed + epoch).shuffle(train)
        for b in range(steps_per_epoch):
            batch = train[b * args.batch : (b + 1) * args.batch]
            for g in opt.param_groups:  # a short linear warmup, then constant
                g["lr"] = args.lr * min(1.0, (step + 1) / 10)
            opt.zero_grad()
            acc = margin = loss_sum = 0.0
            for x in batch:
                s, r = pair_logps(model, x, True), ref_logps[id(x)]
                loss, st = dpo_loss(s[:1], s[1:], r[:1], r[1:], args.beta)
                total = loss + args.nll * anchor(s[0], x)
                (total / len(batch)).backward()
                acc, margin, loss_sum = (
                    acc + st["acc"],
                    margin + st["margin"],
                    loss_sum + loss.item(),
                )
            norm, _ = clipper.unscale_and_clip(model.parameters(), args.clip)
            opt.step()
            step += 1
            if step % 5 == 0:
                n = len(batch)
                minutes = (time.perf_counter() - t0) / 60
                print(
                    f"epoch {epoch} step {step}: loss {loss_sum / n:.4f}  acc {acc / n:.2f}"
                    f"  margin {margin / n:+.3f}  |g| {norm:.2f}  {minutes:.1f} min",
                    flush=True,
                )
            if args.max_minutes and (time.perf_counter() - t0) / 60 >= args.max_minutes:
                break
        print(evaluate(), f"(after epoch {epoch})", flush=True)
    cfg = {**meta["config"], "rl": {"method": "dpo", **vars(args)}}
    path = save_policy(Path(args.out), model, opt, step, cfg)
    print(f"saved {path} (step {step})")


if __name__ == "__main__":
    main()
