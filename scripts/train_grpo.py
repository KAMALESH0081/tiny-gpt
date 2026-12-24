"""GRPO on verifiable rewards (Phase 10).

Usage:
    python scripts/train_grpo.py --init D:/tinygpt_data/runs/sft/last.pt \
        --out D:/tinygpt_data/runs/grpo --steps 200

Every step: draw ``--prompts`` conversations (mostly with a story earlier in them), sample
``--group`` answers to each from the current model, score them with posttrain.rewards, turn the
scores into group-relative advantages, and take one gradient step on the policy-gradient loss with
a KL penalty towards the frozen start model. Groups whose answers all score alike are skipped (they
carry no signal). Resumes from ``<out>/last.pt``; stops after ``--max-minutes`` (a spending cap).
Evaluate the result with scripts/eval_sft.py like any other checkpoint.
"""

from __future__ import annotations

import argparse
import copy
import random
import time
from pathlib import Path

import torch

from tinygpt.optim import AdamW, LossScaler
from tinygpt.optim.adamw import split_decay_groups
from tinygpt.posttrain.chat import ChatFormat
from tinygpt.posttrain.rewards import turn_reward
from tinygpt.posttrain.rl import (
    completion_logprobs,
    group_advantages,
    grpo_loss,
    load_policy,
    save_policy,
)
from tinygpt.posttrain.rl_prompts import draw, read_story_exchanges, training_pools
from tinygpt.posttrain.rollout import sample_group
from tinygpt.tokenizer import BPETokenizer
from tinygpt.training.checkpoint import load_checkpoint


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--init", default="D:/tinygpt_data/runs/sft/last.pt")
    p.add_argument("--tokenizer", default="D:/tinygpt_data/sft16k/tokenizer.json")
    p.add_argument("--stories", default="D:/tinygpt_data/raw_sft/tsi_train_head.txt")
    p.add_argument("--out", required=True)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--prompts", type=int, default=16, help="prompts per step")
    p.add_argument("--group", type=int, default=8, help="answers sampled per prompt")
    p.add_argument("--micro", type=int, default=4, help="answers scored per backward pass")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--mixed-frac", type=float, default=0.8)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--beta", type=float, default=0.02, help="weight of the KL penalty")
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--ckpt-every", type=int, default=25)
    p.add_argument("--max-minutes", type=float, default=0.0)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()

    device = torch.device(args.device)
    out = Path(args.out)
    model, meta = load_policy(args.init, device)
    ref = copy.deepcopy(model).eval()
    for q in ref.parameters():
        q.requires_grad_(False)
    opt = AdamW(split_decay_groups(model, 0.0, args.lr), lr=args.lr)
    step = 0
    if (out / "last.pt").exists():  # resume: the start model stays the reference
        ck = load_checkpoint(out / "last.pt")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        step = ck["step"]
        print(f"resumed at step {step}", flush=True)
    fmt = ChatFormat(BPETokenizer.load(args.tokenizer))
    pools = training_pools(fmt, read_story_exchanges(args.stories, limit=3000))
    print(f"pools: {len(pools[0])} tool prompts, {len(pools[1])} mixed prompts", flush=True)
    cfg = {**meta["config"], "rl": {"method": "grpo", **vars(args)}}
    clipper = LossScaler(enabled=False)
    log = out / "metrics.csv"
    out.mkdir(parents=True, exist_ok=True)
    if not log.exists():
        log.write_text("step,reward,reward_mixed,reward_tool,active,kl,grad_norm,tokens,seconds\n")

    t0 = time.perf_counter()
    while step < args.steps:
        ts = time.perf_counter()
        rng = random.Random(args.seed * 1_000_003 + step)
        torch.manual_seed(args.seed * 1_000_003 + step)
        model.eval()
        groups = []  # (case, samples, advantages)
        rewards = {"mixed": [], "tool": []}
        for _ in range(args.prompts):
            case = draw(pools, args.mixed_frac, rng)
            samples = sample_group(model, fmt, case, args.group, args.temperature)
            r = torch.tensor([turn_reward(fmt, case, s) for s in samples])
            rewards["mixed" if case.meta.get("mixed") else "tool"] += r.tolist()
            adv = group_advantages(r).to(
                device
            )  # rewards are CPU floats; the model may be on a GPU
            if adv.abs().sum() > 0:
                groups.append((case, samples, adv))
        n_tokens = sum(len(s) for _, samples, _ in groups for s in samples)
        kl_sum, grad_norm = 0.0, 0.0
        if groups:
            model.train()
            for g in opt.param_groups:  # a short linear warmup, then constant
                g["lr"] = args.lr * min(1.0, (step + 1) / 10)
            opt.zero_grad()
            for case, samples, adv in groups:
                for i in range(0, len(samples), args.micro):
                    chunk = samples[i : i + args.micro]
                    logp, mask = completion_logprobs(model, case.prefix, chunk, grad=True)
                    ref_logp, _ = completion_logprobs(ref, case.prefix, chunk)
                    loss, n, kl = grpo_loss(
                        logp, ref_logp, mask, adv[i : i + args.micro], args.beta
                    )
                    (loss / n_tokens).backward()
                    kl_sum += kl * n.item()
            grad_norm, _ = clipper.unscale_and_clip(model.parameters(), args.clip)
            opt.step()
        step += 1
        allr = rewards["mixed"] + rewards["tool"]
        mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")  # noqa: E731
        row = (step, mean(allr), mean(rewards["mixed"]), mean(rewards["tool"]),
               len(groups) / args.prompts, kl_sum / max(n_tokens, 1), float(grad_norm),
               n_tokens, time.perf_counter() - ts)  # fmt: skip
        with open(log, "a", encoding="utf-8") as f:
            f.write(",".join(f"{v:.6g}" for v in row) + "\n")
        print(f"step {step}: reward {row[1]:.3f} (mixed {row[2]:.3f}, tool {row[3]:.3f})  "
              f"active groups {row[4]:.2f}  kl {row[5]:.4f}  |g| {row[6]:.2f}  {row[8]:.0f}s",
              flush=True)  # fmt: skip
        minutes = (time.perf_counter() - t0) / 60
        done = step >= args.steps or (args.max_minutes and minutes >= args.max_minutes)
        if step % args.ckpt_every == 0 or done:
            save_policy(out, model, opt, step, cfg)
        if done:
            break
    print(f"finished at step {step}")


if __name__ == "__main__":
    main()
