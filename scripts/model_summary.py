"""Print a parameter breakdown, KV-cache sizes and a quick CPU forward/backward timing.

Usage:
    python scripts/model_summary.py configs/base.yaml
    python scripts/model_summary.py configs/base.yaml model.n_kv_head=6   # compare MHA vs GQA
"""

from __future__ import annotations

import argparse
import time

import torch

from tinygpt.config import ConfigError, load_config
from tinygpt.model import GPT


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("config")
    p.add_argument("overrides", nargs="*")
    p.add_argument("--time", action="store_true", help="time one forward+backward on the CPU")
    args = p.parse_args()
    try:
        cfg = load_config(args.config, args.overrides)
    except ConfigError as e:
        raise SystemExit(f"Config error: {e}") from None

    m = cfg.model
    model = GPT(m)
    groups = {
        "token embedding" + (" (tied head)" if m.tie_embeddings else ""): (
            model.tok_emb.weight.numel()
        ),
        "attention": sum(p.numel() for b in model.blocks for p in b.attn.parameters()),
        f"mlp ({m.mlp})": sum(p.numel() for b in model.blocks for p in b.mlp.parameters()),
        "norms": sum(
            p.numel() for n, p in model.named_parameters() if "norm" in n and "attn.q" not in n
        ),
    }
    if not m.tie_embeddings:
        groups["lm head (untied)"] = model.lm_head.weight.numel()
    total = model.num_parameters()
    active = model.num_active_parameters()
    print(f"parameters: {total / 1e6:.2f}M  (estimate {m.num_params_estimate() / 1e6:.2f}M)")
    if active != total:
        print(f"active per token: {active / 1e6:.2f}M  ({100 * active / total:.0f}% of the total)")
    for k, v in groups.items():
        print(f"  {k:30s} {v / 1e6:7.2f}M  {100 * v / total:5.1f}%")
    print(f"head_dim={m.head_dim}  heads={m.n_head}  kv_heads={m.n_kv_head}  ffn_dim={m.ffn_dim}")
    per_tok = m.kv_cache_bytes_per_token(2)
    print(
        f"KV cache (fp16): {per_tok / 1024:.1f} KiB/token -> {per_tok * m.seq_len / 2**20:.1f} MiB "
        f"for one {m.seq_len}-token sequence"
    )
    mha = m.kv_cache_bytes_per_token(2) * m.n_head // m.n_kv_head
    print(f"  (plain MHA would need {mha / 1024:.1f} KiB/token, {m.n_head // m.n_kv_head}x more)")
    flops_tok = 6 * (active - model.tok_emb.weight.numel() + m.vocab_size * m.d_model)
    print(f"training FLOPs/token ~ 6N = {flops_tok / 1e6:.0f} MFLOPs (+ attention)")

    if args.time:
        x = torch.randint(0, m.vocab_size, (2, min(256, m.seq_len)))
        t0 = time.perf_counter()
        _, loss = model(x, x)
        loss.backward()
        dt = time.perf_counter() - t0
        print(f"CPU fwd+bwd on {x.numel()} tokens: {dt:.2f}s ({x.numel() / dt:.0f} tok/s)")


if __name__ == "__main__":
    main()
