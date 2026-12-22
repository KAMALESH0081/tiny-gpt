"""Autoregressive text generation with an optional KV cache (Phase 3)."""

from __future__ import annotations

import torch

from tinygpt.inference.sampling import sample_logits
from tinygpt.model import GPT


@torch.no_grad()
def generate(
    model: GPT,
    prompt: torch.Tensor,
    max_new_tokens: int,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    min_p: float | None = None,
    eos_id: int | None = None,
    use_cache: bool = True,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Extend ``prompt`` (B, T) by up to ``max_new_tokens`` tokens; returns (B, T + new).

    use_cache=True : prefill the prompt once, then feed one token per step (O(T) per step).
    use_cache=False: recompute the whole sequence every step (O(T²)); kept as the reference
                     that the cached path must match exactly.
    Rows that already produced ``eos_id`` keep emitting it; generation ends when all are done.
    """
    was_training = model.training
    model.eval()
    seq_len = model.cfg.seq_len
    if prompt.size(1) + max_new_tokens > seq_len:
        raise ValueError(f"prompt + max_new_tokens exceeds the model's seq_len={seq_len}")

    idx = prompt
    done = torch.zeros(idx.size(0), dtype=torch.bool, device=idx.device)
    cache = model.new_cache(idx.size(0)) if use_cache else None
    step_input = idx  # with a cache only the not-yet-seen tokens are fed

    for _ in range(max_new_tokens):
        logits, _ = model(step_input, cache=cache, last_only=True)
        nxt = sample_logits(logits[:, -1], temperature, top_k, top_p, min_p, generator)
        if eos_id is not None:
            nxt = torch.where(done, torch.full_like(nxt, eos_id), nxt)
            done = done | (nxt == eos_id)
        idx = torch.cat([idx, nxt[:, None]], dim=1)
        step_input = nxt[:, None] if use_cache else idx
        if eos_id is not None and bool(done.all()):
            break

    model.train(was_training)
    return idx
