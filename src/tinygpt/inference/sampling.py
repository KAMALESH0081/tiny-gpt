"""Token sampling strategies, written from scratch (Phase 3).

Given next-token logits (B, V), pick the next token. Filters are applied in this order:
temperature → top-k → top-p → min-p → softmax → multinomial draw.

  * temperature T: softmax(logits / T). T→0 is greedy, T=1 the model's own distribution,
    T>1 flatter/more random.
  * top-k (Fan et al., 2018): keep only the k most likely tokens.
  * top-p / nucleus (Holtzman et al., 2020): keep the smallest set of tokens whose probability
    mass reaches p, so the candidate count adapts to the model's confidence.
  * min-p (Nguyen et al., 2024): drop tokens with prob < min_p * (prob of the best token).
"""

from __future__ import annotations

import torch


def filter_logits(
    logits: torch.Tensor,
    top_k: int | None = None,
    top_p: float | None = None,
    min_p: float | None = None,
) -> torch.Tensor:
    """Return logits with filtered-out tokens set to -inf. Input/output shape (B, V)."""
    neg_inf = float("-inf")
    if top_k is not None and 0 < top_k < logits.size(-1):
        kth = torch.topk(logits, top_k, dim=-1).values[..., -1:]
        logits = logits.masked_fill(logits < kth, neg_inf)
    if top_p is not None and top_p < 1.0:
        sorted_logits, order = torch.sort(logits, descending=True, dim=-1)
        probs = torch.softmax(sorted_logits, dim=-1)
        # Drop a token if the mass of the tokens *before* it already reaches top_p; this always
        # keeps at least the most likely token.
        drop_sorted = (probs.cumsum(dim=-1) - probs) >= top_p
        drop = torch.zeros_like(drop_sorted).scatter(-1, order, drop_sorted)
        logits = logits.masked_fill(drop, neg_inf)
    if min_p is not None and min_p > 0.0:
        probs = torch.softmax(logits, dim=-1)
        logits = logits.masked_fill(probs < min_p * probs.max(dim=-1, keepdim=True).values, neg_inf)
    return logits


def sample_logits(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    min_p: float | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample one token id per row of ``logits`` (B, V) → (B,) int64."""
    logits = logits.float()
    if temperature <= 0.0:
        return logits.argmax(dim=-1)
    logits = filter_logits(logits / temperature, top_k, top_p, min_p)
    probs = torch.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1)
