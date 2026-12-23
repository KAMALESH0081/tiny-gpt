"""Chunked cross-entropy: the loss without ever holding all the logits (Phase 5).

The LM head turns every token's hidden vector (d = 384) into a score for each vocabulary word
(V = 16,384). For one micro-batch of 16 x 1024 tokens that is 268M numbers: 0.5 GB in fp16, then
1 GB again as the fp32 copy the loss needs, plus the softmax and its gradient. On a T4 this one
tensor decides the peak memory (7 GB for a 19M-parameter model) and the largest micro-batch.

Fix: split the tokens into chunks, compute logits -> loss for one chunk at a time, and wrap each
chunk in activation checkpointing, so autograd keeps only that chunk's *input* and recomputes its
logits when the backward pass reaches it. Extra memory drops from O(tokens x V) to O(chunk x V).

The price is one extra LM-head matmul (the recompute), a few percent of a training step here. The
math is unchanged, so the result equals the plain loss up to float rounding; tests check loss and
gradients. Liger-Kernel's fused linear cross-entropy and Apple's Cut Cross-Entropy go further by
fusing this into one GPU kernel; the idea of never materializing the logits is the same.

Masked targets (Phase 9): a target equal to ``IGNORE_INDEX`` contributes nothing, and the loss is
the mean over the targets that DO count. Supervised fine-tuning trains only on the assistant's
tokens, so most positions are masked; dividing by all positions instead would shrink the loss (and
the gradient) by the fraction masked, differently in every batch.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

IGNORE_INDEX = -100  # F.cross_entropy's own default: padding / tokens the loss does not train on


def masked_cross_entropy(logits: torch.Tensor, targets: torch.Tensor, z_loss: float = 0.0):
    """Mean cross-entropy over the targets that are not IGNORE_INDEX (all of them in pre-training),
    plus the PaLM z-loss over the same positions. logits: (..., V) in fp32; targets: (...).

    Zero when every target is ignored (a plain mean would be 0/0 = NaN)."""
    flat = logits.reshape(-1, logits.size(-1))
    t = targets.reshape(-1)
    valid = t != IGNORE_INDEX
    n = valid.sum().clamp(min=1)
    total = F.cross_entropy(flat, t, reduction="sum")  # skips IGNORE_INDEX targets by itself
    if z_loss > 0:
        total = total + z_loss * (torch.logsumexp(flat, dim=-1).pow(2) * valid).sum()
    return total / n


def softcap_logits(logits: torch.Tensor, cap: float) -> torch.Tensor:
    """Final-logit soft-capping (Gemma 2, 2024): ``cap * tanh(logits / cap)``.

    Behaves like the identity for |logit| << cap and saturates smoothly at +-cap, so no single
    logit can run away (a source of late-training loss spikes). Computed in fp32. ``cap`` = 0
    means off."""
    if cap <= 0:
        return logits
    return cap * torch.tanh(logits.float() / cap)


def chunked_cross_entropy(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    chunk_tokens: int,
    z_loss: float = 0.0,
    softcap: float = 0.0,
) -> torch.Tensor:
    """Mean cross-entropy of ``hidden @ weight.T`` against ``targets``, ``chunk_tokens`` at a time.

    hidden: (..., d) final hidden states; weight: (V, d) LM-head matrix; targets: (...) token ids
    (``IGNORE_INDEX`` entries are skipped, and the mean is over the others).
    z_loss > 0 adds the PaLM penalty z_loss * mean(logsumexp(logits)^2) (training only).
    softcap > 0 squashes the logits with ``softcap_logits`` before the loss (z-loss sees the
    capped logits too).
    """
    h = hidden.reshape(-1, hidden.size(-1))
    t = targets.reshape(-1)
    n = h.size(0)

    def piece(h_c: torch.Tensor, t_c: torch.Tensor) -> torch.Tensor:
        logits = F.linear(
            h_c, weight
        ).float()  # under autocast: fp16 matmul, then fp32 for the loss
        logits = softcap_logits(logits, softcap)
        total = F.cross_entropy(logits, t_c, reduction="sum")  # skips IGNORE_INDEX targets
        if z_loss > 0:
            z = torch.logsumexp(logits, dim=-1).pow(2)
            total = total + z_loss * (z * (t_c != IGNORE_INDEX)).sum()
        return total

    total = h.new_zeros((), dtype=torch.float32)
    for i in range(0, n, chunk_tokens):
        h_c, t_c = h[i : i + chunk_tokens], t[i : i + chunk_tokens]
        if torch.is_grad_enabled() and (h_c.requires_grad or weight.requires_grad):
            total = total + checkpoint(piece, h_c, t_c, use_reentrant=False)
        else:  # evaluation: nothing to recompute
            total = total + piece(h_c, t_c)
    return total / (t != IGNORE_INDEX).sum().clamp(min=1)
