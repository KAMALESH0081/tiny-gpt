"""Sampling several answers to one prompt (Phase 10): the raw material of DPO pairs and GRPO."""

from __future__ import annotations

import torch

from tinygpt.eval.tool_eval import Case
from tinygpt.inference import generate
from tinygpt.model import GPT
from tinygpt.posttrain.chat import ChatFormat


@torch.no_grad()
def sample_group(
    model: GPT,
    fmt: ChatFormat,
    case: Case,
    n: int,
    temperature: float = 1.0,
    top_k: int | None = None,
    slack: int = 24,
) -> list[list[int]]:
    """``n`` independent samples of the turn that follows ``case.prefix``, each cut after its first
    <|end|> (a sample that never ends is returned as it is: the reward gives it 0). The budget is
    the gold turn's length plus ``slack`` tokens, like the evaluation's: a turn that runs on that
    much longer than the answer has failed anyway, and it keeps the rollouts cheap."""
    device = next(model.parameters()).device
    room = min(len(case.gold) + slack, model.cfg.seq_len - len(case.prefix))
    prompt = torch.tensor([case.prefix], device=device).repeat(n, 1)
    out = generate(model, prompt, room, temperature=temperature, top_k=top_k, eos_id=fmt.end)
    samples = []
    for row in out[:, len(case.prefix) :].tolist():
        samples.append(row[: row.index(fmt.end) + 1] if fmt.end in row else row)
    return samples
