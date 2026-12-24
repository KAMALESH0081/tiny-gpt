"""Preference and reinforcement learning on a finished SFT model (Phase 10): DPO and GRPO.

Both start from what the model itself writes. A *prompt* is the conversation up to an assistant
turn (``eval.tool_eval.Case``); the model samples answers, ``posttrain.rewards`` scores them with a
program, and the models' log-probabilities of those answers drive the update.

DPO (Rafailov et al. 2023). From a pair (chosen, rejected) for the same prompt:
    loss = -log sigmoid( beta * [(log pi(c) - log ref(c)) - (log pi(r) - log ref(r))] )
It raises the chosen answer's probability relative to the frozen reference (the SFT model) and
lowers the rejected one's, with no reward model and no sampling during training. beta (0.1) is how
far the policy may move from the reference.

GRPO (Shao et al. 2024, DeepSeekMath; used by DeepSeek-R1). For each prompt sample a group of K
answers, reward each, and use the group itself as the baseline: advantage = (reward - group mean)
/ group std. There is no value network. Every token of an answer is pushed up or down by its
answer's advantage, plus a KL penalty towards the reference (the k3 estimator of Schulman 2020:
exp(d) - d - 1, always >= 0). With one gradient step per batch of samples the policy that wrote
them is the policy being updated, so PPO's probability ratio is 1 and its gradient is the gradient
of log pi: no clipping is needed (it would only matter with several steps on the same samples).

A group whose answers all earn the same reward has advantage 0 and teaches nothing: GRPO and DPO
can only improve what the model sometimes gets right.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F

from tinygpt.config import ModelConfig
from tinygpt.model import GPT
from tinygpt.training.checkpoint import load_checkpoint, save_checkpoint


def completion_logprobs(
    model: GPT, prefix: list[int], completions: list[list[int]], grad: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-token log-probabilities of several completions of one prefix: (K, T) and the (K, T) 0/1
    mask of real tokens (completions have different lengths and are right-padded). Only the logits
    of the completion positions are computed."""
    p, t = len(prefix), max(len(c) for c in completions)
    device = next(model.parameters()).device
    x = torch.zeros(len(completions), p + t, dtype=torch.long)
    mask = torch.zeros(len(completions), t)
    for k, c in enumerate(completions):
        x[k, :p] = torch.tensor(prefix)
        x[k, p : p + len(c)] = torch.tensor(c)
        mask[k, : len(c)] = 1
    x = x.to(device)
    with torch.set_grad_enabled(grad):
        logits, _ = model(x, logits_from=p - 1)  # position p-1+j predicts the completion's token j
        logp = F.log_softmax(logits[:, :t].float(), dim=-1)
        logp = logp.gather(-1, x[:, p : p + t, None]).squeeze(-1)
    return logp, mask.to(device)


def dpo_loss(
    pi_chosen: torch.Tensor,
    pi_rejected: torch.Tensor,
    ref_chosen: torch.Tensor,
    ref_rejected: torch.Tensor,
    beta: float = 0.1,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Inputs: the *summed* log-probability of each answer, shape (N,)."""
    margin = beta * ((pi_chosen - ref_chosen) - (pi_rejected - ref_rejected))
    loss = -F.logsigmoid(margin).mean()
    return loss, {"acc": (margin > 0).float().mean().item(), "margin": margin.mean().item()}


def group_advantages(rewards: torch.Tensor, scale_std: bool = True) -> torch.Tensor:
    """(reward - mean) / std within one group; all zeros when every reward is the same."""
    centred = rewards - rewards.mean()
    std = rewards.std(unbiased=False)
    if std < 1e-6:
        return torch.zeros_like(rewards)
    return centred / std if scale_std else centred


def grpo_loss(
    logp: torch.Tensor,
    ref_logp: torch.Tensor,
    mask: torch.Tensor,
    advantage: torch.Tensor,
    beta: float = 0.02,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Sum over the group's tokens of  -A * log pi + beta * KL(k3), the token count, and the mean
    KL per token. The caller divides by the token count of the *whole batch* (token-level mean: a
    long answer is not down-weighted, a short one is not inflated)."""
    d = ref_logp - logp
    kl = d.exp() - d - 1
    per_token = (-advantage[:, None] * logp + beta * kl) * mask
    return per_token.sum(), mask.sum(), ((kl * mask).sum() / mask.sum()).item()


# ---------------------------------------------------------------------------- checkpoints
def load_policy(path: str | Path, device: torch.device) -> tuple[GPT, dict]:
    """A model from a training checkpoint (the SFT run's or an RL run's); returns it and the
    checkpoint with the weights and optimizer state dropped."""
    ck = load_checkpoint(Path(path))
    model = GPT(ModelConfig(**ck["config"]["model"]))
    model.load_state_dict(ck["model"])
    meta = {k: v for k, v in ck.items() if k not in ("model", "optimizer")}
    return model.to(device), meta


def save_policy(out: Path, model: GPT, optimizer, step: int, config: dict, name: str = "last.pt"):
    """Same keys as the trainer's checkpoints: scripts/eval_sft.py and scripts/serve.py read it."""
    state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step}
    return save_checkpoint(out, {**state, "config": config}, name=name)
