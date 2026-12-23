"""Mixture-of-experts feed-forward block (Phase 7): DeepSeekMoE layout, DeepSeek-V3 load balancing.

A dense MLP runs every token through the same weights. A mixture of experts keeps many small MLPs
("experts") and sends each token through only a few of them, so the model owns many more
parameters than any one token uses: total parameters hold the knowledge, active parameters set the
compute per token.

    y = shared(x) + sum over the token's top-k routed experts of  gate_i * expert_i(x)

The design (reasons and numbers in docs/DECISIONS.md D-017):
  * Fine-grained routed experts + one always-on shared expert (DeepSeekMoE, Dai et al. 2024). Many
    small experts let a token combine specialists; the shared expert holds what every token needs,
    so the routed experts do not each have to learn it again.
  * A sigmoid router. The top-k experts are chosen on ``score + bias``; the gate weights are the
    plain scores re-normalised over the chosen k (DeepSeek-V3, 2024).
  * Auxiliary-loss-free load balancing (Wang et al., 2024, used by DeepSeek-V3): ``bias`` is not
    trained. After every optimizer step it is lowered for experts that were overloaded and raised
    for those that were idle. There is no balancing term in the loss, so nothing pulls against the
    language-modelling gradient, and the only knob is the size of the step.
  * Static shapes (capacity, GShard / Switch Transformer): every expert processes exactly
    ``capacity`` slots, so the layer is three batched matmuls and torch.compile sees fixed shapes.
    An expert that is sent more tokens than that drops the LATEST arrivals: their output from that
    expert is 0 (the residual stream and the shared expert still carry them). Evaluation and cached
    decoding use capacity = all tokens, so nothing is dropped and a token's output never depends
    on the other tokens of its batch.

Which optimizer sees what (``optim/build.py``): every expert matrix is an ordinary 2-D weight, so
Muon handles it like any other; the router is a skinny (n_experts x d) matrix and stays on AdamW.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from tinygpt.config import ModelConfig
from tinygpt.model.mlp import SwiGLU


class MoE(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        d = cfg.d_model
        self.n_routed, self.top_k = cfg.moe_n_routed, cfg.moe_top_k
        self.capacity_factor, self.bias_rate = cfg.moe_capacity_factor, cfg.moe_bias_rate
        self.router = nn.Linear(d, self.n_routed, bias=False)
        # Every expert is a plain SwiGLU. They stay separate 2-D matrices (not one 3-D tensor) so
        # that Muon orthogonalises each expert's matrix on its own, as for any other weight.
        self.experts = nn.ModuleList(SwiGLU(d, cfg.moe_expert_dim) for _ in range(self.n_routed))
        self.shared = SwiGLU(d, cfg.moe_shared_dim) if cfg.moe_shared_dim > 0 else None
        # The balancing bias: a buffer, so checkpoints keep it and the optimizer never sees it.
        self.register_buffer("bias", torch.zeros(self.n_routed))
        # Counters of the training forward passes, read and reset by GPT.balance_moe() every step.
        self.register_buffer("load", torch.zeros(self.n_routed), persistent=False)
        self.register_buffer("dropped", torch.zeros(()), persistent=False)

    def capacity(self, n_tokens: int) -> int:
        """Slots per expert: every token's worth when not training, else the quota."""
        if not self.training:
            return n_tokens
        quota = math.ceil(self.capacity_factor * n_tokens * self.top_k / self.n_routed)
        return min(quota, n_tokens)  # a token picks an expert at most once: more is never used

    def route(self, xf: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """xf: (N, d) -> (chosen experts (N, k), their gate weights (N, k), summing to 1)."""
        # fp32 whatever the autocast: the choice of experts is a hard decision and fp16 scores
        # would tie often (the matmul is only N x d x n_experts, so this costs nothing).
        with torch.autocast(device_type=xf.device.type, enabled=False):
            scores = torch.sigmoid(F.linear(xf.float(), self.router.weight.float()))
        # The bias steers WHICH experts are chosen, never HOW MUCH they count: the gates come from
        # the unbiased scores, so balancing does not distort the layer's output.
        idx = torch.topk(scores + self.bias, self.top_k, dim=-1).indices
        gate = scores.gather(1, idx)
        return idx, gate / gate.sum(-1, keepdim=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape, d = x.shape, x.size(-1)
        xf = x.reshape(-1, d)  # (N, d): the batch and time axes do not matter to a token-wise layer
        n, k, e = xf.size(0), self.top_k, self.n_routed
        idx, gate = self.route(xf)

        # One "assignment" = one (token, chosen expert) pair; they arrive token by token. A token's
        # rank is its place in the queue of the expert it was sent to; ranks >= capacity overflow.
        flat_e = idx.reshape(-1)  # (N*k,) the expert of every assignment
        hot = (flat_e.unsqueeze(1) == torch.arange(e, device=x.device)).long()  # (N*k, E)
        arrivals = hot.cumsum(0)  # arrivals[i, j]: assignments expert j has received up to i
        rank = arrivals.gather(1, flat_e.unsqueeze(1)).squeeze(1) - 1  # 0-based place in the queue
        cap = self.capacity(n)
        keep = rank < cap
        slot = torch.where(keep, rank, cap)  # an overflowing assignment goes to the spare slot

        if self.training:  # the counters are only for the balancer and the logs
            self.load.add_(arrivals[-1])
            self.dropped.add_((~keep).sum())

        # Scatter the tokens into a (experts, slots, d) buffer, run all experts as three batched
        # matmuls over their own slot rows, and read each assignment's result back.
        buf = xf.new_zeros(e, cap + 1, d)
        buf[flat_e, slot] = xf.unsqueeze(1).expand(-1, k, -1).reshape(-1, d)
        w_gate = torch.stack([m.w_gate.weight for m in self.experts])  # (E, h, d)
        w_up = torch.stack([m.w_up.weight for m in self.experts])  # (E, h, d)
        w_down = torch.stack([m.w_down.weight for m in self.experts])  # (E, d, h)
        hidden = F.silu(torch.bmm(buf, w_gate.mT)) * torch.bmm(buf, w_up.mT)
        out = torch.bmm(hidden, w_down.mT)  # (E, cap + 1, d)

        picked = out[flat_e, slot].view(n, k, d)  # (N, k, d): each assignment's expert output
        weight = (gate * keep.view(n, k)).unsqueeze(-1)  # a dropped assignment counts 0
        y = (picked * weight.to(picked.dtype)).sum(1)
        if self.shared is not None:
            y = y + self.shared(xf)
        return y.view(shape).to(x.dtype)

    @torch.no_grad()
    def update_bias(self, load: torch.Tensor) -> None:
        """Lower the bias of every expert that got more than its share of assignments, raise the
        others, by a fixed step (DeepSeek-V3). ``load``: assignments per expert, summed over the
        step's micro-batches and over all data-parallel ranks."""
        self.bias.add_(self.bias_rate * torch.sign(load.mean() - load))


def summarize_stats(stats: torch.Tensor) -> tuple[float, float]:
    """(busiest expert's load / the ideal load, share of assignments dropped) from the counts
    that ``GPT.balance_moe`` returns: 1.0 and 0.0 mean perfectly balanced and nothing dropped."""
    load, dropped = stats[:, :-1], stats[:, -1]
    worst = (load.max(dim=1).values / load.mean(dim=1).clamp(min=1.0)).max()
    return worst.item(), (dropped.sum() / load.sum().clamp(min=1.0)).item()
