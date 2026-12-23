"""Feed-forward networks: SwiGLU (the baseline) and squared ReLU (a Phase 6 ablation).

SwiGLU (Shazeer, 2020, "GLU Variants Improve Transformer"):
    FFN(x) = W_down( silu(W_gate x) * (W_up x) )
A gated unit: one projection decides *how much* of the other passes through. It consistently
beats a plain GELU MLP at equal compute. With three matrices instead of two, the hidden size
is shrunk to ~8/3 * d_model (instead of 4 * d_model) so the parameter count stays the same.

ReLU² (Primer, So et al., 2021, "Primer: Searching for Efficient Transformers for Language
Modeling"; also used in Nemotron-4 and the modded-nanogpt speedrun):
    FFN(x) = W_down( relu(W_up x)^2 )
Two matrices, hidden size 4 * d_model, so the parameter count equals SwiGLU's. Squaring makes the
activation smooth at 0 and sparse (negative inputs give exactly 0). Whether that beats gating at
our scale is a measured question (docs/EXPERIMENTS.md).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from tinygpt.config import ModelConfig


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, ffn_dim: int) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, ffn_dim, bias=False)
        self.w_up = nn.Linear(d_model, ffn_dim, bias=False)
        self.w_down = nn.Linear(ffn_dim, d_model, bias=False)  # residual output projection

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class ReLU2MLP(nn.Module):
    def __init__(self, d_model: int, ffn_dim: int) -> None:
        super().__init__()
        self.w_up = nn.Linear(d_model, ffn_dim, bias=False)
        self.w_down = nn.Linear(ffn_dim, d_model, bias=False)  # residual output projection

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.relu(self.w_up(x)).square())


def make_mlp(cfg: ModelConfig) -> nn.Module:
    """The feed-forward block selected by ``cfg.mlp``."""
    if cfg.mlp == "moe":
        from tinygpt.model.moe import MoE  # imported here: moe.py itself builds on SwiGLU

        return MoE(cfg)
    if cfg.mlp == "relu2":
        return ReLU2MLP(cfg.d_model, cfg.ffn_dim)
    return SwiGLU(cfg.d_model, cfg.ffn_dim)
