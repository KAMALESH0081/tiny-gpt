"""SwiGLU feed-forward network (Shazeer, 2020, "GLU Variants Improve Transformer").

FFN(x) = W_down( silu(W_gate x) * (W_up x) )

A gated unit: one projection decides *how much* of the other passes through. It consistently
beats a plain GELU MLP at equal compute. With three matrices instead of two, the hidden size
is shrunk to ~8/3 * d_model (instead of 4 * d_model) so the parameter count stays the same.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, ffn_dim: int) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, ffn_dim, bias=False)
        self.w_up = nn.Linear(d_model, ffn_dim, bias=False)
        self.w_down = nn.Linear(ffn_dim, d_model, bias=False)  # residual output projection

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))
