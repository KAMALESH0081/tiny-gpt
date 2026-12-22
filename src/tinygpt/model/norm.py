"""RMSNorm (Zhang & Sennrich, 2019): LayerNorm without mean-centering and without bias.

y = x / sqrt(mean(x²) + eps) * weight

Why: re-centering contributes little, and dropping it saves a reduction and a parameter vector
while training just as well (used by Llama, Gemma, DeepSeek, ...). Pre-norm placement (norm
*inside* the residual branch, before attention/MLP) keeps the residual stream an unobstructed
"gradient highway", which is what makes deep nets trainable without careful warm-up.
"""

from __future__ import annotations

import torch
from torch import nn


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Always normalize in fp32: squaring fp16 activations overflows above ~256.
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x * self.weight.float()).to(dtype)
