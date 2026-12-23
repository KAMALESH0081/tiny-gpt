"""Rotary position embeddings, RoPE (Su et al., 2021, "RoFormer").

Idea: instead of adding a position vector to the input, *rotate* each (even, odd)-style pair of
query/key dimensions by an angle proportional to the token position. Pair i rotates with
frequency theta^(-2i/d): fast pairs resolve nearby tokens, slow pairs resolve distant ones.

The key property (tested in tests/test_model.py): the dot product <rot(q, m), rot(k, n)> depends
only on the *relative* distance m - n, so attention is translation-invariant, with no learned
position table, and it extrapolates better than absolute embeddings.

Implementation notes
  * "Half-split" layout (Llama/NeoX): pair dimension j with dimension j + d/2 instead of
    interleaving. Mathematically equivalent up to a fixed permutation of channels, but it is
    two contiguous slices instead of strided access.
  * cos/sin tables are precomputed once for ``max_seq_len`` positions.
  * ``start_pos`` lets the KV cache rotate a single new token at its *absolute* position.
  * ``positions`` gives every token its own position instead: a packed training row holds several
    conversations back to back, and each must be rotated as if it started at position 0.
"""

from __future__ import annotations

import torch
from torch import nn


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, max_seq_len: int, theta: float = 10_000.0) -> None:
        super().__init__()
        if head_dim % 2:
            raise ValueError("head_dim must be even for RoPE")
        inv_freq = 1.0 / theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        angles = torch.outer(torch.arange(max_seq_len, dtype=torch.float32), inv_freq)  # (T, d/2)
        # Non-persistent: derived from the config, so it is not stored in checkpoints.
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)
        self.max_seq_len = max_seq_len

    def forward(
        self, x: torch.Tensor, start_pos: int = 0, positions: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Rotate ``x`` of shape (..., T, head_dim) for positions start_pos .. start_pos+T-1, or,
        when ``positions`` (B, T) is given, token t of row b at positions[b, t]. ``x`` must then
        be (B, H, T, head_dim)."""
        t = x.shape[-2]
        if positions is not None:
            cos, sin = self.cos[positions][:, None], self.sin[positions][:, None]  # (B,1,T,d/2)
        else:
            if start_pos + t > self.max_seq_len:
                raise ValueError(f"position {start_pos + t} exceeds max_seq_len={self.max_seq_len}")
            cos = self.cos[start_pos : start_pos + t]
            sin = self.sin[start_pos : start_pos + t]
        x1, x2 = x.float().chunk(2, dim=-1)
        out = torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)
        return out.to(x.dtype)
