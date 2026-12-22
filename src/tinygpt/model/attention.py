"""Causal self-attention with grouped-query attention (GQA), QK-Norm, RoPE and a KV cache.

GQA (Ainslie et al., 2023): n_head query heads share n_kv_head key/value heads (groups of
n_head / n_kv_head queries per KV head). n_kv_head = n_head is plain multi-head attention (MHA),
n_kv_head = 1 is multi-query attention (MQA). Fewer KV heads → smaller KV cache and faster
decoding, with little quality loss.

QK-Norm (Henry et al., 2020; Dehghani et al., 2023): RMSNorm on q and k per head, before RoPE.
Bounds the attention logits, which prevents softmax saturation/instability. This matters on
fp16 hardware (GTX 1060, T4) where large logits overflow.

Two interchangeable implementations, selected by ``cfg.attn_impl``:
  * "manual": softmax(q k^T / sqrt(d) + causal mask) v written out explicitly: the REFERENCE.
  * "sdpa"  : torch.nn.functional.scaled_dot_product_attention, a fused fast path.
tests/test_model.py asserts both give the same outputs.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from tinygpt.config import ModelConfig
from tinygpt.model.kv_cache import KVCache
from tinygpt.model.norm import RMSNorm
from tinygpt.model.rope import RotaryEmbedding


def causal_mask(t: int, s: int, start_pos: int, device: torch.device) -> torch.Tensor:
    """Bool (t, s) mask, True where attention is allowed. Query i sits at absolute position
    start_pos + i and may see keys j <= start_pos + i."""
    q_pos = torch.arange(t, device=device)[:, None] + start_pos
    k_pos = torch.arange(s, device=device)[None, :]
    return k_pos <= q_pos


def attend_manual(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, start_pos: int
) -> torch.Tensor:
    """Reference attention. q: (B,H,T,hd); k, v: (B,H,S,hd) with S = start_pos + T."""
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(q.shape[-1])
    mask = causal_mask(q.shape[-2], k.shape[-2], start_pos, q.device)
    scores = scores.float().masked_fill(~mask, float("-inf"))  # softmax in fp32 for stability
    return F.softmax(scores, dim=-1).to(q.dtype) @ v


def attend_sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, start_pos: int) -> torch.Tensor:
    t, s = q.shape[-2], k.shape[-2]
    if t == 1:  # decoding one token: it may see every cached key, no mask needed
        return F.scaled_dot_product_attention(q, k, v)
    if start_pos == 0:  # prefill / training: the fused kernel's built-in causal mask
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)
    mask = causal_mask(t, s, start_pos, q.device)  # chunked prefill on top of a cache
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.n_head, self.n_kv_head, self.head_dim = cfg.n_head, cfg.n_kv_head, cfg.head_dim
        self.wq = nn.Linear(cfg.d_model, cfg.n_head * cfg.head_dim, bias=False)
        self.wk = nn.Linear(cfg.d_model, cfg.n_kv_head * cfg.head_dim, bias=False)
        self.wv = nn.Linear(cfg.d_model, cfg.n_kv_head * cfg.head_dim, bias=False)
        self.wo = nn.Linear(cfg.n_head * cfg.head_dim, cfg.d_model, bias=False)  # residual out
        self.q_norm = RMSNorm(cfg.head_dim, cfg.norm_eps) if cfg.qk_norm else None
        self.k_norm = RMSNorm(cfg.head_dim, cfg.norm_eps) if cfg.qk_norm else None

    def forward(
        self,
        x: torch.Tensor,
        rope: RotaryEmbedding,
        cache: KVCache | None = None,
        layer_idx: int = 0,
        start_pos: int = 0,
    ) -> torch.Tensor:
        b, t, _ = x.shape
        q = self.wq(x).view(b, t, self.n_head, self.head_dim).transpose(1, 2)  # (B,H,T,hd)
        k = self.wk(x).view(b, t, self.n_kv_head, self.head_dim).transpose(1, 2)  # (B,Hkv,T,hd)
        v = self.wv(x).view(b, t, self.n_kv_head, self.head_dim).transpose(1, 2)

        if self.q_norm is not None:
            q, k = self.q_norm(q), self.k_norm(k)
        q, k = rope(q, start_pos), rope(k, start_pos)

        if cache is not None:  # store only the (small) n_kv_head keys/values
            k, v = cache.update(layer_idx, k, v, start_pos)

        rep = self.n_head // self.n_kv_head  # GQA: each KV head serves `rep` query heads
        if rep > 1:
            k, v = k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1)

        attend = attend_sdpa if self.cfg.attn_impl == "sdpa" else attend_manual
        out = attend(q, k, v, start_pos)  # (B,H,T,hd)
        return self.wo(out.transpose(1, 2).reshape(b, t, self.n_head * self.head_dim))
