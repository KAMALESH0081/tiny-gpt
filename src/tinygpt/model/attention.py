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

Packed rows (Phase 9): to waste no compute on padding, supervised fine-tuning puts several short
conversations into one row. Attention must then never cross from one conversation into the next,
or the answer to one prompt would depend on whichever unrelated chat happens to sit before it.
``segment_ids`` (one id per token, equal inside a conversation) gives a block-diagonal causal mask,
and ``segment_positions`` makes RoPE restart at 0 in every conversation. The same idea as the
"packing with masking" of Llama 3 (2024) and of document masking in long-context pre-training.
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


def segment_positions(segment_ids: torch.Tensor) -> torch.Tensor:
    """(B, T) segment ids -> (B, T) position of each token inside its own segment.

    A segment is a run of equal ids, e.g. [1,1,1,2,2,3,0,0] -> [0,1,2,0,1,0,0,1] (0 marks padding;
    it forms a run of its own and its positions are never used for anything)."""
    idx = torch.arange(segment_ids.shape[1], device=segment_ids.device).expand_as(segment_ids)
    starts = torch.ones_like(segment_ids, dtype=torch.bool)
    starts[:, 1:] = segment_ids[:, 1:] != segment_ids[:, :-1]
    first = torch.where(starts, idx, torch.zeros_like(idx)).cummax(dim=1).values
    return idx - first


def segment_causal_mask(segment_ids: torch.Tensor) -> torch.Tensor:
    """(B, T) segment ids -> (B, 1, T, T) bool mask, True where query i may attend key j: j <= i
    and both lie in the same segment. The diagonal is always allowed, so no row is empty (an empty
    row would make the softmax NaN, and one NaN value poisons every query that multiplies it)."""
    t = segment_ids.shape[1]
    same = segment_ids[:, :, None] == segment_ids[:, None, :]
    return (same & causal_mask(t, t, 0, segment_ids.device))[:, None]


def attend_manual(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    start_pos: int,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Reference attention. q: (B,H,T,hd); k, v: (B,H,S,hd) with S = start_pos + T.
    ``mask`` (B,1,T,S) replaces the plain causal mask (packed rows)."""
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(q.shape[-1])
    if mask is None:
        mask = causal_mask(q.shape[-2], k.shape[-2], start_pos, q.device)
    scores = scores.float().masked_fill(~mask, float("-inf"))  # softmax in fp32 for stability
    return F.softmax(scores, dim=-1).to(q.dtype) @ v


def attend_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    start_pos: int,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    t, s = q.shape[-2], k.shape[-2]
    if mask is not None:  # packed rows: an explicit mask, so no is_causal fast path
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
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
        positions: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, t, _ = x.shape
        q = self.wq(x).view(b, t, self.n_head, self.head_dim).transpose(1, 2)  # (B,H,T,hd)
        k = self.wk(x).view(b, t, self.n_kv_head, self.head_dim).transpose(1, 2)  # (B,Hkv,T,hd)
        v = self.wv(x).view(b, t, self.n_kv_head, self.head_dim).transpose(1, 2)

        if self.q_norm is not None:
            q, k = self.q_norm(q), self.k_norm(k)
        q, k = rope(q, start_pos, positions), rope(k, start_pos, positions)

        if cache is not None:  # store only the (small) n_kv_head keys/values
            k, v = cache.update(layer_idx, k, v, start_pos)

        rep = self.n_head // self.n_kv_head  # GQA: each KV head serves `rep` query heads
        if rep > 1:
            k, v = k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1)

        attend = attend_sdpa if self.cfg.attn_impl == "sdpa" else attend_manual
        out = attend(q, k, v, start_pos, mask)  # (B,H,T,hd)
        return self.wo(out.transpose(1, 2).reshape(b, t, self.n_head * self.head_dim))
