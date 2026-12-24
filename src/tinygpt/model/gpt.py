"""The baseline dense GPT: a modern Llama-style decoder-only transformer (Phase 3).

    tokens → embedding → [ x + Attn(RMSNorm(x)) ; x + MLP(RMSNorm(x)) ] × n_layer
           → RMSNorm → LM head (tied with the embedding) → (soft-capped) logits

The MLP is SwiGLU by default (ReLU² or a mixture of experts, model/moe.py, optional). Every
feature is a ModelConfig flag so later phases can ablate it; MLA and MTP would slot into Attention
and the head without changing this skeleton.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from tinygpt.config import ModelConfig
from tinygpt.model.attention import Attention, segment_causal_mask, segment_positions
from tinygpt.model.kv_cache import KVCache, StaticKVCache
from tinygpt.model.loss import chunked_cross_entropy, masked_cross_entropy, softcap_logits
from tinygpt.model.mlp import make_mlp
from tinygpt.model.moe import MoE
from tinygpt.model.norm import RMSNorm
from tinygpt.model.rope import RotaryEmbedding


class Block(nn.Module):
    """Pre-norm transformer block with two residual branches."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.attn = Attention(cfg)
        self.mlp_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.mlp = make_mlp(cfg)

    def forward(self, x, rope, cache=None, layer_idx=0, start_pos=0, positions=None, mask=None):
        x = x + self.attn(self.attn_norm(x), rope, cache, layer_idx, start_pos, positions, mask)
        return x + self.mlp(self.mlp_norm(x))


class GPT(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.rope = RotaryEmbedding(cfg.head_dim, cfg.seq_len, cfg.rope_theta)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.final_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self._init_weights()
        if cfg.tie_embeddings:  # Press & Wolf 2017: one matrix is both input and output table
            self.lm_head.weight = self.tok_emb.weight

    def _init_weights(self) -> None:
        std = self.cfg.init_std
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, mean=0.0, std=std)
        # Scaled residual-output init (GPT-2): every block adds 2 branches to the residual
        # stream, so shrink their output projections by 1/sqrt(2 * n_layer) to keep the stream's
        # variance from growing with depth at initialization.
        res_std = std / math.sqrt(2 * self.cfg.n_layer)
        for name, p in self.named_parameters():
            # (w_down is the MLP's output projection; an MoE block has one per expert + the shared)
            if name.endswith(("attn.wo.weight", "w_down.weight")):
                nn.init.normal_(p, mean=0.0, std=res_std)
        if self.cfg.head_zero_init:  # (config guarantees the head is untied)
            nn.init.zeros_(self.lm_head.weight)  # all first logits are 0: loss starts at ln(V)

    def num_parameters(self) -> int:
        """Total parameters, counting a tied embedding/head matrix once."""
        return sum(p.numel() for p in self.parameters())

    def moe_layers(self) -> list[MoE]:
        return [b.mlp for b in self.blocks if isinstance(b.mlp, MoE)]

    def num_active_parameters(self) -> int:
        """Parameters one token uses: all of them minus the routed experts it is not sent to
        (the router and the shared expert count; equal to ``num_parameters()`` when dense)."""
        total = self.num_parameters()
        for moe in self.moe_layers():
            per_expert = sum(p.numel() for p in moe.experts[0].parameters())
            total -= (moe.n_routed - moe.top_k) * per_expert
        return total

    @torch.no_grad()
    def balance_moe(self, all_reduce: Callable[[torch.Tensor], None] | None = None):
        """One load-balancing step for every MoE layer; call it after each optimizer step.

        Takes the per-expert loads counted by the forward passes since the last call, sums them
        over the data-parallel ranks (``all_reduce``: sums a tensor over the ranks in place; every
        rank must apply the same update or the replicas would route differently), moves each
        layer's routing bias and resets the counters. Returns the (layers, experts + 1) counts,
        the last column being the dropped assignments, for logging; None without MoE layers.
        """
        moes = self.moe_layers()
        if not moes:
            return None
        stats = torch.stack([torch.cat([m.load, m.dropped.reshape(1)]) for m in moes])
        if all_reduce is not None:
            all_reduce(stats)
        for m, row in zip(moes, stats, strict=True):
            m.update_bias(row[:-1])
            m.load.zero_()
            m.dropped.zero_()
        return stats

    def new_cache(
        self, batch_size: int, dtype: torch.dtype | None = None, static: bool = False
    ) -> KVCache:
        """``static``: a StaticKVCache for the fixed-shape decode step (inference/static_decode)."""
        c = self.cfg
        p = self.final_norm.weight  # not tok_emb: an int8-quantized model has no float embedding
        return (StaticKVCache if static else KVCache)(
            c.n_layer, batch_size, c.n_kv_head, c.seq_len, c.head_dim,
            dtype or p.dtype, p.device,
        )  # fmt: skip

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        cache: KVCache | None = None,
        last_only: bool = False,
        segment_ids: torch.Tensor | None = None,
        logits_from: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """idx: (B, T) token ids. Returns (logits, loss).

        targets: (B, T) next-token ids → mean cross-entropy loss (computed in fp32). A target of
                 -100 is skipped and the mean is over the rest (SFT trains on the answer only).
        cache:   if given, ``idx`` holds only the NEW tokens; positions continue from cache.length.
        last_only: return logits of the final position only (cheap decoding).
        segment_ids: (B, T), packed training rows: tokens with equal ids belong to one conversation.
                 Attention stays inside a segment and RoPE restarts at 0 in each (training only).
        logits_from: return the logits of positions ``logits_from`` onwards only (no targets). RL
                 scores a short answer after a long prompt and has no use for the prompt's logits.

        With ``cfg.ce_chunk_tokens > 0`` and targets given, the loss is computed chunk by chunk and
        the returned ``logits`` is None (the full logits are never built).
        """
        _, t = idx.shape
        start_pos = cache.length if cache is not None else 0
        if start_pos + t > self.cfg.seq_len:
            raise ValueError(f"sequence length {start_pos + t} exceeds seq_len={self.cfg.seq_len}")

        positions = mask = None
        if segment_ids is not None:
            if cache is not None:
                raise ValueError(
                    "segment_ids (packed training rows) cannot be used with a KV cache"
                )
            positions, mask = segment_positions(segment_ids), segment_causal_mask(segment_ids)
        elif cache is not None and getattr(cache, "decode_pos", None) is not None:
            # fixed-shape decode step: the position is a tensor, the cache is read whole and the
            # not-yet-written positions are masked out (see StaticKVCache)
            positions = cache.decode_pos[:, None]  # (1, 1): broadcasts over the batch
            mask = (torch.arange(cache.max_len, device=idx.device) <= cache.decode_pos)[
                None, None, None, :
            ]

        x = self.tok_emb(idx)
        recompute = self.cfg.checkpoint_blocks and self.training and cache is None
        for i, block in enumerate(self.blocks):
            if recompute and torch.is_grad_enabled():
                x = checkpoint(
                    block, x, self.rope, None, i, 0, positions, mask, use_reentrant=False
                )
            else:
                x = block(x, self.rope, cache, i, start_pos, positions, mask)
        if cache is not None:
            cache.length = start_pos + t
        x = self.final_norm(x)
        if last_only:
            x = x[:, -1:]
        elif logits_from:
            x = x[:, logits_from:]
        if targets is not None and self.cfg.ce_chunk_tokens > 0 and not last_only:
            z = self.cfg.z_loss if self.training else 0.0
            loss = chunked_cross_entropy(
                x, self.lm_head.weight, targets, self.cfg.ce_chunk_tokens, z,
                self.cfg.logit_softcap,
            )  # fmt: skip
            return None, loss
        logits = softcap_logits(self.lm_head(x), self.cfg.logit_softcap)  # no-op when cap = 0

        loss = None
        if targets is not None:
            # z-loss (PaLM, Chowdhery et al. 2022): penalize log(Z)² where Z = Σ exp(logit).
            # Stops logits drifting to huge values (a classic fp16 / late-training instability).
            z = self.cfg.z_loss if self.training else 0.0
            loss = masked_cross_entropy(logits.float(), targets, z)
        return logits, loss
