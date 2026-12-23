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
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from tinygpt.config import ModelConfig
from tinygpt.model.attention import Attention
from tinygpt.model.kv_cache import KVCache
from tinygpt.model.loss import chunked_cross_entropy, softcap_logits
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

    def forward(self, x, rope, cache=None, layer_idx=0, start_pos=0):
        x = x + self.attn(self.attn_norm(x), rope, cache, layer_idx, start_pos)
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

    def new_cache(self, batch_size: int, dtype: torch.dtype | None = None) -> KVCache:
        c = self.cfg
        p = self.tok_emb.weight
        return KVCache(
            c.n_layer, batch_size, c.n_kv_head, c.seq_len, c.head_dim,
            dtype or p.dtype, p.device,
        )  # fmt: skip

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        cache: KVCache | None = None,
        last_only: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """idx: (B, T) token ids. Returns (logits, loss).

        targets: (B, T) next-token ids → mean cross-entropy loss (computed in fp32).
        cache:   if given, ``idx`` holds only the NEW tokens; positions continue from cache.length.
        last_only: return logits of the final position only (cheap decoding).

        With ``cfg.ce_chunk_tokens > 0`` and targets given, the loss is computed chunk by chunk and
        the returned ``logits`` is None (the full logits are never built).
        """
        _, t = idx.shape
        start_pos = cache.length if cache is not None else 0
        if start_pos + t > self.cfg.seq_len:
            raise ValueError(f"sequence length {start_pos + t} exceeds seq_len={self.cfg.seq_len}")

        x = self.tok_emb(idx)
        recompute = self.cfg.checkpoint_blocks and self.training and cache is None
        for i, block in enumerate(self.blocks):
            if recompute and torch.is_grad_enabled():
                x = checkpoint(block, x, self.rope, None, i, 0, use_reentrant=False)
            else:
                x = block(x, self.rope, cache, i, start_pos)
        if cache is not None:
            cache.length = start_pos + t
        x = self.final_norm(x)
        if last_only:
            x = x[:, -1:]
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
            flat = logits.float().reshape(-1, logits.size(-1))
            loss = F.cross_entropy(flat, targets.reshape(-1))
            if self.training and self.cfg.z_loss > 0:
                # z-loss (PaLM, Chowdhery et al. 2022): penalize log(Z)² where Z = Σ exp(logit).
                # Stops logits drifting to huge values (a classic fp16 / late-training instability).
                loss = loss + self.cfg.z_loss * torch.logsumexp(flat, dim=-1).pow(2).mean()
        return logits, loss
