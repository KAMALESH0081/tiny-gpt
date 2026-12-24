"""Pre-allocated key/value cache for fast autoregressive generation.

Without a cache, generating token t recomputes keys and values for all t-1 earlier tokens:
O(T²) work per sequence. Keys/values of past tokens never change (causal attention), so we
store them once and each new token only computes its own k, v and attends to the stored ones.

Size: 2 (k and v) * n_layer * n_kv_head * head_dim * bytes, per token. GQA shrinks it by
n_head / n_kv_head; MLA (Phase 7) shrinks it further by caching a low-rank latent instead.
Stored keys are *after* RoPE, so they are never re-rotated.
"""

from __future__ import annotations

import torch


class KVCache:
    def __init__(
        self,
        n_layer: int,
        batch_size: int,
        n_kv_head: int,
        max_len: int,
        head_dim: int,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str = "cpu",
    ) -> None:
        shape = (n_layer, batch_size, n_kv_head, max_len, head_dim)
        self.k = torch.zeros(shape, dtype=dtype, device=device)
        self.v = torch.zeros(shape, dtype=dtype, device=device)
        self.max_len = max_len
        self.length = 0  # number of tokens already stored (same for every layer)

    def update(
        self, layer: int, k: torch.Tensor, v: torch.Tensor, start: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Write new k, v (B, n_kv, T, hd) at `start..` and return all keys/values so far."""
        end = start + k.shape[2]
        if end > self.max_len:
            raise ValueError(f"KV cache overflow: {end} > {self.max_len}")
        self.k[layer, :, :, start:end] = k
        self.v[layer, :, :, start:end] = v
        return self.k[layer, :, :, :end], self.v[layer, :, :, :end]

    def reset(self) -> None:
        self.length = 0

    @property
    def nbytes(self) -> int:
        return (self.k.numel() + self.v.numel()) * self.k.element_size()


class StaticKVCache(KVCache):
    """A cache whose decode step has fixed shapes, so that a CUDA graph can record it (Phase 11).

    Normal decoding slices the cache ``[:end]``, so the shapes grow every step and nothing can be
    recorded. Here a decode step (one new token) writes its key/value at the position held in the
    tensor ``decode_pos`` (``index_copy_``) and attends over the whole cache with a mask that hides
    the positions after it (``GPT.forward`` builds the mask). The prefill (``decode_pos`` None)
    behaves exactly like KVCache."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.decode_pos: torch.Tensor | None = None  # (1,) long, on the cache's device

    def update(
        self, layer: int, k: torch.Tensor, v: torch.Tensor, start: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.decode_pos is None:
            return super().update(layer, k, v, start)
        self.k[layer].index_copy_(2, self.decode_pos, k)
        self.v[layer].index_copy_(2, self.decode_pos, v)
        return self.k[layer], self.v[layer]
