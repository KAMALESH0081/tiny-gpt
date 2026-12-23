"""Packed supervised-fine-tuning data on disk, and the loader the trainer reads it with (Phase 9).

A split is three memory-mapped arrays of the same shape (rows, seq_len + 1):
    <split>.tokens.npy  uint16  token ids, padded with <|pad|>
    <split>.seg.npy     uint8   which conversation inside the row a token belongs to (0 = padding)
    <split>.mask.npy    uint8   1 where the loss trains on the token (the assistant's turns)
plus a ``meta.json`` for the whole folder. ``SFTData`` has the interface of ``TokenShards``
(``get_batch`` / ``eval_batches`` / ``meta``) so the trainer treats the two alike; the difference is
that a batch is ``(x, y, segment_ids)`` and ``y`` is -100 wherever the loss must not look.

A target y[j] = tokens[j + 1] counts only if it is an assistant token (mask) AND in the same
conversation as the token that predicts it (seg): the first token of a conversation is never
predicted from the end of the previous one.

Same determinism rule as pre-training (D-007): batch ``step`` is a pure function of (seed, step),
here "rows [step * B, (step + 1) * B) of the stream of epochs, each epoch being its own seeded
shuffle of all rows". A resumed run therefore reads exactly the rows an uninterrupted run would.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch

from tinygpt.model.loss import IGNORE_INDEX
from tinygpt.posttrain.packing import Packed
from tinygpt.tokenizer import BPETokenizer

ARRAYS = ("tokens", "seg", "mask")


def valid_targets(seg: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """(rows, W) arrays -> (rows, W - 1) bool: does the loss train on predicting token j + 1?"""
    return (mask[:, 1:] > 0) & (seg[:, 1:] == seg[:, :-1])


class SFTData:
    """Read-only view over one packed split (``train``, ``val_tools``, ...)."""

    def __init__(self, data_dir: str | Path, split: str) -> None:
        self.data_dir = Path(data_dir)
        self.meta = json.loads((self.data_dir / "meta.json").read_text(encoding="utf-8"))
        self.tokens, self.seg, self.mask = (
            np.load(self.data_dir / f"{split}.{name}.npy", mmap_mode="r") for name in ARRAYS
        )
        self.n_rows, width = self.tokens.shape
        self.seq_len = width - 1
        self._perms: dict[tuple[int, int], np.ndarray] = {}  # (seed, epoch) -> shuffle of the rows

    def _check(self, seq_len: int) -> None:
        if seq_len != self.seq_len:
            raise ValueError(f"these rows hold {self.seq_len} tokens, model.seq_len is {seq_len}")

    def _make(self, rows: np.ndarray) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        tok = np.asarray(self.tokens[rows], dtype=np.int64)
        seg = np.asarray(self.seg[rows], dtype=np.int64)
        y = tok[:, 1:].copy()
        y[~valid_targets(seg, np.asarray(self.mask[rows]))] = IGNORE_INDEX
        return (
            torch.from_numpy(tok[:, :-1].copy()),
            torch.from_numpy(y),
            torch.from_numpy(seg[:, :-1].copy()),
        )

    # ---- training: epochs of shuffled rows ---------------------------------------------
    def _epoch_perm(self, seed: int, epoch: int) -> np.ndarray:
        if (seed, epoch) not in self._perms:
            if len(self._perms) > 3:
                self._perms.clear()
            self._perms[seed, epoch] = np.random.default_rng([seed, epoch]).permutation(self.n_rows)
        return self._perms[seed, epoch]

    def get_batch(
        self, batch_size: int, seq_len: int, seed: int, step: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Deterministic batch for (seed, step): int64 (x, y, segment_ids), each (B, T)."""
        self._check(seq_len)
        pos = step * batch_size  # position in the endless stream of epochs
        rows = np.empty(batch_size, dtype=np.int64)
        filled = 0
        while filled < batch_size:
            epoch, offset = divmod(pos, self.n_rows)
            take = min(batch_size - filled, self.n_rows - offset)
            rows[filled : filled + take] = self._epoch_perm(seed, epoch)[offset : offset + take]
            filled += take
            pos += take
        return self._make(rows)

    # ---- evaluation: every row once, in order ------------------------------------------
    def eval_batches(
        self, batch_size: int, seq_len: int, max_batches: int | None = None
    ) -> Iterator[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Rows front to back; identical every call. The last batch is filled up with padding rows
        (no valid targets, so they weigh nothing) to keep the batch shape constant, which a
        compiled model needs."""
        self._check(seq_len)
        for b, start in enumerate(range(0, self.n_rows, batch_size)):
            if max_batches is not None and b >= max_batches:
                return
            rows = np.arange(start, min(start + batch_size, self.n_rows))
            x, y, seg = self._make(rows)
            short = batch_size - len(rows)
            if short:
                x = torch.cat([x, x.new_zeros(short, x.size(1))])
                y = torch.cat([y, y.new_full((short, y.size(1)), IGNORE_INDEX)])
                seg = torch.cat([seg, seg.new_zeros(short, seg.size(1))])
            yield x, y, seg


# ---------------------------------------------------------------------------- writing
def byte_lengths(tok: BPETokenizer) -> np.ndarray:
    """Length in bytes of every token id when decoded (specials count as their own text)."""
    return np.array([len(tok.decode_bytes([i])) for i in range(tok.vocab_size)], dtype=np.int64)


def write_split(data_dir: str | Path, split: str, packed: Packed, tok: BPETokenizer) -> dict:
    """Save one packed split and return its statistics (the caller puts them in meta.json)."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    for name, arr in zip(ARRAYS, (packed.tokens, packed.seg, packed.mask), strict=True):
        np.save(data_dir / f"{split}.{name}.npy", arr)
    ok = valid_targets(packed.seg, packed.mask)
    targets = packed.tokens[:, 1:][ok]
    n_bytes = int(byte_lengths(tok)[targets].sum())
    return {
        "rows": int(packed.tokens.shape[0]),
        "conversations": packed.n_conversations,
        "dropped": len(packed.dropped),
        "real_tokens": packed.real_tokens,
        "fill": packed.fill,
        "tokens": int(ok.sum()),  # targets the loss trains on
        "bytes_per_token": n_bytes / max(int(ok.sum()), 1),
    }
