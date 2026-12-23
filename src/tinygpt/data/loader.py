"""Fast, deterministic, resumable batch loading from token shards (Phase 2).

Training batches are random windows of ``seq_len + 1`` tokens: input x = window[:-1], target
y = window[1:]. Windows may span document boundaries (packing); the <|eos|> tokens mark them.

Key properties (docs/DECISIONS.md D-007):
  * **memmap**: shards are mapped, not read. The OS page cache serves hot pages and only the
    touched windows cost I/O, so a 2 GB corpus needs almost no RAM.
  * **Batch = pure function of (seed, step)**: ``default_rng([seed, step])`` picks the windows.
    Resuming from step 4000 needs no saved loader state and reproduces the exact same data,
    which makes resumed runs bit-comparable to uninterrupted ones.
  * **Prefetch thread + pinned memory + non_blocking copies**: batch N+1 is gathered on the CPU
    and copied to the GPU while the GPU is still busy with batch N.
"""

from __future__ import annotations

import json
import queue
import threading
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch


class TokenShards:
    """Read-only view over ``<split>_*.bin`` files as one long token stream."""

    def __init__(self, data_dir: str | Path, split: str) -> None:
        self.data_dir = Path(data_dir)
        self.meta = json.loads((self.data_dir / "meta.json").read_text(encoding="utf-8"))
        files = [s["file"] for s in self.meta[split]["shards"]]
        if not files:
            raise FileNotFoundError(f"No '{split}' shards listed in {self.data_dir / 'meta.json'}")
        self.shards = [np.memmap(self.data_dir / f, dtype=np.uint16, mode="r") for f in files]
        self.lengths = np.array([len(s) for s in self.shards], dtype=np.int64)
        self.total_tokens = int(self.lengths.sum())

    def check_tokenizer(self, fingerprint: str) -> None:
        if self.meta["tokenizer_fingerprint"] != fingerprint:
            raise ValueError("These shards were built with a different tokenizer!")

    # ---- training: random windows ------------------------------------------------------
    def get_batch(
        self, batch_size: int, seq_len: int, seed: int, step: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Deterministic random batch for (seed, step). Returns int64 (x, y), each (B, T)."""
        counts = np.maximum(self.lengths - seq_len, 0)  # valid window starts per shard
        total = int(counts.sum())
        if total == 0:
            raise ValueError(f"seq_len={seq_len} is longer than every shard")
        cum = np.cumsum(counts)
        rng = np.random.default_rng([seed, step])
        r = rng.integers(0, total, size=batch_size)
        which = np.searchsorted(cum, r, side="right")
        offsets = r - (cum[which] - counts[which])
        windows = np.empty((batch_size, seq_len + 1), dtype=np.int64)
        for i, (s, o) in enumerate(zip(which, offsets, strict=True)):
            windows[i] = self.shards[s][o : o + seq_len + 1]
        t = torch.from_numpy(windows)
        return t[:, :-1].contiguous(), t[:, 1:].contiguous()

    # ---- evaluation: fixed, non-overlapping windows ------------------------------------
    def eval_batches(
        self, batch_size: int, seq_len: int, max_batches: int | None = None
    ) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        """Walk the split front to back in non-overlapping windows: identical every call, so
        validation losses are comparable across runs."""
        rows: list[np.ndarray] = []
        produced = 0
        for shard in self.shards:
            for o in range(0, len(shard) - seq_len, seq_len):
                rows.append(np.asarray(shard[o : o + seq_len + 1], dtype=np.int64))
                if len(rows) == batch_size:
                    t = torch.from_numpy(np.stack(rows))
                    yield t[:, :-1].contiguous(), t[:, 1:].contiguous()
                    rows = []
                    produced += 1
                    if max_batches is not None and produced >= max_batches:
                        return
        if rows:
            t = torch.from_numpy(np.stack(rows))
            yield t[:, :-1].contiguous(), t[:, 1:].contiguous()


class PrefetchLoader:
    """Infinite training-batch iterator from ``start_step``, filled by a background thread."""

    def __init__(
        self,
        shards: TokenShards,
        batch_size: int,
        seq_len: int,
        seed: int,
        device: str | torch.device = "cpu",
        start_step: int = 0,
        depth: int = 3,
        stride: int = 1,
    ) -> None:
        """``stride`` > 1 is for data parallelism: rank r of W ranks starts at index ``r`` and takes
        every W-th batch, so together the ranks see exactly the batches one process would."""
        self.shards, self.batch_size, self.seq_len, self.seed = shards, batch_size, seq_len, seed
        self.stride = stride
        self.device = torch.device(device)
        self.step = start_step
        self._pin = self.device.type == "cuda"
        self._q: queue.Queue = queue.Queue(maxsize=depth)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._worker, args=(start_step,), daemon=True)
        self._thread.start()

    def _worker(self, step: int) -> None:
        while not self._stop.is_set():
            # (x, y) for pre-training; SFT data adds a third tensor, the segment ids
            batch = self.shards.get_batch(self.batch_size, self.seq_len, self.seed, step)
            if self._pin:  # page-locked memory allows an asynchronous host→GPU copy
                batch = tuple(t.pin_memory() for t in batch)
            while not self._stop.is_set():
                try:
                    self._q.put(batch, timeout=0.1)
                    break
                except queue.Full:
                    continue
            step += self.stride

    def __iter__(self) -> PrefetchLoader:
        return self

    def __next__(self) -> tuple[torch.Tensor, ...]:
        batch = self._q.get()
        self.step += self.stride
        return tuple(t.to(self.device, non_blocking=True) for t in batch)

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2)
