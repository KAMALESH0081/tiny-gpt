"""Packing short conversations into fixed-length rows (Phase 9).

Why pack. A training row is ``seq_len + 1`` = 1025 tokens, but a typical conversation here is
~100-400. One conversation per row would leave 70-90% of every matmul multiplying padding. Packing
fills each row with several whole conversations back to back, so nearly every slot is real data.
The conversations stay independent because the model gets ``segment_ids`` (attention never crosses
a boundary, RoPE restarts at 0; see model/attention.py) and the loss mask skips the boundary token.

Whole conversations only: a conversation is never cut in half (the second half would have lost its
question), and one longer than a row is dropped and counted.

Algorithm: best-fit decreasing, the classic bin-packing heuristic. Place the longest conversation
first, each into the row that has the least free space still big enough. Free space is an integer
<= capacity, so rows are kept in buckets by free space and the search is a short scan: 50k
conversations pack in about a second, and the result is deterministic (ties break by index).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from tinygpt.posttrain.chat import Rendered

MAX_SEGMENTS = 255  # segment ids are stored as uint8; 0 means padding


def pack_indices(lengths: Sequence[int], capacity: int) -> tuple[list[list[int]], list[int]]:
    """Best-fit decreasing. Returns (rows, dropped): rows[r] lists the conversation indices placed
    in row r (in placement order); dropped lists those longer than ``capacity`` (or empty)."""
    order = sorted(range(len(lengths)), key=lambda i: (-lengths[i], i))
    rows: list[list[int]] = []
    buckets: dict[int, list[int]] = {}  # free space -> ids of open rows with exactly that much
    dropped: list[int] = []
    for i in order:
        n = lengths[i]
        if n <= 0 or n > capacity:
            dropped.append(i)
            continue
        # the open row with the least free space that still fits; an open row holds at least one
        # token, so a free space of ``capacity`` means "none fits: open a new row"
        space = next((s for s in range(n, capacity) if buckets.get(s)), capacity)
        if space == capacity:
            r = len(rows)
            rows.append([])
        else:
            r = buckets[space].pop()
        rows[r].append(i)
        left = space - n
        if left > 0 and len(rows[r]) < MAX_SEGMENTS:  # a full row (or one out of ids) is closed
            buckets.setdefault(left, []).append(r)
    return rows, sorted(dropped)


@dataclass
class Packed:
    tokens: np.ndarray  # (rows, capacity) uint16, padded with the pad id
    seg: np.ndarray  # (rows, capacity) uint8: 1.. per conversation inside a row, 0 = padding
    mask: np.ndarray  # (rows, capacity) uint8: 1 = the loss trains on this token
    n_conversations: int  # how many made it into rows
    dropped: list[int]  # indices of conversations that did not fit in a row

    @property
    def real_tokens(self) -> int:
        return int((self.seg > 0).sum())

    @property
    def fill(self) -> float:
        """Fraction of slots that hold a real token (the rest is padding)."""
        return self.real_tokens / max(self.tokens.size, 1)


def pack(conversations: Sequence[Rendered], capacity: int, pad_id: int) -> Packed:
    rows, dropped = pack_indices([len(c.ids) for c in conversations], capacity)
    tokens = np.full((len(rows), capacity), pad_id, dtype=np.uint16)
    seg = np.zeros((len(rows), capacity), dtype=np.uint8)
    mask = np.zeros((len(rows), capacity), dtype=np.uint8)
    for r, members in enumerate(rows):
        at = 0
        for k, i in enumerate(members, start=1):
            c = conversations[i]
            n = len(c.ids)
            tokens[r, at : at + n] = c.ids
            seg[r, at : at + n] = k
            mask[r, at : at + n] = c.mask
            at += n
    return Packed(tokens, seg, mask, sum(len(m) for m in rows), dropped)
