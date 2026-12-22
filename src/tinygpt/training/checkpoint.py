"""Atomic checkpoint save/load for resumable training.

Free GPU sessions are short and can die at any moment, so a checkpoint must be (1) complete and
(2) never half-written. We write to a temporary file, then ``os.replace`` it over the target,
an atomic operation: a crash leaves the previous checkpoint intact.

What is stored: model weights, optimizer state, loss-scaler state, step, the resolved config.
The data position needs no storage: batch k is a pure function of (seed, k) (Phase 2), so the
loader simply restarts at the saved step.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch

LAST = "last.pt"
PREV = "last_prev.pt"


def save_checkpoint(out_dir: Path, state: dict[str, Any], name: str = LAST) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / name
    if name == LAST and path.exists():  # keep one older checkpoint as a safety net
        os.replace(path, out_dir / PREV)
    tmp = out_dir / (name + ".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)
    return path


def load_checkpoint(path: Path, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    return torch.load(path, map_location=map_location, weights_only=True)


def find_resume_checkpoint(out_dir: Path) -> Path | None:
    """Newest loadable checkpoint: ``last.pt``, falling back to ``last_prev.pt`` if corrupt."""
    for name in (LAST, PREV):
        path = out_dir / name
        if path.exists():
            try:
                load_checkpoint(path)
                return path
            except Exception:  # truncated / corrupt file (e.g. killed during a copy)
                continue
    return None
