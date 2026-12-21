"""Reproducibility helpers: same seed + same config → same run (on the same hardware)."""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def seed_everything(seed: int) -> None:
    """Seed every RNG we use. GPU kernels may still be slightly non-deterministic
    (atomic adds in some backward passes); full determinism would cost speed, so we accept
    run-to-run noise at the ~1e-3 loss level and report it in ablations."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds all CUDA devices
