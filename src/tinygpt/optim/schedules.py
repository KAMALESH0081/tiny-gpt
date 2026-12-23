"""Learning-rate schedules as pure functions of the step (so resuming needs no state).

warmup + cosine : linear warmup, then half-cosine decay to min_lr at the last step.
WSD             : warmup-stable-decay (Hu et al. 2024, MiniCPM; Hägele et al. 2024). Warmup, then
                  a long CONSTANT phase, then a short decay over the last `decay_frac`
                  of training. Because the stable phase has no dependence on the total length,
                  you can branch a decay off any checkpoint, extend a run, or stop early
                  and still get a good model: ideal for short, resumable free GPU sessions.
                  The decay can be "linear", "sqrt" (1 - sqrt(progress): drops fast, then
                  flattens; the best shape in Hägele et al.) or "cosine".
"""

from __future__ import annotations

import math

from tinygpt.config import OptimConfig


def decay_fraction(progress: float, shape: str) -> float:
    """How far from peak towards the floor the LR has moved, ``progress`` in [0, 1] into the decay.

    0 at the start of the decay, 1 at its end. All three shapes meet at both ends and differ only
    in between: "sqrt" moves fastest at the start, "cosine" is slowest at both ends."""
    if shape == "sqrt":
        return math.sqrt(progress)
    if shape == "cosine":
        return 0.5 * (1.0 - math.cos(math.pi * progress))
    return progress


def lr_at(step: int, cfg: OptimConfig, max_steps: int) -> float:
    """Learning rate to use for optimizer step ``step`` (0-based)."""
    peak, floor = cfg.lr, cfg.lr * cfg.min_lr_ratio
    if cfg.warmup_steps > 0 and step < cfg.warmup_steps:
        return peak * (step + 1) / cfg.warmup_steps  # never exactly 0 on the first step
    if cfg.schedule == "cosine":
        span = max(max_steps - cfg.warmup_steps, 1)
        progress = min((step - cfg.warmup_steps) / span, 1.0)
        return floor + 0.5 * (peak - floor) * (1 + math.cos(math.pi * progress))
    # WSD
    decay_start = max_steps - int(cfg.decay_frac * max_steps)
    if step < decay_start:
        return peak
    progress = min((step - decay_start) / max(max_steps - decay_start, 1), 1.0)
    return peak + (floor - peak) * decay_fraction(progress, cfg.decay_shape)
