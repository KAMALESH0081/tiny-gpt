"""Dynamic loss scaling + gradient clipping, written from scratch (Micikevicius et al., 2018).

Why: fp16 can't represent numbers below ~6e-8 (subnormal limit), so tiny gradients silently
become 0. Fix: multiply the loss by S (e.g. 65536) before backward() so every gradient is S times
bigger, then divide by S before the optimizer step.
Dynamic: if any gradient overflows to inf/nan the step is SKIPPED and S is halved; after
``growth_interval`` consecutive good steps S is doubled again, tracking the largest safe scale.

For fp32/bf16 runs create it with enabled=False: scale is 1 and it only does clipping.
Unscaling and clipping are fused: one norm computation, one multiplication per gradient.
"""

from __future__ import annotations

from collections.abc import Iterable

import torch


class LossScaler:
    def __init__(
        self,
        enabled: bool = True,
        init_scale: float = 2.0**16,
        growth_interval: int = 1000,
        growth_factor: float = 2.0,
        backoff_factor: float = 0.5,
        min_scale: float = 1.0,
        foreach: bool = False,
    ) -> None:
        self.foreach = foreach  # multi-tensor norm and rescale (torch._foreach_*): fewer launches
        self.enabled = enabled
        self.scale = init_scale if enabled else 1.0
        self.growth_interval, self.growth_factor = growth_interval, growth_factor
        self.backoff_factor, self.min_scale = backoff_factor, min_scale
        self._good_steps = 0
        self.skipped_steps = 0

    def scale_loss(self, loss: torch.Tensor) -> torch.Tensor:
        return loss * self.scale if self.enabled else loss

    @torch.no_grad()
    def unscale_and_clip(
        self, params: Iterable[torch.Tensor], max_norm: float
    ) -> tuple[float, bool]:
        """Unscale grads in place and clip their global L2 norm to ``max_norm``.

        Returns (true_grad_norm, ok). If ok is False, a gradient was inf/nan: the caller must
        skip optimizer.step() (grads are left as they are; the caller zeroes them).
        """
        grads = [p.grad for p in params if p.grad is not None]
        if not grads:
            return 0.0, True
        if self.foreach:
            norms = torch._foreach_norm(grads)
        else:
            norms = [torch.linalg.vector_norm(g.float()) for g in grads]
        total = torch.linalg.vector_norm(torch.stack(norms))
        norm = total.item() / self.scale  # one GPU→CPU sync per optimizer step
        if norm != norm or norm == float("inf"):  # nan or inf
            self._backoff()
            return norm, False
        coef = 1.0 / self.scale
        if max_norm > 0 and norm > max_norm:
            coef *= max_norm / (norm + 1e-6)
        if self.foreach:
            torch._foreach_mul_(grads, coef)
        else:
            for g in grads:
                g.mul_(coef)
        self._grow()
        return norm, True

    def _backoff(self) -> None:
        self.skipped_steps += 1
        self._good_steps = 0
        if self.enabled:
            self.scale = max(self.scale * self.backoff_factor, self.min_scale)

    def _grow(self) -> None:
        if not self.enabled:
            return
        self._good_steps += 1
        if self._good_steps >= self.growth_interval:
            self.scale *= self.growth_factor
            self._good_steps = 0

    def state_dict(self) -> dict:
        return {"scale": self.scale, "good": self._good_steps, "skipped": self.skipped_steps}

    def load_state_dict(self, sd: dict) -> None:
        self.scale, self._good_steps, self.skipped_steps = sd["scale"], sd["good"], sd["skipped"]
