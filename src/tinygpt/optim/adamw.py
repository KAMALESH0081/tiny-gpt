"""AdamW, written from scratch (Loshchilov & Hutter, 2019, "Decoupled Weight Decay Regularization").

Adam keeps two running averages per parameter: m (mean of gradients) and v (mean of squared
gradients). The step is  m̂ / (sqrt(v̂) + eps)  where hats are bias-corrected: m and v start at
zero, so early averages are biased towards zero by (1 - beta^t).

"W" = decoupled weight decay: instead of adding wd * p to the gradient (which Adam would then
rescale and mostly cancel for large-v parameters), shrink the weights directly:  p ← p·(1 - lr·wd).

LLM-recipe details (docs/DECISIONS.md D-009):
  * beta2 = 0.95 instead of 0.999: adapts faster to the changing gradient scale during training.
  * weight decay only on matrices (ndim >= 2); never on RMSNorm gains or other 1-D tensors.
This is the clear reference version (one loop over parameters). Phase 5 adds a foreach/fused path
and checks it against this one.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import torch


def split_decay_groups(
    model: torch.nn.Module, weight_decay: float, lr: float
) -> list[dict[str, Any]]:
    """Two param groups: matrices (decayed) and 1-D tensors (not decayed)."""
    decay, no_decay = [], []
    for p in model.parameters():
        if p.requires_grad:
            (decay if p.ndim >= 2 else no_decay).append(p)
    return [
        {"params": decay, "weight_decay": weight_decay, "lr": lr},
        {"params": no_decay, "weight_decay": 0.0, "lr": lr},
    ]


class AdamW:
    def __init__(
        self,
        params: Iterable[torch.Tensor] | Iterable[dict[str, Any]],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.1,
        foreach: bool = False,
    ) -> None:
        self.foreach = foreach
        params = list(params)
        if params and not isinstance(params[0], dict):
            params = [{"params": params}]
        self.defaults = {"lr": lr, "betas": betas, "eps": eps, "weight_decay": weight_decay}
        self.param_groups: list[dict[str, Any]] = []
        for g in params:
            group = {**self.defaults, **g}
            group["params"] = list(group["params"])
            self.param_groups.append(group)
        self.state: dict[torch.Tensor, dict[str, torch.Tensor]] = {}
        self.step_count = 0

    @torch.no_grad()
    def step(self) -> None:
        self.step_count += 1
        t = self.step_count
        for group in self.param_groups:
            lr, (b1, b2) = group["lr"], group["betas"]
            eps, wd = group["eps"], group["weight_decay"]
            bias1, bias2 = 1 - b1**t, 1 - b2**t
            if self.foreach:
                self._step_group_foreach(group, lr, b1, b2, eps, wd, bias1, bias2)
                continue
            for p in group["params"]:
                if p.grad is None:
                    continue
                st = self._state_for(p)
                g = p.grad
                st["m"].mul_(b1).add_(g, alpha=1 - b1)  # m ← β1·m + (1-β1)·g
                st["v"].mul_(b2).addcmul_(g, g, value=1 - b2)  # v ← β2·v + (1-β2)·g²
                denom = (st["v"] / bias2).sqrt_().add_(eps)
                if wd:
                    p.mul_(1 - lr * wd)  # decoupled weight decay
                p.addcdiv_(st["m"], denom, value=-lr / bias1)  # p ← p - lr·m̂/(√v̂+eps)

    def _state_for(self, p: torch.Tensor) -> dict[str, torch.Tensor]:
        return self.state.setdefault(p, {"m": torch.zeros_like(p), "v": torch.zeros_like(p)})

    def _step_group_foreach(self, group, lr, b1, b2, eps, wd, bias1, bias2) -> None:
        """The same update as the loop above, applied to ALL tensors of the group at once.

        The loop launches ~10 tiny GPU kernels per parameter (~80 tensors in the base model). Once
        ``torch.compile`` speeds up the forward and backward, that launch overhead is a visible
        share of the step. ``torch._foreach_*`` fuses the per-tensor ops into multi-tensor kernels.
        """
        params = [p for p in group["params"] if p.grad is not None]
        if not params:
            return
        grads = [p.grad for p in params]
        ms = [self._state_for(p)["m"] for p in params]
        vs = [self._state_for(p)["v"] for p in params]
        torch._foreach_mul_(ms, b1)
        torch._foreach_add_(ms, grads, alpha=1 - b1)  # m ← β1·m + (1-β1)·g
        torch._foreach_mul_(vs, b2)
        torch._foreach_addcmul_(vs, grads, grads, value=1 - b2)  # v ← β2·v + (1-β2)·g²
        denom = torch._foreach_div(vs, bias2)
        torch._foreach_sqrt_(denom)
        torch._foreach_add_(denom, eps)
        if wd:
            torch._foreach_mul_(params, 1 - lr * wd)  # decoupled weight decay
        torch._foreach_addcdiv_(params, ms, denom, value=-lr / bias1)

    def zero_grad(self, set_to_none: bool = True) -> None:
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is not None:
                    if set_to_none:
                        p.grad = None
                    else:
                        p.grad.zero_()

    # ---- checkpointing: state is keyed by parameter *position*, not tensor identity ----------
    def state_dict(self) -> dict[str, Any]:
        index = {id(p): i for i, p in enumerate(q for g in self.param_groups for q in g["params"])}
        return {
            "step_count": self.step_count,
            "groups": [{k: v for k, v in g.items() if k != "params"} for g in self.param_groups],
            "state": {index[id(p)]: dict(s) for p, s in self.state.items()},
        }

    def load_state_dict(self, sd: dict[str, Any]) -> None:
        params = [q for g in self.param_groups for q in g["params"]]
        self.step_count = sd["step_count"]
        for g, saved in zip(self.param_groups, sd["groups"], strict=True):
            g.update(saved)
        self.state = {
            params[i]: {k: v.to(params[i].device, copy=True) for k, v in s.items()}  # no aliasing
            for i, s in sd["state"].items()
        }
