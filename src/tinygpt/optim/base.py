"""Bookkeeping shared by our hand-written optimizers (AdamW, Muon).

An optimizer here is just: parameter groups (each with its own lr / weight decay), one dict of
state per parameter, a step counter, and a way to save and restore all of it. Keeping that in one
place means every optimizer checkpoints the same way and the trainer treats them alike.

Checkpoint format: state is keyed by the parameter's *position* in the flattened groups, not by
tensor identity, because after a restart the tensors are different objects.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import torch


class GroupedOptimizer:
    def __init__(
        self,
        params: Iterable[torch.Tensor] | Iterable[dict[str, Any]],
        defaults: dict[str, Any],
    ) -> None:
        params = list(params)
        if params and not isinstance(params[0], dict):
            params = [{"params": params}]
        self.defaults = dict(defaults)
        self.param_groups: list[dict[str, Any]] = []
        for g in params:
            group = {**self.defaults, **g}  # a group's own keys win over the defaults
            group["params"] = list(group["params"])
            self.param_groups.append(group)
        self.state: dict[torch.Tensor, dict[str, torch.Tensor]] = {}
        self.step_count = 0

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
