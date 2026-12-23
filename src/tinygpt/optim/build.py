"""Choose the optimizer from the config: AdamW for everything, or Muon + AdamW (Phase 6).

Which parameter gets which optimizer (D-014):
    hidden weight matrices (attention q/k/v/o, MLP gate/up/down)  -> Muon
        (a mixture of experts: the gate/up/down of every expert and of the shared expert too)
    token embedding (and the LM head, tied or not)                -> AdamW, weight-decayed
    the MoE router (a skinny n_experts x d matrix)                -> AdamW, weight-decayed
    1-D tensors (RMSNorm gains, QK-Norm gains)                    -> AdamW, no weight decay

Why the embedding and head stay on AdamW: Muon orthogonalizes the update of a map that sees dense
activations. An embedding row is only touched when its token appears (a sparse, one-hot input),
and the head turns features into scores over a vocabulary of very uneven frequencies; the
Muon authors keep both on Adam, and so do we. The router is on AdamW for a similar reason: it
makes a hard choice between a few experts, and orthogonalizing would push every expert's score
direction to be updated equally hard whatever its gradient says (D-017; not ablated).
"""

from __future__ import annotations

from typing import Any

import torch

from tinygpt.config import OptimConfig
from tinygpt.optim.adamw import AdamW, split_decay_groups
from tinygpt.optim.muon import NS_DTYPES, Muon

ADAM_ONLY_PREFIXES = ("tok_emb", "lm_head")
ADAM_ONLY_SUFFIXES = ("mlp.router.weight",)


def partition_params(
    model: torch.nn.Module,
) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
    """(muon matrices, adam matrices with decay, adam 1-D tensors without decay)."""
    muon, adam_decay, adam_plain = [], [], []
    for name, p in model.named_parameters():  # a tied head appears once, as tok_emb.weight
        if not p.requires_grad:
            continue
        if p.ndim == 2 and not (
            name.startswith(ADAM_ONLY_PREFIXES) or name.endswith(ADAM_ONLY_SUFFIXES)
        ):
            muon.append(p)
        elif p.ndim >= 2:
            adam_decay.append(p)
        else:
            adam_plain.append(p)
    return muon, adam_decay, adam_plain


class HybridOptimizer:
    """Muon on the hidden matrices and AdamW on the rest, behind AdamW's interface.

    The trainer only needs ``param_groups`` (to set the learning rates), ``step``, ``zero_grad``
    and the state dict, so it does not need to know there are two optimizers inside."""

    def __init__(self, muon: Muon, adamw: AdamW) -> None:
        self.muon, self.adamw = muon, adamw

    @property
    def param_groups(self) -> list[dict[str, Any]]:
        return [*self.muon.param_groups, *self.adamw.param_groups]  # the dicts are shared

    def step(self) -> None:
        self.muon.step()
        self.adamw.step()

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.muon.zero_grad(set_to_none)
        self.adamw.zero_grad(set_to_none)

    def state_dict(self) -> dict[str, Any]:
        return {"muon": self.muon.state_dict(), "adamw": self.adamw.state_dict()}

    def load_state_dict(self, sd: dict[str, Any]) -> None:
        if "muon" not in sd or "adamw" not in sd:
            raise ValueError(
                "this checkpoint holds a plain AdamW state; it cannot resume an optim.name=muon run"
            )
        self.muon.load_state_dict(sd["muon"])
        self.adamw.load_state_dict(sd["adamw"])


def build_optimizer(model: torch.nn.Module, cfg: OptimConfig) -> AdamW | HybridOptimizer:
    adam_kw = dict(betas=cfg.betas, eps=cfg.eps, foreach=cfg.foreach)
    if cfg.name == "adamw":
        return AdamW(split_decay_groups(model, cfg.weight_decay, cfg.lr), lr=cfg.lr, **adam_kw)

    matrices, adam_decay, adam_plain = partition_params(model)
    adamw = AdamW(
        [
            {"params": adam_decay, "weight_decay": cfg.weight_decay, "lr": cfg.lr},
            {"params": adam_plain, "weight_decay": 0.0, "lr": cfg.lr},
        ],
        lr=cfg.lr,
        **adam_kw,
    )
    muon = Muon(
        [{"params": matrices, "weight_decay": cfg.weight_decay, "lr": cfg.muon_lr}],
        lr=cfg.muon_lr,
        momentum=cfg.muon_momentum,
        nesterov=cfg.muon_nesterov,
        ns_steps=cfg.muon_ns_steps,
        scale=cfg.muon_scale,
        ns_dtype=NS_DTYPES[cfg.muon_ns_dtype],
        foreach=cfg.foreach,
    )
    return HybridOptimizer(muon, adamw)
