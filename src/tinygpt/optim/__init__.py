"""Hand-written optimizers (AdamW, Muon) and LR schedules (warmup+cosine, WSD) (Phases 4, 6)."""

from tinygpt.optim.adamw import AdamW, split_decay_groups
from tinygpt.optim.build import HybridOptimizer, build_optimizer, partition_params
from tinygpt.optim.loss_scaler import LossScaler
from tinygpt.optim.muon import Muon, newton_schulz
from tinygpt.optim.schedules import lr_at

__all__ = [
    "AdamW",
    "HybridOptimizer",
    "LossScaler",
    "Muon",
    "build_optimizer",
    "lr_at",
    "newton_schulz",
    "partition_params",
    "split_decay_groups",
]
