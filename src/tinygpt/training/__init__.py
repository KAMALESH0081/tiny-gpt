"""Pretraining engine: loop, AMP, accumulation, checkpoint/resume, DDP, logging (Phases 4-5)."""

from tinygpt.training.trainer import evaluate, train

__all__ = ["evaluate", "train"]
