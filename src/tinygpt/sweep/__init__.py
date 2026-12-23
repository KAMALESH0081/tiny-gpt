"""Experiment sweeps (Phase 6): spec files -> named runs -> results tables.

The training code knows nothing about sweeps; a sweep only launches ``scripts/train.py`` many times
with different overrides and reads back each run's ``result.json``.
"""

from tinygpt.sweep.report import (
    load_runs,
    lr_optimum,
    optimum_table,
    pivot,
    select,
    table,
    variant_table,
    varying_keys,
)
from tinygpt.sweep.runner import Outcome, execute, read_result, stale_reason
from tinygpt.sweep.spec import RunSpec, expand_spec, load_spec

__all__ = [
    "Outcome",
    "RunSpec",
    "execute",
    "expand_spec",
    "load_runs",
    "load_spec",
    "lr_optimum",
    "optimum_table",
    "pivot",
    "read_result",
    "select",
    "stale_reason",
    "table",
    "variant_table",
    "varying_keys",
]
