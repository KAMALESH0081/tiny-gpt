"""Turn a sweep spec (YAML) into a list of named runs (Phase 6).

A sweep is "this base config, with these variations, each trained for the same budget". Writing
that down as a file (configs/sweeps/*.yaml) makes every experiment in docs/EXPERIMENTS.md
reproducible with one command, and lets the runner skip what is already done.

Spec format::

    name: p6a-lr-adamw              # output folder: <out>/<name>/<run name>/
    base: configs/proxy.yaml        # relative to the repository root
    common: [optim.name=adamw]      # dotted overrides applied to every run
    tokens: 100e6                   # training budget -> train.max_steps, from each run's own
                                    #   tokens per step (so a batch-size sweep is fixed-token)
    text_bytes: 4.2e8               # ...or a budget in BYTES of text: tokens = bytes /
                                    #   bytes_per_token of the run's dataset (a fair budget
                                    #   across tokenizers)
    warmup_tokens: 3e6              # -> optim.warmup_steps
    evals: 10                       # -> train.eval_interval = max_steps // 10
    seeds: [1337, 1338]             # optional: every run is repeated with each train.seed
    grid:                           # cross product of the axes below
      optim.lr: [1.0e-3, 2.0e-3]    #   an axis over one config key ...
      width:                        #   ... or over named bundles of overrides
        d128: [model.d_model=128, model.n_head=2, model.n_kv_head=1]
        d384: [model.d_model=384, model.n_head=6, model.n_kv_head=2]
    runs:                           # optional extra single runs
      - name: branch-sqrt
        set: [optim.decay_shape=sqrt]
        resume_from: p6c-stable/stable/snap_2000.pt   # copied in as last.pt (WSD branching);
                                                      # relative to the folder holding all sweeps

Names are built from the axes (``lr0.001-d128``), so a result folder says what it is.
"""

from __future__ import annotations

import itertools
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from tinygpt.config import ConfigError, load_config

_SAFE = re.compile(r"[^A-Za-z0-9._-]+")
KNOWN_KEYS = {
    "name", "base", "common", "tokens", "text_bytes", "warmup_tokens", "evals", "seeds", "grid",
    "runs",
}  # fmt: skip


@dataclass
class RunSpec:
    name: str
    overrides: list[str]
    resume_from: str | None = None  # a snapshot, relative to the folder that holds all sweeps
    info: dict[str, Any] = field(default_factory=dict)  # derived numbers, for --dry-run


def load_spec(path: str | Path) -> dict[str, Any]:
    spec = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(spec, dict):
        raise ConfigError(f"{path}: the top level of a sweep spec must be a mapping")
    unknown = sorted(set(spec) - KNOWN_KEYS)
    if unknown:
        raise ConfigError(
            f"{path}: unknown sweep key(s) {unknown}; valid keys: {sorted(KNOWN_KEYS)}"
        )
    for required in ("name", "base"):
        if required not in spec:
            raise ConfigError(f"{path}: a sweep spec needs '{required}:'")
    if sum(k in spec for k in ("tokens", "text_bytes")) > 1:
        raise ConfigError(f"{path}: give either 'tokens' or 'text_bytes', not both")
    return spec


def safe_name(text: str) -> str:
    return _SAFE.sub("_", text).strip("_")


def _fmt(value: Any) -> str:
    if isinstance(value, float):
        return format(value, "g")
    return str(value).lower() if isinstance(value, bool) else str(value)


def _axes(grid: dict[str, Any]) -> list[list[tuple[str, list[str]]]]:
    """Each axis becomes a list of (name part, overrides) choices."""
    axes = []
    for key, values in grid.items():
        if isinstance(values, dict):  # a bundle axis: {label: [overrides...]}
            axes.append([(str(label), [str(o) for o in ov]) for label, ov in values.items()])
        elif isinstance(values, list):  # a config-key axis: [v1, v2, ...]
            leaf = key.split(".")[-1]
            axes.append([(f"{leaf}{_fmt(v)}", [f"{key}={_fmt(v)}"]) for v in values])
        else:
            raise ConfigError(f"grid axis '{key}' must be a list of values or a mapping of bundles")
    return axes


def expand_spec(
    spec: dict[str, Any], repo_root: str | Path, extra_overrides: list[str] | None = None
) -> list[RunSpec]:
    """All runs of the sweep, with their complete override lists (budget already resolved).

    ``extra_overrides`` (the CLI's ``--set``: where the data lives on THIS machine) come last in
    every run, so they win, and they are in place before the budget is derived from the data."""
    root = Path(repo_root)
    base = root / spec["base"]
    common = [str(o) for o in spec.get("common", [])]
    extra_overrides = list(extra_overrides or [])

    combos: list[tuple[str, list[str], str | None]] = []
    grid = spec.get("grid") or {}
    if grid:
        for picks in itertools.product(*_axes(grid)):
            combos.append(("-".join(p[0] for p in picks), [o for p in picks for o in p[1]], None))
    for extra in spec.get("runs") or []:
        combos.append((str(extra["name"]), [str(o) for o in extra.get("set", [])],
                       extra.get("resume_from")))  # fmt: skip
    if not combos:
        raise ConfigError("a sweep needs a 'grid' and/or a 'runs' list")

    seeds = spec.get("seeds")
    runs: list[RunSpec] = []
    for name, overrides, resume_from in combos:
        for seed in seeds if seeds else [None]:
            full_name = name if seed is None else f"{name}-s{seed}"
            seed_ov = [f"train.seed={seed}"] if seed is not None else []
            run = RunSpec(
                safe_name(full_name), [*common, *overrides, *seed_ov, *extra_overrides], resume_from
            )
            _resolve_budget(run, spec, base)
            runs.append(run)

    names = [r.name for r in runs]
    dupes = sorted({n for n in names if names.count(n) > 1})
    if dupes:
        raise ConfigError(f"duplicate run names in the sweep: {dupes}")
    return runs


def _resolve_budget(run: RunSpec, spec: dict[str, Any], base: Path) -> None:
    """Append the overrides derived from the token / byte budget and check the run builds."""
    cfg = load_config(base, run.overrides)  # also validates every override of the run
    extra: list[str] = []
    tps = cfg.tokens_per_step
    budget = None
    if "tokens" in spec:
        budget = float(spec["tokens"])
    elif "text_bytes" in spec:
        meta = Path(cfg.data.data_dir) / cfg.data.dataset / "meta.json"
        bpt = json.loads(meta.read_text(encoding="utf-8"))["bytes_per_token"]
        budget = float(spec["text_bytes"]) / bpt
        run.info["bytes_per_token"] = bpt
    if budget is not None:
        steps = max(1, round(budget / tps))
        extra.append(f"train.max_steps={steps}")
        run.info["tokens"] = steps * tps
        if "evals" in spec:
            extra.append(f"train.eval_interval={max(1, steps // int(spec['evals']))}")
    if "warmup_tokens" in spec:
        extra.append(f"optim.warmup_steps={max(1, round(float(spec['warmup_tokens']) / tps))}")
    run.overrides = [*run.overrides, *extra]
    run.info["tokens_per_step"] = tps
    load_config(base, run.overrides)  # fail now, not an hour into the sweep, if a value is invalid
