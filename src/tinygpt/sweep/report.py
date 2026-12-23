"""Collect a sweep's results into markdown tables (Phase 6).

Reads ``<run>/result.json`` and ``<run>/config.yaml`` of every run in a sweep folder. Two views:

* ``table``: one row per run, with the config keys that actually differ between the runs
  (so the table shows what was varied and nothing else) next to the metrics.
* ``pivot``: rows x columns of one metric, e.g. learning rate x width. Runs that share a cell
  (several seeds) are averaged and shown with their spread; the best cell of each column is bold.

The primary metric is validation bits-per-byte (``final_val_bpb``), the one number that stays
comparable across tokenizers and vocabulary sizes.
"""

from __future__ import annotations

import json
import math
import re
import statistics
from pathlib import Path
from typing import Any

import numpy as np
import yaml

# Config keys that never carry the meaning of a sweep, even though they differ between runs.
_HIDE = {"train.run_name", "train.out_dir", "train.max_steps", "train.eval_interval"}


def flatten(d: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key + "."))
        else:
            out[key] = tuple(v) if isinstance(v, list) else v
    return out


def load_runs(sweep_dir: str | Path) -> list[dict[str, Any]]:
    """[{'name', 'cfg' (flat), 'result'}...] for every run folder that has a result.json."""
    runs = []
    for run_dir in sorted(Path(sweep_dir).iterdir()):
        res, cfg = run_dir / "result.json", run_dir / "config.yaml"
        if not (run_dir.is_dir() and res.exists() and cfg.exists()):
            continue
        runs.append(
            {
                "name": run_dir.name,
                "cfg": flatten(yaml.safe_load(cfg.read_text(encoding="utf-8"))),
                "result": json.loads(res.read_text(encoding="utf-8")),
            }
        )
    return runs


def varying_keys(runs: list[dict[str, Any]]) -> list[str]:
    """Config keys whose value differs between runs (in config order), minus bookkeeping keys."""
    if not runs:
        return []
    keys = [k for k in runs[0]["cfg"] if k not in _HIDE]
    return [k for k in keys if len({repr(r["cfg"].get(k)) for r in runs}) > 1]


def value_of(run: dict[str, Any], metric: str) -> float:
    """The metric, or NaN if the run is unfinished or diverged (so it never wins a comparison)."""
    res = run["result"]
    v = res.get(metric)
    if v is None or not res.get("finished", False) or res.get("diverged"):
        return math.nan
    return float(v)


def _fmt_value(v: Any) -> str:
    if isinstance(v, float):
        return format(v, "g")
    if isinstance(v, tuple):
        return ",".join(_fmt_value(x) for x in v)
    return str(v)


def cell(values: list[float], digits: int = 4) -> str:
    good = [v for v in values if not math.isnan(v)]
    if not good:
        return "n/a"
    mean = sum(good) / len(good)
    if len(good) == 1:
        return f"{mean:.{digits}f}"
    return f"{mean:.{digits}f} ±{statistics.stdev(good):.{digits}f} (n={len(good)})"


def table(
    runs: list[dict[str, Any]], metric: str = "final_val_bpb", sort_by_metric: bool = False
) -> str:
    keys = varying_keys(runs)
    if sort_by_metric:  # best first; failed / unfinished runs (NaN) last

        def rank(r: dict[str, Any]) -> tuple[bool, float, str]:
            v = value_of(r, metric)
            return (math.isnan(v), 0.0 if math.isnan(v) else v, r["name"])

        rows = sorted(runs, key=rank)
    else:
        rows = sorted(runs, key=lambda r: r["name"])
    head = ["run", *keys, "val bpb", "val loss", "tok/s", "min", "note"]
    lines = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    for r in rows:
        res = r["result"]
        note = "diverged" if res.get("diverged") else ("" if res.get("finished") else "unfinished")
        if res.get("skipped_steps"):
            note = f"{note} {res['skipped_steps']} skipped".strip()
        bpb, loss = value_of(r, "final_val_bpb"), value_of(r, "final_val_loss")
        tps = res.get("tokens_per_sec")
        cells = [
            r["name"],
            *[_fmt_value(r["cfg"].get(k)) for k in keys],
            "n/a" if math.isnan(bpb) else f"{bpb:.4f}",
            "n/a" if math.isnan(loss) else f"{loss:.4f}",
            f"{tps / 1000:.1f}k" if tps else "",
            f"{res.get('elapsed_s', 0) / 60:.1f}",
            note,
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def pivot(
    runs: list[dict[str, Any]],
    rows_key: str,
    cols_key: str,
    metric: str = "final_val_bpb",
    best: str = "col",
) -> str:
    """Rows x columns of ``metric``; several runs in one cell are averaged (mean ±std (n))."""
    cells: dict[tuple[str, str], list[float]] = {}
    row_vals: list[str] = []
    col_vals: list[str] = []
    for r in runs:
        rv, cv = _fmt_value(r["cfg"].get(rows_key)), _fmt_value(r["cfg"].get(cols_key))
        cells.setdefault((rv, cv), []).append(value_of(r, metric))
        if rv not in row_vals:
            row_vals.append(rv)
        if cv not in col_vals:
            col_vals.append(cv)
    row_vals.sort(key=_sort_key)
    col_vals.sort(key=_sort_key)

    def mean(rv: str, cv: str) -> float:
        good = [v for v in cells.get((rv, cv), []) if not math.isnan(v)]
        return sum(good) / len(good) if good else math.nan

    winners: set[tuple[str, str]] = set()
    groups = [[(rv, cv) for rv in row_vals] for cv in col_vals] if best == "col" else (
        [[(rv, cv) for cv in col_vals] for rv in row_vals] if best == "row" else []
    )  # fmt: skip
    for group in groups:
        scored = [(mean(*k), k) for k in group if not math.isnan(mean(*k))]
        if scored:
            winners.add(min(scored)[1])

    head = f"{rows_key} \\ {cols_key}"
    lines = [
        "| " + " | ".join([head, *col_vals]) + " |",
        "|" + "|".join("---" for _ in range(len(col_vals) + 1)) + "|",
    ]
    for rv in row_vals:
        out = []
        for cv in col_vals:
            text = cell(cells.get((rv, cv), []))
            out.append(f"**{text}**" if (rv, cv) in winners else text)
        lines.append("| " + " | ".join([rv, *out]) + " |")
    return "\n".join(lines)


def _sort_key(text: str) -> tuple[int, float, str]:
    try:
        return (0, float(text), text)
    except ValueError:
        return (1, 0.0, text)


def parabola_vertex(xs: list[float], ys: list[float]) -> float | None:
    """x of the minimum of the parabola through three points, or None if it opens downwards.

    The learning-rate grid is coarse (a factor 2 between neighbours), so the best grid point is
    only good to within half a step. A parabola through the best point and its two neighbours, in
    log2(lr) where the loss curve is roughly a bowl, reads the optimum between the grid points."""
    a, b, _ = np.polyfit(xs, ys, 2)
    if a <= 0:
        return None
    return float(-b / (2 * a))


def lr_optimum(
    runs: list[dict[str, Any]],
    x_key: str = "optim.lr",
    group_key: str = "model.d_model",
    metric: str = "final_val_bpb",
) -> list[dict[str, Any]]:
    """For every value of ``group_key`` (e.g. a width): the best ``x_key`` (e.g. a learning rate).

    Each entry has the best grid point (``best_x``, its ``best_y``, seeds averaged), the
    ``interpolated`` optimum from a parabola through it and its neighbours in log2(x) (None at the
    edge of the grid, where the true optimum lies outside what was swept), and ``at_edge``."""
    grid: dict[str, dict[float, list[float]]] = {}
    for r in runs:
        v = value_of(r, metric)
        x = r["cfg"].get(x_key)
        if math.isnan(v) or x is None:
            continue
        grid.setdefault(_fmt_value(r["cfg"].get(group_key)), {}).setdefault(float(x), []).append(v)
    out = []
    for group in sorted(grid, key=_sort_key):
        pts = sorted((x, sum(vs) / len(vs)) for x, vs in grid[group].items())
        best = min(range(len(pts)), key=lambda i: pts[i][1])
        at_edge = best in (0, len(pts) - 1)
        interpolated = None
        if not at_edge:
            window = pts[best - 1 : best + 2]
            vertex = parabola_vertex([math.log2(x) for x, _ in window], [y for _, y in window])
            if vertex is not None:
                interpolated = 2**vertex
        out.append(
            {
                "group": group, "points": len(pts), "best_x": pts[best][0],
                "best_y": pts[best][1], "interpolated": interpolated, "at_edge": at_edge,
            }
        )  # fmt: skip
    return out


def optimum_table(
    runs: list[dict[str, Any]],
    x_key: str = "optim.lr",
    group_key: str = "model.d_model",
    metric: str = "final_val_bpb",
) -> str:
    """Markdown: the best learning rate per width, and how it scales with width (a power law)."""
    rows = lr_optimum(runs, x_key, group_key, metric)
    head = [group_key, f"best {x_key}", metric, "interpolated", "note"]
    lines = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    usable: list[tuple[float, float]] = []
    for row in rows:
        interp = row["interpolated"]
        note = "best point is at the edge of the grid: extend it" if row["at_edge"] else ""
        lines.append(
            "| " + " | ".join(
                [row["group"], format(row["best_x"], "g"), f"{row['best_y']:.4f}",
                 "" if interp is None else format(interp, ".3g"), note]
            ) + " |"
        )  # fmt: skip
        try:
            g = float(row["group"])
        except ValueError:
            continue
        if not row["at_edge"]:
            usable.append((g, interp if interp is not None else row["best_x"]))
    if len(usable) >= 2:
        slope = float(
            np.polyfit([math.log2(g) for g, _ in usable], [math.log2(x) for _, x in usable], 1)[0]
        )
        lines.append(
            f"\nFit over {len(usable)} groups: best {x_key} ∝ {group_key}^{slope:.2f} "
            "(-1: halves when the width doubles, as AdamW does; 0: transfers unchanged)."
        )
    return "\n".join(lines)


def select(runs: list[dict[str, Any]], where: list[str]) -> list[dict[str, Any]]:
    """The runs whose config matches every ``KEY=VALUE`` in ``where`` (numbers compare as numbers,
    so ``optim.lr=0.008`` matches 8e-3). Lets one sweep hold several variants and still give a
    clean table for each: ``--where optim.muon_scale=spectral --where optim.lr=0.002``."""
    wanted: list[tuple[str, str]] = []
    for item in where:
        key, sep, value = item.partition("=")
        if not sep:
            raise ValueError(f"--where wants KEY=VALUE, got {item!r}")
        wanted.append((key.strip(), value.strip()))

    def same(actual: Any, value: str) -> bool:
        if actual is None:
            return False
        try:
            return math.isclose(float(actual), float(value), rel_tol=1e-9)
        except (TypeError, ValueError):
            return _fmt_value(actual).lower() == value.lower()

    return [r for r in runs if all(same(r["cfg"].get(k), v) for k, v in wanted)]


_SEED_SUFFIX = re.compile(r"-s\d+$")


def variant_of(name: str) -> str:
    """A run's name without its seed suffix: 'softcap-s1338' -> 'softcap'."""
    return _SEED_SUFFIX.sub("", name)


def variant_table(
    runs: list[dict[str, Any]],
    baseline: str,
    sigma: float | None = None,
    metric: str = "final_val_bpb",
) -> str:
    """The ablation table: one row per variant (runs that differ only in the seed are one variant),
    its mean +- std over seeds, and whether it beats ``baseline`` by more than the noise.

    The noise is sigma, the run-to-run spread of the baseline (taken from its seeds, or given).
    A difference of two means over n and n_base runs has a standard error of
    sigma * sqrt(1/n + 1/n_base); it is called real only beyond TWO standard errors, otherwise
    "within noise". Lower is better (bits per byte)."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for r in runs:
        groups.setdefault(variant_of(r["name"]), []).append(r)
    if baseline not in groups:
        raise KeyError(f"baseline {baseline!r} is not a variant of this sweep: {sorted(groups)}")

    def good(label: str) -> list[float]:
        return [v for v in (value_of(r, metric) for r in groups[label]) if not math.isnan(v)]

    base = good(baseline)
    if not base:
        raise ValueError(f"baseline {baseline!r} has no finished runs")
    if sigma is None and len(base) >= 3:
        sigma = statistics.stdev(base)
    base_mean = sum(base) / len(base)

    def mean_of(label: str) -> float:
        vals = good(label)
        return sum(vals) / len(vals) if vals else math.inf

    head = [
        "variant",
        "n",
        "params",
        "val bpb",
        "Δ vs baseline",
        "Δ / std. err.",
        "tok/s",
        "verdict",
    ]
    lines = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    for label in sorted(groups, key=lambda k: (mean_of(k), k)):
        vals = good(label)
        res = groups[label][0]["result"]
        params = f"{res['params'] / 1e6:.2f}M" if res.get("params") else ""
        tps = [r["result"].get("tokens_per_sec") for r in groups[label]]
        tps = [t for t in tps if t]
        speed = f"{sum(tps) / len(tps) / 1000:.1f}k" if tps else ""
        if not vals:
            lines.append(f"| {label} | 0 | {params} | n/a | | | {speed} | no finished run |")
            continue
        delta = sum(vals) / len(vals) - base_mean
        if label == baseline:
            verdict, z_text, d_text = "baseline", "", ""
        elif sigma is None:
            verdict, z_text, d_text = "no noise estimate (give --sigma)", "", f"{delta:+.4f}"
        else:
            se = sigma * math.sqrt(1 / len(vals) + 1 / len(base))
            z = delta / se if se else math.inf
            z_text, d_text = f"{z:+.1f}", f"{delta:+.4f}"
            verdict = "better" if z < -2 else ("worse" if z > 2 else "within noise")
        lines.append(
            f"| {label} | {len(vals)} | {params} | {cell(vals)} | {d_text} | {z_text} | {speed} "
            f"| {verdict} |"
        )
    note = (
        f"\nbaseline `{baseline}`: n={len(base)}, mean {base_mean:.4f}, "
        + (f"sigma {sigma:.4f}" if sigma is not None else "sigma unknown")
        + ". A difference counts only beyond 2 standard errors (sigma * sqrt(1/n + 1/n_baseline))."
    )
    return "\n".join(lines) + note
