"""Draw a training run's curves from its metrics.csv: training loss, and validation bits per byte.

Usage:
    python scripts/plot_run.py D:/tinygpt_data/kaggle_out/main_s2/runs/main \
        --out docs/img/phase8-main-run.png --title "Main run: dense 18.9M model, 1.0B tokens"

A run folder holds metrics.csv (and config.yaml, used to mark where the WSD decay starts). The
validation panel has one line per data source when the run was trained on a mix (columns
val_bpb_<source>) and a single line otherwise. Needs matplotlib (``pip install -e ".[plots]"``);
nothing in the library imports it. Colors follow the dataviz skill's validated palette: slot 1 blue
and slot 2 orange for the two sources, neutral gray for the training loss (which is measured on the
whole mix, so it must not borrow a source's color).
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # a file, never a window
import matplotlib.pyplot as plt
import yaml

SURFACE, INK, INK_2 = "#ffffff", "#191919", "#666666"
GRID, AXIS = "#e7e7e7", "#c2c2c2"
SERIES = ["#257de0", "#f47230"]  # categorical slots 1 and 2, in this order (validated)
SOURCE_NAMES = {"tinystories": "TinyStories", "fineweb_edu": "FineWeb-Edu"}


def read_rows(run_dir: Path) -> list[dict]:
    """metrics.csv rows; a step logged twice (a session redone from a checkpoint) keeps the last."""
    with open(run_dir / "metrics.csv", newline="", encoding="utf-8") as f:
        by_key: dict[tuple, dict] = {}
        for row in csv.DictReader(f):
            kind = "val" if row.get("val_bpb") else "train"
            by_key[(int(row["step"]), kind)] = row
    return [by_key[k] for k in sorted(by_key)]


def decay_start_tokens(run_dir: Path) -> float | None:
    """Tokens at which the WSD decay begins, from the run's saved config (None if unknown)."""
    try:
        cfg = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
        t, o = cfg["train"], cfg["optim"]
        per_step = t["micro_batch_size"] * t["grad_accum_steps"] * cfg["model"]["seq_len"]
        return t["max_steps"] * (1 - o["decay_frac"]) * per_step if o["schedule"] == "wsd" else None
    except (OSError, KeyError, TypeError):
        return None


def style(ax) -> None:
    """Recessive chrome: hairline horizontal grid, no top/right frame, secondary-ink ticks."""
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(0.75)
    ax.grid(axis="y", color=GRID, linewidth=0.75)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK_2, labelsize=9, length=0, pad=6)


def end_label(ax, x: float, y: float, text: str, color: str) -> None:
    """A dot with a 2px surface ring on the last point, and its label in text ink beside it."""
    ax.plot([x], [y], "o", color=color, markersize=6, markeredgecolor=SURFACE, markeredgewidth=1.5,
            clip_on=False, zorder=5)  # fmt: skip
    ax.annotate(text, (x, y), xytext=(9, 0), textcoords="offset points", va="center", ha="left",
                fontsize=9.5, color=INK, annotation_clip=False)  # fmt: skip


def millions(x: float, _pos=None) -> str:
    return "0" if x == 0 else (f"{x / 1000:g}B" if x >= 1000 else f"{x:g}M")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("run_dir", type=Path)
    p.add_argument("--out", type=Path, default=Path("docs/img/run.png"))
    p.add_argument("--title", default="Training run")
    p.add_argument("--subtitle", default="")
    args = p.parse_args()

    rows = read_rows(args.run_dir)
    train = [r for r in rows if r.get("loss")]
    val = [r for r in rows if r.get("val_bpb")]
    sources = [c[len("val_bpb_") :] for c in (val[0] if val else {}) if c.startswith("val_bpb_")]
    tokens_m = lambda r: float(r["tokens_seen"]) / 1e6  # noqa: E731
    x_max = max(tokens_m(r) for r in rows)

    plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]
    fig, (ax_l, ax_v) = plt.subplots(1, 2, figsize=(9.6, 4.4), dpi=96, facecolor=SURFACE)
    fig.subplots_adjust(left=0.07, right=0.83, top=0.72, bottom=0.13, wspace=0.42)
    fig.text(0.07, 0.945, args.title, fontsize=13, fontweight="bold", color=INK, va="top")
    if args.subtitle:
        fig.text(0.07, 0.885, args.subtitle, fontsize=9.5, color=INK_2, va="top")

    # -- left: training loss, one series, neutral ink ------------------------------------------
    style(ax_l)
    xs, ys = [tokens_m(r) for r in train], [float(r["loss"]) for r in train]
    ax_l.plot(xs, ys, color=INK_2, linewidth=1.5, solid_capstyle="round", solid_joinstyle="round")
    end_label(ax_l, xs[-1], ys[-1], f"{ys[-1]:.2f}", INK_2)
    lo = math.floor((min(ys) - 0.1) * 2) / 2  # half-nat ticks, a 2-nat window above the floor
    ax_l.set_ylim(lo, lo + 2.0)  # the first steps (loss above that) leave through the top edge
    ax_l.set_yticks([lo + 0.5 * k for k in range(4)])
    ax_l.set_title("Training loss, nats per token", loc="left", fontsize=10.5, color=INK, pad=14)

    # -- right: validation bits per byte, one line per source ----------------------------------
    style(ax_v)
    ax_v.set_title("Validation bits per byte (lower is better)", loc="left", fontsize=10.5,
                   color=INK, pad=14)  # fmt: skip
    vx = [tokens_m(r) for r in val]
    lines = [(f"val_bpb_{s}", SOURCE_NAMES.get(s, s)) for s in sources] or [
        ("val_bpb", "validation")
    ]
    values = {col: [float(r[col]) for r in val] for col, _ in lines}
    top = math.ceil((max(max(v) for v in values.values()) + 0.02) / 0.2) * 0.2
    bottom = math.floor((min(min(v) for v in values.values()) - 0.05) / 0.2) * 0.2
    for i, (col, name) in enumerate(lines):
        vy = values[col]
        color = SERIES[i % len(SERIES)] if len(lines) > 1 else SERIES[0]
        ax_v.plot(vx, vy, color=color, linewidth=1.5, solid_capstyle="round",
                  solid_joinstyle="round")  # fmt: skip
        end_label(ax_v, vx[-1], vy[-1], f"{name}  {vy[-1]:.3f}", color)
    ax_v.set_ylim(bottom, top)
    ax_v.set_yticks([bottom + 0.2 * k for k in range(round((top - bottom) / 0.2))])

    # -- both: x axis in tokens, and where the learning-rate decay starts ------------------------
    decay = decay_start_tokens(args.run_dir)
    for ax in (ax_l, ax_v):
        ax.set_xlim(0, x_max)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(millions))
        ax.set_xlabel("tokens seen", fontsize=9, color=INK_2, labelpad=8, loc="left")
        if decay is not None and decay / 1e6 < x_max:
            x = decay / 1e6
            ax.axvline(x, color=INK_2, linewidth=1.1, linestyle=(0, (6, 4)), zorder=1)
            ax.text(x - x_max * 0.012, 0.98, "decay starts", transform=ax.get_xaxis_transform(),
                    fontsize=8.5, color=INK_2, ha="right", va="top")  # fmt: skip

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=192, facecolor=SURFACE)  # 2x of the 96-dpi layout: 2px lines stay 2px
    print(f"wrote {args.out}  ({len(train)} training points, {len(val)} evaluations)")


if __name__ == "__main__":
    main()
