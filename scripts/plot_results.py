"""Draw the README's result charts from the numbers recorded in docs/EXPERIMENTS.md.

Usage: python scripts/plot_results.py   # writes docs/img/results-*.png (needs matplotlib)
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # a file, never a window
import matplotlib.pyplot as plt

from plot_run import AXIS, GRID, INK, INK_2, SERIES, SURFACE, style


def grouped(path: str, title: str, subtitle: str, groups: list[str], series: dict, fmt: str, top):
    """Two series side by side per group, every bar labelled."""
    fig, ax = plt.subplots(figsize=(9.6, 4.4), dpi=96, facecolor=SURFACE)
    fig.subplots_adjust(left=0.07, right=0.97, top=0.72, bottom=0.14)
    fig.text(0.07, 0.945, title, fontsize=13, fontweight="bold", color=INK, va="top")
    fig.text(0.07, 0.875, subtitle, fontsize=9.5, color=INK_2, va="top")
    style(ax)
    for i, (name, values) in enumerate(series.items()):
        xs = [g + (i - 0.5) * 0.34 for g in range(len(groups))]
        ax.bar(xs, values, width=0.32, color=SERIES[i], label=name, zorder=2)
        for x, v in zip(xs, values, strict=True):
            ax.annotate(fmt.format(v), (x, v), xytext=(0, 4), textcoords="offset points",
                        ha="center", fontsize=9, color=INK)  # fmt: skip
    ax.set_xticks(range(len(groups)), groups)
    ax.set_ylim(0, top)
    ax.spines["bottom"].set_color(AXIS)
    ax.grid(axis="y", color=GRID)
    ax.legend(frameon=False, ncols=2, loc="lower right", bbox_to_anchor=(1, 1.02), fontsize=9.5)
    fig.savefig(path, dpi=192, facecolor=SURFACE)
    print(f"wrote {path}")


if __name__ == "__main__":
    plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]
    grouped(
        "docs/img/results-muon.png",
        "Muon against AdamW at equal tokens",
        "Validation bits per byte after 50M tokens of TinyStories (lower is better)",
        ["width 128 (3.7M params)", "width 256 (10.1M)", "width 384 (18.9M)"],
        {"AdamW, tuned": [0.682, 0.619, 0.597], "Muon": [0.655, 0.597, 0.576]},
        "{:.3f}",
        0.78,
    )
    grouped(
        "docs/img/results-tool-calls.png",
        "Tool calls before and after RL (GRPO)",
        "Tool turns whose call gives the right result, %",
        [
            "seen wordings",
            "new wordings",
            "after a story,\nseen wordings",
            "after a story,\nnew wordings",
        ],
        {"SFT": [99.2, 67.6, 86.6, 50.6], "SFT + GRPO": [98.8, 68.5, 95.3, 64.9]},
        "{:.1f}",
        112,
    )
