"""Summarise a sweep folder as markdown tables (Phase 6).

Usage:
    python scripts/sweep_report.py runs/sweeps/p6a-lr-adamw
    python scripts/sweep_report.py runs/sweeps/p6a-lr-adamw --rows optim.lr --cols model.d_model
    python scripts/sweep_report.py runs/sweeps/p6a-lr-adamw --optimum optim.lr --by model.d_model
    python scripts/sweep_report.py runs/sweeps/p6c-tricks --baseline base        # ablation table
    python scripts/sweep_report.py runs/sweeps/p6b-muon --where optim.muon_scale=spectral
    python scripts/sweep_report.py runs/sweeps/p6b-muon runs/sweeps/p6c1-schedules-batch --rows ...

The first table has one row per run (only the config keys that differ are shown). With --rows and
--cols a second table pivots the metric over two config keys; several seeds in a cell are averaged
and shown with their spread. The best cell of each column is bold. With --optimum (and --by) a
third table gives the best value of that key for every value of the --by key (the best learning
rate per width), read between the grid points, and how it scales. With --baseline NAME the
runs are grouped into variants (seeds of the same run are one variant, `softcap-s1338` is a seed
of `softcap`) and each is compared with the baseline against its seed-to-seed noise. Paste the
output into docs/EXPERIMENTS.md. Several sweep folders can be given: their runs are pooled, which is
how a later sweep extends an earlier grid (run names must differ between the folders).
"""

from __future__ import annotations

import argparse

from tinygpt.sweep import load_runs, optimum_table, pivot, select, table, variant_table


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("sweep_dir", nargs="+", help="one or more sweep folders (their runs are pooled)")
    p.add_argument("--rows", help="config key for the pivot rows, e.g. optim.lr")
    p.add_argument("--cols", help="config key for the pivot columns, e.g. model.d_model")
    p.add_argument("--metric", default="final_val_bpb", help="key of result.json (default: bpb)")
    p.add_argument("--best", choices=["col", "row", "none"], default="col")
    p.add_argument("--sort", action="store_true", help="sort the run table by the metric")
    p.add_argument(
        "--where", action="append", default=[], metavar="KEY=VALUE",
        help="only runs whose config has this value (repeatable), e.g. optim.muon_scale=spectral",
    )  # fmt: skip
    p.add_argument("--optimum", metavar="KEY", help="best value of this key, e.g. optim.lr")
    p.add_argument("--by", default="model.d_model", help="...for each value of this key")
    p.add_argument("--baseline", help="variant name to compare every variant with (ablation table)")
    p.add_argument("--sigma", type=float, help="seed noise (default: std of the baseline's seeds)")
    args = p.parse_args()

    runs = [run for d in args.sweep_dir for run in load_runs(d)]
    if runs and args.where:
        runs = select(runs, args.where)
    if not runs:
        raise SystemExit(
            f"no finished-or-started runs (result.json + config.yaml) in {' '.join(args.sweep_dir)}"
        )
    print(table(runs, args.metric, args.sort))
    if args.rows and args.cols:
        print()
        print(pivot(runs, args.rows, args.cols, args.metric, args.best))
    if args.optimum:
        print()
        print(optimum_table(runs, args.optimum, args.by, args.metric))
    if args.baseline:
        print()
        print(variant_table(runs, args.baseline, args.sigma, args.metric))


if __name__ == "__main__":
    main()
