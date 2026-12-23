"""Run a sweep: many training runs from one spec file (Phase 6).

Usage:
    python scripts/sweep.py configs/sweeps/p6-smoke.yaml --dry-run
    python scripts/sweep.py configs/sweeps/p6a-lr-adamw.yaml --gpus 0,1 \
        --set data.data_dir=D:/tinygpt_data

Each run is a separate `scripts/train.py` process, pinned to one GPU (`--gpus 0,1` runs two runs at
a time). Results land in <out>/<sweep name>/<run name>/ (result.json, metrics.csv, config.yaml).
Run the same command again after an interruption: finished runs are skipped, the rest continue.
Summarise with `python scripts/sweep_report.py <out>/<sweep name>`.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from tinygpt.config import ConfigError
from tinygpt.sweep import execute, expand_spec, load_spec, read_result

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("spec", help="sweep spec YAML (see src/tinygpt/sweep/spec.py)")
    p.add_argument("--out", default="runs/sweeps", help="root folder for sweep results")
    p.add_argument("--gpus", help="comma-separated GPU indices, one parallel worker each (0,1)")
    p.add_argument("--workers", type=int, default=1, help="unpinned parallel workers (CPU runs)")
    p.add_argument(
        "--set", action="append", default=[], metavar="KEY=VAL",
        help="override for every run, e.g. data.data_dir=/tmp/data (repeatable)",
    )  # fmt: skip
    p.add_argument(
        "--max-minutes", type=float, default=0.0,
        help="start no new run after this many minutes (a session budget)",
    )  # fmt: skip
    p.add_argument("--run-timeout", type=float, default=0.0, help="kill a run after N minutes")
    p.add_argument(
        "--force", action="store_true", help="re-run finished runs with a changed config"
    )
    p.add_argument(
        "--prune", action="store_true",
        help="delete each finished run's last.pt (keeps snap_*.pt): small Kaggle output",
    )  # fmt: skip
    p.add_argument("--dry-run", action="store_true", help="print the plan and exit")
    args = p.parse_args()

    try:
        spec = load_spec(args.spec)
        runs = expand_spec(spec, ROOT, args.set)
    except (ConfigError, FileNotFoundError, KeyError) as e:
        raise SystemExit(f"Sweep spec error: {e}") from None

    out_dir = Path(args.out) / spec["name"]
    base = ROOT / spec["base"]
    print(f"sweep '{spec['name']}': {len(runs)} runs -> {out_dir}")
    print(f"{'run':44s} {'tokens':>9s} {'tok/step':>9s}  state")
    for r in runs:
        res = read_result(out_dir / r.name)
        state = "finished" if res and res.get("finished") else "to do"
        tokens = f"{r.info['tokens'] / 1e6:.1f}M" if "tokens" in r.info else "-"
        print(f"{r.name:44s} {tokens:>9s} {r.info['tokens_per_step']:>9,d}  {state}")
    if args.dry_run:
        return

    devices: list[str | None] = (
        [g.strip() for g in args.gpus.split(",")] if args.gpus else [None] * max(args.workers, 1)
    )
    try:
        outcomes = execute(
            runs, repo_root=ROOT, base=base, out_dir=out_dir, devices=devices,
            max_minutes=args.max_minutes, run_timeout_minutes=args.run_timeout, force=args.force,
            prune=args.prune,
        )  # fmt: skip
    except (RuntimeError, FileNotFoundError) as e:
        raise SystemExit(str(e)) from None

    counts: dict[str, int] = {}
    for o in outcomes:
        counts[o.status] = counts.get(o.status, 0) + 1
    print("summary:", ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
    if counts.get("not_started"):
        print("time budget reached: run the same command again to continue.")
    if counts.get("failed"):
        sys.exit(1)


if __name__ == "__main__":
    main()
