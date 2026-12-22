"""Pretrain (or resume) a model from a YAML config.

Usage:
    python scripts/train.py configs/base.yaml data.data_dir=D:/tinygpt_data
    python scripts/train.py configs/base.yaml train.max_steps=200 train.run_name=smoke

Re-running the same command resumes from runs/<run_name>/last.pt automatically.
"""

from __future__ import annotations

import argparse

from tinygpt.config import ConfigError, load_config
from tinygpt.training import train


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("config")
    p.add_argument("overrides", nargs="*", help="dotted overrides, e.g. train.max_steps=100")
    args = p.parse_args()
    try:
        cfg = load_config(args.config, args.overrides)
    except ConfigError as e:
        raise SystemExit(f"Config error: {e}") from None
    train(cfg)


if __name__ == "__main__":
    main()
