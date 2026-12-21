"""Print a fully-resolved config plus derived numbers (params, tokens/step).

Usage:
    python scripts/show_config.py configs/base.yaml
    python scripts/show_config.py configs/base.yaml model.n_layer=12 train.grad_accum_steps=8
"""

from __future__ import annotations

import argparse

import yaml

from tinygpt.config import ConfigError, config_to_dict, load_config


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("config", help="path to a YAML config")
    p.add_argument("overrides", nargs="*", help="dotted overrides, e.g. model.n_layer=4")
    args = p.parse_args()

    try:
        cfg = load_config(args.config, args.overrides)
    except ConfigError as e:
        raise SystemExit(f"Config error: {e}") from None
    print(yaml.safe_dump(config_to_dict(cfg), sort_keys=False))
    m = cfg.model
    print(f"# head_dim         : {m.head_dim}")
    print(f"# params (estimate): {m.num_params_estimate() / 1e6:.2f}M")
    print(f"# tokens / step    : {cfg.tokens_per_step:,}")
    print(f"# tokens / run     : {cfg.tokens_per_step * cfg.train.max_steps / 1e6:.1f}M")


if __name__ == "__main__":
    main()
