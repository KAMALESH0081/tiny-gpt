"""Kaggle launcher: no logic lives here, it only wires paths and calls tinygpt.training.train.

Runs as a Kaggle *script kernel* with internet OFF. Inputs (private datasets of this account):
  kamal2026/tinygpt-code         source code + configs + tokenizer (no pip install needed)
  kamal2026/tinygpt-tinystories  tokenized shards + meta.json
Resume: attach a previous run's output as an input (kernel_sources in kernel-metadata.json);
any ``last.pt`` found under /kaggle/input is copied into /kaggle/working/runs and used.

Edit OVERRIDES below (or the config) to change the run. Free sessions are limited, so the run
stops itself after train.max_minutes with a checkpoint, and the next session continues it.
"""

import glob
import os
import shutil
import sys

INPUT, WORK = "/kaggle/input", "/kaggle/working"
OVERRIDES = [
    "train.run_name=base-tinystories",
    "train.out_dir=/kaggle/working/runs",
    "train.max_steps=5800",  # 5800 x 65,536 = 380M tokens = one epoch
    "train.max_minutes=170",  # graceful stop with a checkpoint; push again to resume
    "train.eval_interval=250",
    "train.ckpt_interval=250",
    "train.log_interval=10",
]


def find_one(pattern: str) -> str:
    hits = sorted(glob.glob(f"{INPUT}/**/{pattern}", recursive=True))
    if not hits:
        raise SystemExit(f"{pattern} not found under {INPUT}; attach the datasets.")
    return hits[0]


code_root = os.path.dirname(find_one("pyproject.toml"))
input_data_dir = os.path.dirname(find_one("meta.json"))
# The first smoke run showed throughput climbing from 4k to 29k tokens/s as the memory-mapped shards
# were read for the first time from the (slow, cold) input mount. Copy them to local disk once.
data_dir = "/tmp/tinystories"
if not os.path.exists(data_dir):
    shutil.copytree(input_data_dir, data_dir)
sys.path.insert(0, os.path.join(code_root, "src"))
print("code:", code_root, "| data:", data_dir)

import torch  # noqa: E402

print(
    "torch",
    torch.__version__,
    "| cuda:",
    torch.cuda.is_available(),
    "| gpus:",
    torch.cuda.device_count(),
)
if not torch.cuda.is_available():
    raise SystemExit("No GPU in this session: enable a GPU accelerator for the kernel.")
print(torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))

# Restore checkpoints from a previous session's output, if attached.
for ck in glob.glob(f"{INPUT}/**/runs/*/last.pt", recursive=True):
    run = os.path.dirname(ck)
    dst = os.path.join(WORK, "runs", os.path.basename(run))
    if not os.path.exists(dst):
        shutil.copytree(run, dst)
        print("restored previous run:", dst)

from tinygpt.config import load_config  # noqa: E402
from tinygpt.training import train  # noqa: E402

cfg = load_config(os.path.join(code_root, "configs", "base.yaml"), OVERRIDES)
summary = train(cfg, data_dir=data_dir)
print("summary:", {k: v for k, v in summary.items() if k not in ("losses", "val")})
print("val:", summary["val"])
