"""Kaggle launcher for sweeps (Phase 6) and the MoE pilot (Phase 7): one training run per GPU.

Runs as a Kaggle *script kernel* with internet OFF. Inputs (private datasets of this account):
  kamal2026/tinygpt-code         source code + configs (no pip install needed)
  kamal2026/tinygpt-tinystories  tokenized shards + meta.json   (the 16k-vocab data)
  (the 8k / 32k-vocab shards of the Phase 6 tokenizer ablation are attached only for that sweep)
Every sweep spec in SWEEPS runs through scripts/sweep.py with ``--gpus 0,1``: each run is its own
process pinned to one GPU, so two *different* runs train at the same time. That is how a 4-19M
model uses two T4s well (data parallel would spend its time in the all-reduce, D-012).

Resume: a finished run is skipped, so after a session ends attach its output as an input
(``kernel_sources`` in kernel-metadata.json) and push again: the finished sweeps found under
/kaggle/input are copied back first and only the rest runs. The 12-hour session limit is far away;
MAX_MINUTES is the budget we agreed on for the whole session: no new run starts after it, running
ones finish; a sweep that starts late gets what is left, and one that finds nothing left is skipped.

Edit SWEEPS / MAX_MINUTES below before every push. Results (result.json, metrics.csv per run, no
checkpoints except WSD snapshots) end up in /kaggle/working/sweeps and are downloaded with
``kaggle kernels output``; summarise them on the laptop with scripts/sweep_report.py.
"""

import glob
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

# The environment variables only exist so the whole launcher can be rehearsed on a laptop
# (SWEEP_DRY_RUN=1 prints the plan and needs no GPU); on Kaggle none of them is set.
INPUT = os.environ.get("KAGGLE_INPUT_DIR", "/kaggle/input")
WORK = os.environ.get("KAGGLE_WORKING_DIR", "/kaggle/working")
DATA_ROOT = os.environ.get("SWEEP_DATA_ROOT", "/tmp/data")
DRY_RUN = os.environ.get("SWEEP_DRY_RUN") == "1"
SWEEPS = [  # spec files, relative to the code dataset root (p6c2 branches off p6c1: keep order)
    "configs/sweeps/p7a-moe-pilot.yaml",
]
MAX_MINUTES = 100  # start no new run after this many minutes into the session (all sweeps share it)
# Kill a run that hangs. The MoE pilot needs about 30-40 minutes per run (57.9k tok/s measured on
# one T4 at 100M tokens, plus compile, evaluation and the second process on the machine).
RUN_TIMEOUT_MINUTES = 70
COMMON_SET = ["train.compile=true"]  # applied to every run of every sweep
T0 = time.time()


def find_one(pattern: str) -> str:
    hits = sorted(glob.glob(f"{INPUT}/**/{pattern}", recursive=True))
    if not hits:
        raise SystemExit(f"{pattern} not found under {INPUT}; attach the datasets.")
    return hits[0]


code_root = os.path.dirname(find_one("pyproject.toml"))

# Memory-mapped shards read cold from the input mount are slow (4k -> 29k tok/s in the first smoke
# run): copy every shard folder to local disk once, before any training process starts. A shard
# folder is the folder of a meta.json; its name is what `data.dataset` calls it.
DATASET_NAMES = {  # the folder name Kaggle gives -> the name `data.dataset` uses
    "tinygpt-tinystories": "tinystories",
    "tinygpt-tinystories-8k": "tinystories_8k",
    "tinygpt-tinystories-32k": "tinystories_32k",
}
data_root = DATA_ROOT
os.makedirs(data_root, exist_ok=True)
for meta in sorted(glob.glob(f"{INPUT}/**/meta.json", recursive=True)):
    src = os.path.dirname(meta)
    name = DATASET_NAMES.get(os.path.basename(src), os.path.basename(src))
    if not os.path.exists(f"{data_root}/{name}"):
        shutil.copytree(src, f"{data_root}/{name}")
        print(f"data: {src} -> {data_root}/{name}", flush=True)

# Restore finished sweeps from a previous session's output (attached as an input).
sweeps_dir = f"{WORK}/sweeps"
for prev in glob.glob(f"{INPUT}/**/sweeps/*", recursive=True):
    if os.path.isdir(prev) and not os.path.exists(f"{sweeps_dir}/{os.path.basename(prev)}"):
        shutil.copytree(prev, f"{sweeps_dir}/{os.path.basename(prev)}")
        print("restored previous sweep:", os.path.basename(prev), flush=True)

import torch  # noqa: E402  (only to count GPUs; training happens in the child processes)
import yaml  # noqa: E402

n_gpu = torch.cuda.device_count()
if n_gpu == 0 and not DRY_RUN:
    raise SystemExit("No GPU in this session: enable a GPU accelerator for the kernel.")
gpus = ",".join(str(i) for i in range(n_gpu))
print(f"gpus: {n_gpu} | code: {code_root}", flush=True)

env = {
    **os.environ,
    "PYTHONPATH": os.path.join(code_root, "src"),
    "PYTHONDONTWRITEBYTECODE": "1",  # the input mount is read-only
    "PYTHONUNBUFFERED": "1",
}
py = sys.executable
failed = False
for spec in SWEEPS:
    name = yaml.safe_load(Path(f"{code_root}/{spec}").read_text(encoding="utf-8"))["name"]
    elapsed = (time.time() - T0) / 60
    print(f"\n===== sweep {name} ({elapsed:.1f} min into the session) =====", flush=True)
    left = MAX_MINUTES - elapsed
    if left <= 0:  # (--max-minutes 0 would mean "no limit", so never pass it)
        print(f"budget of {MAX_MINUTES} min used up: sweep {name} skipped", flush=True)
        failed = True
        continue
    cmd = [
        py, "scripts/sweep.py", spec, "--out", sweeps_dir, "--gpus", gpus, "--prune",
        "--max-minutes", f"{left:.2f}", "--run-timeout", str(RUN_TIMEOUT_MINUTES),
        "--set", f"data.data_dir={data_root}",
        *[a for kv in COMMON_SET for a in ("--set", kv)],
        *(["--dry-run"] if DRY_RUN else []),
    ]  # fmt: skip
    code = subprocess.run(cmd, cwd=code_root, env=env).returncode
    failed = failed or code != 0
    if not DRY_RUN:  # the table for the kernel log (the laptop prints it again from the files)
        report = [py, "scripts/sweep_report.py", f"{sweeps_dir}/{name}", "--sort"]
        subprocess.run(report, cwd=code_root, env=env)

print(f"\nall sweeps done in {(time.time() - T0) / 60:.1f} min", flush=True)
sys.exit(1 if failed else 0)
