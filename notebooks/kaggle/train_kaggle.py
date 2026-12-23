"""Kaggle launcher: wires paths, then runs scripts/train.py with one process per GPU.

Runs as a Kaggle *script kernel* with internet OFF. Inputs (private datasets of this account):
  kamal2026/tinygpt-code     source code + configs (no pip install needed)
  kamal2026/tinygpt-mix16k   the Phase 8 data: TinyStories + FineWeb-Edu shards + meta.json
                             (+ the tokenizer that made them)
With 2 GPUs it starts ``torch.distributed.run`` (data parallel, see docs/DECISIONS.md D-012); the
global batch is the same on any GPU count, so a checkpoint resumes on one or two GPUs alike.
Resume: attach a previous session's output as an input (kernel_sources in kernel-metadata.json); the
run's ``last.pt`` found under /kaggle/input is copied into /kaggle/working/runs and used.

The run itself is described by CONFIG (configs/main.yaml); only the per-session time budget is set
here. Free sessions are limited, so the run stops itself after MAX_MINUTES with a checkpoint, and
the next push continues it. Edit MAX_MINUTES before every push.
"""

import glob
import os
import shutil
import subprocess
import sys

INPUT, WORK = "/kaggle/input", "/kaggle/working"
RUN_NAME = "main"
CONFIG = "configs/main.yaml"
DATASET = "mix16k"  # `data.dataset`; the Kaggle dataset folder is tinygpt-<DATASET>
# Training minutes of THIS session (graceful stop with a checkpoint; compile counts, the ~2 minutes
# of start-up and data copy do not). Session 1 was a 20-minute check of the first 2,289 steps; the
# rest of the run needs about 106 minutes at the 140k tokens/s it measured, so 150 is a ceiling.
MAX_MINUTES = 150
OVERRIDES = [
    f"train.run_name={RUN_NAME}",
    "train.out_dir=/kaggle/working/runs",
    f"train.max_minutes={MAX_MINUTES}",
]


def find_one(pattern: str) -> str:
    hits = sorted(glob.glob(f"{INPUT}/**/{pattern}", recursive=True))
    if not hits:
        raise SystemExit(f"{pattern} not found under {INPUT}; attach the datasets.")
    return hits[0]


code_root = os.path.dirname(find_one("pyproject.toml"))
input_data_dir = os.path.dirname(find_one(f"tinygpt-{DATASET}/meta.json"))
# Memory-mapped shards read cold from the input mount are slow (4k -> 29k tok/s in the first smoke
# run): copy them to local disk once, before any training process starts.
data_dir = f"/tmp/{DATASET}"
if not os.path.exists(data_dir):
    shutil.copytree(input_data_dir, data_dir)
print("code:", code_root, "| data:", data_dir, flush=True)

# Restore this run's checkpoint from a previous session's output, if attached.
for ck in glob.glob(f"{INPUT}/**/runs/{RUN_NAME}/last.pt", recursive=True):
    run = os.path.dirname(ck)
    dst = os.path.join(WORK, "runs", RUN_NAME)
    if not os.path.exists(dst):
        shutil.copytree(run, dst)
        print("restored previous run:", dst, flush=True)

import torch  # noqa: E402  (only to count GPUs; training happens in the child processes)

n_gpu = torch.cuda.device_count()
if n_gpu == 0:
    raise SystemExit("No GPU in this session: enable a GPU accelerator for the kernel.")
print("gpus:", n_gpu, torch.cuda.get_device_name(0), flush=True)

train_py = os.path.join(code_root, "scripts", "train.py")
config = os.path.join(code_root, CONFIG)
args = [train_py, config, *OVERRIDES, "data.data_dir=/tmp", f"data.dataset={DATASET}"]
if n_gpu > 1:
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone"]
    cmd += [f"--nproc_per_node={n_gpu}", *args]
else:
    cmd = [sys.executable, *args]
env = {
    **os.environ,
    "PYTHONPATH": os.path.join(code_root, "src"),
    "PYTHONDONTWRITEBYTECODE": "1",
    "PYTHONUNBUFFERED": "1",
}
print("running:", " ".join(cmd), flush=True)
sys.exit(subprocess.run(cmd, env=env).returncode)
