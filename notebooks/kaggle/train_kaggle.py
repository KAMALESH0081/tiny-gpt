"""Kaggle launcher: wires paths, then runs scripts/train.py with one process per GPU.

Runs as a Kaggle *script kernel* with internet OFF. Inputs (private datasets of this account):
  kamal2026/tinygpt-code         source code + configs + tokenizer (no pip install needed)
  kamal2026/tinygpt-tinystories  tokenized shards + meta.json
With 2 GPUs it starts ``torch.distributed.run`` (data parallel, see docs/DECISIONS.md D-012); the
global batch is the same on any GPU count, so a checkpoint resumes on one or two GPUs alike.
Resume: attach a previous run's output as an input (kernel_sources in kernel-metadata.json); the
run's ``last.pt`` found under /kaggle/input is copied into /kaggle/working/runs and used.

Edit RUN_NAME / OVERRIDES below (or the config) to change the run. Free sessions are limited, so the
run stops itself after train.max_minutes with a checkpoint, and the next session continues it.
"""

import glob
import os
import shutil
import subprocess
import sys

INPUT, WORK = "/kaggle/input", "/kaggle/working"
RUN_NAME = "ddp-smoke"
OVERRIDES = [
    f"train.run_name={RUN_NAME}",
    "train.out_dir=/kaggle/working/runs",
    "train.max_steps=250",
    "train.max_minutes=20",  # graceful stop with a checkpoint; push again to resume
    "train.eval_interval=250",
    "train.ckpt_interval=125",
    "train.log_interval=10",
    "train.compile=true",
    "optim.decay_frac=0.0",  # keep lr at its plateau so step 250 compares with the first real run
]


def find_one(pattern: str) -> str:
    hits = sorted(glob.glob(f"{INPUT}/**/{pattern}", recursive=True))
    if not hits:
        raise SystemExit(f"{pattern} not found under {INPUT}; attach the datasets.")
    return hits[0]


code_root = os.path.dirname(find_one("pyproject.toml"))
input_data_dir = os.path.dirname(find_one("meta.json"))
# Memory-mapped shards read cold from the input mount are slow (4k -> 29k tok/s in the first smoke
# run): copy them to local disk once, before any training process starts.
data_dir = "/tmp/tinystories"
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
config = os.path.join(code_root, "configs", "base.yaml")
args = [train_py, config, *OVERRIDES, "data.data_dir=/tmp", "data.dataset=tinystories"]
if n_gpu > 1:
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone"]
    cmd += [f"--nproc_per_node={n_gpu}", *args]
else:
    cmd = [sys.executable, *args]
env = {
    **os.environ,
    "PYTHONPATH": os.path.join(code_root, "src"),
    "PYTHONDONTWRITEBYTECODE": "1",
}
print("running:", " ".join(cmd), flush=True)
sys.exit(subprocess.run(cmd, env=env).returncode)
