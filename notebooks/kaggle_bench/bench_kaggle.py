"""Kaggle launcher for the Phase 5 checks: GPU parity tests, then 1-GPU and 2-GPU benchmarks.

Needs only the code dataset (synthetic tokens, no training data). About 5-10 minutes in total,
not a training run. Each stage is a subprocess with a timeout, so a hang cannot eat the session.
Edit the stages below to measure other changes; everything printed ends up in the kernel log.
"""

import glob
import os
import subprocess
import sys

INPUT = "/kaggle/input"
code_root = os.path.dirname(sorted(glob.glob(f"{INPUT}/**/pyproject.toml", recursive=True))[0])
env = {
    **os.environ,
    "PYTHONPATH": os.path.join(code_root, "src"),
    "PYTHONDONTWRITEBYTECODE": "1",  # the input mount is read-only
    "NCCL_DEBUG": "WARN",
}
py = sys.executable
print("code:", code_root, flush=True)


def run(title: str, cmd: list[str], timeout: int) -> None:
    print(f"\n===== {title} =====", flush=True)
    try:
        r = subprocess.run(cmd, cwd=code_root, env=env, timeout=timeout)
        print(f"----- exit code {r.returncode}", flush=True)
    except subprocess.TimeoutExpired:
        print(f"----- TIMEOUT after {timeout}s", flush=True)


BASE = "configs/base.yaml"
BENCH = ["scripts/bench.py", BASE, "--steps", "20", "--warmup", "5"]


def variant(name: str, *overrides: str) -> list[str]:
    return ["--variant", f"{name}:" + ",".join(overrides)]


# Round 3 measured foreach, chunked loss, checkpointing and the compile modes (docs/EXPERIMENTS.md).
# This round: where does the *compiled* step spend its time, and is a smaller micro-batch better?
run(
    "1 GPU: profile of the compiled step",
    [py, *BENCH, *variant("compile", "train.compile=true"),
     *variant("compile_mb8", "train.compile=true", "train.micro_batch_size=8",
              "train.grad_accum_steps=8"),
     "--profile-only", "compile"],
    1500,
)  # fmt: skip
