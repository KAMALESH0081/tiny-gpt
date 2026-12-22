"""Kaggle launcher for the Phase 5 checks: GPU parity tests, then 1-GPU and 2-GPU benchmarks.

Needs only the code dataset (synthetic tokens, no training data). About 10-15 minutes in total,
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
COMPILE = "compile:train.compile=true"
COMPILE_MB32 = "compile_mb32:train.compile=true,train.micro_batch_size=32,train.grad_accum_steps=2"

run(
    "GPU tests: fp16 and torch.compile match eager",
    [py, "-m", "pytest", "tests/test_gpu.py", "-q", "-s", "-p", "no:cacheprovider"],
    1200,
)
run("1 GPU", [py, *BENCH, "--variant", COMPILE, "--variant", COMPILE_MB32], 1200)
TORCHRUN = [py, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=2"]
run("2 GPUs, data parallel (own all-reduce)", [*TORCHRUN, *BENCH, "--variant", COMPILE], 1200)
