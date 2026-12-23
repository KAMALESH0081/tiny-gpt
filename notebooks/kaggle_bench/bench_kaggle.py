"""Kaggle launcher for the Phase 7 check: does the mixture-of-experts model run well on a T4?

Needs only the code dataset (synthetic tokens, no training data). About 10 minutes in total and a
hard 22-minute budget: this is a benchmark, not a training run. Each stage is a subprocess with a
timeout, so a hang cannot eat the session. Everything printed ends up in the kernel log.

What it answers (docs/EXPERIMENTS.md, Phase 7):
  1. Is the MoE layer faithful under fp16 and torch.compile? (the two MoE tests in
     tests/test_gpu.py: compiled == eager, the in-place load counters work inside the compiled
     graph, and a Muon + fp16 + compile training loop learns)
  2. How fast is the 30.7M-parameter MoE next to the 18.9M dense model it is compared with, and how
     much memory does it need at micro-batch 16 and 32? (sets the pilot's micro-batch and time-out)
(The Phase 6 version of this launcher, with the Muon GPU tests and step costs, is in git history.)
"""

import glob
import os
import subprocess
import sys
import time

INPUT = "/kaggle/input"
code_root = os.path.dirname(sorted(glob.glob(f"{INPUT}/**/pyproject.toml", recursive=True))[0])
env = {
    **os.environ,
    "PYTHONPATH": os.path.join(code_root, "src"),
    "PYTHONDONTWRITEBYTECODE": "1",  # the input mount is read-only
    "NCCL_DEBUG": "WARN",
}
py = sys.executable
T0 = time.time()
BUDGET_S = 22 * 60
print("code:", code_root, flush=True)


def over_budget(title: str) -> bool:
    if time.time() - T0 > BUDGET_S:
        print(f"\n===== {title}: SKIPPED (22-minute budget used) =====", flush=True)
        return True
    return False


def run(title: str, cmd: list[str], timeout: int) -> None:
    if over_budget(title):
        return
    print(f"\n===== {title} =====", flush=True)
    try:
        r = subprocess.run(cmd, cwd=code_root, env=env, timeout=timeout)
        print(f"----- exit code {r.returncode}  ({(time.time() - T0) / 60:.1f} min in)", flush=True)
    except subprocess.TimeoutExpired:
        print(f"----- TIMEOUT after {timeout}s", flush=True)


def variant(name: str, *overrides: str) -> list[str]:
    return ["--variant", f"{name}:" + ",".join(overrides)]


# The 19M model of stage D2 (width 384), Muon with fp16 Newton-Schulz: exactly the pilot's step.
D384_MUON = [
    "model.d_model=384", "model.n_head=6", "model.n_kv_head=2",
    "optim.name=muon", "optim.foreach=true", "optim.muon_ns_dtype=fp16",
]  # fmt: skip
MB16 = ["train.micro_batch_size=16", "train.grad_accum_steps=2"]


def bench(*variants: list[str]) -> list[str]:
    """scripts/bench.py: positional overrides must come BEFORE the --steps/--variant options."""
    cmd = [py, "scripts/bench.py", "configs/proxy.yaml", "train.compile=true", *D384_MUON]
    cmd += ["--steps", "20", "--warmup", "5"]
    return [*cmd, *[a for v in variants for a in v]]


run(
    "GPU tests: MoE under fp16 + torch.compile (parity with eager, counters, Muon training loop)",
    [py, "-m", "pytest", "tests/test_gpu.py", "-k", "moe", "-q", "-s", "-p", "no:cacheprovider"],
    900,
)

run(
    "1 GPU, compiled: dense (baseline, micro-batch 32 = stage D2) vs MoE (30.7M, 18.9M active)",
    bench(
        variant("dense_mb16x2", *MB16),
        variant("moe_mb16x2", "model.mlp=moe", *MB16),
        variant("moe_mb32", "model.mlp=moe"),
    ),
    900,
)
