"""Kaggle launcher for the Phase 6 checks: Muon GPU tests, proxy-model throughput, Muon's step cost.

Needs only the code dataset (synthetic tokens, no training data). About 15 minutes in total and a
hard 22-minute budget: this is a benchmark, not a training run. Each stage is a subprocess with a
timeout, so a hang cannot eat the session. Everything printed ends up in the kernel log.

What it answers (docs/EXPERIMENTS.md, Phase 6):
  1. Does fp16 Newton-Schulz / the Muon fast path / Muon + torch.compile behave on a real T4?
  2. How fast is the 3.7M-parameter proxy, and which micro-batch is best? (sets the sweep budget)
  3. What does Muon cost per step next to AdamW, and does the fast path pay off?
  4. Do two single-GPU processes (the sweep plan: one run per GPU) slow each other down?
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


def run_parallel(title: str, cmds: list[tuple[str, list[str]]], timeout: int) -> None:
    """One process per GPU, at the same time (what a two-worker sweep does)."""
    if over_budget(title):
        return
    print(f"\n===== {title} =====", flush=True)
    procs = []
    for gpu, cmd in cmds:
        e = {**env, "CUDA_VISIBLE_DEVICES": gpu}
        procs.append((gpu, subprocess.Popen(
            cmd, cwd=code_root, env=e, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )))  # fmt: skip
    for gpu, p in procs:
        try:
            out, _ = p.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            p.kill()
            out = "TIMEOUT"
        print(f"--- process on GPU {gpu} (exit {p.returncode}) ---\n{out}", flush=True)
    print(f"----- done ({(time.time() - T0) / 60:.1f} min in)", flush=True)


def variant(name: str, *overrides: str) -> list[str]:
    return ["--variant", f"{name}:" + ",".join(overrides)]


PROXY = "configs/proxy.yaml"  # width 128, 8 layers, micro-batch 32 x 1 = 32,768 tokens per step
D384 = ["model.d_model=384", "model.n_head=6", "model.n_kv_head=2"]


def bench(overrides: list[str], *variants: list[str]) -> list[str]:
    """scripts/bench.py: positional overrides must come BEFORE the --steps/--variant options."""
    cmd = [py, "scripts/bench.py", PROXY, "train.compile=true", *overrides]
    cmd += ["--steps", "20", "--warmup", "5"]
    return [*cmd, *[a for v in variants for a in v]]


run(
    "GPU tests: fp16 Newton-Schulz, Muon fast path, Muon + compile + fp16 training",
    [py, "-m", "pytest", "tests/test_gpu.py", "-q", "-s", "-p", "no:cacheprovider"],
    600,
)

run(
    "1 GPU, compiled: proxy throughput (baseline = width 128, micro-batch 32)",
    bench(
        [],
        variant("mb16x2", "train.micro_batch_size=16", "train.grad_accum_steps=2"),
        variant("eager", "train.compile=false"),
        variant("d256", "model.d_model=256", "model.n_head=4", "model.n_kv_head=2"),
        variant("d384", *D384),
    ),
    900,
)

for width, extra in (("128", []), ("384", D384)):
    run(
        f"1 GPU, compiled: what Muon costs per step (width {width}; baseline = AdamW)",
        bench(
            extra,
            variant("muon_loop", "optim.name=muon"),
            variant("muon_fast", "optim.name=muon", "optim.foreach=true"),
            variant("muon_fast_fp16", "optim.name=muon", "optim.foreach=true",
                    "optim.muon_ns_dtype=fp16"),
        ),
        600,
    )  # fmt: skip

run_parallel(
    "two processes at once, one per GPU (compare tok/s with the solo baseline above)",
    [("0", bench([])), ("1", bench([]))],
    400,
)
