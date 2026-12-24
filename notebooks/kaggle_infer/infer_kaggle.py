"""Kaggle launcher for the Phase 11 measurements: decoding speed, int8 quality, whole conversations.

Runs as a Kaggle *script kernel* with internet OFF. Inputs (private, this account):
  kamal2026/tinygpt-code        source code
  kamal2026/tinygpt-sft16k      the frozen evaluation sets and the tokenizer
  kamal2026/tinygpt-grpo        grpo.pt, the Phase 10 model (weights only)
  kernel kamal2026/tinygpt-sft  its output holds the SFT model (the "before" of whole conversations)

Two paths run at the same time, one per GPU, each step with its own time cap:
  GPU 0  scripts/bench_infer.py (speed and memory in every precision; first, so that the timing
         has the most quiet machine) -> scripts/eval_sft.py --int8 (tool accuracy and bits per byte
         with int8 weights) -> scripts/eval_agent.py --int8 (whole conversations)
  GPU 1  scripts/eval_agent.py on the GRPO model (fp32) -> on the SFT model (fp32)
Results end up in /kaggle/working/infer/*.json. Edit the caps below before a push.
"""

import glob
import os
import shutil
import subprocess
import sys
import threading
import time

INPUT = os.environ.get("KAGGLE_INPUT_DIR", "/kaggle/input")
WORK = os.environ.get("KAGGLE_WORKING_DIR", "/kaggle/working")
DATA_ROOT = os.environ.get("SWEEP_DATA_ROOT", "/tmp/data")
DRY_RUN = os.environ.get("SWEEP_DRY_RUN") == "1"
# Worst case of a path = the sum of its caps (GPU 0: 15 + 25 + 25 = 65 min, GPU 1: 25 + 25 = 50),
# plus about 3 minutes of setup; the expected time is about 35 minutes.
BENCH_TIMEOUT_S = 15 * 60
EVAL_TIMEOUT_S = 25 * 60
AGENT_LIMIT = "150"  # dialogues per set for the whole-conversation evaluation
BENCH_ONLY = True  # v2: only the benchmark (v1 ran the evaluations; its numbers are in EXPERIMENTS)
T0 = time.time()


def find_one(pattern: str) -> str:
    hits = sorted(glob.glob(f"{INPUT}/**/{pattern}", recursive=True))
    if not hits:
        raise SystemExit(f"{pattern} not found under {INPUT}; attach the datasets and the kernel.")
    return hits[0]


code_root = os.path.dirname(find_one("pyproject.toml"))
grpo = find_one("grpo.pt")
sft = find_one("sweeps/p9b-sft-lr/muon0.0015/last.pt")
src_data = os.path.dirname(find_one("tinygpt-sft16k/meta.json"))
data_dir = f"{DATA_ROOT}/sft16k"
if not os.path.exists(data_dir):
    os.makedirs(DATA_ROOT, exist_ok=True)
    shutil.copytree(src_data, data_dir)
print(f"code: {code_root}\nGRPO: {grpo}\nSFT: {sft}\ndata: {data_dir}", flush=True)

import torch  # noqa: E402  (only to count GPUs; the work happens in the child processes)

n_gpu = torch.cuda.device_count()
if n_gpu < 2 and not DRY_RUN:
    raise SystemExit(f"Two GPUs are needed, this session has {n_gpu}.")

env = {**os.environ, "PYTHONPATH": os.path.join(code_root, "src"),
       "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUNBUFFERED": "1"}  # fmt: skip
py = sys.executable
out = f"{WORK}/infer"
os.makedirs(out, exist_ok=True)
tok = f"{data_dir}/tokenizer.json"
common = ["--data", data_dir, "--tokenizer", tok, "--device", "cuda"]

if not DRY_RUN:
    r = subprocess.run(
        [py, "-m", "pytest", "tests/test_quant.py", "tests/test_agent_eval.py",
         "tests/test_agent_loop.py", "-x", "-q", "-p", "no:cacheprovider", "-m", "not gpu"],
        cwd=code_root, env=env,
    )  # fmt: skip
    if r.returncode != 0:
        raise SystemExit("the Phase 11 tests failed on this machine: nothing was run.")
    # the CUDA-graph test: its result is printed, but a failure does not stop the measurements
    subprocess.run(
        [py, "-m", "pytest", "tests/test_graph_decode.py", "-q", "-p", "no:cacheprovider"],
        cwd=code_root, env=env,
    )  # fmt: skip

gpu0 = [
    ("benchmark: speed and memory",
     [py, "scripts/bench_infer.py", grpo, "--device", "cuda", "--out", f"{out}/bench.json"],
     BENCH_TIMEOUT_S),
    ("GRPO model, int8 weights: tool accuracy and bits per byte",
     [py, "scripts/eval_sft.py", grpo, *common, "--int8", "--out", f"{out}/int8_eval.json"],
     EVAL_TIMEOUT_S),
    ("GRPO model, int8: whole conversations",
     [py, "scripts/eval_agent.py", grpo, *common, "--int8", "--limit", AGENT_LIMIT,
      "--out", f"{out}/agent_grpo_int8.json"],
     EVAL_TIMEOUT_S),
]  # fmt: skip
gpu1 = [
    ("GRPO model, fp32: whole conversations",
     [py, "scripts/eval_agent.py", grpo, *common, "--limit", AGENT_LIMIT,
      "--out", f"{out}/agent_grpo.json"],
     EVAL_TIMEOUT_S),
    ("SFT model, fp32: whole conversations",
     [py, "scripts/eval_agent.py", sft, *common, "--limit", AGENT_LIMIT,
      "--out", f"{out}/agent_sft.json"],
     EVAL_TIMEOUT_S),
]  # fmt: skip

if BENCH_ONLY:
    gpu0, gpu1 = gpu0[:1], []

failed = {"gpu0": False, "gpu1": False}


def run_path(name: str, gpu: int, steps: list) -> None:
    for label, cmd, timeout in steps:
        print(f"\n===== [{name}] {label} =====\n{' '.join(cmd)}", flush=True)
        if DRY_RUN:
            continue
        try:
            rc = subprocess.run(
                cmd, cwd=code_root, env={**env, "CUDA_VISIBLE_DEVICES": str(gpu)}, timeout=timeout
            ).returncode
        except subprocess.TimeoutExpired:
            rc = -1
            print(f"!!! [{name}] '{label}' hit its {timeout / 60:.0f}-minute cap", flush=True)
        if rc != 0:
            failed[name] = True
            print(f"!!! [{name}] '{label}' failed ({rc}); the rest of this path is skipped",
                  flush=True)  # fmt: skip
            return


threads = [
    threading.Thread(target=run_path, args=a) for a in (("gpu0", 0, gpu0), ("gpu1", 1, gpu1))
]
for t in threads:
    t.start()
for t in threads:
    t.join()
bad = [k for k, v in failed.items() if v]
print(f"\ndone in {(time.time() - T0) / 60:.1f} min; failed paths: {bad}")
sys.exit(1 if bad else 0)
