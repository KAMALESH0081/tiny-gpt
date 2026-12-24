"""Kaggle launcher for DPO and GRPO on the SFT model (Phase 10), one method per T4.

Runs as a Kaggle *script kernel* with internet OFF. Inputs (private, this account):
  kamal2026/tinygpt-code          source code + configs
  kamal2026/tinygpt-sft16k        the SFT data, the frozen evaluation sets (the mixed ones too) and
                                  raw_sft/, the story files the RL prompts are built from
  kernel kamal2026/tinygpt-sft    (kernel_sources) its output holds the SFT model that both start
                                  from: sweeps/p9b-sft-lr/muon0.0015/last.pt

Second run (the first: its GRPO crashed on a device bug, and its DPO, at lr 1e-5 with beta 0.1 and
no anchor, ruined the model; see docs/DECISIONS.md). Changes: the 2,321 preference pairs of the
first run are reused (they came from the same SFT model; prefs/prefs_sft.jsonl in the sft16k
dataset), DPO runs twice (lr 3e-6 and 1e-6) with beta 0.3 and a likelihood anchor on the chosen
answer, GRPO uses lr 5e-6.

Two paths run at the same time, each on its own GPU, each step with its own time cap:
  GPU 0 (DPO)   scripts/train_dpo.py twice -> scripts/eval_sft.py on each result
  GPU 1 (GRPO)  scripts/train_grpo.py -> scripts/eval_sft.py on the result
Results (metrics.csv, eval.json, last.pt) end up in /kaggle/working/rl/{dpo_a,dpo_b,grpo}; download
with ``kaggle kernels output``. Edit the caps below before a push.
"""

import glob
import os
import shutil
import subprocess
import sys
import threading
import time

# The environment variables only exist so the launcher can be rehearsed on a laptop
# (SWEEP_DRY_RUN=1 prints the plan and needs no GPU); on Kaggle none of them is set.
INPUT = os.environ.get("KAGGLE_INPUT_DIR", "/kaggle/input")
WORK = os.environ.get("KAGGLE_WORKING_DIR", "/kaggle/working")
DATA_ROOT = os.environ.get("SWEEP_DATA_ROOT", "/tmp/data")
DRY_RUN = os.environ.get("SWEEP_DRY_RUN") == "1"
# The caps. Each path is a chain of steps; a step is killed at its cap, and GRPO stops *gracefully*
# after its --max-minutes (and saves). Worst case: DPO 2 x (8 + 25) = 66 minutes, GRPO 55 + 25 = 80,
# plus about 5 for setup (about 1.5 hours at the very most; the expected time is about 1 hour).
DPO_MINUTES = 8  # one DPO training (1 epoch of the pairs is about 4 minutes)
GRPO_MINUTES = 45  # GRPO training
EVAL_TIMEOUT_S = 25 * 60
GRPO_STEPS = 200
GRPO_LR = "5e-6"
DPO_LRS = (("dpo_a", "3e-6"), ("dpo_b", "1e-6"))
T0 = time.time()


def find_one(pattern: str) -> str:
    hits = sorted(glob.glob(f"{INPUT}/**/{pattern}", recursive=True))
    if not hits:
        raise SystemExit(f"{pattern} not found under {INPUT}; attach the datasets and the kernel.")
    return hits[0]


code_root = os.path.dirname(find_one("pyproject.toml"))
sft_ckpt = find_one("sweeps/p9b-sft-lr/muon0.0015/last.pt")
prefs = find_one("tinygpt-sft16k/prefs/prefs_sft.jsonl")
src_data = os.path.dirname(find_one("tinygpt-sft16k/meta.json"))
data_dir = f"{DATA_ROOT}/sft16k"
if not os.path.exists(data_dir):
    os.makedirs(DATA_ROOT, exist_ok=True)
    shutil.copytree(src_data, data_dir)
print(f"code: {code_root}\nSFT model: {sft_ckpt}\ndata: {src_data} -> {data_dir}", flush=True)

import torch  # noqa: E402  (only to count GPUs; the work happens in the child processes)

n_gpu = torch.cuda.device_count()
if n_gpu < 2 and not DRY_RUN:
    raise SystemExit(f"Two GPUs are needed (one per method), this session has {n_gpu}.")

env = {
    **os.environ,
    "PYTHONPATH": os.path.join(code_root, "src"),
    "PYTHONDONTWRITEBYTECODE": "1",  # the input mount is read-only
    "PYTHONUNBUFFERED": "1",
}
py = sys.executable
out = f"{WORK}/rl"
os.makedirs(out, exist_ok=True)
tok = f"{data_dir}/tokenizer.json"
stories = f"{data_dir}/raw_sft/tsi_train_head.txt"
EVAL = [py, "scripts/eval_sft.py", "{ckpt}", "--data", data_dir, "--tokenizer", tok,
        "--device", "cuda", "--out", "{out}"]  # fmt: skip

# ---- the tests of the RL code, on this machine's torch (a few seconds) -------------------
if not DRY_RUN:
    r = subprocess.run(
        [py, "-m", "pytest", "tests/test_rl.py", "-x", "-q", "-p", "no:cacheprovider"],
        cwd=code_root,
        env=env,
    )
    if r.returncode != 0:
        raise SystemExit("tests/test_rl.py failed on this machine: nothing was run.")


def evaluation(ckpt: str, dest: str, extra: tuple = ()) -> list[str]:
    return [a.format(ckpt=ckpt, out=dest) for a in EVAL] + list(extra)


# (label, command, timeout in seconds)
dpo_steps = [
    (
        f"DPO training {name} (lr {lr})",
        [
            py,
            "scripts/train_dpo.py",
            "--init",
            sft_ckpt,
            "--prefs",
            prefs,
            "--out",
            f"{out}/{name}",
            "--lr",
            lr,
            "--beta",
            "0.3",
            "--nll",
            "1.0",
            "--epochs",
            "1",
            "--device",
            "cuda",
            "--max-minutes",
            str(DPO_MINUTES),
        ],
        (DPO_MINUTES + 5) * 60,
    )
    for name, lr in DPO_LRS
] + [
    (
        f"{name}: all sets",
        evaluation(f"{out}/{name}/last.pt", f"{out}/{name}/eval.json"),
        EVAL_TIMEOUT_S,
    )
    for name, _ in DPO_LRS
]
grpo_steps = [
    ("GRPO training",
     [py, "scripts/train_grpo.py", "--init", sft_ckpt, "--tokenizer", tok, "--stories", stories,
      "--out", f"{out}/grpo", "--steps", str(GRPO_STEPS), "--lr", GRPO_LR, "--device", "cuda",
      "--max-minutes", str(GRPO_MINUTES)],
     (GRPO_MINUTES + 10) * 60),
    ("GRPO model: all sets", evaluation(f"{out}/grpo/last.pt", f"{out}/grpo/eval.json"),
     EVAL_TIMEOUT_S),
]  # fmt: skip

failed = {"dpo": False, "grpo": False}


def run_path(name: str, gpu: int, steps: list) -> None:
    for label, cmd, timeout in steps:
        print(f"\n===== [{name}, GPU {gpu}] {label} =====\n{' '.join(cmd)}", flush=True)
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
            print(
                f"!!! [{name}] '{label}' failed ({rc}); the rest of this path is skipped",
                flush=True,
            )
            return


paths = [("dpo", 0, dpo_steps), ("grpo", 1, grpo_steps)]
threads = [threading.Thread(target=run_path, args=p) for p in paths]
for t in threads:
    t.start()
for t in threads:
    t.join()
bad = [k for k, v in failed.items() if v]
print(f"\ndone in {(time.time() - T0) / 60:.1f} min; failed paths: {bad}")
sys.exit(1 if any(failed.values()) else 0)
