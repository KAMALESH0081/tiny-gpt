"""Kaggle launcher for supervised fine-tuning (Phase 9): the learning-rate check IS the SFT run.

Runs as a Kaggle *script kernel* with internet OFF. Inputs (private, this account):
  kamal2026/tinygpt-code          source code + configs
  kamal2026/tinygpt-sft16k        the packed SFT data and the frozen evaluation dialogues
  kernel kamal2026/tinygpt-train  (kernel_sources) its output holds the Phase 8 base model,
                                  runs/main/last.pt, that every run starts from

Steps
  1. copy the data to local disk (memory-mapped files read cold from the input mount are slow);
  2. run the one GPU test of the packed-row path (tests/test_gpu.py). If it fails, the runs go on
     without torch.compile: slower, but they do not die at the first step;
  3. sweep p9b-sft-lr: two complete SFT runs of 2 epochs, one per T4 (the second sweep; the first,
     p9-sft-lr, was four runs of 3 epochs. Each run is the same 16-row global batch a 2-GPU run
     would use);
  4. evaluate every finished run on its GPU (scripts/eval_sft.py): loss per source, tool accuracy.

Edit MAX_MINUTES before a push. Results (result.json, metrics.csv, last.pt and eval.json per run)
end up in /kaggle/working/sweeps/p9b-sft-lr; download with ``kaggle kernels output``.
"""

import glob
import os
import shutil
import subprocess
import sys
import time

# The environment variables only exist so the launcher can be rehearsed on a laptop
# (SWEEP_DRY_RUN=1 prints the plan and needs no GPU); on Kaggle none of them is set.
INPUT = os.environ.get("KAGGLE_INPUT_DIR", "/kaggle/input")
WORK = os.environ.get("KAGGLE_WORKING_DIR", "/kaggle/working")
DATA_ROOT = os.environ.get("SWEEP_DATA_ROOT", "/tmp/data")
DRY_RUN = os.environ.get("SWEEP_DRY_RUN") == "1"
SPEC = "configs/sweeps/p9b-sft-lr.yaml"
SWEEP = "p9b-sft-lr"
# The budget of the session. Two runs of about 6 minutes, one per GPU, take about 7 minutes, so the
# whole kernel should take about 15. Both runs start at once; a run is killed after
# RUN_TIMEOUT_MINUTES and an evaluation after EVAL_TIMEOUT_S, so the worst case is about
# 4 + 20 + 10 = 34 minutes.
MAX_MINUTES = 10
RUN_TIMEOUT_MINUTES = 20
EVAL_TIMEOUT_S = 600
T0 = time.time()


def find_one(pattern: str) -> str:
    hits = sorted(glob.glob(f"{INPUT}/**/{pattern}", recursive=True))
    if not hits:
        raise SystemExit(f"{pattern} not found under {INPUT}; attach the datasets and the kernel.")
    return hits[0]


code_root = os.path.dirname(find_one("pyproject.toml"))
base_ckpt = find_one("runs/main/last.pt")
src_data = os.path.dirname(find_one("tinygpt-sft16k/meta.json"))
data_dir = f"{DATA_ROOT}/sft16k"
if not os.path.exists(data_dir):
    os.makedirs(DATA_ROOT, exist_ok=True)
    shutil.copytree(src_data, data_dir)
print(f"code: {code_root}\nbase model: {base_ckpt}\ndata: {src_data} -> {data_dir}", flush=True)

import torch  # noqa: E402  (only to count GPUs; training happens in the child processes)

n_gpu = torch.cuda.device_count()
if n_gpu == 0 and not DRY_RUN:
    raise SystemExit("No GPU in this session: enable a GPU accelerator for the kernel.")
gpus = ",".join(str(i) for i in range(n_gpu))
print(f"gpus: {n_gpu}", flush=True)

env = {
    **os.environ,
    "PYTHONPATH": os.path.join(code_root, "src"),
    "PYTHONDONTWRITEBYTECODE": "1",  # the input mount is read-only
    "PYTHONUNBUFFERED": "1",
}
py = sys.executable

# ---- 2. the GPU test of the packed path ---------------------------------------------------
compile_ok = True
if not DRY_RUN:
    test = [
        py,
        "-m",
        "pytest",
        "tests/test_gpu.py",
        "-k",
        "packed_sft",
        "-x",
        "-q",
        "-p",
        "no:cacheprovider",
    ]
    compile_ok = subprocess.run(test, cwd=code_root, env=env).returncode == 0
    if not compile_ok:
        print(
            "!!! the packed-row GPU test FAILED: the runs go on WITHOUT torch.compile", flush=True
        )
print(f"torch.compile: {compile_ok}", flush=True)

# ---- 3. the sweep -------------------------------------------------------------------------
sweeps_dir = f"{WORK}/sweeps"
cmd = [
    py, "scripts/sweep.py", SPEC, "--out", sweeps_dir, "--gpus", gpus,
    "--max-minutes", str(MAX_MINUTES), "--run-timeout", str(RUN_TIMEOUT_MINUTES),
    "--set", f"data.data_dir={DATA_ROOT}",
    "--set", f"train.init_from={base_ckpt}",
    "--set", f"train.compile={str(compile_ok).lower()}",
    *(["--dry-run"] if DRY_RUN else []),
]  # fmt: skip
failed = subprocess.run(cmd, cwd=code_root, env=env).returncode != 0
if DRY_RUN:
    sys.exit(0)
subprocess.run(
    [py, "scripts/sweep_report.py", f"{sweeps_dir}/{SWEEP}", "--sort"], cwd=code_root, env=env
)

# ---- 4. evaluate every finished run, two at a time (one per GPU) ---------------------------
runs = sorted(glob.glob(f"{sweeps_dir}/{SWEEP}/*/last.pt"))
for i in range(0, len(runs), max(n_gpu, 1)):
    procs = []
    for gpu, ckpt in enumerate(runs[i : i + max(n_gpu, 1)]):
        run = os.path.dirname(ckpt)
        eval_cmd = [
            py, "scripts/eval_sft.py", ckpt, "--data", data_dir, "--device", "cuda",
            "--tokenizer", f"{data_dir}/tokenizer.json", "--out", f"{run}/eval.json",
        ]  # fmt: skip
        print(f"\n===== evaluating {os.path.basename(run)} on GPU {gpu} =====", flush=True)
        procs.append(
            subprocess.Popen(eval_cmd, cwd=code_root, env={**env, "CUDA_VISIBLE_DEVICES": str(gpu)})
        )
    for p in procs:
        try:
            failed = (p.wait(timeout=EVAL_TIMEOUT_S) != 0) or failed
        except subprocess.TimeoutExpired:
            p.kill()
            failed = True

print(f"\ndone in {(time.time() - T0) / 60:.1f} min", flush=True)
sys.exit(1 if failed else 0)
