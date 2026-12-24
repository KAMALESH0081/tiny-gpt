# Setup

## 1. Local environment (laptop, CPU)

Python 3.12 is recommended so the laptop matches Kaggle/Colab. 3.10–3.14 also work if
PyTorch publishes wheels for your version.

```powershell
# from the repo root
py -3.12 -m venv .venv            # or: python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU-only, small
pip install -e ".[dev]"
pytest                            # all tests should pass
ruff check .                      # lint
python scripts/show_config.py configs/base.yaml
```

## 2. Home PC (GTX 1060 6GB, Pascal sm_61)

- Newer PyTorch CUDA 12.8+ wheels **dropped Pascal kernels**. Install a wheel built for an
  older CUDA (e.g. `cu126`) and verify:
  ```powershell
  pip install torch --index-url https://download.pytorch.org/whl/cu126
  python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_arch_list())"
  ```
  The arch list must contain `sm_61`.
- Use `precision: auto` (resolves to fp16) and `compile: false` (Triton needs sm ≥ 7.0).

## 3. Kaggle (2× T4)

We use **script kernels with the internet off** and **private datasets** (the Kaggle CLI is in the venv; the API token lives
only in `~/.kaggle/access_token`, never in the repo). Everything a kernel needs is a dataset:

| Dataset (private) | Holds | Updated with |
|---|---|---|
| `kamal2026/tinygpt-code` | `src/ configs/ scripts/ tests/ pyproject.toml` + the 16k tokenizer | `kaggle datasets version -p <staging folder> -m "<message>" -r tar` after every code change |
| `kamal2026/tinygpt-tinystories` | 16k-vocab uint16 shards + `meta.json` (380M training tokens) | rarely |
| `kamal2026/tinygpt-tinystories-8k`, `-32k` | the same corpus tokenized with 8k / 32k vocabularies (Phase 6 tokenizer ablation) | rarely |
| `kamal2026/tinygpt-sft16k` | the Phase 9 SFT data: 8,717 packed rows (37,112 conversations), the validation sets, the two frozen tool-evaluation sets and `tokenizer.json` (37 MB; built by `scripts/prepare_sft.py`); since Phase 10 also `raw_sft/` (story text), `eval_mixed*.jsonl` (`scripts/make_mixed_eval.py`) and `prefs/prefs_sft.jsonl` (60 MB in all) | once |
| `kamal2026/tinygpt-grpo` | `grpo.pt`: the Phase 10 GRPO model, weights only (72 MB; made from `runs/grpo/last.pt`), for the Phase 11 kernel | once |
| `kamal2026/tinygpt-mix16k` | the Phase 8 data: TinyStories + FineWeb-Edu shards (1.18B training tokens, 24 files, a validation set per source), `meta.json` and the `tokenizer.json` that made them (2.3 GB) | once |

Kernels (one folder each under `notebooks/`, with a `kernel-metadata.json`; GPU on, internet off):

| Folder | Kernel | What it does |
|---|---|---|
| `notebooks/kaggle/` | `tinygpt-train` | the Phase 8 main run (`configs/main.yaml`), 1 or 2 GPUs (`torch.distributed.run`); edit `MAX_MINUTES` per session, and it resumes from the previous session's output |
| `notebooks/kaggle_sft/` | `tinygpt-sft` | Phase 9: one packed-row GPU test, a sweep of SFT runs (`SPEC` in the launcher; one run per GPU), then `scripts/eval_sft.py` on each; starts from the Phase 8 base model, read from `tinygpt-train`'s output |
| `notebooks/kaggle_rl/` | `tinygpt-rl` | Phase 10: DPO (two learning rates) on one GPU and GRPO on the other, from the SFT model (`kernel_sources`), then `scripts/eval_sft.py` on each; about 0.4 h |
| `notebooks/kaggle_infer/` | `tinygpt-infer` | Phase 11: decoding speed in every precision (fp32, fp16, int8; eager and CUDA graph), int8 quality, whole-conversation evaluation; about 0.8 h in all |
| `notebooks/kaggle_bench/` | `tinygpt-bench` | short benchmarks and the GPU tests (`tests/test_gpu.py`) with synthetic tokens |
| `notebooks/kaggle_sweep/` | `tinygpt-sweep` | a list of sweep specs (`configs/sweeps/*.yaml`), one training run per GPU, two at a time |

```powershell
.venv\Scripts\kaggle.exe kernels push -p notebooks/kaggle_sweep          # queue it (waits for a free GPU)
.venv\Scripts\kaggle.exe kernels status kamal2026/tinygpt-sweep           # QUEUED -> RUNNING -> COMPLETE
.venv\Scripts\kaggle.exe kernels output kamal2026/tinygpt-sweep -p D:/tinygpt_data/kaggle_out/<name>
python scripts/sweep_report.py D:/tinygpt_data/kaggle_out/<name>/sweeps/<sweep name> --sort
```

Practical notes: a kernel session is at most 12 h and the weekly GPU quota is about 30 h; the queue wait varies from
minutes to an hour or more; shards are copied to the local disk first (reading the input mount cold was several times slower); a run that must
survive a session end resumes from `last.pt` (attach the previous output as a kernel source).

For sweeps, `MAX_MINUTES` in `notebooks/kaggle_sweep/sweep_kaggle.py` is the budget of the *whole session* (all listed specs
share it; no new run starts after it, runs already going finish), so the GPU hours are bounded before you push; a session
that overruns the plan skips the last runs and says so in the log instead of running on. `kernels output` of a sweep that
keeps WSD snapshots is large (184 MB for stage C, about 4 minutes), run it in the background; `scripts/sweep_report.py`
takes several sweep folders at once and pools their runs (run names must differ). When timing two variants against each
other, compare only runs of one kernel on one GPU: the two Kaggle GPUs differed by 10%, and one kernel against another by
up to 10% more (D-016).

## 4. Create the GitHub repository

### Option A: GitHub website (simplest)
1. Go to <https://github.com/new>.
2. Repository name: `tiny-gpt` (or any name you like), Description: *A small GPT built from scratch in PyTorch*.
3. **Public**, and **do NOT** tick "Add README / .gitignore / license", because this repo already has them.
4. Click **Create repository**, then in this folder:
   ```powershell
   git init -b main
   git add .
   git commit -m "Phase 0: project scaffold, config system, docs"
   git remote add origin https://github.com/<your-username>/tiny-gpt.git
   git push -u origin main
   ```
   The first push opens a browser window to sign in (Git Credential Manager ships with Git for Windows).

### Option B: GitHub CLI
```powershell
winget install --id GitHub.cli
gh auth login                         # choose GitHub.com → HTTPS → browser
git init -b main
git add .
git commit -m "Phase 0: project scaffold, config system, docs"
gh repo create tiny-gpt --public --source . --remote origin --push
```

### After the first push
- Check the **Actions** tab: CI should go green.
- Repo **About** (gear icon): add topics `llm transformer pytorch from-scratch gpt moe`.
- Tag each finished phase: `git tag phase-0 && git push --tags`.

## Measuring on the GTX 1060 (home PC)
Phase 5 measured everything on Kaggle T4s; the 1060 (Pascal, sm_61, 6 GB) is still to do. It has no tensor cores, no
bf16, no `torch.compile` (Triton needs sm_70+), and its fp16 rate is only 1/64 of fp32, so fp16 may even be slower
than fp32 there. A micro-batch of 16 needs 7 GB eagerly, so use 8 (3.7 GB) or the chunked loss. After installing a
cu126-or-older torch wheel:
```powershell
python scripts/bench.py configs/base.yaml train.micro_batch_size=8 train.grad_accum_steps=8 --steps 10 --warmup 3 `
  --variant fp32:train.precision=fp32 `
  --variant mb16_chunked:train.micro_batch_size=16,train.grad_accum_steps=4,model.ce_chunk_tokens=4096
```
Paste the printed rows into the Benchmarks table in [EXPERIMENTS.md](EXPERIMENTS.md), and note in the same place which
precision (fp16 or fp32) is faster on this card.
