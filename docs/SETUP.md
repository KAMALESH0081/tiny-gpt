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

- Notebook settings: Accelerator **GPU T4 ×2**, Internet **on**, Persistence **files**.
- PyTorch is preinstalled; just `pip install -e .` the cloned repo.
- Checkpoints go to `/kaggle/working/` and are saved as a Kaggle Dataset between sessions.
  A launcher notebook arrives in Phase 4.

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
