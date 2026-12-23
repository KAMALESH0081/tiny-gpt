# CLAUDE.md: working agreement for this repo

## Project
**tiny-gpt**: Kamal's from-scratch GPT-style LLM in plain PyTorch, covering tokenizer → pretraining → SFT →
DPO/GRPO → inference → tool-using agent. Learning project first, with a high bar:
**fully optimized and measured** (tokens/s, MFU, bits-per-byte, ablation tables).
Plan and progress: `docs/ROADMAP.md` (source of truth). Design rationale: `docs/DECISIONS.md`.

## From-scratch rules
- **Allowed:** torch tensors/autograd, `nn.Module`/`nn.Parameter`, basic ops (matmul, softmax, ...),
  `torch.compile`, `torch.autocast`/AMP, CUDA via PyTorch, NumPy, PyYAML, datasets *as raw data*.
  `F.scaled_dot_product_attention` only as an optional fast path, checked against our own attention in tests.
  Approved in DECISIONS.md D-005: `torch.distributed`, `GradScaler`, HF libraries to download raw files only, `torch.profiler`/TensorBoard.
- **Not allowed:** `nn.Transformer`, `nn.MultiheadAttention`, HuggingFace transformers/tokenizers/trl/peft,
  sentencepiece/tiktoken, `torch.optim` optimizers, flash-attn packages, any pretrained weights.
- **Write ourselves:** BPE, layers, training loop, AdamW/Muon, LR schedules, init, losses, sampling, KV cache,
  SFT masking, DPO/GRPO, agent loop, eval, int8 quantization.
- Ask Kamal before changing these rules, spending money, or deleting things.

## Hardware
- Laptop: no GPU. CPU tests with `configs/debug_cpu.yaml` only.
- Home PC: GTX 1060 6GB (sm_61). fp16 + loss scaling, **no torch.compile**, no bf16. Needs a cu126-or-older torch wheel.
- Training: Kaggle 2×T4 (fp16, compile OK, DDP), ~30 GPU-h/week; sessions are short, so everything must resume from checkpoints.

## How to work
- **Phase by phase**, following ROADMAP.md. Never jump ahead. Each feature goes: reference implementation → tests → optimized path → measurement.
- At the end of each phase: tick ROADMAP, log numbers in EXPERIMENTS.md, write `docs/learning/NN-<phase>.md`,
  and tell Kamal what was built, how to run it, and what to learn from it.
- Record every non-trivial design choice in DECISIONS.md (context, decision, why).
- Comments explain *why* and cite the paper (RoPE, GQA, MLA, DeepSeekMoE, Muon, WSD, ...). Keep code readable over clever.
- Every behaviour is a config flag (`src/tinygpt/config.py`). Add fields only when the code using them lands.
- Tests: CPU, tiny configs, seconds each. Mark GPU tests `@pytest.mark.gpu`, slow ones `@pytest.mark.slow`.

## Layout
`src/tinygpt/` library · `configs/` YAML · `scripts/` thin CLIs · `tests/` pytest · `notebooks/` Kaggle launchers only · `frontend/` Next.js chat UI (own package.json; `npm run dev`) · `docs/` notes.
Generated data/checkpoints go in git-ignored `data/ runs/ checkpoints/ artifacts/`.

## Commands
```
pip install -e ".[dev]"      # after installing the right torch wheel
pytest                        # CPU test suite
ruff check . && ruff format . # lint + format
python scripts/show_config.py configs/base.yaml [key.sub=value ...]
```
