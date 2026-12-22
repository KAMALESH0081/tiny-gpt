# tiny-gpt

**A small GPT-style LLM built from scratch in plain PyTorch, covering every stage behind
ChatGPT-style models, optimized as far as free GPUs allow.**

> Tokenizer → pretraining → SFT → DPO / GRPO → KV-cache inference → tool-using agent.
> No `nn.Transformer`, no HuggingFace model code, no `torch.optim`, no pretrained weights.

[![CI](https://github.com/KAMALESH0081/tiny-gpt/actions/workflows/ci.yml/badge.svg)](https://github.com/KAMALESH0081/tiny-gpt/actions)

## Why
This is a learning project with a high bar. Every component is written by hand, tested on CPU,
then optimized and **measured**: throughput (tokens/s, MFU) and quality (bits-per-byte) in ablation tables.
At ~20M parameters, modern tricks like MoE, MLA and Muon may help a lot, a little, or not at all.
Finding out honestly is the point.

## Status

| Part | Phases | Status |
|---|---|---|
| A. Foundations | 0 Scaffold · 1 BPE tokenizer · 2 Data · 3 Baseline GPT · 4 Trainer | 🟨 Phases 0–3 ✅ |
| B. Fast | 5 Performance pass (compile, DDP, fused ops) | ⬜ |
| C. Clever | 6 Muon / WSD / recipe ablations · 7 MLA / MoE / MTP · 8 Main run | ⬜ |
| D. Post-training | 9 SFT + tool calls · 10 DPO + GRPO | ⬜ |
| E. Ship | 11 Inference + agent + demo · 12 Write-up | ⬜ |

Full plan with checklists: [docs/ROADMAP.md](docs/ROADMAP.md)

## Model (default config)

| | |
|---|---|
| Params | ~19M (16k vocab, 8 layers, d=384, 6 query heads / 2 KV heads) |
| Architecture | pre-RMSNorm, RoPE, SwiGLU, GQA, QK-Norm, tied embeddings, no biases |
| Planned variants | MLA, DeepSeekMoE (shared + fine-grained experts, aux-loss-free), MTP |
| Optimizers | own AdamW and Muon; warmup-cosine and WSD schedules |
| Hardware | laptop CPU (tests) · GTX 1060 (dev) · Kaggle 2×T4 (training) |

## Quickstart
```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu   # or a CUDA wheel, see docs/SETUP.md
pip install -e ".[dev]"
pytest
python scripts/show_config.py configs/base.yaml
```

## Repository layout
```
configs/        YAML run configs (composable with `extends:`)
src/tinygpt/    library: tokenizer, data, model, optim, training, posttrain, inference, agent, eval
scripts/        thin CLI entry points
tests/          CPU unit tests
notebooks/      Kaggle / Colab launchers
docs/           roadmap, architecture, decisions, experiments, setup, learning notes
```
Details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)

## Docs
- [ROADMAP](docs/ROADMAP.md): phases and progress
- [DECISIONS](docs/DECISIONS.md): why each design choice was made
- [EXPERIMENTS](docs/EXPERIMENTS.md): runs, benchmarks, ablation tables
- [SETUP](docs/SETUP.md): environment, GPUs, Kaggle, GitHub
- [learning/](docs/learning/): one study note per phase

## License
MIT
