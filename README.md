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
| A. Foundations | 0 Scaffold · 1 BPE tokenizer · 2 Data · 3 Baseline GPT · 4 Trainer | ✅ Phases 0–4 |
| B. Fast | 5 Performance pass (compile, DDP, fused ops) | ✅ 47k → ~160k tokens/s (3.4×) on 2×T4 |
| C. Clever | 6 Muon / WSD / recipe ablations · 7 MLA / MoE / MTP · 8 Main run | 🟨 ✅ Phase 6: Muon beats AdamW by 0.016 bpb (−2.9%) on the 19M model, 3% slower per step · 7–8 ⬜ |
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

## Sample output
What the pretrained base model writes. Prompt `Once upon a time`; the 18.9M-parameter model after one epoch of
TinyStories (380M tokens, 2.3 hours on one Kaggle T4, validation **0.486 bits per byte**). Sampling: temperature 0.8,
top-p 0.95, seed 6. Nothing was edited.

> Once upon a time, there was a little girl named Lily. She loved playing with her toys and going on adventures. One day, she went to the park with her mommy. They saw a big slide and Lily wanted to go down it. She climbed up the ladder and sat on the slide. It was so much fun!
>
> Suddenly, a boy came up to Lily and said, "I want to slide too!" Lily was scared and said, "No, go away!" The boy didn't listen and he slid down the slide very fast. Lily got hurt and started crying.
>
> Her mommy came and asked what happened. Lily said, "The boy was mean to me. He didn't share his slide with me." Her mommy hugged her and said, "It's okay to have fun, but you should always be kind and share with others." Lily felt better and they all played together on the slide. They had a great time and Lily learned that it's always better to be kind and share with others.

Honest caveats: this is 1 of 8 samples (seeds 0 to 7), picked because it reads well. Most are fluent and finish with a
moral, but a model this small sometimes loses the thread (another sample has a boy who "never did get to play outside
again" after finding a note about a door that was never mentioned). It is a base model: it continues a story and does
not follow instructions (that comes with SFT in Phase 9).

Try it yourself (the checkpoint is not stored in git; it is the output of the `base-tinystories` run, see
[EXPERIMENTS](docs/EXPERIMENTS.md)):
```bash
python scripts/generate.py runs/base-tinystories/last.pt --tokenizer path/to/tok16k.json \
    --prompt "Once upon a time" --max-new-tokens 300 --seed 6
pip install -e ".[demo]" && python scripts/app.py runs/base-tinystories/last.pt   # Gradio page at 127.0.0.1:7860
```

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
