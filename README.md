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
| C. Clever | 6 Muon / WSD / recipe ablations · 7 MoE (MLA, MTP: study note only) · 8 Main run | ✅ 6: Muon beats AdamW by 0.016 bpb (−2.9%) on the 19M model · 7: MoE is 0.014 bpb better per token but 1.2–1.55× slower, not adopted · 8: 1.0B tokens, **0.533 bpb on stories, 1.162 on web text** |
| D. Post-training | 9 SFT + tool calls · 10 DPO + GRPO | 9 ✅: 0% → 100% valid tool calls on seen wordings, 75% on unseen · 10 ✅: tool calls after a story 87% → 95% right (GRPO), an untuned DPO first collapsed the model |
| E. Ship | 11 Inference + agent + demo · 12 Write-up | 11 ✅: int8 weights lose nothing (18 MB vs 72 MB), a CUDA graph decodes 3.7× faster at batch 1 · 12 ✅ [results](#results) and published weights |

Full plan with checklists: [docs/ROADMAP.md](docs/ROADMAP.md)

## Results
![A real chat with the final model, replayed as a terminal recording](docs/img/demo.gif)

**Get the model:** [Hugging Face](https://huggingface.co/Kamalesh0081/tiny-gpt) · [Kaggle](https://www.kaggle.com/models/kamal2026/tinygpt)
(weights, tokenizer and model card; MIT). **SFT data:** [conversations on Kaggle](https://www.kaggle.com/datasets/kamal2026/tinygpt-sft-conversations).

### The optimizer matters most
![Muon against AdamW at three model widths](docs/img/results-muon.png)

Phase 6 took 114 runs. At equal tokens and at 18.9M parameters (100M tokens, the confirmation run):

| Change | Val bits per byte | Verdict |
|---|---|---|
| AdamW, tuned | 0.5513 | |
| Muon (rate found on a 3.7M proxy, not re-tuned) | **0.5352** | adopted |
| Mixture of experts instead of the dense MLP (Muon) | 0.5211 | better per token, not at equal time: not adopted |
| z-loss, logit soft-cap, ReLU², untied head (3.7M proxy) | within noise | not adopted |

### Speed
| What | Before | After |
|---|---|---|
| Training, 2×T4 (`torch.compile` + own data parallel) | 47k tokens/s (1×T4) | 149k to 163k tokens/s |
| Decoding, batch 1, one T4 (CUDA graph, fp16) | 109 tokens/s | 407 tokens/s |
| Weights (int8, no measurable quality loss) | 72 MB | 18 MB |

### Tool calling
![Tool calls before and after GRPO](docs/img/results-tool-calls.png)

The base model made no valid tool call. SFT fixed that, and GRPO fixed most of the failures that appear after a story earlier in the
conversation. The price: on new wordings the model calls a tool more often when plain text was right. All numbers, seeds and caveats:
[EXPERIMENTS](docs/EXPERIMENTS.md).

## Model (default config)

| | |
|---|---|
| Params | ~19M (16k vocab, 8 layers, d=384, 6 query heads / 2 KV heads) |
| Architecture | pre-RMSNorm, RoPE, SwiGLU, GQA, QK-Norm, tied embeddings, no biases |
| Variants | DeepSeekMoE (`model.mlp=moe`; shared + fine-grained experts, aux-loss-free): built and tested, not adopted. MLA and MTP: study note only |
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

## Main run (Phase 8)
![Main run: training loss and validation bits per byte](docs/img/phase8-main-run.png)

The dense 18.9M-parameter model on 1.0B tokens of TinyStories + FineWeb-Edu (Muon + AdamW, WSD, two Kaggle T4s, 2.3 hours of kernel
time): validation **0.533 bits per byte on stories and 1.162 on web text**. It writes coherent stories and fluent but mostly wrong web
text; unpicked samples are in [docs/learning/08](docs/learning/08-main-pretraining-run.md). Numbers and caveats (one seed; a
validation-metric bug found and fixed after the run): [EXPERIMENTS](docs/EXPERIMENTS.md).

## Chat in the terminal (Phase 11)
```bash
python scripts/chat.py            # the GRPO model, tokens stream in, tool calls and results are shown
python scripts/chat.py --int8     # the same with int8 weights (a quarter of the memory)
```

## Chat with the SFT model (Phase 9)
The SFT model (valid tool calls 0% -> 100% on wordings it saw, 75% on new ones; [EXPERIMENTS](docs/EXPERIMENTS.md), Phase 9) runs
behind a small local server, and `frontend/` (a Next.js chat UI) talks to it. Two terminals:
```bash
python scripts/serve.py          # the SFT checkpoint on http://127.0.0.1:8000, CPU is enough (a reply takes about a second)
cd frontend && npm install && npm run dev      # then open http://localhost:3000 (npm install only the first time)
```
The model calls the calculator, unit converter, date and search tools (the server runs them and feeds the results back, at most
4 rounds per message) and writes plain answers and stories. The server listens on localhost only and has no login.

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
frontend/       Next.js chat UI for the SFT model (talks to scripts/serve.py)
docs/           roadmap, architecture, decisions, experiments, setup, learning notes
```
Details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)

## Docs
- [ROADMAP](docs/ROADMAP.md): phases and progress
- [DECISIONS](docs/DECISIONS.md): why each design choice was made
- [EXPERIMENTS](docs/EXPERIMENTS.md): runs, benchmarks, ablation tables
- [SETUP](docs/SETUP.md): environment, GPUs, Kaggle, GitHub
- [learning/](docs/learning/): one study note per phase

## Future work
Planned, not built yet:

- **Fast inference in C++ and Rust:** run the model without Python, reusing the exported weights and tokenizer, with a KV cache and
  fused int8 kernels (int8 saves memory today but gives no speed in PyTorch), measured against the PyTorch numbers.
- **An API with LangChain support:** serve the model over HTTP so that it plugs into LangChain apps and agents, tool calls included.

## License
MIT, code and weights. The training data keep their own licenses (see the [model card](docs/MODEL_CARD.md)).
