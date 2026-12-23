# Architecture & repository layout

## Repository layout

```
tiny-gpt/
├── README.md                  project front page: motto, results, quickstart
├── CLAUDE.md                  working agreement for Claude Code (rules, hardware, conventions)
├── LICENSE                    MIT
├── pyproject.toml             package metadata, dependencies, ruff + pytest config
├── .github/workflows/ci.yml   lint + CPU tests on every push
│
├── configs/                   YAML run configs (composable via `extends:`)
│   ├── base.yaml              default ~19M dense model
│   ├── debug_cpu.yaml         tiny model for tests/laptop
│   ├── kaggle_t4x2.yaml       torch.compile + 2-GPU data parallel (fastest setup, Phase 5)
│   ├── proxy.yaml             3.7M-parameter proxy model for sweeps (Phase 6)
│   ├── main.yaml              the Phase 8 main pre-training run (Muon + AdamW, WSD, TinyStories + FineWeb-Edu mix)
│   └── sweeps/                one file per experiment: base config + grid + token budget (Phases 6–7)
│
├── src/tinygpt/               the library: importable, tested, no side effects on import
│   ├── config.py              typed config dataclasses + YAML loader
│   ├── tokenizer/             byte-level BPE (train, encode, decode, special tokens)
│   ├── data/                  download, clean, dedup, tokenize → shards, mixes of several sources, loaders
│   ├── model/                 layers (norm, rope, attention, mlp, moe), chunked loss, GPT
│   ├── optim/                 AdamW, Muon (+ Newton–Schulz), hybrid builder, LR schedules, loss scaler
│   ├── training/              trainer, checkpointing, DDP, AMP, logging
│   ├── posttrain/             chat template, SFT, DPO, GRPO
│   ├── inference/             sampling, KV cache, quantization, chat CLI
│   ├── agent/                 tools + tool-call agent loop
│   ├── eval/                  val loss, bits-per-byte, tool-call accuracy
│   ├── sweep/                 experiment sweeps: spec (YAML → runs), runner (one process per GPU), report
│   └── utils/                 device/precision, seeding, data-parallel helpers (dist), FLOPs/MFU (perf)
│
├── scripts/                   thin CLI entry points: parse args → call the library
├── tests/                     pytest, mirrors src/ (test_<module>.py), CPU-only by default
├── notebooks/                 Kaggle launchers only (train, bench, sweep), no logic lives here
├── docs/
│   ├── ROADMAP.md             phased plan + checklists (source of truth for progress)
│   ├── ARCHITECTURE.md        this file
│   ├── DECISIONS.md           why we chose X over Y (ADR log)
│   ├── EXPERIMENTS.md         every run and ablation result
│   ├── SETUP.md               environment, GPU notes, GitHub, Kaggle
│   └── learning/              one study note per phase
│
└── (git-ignored) data/ runs/ checkpoints/ artifacts/
```

## Conventions

| Rule | Why |
|---|---|
| Logic lives in `src/tinygpt`; `scripts/` and `notebooks/` only wire things together | Everything is testable and importable from Kaggle |
| Every behaviour is a config field; no magic constants in code | Ablations are one-line YAML diffs |
| A run's resolved config is saved in its output folder | Any result can be reproduced |
| `config.py` and the tokenizer never import torch | Data prep and CI stay light |
| New feature = flag + reference implementation + test, *then* an optimized path | "Correct → fast → clever" |
| Comments explain *why* and name the paper | Learning project |
| Tests run on CPU in seconds; GPU tests are marked `@pytest.mark.gpu` | CI is free and fast |

## Data flow (target)

```
raw text ──▶ tokenizer (BPE) ──▶ uint16 shards (memmap) ──▶ loader ──▶ GPT ──▶ loss
                                                                         │
             checkpoints ◀── trainer (AMP, accum, DDP, AdamW/Muon, WSD) ◀┘
                  │
                  ├──▶ SFT (masked loss) ──▶ DPO ──▶ GRPO (verifiable rewards)
                  │
                  └──▶ inference (KV cache, sampling, int8) ──▶ agent loop (tools) ──▶ CLI / web demo
```
