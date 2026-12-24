# Roadmap

> **Motto:** build every stage of a ChatGPT-style model from scratch, and make each stage
> *as fast and as sample-efficient as modern practice allows* on free hardware.

The guiding order for every component is **correct → fast → clever**:

1. **Correct:** a readable reference implementation with tests (CPU, tiny config).
2. **Fast:** profile it, then apply systems optimizations (AMP, compile, fused/foreach ops, DDP).
   Measure tokens/sec and MFU before and after.
3. **Clever:** algorithmic upgrades (Muon, WSD, MoE, MLA, MTP), adopted only if an
   ablation shows they help *at our scale*. Otherwise we keep the result as a documented negative finding.

Each phase ends with: ✅ tests green · 📊 numbers in [EXPERIMENTS.md](EXPERIMENTS.md) ·
🧠 a learning note in [learning/](learning/) · a git tag `phase-N`.

Status legend: ⬜ not started · 🟨 in progress · ✅ done

---

## Part A: Foundations

### Phase 0: Scaffold ✅
- [x] `src/` package layout, `pyproject.toml`, ruff, pytest, CI on GitHub Actions
- [x] Typed YAML config system (`extends:`, dotted CLI overrides, strict keys)
- [x] Device/precision resolver (knows Pascal vs Turing vs Ampere), seeding
- [x] Docs: README, CLAUDE.md, ROADMAP, ARCHITECTURE, DECISIONS, EXPERIMENTS, SETUP
- **Learn:** why typed configs + strict keys prevent silent experiment bugs.

### Phase 1: Byte-level BPE tokenizer ✅
- [x] GPT-4-style regex pre-tokenization (split digits, punctuation, whitespace)
- [x] Byte-level BPE training with **incremental pair-count updates** (only re-count pairs
      touched by a merge) over *unique* pre-token chunks with counts. This is the core speed trick:
      roughly O(merges × affected words) instead of O(merges × corpus).
- [x] Encoder with merge-rank lookup + per-chunk cache; batch encode with `multiprocessing`
- [x] Special tokens: `<|bos|> <|eos|> <|pad|> <|user|> <|assistant|> <|system|> <|tool_call|> <|tool_result|> <|end|>`
- [x] Vocab padded to a multiple of 64; save/load as JSON
- [x] Tests: exact round-trip on random unicode/bytes, special tokens never split, merges deterministic
- **Optimization metric:** train time on 100 MB, encode throughput (MB/s) vs naive version.
- **Learn:** why byte-level (no `<unk>`), why regex pre-split, compression ratio (bytes/token).

- **Result:** 16,384-vocab tokenizer trained on 100 MB of TinyStories in 26 s; 4.19 bytes/token on held-out text; ~2.9 MB/s encode per process. See EXPERIMENTS.md.

### Phase 2: Data pipeline ✅
- [x] Download TinyStories (resumable HTTP fetch). FineWeb-Edu is fetched in Phase 8; the parquet reader is ready
- [x] Clean: unicode normalization, length/quality filters, **exact dedup** (hash) and
      **near-dedup** (MinHash-LSH, own implementation)
- [x] Parallel tokenization → `uint16` shards + `<|eos|>` between documents; train/val split
- [x] Loader: `np.memmap` random windows, pinned memory, `non_blocking` H2D copies, background prefetch
- [x] Tests: shard round-trip, no train/val overlap, loader determinism with seed
- **Learn:** why memmap (zero-copy, OS page cache), why uint16 (vocab < 65,536 → half the disk/RAM of int32).
- **Result:** full TinyStories (1.6 GB text, 2.12M docs) → 380.1M train + 1.9M val tokens in 4 shards (245 s, 6 workers); 320k exact duplicates (15%) removed; loader 3.3M tokens/s. See EXPERIMENTS.md.

### Phase 3: Baseline dense GPT (reference) ✅
- [x] RMSNorm (pre-norm), RoPE, SwiGLU, GQA, QK-Norm, no biases, tied embeddings
- [x] Attention: hand-written reference **and** `F.scaled_dot_product_attention` fast path
- [x] Init: std 0.02, residual output projections scaled by 1/√(2·n_layer) (GPT-2)
- [x] KV cache + sampling (temperature, top-k, top-p, min-p)
- [x] Tests: shapes; causality (changing token t never changes logits < t); manual == SDPA;
      KV-cache output == full recompute; overfit one batch to ~0 loss; param count == config estimate
- **Learn:** what each of RoPE/GQA/QK-Norm/SwiGLU fixes, and how big the KV cache is.
- **Result:** default config is 18.88M parameters (matches the analytic estimate exactly); manual vs SDPA attention and cached vs full-recompute logits agree to ~1.6e-6 on the full-size model; GQA (6 query / 2 KV heads) cuts the KV cache from 12 to 4 KiB/token. 40 model tests.

### Phase 4: Training engine v1 ✅
- [x] Hand-written **AdamW** (decoupled weight decay; no decay on norms/gains)
- [x] LR schedules: warmup + cosine, **WSD** (warmup-stable-decay)
- [x] Grad accumulation, grad clipping, fp16 autocast + loss scaling, logit z-loss option
- [x] Checkpoint/resume: model, optimizer, scaler, RNG states, step, data position (resume is bit-exact)
- [x] Logging: CSV + TensorBoard (loss, val loss, **bits-per-byte**, grad-norm, LR, tokens/s, MFU)
- [x] Kaggle launcher script (private datasets → train → checkpoint; resume via attached kernel output, resume verified on Kaggle)
- [x] First real run: baseline on TinyStories (380M tokens, one epoch, 2.34 h on one T4)
- **Learn:** loss scaling, why WSD lets you branch/resume cheaply, how to read a loss curve.
- **Status:** engine, tests (17 new, bit-exact resume verified on CPU) done. Kaggle smoke run done (T4, fp16, loss 9.7 → 2.84 in 197 steps). Kaggle resume test done: attached the previous kernel output, resumed at step 197 and finished step 400 (val bpb 0.735, 46.6k tok/s after the /tmp data copy). First real run done: `base-tinystories`, 5,800 steps / 380.1M tokens in 8,436 s (45.3k tok/s, 0 skipped fp16 steps), **val bpb 0.486** (val loss 1.406), curve still falling at the end.

## Part B: Make it fast

### Phase 5: Performance pass ✅
Every item is measured (tokens/s, memory, MFU) in a benchmark table (docs/EXPERIMENTS.md), on the T4. The GTX 1060 run is still to do (command in docs/SETUP.md).
- [x] Profile with `torch.profiler`; find the real bottleneck before optimizing (D-011: optimizer <1% of the step; matmuls only ~20% of eager GPU time)
- [x] `torch.compile` (T4 only; Pascal is unsupported by Triton): **1.66-1.87x**, memory 7.0 -> 3.7 GB, fp16 gradients match eager (GPU parity tests)
- [x] **Data parallel on Kaggle's 2×T4** with our own gradient all-reduce (once per step, before clipping; same trajectory on any GPU count, D-012): 1.84-1.91x scaling, all-reduce 4.6% of the step
- [x] Foreach/fused optimizer math (`torch._foreach_*`): implemented and tested, **no gain** (AdamW is memory-bandwidth-bound), off by default
- [x] Chunked cross-entropy: -1.0 GB compiled / -2.7 GB eager for 4-13% speed, off by default
- [x] Activation (gradient) checkpointing flag: -2.9 GB for -23% speed, off by default
- [x] Shape hygiene: dims multiples of 64 (tested), static shapes for compile, `set_to_none` grads
- [ ] (Optional) Document-aware attention masking for packed sequences: skipped, see D-013
- **Learn:** compute-bound vs memory-bound, what MFU means on a T4 (65 TFLOPS fp16 peak). Study note: docs/learning/05-performance.md.
- **Result:** one T4 eager 47k tok/s (10.9% MFU) -> **2×T4 compiled 149-175k tok/s** (3.2-3.4x). On real data the training loop sustains **160.9k tok/s** with the same loss curve as the first run (val bpb 0.8212 vs 0.8236 at step 250). One epoch of TinyStories: 2.34 h -> about 40 min. Next ceilings: attention (30% of the compiled step, no FlashAttention on sm75) and the all-reduce (4.6%).

## Part C: Make it clever (ablations)

### Phase 6: Optimizer & recipe ablations ✅
Tiny proxy model (~2–5M) for sweeps, then confirm on the 19M model. Fixed-token **and** fixed-time comparisons.
- [x] **Muon** (Newton–Schulz orthogonalized momentum) for matrices + AdamW for embeddings/norms: own implementation, 27 tests; beats AdamW by 0.027 bpb on the proxy and 0.016 on the 19M model (100M tokens), for a 3% slower step (D-014, D-016)
- [x] LR sweep per optimizer; μP-style width transfer check (128 → 384): **Muon's best LR is about 0.007 at every width (fitted exponent −0.23); AdamW's falls 5× (−1.55)**
- [x] Cosine vs WSD; batch-size sweep: WSD equals cosine and one stable run serves every budget; critical batch size 32k–64k tokens at a 50M-token budget
- [x] Small-model tricks: soft-capping, z-loss, untied head (normal and zero init), ReLU² all within noise (3 seeds each); none adopted
- [x] Tokenizer size ablation (8k vs 16k vs 32k), compared in **bits-per-byte**, not loss: a tie on TinyStories (0.6466 / 0.6464 / 0.6451); 16k kept
- **Deliverable:** ablation table #1 (recipe): docs/EXPERIMENTS.md, tables 1a–1c; decisions D-014 to D-016.
- **Learn:** why Muon orthogonalizes the update, what a noise floor is and why it comes before any ablation, what the critical batch size and WSD branching buy. Study note: docs/learning/06-optimizer-and-recipe.md.
- **Result:** the recipe (Muon lr 0.007 + AdamW for embeddings/norms, fp16 Newton–Schulz, WSD decay ≥ 20%, 32k-token steps at a 50M-token budget, no tricks) tuned on a 3.7M proxy and confirmed on the 19M model. 114 runs, 6.54 hours of Kaggle session time (cap 7). Caveat: TinyStories only, so Phase 8 re-checks the rate, batch and vocabulary on its own mix.

### Phase 7: Architecture variants ✅ (cut to one variant, the mixture of experts)
Cut on 2026-12-23 (D-017): one architecture, one pilot comparison against the dense model, and a study note for the other three.
- [x] **DeepSeekMoE** (`model.mlp=moe`): 1 shared expert + 16 fine-grained routed experts, top 6 (30.73M parameters, 18.93M active),
      sigmoid router, **aux-loss-free load balancing** (bias update), capacity-based static-shape dispatch (dropless at evaluation and decoding),
      expert-load logging; 8 CPU tests and 2 GPU tests. The router z-loss was skipped (D-017)
- [x] Pilot on Kaggle: 2 seeds at 100M tokens against the dense stage-D2 runs (rule fixed before the run): **0.5208 / 0.5214 against 0.5352**
      (0.014 better at equal tokens, 4.7 std. errors) but 1.2-1.55x slower per token, so at equal time the net advantage is +0.005 at best:
      **not adopted for the main run**
- [ ] ~~MLA~~, ~~MTP~~, ~~sliding-window attention~~: not built; study note with the numbers that decided it (docs/learning/07-*.md)
- **Deliverable:** ablation table #2 (one comparison, docs/EXPERIMENTS.md); decision D-017.
- **Learn:** total against active parameters, why experts collapse and how a bias fixes it without a loss term, static shapes and capacity,
  why equal-token and equal-time answers differ. Study note: docs/learning/07-moe-and-the-architectures-we-skipped.md.
- **Result:** the MoE wins on tokens and loses the wall-clock argument at this size; the main run is dense. Honest caveat: one budget (100M tokens),
  TinyStories only, nothing of the MoE tuned. 0.72 Kaggle hours in all (bench 0.09 h, pilot 0.63 h).

### Phase 8: Main pretraining run ✅
Run on 2026-12-23 (D-018): the dense 18.88M model, the Phase 6 recipe, a new 16k tokenizer, a TinyStories + FineWeb-Edu mix.
- [x] New byte-level BPE (16,384) trained on the mix: 17.3% fewer tokens on web text than the TinyStories-only tokenizer; data mix of
      1,177M tokens (32.7% stories, 67.3% web) with one validation set per source (`scripts/mix_shards.py`, `scripts/prepare_data.py`)
- [x] Best recipe from Phase 6 (the MoE was not adopted), **1.0B tokens** (15,260 steps of 65,536), Muon 0.008 + AdamW 2.5e-3, WSD 20%
- [x] Multi-session Kaggle run with resume: a 20-minute check, then the rest (2 sessions, 2.31 h of kernel time)
- [ ] ~~Final WSD decay on a high-quality data mix~~: dropped (no loader support or test behind it); the step-12,208 snapshot keeps the option
- **Deliverable:** final base model (`D:\tinygpt_data\runs\main\last.pt`, 18.88M parameters, not in git), loss curves
  (`docs/img/phase8-main-run.png`), sample generations (docs/learning/08-*.md), `scripts/plot_run.py`.
- **Learn:** why the data decides what a small model can become, bits per byte per source, over-training on purpose, extrapolating a recipe
  and guarding against it with a short first session, and checking a metric against an invariant. Study note: docs/learning/08-main-pretraining-run.md.
- **Result:** validation bits per byte **0.5329 on TinyStories and 1.1620 on FineWeb-Edu** (mix average 0.9562); training loss 2.78 equals
  validation loss, so no overfitting; the decay is worth 0.08 to 0.10 bpb; 8 skipped fp16 steps in 15,260; 137k tokens/s on two T4s (MFU 16%).
  Honest caveats: one seed; the web half seems to cost the stories about 10% against the stories-only run of Phase 4 (a bigger model, not more
  tokens, is the lever); the headline `val_bpb` in this run's CSV measured only the stories (found after the run, fixed, D-018 Correction).
  3.03 of the 6 Kaggle hours approved (bench 0.09 h, pilot 0.63 h, main run 2.31 h).

## Part D: Post-training

### Phase 9: SFT ✅
Run on 2026-12-23 (D-019 to D-023): the Phase 8 base model fine-tuned on `sft16k`, six complete runs in two Kaggle sweeps.
- [x] Chat template with role tokens; loss masked to assistant tokens only (`posttrain/chat.py`, D-020)
- [x] Data: small chat subset (SmolTalk everyday conversations, 2,260) + **synthetic tool-calling dialogues** from own generators
      (calculator, unit converter, search stub, date tool; 26,859, multi-turn up to 4 exchanges) + 7,993 story requests (D-019)
- [x] Packing of short conversations with isolation (97.9% of slots real tokens, against 23.0%); eval: held-out tool-call
      format/argument accuracy (D-021, D-022)
- **Deliverable:** SFT model `D:\tinygpt_data\runs\sft\last.pt` (not in git), `configs/sft.yaml`, `scripts/eval_sft.py`, results in
  docs/EXPERIMENTS.md, Phase 9. Study note: docs/learning/09-sft-and-tool-calling.md.
- **Result:** the base model writes 0 valid tool calls; the chosen model (Muon 0.0015, 2 epochs) writes **100% valid calls and 99.0% right
  arguments on seen wordings, 74.9% valid and 66.6% right arguments on held-out wordings** (772 calls); answers report the tool result 99% to
  100% of the time. All six runs sit within noise on tool accuracy; the learning rate shows in stories and chat loss (lower is better).
  Caveats: turn-level evaluation on gold histories (the agent loop is Phase 11), one seed per run, held-out bits per byte is lowest after
  epoch 1, and the 25-point held-out drop means the data's phrasings are the limit. 0.65 Kaggle session hours (about 0.45 + 0.20).

### Phase 10: Preference & RL ✅
Run on 2026-12-23/24 (D-025, D-026): two Kaggle runs, the first failed.
- [x] **DPO** on preference pairs built from SFT samples (code: `posttrain/rl.py`, `scripts/build_prefs.py`, `scripts/train_dpo.py`; SimPO not done)
- [x] **GRPO** with verifiable rewards: valid JSON, correct tool, correct args, final answer (`posttrain/rewards.py`, `scripts/train_grpo.py`)
- [x] Eval: tool accuracy before/after each stage, on the Phase 9 sets and on new mixed-conversation sets (`scripts/make_mixed_eval.py`)
- **Deliverable:** the GRPO model `D:\tinygpt_data\runs\grpo\last.pt` (not in git); results in docs/EXPERIMENTS.md, Phase 10. Study note:
  docs/learning/10-dpo-and-grpo.md.
- **Result:** the failure the Phase 9 chat showed (a story first, then a tool question) is mostly fixed: correct calls after a story go
  from **86.6% to 95.3%** (seen wordings) and **50.6% to 64.9%** (new wordings) with GRPO; anchored DPO gets 94.2% and 65.3%. Ordinary tool
  turns were already at 99% and stay there; bits per byte moves by at most 1%. Costs: on new wordings the model calls a tool more often
  when it should simply reply (96.7% -> 73.8% correct replies on mixed_heldout for GRPO, 59-62% for DPO). The first run (lr 1e-5, no
  anchor) destroyed the model (valid calls 100% -> 17.6%) and its GRPO crashed on a device bug; both are in the table. About 1.7 Kaggle
  session hours. One seed per method; the wording gap (25-30 points) is not closed by RL.

## Part E: Ship it

### Phase 11: Inference & agent ✅
Run on 2026-12-24 (D-027); about 0.8 Kaggle session hours.
- [x] KV-cache generation (Phase 3), now also a fixed-shape decode step recorded as a **CUDA graph** (`inference/static_decode.py`); batched
      decoding for equal-length prompts (variable-length prompts with left padding: not done); streaming CLI chat (`scripts/chat.py`)
- [x] Agent loop (`agent/loop.py`: generate, parse `<|tool_call|>{json}`, run the tool, `<|tool_result|>`, continue, at most 4 rounds) and the
      **evaluation of whole conversations** on the model's own history (`eval/agent_eval.py`, `scripts/eval_agent.py`)
- [x] Own int8 weight-only quantization, per-channel scales (`inference/quant.py`); quality-vs-speed table in EXPERIMENTS
- [x] Web demo: `scripts/serve.py` (GRPO model by default, `--int8`) plus `frontend/`; hosting decided later
- **Deliverable:** `scripts/chat.py`, `scripts/bench_infer.py`, `scripts/eval_agent.py`, results in docs/EXPERIMENTS.md, Phase 11. Study note:
  docs/learning/11-inference.md.
- **Result:** int8 weights cost nothing measurable (per-turn tool accuracy equal to the digit, bits per byte within 0.0004) and take 18 MB
  instead of 72 MB, but are not faster in plain PyTorch. A decode step on the T4 takes about 9 ms at any batch (launch-bound); the CUDA graph
  brings batch 1 to 2.5 ms (fp16: 407 tok/s, 3.7x the fp32 eager 109) and the best throughput to 4,141 tok/s (batch 32, fp16) with identical
  tokens. Whole conversations after a story: 74.0% -> 92.7% fully correct with the GRPO model (new wordings 41.3% -> 51.3%). Not done: a fused
  int8 kernel, the graph decoder inside the server and agent, left-padded batching.

### Phase 12: Write-up ⬜
- [x] README results section: charts, ablation tables, demo GIF
- [x] Model card + publish weights (Hugging Face and Kaggle, D-028)
- [ ] LinkedIn/X post draft: parked, Kamal said not for now

---

## Future work
Planned, not built yet:

- **Fast inference in C++ and Rust:** run the model without Python, reusing the exported weights and tokenizer, with a KV cache and
  fused int8 kernels (int8 saves memory today but gives no speed in PyTorch), measured against the PyTorch numbers.
- **An API with LangChain support:** serve the model over HTTP so that it plugs into LangChain apps and agents, tool calls included.

## Stretch / parked (only if time remains)
- Block recursion / looped shared layers (Universal Transformer style)
- YaRN / NTK context extension
- Own fp16 loss scaler replacing `torch.amp.GradScaler`
- Speculative decoding with a 2M draft model
- Full PPO RLHF: **removed** (too heavy at this size; GRPO covers the RL lesson)
